import json, time
from run_dev_paired import ROOT,read,ThreadPoolExecutor
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec
extra={
'pennylane':"""
def test_public_autograd_density():
    import pennylane as q
    from pennylane import numpy as anp
    import numpy as np
    def f(x):
        a=anp.diag(anp.stack([x,1-x]))
        return q.math.fidelity(a,anp.diag(anp.array([.7,.3],requires_grad=False)))
    x=anp.array(.4,requires_grad=True)
    assert np.allclose(q.grad(f)(x),(f(x+1e-5)-f(x-1e-5))/2e-5,atol=1e-5)
""",
'cirq':"""
def test_error_dimension_diagnostic():
    import pytest, numpy as np
    from cirq.qis.channels import choi_to_kraus,choi_to_superoperator
    for fn in (choi_to_kraus,choi_to_superoperator):
        with pytest.raises(ValueError) as err:
            fn(np.zeros((4,3)))
        assert '(4, 4)' in str(err.value)
""",
'qutip':"""
def test_complex_density_negativity():
    from qutip import Qobj
    from qutip.entropy import negativity
    import numpy as np
    rng=np.random.default_rng(42)
    for i in range(32):
        a=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
        d=a@a.conj().T
        rho=Qobj(d/d.trace(),dims=[[2,2],[2,2]])
        for k in [0,1]:
            assert abs(negativity(rho,k,method='tracenorm')-negativity(rho,k,method='eigenvalues'))<1e-7
""",
'qiskit':"""
def test_schmidt_entropy():
    import numpy as np
    from qiskit.quantum_info import DensityMatrix,entanglement_of_formation
    for p in np.linspace(.02,.46,24):
        v=np.array([np.sqrt(p),0,0,1j*np.sqrt(1-p)])
        d=DensityMatrix(np.outer(v,v.conj()))
        assert abs(entanglement_of_formation(d)+p*np.log2(p)+(1-p)*np.log2(1-p))<1e-6
"""}
def run(pair):
    f,m=pair
    n=m['module_import']
    src=ROOT/'exp2_paired_20261216_203334'/n/'enhanced'
    code=(src/'suite.py').read_text(encoding='utf8')+'\n'+extra[n.split('.')[0]]
    (out/(n+'.py')).write_text(code,encoding='utf8')
    g=grade_test_suite(code,m,[MutantSpec(**x) for x in read(f/'exp2_frozen_mutants.json')[n]])
    (out/(n+'.json')).write_text(json.dumps(g,default=list),encoding='utf8')
    s=g['sandbox']
    print(n,s['verdict'],s['valid_line_coverage_pct'],s['valid_branch_coverage_pct'],g['mutation']['killed_total'],str(s['error_excerpt'])[-220:],flush=True)
if __name__=='__main__':
    out=ROOT/time.strftime('exp2_diagnostic_%Y%m%d_%H%M%S')
    out.mkdir()
    print(out,flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run,[(f,m) for f in [ROOT/'exp2_dev_three',ROOT/'exp2_dev_entropy'] for m in read(f/'exp2_manifest.json')['quantum_modules']]))
