"""Offline JAX sensitivity study. Never use diagnostic suites as generated runs."""
import time,json,subprocess
from run_dev_paired import ROOT,read,ThreadPoolExecutor
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec

JAX_TEST="""
def test_jax_fidelity_public_contract():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from pennylane.math import fidelity
    def dm(x):
        return jnp.diag(jnp.array([x,1-x],dtype=jnp.float32))
    p,q=.4,.7
    a,b=dm(p),dm(q)
    for x,y in [(a,b),(jnp.stack([a,b]),b),(a,jnp.stack([a,b])),(jnp.stack([a,b]),jnp.stack([b,a]))]:
        u,v=np.asarray(x)[...,0,0],np.asarray(y)[...,0,0]
        ref=(np.sqrt(u*v)+np.sqrt((1-u)*(1-v)))**2
        val=fidelity(x,y)
        assert val.shape==ref.shape
        np.testing.assert_allclose(val,ref,atol=2e-5)
    grad=jax.grad(lambda t:fidelity(dm(t),b))(p)
    ref=(np.sqrt(p*q)+np.sqrt((1-p)*(1-q)))*(np.sqrt(q/p)-np.sqrt((1-q)/(1-p)))
    np.testing.assert_allclose(grad,ref,atol=2e-5)
"""
if __name__=='__main__':
    f=ROOT/'exp2_dev_three'
    n='pennylane.math.fidelity'
    m=next(x for x in read(f/'exp2_manifest.json')['quantum_modules'] if x['module_import']==n)
    py=ROOT/'.venv-dev-jax/Scripts/python.exe'
    m['target_python']=str(py)
    out=ROOT/time.strftime('jax_dev_%Y%m%d_%H%M%S')
    out.mkdir()
    print(out,flush=True)
    (out/'dependencies.txt').write_bytes(subprocess.check_output([str(py),'-m','pip','freeze']))
    mutants=[MutantSpec(**x) for x in read(f/'exp2_frozen_mutants.json')[n]]
    def run(arm):
        src=ROOT/'exp2_paired_20261216_203334'/n/arm/'suite.py'
        code=src.read_text(encoding='utf8')
        for label,add in [('replay',''),('diagnostic',JAX_TEST)]:
            path=out/(arm+'_'+label)
            path.with_suffix('.py').write_text(code+add,encoding='utf8')
            g=grade_test_suite(code+add,m,mutants)
            path.with_suffix('.json').write_text(json.dumps(g,default=list),encoding='utf8')
            s=g['sandbox']
            print(path.name,s['verdict'],s['valid_line_coverage_pct'],s['valid_branch_coverage_pct'],g['mutation']['killed_total'],str(s['error_excerpt'])[-300:],flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run,['original','enhanced']))
