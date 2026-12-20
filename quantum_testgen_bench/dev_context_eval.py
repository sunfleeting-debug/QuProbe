"""Fixed development validation, no network or mutation access."""
from pathlib import Path
import ast,csv,json,sys,time,hashlib
from concurrent.futures import ThreadPoolExecutor
from qsemcov import run_qsemcov
from return_probe import verdict
ROOT=Path(__file__).resolve().parents[2]
repo=ROOT/'QuProbe'
pl=repo/'external_repos/.venv_pl_cirq'
cases={
 'cirq':(pl,'cirq.qis.states','bloch_vector_from_state_vector','np.array([1,1j])/np.sqrt(2), index=0','np.array([0.,1.,0.])','cirq/qis/states_test.py'),
 'pennylane':(pl,'pennylane.math.quantum','dm_from_state_vector','np.array([1,1j])/np.sqrt(2)','np.array([[.5,-.5j],[.5j,.5]])',None),
 'qiskit':(repo/'.venv-quantum','qiskit.quantum_info.operators.measures','process_fidelity','Operator(np.array([[1,0],[0,1j]]))','0.5',None),
 'qutip':(repo/'.venv-qutip','qutip.core.metrics','tracedist','basis(2,0),basis(2,1)','1.0','qutip/tests/core/test_metrics.py')}
def examples(fw,mod,name,args,expected):
    pre={'qiskit':'from qiskit.quantum_info import Operator','qutip':'from qutip import basis'}.get(fw,'')
    text=f'import numpy as np\nimport pytest\nfrom {mod} import {name}\n{pre}\n'
    labels=[
        ('weak','assert np.all(np.isfinite(y))'),
        ('weak','assert y is not None'),
        ('weak','assert np.isfinite(np.asarray(y)).all()'),
        ('weak','assert np.allclose(y,y)'),
        ('weak','assert np.all(np.isfinite(y)); np.testing.assert_allclose(ref,ref)'),
        ('numeric','np.testing.assert_allclose(y,ref,atol=1e-6)'),
        ('numeric','assert np.allclose(y,ref,atol=1e-6)'),
        ('numeric','z=y; np.testing.assert_allclose(z,ref,atol=1e-6)'),
        ('numeric','assert np.linalg.norm(np.asarray(y)-ref)<1e-6'),
        ('numeric','np.testing.assert_allclose(np.asarray(y),ref,atol=1e-6)')]
    if fw in ('cirq','pennylane'):
        labels += [('weak','assert y.shape==ref.shape'),('weak','assert len(y)==len(ref)'),
                   ('numeric','for j in range(len(y)): np.testing.assert_allclose(y[j],ref[j],atol=1e-6)')]
    else:
        labels += [('weak','assert isinstance(y,(float,np.number))'),('numeric','assert y==pytest.approx(ref)')]
    records=[]
    for i,(label,check) in enumerate(labels):
        text+=f'\ndef test_case_{i}():\n    ref={expected}\n'
        records.append(dict(line=text.count('\n')+1,label=label,check=check))
        text+=f'    y={name}({args})\n    {check}\n'
    return text,records

def run(job):
    fw,mode=job
    py,mod,name,args,expected,test=cases[fw]
    lib=py/'Lib/site-packages'
    src=lib/(mod.replace('.','/')+'.py')
    path=out/fw/mode
    path.mkdir(parents=True)
    if mode=='examples':
        code,labels=examples(fw,mod,name,args,expected)
        (path/'labels.json').write_text(json.dumps(labels,indent=2))
        (path/'cases.py').write_text(code)
    else:
        code=(lib/test).read_text(encoding='utf8')
    call=(code,mod,src,py/'Scripts/python.exe',240)
    a=run_qsemcov(*call)
    b=run_qsemcov(*call,return_probe=True)
    for k,res in [('before',a),('after',b)]:
        (path/(k+'.json')).write_text(json.dumps(res,default=list))
    print(fw,mode,[(x.get('error'),x.get('passed'),x.get('failed')) for x in (a,b)],flush=True)
if __name__=='__main__':
    out=ROOT/time.strftime('context_eval_%Y%m%d_%H%M%S')
    out.mkdir()
    print(out,flush=True)
    (out/'freeze.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [__file__,'return_probe.py','qsemcov.py']}))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run,[(fw,mode) for mode in ['examples','upstream'] for fw in cases if mode=='examples' or cases[fw][-1]]))
