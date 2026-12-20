from dev_observation import *
from qsemcov import run_qsemcov
from batch_oracle import hint
m=read(folders[3]/'exp2_manifest.json')['quantum_modules'][0]
def check(a):
 d=ROOT/'dev_observation_20261217_150314'/'pennylane'/a
 sem=run_qsemcov((d/'suite.py').read_text(encoding='utf8'),m['module_import'],Path(m['module_path']),Path(m['target_python']),120,batch_oracle=True)
 print(a,sem.get('error'),sem.get('qsemcov_pct'),sem.get('batch_oracle'),hint(sem.get('batch_oracle',[])),flush=True)
 return sem
if __name__=='__main__':
 with ThreadPoolExecutor(2) as pool:
    rows=list(pool.map(check,['off','on']))
 atomic_json(ROOT/'batch_replay_20261217.json',rows)
