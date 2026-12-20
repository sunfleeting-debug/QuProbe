from dev_observation import *
from qsemcov import run_qsemcov
root=ROOT/sys.argv[1]
def audit(f):
    m,=read(f/'exp2_manifest.json')['quantum_modules']
    fw=m['framework']
    d=root/fw/'off'
    if not (d/'suite.py').exists():d=root/('recovery_'+fw)/fw/'off'
    if not (d/'suite.py').exists():return
    p=d/'offline_sem.json'
    if not p.exists():
        sem=run_qsemcov((d/'suite.py').read_text(encoding='utf8'),m['module_import'],Path(m['module_path']),Path(m['target_python']),timeout_sec=120)
        if sem.get('error'):raise RuntimeError(sem['error'])
        atomic_json(p,sem)
    print(fw,read(p)['qsemcov_pct'],read(d.parent/'on/generation.json')['qsemcov_final_pct'])
with ThreadPoolExecutor(2) as pool:list(pool.map(audit,folders))
