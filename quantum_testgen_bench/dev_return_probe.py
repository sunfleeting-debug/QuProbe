from dev_observation import *
from qsemcov import run_qsemcov
from collections import Counter
def replay(job):
    f,arm=job
    m,=read(f/'exp2_manifest.json')['quantum_modules']
    name=m['module_import']
    src=(f/'runs_deepseek'/arm/(name+'.py')).read_text(encoding='utf8')
    d=out/m['framework']/arm
    d.mkdir(parents=True)
    args=(src,name,Path(m['module_path']),Path(m['target_python']),180)
    before=run_qsemcov(*args)
    after=run_qsemcov(*args,return_probe=True)
    atomic_json(d/'replay.json',after)
    atomic_json(d/'original.json',before)
    print(name,arm,before.get('error'),after.get('error'),before.get('qsemcov_pct'),after.get('qsemcov_pct'),Counter(x['status'] for x in after.get('return_probe',[])),flush=True)
if __name__=='__main__':
    out=ROOT/time.strftime('return_probe_%Y%m%d_%H%M%S')
    out.mkdir()
    atomic_json(out/'freeze.json',{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [__file__,'return_probe.py','qsemcov.py','summarize_contexts.py','summarize_return_probe.py']})
    print(out,flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(replay,[(f,a) for f in folders for a in ('BASE','QSemCov_Full','B6_deepseek_harness')]))
