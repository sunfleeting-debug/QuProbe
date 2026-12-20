from dev_swe_delivery import run_delivery
from dev_observation import ROOT,folders,read,atomic_json,Path,json,time,sys,subprocess,hashlib,ThreadPoolExecutor

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(fw):
    job=jobs[fw]
    m=job['mod']
    try:
        assert sha(m['module_path'])==job['source']
        run_delivery(m,root/fw,'early')
    except Exception as exc:
        atomic_json(root/(fw+'_failure.json'),dict(error=type(exc).__name__))
        print(fw,type(exc).__name__,flush=True)

def grade(fw):
    from exp2_grading import grade_test_suite
    from quantum_mutator import MutantSpec
    job=jobs[fw]
    d=root/fw
    if not (d/'summary.json').exists():return
    m=job['mod']
    pool=Path(job['folder'])/'exp2_frozen_mutants.json'
    assert sha(pool)==job['pool'] and sha(m['module_path'])==job['source']
    assert not read(d/'summary.json')['leakage']
    g=grade_test_suite((d/'suite.py').read_text(encoding='utf8'),m,[MutantSpec(**x) for x in read(pool)[m['module_import']]])
    atomic_json(d/'score.json',json.loads(json.dumps(g,default=list)))
    print(fw,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--live']:
        jobs={}
        for i in (0,2,3):
            f=folders[i]
            m,=read(f/'exp2_manifest.json')['quantum_modules']
            img=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',m['swe_docker_image']],text=True).strip()
            jobs[m['framework']]=dict(mod=m,folder=str(f),image=img,source=sha(m['module_path']),pool=sha(f/'exp2_frozen_mutants.json'))
        old=read(ROOT/'swe_delivery_early_20261218_112138/plan.json')
        assert all(sha(p)==h for p,h in old['files'].items() if p!='dev_swe_delivery.py')
        root=ROOT/time.strftime('swe_three_%Y%m%d_%H%M%S')
        root.mkdir()
        print(root,flush=True)
        atomic_json(root/'plan.json',dict(jobs=jobs,limit=60000,seconds=300,mode='early',model='DeepSeek',
            criterion='original suite valid on three runs; retain all failures; no retry or repair',
            files={p:sha(p) for p in [__file__,*old['files'],'agent_relay.py','token_guard.py','exp2_grading.py']}))
        with ThreadPoolExecutor(2) as pool:list(pool.map(run,jobs))
    elif sys.argv[1]=='--grade':
        root=ROOT/sys.argv[2]
        plan=read(root/'plan.json')
        assert all(sha(p)==h for p,h in plan['files'].items())
        jobs=plan['jobs']
        with ThreadPoolExecutor(2) as pool:list(pool.map(grade,jobs))
