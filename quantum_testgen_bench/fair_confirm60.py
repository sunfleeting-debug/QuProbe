"""Prospective equal-cap replay of the known 20 modules. No automatic retries."""
import sys,uuid,time,subprocess,hashlib,random
from pathlib import Path
import fair_dev400 as dev
from fair_task import ROOT,read,run_guarded,atomic_json
from exp2_run_store import require,digest
from fair_access import check
here=Path(__file__).resolve()
review=ROOT/'quprobe_review_20261220'
src=ROOT/'fair_preflight_20261218_143659/candidate'
mods=read(src/'exp2_manifest.json')['quantum_modules']
pool=read(src/'exp2_frozen_mutants.json')
def cmd(mode,d):
    return [sys.executable,'-X','utf8','-u',str(here),mode,str(d)]
def plan():
    import run_exp2_eval as r
    subprocess.run([sys.executable,str(review/'verify_candidate.py')],check=True)
    for tag,pin in read(src/'local_image_ids.json').items():
        require(subprocess.check_output(['docker','image','inspect',tag,'--format','{{.Id}}'],text=True,timeout=30).strip()==pin,'image drift')
    names=[m['module_import'] for m in mods]
    random.Random(2026).shuffle(names)
    jobs=[[n,dev.ARMS[(j+i)%3]] for i,n in enumerate(names) for j in range(3)]
    require(len(set(map(tuple,jobs)))==60,'job count')
    return dict(jobs=jobs,source=r._freeze_inputs(src,'DeepSeek',8,4,1800,None),
        runner={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (here,here.with_name('score_live_probe.py'),here.with_name('fair_access.py'))},
        cap=400000,seconds=1800,primary='module-weighted Full minus DSH quantum detection; known modules')
def setup(d,n,arm):
    m,=[m for m in mods if m['module_import']==n]
    (d/'inputs').mkdir(parents=True)
    (d/'runs').mkdir()
    atomic_json(d/'inputs/exp2_manifest.json',dict(quantum_modules=[m]))
    atomic_json(d/'inputs/exp2_frozen_mutants.json',{n:pool[n]})
    atomic_json(d/'task.json',dict(method=arm,module=n,trial=uuid.uuid4().hex,seconds=1800,source=str((d/'inputs').relative_to(ROOT))))
def validate(d,n,arm):
    t=read(d/'task.json')
    require((t['method'],t['module'],t['seconds'])==(arm,n,1800),'task drift')
    require(read(d/'inputs/exp2_manifest.json')['quantum_modules']==[m for m in mods if m['module_import']==n],'module drift')
    require(read(d/'inputs/exp2_frozen_mutants.json')=={n:pool[n]},'pool drift')
def batch(mode,root):
    import run_exp2_eval as r
    p=plan()
    if mode=='prepare':
        root.mkdir()
        atomic_json(root/'plan.json',p)
    require(read(root/'plan.json')==p,'plan drift')
    for i,(n,arm) in enumerate(p['jobs']):
        d=root/f'{i:02d}'
        if mode=='prepare':setup(d,n,arm)
        validate(d,n,arm)
        if mode=='prepare':
            data=r._freeze_inputs(d/'inputs','DeepSeek',8,4,1800,None)
            require(data['module_inputs'][n]==p['source']['module_inputs'][n],'freeze mismatch')
            continue
        if (d/'done.json').exists():continue
        if not (d/'pilot.json').exists():
            require(not (d/'started.json').exists(),'interrupted task; audit required')
            for delay in [0,30,60,120,240]:
                time.sleep(delay)
                status=check(r.load_env(r.BENCH_DIR/'.env'))
                atomic_json(root/'gateway.json',dict(status,index=i))
                if status['status']=='reachable':break
            else:raise SystemExit('paused: gateway')
            print(i,n,arm,flush=True)
            atomic_json(d/'started.json',dict(time=time.time()))
            with (d/'generation.log').open('x') as f:
                subprocess.run(cmd('guard',d),stdout=f,stderr=subprocess.STDOUT,check=True)
        require(read(d/'boundary.json')['status']=='completed','boundary')
        with (d/'score.log').open('a') as f:
            subprocess.run([sys.executable,'-X','utf8','score_live_probe.py',str(d)],stdout=f,stderr=subprocess.STDOUT,check=True)
        atomic_json(d/'done.json',read(d/'diagnostic_scores.json')[arm])
    if mode=='live':atomic_json(root/'exit.json',dict(completed=60))
    print(mode,'60 verified',flush=True)
if __name__=='__main__':
    mode=sys.argv[1];d=Path(sys.argv[2]).resolve()
    if mode in ('live','prepare'):batch(mode,d)
    elif mode=='guard':
        result=run_guarded(read(d/'task.json'),d,cmd('generate',d))
        sys.exit(int(result['status']!='completed'))
    elif mode=='generate':
        dev.PLAN={m['module_import']:(m['module_import'],) for m in mods}
        t=read(d/'task.json')
        validate(d,t['module'],t['method'])
        try:dev.generate(d)
        except Exception as exc:
            import traceback
            print(type(exc).__name__,[(Path(x.filename).name,x.lineno) for x in traceback.extract_tb(exc.__traceback__)])
            sys.exit(1)
