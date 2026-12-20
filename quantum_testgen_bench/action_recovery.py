from action_stability import *
import threading
from fair_access import check
from run_exp2_eval import load_env,BENCH_DIR
old=ROOT/'action_stability_20261220_173219'
plan=read(old/'plan.json')
assert candidates==plan['candidates']
assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in plan['sha256'].items())
assert hashlib.sha256(Path('action_stability.py').read_bytes()).hexdigest()==plan['runner_sha256']
jobs=[]
for seed,i,arms in plan['jobs']:
    for arm in arms:
        d=old/str(seed)/candidates[i]['module']
        if read(d/(arm+'_exit.json'))['code']:
            assert not (d/arm/'generation.json').exists()
            jobs.append((seed,i,arm))
assert len(jobs)==18
jobs.sort(key=lambda j: (j[1] not in (2,3),j[1],j[0]))
lock=threading.Lock()
stop=threading.Event()
failed=0
def guarded(job):
    global failed
    s,i,a=job
    with lock:
        if stop.is_set():return None
        for delay in [0,30,60,120,240,300,300]:
            time.sleep(delay)
            result=check(load_env(BENCH_DIR/'.env'))
            atomic_json(out/'gateway.json',dict(result,job=job,time=time.time()))
            if result['status']=='reachable':break
        else:
            stop.set()
            return None
    rc=run_pair((s,i,[a],out))[0]
    with lock:
        failed+=int(rc!=0)
        if failed>=2:stop.set()
    return rc
if __name__=='__main__':
    print(len(jobs),jobs,flush=True)
    if sys.argv[1:]==['--live']:
        out=ROOT/time.strftime('action_recovery_%Y%m%d_%H%M%S')
        out.mkdir()
        print(out,flush=True)
        atomic_json(out/'plan.json',dict(plan,parent=old.name,jobs=jobs,analysis='recovery sensitivity only; preserve original successes and failures; unknown interrupted costs'))
        for s,i,a in jobs:(out/str(s)/candidates[i]['module']).mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(2) as pool:
            codes=list(pool.map(guarded,jobs))
        atomic_json(out/'exit.json',codes)
