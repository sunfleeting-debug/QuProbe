"""Fixed BASE, paired P3 seed replications. No retries or pooling incomplete pairs."""
from action_pair import *
def run_pair(job):
    seed,i,order,root=job
    results=[]
    for arm in order:
        try:
            rc=subprocess.run([sys.executable,'-X','utf8','-u',__file__,'worker',str(seed),str(i),arm,str(root)],timeout=1800).returncode
        except subprocess.TimeoutExpired:
            rc=124
        results.append(rc)
        atomic_json(root/str(seed)/candidates[i]['module']/(arm+'_exit.json'),dict(code=rc))
    return results

if __name__=='__main__':
    if sys.argv[1:]==['--live']:
        old=read(ROOT/'action_pair_20261220_163923/plan.json')
        assert old['candidates']==candidates
        assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in old['sha256'].items())
        subprocess.run([sys.executable,'action_pair.py','--check'],check=True)
        subprocess.run([sys.executable,'fair_access.py'],check=True)
        root=ROOT/time.strftime('action_stability_%Y%m%d_%H%M%S')
        root.mkdir()
        jobs=[(s,i,['on','off'] if (s+i)%2 else ['off','on'],root) for s in [43,44] for i in range(8)]
        atomic_json(root/'plan.json',dict(old,jobs=[j[:3] for j in jobs],temperature=0,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),analysis='separate by requested seed, complete pairs only; report operator gains, losses, Wigner excluded sensitivity, and sector separately'))
        print(root,flush=True)
        for seed,i,_,_ in jobs:(root/str(seed)/candidates[i]['module']).mkdir(parents=True)
        with ThreadPoolExecutor(2) as pool:
            codes=list(pool.map(run_pair,jobs))
        atomic_json(root/'exit.json',codes)
    elif len(sys.argv)==6 and sys.argv[1]=='worker':
        import run_exp2_eval as r
        _,_,seed,i,arm,root=sys.argv
        original=r.BudgetedLLMClient
        def seeded(*args,**kwargs):
            kwargs['seed']=int(seed)
            client=original(*args,**kwargs)
            assert client.seed==int(seed) and client.temperature==0
            return client
        r.BudgetedLLMClient=seeded
        worker(int(i),arm,Path(root)/seed)
