"""Freeze development labels and score each fresh case without pooling contexts."""
from collections import Counter
from dev_context_eval import ROOT,pl,repo,run_qsemcov,verdict,Path,hashlib,csv,json,time,ThreadPoolExecutor
import sys

def main():
    root=ROOT/time.strftime('fresh_oracle_%Y%m%d_%H%M%S')
    root.mkdir()
    print(root,flush=True)
    if sys.argv[1:]==['--second']:
        import second_oracle_cases as suite
    else:
        import fresh_oracle_cases as suite
    jobs=suite.cases()
    paths={'cirq':pl,'qutip':repo/'.venv-qutip','pennylane':pl,'qiskit':repo/'.venv-quantum'}
    files=[Path(x) for x in [__file__,suite.__file__,'qsemcov.py','return_probe.py','dev_context_eval.py']]
    targets={fw:paths[fw]/'Lib/site-packages'/(mod.replace('.','/')+'.py') for fw,(mod,_,_) in jobs.items()}
    plan=dict(labels={k:v[2] for k,v in jobs.items()},
              hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files+list(targets.values())})
    (root/'plan.json').write_text(json.dumps(plan,indent=2))
    def run(fw):
        mod,code,labels=jobs[fw]
        (root/(fw+'.py')).write_text(code)
        args=(code,mod,targets[fw],paths[fw]/'Scripts/python.exe',180)
        a=run_qsemcov(*args)
        b=run_qsemcov(*args,return_probe=True)
        (root/(fw+'.json')).write_text(json.dumps([a,b],default=list))
        assert a.get('passed')==b.get('passed')==len(labels) and a['obligations']==b['obligations']
        rows=[]
        for x in labels:
            records=[r for r in b['return_probe'] if r['line']==x['line']]
            rows.append(dict(framework=fw,**x,uses=[r['uses'] for r in records],
                             result=verdict(records) if records else 'untracked'))
        return rows
    with ThreadPoolExecutor(2) as pool:
        rows=sum(pool.map(run,jobs),[])
    with (root/'sites.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(Counter((r['label'],r['result']) for r in rows))

if __name__=='__main__':
    main()
