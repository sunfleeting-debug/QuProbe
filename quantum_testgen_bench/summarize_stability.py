from dev_stability import *
import csv,statistics
from fair_archive import usage
def summarize(root):
    require(lock()==read(root/"freeze.json"),"freeze changed")
    rows=[]
    pairs={}
    for seed in [42,43,44]:
        for fw in PLAN:
            d=(FIRST if seed==42 else root/str(seed))/fw
            src,m,mi=inputs(d)
            meta=read(d/"meta.json")
            grade=read(d/"grade.json")
            mut=grade["mutation"]
            guard=meta["audit"]
            task=read(d/"task.json")
            ledger=usage(Archive(d,task["trial"]))
            require(ledger["status"]=="settled" and ledger["total_tokens"]==guard["used"]==meta["total_tokens"]<=400000,"ledger")
            require(sha(d/"suite.py")==meta["suite_sha"],"suite")
            require(guard["initial"]==meta["base_tokens"] and sum(e["completion"]+e["prompt"] for e in guard["events"] if e["status"]=="charged")==meta["p3_tokens"],"charges")
            ids={x["mutant_id"] for x in read(src/"inputs/exp2_frozen_mutants.json")[mi]}
            killed={x["mutant_id"] for x in mut["details"] if x["killed"]}
            require(killed<=ids and len(killed)==mut["killed_total"],"pool")
            for mid in sorted(ids):
                pairs.setdefault((fw,mid),dict(module=fw,mutant=mid))[str(seed)]=int(mid in killed)
            rows.append(dict(seed=seed,module=fw,valid=grade["sandbox"]["verdict"],passed=grade["testcase_stats"]["passed"],
                total=mut["killed_total"],pool=len(ids),quantum=mut["quantum_killed"],qpool=mut["quantum_fixed_mutants"],
                added=meta["p3_tokens"],calls=meta["p3_calls_used"],sha=meta["suite_sha"],timeouts=mut["killed_timeout_count"],
                hints=" ".join(x["tag"]+"/"+k for x in meta["qsemcov_logs"] for k,v in x.items() if k.endswith("_hint") and v)))
    for name,data in [("runs",rows),("mutants",list(pairs.values()))]:
        with (root/(name+".csv")).open("x",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for seed in (42,43,44):
        section=[x for x in rows if x["seed"]==seed]
        print(seed,[sum(x[k] for x in section) for k in ("total","quantum","added","calls","timeouts")],statistics.mean(x["quantum"]/x["qpool"] for x in section))
    for fw in PLAN:
        group=[x for x in rows if x["module"]==fw]
        print(fw,len({x["sha"] for x in group}),[(x["total"],x["quantum"],x["valid"]) for x in group])
    print([x for x in pairs.values() if len({x[str(s)] for s in (42,43,44)})>1])
if __name__=="__main__":summarize(ROOT/sys.argv[1])
