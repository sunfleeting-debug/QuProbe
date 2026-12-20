from dev_integrated import *
import csv
def summarize(root):
    rows=[]
    pairs=[]
    for fw in PLAN:
        d=root/fw
        src,m,mi=inputs(d)
        meta=read(d/"meta.json")
        g=read(d/"grade.json")
        a=meta["audit"]
        require(a["used"]==meta["total_tokens"]==a["initial"]+sum(e["prompt"]+e["completion"] for e in a["events"] if e["status"]=="charged"),"budget")
        trigger=[x["tag"]+"/"+k for x in meta["qsemcov_logs"] for k,v in x.items() if k.endswith("_hint") and v]
        mut=g["mutation"]
        rows.append(dict(module=mi,base=a["initial"],added=meta["p3_tokens"],calls=meta["p3_calls_used"],passed=g["testcase_stats"]["passed"],verdict=g["sandbox"]["verdict"],total=mut["killed_total"],pool=mut["total_fixed_mutants"],quantum=mut["quantum_killed"],qpool=mut["quantum_fixed_mutants"],trigger=" ".join(trigger),timeout=mut["killed_timeout_count"]))
        names=["BASE",FULL]
        previous={n:{x["mutant_id"]:x["killed"] for x in read(src/"runs"/n/(mi+".json"))["mutation_details"]} for n in names}
        for x in mut["details"]:
            key=x["mutant_id"]
            pairs.append(dict(module=fw,mutant=key,base=previous["BASE"][key],prior=previous[FULL][key],current=x["killed"],tests=str(x["failed_tests"])))
    for file,data in [("summary",rows),("paired",pairs)]:
        with (root/(file+".csv")).open("x",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(rows)
    print({k:sum(x[k] for x in rows) for k in ["base","added","calls","total","pool","quantum","qpool"]})
    print([(x["module"],x["mutant"],x["current"]) for x in pairs if x["prior"]!=x["current"]])
if __name__=="__main__":summarize(ROOT/sys.argv[1])
