from dev_cross_reuse import PLAN,ROOT,read,require
import csv,sys,hashlib
def summarize(root):
    rows=[]
    for fw in PLAN:
        d=root/fw
        metas=[read(d/(arm+".json")) for arm in ("live","old","new")]
        live,old,new=metas
        same=len({m["suite_sha"] for m in metas})==1
        prompts=[[x["prompt_sha"] for x in read(d/(a+"_calls.json"))] for a in ("live","old","new")]
        g=read(d/"live_grade.json")
        for arm,m in zip(("live","old","new"),metas):
            require(hashlib.sha256((d/(arm+".py")).read_bytes()).hexdigest()==m["suite_sha"],"suite drift")
        require(live["audit"]["used"]-live["audit"]["initial"]==live["p3_tokens"],"usage drift")
        rows.append(dict(framework=fw,same_suite=same,same_prompts=prompts[0]==prompts[1]==prompts[2],
            live_new_tokens=live["p3_tokens"],calls=live["p3_calls_used"],old_sec=old["p3_wall_sec"],new_sec=new["p3_wall_sec"],
            old_merges=len(old["merge_seconds"]),new_merges=len(new["merge_seconds"]),verdict=g["sandbox"]["verdict"],
            passed=g["testcase_stats"]["passed"],detected=g["mutation"]["killed_total"],total=g["mutation"]["total_fixed_mutants"],
            quantum=g["mutation"]["quantum_killed"],quantum_total=g["mutation"]["quantum_fixed_mutants"]))
    with (root/"summary.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(rows)
if __name__=="__main__":summarize(ROOT/sys.argv[1])
