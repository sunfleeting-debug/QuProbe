"""Cross-check each provider charge and strict scores in a complete dev comparison."""
from fair_dev400 import *
from collections import Counter
import csv
def audit(d):
    MI=read(d/FULL/'inputs/exp2_manifest.json')['quantum_modules'][0]['module_import']
    require(all(read(d/"final_status.json")[a]==0 for a in ARMS),"incomplete")
    freezes=[read(d/a/"runs/PRE_RUN_FREEZE_SHA256.json") for a in ARMS]
    require(all(x["files"]==freezes[0]["files"] and x["module_inputs"]==freezes[0]["module_inputs"] for x in freezes),"input drift")
    rows=[]
    for arm in ARMS:
        f=d/arm
        timing=read(f/"boundary.json")
        task=read(f/"task.json")
        ledger=usage(Archive(f,task["trial"]))
        require(timing["status"]=="completed" and timing["elapsed"]<1800,"timing")
        require(ledger["status"]=="settled" and not ledger["violations"],"accounting")
        events=[]
        scores=read(f/"diagnostic_scores.json")
        for method in (["BASE",arm] if arm==FULL else [arm]):
            rec=read(f/"runs"/method/(MI+".json"))
            meta=rec["gen_meta"]
            meter=meta["budget_audit"]
            require(meter["initial"]==sum(e["prompt"]+e["completion"] for e in events),"initial")
            events.extend(e for e in meter["events"] if e["status"]=="charged")
            total=sum(e["prompt"]+e["completion"] for e in events)
            require(total==meter["used"]==meta["total_tokens"]<=400000 and len(events)==meta["api_calls"],"charges")
            require(all(e["prompt"]<=e["reserve"] and e["completion"]<=e["cap"] for e in events),"reserve")
            s=scores[method]
            rows.append(dict(method=method,seconds=round(timing["elapsed"],2) if method==arm else "",
                calls=len(events),tokens=total,output=sum(e["completion"] for e in events),
                truncated=sum(e.get("finish_reason")=="length" for e in events),
                stopped=meter["stopped"],verdict=s["verdict"],passed=s["passed"],line=s["line"],
                branch=rec["sandbox"]["valid_branch_coverage_pct"],detected="/".join(map(str,s["detected"])),
                quantum="/".join(map(str,s["quantum"])),eq_checks=s["eq_checks"]))
        require(total==ledger["total_tokens"],"ledger mismatch")
        if arm!=FULL:
            journal=read(f/"runs"/arm/(MI+".relay.json"))
            require(journal["charged"]==total and not journal["pending"] and not journal["failures"],"relay")
    with (d/"audit.csv").open("x",encoding="utf8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print("total",sum(row["tokens"] for row in rows if row["method"]!="BASE"))
if __name__=="__main__":
    audit(ROOT/sys.argv[1])
