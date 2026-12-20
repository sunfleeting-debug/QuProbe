from dev_mechanism_replay import *
from exp2_run_store import require
import sys
d=ROOT/sys.argv[1]
gate=ROOT/sys.argv[2]
rows=[]
for m in MODS:
    mi=m["module_import"]
    a,b=[read(d/k/(mi+".json")) for k in ("BASE",FULL)]
    require(all(not x.get("error") and x.get("passed") and not x.get("failed") for x in (a,b)),mi)
    for x,y in zip(a["obligations"],b["obligations"],strict=True):
        require(all(x[k]==y[k] for k in ("id","family","lineno","scope")),mi)
        f=x["family"]
        keys=x["keys"] if f=="TDS" else [""]
        for key in keys:
            flag=""
            if f=="AIC" and "NOT_ALGEBRAIC" in (x["status"],y["status"]):flag="nonalgebraic_in_either"
            if f=="TDS" and mi in ("cirq.ops.phased_x_z_gate","cirq.experiments.xeb_fitting"):flag="review_non_dispatch"
            if f=="PCV" and "(1 + 0j) *" in x["snippet"]:flag="review_cast"
            def hit(item):return int(key in item["hit_keys"] if f=="TDS" else item["satisfied"])
            rows.append(dict(module=mi,family=f,site=x["id"],line=x["lineno"],scope=x["scope"],key=key,base=hit(x),full=hit(y),base_status=x["status"],full_status=y["status"],flag=flag))
with (d/"paired_sites.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for family in ("AIC","TDS","PCV"):
    for review in (False,True):
        group=[x for x in rows if x["family"]==family and (not review or not x["flag"])]
        print(family,review,len(group),sum(x["base"] for x in group),sum(x["full"] for x in group),Counter((x["base"],x["full"]) for x in group))
a,b=[read(gate/(k+"_eq.json")) for k in ("before","after")]
for t,x in a["per_transform"].items():
    y=b["per_transform"][t]
    require(set(x["triggered_test_names"])==set(y["triggered_test_names"]) and set(y["failing_tests"])<=set(x["failing_tests"]),t)
gs=[read(gate/(k+"_grade.json")) for k in ("before","after")]
require(all(g["sandbox"]["verdict"]=="VALID_PASS" and g["testcase_stats"]["passed"]==277 for g in gs),"grade drift")
require(len({tuple(sorted(v["mutant_id"] for v in g["mutation"]["details"] if v["killed"])) for g in gs})==1,"kills changed")
print("gate verified")
