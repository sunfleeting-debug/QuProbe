"""Summarize complete one-module development trials without reranking attempts."""
from fair_dev400 import *
from audit_live400 import audit
import csv

def combine(folders,out):
    rows=[]
    paired=[]
    for folder in folders:
        d=ROOT/folder
        if not (d/"audit.csv").exists():
            audit(d)
        mod=read(d/FULL/"inputs/exp2_manifest.json")["quantum_modules"][0]
        mi=mod["module_import"]
        mutations=read(d/FULL/"inputs/exp2_frozen_mutants.json")[mi]
        mapping={m["mutant_id"]:dict(module=mi,mutant=m["mutant_id"],family=m["family"]) for m in mutations}
        for record in csv.DictReader((d/"audit.csv").open(encoding="utf8")):
            method=record["method"]
            r=read(d/(FULL if method=="BASE" else method)/"runs"/method/(mi+".json"))
            for row in mapping.values():
                row[method]=0
            for x in r["mutation_details"]:
                mapping[x["mutant_id"]][method]=int(x["killed"])
            require(sum(x[method] for x in mapping.values())==int(record["detected"].split("/")[0]),"strict mismatch")
            rows.append(dict(module=mi,run=d.name,**record))
        paired.extend(mapping.values())
    require(len({r["module"] for r in rows})==len(folders),"duplicate module")
    summary=[]
    for method in ("BASE",*ARMS):
        selected=[r for r in rows if r["method"]==method]
        quantum=[x for x in paired if x["family"]=="QUANTUM"]
        summary.append(dict(method=method,valid=sum(r["verdict"]=="VALID_PASS" for r in selected),
            tokens=sum(int(r["tokens"]) for r in selected),detected=sum(x[method] for x in paired),total=len(paired),
            quantum=sum(x[method] for x in quantum),q_total=len(quantum),
            macro_q_pct=round(100*sum(int(r["quantum"].split("/")[0])/int(r["quantum"].split("/")[1]) for r in selected)/len(selected),2)))
    out.mkdir()
    for name,data in [("runs",rows),("paired",paired),("summary",summary)]:
        with (out/(name+".csv")).open("x",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(summary)
if __name__=="__main__":
    combine(sys.argv[1:],ROOT/time.strftime("dev_compare_%Y%m%d_%H%M%S"))
