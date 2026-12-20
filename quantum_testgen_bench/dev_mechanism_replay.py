"""Read-only replay of archived suites on local targets. No model or mutation feedback."""
from fair_task import ROOT,read,atomic_json,FULL
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,time,csv
from qsemcov import instrument_source_qsemcov,run_qsemcov,format_qsemcov_obligations_for_prompt
from collections import Counter
SRC=Path("exp2_unseen20_v2/runs_deepseek")
MODS=read(ROOT/"fair_preflight_20261218_143659/candidate/exp2_manifest.json")["quantum_modules"]
def worker(job):
    m,arm=job
    mi=m["module_import"]
    p=Path(m["module_path"])
    source=p.read_text(encoding="utf8")
    sites=instrument_source_qsemcov(source)[1]
    s=Counter(x["family"] for x in sites)
    code=(SRC/arm/(mi+".py")).read_text(encoding="utf8")
    result=run_qsemcov(code,mi,p,Path(m["target_python"]),timeout_sec=180)
    atomic_json(out/arm/(mi+".json"),result)
    valid=not result.get("error") and result.get("passed",0)>0 and not result.get("failed")
    row=dict(module=mi,arm=arm,source=hashlib.sha256(source.encode()).hexdigest(),suite=hashlib.sha256(code.encode()).hexdigest(),aic_sites=s["AIC"],tds_sites=s["TDS"],pcv_sites=s["PCV"],valid=valid,passed=result.get("passed"),feedback_chars=len(format_qsemcov_obligations_for_prompt(result,test_code=code,max_items=16)) if valid else None)
    for k in ["aic_total","aic_satisfied","tds_tables","tds_keys_hit","tds_keys_total","tds_bulk_unknown","pcv_total","pcv_satisfied","pcv_collapsed","pcv_unknown","qsemcov_pct"]:
        row[k]=result.get(k) if valid else None
    print(arm,mi,valid,row["tds_keys_hit"],row["pcv_satisfied"],flush=True)
    return row
if __name__=="__main__":
    out=ROOT/time.strftime("mechanism_replay_%Y%m%d_%H%M%S")
    out.mkdir()
    print(out,flush=True)
    with ThreadPoolExecutor(3) as ex:
        rows=list(ex.map(worker,[(m,a) for m in MODS for a in ("BASE",FULL)]))
    with (out/"sites.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
