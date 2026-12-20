import csv,json,time
from pathlib import Path
from exp2_grading import measure_generation_coverage
root=Path(__file__).resolve().parents[2]
def replay(row):
    d=root/row["source"]
    mod=next(m for m in json.loads((d/"exp2_manifest.json").read_text(encoding="utf8"))["quantum_modules"] if m["framework"]==row["framework"])
    p=d/"runs_deepseek"/"BASE"/mod["module_import"]
    old=json.loads(Path(str(p)+".json").read_text(encoding="utf8"))["sandbox"]
    new=measure_generation_coverage(Path(str(p)+".py").read_text(encoding="utf8"),mod)
    keys=["verdict","valid_line_coverage_pct","valid_branch_coverage_pct","passed_runs"]
    return [row["framework"],*[x[k] for x in (old,new) for k in keys],all(old[k]==new[k] for k in keys)]
if __name__=="__main__":
    with (root/"dev400_audit_20261217/scores.csv").open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["method"]=="BASE"]
    dest=root/time.strftime("coverage_replay_%Y%m%d_%H%M%S.csv")
    print(dest)
    with dest.open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["framework","old_verdict","old_line","old_branch","old_passes","new_verdict","new_line","new_branch","new_passes","equal"])
        results=[]
        for row in rows:
            result=replay(row)
            print(result)
            w.writerow(result)
            results.append(result[-1])
    assert len(results)==4 and all(results)
