from dev_oracle_pair import *
from exp2_grading import grade_test_suite
from concurrent.futures import ThreadPoolExecutor
import csv
TARGETS={"qiskit":[219],"pennylane":[236,237]}
def grade(job):
    fw,seed,arm=job
    d=root/f"{fw}_{seed}_{arm}"
    src,m,_=data(fw)
    code=(d/"candidate.py").read_bytes().decode()
    meta=read(d/"generation.json")
    require(r.sha256_str(code)==meta["sha"],"code changed")
    pool=[r.MutantSpec(**x) for x in read(src/"inputs/exp2_frozen_mutants.json")[m["module_import"]] if x["lineno"] in TARGETS[fw]]
    require(len(pool)==len(TARGETS[fw]),"wrong targets")
    dest=d/"grade.json"
    if not dest.exists():
        atomic_json(dest,grade_test_suite(code,m,pool))
    g=read(dest)
    row=dict(module=fw,seed=seed,arm=arm,tokens=meta["audit"]["used"],sha=meta["sha"],verdict=g["sandbox"]["verdict"],quantum=g["mutation"]["quantum_killed"],total=g["mutation"]["killed_total"],timeouts=g["mutation"]["killed_timeout_count"])
    print(d.name,row["verdict"],row["quantum"],row["total"],flush=True)
    return row
if __name__=="__main__":
    root=ROOT/sys.argv[1]
    plan=read(root/"plan.json")
    with ThreadPoolExecutor(2) as ex:
        rows=list(ex.map(grade,plan["jobs"]))
    with (root/"summary.csv").open("x",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
