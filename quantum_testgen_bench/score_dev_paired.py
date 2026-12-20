from run_dev_paired import ROOT, read, Path, sys, time, ThreadPoolExecutor
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec
from equiv_fp_eval import evaluate_equiv_fp
from full_suite_gate import refine
import json, hashlib
root=ROOT/sys.argv[1]
def save(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,default=list,indent=2),encoding="utf8")
def score(pair):
    folder,mod=pair
    m=mod["module_import"]
    py=Path(mod["target_python"])
    pool=[MutantSpec(**x) for x in read(folder/"exp2_frozen_mutants.json")[m]]
    d=root/m
    for arm in ["original","enhanced","gated"]:
        dest=d/arm
        if arm=="gated":
            dest.mkdir(exist_ok=True)
            old=code
            code,info=refine(old,m,py,apis=[])
            save(dest/"gate.json",info)
            (dest/"suite.py").write_text(code,encoding="utf8")
        else:
            for _ in range(1500):
                if (dest/"failure.txt").exists(): raise RuntimeError(m+arm)
                if (dest/"usage.json").exists():break
                time.sleep(5)
            code=(dest/"suite.py").read_text(encoding="utf8")
        p=dest/"score.json"
        if p.exists():
            data=read(p)
        elif arm=="gated" and old==code:
            data=dict(data,reused="enhanced")
        else:
            data=dict(grade=grade_test_suite(code,mod,pool),eq=evaluate_equiv_fp(code,m,py),sha256=hashlib.sha256(code.encode()).hexdigest())
        assert data["sha256"]==hashlib.sha256(code.encode()).hexdigest()
        if not p.exists(): save(p,data)
        g=data["grade"]
        print(m,arm,g["sandbox"]["verdict"],g["passing_only_mutation"]["quantum_killed"],flush=True)
jobs=[(f,m) for f in [ROOT/"exp2_dev_three",ROOT/"exp2_dev_entropy"] for m in read(f/"exp2_manifest.json")["quantum_modules"]]
with ThreadPoolExecutor(2) as pool:
    import traceback
    def run(j):
        try: score(j)
        except Exception: traceback.print_exc()
    list(pool.map(run,jobs))
