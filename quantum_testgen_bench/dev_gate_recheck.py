from dev_mechanism_replay import *
from equiv_fp_eval import evaluate_equiv_fp
from full_suite_gate import refine
from exp2_run_store import require
import run_exp2_eval as r
from exp2_grading import grade_test_suite
out=ROOT/time.strftime("dev_gate_recheck_%Y%m%d_%H%M%S")
out.mkdir()
print(out,flush=True)
mi="qiskit.synthesis.unitary.qsd"
m=next(m for m in MODS if m["module_import"]==mi)
before=(SRC/FULL/(mi+".py")).read_text(encoding="utf8")
after,audit=refine(before,mi,Path(m["target_python"]),["_assert_circuit_unitary","_assert_circuit_unitary_s2"])
atomic_json(out/"gate.json",audit)
print(audit["status"],after==before,flush=True)
pool=read(ROOT/"fair_preflight_20261218_143659/candidate/exp2_frozen_mutants.json")[mi]
for label,code in [("before",before),("after",after)]:
    (out/(label+".py")).write_bytes(code.encode())
    eq=evaluate_equiv_fp(code,mi,Path(m["target_python"]),override_file=m["module_path"])
    atomic_json(out/(label+"_eq.json"),eq)
    require(not eq["incomplete"],"equiv failure")
    print(label,eq["total_triggered_checks"],eq["total_false_positives"],flush=True)
    g=grade_test_suite(code,m,[r.MutantSpec(**v) for v in pool])
    atomic_json(out/(label+"_grade.json"),g)
    print(label,g["sandbox"]["verdict"],g["mutation"]["killed_total"],flush=True)
