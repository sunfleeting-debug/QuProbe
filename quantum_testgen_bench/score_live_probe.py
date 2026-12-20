"""Verify an isolated live development run and score without gateway access."""
import sys
from fair_task import ROOT,read,FULL,Archive,usage
import run_exp2_eval as r
from exp2_run_store import require,atomic_json

def score(folder):
    task=read(folder/"task.json")
    timing=read(folder/"boundary.json")
    require(timing["status"]=="completed" and timing["elapsed"]<task["seconds"],"ineligible trial")
    src,runs=folder/"inputs",folder/"runs"
    m=read(src/"exp2_manifest.json")["quantum_modules"][0]
    mi=m["module_import"]
    raw=read(src/"exp2_frozen_mutants.json")[mi]
    pool=[r.MutantSpec(**item) for item in raw]
    arm=task["method"]
    pilot=read(folder/"pilot.json")
    ledger=usage(Archive(folder,task["trial"]))
    require(ledger==pilot["ledger"] and ledger["status"]=="settled" and
            ledger["total_tokens"]<=m["dev_token_limit"],"unverified tokens")
    freeze=r.write_pre_run_freeze(src,runs,"DeepSeek",8,4,task["seconds"],create=False)
    r.run_one_exp2(arm,m,pool,runs,"","","DeepSeek",agent_timeout=task["seconds"],regrade_only=True)
    scores={}
    for method in (["BASE",arm] if arm==FULL else [arm]):
        rec=r._load_completed(runs,method,m,raw,freeze["freeze_id"])[method]
        meta=rec["gen_meta"]
        if method==arm:
            require(meta["total_tokens"]==ledger["total_tokens"],"usage mismatch")
        mut=rec["mutation"]
        scores[method]=dict(tokens=meta["total_tokens"],calls=meta["api_calls"],
            stopped=meta["budget_audit"]["stopped"],verdict=rec["sandbox"]["verdict"],
            passed=rec["testcase_stats"]["passed"],line=rec["sandbox"]["valid_line_coverage_pct"],
            detected=[mut["killed_total"],mut["total_fixed_mutants"]],
            quantum=[mut["quantum_killed"],mut["quantum_fixed_mutants"]],
            eq_checks=rec["equiv_fp"]["total_triggered_checks"])
    print(scores)
    atomic_json(folder/"diagnostic_scores.json",scores)

if __name__=="__main__":
    score(ROOT/sys.argv[1])
