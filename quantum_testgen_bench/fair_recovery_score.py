"""Separate diagnostic scores for interrupted trials. Never populate primary records."""
from fair_task import Archive,read,ROOT,FULL,atomic_json
from fair_archive import usage
from exp2_run_store import require
from pathlib import Path
import uuid,time

def score(folder):
    import run_exp2_eval as r
    task=read(folder/"task.json")
    t=read(folder/"boundary.json")
    require(t["status"]=="timeout","expected interruption")
    arc=Archive(folder,task["trial"])
    row=arc.recover(t["start_ns"],t["deadline_ns"])
    record=read(folder/"recovery.json")
    budget=usage(arc)
    require(record["candidate"]==row and record["usage"]==budget,"recovery drift")
    require(budget["status"]=="settled" and 0<=budget["total_tokens"]<=budget["limit"],"unresolved usage")
    src=ROOT/task["source"]
    mi,arm=task["module"],task["method"]
    mod=next(m for m in read(src/"exp2_manifest.json")["quantum_modules"] if m["module_import"]==mi)
    require(mod["dev_token_limit"]==budget["limit"],"limit mismatch")
    pool=read(src/"exp2_frozen_mutants.json")[mi]
    dest=folder/"diagnostic_only"
    dest.mkdir()
    meta=dict(total_tokens=budget["total_tokens"],timeout=True,diagnostic_only=True)
    entry=r.store.checkpoint(dest,arm,mi,{arm:row["code"] if row else ""},meta,
                             r.store.digest([task,t,record,mod,pool]))
    return r._grade_checkpoint(dest,entry,arm,mod,pool)

if __name__=="__main__":
    import sys
    from fair_task import run_guarded
    if len(sys.argv)==2:
        from token_guard import budget_job
        from fair_archive import current,save_full
        folder=Path(sys.argv[1])
        task=read(folder/"task.json")
        current.set(Archive(folder,task["trial"]))
        with budget_job({"dev_token_limit":400000},FULL) as g:
            save_full(code=Path(ROOT/task["source"]/"runs_deepseek"/FULL/(task["module"]+".py")).read_text(encoding="utf8"))
            time.sleep(60)
    else:
        task=dict(trial=uuid.uuid4().hex,method=FULL,seconds=5,replay=True,
                  source="exp2_dev400_qiskit_20261217_141650",module="qiskit.quantum_info.states.measures")
        folder=ROOT/("timeout_replay_"+task["trial"])
        folder.mkdir()
        print(folder,flush=True)
        atomic_json(folder/"task.json",task)
        run_guarded(task,folder,[sys.executable,__file__,str(folder)])
        rec=score(folder)
        old=read(ROOT/task["source"]/"runs_deepseek"/FULL/(task["module"]+".json"))
        for key in ["suite_sha256","mutation","passing_only_mutation","testcase_stats"]:
            require(rec[key]==old[key],key)
        print("matched",rec["mutation"]["killed_total"])
