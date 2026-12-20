"""Single task supervisor. Offline replay never loads gateway configuration."""
import json, sys, uuid, subprocess
from pathlib import Path
from fair_deadline import supervise, cleanup_container, cleanup_swe
from fair_archive import Archive, current, usage
from exp2_run_store import atomic_json

ROOT = Path(__file__).resolve().parents[2]
FULL = "QSemCov_Full"
SWE = "B5_swe_agent"
DSH = "B6_deepseek_harness"

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def worker(folder, score):
    import run_exp2_eval as r
    task = read(folder/"task.json")
    method, mi = task["method"], task["module"]
    src = ROOT/task["source"]
    runs = folder/"runs"
    mod = next(m for m in read(src/"exp2_manifest.json")["quantum_modules"] if m["module_import"]==mi)
    mutants = [r.MutantSpec(**m) for m in read(src/"exp2_frozen_mutants.json")[mi]]
    replay = task["replay"]
    if replay:
        model, url, key = "OFFLINE_REPLAY", "", ""
    else:
        raise RuntimeError("live mode disabled until deadline recovery validation")
    if score:
        r.store.require(read(folder/"timing.json")["status"]=="completed","no eligible generation")
    r.write_pre_run_freeze(src,runs,model,8,4,task["seconds"],create=not score)
    if not score:
        def blocked(*a,**kw):
            raise AssertionError("external scoring during generation")
        r._grade_checkpoint = blocked
        if replay:
            def archived(arm):
                return read(r.store.path_for(src/"runs_deepseek",arm,mi,".generated.json"))
            def base(*args):
                entry = archived("BASE")
                return entry["codes"]["BASE"], dict(total_tokens=0,api_calls=0,gen_wall_sec=0), entry["base_state"]
            def enhance(mod,state,*args,**kw):
                old = read(r.store.path_for(src/"runs_deepseek","BASE",mi,".json"))
                r.store.require(state["base_cov_pct"]==old["sandbox"]["valid_line_coverage_pct"],"coverage drift")
                return archived(FULL)["codes"][FULL],dict(total_tokens=0,api_calls=0,gen_wall_sec=0)
            r._generate_base, r.run_p3_qsemcov = base, enhance
    archive=Archive(folder,task["trial"]) if not score else None
    token=current.set(archive)
    try:
        r.run_one_exp2(method,mod,mutants,runs,url,key,model,agent_timeout=task["seconds"],
                       generation_only=not score,regrade_only=score,fair_archive=archive)
    finally:
        current.reset(token)
    if score:
        freeze = read(runs/r.store.FREEZE)
        r._load_completed(runs,method,mod,[r.asdict(m) for m in mutants],freeze["freeze_id"])

def run_guarded(task,folder,cmd):
    method=task.get("method")
    trial=task["trial"]
    try:
        timing=supervise(cmd,task["seconds"])
        atomic_json(folder/"boundary.json",timing)
    finally:
        if method==DSH:
            cleanup_container("quprobe-fair-"+trial)
        elif method==SWE:
            cleanup_swe(trial)
    if method in (FULL,DSH,SWE) and timing["status"]=="timeout":
        row=Archive(folder,trial).recover(timing["start_ns"],timing["deadline_ns"])
        atomic_json(folder/"recovery.json",dict(candidate=row,usage=usage(Archive(folder,trial)),eligible_for_score=False))
    return timing

def launch(task):
    task=dict(task,trial=uuid.uuid4().hex)
    folder=ROOT/("fair_replay_"+uuid.uuid4().hex[:12])
    folder.mkdir()
    (folder/"runs").mkdir()
    (folder/"task.json").write_text(json.dumps(task),encoding="utf8")
    print(folder,flush=True)
    cmd=[sys.executable,"-X","utf8","-u",str(Path(__file__).resolve()),str(folder)]
    timing=run_guarded(task, folder, cmd+["generate"])
    print(timing,flush=True)
    (folder/"timing.json").write_text(json.dumps(timing),encoding="utf8")
    if timing["status"]=="completed":
        subprocess.run(cmd+["score"],check=True)
    else:
        raise RuntimeError(timing['status'])
    return folder

if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[2] in ("generate","score"):
        worker(Path(sys.argv[1]),sys.argv[2]=="score")
    elif sys.argv[1:]==["--replay"]:
        launch(dict(method=FULL,module="qiskit.quantum_info.states.measures",
                    source="exp2_dev400_qiskit_20261217_141650",seconds=1800,replay=True))
    else:
        raise SystemExit("use --replay")
