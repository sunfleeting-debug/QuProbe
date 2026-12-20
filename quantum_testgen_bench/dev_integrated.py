from dev_cross_reuse import PLAN,ROOT,FULL,Archive,current,read,atomic_json,require,budget_job,refine,sys,uuid,time,Path,supervise
import subprocess
PLAN=dict(PLAN,cirq="213453")
FLAGS=dict(dev_batch_probe=True,dev_batch_feedback=True,dev_vjp_contract=True,
           dev_diagnostic_focus=True,dev_interior_focus=True,dev_reuse_merge=True)

def inputs(d):
    src=ROOT/("live400_20261218_"+PLAN[d.name])/FULL
    m=read(src/"inputs/exp2_manifest.json")["quantum_modules"][0]
    return src,m,m["module_import"]

def generate(d):
    import run_exp2_eval as r
    src,m,mi=inputs(d)
    t=read(d/"task.json")
    freeze=read(src/"runs/PRE_RUN_FREEZE_SHA256.json")
    require(r.sha256_file(Path(m["module_path"]))==freeze["files"]["target/"+mi],"source drift")
    base=r.store.load_checkpoint(src/"runs","BASE",mi,freeze["freeze_id"])
    state=read(src/"runs/BASE"/(mi+".state.json"))
    require(state["generation_sha256"]==base["sha256"] and all(state[k]==v for k,v in base["base_state"].items()),"base mismatch")
    m.update(FLAGS)
    env=r.load_env(r.BENCH_DIR/".env")
    require(env["OPENAI_BASE_URL"].rstrip("/")=="https://api.chat.csu.edu.cn/v1" and env["OPENAI_MODEL"]=="DeepSeek","config")
    arc=Archive(d,t["trial"])
    current.set(arc)
    with budget_job(m,FULL,state["base_meta"]["total_tokens"]) as g:
        code,meta=r.run_p3_qsemcov(m,state,env["OPENAI_BASE_URL"],env["OPENAI_API_KEY"],"DeepSeek",p3_budget=4)
        meta["audit"]=g.audit(meta["total_tokens"])
        if "standalone_phase_scopes" in m or "standalone_phase_apis" in m:
            code,meta["gate"]=refine(code,mi,Path(m["target_python"]),m.get("standalone_phase_scopes",[]),apis=m.get("standalone_phase_apis",[]))
        meta["suite_sha"]=r.sha256_str(code)
        meta["base_sha"]=base["sha256"]
        (d/"suite.py").write_bytes(code.encode())
        atomic_json(d/"meta.json",meta)
        print(d.name,meta["p3_tokens"],meta["p3_calls_used"],flush=True)

def grade(d):
    import run_exp2_eval as r
    from exp2_grading import grade_test_suite
    src,m,mi=inputs(d)
    code=(d/"suite.py").read_bytes().decode()
    require(r.sha256_str(code)==read(d/"meta.json")["suite_sha"],"suite drift")
    pool=[r.MutantSpec(**x) for x in read(src/"inputs/exp2_frozen_mutants.json")[mi]]
    result=grade_test_suite(code,m,pool)
    atomic_json(d/"grade.json",result)
    print(d.name,result["sandbox"]["verdict"],result["mutation"]["killed_total"],flush=True)

if __name__=="__main__":
    if sys.argv[1:]==["--live"]:
        from fair_access import before_live
        before_live()
        root=ROOT/time.strftime("dev_integrated_%Y%m%d_%H%M%S")
        root.mkdir()
        print(root,flush=True)
        atomic_json(root/"plan.json",dict(modules=PLAN,flags=FLAGS,p3_calls=4,cap_with_base=400000,seconds_after_base=1800))
        for fw in PLAN:
            d=root/fw
            d.mkdir()
            atomic_json(d/"task.json",dict(trial=uuid.uuid4().hex))
        jobs={fw:subprocess.Popen([sys.executable,"-X","utf8","-u",__file__,"guard",str(root/fw)]) for fw in PLAN}
        status={fw:p.wait() for fw,p in jobs.items()}
        atomic_json(root/"status.json",status)
        for fw in PLAN:
            if not status[fw]:
                grade(root/fw)
    elif len(sys.argv)==3:
        d=Path(sys.argv[2])
        if sys.argv[1]=="guard":
            timing=supervise([sys.executable,"-X","utf8","-u",__file__,"generate",str(d)],1800)
            atomic_json(d/"boundary.json",timing)
            sys.exit(int(timing["status"]!="completed"))
        if sys.argv[1]=="generate":
            try: generate(d)
            except Exception as e:
                import traceback
                print(d.name,type(e).__name__,[(Path(x.filename).name,x.lineno) for x in traceback.extract_tb(e.__traceback__)])
                sys.exit(1)
