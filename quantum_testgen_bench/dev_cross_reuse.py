"""Matched full enhancement replays for development only."""
from fair_task import *
from exp2_run_store import require
from token_guard import budget_job
from fair_archive import current
from exception_focus import diagnostic_hint
import time
from full_suite_gate import refine
PLAN={"qiskit":"211343","qutip":"212312","pennylane":"214758"}

def generate(d,arm):
    import run_exp2_eval as r
    src=ROOT/("live400_20261218_"+PLAN[d.name])/FULL
    m=read(src/"inputs/exp2_manifest.json")["quantum_modules"][0]
    mi=m["module_import"]
    state=read(src/"runs/BASE"/(mi+".state.json"))
    initial=state["base_meta"]["total_tokens"]
    source=Path(m["module_path"]).read_text(encoding="utf8")
    require(not diagnostic_hint(source,set(range(len(source.splitlines())+1))),"unexpected diagnostic")
    require(r.sha256_file(Path(m["module_path"]))==read(src/"runs/PRE_RUN_FREEZE_SHA256.json")["files"]["target/"+mi],"target drift")
    replay=arm!="live"
    m.update(dev_diagnostic_focus=arm!="old",dev_reuse_merge=arm!="old")
    current.set(Archive(d,uuid.uuid4().hex))
    env={} if replay else r.load_env(r.BENCH_DIR/".env")
    if not replay:
        require(env["OPENAI_BASE_URL"].rstrip("/")== "https://api.chat.csu.edu.cn/v1" and env["OPENAI_MODEL"]=="DeepSeek","config")
    original=r.BudgetedLLMClient.chat
    calls=[]
    def chat(self,msgs,*a,**kw):
        digest=r.sha256_str(json.dumps(msgs,sort_keys=True))
        if replay:
            saved=read(d/"live_calls.json")[len(calls)]
            self.calls_used+=1
            result=saved["reply"]
        else:
            result=original(self,msgs,*a,**kw)
        calls.append(dict(prompt_sha=digest,reply=result))
        atomic_json(d/(arm+"_calls.json"),calls)
        return result
    r.BudgetedLLMClient.chat=chat
    merges=[]
    orig_merge=r._strict_merge
    def merge(*args):
        start=time.perf_counter()
        s=orig_merge(*args)
        merges.append(time.perf_counter()-start)
        return s
    r._strict_merge=merge
    with budget_job(m,FULL,initial) as g:
        code,meta=r.run_p3_qsemcov(m,state,env.get("OPENAI_BASE_URL",""),env.get("OPENAI_API_KEY",""),"DeepSeek",p3_budget=4)
        if not replay:
            meta["audit"]=g.audit(meta["total_tokens"])
        meta["merge_seconds"]=merges
        meta["offline_replay"]=replay
        if "standalone_phase_scopes" in m or "standalone_phase_apis" in m:
            code,gate=refine(code,mi,Path(m["target_python"]),m.get("standalone_phase_scopes",[]),apis=m.get("standalone_phase_apis",[]))
        meta["suite_sha"]=r.sha256_str(code)
        (d/(arm+".py")).write_bytes(code.encode())
        atomic_json(d/(arm+".json"),meta)
        print(d.name,arm,len(calls),meta["p3_tokens"],len(merges),meta["p3_wall_sec"],flush=True)

def grade(d):
    import run_exp2_eval as r
    from exp2_grading import grade_test_suite
    src=ROOT/("live400_20261218_"+PLAN[d.name])/FULL
    m=read(src/"inputs/exp2_manifest.json")["quantum_modules"][0]
    pool=[r.MutantSpec(**x) for x in read(src/"inputs/exp2_frozen_mutants.json")[m["module_import"]]]
    for arm in ["live","old","new"]:
        data=(d/(arm+".py")).read_bytes()
        if any(data==(d/(a+".py")).read_bytes() and (d/(a+"_grade.json")).exists() for a in ["live","old","new"]):
            continue
        result=grade_test_suite(data.decode(),m,pool)
        atomic_json(d/(arm+"_grade.json"),result)
        print(d.name,arm,result["sandbox"]["verdict"],result["mutation"]["killed_total"],flush=True)
def run(d,arm):
    t=supervise([sys.executable,"-X","utf8","-u",__file__,str(d),arm],1800)
    atomic_json(d/(arm+"_time.json"),t)
    require(t["status"]=="completed","worker incomplete")

if __name__=="__main__":
    if sys.argv[1:]==["--live"]:
        from fair_access import before_live
        root=ROOT/time.strftime("dev_reuse_%Y%m%d_%H%M%S")
        root.mkdir()
        print(root,flush=True)
        for fw in PLAN:
            before_live()
            (root/fw).mkdir()
            run(root/fw,"live")
        for i,fw in enumerate(PLAN):
            for arm in (["old","new"] if i%2==0 else ["new","old"]):
                run(root/fw,arm)
        for fw in PLAN:
            grade(root/fw)
    elif len(sys.argv)==3 and sys.argv[2] in ("live","new","old"):
        generate(Path(sys.argv[1]),sys.argv[2])
