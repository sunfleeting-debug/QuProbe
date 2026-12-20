"""Cirq development-only matched R2 experiment and offline merge timing."""
from fair_task import *
from exp2_run_store import require
from token_guard import budget_job
from fair_archive import current
from fair_deadline import supervise
import time
import run_exp2_eval as r
from full_suite_gate import refine
SRC=ROOT/"live400_20261218_213453"/FULL
MI="cirq.qis.channels"
def generate(d,arm):
    m=read(SRC/"inputs/exp2_manifest.json")["quantum_modules"][0]
    state=read(SRC/"runs/BASE"/(MI+".state.json"))
    initial=state["base_meta"]["total_tokens"]
    replay=arm=="reuse"
    arc=Archive(d,uuid.uuid4().hex)
    current.set(arc)
    env={} if replay else r.load_env(r.BENCH_DIR/".env")
    if not replay:
        require(env["OPENAI_BASE_URL"].rstrip("/")=="https://api.chat.csu.edu.cn/v1" and env["OPENAI_MODEL"]=="DeepSeek","config")
    if arm=="old":
        m["dev_save_round1"]=str(d/"shared.json")
    else:
        shared=read(d/"shared.json")
        m.update(dev_replay_round1=shared,dev_diagnostic_focus=True,dev_reuse_merge=replay)
        initial+=sum(shared["tokens"])
    original=r.BudgetedLLMClient.chat
    calls=[]
    def chat(self,msgs,*a,**kw):
        digest=r.sha256_str(json.dumps(msgs,sort_keys=True))
        if replay:
            saved=read(d/"hint_calls.json")[len(calls)]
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
        code,gate=refine(code,MI,Path(m["target_python"]),m["standalone_phase_scopes"],apis=m.get("standalone_phase_apis",[]))
        meta["suite_sha"]=r.sha256_str(code)
        (d/(arm+".py")).write_bytes(code.encode())
        atomic_json(d/(arm+".json"),meta)
        print(arm,len(calls),meta["total_tokens"],len(merges),round(sum(merges),2),flush=True)
def grade(d,arm):
    from exp2_grading import grade_test_suite
    m=read(SRC/"inputs/exp2_manifest.json")["quantum_modules"][0]
    pool=[r.MutantSpec(**x) for x in read(SRC/"inputs/exp2_frozen_mutants.json")[MI]]
    grade=grade_test_suite((d/(arm+".py")).read_text(encoding="utf8"),m,pool)
    atomic_json(d/(arm+"_grade.json"),grade)
    print(arm,grade["sandbox"]["verdict"],grade["mutation"]["killed_total"],flush=True)
if __name__=="__main__":
    if sys.argv[1:]==["--live"]:
        from fair_access import before_live
        before_live()
        d=ROOT/time.strftime("dev_diag_pair_%Y%m%d_%H%M%S")
        d.mkdir()
        print(d,flush=True)
        for arm in ["old","hint","reuse"]:
            t=supervise([sys.executable,"-X","utf8","-u",__file__,str(d),arm],1800)
            atomic_json(d/(arm+"_time.json"),t)
            require(t["status"]=="completed","generation failed")
        for arm in ["old","hint"]:
            grade(d,arm)
    elif len(sys.argv)==3 and sys.argv[2] in ("old","hint","reuse"):
        generate(Path(sys.argv[1]),sys.argv[2])
