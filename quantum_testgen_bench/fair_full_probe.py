from fair_task import *
from fair_archive import current
from exp2_run_store import require
import shutil

def worker(folder):
    import run_exp2_eval as r
    t=read(folder/"task.json")
    src=folder/"inputs"
    runs=folder/"runs"
    m=read(src/"exp2_manifest.json")["quantum_modules"][0]
    mi=m["module_import"]
    env=r.load_env(r.BENCH_DIR/".env")
    model,url,key=env["OPENAI_MODEL"],env["OPENAI_BASE_URL"],env["OPENAI_API_KEY"]
    require(model=="DeepSeek" and url.rstrip("/")=="https://api.chat.csu.edu.cn/v1" and key,"config")
    require(mi=="qiskit.quantum_info.states.measures" and m["dev_token_limit"]==12000,"pilot only")
    arc=Archive(folder,t["trial"])
    current.set(arc)
    pool=[r.MutantSpec(**x) for x in read(src/"exp2_frozen_mutants.json")[mi]]
    r.write_pre_run_freeze(src,runs,model,8,4,t["seconds"],endpoint_hash=r.sha256_str(url))
    r.run_one_exp2(FULL,m,pool,runs,url,key,model,agent_timeout=t["seconds"],generation_only=True,fair_archive=arc)
    entry=read(r.store.path_for(runs,FULL,mi,".generated.json"))
    meta=entry["gen_meta"]
    require(meta["total_tokens"]==usage(arc)["total_tokens"],"usage mismatch")
    atomic_json(folder/"pilot.json",dict(method=FULL,ledger=usage(arc),delivered=bool(entry["codes"][FULL].strip()),
                audit=meta["budget_audit"],base=meta["base_tokens"],p3=meta["p3_tokens"],calls=meta["api_calls"]))

if __name__=="__main__":
    if sys.argv[1:]==["--live"]:
        from fair_access import before_live
        before_live()
        t=dict(trial=uuid.uuid4().hex,method=FULL,seconds=165)
        folder=ROOT/("full_probe_"+t["trial"])
        folder.mkdir()
        print(folder,flush=True)
        atomic_json(folder/"task.json",t)
        (folder/"runs").mkdir()
        src=ROOT/"exp2_dev400_qiskit_20261217_141650"
        m=read(src/"exp2_manifest.json")
        m["quantum_modules"][0]["dev_token_limit"]=12000
        atomic_json(folder/"inputs"/"exp2_manifest.json",m)
        for f in ["exp2_frozen_mutants.json","ENV_LOCK_SUMMARY.json"]:
            shutil.copyfile(src/f,folder/"inputs"/f)
        timing=run_guarded(t,folder,[sys.executable,"-X","utf8",__file__,"--worker",str(folder)])
        print(timing,usage(Archive(folder,t["trial"])))
        require(timing["status"]=="completed","pilot incomplete")
    elif len(sys.argv)==3 and sys.argv[1]=="--worker":
        try:
            worker(Path(sys.argv[2]))
        except Exception as e:
            import traceback
            print(type(e).__name__,[(Path(x.filename).name,x.lineno) for x in traceback.extract_tb(e.__traceback__)])
            sys.exit(1)
