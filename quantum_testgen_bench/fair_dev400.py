"""One live development comparison. Three isolated generation jobs, then offline scores."""
from fair_task import ROOT,read,Archive,usage,current,FULL,DSH,SWE,run_guarded
from exp2_run_store import require,atomic_json
from pathlib import Path
import uuid,sys,subprocess,shutil,time
ARMS=(FULL,DSH,SWE)
MI="qiskit.quantum_info.states.measures"
HERE=Path(__file__).resolve()
def invoke(mode,folder):
    return [sys.executable,"-X","utf8","-u",str(HERE),mode,str(folder)]
def generate(folder):
    import run_exp2_eval as r
    task=read(folder/"task.json")
    arm=task["method"]
    src=folder/"inputs"
    runs=folder/"runs"
    m=read(src/"exp2_manifest.json")["quantum_modules"][0]
    MI=task["module"]
    require(MI in [v[0] for v in PLAN.values()] and arm in ARMS and m["module_import"]==MI and m["dev_token_limit"]==400000 and
            m["dev_estimator"]=="dsv4_chat_margin_v3" and task["seconds"]==1800,"unexpected plan")
    pool=[r.MutantSpec(**item) for item in read(src/"exp2_frozen_mutants.json")[MI]]
    env=r.load_env(r.BENCH_DIR/".env")
    model,url,key=env["OPENAI_MODEL"],env["OPENAI_BASE_URL"],env["OPENAI_API_KEY"]
    require(model=="DeepSeek" and url.rstrip("/")=="https://api.chat.csu.edu.cn/v1" and key,"config")
    archive=Archive(folder,task["trial"])
    current.set(archive)
    r.write_pre_run_freeze(src,runs,model,8,4,1800,endpoint_hash=r.sha256_str(url))
    r.run_one_exp2(arm,m,pool,runs,url,key,model,agent_timeout=1800,generation_only=True,fair_archive=archive)
    entry=read(r.store.path_for(runs,arm,MI,".generated.json"))
    ledger=usage(archive)
    require(ledger["total_tokens"]==entry["gen_meta"]["total_tokens"],"usage mismatch")
    atomic_json(folder/"pilot.json",dict(ledger=ledger,delivered=bool(entry["codes"][arm].strip())))
PLAN={
 "qiskit":(MI,"exp2_dev400_qiskit_20261217_141650","qiskit"),
 "qutip":("qutip.entropy","exp2_dev_agents400_v3_20261217_133313","qutip-plot"),
 "cirq":("cirq.qis.channels","exp2_dev400_cirq_20261217_141823","cirq-ag"),
 "pennylane":("pennylane.math.fidelity","exp2_dev400_pennylane_20261217_142548","pennylane-plot")}
def main(fw="qiskit"):
    from fair_preflight import check,ThreadPoolExecutor

    from fair_access import before_live
    before_live()
    mi,name,image=PLAN[fw]
    src=ROOT/name
    manifest=read(src/"exp2_manifest.json")
    m,=manifest["quantum_modules"]
    require(m["module_import"]==mi and m["framework"]==fw,"wrong module")
    pool=read(src/"exp2_frozen_mutants.json")[mi]
    require(len(pool)==len({x["mutant_id"] for x in pool}) and sum(x["family"]=="QUANTUM" for x in pool)==m["frozen_mutants_quantum"],"pool")
    m.update(docker_image="quprobe-local/"+image+":agents",swe_docker_image="quprobe-local/"+image+":swe")
    with ThreadPoolExecutor(3) as executor:
        checks=list(executor.map(check,[(fw,t,[m]) for t in ("local","agents","swe")]))
    require(all(x["modules"]==checks[0]["modules"] for x in checks) and "sha" in checks[0]["modules"][mi],"environment mismatch")
    pins=read(ROOT/"fair_preflight_20261218_143659/candidate/local_image_ids.json")
    for tag in (m["docker_image"],m["swe_docker_image"]):
        require(subprocess.check_output(["docker","image","inspect",tag,"--format","{{.Id}}"],text=True).strip()==pins[tag],"image drift")
    d=ROOT/time.strftime("live400_%Y%m%d_%H%M%S")
    d.mkdir()
    print(d,flush=True)
    atomic_json(d/"environment.json",checks)
    for arm in ARMS:
        f=d/arm
        (f/"inputs").mkdir(parents=True)
        (f/"runs").mkdir()
        atomic_json(f/"inputs"/"exp2_manifest.json",manifest)
        for name in ["exp2_frozen_mutants.json","ENV_LOCK_SUMMARY.json"]:
            shutil.copyfile(src/name,f/"inputs"/name)
        atomic_json(f/"task.json",dict(method=arm,module=mi,trial=uuid.uuid4().hex,seconds=1800))
    jobs={a:subprocess.Popen(invoke("guard",d/a)) for a in ARMS}
    statuses={a:p.wait() for a,p in jobs.items()}
    atomic_json(d/"generation_status.json",statuses)
    for a in ARMS:
        if statuses[a]==0:
            rc=subprocess.run([sys.executable,"-X","utf8","score_live_probe.py",str(d/a)]).returncode
            print(a,"score return",rc,flush=True)
            statuses[a]=rc
    atomic_json(d/"final_status.json",statuses)
    sys.exit(int(any(statuses.values())))
if __name__=="__main__":
    if sys.argv[1:]==["--live"]:
        main()
    elif len(sys.argv)==3 and sys.argv[1]=="--live":
        main(sys.argv[2])
    elif len(sys.argv)==3:
        f=Path(sys.argv[2])
        if sys.argv[1]=="guard":
            t=read(f/"task.json")
            outcome=run_guarded(t,f,invoke("generate",f))
            print(t["method"],outcome,flush=True)
            sys.exit(int(outcome["status"]!="completed"))
        if sys.argv[1]=="generate":
            try:
                generate(f)
            except Exception as e:
                import traceback
                print(type(e).__name__,[(Path(x.filename).name,x.lineno) for x in traceback.extract_tb(e.__traceback__)])
                sys.exit(1)
