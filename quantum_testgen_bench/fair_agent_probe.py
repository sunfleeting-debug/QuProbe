"""Small live development probe, never writes to main runs."""
from fair_task import *
from fair_archive import current
from token_guard import budget_job
from agent_relay import relay,provider,SuiteSnapshots
from exp2_run_store import require

def probe(folder):
    import run_exp2_eval as r
    t=read(folder/"task.json")
    arm=t["method"]
    m=read(ROOT/"exp2_dev400_qiskit_20261217_141650"/"exp2_manifest.json")["quantum_modules"][0]
    mi=m["module_import"]
    require(mi=="qiskit.quantum_info.states.measures" and arm in (DSH,SWE),"invalid pilot")
    image=m["docker_image" if arm==DSH else "swe_docker_image"]
    pinned=read(ROOT/"fair_preflight_20261218_143659"/"candidate/local_image_ids.json")
    require(subprocess.check_output(["docker","image","inspect",image,"--format","{{.Id}}"],text=True).strip()==pinned[image],"image mismatch")
    env=r.load_env(r.BENCH_DIR/".env")
    model=env["OPENAI_MODEL"]
    require(model=="DeepSeek","unexpected alias")
    send=provider(env["OPENAI_BASE_URL"],env["OPENAI_API_KEY"])
    arc=Archive(folder,t["trial"])
    snaps=SuiteSnapshots(arc)
    current.set(arc)
    src=Path(m["module_path"]).read_text(encoding="utf8")
    with budget_job(dict(dev_token_limit=12000,dev_estimator="dsv4_chat_margin_v3"),arm,relayed=True) as guard:
        with relay(guard,model,send,snaps,folder/"relay.json") as (port,ticket):
            if arm==DSH:
                code,meta=r.run_B6_deepseek_harness(src,mi,image,ticket,timeout_sec=120,relay_port=port,relay_model=model,snapshots=snaps)
            else:
                code,meta=r.run_B5_swe_agent(src,mi,image,f"http://127.0.0.1:{port}/v1",ticket,model,timeout_sec=120,snapshots=snaps)
        ledger=usage(arc)
        result=dict(method=arm,module=mi,ledger=ledger,audit=guard.audit(ledger["total_tokens"]),
                    calls=sum(e["status"]=="charged" for e in guard.events),delivered=bool(code.strip()),snapshots=len(snaps.records))
        atomic_json(folder/"pilot.json",result)

if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--worker":
        try:
            probe(Path(sys.argv[2]))
        except Exception as e:
            print(type(e).__name__)
            sys.exit(1)
    elif sys.argv[1:]==["--live"]:
        from fair_access import before_live
        before_live()
        for arm in (DSH,SWE):
            t=dict(trial=uuid.uuid4().hex,method=arm,seconds=165)
            folder=ROOT/("agent_probe_"+t["trial"])
            folder.mkdir()
            print(arm,folder,flush=True)
            atomic_json(folder/"task.json",t)
            timing=run_guarded(t,folder,[sys.executable,"-X","utf8",__file__,"--worker",str(folder)])
            print(timing,usage(Archive(folder,t["trial"])),flush=True)
            if timing["status"]!="completed" or usage(Archive(folder,t["trial"]))["status"]!="settled":
                sys.exit(1)
