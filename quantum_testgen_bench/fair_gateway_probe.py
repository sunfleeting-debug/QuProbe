"""One small streaming request through the same CSU relay as B5/B6."""
import sys,json,time,uuid
from pathlib import Path
import requests
from agent_relay import relay,provider,usage_for
from fair_archive import Archive,current,usage
from exp2_run_store import atomic_json,require
from token_guard import budget_job
from run_exp2_eval import load_env,BENCH_DIR

def probe():
    env=load_env(BENCH_DIR/'.env')
    model=env["OPENAI_MODEL"]
    require(model=="DeepSeek","unexpected alias")
    send=provider(env["OPENAI_BASE_URL"],env["OPENAI_API_KEY"])
    folder=Path(__file__).resolve().parents[2]/time.strftime("gateway_probe_%Y%m%d_%H%M%S")
    folder.mkdir()
    print(folder,flush=True)
    arc=Archive(folder,uuid.uuid4().hex)
    tok=current.set(arc)
    try:
        with budget_job(dict(dev_token_limit=2048,dev_estimator="dsv4_chat_margin_v3"),"B6_deepseek_harness",relayed=True) as g:
            with relay(g,model,send,journal=folder/"relay.json") as (port,ticket),requests.Session() as s:
                s.trust_env=False
                resp=s.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                    headers={"Authorization":"Bearer "+ticket},timeout=200,
                    json=dict(model=model,stream=True,temperature=0,max_tokens=64,
                              messages=[dict(role="user",content="Reply only OK.")]))
            require(resp.status_code==200,"relay failed")
            rows=[json.loads(x[5:]) for x in resp.content.splitlines() if x.startswith(b"data:") and x[5:].strip()!=b"[DONE]"]
            u=usage_for(resp.content,True)
            models=sorted({x["model"] for x in rows if x.get("model")})
            result=dict(alias=model,returned=models,version_confirmed=models==[env["REQUESTED_MODEL_VERSION"]],
                        fingerprint_present=any(x.get("system_fingerprint") for x in rows),
                        audit=g.audit(u["total_tokens"]),ledger=usage(arc))
            atomic_json(folder/"result.json",result)
            print(models,result["version_confirmed"],result["fingerprint_present"],g.used)
    except Exception as e:
        print(type(e).__name__,usage(arc)["status"])
        raise SystemExit(1)
    finally:
        current.reset(tok)
if __name__=="__main__" and sys.argv[1:]==["--live"]:
    from fair_access import before_live
    before_live()
    probe()
