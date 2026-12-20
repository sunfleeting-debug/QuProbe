"""Read-only CSU access check. Never log credentials or server response bodies."""
from pathlib import Path
import requests

BASE="https://api.chat.csu.edu.cn/v1"

def check(env):
    url=env.get("OPENAI_BASE_URL","").rstrip("/")
    key=env.get("OPENAI_API_KEY")
    if url!=BASE or not key or env.get("OPENAI_MODEL")!="DeepSeek":
        return dict(status="configuration")
    try:
        with requests.Session() as session:
            session.trust_env=False
            resp=session.get(BASE+"/models",headers={"Authorization":"Bearer "+key},
                             timeout=(5,10),allow_redirects=False)
            media=resp.headers.get("Content-Type","").split(";")[0].strip().lower()
            status=resp.status_code
            if media=="text/html" or 300<=status<400 or status in (401,403,429) or status>=500:
                return dict(status="blocked",http=status,html=media=="text/html")
            return dict(status="reachable" if status==200 else "inconclusive",http=status)
    except requests.RequestException as exc:
        return dict(status="network_error",error=type(exc).__name__)

def before_live():
    from run_exp2_eval import load_env,BENCH_DIR
    result=check(load_env(BENCH_DIR/".env"))
    print("CSU preflight",result,flush=True)
    if result["status"] not in ("reachable","inconclusive"):
        raise SystemExit(2)

if __name__=="__main__":
    before_live()
