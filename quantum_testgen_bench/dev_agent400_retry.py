"""Fail closed before launching a new 400k development run."""
from run_dev_paired import ROOT,read,Path,subprocess,sys,time
import json,requests,shutil

def main():
    from run_exp2_eval import load_env
    env=load_env(Path(__file__).with_name(".env"))
    base=env["OPENAI_BASE_URL"]
    if base!="https://api.chat.csu.edu.cn/v1":
        raise SystemExit("unexpected route")
    url=base+"/models"
    headers={"Authorization":"Bearer "+env["OPENAI_API_KEY"]}
    response=requests.get(url,headers=headers,timeout=12,allow_redirects=False)
    print("CSU models HTTP",response.status_code,flush=True)
    if response.status_code!=200 or "DeepSeek" not in response.text:
        raise SystemExit("route unavailable; no generation started")
    if sys.argv[1:]!=["--live"]:
        return
    src=ROOT/"exp2_dev_agents400_v3_20261217_094900"
    out=ROOT/time.strftime("exp2_dev_agents400_v3_%Y%m%d_%H%M%S")
    out.mkdir()
    for name in ("exp2_manifest.json","exp2_frozen_mutants.json","ENV_LOCK_SUMMARY.json"):
        shutil.copyfile(src/name,out/name)
    print(out,flush=True)
    with (out/"pilot.log").open("x",encoding="utf8") as log:
        result=subprocess.run([sys.executable,"-X","utf8","-u",str(Path(__file__).with_name("run_exp2_eval.py")),
            "--exp2-dir",str(out),"--methods","QSemCov_Full","B5_swe_agent","B6_deepseek_harness",
            "--workers","3","--agent-timeout","1800","--model","DeepSeek"],stdout=log,stderr=subprocess.STDOUT)
    sys.exit(result.returncode)

if __name__=="__main__":
    main()
