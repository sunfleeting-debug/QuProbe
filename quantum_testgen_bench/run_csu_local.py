"""Local CSU Exp2 preset. No arguments performs offline validation only."""
import os
from pathlib import Path
import re
import sys
import yaml

bench = Path(__file__).resolve().parent
workspace = bench.parents[1]
env = dict(line.split("=", 1) for line in (bench / ".env").read_text(encoding="utf-8-sig").splitlines()
           if line.startswith(("OPENAI_MODEL=", "OPENAI_BASE_URL=")))
url, model = env["OPENAI_BASE_URL"].strip(), env["OPENAI_MODEL"].strip()
if url != "https://api.chat.csu.edu.cn/v1" or not re.fullmatch(r"[A-Za-z0-9_.-]+", model):
    raise SystemExit("Check OPENAI_BASE_URL and OPENAI_MODEL")
patch = bench / "dsh_csu_deepseek.patch.yml"
cfg = yaml.safe_load(patch.read_text(encoding="utf8"))
provider = cfg[0]["config"]["providers"]["csu-deepseek"]
if provider["baseURL"] != url:
    raise SystemExit("DSH endpoint mismatch")
provider["models"][0].update(id=model, name=model)
cfg[1]["config"]["model"] = model
print("Local CSU preset:", url, model, "(unverified API model ID)")
if len(sys.argv) == 1:
    raise SystemExit(0)
if sys.argv[1] != "--run" or any(arg.startswith(("--model","--exp2-dir","--runs-dir","--out-dir")) for arg in sys.argv[2:]):
    raise SystemExit("Use --run followed by experiment options; model and directories are preset.")
from run_phase3_baselines import load_env
if not load_env(bench / ".env").get("OPENAI_API_KEY"):
    raise SystemExit("Missing OPENAI_API_KEY")
out = workspace / "exp2_csu" / model
out.mkdir(parents=True, exist_ok=True)
local_patch = out / "dsh_patch.yml"
local_patch.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
os.environ["QPROBE_DSH_PATCH"] = str(local_patch)
import run_exp2_eval
sys.argv = [sys.argv[0], *sys.argv[2:], "--model", model, "--exp2-dir", str(workspace / "exp2_agent_inputs"),
            "--runs-dir", str(out / "runs"), "--out-dir", str(out / "reports")]
run_exp2_eval.main()
