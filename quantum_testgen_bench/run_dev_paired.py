"""Paired CSU development runs from four saved BASE states."""
import json
import sys
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def generate(folder, module, arm, dest, *, backend_focus=None, paired_joint=False, exception_pair=False):
    from run_exp2_eval import run_p3_qsemcov, load_env
    from token_guard import budget_job
    from exp2_run_store import atomic_json, atomic_text
    env = load_env(Path(__file__).with_name(".env"))
    assert env["OPENAI_BASE_URL"] == "https://api.chat.csu.edu.cn/v1"
    mod = next(m for m in read(folder/"exp2_manifest.json")["quantum_modules"] if m["module_import"] == module)
    state = read(folder/"runs_deepseek"/"BASE"/(module+".state.json"))
    mod.update(dev_token_limit=200000, dev_estimator="dsv4_chat_margin_v2",
               dev_saturated_oracle=arm=="enhanced")
    if backend_focus is not None:
        mod.update(target_python=str(ROOT/".venv-dev-jax/Scripts/python.exe"),
                   dev_backend_focus=backend_focus)
    cost = state["base_meta"]["total_tokens"]
    if exception_pair:
        mod.update(dev_estimator="dsv4_chat_margin_v3", dev_token_limit=400000,
                   dev_one_attempt=True, dev_exception_focus=dest.name=="on")
    if paired_joint or exception_pair:
        checkpoint = dest.parent/"round1.json"
        if dest.name=="off":
            mod["dev_save_round1"] = str(checkpoint)
        else:
            shared = read(checkpoint)
            cost += sum(shared["tokens"])
            mod.update(dev_replay_round1=shared, dev_joint_gradient=paired_joint)
    with budget_job(mod, "QSemCov_Full", cost) as guard:
        try:
            code, meta = run_p3_qsemcov(mod, state, env["OPENAI_BASE_URL"], env["OPENAI_API_KEY"], "DeepSeek")
            meta["audit"] = guard.audit(meta["total_tokens"])
            meta["base_hash"] = state["generation_sha256"]
            atomic_text(dest/"suite.py", code)
            atomic_json(dest/"generation.json", meta)
        finally:
            atomic_json(dest/"usage.json", dict(charged=guard.used, observed=guard.observed_total,
                        initial=cost, events=guard.events, violations=guard.violations))


def job(args):
    folder, mod, arm, root = args
    name = mod["module_import"]
    dest = root/name/arm
    dest.mkdir(parents=True)
    print("start", name, arm, flush=True)
    try:
        subprocess.run([sys.executable,"-X","utf8",__file__,str(folder),name,arm,str(dest)],
                       timeout=1800,check=True)
        meta = read(dest/"generation.json")
        print("generated",name,arm,meta["total_tokens"],meta["llm_error_count"] if "llm_error_count" in meta else 0,flush=True)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        (dest/"failure.txt").write_text(type(exc).__name__)
        print("failed", name, arm, type(exc).__name__,flush=True)


if __name__ == "__main__":
    if len(sys.argv)==5:
        generate(Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif sys.argv[1:]==["--live"]:
        root=ROOT/time.strftime("exp2_paired_%Y%m%d_%H%M%S")
        root.mkdir()
        print(root,flush=True)
        jobs=[]
        for folder in [ROOT/"exp2_dev_three",ROOT/"exp2_dev_entropy"]:
            for mod in read(folder/"exp2_manifest.json")["quantum_modules"]:
                arms=["original","enhanced"] if len(jobs)%4==0 else ["enhanced","original"]
                jobs.extend((folder,mod,arm,root) for arm in arms)
        assert len(jobs)==8
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(job,jobs))
