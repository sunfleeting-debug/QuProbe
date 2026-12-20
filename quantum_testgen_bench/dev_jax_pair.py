"""Paired development check with fixed archived BASE and optional second-round hint."""
import csv
import json
import subprocess
import sys
import time
from run_dev_paired import ROOT, read, generate, Path, ThreadPoolExecutor

folder = ROOT / "exp2_dev_three"
module = "pennylane.math.fidelity"
python = ROOT / ".venv-dev-jax/Scripts/python.exe"
arms = ("off", "on")


def score(dest):
    from exp2_grading import grade_test_suite
    from quantum_mutator import MutantSpec
    mod = next(m for m in read(folder/"exp2_manifest.json")["quantum_modules"]
               if m["module_import"] == module)
    mod["target_python"] = str(python)
    pool = [MutantSpec(**x) for x in read(folder/"exp2_frozen_mutants.json")[module]]
    result = grade_test_suite((dest/"suite.py").read_text(encoding="utf8"), mod, pool)
    (dest/"score.json").write_text(json.dumps(result, default=list), encoding="utf8")


def run(dest):
    dest.mkdir()
    subprocess.run([sys.executable, "-X", "utf8", __file__, "--worker", str(dest)],
                   check=True, timeout=1800)
    meta = read(dest/"generation.json")
    print(dest.name, meta["total_tokens"], meta["llm_error_count"], flush=True)
    if meta["llm_error_count"]:
        raise ValueError("model error, inspect ledger")
    score(dest)


def summarize(root):
    rows = []
    for arm in arms:
        dest = root/arm
        meta, usage, grade = [read(dest/(k+".json")) for k in ("generation","usage","score")]
        sb, mut = grade["sandbox"], grade["mutation"]
        assert usage["observed"] == usage["charged"] == meta["total_tokens"] <= 200000
        assert not usage["violations"]
        rows.append(dict(arm=arm, base=meta["base_hash"], hint=any(x.get("backend_hint") for x in meta["qsemcov_logs"]),
                         calls=meta["p3_calls_used"], tokens=usage["observed"], new=usage["observed"]-usage["initial"],
                         verdict=sb["verdict"], LC=sb["valid_line_coverage_pct"], BC=sb["valid_branch_coverage_pct"],
                         line157=157 in sb["executed_lines"], detected=mut["killed_total"],
                         quantum=mut["quantum_killed"], timeouts=mut["killed_timeout_count"]))
        print(rows[-1])
    assert rows[0]["base"] == rows[1]["base"]
    with (root/"summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resume_scoring(root):
    """Only score completed generations, without contacting a model."""
    for arm in arms:
        dest = root/arm
        meta = read(dest/"generation.json")
        usage = read(dest/"usage.json")
        if meta["llm_error_count"] or usage["violations"] or not (dest/"suite.py").is_file():
            raise ValueError(f"Check generation and usage for {arm}")
    for arm in arms:
        if not (root/arm/"score.json").exists():
            score(root/arm)
    summarize(root)


if __name__ == "__main__":
    if sys.argv[1:] == ["--live"]:
        root = ROOT/time.strftime("jax_pair_%Y%m%d_%H%M%S")
        root.mkdir()
        print(root, flush=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run, [root/a for a in arms]))
        summarize(root)
    elif len(sys.argv)==3 and sys.argv[1]=="--resume-scoring":
        resume_scoring(Path(sys.argv[2]).resolve())
    elif len(sys.argv)==3 and sys.argv[1]=="--worker":
        dest = Path(sys.argv[2])
        assert dest.name in arms
        generate(folder, module, "enhanced", dest, backend_focus=dest.name=="on")
