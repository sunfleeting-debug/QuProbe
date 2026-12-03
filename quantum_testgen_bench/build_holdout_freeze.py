"""Build deterministic, zero-overlap Clean-Room Holdout Benchmark (20 Quantum + 10 Classical)
and Offline Frozen Shared Mutant Pool (covered_lines=None, up to 20 mutants/module).

Strict Anti-Overfitting Guarantees:
  1. Mechanically excludes all 10 Quantum + 10 Classical Dev/Pilot modules from Phase 3/4.
  2. Stratified deterministic selection (seed=2026) purely from CSV metadata & AST mutant count
     (ZERO inspection of holdout source code or logs).
  3. Generates ONE fixed, shared mutant pool per module BEFORE any test generation runs,
     so every method is evaluated on the EXACT SAME exam paper (same denominator).
"""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "quantum_testgen_bench"
sys.path.insert(0, str(BENCH_DIR))

from quantum_mutator import generate_mutants
from sandbox_runner import run_test_in_sandbox, get_target_module_structure

DEV_MANIFEST = BENCH_DIR / "pilot_outputs" / "phase3_paired_10v10_b15" / "paired_manifest.json"
OUT_DIR = BENCH_DIR / "cleanroom_holdout_v1"

# Mechanical pure-Python stdlib exclusion list: modules either shadowed by C accelerators,
# already imported by Python/pytest startup (causing >0% noop coverage), or mutating interpreter state.
STDLIB_OVERLAY_UNSAFE = {
    "heapq", "json.decoder", "json.encoder", "json.scanner", "zipimport", "fnmatch",
    "posixpath", "ntpath", "genericpath", "stat", "os", "sys", "re", "ast", "inspect",
    "importlib", "types", "warnings", "linecache", "tokenize", "token", "traceback",
    "functools", "itertools", "collections", "typing", "abc", "copyreg", "codecs",
    "io", "pathlib", "tempfile", "subprocess", "threading", "shutil", "glob",
    # Pytest/interpreter-preloaded stdlib modules verified to trigger >0% noop coverage or mutate sys.path:
    "shlex", "uuid", "random", "pprint", "site", "difflib", "textwrap", "csv",
}

# Supplementary pure-Python stdlib modules (used alongside track_c_30 when pytest-preloaded entries are excluded)
EXTRA_CLEAN_STDLIB_POOL = [
    "getopt", "netrc", "tabnanny", "email.utils", "email.header", "wave", "fractions",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def is_clean_pure_python_stdlib(mod_import: str, abs_path: Path) -> bool:
    if mod_import in STDLIB_OVERLAY_UNSAFE or mod_import.split(".")[0] in ("json", "fnmatch", "importlib"):
        return False
    if not abs_path.exists():
        return False
    txt = abs_path.read_text(encoding="utf-8", errors="ignore")
    # Mechanically reject modules that overwrite pure-Python symbols with `from _xxx import *`
    if "from _" in txt and " import *" in txt:
        return False
    try:
        importlib.import_module(mod_import)
        return True
    except Exception:
        return False


def stratified_pick(items: list[dict], k: int, key_fn, seed: int) -> list[dict]:
    """Deterministic stratified sampling across complexity quantiles."""
    if len(items) <= k:
        return list(items)
    ordered = sorted(items, key=key_fn)
    rng = random.Random(seed)
    n = len(ordered)
    picked = []
    # Partition into k contiguous strata and pick 1 deterministically from each
    for i in range(k):
        lo = (i * n) // k
        hi = ((i + 1) * n) // k
        bucket = ordered[lo:max(hi, lo + 1)]
        picked.append(rng.choice(bucket))
    return picked


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev_rows = json.loads(DEV_MANIFEST.read_text(encoding="utf-8"))
    dev_q = {r["quantum_module"] for r in dev_rows}
    dev_c = {r["classical_module"] for r in dev_rows}

    with (BENCH_DIR / "track_m_quantum_modules_60.csv").open(encoding="utf-8-sig") as f:
        all_q = list(csv.DictReader(f))
    with (BENCH_DIR / "track_c_classical_control_30.csv").open(encoding="utf-8-sig") as f:
        all_c = list(csv.DictReader(f))

    # 1. Filter unseen Quantum candidates (strictly zero overlap with Dev 10)
    cand_qiskit, cand_qutip = [], []
    for r in all_q:
        mod = r["module_import"]
        if mod in dev_q:
            continue
        p = Path(r["abs_path"])
        if not p.exists():
            continue
        muts = generate_mutants(p, max_quantum=10, max_classical=10, seed=2026, covered_lines=None)
        if len(muts) < 10:
            continue
        item = {
            "domain": "QUANTUM",
            "framework": r["framework"],
            "venv": r["venv"],
            "module_import": mod,
            "abs_path": str(p),
            "exec_loc": int(r["exec_loc"]),
            "num_branches": int(r["num_branches"]),
            "total_lines": int(r["total_lines"]),
            "file_sha256": sha256_file(p),
            "n_mutants_avail": len(muts),
            "n_q_mutants": sum(1 for m in muts if m.family == "QUANTUM"),
            "n_c_mutants": sum(1 for m in muts if m.family == "CLASSICAL"),
        }
        if r["framework"] == "qiskit":
            cand_qiskit.append(item)
        elif r["framework"] == "qutip":
            cand_qutip.append(item)

    sel_qiskit = stratified_pick(cand_qiskit, 10, key_fn=lambda x: (x["num_branches"], x["exec_loc"], x["module_import"]), seed=2026)
    sel_qutip = stratified_pick(cand_qutip, 10, key_fn=lambda x: (x["num_branches"], x["exec_loc"], x["module_import"]), seed=2027)
    holdout_q = sorted(sel_qiskit + sel_qutip, key=lambda x: (x["framework"], x["num_branches"], x["module_import"]))

    # 2. Filter unseen Classical Control candidates (strictly zero overlap with Dev 10, strictly 0.0% noop coverage,
    #    and branch-complexity matched to Holdout Quantum [<= 75 branches])
    cand_c = []
    seen_c: set[str] = set()
    raw_c_entries: list[tuple[str, Path]] = []
    for r in all_c:
        m = r["module_import"]
        if m not in dev_c and m not in seen_c:
            seen_c.add(m)
            raw_c_entries.append((m, Path(r["abs_path"])))
    for m in EXTRA_CLEAN_STDLIB_POOL:
        if m in dev_c or m in seen_c:
            continue
        try:
            mod_obj = importlib.import_module(m)
            fp = getattr(mod_obj, "__file__", None)
            if fp and fp.endswith(".py"):
                seen_c.add(m)
                raw_c_entries.append((m, Path(fp)))
        except Exception:
            pass

    for mod, p in raw_c_entries:
        if not is_clean_pure_python_stdlib(mod, p):
            continue
        # Mechanically verify strictly 0.0% coverage on `def test_noop(): assert True` (zero pytest preloading leak!)
        noop_sbx = run_test_in_sandbox("def test_noop():\n    assert True\n", p, Path(sys.executable), rerun_count=1, timeout_sec=15)
        if noop_sbx.verdict != "VALID_PASS" or noop_sbx.valid_line_coverage_pct != 0.0:
            continue
        st = get_target_module_structure(p)
        if st["num_branch_headers"] > 75:
            continue
        muts = generate_mutants(p, max_quantum=0, max_classical=20, seed=2026, covered_lines=None)
        if len(muts) < 15:
            continue
        cand_c.append({
            "domain": "CLASSICAL",
            "framework": "python_stdlib",
            "venv": "system",
            "module_import": mod,
            "abs_path": str(p),
            "exec_loc": int(st["num_executable_lines"]),
            "num_branches": int(st["num_branch_headers"]),
            "total_lines": len(p.read_text(encoding="utf-8", errors="ignore").splitlines()),
            "file_sha256": sha256_file(p),
            "n_mutants_avail": len(muts),
            "n_q_mutants": 0,
            "n_c_mutants": len(muts),
        })

    holdout_c = stratified_pick(cand_c, 10, key_fn=lambda x: (x["num_branches"], x["exec_loc"], x["module_import"]), seed=2028)
    holdout_c = sorted(holdout_c, key=lambda x: (x["num_branches"], x["module_import"]))

    # 3. Verify ZERO overlap with Dev Set
    assert not ({x["module_import"] for x in holdout_q} & dev_q), "Overlap detected with Dev Quantum!"
    assert not ({x["module_import"] for x in holdout_c} & dev_c), "Overlap detected with Dev Classical!"

    # 4. Generate Offline Frozen Shared Mutant Pool (identical 20-mutant exam paper for all methods!)
    frozen_mutants: dict[str, list[dict]] = {}
    for subj in holdout_q:
        # Take up to 10 quantum + up to 20 classical, then keep all quantum (<=10) + classical to reach 20 total
        muts_raw = generate_mutants(Path(subj["abs_path"]), max_quantum=10, max_classical=20, seed=2026, covered_lines=None)
        q_part = [m for m in muts_raw if m.family == "QUANTUM"][:10]
        c_need = max(0, 20 - len(q_part))
        c_part = [m for m in muts_raw if m.family == "CLASSICAL"][:c_need]
        selected_muts = q_part + c_part
        for i, m in enumerate(selected_muts, 1):
            m.mutant_id = f"M{i:03d}_{m.operator}_L{m.lineno}"
        subj["n_mutants_avail"] = len(selected_muts)
        subj["n_q_mutants"] = len(q_part)
        subj["n_c_mutants"] = len(c_part)
        frozen_mutants[subj["module_import"]] = [asdict(m) for m in selected_muts]
    for subj in holdout_c:
        muts = generate_mutants(Path(subj["abs_path"]), max_quantum=0, max_classical=20, seed=2026, covered_lines=None)
        subj["n_mutants_avail"] = len(muts)
        subj["n_c_mutants"] = len(muts)
        frozen_mutants[subj["module_import"]] = [asdict(m) for m in muts]

    manifest = {
        "benchmark_id": "cleanroom_holdout_v1",
        "selection_seed": 2026,
        "dev_excluded_quantum": sorted(dev_q),
        "dev_excluded_classical": sorted(dev_c),
        "n_quantum": len(holdout_q),
        "n_classical": len(holdout_c),
        "quantum_stats": {
            "qiskit_count": sum(1 for x in holdout_q if x["framework"] == "qiskit"),
            "qutip_count": sum(1 for x in holdout_q if x["framework"] == "qutip"),
            "avg_exec_loc": round(sum(x["exec_loc"] for x in holdout_q) / max(len(holdout_q), 1), 1),
            "avg_branches": round(sum(x["num_branches"] for x in holdout_q) / max(len(holdout_q), 1), 1),
            "total_frozen_mutants": sum(len(frozen_mutants[x["module_import"]]) for x in holdout_q),
            "total_frozen_quantum_mutants": sum(x["n_q_mutants"] for x in holdout_q),
            "modules_with_quantum_mutants": sum(1 for x in holdout_q if x["n_q_mutants"] > 0),
            "total_frozen_classical_mutants": sum(x["n_c_mutants"] for x in holdout_q),
        },
        "classical_stats": {
            "avg_exec_loc": round(sum(x["exec_loc"] for x in holdout_c) / max(len(holdout_c), 1), 1),
            "avg_branches": round(sum(x["num_branches"] for x in holdout_c) / max(len(holdout_c), 1), 1),
            "total_frozen_mutants": sum(len(frozen_mutants[x["module_import"]]) for x in holdout_c),
        },
        "quantum_modules": holdout_q,
        "classical_modules": holdout_c,
    }

    man_path = OUT_DIR / "holdout_20q_10c_manifest.json"
    mut_path = OUT_DIR / "holdout_frozen_mutants.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    mut_path.write_text(json.dumps(frozen_mutants, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Clean-Room Holdout v1 Built ===")
    print("Quantum eligible pool:", len(cand_qiskit), "Qiskit +", len(cand_qutip), "QuTiP -> Selected:", len(holdout_q))
    print("Classical eligible pool:", len(cand_c), "-> Selected:", len(holdout_c))
    print("Quantum stats:", json.dumps(manifest["quantum_stats"], ensure_ascii=False))
    print("Classical stats:", json.dumps(manifest["classical_stats"], ensure_ascii=False))
    print("Saved:", man_path, "SHA256:", sha256_file(man_path)[:16])
    print("Saved:", mut_path, "SHA256:", sha256_file(mut_path)[:16])


if __name__ == "__main__":
    main()
