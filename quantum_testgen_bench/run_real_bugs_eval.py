#!/usr/bin/env python3
"""Battlefield 2A — 46 Demined Real Historical Quantum Bugs Evaluation Runner & Offline Reporter.

Protocol (strictly Regression Protection / Post-Fix -> Pre-Fix Replay, same as DSpot & Meta ACH):
  - Manifest: `quantum_testgen_bench/real_bugs_demined_v1/real_bugs_clean_manifest.json` (READ-ONLY)
      * 46 verified real bugs across 4 frameworks: 20 Qiskit + 13 QuTiP + 8 PennyLane + 5 Cirq
      * Pre-run stratification: 31 `quantum-core` + 15 `framework-engineering`
      * 3 exact replay tiers (100% parity with `audit_real_bugs_47.py`):
          - `T1_TRUE_DUAL_COMMIT`   (13: 8 PennyLane + 5 Cirq via isolated `git archive` snapshots)
          - `T2A_QISKIT_REV_PATCH`  (6: Qiskit installed fixed + reverse-patched `fix.diff` buggy overlay)
          - `T2B_LOCAL_SINGLE_FILE` (27: Qiskit/QuTiP isolated `after.py` fixed vs `before.py` buggy overlay)
  - STRICT ZERO LEAKAGE:
      * Generators receive ONLY the `fix_commit` source code of `focal_module` and the isolated `fix_commit`
        runtime environment. They NEVER see `base_commit`, `fix.diff`, `issue_title`, `pr_link`, or `gold_test`.
  - STRICT 3/3 P->F DETECTION CRITERION:
      * Generated test suite must pass 3/3 independent pytest runs (`rc == 0`) on `fix_commit` AND fail 3/3
        independent pytest runs (`rc == 1`, clean test failure — NOT collection/import error `rc == 2`, NOT timeout)
        on `base_commit`.
      * Evaluates BOTH Full-Suite `3/3 P->F` AND Passing-Only (`PO`) `3/3 P->F`, PLUS `Equiv-FP%` on `fix_commit`
        (disjoint angles + unseen `EQ_CIRCUIT_TRANSPILE_REWRITE`)!
  - PROCESS-ISOLATED EXECUTION:
      * Uses `ProcessPoolExecutor` + per-task temp `sitecustomize.py` on `PYTHONPATH` so concurrent workers
        NEVER share `os.environ["PYTHONPATH"]`, NEVER mutate site-packages, and NEVER modify any frozen script.

0-API Dry-Run Smoke Audit (1 bug from each of T1, T2A, T2B):
  python quantum_testgen_bench/run_real_bugs_eval.py --dry-run-audit

0-API Offline Report Rebuild:
  python quantum_testgen_bench/run_real_bugs_eval.py --report-only [--out-dir DIR]
"""
from __future__ import annotations

import os

for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from equiv_fp_eval import PYTEST_FAILURE_EVIDENCE, is_complete_equiv_fp

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

DEFAULT_MANIFEST = BENCH_DIR / "real_bugs_demined_v1" / "real_bugs_clean_manifest.json"
DEFAULT_OUT_DIR = BENCH_DIR / "real_bugs_eval_v1"
GOLD_MANIFEST = BENCH_DIR / "quantumswe_gold_v2" / "quantumswe_gold_manifest.json"
QUANTUMSWE_FW = ROOT / "external_repos" / "QuantumSWE" / "quantumswe" / "framework"
MIRRORS_ROOT = ROOT / "external_repos" / "mirrors"

VENV_MAP = {
    "qiskit": ROOT / ".venv-quantum" / "Scripts" / "python.exe",
    "qutip": ROOT / ".venv-qutip" / "Scripts" / "python.exe",
    "pennylane": ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe",
    "cirq": ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe",
}

N_REPEATS = 3
REPLAY_TIMEOUT_SEC = 90

LADDER_ARMS = [
    "BASE",
    "BASE_Extra4",
    "G2_clean_fresh",
    "FixedContract_EqGate",
    "QuProbe_v41_raw",
    "QuProbe_v5_diag_fixed_obs",
    "QuProbe_v5_no_eqgate",
    "QuProbe_v5",
]
QSEMCOV_LADDER_ARMS = [
    "BASE",
    "BASE_Extra4",
    "G2_clean_fresh",
    "FixedContract_EqGate",
    "QSemCov_no_EqGate",
    "QSemCov_Full",
]
QSEMCOV_FULL_ARMS = [
    "B2_coverup",
    "B3_testweaver",
    "B9_advertest",
    "B10_ach",
    *QSEMCOV_LADDER_ARMS,
]
FULL_ARMS = [
    "B2_coverup",
    "B3_testweaver",
    "B9_advertest",
    "B10_ach",
    "BASE",
    "BASE_Extra4",
    "G2_clean_fresh",
    "FixedContract_EqGate",
    "QuProbe_v41_raw",
    "QuProbe_v5_diag_fixed_obs",
    "QuProbe_v5_no_eqgate",
    "QuProbe_v5",
]
REPORT_ARM_ORDER = [
    "B1_vanilla_llm",
    "B2_coverup",
    "B3_testweaver",
    "B4_agentless",
    "B9_advertest_raw",
    "B9_advertest",
    "B10_ach",
    "BASE",
    "BASE_Extra4",
    "G2_clean_fresh",
    "FixedContract_EqGate",
    "QuProbe_v41_raw",
    "QuProbe_v5_diag_fixed_obs",
    "QuProbe_v5_no_eqgate",
    "QuProbe_v5",
    "QSemCov_no_EqGate",
    "QSemCov_Full",
]


# ---------------------------------------------------------------------------
# Portable Path & 3-Tier Snapshot Materialization
# ---------------------------------------------------------------------------

def _resolve_portable_path(raw: str) -> Path:
    p = Path(raw)
    if p.exists():
        return p.resolve()
    norm = raw.replace("\\", "/")
    marker = "QuantumPaperWriting/"
    if marker in norm:
        cand = ROOT / norm[norm.index(marker) + len(marker):]
        if cand.exists():
            return cand.resolve()
    return p


def _load_gold_index() -> dict[tuple[str, str], dict[str, Any]]:
    idx: dict[tuple[str, str], dict[str, Any]] = {}
    if not GOLD_MANIFEST.exists():
        return idx
    d = json.loads(GOLD_MANIFEST.read_text(encoding="utf-8"))
    for r in d.get("pennylane_cirq_results", []):
        idx[(str(r.get("project", "")), str(r.get("id", "")))] = r
    for r in d.get("qiskit_local_results", []):
        idx[("qiskit", str(r.get("id", "")))] = r
    return idx


def _ensure_t1_snapshot(proj: str, commit: str, snap_root: Path) -> Path:
    """Materialize an immutable read-only commit snapshot via `git archive` (idempotent, zero worktree mutation)."""
    dest = snap_root / f"{proj}_{commit[:12]}"
    marker = dest / ".ARCHIVE_OK"
    if marker.exists():
        return dest
    from screen_quantumswe_gold_f2p import git_extract_commit

    mirror_dir = MIRRORS_ROOT / proj
    if not mirror_dir.exists() and (MIRRORS_ROOT / f"{proj}.git").exists():
        mirror_dir = MIRRORS_ROOT / f"{proj}.git"
    subpaths = ["cirq-core"] if proj == "cirq" else ["pennylane"]
    tmp_dest = snap_root / f".tmp_{proj}_{commit[:12]}_{os.getpid()}"
    if tmp_dest.exists():
        shutil.rmtree(tmp_dest, ignore_errors=True)
    ok, msg = git_extract_commit(mirror_dir, commit, tmp_dest, subpaths=subpaths)
    if not ok:
        shutil.rmtree(tmp_dest, ignore_errors=True)
        raise RuntimeError(f"git_archive failed for {proj}@{commit[:12]}: {msg}")
    (tmp_dest / ".ARCHIVE_OK").write_text(commit, encoding="utf-8")
    try:
        tmp_dest.rename(dest)
    except OSError:
        # Another worker won the race cleanly
        shutil.rmtree(tmp_dest, ignore_errors=True)
    return dest


def materialize_bug_context(
    bug: dict[str, Any],
    gold_index: dict[tuple[str, str], dict[str, Any]],
    snap_root: Path,
) -> dict[str, Any]:
    """Build exact Fixed & Buggy execution specs for any of the 3 tiers (0 site-packages edits)."""
    tier = bug["tier"]
    fw = bug["framework"]
    bid = bug["bug_id"]
    focal_mod = bug["focal_module"]
    target_py = VENV_MAP[fw]

    if tier == "T1_TRUE_DUAL_COMMIT":
        g = gold_index.get((fw, str(bug["source_id"]))) or {}
        py_srcs = g.get("py_source_files") or []
        if not py_srcs:
            # Derive relative path from focal_module
            rel = focal_mod.replace(".", "/") + ".py"
            py_srcs = [f"cirq-core/{rel}" if fw == "cirq" else rel]
        fix_dir = _ensure_t1_snapshot(fw, bug["fix_commit"], snap_root)
        bug_dir = _ensure_t1_snapshot(fw, bug["base_commit"], snap_root)
        pp_rel = "cirq-core" if fw == "cirq" else "."
        fix_pp = (fix_dir / pp_rel).resolve()
        bug_pp = (bug_dir / pp_rel).resolve()
        focal_file_fix = (fix_dir / py_srcs[0]).resolve()
        return {
            "bug_id": bid,
            "tier": tier,
            "framework": fw,
            "focal_module": focal_mod,
            "target_python": str(target_py),
            "target_file_fix": str(focal_file_fix),
            "fix_extra_sys_path": [str(fix_pp)],
            "bug_extra_sys_path": [str(bug_pp)],
            "fix_overrides": {},
            "bug_overrides": {},
        }

    elif tier == "T2A_QISKIT_REV_PATCH":
        from screen_quantumswe_track_b import (
            parse_unified_diff_by_file,
            path_to_module_import,
            reverse_apply_hunks,
        )

        # Resolve installed qiskit package root strictly from VENV_MAP["qiskit"], NOT outer host python!
        qiskit_root = Path(
            subprocess.check_output(
                [str(target_py), "-c", "import qiskit, pathlib; print(pathlib.Path(qiskit.__file__).resolve().parent)"],
                text=True, timeout=30,
            ).strip()
        )
        g = gold_index.get(("qiskit", str(bug["source_id"]))) or {}
        py_srcs = g.get("py_source_files") or []
        diff_text = (QUANTUMSWE_FW / str(bug["source_id"]) / "fix.diff").read_text(encoding="utf-8", errors="replace")
        hunks_by_file = parse_unified_diff_by_file(diff_text)

        ov_dir = snap_root / f"t2a_{bid}"
        ov_dir.mkdir(parents=True, exist_ok=True)
        bug_overrides: dict[str, str] = {}
        primary_fix_file: Path | None = None
        for rel_p in py_srcs:
            rel_norm = str(rel_p).replace("\\", "/")
            tail = rel_norm[len("qiskit/"):] if rel_norm.startswith("qiskit/") else rel_norm
            loc_fp = (qiskit_root / tail).resolve()
            fh = hunks_by_file.get(rel_p)
            if not loc_fp.is_file() or not fh:
                raise RuntimeError(f"T2A {bid}: missing venv qiskit file ({loc_fp}) or diff hunk for {rel_p}")
            ftxt = loc_fp.read_text(encoding="utf-8", errors="replace")
            ok, btxt, msg = reverse_apply_hunks(ftxt, fh)
            if not ok or not btxt:
                raise RuntimeError(f"T2A {bid}: reverse_apply_hunks failed on {rel_p}: {msg}")
            mod_name = path_to_module_import(rel_p)
            bf = ov_dir / f"{mod_name.replace('.', '__')}.py"
            bf.write_text(btxt, encoding="utf-8")
            bug_overrides[mod_name] = str(bf.resolve())
            if mod_name == focal_mod or primary_fix_file is None:
                primary_fix_file = loc_fp

        assert primary_fix_file is not None
        return {
            "bug_id": bid,
            "tier": tier,
            "framework": fw,
            "focal_module": focal_mod,
            "target_python": str(target_py),
            "target_file_fix": str(primary_fix_file),
            "fix_extra_sys_path": [],
            "bug_extra_sys_path": [],
            "fix_overrides": {},
            "bug_overrides": bug_overrides,
        }

    elif tier == "T2B_LOCAL_SINGLE_FILE":
        bp = _resolve_portable_path(bug["before_path"])
        ap = _resolve_portable_path(bug["after_path"])
        if not bp.is_file() or not ap.is_file():
            raise RuntimeError(f"T2B {bid}: missing before/after files ({bp}, {ap})")
        return {
            "bug_id": bid,
            "tier": tier,
            "framework": fw,
            "focal_module": focal_mod,
            "target_python": str(target_py),
            "target_file_fix": str(ap),
            "fix_extra_sys_path": [],
            "bug_extra_sys_path": [],
            "fix_overrides": {focal_mod: str(ap)},
            "bug_overrides": {focal_mod: str(bp)},
        }

    raise ValueError(f"Unsupported tier: {tier}")


def _make_sitecustomize_hook(hook_dir: Path, extra_sys_path: list[str], overrides: dict[str, str]) -> Path:
    """Create a per-process `sitecustomize.py` that redirects imports transparently across all child subprocesses."""
    hook_dir.mkdir(parents=True, exist_ok=True)
    code = (
        "import importlib.abc, importlib.util, sys\n"
        f"_EXTRA = {json.dumps(extra_sys_path)}\n"
        f"_OV = {json.dumps(overrides)}\n"
        "for _p in reversed(_EXTRA):\n"
        "    if _p:\n"
        "        while _p in sys.path:\n"
        "            sys.path.remove(_p)\n"
        "        sys.path.insert(0, _p)\n"
        "if _OV:\n"
        "    class _RealBugMetaFinder(importlib.abc.MetaPathFinder):\n"
        "        def find_spec(self, fullname, path, target=None):\n"
        "            fp = _OV.get(fullname)\n"
        "            if fp:\n"
        "                return importlib.util.spec_from_file_location(fullname, fp)\n"
        "            return None\n"
        "    for _k in list(_OV.keys()):\n"
        "        sys.modules.pop(_k, None)\n"
        "    sys.meta_path.insert(0, _RealBugMetaFinder())\n"
    )
    (hook_dir / "sitecustomize.py").write_text(code, encoding="utf-8")
    return hook_dir


# ---------------------------------------------------------------------------
# Strict Isolated 3/3 P->F Replay Worker
# ---------------------------------------------------------------------------

REPLAY_WORKER_SCRIPT = r'''
import importlib.abc, importlib.util, json, sys
import pytest

cfg = json.loads(sys.argv[1])
extra_sys_path = cfg.get("extra_sys_path") or []
overrides = cfg.get("overrides") or {}
test_file = cfg["test_file"]

for p in reversed(extra_sys_path):
    if p:
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

if overrides:
    class _OvFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            fp = overrides.get(fullname)
            if fp:
                return importlib.util.spec_from_file_location(fullname, fp)
            return None
    for k in list(overrides.keys()):
        sys.modules.pop(k, None)
    sys.meta_path.insert(0, _OvFinder())

''' + PYTEST_FAILURE_EVIDENCE + r'''
class _Collector:
    def __init__(self):
        self.passed = []
        self.failed = []
        self.setup_errors = []
        self.teardown_errors = []
        self.invalid = []
        self.call_failure_details = {}

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = (yield).get_result()
        if report.when != "call" or not report.failed:
            return
        name = report.nodeid.partition("::")[2]
        if not is_scoring_failure(call.excinfo, cfg["target_modules"]):
            self.invalid.append(name)
        self.call_failure_details[name] = {
            "test": name, "phase": "call",
            "exc_type": call.excinfo.typename if call.excinfo else "",
            "exc_msg": str(call.excinfo.value)[:220] if call.excinfo else "",
            "tb_tail": str(report.longreprtext or "")[-600:],
        }

    def pytest_runtest_logreport(self, report):
        # Preserve FULL canonical pytest nodeid (class + method + parametrize ID, stripping only temp filename prefix!)
        tname = "::".join(report.nodeid.split("::")[1:]) if "::" in report.nodeid else report.nodeid
        if report.when == "call":
            if report.passed:
                self.passed.append(tname)
            elif report.failed:
                self.failed.append(tname)
        elif report.when == "setup" and report.failed:
            self.setup_errors.append(tname)
        elif report.when == "teardown" and report.failed:
            self.teardown_errors.append(tname)

plug = _Collector()
completion = RunCompletion()
rc = int(pytest.main(["-q", "--tb=short", "--no-header", "-o", "addopts=", "-p", "no:cacheprovider", test_file], plugins=[plug, completion]))
with open(cfg["result_file"], "w", encoding="utf-8") as out:
    json.dump(dict(rc=rc, complete=completion.complete(), passed=plug.passed, failed=plug.failed, invalid=plug.invalid,
                   setup_errors=plug.setup_errors, teardown_errors=plug.teardown_errors,
                   call_failure_details=plug.call_failure_details), out)
sys.exit(rc)
'''


def run_pytest_replay_3x(
    test_code: str,
    target_py: Path,
    extra_sys_path: list[str],
    overrides: dict[str, str],
    n_repeats: int = N_REPEATS,
    timeout_sec: int = REPLAY_TIMEOUT_SEC,
    focal_module: str | None = None,
) -> dict[str, Any]:
    """Run test suite `n_repeats` independent times and require STRICT call-phase 3x INTERSECTION.

    Anti-false-hit guarantees:
      1. Setup-phase fixture errors (`report.when == "setup"`) are logged separately in `setup_errors_union`
         and NEVER count toward `clean_fail_3x`!
      2. Failure consistency uses INTERSECTION across all `n_repeats` runs (`consistent_call_failed_3x`),
         NOT union — eliminating flaky non-overlapping failures!
      3. Preserves structured `call_failure_details` (test name, phase, exc_type, exc_msg, tb_tail) for blind audit.
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive")
    if not test_code or not test_code.strip():
        return {
            "incomplete": True,
            "rcs": [-1] * n_repeats, "pass_3x": False, "clean_fail_3x": False,
            "consistent_call_passed_3x": [], "consistent_call_failed_3x": [],
            "failed_tests_union": [], "setup_errors_union": [], "call_failure_details": {},
            "excerpt": "EMPTY_TEST_CODE",
        }
    rcs: list[int] = []
    passed_per_run: list[set[str]] = []
    failed_per_run: list[set[str]] = []
    setup_errors_union: set[str] = set()
    teardown_errors_union: set[str] = set()
    invalid_union: set[str] = set()
    errors: list[str] = []
    failure_details_agg: dict[str, dict[str, Any]] = {}
    last_excerpt = ""

    with tempfile.TemporaryDirectory(prefix="rb_replay_", ignore_cleanup_errors=True) as td:
        td_p = Path(td)
        wf = td_p / "_replay_worker.py"
        wf.write_text(REPLAY_WORKER_SCRIPT, encoding="utf-8")
        cfg = {
            "extra_sys_path": extra_sys_path,
            "overrides": overrides,
            "target_modules": [focal_module] if focal_module else list(overrides),
        }
        # Clean env (strip any generation PYTHONPATH hook so replay uses ONLY explicit cfg!)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        env["MPLBACKEND"] = "Agg"

        for i in range(n_repeats):
            case_dir = td_p / str(i)
            case_dir.mkdir()
            tf = case_dir / "test_candidate.py"
            tf.write_text(test_code, encoding="utf-8")
            cfg["test_file"] = str(tf)
            result = td_p / f"replay_{i}.json"
            cfg["result_file"] = str(result)
            rc = -1
            run_passed: set[str] = set()
            run_failed: set[str] = set()
            try:
                proc = subprocess.run(
                    [str(target_py), str(wf), json.dumps(cfg)],
                    cwd=str(case_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_sec,
                )
                out = (proc.stdout or "") + "\n" + (proc.stderr or "")
                rc = proc.returncode
                last_excerpt = out.strip()[-500:]
                if rc not in (0, 1) or not result.is_file():
                    raise ValueError(f"pytest/worker rc={rc}, evidence={result.is_file()}")
                meta = json.loads(result.read_text(encoding="utf-8"))
                any_failure = bool(meta["failed"] or meta["setup_errors"] or meta["teardown_errors"])
                if not meta["complete"] or meta["rc"] != rc or any_failure != bool(rc):
                    raise ValueError(f"inconsistent pytest evidence for rc={rc}")
                setup_errors_union.update(meta["setup_errors"])
                teardown_errors_union.update(meta["teardown_errors"])
                invalid_union.update(meta["invalid"])
                for tn, det in meta["call_failure_details"].items():
                    failure_details_agg.setdefault(tn, det)
                run_passed = set(meta["passed"])
                run_failed = set(meta["failed"]) - set(meta["invalid"])
            except subprocess.TimeoutExpired:
                rc = -9
                last_excerpt = f"TIMEOUT({timeout_sec}s)"
                errors.append(last_excerpt)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                errors.append(str(exc))
            rcs.append(rc)
            passed_per_run.append(run_passed)
            failed_per_run.append(run_failed)

    consistent_passed = sorted(set.intersection(*passed_per_run)) if len(passed_per_run) == n_repeats else []
    consistent_failed = sorted(set.intersection(*failed_per_run)) if len(failed_per_run) == n_repeats else []
    failed_union = sorted(set.union(*failed_per_run)) if failed_per_run else []

    incomplete = bool(errors or setup_errors_union or teardown_errors_union or invalid_union)
    pass_3x = not incomplete and all(r == 0 for r in rcs) and bool(consistent_passed)
    # STRICT call-phase 3x intersection: rc==1 on all 3 runs AND >=1 SAME test failed in `call` phase on all 3 runs!
    clean_fail_3x = not incomplete and all(r == 1 for r in rcs) and bool(consistent_failed)
    return {
        "rcs": rcs,
        "pass_3x": pass_3x,
        "clean_fail_3x": clean_fail_3x,
        "consistent_call_passed_3x": consistent_passed,
        "consistent_call_failed_3x": consistent_failed,
        "failed_tests_union": failed_union,
        "setup_errors_union": sorted(setup_errors_union),
        "teardown_errors_union": sorted(teardown_errors_union),
        "invalid_call_failures_union": sorted(invalid_union),
        "incomplete": incomplete,
        "errors": errors,
        "call_failure_details": {k: failure_details_agg[k] for k in consistent_failed if k in failure_details_agg},
        "excerpt": last_excerpt,
    }


def grade_real_bug_suite(
    test_code: str,
    ctx: dict[str, Any],
    base_test_names: set[str] | None = None,
) -> dict[str, Any]:
    """Grade a generated test suite on BOTH fix_commit (3x) and base_commit (3x) + Equiv-FP% on fix_commit.

    Automated screening P->F (`strict_3x_p2f`) requires at least one IDENTICAL test function to pass 3/3
    in `call` on `fix_commit` AND fail 3/3 in `call` on `base_commit` (never setup errors, never flaky unions).
    """
    from equiv_fp_eval import evaluate_equiv_fp

    target_py = Path(ctx["target_python"])

    def replay(code: str, revision: str) -> dict[str, Any]:
        return run_pytest_replay_3x(code, target_py, ctx[f"{revision}_extra_sys_path"],
                                    ctx[f"{revision}_overrides"], focal_module=ctx["focal_module"])

    fix_res = replay(test_code, "fix")
    bug_res = (
        replay(test_code, "bug")
        if fix_res["pass_3x"]
        else {
            "rcs": [], "incomplete": False, "pass_3x": False, "clean_fail_3x": False,
            "consistent_call_passed_3x": [], "consistent_call_failed_3x": [],
            "failed_tests_union": [], "setup_errors_union": [], "call_failure_details": {},
            "excerpt": "SKIPPED_FIX_NOT_3X_PASS",
        }
    )

    def witnesses(fix: dict, bug: dict) -> list[str]:
        if fix["pass_3x"] and bug["clean_fail_3x"]:
            return sorted(set(fix["consistent_call_passed_3x"]) & set(bug["consistent_call_failed_3x"]))
        return []

    full_p2f_tests = witnesses(fix_res, bug_res)
    full_p2f = bool(full_p2f_tests)

    # Uniform Passing-Only (PO) protocol on fix_commit
    if fix_res["pass_3x"]:
        po_code = test_code
        po_fix_res = fix_res
        po_bug_res = bug_res
        po_p2f_tests = full_p2f_tests
        po_p2f = full_p2f
    else:
        from fair_harness import filter_passing_test_functions

        with tempfile.TemporaryDirectory(prefix="rb_pofilt_") as hk:
            _make_sitecustomize_hook(Path(hk), ctx["fix_extra_sys_path"], ctx["fix_overrides"])
            prev_pp = os.environ.get("PYTHONPATH")
            os.environ["PYTHONPATH"] = str(Path(hk).resolve())
            try:
                po_code = filter_passing_test_functions(test_code, target_py, timeout_sec=60)
            except Exception:
                po_code = ""
            finally:
                if prev_pp is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = prev_pp
        if po_code and po_code.strip():
            po_fix_res = replay(po_code, "fix")
            po_bug_res = (
                replay(po_code, "bug")
                if po_fix_res["pass_3x"]
                else {
                    "rcs": [], "incomplete": False, "pass_3x": False, "clean_fail_3x": False,
                    "consistent_call_passed_3x": [], "consistent_call_failed_3x": [],
                    "failed_tests_union": [], "setup_errors_union": [], "call_failure_details": {},
                    "excerpt": "PO_FIX_NOT_3X_PASS",
                }
            )
            po_p2f_tests = witnesses(po_fix_res, po_bug_res)
            po_p2f = bool(po_p2f_tests)
        else:
            po_fix_res = {"rcs": [], "pass_3x": False, "clean_fail_3x": False, "consistent_call_passed_3x": [], "consistent_call_failed_3x": [], "failed_tests_union": [], "setup_errors_union": [], "call_failure_details": {}, "excerpt": "NO_PASSING_FNS"}
            po_bug_res = {"rcs": [], "pass_3x": False, "clean_fail_3x": False, "consistent_call_passed_3x": [], "consistent_call_failed_3x": [], "failed_tests_union": [], "setup_errors_union": [], "call_failure_details": {}, "excerpt": "NO_PASSING_FNS"}
            po_p2f_tests = []
            po_p2f = False

    po_p2f_evidence = [
        po_bug_res["call_failure_details"][t]
        for t in po_p2f_tests
        if t in (po_bug_res.get("call_failure_details") or {})
    ]

    # Independent Equiv-FP% evaluated strictly on fix_commit (documented contracts + unseen transpile rewrite)
    ov_fix_file = ctx["fix_overrides"].get(ctx["focal_module"])
    eq_res = evaluate_equiv_fp(
        po_code,
        ctx["focal_module"],
        target_py,
        extra_sys_path=ctx["fix_extra_sys_path"],
        override_file=ov_fix_file,
    ) if po_fix_res["pass_3x"] else {"incomplete": True, "error": "po_fix_not_3x_pass"}
    out = {
        "fix_replay": fix_res,
        "bug_replay": bug_res,
        "strict_3x_p2f": full_p2f,
        "strict_3x_p2f_tests": full_p2f_tests,
        "po_fix_replay": po_fix_res,
        "po_bug_replay": po_bug_res,
        "po_strict_3x_p2f": po_p2f,
        "po_strict_3x_p2f_tests": po_p2f_tests,
        "po_p2f_evidence": po_p2f_evidence,
        "equiv_fp": eq_res,
    }
    if base_test_names is not None and is_complete_equiv_fp(eq_res):
        from run_exp2_eval import _compute_p3_equiv_fp
        out["p3_equiv_fp"] = _compute_p3_equiv_fp(eq_res, base_test_names)
    return out


# ---------------------------------------------------------------------------
# Process-Isolated Worker for One Bug × One Arm (or Full Ladder on One Bug)
# ---------------------------------------------------------------------------

def _worker_run_bug_arms(
    bug: dict[str, Any],
    arms: list[str],
    gold_index: dict[tuple[str, str], dict[str, Any]],
    runs_dir_s: str,
    snap_root_s: str,
    base_url: str,
    api_key: str,
    model: str,
    base_budget: int,
    p3_budget: int,
    force: bool,
) -> list[dict[str, Any]]:
    """Run all requested `arms` for a single real bug inside a dedicated worker process with isolated PYTHONPATH."""
    # Ensure proxy is cleared inside child process on Windows spawn
    for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(_pk, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"

    from faithful_baselines import (
        run_B2_coverup_faithful,
        run_B3_testweaver_faithful,
        run_B9_advertest,
        run_B10_ach,
    )
    from run_exp1_v3_baselines import _is_infra_white_sheet, run_B1_vanilla_llm, run_B4_agentless
    from run_exp2_eval import (
        _extract_test_names,
        run_p3_base_extra4,
        run_p3_fixed_contract_eqgate,
        run_p3_g2_clean_fresh,
        run_p3_qsemcov,
        run_p3_quprobe_v41_raw,
        run_p3_quprobe_v5,
    )
    from run_g1_g2_g3_pilot import BUDGET_NOTE, SYS_MSG, _harvest_snippet, _strict_merge
    from fair_harness import (
        HIGH_LEVEL_QUANTUM_PRINCIPLES,
        compact_source_with_line_numbers,
        extract_module_api_skeleton,
        split_test_file_ast,
    )
    from run_L4_qtestweaver import extract_uncovered_branch_targets, format_algebraic_context
    from run_phase3_baselines import BudgetedLLMClient, extract_python_code
    from sandbox_runner import get_target_module_structure, run_test_in_sandbox

    runs_dir = Path(runs_dir_s)
    snap_root = Path(snap_root_s)
    bid = bug["bug_id"]

    # Check if every requested arm is already cached
    def _arm_cached(arm_name: str) -> bool:
        chk = ["B9_advertest_raw", "B9_advertest"] if arm_name == "B9_advertest" else [arm_name]
        return all((runs_dir / a / f"{bid}.json").exists() for a in chk)

    if not force and all(_arm_cached(a) for a in arms):
        print(f"  [SKIP-CACHED] {bid:32s} | arms={arms}", flush=True)
        out_cached = []
        for a in arms:
            p = runs_dir / a / f"{bid}.json"
            if p.exists():
                out_cached.append(json.loads(p.read_text(encoding="utf-8")))
        return out_cached

    ctx = materialize_bug_context(bug, gold_index, snap_root)
    target_file = Path(ctx["target_file_fix"])
    target_py = Path(ctx["target_python"])
    focal_mod = ctx["focal_module"]
    src = target_file.read_text(encoding="utf-8", errors="replace")

    # Build mod_info compatible with run_exp2_eval Phase-3 runners
    mod_struct = get_target_module_structure(target_file)
    mod_info = {
        "framework": bug["framework"],
        "domain": "quantum",
        "module_import": focal_mod,
        "module_path": str(target_file),
        "target_python": str(target_py),
        "exec_lines": mod_struct["num_executable_lines"],
        "branch_headers": mod_struct["num_branch_headers"],
    }

    # Activate fix_commit environment hook for THIS worker process only!
    hook_td = Path(tempfile.mkdtemp(prefix=f"rb_hook_{bid}_"))
    prev_pp = os.environ.get("PYTHONPATH")
    if ctx["fix_extra_sys_path"] or ctx["fix_overrides"]:
        _make_sitecustomize_hook(hook_td, ctx["fix_extra_sys_path"], ctx["fix_overrides"])
        os.environ["PYTHONPATH"] = str(hook_td.resolve())

    results: list[dict[str, Any]] = []
    try:
        def _ensure_base() -> dict[str, Any]:
            bdir = runs_dir / "BASE"
            rec_p = bdir / f"{bid}.json"
            state_p = bdir / f"{bid}.state.json"
            py_p = bdir / f"{bid}.py"
            if not force and rec_p.exists() and state_p.exists() and py_p.exists():
                return json.loads(state_p.read_text(encoding="utf-8"))

            print(f"  [RUN] {'BASE':20s} | [{bug['tier'][:3]}/{bug['framework']:9s}] {bid:32s} ({focal_mod}) ...", flush=True)
            compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)
            api_skeleton = extract_module_api_skeleton(src, max_chars=2600)
            all_exec = set(mod_struct["executable_lines"])
            all_branch_lines = set(mod_struct.get("branch_header_lines", []))

            llm = BudgetedLLMClient(base_url, api_key, model, max_calls=base_budget, temperature=0.0, seed=42)
            accepted_snippets: list[str] = []
            covered_so_far: set[int] = set()
            fp_cache: dict[str, list[dict]] = {}
            exc_cache: dict[str, list[dict]] = {}
            t0 = time.perf_counter()

            # Phase 1: Seed (up to 3 calls)
            seed_msgs = [
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": (
                    f"Write a thorough, standalone pytest unit test suite for `{focal_mod}`.\n"
                    f"Cover all major public functions, classes, and branches with strong quantitative assertions.\n"
                    f"Always import from `{focal_mod}`.\n"
                    f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
                    f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
                )},
            ]
            for _ in range(3):
                if llm.remaining() <= 0:
                    break
                reply = llm.chat(seed_msgs)
                code = extract_python_code(reply)
                if not code:
                    break
                ok, res, failed_info, failed_blks, preamble_src, _ = _harvest_snippet(
                    code, focal_mod, target_file, target_py,
                    accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
                )
                if ok:
                    break
                if failed_blks and accepted_snippets:
                    alg_ctx = format_algebraic_context(fp_cache, exc_cache)
                    err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:5])
                    fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(b for _, b in failed_blks[:5])
                    seed_msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"The passing tests for `{focal_mod}` were saved. Repair ONLY the failing test function(s) below.\n\n"
                            f"{alg_ctx}\n\nErrors:\n{err_txt}\n\n```python\n{fail_src}\n```"
                        )},
                    ]
                else:
                    seed_msgs.append({"role": "assistant", "content": reply})
                    alg_ctx = format_algebraic_context(fp_cache, exc_cache)
                    seed_msgs.append({"role": "user", "content": (
                        f"Execution failed (verdict={res.verdict}). Error:\n{res.error_excerpt}\n{alg_ctx}\n"
                        "Fix the failing tests and return the complete corrected pytest file."
                    )})

            # Phase 2: Branch Expansion
            skipped_lines: set[int] = set()
            while llm.remaining() > 0:
                cov_pct = 100.0 * len(covered_so_far & all_exec) / max(len(all_exec), 1)
                if cov_pct >= 97.0:
                    break
                targets = extract_uncovered_branch_targets(target_file, src, covered_so_far | skipped_lines, max_targets=6)
                if not targets:
                    break
                batch = targets[:3]
                seg_chunks = []
                for t in batch:
                    miss_br = sorted(set(t["missing"]) & all_branch_lines)
                    br_note = f", uncovered branch headers: {miss_br[:15]}" if miss_br else ""
                    seg_chunks.append(f"### Uncovered `{t['name']}` (missing lines: {t['missing'][:30]}{br_note})\n```python\n{t['code'][:3000]}\n```")
                alg_ctx = format_algebraic_context(fp_cache, exc_cache)
                working_preamble = ""
                if accepted_snippets:
                    p0, _ = split_test_file_ast(accepted_snippets[0])
                    if p0.strip():
                        working_preamble = f"Verified working imports:\n```python\n{p0[:1200]}\n```\n\n"
                exp_msgs = [
                    {"role": "system", "content": SYS_MSG},
                    {"role": "user", "content": (
                        f"Target module: `{focal_mod}` (current valid line coverage: {cov_pct:.1f}%).\n"
                        f"API skeleton:\n```python\n{api_skeleton}\n```\n\n"
                        f"{working_preamble}{alg_ctx}\n\n"
                        f"Write standalone pytest functions covering the missing lines/branches below.\n"
                        f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n" + "\n\n".join(seg_chunks)
                    )},
                ]
                batch_gained = False
                for att in range(2):
                    if llm.remaining() <= 0:
                        break
                    reply = llm.chat(exp_msgs)
                    code = extract_python_code(reply)
                    if not code:
                        break
                    prev_n = len(covered_so_far)
                    ok, res, failed_info, failed_blks, preamble_src, _ = _harvest_snippet(
                        code, focal_mod, target_file, target_py,
                        accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=True,
                    )
                    if len(covered_so_far) > prev_n:
                        batch_gained = True
                    if ok:
                        break
                    if att == 0:
                        exp_msgs.append({"role": "assistant", "content": reply})
                        if res.verdict == "VALID_PASS":
                            exp_msgs.append({"role": "user", "content": "Passed but covered 0 NEW lines. Adjust inputs to hit the uncovered branches."})
                        else:
                            exp_msgs.append({"role": "user", "content": f"Failed ({res.verdict}):\n{res.error_excerpt}\nFix and output ONLY ```python ... ```."})
                if not batch_gained:
                    for t in batch:
                        skipped_lines.update(t["missing"])

            base_code = _strict_merge(accepted_snippets, target_file, target_py)
            sb_base = run_test_in_sandbox(base_code, target_file, target_py, rerun_count=1, timeout_sec=60)
            gen_wall = round(time.perf_counter() - t0, 2)
            base_meta = {
                "api_calls": llm.calls_used, "max_calls": base_budget,
                "input_tokens": llm.prompt_tokens, "output_tokens": llm.completion_tokens,
                "total_tokens": llm.prompt_tokens + llm.completion_tokens,
                "base_tokens": llm.prompt_tokens + llm.completion_tokens, "p3_tokens": 0,
                "llm_error_count": getattr(llm, "error_count", 0),
                "gen_wall_sec": gen_wall, "base_wall_sec": gen_wall, "p3_wall_sec": 0.0,
                "diag_probe_wall_sec": 0.0, "returned_models": sorted(llm.returned_models),
                "base_line_cov_pct": sb_base.valid_line_coverage_pct,
            }
            grade = grade_real_bug_suite(base_code, ctx, base_test_names=None)
            bdir.mkdir(parents=True, exist_ok=True)
            py_p.write_text(base_code, encoding="utf-8")
            rec = {
                "arm": "BASE",
                "bug_id": bid,
                "tier": bug["tier"],
                "framework": bug["framework"],
                "stratum": bug["stratum"],
                "focal_module": focal_mod,
                "overlaps": bug.get("overlaps", {}),
                "gen_meta": base_meta,
                **grade,
            }
            rec_p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            state = {
                "bug_id": bid,
                "base_code": base_code,
                "base_test_names": sorted(_extract_test_names(base_code)),
                "accepted_snippets": accepted_snippets,
                "covered_lines": sorted(covered_so_far),
                "fp_cache": fp_cache,
                "exc_cache": exc_cache,
                "base_cov_pct": sb_base.valid_line_coverage_pct,
                "base_meta": base_meta,
            }
            state_p.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"    -> {'BASE':20s} | {bid:32s} | Fix3x={int(grade['fix_replay']['pass_3x'])} "
                f"P2F={int(grade['strict_3x_p2f'])} (PO={int(grade['po_strict_3x_p2f'])}) | "
                f"LC={sb_base.valid_line_coverage_pct:5.1f}% | tok={base_meta['total_tokens']//1000}k",
                flush=True,
            )
            return state

        base_state: dict[str, Any] | None = None
        ordered_arms = sorted(arms, key=lambda x: 0 if x == "BASE" else 1)

        for arm in ordered_arms:
            if arm == "BASE":
                base_state = _ensure_base()
                p = runs_dir / "BASE" / f"{bid}.json"
                if p.exists():
                    results.append(json.loads(p.read_text(encoding="utf-8")))
                continue

            if not force and _arm_cached(arm):
                p = runs_dir / arm / f"{bid}.json"
                if p.exists():
                    results.append(json.loads(p.read_text(encoding="utf-8")))
                continue

            if arm in ("BASE_Extra4", "G2_clean_fresh", "FixedContract_EqGate", "QuProbe_v41_raw", "QuProbe_v5_diag_fixed_obs", "QuProbe_v5_no_eqgate", "QuProbe_v5", "QSemCov_no_EqGate", "QSemCov_Full"):
                if base_state is None:
                    base_state = _ensure_base()

            print(f"  [RUN] {arm:20s} | [{bug['tier'][:3]}/{bug['framework']:9s}] {bid:32s} ({focal_mod}) ...", flush=True)

            def _invoke() -> tuple[str, str | None, dict[str, Any]]:
                if arm == "B1_vanilla_llm":
                    c, m = run_B1_vanilla_llm(src, focal_mod, target_file, target_py, base_url, api_key, model)
                    return c, None, m
                elif arm == "B2_coverup":
                    c, m = run_B2_coverup_faithful(src, focal_mod, target_file, target_py, base_url, api_key, model)
                    return c, None, m
                elif arm == "B3_testweaver":
                    c, m = run_B3_testweaver_faithful(src, focal_mod, target_file, target_py, base_url, api_key, model)
                    return c, None, m
                elif arm == "B4_agentless":
                    c, m = run_B4_agentless(src, focal_mod, target_file, target_py, base_url, api_key, model)
                    return c, None, m
                elif arm == "B9_advertest":
                    rc_, fc_, m = run_B9_advertest(src, focal_mod, target_file, target_py, base_url, api_key, model)
                    return rc_, fc_, m
                elif arm == "B10_ach":
                    c, m = run_B10_ach(src, focal_mod, target_file, target_py, base_url, api_key, model)
                    return c, None, m
                elif arm == "BASE_Extra4":
                    assert base_state is not None
                    c, m = run_p3_base_extra4(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget)
                    return c, None, m
                elif arm == "G2_clean_fresh":
                    assert base_state is not None
                    c, m = run_p3_g2_clean_fresh(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget)
                    return c, None, m
                elif arm == "FixedContract_EqGate":
                    assert base_state is not None
                    c, m = run_p3_fixed_contract_eqgate(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget)
                    return c, None, m
                elif arm == "QuProbe_v41_raw":
                    assert base_state is not None
                    c, m = run_p3_quprobe_v41_raw(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget)
                    return c, None, m
                elif arm == "QuProbe_v5_diag_fixed_obs":
                    assert base_state is not None
                    c, m = run_p3_quprobe_v5(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_equiv_gate=True, enable_adaptive_obs=False)
                    return c, None, m
                elif arm == "QuProbe_v5_no_eqgate":
                    assert base_state is not None
                    c, m = run_p3_quprobe_v5(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_equiv_gate=False, enable_adaptive_obs=True)
                    return c, None, m
                elif arm == "QuProbe_v5":
                    assert base_state is not None
                    c, m = run_p3_quprobe_v5(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_equiv_gate=True, enable_adaptive_obs=True)
                    return c, None, m
                elif arm == "QSemCov_no_EqGate":
                    assert base_state is not None
                    c, m = run_p3_qsemcov(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_qsemcov=True, enable_equiv_gate=False)
                    return c, None, m
                elif arm == "QSemCov_Full":
                    assert base_state is not None
                    c, m = run_p3_qsemcov(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_qsemcov=True, enable_equiv_gate=True)
                    return c, None, m
                raise ValueError(f"Unsupported real-bug arm: {arm}")

            code, filt_code, meta = _invoke()
            if _is_infra_white_sheet(code, meta):
                time.sleep(2.5)
                code, filt_code, meta = _invoke()
                meta["infra_retry_count"] = 1
            else:
                meta["infra_retry_count"] = 0

            base_fns = set(base_state.get("base_test_names") or []) if base_state is not None else None

            def _save_arm(save_name: str, tcode: str) -> dict[str, Any]:
                adir = runs_dir / save_name
                adir.mkdir(parents=True, exist_ok=True)
                (adir / f"{bid}.py").write_text(tcode or "", encoding="utf-8")
                grade = grade_real_bug_suite(tcode or "", ctx, base_test_names=base_fns)
                rec = {
                    "arm": save_name,
                    "bug_id": bid,
                    "tier": bug["tier"],
                    "framework": bug["framework"],
                    "stratum": bug["stratum"],
                    "focal_module": focal_mod,
                    "overlaps": bug.get("overlaps", {}),
                    "gen_meta": meta,
                    **grade,
                }
                (adir / f"{bid}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                eq = grade.get("equiv_fp") or {}
                eq_s = (f"{eq['total_false_positives']}/{eq['total_triggered_checks']}"
                        if eq.get("incomplete") is False else "incomplete")
                print(
                    f"    -> {save_name:20s} | {bid:32s} | Fix3x={int(grade['fix_replay']['pass_3x'])} "
                    f"P2F={int(grade['strict_3x_p2f'])} (PO={int(grade['po_strict_3x_p2f'])}) | "
                    f"EqFP={eq_s} | tok={meta.get('total_tokens', 0)//1000}k diag={meta.get('diag_probe_wall_sec', 0.0):.1f}s",
                    flush=True,
                )
                return rec

            if arm == "B9_advertest":
                results.append(_save_arm("B9_advertest_raw", code))
                results.append(_save_arm("B9_advertest", filt_code or ""))
            else:
                results.append(_save_arm(arm, code))
    finally:
        if prev_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prev_pp
        shutil.rmtree(hook_td, ignore_errors=True)
    return results


# ---------------------------------------------------------------------------
# 0-API Dry-Run Isolation & Replay Audit (1 sample bug per tier: T1, T2A, T2B)
# ---------------------------------------------------------------------------

def run_dry_run_audit(bugs: list[dict[str, Any]], gold_index: dict[tuple[str, str], dict[str, Any]], snap_root: Path) -> None:
    """Verify exact 3-tier isolation, PYTHONPATH sitecustomize redirect, noop 0% FP, and real witness 3/3 P2F (0 API)."""
    from audit_real_bugs_47 import extract_smoke_tests_from_py

    smoke_map: dict[str, str] = {}
    for py_p in (
        ROOT / "quantum_edit_pilot" / "heldout_benchmark_v1" / "build_and_verify_heldout.py",
        ROOT / "quantum_edit_pilot" / "strict_unseen_v2" / "build_and_verify_strict_v2.py",
        ROOT / "quantum_edit_pilot" / "strict_unseen_v2" / "verify_final_new10.py",
    ):
        if py_p.exists():
            smoke_map.update(extract_smoke_tests_from_py(py_p))

    # Pick 1 clean bug from each tier (preferring hard rc-fail witness where available)
    samples: list[dict[str, Any]] = []
    for tier in ("T1_TRUE_DUAL_COMMIT", "T2A_QISKIT_REV_PATCH", "T2B_LOCAL_SINGLE_FILE"):
        cands = [b for b in bugs if b["tier"] == tier]
        if tier == "T2A_QISKIT_REV_PATCH":
            hard = [b for b in cands if b.get("gate_c_3x_hard_rc_fail")]
            cands = hard or cands
        if tier == "T2B_LOCAL_SINGLE_FILE":
            cands = [b for b in cands if b["bug_id"] in smoke_map] or cands
        if cands:
            samples.append(cands[0])

    print(f"=== 0-API 3-TIER DRY-RUN ISOLATION AUDIT ({len(samples)} sample bugs) ===", flush=True)
    all_ok = True
    for bug in samples:
        t0 = time.perf_counter()
        ctx = materialize_bug_context(bug, gold_index, snap_root)
        target_py = Path(ctx["target_python"])
        fm = ctx["focal_module"]

        # 1. Verify sitecustomize hook redirects import to exact expected fix file!
        with tempfile.TemporaryDirectory(prefix="rb_dryhook_") as hk:
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            if ctx["fix_extra_sys_path"] or ctx["fix_overrides"]:
                _make_sitecustomize_hook(Path(hk), ctx["fix_extra_sys_path"], ctx["fix_overrides"])
                env["PYTHONPATH"] = str(Path(hk).resolve())
            proc = subprocess.run(
                [str(target_py), "-c", f"import importlib, pathlib, sys; importlib.import_module({fm!r}); print(pathlib.Path(sys.modules[{fm!r}].__file__).resolve())"],
                env=env, capture_output=True, text=True, timeout=45,
            )
            resolved_fix = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
            expected_fix = str(Path(ctx["target_file_fix"]).resolve())
            path_match = (proc.returncode == 0) and (resolved_fix.lower() == expected_fix.lower())

        # 2. Verify noop test passes 3/3 on BOTH fix and bug (P2F MUST be False!)
        noop_code = f"import {fm}\n\ndef test_noop():\n    assert True\n"
        g_noop = grade_real_bug_suite(noop_code, ctx)
        noop_ok = bool(g_noop["fix_replay"]["pass_3x"]) and bool(g_noop["bug_replay"]["pass_3x"]) and (not g_noop["strict_3x_p2f"])

        # 3. For T2B, also verify real witness achieves strict 3/3 P2F=True!
        wit_note = "N/A"
        wit_ok = True
        if bug["tier"] == "T2B_LOCAL_SINGLE_FILE" and bug["bug_id"] in smoke_map:
            g_wit = grade_real_bug_suite(smoke_map[bug["bug_id"]], ctx)
            wit_ok = bool(g_wit["strict_3x_p2f"])
            wit_note = f"fix={g_wit['fix_replay']['rcs']}, bug={g_wit['bug_replay']['rcs']}, P2F={g_wit['strict_3x_p2f']}"

        ok = path_match and noop_ok and wit_ok
        all_ok = all_ok and ok
        wall = round(time.perf_counter() - t0, 1)
        print(
            f"  [{bug['tier']:21s}] {bug['bug_id']:28s} | hook_match={path_match} | "
            f"noop_fix={g_noop['fix_replay']['rcs']} noop_bug={g_noop['bug_replay']['rcs']} | "
            f"witness=({wit_note}) | {'PASS' if ok else 'FAIL'} ({wall}s)",
            flush=True,
        )
        if not path_match:
            print(f"    expected={expected_fix}\n    got     ={resolved_fix}\n    stderr  ={proc.stderr[-250:]}", flush=True)

    # 4. Adversarial Counterexample A (Fixture setup-error false hit) & B (Flaky non-overlapping union failure)
    print("\n=== 0-API ADVERSARIAL FALSE-HIT REGRESSION CHECKS ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="rb_adv_check_") as atd:
        atd_p = Path(atd)
        fix_mod = atd_p / "fix_dummy.py"
        bug_mod = atd_p / "bug_dummy.py"
        fix_mod.write_text("PRIVATE_FIXTURE_FLAG = True\ndef compute(x):\n    return x + 1\n", encoding="utf-8")
        bug_mod.write_text("def compute(x):\n    return x + 1\n", encoding="utf-8")
        setup_test = (
            "import pytest\nimport dummy_adv_mod\n\n"
            "@pytest.fixture\ndef need_private_flag():\n"
            "    assert getattr(dummy_adv_mod, 'PRIVATE_FIXTURE_FLAG', False)\n\n"
            "def test_body_never_fails(need_private_flag):\n"
            "    assert dummy_adv_mod.compute(1) == 2\n"
        )
        adv_ctx = {
            "focal_module": "dummy_adv_mod",
            "target_python": str(VENV_MAP["qiskit"]),
            "fix_extra_sys_path": [],
            "bug_extra_sys_path": [],
            "fix_overrides": {"dummy_adv_mod": str(fix_mod)},
            "bug_overrides": {"dummy_adv_mod": str(bug_mod)},
        }
        g_setup = grade_real_bug_suite(setup_test, adv_ctx)
        setup_rejected = (
            g_setup["fix_replay"]["pass_3x"]
            and g_setup["bug_replay"]["rcs"] == [1, 1, 1]
            and bool(g_setup["bug_replay"]["setup_errors_union"])
            and not g_setup["bug_replay"]["clean_fail_3x"]
            and not g_setup["strict_3x_p2f"]
        )
        print(
            f"  [ADV-A Setup-Error Counterexample] fix={g_setup['fix_replay']['rcs']} bug={g_setup['bug_replay']['rcs']} "
            f"setup_errs={g_setup['bug_replay']['setup_errors_union']} clean_fail={g_setup['bug_replay']['clean_fail_3x']} "
            f"P2F={g_setup['strict_3x_p2f']} -> {'PASS' if setup_rejected else 'FAIL'}",
            flush=True,
        )

        # Adversarial B: flaky non-overlapping union (test_a fails run 1, test_b fails run 2, test_c fails run 3)
        ctr_file = atd_p / "run_counter.txt"
        ctr_file.write_text("0", encoding="utf-8")
        flaky_test = (
            f"from pathlib import Path\n"
            f"CTR = Path({str(ctr_file)!r})\n"
            f"IDX = int(CTR.read_text().strip())\n"
            f"CTR.write_text(str(IDX + 1))\n"
            f"def test_flaky_0(): assert IDX != 0\n"
            f"def test_flaky_1(): assert IDX != 1\n"
            f"def test_flaky_2(): assert IDX != 2\n"
        )
        r_flaky = run_pytest_replay_3x(flaky_test, VENV_MAP["qiskit"], [], {})
        flaky_rejected = (
            r_flaky["rcs"] == [1, 1, 1]
            and len(r_flaky["failed_tests_union"]) == 3
            and len(r_flaky["consistent_call_failed_3x"]) == 0
            and not r_flaky["clean_fail_3x"]
        )
        print(
            f"  [ADV-B Flaky-Union Counterexample] rcs={r_flaky['rcs']} union={r_flaky['failed_tests_union']} "
            f"intersection={r_flaky['consistent_call_failed_3x']} clean_fail={r_flaky['clean_fail_3x']} "
            f"-> {'PASS' if flaky_rejected else 'FAIL'}",
            flush=True,
        )

        # Adversarial C: two pytest classes sharing identical method name `test_contract`
        # (Fix passes ONLY TestA::test_contract, Bug fails ONLY TestB::test_contract -> NO single test went P->F!)
        fix_cls_mod = atd_p / "fix_cls_dummy.py"
        bug_cls_mod = atd_p / "bug_cls_dummy.py"
        fix_cls_mod.write_text("IS_FIXED = True\n", encoding="utf-8")
        bug_cls_mod.write_text("IS_FIXED = False\n", encoding="utf-8")
        same_name_test = (
            "import pytest\nimport dummy_cls_mod\n\n"
            "class TestA:\n"
            "    def test_contract(self):\n"
            "        assert True\n\n"
            "class TestB:\n"
            "    def test_contract(self):\n"
            "        if dummy_cls_mod.IS_FIXED:\n"
            "            pytest.skip('skipped on fix')\n"
            "        assert False\n"
        )
        cls_ctx = {
            "focal_module": "dummy_cls_mod",
            "target_python": str(VENV_MAP["qiskit"]),
            "fix_extra_sys_path": [],
            "bug_extra_sys_path": [],
            "fix_overrides": {"dummy_cls_mod": str(fix_cls_mod)},
            "bug_overrides": {"dummy_cls_mod": str(bug_cls_mod)},
        }
        g_cls = grade_real_bug_suite(same_name_test, cls_ctx)
        cls_rejected = (
            g_cls["fix_replay"]["pass_3x"]
            and g_cls["fix_replay"]["consistent_call_passed_3x"] == ["TestA::test_contract"]
            and g_cls["bug_replay"]["consistent_call_failed_3x"] == ["TestB::test_contract"]
            and len(g_cls["strict_3x_p2f_tests"]) == 0
            and not g_cls["strict_3x_p2f"]
        )
        print(
            f"  [ADV-C Same-Name Diff-Class]       fix_passed={g_cls['fix_replay']['consistent_call_passed_3x']} "
            f"bug_failed={g_cls['bug_replay']['consistent_call_failed_3x']} "
            f"p2f_tests={g_cls['strict_3x_p2f_tests']} P2F={g_cls['strict_3x_p2f']} -> {'PASS' if cls_rejected else 'FAIL'}",
            flush=True,
        )
        all_ok = all_ok and setup_rejected and flaky_rejected and cls_rejected

    if not all_ok:
        raise SystemExit(1)
    print("=== ALL 3 TIERS + 3 ADVERSARIAL COUNTEREXAMPLES PASSED 0-API AUDIT ===", flush=True)


# ---------------------------------------------------------------------------
# Stratified Offline Report Generator (--report-only, 0 API)
# ---------------------------------------------------------------------------

def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    num = sum(math.comb(n, i) for i in range(k + 1))
    return round(min(1.0, 2.0 * num / (2.0 ** n)), 4)


def _replay_issue(record: dict[str, Any]) -> str | None:
    """Screen cached evidence too, including historical records with technical exit codes."""
    for prefix in ("", "po_"):
        fix = record.get(prefix + "fix_replay")
        bug = record.get(prefix + "bug_replay")
        if prefix and fix is None and (record.get("fix_replay") or {}).get("pass_3x"):
            fix, bug = record["fix_replay"], record.get("bug_replay")
        if not isinstance(fix, dict) or not isinstance(bug, dict):
            return "missing replay"
        for run in (fix, bug):
            rcs = run.get("rcs")
            if (not isinstance(rcs, list) or (rcs and len(rcs) != N_REPEATS)
                    or any(rc not in (0, 1) for rc in rcs) or run.get("incomplete")
                    or run.get("setup_errors_union") or run.get("teardown_errors_union")
                    or run.get("invalid_call_failures_union")):
                return "incomplete replay"
        if fix.get("pass_3x") and (fix["rcs"] != [0] * N_REPEATS or not bug["rcs"]):
            return "inconsistent fixed replay"
        if record[prefix + "strict_3x_p2f"]:
            if not fix.get("pass_3x") or not bug.get("clean_fail_3x") or bug["rcs"] != [1] * N_REPEATS:
                return "unsupported P2F"
            if "incomplete" in bug or "consistent_call_failed_3x" in bug:
                common = set(fix.get("consistent_call_passed_3x") or []) & set(bug.get("consistent_call_failed_3x") or [])
                if not common or common != set(record.get(prefix + "strict_3x_p2f_tests") or []):
                    return "missing P2F witness"
            for det in (bug.get("call_failure_details") or {}).values():
                if det.get("exc_type") in {"ImportError", "ModuleNotFoundError", "TimeoutError", "FileNotFoundError",
                                           "NameError", "SyntaxError", "MemoryError", "SystemExit"}:
                    return "invalid call failure"
    return None


def generate_real_bugs_report(
    bugs: list[dict[str, Any]],
    runs_dir: Path,
    out_dir: Path,
    manifest_path: Path,
    model_label: str = "DeepSeek",
    *,
    expected_arms: list[str] | None = None,
    task_errors: list[str] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Render everything before replacing any report or blind-review material.
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".rb_report_") as td:
        stage = Path(td)
        summary = _render_real_bugs_report(bugs, runs_dir, stage, manifest_path, model_label,
                                           out_dir, expected_arms, task_errors or [])
        dest = out_dir
        if summary["report_status"] == "progress":
            dest = out_dir / "progress"
        dest.mkdir(exist_ok=True)
        files = sorted(stage.iterdir(), key=lambda p: p.name == "POST_RUN_FINAL_SHA256.json")
        backups = stage / "backups"
        backups.mkdir()
        seal = dest / "POST_RUN_FINAL_SHA256.json"
        installed = []
        for f in files:
            if (dest / f.name).is_file() and f.name != seal.name:
                shutil.copyfile(dest / f.name, backups / f.name)
        if seal.is_file():
            os.replace(seal, backups / seal.name)
        try:
            for f in files:
                os.replace(f, dest / f.name)
                installed.append(f.name)
        except OSError:
            for name in reversed(installed):
                if (backups / name).exists():
                    os.replace(backups / name, dest / name)
                else:
                    (dest / name).unlink()
            if (backups / seal.name).exists():
                os.replace(backups / seal.name, seal)
            raise
    print(f"[REPORT] {summary['report_status']} -> {dest / 'REAL_BUGS_EVAL_REPORT.md'}", flush=True)
    return summary


def _render_real_bugs_report(bugs, runs_dir, out_dir, manifest_path, model_label,
                             master_dir, expected_arms, task_errors):
    generated_at = datetime.now().isoformat(timespec="seconds")

    freeze = master_dir / "PRE_RUN_FREEZE_SHA256.json"
    frozen_arms = json.loads(freeze.read_text(encoding="utf-8")).get("arms") if freeze.is_file() else []
    plan = expected_arms if expected_arms is not None else frozen_arms
    arms = set(plan or ())
    if not plan and expected_arms is None and runs_dir.is_dir():
        arms = {p.name for p in runs_dir.iterdir() if p.is_dir()}
    if "B9_advertest" in arms:
        arms.add("B9_advertest_raw")
    discovered = [a for a in REPORT_ARM_ORDER if a in arms] + sorted(arms - set(REPORT_ARM_ORDER))
    issues = list(task_errors)
    manifest_ids = {b["bug_id"] for b in json.loads(manifest_path.read_text(encoding="utf-8"))["bugs"]}
    subset = {b["bug_id"] for b in bugs} != manifest_ids
    subset |= not set(frozen_arms or ()).issubset(arms)
    previous = master_dir / "real_bugs_statistical_summary.json"
    if previous.is_file():
        subset |= not set(json.loads(previous.read_text(encoding="utf-8")).get("arms", {})).issubset(arms)
    unverified = []

    recs_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    provenance_rows: list[dict[str, Any]] = []
    for arm in discovered:
        recs_by_arm[arm] = {}
        for b in bugs:
            bid = b["bug_id"]
            jp = runs_dir / arm / f"{bid}.json"
            try:
                r = json.loads(jp.read_text(encoding="utf-8"))
                if (not isinstance(r, dict) or r.get("arm") != arm or r.get("bug_id") != bid
                        or not all(type(r.get(k)) is bool for k in ("strict_3x_p2f", "po_strict_3x_p2f"))):
                    raise ValueError("missing or mismatched replay record")
            except (OSError, ValueError) as exc:
                issues.append(f"{arm}/{bid}: {exc}")
                continue
            replays = [r.get(k) or {} for k in ("fix_replay", "bug_replay", "po_fix_replay", "po_bug_replay")]
            reason = _replay_issue(r)
            if reason:
                issues.append(f"{arm}/{bid}: {reason}")
                continue
            recs_by_arm[arm][bid] = r
            gm = r.get("gen_meta") or {}
            eq = r.get("equiv_fp") or r.get("fix_equiv_fp") or {}
            if (not isinstance(eq, dict) or eq.get("error") or eq.get("incomplete") or
                    ("incomplete" in eq and not is_complete_equiv_fp(eq)) or
                    not all(type(eq.get(k)) is int for k in ("total_false_positives", "total_triggered_checks"))):
                issues.append(f"{arm}/{bid}: incomplete EqFP")
                eq = {}
            elif eq.get("incomplete") is not False or any("incomplete" not in v for v in replays):
                unverified.append(f"{arm}/{bid}")
            r["equiv_fp"] = eq
            p3e = r.get("p3_equiv_fp") or {}
            provenance_rows.append({
                "arm": arm,
                "bug_id": bid,
                "tier": b["tier"],
                "framework": b["framework"],
                "stratum": b["stratum"],
                "focal_module": b["focal_module"],
                "overlap_exp1": bool((b.get("overlaps") or {}).get("overlap_exp1")),
                "overlap_pilot": bool((b.get("overlaps") or {}).get("overlap_pilot")),
                "fix_pass_3x": bool((r.get("fix_replay") or {}).get("pass_3x")),
                "strict_3x_p2f": bool(r.get("strict_3x_p2f")),
                "po_strict_3x_p2f": bool(r.get("po_strict_3x_p2f")),
                "equiv_fp": eq.get("total_false_positives"),
                "equiv_trig": eq.get("total_triggered_checks"),
                "p3_equiv_fp": p3e.get("p3_total_fp") if eq else None,
                "p3_equiv_trig": p3e.get("p3_total_triggered") if eq else None,
                "total_tokens": int(gm.get("total_tokens") or 0),
                "p3_tokens": int(gm.get("p3_tokens") or 0),
                "diag_probe_wall_sec": float(gm.get("diag_probe_wall_sec") or 0.0),
                "gen_wall_sec": float(gm.get("gen_wall_sec") or 0.0),
            })

    planned_complete = bool(bugs and arms) and not issues
    status = "final" if plan and planned_complete and not unverified and not subset else "progress"
    # Historical records can still be rebuilt for blind review in a clean output
    # directory. Their pytest evidence predates the new checks, so never seal them.
    if planned_complete and unverified and not subset and not (master_dir / "POST_RUN_FINAL_SHA256.json").exists():
        status = "historical"
    summary: dict[str, Any] = {
        "report_status": status, "planned_complete": planned_complete, "planned_pairs": len(bugs) * len(arms),
        "issues": issues, "unverified_legacy_records": unverified,
        "generated_at": generated_at,
        "model": model_label,
        "protocol": "Regression Protection (Post-Fix -> Pre-Fix 3/3 P->F Replay, zero contact with base_commit/diff/gold_test)",
        "total_bugs": len(bugs),
        "arms": {},
        "paired_mcnemar_vs_quprobe_v5": {},
        "paired_mcnemar_vs_qsemcov": {},
        "by_framework": {},
        "by_tier": {},
    }

    md: list[str] = [
        f"# Battlefield 2A — Real Historical Quantum Bugs ({status}, `{model_label}`)",
        "",
        f"- Generated {generated_at}. Selected {len(bugs)} bugs across {len(arms)} arms. "
        f"Recorded {len(issues)} evaluation issues and {len(unverified)} legacy records.",
        "- **Protocol**: Explicitly **Regression Protection** (`Post-Fix -> Pre-Fix Replay`, same as DSpot / Meta ACH). Generators see ONLY `fix_commit` focal source; strict `3/3 PASS` on `fix_commit` -> `3/3 clean FAIL (rc==1)` on `base_commit` + `Equiv-FP%` on `fix_commit`.",
        "",
        "## Table 1: Overall & Stratified Detection (`PO 3/3 P->F` & `Full 3/3 P->F` & `Equiv-FP%`)",
        "",
        "| Arm | n | Fix 3/3 PASS | **All (PO / Full)** | Quantum-core | Framework-eng | Disjoint | All-EqFP | P3-EqFP | Avg Tok (P3) | Diag(s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for arm in discovered:
        rmap = recs_by_arm[arm]
        if not rmap:
            continue
        n = len(rmap)
        fix_ok = sum(1 for r in rmap.values() if (r.get("fix_replay") or {}).get("pass_3x"))
        full_hit = sum(1 for r in rmap.values() if r.get("strict_3x_p2f"))
        po_hit = sum(1 for r in rmap.values() if r.get("po_strict_3x_p2f"))

        qc_bugs = [b["bug_id"] for b in bugs if b["stratum"] == "quantum-core" and b["bug_id"] in rmap]
        fe_bugs = [b["bug_id"] for b in bugs if b["stratum"] != "quantum-core" and b["bug_id"] in rmap]
        dj_bugs = [
            b["bug_id"] for b in bugs
            if not (b.get("overlaps") or {}).get("overlap_exp1")
            and not (b.get("overlaps") or {}).get("overlap_pilot")
            and b["bug_id"] in rmap
        ]
        qc_hit = sum(1 for bid in qc_bugs if rmap[bid].get("po_strict_3x_p2f"))
        fe_hit = sum(1 for bid in fe_bugs if rmap[bid].get("po_strict_3x_p2f"))
        dj_hit = sum(1 for bid in dj_bugs if rmap[bid].get("po_strict_3x_p2f"))

        eq_fp = sum(int((r.get("equiv_fp") or {}).get("total_false_positives") or 0) for r in rmap.values())
        eq_tr = sum(int((r.get("equiv_fp") or {}).get("total_triggered_checks") or 0) for r in rmap.values())
        eq_s = f"{eq_fp}/{eq_tr} ({100*eq_fp/eq_tr:.1f}%)" if eq_tr > 0 else "N/A"

        p3_fp = sum(int((r.get("p3_equiv_fp") or {}).get("p3_total_fp") or 0) for r in rmap.values())
        p3_tr = sum(int((r.get("p3_equiv_fp") or {}).get("p3_total_triggered") or 0) for r in rmap.values())
        p3_s = f"{p3_fp}/{p3_tr} ({100*p3_fp/p3_tr:.1f}%)" if p3_tr > 0 else "N/A"
        eq_missing = sum(not r["equiv_fp"] for r in rmap.values())
        if eq_missing:
            eq_fp = eq_tr = p3_fp = p3_tr = None
            eq_s = p3_s = f"incomplete ({eq_missing}/{n})"

        tok_k = sum(int((r.get("gen_meta") or {}).get("total_tokens") or 0) for r in rmap.values()) / n / 1000.0
        p3_tok_k = sum(int((r.get("gen_meta") or {}).get("p3_tokens") or 0) for r in rmap.values()) / n / 1000.0
        diag_s = sum(float((r.get("gen_meta") or {}).get("diag_probe_wall_sec") or 0.0) for r in rmap.values()) / n
        tok_s = f"{tok_k:.1f}k ({p3_tok_k:.1f}k)" if p3_tok_k > 0 else f"{tok_k:.1f}k"

        summary["arms"][arm] = {
            "n": n, "fix_pass_3x": fix_ok,
            "po_p2f": po_hit, "po_p2f_pct": round(100.0 * po_hit / n, 1),
            "full_p2f": full_hit, "full_p2f_pct": round(100.0 * full_hit / n, 1),
            "quantum_core_po_p2f": qc_hit, "quantum_core_n": len(qc_bugs),
            "framework_eng_po_p2f": fe_hit, "framework_eng_n": len(fe_bugs),
            "disjoint44_po_p2f": dj_hit, "disjoint44_n": len(dj_bugs),
            "all_equiv_fp": eq_fp, "all_equiv_trig": eq_tr, "incomplete_eqfp_records": eq_missing,
            "p3_equiv_fp": p3_fp, "p3_equiv_trig": p3_tr,
            "avg_tokens_k": round(tok_k, 1), "avg_p3_tokens_k": round(p3_tok_k, 1), "avg_diag_sec": round(diag_s, 1),
        }
        md.append(
            f"| `{arm}` | {n} | {fix_ok}/{n} ({100*fix_ok/n:.1f}%) | "
            f"**{po_hit}/{n} ({100*po_hit/n:.1f}%)** / {full_hit} | "
            f"**{qc_hit}/{len(qc_bugs)} ({100*qc_hit/max(len(qc_bugs),1):.1f}%)** | "
            f"{fe_hit}/{len(fe_bugs)} ({100*fe_hit/max(len(fe_bugs),1):.1f}%) | "
            f"{dj_hit}/{len(dj_bugs)} ({100*dj_hit/max(len(dj_bugs),1):.1f}%) | "
            f"{eq_s} | {p3_s} | {tok_s} | {diag_s:.1f}s |"
        )
    md.append("")

    # Table 2: Paired Exact McNemar Tests (QSemCov_Full and/or QuProbe_v5 vs Every Arm)
    def _emit_rb_mcnemar(primary_arm: str, summary_key: str, heading: str) -> None:
        if primary_arm not in recs_by_arm or not recs_by_arm[primary_arm]:
            return
        md.append(heading)
        md.append("")
        md.append(f"| Comparator | Shared n | All Bugs (both / only_{primary_arm} : only_other, p) | **`quantum-core` (only_{primary_arm} : only_other, p)** | `framework-eng` (only_{primary_arm} : only_other, p) |")
        md.append("| :--- | :---: | :---: | :---: | :---: |")
        prim = recs_by_arm[primary_arm]
        for arm in discovered:
            if arm == primary_arm:
                continue
            other = recs_by_arm[arm]
            shared = [b for b in bugs if b["bug_id"] in prim and b["bug_id"] in other]
            if not shared:
                continue

            def _mc(subset: list[dict[str, Any]]) -> tuple[int, int, int, float]:
                both = sum(1 for b in subset if prim[b["bug_id"]].get("po_strict_3x_p2f") and other[b["bug_id"]].get("po_strict_3x_p2f"))
                o1 = sum(1 for b in subset if prim[b["bug_id"]].get("po_strict_3x_p2f") and not other[b["bug_id"]].get("po_strict_3x_p2f"))
                o2 = sum(1 for b in subset if not prim[b["bug_id"]].get("po_strict_3x_p2f") and other[b["bug_id"]].get("po_strict_3x_p2f"))
                return both, o1, o2, _exact_mcnemar_p(o1, o2)

            b_a, o1_a, o2_a, p_a = _mc(shared)
            b_q, o1_q, o2_q, p_q = _mc([b for b in shared if b["stratum"] == "quantum-core"])
            b_f, o1_f, o2_f, p_f = _mc([b for b in shared if b["stratum"] != "quantum-core"])
            summary[summary_key][arm] = {
                "n": len(shared),
                "all": {"both": b_a, "only_primary": o1_a, "only_v5": o1_a, "only_other": o2_a, "p": p_a},
                "quantum_core": {"both": b_q, "only_primary": o1_q, "only_v5": o1_q, "only_other": o2_q, "p": p_q},
                "framework_eng": {"both": b_f, "only_primary": o1_f, "only_v5": o1_f, "only_other": o2_f, "p": p_f},
            }
            md.append(
                f"| `{arm}` | {len(shared)} | {b_a} / **{o1_a}:{o2_a}** (`p={p_a:.4f}`) | "
                f"**{o1_q}:{o2_q}** (`p={p_q:.4f}`) | {o1_f}:{o2_f} (`p={p_f:.4f}`) |"
            )
        md.append("")

    _emit_rb_mcnemar("QSemCov_Full", "paired_mcnemar_vs_qsemcov", "## Table 2: Paired Exact McNemar Tests (`QSemCov_Full` vs Every Competitor, `PO 3/3 P->F`)")
    _emit_rb_mcnemar("QuProbe_v5", "paired_mcnemar_vs_quprobe_v5", "## Table 2b: Paired Exact McNemar Tests (`QuProbe_v5` vs Every Competitor, `PO 3/3 P->F`)" if "QSemCov_Full" in recs_by_arm and recs_by_arm["QSemCov_Full"] else "## Table 2: Paired Exact McNemar Tests (`QuProbe_v5` vs Every Competitor, `PO 3/3 P->F`)")

    # Table 3: By Framework & By Tier
    if discovered:
        md.append("## Table 3: Breakdown by Framework & Replay Tier (`PO 3/3 P->F`)")
        md.append("")
        md.append("| Arm | Qiskit | QuTiP | PennyLane | Cirq | T1 Dual-Commit | T2A Rev-Patch | T2B Local |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm in discovered:
            rmap = recs_by_arm[arm]
            if not rmap:
                continue
            cells = []
            for fw in ("qiskit", "qutip", "pennylane", "cirq"):
                sub = [b["bug_id"] for b in bugs if b["framework"] == fw and b["bug_id"] in rmap]
                h = sum(1 for bid in sub if rmap[bid].get("po_strict_3x_p2f"))
                cells.append(f"{h}/{len(sub)}" if sub else "—")
            for tier in ("T1_TRUE_DUAL_COMMIT", "T2A_QISKIT_REV_PATCH", "T2B_LOCAL_SINGLE_FILE"):
                sub = [b["bug_id"] for b in bugs if b["tier"] == tier and b["bug_id"] in rmap]
                h = sum(1 for bid in sub if rmap[bid].get("po_strict_3x_p2f"))
                cells.append(f"{h}/{len(sub)}" if sub else "—")
            md.append(f"| `{arm}` | " + " | ".join(cells) + " |")
        md.append("")

    # Save provenance + manual blind-audit sheet + SHA-256 receipts
    (out_dir / "RUN_PROVENANCE_MANIFEST.json").write_text(json.dumps(provenance_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "RUN_PROVENANCE_MANIFEST.csv").open("w", newline="", encoding="utf-8") as cf:
        if provenance_rows:
            w = csv.DictWriter(cf, fieldnames=list(provenance_rows[0].keys()))
            w.writeheader()
            w.writerows(provenance_rows)

    # Export TRUE BLIND manual audit sheet:
    #   1) Hides `arm` behind opaque `blind_case_id`
    #   2) Replaces ALL raw test function names (e.g. `test_qpv5_*`, `test_g2_*`) with neutral IDs `case_test_01..`
    #      in nodeids, exception summaries, and traceback tails so method prefixes CANNOT leak to human reviewers!
    #   3) Treats `REAL_BUGS_MANUAL_VERDICTS.csv` as STRICTLY READ-ONLY (NEVER written/truncated by report rebuilds!)
    #      and emits a separate `REAL_BUGS_MANUAL_VERDICTS_TEMPLATE.csv` for convenience.
    import re as _re
    blind_rows: list[dict[str, Any]] = []
    blind_key: dict[str, dict[str, Any]] = {}
    for arm in discovered:
        for b in bugs:
            bid = b["bug_id"]
            r = recs_by_arm[arm].get(bid)
            if not r or not r.get("po_strict_3x_p2f"):
                continue
            blind_id = hashlib.sha256(f"qprobe_blind_v1::{arm}::{bid}".encode("utf-8")).hexdigest()[:12]
            ev_list = r.get("po_p2f_evidence") or []
            raw_nodeids: list[str] = []
            for t in (r.get("po_strict_3x_p2f_tests") or []):
                if t not in raw_nodeids:
                    raw_nodeids.append(t)
            for e in ev_list:
                et = str(e.get("test") or "")
                if et and et not in raw_nodeids:
                    raw_nodeids.append(et)
            test_id_map: dict[str, str] = {}
            rev_repl: list[tuple[str, str]] = []
            for idx, orig_nid in enumerate(raw_nodeids, start=1):
                neutral = f"case_test_{idx:02d}"
                test_id_map[neutral] = orig_nid
                rev_repl.append((orig_nid, neutral))
                bare = orig_nid.split("::")[-1].split("[")[0]
                if bare and bare != orig_nid:
                    rev_repl.append((bare, neutral))
            rev_repl.sort(key=lambda kv: -len(kv[0]))

            def _scrub_blind_text(txt: str) -> str:
                s = str(txt or "")
                for raw_tok, neu_tok in rev_repl:
                    if raw_tok:
                        s = s.replace(raw_tok, neu_tok)
                # Scrub any remaining method-identifying `test_<prefix>_...` names in tracebacks
                s = _re.sub(r"\btest_[A-Za-z0-9_]+\b", "test_anon", s)
                for method in sorted(discovered, key=len, reverse=True):
                    s = _re.sub(r"(?<!\w)" + _re.escape(method) + r"(?!\w)", "method", s, flags=_re.I)
                return s

            blind_key[blind_id] = {"arm": arm, "bug_id": bid, "test_id_map": test_id_map}
            neutral_nids = [
                next((k for k, v in test_id_map.items() if v == t), "case_test_00")
                for t in (r.get("po_strict_3x_p2f_tests") or [])
            ]
            exc_types = sorted({str(e.get("exc_type") or "") for e in ev_list if e.get("exc_type")})
            exc_msgs = " | ".join(
                f"{_scrub_blind_text(e.get('test', ''))}:{_scrub_blind_text(str(e.get('exc_msg', ''))[:120])}"
                for e in ev_list[:3]
            )
            tb_sample = _scrub_blind_text((ev_list[0].get("tb_tail") or "")[-350:]) if ev_list else ""
            blind_rows.append({
                "blind_case_id": blind_id,
                "bug_id": bid,
                "tier": b["tier"],
                "framework": b["framework"],
                "stratum": b["stratum"],
                "focal_module": b["focal_module"],
                "issue_title": b.get("issue_title", ""),
                "p2f_neutral_test_ids_3x": ";".join(neutral_nids),
                "exc_types": ";".join(exc_types),
                "exc_summary": exc_msgs,
                "tb_tail": tb_sample.replace("\n", " \\n "),
            })
    blind_rows.sort(key=lambda row: row["blind_case_id"])
    blind_fields = [
        "blind_case_id", "bug_id", "tier", "framework", "stratum", "focal_module", "issue_title",
        "p2f_neutral_test_ids_3x", "exc_types", "exc_summary", "tb_tail",
    ]
    with (out_dir / "REAL_BUGS_MANUAL_AUDIT_SHEET_BLIND.csv").open("w", newline="", encoding="utf-8") as af:
        w = csv.DictWriter(af, fieldnames=blind_fields)
        w.writeheader()
        w.writerows(blind_rows)
    (out_dir / "REAL_BUGS_BLIND_KEY.json").write_text(json.dumps(blind_key, indent=2, ensure_ascii=False), encoding="utf-8")

    # Master human verdicts file is STRICTLY READ-ONLY to report rebuilds (ZERO risk of dropping prior verdicts!).
    verdicts_p = master_dir / "REAL_BUGS_MANUAL_VERDICTS.csv"
    existing_verdicts: dict[str, dict[str, str]] = {}
    if verdicts_p.exists():
        with verdicts_p.open("r", newline="", encoding="utf-8") as vf:
            for row in csv.DictReader(vf):
                if row.get("blind_case_id"):
                    existing_verdicts[row["blind_case_id"]] = row
    verdict_counts: Counter[str] = Counter()
    template_rows: list[dict[str, str]] = []
    for br in blind_rows:
        cid = br["blind_case_id"]
        if cid in existing_verdicts:
            vrow = existing_verdicts[cid]
            verdict_counts[str(vrow.get("manual_blind_verdict") or "UNKNOWN")] += 1
            template_rows.append({
                "blind_case_id": cid,
                "bug_id": br["bug_id"],
                "manual_blind_verdict": str(vrow.get("manual_blind_verdict") or "PENDING_MANUAL_BLIND_REVIEW"),
                "reviewer_notes": str(vrow.get("reviewer_notes") or ""),
            })
        else:
            verdict_counts["PENDING_MANUAL_BLIND_REVIEW"] += 1
            template_rows.append({
                "blind_case_id": cid,
                "bug_id": br["bug_id"],
                "manual_blind_verdict": "PENDING_MANUAL_BLIND_REVIEW",
                "reviewer_notes": "",
            })
    with (out_dir / "REAL_BUGS_MANUAL_VERDICTS_TEMPLATE.csv").open("w", newline="", encoding="utf-8") as vf:
        w = csv.DictWriter(vf, fieldnames=["blind_case_id", "bug_id", "manual_blind_verdict", "reviewer_notes"])
        w.writeheader()
        w.writerows(template_rows)
    summary["manual_blind_verdicts"] = {
        "master_verdicts_file_present": verdicts_p.exists(),
        "master_total_saved_rows": len(existing_verdicts),
        "current_subset_verdict_counts": dict(verdict_counts),
    }

    sha_map = {}
    for label, p in [
        ("real_bugs_clean_manifest.json", manifest_path),
        ("qsemcov.py", BENCH_DIR / "qsemcov.py"),
        ("quprobe_v5.py", BENCH_DIR / "quprobe_v5.py"),
        ("quprobe_final.py", BENCH_DIR / "quprobe_final.py"),
        ("equiv_fp_eval.py", BENCH_DIR / "equiv_fp_eval.py"),
        ("run_exp2_eval.py", BENCH_DIR / "run_exp2_eval.py"),
        ("run_real_bugs_eval.py", Path(__file__)),
    ]:
        if p.exists():
            sha_map[label] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out_dir / "real_bugs_statistical_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "REAL_BUGS_EVAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if status == "final":
        output_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out_dir.iterdir()}
        (out_dir / "POST_RUN_FINAL_SHA256.json").write_text(
            json.dumps({"generated_at": generated_at, "files": sha_map, "report_files": output_hashes},
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Battlefield 2A — 46 Real Historical Quantum Bugs Runner & Offline Reporter")
    ap.add_argument("--mode", choices=["ladder", "full", "quantum_core", "qsemcov_ladder", "qsemcov_full"], default="ladder")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--bugs", nargs="*", default=None, help="Filter specific bug_id(s)")
    ap.add_argument("--tiers", nargs="*", default=None, choices=["T1_TRUE_DUAL_COMMIT", "T2A_QISKIT_REV_PATCH", "T2B_LOCAL_SINGLE_FILE"])
    ap.add_argument("--stratum", choices=["all", "quantum-core", "framework-engineering"], default="all")
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--base-budget", type=int, default=8)
    ap.add_argument("--p3-budget", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2, help="Process-isolated worker pool size (default 2)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run-audit", action="store_true", help="0-API 3-tier isolation & replay smoke audit")
    ap.add_argument("--report-only", action="store_true", help="0-API offline report rebuild from cached JSONs")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--runs-dir", type=Path, default=None, help="Override runs_<model> directory (for clean-dir offline verification)")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    manifest_path = args.manifest.resolve() if args.manifest else DEFAULT_MANIFEST
    out_dir = args.out_dir.resolve() if args.out_dir else DEFAULT_OUT_DIR
    snap_root = out_dir / "_snapshots"
    if not args.report_only:
        snap_root.mkdir(parents=True, exist_ok=True)

    mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_bugs: list[dict[str, Any]] = list(mdata["bugs"])
    if args.dry_run_audit:
        run_dry_run_audit(all_bugs, _load_gold_index(), snap_root)
        return

    model_tag = "deepseek" if args.model.lower().startswith("deepseek") else args.model.lower().replace("/", "_")
    runs_dir = args.runs_dir.resolve() if args.runs_dir else (out_dir / f"runs_{model_tag}")

    selected = list(all_bugs)
    if args.bugs:
        wanted = set(args.bugs)
        selected = [b for b in selected if b["bug_id"] in wanted]
    if args.tiers:
        wt = set(args.tiers)
        selected = [b for b in selected if b["tier"] in wt]
    if args.mode == "quantum_core" or args.stratum == "quantum-core":
        selected = [b for b in selected if b["stratum"] == "quantum-core"]
    elif args.stratum == "framework-engineering":
        selected = [b for b in selected if b["stratum"] != "quantum-core"]

    arms = args.arms if args.arms else {
        "full": FULL_ARMS,
        "ladder": LADDER_ARMS,
        "quantum_core": LADDER_ARMS,
        "qsemcov_ladder": QSEMCOV_LADDER_ARMS,
        "qsemcov_full": QSEMCOV_FULL_ARMS,
    }[args.mode]
    if args.report_only:
        generate_real_bugs_report(selected, runs_dir, out_dir, manifest_path, model_label=args.model, expected_arms=arms)
        return
    gold_index = _load_gold_index()

    from run_g1_g2_g3_pilot import sha256_file, sha256_str
    from quprobe_v5 import SHARED_QUANTUM_TOOLBOX
    from run_phase3_baselines import load_env

    env_cfg = load_env(BENCH_DIR / ".env")
    base_url = env_cfg["OPENAI_BASE_URL"]
    api_key = env_cfg["OPENAI_API_KEY"]
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Pre-run SHA-256 freeze receipt (written once, never overwritten)
    pre_fp = out_dir / "PRE_RUN_FREEZE_SHA256.json"
    if not pre_fp.exists():
        pre_fp.write_text(
            json.dumps({
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "protocol": "Regression Protection (Post-Fix -> Pre-Fix 3/3 P->F Replay)",
                "model": args.model,
                "arms": arms,
                "n_bugs": len(selected),
                "base_budget": args.base_budget,
                "p3_budget": args.p3_budget,
                "shared_toolbox_sha256": sha256_str(SHARED_QUANTUM_TOOLBOX),
                "files": {
                    "real_bugs_clean_manifest.json": sha256_file(manifest_path),
                    "qsemcov.py": sha256_file(BENCH_DIR / "qsemcov.py"),
                    "quprobe_v5.py": sha256_file(BENCH_DIR / "quprobe_v5.py"),
                    "quprobe_final.py": sha256_file(BENCH_DIR / "quprobe_final.py"),
                    "equiv_fp_eval.py": sha256_file(BENCH_DIR / "equiv_fp_eval.py"),
                    "run_exp2_eval.py": sha256_file(BENCH_DIR / "run_exp2_eval.py"),
                    "run_real_bugs_eval.py": sha256_file(Path(__file__)),
                },
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # LPT ordering (heaviest focal LOC first)
    selected_lpt = sorted(selected, key=lambda b: -(int(b.get("focal_loc") or 0)))
    print(
        f"=== BATTLEFIELD 2A REAL-BUGS RUNNER | bugs={len(selected_lpt)} | arms={arms} | "
        f"model={args.model} | workers={args.workers} (ProcessPool isolated) | SSE=ON ===",
        flush=True,
    )

    task_errors: list[str] = []
    if args.workers <= 1:
        for b in selected_lpt:
            try:
                _worker_run_bug_arms(
                    b, arms, gold_index, str(runs_dir), str(snap_root),
                    base_url, api_key, args.model, args.base_budget, args.p3_budget, args.force,
                )
            except Exception as exc:
                task_errors.append(f"{b['bug_id']}: {exc}")
                print(f"  [REAL-BUG TASK ERROR] {b['bug_id']}: {exc}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    _worker_run_bug_arms,
                    b, arms, gold_index, str(runs_dir), str(snap_root),
                    base_url, api_key, args.model, args.base_budget, args.p3_budget, args.force,
                ): b["bug_id"]
                for b in selected_lpt
            }
            done = 0
            for f in as_completed(futs):
                done += 1
                bid = futs[f]
                try:
                    f.result()
                except Exception as exc:
                    task_errors.append(f"{bid}: {exc}")
                    print(f"  [REAL-BUG TASK ERROR] {bid}: {exc}", flush=True)
                if done % 4 == 0 and done < len(futs):
                    generate_real_bugs_report(selected, runs_dir, out_dir, manifest_path, model_label=args.model,
                                              expected_arms=arms, task_errors=[*task_errors, "workers still running"])

    summary = generate_real_bugs_report(selected, runs_dir, out_dir, manifest_path, model_label=args.model,
                                        expected_arms=arms, task_errors=task_errors)
    if not summary["planned_complete"] or summary["unverified_legacy_records"]:
        raise SystemExit("Incomplete real-bug evaluation. See the report for the affected records.")


if __name__ == "__main__":
    main()
