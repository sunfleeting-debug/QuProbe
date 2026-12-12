#!/usr/bin/env python3
"""0-API Local De-Mining & 3/3 P->F Gate Audit for All 47 Real Quantum Bugs.

Read-only on all existing frozen files! Writes outputs exclusively to:
  quantum_testgen_bench/real_bugs_demined_v1/
    - real_bugs_47_audit_report.md
    - real_bugs_47_audit.json
    - real_bugs_clean_manifest.json
    - FREEZE_SHA256.json

Audits all 47 candidate real bugs across 4 quantum frameworks:
  - Tier-1 (13): PennyLane (8) + Cirq (5) TRUE dual-commit git-archive replay (quantumswe_gold_v2)
  - Tier-2A (6): Qiskit 2.6.2 reverse-patch replay (quantumswe_gold_v2)
  - Tier-2B (28): Local Qiskit (14) + QuTiP (14) single-file before/after replay
                  (18 from heldout_benchmark_v1 + 10 from strict_unseen_v2)

Five Automated De-Mining Gates (0 LLM calls):
  Gate A (Diff & Noise Audit)     : Non-empty executable Python diff, single vs multi-file,
                                    error-message-string-only check, focal LOC.
  Gate B (Clean Import / No-Op)   : Bare `import <focal_module>` + `test_noop()` must PASS
                                    on BOTH Fixed and Buggy (blocks fake import-crash detections!).
  Gate C (Strict 3/3 P->F Gate)   : Witness/official test must pass 3/3 on Fixed and fail 3/3
                                    on Buggy with zero load errors (Tier-2B also verified via
                                    the exact pytest MUTANT_WORKER_SCRIPT used in evaluation!).
  Gate D (Overlap Transparency)   : Flags exact module overlap with Exp1 (12Q), Pilot (6Q),
                                    and cleanroom_holdout_v1 (20Q).
  Gate E (Pre-Run Stratification) : Objective pre-run `quantum-core` vs `framework-engineering`
                                    labeling to prevent signal-to-noise dilution.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parent.parent
BENCH_DIR = WORKSPACE / "quantum_testgen_bench"
OUT_DIR = BENCH_DIR / "real_bugs_demined_v1"

sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(WORKSPACE / "quantum_edit_pilot" / "heldout_benchmark_v1"))

from eval_heldout_runner import python_for_framework, run_test_in_subprocess
from fair_harness import MUTANT_WORKER_SCRIPT

QISKIT_PY = WORKSPACE / ".venv-quantum" / "Scripts" / "python.exe"
QUTIP_PY = WORKSPACE / ".venv-qutip" / "Scripts" / "python.exe"
PL_CIRQ_PY = WORKSPACE / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe"
QUANTUMSWE_FW = WORKSPACE / "external_repos" / "QuantumSWE" / "quantumswe" / "framework"
GOLD_MANIFEST = BENCH_DIR / "quantumswe_gold_v2" / "quantumswe_gold_manifest.json"
HELDOUT18_JSON = WORKSPACE / "quantum_edit_pilot" / "heldout_benchmark_v1" / "benchmark_heldout_v1.json"
STRICT10_JSON = WORKSPACE / "quantum_edit_pilot" / "strict_unseen_v2" / "benchmark_new10_strict.json"

N_REPEATS = 3
SUBPROC_TIMEOUT = 60


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def load_overlap_sets() -> dict[str, set[str]]:
    res: dict[str, set[str]] = {"exp1_12q": set(), "pilot_6q": set(), "holdout_20q": set()}
    p_exp1 = BENCH_DIR / "exp1_motivation_v3" / "exp1_manifest.json"
    if p_exp1.exists():
        d = json.loads(p_exp1.read_text(encoding="utf-8"))
        res["exp1_12q"] = {m["module_import"] for m in d.get("quantum_modules", [])}
    p_pil = BENCH_DIR / "pilot_g1_g2_g3_v1" / "PRE_RUN_FREEZE_SHA256.json"
    if p_pil.exists():
        d = json.loads(p_pil.read_text(encoding="utf-8"))
        res["pilot_6q"] = set(d.get("selected_modules", []))
    p_ho = BENCH_DIR / "cleanroom_holdout_v1" / "holdout_20q_10c_manifest.json"
    if p_ho.exists():
        d = json.loads(p_ho.read_text(encoding="utf-8"))
        res["holdout_20q"] = {m["module_import"] for m in d.get("quantum_modules", [])}
    return res


def extract_smoke_tests_from_py(py_path: Path) -> dict[str, str]:
    """Parse Python spec files via AST (zero execution) to extract {id: smoke_test}."""
    src = py_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            rec: dict[str, Any] = {}
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Constant):
                    rec[k.value] = v.value
            if "id" in rec and "smoke_test" in rec and isinstance(rec["smoke_test"], str):
                found[str(rec["id"])] = rec["smoke_test"]
    return found


def strip_comments_docstrings_ast(src: str) -> str | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    return ast.dump(tree, include_attributes=False)


def analyze_two_files_diff(before_src: str, after_src: str) -> dict[str, Any]:
    diff_lines = list(
        difflib.unified_diff(
            before_src.splitlines(),
            after_src.splitlines(),
            fromfile="before.py",
            tofile="after.py",
            lineterm="",
            n=1,
        )
    )
    added = [l[1:] for l in diff_lines if l.startswith("+") and not l.startswith("+++")]
    removed = [l[1:] for l in diff_lines if l.startswith("-") and not l.startswith("---")]

    c_before = strip_comments_docstrings_ast(before_src)
    c_after = strip_comments_docstrings_ast(after_src)
    ast_equal = (c_before is not None and c_after is not None and c_before == c_after)

    # Heuristic: check if ALL changed executable lines are purely error/warning message strings
    changed_nonempty = [l.strip() for l in (added + removed) if l.strip() and not l.strip().startswith("#")]
    msg_only_pat = re.compile(r'^(raise\s+\w+\(|warnings\.warn\(|f?["\'])')
    possibly_msg_only = bool(changed_nonempty) and all(msg_only_pat.search(l) for l in changed_nonempty)

    return {
        "added_lines": len(added),
        "removed_lines": len(removed),
        "ast_code_changed": not ast_equal,
        "possibly_msg_only": possibly_msg_only,
        "diff_preview": "\n".join(diff_lines[:24]),
    }


def analyze_witness_test_style(test_code: str) -> dict[str, Any]:
    """Check whether witness test asserts specific error-message regexes vs behavior."""
    has_match_regex = bool(re.search(r"match\s*=\s*['\"rf]", test_code))
    has_raises = bool(re.search(r"pytest\.raises|except\s+\w+", test_code))
    has_numeric_assert = bool(re.search(r"allclose|isclose|almost_equal|np\.|math\.|abs\(|isherm|isunitary|global_phase", test_code))
    return {
        "has_match_regex": has_match_regex,
        "has_raises": has_raises,
        "has_numeric_or_quantum_assert": has_numeric_assert,
    }


def classify_tier2b_stratum(bug: dict[str, Any]) -> tuple[str, str]:
    """Deterministic pre-run stratification for the 28 local Qiskit/QuTiP Track B bugs."""
    bid = bug["id"].lower()
    dom = (bug.get("domain") or "").lower()

    # Explicitly engineering/framework-level bugs (padding, env seed, generic blueprint/error text)
    if any(k in bid for k in ("bit_array_padding", "env_seed", "blueprint_compose", "twirling_err")):
        return "framework-engineering", f"framework/API/container contract ({dom})"
    # Everything else in the 28 Qiskit/QuTiP set is core quantum physics/algebra/transpiler semantics:
    # global phase (#16201, #16215, #16323), bures_nan, isherm, isunitary, clebsch, rand_dm,
    # propagator_negtime, superop, mcsolve, heom, coeff, steadystate, ohmic, qdrift,
    # initializer_uncompute, boolean_oracle, multiplier_trunc, opt_swap_measure, opt_annotated, elide_perm
    if any(k in bid for k in ("phase", "bures", "isherm", "isunitary", "clebsch", "rand_dm",
                              "propagator", "superop", "mcsolve", "heom", "statefeedback",
                              "coeff", "steadystate", "ohmic", "qdrift", "initializer",
                              "boolean_oracle", "multiplier", "swap_measure", "annotated", "elide_perm")):
        return "quantum-core", f"quantum math/operator/dynamics/transpiler semantics ({dom})"
    return "framework-engineering", f"default framework ({dom})"


def run_pytest_mut_worker(
    py_exe: Path, module_import: str, override_file: Path, test_code: str, timeout_sec: int = 35
) -> tuple[bool, int, str]:
    """Run test_code via the EXACT fair_harness.MUTANT_WORKER_SCRIPT used in evaluation."""
    with tempfile.TemporaryDirectory(prefix="rb47_pw_", ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        tf = td / "test_witness.py"
        wf = td / "_mut_worker.py"
        tf.write_text(test_code, encoding="utf-8")
        wf.write_text(MUTANT_WORKER_SCRIPT, encoding="utf-8")
        cfg = {
            "module_import": module_import,
            "mutated_file": str(override_file.resolve()),
            "test_file": str(tf),
            "extra_sys_path": [],
        }
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        try:
            proc = subprocess.run(
                [str(py_exe), str(wf), json.dumps(cfg)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                env=env,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            return (proc.returncode == 0), proc.returncode, out.strip()[-400:]
        except subprocess.TimeoutExpired:
            return False, -9, "TIMEOUT"


def run_noop_import_check_direct(
    py_exe: Path,
    module_import: str,
    override_file: Path | None = None,
    cwd: Path | None = None,
    extra_sys_path: list[str] | None = None,
    overrides: dict[str, str] | None = None,
    timeout_sec: int = 45,
) -> tuple[bool, str]:
    """Verify bare import of focal module works cleanly with zero load errors."""
    ov_map: dict[str, str] = {}
    if overrides:
        ov_map.update({k: str(Path(v).resolve()) for k, v in overrides.items()})
    if override_file is not None:
        ov_map[module_import] = str(override_file.resolve())

    code = f"""
import importlib, importlib.abc, importlib.util, sys
for p in {json.dumps(extra_sys_path or [])}:
    if p not in sys.path:
        sys.path.insert(0, p)
target_mod = {json.dumps(module_import)}
ov_map = {json.dumps(ov_map)}
if ov_map:
    class _F(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            fp = ov_map.get(fullname)
            if fp:
                return importlib.util.spec_from_file_location(fullname, fp)
            return None
    for k in list(ov_map.keys()):
        sys.modules.pop(k, None)
    sys.meta_path.insert(0, _F())
importlib.import_module(target_mod)
print("IMPORT_OK")
"""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLBACKEND"] = "Agg"
    if extra_sys_path:
        prev_pp = env.get("PYTHONPATH", "")
        pp = os.pathsep.join(extra_sys_path)
        env["PYTHONPATH"] = (pp + os.pathsep + prev_pp) if prev_pp else pp
    try:
        proc = subprocess.run(
            [str(py_exe), "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            cwd=str(cwd) if cwd else None,
            env=env,
        )
        ok = proc.returncode == 0 and "IMPORT_OK" in (proc.stdout or "")
        err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-350:]
        return ok, ("" if ok else err)
    except subprocess.TimeoutExpired:
        return False, f"IMPORT_TIMEOUT({timeout_sec}s)"


def _audit_tier1_project_group(
    proj: str,
    group_items: list[tuple[int, dict[str, Any]]],
    total_t1: int,
    overlaps: dict[str, set[str]],
) -> list[tuple[int, dict[str, Any]]]:
    """Audit all Tier-1 bugs for one project (`pennylane` or `cirq`) using its dedicated git worktree."""
    from screen_quantumswe_gold_f2p import ensure_worktree, verify_pure_python_git_bug

    pkg_pp_rel = "cirq-core" if proj == "cirq" else "."
    results: list[tuple[int, dict[str, Any]]] = []

    for idx, r in group_items:
        bid = f"qswe_{r['project']}_{r['id']}"
        focal_list = [x.strip() for x in str(r.get("focal_module", "")).split("|") if x.strip()]
        primary_focal = focal_list[0] if focal_list else ""
        n_files = int(r.get("n_py_source_files", len(focal_list)))
        print(f"  [T1 {idx:2d}/{total_t1}] {bid:20s} ({proj}, files={n_files}) {primary_focal} ...", flush=True)

        t0 = time.perf_counter()
        recheck = verify_pure_python_git_bug(r, PL_CIRQ_PY)

        # Gate A + Gate B directly on the fast persistent git worktree (0.05s checkout, zero git archive!)
        fix_commit = recheck.get("fix_commit") or r.get("fix_commit", "")
        base_commit = recheck.get("base_commit") or r.get("base_commit", "")
        wt = ensure_worktree(proj, fix_commit)
        pp_dir = str((wt / pkg_pp_rel).resolve())

        def _git_wt(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run(
                ["git", "-C", str(wt), *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

        diff_info = {"added_lines": 0, "removed_lines": 0, "ast_code_changed": True, "possibly_msg_only": False}
        py_srcs = r.get("py_source_files") or []
        if py_srcs and base_commit and fix_commit:
            p0 = py_srcs[0]
            sf = _git_wt("show", f"{fix_commit}:{p0}")
            sb = _git_wt("show", f"{base_commit}:{p0}")
            if sf.returncode == 0 and sb.returncode == 0:
                diff_info = analyze_two_files_diff(sb.stdout, sf.stdout)

        imp_fix_ok, imp_fix_err = False, ""
        imp_bug_ok, imp_bug_err = False, ""
        if primary_focal and fix_commit and base_commit:
            _git_wt("reset", "--hard")
            _git_wt("clean", "-fdx", "-q")
            co_f = _git_wt("checkout", "-f", fix_commit)
            if co_f.returncode == 0:
                imp_fix_ok, imp_fix_err = run_noop_import_check_direct(
                    PL_CIRQ_PY, primary_focal, cwd=wt, extra_sys_path=[pp_dir], timeout_sec=60
                )
            else:
                imp_fix_err = f"wt_checkout_fix_err:{co_f.stderr[:180]}"

            co_b = _git_wt("checkout", "-f", base_commit)
            if co_b.returncode == 0:
                imp_bug_ok, imp_bug_err = run_noop_import_check_direct(
                    PL_CIRQ_PY, primary_focal, cwd=wt, extra_sys_path=[pp_dir], timeout_sec=60
                )
            else:
                imp_bug_err = f"wt_checkout_bug_err:{co_b.stderr[:180]}"

            _git_wt("reset", "--hard")
            _git_wt("clean", "-fdx", "-q")

        wall = round(time.perf_counter() - t0, 1)
        fix_rcs = recheck.get("fixed_3x_rcs", [])
        bug_rcs = recheck.get("buggy_3x_rcs", [])
        f2p_3x_ok = recheck.get("gold_verdict") == "INCLUDED_GOLD_3X_F2P"
        stratum = "quantum-core" if r.get("quantum_specificity") == "quantum-core" else "framework-engineering"

        mines: list[str] = []
        if not f2p_3x_ok:
            mines.append(f"FAILED_3X_F2P:{recheck.get('gold_verdict')}")
        if not imp_fix_ok:
            mines.append("FIXED_IMPORT_FAIL")
        if not imp_bug_ok:
            mines.append("BUGGY_IMPORT_FAIL")
        if not diff_info.get("ast_code_changed"):
            mines.append("NO_AST_CODE_DIFF")
        if diff_info.get("possibly_msg_only"):
            mines.append("MSG_STRING_ONLY_DIFF")
        if n_files > 1:
            mines.append(f"MULTI_FILE_FIX({n_files})")

        hard_fail = (not f2p_3x_ok) or (not imp_fix_ok) or (not imp_bug_ok)
        verdict = "EXCLUDED" if hard_fail else ("CLEAN_MULTI_FILE" if n_files > 1 else "CLEAN_PASS")

        ov_flags = {
            "overlap_exp1": any(m in overlaps["exp1_12q"] for m in focal_list),
            "overlap_pilot": any(m in overlaps["pilot_6q"] for m in focal_list),
            "overlap_holdout": any(m in overlaps["holdout_20q"] for m in focal_list),
        }

        row = {
            "bug_id": bid,
            "tier": "T1_TRUE_DUAL_COMMIT",
            "framework": proj,
            "source_id": str(r["id"]),
            "pr_link": r.get("pr_link", ""),
            "fix_commit": fix_commit,
            "base_commit": base_commit,
            "focal_module": primary_focal,
            "all_focal_modules": focal_list,
            "n_source_files": n_files,
            "focal_loc": recheck.get("focal_loc") or r.get("focal_loc"),
            "focal_branches": recheck.get("focal_branches") or r.get("focal_branches"),
            "issue_title": r.get("issue_title", ""),
            "stratum": stratum,
            "root_cause": r.get("root_cause", ""),
            "diff_added": diff_info["added_lines"],
            "diff_removed": diff_info["removed_lines"],
            "ast_code_changed": diff_info["ast_code_changed"],
            "gate_b_fixed_import": imp_fix_ok,
            "gate_b_buggy_import": imp_bug_ok,
            "gate_c_fixed_3x_rcs": fix_rcs,
            "gate_c_buggy_3x_rcs": bug_rcs,
            "gate_c_3x_p2f_pass": f2p_3x_ok,
            "gold_test_nodeids": recheck.get("gold_test_nodeids", []),
            "overlaps": ov_flags,
            "mines": mines,
            "verdict": verdict,
            "audit_wall_sec": wall,
            "detail": (imp_fix_err or imp_bug_err or recheck.get("gold_detail", ""))[:240],
        }
        err_note = f" | err={row['detail'][:90]!r}" if (not imp_fix_ok or not imp_bug_ok) else ""
        print(
            f"      -> {verdict:16s} | imp={int(imp_fix_ok)}/{int(imp_bug_ok)} | fix={fix_rcs} bug={bug_rcs} | "
            f"{stratum:21s} | mines={mines} ({wall}s){err_note}",
            flush=True,
        )
        results.append((idx, row))
    return results


def audit_tier1_pennylane_cirq(
    gold_data: dict[str, Any], overlaps: dict[str, set[str]], only_ids: set[str] | None = None
) -> list[dict[str, Any]]:
    """Audit the 13 Tier-1 True Dual-Commit bugs (8 PennyLane + 5 Cirq) with 2 disjoint worktree threads."""
    items = [r for r in gold_data["pennylane_cirq_results"] if r.get("gold_verdict") == "INCLUDED_GOLD_3X_F2P"]
    if only_ids is not None:
        items = [r for r in items if f"qswe_{r['project']}_{r['id']}" in only_ids]
    if not items:
        return []
    print(f"\n=== Auditing Tier-1 True Dual-Commit ({len(items)} PennyLane + Cirq, 2 parallel worktrees) ===", flush=True)

    by_proj: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, r in enumerate(items, 1):
        by_proj.setdefault(r["project"], []).append((idx, r))

    indexed_rows: list[tuple[int, dict[str, Any]]] = []
    if len(by_proj) <= 1:
        for proj, grp in by_proj.items():
            indexed_rows.extend(_audit_tier1_project_group(proj, grp, len(items), overlaps))
    else:
        with ThreadPoolExecutor(max_workers=len(by_proj)) as ex:
            futs = [
                ex.submit(_audit_tier1_project_group, proj, grp, len(items), overlaps)
                for proj, grp in by_proj.items()
            ]
            for fut in futs:
                indexed_rows.extend(fut.result())

    indexed_rows.sort(key=lambda x: x[0])
    return [row for _, row in indexed_rows]


def audit_tier2a_qiskit_revpatch(
    gold_data: dict[str, Any], overlaps: dict[str, set[str]], only_ids: set[str] | None = None
) -> list[dict[str, Any]]:
    """Audit the 6 Tier-2A Qiskit 2.6.2 reverse-patch bugs from quantumswe_gold_v2."""
    from screen_quantumswe_track_b import (
        find_local_pkg_file,
        find_reproduce_py,
        parse_unified_diff_by_file,
        path_to_module_import,
        reverse_apply_hunks,
        run_witness_isolated,
    )

    items = [r for r in gold_data["qiskit_local_results"] if r.get("gold_verdict") == "INCLUDED_LOCAL_REVPATCH_3X_BEHAVIOR_DIFF"]
    if only_ids is not None:
        items = [r for r in items if f"qswe_qiskit_{r['id']}" in only_ids]
    if not items:
        return []
    print(f"\n=== Auditing Tier-2A Qiskit 2.6.2 Reverse-Patch ({len(items)} bugs) ===", flush=True)
    out_rows: list[dict[str, Any]] = []

    for idx, r in enumerate(items, 1):
        bid = f"qswe_qiskit_{r['id']}"
        focal_list = [x.strip() for x in str(r.get("focal_module", "")).split("|") if x.strip()]
        primary_focal = focal_list[0] if focal_list else ""
        n_files = int(r.get("n_py_source_files", len(focal_list)))
        print(f"  [T2A {idx:2d}/{len(items)}] {bid:20s} (files={n_files}) {primary_focal} ...", flush=True)
        t0 = time.perf_counter()

        bug_dir = QUANTUMSWE_FW / str(r["id"])
        diff_text = (bug_dir / "fix.diff").read_text(encoding="utf-8", errors="replace")
        hunks_by_file = parse_unified_diff_by_file(diff_text)
        repro_py = find_reproduce_py(bug_dir)

        buggy_contents: dict[str, str] = {}
        fixed_contents: dict[str, str] = {}
        patch_ok = True
        for rel_p in r["py_source_files"]:
            loc_fp = find_local_pkg_file("qiskit", rel_p)
            fh = hunks_by_file.get(rel_p)
            if not loc_fp or not fh:
                patch_ok = False
                break
            ftxt = loc_fp.read_text(encoding="utf-8", errors="replace")
            ok, btxt, _ = reverse_apply_hunks(ftxt, fh)
            if not ok or not btxt:
                patch_ok = False
                break
            fixed_contents[rel_p] = ftxt
            buggy_contents[rel_p] = btxt

        imp_fix_ok, imp_bug_ok = False, False
        imp_err = ""
        fix_rcs, bug_rcs, hard_fails, behavior_diffs = [], [], [], []
        diff_info = {"added_lines": 0, "removed_lines": 0, "ast_code_changed": False, "possibly_msg_only": False}

        if patch_ok and repro_py:
            # Diff analysis on primary file
            p0 = r["py_source_files"][0]
            diff_info = analyze_two_files_diff(buggy_contents[p0], fixed_contents[p0])

            with tempfile.TemporaryDirectory(prefix=f"rb47_t2a_{r['id']}_", ignore_cleanup_errors=True) as td:
                td_p = Path(td)
                overrides = {}
                prim_bug_file = None
                for rel_p, btxt in buggy_contents.items():
                    mod_name = path_to_module_import(rel_p)
                    bf = td_p / Path(rel_p).name
                    bf.write_text(btxt, encoding="utf-8")
                    overrides[mod_name] = str(bf.resolve())
                    if mod_name == primary_focal or prim_bug_file is None:
                        prim_bug_file = bf

                imp_fix_ok, e1 = run_noop_import_check_direct(QISKIT_PY, primary_focal, None)
                imp_bug_ok, e2 = run_noop_import_check_direct(QISKIT_PY, primary_focal, overrides=overrides)
                imp_err = e1 or e2

                for _ in range(N_REPEATS):
                    rc_f, o_f, e_f = run_witness_isolated(repro_py, overrides={})
                    rc_b, o_b, e_b = run_witness_isolated(repro_py, overrides=overrides)
                    fix_rcs.append(rc_f)
                    bug_rcs.append(rc_b)
                    hard_fails.append(rc_f == 0 and rc_b != 0)
                    behavior_diffs.append(
                        (rc_f == 0 and rc_b != 0)
                        or (rc_f == 0 and rc_b == 0 and (o_f.strip() != o_b.strip() or e_f.strip() != e_b.strip()))
                    )

        wall = round(time.perf_counter() - t0, 1)
        all_hard = bool(hard_fails) and all(hard_fails)
        all_beh = bool(behavior_diffs) and all(behavior_diffs)
        stratum = "quantum-core" if r.get("quantum_specificity") == "quantum-core" else "framework-engineering"

        mines: list[str] = []
        if not patch_ok:
            mines.append("REV_PATCH_FAILED")
        if not imp_fix_ok:
            mines.append("FIXED_IMPORT_FAIL")
        if not imp_bug_ok:
            mines.append("BUGGY_IMPORT_FAIL")
        if not all_beh:
            mines.append("FAILED_3X_BEHAVIOR_DIFF")
        elif not all_hard:
            mines.append("WITNESS_OUTPUT_DIFF_ONLY(rc=0_on_both)")
        if n_files > 1:
            mines.append(f"MULTI_FILE_FIX({n_files})")
        if diff_info.get("possibly_msg_only"):
            mines.append("MSG_STRING_ONLY_DIFF")

        hard_fail = (not patch_ok) or (not imp_fix_ok) or (not imp_bug_ok) or (not all_beh)
        verdict = "EXCLUDED" if hard_fail else ("CLEAN_BEHAVIOR_DIFF" if not all_hard else "CLEAN_PASS")

        ov_flags = {
            "overlap_exp1": any(m in overlaps["exp1_12q"] for m in focal_list),
            "overlap_pilot": any(m in overlaps["pilot_6q"] for m in focal_list),
            "overlap_holdout": any(m in overlaps["holdout_20q"] for m in focal_list),
        }

        row = {
            "bug_id": bid,
            "tier": "T2A_QISKIT_REV_PATCH",
            "framework": "qiskit",
            "source_id": str(r["id"]),
            "pr_link": r.get("pr_link", ""),
            "fix_commit": r.get("fix_commit", ""),
            "base_commit": "",
            "focal_module": primary_focal,
            "all_focal_modules": focal_list,
            "n_source_files": n_files,
            "focal_loc": r.get("focal_loc"),
            "focal_branches": r.get("focal_branches"),
            "issue_title": r.get("issue_title", ""),
            "stratum": stratum,
            "root_cause": r.get("root_cause", ""),
            "diff_added": diff_info["added_lines"],
            "diff_removed": diff_info["removed_lines"],
            "ast_code_changed": diff_info["ast_code_changed"],
            "gate_b_fixed_import": imp_fix_ok,
            "gate_b_buggy_import": imp_bug_ok,
            "gate_c_fixed_3x_rcs": fix_rcs,
            "gate_c_buggy_3x_rcs": bug_rcs,
            "gate_c_3x_p2f_pass": all_beh,
            "gate_c_3x_hard_rc_fail": all_hard,
            "overlaps": ov_flags,
            "mines": mines,
            "verdict": verdict,
            "audit_wall_sec": wall,
            "detail": imp_err[:240],
        }
        print(f"      -> {verdict:19s} | imp={int(imp_fix_ok)}/{int(imp_bug_ok)} | fix={fix_rcs} bug={bug_rcs} | {stratum:21s} | mines={mines} ({wall}s)", flush=True)
        out_rows.append(row)
    return out_rows


def _audit_single_t2b(
    idx: int, total: int, bug: dict[str, Any], src_set: str, smoke_map: dict[str, str], overlaps: dict[str, set[str]]
) -> tuple[int, dict[str, Any]]:
    bid = bug["id"]
    fw = bug["framework"]
    mod = bug["module"]
    bp = Path(bug["before_path"])
    ap = Path(bug["after_path"])
    py_exe = python_for_framework(fw)
    smoke = smoke_map.get(bid, "")
    t0 = time.perf_counter()

    files_ok = bp.is_file() and ap.is_file()
    diff_info = analyze_two_files_diff(bp.read_text(encoding="utf-8", errors="replace"), ap.read_text(encoding="utf-8", errors="replace")) if files_ok else {"added_lines": 0, "removed_lines": 0, "ast_code_changed": False, "possibly_msg_only": False}
    wit_style = analyze_witness_test_style(smoke) if smoke else {}

    # Gate B: clean import on BOTH after.py (Fixed) and before.py (Buggy)
    imp_fix_ok, e_if = run_noop_import_check_direct(py_exe, mod, ap, timeout_sec=SUBPROC_TIMEOUT) if files_ok else (False, "MISSING_FILE")
    imp_bug_ok, e_ib = run_noop_import_check_direct(py_exe, mod, bp, timeout_sec=SUBPROC_TIMEOUT) if files_ok else (False, "MISSING_FILE")

    # Gate C1: 3x isolated eval_heldout_runner on after.py (Fixed) and before.py (Buggy)
    fix_pass_3x, bug_fail_3x = [], []
    fix_load_err, bug_load_err = False, False
    bug_exc_types: list[str] = []
    bug_exc_msgs: list[str] = []
    bug_in_tgt_flags: list[bool] = []
    fix_err_detail = ""

    if files_ok and smoke and imp_fix_ok and imp_bug_ok:
        for _ in range(N_REPEATS):
            rf = run_test_in_subprocess(fw, mod, ap, smoke, timeout_s=SUBPROC_TIMEOUT)
            rb = run_test_in_subprocess(fw, mod, bp, smoke, timeout_s=SUBPROC_TIMEOUT)
            fix_pass_3x.append(bool(rf.get("passed")) and not bool(rf.get("load_error")))
            bug_fail_3x.append((not bool(rb.get("passed"))) and not bool(rb.get("load_error")))
            if rf.get("load_error"):
                fix_load_err = True
            if rb.get("load_error"):
                bug_load_err = True
            if not rf.get("passed"):
                fix_err_detail = f"{rf.get('exc_type')}: {rf.get('exc_msg','')[:120]}"
            if not rb.get("passed"):
                bug_exc_types.append(str(rb.get("exc_type")))
                bug_exc_msgs.append(str(rb.get("exc_msg", ""))[:120])
                bug_in_tgt_flags.append(bool(rb.get("exc_in_target")))

    # Gate C2: Harness-parity check using EXACT fair_harness.MUTANT_WORKER_SCRIPT (pytest subprocess!)
    pw_fix_ok, pw_fix_rc, pw_fix_msg = (False, -1, "")
    pw_bug_fail, pw_bug_rc, pw_bug_msg = (False, -1, "")
    if files_ok and smoke and all(fix_pass_3x) and all(bug_fail_3x):
        pw_fix_ok, pw_fix_rc, pw_fix_msg = run_pytest_mut_worker(py_exe, mod, ap, smoke, timeout_sec=SUBPROC_TIMEOUT)
        ok_b, pw_bug_rc, pw_bug_msg = run_pytest_mut_worker(py_exe, mod, bp, smoke, timeout_sec=SUBPROC_TIMEOUT)
        # In pytest, rc==1 means clean test failure (whereas rc==2 is collection/import error, rc==-9 timeout)
        pw_bug_fail = (not ok_b) and (pw_bug_rc == 1)

    wall = round(time.perf_counter() - t0, 1)
    f2p_3x_ok = bool(fix_pass_3x) and all(fix_pass_3x) and bool(bug_fail_3x) and all(bug_fail_3x)
    stratum, stratum_reason = classify_tier2b_stratum(bug)

    mines: list[str] = []
    if not files_ok:
        mines.append("MISSING_BEFORE_OR_AFTER_FILE")
    if not smoke:
        mines.append("MISSING_WITNESS_TEST")
    if not diff_info.get("ast_code_changed"):
        mines.append("NO_AST_CODE_DIFF")
    if diff_info.get("possibly_msg_only"):
        mines.append("MSG_STRING_ONLY_DIFF")
    if not imp_fix_ok:
        mines.append("FIXED_IMPORT_FAIL")
    if not imp_bug_ok:
        mines.append("BUGGY_IMPORT_FAIL")
    if fix_load_err:
        mines.append("FIXED_LOAD_ERROR")
    if bug_load_err:
        mines.append("BUGGY_LOAD_ERROR")
    if not f2p_3x_ok:
        mines.append(f"FAILED_3X_P2F(fix={sum(fix_pass_3x)}/3,bug={sum(bug_fail_3x)}/3)")
    if f2p_3x_ok and not (pw_fix_ok and pw_bug_fail):
        mines.append(f"PYTEST_HARNESS_MISMATCH(fix_rc={pw_fix_rc},bug_rc={pw_bug_rc})")
    if wit_style.get("has_match_regex") and not wit_style.get("has_numeric_or_quantum_assert"):
        mines.append("WITNESS_ERR_REGEX_ONLY")
    if bug_exc_types and all(t in ("ImportError", "ModuleNotFoundError", "SyntaxError") for t in bug_exc_types):
        mines.append(f"BUGGY_FAILED_BY_IMPORT_OR_SYNTAX({bug_exc_types[0]})")

    hard_fail = (
        (not files_ok)
        or (not smoke)
        or (not diff_info.get("ast_code_changed"))
        or (not imp_fix_ok)
        or (not imp_bug_ok)
        or fix_load_err
        or bug_load_err
        or (not f2p_3x_ok)
        or (not (pw_fix_ok and pw_bug_fail))
        or any(m.startswith("BUGGY_FAILED_BY_IMPORT") for m in mines)
    )
    verdict = "EXCLUDED" if hard_fail else ("CLEAN_SOFT_WARN" if mines else "CLEAN_PASS")

    ov_flags = {
        "overlap_exp1": mod in overlaps["exp1_12q"],
        "overlap_pilot": mod in overlaps["pilot_6q"],
        "overlap_holdout": mod in overlaps["holdout_20q"],
    }

    row = {
        "bug_id": bid,
        "tier": "T2B_LOCAL_SINGLE_FILE",
        "source_set": src_set,
        "framework": fw,
        "repo": bug.get("repo", ""),
        "pr": bug.get("pr"),
        "fix_commit": bug.get("sha", ""),
        "focal_module": mod,
        "target_symbol": bug.get("target_symbol", ""),
        "method_name": bug.get("method_name", ""),
        "n_source_files": 1,
        "focal_loc": bug.get("before_loc"),
        "before_path": str(bp),
        "after_path": str(ap),
        "stratum": stratum,
        "root_cause": stratum_reason,
        "diff_added": diff_info["added_lines"],
        "diff_removed": diff_info["removed_lines"],
        "ast_code_changed": diff_info["ast_code_changed"],
        "gate_b_fixed_import": imp_fix_ok,
        "gate_b_buggy_import": imp_bug_ok,
        "gate_c_fixed_3x_pass": fix_pass_3x,
        "gate_c_buggy_3x_fail": bug_fail_3x,
        "gate_c_3x_p2f_pass": f2p_3x_ok,
        "gate_c_pytest_worker_ok": bool(pw_fix_ok and pw_bug_fail),
        "gate_c_pytest_rcs": [pw_fix_rc, pw_bug_rc],
        "buggy_exc_types": sorted(set(bug_exc_types)),
        "buggy_exc_sample": bug_exc_msgs[0] if bug_exc_msgs else "",
        "buggy_exc_in_target": any(bug_in_tgt_flags),
        "witness_style": wit_style,
        "overlaps": ov_flags,
        "mines": mines,
        "verdict": verdict,
        "audit_wall_sec": wall,
        "detail": (e_if or e_ib or fix_err_detail or (pw_fix_msg if not pw_fix_ok else ""))[:240],
    }
    print(
        f"  [T2B {idx:2d}/{total}] {bid:34s} -> {verdict:15s} | imp={int(imp_fix_ok)}/{int(imp_bug_ok)} | "
        f"3xP2F={sum(fix_pass_3x)}/3->{sum(bug_fail_3x)}/3 | pytest=[{pw_fix_rc},{pw_bug_rc}] | "
        f"exc={row['buggy_exc_types']} | {stratum:21s} | mines={mines} ({wall}s)",
        flush=True,
    )
    return idx, row


def audit_tier2b_local28(
    overlaps: dict[str, set[str]], only_ids: set[str] | None = None, max_workers: int = 2
) -> list[dict[str, Any]]:
    """Audit all 28 local Qiskit/QuTiP single-file bugs (18 heldout_v1 + 10 strict_unseen_v2)."""
    smoke_map: dict[str, str] = {}
    for py_p in (
        WORKSPACE / "quantum_edit_pilot" / "heldout_benchmark_v1" / "build_and_verify_heldout.py",
        WORKSPACE / "quantum_edit_pilot" / "strict_unseen_v2" / "build_and_verify_strict_v2.py",
        WORKSPACE / "quantum_edit_pilot" / "strict_unseen_v2" / "verify_final_new10.py",
    ):
        if py_p.exists():
            smoke_map.update(extract_smoke_tests_from_py(py_p))

    b1 = json.loads(HELDOUT18_JSON.read_text(encoding="utf-8"))
    b2 = json.loads(STRICT10_JSON.read_text(encoding="utf-8"))
    all28 = [(x, "heldout_benchmark_v1") for x in b1] + [(x, "strict_unseen_v2") for x in b2]
    if only_ids is not None:
        all28 = [(x, s) for x, s in all28 if x["id"] in only_ids]
    if not all28:
        return []

    print(f"\n=== Auditing Tier-2B Local Qiskit+QuTiP Single-File ({len(all28)} bugs, workers={max_workers}) ===", flush=True)
    indexed_rows: list[tuple[int, dict[str, Any]]] = []
    if max_workers <= 1 or len(all28) <= 1:
        for idx, (bug, src_set) in enumerate(all28, 1):
            indexed_rows.append(_audit_single_t2b(idx, len(all28), bug, src_set, smoke_map, overlaps))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [
                ex.submit(_audit_single_t2b, idx, len(all28), bug, src_set, smoke_map, overlaps)
                for idx, (bug, src_set) in enumerate(all28, 1)
            ]
            for fut in futs:
                indexed_rows.append(fut.result())

    indexed_rows.sort(key=lambda x: x[0])
    return [row for _, row in indexed_rows]


def write_reports(all_rows: list[dict[str, Any]], total_wall: float) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_rows = [r for r in all_rows if r["verdict"] != "EXCLUDED"]
    excl_rows = [r for r in all_rows if r["verdict"] == "EXCLUDED"]

    by_tier = Counter((r["tier"], r["verdict"] != "EXCLUDED") for r in all_rows)
    by_fw_clean = Counter(r["framework"] for r in clean_rows)
    by_stratum_clean = Counter(r["stratum"] for r in clean_rows)
    by_fw_stratum = Counter((r["framework"], r["stratum"]) for r in clean_rows)
    ov_exp1_clean = sum(1 for r in clean_rows if r["overlaps"]["overlap_exp1"])
    ov_pilot_clean = sum(1 for r in clean_rows if r["overlaps"]["overlap_pilot"])

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_audited": len(all_rows),
        "total_clean_admitted": len(clean_rows),
        "total_excluded": len(excl_rows),
        "audit_wall_sec": round(total_wall, 1),
        "clean_by_framework": dict(by_fw_clean),
        "clean_by_stratum": dict(by_stratum_clean),
        "clean_by_tier": dict(Counter(r["tier"] for r in clean_rows)),
        "clean_overlap_exp1": ov_exp1_clean,
        "clean_overlap_pilot": ov_pilot_clean,
        "excluded_ids": [(r["bug_id"], r["mines"]) for r in excl_rows],
    }

    audit_path = OUT_DIR / "real_bugs_47_audit.json"
    clean_path = OUT_DIR / "real_bugs_clean_manifest.json"
    report_path = OUT_DIR / "real_bugs_47_audit_report.md"

    audit_path.write_text(json.dumps({"summary": summary, "records": all_rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    clean_path.write_text(json.dumps({"summary": summary, "bugs": clean_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# 47 Real Quantum Bugs De-Mining & 3/3 P→F Gate Audit Report (0-API)",
        "",
        f"- **Generated**: `{summary['generated_at']}` | **Total Wall**: `{summary['audit_wall_sec']}s` | **LLM Calls**: `0`",
        f"- **Audited**: `{len(all_rows)}` → **Clean Admitted**: **`{len(clean_rows)}`** | **Excluded**: **`{len(excl_rows)}`**",
        f"- **Admitted by Framework**: `{dict(by_fw_clean)}`",
        f"- **Admitted by Pre-Run Stratum**: **`quantum-core = {by_stratum_clean.get('quantum-core', 0)}`**, **`framework-engineering = {by_stratum_clean.get('framework-engineering', 0)}`**",
        f"- **Admitted by Replay Tier**: `{summary['clean_by_tier']}`",
        f"- **Overlap Transparency (Admitted)**: `overlap_exp1 = {ov_exp1_clean}`, `overlap_pilot = {ov_pilot_clean}`",
        "",
        "## Summary by Tier & Framework",
        "",
        "| Tier | Audited | Clean Admitted | Excluded |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for tier in ("T1_TRUE_DUAL_COMMIT", "T2A_QISKIT_REV_PATCH", "T2B_LOCAL_SINGLE_FILE"):
        tot_t = sum(1 for r in all_rows if r["tier"] == tier)
        ok_t = by_tier[(tier, True)]
        no_t = by_tier[(tier, False)]
        md.append(f"| `{tier}` | {tot_t} | **{ok_t}** | {no_t} |")

    md.extend([
        "",
        "## Admitted Matrix (Framework × Stratum)",
        "",
        "| Framework | `quantum-core` | `framework-engineering` | Total |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for fw in ("qiskit", "qutip", "pennylane", "cirq"):
        qc = by_fw_stratum[(fw, "quantum-core")]
        fe = by_fw_stratum[(fw, "framework-engineering")]
        md.append(f"| `{fw}` | **{qc}** | {fe} | **{qc + fe}** |")

    if excl_rows:
        md.extend(["", "## Excluded Bugs (Mined Out!)", "", "| Bug ID | Tier | Framework | Focal Module | Mines / Exclusion Reasons | Detail |", "| :--- | :--- | :--- | :--- | :--- | :--- |"])
        for r in excl_rows:
            md.append(f"| `{r['bug_id']}` | `{r['tier']}` | `{r['framework']}` | `{r['focal_module']}` | `{', '.join(r['mines'])}` | {r['detail'][:100]} |")

    md.extend(["", "## All 47 Bugs Full Audit Table", "", "| # | Bug ID | Tier | FW | Stratum | Verdict | Imp (F/B) | 3× P→F | Overlaps (E1/Pil) | Mines / Warnings |", "| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |"])
    for i, r in enumerate(all_rows, 1):
        ov_s = f"{int(r['overlaps']['overlap_exp1'])}/{int(r['overlaps']['overlap_pilot'])}"
        imp_s = f"{int(r['gate_b_fixed_import'])}/{int(r['gate_b_buggy_import'])}"
        p2f_s = "PASS" if r["gate_c_3x_p2f_pass"] else "FAIL"
        ms = ", ".join(r["mines"]) if r["mines"] else "-"
        md.append(f"| {i} | `{r['bug_id']}` | `{r['tier'][:3]}` | `{r['framework']}` | `{r['stratum']}` | **{r['verdict']}** | {imp_s} | {p2f_s} | {ov_s} | {ms} |")

    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    freeze = {
        "created_at": summary["generated_at"],
        "files": {
            "audit_real_bugs_47.py": sha256_file(Path(__file__)),
            "real_bugs_47_audit.json": sha256_file(audit_path),
            "real_bugs_clean_manifest.json": sha256_file(clean_path),
            "real_bugs_47_audit_report.md": sha256_file(report_path),
        },
        "summary": summary,
    }
    (OUT_DIR / "FREEZE_SHA256.json").write_text(json.dumps(freeze, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== AUDIT COMPLETE ({summary['audit_wall_sec']}s) ===", flush=True)
    print(f"Admitted: {len(clean_rows)}/{len(all_rows)} | Excluded: {len(excl_rows)}", flush=True)
    print(f"Report: {report_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="0-API 47 Real Quantum Bugs De-Mining Audit")
    ap.add_argument("--only-id", action="append", default=None, help="Run only specific bug_id(s) without writing reports")
    args = ap.parse_args()
    only_ids = set(args.only_id) if args.only_id else None

    t_start = time.perf_counter()
    overlaps = load_overlap_sets()
    gold_data = json.loads(GOLD_MANIFEST.read_text(encoding="utf-8"))

    # Run Tier-1 (2 disjoint worktree threads: pennylane + cirq) concurrently with
    # Tier-2B + Tier-2A (2 workers) -> capped at <=4 total processes, ~14 min wall time for all 47 bugs!
    def _run_t2_track() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        r2b = audit_tier2b_local28(overlaps, only_ids=only_ids, max_workers=2)
        r2a = audit_tier2a_qiskit_revpatch(gold_data, overlaps, only_ids=only_ids)
        return r2a, r2b

    with ThreadPoolExecutor(max_workers=2) as top_ex:
        fut_t1 = top_ex.submit(audit_tier1_pennylane_cirq, gold_data, overlaps, only_ids)
        fut_t2 = top_ex.submit(_run_t2_track)
        rows_t1 = fut_t1.result()
        rows_t2a, rows_t2b = fut_t2.result()

    all_rows = rows_t1 + rows_t2a + rows_t2b
    if only_ids is not None:
        print(f"\n[DRY-RUN --only-id] Audited {len(all_rows)} bug(s) in {time.perf_counter() - t_start:.1f}s.", flush=True)
        return
    write_reports(all_rows, time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
