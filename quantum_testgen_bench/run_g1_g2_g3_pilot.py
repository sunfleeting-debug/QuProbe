#!/usr/bin/env python3
"""Controlled Equal-Budget 3-Arm Pilot: G1 (Original QuProbe) vs G2 (Fixed Template) vs G3 (Diagnosis-Selected).

Causal Research Question:
  Under the EXACT SAME Phase 3 generation budget (K=4 LLM calls, identical shared base suite T_base,
  identical temperature=0.0, seed=42, identical selective harvesting & runtime gate), does selecting
  legal non-degenerate quantum inputs and algebraic oracles based on *live diagnostic blind spots* (G3)
  detect more *unique* unseen faults than applying the *exact same* input/oracle toolbox via a fixed
  strategy without diagnosis (G2), and more than the original coarse QuProbe (G1)?

Three Arms (strictly branched from the identical frozen Phase 1+2 passing suite T_base):
  - BASE              : Common Phase 1 (seed) + Phase 2 (coverage expansion), up to 8 LLM calls.
  - G1_orig_quprobe   : Original QuProbe Phase 3 (coarse D1/D2/D3/D4, NO shared toolbox).
  - G2_fixed_template : Shared `SHARED_QUANTUM_TOOLBOX` applied with a fixed 2-round schedule
                        (NO `quprobe_diag_v2` input diagnostics, NO return-value perturbation probes).
  - G3_diag_selected  : EXACT SAME `SHARED_QUANTUM_TOOLBOX` (word-for-word identical!), guided by
                        closed-loop `quprobe_diag_v2` (per-slot decoupled input heuristics +
                        type-aware return-value perturbation probes), re-run between Round 1 and Round 2.

Zero Leakage & Full Auditability:
  - Rules in `quprobe_diag_v2.py` were developed strictly from Experiment 1 (Dev) & linear-algebra
    first principles, and SHA-256 frozen *before* running any held-out pilot module.
  - Pilot modules are chosen purely mechanically from `cleanroom_holdout_v1` (disjoint from Exp1):
    all quantum modules with `n_q_mutants >= 5` and `num_branches >= 20`.
  - All mutant metrics count *unique* frozen mutants (never double-counted across baselines).
  - Logs false-positive candidate test functions (failing on correct version), exact token costs,
    and local diagnostic probe wall-clock overhead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "quantum_testgen_bench"
sys.path.insert(0, str(BENCH_DIR))

from sandbox_runner import run_test_in_sandbox, get_target_module_structure
from run_phase3_baselines import BudgetedLLMClient, load_env, extract_python_code
from fair_harness import (
    HIGH_LEVEL_QUANTUM_PRINCIPLES,
    compact_source_with_line_numbers,
    extract_module_api_skeleton,
    merge_test_snippets_safe,
    split_test_file_ast,
    extract_passing_subset_ast,
    load_frozen_mutants,
    evaluate_against_frozen_mutants,
)
from run_L4_qtestweaver import (
    probe_candidate_algebraic as run_algebraic_probe,
    format_algebraic_context,
    audit_runtime_symmetry_degeneracy,
    extract_uncovered_branch_targets,
)
from quprobe_diag_v2 import (
    SHARED_QUANTUM_TOOLBOX,
    run_diag_v2_probe,
    select_targeted_blindspots,
)

HOLDOUT_DIR = BENCH_DIR / "cleanroom_holdout_v1"
OUT_DIR = BENCH_DIR / "pilot_g1_g2_g3_v1"

SYS_MSG = (
    "You are an expert Python quantum software engineer writing deterministic, high-coverage, "
    "strong-oracle pytest unit test functions. "
    "Always write standalone top-level `def test_*` functions (do not wrap tests in classes). "
    "NEVER write shallow placeholder assertions like `assert res is not None` without checking concrete values or invariants. "
    "Output ONLY a single ```python ... ``` code block containing all necessary imports and tests."
)

BUDGET_NOTE = (
    "\nRuntime & Determinism Guard:\n"
    "- Keep Hilbert-space dimensions small (1–3 qubits, dim <= 8, Fock N <= 4) and time grids compact (`<= 12` points).\n"
    "- Fix random seeds (`np.random.default_rng(42)` / `seed=42`).\n"
    "- Keep total execution fast (< 10 seconds).\n"
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def select_pilot_modules(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Mechanical, score-blind selection rule: all cleanroom_holdout_v1 quantum modules with
    `n_q_mutants >= 5` and `num_branches >= 20` (excludes tiny 6-branch trivial gate files)."""
    mods = [
        m for m in manifest["quantum_modules"]
        if int(m.get("n_q_mutants", 0)) >= 5 and int(m.get("num_branches", 0)) >= 20
    ]
    mods.sort(key=lambda m: (m["framework"], m["module_import"]))
    return mods


def target_python_for(mod_info: dict[str, Any]) -> Path:
    venv = mod_info.get("venv", ".venv-quantum")
    p = ROOT / venv / "Scripts" / "python.exe"
    return p if p.exists() else Path(sys.executable)


def _harvest_snippet(
    code: str,
    mod_import: str,
    target_file: Path,
    target_py: Path,
    accepted_snippets: list[str],
    covered_so_far: set[int],
    fp_cache: dict[str, list[dict]],
    exc_cache: dict[str, list[dict]],
    require_cov_gain: bool = False,
    max_wall_sec: float = 60.0,
) -> tuple[bool, Any, list[dict], list[tuple[str, str]], str, dict[str, int]]:
    """Shared Module B (AST per-function selective harvest) + Module D (uniform 60s runtime gate
    accommodating 5-22s cold SDK imports across Qiskit/QuTiP/Cirq/PennyLane under parallel load).
    Identical across BASE, G1, G2, and G3! Also counts candidate pass/fail functions (false positives).
    """
    res = run_test_in_sandbox(code, target_file, target_py, rerun_count=1, timeout_sec=90)
    fp_info = run_algebraic_probe(
        code, mod_import, target_py, enable_fp=True, fp_mode="quantum_fingerprint", timeout_sec=90
    )
    for fn, recs in (fp_info.get("fingerprints") or {}).items():
        if not recs:
            continue
        lst = fp_cache.setdefault(fn, [])
        for r in recs:
            if len(lst) < 6:
                lst.append(r)
    for fn, recs in (fp_info.get("exception_contracts") or {}).items():
        if not recs:
            continue
        lst = exc_cache.setdefault(fn, [])
        for r in recs:
            if len(lst) < 4:
                lst.append(r)

    passed_names = fp_info.get("passed") or []
    failed_list = fp_info.get("failed") or []
    fn_counts = {
        "cand_passed_fns": len(passed_names),
        "cand_failed_fns": len(failed_list),
        "cand_total_fns": len(passed_names) + len(failed_list),
        "rejected_runtime_d": 0,
        "accepted_fns": 0,
    }

    if res.wall_time_sec > max_wall_sec:
        fn_counts["rejected_runtime_d"] = 1
        return False, res, failed_list, [], "", fn_counts

    if res.verdict == "VALID_PASS":
        new_hits = set(res.executed_lines) - covered_so_far
        if (not require_cov_gain) or len(new_hits) > 0:
            accepted_snippets.append(code)
            covered_so_far |= set(res.executed_lines)
            fn_counts["accepted_fns"] = len(passed_names)
            return True, res, [], [], "", fn_counts
        return False, res, [], [], "", fn_counts

    # Partial selective harvest on failing snippet
    failed_names = {f["name"] for f in failed_list if f.get("name")}
    preamble, failed_blocks = "", []
    if passed_names and failed_names:
        subset_code, preamble, failed_blocks = extract_passing_subset_ast(code, set(passed_names), failed_names)
        if subset_code and subset_code.strip():
            sub_res = run_test_in_sandbox(subset_code, target_file, target_py, rerun_count=1, timeout_sec=90)
            if sub_res.verdict == "VALID_PASS" and sub_res.wall_time_sec <= max_wall_sec:
                new_hits = set(sub_res.executed_lines) - covered_so_far
                if (not require_cov_gain) or len(new_hits) > 0:
                    accepted_snippets.append(subset_code)
                    covered_so_far |= set(sub_res.executed_lines)
                    fn_counts["accepted_fns"] = len(passed_names)
    if not failed_blocks and failed_names:
        preamble, test_blocks = split_test_file_ast(code)
        failed_blocks = [(nm, blk) for nm, blk in test_blocks if nm in failed_names]
    return False, res, failed_list, failed_blocks, preamble, fn_counts


def _strict_merge(snippets: list[str], target_file: Path, target_py: Path) -> str:
    final_code = merge_test_snippets_safe(snippets)
    if not final_code:
        return ""
    chk = run_test_in_sandbox(final_code, target_file, target_py, rerun_count=1, timeout_sec=90)
    if chk.verdict == "VALID_PASS":
        return final_code
    safe: list[str] = []
    for s in snippets:
        cand = merge_test_snippets_safe(safe + [s])
        r_c = run_test_in_sandbox(cand, target_file, target_py, rerun_count=1, timeout_sec=90)
        if r_c.verdict == "VALID_PASS":
            safe.append(s)
    return merge_test_snippets_safe(safe) if safe else ""


def _grade_final(code: str, mod_import: str, target_file: Path, target_py: Path, frozen_mutants: list) -> dict[str, Any]:
    res = run_test_in_sandbox(code, target_file, target_py, rerun_count=3, timeout_sec=90)
    sbx = asdict(res)
    mut = evaluate_against_frozen_mutants(
        test_code=code,
        module_import=mod_import,
        target_python=target_py,
        mutants=frozen_mutants,
        executed_lines=set(res.executed_lines),
        suite_valid_pass=(res.verdict == "VALID_PASS"),
        timeout_sec=120,
        max_workers=2,
    )
    details = mut.pop("details", [])
    return {"sandbox": sbx, "mutation": mut, "mutation_details": details}


def build_shared_base(
    mod_info: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    base_budget: int,
    frozen_mutants: list,
    cache_path: Path,
) -> dict[str, Any]:
    """Run common Phase 1 (seed) + Phase 2 (coverage expansion) ONCE and freeze T_base for all 3 arms."""
    if cache_path.exists():
        print(f"  [BASE-CACHE] {mod_info['module_import']}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    mod_import = mod_info["module_import"]
    target_file = Path(mod_info["abs_path"])
    target_py = target_python_for(mod_info)
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)
    api_skeleton = extract_module_api_skeleton(src, max_chars=2600)
    mod_struct = get_target_module_structure(target_file)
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
            f"Write a thorough, standalone pytest unit test suite for `{mod_import}`.\n"
            f"Cover all major public functions, classes, and branches with strong quantitative assertions.\n"
            f"Always import from `{mod_import}`.\n"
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
            code, mod_import, target_file, target_py,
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
                    f"The passing tests for `{mod_import}` were saved. Repair ONLY the failing test function(s) below.\n\n"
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

    # Phase 2: Branch Coverage Expansion (remaining of base_budget)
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
                f"Target module: `{mod_import}` (current valid line coverage: {cov_pct:.1f}%).\n"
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
                code, mod_import, target_file, target_py,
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
    grade = _grade_final(base_code, mod_import, target_file, target_py, frozen_mutants)
    rec = {
        "arm": "BASE",
        "module_import": mod_import,
        "framework": mod_info["framework"],
        "base_code": base_code,
        "accepted_snippets": accepted_snippets,
        "covered_lines": sorted(covered_so_far),
        "fp_cache": fp_cache,
        "exc_cache": exc_cache,
        "base_llm_stats": {
            "calls_used": llm.calls_used,
            "max_calls": base_budget,
            "prompt_tokens": llm.prompt_tokens,
            "completion_tokens": llm.completion_tokens,
            "total_tokens": llm.prompt_tokens + llm.completion_tokens,
            "wall_sec": round(time.perf_counter() - t0, 2),
        },
        **grade,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    (cache_path.with_suffix(".py")).write_text(base_code, encoding="utf-8")
    mu = grade["mutation"]
    sb = grade["sandbox"]
    print(
        f"  [BASE-DONE]  {mod_import:50s} | {sb['verdict']:10s} | LC={sb['valid_line_coverage_pct']:5.1f}% "
        f"| Mut={mu['killed_total']:2d}/{mu['total_fixed_mutants']:2d} ({mu['fixed_mutation_score_pct']:5.1f}%) "
        f"| QTM={mu['quantum_killed']}/{mu['quantum_fixed_mutants']} | calls={llm.calls_used} tok={(llm.prompt_tokens+llm.completion_tokens)//1000}k",
        flush=True,
    )
    return rec


def run_phase3_arm(
    arm: str,
    mod_info: dict[str, Any],
    base_rec: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    p3_budget: int,
    frozen_mutants: list,
    out_path: Path,
) -> dict[str, Any]:
    """Run one strictly equal-budget Phase 3 arm (G1, G2, or G3) branching from identical `base_rec`."""
    if out_path.exists():
        print(f"    [ARM-CACHE] {arm:18s} | {mod_info['module_import']}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    mod_import = mod_info["module_import"]
    target_file = Path(mod_info["abs_path"])
    target_py = target_python_for(mod_info)
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)

    # Fresh copies of base state so arms NEVER mutate each other
    accepted_snippets = list(base_rec["accepted_snippets"])
    covered_so_far = set(base_rec["covered_lines"])
    fp_cache = json.loads(json.dumps(base_rec["fp_cache"]))
    exc_cache = json.loads(json.dumps(base_rec["exc_cache"]))
    base_cov_pct = base_rec["sandbox"]["valid_line_coverage_pct"]

    working_preamble = ""
    if accepted_snippets:
        p0, _ = split_test_file_ast(accepted_snippets[0])
        if p0.strip():
            working_preamble = f"Verified working imports from base suite:\n```python\n{p0[:1200]}\n```\n\n"

    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=p3_budget, temperature=0.0, seed=42)
    t0 = time.perf_counter()
    diag_wall_sec = 0.0
    diag_logs: list[dict[str, Any]] = []
    fp_agg = {"cand_passed_fns": 0, "cand_failed_fns": 0, "cand_total_fns": 0, "accepted_fns": 0, "rejected_runtime_d": 0}
    round_logs: list[dict[str, Any]] = []

    def _run_round(tag: str, prompt_body: str, max_att: int = 2) -> None:
        if llm.remaining() <= 0:
            return
        msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": prompt_body}]
        for att in range(max_att):
            if llm.remaining() <= 0:
                break
            reply = llm.chat(msgs)
            code = extract_python_code(reply)
            if not code:
                break
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mod_import, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
            )
            for k in fp_agg:
                fp_agg[k] += fc[k]
            round_logs.append({
                "tag": tag, "attempt": att + 1, "verdict": res.verdict,
                "wall_sec": res.wall_time_sec, **fc,
            })
            if ok:
                break
            if att + 1 < max_att and llm.remaining() > 0:
                alg_ctx = format_algebraic_context(fp_cache, exc_cache)
                if failed_blks:
                    err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:5])
                    fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(b for _, b in failed_blks[:5])
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"The passing tests were saved. Repair ONLY the failing test(s) below for `{mod_import}` "
                            f"while preserving strong mathematical/invariant assertions (do NOT weaken assertions into trivial shape checks, "
                            f"and keep inputs strictly within the API's documented contract):\n"
                            f"{alg_ctx}\nErrors:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                else:
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": f"Failed ({res.verdict}):\n{res.error_excerpt}\nFix and return ONLY ```python ... ```."})

    alg_ctx = format_algebraic_context(fp_cache, exc_cache)

    if arm == "G1_orig_quprobe":
        # Original coarse Module C (exact logic from run_L4_qtestweaver.py, NO SHARED_QUANTUM_TOOLBOX)
        cur_merged = merge_test_snippets_safe(accepted_snippets)
        t_d = time.perf_counter()
        deg_audit = audit_runtime_symmetry_degeneracy(fp_cache, cur_merged, is_quantum=True)
        diag_wall_sec += time.perf_counter() - t_d
        diag_logs.append({"round": 1, "orig_deg_audit": deg_audit})

        p_r1 = (
            f"Module `{mod_import}` currently achieves {base_cov_pct:.1f}% valid line coverage.\n"
            f"Dynamic runtime symmetry-degeneracy & oracle-coupling analysis detected the following empirical gaps "
            f"in the current test suite:\n"
            + "\n".join(f"- {f}" for f in deg_audit["findings"])
            + f"\n\n{working_preamble}{alg_ctx}\n\n"
            f"Write NEW standalone pytest test functions (use distinct `def test_g1_r1_*` names) that resolve these gaps "
            f"and verify exact quantitative outputs and mathematical/physical invariants across `{mod_import}`.\n"
            f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        p_r2 = (
            f"Write NEW standalone pytest test functions (use distinct `def test_g1_r2_*` names) for `{mod_import}` focused on:\n"
            "1. Differential cross-consistency between independent or equivalent execution paths/representations.\n"
            "2. Exact boundary conditions, parameter-contract exceptions, and quantitative invariants.\n\n"
            f"{working_preamble}{alg_ctx}\n{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        _run_round("G1_R1_ORIG_DEGEN", p_r1, max_att=2)
        _run_round("G1_R2_ORIG_DIFF", p_r2, max_att=2)

    elif arm == "G2_fixed_template":
        # CRITICAL CONTROL: Exact same SHARED_QUANTUM_TOOLBOX, applied with FIXED schedule, ZERO diagnosis!
        p_r1 = (
            f"Module `{mod_import}` currently achieves {base_cov_pct:.1f}% valid line coverage.\n"
            f"You are given the fixed non-degenerate quantum input and mathematical oracle toolbox below.\n"
            f"Apply a uniform FIXED-TEMPLATE strategy evenly across the public functions and classes of `{mod_import}`:\n"
            f"- For this round (Round 1/2), prioritize pairing input recipes [I1], [I2], [I3], and [I4] (whenever legal "
            f"per the API's contract) with oracle patterns [O1] (small-dim NumPy/SciPy reference) and [O2] (basis-change / local-unitary invariance).\n\n"
            f"{SHARED_QUANTUM_TOOLBOX}\n"
            f"{working_preamble}{alg_ctx}\n\n"
            f"Write NEW standalone pytest test functions (use distinct `def test_g2_r1_*` names) covering the module's public APIs.\n"
            f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        p_r2 = (
            f"Round 2/2 (Fixed-Template strategy, continuing for `{mod_import}`):\n"
            f"Apply the remaining patterns evenly across the public functions and classes of `{mod_import}`:\n"
            f"- Prioritize pairing [I5] (non-commuting pairs & qubit-asymmetric inputs) and [I6] (phase-rich circuits / odd-Y Pauli strings) "
            f"with [O3] (involution/adjoint equivariance & round-trip inversion) and [O4] (differential cross-path & exact boundary/contract checks).\n\n"
            f"{SHARED_QUANTUM_TOOLBOX}\n"
            f"{working_preamble}{alg_ctx}\n\n"
            f"Write NEW standalone pytest test functions (use distinct `def test_g2_r2_*` names).\n"
            f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        _run_round("G2_R1_FIXED_TMPL", p_r1, max_att=2)
        _run_round("G2_R2_FIXED_TMPL", p_r2, max_att=2)

    elif arm == "G3_diag_selected":
        # DIAGNOSIS-GUIDED SELECTION: Exact same SHARED_QUANTUM_TOOLBOX + live closed-loop `quprobe_diag_v2`!
        for r_idx in (1, 2):
            if llm.remaining() <= 0:
                break
            cur_merged = _strict_merge(accepted_snippets, target_file, target_py)
            t_d = time.perf_counter()
            diag = run_diag_v2_probe(
                cur_merged, mod_import, target_py,
                run_return_probes=True, max_probe_fns=14, max_probe_total_sec=10.0, timeout_sec=35,
            )
            sel = select_targeted_blindspots(diag, max_items=8)
            diag_wall_sec += time.perf_counter() - t_d
            diag_logs.append({
                "round": r_idx,
                "probe_wall_sec": diag.get("wall_sec", 0.0),
                "return_probe_stats": diag.get("return_probe_stats", {}),
                "total_findings": sel.get("total_findings", 0),
                "counts": sel.get("counts", {}),
                "selected_codes": [(it["code"], it["fn"], it["slot"]) for it in sel.get("selected", [])],
            })
            alg_ctx = format_algebraic_context(fp_cache, exc_cache)
            p_body = (
                f"Module `{mod_import}` currently achieves {base_cov_pct:.1f}% valid line coverage (Diagnosis Round {r_idx}/2).\n"
                f"Instead of spreading effort blindly, allocate your test budget strictly to the top **diagnosed blind spots** "
                f"measured on the current passing test suite below, using the paired recipe IDs from the shared toolbox:\n\n"
                f"{sel['prompt_block']}\n\n"
                f"{SHARED_QUANTUM_TOOLBOX}\n"
                f"{working_preamble}{alg_ctx}\n\n"
                f"Write NEW standalone pytest test functions (use distinct `def test_g3_r{r_idx}_*` names) that directly close "
                f"EACH numbered blind spot above with legal inputs (respecting API contracts) and exact complex/invariant assertions.\n"
                f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
                f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
            )
            _run_round(f"G3_R{r_idx}_DIAG_SEL", p_body, max_att=2)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    final_code = _strict_merge(accepted_snippets, target_file, target_py)
    grade = _grade_final(final_code, mod_import, target_file, target_py, frozen_mutants)
    cand_tot = fp_agg["cand_total_fns"]
    cand_fp_pct = round(100.0 * fp_agg["cand_failed_fns"] / cand_tot, 2) if cand_tot > 0 else 0.0

    rec = {
        "arm": arm,
        "module_import": mod_import,
        "framework": mod_info["framework"],
        "toolbox_sha256": sha256_str(SHARED_QUANTUM_TOOLBOX) if arm in ("G2_fixed_template", "G3_diag_selected") else None,
        "p3_llm_stats": {
            "calls_used": llm.calls_used,
            "max_calls": p3_budget,
            "prompt_tokens": llm.prompt_tokens,
            "completion_tokens": llm.completion_tokens,
            "total_tokens": llm.prompt_tokens + llm.completion_tokens,
            "p3_total_wall_sec": round(time.perf_counter() - t0, 2),
            "diag_probe_wall_sec": round(diag_wall_sec, 2),
        },
        "candidate_fn_stats": {**fp_agg, "candidate_fp_rate_pct": cand_fp_pct},
        "diag_logs": diag_logs,
        "round_logs": round_logs,
        **grade,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_path.with_suffix(".py")).write_text(final_code, encoding="utf-8")

    b_k = base_rec["mutation"]["killed_total"]
    b_qk = base_rec["mutation"]["quantum_killed"]
    mu = grade["mutation"]
    sb = grade["sandbox"]
    print(
        f"    -> {arm:18s} | {sb['verdict']:10s} | LC={sb['valid_line_coverage_pct']:5.1f}% "
        f"| Mut={mu['killed_total']:2d}/{mu['total_fixed_mutants']:2d} ({mu['fixed_mutation_score_pct']:5.1f}%, {mu['killed_total']-b_k:+d}) "
        f"| QTM={mu['quantum_killed']}/{mu['quantum_fixed_mutants']} ({mu['quantum_killed']-b_qk:+d}) "
        f"| Cond={mu['cond_mutation_score_pct']:5.1f}% | FP={fp_agg['cand_failed_fns']}/{cand_tot} "
        f"| calls={llm.calls_used} tok={(llm.prompt_tokens+llm.completion_tokens)//1000}k diag={diag_wall_sec:.1f}s",
        flush=True,
    )
    return rec


def summarize_pilot(mods: list[dict[str, Any]], out_dir: Path) -> None:
    arms = ["BASE", "G1_orig_quprobe", "G2_fixed_template", "G3_diag_selected"]
    # Collect unique mutant kill maps: arm -> {(module, mutant_id): (killed_bool, family, operator)}
    kill_maps: dict[str, dict[tuple[str, str], tuple[bool, str, str]]] = {a: {} for a in arms}
    arm_recs: dict[str, list[dict]] = {a: [] for a in arms}

    for m in mods:
        mid = m["module_import"].replace(".", "__")
        bp = out_dir / "runs" / f"{mid}__BASE.json"
        if bp.exists():
            r = json.loads(bp.read_text(encoding="utf-8"))
            arm_recs["BASE"].append(r)
            for md in r.get("mutation_details", []):
                kill_maps["BASE"][(m["module_import"], md["mutant_id"])] = (bool(md["killed"]), md["family"], md["operator"])
        for a in arms[1:]:
            ap = out_dir / "runs" / f"{mid}__{a}.json"
            if ap.exists():
                r = json.loads(ap.read_text(encoding="utf-8"))
                arm_recs[a].append(r)
                for md in r.get("mutation_details", []):
                    kill_maps[a][(m["module_import"], md["mutant_id"])] = (bool(md["killed"]), md["family"], md["operator"])

    print("\n" + "=" * 116)
    print(f"CONTROLLED 3-ARM PILOT SUMMARY (UNIQUE FROZEN MUTANTS, n={len(mods)} unseen quantum modules)")
    print("=" * 116)
    print(
        f"{'Arm':19s} | {'Suite3/3':>8s} | {'LCov':>6s} | {'BCov':>6s} | "
        f"{'UniqMut':>13s} | {'UniqQTM':>11s} | {'CondAll':>7s} | {'TO-Kill':>7s} | {'CandFP%':>7s} | {'P3Tok':>7s} | {'Diag(s)':>7s}"
    )
    print("-" * 116)

    summary_rows = {}
    for a in arms:
        rs = arm_recs[a]
        if not rs:
            continue
        n = len(rs)
        s3 = 100.0 * sum(1 for r in rs if r["sandbox"]["verdict"] == "VALID_PASS") / n
        lc = sum(r["sandbox"]["valid_line_coverage_pct"] for r in rs) / n
        bc = sum(r["sandbox"]["valid_branch_coverage_pct"] for r in rs) / n
        kt = sum(r["mutation"]["killed_total"] for r in rs)
        tt = sum(r["mutation"]["total_fixed_mutants"] for r in rs)
        qk = sum(r["mutation"]["quantum_killed"] for r in rs)
        qt = sum(r["mutation"]["quantum_fixed_mutants"] for r in rs)
        ck = sum(r["mutation"]["killed_on_covered"] for r in rs)
        ct = sum(r["mutation"]["covered_fixed_mutants"] for r in rs)
        tokill = sum(r["mutation"].get("killed_timeout_count", 0) for r in rs)
        if a == "BASE":
            fp_s = "    N/A"
            ptok = sum(r["base_llm_stats"]["total_tokens"] for r in rs) / n / 1000.0
            dsec = 0.0
        else:
            cf = sum(r["candidate_fn_stats"]["cand_failed_fns"] for r in rs)
            ctot = sum(r["candidate_fn_stats"]["cand_total_fns"] for r in rs)
            fp_pct = 100.0 * cf / ctot if ctot > 0 else 0.0
            fp_s = f"{fp_pct:6.1f}%"
            ptok = sum(r["p3_llm_stats"]["total_tokens"] for r in rs) / n / 1000.0
            dsec = sum(r["p3_llm_stats"]["diag_probe_wall_sec"] for r in rs) / n
        mut_pct = 100.0 * kt / max(tt, 1)
        qmut_pct = 100.0 * qk / max(qt, 1)
        cond_pct = 100.0 * ck / max(ct, 1)
        print(
            f"{a:19s} | {s3:7.1f}% | {lc:5.1f}% | {bc:5.1f}% | "
            f"{kt:3d}/{tt:<3d} {mut_pct:5.1f}% | {qk:2d}/{qt:<2d} {qmut_pct:5.1f}% | "
            f"{cond_pct:6.1f}% | {tokill:7d} | {fp_s} | {ptok:6.1f}k | {dsec:6.1f}s"
        )
        summary_rows[a] = {
            "n_modules": n, "suite_3x_pct": round(s3, 2),
            "valid_line_cov_pct": round(lc, 2), "valid_branch_cov_pct": round(bc, 2),
            "unique_killed": kt, "unique_total": tt, "unique_mut_pct": round(mut_pct, 2),
            "unique_qtm_killed": qk, "unique_qtm_total": qt, "unique_qtm_pct": round(qmut_pct, 2),
            "cond_killed": ck, "cond_covered": ct, "cond_pct": round(cond_pct, 2),
            "timeout_kills": tokill, "avg_tokens_k": round(ptok, 1), "avg_diag_sec": round(dsec, 2),
        }

    # Per-operator unique kill breakdown
    print("\n--- Per-Operator Unique Mutant Kills ---")
    all_keys = sorted(kill_maps["BASE"].keys())
    ops = sorted({kill_maps["BASE"][k][2] for k in all_keys})
    op_table = {}
    for op in ops:
        op_keys = [k for k in all_keys if kill_maps["BASE"][k][2] == op]
        tot_op = len(op_keys)
        parts = []
        op_table[op] = {"total": tot_op}
        for a in arms:
            k_op = sum(1 for k in op_keys if kill_maps[a].get(k, (False,))[0])
            op_table[op][a] = k_op
            parts.append(f"{a[:2]}={k_op:2d}/{tot_op:<2d}")
        print(f"  {op:22s}: " + " | ".join(parts))

    # Paired unique-mutant McNemar breakdown (only on modules present in both arms)
    print("\n--- Paired Unique-Mutant Diffs (McNemar Discordant Pairs) ---")
    pairs_out = {}
    for a1, a2 in [("G3_diag_selected", "G2_fixed_template"), ("G3_diag_selected", "G1_orig_quprobe"), ("G2_fixed_template", "G1_orig_quprobe")]:
        shared = sorted(set(kill_maps[a1]) & set(kill_maps[a2]))
        both = sum(1 for k in shared if kill_maps[a1][k][0] and kill_maps[a2][k][0])
        only1 = [k for k in shared if kill_maps[a1][k][0] and not kill_maps[a2][k][0]]
        only2 = [k for k in shared if kill_maps[a2][k][0] and not kill_maps[a1][k][0]]
        neither = len(shared) - both - len(only1) - len(only2)
        q_only1 = sum(1 for k in only1 if kill_maps[a1][k][1] == "QUANTUM")
        q_only2 = sum(1 for k in only2 if kill_maps[a2][k][1] == "QUANTUM")
        print(
            f"  {a1:18s} vs {a2:18s} (n={len(shared)}): both={both} | "
            f"only_{a1[:2]}={len(only1)} (QTM={q_only1}) | only_{a2[:2]}={len(only2)} (QTM={q_only2}) | neither={neither}"
        )
        pairs_out[f"{a1}_vs_{a2}"] = {
            "n_shared": len(shared), "both": both,
            "only_a1": len(only1), "only_a1_qtm": q_only1, "only_a1_ids": [f"{m}::{id_}" for m, id_ in only1],
            "only_a2": len(only2), "only_a2_qtm": q_only2, "only_a2_ids": [f"{m}::{id_}" for m, id_ in only2],
            "neither": neither,
        }

    # Per-module breakdown
    print("\n--- Per-Module Unique Mutant Kills (total / QTM) ---")
    per_mod = []
    for m in mods:
        mi = m["module_import"]
        mid = mi.replace(".", "__")
        row = {"module": mi}
        cols = []
        for a in arms:
            p = out_dir / "runs" / f"{mid}__{a}.json"
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8"))
                mu = r["mutation"]
                cols.append(f"{a[:2]}={mu['killed_total']:2d}/{mu['total_fixed_mutants']}({mu['quantum_killed']}/{mu['quantum_fixed_mutants']}Q)")
                row[a] = f"{mu['killed_total']}/{mu['total_fixed_mutants']} ({mu['quantum_killed']}/{mu['quantum_fixed_mutants']}Q)"
            else:
                cols.append(f"{a[:2]}=--")
        print(f"  {mi:52s} | " + " | ".join(cols))
        per_mod.append(row)

    (out_dir / "pilot_summary.json").write_text(
        json.dumps({"summary": summary_rows, "per_operator": op_table, "paired_diffs": pairs_out, "per_module": per_mod}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved pilot summary -> {out_dir / 'pilot_summary.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--base-budget", type=int, default=8)
    ap.add_argument("--p3-budget", type=int, default=4)
    ap.add_argument("--max-modules", type=int, default=6)
    ap.add_argument("--only-summary", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HOLDOUT_DIR / "holdout_20q_10c_manifest.json").read_text(encoding="utf-8"))
    frozen_mutants_path = HOLDOUT_DIR / "holdout_frozen_mutants.json"
    mods = select_pilot_modules(manifest)[: args.max_modules]
    all_muts = {m["module_import"]: load_frozen_mutants(frozen_mutants_path, m["module_import"]) for m in mods}

    if args.only_summary:
        summarize_pilot(mods, OUT_DIR)
        return

    # Write pre-run SHA-256 freeze manifest BEFORE making any LLM call!
    freeze_path = OUT_DIR / "PRE_RUN_FREEZE_SHA256.json"
    freeze_info = {
        "selection_rule": "cleanroom_holdout_v1 quantum_modules with n_q_mutants >= 5 and num_branches >= 20",
        "selected_modules": [m["module_import"] for m in mods],
        "n_modules": len(mods),
        "total_unique_mutants": sum(len(all_muts[m["module_import"]]) for m in mods),
        "total_unique_qtm_mutants": sum(
            sum(1 for x in all_muts[m["module_import"]] if x.family == "QUANTUM") for m in mods
        ),
        "base_budget_calls": args.base_budget,
        "p3_budget_calls_per_arm": args.p3_budget,
        "model": args.model,
        "temperature": 0.0,
        "seed": 42,
        "shared_toolbox_sha256": sha256_str(SHARED_QUANTUM_TOOLBOX),
        "quprobe_diag_v2_sha256": sha256_file(BENCH_DIR / "quprobe_diag_v2.py"),
        "pilot_runner_sha256": sha256_file(Path(__file__)),
        "frozen_mutants_sha256": sha256_file(frozen_mutants_path),
    }
    if not freeze_path.exists():
        freeze_path.write_text(json.dumps(freeze_info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== PRE-RUN FROZEN PILOT CONFIG ===", flush=True)
    print(json.dumps(freeze_info, indent=2, ensure_ascii=False), flush=True)

    env = load_env(BENCH_DIR / ".env")
    base_url = env.get("OPENAI_BASE_URL") or os.environ["OPENAI_BASE_URL"]
    api_key = env.get("OPENAI_API_KEY") or os.environ["OPENAI_API_KEY"]

    runs_dir = OUT_DIR / "runs"
    for idx, m in enumerate(mods, 1):
        mi = m["module_import"]
        mid = mi.replace(".", "__")
        fmuts = all_muts[mi]
        print(f"\n[{idx}/{len(mods)}] === {mi} ({m['framework']}, loc={m['exec_loc']}, br={m['num_branches']}, mut={len(fmuts)}, qtm={m['n_q_mutants']}) ===", flush=True)
        base_rec = build_shared_base(
            m, base_url, api_key, args.model, args.base_budget, fmuts,
            runs_dir / f"{mid}__BASE.json",
        )
        for arm in ("G1_orig_quprobe", "G2_fixed_template", "G3_diag_selected"):
            run_phase3_arm(
                arm, m, base_rec, base_url, api_key, args.model, args.p3_budget, fmuts,
                runs_dir / f"{mid}__{arm}.json",
            )

    summarize_pilot(mods, OUT_DIR)


if __name__ == "__main__":
    main()
