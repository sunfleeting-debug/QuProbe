#!/usr/bin/env python3
"""Experiment 2 (Unseen 20-Module Hard-Tier Quantum Holdout: RQ1 / RQ2 / RQ3) Unified Runner & Offline Reporter.

Evaluates on the frozen 20-module hard-tier cross-4-framework pure-quantum holdout (`exp2_quantum_eval/`):
  - Strictly ZERO overlap with Exp 1 (12Q), 6 Dev modules, `cleanroom_holdout_v1` (20Q), and all 47 Real Bugs.
  - Strictly READ-ONLY on all frozen directories (`exp1_motivation_v3/`, `cleanroom_holdout_v1/`, `pilot_v5_verify/`, etc.).

Supported Methods (100% same backbone, Bug #1 v2 expression-line coverage, Dual-Protocol + Equiv-FP% grading):
  1. Shared-BASE Phase-3 Ablation Ladder (RQ2 — 100% ZERO-CONFOUNDER PARITY, ZERO FALLBACK):
       - `BASE`                 : Common Phase 1 (seed) + Phase 2 (branch expansion), up to `base_budget=8` calls.
       - `G2_clean_fresh`       : Fixed quantum template (2 rounds, `p3_budget=4`, identical clean imports-only
                                  preamble + `SHARED_QUANTUM_TOOLBOX`, NO diagnostics, NO Stage 3b gate).
       - `QuProbe_v41_raw`      : Frozen `quprobe_final.py` (v4.1) using raw top-3 coordinate witnesses,
                                  NO contract-aware observable selection, NO Stage 3b gate.
       - `QuProbe_v5_no_eqgate` : Frozen `quprobe_v5.py` with Contract-Aware Equivalence-Stable Observable
                                  Selection (Greedy Set Cover + Phase-B diversity), WITHOUT Stage 3b execution gate.
       - `QuProbe_v5`           : Complete frozen `quprobe_v5.py` (Contract-Aware Observable Selection + Orthogonal
                                  Stage 1 + 4-State Probe Tracking + Cross-Process Stability + Caller Anchor Retention
                                  + Stage 3b Execution-Side Equivalence Gate + Zero-Loss Equivalence Formulas).
  2. Experiment 1 SOTA Baselines (RQ1):
       - `B1_vanilla_llm`, `B2_coverup` (FSE'25), `B3_testweaver` (ICSE'26), `B4_agentless` (FSE'25),
         `B4p_agentless_qprompt`, `B5_swe_agent` (Docker), `B6_deepseek_harness` (Docker, 1800s),
         `B7_claude_code` (Docker, 1800s), `B8_codex_cli` (Docker, 1800s),
         `B9_advertest` (ISSTA'26, emits raw + filtered), `B10_ach` (FSE'25 Meta ACH).
  3. Cross-Model Generalization (RQ3):
       - `--model Qwen` (12 stratified modules: 3 per framework).

One-command 0-API offline report rebuild:
  python quantum_testgen_bench/run_exp2_eval.py --report-only [--exp2-dir DIR] [--runs-dir DIR] [--out-dir DIR]
"""
from __future__ import annotations

import os

for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import ast
import csv
import io
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
import random
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
DEFAULT_EXP2_DIR = BENCH_DIR / "exp2_quantum_eval"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import exp2_run_store as store
from token_guard import budget_job
from fair_archive import save_full
from exp2_grading import IncompleteGrade, grade_test_suite
from equiv_fp_eval import CONFIRMED_TRANSFORMS, evaluate_equiv_fp
from fair_harness import (
    HIGH_LEVEL_QUANTUM_PRINCIPLES,
    compact_source_with_line_numbers,
    extract_module_api_skeleton,
    filter_passing_test_functions,
    merge_test_snippets_safe,
    split_test_file_ast,
)
from faithful_baselines import (
    run_B2_coverup_faithful,
    run_B3_testweaver_faithful,
    run_B9_advertest,
    run_B10_ach,
)
from quantum_mutator import MutantSpec
from qsemcov import format_qsemcov_obligations_for_prompt, run_qsemcov, saturated_oracle_focus
from quprobe_final import (
    format_unmasked_witness_lines as format_v41_witness_lines,
    run_diag_final_probe,
    select_targeted_blindspots_final,
)
from quprobe_v5 import (
    SHARED_QUANTUM_TOOLBOX,
    extract_caller_anchor_snippets,
    extract_clean_imports_only,
    extract_named_test_sources,
    filter_equiv_stable_tests,
    format_admissible_witness_lines,
    run_diag_v5_probe,
    select_targeted_blindspots_v5,
)
from run_exp1_v3_baselines import (
    _compute_testcase_stats,
    _is_infra_white_sheet,
    run_B1_vanilla_llm,
    run_B4_agentless,
    run_B5_swe_agent,
    run_B6_deepseek_harness,
    run_B7_claude_code,
    run_B8_codex_cli,
    safe_mod_id,
)
from run_g1_g2_g3_pilot import (
    BUDGET_NOTE,
    SYS_MSG,
    _harvest_snippet,
    _strict_merge,
    sha256_file,
    sha256_str,
)
from run_L4_qtestweaver import (
    extract_uncovered_branch_targets,
    format_algebraic_context,
)
from run_phase3_baselines import (
    BudgetedLLMClient,
    extract_python_code,
    fast_check,
    load_env,
)
from sandbox_runner import get_target_module_structure, run_test_in_sandbox

# ---------------------------------------------------------------------------
# Method Rosters & Frozen Prompt Constants (exact match to verified pilot v5)
# ---------------------------------------------------------------------------

PHASE3_LADDER_ARMS = [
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

BASE_DEPENDENT_ARMS = frozenset(PHASE3_LADDER_ARMS) | frozenset(QSEMCOV_LADDER_ARMS)

QSEMCOV_SOTA_ARMS = [
    "B2_coverup",
    "B3_testweaver",
    "B9_advertest",
    "B10_ach",
]

QSEMCOV_FULL_ARMS = QSEMCOV_SOTA_ARMS + QSEMCOV_LADDER_ARMS

QSEMCOV_RQ3_ARMS = [
    "B2_coverup",
    "B9_advertest",
    "B10_ach",
    "BASE",
    "G2_clean_fresh",
    "FixedContract_EqGate",
    "QSemCov_Full",
]

RQ1_API_METHODS = [
    "B1_vanilla_llm",
    "B2_coverup",
    "B3_testweaver",
    "B4_agentless",
    "B4p_agentless_qprompt",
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

RQ1_FULL_METHODS = [
    "B1_vanilla_llm",
    "B2_coverup",
    "B3_testweaver",
    "B4_agentless",
    "B4p_agentless_qprompt",
    "B5_swe_agent",
    "B6_deepseek_harness",
    "B7_claude_code",
    "B8_codex_cli",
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

RQ2_ABLATIONS = [
    "BASE",
    "BASE_Extra4",
    "G2_clean_fresh",
    "FixedContract_EqGate",
    "QuProbe_v41_raw",
    "QuProbe_v5_diag_fixed_obs",
    "QuProbe_v5_no_eqgate",
    "QuProbe_v5",
]

RQ3_METHODS = [
    "B2_coverup",
    "B3_testweaver",
    "B9_advertest",
    "B10_ach",
    "BASE",
    "G2_clean_fresh",
    "FixedContract_EqGate",
    "QuProbe_v5",
]

REPORT_METHOD_ORDER = [
    "B1_vanilla_llm",
    "B2_coverup",
    "B3_testweaver",
    "B4_agentless",
    "B4p_agentless_qprompt",
    "B5_swe_agent",
    "B6_deepseek_harness",
    "B7_claude_code",
    "B8_codex_cli",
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

EQUIVALENCE_SAFE_ASSERTION_RULES = (
    "CONTRACT-AWARE EQUIVALENCE-STABLE ASSERTION RULES (use gauge-invariant assertions for gauge-free APIs so tests catch physical bugs without false positives on equivalent implementations):\n"
    "- Eigenvectors / gauge-free pure states (`eigenstates`/`groundstate`/`rand_ket`/`Statevector` prep vs reference `ref`): NEVER write raw `assert_allclose(v, ref)`! "
    "Assert rank-1 projector equality `np.testing.assert_allclose(np.outer(v, np.conj(v)), np.outer(ref, np.conj(ref)), rtol=1e-6, atol=1e-7)` PLUS Pauli expectations (`<Y>`).\n"
    "- Degenerate eigensubspaces (`|lam_i - lam_j| <= 1e-8`, basis matrix `V` of shape `(d, m)`): NEVER assert single-column eigenvectors! "
    "Assert residual `||A @ v - lam * v|| < 1e-6` AND subspace projector `P_lam = V @ V.conj().T` (algebraically invariant under all `V -> V @ U`).\n"
    "- Documented canonical state constructors (`basis`, `fock`, `ket`, `bra`, `bell_state`, `ghz_state`, `coherent`, `Statevector.from_label`): exact coordinates and projector/Pauli invariants are both valid.\n"
    "- Standalone circuits (`QuantumCircuit`/`cirq.Circuit` vs reference `U_ref`, excluding explicit `global_phase`/`controlled` APIs): NEVER lock raw `Operator(qc).data`! "
    "Assert normalized Hilbert-Schmidt overlap `np.testing.assert_allclose(abs(np.trace(U_ref.conj().T @ U)) / U.shape[0], 1.0, rtol=1e-6, atol=1e-7)` "
    "PLUS Heisenberg Pauli transfer `np.real(np.trace(U.conj().T @ P @ U @ Q)) / d`.\n"
    "- Kraus channels (`Kraus` / `_to_kraus`): NEVER compare raw Kraus matrices! Compare `Choi(res).data` or channel action `sum(K @ rho @ K.conj().T for K in ks)`.\n"
    "- Fixed-basis operators/superoperators/density matrices/gradients/scalars (`Qobj` oper/super, `QobjEvo`, `DensityMatrix`, `ndarray` grad, floats): "
    "exact complex matrix/vector entries (`assert_allclose`) and quantitative assertions are directly valid."
)

_BASE_LOCK_GUARD = threading.Lock()
_BASE_LOCKS: dict[str, threading.Lock] = {}


def _lock_for_module(mod_import: str) -> threading.Lock:
    with _BASE_LOCK_GUARD:
        if mod_import not in _BASE_LOCKS:
            _BASE_LOCKS[mod_import] = threading.Lock()
        return _BASE_LOCKS[mod_import]


def _extract_test_names(code: str) -> set[str]:
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return set()
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}


def _compute_p3_equiv_fp(eq_res: dict[str, Any], base_fns: set[str]) -> dict[str, Any]:
    """Compute Equiv-FP% strictly restricted to Phase-3 newly-added test functions."""
    p3_trig = 0
    p3_fp = 0
    per_eq: dict[str, Any] = {}
    for eq, d in (eq_res.get("per_transform") or {}).items():
        trigs = [t for t in (d.get("triggered_test_names") or []) if t.partition("[")[0] not in base_fns]
        fps = [t for t in (d.get("failing_tests") or []) if t.partition("[")[0] not in base_fns]
        p3_trig += len(trigs)
        p3_fp += len(fps)
        per_eq[eq] = {
            "p3_triggered": len(trigs),
            "p3_fp": len(fps),
            "p3_equiv_fp_pct": round(100.0 * len(fps) / len(trigs), 2) if trigs else None,
            "p3_failing_tests": fps,
        }
    return {
        "p3_total_triggered": p3_trig,
        "p3_total_fp": p3_fp,
        "p3_equiv_fp_pct": round(100.0 * p3_fp / p3_trig, 2) if p3_trig > 0 else None,
        "per_transform": per_eq,
    }


def _filter_public_alg_ctx(alg_ctx: str, has_anchor: bool) -> str:
    if not alg_ctx or not has_anchor:
        return alg_ctx
    return "\n".join(ln for ln in alg_ctx.splitlines() if "._" not in ln)


def _format_inloop_witness_feedback_v41(survived_rfs: list[dict[str, Any]], new_snip: str) -> str:
    sorted_rfs = sorted(
        survived_rfs,
        key=lambda r: (0 if float((r.get("witness") or {}).get("max_imag", 0.0)) > 1e-6 else 1, r["fn"]),
    )
    witness_callers: list[str] = []
    blocks: list[str] = []
    for rf in sorted_rfs[:5]:
        w = rf.get("witness") or {}
        if w.get("caller"):
            witness_callers.append(w["caller"])
        w_lines = format_v41_witness_lines([rf], max_coords=3)
        blocks.append(
            f"- `{rf['fn']}` (`{rf['return_kind']}`) survived `{rf['probe']}`:\n"
            f"{w_lines or '   (assert full complex/numeric array/scalar entries with np.testing.assert_allclose)'}"
        )
    caller_src = extract_named_test_sources(new_snip, witness_callers, max_tests=2, max_chars=1500)
    out = "\n".join(blocks)
    if caller_src:
        out += "\n\nExact Passing Test(s) You Just Wrote in Attempt 1 (clone their non-degenerate inputs & add the exact witness assertions above):\n\n" + caller_src
    return out


def _format_inloop_witness_feedback_v5(survived_rfs: list[dict[str, Any]], new_snip: str) -> str:
    sorted_rfs = sorted(
        survived_rfs,
        key=lambda r: (0 if float((r.get("witness") or {}).get("max_imag", 0.0)) > 1e-6 else 1, r["fn"]),
    )
    witness_callers: list[str] = []
    blocks: list[str] = []
    for rf in sorted_rfs[:5]:
        fn = rf["fn"]
        probes_s = ", ".join(f"`{p}`" for p in (rf.get("probes") or [rf["probe"]])[:4])
        w = rf.get("witness") or {}
        if w.get("caller"):
            witness_callers.append(w["caller"])
        w_lines = format_admissible_witness_lines([rf], max_obs=3)
        blocks.append(
            f"- `{fn}` (`{rf['return_kind']}`, contract=`{w.get('contract', 'N/A')}`) survived {probes_s}:\n"
            f"{w_lines or '   (assert equivalence-stable quantitative observables + independent invariants)'}"
        )
    caller_src = extract_named_test_sources(new_snip, witness_callers, max_tests=2, max_chars=1500)
    out = "\n".join(blocks)
    if caller_src:
        out += "\n\nExact Passing Test(s) You Just Wrote in Attempt 1 (clone their non-degenerate inputs & add the admissible witness assertions above):\n\n" + caller_src
    return out


# ---------------------------------------------------------------------------
# B4p: Pure Quantum-Prompt Control (identical to B4 + HIGH_LEVEL_QUANTUM_PRINCIPLES)
# ---------------------------------------------------------------------------

def run_B4p_agentless_qprompt(
    src: str, mod_import: str, target_file: Path, target_py: Path, base_url: str, api_key: str, model: str
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    compact_src = compact_source_with_line_numbers(src, max_lines=1200)
    total_calls = total_in = total_out = llm_errs = 0
    models_seen: set[str] = set()

    planner = BudgetedLLMClient(base_url, api_key, model, max_calls=2, temperature=0.0, seed=42)
    plan_text = planner.chat([
        {"role": "system", "content": "You are an expert Python & quantum software test architect. Produce a concise, concrete test plan."},
        {"role": "user", "content": (
            f"Analyze quantum module `{mod_import}` and list:\n"
            "1. Every public function/class and its algebraic/input contracts.\n"
            "2. All non-trivial branches, boundary inputs, and error-handling paths.\n"
            "3. Key quantum/mathematical invariants that tests should assert.\n\n"
            f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}\n\n"
            f"```python\n{compact_src}\n```"
        )},
    ])
    total_calls += planner.calls_used
    total_in += planner.prompt_tokens
    total_out += planner.completion_tokens
    llm_errs += getattr(planner, "error_count", 0)
    models_seen |= planner.returned_models

    sys_gen = (
        "You are an expert Python test engineer. Write a thorough, standalone, deterministic pytest unit test file "
        "with top-level `def test_*` functions (do not wrap tests in classes) implementing the test plan. "
        "Output ONLY a single ```python ... ``` code block."
    )
    sample_specs = [
        (0.0, 42, "Focus on comprehensive core API behavior and exact quantitative / quantum invariant assertions."),
        (0.6, 101, "Focus heavily on edge cases, complex non-diagonal/non-real inputs, optional flags, and corner branches."),
        (0.6, 202, "Focus heavily on error handling (pytest.raises), invalid dimensions/contracts, and boundary conditions."),
        (0.6, 303, "Focus on deep end-to-end properties, round-trip consistency, differential identities, and hard-to-reach paths."),
    ]
    harvested: list[tuple[int, str]] = []

    for temp, seed, focus in sample_specs:
        cli = BudgetedLLMClient(base_url, api_key, model, max_calls=3, temperature=temp, seed=seed)
        msgs = [
            {"role": "system", "content": sys_gen},
            {"role": "user", "content": (
                f"Module `{mod_import}`.\nFocus: {focus}\n\n"
                f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}\n\n"
                f"Test Plan:\n{plan_text[:3000]}\n\n"
                f"Module Source:\n```python\n{compact_src}\n```\n"
                "Output a complete, runnable pytest file."
            )},
        ]
        best_sample = ""
        for rep in range(3):
            reply = cli.chat(msgs)
            code = extract_python_code(reply)
            if not code:
                break
            msgs.append({"role": "assistant", "content": reply})
            res = fast_check(code, target_file, target_py)
            if res.verdict == "VALID_PASS":
                best_sample = code
                break
            if rep < 2:
                msgs.append({"role": "user", "content": (
                    f"Running pytest failed ({res.verdict}):\n{res.error_excerpt}\n"
                    "Fix the failing tests and return the complete corrected ```python ... ``` file."
                )})
            else:
                kept = filter_passing_test_functions(code, target_py, timeout_sec=60)
                if kept.strip():
                    best_sample = kept

        total_calls += cli.calls_used
        total_in += cli.prompt_tokens
        total_out += cli.completion_tokens
        llm_errs += getattr(cli, "error_count", 0)
        models_seen |= cli.returned_models

        if best_sample:
            chk = fast_check(best_sample, target_file, target_py)
            if chk.verdict == "VALID_PASS":
                harvested.append((len(chk.executed_lines), best_sample))

    harvested.sort(key=lambda x: -x[0])
    chosen: list[str] = []
    cov_set: set[int] = set()
    for _, cand in harvested:
        chk = fast_check(cand, target_file, target_py)
        if not chosen or (set(chk.executed_lines) - cov_set):
            merged_try = merge_test_snippets_safe(chosen + [cand])
            chk_m = fast_check(merged_try, target_file, target_py)
            if chk_m.verdict == "VALID_PASS":
                chosen.append(cand)
                cov_set |= set(chk_m.executed_lines)

    final_code = merge_test_snippets_safe(chosen)
    meta = {
        "api_calls": total_calls,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "total_tokens": total_in + total_out,
        "llm_error_count": llm_errs,
        "gen_wall_sec": round(time.perf_counter() - t0, 2),
        "diag_probe_wall_sec": 0.0,
        "returned_models": sorted(models_seen),
        "samples_harvested": len(harvested),
        "samples_merged": len(chosen),
        "uses_quantum_prompt": True,
    }
    return final_code, meta


# ---------------------------------------------------------------------------
# Shared Phase 1+2 BASE Builder (thread-safe per module, cached for RQ2 ladder)
# ---------------------------------------------------------------------------

def _generate_base(mod_info, base_url, api_key, model, base_budget):
    mi = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)
    api_skeleton = extract_module_api_skeleton(src, max_chars=2600)
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    all_branch_lines = set(mod_struct.get("branch_header_lines", []))

    print(
        f"  [RUN] {'BASE':22s} | [{mod_info['framework']:9s}] {mi} "
        f"(L={mod_info['exec_lines']}, B={mod_info['branch_headers']}, budget={base_budget}) ...",
        flush=True,
    )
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
            f"Write a thorough, standalone pytest unit test suite for `{mi}`.\n"
            f"Cover all major public functions, classes, and branches with strong quantitative assertions.\n"
            f"Always import from `{mi}`.\n"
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
        ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
            code, mi, target_file, target_py,
            accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
        )
        save_full(accepted_snippets)
        if ok:
            break
        if failed_blks and accepted_snippets:
            alg_ctx = format_algebraic_context(fp_cache, exc_cache)
            err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:5])
            fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(b for _, b in failed_blks[:5])
            seed_msgs = [
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": (
                    f"The passing tests for `{mi}` were saved. Repair ONLY the failing test function(s) below.\n\n"
                    f"{alg_ctx}\n\nErrors:\n{err_txt}\n\n```python\n{fail_src}\n```"
                )},
            ]
        else:
            seed_msgs.append({"role": "assistant", "content": reply})
            alg_ctx = format_algebraic_context(fp_cache, exc_cache)
            if fc.get("rejected_runtime_d"):
                seed_msgs.append({"role": "user", "content": (
                    f"Execution exceeded the per-snippet wall-time budget (wall={res.wall_time_sec:.1f}s).\n"
                    "Reduce problem sizes (small qubit/Hilbert dimensions) and keep tests fast, then return the complete corrected pytest file."
                )})
            else:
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
            seg_chunks.append(
                f"### Uncovered `{t['name']}` (missing lines: {t['missing'][:30]}{br_note})\n"
                f"```python\n{t['code'][:3000]}\n```"
            )
        alg_ctx = format_algebraic_context(fp_cache, exc_cache)
        working_preamble = ""
        if accepted_snippets:
            p0, _ = split_test_file_ast(accepted_snippets[0])
            if p0.strip():
                working_preamble = f"Verified working imports:\n```python\n{p0[:1200]}\n```\n\n"
        exp_msgs = [
            {"role": "system", "content": SYS_MSG},
            {"role": "user", "content": (
                f"Target module: `{mi}` (current valid line coverage: {cov_pct:.1f}%).\n"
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
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mi, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=True,
            )
            save_full(accepted_snippets)
            if len(covered_so_far) > prev_n:
                batch_gained = True
            if ok:
                break
            if att == 0:
                exp_msgs.append({"role": "assistant", "content": reply})
                if fc.get("rejected_runtime_d"):
                    exp_msgs.append({"role": "user", "content": f"Exceeded per-snippet wall-time budget (wall={res.wall_time_sec:.1f}s). Keep inputs compact and fast, then output ONLY ```python ... ```."})
                elif res.verdict == "VALID_PASS":
                    exp_msgs.append({"role": "user", "content": "Passed but covered 0 NEW lines. Adjust inputs to hit the uncovered branches."})
                else:
                    exp_msgs.append({"role": "user", "content": f"Failed ({res.verdict}):\n{res.error_excerpt}\nFix and output ONLY ```python ... ```."})
        if not batch_gained:
            for t in batch:
                skipped_lines.update(t["missing"])

    base_code = _strict_merge(accepted_snippets, target_file, target_py)
    gen_wall = round(time.perf_counter() - t0, 2)
    meta = {
        "api_calls": llm.calls_used,
        "max_calls": base_budget,
        "input_tokens": llm.prompt_tokens,
        "output_tokens": llm.completion_tokens,
        "total_tokens": llm.prompt_tokens + llm.completion_tokens,
        "base_tokens": llm.prompt_tokens + llm.completion_tokens,
        "p3_tokens": 0,
        "llm_error_count": getattr(llm, "error_count", 0),
        "gen_wall_sec": gen_wall,
        "base_wall_sec": gen_wall,
        "p3_wall_sec": 0.0,
        "diag_probe_wall_sec": 0.0,
        "returned_models": sorted(llm.returned_models),
    }
    state = {
        "module_import": mi,
        "base_code": base_code,
        "base_test_names": sorted(_extract_test_names(base_code)),
        "accepted_snippets": accepted_snippets,
        "covered_lines": sorted(covered_so_far),
        "fp_cache": fp_cache,
        "exc_cache": exc_cache,
        "base_meta": meta,
    }
    return base_code, meta, state


def _grade_checkpoint(root, entry, arm, mod, mutants, base_names=None):
    mi = mod["module_import"]
    code = entry["codes"][arm]
    record_path = store.path_for(root, arm, mi, ".json")
    pending = store.path_for(root, arm, mi, ".pending.json")
    suite_path = store.path_for(root, arm, mi, ".py")
    if not suite_path.exists():
        store.atomic_text(suite_path, code)
    suite_hash = sha256_str(code)
    store.require(store.file_hash(suite_path) == suite_hash, f"{arm}/{mi}: saved suite checksum mismatch")
    if record_path.exists():
        try:
            rec = store.read_json(record_path)
            store.validate_record(rec, entry, arm, mod, mutants, CONFIRMED_TRANSFORMS)
            pending.unlink(missing_ok=True)
            return rec
        except (ValueError, KeyError, TypeError):
            record_path.unlink()
    try:
        grade = grade_test_suite(code, mod, [MutantSpec(**item) for item in mutants])
        no_baseline = (grade["sandbox"]["verdict"] != "VALID_PASS"
                       and grade["testcase_stats"]["passed"] == 0
                       and grade["passing_only_sandbox"]["verdict"] == "EMPTY_OUTPUT")
        if code.strip() and not no_baseline:
            for attempt in range(2):
                eq = evaluate_equiv_fp(code, mi, Path(mod["target_python"]), override_file=mod["module_path"])
                if (eq.get("error") == "no_valid_baseline" and eq.get("stage") == "baseline"
                        and grade["testcase_stats"]["passed"] == 0 and grade["sandbox"]["verdict"] != "VALID_PASS"):
                    no_baseline = True
                    break
                try:
                    store.validate_eq(eq, code, CONFIRMED_TRANSFORMS)
                    break
                except store.InvalidCache:
                    if attempt:
                        raise
        if not code.strip() or no_baseline:
            eq = {"incomplete": False, "status": "not_applicable",
                  "reason": "no_valid_baseline" if code.strip() else "empty_test_code", "total_triggered_checks": 0,
                  "total_false_positives": 0, "overall_equiv_fp_pct": None, "per_transform": {},
                  "uncertain_contract_audit": {"triggered_tests": 0, "false_positive_tests": 0}}
        rec = store.make_record(entry, arm, mod, grade, eq)
        if base_names is not None:
            rec["p3_equiv_fp"] = _compute_p3_equiv_fp(eq, base_names)
        if pending.exists():
            prior = store.read_json(pending)
            if prior.get("generation_sha256") == entry["sha256"]:
                rec["prior_grading_errors"] = prior.get("errors", [prior["error"]])
        rec["suite_sha256"] = suite_hash
        rec["record_sha256"] = store.digest(rec)
        store.validate_record(rec, entry, arm, mod, mutants, CONFIRMED_TRANSFORMS)
        store.atomic_json(record_path, rec)
        pending.unlink(missing_ok=True)
        return rec
    except Exception as exc:
        # IncompleteGrade carries unresolved mutant IDs and all attempted outcomes.
        error = str(exc) if isinstance(exc, (IncompleteGrade, store.InvalidCache)) else type(exc).__name__
        errors = []
        if pending.exists():
            prior = store.read_json(pending)
            if prior.get("generation_sha256") == entry["sha256"]:
                errors = prior.get("errors", [prior["error"]])
        store.atomic_json(pending, {"errors": [*errors, error], "method": arm, "module_import": mi, "status": "incomplete",
                                    "generation_sha256": entry["sha256"], "error": error})
        raise


def _job_freeze(runs_dir, mod, mutants, model, base_budget, p3_budget=None, agent_timeout=None, base_url=""):
    freeze = store.read_json(runs_dir / store.FREEZE)
    metadata = {k: v for k, v in freeze.items() if k not in ("freeze_id", "created_at")}
    mi = mod["module_import"]
    store.require(store.digest(metadata) == freeze.get("freeze_id") and freeze["model"] == model
                  and freeze["base_budget_calls"] == base_budget
                  and (p3_budget is None or p3_budget == freeze["p3_budget_calls"])
                  and (agent_timeout is None or agent_timeout == freeze["agent_timeout"])
                  and (not base_url or sha256_str(base_url) == freeze["endpoint_sha256"])
                  and freeze["module_inputs"].get(mi) == store.digest([mod, [asdict(m) for m in mutants]])
                  and sha256_file(Path(mod["module_path"])) == freeze["files"]["target/" + mi],
                  f"{mi}: worker inputs differ from run freeze")
    return freeze["freeze_id"]


def _existing_generation(root, method, mi, freeze_id, base_id=None):
    path = store.path_for(root, method, mi, ".generated.json")
    if path.exists():
        return store.load_checkpoint(root, method, mi, freeze_id, base_id)
    for arm in store.arms(method):
        for suffix in (".json", ".py", ".state.json", ".pending.json"):
            store.require(not store.path_for(root, arm, mi, suffix).exists(),
                          f"{arm}/{mi}: orphan or legacy artifact; use a new directory or --force")
    return None


def _invalidate(root, method, mi, *, regrade=False):
    for arm in store.arms(method):
        suffixes = [".json"]
        if not regrade:
            suffixes.extend([".py", ".state.json", ".pending.json", ".generation_error.json"])
        for suffix in suffixes:
            store.path_for(root, arm, mi, suffix).unlink(missing_ok=True)
    if not regrade:
        store.path_for(root, method, mi, ".generated.json").unlink(missing_ok=True)


def ensure_shared_base(mod_info, frozen_mutants, runs_dir, base_url, api_key, model,
                       base_budget=8, force=False, *, regrade_only=False, generation_only=False):
    mi = mod_info["module_import"]
    with _lock_for_module(mi):
        freeze_id = _job_freeze(runs_dir, mod_info, frozen_mutants, model, base_budget, base_url=base_url)
        if force:
            _invalidate(runs_dir, "BASE", mi)
        entry = _existing_generation(runs_dir, "BASE", mi, freeze_id)
        if entry is None:
            store.require(not regrade_only, f"BASE/{mi}: missing generation for regrade")
            with budget_job(mod_info, "BASE") as guard:
                code, meta, state = _generate_base(mod_info, base_url, api_key, model, base_budget)
                if guard:
                    meta["budget_audit"] = guard.audit(meta["total_tokens"])
            meta["token_usage_complete"] = _known_token_usage(meta, {})
            save_full(code=code)
            state["base_meta"] = meta
            if _generation_outage(code, meta, {}):
                raise RuntimeError(f"BASE/{mi}: generation infrastructure failure")
            entry = store.checkpoint(runs_dir, "BASE", mi, {"BASE": code}, meta, freeze_id, state=state)
        if generation_only:
            from exp2_grading import measure_generation_coverage
            coverage = measure_generation_coverage(entry["codes"]["BASE"], mod_info)
            return None, {**entry["base_state"],
                          "base_cov_pct": coverage["valid_line_coverage_pct"],
                          "generation_sha256": entry["sha256"]}
        rec = _grade_checkpoint(runs_dir, entry, "BASE", mod_info, [asdict(m) for m in frozen_mutants])
        state = {**entry["base_state"], "base_cov_pct": rec["sandbox"]["valid_line_coverage_pct"],
                 "generation_sha256": entry["sha256"]}
        state_path = store.path_for(runs_dir, "BASE", mi, ".state.json")
        if not state_path.exists() or state_path.read_bytes() != (json.dumps(state, indent=2, ensure_ascii=False) + "\n").encode():
            store.atomic_json(state_path, state)
        return rec, state


# ---------------------------------------------------------------------------
# Phase-3 Ladder Runners:
#   BASE_Extra4 / G2_clean_fresh / FixedContract_EqGate / QuProbe_v41_raw /
#   QuProbe_v5_no_eqgate / QuProbe_v5
# ---------------------------------------------------------------------------

def run_p3_base_extra4(
    mod_info: dict[str, Any],
    base_state: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    p3_budget: int = 4,
) -> tuple[str, dict[str, Any]]:
    """Equal-budget control: continues from BASE with the EXACT SAME `p3_budget=4` plain prompts
    (NO SHARED_QUANTUM_TOOLBOX, NO runtime diagnostics, NO Stage 3b gate). Isolates "+4 extra calls"
    from quantum templates (`G2_clean_fresh`) and diagnostics (`QuProbe`).
    """
    mi = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)

    accepted_snippets = list(base_state["accepted_snippets"])
    covered_so_far = set(base_state["covered_lines"])
    fp_cache = json.loads(json.dumps(base_state["fp_cache"]))
    exc_cache = json.loads(json.dumps(base_state["exc_cache"]))
    base_cov_pct = float(base_state.get("base_cov_pct", 0.0))

    working_preamble = ""
    if accepted_snippets:
        imp_only = extract_clean_imports_only(accepted_snippets[0], max_chars=900)
        if imp_only.strip():
            working_preamble = f"Verified working imports from base suite:\n```python\n{imp_only}\n```\n\n"

    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=p3_budget, temperature=0.0, seed=42)
    t0 = time.perf_counter()
    fp_agg = {"cand_passed_fns": 0, "cand_failed_fns": 0, "cand_total_fns": 0, "accepted_fns": 0, "rejected_runtime_d": 0}
    round_logs: list[dict[str, Any]] = []
    prompts_archive: list[dict[str, Any]] = []

    def _run_round(tag: str, prompt_body: str, max_att: int = 2) -> None:
        if llm.remaining() <= 0:
            return
        msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": prompt_body}]
        for att in range(max_att):
            if llm.remaining() <= 0:
                break
            reply = llm.chat(msgs)
            code = extract_python_code(reply)
            prompts_archive.append({"tag": tag, "attempt": att + 1, "prompt_chars": len(msgs[-1]["content"]), "reply_chars": len(reply)})
            if not code:
                break
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mi, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
            )
            for k in fp_agg:
                fp_agg[k] += fc[k]
            round_logs.append({"tag": tag, "attempt": att + 1, "verdict": res.verdict, "wall_sec": res.wall_time_sec, **fc})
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
                            f"The passing tests were saved. Repair ONLY the failing test(s) below for `{mi}`:\n"
                            f"{alg_ctx}\nErrors:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                else:
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": f"Failed ({res.verdict}, wall={res.wall_time_sec:.1f}s):\n{res.error_excerpt}\nFix and return ONLY ```python ... ```."})

    for r_idx in (1, 2):
        if llm.remaining() <= 0:
            break
        alg_ctx = format_algebraic_context(fp_cache, exc_cache)
        focus = (
            "Round 1/2 Focus (Plain Additional Test Hardening — Core Values & Edge Cases):\n"
            "- Write 6–9 concise, fast (`< 5s` total) standalone pytest functions (`def test_bext_r1_*`) "
            "strengthening value assertions and testing uncovered corner inputs across the module's public functions."
            if r_idx == 1 else
            "Round 2/2 Focus (Plain Additional Test Hardening — Boundaries & Exceptions):\n"
            "- Write 6–9 concise, fast (`< 5s` total) standalone pytest functions (`def test_bext_r2_*`) "
            "testing boundary values, alternative keyword arguments, cross-consistency, and documented exceptions."
        )
        p_body = (
            f"Module `{mi}` currently achieves {base_cov_pct:.1f}% valid line coverage (Additional Test Hardening Round {r_idx}/2).\n"
            f"{working_preamble}{alg_ctx}\n\n{focus}\n{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        _run_round(f"BASE_EXTRA4_R{r_idx}", p_body, max_att=2)

    final_code = _strict_merge(accepted_snippets, target_file, target_py)
    p3_wall = round(time.perf_counter() - t0, 2)
    bm = base_state.get("base_meta") or {}
    p3_in, p3_out = llm.prompt_tokens, llm.completion_tokens
    cand_tot = fp_agg["cand_total_fns"]
    meta = {
        "api_calls": int(bm.get("api_calls", 0)) + llm.calls_used,
        "p3_calls_used": llm.calls_used,
        "p3_max_calls": p3_budget,
        "input_tokens": int(bm.get("input_tokens", 0)) + p3_in,
        "output_tokens": int(bm.get("output_tokens", 0)) + p3_out,
        "total_tokens": int(bm.get("total_tokens", 0)) + p3_in + p3_out,
        "base_tokens": int(bm.get("total_tokens", 0)),
        "p3_tokens": p3_in + p3_out,
        "llm_error_count": int(bm.get("llm_error_count", 0)) + getattr(llm, "error_count", 0),
        "gen_wall_sec": round(float(bm.get("gen_wall_sec", 0.0)) + p3_wall, 2),
        "base_wall_sec": float(bm.get("gen_wall_sec", 0.0)),
        "p3_wall_sec": p3_wall,
        "diag_probe_wall_sec": 0.0,
        "returned_models": sorted(set(bm.get("returned_models") or []) | llm.returned_models),
        "candidate_fn_stats": {
            **fp_agg,
            "candidate_fp_rate_pct": round(100.0 * fp_agg["cand_failed_fns"] / cand_tot, 2) if cand_tot > 0 else 0.0,
        },
        "diag_logs": [],
        "round_logs": round_logs,
        "prompts_archive": prompts_archive,
    }
    return final_code, meta


def run_p3_fixed_contract_eqgate(
    mod_info: dict[str, Any],
    base_state: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    p3_budget: int = 4,
) -> tuple[str, dict[str, Any]]:
    """Crucial Stage 3a scientific control (`FixedContract_EqGate`):
    EXACT SAME `BASE`, `p3_budget=4`, `SHARED_QUANTUM_TOOLBOX`, `EQUIVALENCE_SAFE_ASSERTION_RULES`,
    and Stage 3b Execution-Side Equivalence Gate (`filter_equiv_stable_tests`) as `QuProbe_v5`,
    WITHOUT Stage 1/2/3a runtime diagnostics or greedy observable selection!
    Directly tests whether adaptive runtime diagnosis + observable selection outperforms static
    fixed-contract assertions (projector / subspace projector / Choi / overlap) + execution gate.
    """
    mi = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)

    accepted_snippets = list(base_state["accepted_snippets"])
    covered_so_far = set(base_state["covered_lines"])
    fp_cache = json.loads(json.dumps(base_state["fp_cache"]))
    exc_cache = json.loads(json.dumps(base_state["exc_cache"]))
    base_cov_pct = float(base_state.get("base_cov_pct", 0.0))

    working_preamble = ""
    if accepted_snippets:
        imp_only = extract_clean_imports_only(accepted_snippets[0], max_chars=900)
        if imp_only.strip():
            working_preamble = f"Verified working imports from base suite:\n```python\n{imp_only}\n```\n\n"

    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=p3_budget, temperature=0.0, seed=42)
    t0 = time.perf_counter()
    diag_wall_sec = 0.0
    fp_agg = {"cand_passed_fns": 0, "cand_failed_fns": 0, "cand_total_fns": 0, "accepted_fns": 0, "rejected_runtime_d": 0}
    round_logs: list[dict[str, Any]] = []
    prompts_archive: list[dict[str, Any]] = []

    def _measure_actual_lines() -> int:
        mcode = _strict_merge(accepted_snippets, target_file, target_py)
        if not mcode:
            return 0
        return len(run_test_in_sandbox(mcode, target_file, target_py, rerun_count=1, timeout_sec=90).executed_lines)

    def _run_round(tag: str, prompt_body: str, max_att: int = 2) -> None:
        nonlocal diag_wall_sec
        if llm.remaining() <= 0:
            return
        msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": prompt_body}]
        pre_reject_actual_lines: int | None = None
        for att in range(max_att):
            if llm.remaining() <= 0:
                break
            prev_n_snips = len(accepted_snippets)
            reply = llm.chat(msgs)
            code = extract_python_code(reply)
            prompts_archive.append({"tag": tag, "attempt": att + 1, "prompt_chars": len(msgs[-1]["content"]), "reply_chars": len(reply)})
            if not code:
                break
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mi, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
            )
            for k in fp_agg:
                fp_agg[k] += fc[k]

            equiv_rejected: list[dict[str, str]] = []
            gate_meta: dict[str, Any] = {"status": "NOT_RUN", "triggered_count": 0}
            just_accepted_snip = accepted_snippets[-1] if len(accepted_snippets) > prev_n_snips else ""
            if just_accepted_snip:
                t_eqg = time.perf_counter()
                kept_snip, equiv_rejected, gate_meta = filter_equiv_stable_tests(
                    just_accepted_snip, mi, target_py, return_status=True
                )
                diag_wall_sec += time.perf_counter() - t_eqg
                if equiv_rejected:
                    # Measure ACTUAL executed lines BEFORE popping rejected tests (non-monotonic ground truth!)
                    pre_reject_actual_lines = _measure_actual_lines()
                    if kept_snip.strip():
                        accepted_snippets[-1] = kept_snip
                    else:
                        accepted_snippets.pop()
                    ok = False
                    for rj in equiv_rejected:
                        failed_info.append({
                            "name": rj["name"],
                            "excerpt": (
                                f"EQUIVALENCE_FRAGILE ({rj['transform']}): failed under documented contract equivalence! "
                                f"Keep all inputs & branches intact — replace raw vector/matrix equality with projector "
                                f"`np.outer(v, np.conj(v))` (or subspace projector `V @ V.conj().T`, circuit overlap "
                                f"`abs(np.trace(U_ref.conj().T @ U))/d`, or `Choi(res).data`)."
                            ),
                        })
                        failed_blks.append((rj["name"], rj["source"]))

            post_repair_actual_lines: int | None = None
            repair_cov_preserved: bool | None = None
            if att > 0 and pre_reject_actual_lines is not None:
                post_repair_actual_lines = _measure_actual_lines()
                repair_cov_preserved = post_repair_actual_lines >= pre_reject_actual_lines

            round_logs.append({
                "tag": tag, "attempt": att + 1, "verdict": res.verdict, "wall_sec": res.wall_time_sec,
                "equiv_gate_status": gate_meta.get("status"),
                "equiv_gate_error": gate_meta.get("error", ""),
                "equiv_gate_rejected": [r["name"] for r in equiv_rejected],
                "pre_reject_actual_lines": pre_reject_actual_lines,
                "post_repair_actual_lines": post_repair_actual_lines,
                "repair_cov_preserved": repair_cov_preserved,
                **fc,
            })
            if ok:
                break
            if att + 1 < max_att and llm.remaining() > 0:
                alg_ctx = format_algebraic_context(fp_cache, exc_cache)
                if failed_blks:
                    err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:6])
                    fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(b for _, b in failed_blks[:6])
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"The passing tests were saved. Repair ONLY the failing/rejected test(s) below for `{mi}` "
                            f"(preserve inputs & branch coverage; use fixed contract-stable assertions below):\n\n"
                            f"{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
                            f"{working_preamble}{alg_ctx}\nErrors / Gate Rejections:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                else:
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": f"Failed ({res.verdict}, wall={res.wall_time_sec:.1f}s):\n{res.error_excerpt}\nFix and return ONLY ```python ... ```."})

    for r_idx in (1, 2):
        if llm.remaining() <= 0:
            break
        alg_ctx = format_algebraic_context(fp_cache, exc_cache)
        focus = (
            "Round 1/2 Focus (Fixed Contract Assertions + Quantum Template — Complex/Non-Hermitian De-Degeneration):\n"
            "- Write 6–9 concise, fast (`< 5s` total) standalone pytest functions (`def test_fceg_r1_*`) applying "
            "[I1]–[I6] paired with [O1]–[O3], ALWAYS using fixed contract-stable assertions below (projector for eigenvectors, "
            "subspace projector for degenerate eigenspaces, Choi for Kraus, normalized overlap for standalone circuits)."
            if r_idx == 1 else
            "Round 2/2 Focus (Fixed Contract Assertions + Differential & Boundary Hardening):\n"
            "- Write 6–9 concise, fast (`< 5s` total) standalone pytest functions (`def test_fceg_r2_*`) applying "
            "[O4] differential cross-checks, sign/threshold boundaries, qubit-asymmetric inputs [I5], and documented exceptions, "
            "strictly following the fixed contract-stable assertion rules below."
        )
        p_body = (
            f"Module `{mi}` currently achieves {base_cov_pct:.1f}% valid line coverage (Fixed-Contract + EqGate Round {r_idx}/2).\n"
            f"{SHARED_QUANTUM_TOOLBOX}\n{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
            f"{working_preamble}{alg_ctx}\n\n{focus}\n{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        _run_round(f"FIXED_CONTRACT_EQGATE_R{r_idx}", p_body, max_att=2)

    final_code = _strict_merge(accepted_snippets, target_file, target_py)
    p3_wall = round(time.perf_counter() - t0, 2)
    bm = base_state.get("base_meta") or {}
    p3_in, p3_out = llm.prompt_tokens, llm.completion_tokens
    cand_tot = fp_agg["cand_total_fns"]
    meta = {
        "api_calls": int(bm.get("api_calls", 0)) + llm.calls_used,
        "p3_calls_used": llm.calls_used,
        "p3_max_calls": p3_budget,
        "input_tokens": int(bm.get("input_tokens", 0)) + p3_in,
        "output_tokens": int(bm.get("output_tokens", 0)) + p3_out,
        "total_tokens": int(bm.get("total_tokens", 0)) + p3_in + p3_out,
        "base_tokens": int(bm.get("total_tokens", 0)),
        "p3_tokens": p3_in + p3_out,
        "llm_error_count": int(bm.get("llm_error_count", 0)) + getattr(llm, "error_count", 0),
        "gen_wall_sec": round(float(bm.get("gen_wall_sec", 0.0)) + p3_wall, 2),
        "base_wall_sec": float(bm.get("gen_wall_sec", 0.0)),
        "p3_wall_sec": p3_wall,
        "diag_probe_wall_sec": round(diag_wall_sec, 2),
        "returned_models": sorted(set(bm.get("returned_models") or []) | llm.returned_models),
        "toolbox_sha256": sha256_str(SHARED_QUANTUM_TOOLBOX),
        "candidate_fn_stats": {
            **fp_agg,
            "candidate_fp_rate_pct": round(100.0 * fp_agg["cand_failed_fns"] / cand_tot, 2) if cand_tot > 0 else 0.0,
        },
        "diag_logs": [],
        "round_logs": round_logs,
        "prompts_archive": prompts_archive,
    }
    return final_code, meta


def run_p3_g2_clean_fresh(
    mod_info: dict[str, Any],
    base_state: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    p3_budget: int = 4,
) -> tuple[str, dict[str, Any]]:
    mi = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)

    accepted_snippets = list(base_state["accepted_snippets"])
    covered_so_far = set(base_state["covered_lines"])
    fp_cache = json.loads(json.dumps(base_state["fp_cache"]))
    exc_cache = json.loads(json.dumps(base_state["exc_cache"]))
    base_cov_pct = float(base_state.get("base_cov_pct", 0.0))

    working_preamble = ""
    if accepted_snippets:
        imp_only = extract_clean_imports_only(accepted_snippets[0], max_chars=900)
        if imp_only.strip():
            working_preamble = f"Verified working imports from base suite:\n```python\n{imp_only}\n```\n\n"

    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=p3_budget, temperature=0.0, seed=42)
    t0 = time.perf_counter()
    fp_agg = {"cand_passed_fns": 0, "cand_failed_fns": 0, "cand_total_fns": 0, "accepted_fns": 0, "rejected_runtime_d": 0}
    round_logs: list[dict[str, Any]] = []
    prompts_archive: list[dict[str, Any]] = []

    def _run_round(tag: str, prompt_body: str, max_att: int = 2) -> None:
        if llm.remaining() <= 0:
            return
        msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": prompt_body}]
        for att in range(max_att):
            if llm.remaining() <= 0:
                break
            reply = llm.chat(msgs)
            code = extract_python_code(reply)
            prompts_archive.append({"tag": tag, "attempt": att + 1, "prompt_chars": len(msgs[-1]["content"]), "reply_chars": len(reply)})
            if not code:
                break
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mi, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
            )
            for k in fp_agg:
                fp_agg[k] += fc[k]
            round_logs.append({"tag": tag, "attempt": att + 1, "verdict": res.verdict, "wall_sec": res.wall_time_sec, **fc})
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
                            f"The passing tests were saved. Repair ONLY the failing test(s) below for `{mi}` "
                            f"(keep fast `< 6s` total; strictly follow observed API types):\n"
                            f"{alg_ctx}\nErrors:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                else:
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": f"Failed ({res.verdict}, wall={res.wall_time_sec:.1f}s):\n{res.error_excerpt}\nFix and return ONLY ```python ... ```."})

    for r_idx in (1, 2):
        if llm.remaining() <= 0:
            break
        alg_ctx = format_algebraic_context(fp_cache, exc_cache)
        focus = (
            "Round 1/2 Focus (Fixed Quantum Template — Complex/Non-Hermitian De-Degeneration):\n"
            "- Write 6–9 concise, fast (`< 5s` total) standalone pytest functions (`def test_g2_r1_*`) applying "
            "[I1], [I2], [I3], [I4], [I5], [I6] paired with [O1], [O2], [O3] across the module's public functions.\n"
            "- Ensure complex off-diagonal entries, nontrivial relative phases, non-Hermitian / non-symmetric operators, and strong quantitative assertions."
            if r_idx == 1 else
            "Round 2/2 Focus (Fixed Quantum Template — Differential & Boundary Hardening):\n"
            "- Write 6–9 concise, fast (`< 5s` total) standalone pytest functions (`def test_g2_r2_*`) applying "
            "[O4] differential cross-checks, sign/threshold boundary cases, non-commuting / qubit-swap asymmetric inputs [I5], and documented exceptions."
        )
        p_body = (
            f"Module `{mi}` currently achieves {base_cov_pct:.1f}% valid line coverage (Fixed Quantum Template Round {r_idx}/2).\n"
            f"Systematically harden the test suite using the fixed quantum testing checklist below:\n\n"
            f"{SHARED_QUANTUM_TOOLBOX}\n"
            f"{working_preamble}{alg_ctx}\n\n"
            f"{focus}\n"
            f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        _run_round(f"G2_FRESH_R{r_idx}", p_body, max_att=2)

    final_code = _strict_merge(accepted_snippets, target_file, target_py)
    p3_wall = round(time.perf_counter() - t0, 2)
    bm = base_state.get("base_meta") or {}
    p3_in, p3_out = llm.prompt_tokens, llm.completion_tokens
    cand_tot = fp_agg["cand_total_fns"]
    meta = {
        "api_calls": int(bm.get("api_calls", 0)) + llm.calls_used,
        "p3_calls_used": llm.calls_used,
        "p3_max_calls": p3_budget,
        "input_tokens": int(bm.get("input_tokens", 0)) + p3_in,
        "output_tokens": int(bm.get("output_tokens", 0)) + p3_out,
        "total_tokens": int(bm.get("total_tokens", 0)) + p3_in + p3_out,
        "base_tokens": int(bm.get("total_tokens", 0)),
        "p3_tokens": p3_in + p3_out,
        "llm_error_count": int(bm.get("llm_error_count", 0)) + getattr(llm, "error_count", 0),
        "gen_wall_sec": round(float(bm.get("gen_wall_sec", 0.0)) + p3_wall, 2),
        "base_wall_sec": float(bm.get("gen_wall_sec", 0.0)),
        "p3_wall_sec": p3_wall,
        "diag_probe_wall_sec": 0.0,
        "returned_models": sorted(set(bm.get("returned_models") or []) | llm.returned_models),
        "toolbox_sha256": sha256_str(SHARED_QUANTUM_TOOLBOX),
        "candidate_fn_stats": {
            **fp_agg,
            "candidate_fp_rate_pct": round(100.0 * fp_agg["cand_failed_fns"] / cand_tot, 2) if cand_tot > 0 else 0.0,
        },
        "diag_logs": [],
        "round_logs": round_logs,
        "prompts_archive": prompts_archive,
    }
    return final_code, meta


def run_p3_quprobe_v41_raw(
    mod_info: dict[str, Any],
    base_state: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    p3_budget: int = 4,
) -> tuple[str, dict[str, Any]]:
    """Run frozen QuProbe v4.1 (`quprobe_final.py`, raw top-3 coordinate witnesses, NO Stage 3b gate)."""
    mi = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)
    mod_struct = get_target_module_structure(target_file)
    all_branch_lines = set(mod_struct.get("branch_header_lines", []))

    accepted_snippets = list(base_state["accepted_snippets"])
    covered_so_far = set(base_state["covered_lines"])
    fp_cache = json.loads(json.dumps(base_state["fp_cache"]))
    exc_cache = json.loads(json.dumps(base_state["exc_cache"]))
    base_cov_pct = float(base_state.get("base_cov_pct", 0.0))

    working_preamble = ""
    if accepted_snippets:
        imp_only = extract_clean_imports_only(accepted_snippets[0], max_chars=900)
        if imp_only.strip():
            working_preamble = f"Verified working imports from base suite:\n```python\n{imp_only}\n```\n\n"

    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=p3_budget, temperature=0.0, seed=42)
    t0 = time.perf_counter()
    diag_wall_sec = 0.0
    diag_logs: list[dict[str, Any]] = []
    fp_agg = {"cand_passed_fns": 0, "cand_failed_fns": 0, "cand_total_fns": 0, "accepted_fns": 0, "rejected_runtime_d": 0}
    round_logs: list[dict[str, Any]] = []
    prompts_archive: list[dict[str, Any]] = []
    tabu_keys: set[tuple[str, str, str]] = set()

    def _run_round(tag: str, r_idx: int, prompt_body: str, verify_fns: list[str], max_att: int = 2) -> None:
        nonlocal diag_wall_sec
        if llm.remaining() <= 0:
            return
        msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": prompt_body}]
        for att in range(max_att):
            if llm.remaining() <= 0:
                break
            prev_n_snips = len(accepted_snippets)
            reply = llm.chat(msgs)
            code = extract_python_code(reply)
            prompts_archive.append({"tag": tag, "attempt": att + 1, "prompt_chars": len(msgs[-1]["content"]), "reply_chars": len(reply)})
            if not code:
                break
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mi, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
            )
            for k in fp_agg:
                fp_agg[k] += fc[k]

            survived_after_att: list[dict[str, Any]] = []
            just_accepted_snip = accepted_snippets[-1] if len(accepted_snippets) > prev_n_snips else ""
            if att + 1 < max_att and llm.remaining() > 0 and verify_fns and just_accepted_snip:
                t_pv = time.perf_counter()
                pv = run_diag_final_probe(
                    just_accepted_snip, mi, target_py,
                    run_return_probes=True, max_probe_fns=len(verify_fns),
                    max_probe_total_sec=15.0, timeout_sec=120, target_fns=verify_fns,
                )
                diag_wall_sec += time.perf_counter() - t_pv
                survived_after_att = pv.get("return_probe_findings") or []

            round_logs.append({
                "tag": tag, "attempt": att + 1, "verdict": res.verdict, "wall_sec": res.wall_time_sec,
                "witness_survived_after": [(x["fn"], x["probe"], (x.get("witness") or {}).get("max_imag")) for x in survived_after_att],
                **fc,
            })
            if ok and not survived_after_att:
                break
            if att + 1 < max_att and llm.remaining() > 0:
                alg_ctx = format_algebraic_context(fp_cache, exc_cache)
                if survived_after_att:
                    wit_fb = _format_inloop_witness_feedback_v41(survived_after_att, just_accepted_snip)
                    repair_note = ""
                    if failed_blks:
                        err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:3])
                        repair_note = f"\n(Secondary note — earlier failing candidates:)\n{err_txt}\n"
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"STAGE 3 RUNTIME WITNESS UNMASKING for `{mi}` (Round {r_idx}/2, Attempt 2):\n"
                            f"Your non-degenerate passing test(s) from Attempt 1 were saved, HOWEVER our runtime output-perturbation "
                            f"verifier confirmed that nontrivial output corruptions STILL PASSED your new tests!\n"
                            f"Below are the **exact unmasked runtime witness coordinates** extracted directly from executing "
                            f"your new passing test(s):\n\n{wit_fb}\n\n"
                            f"Task: Write **4–6 concise, fast (`< 5s` total)** NEW standalone pytest functions "
                            f"(`def test_qp_r{r_idx}_wit_*`) that clone the passing test(s) above (keeping exact non-degenerate inputs "
                            f"and fixed seeds!) and assert the **exact unmasked complex/quantitative witness coordinates** "
                            f"using `np.testing.assert_allclose(..., rtol=1e-6, atol=1e-7)` PLUS independent invariants [O2]/[O3]. "
                            f"NEVER write self-cancelling checks (`y != y.conj()`, `fn(x, m1) == fn(x, m2)`).{repair_note}\n"
                            f"{working_preamble}{alg_ctx}\n{BUDGET_NOTE}"
                        )},
                    ]
                elif failed_blks:
                    err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:5])
                    fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(b for _, b in failed_blks[:5])
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"The passing tests were saved. Repair ONLY the failing test(s) below for `{mi}` "
                            f"(keep concise and fast `< 6s` total; strictly match observed API input types/contracts):\n"
                            f"{alg_ctx}\nErrors:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                else:
                    wall_hint = " (IMPORTANT: keep to 5–7 short, fast tests with d<=3 so total wall time is < 5s!)" if res.wall_time_sec > 35.0 else ""
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": f"Failed ({res.verdict}, wall={res.wall_time_sec:.1f}s):{wall_hint}\n{res.error_excerpt}\nFix and return ONLY ```python ... ```."})

    for r_idx in (1, 2):
        if llm.remaining() <= 0:
            break
        cur_merged = _strict_merge(accepted_snippets, target_file, target_py)
        t_d = time.perf_counter()
        diag = run_diag_final_probe(
            cur_merged, mi, target_py,
            run_return_probes=True, max_probe_fns=16, max_probe_total_sec=20.0, timeout_sec=150,
        )
        uncov_targets = extract_uncovered_branch_targets(target_file, src, covered_so_far, max_targets=3)
        sel = select_targeted_blindspots_final(
            diag, max_items=6, tabu_keys=tabu_keys,
            uncovered_targets=uncov_targets, all_branch_lines=all_branch_lines,
        )
        anchor_block = extract_caller_anchor_snippets(
            cur_merged, sel.get("selected") or [], diag.get("fn_callers") or {}, max_anchors=2, max_chars=1400,
        )
        diag_wall_sec += time.perf_counter() - t_d
        sel_keys = [(it["code"], it["fn"], it["slot"]) for it in sel.get("selected", [])]
        verify_fns = sel.get("target_fns_for_verify") or []
        diag_logs.append({
            "round": r_idx, "probe_wall_sec": diag.get("wall_sec", 0.0),
            "total_findings": sel.get("total_findings", 0), "counts": sel.get("counts", {}),
            "selected_codes": sel_keys, "verify_fns": verify_fns, "anchor_chars": len(anchor_block),
        })
        alg_ctx = format_algebraic_context(fp_cache, exc_cache)
        anchor_section = (anchor_block + "\n\n") if anchor_block else ""
        round_focus = (
            "Round 1/2 Focus (De-Degenerate Inputs First + Unmask Complex Output Oracles):\n"
            "- Write **6–9 concise, fast (`< 5s` total, small d=2..3)** standalone pytest functions (`def test_qp_r1_*`).\n"
            "- For `[P1+P2 DE-DEGENERATE FIRST]`: upgrade real-only parameters to complex non-degenerate inputs first!\n"
            "- For `[P1 OUTPUT-ORACLE GAP + EXACT WITNESS]`: clone the passing witness caller and assert exact unmasked witness coordinates.\n"
            "- For `[P2]`/`[P3]`/`[P7]` targets: match observed runtime types and apply `[I1]`/`[I2]`/`[I3]` + `[O1]`/`[O2]`/`[O3]`."
            if r_idx == 1 else
            "Round 2/2 Focus (Residual Quantum Blind Spots + Differential & Boundary Coverage):\n"
            "- Write **6–9 concise, fast (`< 5s` total, small d=2..3)** standalone pytest functions (`def test_qp_r2_*`) "
            "closing remaining blind spots AND dedicating 3–5 tests to `[O4]` differential checks and threshold boundaries."
        )
        p_body = (
            f"Module `{mi}` currently achieves {base_cov_pct:.1f}% valid line coverage (QuProbe v4.1 Round {r_idx}/2).\n"
            f"Live 3-stage runtime diagnostics measured on the current passing suite:\n\n"
            f"{sel['prompt_block']}\n\n{anchor_section}{SHARED_QUANTUM_TOOLBOX}\n"
            f"{working_preamble}{alg_ctx}\n\n{round_focus}\n"
            f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        _run_round(f"QPV41_R{r_idx}", r_idx, p_body, verify_fns=verify_fns, max_att=2)
        for k_tup in sel_keys:
            tabu_keys.add(k_tup)

    final_code = _strict_merge(accepted_snippets, target_file, target_py)
    p3_wall = round(time.perf_counter() - t0, 2)
    bm = base_state.get("base_meta") or {}
    p3_in, p3_out = llm.prompt_tokens, llm.completion_tokens
    cand_tot = fp_agg["cand_total_fns"]
    meta = {
        "api_calls": int(bm.get("api_calls", 0)) + llm.calls_used,
        "p3_calls_used": llm.calls_used,
        "p3_max_calls": p3_budget,
        "input_tokens": int(bm.get("input_tokens", 0)) + p3_in,
        "output_tokens": int(bm.get("output_tokens", 0)) + p3_out,
        "total_tokens": int(bm.get("total_tokens", 0)) + p3_in + p3_out,
        "base_tokens": int(bm.get("total_tokens", 0)),
        "p3_tokens": p3_in + p3_out,
        "llm_error_count": int(bm.get("llm_error_count", 0)) + getattr(llm, "error_count", 0),
        "gen_wall_sec": round(float(bm.get("gen_wall_sec", 0.0)) + p3_wall, 2),
        "base_wall_sec": float(bm.get("gen_wall_sec", 0.0)),
        "p3_wall_sec": p3_wall,
        "diag_probe_wall_sec": round(diag_wall_sec, 2),
        "returned_models": sorted(set(bm.get("returned_models") or []) | llm.returned_models),
        "toolbox_sha256": sha256_str(SHARED_QUANTUM_TOOLBOX),
        "candidate_fn_stats": {
            **fp_agg,
            "candidate_fp_rate_pct": round(100.0 * fp_agg["cand_failed_fns"] / cand_tot, 2) if cand_tot > 0 else 0.0,
        },
        "diag_logs": diag_logs,
        "round_logs": round_logs,
        "prompts_archive": prompts_archive,
    }
    return final_code, meta


def run_p3_quprobe_v5(
    mod_info: dict[str, Any],
    base_state: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    p3_budget: int = 4,
    enable_equiv_gate: bool = True,
    enable_adaptive_obs: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Run frozen QuProbe v5 (`quprobe_v5.py`).
    - `enable_equiv_gate=False`   -> `QuProbe_v5_no_eqgate` (isolates Stage 3b execution gate)
    - `enable_adaptive_obs=False` -> `QuProbe_v5_diag_fixed_obs` (keeps identical Stage 1+2 diagnostics,
                                     caller anchor, surviving-probe feedback & Stage 3b gate; switches ONLY
                                     Stage 3a from greedy observable selection to static fixed-contract assertions!)
    """
    mi = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)
    mod_struct = get_target_module_structure(target_file)
    all_branch_lines = set(mod_struct.get("branch_header_lines", []))

    accepted_snippets = list(base_state["accepted_snippets"])
    covered_so_far = set(base_state["covered_lines"])
    fp_cache = json.loads(json.dumps(base_state["fp_cache"]))
    exc_cache = json.loads(json.dumps(base_state["exc_cache"]))
    base_cov_pct = float(base_state.get("base_cov_pct", 0.0))

    working_preamble = ""
    if accepted_snippets:
        imp_only = extract_clean_imports_only(accepted_snippets[0], max_chars=900)
        if imp_only.strip():
            working_preamble = f"Verified working imports from base suite:\n```python\n{imp_only}\n```\n\n"

    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=p3_budget, temperature=0.0, seed=42)
    t0 = time.perf_counter()
    diag_wall_sec = 0.0
    diag_logs: list[dict[str, Any]] = []
    fp_agg = {"cand_passed_fns": 0, "cand_failed_fns": 0, "cand_total_fns": 0, "accepted_fns": 0, "rejected_runtime_d": 0}
    round_logs: list[dict[str, Any]] = []
    prompts_archive: list[dict[str, Any]] = []
    tabu_keys: set[tuple[str, str, str]] = set()

    def _measure_actual_line_set() -> set[int]:
        mcode = _strict_merge(accepted_snippets, target_file, target_py)
        if not mcode:
            return set()
        return set(run_test_in_sandbox(mcode, target_file, target_py, rerun_count=1, timeout_sec=90).executed_lines)

    def _run_round(
        tag: str,
        r_idx: int,
        prompt_body: str,
        verify_fns: list[str],
        anchor_section: str = "",
        needs_equiv_gate: bool = True,
        max_att: int = 2,
    ) -> None:
        nonlocal diag_wall_sec
        if llm.remaining() <= 0:
            return
        msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": prompt_body}]
        pre_reject_line_set: set[int] | None = None
        for att in range(max_att):
            if llm.remaining() <= 0:
                break
            prev_n_snips = len(accepted_snippets)
            reply = llm.chat(msgs)
            code = extract_python_code(reply)
            prompts_archive.append({
                "tag": tag, "attempt": att + 1,
                "prompt": msgs[-1]["content"][:6000],
                "reply_chars": len(reply),
            })
            if not code:
                break
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mi, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
            )
            for k in fp_agg:
                fp_agg[k] += fc[k]

            equiv_rejected: list[dict[str, str]] = []
            gate_meta: dict[str, Any] = {"status": "DISABLED" if not enable_equiv_gate else "NOT_NEEDED", "triggered_count": 0}
            just_accepted_snip = accepted_snippets[-1] if len(accepted_snippets) > prev_n_snips else ""
            if just_accepted_snip and enable_equiv_gate and needs_equiv_gate:
                t_eqg = time.perf_counter()
                kept_snip, equiv_rejected, gate_meta = filter_equiv_stable_tests(
                    just_accepted_snip, mi, target_py, return_status=True
                )
                diag_wall_sec += time.perf_counter() - t_eqg
                if equiv_rejected:
                    # Measure ACTUAL executed line SET BEFORE popping rejected tests (non-monotonic set ground truth!)
                    pre_reject_line_set = _measure_actual_line_set()
                    if kept_snip.strip():
                        accepted_snippets[-1] = kept_snip
                        just_accepted_snip = kept_snip
                    else:
                        accepted_snippets.pop()
                        just_accepted_snip = ""
                    ok = False
                    for rj in equiv_rejected:
                        failed_info.append({
                            "name": rj["name"],
                            "excerpt": (
                                f"EQUIVALENCE_FRAGILE ({rj['transform']}): failed under documented contract equivalence! "
                                f"KEEP ALL inputs, edge cases, and function coverage of this test intact — ONLY replace raw "
                                f"`assert_allclose(v, ref)` with projector equality "
                                f"`np.testing.assert_allclose(np.outer(v, np.conj(v)), np.outer(ref, np.conj(ref)), rtol=1e-6, atol=1e-7)` "
                                f"(or subspace projector `V @ V.conj().T` for degenerate eigenspaces, "
                                f"`abs(np.trace(U_ref.conj().T @ U)) / U.shape[0] == 1.0` for circuits, or `Choi(res).data` for Kraus)!"
                            ),
                        })
                        failed_blks.append((rj["name"], rj["source"]))

            survived_after_att: list[dict[str, Any]] = []
            verify_status = "NOT_RUN"
            verify_stats: dict[str, Any] = {}
            if att + 1 < max_att and llm.remaining() > 0 and verify_fns and just_accepted_snip:
                t_pv = time.perf_counter()
                pv = run_diag_v5_probe(
                    just_accepted_snip, mi, target_py,
                    run_return_probes=True, max_probe_fns=len(verify_fns),
                    max_probe_total_sec=15.0, timeout_sec=120, target_fns=verify_fns,
                    verify_witness_stability=enable_adaptive_obs,
                    run_stage3a=enable_adaptive_obs,
                )
                diag_wall_sec += time.perf_counter() - t_pv
                verify_stats = pv.get("return_probe_stats") or {}
                if "error" in pv or pv.get("probe_incomplete"):
                    verify_status = "INCOMPLETE_OR_ERROR"
                else:
                    survived_after_att = pv.get("return_probe_findings") or []
                    verify_status = "SURVIVED" if survived_after_att else "ALL_KILLED_OR_NOT_TRIGGERED"

            post_repair_line_set: set[int] | None = None
            repair_cov_set_preserved: bool | None = None
            repair_cov_count_nondecreasing: bool | None = None
            repair_cov_lost_lines: list[int] = []
            repair_cov_gained_lines: list[int] = []
            if att > 0 and pre_reject_line_set is not None:
                post_repair_line_set = _measure_actual_line_set()
                repair_cov_lost_lines = sorted(pre_reject_line_set - post_repair_line_set)
                repair_cov_gained_lines = sorted(post_repair_line_set - pre_reject_line_set)
                repair_cov_set_preserved = len(repair_cov_lost_lines) == 0
                repair_cov_count_nondecreasing = len(post_repair_line_set) >= len(pre_reject_line_set)

            round_logs.append({
                "tag": tag, "attempt": att + 1, "verdict": res.verdict, "wall_sec": res.wall_time_sec,
                "equiv_gate_status": gate_meta.get("status"),
                "equiv_gate_error": gate_meta.get("error", ""),
                "equiv_gate_rejected": [r["name"] for r in equiv_rejected],
                "pre_reject_actual_lines": len(pre_reject_line_set) if pre_reject_line_set is not None else None,
                "post_repair_actual_lines": len(post_repair_line_set) if post_repair_line_set is not None else None,
                "repair_cov_preserved": repair_cov_set_preserved,
                "repair_cov_set_preserved": repair_cov_set_preserved,
                "repair_cov_count_nondecreasing": repair_cov_count_nondecreasing,
                "repair_cov_lost_lines": repair_cov_lost_lines[:30],
                "repair_cov_gained_lines": repair_cov_gained_lines[:30],
                "verify_probe_status": verify_status,
                "verify_probe_stats": verify_stats,
                "witness_survived_after": [
                    {
                        "fn": x["fn"],
                        "probes": x.get("probes") or [x["probe"]],
                        "contract": (x.get("witness") or {}).get("contract"),
                        "status": (x.get("witness") or {}).get("witness_status"),
                        "selected_obs": [o["name"] for o in ((x.get("witness") or {}).get("selected_observables") or [])],
                        "invariance_tiers": [o.get("invariance_tier") for o in ((x.get("witness") or {}).get("selected_observables") or [])],
                    }
                    for x in survived_after_att
                ],
                **fc,
            })

            if ok and not survived_after_att:
                break

            if att + 1 < max_att and llm.remaining() > 0:
                alg_ctx = _filter_public_alg_ctx(format_algebraic_context(fp_cache, exc_cache), has_anchor=bool(anchor_section))
                if survived_after_att:
                    repair_note = ""
                    if failed_blks:
                        err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:4])
                        fail_snip = "\n\n".join(b for _, b in failed_blks[:3])
                        repair_note = f"\nAlso repair these rejected/failing test(s) (preserving their inputs & coverage, fixing only the flagged assertions/errors):\n{err_txt}\n```python\n{fail_snip}\n```\n"
                    if enable_adaptive_obs:
                        wit_fb = _format_inloop_witness_feedback_v5(survived_after_att, just_accepted_snip)
                        att2_content = (
                            f"STAGE 3 ADMISSIBLE EQUIVALENCE-STABLE WITNESS STRENGTHENING for `{mi}` (Round {r_idx}/2, Attempt 2):\n"
                            f"Your non-degenerate passing test(s) from Attempt 1 were saved, HOWEVER our runtime output-perturbation "
                            f"verifier confirmed that nontrivial fault perturbations STILL PASSED your new tests!\n"
                            f"Below are the **contract-verified, equivalence-stable, fault-sensitive observables** selected by "
                            f"greedy set cover on your new passing test(s):\n\n{wit_fb}\n\n"
                            f"Task: Write **4–6 concise, fast (`< 5s` total)** NEW standalone pytest functions "
                            f"(`def test_qpv5_r{r_idx}_obs_*`) that clone the passing test(s) above (keeping exact non-degenerate inputs "
                            f"and fixed seeds!) and assert the **admissible equivalence-stable observable(s)** above using "
                            f"`np.testing.assert_allclose(..., rtol=1e-5, atol=1e-6)` PLUS independent physical invariants [O2]/[O3].\n"
                            f"{EQUIVALENCE_SAFE_ASSERTION_RULES}\n"
                            f"- NEVER write self-cancelling checks (`y != y.conj()`, `fn(x, m1) == fn(x, m2)`).{repair_note}\n"
                            f"{anchor_section}{working_preamble}{alg_ctx}\n{BUDGET_NOTE}"
                        )
                    else:
                        # Controlled end-to-end ablation: NO adaptive observable selection — static fixed-contract assertion guidance only!
                        wit_fb = "\n".join(
                            f"- `{rf['fn']}` (`{rf['return_kind']}`) survived {rf.get('probes') or [rf['probe']]}: "
                            f"apply static contract-stable assertion (rank-1/subspace projector for eigenvectors, Choi for Kraus, normalized overlap for circuits, or quantitative reference check)."
                            for rf in survived_after_att[:5]
                        )
                        att2_content = (
                            f"FIXED-CONTRACT ASSERTION STRENGTHENING for `{mi}` (Round {r_idx}/2, Attempt 2):\n"
                            f"Your passing test(s) from Attempt 1 were saved, HOWEVER our runtime output-perturbation "
                            f"verifier confirmed that nontrivial fault perturbations STILL PASSED on the functions below:\n\n{wit_fb}\n\n"
                            f"Task: Write **4–6 concise, fast (`< 5s` total)** NEW standalone pytest functions "
                            f"(`def test_qpv5dfo_r{r_idx}_fix_*`) that clone your passing test(s) (keeping exact non-degenerate inputs "
                            f"and fixed seeds!) and strengthen them using the **static contract-stable assertion rules** below "
                            f"(full rank-1/subspace projector, Choi matrix, normalized HS overlap, or quantitative reference check) "
                            f"with `np.testing.assert_allclose(..., rtol=1e-5, atol=1e-6)`.\n"
                            f"{EQUIVALENCE_SAFE_ASSERTION_RULES}\n"
                            f"- NEVER write self-cancelling checks (`y != y.conj()`, `fn(x, m1) == fn(x, m2)`).{repair_note}\n"
                            f"{anchor_section}{working_preamble}{alg_ctx}\n{BUDGET_NOTE}"
                        )
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": att2_content},
                    ]
                elif failed_blks:
                    err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:6])
                    fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(b for _, b in failed_blks[:6])
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"The valid passing tests were saved. Repair ONLY the failing/rejected test(s) below for `{mi}` "
                            f"(keep concise and fast `< 6s` total; reuse the EXACT verified caller/helper construction pattern from the anchor below — "
                            f"do NOT guess raw internal constructors! Preserve all test inputs/coverage; if flagged EQUIVALENCE_FRAGILE, "
                            f"ONLY replace raw `assert_allclose(v, ref)` with `np.outer(v, np.conj(v))` projector equality / overlap / Choi!):\n\n"
                            f"{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
                            f"{anchor_section}{working_preamble}{alg_ctx}\n"
                            f"Errors / Gate Rejections:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                else:
                    wall_hint = " (IMPORTANT: keep to 5–7 short, fast tests with d<=3 so total wall time is < 5s!)" if res.wall_time_sec > 35.0 else ""
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": f"Failed ({res.verdict}, wall={res.wall_time_sec:.1f}s):{wall_hint}\n{res.error_excerpt}\n{anchor_section}Fix using the verified caller anchor above and return ONLY ```python ... ```."})

    for r_idx in (1, 2):
        if llm.remaining() <= 0:
            break
        cur_merged = _strict_merge(accepted_snippets, target_file, target_py)
        t_d = time.perf_counter()
        diag = run_diag_v5_probe(
            cur_merged, mi, target_py,
            run_return_probes=True, max_probe_fns=16, max_probe_total_sec=20.0, timeout_sec=150,
            verify_witness_stability=enable_adaptive_obs,
            run_stage3a=enable_adaptive_obs,
        )
        uncov_targets = extract_uncovered_branch_targets(target_file, src, covered_so_far, max_targets=3)
        sel = select_targeted_blindspots_v5(
            diag, max_items=6, tabu_keys=tabu_keys,
            uncovered_targets=uncov_targets, all_branch_lines=all_branch_lines,
        )
        anchor_block = extract_caller_anchor_snippets(
            cur_merged, sel.get("selected") or [], diag.get("fn_callers") or {}, max_anchors=3, max_chars=2200,
        )
        diag_wall_sec += time.perf_counter() - t_d

        sel_keys = [(it["code"], it["fn"], it["slot"]) for it in sel.get("selected", [])]
        verify_fns = sel.get("target_fns_for_verify") or []
        all_rks = {rk for rks in (diag.get("return_kinds") or {}).values() for rk in rks}
        has_eig_fn = any(any(h in fn.lower() for h in ("eigen", "groundstate", "eigs", "eigh")) for fn in (diag.get("return_kinds") or {}).keys())
        needs_equiv_gate = bool((all_rks & {"statevector", "eigenspace", "circuit_ret", "kraus_channel"}) or has_eig_fn)

        diag_logs.append({
            "round": r_idx,
            "probe_wall_sec": diag.get("wall_sec", 0.0),
            "probe_incomplete": diag.get("probe_incomplete", False),
            "needs_equiv_gate": needs_equiv_gate and enable_equiv_gate,
            "return_probe_stats": diag.get("return_probe_stats", {}),
            "observable_selection_telemetry": diag.get("observable_selection_telemetry", {}),
            "witness_stability_audit": diag.get("witness_stability_audit", {}),
            "total_findings": sel.get("total_findings", 0),
            "counts": sel.get("counts", {}),
            "selected_codes": sel_keys,
            "verify_fns": verify_fns,
            "anchor_chars": len(anchor_block),
            "tabu_in_size": len(tabu_keys),
        })

        anchor_section = (anchor_block + "\n\n") if anchor_block else ""
        alg_ctx = _filter_public_alg_ctx(format_algebraic_context(fp_cache, exc_cache), has_anchor=bool(anchor_section))

        fn_pfx = "test_qpv5" if enable_adaptive_obs else "test_qpv5dfo"
        if r_idx == 1:
            if enable_adaptive_obs:
                stage_note = (
                    "- For `[P1+P2 DE-DEGENERATE FIRST]`: upgrade real-only parameters to complex non-degenerate inputs first "
                    "(do NOT copy old real inputs!) with valid types & independent invariants — Stage 3 will automatically select "
                    "equivalence-stable complex observables on your new test in Attempt 2.\n"
                    "- For `[P1 OUTPUT-ORACLE GAP + ADMISSIBLE OBSERVABLE WITNESS]`: clone the passing witness caller and assert "
                    "the equivalence-stable observable(s) listed (`np.testing.assert_allclose(..., rtol=1e-5, atol=1e-6)`).\n"
                )
            else:
                stage_note = (
                    "- For `[P1+P2 DE-DEGENERATE FIRST]`: upgrade real-only parameters to complex non-degenerate inputs first "
                    "(do NOT copy old real inputs!) and apply the static contract-stable assertion rules below.\n"
                    "- For `[P1 OUTPUT-ORACLE GAP]`: clone the passing caller and apply static contract-stable assertions "
                    "(full rank-1/subspace projector, Choi matrix, normalized HS overlap, or quantitative reference check).\n"
                )
            round_focus = (
                "Round 1/2 Focus (De-Degenerate Inputs First + Contract-Stable Assertions + High-Level Public Entry):\n"
                f"- Write **6–9 concise, fast (`< 5s` total, small d=2..3)** standalone pytest functions (`def {fn_pfx}_r1_*`).\n"
                "- ALWAYS reuse the verified working public-API / helper construction pattern from the Caller Anchor(s) above "
                "(do NOT guess raw internal class constructors or call private helpers directly!).\n"
                f"{stage_note}"
                "- For `[P2]`/`[P3]`/`[P7]` targets: match observed runtime types via the verified public caller pattern, apply "
                "`[I1]`/`[I2]`/`[I3]` complex non-Hermitian inputs, and assert against independent first-principles references "
                "(e.g., `scipy.linalg.expm`, direct matrix definitions, cross-algorithm consistency) using `[O1]`/`[O2]`/`[O3]`/`[O4]`.\n"
                f"{EQUIVALENCE_SAFE_ASSERTION_RULES}"
            )
        else:
            round_focus = (
                "Round 2/2 Focus (Residual Quantum Blind Spots + Public-API Differential & Boundary Coverage):\n"
                f"- Write **6–9 concise, fast (`< 5s` total, small d=2..3)** standalone pytest functions (`def {fn_pfx}_r2_*`):\n"
                "  1) Close any remaining numbered blind spots above using the verified public caller pattern (NEVER guess internal constructors!) and contract-stable assertions;\n"
                "  2) Dedicate **3–5 fast tests** to `[O4]` public-API differential cross-checks against first-principles references "
                "(e.g., comparing solver/algorithm modes against each other and exact `expm`/analytical/finite-difference references), "
                "threshold sign boundaries `<0 / ==0 / >0`, alternative parameter modes, and documented exceptions.\n"
                f"{EQUIVALENCE_SAFE_ASSERTION_RULES}"
            )

        diag_hdr = (
            "Live 3-stage contract-aware runtime diagnostics measured on the current passing suite:"
            if enable_adaptive_obs
            else "Live Stage 1+2 runtime diagnostics (input degeneracy + output-perturbation gaps, NO Stage 3a observable selection):"
        )
        p_body = (
            f"Module `{mi}` currently achieves {base_cov_pct:.1f}% valid line coverage (QuProbe v5 Round {r_idx}/2).\n"
            f"{diag_hdr}\n\n"
            f"{sel['prompt_block']}\n\n"
            f"{anchor_section}"
            f"{SHARED_QUANTUM_TOOLBOX}\n"
            f"{working_preamble}{alg_ctx}\n\n"
            f"{round_focus}\n"
            f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        _run_round(
            f"QPV5_R{r_idx}", r_idx, p_body,
            verify_fns=verify_fns, anchor_section=anchor_section, needs_equiv_gate=needs_equiv_gate, max_att=2,
        )
        for k_tup in sel_keys:
            tabu_keys.add(k_tup)

    final_code = _strict_merge(accepted_snippets, target_file, target_py)
    p3_wall = round(time.perf_counter() - t0, 2)
    bm = base_state.get("base_meta") or {}
    p3_in, p3_out = llm.prompt_tokens, llm.completion_tokens
    cand_tot = fp_agg["cand_total_fns"]
    meta = {
        "api_calls": int(bm.get("api_calls", 0)) + llm.calls_used,
        "p3_calls_used": llm.calls_used,
        "p3_max_calls": p3_budget,
        "enable_equiv_gate": enable_equiv_gate,
        "input_tokens": int(bm.get("input_tokens", 0)) + p3_in,
        "output_tokens": int(bm.get("output_tokens", 0)) + p3_out,
        "total_tokens": int(bm.get("total_tokens", 0)) + p3_in + p3_out,
        "base_tokens": int(bm.get("total_tokens", 0)),
        "p3_tokens": p3_in + p3_out,
        "llm_error_count": int(bm.get("llm_error_count", 0)) + getattr(llm, "error_count", 0),
        "gen_wall_sec": round(float(bm.get("gen_wall_sec", 0.0)) + p3_wall, 2),
        "base_wall_sec": float(bm.get("gen_wall_sec", 0.0)),
        "p3_wall_sec": p3_wall,
        "diag_probe_wall_sec": round(diag_wall_sec, 2),
        "returned_models": sorted(set(bm.get("returned_models") or []) | llm.returned_models),
        "toolbox_sha256": sha256_str(SHARED_QUANTUM_TOOLBOX),
        "quprobe_v5_sha256": sha256_file(BENCH_DIR / "quprobe_v5.py"),
        "candidate_fn_stats": {
            **fp_agg,
            "candidate_fp_rate_pct": round(100.0 * fp_agg["cand_failed_fns"] / cand_tot, 2) if cand_tot > 0 else 0.0,
        },
        "diag_logs": diag_logs,
        "round_logs": round_logs,
        "prompts_archive": prompts_archive,
    }
    return final_code, meta


def run_p3_qsemcov(
    mod_info: dict[str, Any],
    base_state: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    p3_budget: int = 4,
    enable_qsemcov: bool = True,
    enable_equiv_gate: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Q-SemCov: Breadth-Preserving White-Box Quantum Semantic Non-Degeneracy Coverage + Execution-Side EqGate.

    Zero-confounder parity invariants vs `FixedContract_EqGate`:
      - Identical frozen `BASE`, `p3_budget=4`, `compact_full_src`, `SHARED_QUANTUM_TOOLBOX`,
        `EQUIVALENCE_SAFE_ASSERTION_RULES`, and Stage 3b Contract Equivalence Gate (`filter_equiv_stable_tests`).
      - Pure read-only AST observer (`qsemcov.py`) measuring AIC + TDS + PCV + Shallow-Oracle gaps
        with ZERO fault/mutant injection and ZERO benchmark coupling.
    """
    mi = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)

    accepted_snippets = list(base_state["accepted_snippets"])
    covered_so_far = set(base_state["covered_lines"])
    fp_cache = json.loads(json.dumps(base_state["fp_cache"]))
    exc_cache = json.loads(json.dumps(base_state["exc_cache"]))
    base_cov_pct = float(base_state.get("base_cov_pct", 0.0))

    working_preamble = ""
    if accepted_snippets:
        imp_only = extract_clean_imports_only(accepted_snippets[0], max_chars=900)
        if imp_only.strip():
            working_preamble = f"Verified working imports from base suite:\n```python\n{imp_only}\n```\n\n"

    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=p3_budget, temperature=0.0, seed=42)
    t0 = time.perf_counter()
    diag_wall_sec = 0.0
    sem_logs: list[dict[str, Any]] = []
    initial_sem: dict[str, Any] = {}
    fp_agg = {"cand_passed_fns": 0, "cand_failed_fns": 0, "cand_total_fns": 0, "accepted_fns": 0, "rejected_runtime_d": 0}
    round_logs: list[dict[str, Any]] = []

    # Opt-in reuse only within a single observation and its prompt construction.
    observed_code = None

    def _measure_sem(tag: str) -> dict[str, Any]:
        nonlocal observed_code
        observed_code = None
        nonlocal diag_wall_sec
        if not enable_qsemcov:
            return {}
        mcode = _strict_merge(accepted_snippets, target_file, target_py)
        if mod_info.get("dev_reuse_merge") is True:
            observed_code = mcode
        if not mcode:
            return {}
        t_s = time.perf_counter()
        options = {"batch_oracle": True} if mod_info.get("dev_batch_probe") else {}
        if mod_info.get("dev_return_probe"):
            if options:
                raise ValueError("choose one return probe")
            options = {"return_probe": True}
        sem = run_qsemcov(mcode, mi, target_file, target_py, timeout_sec=120, **options)
        if options and sem.get("error"):
            raise RuntimeError("return observation incomplete")
        diag_wall_sec += time.perf_counter() - t_s
        sem_logs.append({
            **{key: sem[key] for key in options},
            "tag": tag,
            "wall_sec": sem.get("wall_sec", 0.0),
            "error": sem.get("error", ""),
            "qsemcov_pct": sem.get("qsemcov_pct"),
            "aic_satisfied": sem.get("aic_satisfied", 0),
            "aic_total": sem.get("aic_total", 0),
            "aic_collapsed": sem.get("aic_collapsed", 0),
            "tds_keys_hit": sem.get("tds_keys_hit", 0),
            "tds_keys_total": sem.get("tds_keys_total", 0),
            "pcv_satisfied": sem.get("pcv_satisfied", 0),
            "pcv_total": sem.get("pcv_total", 0),
            "pcv_collapsed": sem.get("pcv_collapsed", 0),
        })
        return sem

    def _has_priority_gaps(sem: dict[str, Any]) -> bool:
        if not sem or sem.get("error"):
            return False
        g = sem.get("gaps") or {}
        return bool(g.get("aic_collapsed") or g.get("pcv_collapsed") or g.get("tds_starved"))

    def _run_round(tag: str, r_idx: int, prompt_body: str, max_att: int = 2) -> None:
        nonlocal diag_wall_sec
        if llm.remaining() <= 0:
            return
        msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": prompt_body}]
        for att in range(max_att):
            if llm.remaining() <= 0:
                break
            prev_n_snips = len(accepted_snippets)
            reply = llm.chat(msgs)
            code = extract_python_code(reply)
            if not code:
                break
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mi, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
            )
            for k in fp_agg:
                fp_agg[k] += fc[k]

            equiv_rejected: list[dict[str, str]] = []
            gate_meta: dict[str, Any] = {"status": "DISABLED" if not enable_equiv_gate else "NOT_RUN", "triggered_count": 0}
            just_accepted_snip = accepted_snippets[-1] if len(accepted_snippets) > prev_n_snips else ""
            if just_accepted_snip and enable_equiv_gate:
                t_g = time.perf_counter()
                kept_snip, equiv_rejected, gate_meta = filter_equiv_stable_tests(
                    just_accepted_snip, mi, target_py, return_status=True
                )
                diag_wall_sec += time.perf_counter() - t_g
                if equiv_rejected:
                    if kept_snip.strip():
                        accepted_snippets[-1] = kept_snip
                    else:
                        accepted_snippets.pop()
                    ok = False
                    for rj in equiv_rejected:
                        failed_info.append({
                            "name": rj["name"],
                            "excerpt": (
                                f"EQUIVALENCE_FRAGILE ({rj['transform']}): failed under documented contract equivalence! "
                                f"Keep all inputs & branches intact — replace raw vector/matrix equality with projector "
                                f"`np.outer(v, np.conj(v))`, subspace projector `V @ V.conj().T`, normalized HS overlap "
                                f"`abs(np.trace(U_ref.conj().T @ U))/d == 1.0`, or `Choi(res).data`."
                            ),
                        })
                        failed_blks.append((rj["name"], rj["source"]))

            save_full(accepted_snippets)
            sem_after: dict[str, Any] = {}
            rem_block = ""
            if att + 1 < max_att and llm.remaining() > 0 and enable_qsemcov and len(accepted_snippets) > prev_n_snips:
                sem_after = _measure_sem(f"{tag}_att{att+1}_post")
                if _has_priority_gaps(sem_after):
                    mcode_now = observed_code if observed_code is not None else _strict_merge(accepted_snippets, target_file, target_py)
                    rem_block = format_qsemcov_obligations_for_prompt(sem_after, test_code=mcode_now, max_items=12)

            round_logs.append({
                "tag": tag, "attempt": att + 1, "verdict": res.verdict, "wall_sec": res.wall_time_sec,
                "equiv_gate_status": gate_meta.get("status"),
                "equiv_gate_rejected": [r["name"] for r in equiv_rejected],
                "qsemcov_after_pct": sem_after.get("qsemcov_pct") if sem_after else None,
                **fc,
            })

            if ok and not rem_block:
                break

            if att + 1 < max_att and llm.remaining() > 0:
                alg_ctx = format_algebraic_context(fp_cache, exc_cache)
                if failed_blks:
                    err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:6])
                    fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(b for _, b in failed_blks[:6])
                    extra_sem = (
                        f"\n\nIn addition to repairing the tests below, close these STILL-UNSATISFIED white-box Q-SemCov obligations:\n{rem_block}\n"
                        if rem_block else ""
                    )
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"The passing tests were saved. Repair ONLY the failing/rejected test(s) below for `{mi}` "
                            f"(preserve inputs & branch coverage; follow contract-safe assertion rules):"
                            f"{extra_sem}\n\n{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
                            f"{working_preamble}{alg_ctx}\nErrors / Gate Rejections:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                elif rem_block:
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"Your Round {r_idx} Attempt 1 tests for `{mi}` PASSED and were saved! "
                            f"HOWEVER, white-box `Q-SemCov` re-instrumentation shows these semantic obligations are STILL UNSATISFIED:\n\n"
                            f"{rem_block}\n\n"
                            f"Write NEW standalone pytest functions (`def test_qsc_r{r_idx}_close_*`) specifically closing EVERY remaining "
                            f"`[AIC-COLLAPSED]`, `[PCV-COLLAPSED]`, and `[TDS-UNEXERCISED-KEYS]` obligation above with general complex, "
                            f"non-Hermitian, non-self-inverse, or non-trivial phase inputs AND exact quantitative (contract-safe) assertions!\n"
                            f"{EQUIVALENCE_SAFE_ASSERTION_RULES}\n{working_preamble}{alg_ctx}\n{BUDGET_NOTE}\n"
                            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
                        )},
                    ]
                else:
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": f"Failed ({res.verdict}, wall={res.wall_time_sec:.1f}s):\n{res.error_excerpt}\nFix and return ONLY ```python ... ```."})

    shared = mod_info.get("dev_replay_round1")
    if shared:
        accepted_snippets = shared["snippets"]
        covered_so_far = set(shared["covered"])
        fp_cache, exc_cache = shared["fp"], shared["exc"]
        sem_logs, round_logs = shared["sem"], shared["rounds"]
        initial_sem, fp_agg = shared["initial"], shared["agg"]
        llm.calls_used = shared["calls"]
        llm.prompt_tokens, llm.completion_tokens = shared["tokens"]
        llm.returned_models.update(shared["models"])
    for r_idx in ((2,) if shared else (1, 2)):
        if llm.remaining() <= 0:
            break
        sem_now = _measure_sem(f"R{r_idx}_pre")
        if r_idx == 1:
            initial_sem = sem_now
        cur_merged = observed_code if observed_code is not None else _strict_merge(accepted_snippets, target_file, target_py)
        sem_block = format_qsemcov_obligations_for_prompt(sem_now, test_code=cur_merged, max_items=16) if enable_qsemcov else ""
        alg_ctx = format_algebraic_context(fp_cache, exc_cache)

        uncov_note = ""
        if r_idx == 2:
            uncov_targets = extract_uncovered_branch_targets(target_file, src, covered_so_far, max_targets=3)
            if uncov_targets:
                u_lines = [f"- `{t['name']}` missing lines: {t['missing'][:20]}" for t in uncov_targets]
                uncov_note = "Remaining uncovered branches:\n" + "\n".join(u_lines) + "\n\n"

        sem_section = (sem_block + "\n\n") if sem_block else ""
        if mod_info.get("dev_observation_pair") and enable_qsemcov:
            sem_logs[-1]["feedback_chars"] = len(sem_block)
        if r_idx == 1:
            focus = (
                "Round 1/2 Focus (Priority-1 White-Box `Q-SemCov` Obligations + Full-Module Quantum Hardening):\n"
                "- Write comprehensive standalone pytest functions (`def test_qsc_r1_*`).\n"
                "- **PRIORITY 1**: Directly satisfy EVERY `[AIC-COLLAPSED]`, `[PCV-COLLAPSED]`, `[TDS-UNEXERCISED-KEYS]`, "
                "and `[SHALLOW-ORACLE-API]` obligation listed above! Specifically:\n"
                "    * For `[AIC-COLLAPSED]` (`.conj()/.dag()/.inverse()/.T` collapsed to identity): construct general complex, "
                "non-Hermitian, non-symmetric, or non-self-inverse (e.g. S/T/non-Clifford/asymmetric 2-qubit) inputs so the operation "
                "strictly changes the object, and assert exact quantitative outputs (NOT just shape/type/norm)!\n"
                "    * For `[TDS-UNEXERCISED-KEYS]`: invoke the public API on EVERY listed unexercised key and assert its exact "
                "matrix/phase/gate semantics (e.g., exact complex phase, exact unitary matrix or gate action)!\n"
                "    * For `[PCV-COLLAPSED]`: supply fractional/complex/higher-dimensional parameters producing nonzero imaginary phase, "
                "and assert the exact real & imaginary components (or phase-sensitive observables)!\n"
                "- **PRIORITY 2 (Full-Module Breadth)**: Also systematically harden the remaining public functions/classes across the "
                "module using `[I1]–[I6]` paired with `[O1]–[O3]`, strictly obeying the contract-safe equivalence rules below."
            )
        else:
            focus = (
                "Round 2/2 Focus (Close Remaining `Q-SemCov` Gaps + Strong Quantitative/Differential & Boundary Hardening):\n"
                "- Write comprehensive standalone pytest functions (`def test_qsc_r2_*`).\n"
                "- **PRIORITY 1**: Close any remaining `[AIC-COLLAPSED]`, `[PCV-COLLAPSED]`, `[TDS-UNEXERCISED-KEYS]`, or "
                "`[SHALLOW-ORACLE-API]` obligations above with exact quantitative assertions.\n"
                "- **PRIORITY 2**: Apply `[O4]` differential cross-consistency (e.g., exact algebraic identities, matrix/unitary "
                "comparison against independent analytical formulas, gate/channel action on superposition states `|+> / |+i>`, "
                "non-commuting qubit-swap asymmetry `[I5]`, and boundary/exception contracts), strictly obeying the contract-safe equivalence rules below."
            )

        if enable_qsemcov and mod_info.get("dev_saturated_oracle") is True:
            oracle_focus = saturated_oracle_focus(sem_now, r_idx)
            if oracle_focus:
                sem_logs[-1]["saturated_oracle"] = True
                focus = oracle_focus
        if enable_qsemcov and r_idx == 1 and mod_info.get("dev_action_focus") is True:
            from action_focus import action_hints
            hints = action_hints(sem_now, src)
            sem_logs[-1]["action_hints"] = sorted(hints)
            for hint in hints.values():
                focus += "\n" + hint
        if enable_qsemcov and r_idx == 2 and mod_info.get("dev_phase_focus") is True:
            from phase_focus import phase_hint
            hint = phase_hint(sem_now)
            if hint:
                sem_logs[-1]["phase_hint"] = True
                focus += "\n" + hint
        if enable_qsemcov and r_idx == 2 and mod_info.get("dev_backend_focus") is True:
            from backend_focus import backend_hint
            hint = backend_hint(src, covered_so_far, target_py,
                                joint_gradient=mod_info.get("dev_joint_gradient") is True)
            sem_logs[-1]["backend_hint"] = hint
            if hint:
                focus += "\n" + hint
        p_body = (
            f"Module `{mi}` currently achieves {base_cov_pct:.1f}% valid line coverage (White-Box Q-SemCov Hardening Round {r_idx}/2).\n"
            f"{sem_section}{uncov_note}"
            f"{SHARED_QUANTUM_TOOLBOX}\n{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
            f"{working_preamble}{alg_ctx}\n\n{focus}\n{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        if mod_info.get("dev_return_probe"):
            from return_feedback import build_feedback
            note = build_feedback(sem_now["return_probe"])
            sem_logs[-1].update(return_candidate=note, common_prompt_sha256=sha256_str(p_body))
            if note and mod_info.get("dev_return_feedback"):
                p_body += "\n" + note
            sem_logs[-1]["prompt_sha256"] = sha256_str(p_body)
        if mod_info.get("dev_batch_probe"):
            from batch_oracle import hint
            note = hint(sem_now["batch_oracle"], contract=mod_info.get("dev_vjp_contract") is True) if mod_info.get("dev_batch_feedback") else ""
            sem_logs[-1]["batch_hint"] = note
            if note:
                p_body += "\n" + note
        if mod_info.get("dev_interior_focus") and sem_logs:
            from interior_focus import interior_hint
            note = interior_hint(src, covered_so_far)
            sem_logs[-1]["interior_hint"] = note
            if note:
                p_body += "\n" + note
        if r_idx == 2 and mod_info.get("dev_diagnostic_focus") is True:
            from exception_focus import diagnostic_hint
            note = diagnostic_hint(src, covered_so_far)
            if sem_logs:
                sem_logs[-1]["diagnostic_hint"] = note
            if note:
                p_body += "\n" + note
        if r_idx == 2 and mod_info.get("dev_exception_focus") is True:
            from exception_focus import exception_hint
            hint = exception_hint(src, covered_so_far)
            sem_logs[-1]["exception_hint"] = hint
            if hint:
                p_body += "\n" + hint
        _run_round(f"QSEMCOV_R{r_idx}", r_idx, p_body,
                   max_att=1 if mod_info.get("dev_one_attempt") is True else 2)
        if r_idx == 1 and mod_info.get("dev_save_round1") and not llm.error_count:
            from exp2_run_store import atomic_json
            atomic_json(Path(mod_info["dev_save_round1"]), dict(
                snippets=accepted_snippets, covered=sorted(covered_so_far), fp=fp_cache,
                exc=exc_cache, sem=sem_logs, rounds=round_logs, initial=initial_sem,
                agg=fp_agg, calls=llm.calls_used, models=sorted(llm.returned_models),
                tokens=[llm.prompt_tokens, llm.completion_tokens]))

    final_sem = _measure_sem("FINAL")
    final_code = observed_code if observed_code is not None else _strict_merge(accepted_snippets, target_file, target_py)
    p3_wall = round(time.perf_counter() - t0, 2)
    bm = base_state.get("base_meta") or {}
    p3_in, p3_out = llm.prompt_tokens, llm.completion_tokens
    cand_tot = fp_agg["cand_total_fns"]
    meta = {
        "api_calls": int(bm.get("api_calls", 0)) + llm.calls_used,
        "p3_calls_used": llm.calls_used,
        "p3_max_calls": p3_budget,
        "enable_qsemcov": enable_qsemcov,
        "enable_equiv_gate": enable_equiv_gate,
        "input_tokens": int(bm.get("input_tokens", 0)) + p3_in,
        "output_tokens": int(bm.get("output_tokens", 0)) + p3_out,
        "total_tokens": int(bm.get("total_tokens", 0)) + p3_in + p3_out,
        "base_tokens": int(bm.get("total_tokens", 0)),
        "p3_tokens": p3_in + p3_out,
        "llm_error_count": int(bm.get("llm_error_count", 0)) + getattr(llm, "error_count", 0),
        "gen_wall_sec": round(float(bm.get("gen_wall_sec", 0.0)) + p3_wall, 2),
        "base_wall_sec": float(bm.get("gen_wall_sec", 0.0)),
        "p3_wall_sec": p3_wall,
        "diag_probe_wall_sec": round(diag_wall_sec, 2),
        "returned_models": sorted(set(bm.get("returned_models") or []) | llm.returned_models),
        "toolbox_sha256": sha256_str(SHARED_QUANTUM_TOOLBOX),
        "qsemcov_sha256": sha256_file(BENCH_DIR / "qsemcov.py"),
        "candidate_fn_stats": {
            **fp_agg,
            "candidate_fp_rate_pct": round(100.0 * fp_agg["cand_failed_fns"] / cand_tot, 2) if cand_tot > 0 else 0.0,
        },
        "qsemcov_initial_pct": initial_sem.get("qsemcov_pct") if initial_sem else None,
        "qsemcov_final_pct": final_sem.get("qsemcov_pct") if final_sem else None,
        "qsemcov_logs": sem_logs,
        "round_logs": round_logs,
    }
    return final_code, meta


# ---------------------------------------------------------------------------
# Unified Execution Dispatcher
# ---------------------------------------------------------------------------

def _print_done_line(r: dict[str, Any]) -> None:
    sb = r["sandbox"]
    po_sb = r.get("passing_only_sandbox", sb)
    po_mu = r["passing_only_mutation"]
    tc = r.get("testcase_stats", _compute_testcase_stats(sb))
    gm = r["gen_meta"]
    qm = po_mu.get("fixed_quantum_mutation_score_pct")
    qstr = f"{qm:5.1f}%" if qm is not None else "  N/A"
    eq = r.get("equiv_fp") or {}
    eq_tr = int(eq.get("total_triggered_checks", 0))
    eq_fp = int(eq.get("total_false_positives", 0))
    eq_s = f"{eq_fp}/{eq_tr}" if eq_tr > 0 else "-"
    p3e = r.get("p3_equiv_fp") or {}
    p3_s = (
        f" P3Eq={p3e.get('p3_total_fp', 0)}/{p3e.get('p3_total_triggered', 0)}"
        if int(p3e.get("p3_total_triggered", 0)) > 0
        else ""
    )
    print(
        f"    -> {r['baseline']:22s} | {sb['verdict']:11s} (TC {tc['passed']}/{tc['total']}) | "
        f"PO: LC={po_sb['valid_line_coverage_pct']:5.1f}% BC={po_sb['valid_branch_coverage_pct']:5.1f}% "
        f"Mut={po_mu['fixed_mutation_score_pct']:5.1f}% QMut={qstr} Cond={po_mu['cond_mutation_score_pct']:5.1f}% | "
        f"EqFP={eq_s}{p3_s} | Tok={gm.get('total_tokens', 0)//1000:>4d}k "
        f"diag={gm.get('diag_probe_wall_sec', 0.0):4.1f}s t={gm.get('gen_wall_sec', 0):5.1f}s",
        flush=True,
    )


def _generation_outage(code, meta, base_meta):
    # A phase-3 generator can return the shared BASE unchanged after every request failed.
    errors = max(0, int(meta.get("llm_error_count", 0)) - int(base_meta.get("llm_error_count", 0)))
    calls = max(0, int(meta.get("api_calls", 0)) - int(base_meta.get("api_calls", 0)))
    return _is_infra_white_sheet(code, meta) or bool(errors and (errors >= calls or not code.strip()))


def _known_token_usage(meta, base_meta):
    if meta.get("token_usage_complete") is False or base_meta.get("token_usage_complete") is False:
        return False
    if meta.get("llm_error_count"):
        return False
    if base_meta and meta.get("p3_calls_used") and not meta.get("p3_tokens"):
        return False
    return bool(meta.get("total_tokens"))


def _include_retry_cost(meta, first, base_meta):
    """Arm totals include BASE once. Charge only the incremental cost of the failed attempt."""
    costs = {}
    for key in ("input_tokens", "output_tokens", "total_tokens", "api_calls", "gen_wall_sec",
                "llm_error_count", "p3_calls_used", "p3_tokens", "p3_wall_sec", "diag_probe_wall_sec"):
        if key in first:
            costs[key] = max(0, (first[key] or 0) - (base_meta.get(key) or 0))
            meta[key] = (meta.get(key) or 0) + costs[key]
    meta["retry_usage"] = costs
    meta["returned_models"] = sorted(set(meta.get("returned_models") or []) | set(first.get("returned_models") or []))
    if not costs.get("total_tokens") or not _known_token_usage(first, base_meta):
        meta["token_usage_complete"] = False


def run_one_exp2(
    method: str,
    mod_info: dict[str, Any],
    frozen_mutants: list[MutantSpec],
    runs_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    base_budget: int = 8,
    p3_budget: int = 4,
    agent_timeout: int = 1800,
    force: bool = False,
    *, regrade_only: bool = False, generation_only: bool = False, fair_archive=None,
) -> list[dict[str, Any]]:
    mi = mod_info["module_import"]
    if generation_only:
        store.require(not regrade_only and not force and method in {
            "QSemCov_Full", "B5_swe_agent", "B6_deepseek_harness"}, "invalid fair generation mode")
        for arm in (["BASE", method] if method == "QSemCov_Full" else [method]):
            store.require(not store.path_for(runs_dir, arm, mi, ".generated.json").exists(),
                          "fair generation requires fresh checkpoints")
    if method not in RQ1_FULL_METHODS:
        raise ValueError(f"Unknown method: {method}")
    if method == "BASE":
        rec, _ = ensure_shared_base(mod_info, frozen_mutants, runs_dir, base_url, api_key, model,
                                    base_budget, force, regrade_only=regrade_only)
        return [rec]

    freeze_id = _job_freeze(runs_dir, mod_info, frozen_mutants, model, base_budget, p3_budget, agent_timeout, base_url)
    base_state = None
    if method in BASE_DEPENDENT_ARMS:
        _, base_state = ensure_shared_base(mod_info, frozen_mutants, runs_dir, base_url, api_key,
                                           model, base_budget, regrade_only=regrade_only, generation_only=generation_only)
    if force:
        _invalidate(runs_dir, method, mi)
    base_id = base_state["generation_sha256"] if base_state is not None else None
    entry = _existing_generation(runs_dir, method, mi, freeze_id, base_id)
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])

    def _invoke() -> tuple[str, str | None, dict[str, Any]]:
        src = target_file.read_text(encoding="utf-8", errors="replace")
        if method == "B1_vanilla_llm":
            c, m = run_B1_vanilla_llm(src, mi, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif method == "B2_coverup":
            c, m = run_B2_coverup_faithful(src, mi, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif method == "B3_testweaver":
            c, m = run_B3_testweaver_faithful(src, mi, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif method == "B4_agentless":
            c, m = run_B4_agentless(src, mi, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif method == "B4p_agentless_qprompt":
            c, m = run_B4p_agentless_qprompt(src, mi, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif method == "B5_swe_agent":
            c, m = run_B5_swe_agent(src, mi, mod_info["docker_image"], base_url, api_key, model)
            m["timeout_sec_budget"] = 600
            return c, None, m
        elif method == "B6_deepseek_harness":
            c, m = run_B6_deepseek_harness(src, mi, mod_info["docker_image"], api_key, timeout_sec=agent_timeout)
            m["timeout_sec_budget"] = agent_timeout
            return c, None, m
        elif method == "B7_claude_code":
            c, m = run_B7_claude_code(src, mi, mod_info["docker_image"], timeout_sec=agent_timeout)
            m["timeout_sec_budget"] = agent_timeout
            return c, None, m
        elif method == "B8_codex_cli":
            c, m = run_B8_codex_cli(src, mi, mod_info["docker_image"], timeout_sec=agent_timeout)
            m["timeout_sec_budget"] = agent_timeout
            return c, None, m
        elif method == "B9_advertest":
            rc_, fc_, m = run_B9_advertest(src, mi, target_file, target_py, base_url, api_key, model)
            return rc_, fc_, m
        elif method == "B10_ach":
            c, m = run_B10_ach(src, mi, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif method == "BASE_Extra4":
            assert base_state is not None
            c, m = run_p3_base_extra4(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget)
            return c, None, m
        elif method == "G2_clean_fresh":
            assert base_state is not None
            c, m = run_p3_g2_clean_fresh(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget)
            return c, None, m
        elif method == "FixedContract_EqGate":
            assert base_state is not None
            c, m = run_p3_fixed_contract_eqgate(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget)
            return c, None, m
        elif method == "QuProbe_v41_raw":
            assert base_state is not None
            c, m = run_p3_quprobe_v41_raw(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget)
            return c, None, m
        elif method == "QuProbe_v5_diag_fixed_obs":
            assert base_state is not None
            c, m = run_p3_quprobe_v5(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_equiv_gate=True, enable_adaptive_obs=False)
            return c, None, m
        elif method == "QuProbe_v5_no_eqgate":
            assert base_state is not None
            c, m = run_p3_quprobe_v5(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_equiv_gate=False, enable_adaptive_obs=True)
            return c, None, m
        elif method == "QuProbe_v5":
            assert base_state is not None
            c, m = run_p3_quprobe_v5(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_equiv_gate=True, enable_adaptive_obs=True)
            return c, None, m
        elif method == "QSemCov_no_EqGate":
            assert base_state is not None
            c, m = run_p3_qsemcov(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_qsemcov=True, enable_equiv_gate=False)
            return c, None, m
        elif method == "QSemCov_Full":
            assert base_state is not None
            c, m = run_p3_qsemcov(mod_info, base_state, base_url, api_key, model, p3_budget=p3_budget, enable_qsemcov=True, enable_equiv_gate=True)
            if "standalone_phase_scopes" in mod_info or "standalone_phase_apis" in mod_info:
                from full_suite_gate import refine
                scopes = mod_info.get("standalone_phase_scopes", [])
                apis = mod_info.get("standalone_phase_apis", [])
                store.require(isinstance(apis, list) and all(isinstance(s, str) and s.isidentifier() for s in apis),
                              "expected reviewed standalone circuit API names")
                store.require(isinstance(scopes, list) and all(isinstance(s, str) for s in scopes),
                              "expected a list of reviewed standalone circuit assertion scopes")
                start = time.perf_counter()
                c, audit = refine(c, mi, Path(mod_info["target_python"]), scopes, apis=apis)
                audit["wall_sec"] = round(time.perf_counter() - start, 3)
                m["full_suite_gate"] = audit
                m["gen_wall_sec"] += audit["wall_sec"]
            save_full(code=c)
            return c, None, m
        raise ValueError(f"Unknown method: {method}")

    if entry is None:
        store.require(not regrade_only, f"{method}/{mi}: missing generation for regrade")
        base_meta = base_state["base_meta"] if base_state else {}
        via_relay = "dev_token_limit" in mod_info and method in {"B5_swe_agent", "B6_deepseek_harness"}
        with budget_job(mod_info, method, base_meta.get("total_tokens", 0), relayed=via_relay) as guard:
            if via_relay:
                from agent_relay import SuiteSnapshots, provider, relay
                src = target_file.read_text(encoding="utf-8", errors="replace")
                snapshots = SuiteSnapshots(fair_archive)
                journal = store.path_for(runs_dir, method, mi, ".relay.json")
                store.require(not journal.exists(), "an earlier relay attempt exists; use a new run directory")
                with relay(guard, model, provider(base_url, api_key), snapshots, journal) as (port, ticket):
                    if method == "B6_deepseek_harness":
                        code, meta = run_B6_deepseek_harness(
                            src, mi, mod_info["docker_image"], ticket, timeout_sec=agent_timeout,
                            relay_port=port, relay_model=model, snapshots=snapshots)
                        meta["timeout_sec_budget"] = agent_timeout
                    else:
                        code, meta = run_B5_swe_agent(src, mi, mod_info["swe_docker_image"],
                                                     f"http://127.0.0.1:{port}/v1", ticket, model,
                                                     timeout_sec=agent_timeout, snapshots=snapshots)
                        meta["timeout_sec_budget"] = agent_timeout
                filtered = None
                charged = [e for e in guard.events if e["status"] == "charged"]
                meta.update(api_calls=len(charged), input_tokens=sum(e["prompt"] for e in charged),
                            output_tokens=sum(e["completion"] for e in charged), total_tokens=guard.used)
            else:
                code, filtered, meta = _invoke()
            if guard:
                meta["budget_audit"] = guard.audit(meta["total_tokens"])
        retry = _generation_outage(code, meta, base_meta)
        if retry and guard:
            raise RuntimeError("budgeted generation incomplete; automatic retry disabled")
        if retry:
            first = meta
            code, filtered, meta = _invoke()
            failed = _generation_outage(code, meta, base_meta)
            meta["token_usage_complete"] = _known_token_usage(meta, base_meta)
            _include_retry_cost(meta, first, base_meta)
            if failed:
                store.atomic_json(store.path_for(runs_dir, method, mi, ".generation_error.json"),
                                  {"status": "incomplete", "method": method, "module_import": mi,
                                   "freeze_id": freeze_id, "gen_meta": meta})
                raise RuntimeError(f"{method}/{mi}: generation infrastructure failure after retry")
        meta.setdefault("token_usage_complete", _known_token_usage(meta, base_meta))
        meta["infra_retry_count"] = int(retry)
        codes = {method: code or ""}
        if method == "B9_advertest":
            codes = {"B9_advertest_raw": code or "", method: filtered or ""}
        entry = store.checkpoint(runs_dir, method, mi, codes, meta, freeze_id, base_id=base_id)
    # Both B9 suites are durable before either grade starts.
    for arm, suite in entry["codes"].items():
        path = store.path_for(runs_dir, arm, mi, ".py")
        if not path.exists():
            store.atomic_text(path, suite)
    if generation_only:
        return []
    names = set(base_state["base_test_names"]) if base_state is not None else None
    raw_mutants = [asdict(item) for item in frozen_mutants]
    recs = [_grade_checkpoint(runs_dir, entry, arm, mod_info, raw_mutants, names)
            for arm in store.arms(method)]

    for r in recs:
        _print_done_line(r)
    return recs


# ---------------------------------------------------------------------------
# Statistical Helpers (Wilcoxon, Holm, BH-FDR, Paired Bootstrap CI, Exact McNemar)
# ---------------------------------------------------------------------------

def _wilcoxon_p(x: list[float], y: list[float]) -> float:
    """Exact two-sided signed-rank test, with zeros dropped and ties averaged."""
    diffs = [round(a - b, 12) for a, b in zip(x, y, strict=True)]
    ranked = sorted((abs(d), d > 0) for d in diffs if d)
    counts = Counter({0: 1})
    pos = total = i = 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and ranked[i][0] == ranked[j][0]:
            j += 1
        rank2 = i + 1 + j
        for _, positive in ranked[i:j]:
            counts.update({k + rank2: v for k, v in counts.items()})
            total += rank2
            if positive:
                pos += rank2
        i = j
    tail = sum(n for k, n in counts.items() if k <= min(pos, total - pos))
    return min(1.0, 2 * tail / (1 << len(ranked)))


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial p = 2 * sum_{i=0..k} C(n, i) * 0.5^n
    num = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2 * num) / (1 << n))


def _paired_bootstrap_ci(x: list[float], y: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float | None, float | None, float | None]:
    diffs = [a - b for a, b in zip(x, y, strict=True)]
    n = len(diffs)
    if n == 0:
        return None, None, None
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return round(mean_d, 2), round(lo, 2), round(hi, 2)


def _holm_adjust(p_items: list[tuple[str, float]]) -> dict[str, float]:
    m_n = len(p_items)
    if m_n == 0:
        return {}
    ordered = sorted(p_items, key=lambda kv: kv[1])
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(ordered):
        running_max = max(running_max, min(1.0, p * (m_n - idx)))
        out[k] = running_max
    return out


def _bh_fdr_adjust(p_items: list[tuple[str, float]]) -> dict[str, float]:
    m_n = len(p_items)
    if m_n == 0:
        return {}
    ordered = sorted(p_items, key=lambda kv: kv[1])
    qs = [0.0] * m_n
    running_min = 1.0
    for idx in range(m_n - 1, -1, -1):
        val = min(1.0, ordered[idx][1] * m_n / (idx + 1))
        running_min = min(running_min, val)
        qs[idx] = running_min
    return {ordered[i][0]: qs[i] for i in range(m_n)}


def _collect_env_lock(generated_at: str, model_label: str) -> dict[str, Any]:
    docker_tags = [
        "sweagent-qrb/classical:latest",
        "sweagent-qrb/qiskit:latest",
        "sweagent-qrb/qutip:latest",
        "sweagent-qrb/pennylane:latest",
        "sweagent-qrb/cirq:latest",
    ]
    docker_info: dict[str, Any] = {}
    for tag in docker_tags:
        try:
            raw_d = subprocess.check_output(
                ["docker", "image", "inspect", tag, "--format", "{{.Id}}|{{.Created}}"],
                timeout=25, text=True, stderr=subprocess.DEVNULL,
            ).strip()
            parts = raw_d.split("|", 1)
            docker_info[tag] = {"image_id": parts[0], "created": parts[1] if len(parts) > 1 else ""}
        except Exception as exc:
            docker_info[tag] = {"image_id": "unavailable", "error": str(exc)[:120]}

    venvs: dict[str, str] = {}
    for fw, py_p, dist_name in [
        ("qiskit", ROOT / ".venv-quantum" / "Scripts" / "python.exe", "qiskit"),
        ("qutip", ROOT / ".venv-qutip" / "Scripts" / "python.exe", "qutip"),
        ("pennylane", ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe", "pennylane"),
        ("cirq", ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe", "cirq-core"),
    ]:
        if py_p.exists():
            try:
                venvs[fw] = subprocess.check_output(
                    [str(py_p), "-c", f"import sys, importlib.metadata as m; print(sys.version.split()[0], m.version('{dist_name}'))"],
                    timeout=10, text=True,
                ).strip()
            except Exception as exc:
                venvs[fw] = f"error: {exc}"
    return {
        "generated_at": generated_at,
        "host_python": sys.version.split()[0],
        "llm_backbone": model_label,
        "venvs": venvs,
        "docker_images": docker_info,
    }


def _freeze_inputs(exp2_dir, model, base_budget, p3_budget, agent_timeout, endpoint_hash):
    files = {name: sha256_file(exp2_dir / name) for name in ("exp2_manifest.json", "exp2_frozen_mutants.json")}
    builder = exp2_dir / "FREEZE_SHA256.json"
    if builder.exists():
        expected = store.read_json(builder)
        builder_files = ["quantum_mutator.py"]
        for cand_b in ("build_exp2_hard_bench.py", "build_exp2_unseen20_v2.py"):
            if cand_b in expected:
                builder_files.append(cand_b)
        if len(builder_files) == 1:
            builder_files.append("build_exp2_hard_bench.py")
        for name in builder_files:
            files[name] = sha256_file(BENCH_DIR / name)
        store.require(all(expected.get(k) == v for k, v in files.items()), "builder freeze checksum mismatch")
        files[builder.name] = sha256_file(builder)
    for name in (
        "run_exp2_eval", "exp2_run_store", "exp2_grading", "run_exp1_v3_baselines",
        "run_g1_g2_g3_pilot", "run_L4_qtestweaver", "run_phase3_baselines",
        "equiv_fp_eval", "fair_harness", "faithful_baselines", "quantum_mutator", "sandbox_runner",
        "qsemcov", "quprobe_final", "quprobe_v5", "quprobe_diag_v2", "get_conditional_line",
        "utils.codetransform", "utils.codetransform.slicing", "utils.codetransform.utils1",
    ):
        path = Path(__file__) if name == "run_exp2_eval" else Path(sys.modules[name].__file__)
        files[name + ".py"] = sha256_file(path)
    transforms_dir = Path(sys.modules["utils.codetransform"].__file__).parent
    for source in sorted(transforms_dir.glob("*.py")):
        files["TestWeaver/codetransform/" + source.name] = sha256_file(source)
    files["sweagent_testgen.yaml"] = sha256_file(BENCH_DIR / "sweagent_testgen.yaml")
    pools = store.read_json(exp2_dir / "exp2_frozen_mutants.json")
    modules = {}
    for mod in store.read_json(exp2_dir / "exp2_manifest.json")["quantum_modules"]:
        mi = mod["module_import"]
        if "standalone_phase_scopes" in mod or "standalone_phase_apis" in mod:
            files["full_suite_gate.py"] = sha256_file(BENCH_DIR / "full_suite_gate.py")
        files["target/" + mi] = sha256_file(Path(mod["module_path"]))
        modules[mi] = store.digest([mod, pools[mi]])
        if mod.get("dev_interior_focus"):
            files["interior_focus.py"] = sha256_file(BENCH_DIR / "interior_focus.py")
        if mod.get("dev_batch_probe"):
            files["batch_oracle.py"] = sha256_file(BENCH_DIR / "batch_oracle.py")
        if mod.get("dev_diagnostic_focus") or mod.get("dev_exception_focus"):
            files["exception_focus.py"] = sha256_file(BENCH_DIR / "exception_focus.py")
        if "dev_token_limit" in mod:
            files["token_guard.py"] = sha256_file(BENCH_DIR / "token_guard.py")
            files["deepseek_meter.py"] = sha256_file(BENCH_DIR / "deepseek_meter.py")
            files["agent_relay.py"] = sha256_file(BENCH_DIR / "agent_relay.py")
            files["swe_launch.py"] = sha256_file(BENCH_DIR / "swe_launch.py")
            for name in ("sweagent_testgen.yaml", "dsh_csu_deepseek.patch.yml"):
                files[name] = sha256_file(BENCH_DIR / name)
    return dict(schema=store.SCHEMA, files=files, module_inputs=modules, model=model, base_budget_calls=base_budget,
                p3_budget_calls=p3_budget, agent_timeout=agent_timeout, endpoint_sha256=endpoint_hash,
                shared_toolbox_sha256=sha256_str(SHARED_QUANTUM_TOOLBOX), seed=42)


def write_pre_run_freeze(exp2_dir, runs_dir, model, base_budget, p3_budget, agent_timeout=1800,
                         *, endpoint_hash=None, create=True):
    path = runs_dir / store.FREEZE
    prior = store.read_json(path) if path.exists() else None
    if prior is not None and endpoint_hash is None:
        endpoint_hash = prior.get("endpoint_sha256")
    receipt = _freeze_inputs(exp2_dir, model, base_budget, p3_budget, agent_timeout, endpoint_hash)
    if prior is None:
        store.require(create, "missing pre-run freeze")
        receipt["environment"] = _collect_env_lock(datetime.now().isoformat(timespec="seconds"), model)
    else:
        receipt["environment"] = prior.get("environment")
    receipt["freeze_id"] = store.digest(receipt)
    if prior is not None:
        store.require({k: v for k, v in prior.items() if k != "created_at"} == receipt,
                      "run freeze mismatch (code, target, dataset or configuration); use a separate runs directory")
        return prior
    store.require(create, "missing pre-run freeze")
    receipt["created_at"] = datetime.now().isoformat(timespec="seconds")
    store.atomic_json(path, receipt)
    return receipt


def _load_completed(runs_dir, method, mod, mutants, freeze_id):
    mi = mod["module_import"]
    base_id = None
    if method in BASE_DEPENDENT_ARMS and method != "BASE":
        base = _load_completed(runs_dir, "BASE", mod, mutants, freeze_id)["BASE"]
        base_id = base["generation_sha256"]
    entry = store.load_checkpoint(runs_dir, method, mi, freeze_id, base_id)
    completed = {}
    for arm in store.arms(method):
        rec = store.read_json(store.path_for(runs_dir, arm, mi, ".json"))
        store.validate_record(rec, entry, arm, mod, mutants, CONFIRMED_TRANSFORMS)
        store.require(store.file_hash(store.path_for(runs_dir, arm, mi, ".py")) == rec["suite_sha256"],
                      f"{arm}/{mi}: saved suite checksum mismatch")
        completed[arm] = rec
    return completed


# ---------------------------------------------------------------------------
# Comprehensive 0-API Top-Venue Report & Reproducibility Bundle Generator
# ---------------------------------------------------------------------------

def generate_exp2_report(
    exp2_dir: Path,
    runs_dir: Path,
    out_dir: Path,
    selected_mods: list[dict[str, Any]],
    model_label: str = "DeepSeek",
    write_final_seal: bool = True,
    *, methods=None, base_budget=8, p3_budget=4, agent_timeout=1800, task_errors=(),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / store.FINAL).unlink(missing_ok=True)
    generated_at = datetime.now().isoformat(timespec="seconds")
    methods = list(RQ2_ABLATIONS if methods is None else methods)
    store.require(methods and len(methods) == len(set(methods)) and set(methods) <= set(RQ1_FULL_METHODS),
                  "invalid report method selection")
    freeze = (write_pre_run_freeze(exp2_dir, runs_dir, model_label, base_budget, p3_budget,
                                   agent_timeout, create=False) if (runs_dir / store.FREEZE).exists() else None)
    raw_muts_map = store.read_json(exp2_dir / "exp2_frozen_mutants.json")
    manifest_mods = {m["module_import"]: m for m in store.read_json(exp2_dir / "exp2_manifest.json")["quantum_modules"]}
    store.require(all(m == manifest_mods.get(m["module_import"]) for m in selected_mods)
                  and len({m["module_import"] for m in selected_mods}) == len(selected_mods),
                  "report module selection differs from manifest")
    mut_meta: dict[tuple[str, str], dict[str, Any]] = {}
    for m in selected_mods:
        mi = m["module_import"]
        for mt in raw_muts_map.get(mi, []):
            mut_meta[(mi, mt["mutant_id"])] = mt

    discovered = [a for a in REPORT_METHOD_ORDER if any(a in store.arms(method) for method in methods)]
    records_by_method = {arm: {} for arm in discovered}
    provenance_rows = []
    kill_map = {arm: {} for arm in discovered}
    missing = []
    for method in methods:
        for mod in selected_mods:
            mi = mod["module_import"]
            try:
                store.require(freeze is not None, "missing pre-run freeze")
                records = _load_completed(runs_dir, method, mod, raw_muts_map[mi], freeze["freeze_id"])
            except (OSError, ValueError, TypeError, KeyError) as exc:
                reason = str(exc) if isinstance(exc, (store.InvalidCache, FileNotFoundError)) else type(exc).__name__
                missing.append({"method": method, "module_import": mi, "reason": reason})
                continue
            for arm, rec in records.items():
                records_by_method[arm][mi] = rec

    for bn in discovered:
        for m in selected_mods:
            mi = m["module_import"]
            rec = records_by_method[bn].get(mi)
            if rec is None:
                continue
            po_details = rec["passing_only_mutation_details"]
            for d in po_details:
                kill_map[bn][(mi, d["mutant_id"])] = bool(d.get("killed"))
            sb = rec.get("sandbox") or {}
            po_sb = rec.get("passing_only_sandbox", sb)
            po_mu = rec.get("passing_only_mutation", rec.get("mutation") or {})
            gm = rec.get("gen_meta") or {}
            eq = rec.get("equiv_fp") or {}
            p3e = rec.get("p3_equiv_fp") or {}
            provenance_rows.append({
                "method": bn,
                "record_sha256": store.file_hash(store.path_for(runs_dir, bn, mi, ".json")),
                "suite_sha256": rec["suite_sha256"],
                "generation_sha256": rec["generation_sha256"],
                "framework": m["framework"],
                "module_import": mi,
                "exec_lines": m["exec_lines"],
                "branch_headers": m["branch_headers"],
                "verdict": sb.get("verdict"),
                "po_lcov": po_sb.get("valid_line_coverage_pct"),
                "po_bcov": po_sb.get("valid_branch_coverage_pct"),
                "po_mut": po_mu.get("fixed_mutation_score_pct"),
                "po_cls_mut": po_mu.get("fixed_classical_mutation_score_pct"),
                "po_qmut": po_mu.get("fixed_quantum_mutation_score_pct"),
                "po_cond": po_mu.get("cond_mutation_score_pct"),
                "equiv_status": eq.get("reason", "evaluated"),
                "equiv_fp": eq["total_false_positives"],
                "equiv_trig": eq.get("total_triggered_checks", 0),
                "p3_equiv_fp": p3e.get("p3_total_fp", 0),
                "p3_equiv_trig": p3e.get("p3_total_triggered", 0),
                "input_tokens": int(gm.get("input_tokens") or 0),
                "output_tokens": int(gm.get("output_tokens") or 0),
                "total_tokens": int(gm.get("total_tokens") or 0),
                "token_usage_complete": gm.get("token_usage_complete", bool(gm.get("total_tokens"))),
                "p3_tokens": int(gm.get("p3_tokens") or 0),
                "diag_probe_wall_sec": float(gm.get("diag_probe_wall_sec") or 0.0),
                "gen_wall_sec": float(gm.get("gen_wall_sec") or 0.0),
                "llm_error_count": int(gm.get("llm_error_count") or 0),
            })

    complete = bool(selected_mods) and not missing and not task_errors
    summary: dict[str, Any] = {
        "status": "complete" if complete else "incomplete",
        "planned_methods": methods, "planned_modules": [m["module_import"] for m in selected_mods],
        "missing_pairs": missing, "task_errors": list(task_errors),
        "freeze_id": freeze["freeze_id"] if freeze else None,
        "generated_at": generated_at,
        "model": model_label,
        "n_modules": len(selected_mods),
        "total_frozen_mutants": len(mut_meta),
        "total_quantum_mutants": sum(1 for v in mut_meta.values() if v.get("family") == "QUANTUM"),
        "methods": {},
        "paired_vs_quprobe_v5": {},
        "paired_vs_qsemcov": {},
        "within_quantum_gap": {},
        "operator_breakdown": {},
        "equiv_fp_breakdown": {},
        "equiv_mutant_sensitivity": {},
        "framework_breakdown": {},
        "quprobe_v5_telemetry": {},
        "qsemcov_telemetry": {},
    }

    md: list[str] = [
        f"# Experiment 2 — Hard-Tier Quantum Evaluation Report (`{model_label}`)",
        "",
        f"- **Generated**: `{generated_at}` | **Modules**: `{len(selected_mods)}` | **Status**: {summary['status']} ({len(missing)} missing or invalid pairs)",
        f"- **Frozen Mutant Pool**: `{summary['total_frozen_mutants']}` total (`{summary['total_quantum_mutants']}` `QTM_*` quantum + `{summary['total_frozen_mutants'] - summary['total_quantum_mutants']}` `CLS_*` classical), generated with Bug #2-fixed `quantum_mutator.py`",
        "- **Grading Protocol**: Bug #1 v2 expression-line conditional coverage (`raw_executed_lines` + AST span), 3x isolated rerun (`Suite 3/3`), Passing-Only (`PO-*`), AND Independent Semantic-Equivalence False-Positive Rate (`Equiv-FP%` with disjoint angles `0.91` / `0.77,-1.11` + unseen `EQ_CIRCUIT_TRANSPILE_REWRITE`).",
        "",
        "## Table 1: Overall Main Results (RQ1 & RQ2 Ablation Ladder)",
        "",
        "| Method | n | Suite 3/3 | PO-LCov / BCov | **PO-Mut Micro (Macro)** | **PO-QMut Micro (Macro)** | **PO-Cond (Cond-QTM)** | All-EqFP | P3-EqFP | Unseen Transpile-FP | Avg Tok (P3 Tok) | Diag(s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def pct(value):
        return "N/A" if value is None else f"{value:.1f}%"

    def macro(records, metric, denominator):
        rows = [r["passing_only_mutation"][metric] for r in records if r["passing_only_mutation"][denominator]]
        return round(sum(rows) / len(rows), 2) if rows else None

    def rate(k, n, digits=2):
        return round(100 * k / n, digits) if n else None

    for bn in discovered:
        recs = list(records_by_method[bn].values())
        if not recs:
            continue
        n = len(recs)
        s3 = 100.0 * sum(1 for r in recs if r["sandbox"]["verdict"] == "VALID_PASS") / n
        lc = sum(r["passing_only_sandbox"]["valid_line_coverage_pct"] for r in recs) / n
        bc = sum(r["passing_only_sandbox"]["valid_branch_coverage_pct"] for r in recs) / n
        pm = macro(recs, "fixed_mutation_score_pct", "total_fixed_mutants")
        pq = macro(recs, "fixed_quantum_mutation_score_pct", "quantum_fixed_mutants")
        pc = macro(recs, "cond_mutation_score_pct", "covered_fixed_mutants")

        kt = sum(int(r["passing_only_mutation"].get("killed_total", 0)) for r in recs)
        tt = sum(int(r["passing_only_mutation"].get("total_fixed_mutants", 0)) for r in recs)
        qk = sum(int(r["passing_only_mutation"].get("quantum_killed", 0)) for r in recs)
        qt = sum(int(r["passing_only_mutation"].get("quantum_fixed_mutants", 0)) for r in recs)

        # Micro Cond-QTM across passing-only details
        q_cov = q_cov_kill = 0
        for r in recs:
            for d in (r["passing_only_mutation_details"]):
                if str(d.get("family", "")).upper() == "QUANTUM" and d.get("is_line_covered"):
                    q_cov += 1
                    if d.get("killed"):
                        q_cov_kill += 1
        micro_cond_qtm = rate(q_cov_kill, q_cov, 1)

        eq_fp = sum(int((r.get("equiv_fp") or {}).get("total_false_positives", 0)) for r in recs)
        eq_tr = sum(int((r.get("equiv_fp") or {}).get("total_triggered_checks", 0)) for r in recs)
        eq_pct = round(100.0 * eq_fp / eq_tr, 1) if eq_tr > 0 else None

        p3_fp = sum(int((r.get("p3_equiv_fp") or {}).get("p3_total_fp", 0)) for r in recs)
        p3_tr = sum(int((r.get("p3_equiv_fp") or {}).get("p3_total_triggered", 0)) for r in recs)
        p3_pct = round(100.0 * p3_fp / p3_tr, 1) if p3_tr > 0 else None

        tr_fp = sum(int(((r.get("equiv_fp") or {}).get("per_transform") or {}).get("EQ_CIRCUIT_TRANSPILE_REWRITE", {}).get("false_positive_tests", 0)) for r in recs)
        tr_tr = sum(int(((r.get("equiv_fp") or {}).get("per_transform") or {}).get("EQ_CIRCUIT_TRANSPILE_REWRITE", {}).get("triggered_tests", 0)) for r in recs)
        tr_pct = round(100.0 * tr_fp / tr_tr, 1) if tr_tr > 0 else None

        tok_k = sum(int((r.get("gen_meta") or {}).get("total_tokens", 0)) for r in recs) / n / 1000.0
        p3_tok_k = sum(int((r.get("gen_meta") or {}).get("p3_tokens", 0)) for r in recs) / n / 1000.0
        diag_s = sum(float((r.get("gen_meta") or {}).get("diag_probe_wall_sec", 0.0)) for r in recs) / n

        eq_s = f"{eq_fp}/{eq_tr} ({eq_pct:.1f}%)" if eq_pct is not None else "N/A"
        p3_s = f"{p3_fp}/{p3_tr} ({p3_pct:.1f}%)" if p3_pct is not None else "N/A"
        tr_s = f"{tr_fp}/{tr_tr} ({tr_pct:.1f}%)" if tr_pct is not None else "N/A"
        cost_complete = all(r["gen_meta"].get("token_usage_complete", bool(r["gen_meta"].get("total_tokens"))) for r in recs)
        tok_s = f"{tok_k:.1f}k ({p3_tok_k:.1f}k)" if p3_tok_k > 0 else f"{tok_k:.1f}k"
        if not cost_complete:
            tok_s = f"unavailable (known ≥{tok_k:.1f}k)"

        mut_micro = rate(kt, tt)
        qmut_micro = rate(qk, qt)
        m_row = {
            "n": n, "suite3_pct": round(s3, 2),
            "po_lcov": round(lc, 2), "po_bcov": round(bc, 2),
            "po_mut_macro": pm, "po_mut_micro": mut_micro, "killed_total": kt, "total_mutants": tt,
            "po_qmut_macro": pq, "po_qmut_micro": qmut_micro, "qtm_killed": qk, "qtm_total": qt,
            "po_cond_macro": pc, "micro_cond_qtm": micro_cond_qtm, "qtm_covered": q_cov, "qtm_covered_killed": q_cov_kill,
            "all_equiv_fp": eq_fp, "all_equiv_trig": eq_tr, "all_equiv_fp_pct": eq_pct,
            "p3_equiv_fp": p3_fp, "p3_equiv_trig": p3_tr, "p3_equiv_fp_pct": p3_pct,
            "unseen_transpile_fp": tr_fp, "unseen_transpile_trig": tr_tr, "unseen_transpile_fp_pct": tr_pct,
            "avg_tokens_k": round(tok_k, 1) if cost_complete else None, "avg_known_tokens_k": round(tok_k, 1),
            "avg_p3_tokens_k": round(p3_tok_k, 1) if cost_complete else None, "avg_diag_sec": round(diag_s, 1),
        }
        summary["methods"][bn] = m_row
        # Pull directly from `m_row` so Markdown Table 1 Micro/Macro percentages NEVER diverge from JSON!
        md.append(
            f"| `{bn}` | {n} | {s3:.1f}% | {lc:.1f}% / {bc:.1f}% | "
            f"**{pct(m_row['po_mut_micro'])}** ({kt}/{tt}; macro {pct(m_row['po_mut_macro'])}) | "
            f"**{pct(m_row['po_qmut_micro'])}** ({qk}/{qt}; macro {pct(m_row['po_qmut_macro'])}) | "
            f"{pct(pc)} ({pct(micro_cond_qtm)}) | "
            f"{eq_s} | {p3_s} | {tr_s} | {tok_s} | {diag_s:.1f}s |"
        )
    md.append("")

    # Table 2: Paired Statistical Comparisons (QSemCov_Full and/or QuProbe_v5 vs all other methods)
    def _emit_paired_table(primary_arm: str, summary_key: str, heading: str) -> None:
        if primary_arm not in records_by_method or not records_by_method[primary_arm]:
            return
        md.append(heading)
        md.append("")
        md.append(f"| Comparator | Shared n | ΔPO-QMut [95% Boot CI] | Wilc p (Holm / BH-FDR) | ΔPO-Mut [95% Boot CI] | McNemar Total (only_{primary_arm} : only_other, p) | McNemar QTM (only_{primary_arm} : only_other, p) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        raw_p_q: list[tuple[str, float]] = []
        comp_rows: list[dict[str, Any]] = []
        p_recs = records_by_method[primary_arm]
        for bn in discovered:
            if bn == primary_arm:
                continue
            shared_mods = [m["module_import"] for m in selected_mods if m["module_import"] in p_recs and m["module_import"] in records_by_method[bn]]
            if not shared_mods:
                continue
            def paired_scores(key, denom):
                pairs = [(p_recs[mi]["passing_only_mutation"], records_by_method[bn][mi]["passing_only_mutation"])
                         for mi in shared_mods]
                values = [(a[key], b[key]) for a, b in pairs if a[denom] and b[denom]
                          and a[key] is not None and b[key] is not None]
                return [a for a, _ in values], [b for _, b in values]
            x_q, y_q = paired_scores("fixed_quantum_mutation_score_pct", "quantum_fixed_mutants")
            x_m, y_m = paired_scores("fixed_mutation_score_pct", "total_fixed_mutants")
            dq, lo_q, hi_q = _paired_bootstrap_ci(x_q, y_q)
            dm, lo_m, hi_m = _paired_bootstrap_ci(x_m, y_m)
            pq_val = _wilcoxon_p(x_q, y_q) if x_q else None
            if pq_val is not None:
                raw_p_q.append((bn, pq_val))

            shared_k = sorted(set(kill_map[primary_arm].keys()) & set(kill_map[bn].keys()))
            o1_all = sum(1 for k in shared_k if kill_map[primary_arm][k] and not kill_map[bn][k])
            o2_all = sum(1 for k in shared_k if not kill_map[primary_arm][k] and kill_map[bn][k])
            pm_all = _exact_mcnemar_p(o1_all, o2_all) if shared_k else None

            q_k = [k for k in shared_k if mut_meta.get(k, {}).get("family") == "QUANTUM"]
            o1_q = sum(1 for k in q_k if kill_map[primary_arm][k] and not kill_map[bn][k])
            o2_q = sum(1 for k in q_k if not kill_map[primary_arm][k] and kill_map[bn][k])
            pm_q = _exact_mcnemar_p(o1_q, o2_q) if q_k else None

            comp_rows.append({
                "bn": bn, "n": len(shared_mods), "n_quantum_pairs": len(x_q), "n_mutation_pairs": len(x_m),
                "n_matched_mutants": len(shared_k), "n_matched_quantum_mutants": len(q_k),
                "dq": dq, "lo_q": lo_q, "hi_q": hi_q, "p_wilc_q": pq_val,
                "dm": dm, "lo_m": lo_m, "hi_m": hi_m,
                "mc_all": (o1_all, o2_all, pm_all), "mc_qtm": (o1_q, o2_q, pm_q),
            })

        holm_q = _holm_adjust(raw_p_q)
        bh_q = _bh_fdr_adjust(raw_p_q)
        for cr in comp_rows:
            bn = cr["bn"]
            cr["p_holm_q"] = holm_q.get(bn)
            cr["q_bh_q"] = bh_q.get(bn)
            summary[summary_key][bn] = cr
            o1a, o2a, pma = cr["mc_all"]
            o1q, o2q, pmq = cr["mc_qtm"]
            def delta(value, lo, hi):
                return "N/A" if value is None else f"{value:+.1f}pp [{lo:+.1f}, {hi:+.1f}]"
            def probability(p):
                return "N/A" if p is None else f"{p:.4g}"
            md.append(
                f"| `{bn}` | {cr['n']} (Q={cr['n_quantum_pairs']}) | {delta(cr['dq'], cr['lo_q'], cr['hi_q'])} | "
                f"{probability(cr['p_wilc_q'])} ({probability(cr['p_holm_q'])} / {probability(cr['q_bh_q'])}) | "
                f"{delta(cr['dm'], cr['lo_m'], cr['hi_m'])} | "
                f"{o1a}:{o2a} (p={probability(pma)}) | {o1q}:{o2q} (p={probability(pmq)}) |"
            )
        md.append("")

    _emit_paired_table("QSemCov_Full", "paired_vs_qsemcov", "## Table 2: Paired Statistical Comparisons (`QSemCov_Full` vs Every Competitor)")
    _emit_paired_table("QuProbe_v5", "paired_vs_quprobe_v5", "## Table 2b: Paired Statistical Comparisons (`QuProbe_v5` vs Every Competitor)" if "QSemCov_Full" in records_by_method and records_by_method["QSemCov_Full"] else "## Table 2: Paired Statistical Comparisons (`QuProbe_v5` vs Every Competitor)")

    # Table 3: Within-Quantum CLS vs QTM Gap Closing
    md.append("## Table 3: Within-Quantum `CLS` vs `QTM_*` Gap Closing")
    md.append("")
    md.append("| Method | Pooled `CLS` Kill | Pooled `QTM_*` Kill | **Within-Quantum Gap (`CLS − QTM`)** |")
    md.append("| :--- | :---: | :---: | :---: |")
    for bn in discovered:
        km = kill_map.get(bn) or {}
        if not km:
            continue
        cls_keys = [k for k in km if mut_meta.get(k, {}).get("family") != "QUANTUM"]
        qtm_keys = [k for k in km if mut_meta.get(k, {}).get("family") == "QUANTUM"]
        ck = sum(1 for k in cls_keys if km[k])
        qk = sum(1 for k in qtm_keys if km[k])
        cp = rate(ck, len(cls_keys))
        qp = rate(qk, len(qtm_keys))
        gap = round(100 * ck / len(cls_keys) - 100 * qk / len(qtm_keys), 2) if cls_keys and qtm_keys else None
        summary["within_quantum_gap"][bn] = {
            "cls_killed": ck, "cls_total": len(cls_keys), "cls_pct": cp,
            "qtm_killed": qk, "qtm_total": len(qtm_keys), "qtm_pct": qp,
            "gap_pp": gap,
        }
        gap_s = "N/A" if gap is None else f"{gap:+.1f}pp"
        md.append(f"| `{bn}` | {ck}/{len(cls_keys)} ({pct(cp)}) | {qk}/{len(qtm_keys)} ({pct(qp)}) | **{gap_s}** |")
    md.append("")

    # Table 4: Per-Operator Breakdown (QTM_*)
    qtm_ops = sorted({str(v.get("operator", "")) for v in mut_meta.values() if v.get("family") == "QUANTUM"})
    if qtm_ops and discovered:
        md.append("## Table 4: Per-Quantum-Operator Kill Breakdown")
        md.append("")
        md.append("| Method | " + " | ".join(f"`{op}`" for op in qtm_ops) + " |")
        md.append("| :--- | " + " | ".join(":---:" for _ in qtm_ops) + " |")
        for bn in discovered:
            km = kill_map.get(bn) or {}
            if not km:
                continue
            cells = []
            op_rec = {}
            for op in qtm_ops:
                oks = [k for k in km if mut_meta.get(k, {}).get("operator") == op]
                ok_k = sum(1 for k in oks if km[k])
                op_rec[op] = {"killed": ok_k, "total": len(oks), "pct": rate(ok_k, len(oks), 1)}
                cells.append(f"{ok_k}/{len(oks)} ({pct(op_rec[op]['pct'])})")
            summary["operator_breakdown"][bn] = op_rec
            md.append(f"| `{bn}` | " + " | ".join(cells) + " |")
        md.append("")

    # Table 5: Documented-Contract Equiv-FP Breakdown (Triggered Modules / Checks / Confirmed FPs + Uncertain Stratum)
    eq_names = [
        "EQ_PURE_STATE_GLOBAL_PHASE",
        "EQ_EIGENSPACE_SUBSPACE_ROTATION",
        "EQ_CIRCUIT_GLOBAL_PHASE",
        "EQ_KRAUS_UNITARY_MIX",
        "EQ_CIRCUIT_TRANSPILE_REWRITE",
    ]
    if discovered:
        md.append("## Table 5: Documented-Contract Equivalence Breakdown (`FP/Checks (TrigMods)` + Separate `CONTRACT_UNCERTAIN`)")
        md.append("")
        md.append("| Method | Gauge-Free State (`0.91`) | Degenerate Eigenspace `U(m)` | Circuit Phase (`0.91`) | Kraus Mix (`0.77,-1.11`) | **Unseen Transpile Rewrite** | `CONTRACT_UNCERTAIN` *(Disputed, Non-FP)* |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for bn in discovered:
            recs = list(records_by_method[bn].values())
            if not recs:
                continue
            cells = []
            er_m = {}
            for en in eq_names:
                fp_n = sum(int(((r.get("equiv_fp") or {}).get("per_transform") or {}).get(en, {}).get("false_positive_tests", 0)) for r in recs)
                tr_n = sum(int(((r.get("equiv_fp") or {}).get("per_transform") or {}).get(en, {}).get("triggered_tests", 0)) for r in recs)
                tr_mods = sum(1 for r in recs if int(((r.get("equiv_fp") or {}).get("per_transform") or {}).get(en, {}).get("triggered_tests", 0)) > 0)
                eq_rate = rate(fp_n, tr_n, 1)
                er_m[en] = {"fp": fp_n, "trig": tr_n, "trig_mods": tr_mods, "pct": eq_rate}
                cells.append(f"{fp_n}/{tr_n} ({eq_rate:.1f}%, m={tr_mods})" if eq_rate is not None else "0/0 (m=0)")
            u_fp = sum(int(((r.get("equiv_fp") or {}).get("uncertain_contract_audit") or {}).get("false_positive_tests", 0)) for r in recs)
            u_tr = sum(int(((r.get("equiv_fp") or {}).get("uncertain_contract_audit") or {}).get("triggered_tests", 0)) for r in recs)
            u_mods = sum(1 for r in recs if int(((r.get("equiv_fp") or {}).get("uncertain_contract_audit") or {}).get("triggered_tests", 0)) > 0)
            er_m["CONTRACT_UNCERTAIN"] = {"failed": u_fp, "trig": u_tr, "trig_mods": u_mods}
            cells.append(f"{u_fp}/{u_tr} (m={u_mods})")
            summary["equiv_fp_breakdown"][bn] = er_m
            md.append(f"| `{bn}` | " + " | ".join(cells) + " |")
        md.append("")

    # Table 6: Equivalent-Mutant Sensitivity (Excluding Reviewed Tags & Provably-Killable Union)
    flagged_tags = {"HERMITIAN_CONTRACT_REVIEW", "SUB_EPSILON_REVIEW"}
    union_killed = {k for k in mut_meta if any(kill_map.get(bn, {}).get(k, False) for bn in discovered)}
    clean_qtm_keys = [k for k, v in mut_meta.items() if v.get("family") == "QUANTUM" and str(v.get("equiv_risk") or "") not in flagged_tags]
    killable_qtm_keys = [k for k, v in mut_meta.items() if v.get("family") == "QUANTUM" and k in union_killed]
    if discovered:
        md.append("## Table 6: Equivalent-Mutant Sensitivity Analysis")
        md.append("")
        md.append(
            f"- Clean non-flagged `QTM_*` (excluding `HERMITIAN_CONTRACT_REVIEW`/`SUB_EPSILON_REVIEW`): **`{len(clean_qtm_keys)}/{summary['total_quantum_mutants']}`** | "
            f"Provably-killable union `QTM_*` (`>=1` method killed): **`{len(killable_qtm_keys)}/{summary['total_quantum_mutants']}`**"
        )
        md.append("")
        md.append("| Method | Full `QTM_*` | Clean Non-Flagged `QTM_*` | Provably-Killable Union `QTM_*` |")
        md.append("| :--- | :---: | :---: | :---: |")
        for bn in discovered:
            km = kill_map.get(bn) or {}
            if not km:
                continue
            fq = [k for k in km if mut_meta.get(k, {}).get("family") == "QUANTUM"]
            cq = [k for k in clean_qtm_keys if k in km]
            kq = [k for k in killable_qtm_keys if k in km]
            s_fq = sum(1 for k in fq if km[k])
            s_cq = sum(1 for k in cq if km[k])
            s_kq = sum(1 for k in kq if km[k])
            summary["equiv_mutant_sensitivity"][bn] = {
                "full_qtm_pct": rate(s_fq, len(fq), 1),
                "clean_qtm_pct": rate(s_cq, len(cq), 1),
                "killable_qtm_pct": rate(s_kq, len(kq), 1),
            }
            md.append(
                f"| `{bn}` | {s_fq}/{len(fq)} ({pct(rate(s_fq, len(fq)))}) | "
                f"{s_cq}/{len(cq)} ({pct(rate(s_cq, len(cq)))}) | "
                f"{s_kq}/{len(kq)} ({pct(rate(s_kq, len(kq)))}) |"
            )
        md.append("")

    # Table 7: Per-Framework Breakdown (PO-Mut / PO-QMut)
    if discovered:
        md.append("## Table 7: Per-Framework Breakdown (`PO-Mut / PO-QMut`)")
        md.append("")
        frameworks = list(dict.fromkeys(m["framework"] for m in selected_mods))
        md.append("| Method | " + " | ".join(frameworks) + " |")
        md.append("| :--- | " + " | ".join(":---:" for _ in frameworks) + " |")
        for bn in discovered:
            cells = []
            fw_d = {}
            for fw in frameworks:
                fmods = [m["module_import"] for m in selected_mods if m["framework"] == fw]
                frecs = [records_by_method[bn][mi] for mi in fmods if mi in records_by_method[bn]]
                if frecs:
                    pm_f = macro(frecs, "fixed_mutation_score_pct", "total_fixed_mutants")
                    pq_f = macro(frecs, "fixed_quantum_mutation_score_pct", "quantum_fixed_mutants")
                    fw_d[fw] = {"n": len(frecs), "po_mut": pm_f, "po_qmut": pq_f}
                    cells.append(f"{pct(pm_f)} / {pct(pq_f)} ({len(frecs)})")
                else:
                    cells.append("—")
            summary["framework_breakdown"][bn] = fw_d
            md.append(f"| `{bn}` | " + " | ".join(cells) + " |")
        md.append("")

    # Table 8: QuProbe v5 4-State Probe, Stage 3b Gate Status & Observable Selection Telemetry
    if "QuProbe_v5" in records_by_method and records_by_method["QuProbe_v5"]:
        st_counts: Counter[str] = Counter()
        obs_counts: Counter[str] = Counter()
        gate_status_counts: Counter[str] = Counter()
        tier_counts: Counter[str] = Counter()
        paired_traces: list[dict[str, Any]] = []
        n_incomplete = n_gate_rej = n_rep_tot = n_rep_set_pres = n_rep_cnt_nondec = 0
        for rec in records_by_method["QuProbe_v5"].values():
            gm = rec.get("gen_meta") or {}
            for dl in (gm.get("diag_logs") or []):
                if dl.get("probe_incomplete"):
                    n_incomplete += 1
                for k, v in (dl.get("return_probe_stats") or {}).items():
                    if isinstance(v, (int, float)):
                        st_counts[k] += int(v)
                for fn_k, fn_v in (dl.get("observable_selection_telemetry") or {}).items():
                    if isinstance(fn_v, dict):
                        obs_counts[str(fn_v.get("contract", "UNKNOWN"))] += 1
                        obs_counts[str(fn_v.get("witness_status", "UNKNOWN"))] += 1
                        pc = fn_v.get("paired_fixed_vs_adaptive")
                        if isinstance(pc, dict):
                            paired_traces.append({"fn": fn_k, **pc})
            for rl in (gm.get("round_logs") or []):
                n_gate_rej += len(rl.get("equiv_gate_rejected") or [])
                if rl.get("equiv_gate_status"):
                    gate_status_counts[str(rl["equiv_gate_status"])] += 1
                sp = rl.get("repair_cov_set_preserved", rl.get("repair_cov_preserved"))
                cn = rl.get("repair_cov_count_nondecreasing", rl.get("repair_cov_preserved"))
                if sp is not None:
                    n_rep_tot += 1
                    if sp:
                        n_rep_set_pres += 1
                    if cn:
                        n_rep_cnt_nondec += 1
                for ws in (rl.get("witness_survived_after") or []):
                    for tr in (ws.get("invariance_tiers") or []):
                        if tr:
                            tier_counts[str(tr)] += 1
        summary["quprobe_v5_telemetry"] = {
            "probe_incomplete_rounds": n_incomplete,
            "stage3b_equiv_gate_rejected_tests": n_gate_rej,
            "stage3b_gate_status_counts": dict(gate_status_counts),
            "repair_cov_set_preserved": f"{n_rep_set_pres}/{n_rep_tot}",
            "repair_cov_count_nondecreasing": f"{n_rep_cnt_nondec}/{n_rep_tot}",
            "invariance_tier_counts": dict(tier_counts),
            "return_probe_4state_totals": dict(st_counts),
            "observable_selection_totals": dict(obs_counts),
        }
        md.append("## Table 8: `QuProbe_v5` 4-State Probe, Stage 3b Gate Status & Observable Selection Telemetry")
        md.append("")
        md.append(
            f"- `probe_incomplete` rounds: `{n_incomplete}` | Stage 3b gate status counts: `{json.dumps(dict(gate_status_counts))}` | "
            f"Rejected tests routed to repair: `{n_gate_rej}` | Post-repair **exact line-set** preserved: `{n_rep_set_pres}/{n_rep_tot}` "
            f"(total line-count non-decreasing: `{n_rep_cnt_nondec}/{n_rep_tot}`)"
        )
        md.append(f"- Invariance Proof Tiers: `{json.dumps(dict(tier_counts), ensure_ascii=False)}`")
        md.append(f"- 4-State Probe Totals: `{json.dumps(dict(st_counts), ensure_ascii=False)}`")
        md.append(f"- Contract & Witness Status Totals: `{json.dumps(dict(obs_counts), ensure_ascii=False)}`")
        md.append("")

        # Table 9: Strictly Paired Stage-3a vs Static Fixed-Contract Trace Micro-Benchmark
        if paired_traces:
            tot_surv = sum(int(p.get("n_surviving_probes", 0)) for p in paired_traces)
            tot_fix_cov = sum(len(p.get("fixed_covered_probes") or []) for p in paired_traces)
            tot_adp_cov_pre = sum(len(p.get("adaptive_covered_probes_before_stability", p.get("adaptive_covered_probes") or [])) for p in paired_traces)
            tot_adp_cov_post = sum(len(p.get("adaptive_covered_probes_after_stability", p.get("adaptive_covered_probes") or [])) for p in paired_traces)
            mean_fix_checks = sum(int(p.get("fixed_scalar_checks", 0)) for p in paired_traces) / len(paired_traces)
            tot_adp_pre = sum(int(p.get("adaptive_selected_before_stability", p.get("adaptive_scalar_checks", 0))) for p in paired_traces)
            tot_adp_post = sum(int(p.get("adaptive_retained_after_stability", p.get("adaptive_scalar_checks", 0))) for p in paired_traces)
            tot_adp_flaky = sum(int(p.get("adaptive_dropped_flaky", 0)) for p in paired_traces)
            tot_adp_unver = sum(int(p.get("adaptive_unverified_count", 0)) for p in paired_traces)
            mean_adp_pre = tot_adp_pre / len(paired_traces)
            mean_adp_post = tot_adp_post / len(paired_traces)
            tot_pauli = sum(int(p.get("adaptive_local_pauli_count", 0)) for p in paired_traces)
            mean_fix_ms = sum(float(p.get("fixed_eval_ms", 0.0)) for p in paired_traces) / len(paired_traces)
            mean_adp_sel_ms = sum(float(p.get("adaptive_select_ms", 0.0)) for p in paired_traces) / len(paired_traces)
            mean_adp_eval_ms = sum(float(p.get("adaptive_eval_ms", 0.0)) for p in paired_traces) / len(paired_traces)
            max_align_diff = max((float(p.get("orig_alignment_max_diff", 0.0)) for p in paired_traces), default=0.0)
            strictly_cheaper = sum(1 for p in paired_traces if int(p.get("adaptive_scalar_checks", 0)) < int(p.get("fixed_scalar_checks", 0)))
            summary["stage3a_paired_trace_benchmark"] = {
                "n_paired_traces": len(paired_traces),
                "total_surviving_probes": tot_surv,
                "max_orig_alignment_diff": round(max_align_diff, 12),
                "fixed_contract_covered": tot_fix_cov,
                "adaptive_stage3a_covered_before_stability": tot_adp_cov_pre,
                "adaptive_stage3a_covered_after_stability": tot_adp_cov_post,
                "adaptive_stage3a_covered": tot_adp_cov_post,
                "mean_fixed_scalar_checks": round(mean_fix_checks, 2),
                "total_adaptive_selected_before_stability": tot_adp_pre,
                "total_adaptive_retained_after_stability": tot_adp_post,
                "total_adaptive_dropped_flaky": tot_adp_flaky,
                "total_adaptive_unverified": tot_adp_unver,
                "mean_adaptive_selected_before_stability": round(mean_adp_pre, 2),
                "mean_adaptive_retained_after_stability": round(mean_adp_post, 2),
                "mean_adaptive_scalar_checks": round(mean_adp_pre, 2),
                "adaptive_local_pauli_share_pct": round(100.0 * tot_pauli / max(tot_adp_pre, 1), 1),
                "traces_adaptive_fewer_checks": f"{strictly_cheaper}/{len(paired_traces)}",
                "mean_fixed_eval_ms": round(mean_fix_ms, 3),
                "mean_adaptive_select_ms": round(mean_adp_sel_ms, 3),
                "mean_adaptive_eval_ms": round(mean_adp_eval_ms, 3),
            }
            md.append("## Table 9: Strictly Paired Stage-3a vs Static Fixed-Contract Trace Micro-Benchmark (Aligned Per Call-Site)")
            md.append("")
            md.append(
                f"*(Strictly keyed by full canonical `nodeid::fn#call_idx:input_fp::access` with verified `orig_arr` alignment "
                f"`max_diff={max_align_diff:.2e}`. Pre-stability selected=`{tot_adp_pre}`, post-stability retained=`{tot_adp_post}`, "
                f"dropped flaky=`{tot_adp_flaky}`, unverified blocked=`{tot_adp_unver}`; "
                f"independent frozen-mutant kill rates and end-to-end costs are reported in Tables 1 & 3.)*"
            )
            md.append("")
            md.append("| Selector | Aligned Call-Sites | Surviving Faults Separated (Pre / Post-Stab) | Mean Checks (Selected / Post-Stab Retained) | Local Pauli Share | Selection Time (ms) | Selected-Assert Eval Time (ms) |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            md.append(
                f"| Static Fixed-Contract (full projector / Choi / HS overlap / exact array) | {len(paired_traces)} | "
                f"`{tot_fix_cov}/{tot_surv}` ({100.0*tot_fix_cov/max(tot_surv,1):.1f}%) / — | `{mean_fix_checks:.2f}` / — | — | `0.000 ms` | `{mean_fix_ms:.3f} ms` |"
            )
            md.append(
                f"| **Stage 3a Greedy Set-Cover Adaptive Observables** | {len(paired_traces)} | "
                f"**`{tot_adp_cov_pre}/{tot_surv}` ({100.0*tot_adp_cov_pre/max(tot_surv,1):.1f}%) / `{tot_adp_cov_post}/{tot_surv}` ({100.0*tot_adp_cov_post/max(tot_surv,1):.1f}%)** | "
                f"**`{mean_adp_pre:.2f}` (`{tot_adp_pre}`) / `{mean_adp_post:.2f}` (`{tot_adp_post}`)** ({strictly_cheaper}/{len(paired_traces)} fewer) | "
                f"`{100.0*tot_pauli/max(tot_adp_pre,1):.1f}%` ({tot_pauli}/{tot_adp_pre}) | `{mean_adp_sel_ms:.3f} ms` | `{mean_adp_eval_ms:.3f} ms` |"
            )
            md.append("")

    # Table 8b: QSemCov_Full White-Box Semantic Coverage & EqGate Telemetry
    if "QSemCov_Full" in records_by_method and records_by_method["QSemCov_Full"]:
        init_vals = []
        final_vals = []
        gate_rej_qsc = 0
        gate_st_qsc: Counter[str] = Counter()
        obs_err_qsc = 0
        for rec in records_by_method["QSemCov_Full"].values():
            gm = rec.get("gen_meta") or {}
            if gm.get("qsemcov_initial_pct") is not None:
                init_vals.append(float(gm["qsemcov_initial_pct"]))
            if gm.get("qsemcov_final_pct") is not None:
                final_vals.append(float(gm["qsemcov_final_pct"]))
            for sl in (gm.get("qsemcov_logs") or []):
                if sl.get("error"):
                    obs_err_qsc += 1
            for rl in (gm.get("round_logs") or []):
                gate_rej_qsc += len(rl.get("equiv_gate_rejected") or [])
                if rl.get("equiv_gate_status"):
                    gate_st_qsc[str(rl["equiv_gate_status"])] += 1
        avg_init = round(sum(init_vals) / len(init_vals), 2) if init_vals else None
        avg_final = round(sum(final_vals) / len(final_vals), 2) if final_vals else None
        summary["qsemcov_telemetry"] = {
            "n_modules_with_obligations": len(final_vals),
            "avg_qsemcov_initial_pct": avg_init,
            "avg_qsemcov_final_pct": avg_final,
            "observer_error_calls": obs_err_qsc,
            "stage3b_equiv_gate_rejected_tests": gate_rej_qsc,
            "stage3b_gate_status_counts": dict(gate_st_qsc),
        }
        md.append("## Table 8: `QSemCov_Full` White-Box Semantic Coverage & Execution-Side EqGate Telemetry")
        md.append("")
        md.append(
            f"- Modules with Q-SemCov obligations: `{len(final_vals)}` | Mean Q-SemCov: `{pct(avg_init)}` (`BASE`) → **`{pct(avg_final)}`** (`QSemCov_Full`) | "
            f"Observer errors: `{obs_err_qsc}` | EqGate rejected tests routed to repair: `{gate_rej_qsc}` | Gate statuses: `{json.dumps(dict(gate_st_qsc))}`"
        )
        md.append("")

    md.append("## Reproducibility Bundle (0-API Offline Verification)")
    md.append("")
    md.append(
        "- Rebuild command: `python quantum_testgen_bench/run_exp2_eval.py --report-only --out-dir <DIR>`"
    )
    md.append("")

    # Each artifact is replace-on-success. Publish the receipt only after every writer succeeds.
    store.atomic_json(out_dir / "RUN_PROVENANCE_MANIFEST.json", provenance_rows)
    csv_text = io.StringIO(newline="")
    if provenance_rows:
        writer = csv.DictWriter(csv_text, fieldnames=list(provenance_rows[0]))
        writer.writeheader()
        writer.writerows(provenance_rows)
    store.atomic_text(out_dir / "RUN_PROVENANCE_MANIFEST.csv", csv_text.getvalue())
    store.atomic_json(out_dir / "ENV_LOCK_SUMMARY.json", freeze["environment"] if freeze else {"status": "missing_run_freeze"})
    store.atomic_json(out_dir / "exp2_statistical_summary.json", summary)
    store.atomic_text(out_dir / "EXP2_EVAL_REPORT.md", "\n".join(md) + "\n")
    if freeze:
        store.atomic_json(out_dir / store.FREEZE, freeze)
    if write_final_seal and complete:
        write_pre_run_freeze(exp2_dir, runs_dir, model_label, base_budget, p3_budget, agent_timeout, create=False)
        artifacts = (store.FREEZE, "RUN_PROVENANCE_MANIFEST.json", "RUN_PROVENANCE_MANIFEST.csv",
                     "ENV_LOCK_SUMMARY.json", "exp2_statistical_summary.json", "EXP2_EVAL_REPORT.md")
        files = {**freeze["files"], **{name: sha256_file(out_dir / name) for name in artifacts}}
        store.atomic_json(out_dir / store.FINAL, {"generated_at": generated_at, "files": files,
                          "freeze_id": freeze["freeze_id"], "methods": methods,
                          "modules": summary["planned_modules"]})
    print(f"[REPORT] {summary['status']} -> {out_dir / 'EXP2_EVAL_REPORT.md'}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 2 (20-Module Hard Quantum Holdout) Unified Runner & Offline Reporter")
    # Note: no held-out `check4` peeking mode — pre-flight verification must run strictly on Dev modules + synthetic counterexamples!
    ap.add_argument(
        "--mode",
        choices=["ladder", "rq1_api", "full", "rq2", "rq3", "qsemcov_ladder", "qsemcov_sota", "qsemcov_full", "qsemcov_rq3"],
        default="ladder",
    )
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--base-budget", type=int, default=8)
    ap.add_argument("--p3-budget", type=int, default=4)
    ap.add_argument("--agent-timeout", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=2, help="Global LPT worker pool size (default 2)")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--force", action="store_true", help="Regenerate selected methods. Selecting BASE refreshes the shared generation.")
    modes.add_argument("--regrade-only", action="store_true", help="Regrade selected saved generations with zero generator calls.")
    ap.add_argument("--report-only", action="store_true", help="0-API offline report rebuild from cached run JSONs")
    ap.add_argument("--exp2-dir", type=Path, default=None, help="Override frozen exp2_quantum_eval directory")
    ap.add_argument("--runs-dir", type=Path, default=None, help="Override runs_<model> input/output directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Override report output directory (for clean-dir offline verification)")
    args = ap.parse_args()

    exp2_dir = args.exp2_dir.resolve() if args.exp2_dir else DEFAULT_EXP2_DIR
    tag = args.model.lower().replace("/", "_")
    if not tag or Path(tag).name != tag or tag in (".", ".."):
        ap.error("invalid model tag")
    runs_dir = args.runs_dir.resolve() if args.runs_dir else exp2_dir / f"runs_{tag}"
    out_dir = args.out_dir.resolve() if args.out_dir else exp2_dir
    if args.workers < 1 or min(args.base_budget, args.p3_budget, args.agent_timeout) <= 0:
        ap.error("workers, budgets and timeout must be positive")
    if args.report_only and (args.force or args.regrade_only):
        ap.error("--report-only cannot regenerate or regrade")
    with ExitStack() as stack:
        for directory in sorted({runs_dir, out_dir}):
            stack.enter_context(store.exclusive_directory(directory))
        (out_dir / store.FINAL).unlink(missing_ok=True)
        _run_plan(args, exp2_dir, runs_dir, out_dir)


def _run_plan(args, exp2_dir, runs_dir, out_dir):
    manifest = store.read_json(exp2_dir / "exp2_manifest.json")
    mods = manifest["quantum_modules"]
    by_name = {m["module_import"]: m for m in mods}
    store.require(len(by_name) == len(mods), "duplicate module in manifest")
    if args.modules is not None:
        store.require(args.modules and len(set(args.modules)) == len(args.modules)
                      and set(args.modules) <= set(by_name), "invalid or duplicate --modules")
        selected = [m for m in mods if m["module_import"] in args.modules]
    elif args.mode in ("rq3", "qsemcov_rq3"):
        groups = {fw: [m for m in mods if m["framework"] == fw][:3]
                  for fw in ("qiskit", "qutip", "pennylane", "cirq")}
        store.require(all(len(g) == 3 for g in groups.values()), "RQ3 needs three modules per framework")
        selected = [m for group in groups.values() for m in group]
    else:
        selected = mods
    methods = args.methods if args.methods is not None else {
        "ladder": RQ2_ABLATIONS, "rq2": RQ2_ABLATIONS, "rq1_api": RQ1_API_METHODS,
        "rq3": RQ3_METHODS, "full": RQ1_FULL_METHODS,
        "qsemcov_ladder": QSEMCOV_LADDER_ARMS, "qsemcov_sota": QSEMCOV_SOTA_ARMS,
        "qsemcov_full": QSEMCOV_FULL_ARMS, "qsemcov_rq3": QSEMCOV_RQ3_ARMS,
    }[args.mode]
    store.require(selected and methods and len(set(methods)) == len(methods)
                  and set(methods) <= set(RQ1_FULL_METHODS), "empty, duplicate or unknown plan")
    report_args = dict(methods=methods, model_label=args.model, base_budget=args.base_budget,
                       p3_budget=args.p3_budget, agent_timeout=args.agent_timeout)
    if args.report_only:
        result = generate_exp2_report(exp2_dir, runs_dir, out_dir, selected, **report_args)
        if result["status"] != "complete":
            raise SystemExit(1)
        return
    env = {} if args.regrade_only else load_env(BENCH_DIR / ".env")
    base_url = env.get("OPENAI_BASE_URL", "")
    key = env.get("OPENAI_API_KEY", "")
    write_pre_run_freeze(exp2_dir, runs_dir, args.model, args.base_budget, args.p3_budget, args.agent_timeout,
                         endpoint_hash=sha256_str(base_url) if base_url else None, create=not args.regrade_only)
    raw = store.read_json(exp2_dir / "exp2_frozen_mutants.json")
    mutants = {m["module_import"]: [MutantSpec(**item) for item in raw[m["module_import"]]] for m in selected}
    for mi, items in mutants.items():
        store.require(len({i.mutant_id for i in items}) == len(items), f"{mi}: duplicate frozen mutant")
    selected = sorted(selected, key=lambda m: -(m["exec_lines"] + 2 * m["branch_headers"]))
    if args.force or args.regrade_only:
        for m in selected:
            for method in methods:
                _invalidate(runs_dir, method, m["module_import"], regrade=args.regrade_only)

    task_errors = []
    def run_batch(items):
        failed = set()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(run_one_exp2, method, m, mutants[m["module_import"]], runs_dir,
                                   base_url, key, args.model, args.base_budget, args.p3_budget,
                                   args.agent_timeout, regrade_only=args.regrade_only): (method, m["module_import"])
                       for method, m in items}
            for future in as_completed(pending):
                method, mi = pending[future]
                try:
                    future.result()
                except Exception as exc:
                    if isinstance(exc, (IncompleteGrade, store.InvalidCache)):
                        msg = str(exc)
                    else:
                        tb = traceback.extract_tb(exc.__traceback__)
                        loc = f" ({Path(tb[-1].filename).name}:{tb[-1].lineno})" if tb else ""
                        msg = f"{type(exc).__name__}{loc}"
                    task_errors.append({"method": method, "module_import": mi, "error": msg})
                    failed.add(mi)
                    print(f"[EXP2 TASK ERROR] {method} | {mi}: {msg}", flush=True)
        return failed

    # A single BASE attempt per module, including implicit BASE for a phase-3-only plan.
    # All dependent workers observe the same committed generation, even under --force.
    base_failed = set()
    if set(methods) & set(BASE_DEPENDENT_ARMS):
        base_failed = run_batch([("BASE", m) for m in selected])
    run_batch([(method, m) for m in selected for method in methods if method != "BASE"
               and not (method in BASE_DEPENDENT_ARMS and m["module_import"] in base_failed)])
    result = generate_exp2_report(exp2_dir, runs_dir, out_dir, selected, task_errors=task_errors, **report_args)
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
