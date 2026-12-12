#!/usr/bin/env python3
"""Single-Variable Pure-Feedback Ablation (`QSemCov_NoObs_SameBudget`) on Sealed Unseen-20.

Strictly READ-ONLY on `exp2_unseen20_v2/runs_deepseek/` and all sealed artifacts!
Isolates the EXACT causal contribution of live white-box `Q-SemCov` per-line/per-key
dynamic runtime observations by matching `QSemCov_Full` on EVERY OTHER FACTOR:
  - Identical frozen `BASE` checkpoints (`runs_deepseek/BASE/<mod>.state.json`)
  - Identical frozen mutants (`exp2_frozen_mutants.json`), `exp2_grading.py`, `equiv_fp_eval.py`
  - Identical `p3_budget=4`, `temperature=0.0`, `seed=42`, `compact_full_src`, `SHARED_QUANTUM_TOOLBOX`,
    `EQUIVALENCE_SAFE_ASSERTION_RULES`, `HIGH_LEVEL_QUANTUM_PRINCIPLES`, `BUDGET_NOTE`, `SYS_MSG`
  - Identical Round-2 `extract_uncovered_branch_targets` (`uncov_note`)
  - Identical Attempt-2 continuation after Attempt-1 PASS (with `compact_full_src`, matching ~4.0 calls & ~56k P3 tokens!)
  - Identical conceptual guidance (`.conj()/.dag()/.inverse()/.T`, lookup tables, complex phase, shallow oracles)
  - Identical Stage 3b Execution-Side Equivalence Gate (`filter_equiv_stable_tests`)
  - ONLY DIFFERENCE: ZERO `qsemcov.py` runtime instrumentation & ZERO per-line/per-key dynamic feedback!
"""
from __future__ import annotations

import os

for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from equiv_fp_eval import CONFIRMED_TRANSFORMS, evaluate_equiv_fp, is_complete_equiv_fp
from exp2_grading import IncompleteGrade, grade_test_suite
from fair_harness import HIGH_LEVEL_QUANTUM_PRINCIPLES, compact_source_with_line_numbers
from qsemcov import run_qsemcov
from quantum_mutator import MutantSpec
from quprobe_v5 import SHARED_QUANTUM_TOOLBOX, extract_clean_imports_only, filter_equiv_stable_tests
from run_exp2_eval import (
    EQUIVALENCE_SAFE_ASSERTION_RULES,
    _compute_p3_equiv_fp,
    _exact_mcnemar_p,
    _paired_bootstrap_ci,
    _wilcoxon_p,
)
from run_g1_g2_g3_pilot import BUDGET_NOTE, SYS_MSG, _harvest_snippet, _strict_merge, sha256_file, sha256_str
from run_L4_qtestweaver import extract_uncovered_branch_targets, format_algebraic_context
from run_phase3_baselines import BudgetedLLMClient, extract_python_code, load_env

U20_DIR = BENCH_DIR / "exp2_unseen20_v2"
SEALED_RUNS = U20_DIR / "runs_deepseek"
DEFAULT_OUT = U20_DIR / "ablation_pure_feedback"
ARM_NAME = "QSemCov_NoObs_SameBudget"


def run_p3_qsemcov_noobs_samebudget(
    mod_info: dict[str, Any],
    base_state: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    p3_budget: int = 4,
    enable_equiv_gate: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Exact structural twin of `run_p3_qsemcov` with live white-box `Q-SemCov` observation switched OFF."""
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

            # Same Attempt-2 continuation trigger as QSemCov_Full, WITHOUT dynamic white-box obligations
            continue_pass = (att + 1 < max_att and llm.remaining() > 0 and len(accepted_snippets) > prev_n_snips)

            round_logs.append({
                "tag": tag, "attempt": att + 1, "verdict": res.verdict, "wall_sec": res.wall_time_sec,
                "equiv_gate_status": gate_meta.get("status"),
                "equiv_gate_rejected": [r["name"] for r in equiv_rejected],
                "continued_after_pass": bool(ok and continue_pass),
                **fc,
            })

            if ok and not continue_pass:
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
                            f"(preserve inputs & branch coverage; follow contract-safe assertion rules):\n\n"
                            f"{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
                            f"{working_preamble}{alg_ctx}\nErrors / Gate Rejections:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                elif continue_pass:
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"Your Round {r_idx} Attempt 1 tests for `{mi}` PASSED and were saved! "
                            f"Now continue hardening `{mi}` by writing NEW standalone pytest functions "
                            f"(`def test_qsc_noobs_r{r_idx}_close_*`) that target any remaining algebraic identity collapses "
                            f"(`.conj()/.dag()/.inverse()/.T` on complex, non-Hermitian, non-self-inverse inputs), "
                            f"unexercised dispatch/lookup table keys, non-trivial complex/fractional phases, "
                            f"and shallow shape-only assertions — using exact quantitative (contract-safe) assertions!\n"
                            f"{EQUIVALENCE_SAFE_ASSERTION_RULES}\n{working_preamble}{alg_ctx}\n{BUDGET_NOTE}\n"
                            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
                        )},
                    ]
                else:
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": f"Failed ({res.verdict}, wall={res.wall_time_sec:.1f}s):\n{res.error_excerpt}\nFix and return ONLY ```python ... ```."})

    for r_idx in (1, 2):
        if llm.remaining() <= 0:
            break
        alg_ctx = format_algebraic_context(fp_cache, exc_cache)

        uncov_note = ""
        if r_idx == 2:
            uncov_targets = extract_uncovered_branch_targets(target_file, src, covered_so_far, max_targets=3)
            if uncov_targets:
                u_lines = [f"- `{t['name']}` missing lines: {t['missing'][:20]}" for t in uncov_targets]
                uncov_note = "Remaining uncovered branches:\n" + "\n".join(u_lines) + "\n\n"

        if r_idx == 1:
            focus = (
                "Round 1/2 Focus (Priority-1 Quantum Semantic Non-Degeneracy + Full-Module Quantum Hardening):\n"
                "- Write comprehensive standalone pytest functions (`def test_qsc_noobs_r1_*`).\n"
                "- **PRIORITY 1**: Proactively avoid degenerate quantum inputs and shallow assertions across the module! Specifically:\n"
                "    * For algebraic adjoint/conjugate/inverse/transpose operations (`.conj()/.dag()/.inverse()/.T`): construct general complex, "
                "non-Hermitian, non-symmetric, or non-self-inverse (e.g. S/T/non-Clifford/asymmetric 2-qubit) inputs so the operation "
                "strictly changes the object, and assert exact quantitative outputs (NOT just shape/type/norm)!\n"
                "    * For lookup/dispatch tables (e.g. Pauli/gate/label tables): invoke the public API across all distinct keys and assert their exact "
                "matrix/phase/gate semantics (e.g., exact complex phase, exact unitary matrix or gate action)!\n"
                "    * For complex/phase expressions: supply fractional/complex/higher-dimensional parameters producing nonzero imaginary phase, "
                "and assert the exact real & imaginary components (or phase-sensitive observables)!\n"
                "- **PRIORITY 2 (Full-Module Breadth)**: Also systematically harden the remaining public functions/classes across the "
                "module using `[I1]–[I6]` paired with `[O1]–[O3]`, strictly obeying the contract-safe equivalence rules below."
            )
        else:
            focus = (
                "Round 2/2 Focus (Close Remaining Semantic Gaps + Strong Quantitative/Differential & Boundary Hardening):\n"
                "- Write comprehensive standalone pytest functions (`def test_qsc_noobs_r2_*`).\n"
                "- **PRIORITY 1**: Close any remaining degenerate algebraic operations, unexercised table keys, zero-phase paths, "
                "or shallow assertions with exact quantitative assertions.\n"
                "- **PRIORITY 2**: Apply `[O4]` differential cross-consistency (e.g., exact algebraic identities, matrix/unitary "
                "comparison against independent analytical formulas, gate/channel action on superposition states `|+> / |+i>`, "
                "non-commuting qubit-swap asymmetry `[I5]`, and boundary/exception contracts), strictly obeying the contract-safe equivalence rules below."
            )

        p_body = (
            f"Module `{mi}` currently achieves {base_cov_pct:.1f}% valid line coverage (Quantum Semantic Hardening Round {r_idx}/2).\n"
            f"{uncov_note}"
            f"{SHARED_QUANTUM_TOOLBOX}\n{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
            f"{working_preamble}{alg_ctx}\n\n{focus}\n{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )
        _run_round(f"NOOBS_R{r_idx}", r_idx, p_body, max_att=2)

    final_code = _strict_merge(accepted_snippets, target_file, target_py)
    p3_wall = round(time.perf_counter() - t0, 2)
    bm = base_state.get("base_meta") or {}
    p3_in, p3_out = llm.prompt_tokens, llm.completion_tokens
    cand_tot = fp_agg["cand_total_fns"]
    meta = {
        "api_calls": int(bm.get("api_calls", 0)) + llm.calls_used,
        "p3_calls_used": llm.calls_used,
        "p3_max_calls": p3_budget,
        "enable_qsemcov": False,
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
        "candidate_fn_stats": {
            **fp_agg,
            "candidate_fp_rate_pct": round(100.0 * fp_agg["cand_failed_fns"] / cand_tot, 2) if cand_tot > 0 else 0.0,
        },
        "round_logs": round_logs,
    }
    return final_code, meta


def _write_report(mods: list[dict[str, Any]], out_dir: Path, muts_raw: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    arm_dir = out_dir / ARM_NAME
    noobs_recs: dict[str, dict[str, Any]] = {}
    full_recs: dict[str, dict[str, Any]] = {}
    fcg_recs: dict[str, dict[str, Any]] = {}
    base_recs: dict[str, dict[str, Any]] = {}
    missing: list[str] = []

    for m in mods:
        mi = m["module_import"]
        p = arm_dir / f"{mi}.json"
        if not p.exists():
            missing.append(mi)
            continue
        noobs_recs[mi] = json.loads(p.read_text(encoding="utf-8"))
        full_recs[mi] = json.loads((SEALED_RUNS / "QSemCov_Full" / f"{mi}.json").read_text(encoding="utf-8"))
        fcg_recs[mi] = json.loads((SEALED_RUNS / "FixedContract_EqGate" / f"{mi}.json").read_text(encoding="utf-8"))
        base_recs[mi] = json.loads((SEALED_RUNS / "BASE" / f"{mi}.json").read_text(encoding="utf-8"))

    shared = [m["module_import"] for m in mods if m["module_import"] in noobs_recs]
    if not shared:
        return {"status": "incomplete", "missing": missing}

    def _agg(recs_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
        rs = [recs_map[mi] for mi in shared]
        n = len(rs)
        lc = sum(r["passing_only_sandbox"]["valid_line_coverage_pct"] for r in rs) / n
        bc = sum(r["passing_only_sandbox"]["valid_branch_coverage_pct"] for r in rs) / n
        kt = sum(int(r["passing_only_mutation"]["killed_total"]) for r in rs)
        tt = sum(int(r["passing_only_mutation"]["total_fixed_mutants"]) for r in rs)
        qk = sum(int(r["passing_only_mutation"]["quantum_killed"]) for r in rs)
        qt = sum(int(r["passing_only_mutation"]["quantum_fixed_mutants"]) for r in rs)
        pm_mac = sum(float(r["passing_only_mutation"]["fixed_mutation_score_pct"]) for r in rs) / n
        pq_mac = sum(float(r["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]) for r in rs) / n
        eq_f = sum(int((r.get("equiv_fp") or {}).get("total_false_positives", 0)) for r in rs)
        eq_t = sum(int((r.get("equiv_fp") or {}).get("total_triggered_checks", 0)) for r in rs)
        p3_f = sum(int((r.get("p3_equiv_fp") or {}).get("p3_total_fp", 0)) for r in rs)
        p3_t = sum(int((r.get("p3_equiv_fp") or {}).get("p3_total_triggered", 0)) for r in rs)
        tok = sum(int((r.get("gen_meta") or {}).get("total_tokens", 0)) for r in rs) / n / 1000.0
        p3_tok = sum(int((r.get("gen_meta") or {}).get("p3_tokens", 0)) for r in rs) / n / 1000.0
        p3_calls = sum(int((r.get("gen_meta") or {}).get("p3_calls_used", 0)) for r in rs) / n
        diag_s = sum(float((r.get("gen_meta") or {}).get("diag_probe_wall_sec", 0.0)) for r in rs) / n
        vpass = sum(1 for r in rs if r["sandbox"]["verdict"] == "VALID_PASS")
        llm_err = sum(int((r.get("gen_meta") or {}).get("llm_error_count", 0)) for r in rs)
        qsc_vals = [r["posthoc_qsemcov"]["qsemcov_pct"] for r in rs if isinstance(r.get("posthoc_qsemcov"), dict) and r["posthoc_qsemcov"].get("qsemcov_pct") is not None]
        qsc_mac = round(sum(qsc_vals) / len(qsc_vals), 2) if qsc_vals else None
        return {
            "n": n, "valid_pass": vpass, "llm_errors": llm_err,
            "po_lcov": round(lc, 2), "po_bcov": round(bc, 2),
            "po_mut_micro": round(100.0 * kt / tt, 2), "po_mut_macro": round(pm_mac, 2), "killed_total": kt, "total_mutants": tt,
            "po_qmut_micro": round(100.0 * qk / qt, 2), "po_qmut_macro": round(pq_mac, 2), "qtm_killed": qk, "qtm_total": qt,
            "all_equiv_fp": eq_f, "all_equiv_trig": eq_t, "all_equiv_fp_pct": round(100.0 * eq_f / eq_t, 2) if eq_t else None,
            "p3_equiv_fp": p3_f, "p3_equiv_trig": p3_t, "p3_equiv_fp_pct": round(100.0 * p3_f / p3_t, 2) if p3_t else None,
            "avg_tokens_k": round(tok, 1), "avg_p3_tokens_k": round(p3_tok, 1),
            "avg_p3_calls": round(p3_calls, 2), "avg_diag_sec": round(diag_s, 1),
            "macro_qsemcov_pct": qsc_mac,
        }

    # Paired stats: QSemCov_Full vs QSemCov_NoObs_SameBudget
    x_q = [float(full_recs[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]) for mi in shared]
    y_q = [float(noobs_recs[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]) for mi in shared]
    x_m = [float(full_recs[mi]["passing_only_mutation"]["fixed_mutation_score_pct"]) for mi in shared]
    y_m = [float(noobs_recs[mi]["passing_only_mutation"]["fixed_mutation_score_pct"]) for mi in shared]
    dq, lo_q, hi_q = _paired_bootstrap_ci(x_q, y_q)
    dm, lo_m, hi_m = _paired_bootstrap_ci(x_m, y_m)
    wilc_q = _wilcoxon_p(x_q, y_q)
    wilc_m = _wilcoxon_p(x_m, y_m)

    o1_all = o2_all = o1_q = o2_q = 0
    wtl_q = [0, 0, 0]
    per_mod_rows = []
    for mi in shared:
        f_det = {d["mutant_id"]: bool(d["killed"]) for d in full_recs[mi]["passing_only_mutation_details"]}
        n_det = {d["mutant_id"]: bool(d["killed"]) for d in noobs_recs[mi]["passing_only_mutation_details"]}
        for mt in muts_raw[mi]:
            mid = mt["mutant_id"]
            fk, nk = f_det[mid], n_det[mid]
            if fk and not nk:
                o1_all += 1
                if mt["family"] == "QUANTUM":
                    o1_q += 1
            elif nk and not fk:
                o2_all += 1
                if mt["family"] == "QUANTUM":
                    o2_q += 1
        fq = full_recs[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]
        nq = noobs_recs[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]
        if fq > nq:
            wtl_q[0] += 1
        elif fq == nq:
            wtl_q[1] += 1
        else:
            wtl_q[2] += 1
        per_mod_rows.append({
            "module_import": mi,
            "full_qmut": fq, "noobs_qmut": nq,
            "fcg_qmut": fcg_recs[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"],
            "full_mut": full_recs[mi]["passing_only_mutation"]["fixed_mutation_score_pct"],
            "noobs_mut": noobs_recs[mi]["passing_only_mutation"]["fixed_mutation_score_pct"],
            "full_p3_tok": int(full_recs[mi]["gen_meta"].get("p3_tokens", 0)),
            "noobs_p3_tok": int(noobs_recs[mi]["gen_meta"].get("p3_tokens", 0)),
            "noobs_qsemcov_pct": (noobs_recs[mi].get("posthoc_qsemcov") or {}).get("qsemcov_pct"),
        })

    summary = {
        "status": "complete" if not missing else "incomplete",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "missing": missing,
        "aggregates": {
            "BASE": _agg(base_recs),
            "FixedContract_EqGate": _agg(fcg_recs),
            ARM_NAME: _agg(noobs_recs),
            "QSemCov_Full": _agg(full_recs),
        },
        "paired_full_vs_noobs": {
            "n": len(shared),
            "delta_qmut_pp": dq, "ci95_qmut": [lo_q, hi_q], "wilcoxon_p_qmut": wilc_q,
            "delta_mut_pp": dm, "ci95_mut": [lo_m, hi_m], "wilcoxon_p_mut": wilc_m,
            "mcnemar_total": [o1_all, o2_all, _exact_mcnemar_p(o1_all, o2_all)],
            "mcnemar_qtm": [o1_q, o2_q, _exact_mcnemar_p(o1_q, o2_q)],
            "module_wtl_qmut": wtl_q,
        },
        "per_module": per_mod_rows,
    }
    (out_dir / "pure_feedback_ablation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Pure White-Box Feedback Single-Variable Ablation (`QSemCov_Full` vs `QSemCov_NoObs_SameBudget`)",
        "",
        f"- **Status**: `{summary['status']}` (`{len(shared)}/20` modules) | **Generated**: `{summary['generated_at']}`",
        "- **Matched Controls**: Identical frozen `BASE`, `p3_budget=4`, Attempt-2 continuation after pass, Round-2 uncovered-branch hints, generic semantic non-degeneracy rules, `SHARED_QUANTUM_TOOLBOX`, `EQUIVALENCE_SAFE_ASSERTION_RULES`, and Stage 3b `EqGate`. **ONLY difference**: live white-box `Q-SemCov` per-line/per-key dynamic runtime feedback!",
        "",
        "| Arm | PO-LCov / BCov | **PO-Mut (`400`)** | **PO-QMut (`114`)** | P3-EqFP | Avg P3 Calls | **Avg P3 Tok** | Diag(s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in ("BASE", "FixedContract_EqGate", ARM_NAME, "QSemCov_Full"):
        a = summary["aggregates"][name]
        p3e = f"{a['p3_equiv_fp']}/{a['p3_equiv_trig']} ({a['p3_equiv_fp_pct']:.1f}%)" if a["p3_equiv_fp_pct"] is not None else "N/A"
        md.append(
            f"| `{name}` | {a['po_lcov']:.1f}% / {a['po_bcov']:.1f}% | "
            f"**{a['po_mut_micro']:.1f}%** ({a['killed_total']}/{a['total_mutants']}) | "
            f"**{a['po_qmut_micro']:.1f}%** ({a['qtm_killed']}/{a['qtm_total']}; macro {a['po_qmut_macro']:.1f}%) | "
            f"{p3e} | {a['avg_p3_calls']:.2f} | **{a['avg_p3_tokens_k']:.1f}k** | {a['avg_diag_sec']:.1f}s |"
        )
    pf = summary["paired_full_vs_noobs"]
    md += [
        "",
        "## Paired Attribution (`QSemCov_Full` vs `QSemCov_NoObs_SameBudget`)",
        f"- **ΔPO-QMut**: `{pf['delta_qmut_pp']:+.1f}pp` `95% CI [{pf['ci95_qmut'][0]:+.1f}, {pf['ci95_qmut'][1]:+.1f}]`, Wilcoxon `p = {pf['wilcoxon_p_qmut']:.5g}`, Module W/T/L = `{pf['module_wtl_qmut'][0]}W / {pf['module_wtl_qmut'][1]}T / {pf['module_wtl_qmut'][2]}L`",
        f"- **ΔPO-Mut**: `{pf['delta_mut_pp']:+.1f}pp` `95% CI [{pf['ci95_mut'][0]:+.1f}, {pf['ci95_mut'][1]:+.1f}]`, Wilcoxon `p = {pf['wilcoxon_p_mut']:.5g}`",
        f"- **McNemar Total**: `{pf['mcnemar_total'][0]} : {pf['mcnemar_total'][1]}` (`p = {pf['mcnemar_total'][2]:.5g}`)",
        f"- **McNemar QTM**: `{pf['mcnemar_qtm'][0]} : {pf['mcnemar_qtm'][1]}` (`p = {pf['mcnemar_qtm'][2]:.5g}`)",
        "",
    ]
    (out_dir / "PURE_FEEDBACK_ABLATION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if not missing:
        seal_files = {
            "run_unseen20_pure_ablation.py": sha256_file(Path(__file__)),
            "exp2_manifest.json": sha256_file(U20_DIR / "exp2_manifest.json"),
            "exp2_frozen_mutants.json": sha256_file(U20_DIR / "exp2_frozen_mutants.json"),
            "pure_feedback_ablation_summary.json": sha256_file(out_dir / "pure_feedback_ablation_summary.json"),
            "PURE_FEEDBACK_ABLATION_REPORT.md": sha256_file(out_dir / "PURE_FEEDBACK_ABLATION_REPORT.md"),
        }
        (out_dir / "POST_RUN_FINAL_SHA256.json").write_text(
            json.dumps({"generated_at": summary["generated_at"], "files": seal_files}, indent=2),
            encoding="utf-8",
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="20-module pure-feedback single-variable ablation on sealed Unseen-20")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--p3-budget", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    arm_dir = out_dir / ARM_NAME
    arm_dir.mkdir(parents=True, exist_ok=True)

    mf = json.loads((U20_DIR / "exp2_manifest.json").read_text(encoding="utf-8"))
    mods = mf["quantum_modules"]
    muts_raw = json.loads((U20_DIR / "exp2_frozen_mutants.json").read_text(encoding="utf-8"))
    selected = [m for m in mods if (not args.modules or m["module_import"] in args.modules)]
    selected = sorted(selected, key=lambda m: -(m["exec_lines"] + 2 * m["branch_headers"]))

    if args.report_only:
        s = _write_report(mods, out_dir, muts_raw)
        print(f"[REPORT] {s['status']} -> {out_dir / 'PURE_FEEDBACK_ABLATION_REPORT.md'}", flush=True)
        return

    env = load_env(BENCH_DIR / ".env")
    base_url = env["OPENAI_BASE_URL"]
    api_key = env["OPENAI_API_KEY"]

    pre_fp = out_dir / "PRE_RUN_FREEZE_SHA256.json"
    if not pre_fp.exists():
        pre_fp.write_text(json.dumps({
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "arm": ARM_NAME,
            "model": args.model,
            "p3_budget": args.p3_budget,
            "files": {
                "run_unseen20_pure_ablation.py": sha256_file(Path(__file__)),
                "run_exp2_eval.py": sha256_file(BENCH_DIR / "run_exp2_eval.py"),
                "exp2_grading.py": sha256_file(BENCH_DIR / "exp2_grading.py"),
                "equiv_fp_eval.py": sha256_file(BENCH_DIR / "equiv_fp_eval.py"),
                "qsemcov.py": sha256_file(BENCH_DIR / "qsemcov.py"),
                "exp2_manifest.json": sha256_file(U20_DIR / "exp2_manifest.json"),
                "exp2_frozen_mutants.json": sha256_file(U20_DIR / "exp2_frozen_mutants.json"),
            },
        }, indent=2), encoding="utf-8")

    def _run_one(mod: dict[str, Any]) -> dict[str, Any]:
        mi = mod["module_import"]
        rec_p = arm_dir / f"{mi}.json"
        gen_p = arm_dir / f"{mi}.generated.json"
        py_p = arm_dir / f"{mi}.py"
        if rec_p.exists() and not args.force:
            return json.loads(rec_p.read_text(encoding="utf-8"))

        base_state = json.loads((SEALED_RUNS / "BASE" / f"{mi}.state.json").read_text(encoding="utf-8"))
        base_names = set(base_state["base_test_names"])

        if gen_p.exists() and not args.force:
            gd = json.loads(gen_p.read_text(encoding="utf-8"))
            code, meta = gd["code"], gd["gen_meta"]
        else:
            code, meta = run_p3_qsemcov_noobs_samebudget(
                mod, base_state, base_url, api_key, args.model, p3_budget=args.p3_budget, enable_equiv_gate=True
            )
            gen_p.write_text(json.dumps({"code": code, "gen_meta": meta}, indent=2, ensure_ascii=False), encoding="utf-8")
            py_p.write_text(code or "", encoding="utf-8")

        muts = [MutantSpec(**x) for x in muts_raw[mi]]
        grade = grade_test_suite(code, mod, muts)
        eq = evaluate_equiv_fp(code, mi, Path(mod["target_python"]), timeout_sec=360)
        if not is_complete_equiv_fp(eq):
            raise IncompleteGrade(f"{mi}: incomplete equiv_fp: {eq.get('error')}")
        p3_eq = _compute_p3_equiv_fp(eq, base_names)
        post_sem = run_qsemcov(code, mi, mod["module_path"], mod["target_python"], timeout_sec=150)

        rec = {
            "baseline": ARM_NAME,
            "module_import": mi,
            "framework": mod["framework"],
            "suite_sha256": sha256_str(code or ""),
            "base_generation_sha256": base_state.get("generation_sha256"),
            "gen_meta": meta,
            "sandbox": grade["sandbox"],
            "mutation": grade["mutation"],
            "mutation_details": grade["mutation"]["details"],
            "passing_only_sandbox": grade["passing_only_sandbox"],
            "passing_only_mutation": grade["passing_only_mutation"],
            "passing_only_mutation_details": grade["passing_only_mutation"]["details"],
            "testcase_stats": grade["testcase_stats"],
            "equiv_fp": eq,
            "p3_equiv_fp": p3_eq,
            "posthoc_qsemcov": {k: v for k, v in post_sem.items() if k != "obligations"},
        }
        rec_p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        pm = grade["passing_only_mutation"]
        po = grade["passing_only_sandbox"]
        print(
            f"  -> {ARM_NAME:24s} | {mi:45s} | {grade['sandbox']['verdict']:10s} | "
            f"LC={po['valid_line_coverage_pct']:5.1f}% Mut={pm['killed_total']:2d}/20 QTM={pm['quantum_killed']:2d}/{pm['quantum_fixed_mutants']:2d} | "
            f"P3Eq={p3_eq['p3_total_fp']}/{p3_eq['p3_total_triggered']} | QSC={post_sem.get('qsemcov_pct')}% | "
            f"P3Tok={meta['p3_tokens']//1000:2d}k calls={meta['p3_calls_used']}/4 err={meta['llm_error_count']}",
            flush=True,
        )
        return rec

    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run_one, m): m["module_import"] for m in selected}
        for fut in as_completed(futs):
            mi = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                errors.append(f"{mi}: {exc}")
                print(f"  [ABLATION ERROR] {mi}: {exc}\n{traceback.format_exc()[-400:]}", flush=True)

    s = _write_report(mods, out_dir, muts_raw)
    print(f"[DONE] status={s['status']} errors={len(errors)} -> {out_dir / 'PURE_FEEDBACK_ABLATION_REPORT.md'}", flush=True)
    if errors or s["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
