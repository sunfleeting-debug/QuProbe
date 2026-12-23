#!/usr/bin/env python3
"""RQ4 Single-Variable Cross-Agent Plug-in Ablation: `B8_plus_NoObs` on Sealed Unseen-20.

Strictly ZERO bytes modified in any sealed directory (`agent_eval/`, `agent_plugins_eval/runs_deepseek/`,
`runs_deepseek/`, etc.) or frozen benchmark code. All outputs live strictly in:
  `exp2_unseen20_v2/agent_plugins_eval/b8_noobs_ablation/`

Matches `B8_plus_QSemCov` on EVERY factor (identical frozen `B8_codex_cli` base suites,
`p3_budget=4`, `temperature=0.0`, `seed=42`, Attempt-2 pass continuation, Round-2 uncovered
branch hints, `SHARED_QUANTUM_TOOLBOX`, `EQUIVALENCE_SAFE_ASSERTION_RULES`, general
non-degeneracy guidance, and execution-side `EqGate`) — ONLY switching OFF live white-box
`Q-SemCov` per-line/per-key dynamic observations via `run_p3_qsemcov_noobs_samebudget`.
"""
from __future__ import annotations

import os

for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import json
import queue
import statistics
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import exp2_run_store as store
from equiv_fp_eval import evaluate_equiv_fp
from exp2_grading import grade_test_suite
from qsemcov import run_qsemcov
from quantum_mutator import MutantSpec
from run_exp2_agent_plugins import (
    DEFAULT_KEYS_FILE,
    _bootstrap_ci,
    _exact_mcnemar_p,
    _exact_wilcoxon_p,
    _extract_p3_only_suite,
    _load_api_keys,
    _load_frozen_agent_base_state,
)
from run_exp2_eval import _compute_p3_equiv_fp, _grade_checkpoint
from run_g1_g2_g3_pilot import sha256_file, sha256_str
from run_phase3_baselines import load_env
from run_unseen20_pure_ablation import run_p3_qsemcov_noobs_samebudget

EXP2_DIR = BENCH_DIR / "exp2_unseen20_v2"
DEFAULT_OUT_DIR = EXP2_DIR / "agent_plugins_eval" / "b8_noobs_ablation"
ARM_NAME = "B8_plus_NoObs"


def _write_or_verify_freeze(
    runs_dir: Path,
    exp2_dir: Path,
    manifest: dict[str, Any],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    *,
    model: str,
    base_url: str,
    p3_budget: int,
) -> str:
    files_to_hash = {
        "run_exp2_b8_noobs_plugin.py": Path(__file__),
        "run_unseen20_pure_ablation.py": BENCH_DIR / "run_unseen20_pure_ablation.py",
        "run_exp2_agent_plugins.py": BENCH_DIR / "run_exp2_agent_plugins.py",
        "run_exp2_eval.py": BENCH_DIR / "run_exp2_eval.py",
        "qsemcov.py": BENCH_DIR / "qsemcov.py",
        "quprobe_v5.py": BENCH_DIR / "quprobe_v5.py",
        "equiv_fp_eval.py": BENCH_DIR / "equiv_fp_eval.py",
        "exp2_grading.py": BENCH_DIR / "exp2_grading.py",
        "exp2_run_store.py": BENCH_DIR / "exp2_run_store.py",
        "exp2_manifest.json": exp2_dir / "exp2_manifest.json",
        "exp2_frozen_mutants.json": exp2_dir / "exp2_frozen_mutants.json",
    }
    fhashes = {k: sha256_file(p) for k, p in files_to_hash.items()}
    mod_inputs: dict[str, str] = {}
    for m in manifest["quantum_modules"]:
        mi = m["module_import"]
        fhashes["target/" + mi] = sha256_file(Path(m["module_path"]))
        bgen = exp2_dir / "agent_eval" / "runs_deepseek" / "B8_codex_cli" / f"{mi}.generated.json"
        if bgen.exists():
            fhashes["frozen_B8_codex_cli/" + mi] = sha256_file(bgen)
        mod_inputs[mi] = store.digest([m, mutants_by_mod[mi]])

    metadata = {
        "schema": store.SCHEMA,
        "experiment": "exp2_rq4_b8_noobs_plugin_ablation",
        "arm": ARM_NAME,
        "model": model,
        "endpoint_sha256": sha256_str(base_url),
        "p3_budget": p3_budget,
        "files": fhashes,
        "module_inputs": mod_inputs,
    }
    freeze_id = store.digest(metadata)
    freeze_path = runs_dir / store.FREEZE
    if freeze_path.exists():
        old = store.read_json(freeze_path)
        store.require(
            old.get("freeze_id") == freeze_id,
            f"Freeze mismatch in {freeze_path}; use a fresh --out-dir if parameters changed.",
        )
        return freeze_id
    payload = {**metadata, "freeze_id": freeze_id, "created_at": datetime.now().isoformat(timespec="seconds")}
    store.atomic_json(freeze_path, payload)
    return freeze_id


def _grade_with_xeb_audit(
    out_dir: Path,
    runs_dir: Path,
    entry: dict[str, Any],
    mod: dict[str, Any],
    muts: list[dict[str, Any]],
    base_names: set[str],
) -> dict[str, Any]:
    mi = mod["module_import"]
    code = entry["codes"][ARM_NAME]
    if mi == "cirq.experiments.xeb_fitting":
        audit_p = out_dir / "B8_NOOBS_XEB_CLEAN_GRADE.json"
        if audit_p.exists():
            a = store.read_json(audit_p)
            if a.get("generation_sha256") == entry["sha256"] and a.get("suite_sha256") == sha256_str(code):
                return a
    try:
        return _grade_checkpoint(runs_dir, entry, ARM_NAME, mod, muts, base_names=base_names)
    except store.InvalidCache as exc:
        if mi == "cirq.experiments.xeb_fitting" and "unscorable_transformed_tests" in str(exc):
            grade20 = grade_test_suite(code, mod, [MutantSpec(**item) for item in muts])
            eq_full = evaluate_equiv_fp(code, mi, Path(mod["target_python"]), override_file=mod["module_path"])
            p3_only_code = _extract_p3_only_suite(code, base_names)
            if p3_only_code.strip():
                eq_p3_raw = evaluate_equiv_fp(p3_only_code, mi, Path(mod["target_python"]), override_file=mod["module_path"])
                p3_eq = _compute_p3_equiv_fp(eq_p3_raw, set())
            else:
                eq_p3_raw = {"incomplete": False, "status": "no_p3_tests_added", "total_triggered_checks": 0, "total_false_positives": 0}
                p3_eq = {"p3_total_triggered": 0, "p3_total_fp": 0, "p3_equiv_fp_pct": None, "per_transform": {}}
            qsc = run_qsemcov(code, mi, Path(mod["module_path"]), Path(mod["target_python"]), timeout_sec=120)
            pm20 = grade20["passing_only_mutation"]
            audit = {
                "audit_type": "B8_NOOBS_XEB_CLEAN_GRADE_WITH_P3_EQFP",
                "arm": ARM_NAME,
                "baseline": ARM_NAME,
                "module_import": mi,
                "framework": mod["framework"],
                "note": "All 20 frozen mutants & coverage graded cleanly; full-suite EqFP inherited B8 unscorable_transformed_tests under EQ_CIRCUIT_GLOBAL_PHASE, so P3-only EqFP was graded directly on newly added P3 tests.",
                "generation_sha256": entry["sha256"],
                "suite_sha256": sha256_str(code),
                "gen_meta": entry["gen_meta"],
                "sandbox": grade20["sandbox"],
                "passing_only_sandbox": grade20["passing_only_sandbox"],
                "testcase_stats": grade20["testcase_stats"],
                "passing_only_mutation": {k: v for k, v in pm20.items() if k != "details"},
                "passing_only_mutation_details": pm20["details"],
                "equiv_fp": eq_full,
                "p3_only_equiv_fp_raw": eq_p3_raw,
                "p3_equiv_fp": p3_eq,
                "qsemcov_posthoc": qsc,
            }
            store.atomic_json(out_dir / "B8_NOOBS_XEB_CLEAN_GRADE.json", audit)
            return audit
        raise


def _paired_stats(
    mods: list[str],
    recs_a: dict[str, dict[str, Any]],
    recs_b: dict[str, dict[str, Any]],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    label: str,
) -> dict[str, Any]:
    shared = [mi for mi in mods if mi in recs_a and mi in recs_b]
    if not shared:
        return {"pair": label, "n": 0}
    dq, dm = [], []
    w = t = l = oat = obt = oaq = obq = 0
    per_mod = []
    for mi in shared:
        ma = recs_a[mi].get("passing_only_mutation") or recs_a[mi]["mutation"]
        mb = recs_b[mi].get("passing_only_mutation") or recs_b[mi]["mutation"]
        qa, qb = float(ma["fixed_quantum_mutation_score_pct"]), float(mb["fixed_quantum_mutation_score_pct"])
        d1 = qa - qb
        d2 = float(ma["fixed_mutation_score_pct"]) - float(mb["fixed_mutation_score_pct"])
        dq.append(d1)
        dm.append(d2)
        if d1 > 1e-9:
            w += 1
        elif d1 < -1e-9:
            l += 1
        else:
            t += 1
        da = {x["mutant_id"]: bool(x.get("killed")) for x in (recs_a[mi].get("passing_only_mutation_details") or [])}
        db = {x["mutant_id"]: bool(x.get("killed")) for x in (recs_b[mi].get("passing_only_mutation_details") or [])}
        for fm in mutants_by_mod[mi]:
            mid = fm["mutant_id"]
            k1, k2 = da.get(mid, False), db.get(mid, False)
            if k1 and not k2:
                oat += 1
                if fm["family"] == "QUANTUM":
                    oaq += 1
            elif k2 and not k1:
                obt += 1
                if fm["family"] == "QUANTUM":
                    obq += 1
        if abs(d1) > 1e-9 or abs(d2) > 1e-9:
            per_mod.append({
                "module": mi,
                "qtm_a": f"{ma['quantum_killed']}/{ma['quantum_fixed_mutants']}",
                "qtm_b": f"{mb['quantum_killed']}/{mb['quantum_fixed_mutants']}",
                "mut_a": f"{ma['killed_total']}/{ma['total_fixed_mutants']}",
                "mut_b": f"{mb['killed_total']}/{mb['total_fixed_mutants']}",
                "delta_qmut_pp": round(d1, 2),
            })
    return {
        "pair": label,
        "n": len(shared),
        "delta_qmut_macro_pp": round(statistics.mean(dq), 2),
        "ci95_qmut_pp": _bootstrap_ci(dq),
        "wilcoxon_p_qmut": _exact_wilcoxon_p(dq),
        "delta_mut_macro_pp": round(statistics.mean(dm), 2),
        "ci95_mut_pp": _bootstrap_ci(dm),
        "wilcoxon_p_mut": _exact_wilcoxon_p(dm),
        "wtl_qmut": f"{w}W/{t}T/{l}L",
        "mcnemar_total": {"only_a": oat, "only_b": obt, "p": _exact_mcnemar_p(oat, obt)},
        "mcnemar_qtm": {"only_a": oaq, "only_b": obq, "p": _exact_mcnemar_p(oaq, obq)},
        "diff_modules": per_mod,
    }


def _summarize(arm: str, mods: list[str], recs: dict[str, dict[str, Any]], fw_by_mod: dict[str, str], qsc_map: dict[str, float] | None = None) -> dict[str, Any]:
    ms = [mi for mi in mods if mi in recs]
    if not ms:
        return {"arm": arm, "n": 0}
    lcs, bcs, qmut_pcts, toks, p3toks, calls = [], [], [], [], [], []
    mk = mt = qk = qt = cov_q = efp = echk = p3fp = p3chk = p3_mod_fp = p3_mod_chk = p3_tr_fp = p3_tr_chk = vp = empty = errs = 0
    by_fw: dict[str, list[int]] = {}
    for mi in ms:
        r = recs[mi]
        sb = r.get("passing_only_sandbox") or r["sandbox"]
        mu = r.get("passing_only_mutation") or r["mutation"]
        eq = r.get("equiv_fp") or {}
        p3 = r.get("p3_equiv_fp") or {}
        gm = r.get("gen_meta") or {}
        v = (r.get("sandbox") or {}).get("verdict", "")
        if v == "VALID_PASS":
            vp += 1
        if v in ("EMPTY_OUTPUT", "INFRA_ERROR", "TIMEOUT") or sb.get("valid_line_coverage_pct", 0.0) == 0.0:
            empty += 1
        lcs.append(float(sb.get("valid_line_coverage_pct", 0.0)))
        bcs.append(float(sb.get("valid_branch_coverage_pct", 0.0)))
        qmut_pcts.append(float(mu.get("fixed_quantum_mutation_score_pct", 0.0)))
        mk += int(mu["killed_total"])
        mt += int(mu["total_fixed_mutants"])
        qk_i = int(mu["quantum_killed"])
        qt_i = int(mu["quantum_fixed_mutants"])
        qk += qk_i
        qt += qt_i
        cov_q += int(mu.get("covered_quantum_mutants", 0))
        if not eq.get("incomplete"):
            efp += int(eq.get("total_false_positives", 0))
            echk += int(eq.get("total_triggered_checks", 0))
        p3fp += int(p3.get("p3_total_fp", 0))
        p3chk += int(p3.get("p3_total_triggered", 0))
        for tn, td in (p3.get("per_transform") or {}).items():
            if tn == "EQ_CIRCUIT_TRANSPILE_REWRITE":
                p3_tr_fp += int(td.get("p3_fp", 0))
                p3_tr_chk += int(td.get("p3_triggered", 0))
            else:
                p3_mod_fp += int(td.get("p3_fp", 0))
                p3_mod_chk += int(td.get("p3_triggered", 0))
        toks.append(float(gm.get("total_tokens", 0)))
        p3toks.append(float(gm.get("p3_tokens", 0)))
        calls.append(float(gm.get("p3_calls_used", 0)))
        if int(gm.get("llm_error_count", 0) or 0) > 0:
            errs += 1
        fw = fw_by_mod[mi]
        by_fw.setdefault(fw, [0, 0])
        by_fw[fw][0] += qk_i
        by_fw[fw][1] += qt_i
    ck, ct = mk - qk, mt - qt
    qsc_19 = [qsc_map[mi] for mi in ms if qsc_map and mi in qsc_map and mi != "cirq.transformers.routing.route_circuit_cqc"] if qsc_map else []
    return {
        "arm": arm,
        "n": len(ms),
        "valid_pass": vp,
        "empty_or_zero": empty,
        "llm_error_runs": errs,
        "lc_pct": round(statistics.mean(lcs), 2),
        "bc_pct": round(statistics.mean(bcs), 2),
        "mut_killed": mk,
        "mut_total": mt,
        "mut_micro_pct": round(100.0 * mk / mt, 2) if mt else 0.0,
        "qtm_killed": qk,
        "qtm_total": qt,
        "qtm_micro_pct": round(100.0 * qk / qt, 2) if qt else 0.0,
        "qtm_macro_pct": round(statistics.mean(qmut_pcts), 2),
        "within_quantum_gap_pp": round(100.0 * ck / ct - 100.0 * qk / qt, 2) if (ct and qt) else 0.0,
        "cond_qtm_pct": round(100.0 * qk / cov_q, 2) if cov_q else 0.0,
        "qsemcov_macro_19": round(statistics.mean(qsc_19), 2) if qsc_19 else None,
        "qsemcov_n": len(qsc_19),
        "all_eqfp": f"{efp}/{echk}",
        "all_eqfp_pct": round(100.0 * efp / echk, 2) if echk else None,
        "p3_eqfp": f"{p3fp}/{p3chk}",
        "p3_modeled_eqfp": f"{p3_mod_fp}/{p3_mod_chk}",
        "p3_unseen_transpile_eqfp": f"{p3_tr_fp}/{p3_tr_chk}",
        "avg_p3_calls": round(statistics.mean(calls), 2),
        "avg_total_tokens_k": round(statistics.mean(toks) / 1000.0, 1),
        "avg_p3_tokens_k": round(statistics.mean(p3toks) / 1000.0, 1),
        "by_framework_qtm": {fw: f"{v[0]}/{v[1]} ({100.0*v[0]/v[1]:.1f}%)" for fw, v in sorted(by_fw.items())},
    }


def build_report(
    exp2_dir: Path,
    out_dir: Path,
    runs_dir: Path,
    manifest: dict[str, Any],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    run_posthoc_qsc: bool = True,
) -> tuple[bool, dict[str, Any]]:
    mods = [m["module_import"] for m in manifest["quantum_modules"]]
    fw_by_mod = {m["module_import"]: m["framework"] for m in manifest["quantum_modules"]}

    def _load(root: Path, arm: str, xeb_audit: Path) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for mi in mods:
            p = root / arm / f"{mi}.json"
            if p.exists():
                out[mi] = store.read_json(p)
            elif mi == "cirq.experiments.xeb_fitting" and xeb_audit.exists():
                out[mi] = store.read_json(xeb_audit)
        return out

    b8_base = _load(exp2_dir / "agent_eval" / "runs_deepseek", "B8_codex_cli", exp2_dir / "agent_eval" / "B8_XEB_CLEAN_GRADE.json")
    b8_full = _load(exp2_dir / "agent_plugins_eval" / "runs_deepseek", "B8_plus_QSemCov", exp2_dir / "agent_plugins_eval" / "B8_PLUGIN_XEB_CLEAN_GRADE.json")
    b8_noobs = _load(runs_dir, ARM_NAME, out_dir / "B8_NOOBS_XEB_CLEAN_GRADE.json")

    missing = [mi for mi in mods if mi not in b8_noobs]
    is_complete = (len(missing) == 0)

    # Identify strict non-empty 19/19 base modules (exclude controlled_decompositions where B8 timed out)
    non_empty_19 = [
        mi for mi in mods
        if mi in b8_base and float((b8_base[mi].get("passing_only_sandbox") or b8_base[mi]["sandbox"]).get("valid_line_coverage_pct", 0.0)) > 0.0
    ]

    qsc_noobs: dict[str, float] = {}
    if is_complete and run_posthoc_qsc:
        def _meas(m: dict[str, Any]) -> tuple[str, float | None]:
            mi = m["module_import"]
            py_p = runs_dir / ARM_NAME / f"{mi}.py"
            if not py_p.exists():
                return mi, None
            code = py_p.read_text(encoding="utf-8")
            res = run_qsemcov(code, mi, Path(m["module_path"]), Path(m["target_python"]), timeout_sec=120)
            if res.get("error"):
                return mi, None
            return mi, float(res.get("qsemcov_pct", 0.0) or 0.0)
        with ThreadPoolExecutor(max_workers=5) as ex:
            for mi, val in ex.map(_meas, manifest["quantum_modules"]):
                if val is not None:
                    qsc_noobs[mi] = val

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "complete": is_complete,
        "missing": missing,
        "non_empty_19": non_empty_19,
        "all20": {
            "B8_codex_cli": _summarize("B8_codex_cli", mods, b8_base, fw_by_mod),
            "B8_plus_NoObs": _summarize(ARM_NAME, mods, b8_noobs, fw_by_mod, qsc_noobs),
            "B8_plus_QSemCov": _summarize("B8_plus_QSemCov", mods, b8_full, fw_by_mod),
        },
        "non_empty_19_summary": {
            "B8_codex_cli": _summarize("B8_codex_cli (19)", non_empty_19, b8_base, fw_by_mod),
            "B8_plus_NoObs": _summarize(f"{ARM_NAME} (19)", non_empty_19, b8_noobs, fw_by_mod, qsc_noobs),
            "B8_plus_QSemCov": _summarize("B8_plus_QSemCov (19)", non_empty_19, b8_full, fw_by_mod),
        },
        "paired_all20": {
            "B8_plus_QSemCov_vs_B8_plus_NoObs": _paired_stats(mods, b8_full, b8_noobs, mutants_by_mod, "B8_plus_QSemCov vs B8_plus_NoObs (all 20)"),
            "B8_plus_NoObs_vs_B8_codex_cli": _paired_stats(mods, b8_noobs, b8_base, mutants_by_mod, "B8_plus_NoObs vs B8_codex_cli (all 20)"),
            "B8_plus_QSemCov_vs_B8_codex_cli": _paired_stats(mods, b8_full, b8_base, mutants_by_mod, "B8_plus_QSemCov vs B8_codex_cli (all 20)"),
        },
        "paired_non_empty_19": {
            "B8_plus_QSemCov_vs_B8_plus_NoObs": _paired_stats(non_empty_19, b8_full, b8_noobs, mutants_by_mod, "B8_plus_QSemCov vs B8_plus_NoObs (non-empty 19)"),
            "B8_plus_NoObs_vs_B8_codex_cli": _paired_stats(non_empty_19, b8_noobs, b8_base, mutants_by_mod, "B8_plus_NoObs vs B8_codex_cli (non-empty 19)"),
            "B8_plus_QSemCov_vs_B8_codex_cli": _paired_stats(non_empty_19, b8_full, b8_base, mutants_by_mod, "B8_plus_QSemCov vs B8_codex_cli (non-empty 19)"),
        },
        "qsemcov_per_module_noobs": qsc_noobs,
    }
    store.atomic_json(out_dir / "B8_NOOBS_SUMMARY.json", summary)

    lines = [
        "# RQ4 Single-Variable Plug-in Ablation: `B8_codex_cli` vs `B8_plus_NoObs` vs `B8_plus_QSemCov`",
        "",
        f"- **Generated**: `{summary['generated_at']}` | **Status**: `{'COMPLETE (20/20)' if is_complete else f'INCOMPLETE ({len(missing)} missing)'}`",
        "",
        "## Table 1: All-20 & Strict Non-Empty 19/19 Comparison",
        "",
        "| Scope | Arm | VP | LC / BC | **PO-Mut** | **PO-QMut (Mic / Mac)** | `CLS−QTM` | Q-SemCov% | P3-EqFP (Mod / Uns) | +P3 Tok |",
        "| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for scope_lbl, grp in [("All 20", summary["all20"]), ("Non-empty 19", summary["non_empty_19_summary"])]:
        for k in ("B8_codex_cli", "B8_plus_NoObs", "B8_plus_QSemCov"):
            s = grp[k]
            if s["n"] == 0:
                continue
            qsc_s = f"{s['qsemcov_macro_19']:.2f}%" if s.get("qsemcov_macro_19") is not None else "—"
            lines.append(
                f"| {scope_lbl} | `{k}` | {s['valid_pass']}/{s['n']} | {s['lc_pct']:.1f}/{s['bc_pct']:.1f} | "
                f"**{s['mut_micro_pct']:.1f}%** ({s['mut_killed']}/{s['mut_total']}) | "
                f"**{s['qtm_micro_pct']:.1f}%** / {s['qtm_macro_pct']:.1f}% ({s['qtm_killed']}/{s['qtm_total']}) | "
                f"{s['within_quantum_gap_pp']:+.1f}pp | {qsc_s} | "
                f"{s['p3_eqfp']} ({s['p3_modeled_eqfp']} / {s['p3_unseen_transpile_eqfp']}) | +{s['avg_p3_tokens_k']:.1f}k |"
            )

    lines += [
        "",
        "## Table 2: Paired Causal Tests",
        "",
        "| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total (`+:-`, `p`) | McNemar QTM (`+:-`, `p`) |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for grp in (summary["paired_all20"], summary["paired_non_empty_19"]):
        for _, p in grp.items():
            if p["n"] == 0:
                continue
            wp = f"{p['wilcoxon_p_qmut']:.4g}" if p["wilcoxon_p_qmut"] is not None else "N/A"
            mt_, mq_ = p["mcnemar_total"], p["mcnemar_qtm"]
            lines.append(
                f"| `{p['pair']}` | {p['n']} | `{p['delta_qmut_macro_pp']:+.2f}pp` `{p['ci95_qmut_pp']}` | "
                f"`{wp}` | `{p['wtl_qmut']}` | `{mt_['only_a']}:{mt_['only_b']}` (`p={mt_['p']:.4g}`) | "
                f"`{mq_['only_a']}:{mq_['only_b']}` (`p={mq_['p']:.4g}`) |"
            )

    store.atomic_text(out_dir / "B8_NOOBS_REPORT.md", "\n".join(lines) + "\n")

    if is_complete:
        final_hashes: dict[str, str] = {}
        for mi in mods:
            for suf in (".generated.json", ".json", ".py"):
                p = store.path_for(runs_dir, ARM_NAME, mi, suf)
                if p.exists():
                    final_hashes[f"runs_deepseek/{ARM_NAME}/{mi}{suf}"] = sha256_file(p)
        for ex in ("B8_NOOBS_XEB_CLEAN_GRADE.json", "B8_NOOBS_SUMMARY.json", "B8_NOOBS_REPORT.md"):
            ep = out_dir / ex
            if ep.exists():
                final_hashes[ex] = sha256_file(ep)
        fp = runs_dir / store.FREEZE
        if fp.exists():
            final_hashes[f"runs_deepseek/{store.FREEZE}"] = sha256_file(fp)
        store.atomic_json(
            out_dir / store.FINAL,
            {"sealed_at": datetime.now().isoformat(timespec="seconds"), "arm": ARM_NAME, "files": final_hashes},
        )
    return is_complete, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run RQ4 single-variable plug-in ablation B8_plus_NoObs.")
    ap.add_argument("--exp2-dir", type=Path, default=EXP2_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--p3-budget", type=int, default=4)
    ap.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS_FILE)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    exp2_dir = args.exp2_dir.resolve()
    out_dir = args.out_dir.resolve()
    runs_dir = out_dir / "runs_deepseek"
    manifest = store.read_json(exp2_dir / "exp2_manifest.json")
    mutants_raw = store.read_json(exp2_dir / "exp2_frozen_mutants.json")
    mutants_by_mod = mutants_raw.get("mutants_by_module") or mutants_raw

    if args.report_only:
        ok, _ = build_report(exp2_dir, out_dir, runs_dir, manifest, mutants_by_mod, run_posthoc_qsc=True)
        print(f"Report written to {out_dir / 'B8_NOOBS_REPORT.md'} (complete={ok})", flush=True)
        return 0 if ok else 1

    env = load_env(BENCH_DIR / ".env")
    base_url = env.get("OPENAI_BASE_URL") or env.get("DEEPSEEK_BASE_URL") or "https://api.chat.csu.edu.cn/v1"
    keys = _load_api_keys(args.keys_file)
    if not args.dry_run:
        store.require(len(keys) > 0, "No CSU API keys found")

    all_mods = sorted(
        manifest["quantum_modules"],
        key=lambda m: int(m.get("exec_lines", 0)) + 2 * int(m.get("branch_headers", 0)),
        reverse=True,
    )

    if args.dry_run:
        non_empty_cnt = 0
        for m in all_mods:
            code, state, bsha, ne = _load_frozen_agent_base_state(exp2_dir, "B8_plus_QSemCov", m)
            non_empty_cnt += int(ne)
            print(f"  OK {m['module_import']:46s} | len={len(code):6d} | base_tests={len(state['base_test_names']):3d} | sha={bsha[:10]}")
        print(f"[DRY-RUN] Verified 20/20 B8_codex_cli frozen base states ({non_empty_cnt}/20 non-empty), keys={len(keys)}.")
        return 0

    key_pool: queue.Queue[str] = queue.Queue()
    for k in keys:
        key_pool.put(k)
    effective_workers = min(args.workers, len(keys))

    with store.exclusive_directory(runs_dir):
        freeze_id = _write_or_verify_freeze(
            runs_dir, exp2_dir, manifest, mutants_by_mod,
            model=args.model, base_url=base_url, p3_budget=args.p3_budget,
        )
        print(f"[START] {ARM_NAME} freeze_id={freeze_id[:12]} mods={len(all_mods)} workers={effective_workers} keys={len(keys)}", flush=True)

        def _run_one(m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            mi = m["module_import"]
            muts = mutants_by_mod[mi]
            _, base_state, base_id, _ = _load_frozen_agent_base_state(exp2_dir, "B8_plus_QSemCov", m)
            base_names = set(base_state["base_test_names"])

            gen_path = store.path_for(runs_dir, ARM_NAME, mi, ".generated.json")
            if gen_path.exists():
                entry = store.load_checkpoint(runs_dir, ARM_NAME, mi, freeze_id, base_id)
            else:
                base_errs = int((base_state.get("base_meta") or {}).get("llm_error_count", 0) or 0)
                last_code, last_meta = "", {}
                for attempt in range(2):
                    k = key_pool.get()
                    try:
                        code, meta = run_p3_qsemcov_noobs_samebudget(
                            m, base_state, base_url, k, args.model,
                            p3_budget=args.p3_budget, enable_equiv_gate=True,
                        )
                    finally:
                        key_pool.put(k)
                    p3_errs = max(0, int(meta.get("llm_error_count", 0) or 0) - base_errs)
                    last_code, last_meta = code, meta
                    if p3_errs == 0 and code.strip():
                        break
                    print(f"  [RETRY] {ARM_NAME} | {mi}: attempt {attempt+1} p3_errs={p3_errs}", flush=True)
                p3_errs_final = max(0, int(last_meta.get("llm_error_count", 0) or 0) - base_errs)
                store.require(p3_errs_final == 0, f"{ARM_NAME}/{mi}: persistent LLM error (p3_errs={p3_errs_final})")
                entry = store.checkpoint(runs_dir, ARM_NAME, mi, {ARM_NAME: last_code}, last_meta, freeze_id, base_id=base_id)

            rec = _grade_with_xeb_audit(out_dir, runs_dir, entry, m, muts, base_names)
            return mi, rec

        failures: list[str] = []
        done = 0
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            futs = {pool.submit(_run_one, m): m["module_import"] for m in all_mods}
            for fut in as_completed(futs):
                mi = futs[fut]
                try:
                    _, rec = fut.result()
                    done += 1
                    sb = rec.get("passing_only_sandbox") or rec["sandbox"]
                    mu = rec.get("passing_only_mutation") or rec["mutation"]
                    p3 = rec.get("p3_equiv_fp") or {}
                    gm = rec.get("gen_meta") or {}
                    print(
                        f"  [{done:2d}/20] {ARM_NAME} | {mi:42s} | "
                        f"LC={sb.get('valid_line_coverage_pct',0):5.1f}% "
                        f"Mut={mu['killed_total']:2d}/{mu['total_fixed_mutants']:2d} "
                        f"QTM={mu['quantum_killed']:2d}/{mu['quantum_fixed_mutants']:2d} | "
                        f"P3FP={p3.get('p3_total_fp',0)}/{p3.get('p3_total_triggered',0)} | "
                        f"+P3Tok={gm.get('p3_tokens',0)/1000:5.1f}k calls={gm.get('p3_calls_used',0)}",
                        flush=True,
                    )
                    if done % 5 == 0 and done < 20:
                        build_report(exp2_dir, out_dir, runs_dir, manifest, mutants_by_mod, run_posthoc_qsc=False)
                except Exception as exc:
                    failures.append(f"{mi}: {exc}")
                    print(f"  [ERROR] {ARM_NAME} | {mi}: {exc}\n{traceback.format_exc()[-500:]}", flush=True)

        ok, _ = build_report(exp2_dir, out_dir, runs_dir, manifest, mutants_by_mod, run_posthoc_qsc=True)
        print(f"[DONE] ok={ok} failures={len(failures)} report={out_dir / 'B8_NOOBS_REPORT.md'}", flush=True)
        return 0 if (ok and not failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
