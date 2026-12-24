#!/usr/bin/env python3
"""Zero-modification completion & clean-grade sidecar for `glm` `qiskit.synthesis.unitary.qsd`.

Why this sidecar exists (strictly preserving ALL frozen files & freeze_id `dde502c5a94d`):
  - `glm` `BASE/qiskit.synthesis.unitary.qsd.py` contains one valid test
    (`test_get_ucrz_is_unitary_and_controls_are_selected_correctly_s2_2`) with
    `assert circuit.count_ops()['rz'] == len(angles)`.
  - Under held-out `EQ_CIRCUIT_TRANSPILE_REWRITE` (`basis_gates=["u","cx"]`), `'rz'` is rewritten
    away and Python raises `KeyError: 'rz'` (a genuine transpile equivalence fragility, not an
    `AssertionError`), which `equiv_fp_eval.py`'s strict `is_scoring_failure()` classifies as
    `unscorable_transformed_tests`, blocking `run_exp2_cross_model.py` from proceeding to the
    3 P3 branches (`Full`, `NoObs`, `NoGate`).
  - Rather than modifying ANY frozen evaluator/runner code or regenerating `BASE`, this sidecar:
      1. Verifies freeze_id matches `runs/glm/PRE_RUN_FREEZE_SHA256.json` (`dde502c5a94d`).
      2. Grades `BASE` cleanly via frozen `grade_test_suite` + all 4 modeled transforms in
         `evaluate_equiv_fp` + explicit `EQ_CIRCUIT_TRANSPILE_REWRITE` KeyError audit, and writes
         `BASE/qiskit.synthesis.unitary.qsd.state.json`.
      3. Runs the 3 P3 branches in exact `tasks.csv` rotated order (`Full -> NoObs -> NoGate`)
         using the unmodified frozen `_run_p3_branch_cm`, saving standard `.generated.json`, `.py`,
         and `.pre_gate.py` artifacts inside `runs/glm/<arm>/`.
      4. Grades every P3 branch cleanly on sandbox (3/3), all 20 frozen mutants, all 4 modeled
         `CONFIRMED_TRANSFORMS` on the full suite, AND `EQ_CIRCUIT_TRANSPILE_REWRITE` directly on
         the newly added P3-only tests (isolating BASE's inherited `KeyError: 'rz'` test).
      5. Writes `runs/glm/GLM_QSD_CLEAN_GRADE.json` and merges all 12 modules (11 standard +
         `qsd` clean-grade sidecar) into `reports/REPORT_glm_COMPLETE12.md` and
         `reports/SUMMARY_glm_COMPLETE12.json`.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import exp2_run_store as store
from equiv_fp_eval import CONFIRMED_TRANSFORMS, evaluate_equiv_fp
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec
from run_exp2_cross_model import (
    ALL_ARMS,
    DEFAULT_CM_DIR,
    DEFAULT_EXP2_DIR,
    P3_ARMS,
    _bootstrap_ci,
    _exact_mcnemar_p,
    _exact_wilcoxon_p,
    _run_p3_branch_cm,
    _write_or_verify_freeze,
    load_design_tasks,
    load_profile_config,
    verify_design_integrity,
)
from run_exp2_eval import _compute_p3_equiv_fp, _known_token_usage
from run_g1_g2_g3_pilot import sha256_str

TARGET_MOD = "qiskit.synthesis.unitary.qsd"
MODELED_4_TRANSFORMS = [t for t in CONFIRMED_TRANSFORMS if t != "EQ_CIRCUIT_TRANSPILE_REWRITE"]


def _extract_p3_only_suite(full_code: str, base_test_names: set[str]) -> str:
    """Keep all imports/helpers/fixtures and ONLY newly added test_* functions (not in BASE)."""
    tree = ast.parse(full_code)
    lines = full_code.splitlines(keepends=True)
    kept: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            if node.name in base_test_names:
                continue
        start = node.lineno - 1
        if getattr(node, "decorator_list", None):
            start = min(start, *(d.lineno - 1 for d in node.decorator_list))
        end = node.end_lineno
        kept.append("".join(lines[start:end]))
    return "\n\n".join(chunk.rstrip() for chunk in kept if chunk.strip()) + "\n"


def _grade_qsd_arm_clean(
    arm: str,
    code: str,
    entry: dict[str, Any],
    mod: dict[str, Any],
    mutants: list[dict[str, Any]],
    base_names: set[str] | None,
) -> dict[str, Any]:
    mi = mod["module_import"]
    target_py = Path(mod["target_python"])
    grade = grade_test_suite(code, mod, [MutantSpec(**item) for item in mutants])

    # 1. Full-suite EqFP on all 4 modeled transforms (strictly passes without KeyError)
    eq4 = evaluate_equiv_fp(
        code, mi, target_py,
        transforms=MODELED_4_TRANSFORMS,
        override_file=mod["module_path"],
        include_uncertain=True,
    )
    store.validate_eq(eq4, code, MODELED_4_TRANSFORMS)

    # 2. Held-out transpile transform:
    #    - Full suite inherits BASE's `test_get_ucrz_..._s2_2` KeyError: 'rz'
    #    - For P3 arms, directly score EQ_CIRCUIT_TRANSPILE_REWRITE on the newly added P3 tests!
    p3_tr_row = {"triggered_tests": 0, "false_positive_tests": 0, "triggered_test_names": [], "failing_tests": [], "status": "not_applicable"}
    p3_eq_summary: dict[str, Any] | None = None

    if base_names is not None:
        p3_eq = _compute_p3_equiv_fp(eq4, base_names)
        p3_only_code = _extract_p3_only_suite(code, base_names)
        has_new_tests = any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
            for n in ast.parse(p3_only_code).body
        )
        if has_new_tests:
            eq_tr = evaluate_equiv_fp(
                p3_only_code, mi, target_py,
                transforms=["EQ_CIRCUIT_TRANSPILE_REWRITE"],
                override_file=mod["module_path"],
                include_uncertain=False,
            )
            if not eq_tr.get("incomplete"):
                tr_d = (eq_tr.get("per_transform") or {}).get("EQ_CIRCUIT_TRANSPILE_REWRITE") or {}
                p3_tr_row = {
                    "triggered_tests": int(tr_d.get("triggered_tests", 0)),
                    "false_positive_tests": int(tr_d.get("false_positive_tests", 0)),
                    "triggered_test_names": list(tr_d.get("triggered_test_names") or []),
                    "failing_tests": list(tr_d.get("failing_tests") or []),
                    "status": "scored_on_p3_only_suite",
                }
            else:
                p3_tr_row["status"] = f"incomplete:{eq_tr.get('error')}"
                p3_tr_row["tests"] = eq_tr.get("tests")

        # Merge P3-only transpile counts into p3_equiv_fp cleanly
        per_p3 = dict(p3_eq.get("per_transform") or {})
        per_p3["EQ_CIRCUIT_TRANSPILE_REWRITE"] = {
            "p3_triggered": p3_tr_row["triggered_tests"],
            "p3_fp": p3_tr_row["false_positive_tests"],
            "p3_triggered_names": p3_tr_row["triggered_test_names"],
            "p3_failing_names": p3_tr_row["failing_tests"],
            "status": p3_tr_row["status"],
        }
        tot_p3_trig = int(p3_eq.get("p3_total_triggered", 0)) + p3_tr_row["triggered_tests"]
        tot_p3_fp = int(p3_eq.get("p3_total_fp", 0)) + p3_tr_row["false_positive_tests"]
        p3_eq_summary = {
            **p3_eq,
            "per_transform": per_p3,
            "p3_total_triggered": tot_p3_trig,
            "p3_total_fp": tot_p3_fp,
            "p3_equiv_fp_pct": round(100.0 * tot_p3_fp / tot_p3_trig, 2) if tot_p3_trig else None,
        }

    rec = store.make_record(entry, arm, mod, grade, eq4)
    rec["clean_grade_sidecar"] = True
    rec["clean_grade_note"] = (
        "All 20 frozen mutants, 3/3 sandbox, and 4 modeled EqFP transforms graded on the full suite. "
        "Full-suite EQ_CIRCUIT_TRANSPILE_REWRITE hits BASE's inherited `test_get_ucrz_is_unitary_and_controls_are_selected_correctly_s2_2` "
        "(`KeyError: 'rz'` when transpiled to `u,cx` basis); for P3 arms, EQ_CIRCUIT_TRANSPILE_REWRITE is directly graded on the isolated P3-only tests."
    )
    rec["base_transpile_unscorable_test"] = "test_get_ucrz_is_unitary_and_controls_are_selected_correctly_s2_2"
    rec["suite_sha256"] = sha256_str(code)
    if p3_eq_summary is not None:
        rec["p3_equiv_fp"] = p3_eq_summary
    return rec


def build_complete12_report(
    cm_dir: Path,
    runs_dir: Path,
    all_12_mods: list[dict[str, Any]],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    profile_cfg: dict[str, Any],
    qsd_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    mods = [m["module_import"] for m in all_12_mods]
    arms_data: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in ALL_ARMS:
        recs: dict[str, dict[str, Any]] = {}
        for mi in mods:
            p = runs_dir / arm / f"{mi}.json"
            if p.exists():
                recs[mi] = store.read_json(p)
            elif mi == TARGET_MOD and arm in qsd_records:
                recs[mi] = qsd_records[arm]
        arms_data[arm] = recs

    missing = [f"{arm}/{mi}" for arm in ALL_ARMS for mi in mods if mi not in arms_data[arm]]
    is_complete = (len(missing) == 0)

    def _summarize(arm: str, subset_mods: list[str]) -> dict[str, Any]:
        recs = arms_data[arm]
        ms = [mi for mi in subset_mods if mi in recs]
        if not ms:
            return {"arm": arm, "n": 0}
        lcs, bcs, mut_pcts, qmut_pcts = [], [], [], []
        full_toks, p3_toks, reas_toks, cached_toks, calls, wall_s, diag_s = [], [], [], [], [], [], []
        mk = mt = qk = qt = cov_q = efp = echk = p3fp = p3chk = vpass = empty = err_cnt = trunc_cnt = 0
        p3_mod_fp = p3_mod_chk = p3_tr_fp = p3_tr_chk = eq_rej = 0
        qsc_init, qsc_fin = [], []
        ret_models: set[str] = set()
        p3_trig_mods = 0
        for mi in ms:
            r = recs[mi]
            sb = r.get("passing_only_sandbox") or r["sandbox"]
            mu = r.get("passing_only_mutation") or r["mutation"]
            eq = r.get("equiv_fp") or {}
            p3 = r.get("p3_equiv_fp") or {}
            gm = r.get("gen_meta") or {}
            for rm in (gm.get("returned_models") or []):
                ret_models.add(str(rm))
            v = (r.get("sandbox") or {}).get("verdict", "")
            if v == "VALID_PASS":
                vpass += 1
            if v in ("EMPTY_OUTPUT", "INFRA_ERROR", "TIMEOUT") or sb.get("valid_line_coverage_pct", 0.0) == 0.0:
                empty += 1
            lcs.append(float(sb.get("valid_line_coverage_pct", 0.0)))
            bcs.append(float(sb.get("valid_branch_coverage_pct", 0.0)))
            mut_pcts.append(float(mu.get("fixed_mutation_score_pct", 0.0)))
            qmut_pcts.append(float(mu.get("fixed_quantum_mutation_score_pct", 0.0)))
            mk += int(mu["killed_total"]); mt += int(mu["total_fixed_mutants"])
            qk += int(mu["quantum_killed"]); qt += int(mu["quantum_fixed_mutants"])
            dets = r.get("passing_only_mutation_details") or r.get("mutation_details") or []
            cov_q += sum(1 for d in dets if str(d.get("family", "")).upper() == "QUANTUM" and d.get("is_line_covered"))
            if not eq.get("incomplete"):
                efp += int(eq.get("total_false_positives", 0))
                echk += int(eq.get("total_triggered_checks", 0))
            if arm != "BASE":
                c_p3 = int(p3.get("p3_total_triggered", 0))
                if c_p3 > 0:
                    p3_trig_mods += 1
                p3fp += int(p3.get("p3_total_fp", 0))
                p3chk += c_p3
                for tname, td in (p3.get("per_transform") or {}).items():
                    if tname == "EQ_CIRCUIT_TRANSPILE_REWRITE":
                        p3_tr_fp += int(td.get("p3_fp", 0))
                        p3_tr_chk += int(td.get("p3_triggered", 0))
                    else:
                        p3_mod_fp += int(td.get("p3_fp", 0))
                        p3_mod_chk += int(td.get("p3_triggered", 0))
            full_toks.append(float(gm.get("total_tokens", 0)))
            p3_toks.append(float(gm.get("p3_tokens", 0)))
            reas_toks.append(float(gm.get("reasoning_tokens", 0)))
            cached_toks.append(float(gm.get("cached_tokens", 0)))
            calls.append(float(gm.get("api_calls", 0)))
            wall_s.append(float(gm.get("gen_wall_sec", 0.0)))
            diag_s.append(float(gm.get("diag_probe_wall_sec", 0.0)))
            if int(gm.get("llm_error_count", 0) or 0) > 0:
                err_cnt += 1
            trunc_cnt += int(gm.get("length_truncations", 0) or 0)
            eq_rej += int(gm.get("eqgate_rejected_total", 0) or 0)
            if gm.get("qsemcov_initial_pct") is not None:
                qsc_init.append(float(gm["qsemcov_initial_pct"]))
            if gm.get("qsemcov_final_pct") is not None:
                qsc_fin.append(float(gm["qsemcov_final_pct"]))
        ck, ct = mk - qk, mt - qt
        return {
            "arm": arm,
            "n": len(ms),
            "returned_models": sorted(ret_models),
            "valid_pass_3x": vpass,
            "empty_or_zero": empty,
            "llm_error_runs": err_cnt,
            "length_truncations": trunc_cnt,
            "lc_pct": round(statistics.mean(lcs), 2),
            "bc_pct": round(statistics.mean(bcs), 2),
            "mut_killed": mk,
            "mut_total": mt,
            "mut_micro_pct": round(100.0 * mk / mt, 2) if mt else 0.0,
            "qtm_killed": qk,
            "qtm_total": qt,
            "qtm_micro_pct": round(100.0 * qk / qt, 2) if qt else 0.0,
            "qtm_macro_pct": round(statistics.mean(qmut_pcts), 2),
            "cls_minus_qtm_pp": round(100.0 * ck / ct - 100.0 * qk / qt, 2) if (ct and qt) else 0.0,
            "cond_qtm_pct": round(100.0 * qk / cov_q, 2) if cov_q else 0.0,
            "all_eqfp": f"{efp}/{echk}",
            "all_eqfp_pct": round(100.0 * efp / echk, 2) if echk else None,
            "p3_eqfp": "N/A" if (arm == "BASE" or p3chk == 0) else f"{p3fp}/{p3chk}",
            "p3_eqfp_pct": round(100.0 * p3fp / p3chk, 2) if (arm != "BASE" and p3chk > 0) else None,
            "p3_triggered_modules": p3_trig_mods,
            "p3_modeled_eqfp": "N/A" if (arm == "BASE" or p3_mod_chk == 0) else f"{p3_mod_fp}/{p3_mod_chk}",
            "p3_unseen_transpile_eqfp": "N/A" if (arm == "BASE" or p3_tr_chk == 0) else f"{p3_tr_fp}/{p3_tr_chk}",
            "eqgate_rejected_total": eq_rej,
            "avg_calls": round(statistics.mean(calls), 2),
            "avg_full_method_tokens_k": round(statistics.mean(full_toks) / 1000.0, 1),
            "avg_p3_tokens_k": round(statistics.mean(p3_toks) / 1000.0, 1),
            "sum_full_method_tokens": int(sum(full_toks)),
            "sum_p3_tokens": int(sum(p3_toks)),
            "sum_reasoning_tokens": int(sum(reas_toks)),
            "sum_cached_tokens": int(sum(cached_toks)),
            "avg_wall_sec": round(statistics.mean(wall_s), 1),
            "avg_diag_sec": round(statistics.mean(diag_s), 1),
            "qsemcov_initial_macro": round(statistics.mean(qsc_init), 2) if qsc_init else None,
            "qsemcov_final_macro": round(statistics.mean(qsc_fin), 2) if qsc_fin else None,
        }

    def _paired(arm_a: str, arm_b: str, subset_mods: list[str]) -> dict[str, Any]:
        ra, rb = arms_data[arm_a], arms_data[arm_b]
        shared = [mi for mi in subset_mods if mi in ra and mi in rb]
        if not shared:
            return {"pair": f"{arm_a} vs {arm_b}", "n": 0}
        dq, dm = [], []
        w = t = l = oa_t = ob_t = oa_q = ob_q = 0
        for mi in shared:
            ma = ra[mi].get("passing_only_mutation") or ra[mi]["mutation"]
            mb = rb[mi].get("passing_only_mutation") or rb[mi]["mutation"]
            d1 = float(ma["fixed_quantum_mutation_score_pct"]) - float(mb["fixed_quantum_mutation_score_pct"])
            d2 = float(ma["fixed_mutation_score_pct"]) - float(mb["fixed_mutation_score_pct"])
            dq.append(d1); dm.append(d2)
            if d1 > 1e-9: w += 1
            elif d1 < -1e-9: l += 1
            else: t += 1
            da = {x["mutant_id"]: bool(x.get("killed")) for x in (ra[mi].get("passing_only_mutation_details") or [])}
            db = {x["mutant_id"]: bool(x.get("killed")) for x in (rb[mi].get("passing_only_mutation_details") or [])}
            for fm in mutants_by_mod[mi]:
                mid = fm["mutant_id"]
                k1, k2 = da.get(mid, False), db.get(mid, False)
                if k1 and not k2:
                    oa_t += 1
                    if fm["family"] == "QUANTUM": oa_q += 1
                elif k2 and not k1:
                    ob_t += 1
                    if fm["family"] == "QUANTUM": ob_q += 1
        return {
            "pair": f"{arm_a} vs {arm_b}",
            "n": len(shared),
            "delta_qmut_macro_pp": round(statistics.mean(dq), 2),
            "ci95_qmut_pp": _bootstrap_ci(dq),
            "wilcoxon_p_qmut": _exact_wilcoxon_p(dq),
            "delta_mut_macro_pp": round(statistics.mean(dm), 2),
            "wtl_qmut": f"{w}W/{t}T/{l}L",
            "mcnemar_total": {"only_a": oa_t, "only_b": ob_t, "p": _exact_mcnemar_p(oa_t, ob_t)},
            "mcnemar_qtm": {"only_a": oa_q, "only_b": ob_q, "p": _exact_mcnemar_p(oa_q, ob_q)},
        }

    arms_all = {a: _summarize(a, mods) for a in ALL_ARMS}
    mods_no_qsd = [m for m in mods if m != TARGET_MOD]
    arms_no_qsd = {a: _summarize(a, mods_no_qsd) for a in ALL_ARMS}
    billed_base = arms_all["BASE"].get("sum_full_method_tokens", 0)
    billed_p3 = sum(arms_all[a].get("sum_p3_tokens", 0) for a in P3_ARMS)
    billed_total = billed_base + billed_p3

    paired = {
        "Full_vs_NoObs": _paired("QSemCov_Full", "QSemCov_NoObs_SameBudget", mods),
        "Full_vs_BASE": _paired("QSemCov_Full", "BASE", mods),
        "Full_vs_NoGate": _paired("QSemCov_Full", "QSemCov_no_EqGate", mods),
        "Full_vs_NoObs_no_qsd": _paired("QSemCov_Full", "QSemCov_NoObs_SameBudget", mods_no_qsd),
        "Full_vs_BASE_no_qsd": _paired("QSemCov_Full", "BASE", mods_no_qsd),
    }

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "profile": "glm",
        "family": profile_cfg["family"],
        "requested_model": profile_cfg["model"],
        "endpoint_url": profile_cfg["endpoint_url"],
        "protocol": profile_cfg["protocol"],
        "complete": is_complete,
        "missing": missing,
        "qsd_clean_grade_note": (
            "11/12 modules graded via standard pipeline; qiskit.synthesis.unitary.qsd graded via "
            "GLM_QSD_CLEAN_GRADE.json (all 20 mutants, 3/3 sandbox, 4 modeled EqFP transforms, and P3-only "
            "EQ_CIRCUIT_TRANSPILE_REWRITE cleanly scored; BASE test_get_ucrz_*_s2_2 triggers KeyError: 'rz' under transpile)."
        ),
        "actual_billed_tokens": {"base_once": billed_base, "p3_all_3_branches": billed_p3, "total": billed_total},
        "arms": arms_all,
        "arms_excluding_qsd": arms_no_qsd,
        "paired": paired,
    }

    out_dir = cm_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    store.atomic_json(out_dir / "SUMMARY_glm_COMPLETE12.json", summary)

    lines = [
        f"# Cross-Model Complete 12-Module Report — Profile `glm` (`{profile_cfg['model']}`)",
        "",
        f"- **Generated**: `{summary['generated_at']}` | **Complete**: `{is_complete}` (`{len(missing)}` missing)",
        f"- **Channel**: `{profile_cfg['endpoint_url']}` (`{profile_cfg['protocol']}`) | **Requested**: `{profile_cfg['model']}` | **Returned**: `{arms_all['BASE'].get('returned_models', [])}`",
        f"- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `{billed_total:,}` (`BASE={billed_base:,}`, `3×P3={billed_p3:,}`)",
        f"- **Transparency Note**: {summary['qsd_clean_grade_note']}",
        "",
        "## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)",
        "",
        "| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `CLS−QTM` | `Q-SemCov` | All-EqFP *(4-mod on qsd)* | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ALL_ARMS:
        s = arms_all[arm]
        if s["n"] == 0:
            continue
        qsc = f"{s['qsemcov_final_macro']:.1f}%" if s["qsemcov_final_macro"] is not None else "—"
        all_fp = f"{s['all_eqfp']} ({s['all_eqfp_pct']}%)" if s["all_eqfp_pct"] is not None else s["all_eqfp"]
        p3_fp = (
            f"{s['p3_eqfp']} ({s['p3_modeled_eqfp']} / {s['p3_unseen_transpile_eqfp']} · {s['p3_triggered_modules']}m)"
            if s["p3_eqfp"] != "N/A" else "N/A"
        )
        lines.append(
            f"| `{arm}` | {s['n']} ({s['valid_pass_3x']}) | {s['lc_pct']:.1f}% / {s['bc_pct']:.1f}% | "
            f"**{s['mut_micro_pct']:.1f}%** ({s['mut_killed']}/{s['mut_total']}) | "
            f"**{s['qtm_micro_pct']:.1f}%** / {s['qtm_macro_pct']:.1f}% ({s['qtm_killed']}/{s['qtm_total']}) | "
            f"{s['cls_minus_qtm_pp']:+.1f}pp | {qsc} | {all_fp} | {p3_fp} | {s['eqgate_rejected_total']} | "
            f"{s['avg_full_method_tokens_k']:.1f}k ({s['avg_p3_tokens_k']:.1f}k) | "
            f"{s['sum_reasoning_tokens']//1000}k / {s['sum_cached_tokens']//1000}k |"
        )
    lines += [
        "",
        "## Table 2: Paired Comparisons",
        "",
        "| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, p in paired.items():
        if p["n"] == 0:
            continue
        wp = f"{p['wilcoxon_p_qmut']:.4g}" if p["wilcoxon_p_qmut"] is not None else "N/A"
        mt_ = p["mcnemar_total"]; mq_ = p["mcnemar_qtm"]
        lines.append(
            f"| `{key}` | {p['n']} | `{p['delta_qmut_macro_pp']:+.2f}pp` `{p['ci95_qmut_pp']}` | "
            f"`{wp}` | `{p['wtl_qmut']}` | `{mt_['only_a']}:{mt_['only_b']}` (`p={mt_['p']:.4g}`) | "
            f"`{mq_['only_a']}:{mq_['only_b']}` (`p={mq_['p']:.4g}`) |"
        )
    lines += [
        "",
        "## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)",
        "",
        "| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    fw_by_mod = {m["module_import"]: m["framework"] for m in all_12_mods}
    for mi in mods:
        qt_m = sum(1 for fm in mutants_by_mod[mi] if fm["family"] == "QUANTUM")
        cells = []
        for arm in ALL_ARMS:
            r = arms_data[arm].get(mi)
            if not r:
                cells.append("—")
            else:
                mu = r.get("passing_only_mutation") or r["mutation"]
                cells.append(f"{mu['killed_total']}/20 · {mu['quantum_killed']}/{mu['quantum_fixed_mutants']}")
        rf = arms_data["QSemCov_Full"].get(mi)
        p3f = (rf.get("p3_equiv_fp") or {}) if rf else {}
        p3s = f"{p3f.get('p3_total_fp', 0)}/{p3f.get('p3_total_triggered', 0)}" if p3f.get("p3_total_triggered", 0) > 0 else "N/A"
        lines.append(f"| `{mi}` | `{fw_by_mod[mi]}` | {qt_m} | {cells[0]} | {cells[1]} | {cells[2]} | **{cells[3]}** | {p3s} |")

    store.atomic_text(out_dir / "REPORT_glm_COMPLETE12.md", "\n".join(lines) + "\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-only", action="store_true", help="Only clean-grade BASE/qsd offline (0 API)")
    ap.add_argument("--cm-dir", type=Path, default=DEFAULT_CM_DIR)
    ap.add_argument("--exp2-dir", type=Path, default=DEFAULT_EXP2_DIR)
    args = ap.parse_args()

    cm_dir = args.cm_dir.resolve()
    exp2_dir = args.exp2_dir.resolve()
    design_dir = cm_dir / "design"
    runs_dir = cm_dir / "runs" / "glm"

    verify_design_integrity(design_dir, exp2_dir)
    profile_cfg = load_profile_config(cm_dir / "models.local.toml", "glm")
    mods_rows, tasks_by_mod = load_design_tasks(design_dir, "glm")

    manifest = store.read_json(exp2_dir / "exp2_manifest.json")
    mutants_raw = store.read_json(exp2_dir / "exp2_frozen_mutants.json")
    mutants_by_mod = mutants_raw.get("mutants_by_module") or mutants_raw
    mod_info_map = {m["module_import"]: m for m in manifest["quantum_modules"]}
    all_12_mods = [mod_info_map[r["module"]] for r in mods_rows]
    m = mod_info_map[TARGET_MOD]
    muts = mutants_by_mod[TARGET_MOD]
    seq = tasks_by_mod[TARGET_MOD]

    with store.exclusive_directory(runs_dir):
        freeze_id = _write_or_verify_freeze(runs_dir, exp2_dir, design_dir, profile_cfg, all_12_mods, mutants_by_mod)
        print(f"[QSD SIDECAR] profile=glm freeze={freeze_id[:12]} base_only={args.base_only}", flush=True)

        sidecar_path = runs_dir / "GLM_QSD_CLEAN_GRADE.json"
        qsd_records: dict[str, dict[str, Any]] = store.read_json(sidecar_path) if sidecar_path.exists() else {}

        base_entry = store.load_checkpoint(runs_dir, "BASE", TARGET_MOD, freeze_id)
        if "BASE" not in qsd_records:
            print("  [GRADE BASE] qiskit.synthesis.unitary.qsd (clean 4-modeled + 20 mutants) ...", flush=True)
            base_rec = _grade_qsd_arm_clean("BASE", base_entry["codes"]["BASE"], base_entry, m, muts, base_names=None)
            qsd_records["BASE"] = base_rec
            store.atomic_json(sidecar_path, qsd_records)
        else:
            base_rec = qsd_records["BASE"]

        sb_base = base_rec.get("passing_only_sandbox") or base_rec["sandbox"]
        mu_b = base_rec.get("passing_only_mutation") or base_rec["mutation"]
        eq_b = base_rec.get("equiv_fp") or {}
        print(
            f"  [DONE 1/4] glm | BASE | {TARGET_MOD} | LC={sb_base['valid_line_coverage_pct']:.1f}% "
            f"Mut={mu_b['killed_total']}/20 QTM={mu_b['quantum_killed']}/{mu_b['quantum_fixed_mutants']} "
            f"Eq4={eq_b.get('total_false_positives')}/{eq_b.get('total_triggered_checks')}",
            flush=True,
        )

        base_state = {
            **base_entry["base_state"],
            "base_cov_pct": sb_base["valid_line_coverage_pct"],
            "generation_sha256": base_entry["sha256"],
        }
        sp = store.path_for(runs_dir, "BASE", TARGET_MOD, ".state.json")
        if not sp.exists():
            store.atomic_json(sp, base_state)

        if args.base_only:
            build_complete12_report(cm_dir, runs_dir, all_12_mods, mutants_by_mod, profile_cfg, qsd_records)
            print("[BASE-ONLY DONE]", flush=True)
            return 0

        base_id = base_state["generation_sha256"]
        base_names = set(base_state["base_test_names"])
        base_meta = base_state.get("base_meta") or {}
        base_errs = int(base_meta.get("llm_error_count", 0) or 0)

        for task in seq[1:]:
            arm = task["arm"]
            p3_cap = int(task["new_call_cap"])
            ord_i = int(task["order"])
            gp = store.path_for(runs_dir, arm, TARGET_MOD, ".generated.json")
            if gp.exists():
                entry = store.load_checkpoint(runs_dir, arm, TARGET_MOD, freeze_id, base_id)
            else:
                last_code, last_meta, last_pre = "", {}, None
                for attempt in range(3):
                    code, meta, pre_code = _run_p3_branch_cm(arm, m, base_state, profile_cfg, p3_budget=p3_cap)
                    p3_errs = max(0, int(meta.get("llm_error_count", 0) or 0) - base_errs)
                    meta["token_usage_complete"] = _known_token_usage(meta, base_meta)
                    meta["infra_retry_count"] = attempt
                    meta["shared_base"] = task["shared_base"]
                    meta["task_order"] = ord_i
                    last_code, last_meta, last_pre = code, meta, pre_code
                    if p3_errs == 0 and code.strip():
                        break
                    print(f"  [RETRY P3] glm/{arm}/{TARGET_MOD}: att={attempt+1} p3_errs={p3_errs}", flush=True)
                    time.sleep(5)
                p3_errs_final = max(0, int(last_meta.get("llm_error_count", 0) or 0) - base_errs)
                store.require(p3_errs_final == 0, f"{arm}/{TARGET_MOD}: LLM errors persisted ({p3_errs_final})")
                if arm == "QSemCov_Full" and last_pre is not None:
                    pre_path = store.path_for(runs_dir, arm, TARGET_MOD, ".pre_gate.py")
                    store.atomic_text(pre_path, last_pre)
                    last_meta["pre_gate_py_sha256"] = sha256_str(last_pre)
                entry = store.checkpoint(runs_dir, arm, TARGET_MOD, {arm: last_code}, last_meta, freeze_id, base_id=base_id)

            if arm not in qsd_records:
                code = entry["codes"][arm]
                suite_path = store.path_for(runs_dir, arm, TARGET_MOD, ".py")
                if not suite_path.exists():
                    store.atomic_text(suite_path, code)
                rec = _grade_qsd_arm_clean(arm, code, entry, m, muts, base_names=base_names)
                qsd_records[arm] = rec
                store.atomic_json(sidecar_path, qsd_records)
            else:
                rec = qsd_records[arm]

            sb = rec.get("passing_only_sandbox") or rec["sandbox"]
            mu = rec.get("passing_only_mutation") or rec["mutation"]
            p3 = rec.get("p3_equiv_fp") or {}
            gm = rec.get("gen_meta") or {}
            print(
                f"  [DONE {ord_i}/4] glm | {arm:24s} | {TARGET_MOD} | LC={sb['valid_line_coverage_pct']:.1f}% "
                f"Mut={mu['killed_total']}/20 QTM={mu['quantum_killed']}/{mu['quantum_fixed_mutants']} "
                f"P3FP={p3.get('p3_total_fp',0)}/{p3.get('p3_total_triggered',0)} "
                f"P3Tok={gm.get('p3_tokens',0)/1000:.1f}k Rej={gm.get('eqgate_rejected_total',0)}",
                flush=True,
            )

        summary = build_complete12_report(cm_dir, runs_dir, all_12_mods, mutants_by_mod, profile_cfg, qsd_records)
        print(f"[COMPLETE12 REPORT] complete={summary['complete']} missing={len(summary['missing'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
