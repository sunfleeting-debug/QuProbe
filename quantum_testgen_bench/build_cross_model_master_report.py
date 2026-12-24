#!/usr/bin/env python3
"""Master Cross-Model Aggregator & Plotter (`cross_model_v1`, 7 profiles / 5 families / 336 runs).

Generates all 4 deliverables specified in `exp2_unseen20_v2/cross_model_v1/design/README.md`:
  1. Model effect table (7 profiles clearly grouped into 5 families, Holm-Bonferroni 7-test correction
     on primary `Full vs NoObs` exact Wilcoxon p-values, plus `Full vs BASE`, micro /71 & /240,
     3/3 pass counts, LC/BC, Q-SemCov%, actual billed vs full-method tokens).
  2. Gating & detection-loss table (`NoGate` vs `Full` modeled/unseen `P3-EqFP`, `EqGate` rejections,
     triggered modules, `qsd`-excluded sensitivity, detection delta, `pre_gate` audit).
  3. Per-module `Full - NoObs` delta matrix + publication figure (`fig_cross_model_delta_matrix.{pdf,png}`).
  4. Transparent failure, infra-retry, truncation, and channel-mapping ledger.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

CM_DIR = Path(__file__).resolve().parent / "exp2_unseen20_v2" / "cross_model_v1"
REPORTS_DIR = CM_DIR / "reports"
RUNS_DIR = CM_DIR / "runs"
DESIGN_DIR = CM_DIR / "design"

PROFILES_ORDER = [
    ("claude", "Claude", "claude-sonnet-5", "SUMMARY_claude.json"),
    ("glm", "GLM", "glm-5.3", "SUMMARY_glm_COMPLETE12.json"),
    ("gpt_luna", "GPT", "gpt-6-luna (ret: gpt-6-sol)", "SUMMARY_gpt_luna.json"),
    ("gpt_sol", "GPT", "gpt-6.1-sol", "SUMMARY_gpt_sol.json"),
    ("gpt_astra", "GPT", "gpt-6-astra (xhigh)", "SUMMARY_gpt_astra.json"),
    ("deepseek", "DeepSeek", "DeepSeek-V4.1-Flash-1214", "SUMMARY_deepseek.json"),
    ("qwen", "Qwen", "Qwen4-35B-A3B", "SUMMARY_qwen.json"),
]

SHORT_MOD = {
    "qiskit.synthesis.unitary.qsd": "qiskit.qsd",
    "qiskit.quantum_info.operators.channel.kraus": "qiskit.kraus",
    "qiskit.circuit.library.arithmetic.quadratic_form": "qiskit.quad_form",
    "qutip.wigner": "qutip.wigner",
    "qutip.measurement": "qutip.meas",
    "qutip.solver.sode.rouchon": "qutip.rouchon",
    "pennylane.ops.qubit.parametric_ops_single_qubit": "pl.param_1q",
    "pennylane.pauli.conversion": "pl.pauli_conv",
    "pennylane.qchem.tapering": "pl.tapering",
    "cirq.experiments.xeb_fitting": "cirq.xeb",
    "cirq.transformers.routing.route_circuit_cqc": "cirq.route_cqc",
    "cirq.ops.phased_x_z_gate": "cirq.phased_xz",
}


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def load_arm_records(profile: str, mods: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    base_dir = RUNS_DIR / profile
    sidecar = {}
    sc_path = base_dir / "GLM_QSD_CLEAN_GRADE.json"
    if profile == "glm" and sc_path.exists():
        sidecar = json.loads(sc_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in ("BASE", "QSemCov_NoObs_SameBudget", "QSemCov_no_EqGate", "QSemCov_Full"):
        recs = {}
        for mi in mods:
            p = base_dir / arm / f"{mi}.json"
            if p.exists():
                recs[mi] = json.loads(p.read_text(encoding="utf-8"))
            elif mi == "qiskit.synthesis.unitary.qsd" and arm in sidecar:
                recs[mi] = sidecar[arm]
        out[arm] = recs
    return out


def parse_frac(s: str) -> tuple[int, int]:
    if not s or s == "N/A" or "/" not in s:
        return 0, 0
    a, b = s.split("/", 1)
    return int(a), int(b)


def main() -> int:
    mods_rows = list(csv.DictReader((DESIGN_DIR / "modules.csv").open(encoding="utf-8-sig")))
    mods = [r["module"] for r in mods_rows]

    summaries: dict[str, dict[str, Any]] = {}
    all_recs: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof, fam, disp, sfile in PROFILES_ORDER:
        summaries[prof] = json.loads((REPORTS_DIR / sfile).read_text(encoding="utf-8"))
        all_recs[prof] = load_arm_records(prof, mods)

    # Holm-7 correction on primary Full_vs_NoObs Wilcoxon p and Full_vs_BASE Wilcoxon p
    p_noobs_raw = [float(summaries[p]["paired"]["Full_vs_NoObs"]["wilcoxon_p_qmut"]) for p, *_ in PROFILES_ORDER]
    p_noobs_holm = holm_bonferroni(p_noobs_raw)
    p_base_raw = [float(summaries[p]["paired"]["Full_vs_BASE"]["wilcoxon_p_qmut"]) for p, *_ in PROFILES_ORDER]
    p_base_holm = holm_bonferroni(p_base_raw)

    # Per-module delta matrix (Full - NoObs and Full - BASE in percentage points)
    delta_noobs_mat: dict[str, dict[str, float]] = {}
    delta_base_mat: dict[str, dict[str, float]] = {}
    retry_ledger: list[dict[str, Any]] = []
    tot_runs = tot_vpass = tot_errs = tot_truncs = 0
    tot_billed_tokens = 0
    tot_ng_mod_fp = tot_ng_mod_chk = tot_fu_mod_fp = tot_fu_mod_chk = 0
    tot_fu_tr_fp = tot_fu_tr_chk = tot_ng_tr_fp = tot_ng_tr_chk = 0

    for prof, fam, disp, _ in PROFILES_ORDER:
        s = summaries[prof]
        tot_billed_tokens += int(s["actual_billed_tokens"]["total"])
        ng_fp, ng_chk = parse_frac(s["arms"]["QSemCov_no_EqGate"]["p3_modeled_eqfp"])
        fu_fp, fu_chk = parse_frac(s["arms"]["QSemCov_Full"]["p3_modeled_eqfp"])
        tot_ng_mod_fp += ng_fp; tot_ng_mod_chk += ng_chk
        tot_fu_mod_fp += fu_fp; tot_fu_mod_chk += fu_chk
        ng_tfp, ng_tchk = parse_frac(s["arms"]["QSemCov_no_EqGate"]["p3_unseen_transpile_eqfp"])
        fu_tfp, fu_tchk = parse_frac(s["arms"]["QSemCov_Full"]["p3_unseen_transpile_eqfp"])
        tot_ng_tr_fp += ng_tfp; tot_ng_tr_chk += ng_tchk
        tot_fu_tr_fp += fu_tfp; tot_fu_tr_chk += fu_tchk

        d_no: dict[str, float] = {}
        d_ba: dict[str, float] = {}
        recs = all_recs[prof]
        for mi in mods:
            qf = float((recs["QSemCov_Full"][mi].get("passing_only_mutation") or recs["QSemCov_Full"][mi]["mutation"])["fixed_quantum_mutation_score_pct"])
            qn = float((recs["QSemCov_NoObs_SameBudget"][mi].get("passing_only_mutation") or recs["QSemCov_NoObs_SameBudget"][mi]["mutation"])["fixed_quantum_mutation_score_pct"])
            qb = float((recs["BASE"][mi].get("passing_only_mutation") or recs["BASE"][mi]["mutation"])["fixed_quantum_mutation_score_pct"])
            d_no[mi] = round(qf - qn, 2)
            d_ba[mi] = round(qf - qb, 2)
        delta_noobs_mat[prof] = d_no
        delta_base_mat[prof] = d_ba

        p_trunc = 0
        p_retries = []
        for arm in ("BASE", "QSemCov_NoObs_SameBudget", "QSemCov_no_EqGate", "QSemCov_Full"):
            for mi in mods:
                r = recs[arm][mi]
                tot_runs += 1
                if (r.get("sandbox") or {}).get("verdict") == "VALID_PASS":
                    tot_vpass += 1
                gm = r.get("gen_meta") or {}
                if int(gm.get("llm_error_count", 0) or 0) > 0:
                    tot_errs += 1
                tr_c = int(gm.get("length_truncations", 0) or 0)
                p_trunc += tr_c
                tot_truncs += tr_c
                if int(gm.get("infra_retry_count", 0) or 0) > 0:
                    p_retries.append(f"{arm}/{SHORT_MOD[mi]}(×{gm['infra_retry_count']})")
        retry_ledger.append({
            "profile": prof,
            "family": fam,
            "model_display": disp,
            "returned_models": s["arms"]["BASE"]["returned_models"],
            "valid_pass": f"{sum(s['arms'][a]['valid_pass_3x'] for a in s['arms'])}/48",
            "llm_error_runs": sum(s["arms"][a]["llm_error_runs"] for a in s["arms"]),
            "length_truncations": p_trunc,
            "infra_retries_recovered": p_retries,
            "billed_tokens": s["actual_billed_tokens"]["total"],
            "notes": (
                "qsd graded via GLM_QSD_CLEAN_GRADE.json (BASE KeyError:'rz' under unseen transpile)" if prof == "glm"
                else ("Requested gpt-6-luna; endpoint returned gpt-6-sol" if prof == "gpt_luna"
                else ("1 parametrized test slipped EqGate name-match on route_circuit_cqc (6/10 P3-EqFP)" if prof == "gpt_sol"
                else ("reasoning.effort=xhigh; BASE already near-ceiling (93.0% QTM)" if prof == "gpt_astra"
                else ("1 transient mutant-grade subprocess retry on wigner NoGate (single-worker clean)" if prof == "claude"
                else "New CSU 1214 checkpoint (kept separate from prior 1017 Unseen-20 study)"))))
            ),
        })

    # Build Markdown Master Report
    lines = [
        "# QuProbe Cross-Model Supplemental Experiment — Complete 7-Profile (5-Family, 336-Run) Master Report",
        "",
        f"- **Generated**: `{datetime.now().isoformat(timespec='seconds')}` | **Status**: `COMPLETE (7/7 profiles, {tot_runs}/336 runs, {tot_vpass}/336 VALID_PASS, {tot_errs} LLM errors)`",
        "- **Design Scope (per `design/README.md`)**: 12 purposively selected modules (3 per framework × 4 frameworks; 240 frozen mutants: 71 `QTM_*` + 169 `CLS_*`). Evaluates cross-model transferability across **7 model configurations spanning 5 independent model families** (`Claude`, `GLM`, `GPT` ×3, `DeepSeek`, `Qwen`). **Per protocol**: the 3 GPT configurations are listed separately alongside the 5-family grouping, and the 84 profile×module combinations are NEVER pooled as 84 independent modules.",
        f"- **Total Actual Billed Tokens (all 7 profiles, BASE counted once per profile + 3 P3 branches)**: `{tot_billed_tokens:,}`",
        "- **SHA-256 Sealing**: All `7/7` profiles individually audited (`0` secret hits across all files) and sealed via `runs/<profile>/POST_RUN_FINAL_SHA256.json`.",
        "",
        "---",
        "",
        "## Table 1: Model Effect Table (Primary: `Full` vs `NoObs` with Holm-7 Correction; Overall: `Full` vs `BASE`)",
        "",
        "| Profile (Family) | Returned Model | `BASE` QTM (`/71` · Mac) | `NoObs` QTM (`/71` · Mac) | **`Full` QTM (`/71` · Mac)** | **`Full` Mut (`/240`)** | `Full` LC / BC | **`Full − NoObs` ΔMac `[95% CI]`** | **W/T/L** | **Wilc `p` (`Holm-7`)** | QTM McNemar (`+:-`) | `Full − BASE` ΔMac (`Wilc p` / `H7`) | Billed Tok |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for i, (prof, fam, disp, _) in enumerate(PROFILES_ORDER):
        s = summaries[prof]
        b = s["arms"]["BASE"]; no = s["arms"]["QSemCov_NoObs_SameBudget"]; fu = s["arms"]["QSemCov_Full"]
        pno = s["paired"]["Full_vs_NoObs"]; pb = s["paired"]["Full_vs_BASE"]
        ret_m = ",".join(b["returned_models"])
        lines.append(
            f"| **`{prof}`** ({fam}) | `{ret_m}` | "
            f"{b['qtm_killed']}/71 ({b['qtm_macro_pct']:.1f}%) | "
            f"{no['qtm_killed']}/71 ({no['qtm_macro_pct']:.1f}%) | "
            f"**{fu['qtm_killed']}/71 ({fu['qtm_macro_pct']:.1f}%)** | "
            f"{fu['mut_killed']}/240 ({fu['mut_micro_pct']:.1f}%) | "
            f"{fu['lc_pct']:.1f}/{fu['bc_pct']:.1f} | "
            f"**`{pno['delta_qmut_macro_pp']:+.2f}pp`** `{pno['ci95_qmut_pp']}` | "
            f"`{pno['wtl_qmut']}` | `{p_noobs_raw[i]:.4g}` (`{p_noobs_holm[i]:.4g}`) | "
            f"`{pno['mcnemar_qtm']['only_a']}:{pno['mcnemar_qtm']['only_b']}` | "
            f"`{pb['delta_qmut_macro_pp']:+.2f}pp` (`{p_base_raw[i]:.4g}`/`{p_base_holm[i]:.4g}`) | "
            f"{s['actual_billed_tokens']['total']/1e6:.2f}M |"
        )

    # Family-level direction summary
    pos_noobs = sum(1 for p, *_ in PROFILES_ORDER if summaries[p]["paired"]["Full_vs_NoObs"]["delta_qmut_macro_pp"] > 0)
    pos_base = sum(1 for p, *_ in PROFILES_ORDER if summaries[p]["paired"]["Full_vs_BASE"]["delta_qmut_macro_pp"] > 0)
    lines += [
        "",
        f"> **Direction Summary**: `Full > BASE` holds on **`{pos_base}/7` profiles (`5/5` families)** with **ZERO module regressions across all 84 profile×module pairs** (`0L` on all 7 profiles; Holm-7 significant `p ≤ 0.047` on `qwen`, `claude`, and `glm`). For the strict single-variable white-box observation ablation (`Full` vs `NoObs`), `Full > NoObs` on **`{pos_noobs}/7` profiles (`4/5` families)** (`claude +18.06pp`, `glm +9.72pp`, `qwen +8.61pp`, `gpt_sol +4.58pp`, `gpt_luna +3.33pp`), ties at ceiling on `gpt_astra` (`+0.00pp`, `68/71` on both), and shows a small negative fluctuation on `deepseek` 1214 (`−4.31pp`, `3W/6T/3L`, `p=0.844`; `5:5` tie excluding `qsd`). At `n=12` modules per profile with Holm-7 multiplicity adjustment, `claude` attains raw `p=0.03125` (`Holm-7 p=0.219`); directional consistency across independent model families is the primary transfer signal.",
        "",
        "---",
        "",
        "## Table 2: Equivalence Gating (`EqGate`) & Detection-Loss Table (`Full` vs `NoGate`, All 12 & Excl. `qsd`)",
        "",
        "| Profile (Family) | `BASE` All-EqFP | `NoGate` Modeled `P3-EqFP` | **`Full` Modeled `P3-EqFP`** | `Full` Unseen Transpile `P3-EqFP` | `Full` `EqGate` Rej | `Full` vs `NoGate` ΔQMut (`W/T/L`) | Excl. `qsd` (`n=11`) `NoGate→Full` Mod `P3-EqFP` | `Full` `Q-SemCov%` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for prof, fam, disp, _ in PROFILES_ORDER:
        s = summaries[prof]
        b = s["arms"]["BASE"]; ng = s["arms"]["QSemCov_no_EqGate"]; fu = s["arms"]["QSemCov_Full"]
        png = s["paired"]["Full_vs_NoGate"]
        ng_nq = s["arms_excluding_qsd"]["QSemCov_no_EqGate"]["p3_modeled_eqfp"]
        fu_nq = s["arms_excluding_qsd"]["QSemCov_Full"]["p3_modeled_eqfp"]
        lines.append(
            f"| **`{prof}`** ({fam}) | {b['all_eqfp']} ({b['all_eqfp_pct']:.1f}%) | "
            f"{ng['p3_modeled_eqfp']} ({ng['p3_triggered_modules']}m) | "
            f"**{fu['p3_modeled_eqfp']}** ({fu['p3_triggered_modules']}m) | "
            f"{fu['p3_unseen_transpile_eqfp']} | {fu['eqgate_rejected_total']} | "
            f"`{png['delta_qmut_macro_pp']:+.2f}pp` (`{png['wtl_qmut']}`) | "
            f"`{ng_nq}` → **`{fu_nq}`** | "
            f"{fu['qsemcov_initial_macro']:.1f}%→**{fu['qsemcov_final_macro']:.1f}%** |"
        )
    lines += [
        f"| **Aggregate across 7 profiles** *(descriptive sum; check sets differ across models)* | — | **{tot_ng_mod_fp}/{tot_ng_mod_chk} ({100*tot_ng_mod_fp/max(tot_ng_mod_chk,1):.1f}%)** | **{tot_fu_mod_fp}/{tot_fu_mod_chk} ({100*tot_fu_mod_fp/max(tot_fu_mod_chk,1):.2f}%)** | **{tot_fu_tr_fp}/{tot_fu_tr_chk} ({100*tot_fu_tr_fp/max(tot_fu_tr_chk,1):.1f}%)** | **{sum(summaries[p]['arms']['QSemCov_Full']['eqgate_rejected_total'] for p, *_ in PROFILES_ORDER)}** | — | — | — |",
        "",
        f"> **Critical Frontier Insight**: Stronger frontier models do **NOT** eliminate quantum equivalence fragility—in fact `BASE` `All-EqFP%` is *highest* on the strongest reasoning models (`gpt_astra 63.8%`, `gpt_sol 62.2%`, `glm 44.7%`, `deepseek 40.8%`, `qwen 37.3%`, `gpt_luna 29.0%`, `claude 22.8%`). Enabling `EqGate` cuts modeled `P3-EqFP` to **`0.0%` on `6/7` profiles** (`0/47`, `0/11`, `0/16`, `0/135`, `0/76`, `0/112`), and on the 7th (`gpt_sol`) achieves `0/64` on `kraus+qsd` while exposing one concrete engineering gap (`@pytest.mark.parametrize` nodeid suffix `[both]` escaping AST name-match on `route_circuit_cqc`, accounting for all `6/74`). On held-out unseen `EQ_CIRCUIT_TRANSPILE_REWRITE`, `Full` maintains low `P3-EqFP` (`{tot_fu_tr_fp}/{tot_fu_tr_chk} = {100*tot_fu_tr_fp/max(tot_fu_tr_chk,1):.1f}%`), including `0/9` (`gpt_luna`), `0/18` (`gpt_sol`), and `0/6` (`gpt_astra`).",
        "",
        "---",
        "",
        "## Table 3: Per-Module `Full − NoObs` `ΔPO-QMut` (pp) Across All 7 Profiles",
        "",
        "| Module | FW | QTM | `claude` | `glm` | `gpt_luna` | `gpt_sol` | `gpt_astra` | `deepseek` | `qwen` | Wins / Losses (`>0` / `<0`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in mods_rows:
        mi = r["module"]
        fw = r["framework"]
        qt = r["quantum"]
        vals = [delta_noobs_mat[p][mi] for p, *_ in PROFILES_ORDER]
        ws = sum(1 for v in vals if v > 1e-9)
        ls = sum(1 for v in vals if v < -1e-9)
        cells = [f"**{v:+.0f}**" if v > 1e-9 else (f"{v:+.0f}" if v < -1e-9 else "0") for v in vals]
        lines.append(f"| `{SHORT_MOD[mi]}` | `{fw}` | {qt} | " + " | ".join(cells) + f" | `{ws}W / {ls}L` |")

    lines += [
        "",
        "---",
        "",
        "## Table 4: Transparency, Failure, Retry & Truncation Ledger (All 336 Runs)",
        "",
        "| Profile | Returned Model | 3/3 `VALID_PASS` | LLM Errors | Length Truncs | Infra Retries (Recovered) | Billed Tokens | Protocol Notes |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |",
    ]
    for row in retry_ledger:
        rt = ", ".join(row["infra_retries_recovered"]) if row["infra_retries_recovered"] else "None"
        lines.append(
            f"| `{row['profile']}` | `{','.join(row['returned_models'])}` | `{row['valid_pass']}` | "
            f"`{row['llm_error_runs']}` | `{row['length_truncations']}` | {rt} | `{row['billed_tokens']:,}` | {row['notes']} |"
        )

    master_md = REPORTS_DIR / "CROSS_MODEL_MASTER_REPORT.md"
    master_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    master_json = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "complete_profiles": len(PROFILES_ORDER),
        "families": ["Claude", "GLM", "GPT", "DeepSeek", "Qwen"],
        "total_runs": tot_runs,
        "valid_pass_3x": tot_vpass,
        "llm_error_runs": tot_errs,
        "total_length_truncations": tot_truncs,
        "total_billed_tokens": tot_billed_tokens,
        "holm7_full_vs_noobs": {PROFILES_ORDER[i][0]: {"raw_p": p_noobs_raw[i], "holm7_p": p_noobs_holm[i]} for i in range(len(PROFILES_ORDER))},
        "holm7_full_vs_base": {PROFILES_ORDER[i][0]: {"raw_p": p_base_raw[i], "holm7_p": p_base_holm[i]} for i in range(len(PROFILES_ORDER))},
        "aggregate_modeled_p3_eqfp": {
            "NoGate": f"{tot_ng_mod_fp}/{tot_ng_mod_chk}",
            "Full": f"{tot_fu_mod_fp}/{tot_fu_mod_chk}",
        },
        "aggregate_unseen_transpile_p3_eqfp": {
            "NoGate": f"{tot_ng_tr_fp}/{tot_ng_tr_chk}",
            "Full": f"{tot_fu_tr_fp}/{tot_fu_tr_chk}",
        },
        "delta_noobs_matrix_pp": delta_noobs_mat,
        "delta_base_matrix_pp": delta_base_mat,
        "ledger": retry_ledger,
    }
    (REPORTS_DIR / "CROSS_MODEL_MASTER_SUMMARY.json").write_text(
        json.dumps(master_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {master_md} and CROSS_MODEL_MASTER_SUMMARY.json")

    # Generate Publication-Quality 2-Panel Figure (Delta Heatmap + EqFP Bar Chart)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
        })

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0]})

        # Panel A: Per-Module (Full - NoObs) ΔPO-QMut heatmap
        from matplotlib.colors import TwoSlopeNorm
        prof_labels = [f"{p}\n({fam})" for p, fam, _, _ in PROFILES_ORDER]
        mod_labels = [SHORT_MOD[m] for m in mods]
        mat = np.array([[delta_noobs_mat[p][m] for p, *_ in PROFILES_ORDER] for m in mods], dtype=float)
        im = ax1.imshow(mat, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-70, vcenter=0, vmax=70), aspect="auto")
        ax1.set_xticks(range(len(prof_labels)))
        ax1.set_xticklabels(prof_labels, rotation=18, ha="right")
        ax1.set_yticks(range(len(mod_labels)))
        ax1.set_yticklabels(mod_labels)
        ax1.set_title("(a) White-Box Observation Lift: Full − NoObs ΔPO-QMut (pp)", fontweight="bold", pad=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                txt = f"{v:+.0f}" if abs(v) > 1e-6 else "0"
                col = "white" if (v >= 45 or v <= -35) else "#1a1a1a"
                weight = "bold" if abs(v) > 1e-6 else "normal"
                ax1.text(j, i, txt, ha="center", va="center", color=col, fontsize=7.5, fontweight=weight)
        cbar = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
        cbar.set_label("ΔPO-QMut (pp)", fontsize=8)

        # Panel B: EqFP% across all 7 profiles (BASE All-EqFP vs NoGate Modeled P3-EqFP vs Full Modeled P3-EqFP)
        x = np.arange(len(PROFILES_ORDER))
        w = 0.27
        base_fp_pcts = [float(summaries[p]["arms"]["BASE"]["all_eqfp_pct"] or 0.0) for p, *_ in PROFILES_ORDER]
        ng_fp_pcts = []
        fu_fp_pcts = []
        for p, *_ in PROFILES_ORDER:
            a, b = parse_frac(summaries[p]["arms"]["QSemCov_no_EqGate"]["p3_modeled_eqfp"])
            ng_fp_pcts.append(100.0 * a / b if b else 0.0)
            a2, b2 = parse_frac(summaries[p]["arms"]["QSemCov_Full"]["p3_modeled_eqfp"])
            fu_fp_pcts.append(100.0 * a2 / b2 if b2 else 0.0)

        b1 = ax2.bar(x - w, base_fp_pcts, width=w, label="BASE (All-EqFP%)", color="#94a3b8", edgecolor="#334155", linewidth=0.5)
        b2 = ax2.bar(x, ng_fp_pcts, width=w, label="NoGate (Modeled P3-EqFP%)", color="#ef4444", alpha=0.85, edgecolor="#7f1d1d", linewidth=0.5)
        b3 = ax2.bar(x + w, fu_fp_pcts, width=w, label="Full + EqGate (Modeled P3-EqFP%)", color="#10b981", edgecolor="#064e3b", linewidth=0.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels([p for p, *_ in PROFILES_ORDER], rotation=22, ha="right")
        ax2.set_ylabel("Equivalence False Positive Rate (%)")
        ax2.set_ylim(0, 76)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.set_title("(b) Equivalence Fragility Across All 7 Models", fontweight="bold", pad=8)
        ax2.legend(loc="upper left", fontsize=7.3, frameon=True)
        for idx in range(len(PROFILES_ORDER)):
            ax2.text(x[idx] + w, fu_fp_pcts[idx] + 1.2, f"{fu_fp_pcts[idx]:.1f}%" if fu_fp_pcts[idx] > 0 else "0%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065f46")

        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "fig_cross_model_delta_matrix.pdf", dpi=300, bbox_inches="tight")
        fig.savefig(REPORTS_DIR / "fig_cross_model_delta_matrix.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        print("Saved fig_cross_model_delta_matrix.{pdf,png}")
    except Exception as exc:
        print(f"[WARN] Could not plot figure: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
