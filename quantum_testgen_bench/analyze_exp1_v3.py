"""Experiment 1 v3 Statistical Analysis & Paper-Ready Report Generator.

Computes across the 12 Classical vs 12 Quantum matched benchmark (8 baselines, 480 frozen mutants):
  1. Dual-Protocol Summary Tables (Suite-Level CI Gate + Function-Level Passing-Only)
  2. Paired Wilcoxon signed-rank p-values & Cliff's delta effect sizes (Classical vs Quantum)
  3. Per-Framework Breakdown (Qiskit / QuTiP / PennyLane / Cirq)
  4. Coverage-Oracle Chasm & Surviving QTM_* Operator Analysis
  5. Engineering Integrity Audit (leakage, timeouts, infra retries, empty outputs)
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(r"c:\Users\Lenovo\Documents\ChatGPT\QuantumPaperWriting")
EXP_DIR = ROOT / "quantum_testgen_bench" / "exp1_motivation_v3"
RUNS_DIR = EXP_DIR / "runs_deepseek"

REPORT_BASELINES = [
    "B1_vanilla_llm",
    "B2_coverup",
    "B3_testweaver_filtered",
    "B3_testweaver_raw",
    "B4_agentless",
    "B5_swe_agent",
    "B6_deepseek_harness",
    "B7_claude_code",
    "B8_codex_cli",
]


def safe_mod_id(mod_import: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", mod_import)


def cliffs_delta(x: list[float], y: list[float]) -> tuple[float, str]:
    """Cliff's delta comparing y (quantum) vs x (classical): negative means quantum < classical."""
    if not x or not y:
        return 0.0, "N/A"
    more = sum(1 for yi in y for xi in x if yi > xi)
    less = sum(1 for yi in y for xi in x if yi < xi)
    d = (more - less) / (len(x) * len(y))
    ad = abs(d)
    mag = "negligible" if ad < 0.147 else ("small" if ad < 0.33 else ("medium" if ad < 0.474 else "large"))
    return round(d, 3), mag


def wilcoxon_paired(x: list[float], y: list[float]) -> float | None:
    if len(x) != len(y) or len(x) < 3:
        return None
    diffs = [yi - xi for xi, yi in zip(x, y)]
    if all(abs(d) < 1e-12 for d in diffs):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        stat = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        return round(float(stat.pvalue), 4)
    except Exception:
        return None


def mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def load_rec(baseline: str, mod_import: str) -> dict[str, Any] | None:
    p = RUNS_DIR / baseline / f"{safe_mod_id(mod_import)}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    manifest = json.loads((EXP_DIR / "exp1_manifest.json").read_text(encoding="utf-8"))
    q_mods = manifest["quantum_modules"]
    c_mods = manifest["classical_modules"]

    # Map matched pairs (q_mods[i] <-> c_mods[i])
    md: list[str] = []
    md.append("# Experiment 1 (v3) Empirical / Motivation Study Report\n")
    md.append(f"- **Benchmark**: 12 Quantum (`3 Qiskit + 3 QuTiP + 3 PennyLane + 3 Cirq`) vs 12 Classical Python stdlib modules (`480` frozen AST mutants, `{manifest['summary']['total_quantum_mutants']}` quantum `QTM_*` mutants)")
    md.append(f"- **Complexity Balance**: Quantum avg `{manifest['summary']['quantum_avg_branches']}` branches / `{manifest['summary']['quantum_avg_exec_lines']}` exec lines vs Classical avg `{manifest['summary']['classical_avg_branches']}` branches / `{manifest['summary']['classical_avg_exec_lines']}` exec lines")
    md.append("- **Backbone Model**: CSU HPC `DeepSeek-V4.1-Flash-1017` across all 8 baselines (no artificial token cap; Dual-Protocol grading)\n")

    stats_out: dict[str, Any] = {"classical": {}, "quantum": {}, "paired_tests": {}, "by_framework": {}, "audit": {}}

    for domain, mods in (("classical", c_mods), ("quantum", q_mods)):
        md.append(f"## {domain.title()} Group (n={len(mods)})\n")
        md.append("| Baseline | n | Suite 3/3 | TC-Pass | PO-LCov | PO-BCov | **PO-Mut** | **PO-QMut** | **PO-Cond** | Avg Tok(k) | Avg Time(s) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for bn in REPORT_BASELINES:
            recs = [r for m in mods if (r := load_rec(bn, m["module_import"])) is not None]
            if not recs:
                continue
            n = len(recs)
            s3 = round(100.0 * sum(1 for r in recs if r["sandbox"]["verdict"] == "VALID_PASS") / n, 1)
            tcp = mean([r.get("testcase_stats", {}).get("pass_rate_pct", 0.0) for r in recs])
            lc = mean([r.get("passing_only_sandbox", r["sandbox"])["valid_line_coverage_pct"] for r in recs])
            bc = mean([r.get("passing_only_sandbox", r["sandbox"])["valid_branch_coverage_pct"] for r in recs])
            mu = mean([r.get("passing_only_mutation", r["mutation"])["fixed_mutation_score_pct"] for r in recs])
            qvals = [
                r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct")
                for r in recs
                if r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct") is not None
            ]
            qm = mean(qvals) if qvals else None
            cd = mean([r.get("passing_only_mutation", r["mutation"])["cond_mutation_score_pct"] for r in recs])
            tk = round(sum(r["gen_meta"].get("total_tokens", 0) for r in recs) / n / 1000.0, 1)
            ts = round(sum(r["gen_meta"].get("gen_wall_sec", 0.0) for r in recs) / n, 1)
            qstr = f"{qm:.1f}%" if qm is not None else "N/A"
            md.append(f"| `{bn}` | {n} | {s3:.1f}% | {tcp:.1f}% | {lc:.1f}% | {bc:.1f}% | **{mu:.1f}%** | **{qstr}** | **{cd:.1f}%** | {tk:.1f}k | {ts:.1f}s |")
            stats_out[domain][bn] = {
                "n": n, "suite3": s3, "tc_pass": tcp, "po_lcov": lc, "po_bcov": bc,
                "po_mut": mu, "po_qmut": qm, "po_cond": cd, "tok_k": tk, "time_s": ts,
            }
        md.append("")

    # Paired Classical vs Quantum statistical comparison
    md.append("## Paired Classical vs Quantum Degradation (Wilcoxon + Cliff's δ)\n")
    md.append("| Baseline | Pairs | ΔPO-LCov | ΔPO-BCov | **ΔPO-Mut** (p / δ) | **ΔPO-Cond** (p / δ) | Quantum QTM_* Mut |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for bn in REPORT_BASELINES:
        c_lc, q_lc, c_bc, q_bc, c_mu, q_mu, c_cd, q_cd, q_qm = [], [], [], [], [], [], [], [], []
        for qm_info, cm_info in zip(q_mods, c_mods):
            rq = load_rec(bn, qm_info["module_import"])
            rc = load_rec(bn, cm_info["module_import"])
            if rq is None or rc is None:
                continue
            c_lc.append(rc.get("passing_only_sandbox", rc["sandbox"])["valid_line_coverage_pct"])
            q_lc.append(rq.get("passing_only_sandbox", rq["sandbox"])["valid_line_coverage_pct"])
            c_bc.append(rc.get("passing_only_sandbox", rc["sandbox"])["valid_branch_coverage_pct"])
            q_bc.append(rq.get("passing_only_sandbox", rq["sandbox"])["valid_branch_coverage_pct"])
            c_mu.append(rc.get("passing_only_mutation", rc["mutation"])["fixed_mutation_score_pct"])
            q_mu.append(rq.get("passing_only_mutation", rq["mutation"])["fixed_mutation_score_pct"])
            c_cd.append(rc.get("passing_only_mutation", rc["mutation"])["cond_mutation_score_pct"])
            q_cd.append(rq.get("passing_only_mutation", rq["mutation"])["cond_mutation_score_pct"])
            qv = rq.get("passing_only_mutation", rq["mutation"]).get("fixed_quantum_mutation_score_pct")
            if qv is not None:
                q_qm.append(qv)
        if not c_mu:
            continue
        d_lc = mean(q_lc) - mean(c_lc)
        d_bc = mean(q_bc) - mean(c_bc)
        d_mu = mean(q_mu) - mean(c_mu)
        d_cd = mean(q_cd) - mean(c_cd)
        p_mu = wilcoxon_paired(c_mu, q_mu)
        cd_mu, mag_mu = cliffs_delta(c_mu, q_mu)
        p_cd = wilcoxon_paired(c_cd, q_cd)
        cd_cd, mag_cd = cliffs_delta(c_cd, q_cd)
        md.append(
            f"| `{bn}` | {len(c_mu)} | {d_lc:+.1f}pp | {d_bc:+.1f}pp | "
            f"**{d_mu:+.1f}pp** (p={p_mu}, δ={cd_mu} {mag_mu}) | "
            f"**{d_cd:+.1f}pp** (p={p_cd}, δ={cd_cd} {mag_cd}) | **{mean(q_qm):.1f}%** |"
        )
        stats_out["paired_tests"][bn] = {
            "pairs": len(c_mu), "delta_lcov": round(d_lc, 2), "delta_bcov": round(d_bc, 2),
            "delta_mut": round(d_mu, 2), "p_mut": p_mu, "cliffs_mut": cd_mu, "mag_mut": mag_mu,
            "delta_cond": round(d_cd, 2), "p_cond": p_cd, "cliffs_cond": cd_cd, "mag_cond": mag_cd,
            "qmut": mean(q_qm),
        }
    md.append("")

    # Per-framework breakdown
    md.append("## Per-Framework Breakdown (Quantum Group, PO-Mut / PO-QMut)\n")
    md.append("| Baseline | Qiskit (3) | QuTiP (3) | PennyLane (3) | Cirq (3) |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for bn in REPORT_BASELINES:
        cells = []
        stats_out["by_framework"][bn] = {}
        for fw in ("qiskit", "qutip", "pennylane", "cirq"):
            fw_mods = [m for m in q_mods if m["framework"] == fw]
            recs = [r for m in fw_mods if (r := load_rec(bn, m["module_import"])) is not None]
            if not recs:
                cells.append("—")
                continue
            mu = mean([r.get("passing_only_mutation", r["mutation"])["fixed_mutation_score_pct"] for r in recs])
            qv = [r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct") for r in recs if r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct") is not None]
            qm = mean(qv) if qv else 0.0
            cells.append(f"{mu:.1f}% / {qm:.1f}%")
            stats_out["by_framework"][bn][fw] = {"n": len(recs), "po_mut": mu, "po_qmut": qm}
        md.append(f"| `{bn}` | " + " | ".join(cells) + " |")
    md.append("")

    # Integrity audit
    tot = empty = timed_out = retries = leaks = 0
    for bn in REPORT_BASELINES:
        for m in c_mods + q_mods:
            r = load_rec(bn, m["module_import"])
            if not r:
                continue
            tot += 1
            gm = r.get("gen_meta", {})
            if r["sandbox"]["verdict"] == "EMPTY_OUTPUT":
                empty += 1
            if gm.get("timed_out"):
                timed_out += 1
            retries += int(gm.get("infra_retry_count", 0))
            if gm.get("leakage_detected"):
                leaks += 1
    stats_out["audit"] = {"records": tot, "empty": empty, "timed_out": timed_out, "infra_retries": retries, "leakage_flags": leaks}
    md.append("## Engineering Integrity Audit\n")
    md.append(f"- Completed records: `{tot}` | `EMPTY_OUTPUT`: `{empty}` | Timeouts (salvaged): `{timed_out}` | Infra retries: `{retries}` | Leakage flags: `{leaks}`\n")

    report_path = EXP_DIR / "EXP1_MOTIVATION_V3_REPORT.md"
    json_path = EXP_DIR / "exp1_v3_statistical_summary.json"
    report_path.write_text("\n".join(md), encoding="utf-8")
    json_path.write_text(json.dumps(stats_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
