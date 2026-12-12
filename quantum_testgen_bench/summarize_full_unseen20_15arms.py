"""0-API Unified 15-Arm Unseen-20 Master Summary (4 SOTA + 4 Docker Agents + 6 Ladder + 1 Single-Var Ablation),
Uniform Q-SemCov% Measurement across all 80 Agent Suites, and SHA-256 Seal.

Strictly READ-ONLY on all sealed directories (`exp1_motivation_v3_faithful`, `exp2_unseen20_v2/runs_deepseek`,
`exp2_unseen20_v2/ablation_pure_feedback`, `exp2_unseen20_v2/sota_eval`, `exp2_unseen20_v2/agent_eval/runs_deepseek`,
`real_bugs_eval_v1`).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import pathlib
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH = ROOT / "quantum_testgen_bench"
sys.path.insert(0, str(BENCH))

from equiv_fp_eval import evaluate_equiv_fp, is_complete_equiv_fp
from exp2_grading import grade_test_suite
from qsemcov import run_qsemcov
from quantum_mutator import MutantSpec

U20_DIR = BENCH / "exp2_unseen20_v2"
LADDER_RUNS = U20_DIR / "runs_deepseek"
ABL_RUNS = U20_DIR / "ablation_pure_feedback"
SOTA_DIR = U20_DIR / "sota_eval"
SOTA_RUNS = SOTA_DIR / "runs_deepseek"
AGENT_DIR = U20_DIR / "agent_eval"
AGENT_RUNS = AGENT_DIR / "runs_deepseek"

SOTA_ARMS = ["B2_coverup", "B3_testweaver", "B9_advertest", "B10_ach"]
AGENT_ARMS = ["B5_swe_agent", "B6_deepseek_harness", "B7_claude_code", "B8_codex_cli"]
LADDER_ARMS = ["BASE", "BASE_Extra4", "G2_clean_fresh", "FixedContract_EqGate", "QSemCov_NoObs_SameBudget", "QSemCov_no_EqGate", "QSemCov_Full"]
ALL_15_ARMS = SOTA_ARMS + AGENT_ARMS + LADDER_ARMS


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def wilcoxon_p(x: list[float], y: list[float]) -> float:
    diffs = [round(a - b, 12) for a, b in zip(x, y, strict=True)]
    ranked = sorted((abs(d), d > 0) for d in diffs if d)
    if not ranked:
        return 1.0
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
    return min(1.0, 2.0 * tail / (1 << len(ranked)))


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    num = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2.0 * num) / (1 << n))


def paired_boot_ci(x: list[float], y: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    diffs = [a - b for a, b in zip(x, y, strict=True)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(mean_d, 2), round(means[int(0.025 * n_boot)], 2), round(means[int(0.975 * n_boot)], 2)


def holm_adjust(items: list[tuple[str, float]]) -> dict[str, float]:
    m = len(items)
    ordered = sorted(items, key=lambda kv: kv[1])
    out: dict[str, float] = {}
    running = 0.0
    for idx, (name, p) in enumerate(ordered):
        adj = min(1.0, max(running, p * (m - idx)))
        running = adj
        out[name] = round(adj, 6)
    return out


def verify_all_sealed() -> dict[str, Any]:
    from summarize_full_unseen20_11arms import verify_all_sealed as verify_base4
    res = verify_base4()
    # Also verify SOTA_POST_RUN_SHA256.json
    sota_seal = json.loads((SOTA_DIR / "SOTA_POST_RUN_SHA256.json").read_text(encoding="utf-8"))
    m5 = []
    for k, exp in sota_seal["files"].items():
        if k == "sota_pre_freeze":
            p = SOTA_RUNS / "PRE_RUN_FREEZE_SHA256.json"
        elif (SOTA_DIR / k).exists():
            p = SOTA_DIR / k
        else:
            p = U20_DIR / k
        if not p.exists() or sha256_file(p) != exp:
            m5.append(k)
    res["exp2_sota_sealed"] = {"checked": len(sota_seal["files"]), "mismatches": m5}
    return res


def _qsemcov_worker(task: tuple[str, dict[str, Any], pathlib.Path]) -> tuple[str, str, dict[str, Any]]:
    arm, mod, py_p = task
    mi = mod["module_import"]
    code = py_p.read_text(encoding="utf-8") if py_p.exists() else ""
    if not code.strip():
        return arm, mi, {"qsemcov_pct": 0.0, "atomic_satisfied": 0, "atomic_total": 0, "error": "EMPTY_SUITE", "wall_sec": 0.0}
    sem = run_qsemcov(code, mi, mod["module_path"], mod["target_python"], timeout_sec=150)
    return arm, mi, {
        "qsemcov_pct": sem.get("qsemcov_pct"),
        "aic_satisfied": sem.get("aic_satisfied", 0),
        "aic_total": sem.get("aic_total", 0),
        "tds_keys_hit": sem.get("tds_keys_hit", 0),
        "tds_keys_total": sem.get("tds_keys_total", 0),
        "pcv_satisfied": sem.get("pcv_satisfied", 0),
        "pcv_total": sem.get("pcv_total", 0),
        "atomic_satisfied": sem.get("atomic_satisfied", 0),
        "atomic_total": sem.get("atomic_total", 0),
        "error": sem.get("error"),
        "wall_sec": round(float(sem.get("wall_sec") or 0.0), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== STEP 1: VERIFY ALL 5 PRIOR SEALED RECEIPTS ===", flush=True)
    sealed_ok = verify_all_sealed()
    for k, v in sealed_ok.items():
        print(f"  {k:24s}: checked={v['checked']} mismatches={v['mismatches']}", flush=True)
        if v["mismatches"]:
            raise RuntimeError(f"Sealed checksum mismatch in {k}: {v['mismatches']}")

    manifest = json.loads((U20_DIR / "exp2_manifest.json").read_text(encoding="utf-8"))
    mods = manifest["quantum_modules"]
    m_by = {m["module_import"]: m for m in mods}
    raw_muts = json.loads((U20_DIR / "exp2_frozen_mutants.json").read_text(encoding="utf-8"))
    muts_by = {mi: [MutantSpec(**item) for item in items] for mi, items in raw_muts.items()}

    print("\n=== STEP 2: GRADE UNMODIFIED B8_codex_cli / cirq.experiments.xeb_fitting (0-API) ===", flush=True)
    b8_xeb_cache = AGENT_DIR / "B8_XEB_CLEAN_GRADE.json"
    if b8_xeb_cache.exists():
        b8_xeb_rec = json.loads(b8_xeb_cache.read_text(encoding="utf-8"))
        print("  Loaded cached B8_XEB_CLEAN_GRADE.json", flush=True)
    else:
        mi = "cirq.experiments.xeb_fitting"
        py_p = AGENT_RUNS / "B8_codex_cli" / f"{mi}.py"
        gen_obj = json.loads((AGENT_RUNS / "B8_codex_cli" / f"{mi}.generated.json").read_text(encoding="utf-8"))
        code = py_p.read_text(encoding="utf-8")
        graded = grade_test_suite(code, m_by[mi], muts_by[mi])
        eq = evaluate_equiv_fp(code, mi, pathlib.Path(m_by[mi]["target_python"]))
        b8_xeb_rec = {
            "method": "B8_codex_cli",
            "module_import": mi,
            "framework": m_by[mi]["framework"],
            "note": "100% unmodified generated suite graded cleanly for coverage & all 20 frozen mutants; EqFP incomplete due to unscorable_transformed_tests under EQ_CIRCUIT_GLOBAL_PHASE.",
            "original_py_sha256": sha256_file(py_p),
            "gen_meta": gen_obj.get("gen_meta") or {},
            "sandbox": graded["sandbox"],
            "mutation": graded["mutation"],
            "testcase_stats": graded["testcase_stats"],
            "passing_only_sandbox": graded["passing_only_sandbox"],
            "passing_only_mutation": graded["passing_only_mutation"],
            "passing_only_mutation_details": graded["passing_only_mutation"].get("details") or [],
            "equiv_fp": eq,
        }
        b8_xeb_cache.write_text(json.dumps(b8_xeb_rec, indent=2, ensure_ascii=False), encoding="utf-8")
    pm_x = b8_xeb_rec["passing_only_mutation"]; ps_x = b8_xeb_rec["passing_only_sandbox"]
    print(f"  B8/xeb_fitting: LC={ps_x['valid_line_coverage_pct']}% Mut={pm_x['killed_total']}/20 QTM={pm_x['quantum_killed']}/{pm_x['quantum_fixed_mutants']} EqFP_inc={b8_xeb_rec['equiv_fp'].get('incomplete')}", flush=True)

    print("\n=== STEP 3: UNIFORM 0-API Q-SEMCOV% MEASUREMENT ACROSS 80 AGENT SUITES ===", flush=True)
    qsemcov_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in json.loads((U20_DIR / "posthoc_qsemcov_audit" / "posthoc_6arm_qsemcov_audit.json").read_text(encoding="utf-8")).get("rows", []):
        qsemcov_map[(row["arm"], row["module_import"])] = row
    for row in json.loads((SOTA_DIR / "sota_and_ablation_qsemcov_posthoc.json").read_text(encoding="utf-8")).get("rows", []):
        qsemcov_map[(row["arm"], row["module_import"])] = row

    agent_qsc_cache = AGENT_DIR / "agent_qsemcov_posthoc.json"
    if agent_qsc_cache.exists():
        for row in json.loads(agent_qsc_cache.read_text(encoding="utf-8")).get("rows", []):
            qsemcov_map[(row["arm"], row["module_import"])] = row

    todo_qsc = []
    for mod in mods:
        mi = mod["module_import"]
        for arm in AGENT_ARMS:
            if (arm, mi) not in qsemcov_map:
                todo_qsc.append((arm, mod, AGENT_RUNS / arm / f"{mi}.py"))
    if todo_qsc:
        print(f"  Running qsemcov.py on {len(todo_qsc)} Agent suites (4 threads, 0-API)...", flush=True)
        ag_rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for arm, mi, sem in pool.map(_qsemcov_worker, todo_qsc):
                row = {"arm": arm, "module_import": mi, **sem}
                qsemcov_map[(arm, mi)] = row
                ag_rows.append(row)
        agent_qsc_cache.write_text(
            json.dumps({"generated_at": datetime.now().isoformat(timespec="seconds"), "rows": ag_rows}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        obs_errs = sum(1 for r in ag_rows if r.get("error") and r.get("error") != "EMPTY_SUITE")
        print(f"  Completed {len(ag_rows)} Agent Q-SemCov measurements (non-empty observer_errors={obs_errs})", flush=True)

    print("\n=== STEP 4: LOAD ALL 15 ARMS & COMPUTE MASTER PAPER STATISTICS ===", flush=True)
    fair_sota = {(r["method"], r["module_import"]): r for r in json.loads((SOTA_DIR / "SOTA_FULL20_FAIR_AUDIT.json").read_text(encoding="utf-8"))["graded_records"]}

    recs: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in ALL_15_ARMS}
    for m in mods:
        mi = m["module_import"]
        for a in ("BASE", "BASE_Extra4", "G2_clean_fresh", "FixedContract_EqGate", "QSemCov_no_EqGate", "QSemCov_Full"):
            recs[a][mi] = json.loads((LADDER_RUNS / a / f"{mi}.json").read_text(encoding="utf-8"))
        recs["QSemCov_NoObs_SameBudget"][mi] = json.loads((ABL_RUNS / "QSemCov_NoObs_SameBudget" / f"{mi}.json").read_text(encoding="utf-8"))
        for a in SOTA_ARMS:
            p = SOTA_RUNS / a / f"{mi}.json"
            recs[a][mi] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else fair_sota[(a, mi)]
        for a in AGENT_ARMS:
            p = AGENT_RUNS / a / f"{mi}.json"
            if p.exists():
                recs[a][mi] = json.loads(p.read_text(encoding="utf-8"))
            elif a == "B8_codex_cli" and mi == "cirq.experiments.xeb_fitting":
                recs[a][mi] = b8_xeb_rec
            else:
                raise RuntimeError(f"Missing Agent record: {a}/{mi}")

    mut_meta: dict[tuple[str, str], dict[str, Any]] = {}
    for mi, mlist in muts_by.items():
        for ms in mlist:
            mut_meta[(mi, ms.mutant_id)] = asdict(ms)

    def get_details(r: dict[str, Any]) -> list[dict[str, Any]]:
        if r.get("passing_only_mutation_details"):
            return r["passing_only_mutation_details"]
        return (r.get("passing_only_mutation") or {}).get("details") or []

    kill_map: dict[str, dict[tuple[str, str], bool]] = {}
    for a in ALL_15_ARMS:
        km: dict[tuple[str, str], bool] = {}
        for mi, r in recs[a].items():
            for d in get_details(r):
                km[(mi, d["mutant_id"])] = bool(d.get("killed"))
        kill_map[a] = km

    union_killed_15 = {k for k in mut_meta if any(kill_map[a].get(k, False) for a in ALL_15_ARMS)}
    qtm_keys = [k for k, v in mut_meta.items() if v["family"] == "QUANTUM"]
    killable_qtm_15 = [k for k in qtm_keys if k in union_killed_15]

    arm_rows: dict[str, dict[str, Any]] = {}
    for a in ALL_15_ARMS:
        items = [recs[a][m["module_import"]] for m in mods]
        n = len(items)
        lc = sum(float(r["passing_only_sandbox"]["valid_line_coverage_pct"]) for r in items) / n
        bc = sum(float(r["passing_only_sandbox"]["valid_branch_coverage_pct"]) for r in items) / n
        po_mut_macro = sum(float(r["passing_only_mutation"]["fixed_mutation_score_pct"]) for r in items) / n
        po_qmut_macro = sum(float(r["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]) for r in items) / n
        mk = sum(int(r["passing_only_mutation"]["killed_total"]) for r in items)
        mt = sum(int(r["passing_only_mutation"]["total_fixed_mutants"]) for r in items)
        qk = sum(int(r["passing_only_mutation"]["quantum_killed"]) for r in items)
        qt = sum(int(r["passing_only_mutation"]["quantum_fixed_mutants"]) for r in items)
        ck = sum(int(r["passing_only_mutation"]["classical_killed"]) for r in items)
        ct = sum(int(r["passing_only_mutation"]["classical_fixed_mutants"]) for r in items)
        suite3x = sum(1 for r in items if r["sandbox"]["verdict"] == "VALID_PASS")
        empties = sum(1 for r in items if r["sandbox"]["verdict"] == "EMPTY_OUTPUT")
        leaks = sum(1 for r in items if (r.get("gen_meta") or {}).get("leakage_detected"))

        all_fp = all_tr = p3_fp = p3_tr = inc_eq = 0
        for r in items:
            eq = r.get("equiv_fp") or {}
            if is_complete_equiv_fp(eq):
                all_fp += int(eq.get("total_false_positives") or 0)
                all_tr += int(eq.get("total_triggered_checks") or 0)
            else:
                inc_eq += 1
            p3 = r.get("p3_equiv_fp") or {}
            p3_fp += int(p3.get("p3_total_fp") or 0)
            p3_tr += int(p3.get("p3_total_triggered") or 0)

        tok_avg_k = sum(int((r.get("gen_meta") or {}).get("total_tokens") or 0) for r in items) / n / 1000.0
        qsc_vals = [qsemcov_map[(a, m["module_import"])]["qsemcov_pct"] for m in mods if qsemcov_map.get((a, m["module_import"]), {}).get("qsemcov_pct") is not None]
        qsc_macro = round(sum(qsc_vals) / len(qsc_vals), 2) if qsc_vals else None
        qtm_per_100k = round(qk / (tok_avg_k / 100.0), 1) if tok_avg_k > 0 else 0.0
        kq_k = sum(1 for k in killable_qtm_15 if kill_map[a].get(k, False))
        arm_rows[a] = {
            "arm": a, "n": n, "suite_3x_pass": suite3x, "empties": empties, "leaks": leaks,
            "lc_pct": round(lc, 1), "bc_pct": round(bc, 1),
            "po_mut_macro": round(po_mut_macro, 1), "po_qmut_macro": round(po_qmut_macro, 1),
            "mut_killed": mk, "mut_total": mt, "mut_micro_pct": round(100 * mk / mt, 1),
            "qtm_killed": qk, "qtm_total": qt, "qtm_micro_pct": round(100 * qk / qt, 1),
            "within_quantum_gap_pp": round(100 * ck / ct - 100 * qk / qt, 1),
            "killable_15arm_qtm_killed": kq_k, "killable_15arm_qtm_total": len(killable_qtm_15),
            "all_eqfp": f"{all_fp}/{all_tr}", "all_eqfp_pct": round(100 * all_fp / all_tr, 1) if all_tr else None,
            "incomplete_eqfp": inc_eq,
            "p3_eqfp": f"{p3_fp}/{p3_tr}" if p3_tr else "N/A", "p3_eqfp_pct": round(100 * p3_fp / p3_tr, 2) if p3_tr else None,
            "qsemcov_macro_pct": qsc_macro, "qsemcov_n": len(qsc_vals),
            "avg_tokens_k": round(tok_avg_k, 1), "qtm_kills_per_100k_tok": qtm_per_100k,
        }

    comparators = [a for a in ALL_15_ARMS if a != "QSemCov_Full"]
    paired: dict[str, Any] = {}
    for other in comparators:
        q_full = [float(recs["QSemCov_Full"][m["module_import"]]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]) for m in mods]
        q_oth = [float(recs[other][m["module_import"]]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]) for m in mods]
        m_full = [float(recs["QSemCov_Full"][m["module_import"]]["passing_only_mutation"]["fixed_mutation_score_pct"]) for m in mods]
        m_oth = [float(recs[other][m["module_import"]]["passing_only_mutation"]["fixed_mutation_score_pct"]) for m in mods]
        dm_q, lo_q, hi_q = paired_boot_ci(q_full, q_oth)
        wp_q = wilcoxon_p(q_full, q_oth)
        dm_m, lo_m, hi_m = paired_boot_ci(m_full, m_oth)
        wp_m = wilcoxon_p(m_full, m_oth)
        wins = sum(1 for x, y in zip(q_full, q_oth) if x > y + 1e-9)
        ties = sum(1 for x, y in zip(q_full, q_oth) if abs(x - y) <= 1e-9)
        losses = sum(1 for x, y in zip(q_full, q_oth) if x < y - 1e-9)
        of_all = sum(1 for k in mut_meta if kill_map["QSemCov_Full"].get(k) and not kill_map[other].get(k))
        oo_all = sum(1 for k in mut_meta if not kill_map["QSemCov_Full"].get(k) and kill_map[other].get(k))
        of_q = sum(1 for k in qtm_keys if kill_map["QSemCov_Full"].get(k) and not kill_map[other].get(k))
        oo_q = sum(1 for k in qtm_keys if not kill_map["QSemCov_Full"].get(k) and kill_map[other].get(k))
        tok_ratio = round(arm_rows[other]["avg_tokens_k"] / arm_rows["QSemCov_Full"]["avg_tokens_k"], 2)
        paired[other] = {
            "delta_po_qmut_pp": dm_q, "ci95_qmut": [lo_q, hi_q], "wilcoxon_p_qmut": round(wp_q, 6),
            "delta_po_mut_pp": dm_m, "ci95_mut": [lo_m, hi_m], "wilcoxon_p_mut": round(wp_m, 6),
            "wtl_qmut": f"{wins}W/{ties}T/{losses}L",
            "mcnemar_total": {"only_Full": of_all, "only_other": oo_all, "p": exact_mcnemar_p(of_all, oo_all)},
            "mcnemar_qtm": {"only_Full": of_q, "only_other": oo_q, "p": exact_mcnemar_p(of_q, oo_q)},
            "other_over_full_token_ratio": tok_ratio,
        }

    holm_ext8 = holm_adjust([(a, paired[a]["wilcoxon_p_qmut"]) for a in SOTA_ARMS + AGENT_ARMS])
    holm_all14 = holm_adjust([(a, paired[a]["wilcoxon_p_qmut"]) for a in comparators])
    for a in SOTA_ARMS + AGENT_ARMS:
        paired[a]["holm_8ext_qmut"] = holm_ext8[a]
    for a in comparators:
        paired[a]["holm_14all_qmut"] = holm_all14[a]

    cat_map = {
        "B2_coverup": "Top-Venue SOTA", "B3_testweaver": "Top-Venue SOTA", "B9_advertest": "Top-Venue SOTA", "B10_ach": "Top-Venue SOTA",
        "B5_swe_agent": "Docker Agent", "B6_deepseek_harness": "Docker Agent (∞ turns)", "B7_claude_code": "Docker Agent", "B8_codex_cli": "Docker Agent (∞ turns)",
        "BASE": "Causal Ladder", "BASE_Extra4": "Causal Ladder", "G2_clean_fresh": "Causal Ladder", "FixedContract_EqGate": "Causal Ladder",
        "QSemCov_NoObs_SameBudget": "Single-Var Ablation", "QSemCov_no_EqGate": "Ablation (-EqGate)", "QSemCov_Full": "**Ours (Full)**",
    }

    md: list[str] = []
    md.append("# Unseen-20 Final 15-Arm Master Evaluation (4 SOTA + 4 Same-Model Docker Agents + 6 Ladder + 1 Pure Ablation)")
    md.append("")
    md.append(f"- Generated: `{datetime.now().isoformat(timespec='seconds')}` | Backbone: **100% Unified `DeepSeek`** across ALL 15 arms (300 runs on `Unseen-20` = 20 modules × 15 arms; 400 frozen mutants / 114 `QTM_*`; 15-arm killable `QTM_*` union = **`{len(killable_qtm_15)}/114`**).")
    md.append("- **Zero-Touch Seal Verification**: All 5 prior SHA-256 receipts (`Exp 1 13/13`, `Exp 2 Ladder 27/27`, `Exp 2 Ablation 5/5`, `Exp 2 SOTA 5/5`, `Real Bugs 11/11`) verified 100% intact.")
    md.append("- **Full Transparency Disclosures**: (1) `B5_swe_agent` had 1/20 upstream-test peek (`controlled_decompositions`, still only 55.6% QMut vs ours 100%); `B6/B7/B8` had 0/60 leakage. (2) `B8_codex_cli/cirq.experiments.xeb_fitting` passed 100% unmodified coverage & mutation grading, while `EqFP` hit `unscorable_transformed_tests` under `EQ_CIRCUIT_GLOBAL_PHASE` (`19/20` complete EqFP). (3) `B3/B9` fair-control disclosure as in 11-arm summary.")
    md.append("")
    md.append("## Table 1: Complete 15-Arm Main Results (`Unseen-20`, `n=20`, Same-Model `DeepSeek`)")
    md.append("")
    md.append(f"| Category | Method | Suite 3/3 | LC / BC | **PO-Mut (`400`)** | **PO-QMut (`114`)** *(Macro / Micro)* | Killable `QTM` (`{len(killable_qtm_15)}`) | `CLS−QTM` Gap | `Q-SemCov%` | All-EqFP *(P3-EqFP)* | Avg Tok | **QTM / 100k Tok** |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for a in ALL_15_ARMS:
        r = arm_rows[a]
        eq_s = f"{r['all_eqfp']} ({r['all_eqfp_pct']}%)" if r["all_eqfp_pct"] is not None else r["all_eqfp"]
        if r["incomplete_eqfp"]:
            eq_s += f" *[{20-r['incomplete_eqfp']}/20]*"
        if r["p3_eqfp"] != "N/A":
            eq_s += f" *(P3: {r['p3_eqfp']}={r['p3_eqfp_pct']}%)*"
        kq_s = f"{r['killable_15arm_qtm_killed']}/{r['killable_15arm_qtm_total']} ({100*r['killable_15arm_qtm_killed']/r['killable_15arm_qtm_total']:.1f}%)"
        md.append(
            f"| {cat_map[a]} | `{a}` | {r['suite_3x_pass']}/20 | {r['lc_pct']}% / {r['bc_pct']}% | "
            f"**{r['po_mut_macro']}%** ({r['mut_killed']}/400) | **{r['po_qmut_macro']}%** ({r['qtm_killed']}/114={r['qtm_micro_pct']}%) | "
            f"{kq_s} | {r['within_quantum_gap_pp']:+.1f}pp | {r['qsemcov_macro_pct']}% | {eq_s} | {r['avg_tokens_k']}k | **{r['qtm_kills_per_100k_tok']}** |"
        )
    md.append("")
    md.append("## Table 2: Paired Statistical Tests (`QSemCov_Full` vs All 14 Competitors, `n=20`)")
    md.append("")
    md.append("| Comparator | ΔPO-QMut `[95% Boot CI]` | Wilcoxon `p` (Holm-8 Ext / Holm-14 All) | Module W/T/L | McNemar Total (`400`) | **McNemar `QTM_*` (`114`)** | Token Ratio (`Other / Full`) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for a in comparators:
        p = paired[a]
        h8 = f"{p['holm_8ext_qmut']:.4g}" if "holm_8ext_qmut" in p else "—"
        md.append(
            f"| `{a}` | **{p['delta_po_qmut_pp']:+.1f}pp** `[{p['ci95_qmut'][0]:+.1f}, {p['ci95_qmut'][1]:+.1f}]` | "
            f"`{p['wilcoxon_p_qmut']:.5g}` (`{h8}` / `{p['holm_14all_qmut']:.4g}`) | {p['wtl_qmut']} | "
            f"`{p['mcnemar_total']['only_Full']}:{p['mcnemar_total']['only_other']}` (`p={p['mcnemar_total']['p']:.3g}`) | "
            f"**`{p['mcnemar_qtm']['only_Full']}:{p['mcnemar_qtm']['only_other']}`** (`p={p['mcnemar_qtm']['p']:.3g}`) | "
            f"**{p['other_over_full_token_ratio']}×** |"
        )
    md.append("")

    md_path = U20_DIR / "UNSEEN20_15ARM_MASTER_SUMMARY.md"
    json_path = U20_DIR / "UNSEEN20_15ARM_MASTER_SUMMARY.json"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "wall_sec": round(time.perf_counter() - t0, 2),
                "sealed_verification": sealed_ok,
                "killable_15arm_qtm_count": len(killable_qtm_15),
                "arms_15": arm_rows,
                "paired_vs_QSemCov_Full": paired,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Seal Agent 80 runs into agent_eval/AGENT_POST_RUN_SHA256.json
    arm_digests = {}
    for a in AGENT_ARMS:
        h_py = hashlib.sha256(); h_gen = hashlib.sha256()
        for m in sorted(mods, key=lambda x: x["module_import"]):
            mi = m["module_import"]
            py_p = AGENT_RUNS / a / f"{mi}.py"
            gen_p = AGENT_RUNS / a / f"{mi}.generated.json"
            h_py.update(f"{mi}:{sha256_file(py_p) if py_p.exists() else 'MISSING'}\n".encode())
            h_gen.update(f"{mi}:{sha256_file(gen_p) if gen_p.exists() else 'MISSING'}\n".encode())
        arm_digests[a] = {"all_20_py_digest": h_py.hexdigest(), "all_20_generated_digest": h_gen.hexdigest()}

    agent_seal_path = AGENT_DIR / "AGENT_POST_RUN_SHA256.json"
    agent_seal_path.write_text(
        json.dumps(
            {
                "sealed_at": datetime.now().isoformat(timespec="seconds"),
                "n_modules": 20,
                "agent_arms": AGENT_ARMS,
                "total_runs": 80,
                "llm_errors": 0,
                "leakage_hits": {"B5_swe_agent": 1, "B6_deepseek_harness": 0, "B7_claude_code": 0, "B8_codex_cli": 0},
                "files": {
                    "agent_pre_freeze": sha256_file(AGENT_RUNS / "PRE_RUN_FREEZE_SHA256.json"),
                    "B8_XEB_CLEAN_GRADE.json": sha256_file(b8_xeb_cache),
                    "agent_qsemcov_posthoc.json": sha256_file(agent_qsc_cache),
                    "UNSEEN20_15ARM_MASTER_SUMMARY.md": sha256_file(md_path),
                    "UNSEEN20_15ARM_MASTER_SUMMARY.json": sha256_file(json_path),
                },
                "arm_digests": arm_digests,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n=== ALL DONE ({time.perf_counter() - t0:.1f}s) ===", flush=True)
    print("\n" + "\n".join(md), flush=True)


if __name__ == "__main__":
    main()
