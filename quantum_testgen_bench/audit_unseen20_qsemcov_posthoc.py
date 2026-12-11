#!/usr/bin/env python3
"""0-API Post-Hoc White-Box Q-SemCov% Audit & 4-Case Dissection on Sealed Unseen-20 (120 Suites).

Strictly READ-ONLY on `exp2_unseen20_v2/runs_deepseek/` and all sealed artifacts.
Measures uniform `qsemcov.py` scores across ALL 6 arms (BASE, BASE_Extra4, G2_clean_fresh,
FixedContract_EqGate, QSemCov_no_EqGate, QSemCov_Full) on the exact frozen test suites,
and dissects the 4 key case studies (`parametric_ops_single_qubit`, `wigner`, `kraus`, `qsd`).
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from qsemcov import run_qsemcov

U20_DIR = BENCH_DIR / "exp2_unseen20_v2"
RUNS_DIR = U20_DIR / "runs_deepseek"
OUT_DIR = U20_DIR / "posthoc_qsemcov_audit"
ARMS = [
    "BASE",
    "BASE_Extra4",
    "G2_clean_fresh",
    "FixedContract_EqGate",
    "QSemCov_no_EqGate",
    "QSemCov_Full",
]
CASE_MODS = [
    "pennylane.ops.qubit.parametric_ops_single_qubit",
    "qutip.wigner",
    "qiskit.quantum_info.operators.channel.kraus",
    "qiskit.synthesis.unitary.qsd",
]


def _measure_one(pair: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    arm, mod = pair
    mi = mod["module_import"]
    py_path = RUNS_DIR / arm / f"{mi}.py"
    rec_path = RUNS_DIR / arm / f"{mi}.json"
    code = py_path.read_text(encoding="utf-8")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    sem = run_qsemcov(code, mi, mod["module_path"], mod["target_python"], timeout_sec=150)
    pm = rec["passing_only_mutation"]
    return {
        "arm": arm,
        "module_import": mi,
        "framework": mod["framework"],
        "error": sem.get("error"),
        "qsemcov_pct": sem.get("qsemcov_pct"),
        "aic_satisfied": sem.get("aic_satisfied", 0),
        "aic_total": sem.get("aic_total", 0),
        "aic_collapsed": sem.get("aic_collapsed", 0),
        "tds_keys_hit": sem.get("tds_keys_hit", 0),
        "tds_keys_total": sem.get("tds_keys_total", 0),
        "pcv_satisfied": sem.get("pcv_satisfied", 0),
        "pcv_total": sem.get("pcv_total", 0),
        "pcv_collapsed": sem.get("pcv_collapsed", 0),
        "atomic_satisfied": sem.get("atomic_satisfied", 0),
        "atomic_total": sem.get("atomic_total", 0),
        "wall_sec": sem.get("wall_sec", 0.0),
        "po_qmut": pm.get("fixed_quantum_mutation_score_pct"),
        "qtm_killed": pm.get("quantum_killed"),
        "qtm_total": pm.get("quantum_fixed_mutants"),
        "po_mut": pm.get("fixed_mutation_score_pct"),
        "po_lcov": rec["passing_only_sandbox"]["valid_line_coverage_pct"],
        "obligations": sem.get("obligations", []) if mi in CASE_MODS else [],
    }


def _dissect_cases(mods_by_name: dict[str, dict[str, Any]], rows_by_arm_mod: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    muts_raw = json.loads((U20_DIR / "exp2_frozen_mutants.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for mi in CASE_MODS:
        src_lines = Path(mods_by_name[mi]["module_path"]).read_text(encoding="utf-8", errors="replace").splitlines()
        arm_records = {
            arm: json.loads((RUNS_DIR / arm / f"{mi}.json").read_text(encoding="utf-8"))
            for arm in ("BASE", "G2_clean_fresh", "FixedContract_EqGate", "QSemCov_no_EqGate", "QSemCov_Full")
        }
        arm_q_kills: dict[str, dict[str, dict[str, Any]]] = {}
        for arm, r in arm_records.items():
            arm_q_kills[arm] = {
                d["mutant_id"]: d for d in r["passing_only_mutation_details"] if d["family"] == "QUANTUM"
            }
        q_muts = [m for m in muts_raw[mi] if m["family"] == "QUANTUM"]
        mut_rows = []
        for m in q_muts:
            mid = m["mutant_id"]
            ln = int(m["lineno"])
            snip = src_lines[ln - 1].strip()[:120] if 1 <= ln <= len(src_lines) else ""
            status_by_arm = {
                arm: (
                    "K" if arm_q_kills[arm][mid]["killed"]
                    else ("S_cov" if arm_q_kills[arm][mid]["is_line_covered"] else "S_uncov")
                )
                for arm in arm_records
            }
            # Check BASE Q-SemCov obligations on or near this line
            base_obs = [
                {
                    "family": o["family"], "lineno": o["lineno"], "op": o["op"],
                    "status": o["status"], "scope": o["scope"],
                }
                for o in rows_by_arm_mod[("BASE", mi)].get("obligations", [])
                if abs(int(o.get("lineno", 0)) - ln) <= 2 or (o["family"] == "TDS" and int(o.get("lineno", 0)) <= ln <= int(o.get("end_lineno", 0)))
            ]
            full_obs = [
                {
                    "family": o["family"], "lineno": o["lineno"], "op": o["op"],
                    "status": o["status"], "scope": o["scope"],
                }
                for o in rows_by_arm_mod[("QSemCov_Full", mi)].get("obligations", [])
                if abs(int(o.get("lineno", 0)) - ln) <= 2 or (o["family"] == "TDS" and int(o.get("lineno", 0)) <= ln <= int(o.get("end_lineno", 0)))
            ]
            mut_rows.append({
                "mutant_id": mid,
                "operator": m["operator"],
                "lineno": ln,
                "snippet": snip,
                "status_by_arm": status_by_arm,
                "base_sem_obs": base_obs,
                "full_sem_obs": full_obs,
            })
        out[mi] = {
            "qsemcov_by_arm": {
                arm: {
                    "pct": rows_by_arm_mod[(arm, mi)]["qsemcov_pct"],
                    "aic": f"{rows_by_arm_mod[(arm, mi)]['aic_satisfied']}/{rows_by_arm_mod[(arm, mi)]['aic_total']}",
                    "tds": f"{rows_by_arm_mod[(arm, mi)]['tds_keys_hit']}/{rows_by_arm_mod[(arm, mi)]['tds_keys_total']}",
                    "pcv": f"{rows_by_arm_mod[(arm, mi)]['pcv_satisfied']}/{rows_by_arm_mod[(arm, mi)]['pcv_total']}",
                }
                for arm in ARMS
            },
            "quantum_mutants": mut_rows,
            "qsemcov_full_eqgate_rejected": [
                rl.get("equiv_gate_rejected") or []
                for rl in (arm_records["QSemCov_Full"].get("gen_meta") or {}).get("round_logs", [])
                if rl.get("equiv_gate_rejected")
            ],
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mf = json.loads((U20_DIR / "exp2_manifest.json").read_text(encoding="utf-8"))
    mods = mf["quantum_modules"]
    mods_by_name = {m["module_import"]: m for m in mods}

    pairs = [(a, m) for a in ARMS for m in mods]
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for idx, r in enumerate(pool.map(_measure_one, pairs), 1):
            rows.append(r)
            if idx % 20 == 0 or idx == len(pairs):
                print(f"[POSTHOC-QSEMCOV] {idx}/{len(pairs)} measured", flush=True)

    rows_by_arm_mod = {(r["arm"], r["module_import"]): r for r in rows}

    # Aggregate across all 6 arms
    arm_summary: dict[str, Any] = {}
    print("\n=== UNIFORM 6-ARM Q-SEMCOV% AUDIT ON SEALED UNSEEN-20 (0 API) ===", flush=True)
    print(f"{'Arm':22s} | {'Err':3s} | {'Macro QSC%':10s} | {'Micro Atomic':17s} | {'AIC':12s} | {'TDS Keys':12s} | {'PCV':12s} | {'PO-QMut':10s}", flush=True)
    for arm in ARMS:
        ar = [rows_by_arm_mod[(arm, m["module_import"])] for m in mods]
        errs = sum(1 for r in ar if r["error"])
        valid_pcts = [r["qsemcov_pct"] for r in ar if r["qsemcov_pct"] is not None]
        macro_qsc = round(sum(valid_pcts) / len(valid_pcts), 2) if valid_pcts else None
        at_sat = sum(r["atomic_satisfied"] for r in ar if not r["error"])
        at_tot = sum(r["atomic_total"] for r in ar if not r["error"])
        aic_s = sum(r["aic_satisfied"] for r in ar if not r["error"])
        aic_t = sum(r["aic_total"] for r in ar if not r["error"])
        tds_s = sum(r["tds_keys_hit"] for r in ar if not r["error"])
        tds_t = sum(r["tds_keys_total"] for r in ar if not r["error"])
        pcv_s = sum(r["pcv_satisfied"] for r in ar if not r["error"])
        pcv_t = sum(r["pcv_total"] for r in ar if not r["error"])
        qk = sum(int(r["qtm_killed"] or 0) for r in ar)
        qt = sum(int(r["qtm_total"] or 0) for r in ar)
        micro_qsc = round(100.0 * at_sat / at_tot, 2) if at_tot else None
        arm_summary[arm] = {
            "errors": errs,
            "n_with_obligations": len(valid_pcts),
            "macro_qsemcov_pct": macro_qsc,
            "micro_qsemcov_pct": micro_qsc,
            "atomic_satisfied": at_sat,
            "atomic_total": at_tot,
            "aic_satisfied": aic_s,
            "aic_total": aic_t,
            "tds_keys_hit": tds_s,
            "tds_keys_total": tds_t,
            "pcv_satisfied": pcv_s,
            "pcv_total": pcv_t,
            "qtm_killed": qk,
            "qtm_total": qt,
        }
        print(
            f"{arm:22s} | {errs:3d} | {macro_qsc:9.2f}% | {at_sat:4d}/{at_tot:4d} ({micro_qsc:5.1f}%) | "
            f"{aic_s:3d}/{aic_t:3d} ({100*aic_s/max(aic_t,1):4.1f}%) | "
            f"{tds_s:3d}/{tds_t:3d} ({100*tds_s/max(tds_t,1):4.1f}%) | "
            f"{pcv_s:3d}/{pcv_t:3d} ({100*pcv_s/max(pcv_t,1):4.1f}%) | "
            f"{qk:2d}/{qt:3d} ({100*qk/qt:4.1f}%)",
            flush=True,
        )

    cases = _dissect_cases(mods_by_name, rows_by_arm_mod)
    print("\n=== 4-CASE DISSECTION ===", flush=True)
    for mi, c in cases.items():
        print(f"\n--- {mi} ---", flush=True)
        for arm in ("BASE", "G2_clean_fresh", "FixedContract_EqGate", "QSemCov_no_EqGate", "QSemCov_Full"):
            q = c["qsemcov_by_arm"][arm]
            print(f"  {arm:22s}: QSC={q['pct']}% (AIC={q['aic']}, TDS={q['tds']}, PCV={q['pcv']})", flush=True)
        for mr in c["quantum_mutants"]:
            st = mr["status_by_arm"]
            if len(set(st.values())) > 1 or st["QSemCov_Full"] != "K":
                obs_b = [(o["family"], o["status"], o["op"]) for o in mr["base_sem_obs"][:2]]
                obs_f = [(o["family"], o["status"], o["op"]) for o in mr["full_sem_obs"][:2]]
                print(
                    f"    {mr['mutant_id']:32s} B={st['BASE']:7s} G2={st['G2_clean_fresh']:7s} "
                    f"FCG={st['FixedContract_EqGate']:7s} NoEq={st['QSemCov_no_EqGate']:7s} Full={st['QSemCov_Full']:7s} "
                    f"| baseObs={obs_b} -> fullObs={obs_f}",
                    flush=True,
                )

    result = {"arm_summary": arm_summary, "cases": cases, "rows": [{k: v for k, v in r.items() if k != "obligations"} for r in rows]}
    (OUT_DIR / "posthoc_6arm_qsemcov_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED -> {OUT_DIR / 'posthoc_6arm_qsemcov_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
