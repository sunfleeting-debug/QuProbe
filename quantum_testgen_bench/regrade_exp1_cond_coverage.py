"""Zero-API Conditional Coverage Re-Grader for Experiment 1 (v3-Faithful).

Fixes Bug #1 (mutant expression line vs AST statement-start line coverage mismatch)
without calling any LLM and without modifying a single byte in frozen `exp1_motivation_v3/`.

Writes a deterministic overlay artifact:
  `exp1_motivation_v3_faithful/EXP1_COND_COVERAGE_V2_OVERLAY.json`
keyed by `<source_dir>/<baseline>/<safe_mod_id>` covering all 13 modules that contain
at least one frozen mutant whose expression `lineno` is not an AST statement-start line
(7 Classical + 17 Q-CLS + 14 QTM = 38 structurally affected mutants).

Full-pool mutation kill counts (`PO-Mut`, `PO-QMut`, `PO-CLS-Only`) are strictly
preserved; ONLY mutant-line coverage (`is_line_covered`, `covered_*_mutants`,
`*_killed_on_covered`, `cond_*_mutation_score_pct`) is updated using exact runtime
`raw_executed_lines` + AST simple-statement span propagation (`compute_mutant_covered_lines`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from fair_harness import (
    compute_mutant_covered_lines,
    evaluate_against_frozen_mutants,
    filter_passing_test_functions,
)
from quantum_mutator import MutantSpec
from run_exp1_v3_baselines import safe_mod_id
from run_exp1_v3_faithful_patch import (
    AGENT_TIMEOUT_PATCH_BASELINES,
    MERGED_REPORT_ORDER,
    _load_merged_record_with_source,
)
from sandbox_runner import get_target_module_structure, run_test_in_sandbox


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def _recompute_cond_from_details(
    base_mut: dict[str, Any], details: list[dict[str, Any]], cov_lines: set[int]
) -> tuple[dict[str, Any], dict[str, bool]]:
    new_cov_map: dict[str, bool] = {}
    cov_all = kc_all = 0
    cov_q = kc_q = 0
    cov_c = kc_c = 0
    for d in details:
        mid = str(d["mutant_id"])
        is_cov = int(d["lineno"]) in cov_lines
        new_cov_map[mid] = is_cov
        is_q = str(d.get("operator", "")).startswith("QTM_")
        killed = bool(d.get("killed", False))
        if is_cov:
            cov_all += 1
            if killed:
                kc_all += 1
            if is_q:
                cov_q += 1
                if killed:
                    kc_q += 1
            else:
                cov_c += 1
                if killed:
                    kc_c += 1
    patch = {
        "covered_fixed_mutants": cov_all,
        "killed_on_covered": kc_all,
        "cond_mutation_score_pct": _pct(kc_all, cov_all),
        "covered_quantum_mutants": cov_q,
        "quantum_killed_on_covered": kc_q,
        "cond_quantum_mutation_score_pct": _pct(kc_q, cov_q) if int(base_mut.get("quantum_fixed_mutants", 0)) > 0 else None,
        "covered_classical_mutants": cov_c,
        "classical_killed_on_covered": kc_c,
        "cond_classical_mutation_score_pct": _pct(kc_c, cov_c) if int(base_mut.get("classical_fixed_mutants", 0)) > 0 else None,
    }
    return patch, new_cov_map


def _regrade_one_record(
    src_dir_name: str,
    runs_dir: Path,
    bn: str,
    mod_info: dict[str, Any],
    muts: list[MutantSpec],
    exec_line_set: set[int],
) -> tuple[str, dict[str, Any]]:
    mi = mod_info["module_import"]
    mid = safe_mod_id(mi)
    key = f"{src_dir_name}/{bn}/{mid}"
    jp = runs_dir / bn / f"{mid}.json"
    pp = runs_dir / bn / f"{mid}.py"
    rec = json.loads(jp.read_text(encoding="utf-8"))
    code = pp.read_text(encoding="utf-8", errors="replace") if pp.exists() else ""

    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    s_expr = [m for m in muts if m.lineno not in exec_line_set]

    sb = rec.get("sandbox") or {}
    po_sb = rec.get("passing_only_sandbox", sb)
    old_mut = rec["mutation"]
    old_po_mut = rec.get("passing_only_mutation", old_mut)
    details = rec.get("mutation_details") or []

    entry: dict[str, Any] = {
        "source_dir": src_dir_name,
        "baseline": bn,
        "module_import": mi,
        "verdict": sb.get("verdict"),
        "po_verdict": po_sb.get("verdict"),
        "old_po_cond": old_po_mut.get("cond_mutation_score_pct"),
        "old_po_cov_all": old_po_mut.get("covered_fixed_mutants"),
        "old_po_cov_qtm": old_po_mut.get("covered_quantum_mutants"),
        "mode": "unchanged",
        "warnings": [],
    }

    if not code.strip():
        return key, entry

    if sb.get("verdict") == "VALID_PASS":
        # Fast path: single sandbox execution (0 mutant reruns!) to capture raw_executed_lines
        sbx = run_test_in_sandbox(code, target_file, target_py, timeout_sec=60, rerun_count=1)
        reexec_ok = (sbx.verdict == "VALID_PASS")
        if not reexec_ok:
            # Retry once on transient load glitch
            sbx2 = run_test_in_sandbox(code, target_file, target_py, timeout_sec=90, rerun_count=1)
            if sbx2.verdict == "VALID_PASS":
                sbx = sbx2
                reexec_ok = True
            else:
                entry["warnings"].append(f"reexec_verdict={sbx2.verdict}_fallback_frozen_exec_lines")
        if reexec_ok:
            stmt_union = set(sb.get("executed_lines") or []) | set(sbx.executed_lines)
            raw_set: set[int] | None = set(sbx.raw_executed_lines)
            mode_tag = "valid_pass_fast"
        else:
            # Environment drift guard: NEVER pull raw lines from a failing re-exec into a historically VALID_PASS record!
            stmt_union = set(sb.get("executed_lines") or [])
            raw_set = None
            mode_tag = "valid_pass_frozen_static_span"
        cov_lines = compute_mutant_covered_lines(target_file, stmt_union, raw_set)
        patch, cov_map = _recompute_cond_from_details(old_mut, details, cov_lines)
        entry.update({
            "mode": mode_tag,
            "raw_executed_lines_count": len(raw_set) if raw_set is not None else 0,
            "mutant_covered_lines_count": len(cov_lines),
            "mutation_patch": patch,
            "passing_only_mutation_patch": patch,
            "mutation_details_cov_map": cov_map,
            "new_po_cond": patch["cond_mutation_score_pct"],
            "new_po_cov_all": patch["covered_fixed_mutants"],
            "new_po_cov_qtm": patch["covered_quantum_mutants"],
        })
        return key, entry

    # Non-VALID_PASS raw suite:
    # 1. Update raw mutation_details coverage using static+recorded executed lines (raw kills are 0)
    raw_exec_recorded = set(sb.get("executed_lines") or [])
    raw_cov_lines = compute_mutant_covered_lines(target_file, raw_exec_recorded, None)
    raw_patch, raw_cov_map = _recompute_cond_from_details(old_mut, details, raw_cov_lines)
    entry["mutation_patch"] = raw_patch
    entry["mutation_details_cov_map"] = raw_cov_map

    # 2. If passing_only_sandbox succeeded, extract passing-only subset & evaluate ONLY newly covered S_expr mutants
    if po_sb.get("verdict") == "VALID_PASS":
        kept_code = ""
        try:
            kept_code = filter_passing_test_functions(code, target_py, timeout_sec=60)
        except Exception as exc:
            entry["warnings"].append(f"filter_err:{exc}")

        if kept_code and kept_code.strip():
            po_res = run_test_in_sandbox(kept_code, target_file, target_py, timeout_sec=60, rerun_count=1)
            if po_res.verdict != "VALID_PASS":
                po_res2 = run_test_in_sandbox(kept_code, target_file, target_py, timeout_sec=90, rerun_count=1)
                if po_res2.verdict == "VALID_PASS":
                    po_res = po_res2
                else:
                    entry["warnings"].append(f"po_reexec_verdict={po_res2.verdict}")
            po_stmt_union = set(po_sb.get("executed_lines") or []) | set(po_res.executed_lines)
            po_raw_set = set(po_res.raw_executed_lines)
            po_cov_lines = compute_mutant_covered_lines(target_file, po_stmt_union, po_raw_set)
            newly_cov_muts = [m for m in s_expr if m.lineno in po_cov_lines]

            # Evaluate ONLY newly covered S_expr mutants (delta added to exact frozen S_stmt counts)
            d_cov_all = d_kc_all = d_cov_q = d_kc_q = d_cov_c = d_kc_c = 0
            if newly_cov_muts and po_res.verdict == "VALID_PASS":
                sub_res = evaluate_against_frozen_mutants(
                    test_code=kept_code,
                    module_import=mi,
                    target_python=target_py,
                    mutants=newly_cov_muts,
                    executed_lines=po_stmt_union,
                    raw_executed_lines=po_raw_set,
                    target_module_path=target_file,
                    suite_valid_pass=True,
                    timeout_sec=45,
                    max_workers=2,
                )
                for sd in sub_res.get("details", []):
                    is_q = str(sd.get("operator", "")).startswith("QTM_")
                    killed = bool(sd.get("killed", False))
                    d_cov_all += 1
                    if killed:
                        d_kc_all += 1
                    if is_q:
                        d_cov_q += 1
                        if killed:
                            d_kc_q += 1
                    else:
                        d_cov_c += 1
                        if killed:
                            d_kc_c += 1

            # Exact additive update over S_stmt (where old_is_line_covered was already exact; all S_expr had old_cov=False)
            old_cov_all = int(old_po_mut.get("covered_fixed_mutants", 0))
            old_kc_all = int(old_po_mut.get("killed_on_covered", 0))
            old_killed_tot = int(old_po_mut.get("killed_total", old_po_mut.get("killed_fixed_mutants", 0)))
            new_cov_all = min(int(old_po_mut.get("total_fixed_mutants", 20)), old_cov_all + d_cov_all)
            new_kc_all = min(old_killed_tot, new_cov_all, old_kc_all + d_kc_all)
            assert new_kc_all >= min(old_killed_tot, old_kc_all), (
                f"Sanity fail on {key}: old_kc_all={old_kc_all}, old_killed_tot={old_killed_tot}, new_kc_all={new_kc_all}"
            )

            q_tot = int(old_po_mut.get("quantum_fixed_mutants", 0))
            old_cov_q = int(old_po_mut.get("covered_quantum_mutants", 0))
            old_kc_q = int(old_po_mut.get("quantum_killed_on_covered", 0))
            old_q_killed = int(old_po_mut.get("quantum_killed", 0))
            new_cov_q = min(q_tot, old_cov_q + d_cov_q)
            new_kc_q = min(old_q_killed, new_cov_q, old_kc_q + d_kc_q)

            c_tot = int(old_po_mut.get("classical_fixed_mutants", 0))
            old_cov_c = int(old_po_mut.get("covered_classical_mutants", max(0, old_cov_all - old_cov_q)))
            old_kc_c = int(old_po_mut.get("classical_killed_on_covered", max(0, old_kc_all - old_kc_q)))
            old_c_killed = int(old_po_mut.get("classical_killed", 0))
            new_cov_c = min(c_tot, old_cov_c + d_cov_c)
            new_kc_c = min(old_c_killed, new_cov_c, old_kc_c + d_kc_c)

            po_patch = {
                "covered_fixed_mutants": new_cov_all,
                "killed_on_covered": new_kc_all,
                "cond_mutation_score_pct": _pct(new_kc_all, new_cov_all),
                "covered_quantum_mutants": new_cov_q,
                "quantum_killed_on_covered": new_kc_q,
                "cond_quantum_mutation_score_pct": _pct(new_kc_q, new_cov_q) if q_tot > 0 else None,
                "covered_classical_mutants": new_cov_c,
                "classical_killed_on_covered": new_kc_c,
                "cond_classical_mutation_score_pct": _pct(new_kc_c, new_cov_c) if c_tot > 0 else None,
            }
            entry.update({
                "mode": "passing_only_delta",
                "raw_executed_lines_count": len(po_raw_set),
                "mutant_covered_lines_count": len(po_cov_lines),
                "newly_covered_s_expr": d_cov_all,
                "newly_killed_s_expr": d_kc_all,
                "newly_covered_s_expr_qtm": d_cov_q,
                "newly_killed_s_expr_qtm": d_kc_q,
                "passing_only_mutation_patch": po_patch,
                "new_po_cond": po_patch["cond_mutation_score_pct"],
                "new_po_cov_all": po_patch["covered_fixed_mutants"],
                "new_po_cov_qtm": po_patch["covered_quantum_mutants"],
            })
            return key, entry

    entry["mode"] = "non_passing_raw_only"
    return key, entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-dir", type=Path, default=BENCH_DIR / "exp1_motivation_v3")
    ap.add_argument("--out-dir", type=Path, default=BENCH_DIR / "exp1_motivation_v3_faithful")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume-passing-only", action="store_true", help="Reuse cached valid_pass_fast/non_passing entries and re-run only passing_only_delta entries")
    ap.add_argument("--refresh-warnings-and-audit", action="store_true", help="Reuse all clean cached entries, apply frozen static-span fallback to reexec_verdict warnings, and recompute raw un-overlaid BEFORE/AFTER audit")
    args = ap.parse_args()

    t0 = time.perf_counter()
    manifest = json.loads((args.frozen_dir / "exp1_manifest.json").read_text(encoding="utf-8"))
    raw_muts = json.loads((args.frozen_dir / "exp1_frozen_mutants.json").read_text(encoding="utf-8"))
    mut_pool = {k: [MutantSpec(**m) for m in v] for k, v in raw_muts.items()}

    all_mods = manifest["classical_modules"] + manifest["quantum_modules"]
    exec_sets: dict[str, set[int]] = {}
    struct_mods: dict[str, dict[str, Any]] = {}
    for m in all_mods:
        mi = m["module_import"]
        st = get_target_module_structure(m["module_path"])
        es = set(st["executable_lines"])
        exec_sets[mi] = es
        missed = [mt for mt in mut_pool[mi] if mt.lineno not in es]
        if missed:
            struct_mods[mi] = {
                "mod": m,
                "total_non_stmt_mutants": len(missed),
                "qtm_non_stmt_mutants": sum(1 for x in missed if x.operator.startswith("QTM_")),
            }

    print(f"[INFO] Structurally affected modules: {len(struct_mods)}/24", flush=True)

    # Collect unique (src_dir_name, runs_dir, bn, mod_info) jobs
    jobs: dict[str, tuple[str, Path, str, dict[str, Any]]] = {}
    for bn in MERGED_REPORT_ORDER:
        for mi, info in struct_mods.items():
            mid = safe_mod_id(mi)
            rec, src = _load_merged_record_with_source(bn, mid, apply_overlay=False)
            if rec is None:
                continue
            rdir = (args.out_dir / "runs_deepseek") if src == "exp1_motivation_v3_faithful" else (args.frozen_dir / "runs_deepseek")
            key = f"{src}/{bn}/{mid}"
            jobs[key] = (src, rdir, bn, info["mod"])

    # Also include frozen 600s/16k records for B6/B7/B8 so agent_budget_sensitivity uses identical coverage metric
    for bn in AGENT_TIMEOUT_PATCH_BASELINES:
        for mi, info in struct_mods.items():
            mid = safe_mod_id(mi)
            fp = args.frozen_dir / "runs_deepseek" / bn / f"{mid}.json"
            if fp.exists():
                key = f"exp1_motivation_v3/{bn}/{mid}"
                jobs.setdefault(key, ("exp1_motivation_v3", args.frozen_dir / "runs_deepseek", bn, info["mod"]))

    print(f"[INFO] Total distinct records to 0-API re-grade: {len(jobs)} (workers={args.workers})", flush=True)

    out_path = args.out_dir / "EXP1_COND_COVERAGE_V2_OVERLAY.json"
    records_out: dict[str, Any] = {}
    if (args.resume_passing_only or args.refresh_warnings_and_audit) and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8")).get("records") or {}
        for k, v in prev.items():
            if k not in jobs:
                continue
            if args.refresh_warnings_and_audit:
                if not v.get("warnings"):
                    records_out[k] = v
            elif args.resume_passing_only:
                if v.get("mode") != "passing_only_delta":
                    records_out[k] = v
        print(f"[INFO] Reused {len(records_out)} cached entries; re-grading {len(jobs) - len(records_out)} entries", flush=True)

    pending_jobs = {k: v for k, v in jobs.items() if k not in records_out}
    done = 0
    warn_count = sum(1 for v in records_out.values() if v.get("warnings"))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                _regrade_one_record,
                src, rdir, bn, mod_info, mut_pool[mod_info["module_import"]], exec_sets[mod_info["module_import"]],
            ): k
            for k, (src, rdir, bn, mod_info) in sorted(pending_jobs.items())
        }
        for f in as_completed(futs):
            k = futs[f]
            done += 1
            try:
                key, entry = f.result()
                records_out[key] = entry
                if entry.get("warnings"):
                    warn_count += 1
                    print(f"  [WARN {done}/{len(pending_jobs)}] {key}: {entry['warnings']}", flush=True)
                elif done % 10 == 0 or done == len(pending_jobs):
                    print(f"  [PROG {done}/{len(pending_jobs)}] {key} | mode={entry['mode']} | {entry.get('old_po_cond')} -> {entry.get('new_po_cond')}", flush=True)
            except Exception as exc:
                warn_count += 1
                print(f"  [ERR  {done}/{len(pending_jobs)}] {k}: {exc}", flush=True)

    # Full 240-run verification of killed_yet_uncovered (BEFORE vs AFTER)
    primary_10 = [bn for bn in MERGED_REPORT_ORDER if bn != "B9_advertest_raw"]
    old_kyu_all = old_kyu_qtm = new_kyu_all = new_kyu_qtm = 0
    remaining_kyu_cases = []
    for bn in primary_10:
        for m in all_mods:
            mi = m["module_import"]
            mid = safe_mod_id(mi)
            rec, src = _load_merged_record_with_source(bn, mid, apply_overlay=False)
            if rec is None:
                continue
            ov = records_out.get(f"{src}/{bn}/{mid}") or {}
            cov_map = ov.get("mutation_details_cov_map") or {}
            for d in (rec.get("mutation_details") or []):
                if not d.get("killed"):
                    continue
                is_q = str(d.get("operator", "")).startswith("QTM_")
                if not d.get("is_line_covered"):
                    old_kyu_all += 1
                    if is_q:
                        old_kyu_qtm += 1
                new_cov = cov_map.get(d["mutant_id"], d.get("is_line_covered"))
                if not new_cov:
                    new_kyu_all += 1
                    if is_q:
                        new_kyu_qtm += 1
                    remaining_kyu_cases.append(f"{bn}/{mi}:{d['mutant_id']}@L{d['lineno']}")

    overlay = {
        "schema_version": "exp1_cond_coverage_v2_overlay",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": (
            "Zero-API conditional coverage re-evaluation fixing AST statement-start vs mutant expression-line "
            "coverage mismatch (Bug #1). Frozen exp1_motivation_v3/ remains 0 bytes altered."
        ),
        "structurally_affected_modules": {
            mi: {
                "total_non_stmt_mutants": v["total_non_stmt_mutants"],
                "qtm_non_stmt_mutants": v["qtm_non_stmt_mutants"],
            }
            for mi, v in sorted(struct_mods.items())
        },
        "audit": {
            "records_regraded": len(records_out),
            "warnings": warn_count,
            "primary10_old_killed_yet_uncovered_all": old_kyu_all,
            "primary10_old_killed_yet_uncovered_qtm": old_kyu_qtm,
            "primary10_new_killed_yet_uncovered_all": new_kyu_all,
            "primary10_new_killed_yet_uncovered_qtm": new_kyu_qtm,
            "remaining_killed_yet_uncovered_cases": remaining_kyu_cases,
            "wall_sec": round(time.perf_counter() - t0, 1),
        },
        "records": dict(sorted(records_out.items())),
    }

    out_path.write_text(json.dumps(overlay, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== REGRADE DONE in {overlay['audit']['wall_sec']}s ===", flush=True)
    print(f"Audit: {json.dumps(overlay['audit'], indent=2)}", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
