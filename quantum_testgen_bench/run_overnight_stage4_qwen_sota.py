#!/usr/bin/env python3
"""Overnight Stage 4 (80 runs): 4 Top-Venue SOTA Baselines on `Unseen-20` with `Qwen`.

Runs exact frozen faithful implementations of:
  - `B2_coverup`    (FSE'25)
  - `B3_testweaver` (ICSE'26)
  - `B9_advertest`  (ISSTA'26)
  - `B10_ach`       (FSE'25 Meta ACH)
on `Unseen-20` with `model="Qwen"` (5-key concurrency) into isolated
`exp2_unseen20_v2/rq5_qwen_eval/sota_eval/`, and compares them directly against
sealed `Qwen QSemCov_Full` (Wilcoxon + Holm-4 + McNemar + SHA-256 seal).

Strictly ZERO bytes modified in any sealed directory or frozen script.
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
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import exp2_run_store as store
from faithful_baselines import (
    run_B2_coverup_faithful,
    run_B3_testweaver_faithful,
    run_B9_advertest,
    run_B10_ach,
)
from run_exp2_eval import _generation_outage, _grade_checkpoint, _known_token_usage
from run_exp2_rq5_qwen import _bootstrap_ci, _exact_mcnemar_p, _exact_wilcoxon_p, _holm, _load_api_keys
from run_g1_g2_g3_pilot import sha256_file, sha256_str
from run_phase3_baselines import load_env

EXP2_DIR = BENCH_DIR / "exp2_unseen20_v2"
QWEN_RUNS = EXP2_DIR / "rq5_qwen_eval" / "runs_qwen"
DEFAULT_OUT = EXP2_DIR / "rq5_qwen_eval" / "sota_eval"
DEFAULT_KEYS_FILE = Path(
    r"C:\Users\Lenovo\.gemini\antigravity\brain\d7b2ef8d-1ff2-4df6-bbcd-a00dd9c5e093\scratch\csu_api_keys.txt"
)

SOTA_ARMS = ["B2_coverup", "B3_testweaver", "B9_advertest", "B10_ach"]


def _build_report(
    out_dir: Path,
    runs_dir: Path,
    manifest: dict[str, Any],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    planned_arms: list[str],
) -> bool:
    mods = [m["module_import"] for m in manifest["quantum_modules"]]
    fw_by_mod = {m["module_import"]: m["framework"] for m in manifest["quantum_modules"]}

    recs_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in planned_arms:
        recs_by_arm[arm] = {}
        for mi in mods:
            p = runs_dir / arm / f"{mi}.json"
            if p.exists():
                recs_by_arm[arm][mi] = store.read_json(p)

    full_recs = {}
    for mi in mods:
        p = QWEN_RUNS / "QSemCov_Full" / f"{mi}.json"
        if p.exists():
            full_recs[mi] = store.read_json(p)

    missing = [f"{arm}/{mi}" for arm in planned_arms for mi in mods if mi not in recs_by_arm[arm]]
    complete = (len(missing) == 0)

    def _sum_arm(arm: str, recs: dict[str, dict[str, Any]]) -> dict[str, Any]:
        ms = [mi for mi in mods if mi in recs]
        if not ms:
            return {"arm": arm, "n": 0}
        lcs = [recs[mi]["passing_only_sandbox"]["valid_line_coverage_pct"] for mi in ms]
        bcs = [recs[mi]["passing_only_sandbox"]["valid_branch_coverage_pct"] for mi in ms]
        mk = sum(recs[mi]["passing_only_mutation"]["killed_total"] for mi in ms)
        mt = sum(recs[mi]["passing_only_mutation"]["total_fixed_mutants"] for mi in ms)
        qk = sum(recs[mi]["passing_only_mutation"]["quantum_killed"] for mi in ms)
        qt = sum(recs[mi]["passing_only_mutation"]["quantum_fixed_mutants"] for mi in ms)
        qmac = statistics.mean(recs[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"] for mi in ms)
        vp = sum(1 for mi in ms if (recs[mi].get("sandbox") or {}).get("verdict") == "VALID_PASS")
        efp = sum((recs[mi].get("equiv_fp") or {}).get("total_false_positives", 0) for mi in ms if not (recs[mi].get("equiv_fp") or {}).get("incomplete"))
        echk = sum((recs[mi].get("equiv_fp") or {}).get("total_triggered_checks", 0) for mi in ms if not (recs[mi].get("equiv_fp") or {}).get("incomplete"))
        toks = [float((recs[mi].get("gen_meta") or {}).get("total_tokens", 0)) for mi in ms]
        errs = sum(1 for mi in ms if int((recs[mi].get("gen_meta") or {}).get("llm_error_count", 0) or 0) > 0)
        ck, ct = mk - qk, mt - qt
        eff = (qk / (sum(toks) / 100_000.0)) if sum(toks) > 0 else 0.0
        by_fw: dict[str, list[int]] = {}
        for mi in ms:
            fw = fw_by_mod[mi]
            by_fw.setdefault(fw, [0, 0])
            by_fw[fw][0] += int(recs[mi]["passing_only_mutation"]["quantum_killed"])
            by_fw[fw][1] += int(recs[mi]["passing_only_mutation"]["quantum_fixed_mutants"])
        return {
            "arm": arm, "n": len(ms), "valid_pass": vp, "llm_error_runs": errs,
            "lc_pct": round(statistics.mean(lcs), 2), "bc_pct": round(statistics.mean(bcs), 2),
            "mut_killed": mk, "mut_total": mt, "mut_micro_pct": round(100.0 * mk / mt, 2),
            "qtm_killed": qk, "qtm_total": qt, "qtm_micro_pct": round(100.0 * qk / qt, 2),
            "qtm_macro_pct": round(qmac, 2),
            "within_quantum_gap_pp": round(100.0 * ck / ct - 100.0 * qk / qt, 2) if (ct and qt) else 0.0,
            "all_eqfp": f"{efp}/{echk}", "all_eqfp_pct": round(100.0 * efp / echk, 2) if echk else None,
            "avg_tokens_k": round(statistics.mean(toks) / 1000.0, 1),
            "qtm_kills_per_100k_tok": round(eff, 2),
            "by_framework_qtm": {fw: f"{v[0]}/{v[1]} ({100.0*v[0]/v[1]:.1f}%)" for fw, v in sorted(by_fw.items())},
        }

    paired: dict[str, dict[str, Any]] = {}
    for arm in planned_arms:
        shared = [mi for mi in mods if mi in full_recs and mi in recs_by_arm[arm]]
        if not shared:
            paired[arm] = {"pair": f"QSemCov_Full vs {arm} (Qwen)", "n": 0}
            continue
        dq = [
            full_recs[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]
            - recs_by_arm[arm][mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]
            for mi in shared
        ]
        w = sum(1 for d in dq if d > 1e-9); l = sum(1 for d in dq if d < -1e-9); t = len(dq) - w - l
        oaq = obq = oat = obt = 0
        for mi in shared:
            df = {x["mutant_id"]: bool(x["killed"]) for x in full_recs[mi]["passing_only_mutation_details"]}
            ds = {x["mutant_id"]: bool(x["killed"]) for x in recs_by_arm[arm][mi]["passing_only_mutation_details"]}
            for fm in mutants_by_mod[mi]:
                mid = fm["mutant_id"]
                if df[mid] and not ds[mid]:
                    oat += 1
                    if fm["family"] == "QUANTUM": oaq += 1
                elif ds[mid] and not df[mid]:
                    obt += 1
                    if fm["family"] == "QUANTUM": obq += 1
        paired[arm] = {
            "pair": f"QSemCov_Full vs {arm} (Qwen)",
            "n": len(shared),
            "delta_qmut_macro_pp": round(statistics.mean(dq), 2),
            "ci95_qmut_pp": _bootstrap_ci(dq),
            "wilcoxon_p_qmut": _exact_wilcoxon_p(dq),
            "wtl_qmut": f"{w}W/{t}T/{l}L",
            "mcnemar_total": {"only_full": oat, "only_sota": obt, "p": _exact_mcnemar_p(oat, obt)},
            "mcnemar_qtm": {"only_full": oaq, "only_sota": obq, "p": _exact_mcnemar_p(oaq, obq)},
        }
    holm4 = _holm({k: v.get("wilcoxon_p_qmut") for k, v in paired.items() if v.get("n", 0) > 0})
    for k, v in paired.items():
        if k in holm4:
            v["holm4_p_qmut"] = holm4[k]

    arms_sum = {arm: _sum_arm(arm, recs_by_arm[arm]) for arm in planned_arms}
    arms_sum["QSemCov_Full"] = _sum_arm("QSemCov_Full", full_recs)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "Qwen",
        "complete": complete,
        "missing": missing,
        "arms": arms_sum,
        "paired_vs_qsemcov_full": paired,
    }
    store.atomic_json(out_dir / "QWEN_SOTA_SUMMARY.json", summary)

    lines = [
        "# Experiment 2 RQ5 — 4 Top-Venue SOTA Baselines vs `QSemCov_Full` on `Qwen` (`Unseen-20`)",
        "",
        f"- **Generated**: `{summary['generated_at']}` | **Model**: `Qwen` | **Complete**: `{complete}` (`{len(missing)}` missing)",
        "",
        "## Table 1: Overall Results (`Qwen`, 400 Mutants / 114 `QTM_*`)",
        "",
        "| Method (`Qwen`) | n (VP) | LC / BC | **PO-Mut (400)** | **PO-QMut (114)** *(Micro / Macro)* | `CLS−QTM` | All-EqFP | Avg Tok | QTM / 100k Tok |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in [*planned_arms, "QSemCov_Full"]:
        s = arms_sum[arm]
        if s["n"] == 0:
            continue
        lines.append(
            f"| `{arm}` | {s['n']} ({s['valid_pass']}) | {s['lc_pct']}% / {s['bc_pct']}% | "
            f"**{s['mut_micro_pct']}%** ({s['mut_killed']}/{s['mut_total']}) | "
            f"**{s['qtm_micro_pct']}%** / {s['qtm_macro_pct']}% ({s['qtm_killed']}/{s['qtm_total']}) | "
            f"{s['within_quantum_gap_pp']:+.1f}pp | {s['all_eqfp']} ({s['all_eqfp_pct']}%) | "
            f"{s['avg_tokens_k']}k | **{s['qtm_kills_per_100k_tok']}** |"
        )
    lines += [
        "",
        "## Table 2: Paired Statistical Tests (`Qwen QSemCov_Full` vs 4 SOTA Baselines)",
        "",
        "| Comparison | n | ΔQMut Macro `[95% CI]` | Wilc `p` (`Holm-4`) | W/T/L | McNemar Total | McNemar QTM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in planned_arms:
        p = paired[arm]
        if p["n"] == 0:
            continue
        mt, mq = p["mcnemar_total"], p["mcnemar_qtm"]
        lines.append(
            f"| `{p['pair']}` | {p['n']} | `{p['delta_qmut_macro_pp']:+.2f}pp` `{p['ci95_qmut_pp']}` | "
            f"`{p['wilcoxon_p_qmut']:.4g}` (`{p.get('holm4_p_qmut'):.4g}`) | `{p['wtl_qmut']}` | "
            f"`{mt['only_full']}:{mt['only_sota']}` (`p={mt['p']:.4g}`) | "
            f"`{mq['only_full']}:{mq['only_sota']}` (`p={mq['p']:.4g}`) |"
        )
    store.atomic_text(out_dir / "QWEN_SOTA_REPORT.md", "\n".join(lines) + "\n")

    if complete:
        files: dict[str, str] = {}
        for arm in planned_arms:
            for sub_arm in store.arms(arm):
                for mi in mods:
                    for suf in (".generated.json", ".json", ".py"):
                        p = store.path_for(runs_dir, sub_arm, mi, suf)
                        if p.exists():
                            files[str(p.relative_to(out_dir)).replace("\\", "/")] = sha256_file(p)
        for ex in ("QWEN_SOTA_SUMMARY.json", "QWEN_SOTA_REPORT.md"):
            files[ex] = sha256_file(out_dir / ex)
        fp = runs_dir / store.FREEZE
        if fp.exists():
            files[str(fp.relative_to(out_dir)).replace("\\", "/")] = sha256_file(fp)
        store.atomic_json(
            out_dir / store.FINAL,
            {"sealed_at": datetime.now().isoformat(timespec="seconds"), "model": "Qwen", "planned_arms": planned_arms, "files": files},
        )
    return complete


def main() -> int:
    ap = argparse.ArgumentParser(description="Overnight Stage 4: 4 Top-Venue SOTA Baselines on Unseen-20 with Qwen")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arms", nargs="+", choices=SOTA_ARMS, default=SOTA_ARMS)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS_FILE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    runs_dir = out_dir / "runs_qwen"
    manifest = store.read_json(EXP2_DIR / "exp2_manifest.json")
    muts_raw = store.read_json(EXP2_DIR / "exp2_frozen_mutants.json")
    mutants_by_mod = muts_raw.get("mutants_by_module") or muts_raw
    mods_lpt = sorted(
        manifest["quantum_modules"],
        key=lambda m: int(m.get("exec_lines", 0)) + 2 * int(m.get("branch_headers", 0)),
        reverse=True,
    )

    if args.report_only:
        ok = _build_report(out_dir, runs_dir, manifest, mutants_by_mod, args.arms)
        print(f"[REPORT-ONLY] Stage 4 Qwen SOTA complete={ok}", flush=True)
        return 0 if ok else 1

    if args.dry_run:
        for m in mods_lpt:
            store.require(Path(m["module_path"]).exists(), f"Missing {m['module_import']}")
            store.require((QWEN_RUNS / "QSemCov_Full" / f"{m['module_import']}.json").exists(), f"Missing Qwen Full {m['module_import']}")
        print(f"[DRY-RUN STAGE 4] Qwen SOTA {args.arms} × 20 = {len(args.arms)*20} runs verified.", flush=True)
        return 0

    env = load_env(BENCH_DIR / ".env")
    base_url = env.get("OPENAI_BASE_URL") or env.get("DEEPSEEK_BASE_URL") or "https://api.chat.csu.edu.cn/v1"
    keys = _load_api_keys(args.keys_file)
    store.require(len(keys) > 0, "No CSU API keys found")
    key_pool: queue.Queue[str] = queue.Queue()
    eff_workers = max(1, int(args.workers))
    for i in range(eff_workers):
        key_pool.put(keys[i % len(keys)])

    with store.exclusive_directory(runs_dir):
        fhashes = {
            "run_overnight_stage4_qwen_sota.py": sha256_file(Path(__file__)),
            "faithful_baselines.py": sha256_file(BENCH_DIR / "faithful_baselines.py"),
            "run_exp2_eval.py": sha256_file(BENCH_DIR / "run_exp2_eval.py"),
            "exp2_manifest.json": sha256_file(EXP2_DIR / "exp2_manifest.json"),
            "exp2_frozen_mutants.json": sha256_file(EXP2_DIR / "exp2_frozen_mutants.json"),
        }
        meta_fr = {"schema": store.SCHEMA, "experiment": "exp2_rq5_qwen_sota", "model": "Qwen", "arms": sorted(args.arms), "files": fhashes}
        freeze_id = store.digest(meta_fr)
        fp = runs_dir / store.FREEZE
        if not fp.exists():
            store.atomic_json(fp, {**meta_fr, "freeze_id": freeze_id, "created_at": datetime.now().isoformat(timespec="seconds")})
        else:
            store.require(store.read_json(fp)["freeze_id"] == freeze_id, "Stage 4 freeze mismatch")

        # Run B2, B10, B3, B9 (fastest/highest value first across LPT modules)
        arm_order = [a for a in ("B2_coverup", "B10_ach", "B3_testweaver", "B9_advertest") if a in args.arms]
        jobs = [(arm, m) for arm in arm_order for m in mods_lpt]
        print(f"=== [STAGE 4] Qwen SOTA ({len(jobs)} runs, arms={arm_order}, workers={eff_workers}) ===", flush=True)

        def _one(arm: str, m: dict[str, Any]):
            mi = m["module_import"]
            muts = mutants_by_mod[mi]
            target_file = Path(m["module_path"])
            target_py = Path(m["target_python"])
            gen_path = store.path_for(runs_dir, arm, mi, ".generated.json")
            if gen_path.exists():
                entry = store.load_checkpoint(runs_dir, arm, mi, freeze_id)
            else:
                src = target_file.read_text(encoding="utf-8", errors="replace")
                last_codes: dict[str, str] = {}
                last_meta: dict[str, Any] = {}
                for att in range(3):
                    k = key_pool.get()
                    try:
                        if arm == "B2_coverup":
                            c, meta = run_B2_coverup_faithful(src, mi, target_file, target_py, base_url, k, "Qwen")
                            codes = {arm: c or ""}
                        elif arm == "B3_testweaver":
                            c, meta = run_B3_testweaver_faithful(src, mi, target_file, target_py, base_url, k, "Qwen")
                            codes = {arm: c or ""}
                        elif arm == "B9_advertest":
                            rc_, fc_, meta = run_B9_advertest(src, mi, target_file, target_py, base_url, k, "Qwen")
                            codes = {"B9_advertest_raw": rc_ or "", arm: fc_ or ""}
                        elif arm == "B10_ach":
                            c, meta = run_B10_ach(src, mi, target_file, target_py, base_url, k, "Qwen")
                            codes = {arm: c or ""}
                        else:
                            raise ValueError(arm)
                    finally:
                        key_pool.put(k)
                    meta["token_usage_complete"] = _known_token_usage(meta, {})
                    meta["infra_retry_count"] = att
                    last_codes, last_meta = codes, meta
                    if not _generation_outage(codes[arm], meta, {}) and int(meta.get("llm_error_count", 0) or 0) == 0:
                        break
                    print(f"  [RETRY S4] {arm}/{mi} att={att+1} errs={meta.get('llm_error_count')}", flush=True)
                    time.sleep(5)
                store.require(int(last_meta.get("llm_error_count", 0) or 0) == 0, f"{arm}/{mi}: LLM error persisted")
                entry = store.checkpoint(runs_dir, arm, mi, last_codes, last_meta, freeze_id)
            recs_out = []
            for sub_arm in store.arms(arm):
                recs_out.append(_grade_checkpoint(runs_dir, entry, sub_arm, m, muts))
            return arm, mi, recs_out[-1]

        done = 0
        errs = 0
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_one, arm, m): (arm, m["module_import"]) for arm, m in jobs}
            for f in as_completed(futs):
                arm, mi = futs[f]
                try:
                    _, _, r = f.result()
                    done += 1
                    sb = r["passing_only_sandbox"]; mu = r["passing_only_mutation"]; eq = r.get("equiv_fp") or {}
                    print(
                        f"  [S4 {done:2d}/{len(jobs)}] {arm:15s} | {mi:45s} | LC={sb['valid_line_coverage_pct']:5.1f}% "
                        f"Mut={mu['killed_total']:2d}/20 QTM={mu['quantum_killed']:2d}/{mu['quantum_fixed_mutants']:2d} | "
                        f"EqFP={eq.get('total_false_positives',0)}/{eq.get('total_triggered_checks',0)} | Tok={r['gen_meta'].get('total_tokens',0)/1000:5.1f}k",
                        flush=True,
                    )
                    if done % 10 == 0:
                        _build_report(out_dir, runs_dir, manifest, mutants_by_mod, args.arms)
                except Exception as exc:
                    errs += 1
                    print(f"  [ERROR S4] {arm}/{mi}: {exc}\n{traceback.format_exc()[-400:]}", flush=True)

        ok = _build_report(out_dir, runs_dir, manifest, mutants_by_mod, args.arms)
        print(f"=== [STAGE 4 DONE] complete={ok} errs={errs} ===", flush=True)
        return 0 if (ok and errs == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
