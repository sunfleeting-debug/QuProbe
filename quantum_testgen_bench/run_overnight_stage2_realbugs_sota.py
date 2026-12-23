#!/usr/bin/env python3
"""Overnight Stage 2 (92 runs): External Top-Venue SOTA Baselines on `Real-Bugs-46` (`DeepSeek`).

Runs faithful `B2_coverup` (FSE'25) and `B10_ach` (FSE'25 Meta ACH — same Post-Fix -> Pre-Fix
regression protection protocol!) across all 46 frozen real historical quantum bugs using
5-key process-isolated concurrency (`ProcessPoolExecutor`, mandatory because `_worker_run_bug_arms`
sets per-process `PYTHONPATH` hooks).

Strictly ZERO bytes modified in `real_bugs_eval_v1/runs_deepseek/`, `_snapshots/`, or any frozen file.
All outputs live strictly in `real_bugs_eval_v1/sota_eval/`.
"""
from __future__ import annotations

import os

for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import json
import math
import statistics
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import exp2_run_store as store
from run_exp2_rq5_qwen import _exact_mcnemar_p, _load_api_keys
from run_g1_g2_g3_pilot import sha256_file
from run_phase3_baselines import load_env
from run_real_bugs_eval import (
    DEFAULT_MANIFEST,
    DEFAULT_OUT_DIR as RB_SEALED_DIR,
    _load_gold_index,
    _worker_run_bug_arms,
)

DEFAULT_OUT = RB_SEALED_DIR / "sota_eval"
DEFAULT_KEYS_FILE = Path(
    r"C:\Users\Lenovo\.gemini\antigravity\brain\d7b2ef8d-1ff2-4df6-bbcd-a00dd9c5e093\scratch\csu_api_keys.txt"
)
DEFAULT_ARMS = ["B2_coverup", "B10_ach"]


def _worker_task_with_retry(
    bug: dict[str, Any],
    arms: list[str],
    gold_index: dict[tuple[str, str], dict[str, Any]],
    runs_dir_str: str,
    snap_root_str: str,
    base_url: str,
    api_key: str,
    model: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Process-isolated wrapper with automatic retry if any arm ends with llm_error_count > 0."""
    for pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(pk, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"

    bid = bug["bug_id"]
    runs_dir = Path(runs_dir_str)
    for attempt in range(3):
        recs = _worker_run_bug_arms(
            bug, arms, gold_index, runs_dir_str, snap_root_str,
            base_url, api_key, model, base_budget=8, p3_budget=4, force=False,
        )
        bad_arms = [
            r["arm"] for r in recs
            if int((r.get("gen_meta") or {}).get("llm_error_count", 0) or 0) > 0
        ]
        if not bad_arms:
            return bid, recs
        print(f"  [RETRY RB-SOTA] {bid}: attempt {attempt+1} bad_arms={bad_arms}", flush=True)
        for ba in bad_arms:
            (runs_dir / ba / f"{bid}.json").unlink(missing_ok=True)
            (runs_dir / ba / f"{bid}.py").unlink(missing_ok=True)
        time.sleep(5)
    return bid, recs


def _summarize_arm(bugs: list[dict[str, Any]], arm_dir: Path, arm: str) -> dict[str, Any]:
    recs: dict[str, dict[str, Any]] = {}
    for b in bugs:
        p = arm_dir / f"{b['bug_id']}.json"
        if p.exists():
            recs[b["bug_id"]] = json.loads(p.read_text(encoding="utf-8"))
    n_tot = len(recs)
    if n_tot == 0:
        return {"arm": arm, "n": 0}
    fix3 = po_p2f_all = po_p2f_clean = n_clean = 0
    qc_hit = qc_tot = fe_hit = fe_tot = 0
    eq_fp = eq_tr = eq_inc = llm_errs = 0
    toks = []
    by_fw: dict[str, list[int]] = {}
    by_tier: dict[str, list[int]] = {}
    for b in bugs:
        bid = b["bug_id"]
        if bid not in recs:
            continue
        r = recs[bid]
        fr = r.get("fix_replay") or {}
        br = r.get("bug_replay") or {}
        if fr.get("pass_3x"):
            fix3 += 1
        hit = bool(r.get("po_strict_3x_p2f"))
        inc = bool(r.get("replay_incomplete")) or bool(fr.get("incomplete")) or bool(br.get("incomplete"))
        if hit:
            po_p2f_all += 1
        if not inc:
            n_clean += 1
            if hit:
                po_p2f_clean += 1
        if b["stratum"] == "quantum-core":
            qc_tot += 1
            if hit: qc_hit += 1
        else:
            fe_tot += 1
            if hit: fe_hit += 1
        fw = b["framework"]
        by_fw.setdefault(fw, [0, 0]); by_fw[fw][1] += 1; by_fw[fw][0] += int(hit)
        ti = b["tier"]
        by_tier.setdefault(ti, [0, 0]); by_tier[ti][1] += 1; by_tier[ti][0] += int(hit)
        eq = r.get("equiv_fp") or {}
        if eq.get("incomplete") is False:
            eq_fp += int(eq.get("total_false_positives", 0))
            eq_tr += int(eq.get("total_triggered_checks", 0))
        else:
            eq_inc += 1
        gm = r.get("gen_meta") or {}
        toks.append(float(gm.get("total_tokens", 0)))
        if int(gm.get("llm_error_count", 0) or 0) > 0:
            llm_errs += 1
    return {
        "arm": arm, "n": n_tot, "n_clean": n_clean, "fix_3x_pass": fix3,
        "po_p2f_all46": po_p2f_all, "po_p2f_all46_pct": round(100.0 * po_p2f_all / n_tot, 2),
        "po_p2f_clean": po_p2f_clean, "po_p2f_clean_pct": round(100.0 * po_p2f_clean / n_clean, 2) if n_clean else 0.0,
        "quantum_core": f"{qc_hit}/{qc_tot}", "framework_eng": f"{fe_hit}/{fe_tot}",
        "all_eqfp": f"{eq_fp}/{eq_tr}", "all_eqfp_pct": round(100.0 * eq_fp / eq_tr, 2) if eq_tr else None,
        "eqfp_incomplete": eq_inc, "llm_error_runs": llm_errs,
        "avg_tokens_k": round(statistics.mean(toks) / 1000.0, 1) if toks else 0.0,
        "by_framework_all46": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_fw.items())},
        "by_tier_all46": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_tier.items())},
    }


def _build_report(out_dir: Path, runs_dir: Path, bugs: list[dict[str, Any]], planned_arms: list[str]) -> bool:
    missing = [
        f"{arm}/{b['bug_id']}"
        for arm in planned_arms
        for b in bugs
        if not (runs_dir / arm / f"{b['bug_id']}.json").exists()
    ]
    complete = (len(missing) == 0)

    # Compare against sealed Real-Bugs-46 arms (read-only)
    sealed_runs = RB_SEALED_DIR / "runs_deepseek"
    sums: dict[str, dict[str, Any]] = {}
    for arm in planned_arms:
        sums[arm] = _summarize_arm(bugs, runs_dir / arm, arm)
    for sarm in ("BASE", "FixedContract_EqGate", "QSemCov_no_EqGate", "QSemCov_Full"):
        if (sealed_runs / sarm).exists():
            sums[sarm] = _summarize_arm(bugs, sealed_runs / sarm, sarm)

    # Paired McNemar (all-46 Protocol A conservative denominator): QSemCov_Full vs each SOTA
    paired: dict[str, Any] = {}
    full_dir = sealed_runs / "QSemCov_Full"
    if full_dir.exists():
        for arm in planned_arms:
            sdir = runs_dir / arm
            only_f = only_s = both = neither = shared = 0
            for b in bugs:
                bid = b["bug_id"]
                pf = full_dir / f"{bid}.json"
                ps = sdir / f"{bid}.json"
                if not (pf.exists() and ps.exists()):
                    continue
                shared += 1
                hf = bool(json.loads(pf.read_text(encoding="utf-8")).get("po_strict_3x_p2f"))
                hs = bool(json.loads(ps.read_text(encoding="utf-8")).get("po_strict_3x_p2f"))
                if hf and not hs: only_f += 1
                elif hs and not hf: only_s += 1
                elif hf and hs: both += 1
                else: neither += 1
            paired[f"QSemCov_Full_vs_{arm}"] = {
                "n": shared, "only_full": only_f, "only_sota": only_s,
                "both": both, "neither": neither, "mcnemar_p": _exact_mcnemar_p(only_f, only_s),
            }

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "complete": complete,
        "missing_count": len(missing),
        "missing": missing[:20],
        "arms": sums,
        "paired_protocol_a_all46": paired,
    }
    store.atomic_json(out_dir / "REAL_BUGS_SOTA_SUMMARY.json", summary)

    lines = [
        "# Experiment 3 (Battlefield 2A) — External Top-Venue SOTA Baselines on `Real-Bugs-46` (`DeepSeek`)",
        "",
        f"- **Generated**: `{summary['generated_at']}` | **Complete**: `{complete}` (`{len(missing)}` missing)",
        "",
        "## Table 1: External SOTA (`B2_coverup`, `B10_ach`) vs Sealed Internal Ladder (`Real-Bugs-46`, Protocol A `90s` Replay)",
        "",
        "| Arm | n (`Clean`) | `Fix 3/3` | **All-46 `PO 3/3 P→F`** | **Clean-Denom `P→F`** | `quantum-core` | `framework-eng` | `All-EqFP` *(inc)* | Avg Tok |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in [*planned_arms, "BASE", "FixedContract_EqGate", "QSemCov_no_EqGate", "QSemCov_Full"]:
        s = sums.get(arm)
        if not s or s.get("n", 0) == 0:
            continue
        lines.append(
            f"| `{arm}` | {s['n']} (`{s['n_clean']}`) | {s['fix_3x_pass']}/{s['n']} | "
            f"**{s['po_p2f_all46']}/{s['n']} ({s['po_p2f_all46_pct']}%)** | "
            f"{s['po_p2f_clean']}/{s['n_clean']} ({s['po_p2f_clean_pct']}%) | "
            f"{s['quantum_core']} | {s['framework_eng']} | "
            f"{s['all_eqfp']} ({s['all_eqfp_pct']}%, inc={s['eqfp_incomplete']}) | {s['avg_tokens_k']}k |"
        )
    lines += [
        "",
        "## Table 2: Paired Exact McNemar (`QSemCov_Full` vs External SOTA, All-46 Protocol A)",
        "",
        "| Comparison | n | `only_Full : only_SOTA` | `both / neither` | Exact McNemar `p` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for k, v in paired.items():
        lines.append(f"| `{k}` | {v['n']} | **`{v['only_full']} : {v['only_sota']}`** | `{v['both']} / {v['neither']}` | **`{v['mcnemar_p']:.4g}`** |")
    store.atomic_text(out_dir / "REAL_BUGS_SOTA_REPORT.md", "\n".join(lines) + "\n")

    if complete:
        files: dict[str, str] = {}
        for arm in planned_arms:
            for b in bugs:
                for suf in (".json", ".py"):
                    p = runs_dir / arm / f"{b['bug_id']}{suf}"
                    if p.exists():
                        files[str(p.relative_to(out_dir)).replace("\\", "/")] = sha256_file(p)
        for ex in ("REAL_BUGS_SOTA_SUMMARY.json", "REAL_BUGS_SOTA_REPORT.md", "PRE_RUN_FREEZE_SHA256.json"):
            ep = out_dir / ex
            if ep.exists():
                files[ex] = sha256_file(ep)
        store.atomic_json(
            out_dir / store.FINAL,
            {"sealed_at": datetime.now().isoformat(timespec="seconds"), "arms": planned_arms, "n_bugs": len(bugs), "files": files},
        )
    return complete


def main() -> int:
    ap = argparse.ArgumentParser(description="Overnight Stage 2: Real-Bugs-46 External SOTA (B2_coverup + B10_ach)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arms", nargs="+", choices=["B2_coverup", "B10_ach", "B3_testweaver", "B9_advertest"], default=DEFAULT_ARMS)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS_FILE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    runs_dir = out_dir / "runs_deepseek"
    snap_root = out_dir / "_snapshots"
    mdata = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    bugs = list(mdata["bugs"])

    if args.report_only:
        ok = _build_report(out_dir, runs_dir, bugs, args.arms)
        print(f"[REPORT-ONLY] Stage 2 Real-Bugs SOTA complete={ok}", flush=True)
        return 0 if ok else 1

    env = load_env(BENCH_DIR / ".env")
    base_url = env.get("OPENAI_BASE_URL") or env.get("DEEPSEEK_BASE_URL") or "https://api.chat.csu.edu.cn/v1"
    keys = _load_api_keys(args.keys_file)
    if args.dry_run:
        store.require(len(bugs) == 46, f"Expected 46 bugs, got {len(bugs)}")
        print(f"[DRY-RUN STAGE 2] Real-Bugs-46 SOTA arms={args.arms} ({len(bugs)*len(args.arms)} runs) keys={len(keys)} OK.", flush=True)
        return 0

    store.require(len(keys) > 0, "No CSU API keys found")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    snap_root.mkdir(parents=True, exist_ok=True)

    pre_fp = out_dir / "PRE_RUN_FREEZE_SHA256.json"
    if not pre_fp.exists():
        store.atomic_json(
            pre_fp,
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "experiment": "real_bugs_46_external_sota",
                "model": args.model,
                "arms": args.arms,
                "n_bugs": len(bugs),
                "files": {
                    "run_overnight_stage2_realbugs_sota.py": sha256_file(Path(__file__)),
                    "run_real_bugs_eval.py": sha256_file(BENCH_DIR / "run_real_bugs_eval.py"),
                    "faithful_baselines.py": sha256_file(BENCH_DIR / "faithful_baselines.py"),
                    "real_bugs_clean_manifest.json": sha256_file(DEFAULT_MANIFEST),
                },
            },
        )

    gold_index = _load_gold_index()
    bugs_lpt = sorted(bugs, key=lambda b: -(int(b.get("focal_loc") or 0)))
    eff_workers = min(args.workers, len(keys))
    print(f"=== [STAGE 2] Real-Bugs-46 SOTA ({len(bugs_lpt)} bugs x {args.arms} = {len(bugs_lpt)*len(args.arms)} runs, workers={eff_workers}) ===", flush=True)

    done = 0
    errs = 0
    with ProcessPoolExecutor(max_workers=eff_workers) as pool:
        futs = {
            pool.submit(
                _worker_task_with_retry,
                b, args.arms, gold_index, str(runs_dir), str(snap_root),
                base_url, keys[idx % len(keys)], args.model,
            ): b["bug_id"]
            for idx, b in enumerate(bugs_lpt)
        }
        for f in as_completed(futs):
            bid = futs[f]
            try:
                _, _ = f.result()
                done += 1
                if done % 6 == 0:
                    _build_report(out_dir, runs_dir, bugs, args.arms)
            except Exception as exc:
                errs += 1
                print(f"  [ERROR S2] {bid}: {exc}\n{traceback.format_exc()[-400:]}", flush=True)

    ok = _build_report(out_dir, runs_dir, bugs, args.arms)
    print(f"=== [STAGE 2 DONE] complete={ok} errs={errs} ===", flush=True)
    return 0 if (ok and errs == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
