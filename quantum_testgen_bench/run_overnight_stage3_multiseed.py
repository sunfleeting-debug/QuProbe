#!/usr/bin/env python3
"""Overnight Stage 3 (80 runs): Multi-Seed Stability on Sealed `Unseen-20` (`DeepSeek`).

Runs 2 additional independent seeds (`seed=101`, `seed=202` with `temperature=0.2`) for the
exact single-variable causal ablation pair:
  - `QSemCov_NoObs_SameBudget` (observer OFF, identical scaffold/budget/EqGate)
  - `QSemCov_Full`             (observer ON,  identical scaffold/budget/EqGate)
sharing the exact sealed `exp2_unseen20_v2/runs_deepseek/BASE` checkpoints (READ-ONLY).

Uses a thread-local `BudgetedLLMClient.__init__` wrapper ONLY inside this standalone process
so ZERO bytes of any frozen script or sealed directory are modified!
Outputs strictly to `exp2_unseen20_v2/multiseed_eval/`.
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
import threading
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
import run_phase3_baselines as _p3_mod
from run_exp2_eval import _grade_checkpoint, _known_token_usage, run_p3_qsemcov
from run_exp2_rq5_qwen import _bootstrap_ci, _exact_mcnemar_p, _exact_wilcoxon_p, _load_api_keys
from run_g1_g2_g3_pilot import sha256_file
from run_phase3_baselines import BudgetedLLMClient, load_env
from run_unseen20_pure_ablation import run_p3_qsemcov_noobs_samebudget

EXP2_DIR = BENCH_DIR / "exp2_unseen20_v2"
SEALED_BASE = EXP2_DIR / "runs_deepseek" / "BASE"
SEALED_FULL_S42 = EXP2_DIR / "runs_deepseek" / "QSemCov_Full"
SEALED_NOOBS_S42 = EXP2_DIR / "ablation_pure_feedback" / "QSemCov_NoObs_SameBudget"
DEFAULT_OUT = EXP2_DIR / "multiseed_eval"
DEFAULT_KEYS_FILE = Path(
    r"C:\Users\Lenovo\.gemini\antigravity\brain\d7b2ef8d-1ff2-4df6-bbcd-a00dd9c5e093\scratch\csu_api_keys.txt"
)

# Thread-local (seed, temperature) override without modifying any frozen module on disk
_TLS = threading.local()
_ORIG_LLM_INIT = BudgetedLLMClient.__init__


def _patched_llm_init(self, base_url, api_key, model, max_calls, temperature=0.0, seed=42, max_tokens=None):
    ov_temp = getattr(_TLS, "temperature", None)
    ov_seed = getattr(_TLS, "seed", None)
    _ORIG_LLM_INIT(
        self,
        base_url,
        api_key,
        model,
        max_calls,
        temperature=temperature if ov_temp is None else ov_temp,
        seed=seed if ov_seed is None else ov_seed,
        max_tokens=max_tokens,
    )


BudgetedLLMClient.__init__ = _patched_llm_init  # type: ignore[method-assign]


def _arm_dir_name(arm_base: str, seed: int) -> str:
    return f"{arm_base}_s{seed}"


def _build_report(
    out_dir: Path,
    runs_dir: Path,
    manifest: dict[str, Any],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    extra_seeds: list[int],
    temperature: float,
) -> bool:
    mods = [m["module_import"] for m in manifest["quantum_modules"]]
    all_seeds = [42, *extra_seeds]

    # Load all records for each (seed, arm_base)
    recs: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    for s in all_seeds:
        for ab in ("QSemCov_NoObs_SameBudget", "QSemCov_Full"):
            dmap: dict[str, dict[str, Any]] = {}
            if s == 42:
                src_dir = SEALED_NOOBS_S42 if ab == "QSemCov_NoObs_SameBudget" else SEALED_FULL_S42
            else:
                src_dir = runs_dir / _arm_dir_name(ab, s)
            for mi in mods:
                p = src_dir / f"{mi}.json"
                if p.exists():
                    dmap[mi] = store.read_json(p)
            recs[(s, ab)] = dmap

    missing = [
        f"{_arm_dir_name(ab, s)}/{mi}"
        for s in extra_seeds
        for ab in ("QSemCov_NoObs_SameBudget", "QSemCov_Full")
        for mi in mods
        if mi not in recs[(s, ab)]
    ]
    complete = (len(missing) == 0)

    per_seed_rows = []
    for s in all_seeds:
        row: dict[str, Any] = {"seed": s, "temperature": 0.0 if s == 42 else temperature}
        for ab in ("QSemCov_NoObs_SameBudget", "QSemCov_Full"):
            rm = recs[(s, ab)]
            ms = [mi for mi in mods if mi in rm]
            if not ms:
                row[ab] = {"n": 0}
                continue
            mk = sum(rm[mi]["passing_only_mutation"]["killed_total"] for mi in ms)
            mt = sum(rm[mi]["passing_only_mutation"]["total_fixed_mutants"] for mi in ms)
            qk = sum(rm[mi]["passing_only_mutation"]["quantum_killed"] for mi in ms)
            qt = sum(rm[mi]["passing_only_mutation"]["quantum_fixed_mutants"] for mi in ms)
            qmac = statistics.mean(rm[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"] for mi in ms)
            lc = statistics.mean(rm[mi]["passing_only_sandbox"]["valid_line_coverage_pct"] for mi in ms)
            p3fp = sum((rm[mi].get("p3_equiv_fp") or {}).get("p3_total_fp", 0) for mi in ms)
            p3tr = sum((rm[mi].get("p3_equiv_fp") or {}).get("p3_total_triggered", 0) for mi in ms)
            p3_mod_fp = p3_mod_tr = 0
            for mi in ms:
                for tn, td in ((rm[mi].get("p3_equiv_fp") or {}).get("per_transform") or {}).items():
                    if tn != "EQ_CIRCUIT_TRANSPILE_REWRITE":
                        p3_mod_fp += int(td.get("p3_fp", 0))
                        p3_mod_tr += int(td.get("p3_triggered", 0))
            tok = statistics.mean((rm[mi].get("gen_meta") or {}).get("total_tokens", 0) for mi in ms) / 1000.0
            vp = sum(1 for mi in ms if (rm[mi].get("sandbox") or {}).get("verdict") == "VALID_PASS")
            row[ab] = {
                "n": len(ms), "vp": vp, "lc_pct": round(lc, 2),
                "mut_killed": mk, "mut_micro_pct": round(100.0 * mk / mt, 2),
                "qtm_killed": qk, "qtm_micro_pct": round(100.0 * qk / qt, 2),
                "qtm_macro_pct": round(qmac, 2),
                "p3_eqfp": f"{p3fp}/{p3tr}", "p3_modeled_eqfp": f"{p3_mod_fp}/{p3_mod_tr}",
                "avg_tok_k": round(tok, 1),
            }
        # Paired Full vs NoObs within seed s
        rf, rn = recs[(s, "QSemCov_Full")], recs[(s, "QSemCov_NoObs_SameBudget")]
        shared = [mi for mi in mods if mi in rf and mi in rn]
        if shared:
            dq = [
                rf[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]
                - rn[mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"]
                for mi in shared
            ]
            w = sum(1 for d in dq if d > 1e-9); l = sum(1 for d in dq if d < -1e-9); t = len(dq) - w - l
            oaq = obq = oat = obt = 0
            for mi in shared:
                df = {x["mutant_id"]: bool(x["killed"]) for x in rf[mi]["passing_only_mutation_details"]}
                dn = {x["mutant_id"]: bool(x["killed"]) for x in rn[mi]["passing_only_mutation_details"]}
                for fm in mutants_by_mod[mi]:
                    mid = fm["mutant_id"]
                    if df[mid] and not dn[mid]:
                        oat += 1
                        if fm["family"] == "QUANTUM": oaq += 1
                    elif dn[mid] and not df[mid]:
                        obt += 1
                        if fm["family"] == "QUANTUM": obq += 1
            row["paired_full_vs_noobs"] = {
                "n": len(shared),
                "delta_qmut_macro_pp": round(statistics.mean(dq), 2),
                "ci95_pp": _bootstrap_ci(dq),
                "wilcoxon_p": _exact_wilcoxon_p(dq),
                "wtl": f"{w}W/{t}T/{l}L",
                "mcnemar_total": {"only_full": oat, "only_noobs": obt, "p": _exact_mcnemar_p(oat, obt)},
                "mcnemar_qtm": {"only_full": oaq, "only_noobs": obq, "p": _exact_mcnemar_p(oaq, obq)},
            }
        per_seed_rows.append(row)

    # 3-Seed Aggregated Analysis (mean ± std across seeds, plus 20-module 3-seed averaged paired Wilcoxon!)
    agg: dict[str, Any] = {}
    if complete:
        for ab in ("QSemCov_NoObs_SameBudget", "QSemCov_Full"):
            q_micros = [r[ab]["qtm_micro_pct"] for r in per_seed_rows]
            q_macros = [r[ab]["qtm_macro_pct"] for r in per_seed_rows]
            m_micros = [r[ab]["mut_micro_pct"] for r in per_seed_rows]
            q_kills = [r[ab]["qtm_killed"] for r in per_seed_rows]
            agg[ab] = {
                "qtm_micro_mean_sd": f"{statistics.mean(q_micros):.2f} ± {statistics.stdev(q_micros):.2f}%",
                "qtm_macro_mean_sd": f"{statistics.mean(q_macros):.2f} ± {statistics.stdev(q_macros):.2f}%",
                "mut_micro_mean_sd": f"{statistics.mean(m_micros):.2f} ± {statistics.stdev(m_micros):.2f}%",
                "qtm_kills_mean_sd": f"{statistics.mean(q_kills):.1f} ± {statistics.stdev(q_kills):.1f}",
            }
        # Module-level 3-seed average paired comparison (eliminates within-module seed noise, strict n=20!)
        mod_avg_diffs = []
        for mi in mods:
            f_avg = statistics.mean(recs[(s, "QSemCov_Full")][mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"] for s in all_seeds)
            n_avg = statistics.mean(recs[(s, "QSemCov_NoObs_SameBudget")][mi]["passing_only_mutation"]["fixed_quantum_mutation_score_pct"] for s in all_seeds)
            mod_avg_diffs.append(f_avg - n_avg)
        w3 = sum(1 for d in mod_avg_diffs if d > 1e-9)
        l3 = sum(1 for d in mod_avg_diffs if d < -1e-9)
        t3 = len(mod_avg_diffs) - w3 - l3
        pooled_oaq = sum(r["paired_full_vs_noobs"]["mcnemar_qtm"]["only_full"] for r in per_seed_rows)
        pooled_obq = sum(r["paired_full_vs_noobs"]["mcnemar_qtm"]["only_noobs"] for r in per_seed_rows)
        pooled_oat = sum(r["paired_full_vs_noobs"]["mcnemar_total"]["only_full"] for r in per_seed_rows)
        pooled_obt = sum(r["paired_full_vs_noobs"]["mcnemar_total"]["only_noobs"] for r in per_seed_rows)
        agg["three_seed_paired_module_avg"] = {
            "n_modules": 20,
            "n_seeds": len(all_seeds),
            "delta_qmut_macro_pp": round(statistics.mean(mod_avg_diffs), 2),
            "ci95_pp": _bootstrap_ci(mod_avg_diffs),
            "wilcoxon_p_qmut": _exact_wilcoxon_p(mod_avg_diffs),
            "wtl": f"{w3}W/{t3}T/{l3}L",
            "pooled_60pair_mcnemar_total": {"only_full": pooled_oat, "only_noobs": pooled_obt, "p": _exact_mcnemar_p(pooled_oat, pooled_obt)},
            "pooled_60pair_mcnemar_qtm": {"only_full": pooled_oaq, "only_noobs": pooled_obq, "p": _exact_mcnemar_p(pooled_oaq, pooled_obq)},
        }

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "complete": complete,
        "missing": missing,
        "seeds": all_seeds,
        "extra_temperature": temperature,
        "per_seed": per_seed_rows,
        "aggregated": agg,
    }
    store.atomic_json(out_dir / "MULTISEED_SUMMARY.json", summary)

    lines = [
        "# Experiment 2 — 3-Seed Stability & Single-Variable Causal Ablation (`Unseen-20`, `DeepSeek`)",
        "",
        f"- **Generated**: `{summary['generated_at']}` | **Seeds**: `{all_seeds}` (`seed=42 temp=0.0` sealed + `seeds={extra_seeds} temp={temperature}`) | **Complete**: `{complete}` (`{len(missing)}` missing)",
        "",
        "## Table 1: Per-Seed Results (`QSemCov_Full` vs `QSemCov_NoObs_SameBudget`)",
        "",
        "| Seed (`temp`) | `NoObs` PO-Mut | `NoObs` **PO-QMut** *(Mic / Mac)* | `Full` PO-Mut | `Full` **PO-QMut** *(Mic / Mac)* | `ΔQMut` Mac (`W/T/L`, Wilc `p`) | McNemar QTM (`Full:NoObs`, `p`) | `Full` P3-EqFP *(Mod)* |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in per_seed_rows:
        rn, rf = r["QSemCov_NoObs_SameBudget"], r["QSemCov_Full"]
        pr = r.get("paired_full_vs_noobs") or {}
        if rn["n"] == 0 or rf["n"] == 0:
            continue
        mq = pr.get("mcnemar_qtm") or {}
        lines.append(
            f"| `seed={r['seed']}` (`t={r['temperature']}`) | {rn['mut_micro_pct']}% ({rn['mut_killed']}) | "
            f"{rn['qtm_micro_pct']}% / {rn['qtm_macro_pct']}% ({rn['qtm_killed']}) | "
            f"**{rf['mut_micro_pct']}%** ({rf['mut_killed']}) | "
            f"**{rf['qtm_micro_pct']}%** / {rf['qtm_macro_pct']}% (**{rf['qtm_killed']}**) | "
            f"**`{pr['delta_qmut_macro_pp']:+.2f}pp`** (`{pr['wtl']}`, `p={pr['wilcoxon_p']:.4g}`) | "
            f"**`{mq.get('only_full')}:{mq.get('only_noobs')}`** (`p={mq.get('p', 1.0):.4g}`) | "
            f"`{rf['p3_eqfp']}` (`{rf['p3_modeled_eqfp']}`) |"
        )

    if complete:
        p3 = agg["three_seed_paired_module_avg"]
        lines += [
            "",
            "## Table 2: 3-Seed Mean ± SD & 20-Module Averaged Paired Test",
            "",
            f"- **`QSemCov_NoObs_SameBudget` (3 seeds)**: `PO-Mut = {agg['QSemCov_NoObs_SameBudget']['mut_micro_mean_sd']}`, **`PO-QMut Micro = {agg['QSemCov_NoObs_SameBudget']['qtm_micro_mean_sd']}`** (`{agg['QSemCov_NoObs_SameBudget']['qtm_kills_mean_sd']}` / 114), Macro = `{agg['QSemCov_NoObs_SameBudget']['qtm_macro_mean_sd']}`",
            f"- **`QSemCov_Full` (3 seeds)**: `PO-Mut = {agg['QSemCov_Full']['mut_micro_mean_sd']}`, **`PO-QMut Micro = {agg['QSemCov_Full']['qtm_micro_mean_sd']}`** (`{agg['QSemCov_Full']['qtm_kills_mean_sd']}` / 114), Macro = `{agg['QSemCov_Full']['qtm_macro_mean_sd']}`",
            f"- **3-Seed Module-Averaged Paired Test (`n=20` modules)**: **`ΔPO-QMut = {p3['delta_qmut_macro_pp']:+.2f}pp`** `95% CI {p3['ci95_pp']}`, **`{p3['wtl']}`**, **Exact Wilcoxon `p = {p3['wilcoxon_p_qmut']:.4g}`**",
            f"- **3-Seed Pooled Mutant McNemar (`60` module-runs)**: Total **`{p3['pooled_60pair_mcnemar_total']['only_full']}:{p3['pooled_60pair_mcnemar_total']['only_noobs']}`** (`p = {p3['pooled_60pair_mcnemar_total']['p']:.4g}`), **QTM `{p3['pooled_60pair_mcnemar_qtm']['only_full']}:{p3['pooled_60pair_mcnemar_qtm']['only_noobs']}` (`p = {p3['pooled_60pair_mcnemar_qtm']['p']:.4g}`)**",
        ]
    store.atomic_text(out_dir / "MULTISEED_REPORT.md", "\n".join(lines) + "\n")

    if complete:
        files: dict[str, str] = {}
        for s in extra_seeds:
            for ab in ("QSemCov_NoObs_SameBudget", "QSemCov_Full"):
                arm_d = _arm_dir_name(ab, s)
                for mi in mods:
                    for suf in (".generated.json", ".json", ".py"):
                        p = store.path_for(runs_dir, arm_d, mi, suf)
                        if p.exists():
                            files[str(p.relative_to(out_dir)).replace("\\", "/")] = sha256_file(p)
        for ex in ("MULTISEED_SUMMARY.json", "MULTISEED_REPORT.md"):
            files[ex] = sha256_file(out_dir / ex)
        fp = runs_dir / store.FREEZE
        if fp.exists():
            files[str(fp.relative_to(out_dir)).replace("\\", "/")] = sha256_file(fp)
        store.atomic_json(
            out_dir / store.FINAL,
            {"sealed_at": datetime.now().isoformat(timespec="seconds"), "seeds": all_seeds, "temperature": temperature, "files": files},
        )
    return complete


def main() -> int:
    ap = argparse.ArgumentParser(description="Overnight Stage 3: Multi-Seed Stability (seed=101, 202, temp=0.2)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202])
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS_FILE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    runs_dir = out_dir / "runs_deepseek"
    manifest = store.read_json(EXP2_DIR / "exp2_manifest.json")
    muts_raw = store.read_json(EXP2_DIR / "exp2_frozen_mutants.json")
    mutants_by_mod = muts_raw.get("mutants_by_module") or muts_raw
    mod_names = [m["module_import"] for m in manifest["quantum_modules"]]
    mods_lpt = sorted(
        manifest["quantum_modules"],
        key=lambda m: int(m.get("exec_lines", 0)) + 2 * int(m.get("branch_headers", 0)),
        reverse=True,
    )

    if args.report_only:
        ok = _build_report(out_dir, runs_dir, manifest, mutants_by_mod, args.seeds, args.temperature)
        print(f"[REPORT-ONLY] Stage 3 complete={ok}", flush=True)
        return 0 if ok else 1

    if args.dry_run:
        for mi in mod_names:
            store.require((SEALED_BASE / f"{mi}.state.json").exists(), f"Missing sealed BASE state {mi}")
            store.require((SEALED_BASE / f"{mi}.generated.json").exists(), f"Missing sealed BASE gen {mi}")
            store.require((SEALED_FULL_S42 / f"{mi}.json").exists(), f"Missing sealed Full s42 {mi}")
            store.require((SEALED_NOOBS_S42 / f"{mi}.json").exists(), f"Missing sealed NoObs s42 {mi}")
        print(f"[DRY-RUN STAGE 3] Multi-Seed {args.seeds} (temp={args.temperature}): 20/20 sealed BASE/Full/NoObs verified.", flush=True)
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
            "run_overnight_stage3_multiseed.py": sha256_file(Path(__file__)),
            "run_exp2_eval.py": sha256_file(BENCH_DIR / "run_exp2_eval.py"),
            "run_unseen20_pure_ablation.py": sha256_file(BENCH_DIR / "run_unseen20_pure_ablation.py"),
            "exp2_manifest.json": sha256_file(EXP2_DIR / "exp2_manifest.json"),
            "exp2_frozen_mutants.json": sha256_file(EXP2_DIR / "exp2_frozen_mutants.json"),
        }
        for mi in mod_names:
            fhashes[f"base/{mi}"] = sha256_file(SEALED_BASE / f"{mi}.generated.json")
        meta_fr = {"schema": store.SCHEMA, "experiment": "exp2_multiseed_noobs_vs_full", "seeds": args.seeds, "temperature": args.temperature, "files": fhashes}
        freeze_id = store.digest(meta_fr)
        fp = runs_dir / store.FREEZE
        if not fp.exists():
            store.atomic_json(fp, {**meta_fr, "freeze_id": freeze_id, "created_at": datetime.now().isoformat(timespec="seconds")})
        else:
            store.require(store.read_json(fp)["freeze_id"] == freeze_id, "Stage 3 freeze mismatch")

        jobs = [
            (s, ab, m)
            for s in args.seeds
            for m in mods_lpt
            for ab in ("QSemCov_NoObs_SameBudget", "QSemCov_Full")
        ]
        print(f"=== [STAGE 3] Multi-Seed ({len(jobs)} runs, seeds={args.seeds}, temp={args.temperature}, workers={eff_workers}) ===", flush=True)

        def _one(seed: int, ab: str, m: dict[str, Any]):
            mi = m["module_import"]
            muts = mutants_by_mod[mi]
            arm_name = _arm_dir_name(ab, seed)
            st = store.read_json(SEALED_BASE / f"{mi}.state.json")
            base_id = store.read_json(SEALED_BASE / f"{mi}.generated.json")["sha256"]
            base_names = set(st["base_test_names"])
            base_meta = st.get("base_meta") or {}
            base_errs = int(base_meta.get("llm_error_count", 0) or 0)
            gen_path = store.path_for(runs_dir, arm_name, mi, ".generated.json")
            if gen_path.exists():
                entry = store.load_checkpoint(runs_dir, arm_name, mi, freeze_id, base_id)
            else:
                last_code, last_meta = "", {}
                for att in range(3):
                    k = key_pool.get()
                    _TLS.temperature = args.temperature
                    _TLS.seed = seed
                    try:
                        if ab == "QSemCov_NoObs_SameBudget":
                            code, meta = run_p3_qsemcov_noobs_samebudget(m, st, base_url, k, "DeepSeek", p3_budget=4, enable_equiv_gate=True)
                        else:
                            code, meta = run_p3_qsemcov(m, st, base_url, k, "DeepSeek", p3_budget=4, enable_qsemcov=True, enable_equiv_gate=True)
                    finally:
                        _TLS.temperature = None
                        _TLS.seed = None
                        key_pool.put(k)
                    p3_errs = max(0, int(meta.get("llm_error_count", 0) or 0) - base_errs)
                    meta["token_usage_complete"] = _known_token_usage(meta, base_meta)
                    meta["infra_retry_count"] = att
                    meta["seed"] = seed
                    meta["temperature"] = args.temperature
                    last_code, last_meta = code, meta
                    if p3_errs == 0 and code.strip():
                        break
                    print(f"  [RETRY S3] {arm_name}/{mi} att={att+1} errs={p3_errs}", flush=True)
                    time.sleep(5)
                store.require(max(0, int(last_meta.get("llm_error_count", 0) or 0) - base_errs) == 0, f"{arm_name}/{mi}: LLM error")
                entry = store.checkpoint(runs_dir, arm_name, mi, {arm_name: last_code}, last_meta, freeze_id, base_id=base_id)
            rec = _grade_checkpoint(runs_dir, entry, arm_name, m, muts, base_names=base_names)
            return arm_name, mi, rec

        done = 0
        errs = 0
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_one, s, ab, m): (s, ab, m["module_import"]) for s, ab, m in jobs}
            for f in as_completed(futs):
                s, ab, mi = futs[f]
                try:
                    arm_name, _, r = f.result()
                    done += 1
                    sb = r["passing_only_sandbox"]; mu = r["passing_only_mutation"]; p3 = r.get("p3_equiv_fp") or {}
                    print(
                        f"  [S3 {done:2d}/{len(jobs)}] {arm_name:30s} | {mi:40s} | LC={sb['valid_line_coverage_pct']:5.1f}% "
                        f"Mut={mu['killed_total']:2d}/20 QTM={mu['quantum_killed']:2d}/{mu['quantum_fixed_mutants']:2d} | "
                        f"P3FP={p3.get('p3_total_fp',0)}/{p3.get('p3_total_triggered',0)}",
                        flush=True,
                    )
                    if done % 10 == 0:
                        _build_report(out_dir, runs_dir, manifest, mutants_by_mod, args.seeds, args.temperature)
                except Exception as exc:
                    errs += 1
                    print(f"  [ERROR S3] {ab}_s{s}/{mi}: {exc}\n{traceback.format_exc()[-400:]}", flush=True)

        ok = _build_report(out_dir, runs_dir, manifest, mutants_by_mod, args.seeds, args.temperature)
        print(f"=== [STAGE 3 DONE] complete={ok} errs={errs} ===", flush=True)
        return 0 if (ok and errs == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
