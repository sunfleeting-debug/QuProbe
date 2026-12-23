#!/usr/bin/env python3
"""Overnight Stage 1 (40 runs):
  1A. Qwen Single-Variable Pure-Feedback Ablation (`QSemCov_NoObs_SameBudget` on `Qwen`, 20 runs)
      -> `exp2_unseen20_v2/rq5_qwen_eval/ablation_noobs/`
      Reuses sealed `rq5_qwen_eval/runs_qwen/BASE` checkpoints (READ-ONLY) and exact
      `run_p3_qsemcov_noobs_samebudget` from `run_unseen20_pure_ablation.py`.
  1B. `B5_200t_plus_QSemCov` Cross-Agent Plug-in (20 runs, completing 4/4 Frontier Coding Agents!)
      -> `exp2_unseen20_v2/agent_plugins_eval/b5_200t_plugin/`
      Reuses sealed `agent_200t_eval/runs_deepseek/B5_swe_agent_200t` suites (READ-ONLY) and exact
      `run_p3_qsemcov(p3_budget=4, enable_qsemcov=True, enable_equiv_gate=True)` from `run_exp2_eval.py`.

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
import math
import queue
import random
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
from fair_harness import filter_passing_test_functions, merge_test_snippets_safe
from qsemcov import run_qsemcov
from run_exp2_agent_plugins import _extract_all_test_nodeids
from run_exp2_eval import _grade_checkpoint, _known_token_usage, run_p3_qsemcov
from run_exp2_rq5_qwen import _bootstrap_ci, _exact_mcnemar_p, _exact_wilcoxon_p, _load_api_keys
from run_g1_g2_g3_pilot import sha256_file, sha256_str
from run_phase3_baselines import load_env
from run_unseen20_pure_ablation import run_p3_qsemcov_noobs_samebudget

EXP2_DIR = BENCH_DIR / "exp2_unseen20_v2"
DEFAULT_KEYS_FILE = Path(
    r"C:\Users\Lenovo\.gemini\antigravity\brain\d7b2ef8d-1ff2-4df6-bbcd-a00dd9c5e093\scratch\csu_api_keys.txt"
)

QWEN_NOOBS_OUT = EXP2_DIR / "rq5_qwen_eval" / "ablation_noobs"
B5_PLUGIN_OUT = EXP2_DIR / "agent_plugins_eval" / "b5_200t_plugin"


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
    for mi in shared:
        ma = recs_a[mi].get("passing_only_mutation") or recs_a[mi]["mutation"]
        mb = recs_b[mi].get("passing_only_mutation") or recs_b[mi]["mutation"]
        d1 = float(ma["fixed_quantum_mutation_score_pct"]) - float(mb["fixed_quantum_mutation_score_pct"])
        d2 = float(ma["fixed_mutation_score_pct"]) - float(mb["fixed_mutation_score_pct"])
        dq.append(d1); dm.append(d2)
        if d1 > 1e-9: w += 1
        elif d1 < -1e-9: l += 1
        else: t += 1
        da = {x["mutant_id"]: bool(x.get("killed")) for x in (recs_a[mi].get("passing_only_mutation_details") or [])}
        db = {x["mutant_id"]: bool(x.get("killed")) for x in (recs_b[mi].get("passing_only_mutation_details") or [])}
        for fm in mutants_by_mod[mi]:
            mid = fm["mutant_id"]
            k1, k2 = da.get(mid, False), db.get(mid, False)
            if k1 and not k2:
                oat += 1
                if fm["family"] == "QUANTUM": oaq += 1
            elif k2 and not k1:
                obt += 1
                if fm["family"] == "QUANTUM": obq += 1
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
    }


def _summarize_recs(arm: str, mods: list[str], recs: dict[str, dict[str, Any]], fw_by_mod: dict[str, str]) -> dict[str, Any]:
    ms = [mi for mi in mods if mi in recs]
    if not ms:
        return {"arm": arm, "n": 0}
    lcs, bcs, qmut_pcts, toks, p3toks, calls = [], [], [], [], [], []
    mk = mt = qk = qt = cov_q = efp = echk = p3fp = p3chk = p3_mod_fp = p3_mod_chk = p3_tr_fp = p3_tr_chk = vp = empty = errs = 0
    by_fw: dict[str, list[int]] = {}
    ret_models: set[str] = set()
    for mi in ms:
        r = recs[mi]
        sb = r.get("passing_only_sandbox") or r["sandbox"]
        mu = r.get("passing_only_mutation") or r["mutation"]
        eq = r.get("equiv_fp") or {}
        p3 = r.get("p3_equiv_fp") or {}
        gm = r.get("gen_meta") or {}
        ret_models.update(str(x) for x in (gm.get("returned_models") or []))
        v = (r.get("sandbox") or {}).get("verdict", "")
        if v == "VALID_PASS": vp += 1
        if v in ("EMPTY_OUTPUT", "INFRA_ERROR", "TIMEOUT") or sb.get("valid_line_coverage_pct", 0.0) == 0.0: empty += 1
        lcs.append(float(sb.get("valid_line_coverage_pct", 0.0)))
        bcs.append(float(sb.get("valid_branch_coverage_pct", 0.0)))
        qmut_pcts.append(float(mu.get("fixed_quantum_mutation_score_pct", 0.0)))
        mk += int(mu["killed_total"]); mt += int(mu["total_fixed_mutants"])
        qk_i = int(mu["quantum_killed"]); qt_i = int(mu["quantum_fixed_mutants"])
        qk += qk_i; qt += qt_i
        dets = r.get("passing_only_mutation_details") or []
        cov_q += sum(1 for d in dets if str(d.get("family", "")).upper() == "QUANTUM" and d.get("is_line_covered"))
        if not eq.get("incomplete"):
            efp += int(eq.get("total_false_positives", 0))
            echk += int(eq.get("total_triggered_checks", 0))
        p3fp += int(p3.get("p3_total_fp", 0)); p3chk += int(p3.get("p3_total_triggered", 0))
        for tn, td in (p3.get("per_transform") or {}).items():
            if tn == "EQ_CIRCUIT_TRANSPILE_REWRITE":
                p3_tr_fp += int(td.get("p3_fp", 0)); p3_tr_chk += int(td.get("p3_triggered", 0))
            else:
                p3_mod_fp += int(td.get("p3_fp", 0)); p3_mod_chk += int(td.get("p3_triggered", 0))
        toks.append(float(gm.get("total_tokens", 0)))
        p3toks.append(float(gm.get("p3_tokens", 0)))
        calls.append(float(gm.get("api_calls", 0)))
        if int(gm.get("llm_error_count", 0) or 0) > 0: errs += 1
        fw = fw_by_mod[mi]
        by_fw.setdefault(fw, [0, 0]); by_fw[fw][0] += qk_i; by_fw[fw][1] += qt_i
    ck, ct = mk - qk, mt - qt
    eff = (qk / (sum(toks) / 100_000.0)) if sum(toks) > 0 else 0.0
    return {
        "arm": arm, "n": len(ms), "returned_models": sorted(ret_models),
        "valid_pass": vp, "empty_or_zero": empty, "llm_error_runs": errs,
        "lc_pct": round(statistics.mean(lcs), 2), "bc_pct": round(statistics.mean(bcs), 2),
        "mut_killed": mk, "mut_total": mt, "mut_micro_pct": round(100.0 * mk / mt, 2) if mt else 0.0,
        "qtm_killed": qk, "qtm_total": qt, "qtm_micro_pct": round(100.0 * qk / qt, 2) if qt else 0.0,
        "qtm_macro_pct": round(statistics.mean(qmut_pcts), 2),
        "within_quantum_gap_pp": round(100.0 * ck / ct - 100.0 * qk / qt, 2) if (ct and qt) else 0.0,
        "cond_qtm_pct": round(100.0 * qk / cov_q, 2) if cov_q else 0.0,
        "all_eqfp": f"{efp}/{echk}", "all_eqfp_pct": round(100.0 * efp / echk, 2) if echk else None,
        "p3_eqfp": f"{p3fp}/{p3chk}", "p3_modeled_eqfp": f"{p3_mod_fp}/{p3_mod_chk}",
        "p3_unseen_transpile_eqfp": f"{p3_tr_fp}/{p3_tr_chk}",
        "avg_calls": round(statistics.mean(calls), 1),
        "avg_tokens_k": round(statistics.mean(toks) / 1000.0, 1),
        "avg_p3_tokens_k": round(statistics.mean(p3toks) / 1000.0, 1),
        "qtm_kills_per_100k_tok": round(eff, 2),
        "by_framework_qtm": {fw: f"{v[0]}/{v[1]} ({100.0*v[0]/v[1]:.1f}%)" for fw, v in sorted(by_fw.items())},
    }


def _seal_dir(out_dir: Path, runs_dir: Path, arm: str, mods: list[str], extra_files: list[str], meta: dict[str, Any]) -> None:
    files: dict[str, str] = {}
    for mi in mods:
        for suf in (".generated.json", ".json", ".py"):
            p = store.path_for(runs_dir, arm, mi, suf)
            if p.exists():
                files[str(p.relative_to(out_dir)).replace("\\", "/")] = sha256_file(p)
    fp = runs_dir / store.FREEZE
    if fp.exists():
        files[str(fp.relative_to(out_dir)).replace("\\", "/")] = sha256_file(fp)
    for ex in extra_files:
        ep = out_dir / ex
        if ep.exists():
            files[ex] = sha256_file(ep)
    store.atomic_json(
        out_dir / store.FINAL,
        {"sealed_at": datetime.now().isoformat(timespec="seconds"), **meta, "files": files},
    )


def run_part_1a_qwen_noobs(
    manifest: dict[str, Any],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    base_url: str,
    keys: list[str],
    workers: int,
    dry_run: bool,
    report_only: bool,
) -> bool:
    arm = "QSemCov_NoObs_SameBudget"
    out_dir = QWEN_NOOBS_OUT
    runs_dir = out_dir / "runs_qwen"
    qwen_runs = EXP2_DIR / "rq5_qwen_eval" / "runs_qwen"
    mods_list = sorted(
        manifest["quantum_modules"],
        key=lambda m: int(m.get("exec_lines", 0)) + 2 * int(m.get("branch_headers", 0)),
        reverse=True,
    )
    mod_names = [m["module_import"] for m in manifest["quantum_modules"]]
    fw_by_mod = {m["module_import"]: m["framework"] for m in manifest["quantum_modules"]}

    if dry_run:
        for m in mods_list:
            mi = m["module_import"]
            store.require((qwen_runs / "BASE" / f"{mi}.state.json").exists(), f"Missing Qwen BASE state for {mi}")
            store.require((qwen_runs / "BASE" / f"{mi}.generated.json").exists(), f"Missing Qwen BASE gen for {mi}")
        print(f"[DRY-RUN 1A] Qwen {arm}: 20/20 sealed Qwen BASE checkpoints verified.", flush=True)
        return True

    def _build_1a_report() -> bool:
        noobs_recs = {}
        full_recs, fcg_recs, base_recs = {}, {}, {}
        for mi in mod_names:
            p = runs_dir / arm / f"{mi}.json"
            if p.exists():
                noobs_recs[mi] = store.read_json(p)
            for name, dst in [("QSemCov_Full", full_recs), ("FixedContract_EqGate", fcg_recs), ("BASE", base_recs)]:
                sp = qwen_runs / name / f"{mi}.json"
                if sp.exists():
                    dst[mi] = store.read_json(sp)
        complete = (len(noobs_recs) == len(mod_names))
        qsc_vals = []
        if complete:
            def _qsc_one(m):
                mi = m["module_import"]
                code = (runs_dir / arm / f"{mi}.py").read_text(encoding="utf-8")
                res = run_qsemcov(code, mi, Path(m["module_path"]), Path(m["target_python"]), timeout_sec=120)
                return mi, float(res.get("qsemcov_pct", 0.0) or 0.0)
            with ThreadPoolExecutor(max_workers=min(5, workers)) as ex:
                qsc_map = dict(ex.map(_qsc_one, manifest["quantum_modules"]))
            qsc_vals = [qsc_map[mi] for mi in mod_names]
            qsc_19 = [qsc_map[mi] for mi in mod_names if mi != "cirq.transformers.routing.route_circuit_cqc"]
        else:
            qsc_map, qsc_19 = {}, []

        s_noobs = _summarize_recs(arm, mod_names, noobs_recs, fw_by_mod)
        if qsc_vals:
            s_noobs["qsemcov_final_macro_20"] = round(statistics.mean(qsc_vals), 2)
            s_noobs["qsemcov_final_macro_19"] = round(statistics.mean(qsc_19), 2)
        paired = {
            "QSemCov_Full_vs_QSemCov_NoObs_SameBudget": _paired_stats(mod_names, full_recs, noobs_recs, mutants_by_mod, "QSemCov_Full vs QSemCov_NoObs_SameBudget (Qwen)"),
            "QSemCov_NoObs_SameBudget_vs_BASE": _paired_stats(mod_names, noobs_recs, base_recs, mutants_by_mod, "QSemCov_NoObs_SameBudget vs BASE (Qwen)"),
            "QSemCov_NoObs_SameBudget_vs_FixedContract_EqGate": _paired_stats(mod_names, noobs_recs, fcg_recs, mutants_by_mod, "QSemCov_NoObs_SameBudget vs FixedContract_EqGate (Qwen)"),
        }
        summary = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "model": "Qwen",
            "complete": complete,
            "summary": s_noobs,
            "paired": paired,
            "qsemcov_per_module": qsc_map,
        }
        store.atomic_json(out_dir / "QWEN_PURE_FEEDBACK_ABLATION_SUMMARY.json", summary)
        lines = [
            "# Experiment 2 RQ5 — Single-Variable Pure-Feedback Ablation on `Qwen` (`QSemCov_NoObs_SameBudget`)",
            "",
            f"- **Generated**: `{summary['generated_at']}` | **Model**: `Qwen` | **Complete**: `{complete}` (`{len(noobs_recs)}/20`)",
            f"- **Arm Summary**: VP=`{s_noobs.get('valid_pass')}/20` | LC/BC=`{s_noobs.get('lc_pct')}% / {s_noobs.get('bc_pct')}%` | "
            f"**PO-Mut=`{s_noobs.get('mut_micro_pct')}%` ({s_noobs.get('mut_killed')}/400)** | "
            f"**PO-QMut=`{s_noobs.get('qtm_micro_pct')}%` / macro `{s_noobs.get('qtm_macro_pct')}%` ({s_noobs.get('qtm_killed')}/114)** | "
            f"All-EqFP=`{s_noobs.get('all_eqfp')}` | P3-EqFP=`{s_noobs.get('p3_eqfp')}` (mod `{s_noobs.get('p3_modeled_eqfp')}` / tr `{s_noobs.get('p3_unseen_transpile_eqfp')}`) | "
            f"Q-SemCov=`{s_noobs.get('qsemcov_final_macro_20')}%` (`n=19: {s_noobs.get('qsemcov_final_macro_19')}%`) | Avg Tok=`{s_noobs.get('avg_tokens_k')}k` (P3 `{s_noobs.get('avg_p3_tokens_k')}k`)",
            "",
            "## Paired Comparisons (`Qwen`, `n=20`)",
            "",
            "| Pair | ΔQMut Macro `[95% CI]` | Wilc `p` | W/T/L | McNemar Total | McNemar QTM |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for p in paired.values():
            if p["n"] == 0:
                continue
            mt, mq = p["mcnemar_total"], p["mcnemar_qtm"]
            lines.append(
                f"| `{p['pair']}` | `{p['delta_qmut_macro_pp']:+.2f}pp` `{p['ci95_qmut_pp']}` | "
                f"`{p['wilcoxon_p_qmut']:.4g}` | `{p['wtl_qmut']}` | "
                f"`{mt['only_a']}:{mt['only_b']}` (`p={mt['p']:.4g}`) | "
                f"`{mq['only_a']}:{mq['only_b']}` (`p={mq['p']:.4g}`) |"
            )
        store.atomic_text(out_dir / "QWEN_PURE_FEEDBACK_ABLATION_REPORT.md", "\n".join(lines) + "\n")
        if complete:
            _seal_dir(
                out_dir, runs_dir, arm, mod_names,
                ["QWEN_PURE_FEEDBACK_ABLATION_SUMMARY.json", "QWEN_PURE_FEEDBACK_ABLATION_REPORT.md"],
                {"experiment": "exp2_rq5_qwen_pure_feedback_ablation", "model": "Qwen", "arm": arm},
            )
        return complete

    if report_only:
        return _build_1a_report()

    key_pool: queue.Queue[str] = queue.Queue()
    for k in keys:
        key_pool.put(k)
    eff_workers = min(workers, len(keys))

    with store.exclusive_directory(runs_dir):
        fhashes = {
            "run_overnight_stage1.py": sha256_file(Path(__file__)),
            "run_unseen20_pure_ablation.py": sha256_file(BENCH_DIR / "run_unseen20_pure_ablation.py"),
            "run_exp2_eval.py": sha256_file(BENCH_DIR / "run_exp2_eval.py"),
            "exp2_manifest.json": sha256_file(EXP2_DIR / "exp2_manifest.json"),
            "exp2_frozen_mutants.json": sha256_file(EXP2_DIR / "exp2_frozen_mutants.json"),
        }
        for mi in mod_names:
            fhashes[f"qwen_base/{mi}"] = sha256_file(qwen_runs / "BASE" / f"{mi}.generated.json")
        meta_fr = {"schema": store.SCHEMA, "experiment": "qwen_noobs_samebudget", "model": "Qwen", "files": fhashes}
        freeze_id = store.digest(meta_fr)
        fp = runs_dir / store.FREEZE
        if not fp.exists():
            store.atomic_json(fp, {**meta_fr, "freeze_id": freeze_id, "created_at": datetime.now().isoformat(timespec="seconds")})
        else:
            store.require(store.read_json(fp)["freeze_id"] == freeze_id, "1A freeze mismatch")

        print(f"=== [STAGE 1A] Qwen {arm} (20 runs, workers={eff_workers}) ===", flush=True)

        def _one(m: dict[str, Any]):
            mi = m["module_import"]
            muts = mutants_by_mod[mi]
            st = store.read_json(qwen_runs / "BASE" / f"{mi}.state.json")
            base_gen = store.read_json(qwen_runs / "BASE" / f"{mi}.generated.json")
            base_id = base_gen["sha256"]
            base_names = set(st["base_test_names"])
            base_meta = st.get("base_meta") or {}
            base_errs = int(base_meta.get("llm_error_count", 0) or 0)
            gen_path = store.path_for(runs_dir, arm, mi, ".generated.json")
            if gen_path.exists():
                entry = store.load_checkpoint(runs_dir, arm, mi, freeze_id, base_id)
            else:
                last_code, last_meta = "", {}
                for att in range(3):
                    k = key_pool.get()
                    try:
                        code, meta = run_p3_qsemcov_noobs_samebudget(m, st, base_url, k, "Qwen", p3_budget=4, enable_equiv_gate=True)
                    finally:
                        key_pool.put(k)
                    p3_errs = max(0, int(meta.get("llm_error_count", 0) or 0) - base_errs)
                    meta["token_usage_complete"] = _known_token_usage(meta, base_meta)
                    meta["infra_retry_count"] = att
                    last_code, last_meta = code, meta
                    if p3_errs == 0 and code.strip():
                        break
                    print(f"  [RETRY 1A] {mi} att={att+1} errs={p3_errs}", flush=True)
                    time.sleep(5)
                store.require(max(0, int(last_meta.get("llm_error_count", 0) or 0) - base_errs) == 0, f"1A/{mi}: LLM error")
                entry = store.checkpoint(runs_dir, arm, mi, {arm: last_code}, last_meta, freeze_id, base_id=base_id)
            rec = _grade_checkpoint(runs_dir, entry, arm, m, muts, base_names=base_names)
            return mi, rec

        done = 0
        errs = 0
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_one, m): m["module_import"] for m in mods_list}
            for f in as_completed(futs):
                mi = futs[f]
                try:
                    _, r = f.result()
                    done += 1
                    sb = r["passing_only_sandbox"]; mu = r["passing_only_mutation"]; p3 = r.get("p3_equiv_fp") or {}
                    print(
                        f"  [1A {done:2d}/20] {mi:48s} | LC={sb['valid_line_coverage_pct']:5.1f}% "
                        f"Mut={mu['killed_total']:2d}/20 QTM={mu['quantum_killed']:2d}/{mu['quantum_fixed_mutants']:2d} | "
                        f"P3FP={p3.get('p3_total_fp',0)}/{p3.get('p3_total_triggered',0)} | Tok={r['gen_meta'].get('total_tokens',0)/1000:5.1f}k",
                        flush=True,
                    )
                except Exception as exc:
                    errs += 1
                    print(f"  [ERROR 1A] {mi}: {exc}\n{traceback.format_exc()[-400:]}", flush=True)
        ok = _build_1a_report()
        print(f"=== [STAGE 1A DONE] complete={ok} errs={errs} ===", flush=True)
        return ok and errs == 0


def run_part_1b_b5_plugin(
    manifest: dict[str, Any],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    base_url: str,
    keys: list[str],
    workers: int,
    dry_run: bool,
    report_only: bool,
) -> bool:
    arm = "B5_200t_plus_QSemCov"
    base_arm = "B5_swe_agent_200t"
    base_dir = EXP2_DIR / "agent_200t_eval" / "runs_deepseek" / base_arm
    out_dir = B5_PLUGIN_OUT
    runs_dir = out_dir / "runs_deepseek"
    mods_list = sorted(
        manifest["quantum_modules"],
        key=lambda m: int(m.get("exec_lines", 0)) + 2 * int(m.get("branch_headers", 0)),
        reverse=True,
    )
    mod_names = [m["module_import"] for m in manifest["quantum_modules"]]
    fw_by_mod = {m["module_import"]: m["framework"] for m in manifest["quantum_modules"]}

    if dry_run:
        for m in mods_list:
            mi = m["module_import"]
            store.require((base_dir / f"{mi}.generated.json").exists(), f"Missing B5_200t gen for {mi}")
            store.require((base_dir / f"{mi}.json").exists(), f"Missing B5_200t grade for {mi}")
        print(f"[DRY-RUN 1B] {arm}: 20/20 sealed {base_arm} checkpoints verified.", flush=True)
        return True

    def _build_1b_report() -> bool:
        plug_recs, base_recs = {}, {}
        non_empty_mods = []
        for mi in mod_names:
            bp = base_dir / f"{mi}.json"
            bg = base_dir / f"{mi}.generated.json"
            if bp.exists():
                base_recs[mi] = store.read_json(bp)
            if bg.exists():
                code0 = (store.read_json(bg).get("codes") or {}).get(base_arm, "")
                if code0 and code0.strip():
                    non_empty_mods.append(mi)
            pp = runs_dir / arm / f"{mi}.json"
            if pp.exists():
                plug_recs[mi] = store.read_json(pp)
        complete = (len(plug_recs) == len(mod_names))
        s_all = _summarize_recs(arm, mod_names, plug_recs, fw_by_mod)
        s_base = _summarize_recs(base_arm, mod_names, base_recs, fw_by_mod)
        s_ne_plug = _summarize_recs(f"{arm} (non-empty {len(non_empty_mods)})", non_empty_mods, plug_recs, fw_by_mod)
        s_ne_base = _summarize_recs(f"{base_arm} (non-empty {len(non_empty_mods)})", non_empty_mods, base_recs, fw_by_mod)
        paired_all = _paired_stats(mod_names, plug_recs, base_recs, mutants_by_mod, f"{arm} vs {base_arm} (all 20)")
        paired_ne = _paired_stats(non_empty_mods, plug_recs, base_recs, mutants_by_mod, f"{arm} vs {base_arm} (strict non-empty {len(non_empty_mods)})")
        summary = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "complete": complete,
            "non_empty_modules": non_empty_mods,
            "all20": {"base": s_base, "plugin": s_all, "paired": paired_all},
            "non_empty": {"base": s_ne_base, "plugin": s_ne_plug, "paired": paired_ne},
        }
        store.atomic_json(out_dir / "B5_200T_PLUGIN_SUMMARY.json", summary)
        lines = [
            "# Experiment 2 Cross-Agent Plug-in: `B5_200t_plus_QSemCov` (`Unseen-20`, Completing 4/4 Frontier Coding Agents)",
            "",
            f"- **Generated**: `{summary['generated_at']}` | **Complete**: `{complete}` (`{len(plug_recs)}/20`) | **Non-Empty Base Subset**: `{len(non_empty_mods)}/20`",
            "",
            "## Table 1: Overall & Strict Non-Empty Subset Results",
            "",
            "| Arm | n (VP) | LC / BC | **PO-Mut** | **PO-QMut** *(Micro / Macro)* | `CLS−QTM` | All-EqFP | **P3-EqFP** *(Mod / Tr)* | Avg Tok (P3) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for row in (s_base, s_all, s_ne_base, s_ne_plug):
            if row["n"] == 0:
                continue
            lines.append(
                f"| `{row['arm']}` | {row['n']} ({row['valid_pass']}) | {row['lc_pct']}% / {row['bc_pct']}% | "
                f"**{row['mut_micro_pct']}%** ({row['mut_killed']}/{row['mut_total']}) | "
                f"**{row['qtm_micro_pct']}%** / {row['qtm_macro_pct']}% ({row['qtm_killed']}/{row['qtm_total']}) | "
                f"{row['within_quantum_gap_pp']:+.1f}pp | {row['all_eqfp']} ({row['all_eqfp_pct']}%) | "
                f"{row['p3_eqfp']} (`{row['p3_modeled_eqfp']}` / `{row['p3_unseen_transpile_eqfp']}`) | "
                f"{row['avg_tokens_k']}k (`+{row['avg_p3_tokens_k']}k`) |"
            )
        lines += [
            "",
            "## Table 2: Paired Tests",
            "",
            "| Comparison | n | ΔQMut Macro `[95% CI]` | Wilc `p` | W/T/L | McNemar Total | McNemar QTM |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for p in (paired_all, paired_ne):
            if p["n"] == 0:
                continue
            mt, mq = p["mcnemar_total"], p["mcnemar_qtm"]
            lines.append(
                f"| `{p['pair']}` | {p['n']} | `{p['delta_qmut_macro_pp']:+.2f}pp` `{p['ci95_qmut_pp']}` | "
                f"`{p['wilcoxon_p_qmut']:.4g}` | `{p['wtl_qmut']}` | "
                f"`{mt['only_a']}:{mt['only_b']}` (`p={mt['p']:.4g}`) | "
                f"`{mq['only_a']}:{mq['only_b']}` (`p={mq['p']:.4g}`) |"
            )
        store.atomic_text(out_dir / "B5_200T_PLUGIN_REPORT.md", "\n".join(lines) + "\n")
        if complete:
            _seal_dir(
                out_dir, runs_dir, arm, mod_names,
                ["B5_200T_PLUGIN_SUMMARY.json", "B5_200T_PLUGIN_REPORT.md"],
                {"experiment": "exp2_b5_200t_plugin", "model": "DeepSeek", "arm": arm},
            )
        return complete

    if report_only:
        return _build_1b_report()

    key_pool: queue.Queue[str] = queue.Queue()
    for k in keys:
        key_pool.put(k)
    eff_workers = min(workers, len(keys))

    with store.exclusive_directory(runs_dir):
        fhashes = {
            "run_overnight_stage1.py": sha256_file(Path(__file__)),
            "run_exp2_eval.py": sha256_file(BENCH_DIR / "run_exp2_eval.py"),
            "qsemcov.py": sha256_file(BENCH_DIR / "qsemcov.py"),
            "exp2_manifest.json": sha256_file(EXP2_DIR / "exp2_manifest.json"),
            "exp2_frozen_mutants.json": sha256_file(EXP2_DIR / "exp2_frozen_mutants.json"),
        }
        for mi in mod_names:
            fhashes[f"b5_200t/{mi}"] = sha256_file(base_dir / f"{mi}.generated.json")
        meta_fr = {"schema": store.SCHEMA, "experiment": "b5_200t_plus_qsemcov", "model": "DeepSeek", "files": fhashes}
        freeze_id = store.digest(meta_fr)
        fp = runs_dir / store.FREEZE
        if not fp.exists():
            store.atomic_json(fp, {**meta_fr, "freeze_id": freeze_id, "created_at": datetime.now().isoformat(timespec="seconds")})
        else:
            store.require(store.read_json(fp)["freeze_id"] == freeze_id, "1B freeze mismatch")

        print(f"=== [STAGE 1B] {arm} (20 runs, workers={eff_workers}) ===", flush=True)

        def _one(m: dict[str, Any]):
            mi = m["module_import"]
            muts = mutants_by_mod[mi]
            gen = store.read_json(base_dir / f"{mi}.generated.json")
            rec0 = store.read_json(base_dir / f"{mi}.json")
            agent_code = (gen.get("codes") or {}).get(base_arm, "")
            is_ne = bool(agent_code and agent_code.strip())
            if is_ne:
                if (rec0.get("sandbox") or {}).get("verdict") != "VALID_PASS":
                    po_code = filter_passing_test_functions(agent_code, Path(m["target_python"]), timeout_sec=90)
                    if po_code and po_code.strip():
                        agent_code = po_code
                sb0 = rec0.get("passing_only_sandbox") or rec0["sandbox"]
                seg0 = merge_test_snippets_safe([agent_code])
                base_names = sorted(_extract_all_test_nodeids(seg0))
                st = {
                    "module_import": mi, "base_code": agent_code, "base_test_names": base_names,
                    "accepted_snippets": [agent_code], "covered_lines": sorted(sb0.get("executed_lines") or []),
                    "fp_cache": {}, "exc_cache": {}, "base_meta": dict(rec0.get("gen_meta") or {}),
                    "base_cov_pct": float(sb0.get("valid_line_coverage_pct", 0.0)),
                }
            else:
                base_names = []
                st = {
                    "module_import": mi, "base_code": "", "base_test_names": [],
                    "accepted_snippets": [], "covered_lines": [], "fp_cache": {}, "exc_cache": {},
                    "base_meta": dict(rec0.get("gen_meta") or {}), "base_cov_pct": 0.0,
                }
            base_id = gen["sha256"]
            base_meta = st["base_meta"]
            base_errs = int(base_meta.get("llm_error_count", 0) or 0)
            gen_path = store.path_for(runs_dir, arm, mi, ".generated.json")
            if gen_path.exists():
                entry = store.load_checkpoint(runs_dir, arm, mi, freeze_id, base_id)
            else:
                last_code, last_meta = "", {}
                for att in range(3):
                    k = key_pool.get()
                    try:
                        code, meta = run_p3_qsemcov(m, st, base_url, k, "DeepSeek", p3_budget=4, enable_qsemcov=True, enable_equiv_gate=True)
                    finally:
                        key_pool.put(k)
                    p3_errs = max(0, int(meta.get("llm_error_count", 0) or 0) - base_errs)
                    meta["token_usage_complete"] = _known_token_usage(meta, base_meta)
                    meta["infra_retry_count"] = att
                    meta["base_non_empty"] = is_ne
                    last_code, last_meta = code, meta
                    if p3_errs == 0 and code.strip():
                        break
                    print(f"  [RETRY 1B] {mi} att={att+1} errs={p3_errs}", flush=True)
                    time.sleep(5)
                store.require(max(0, int(last_meta.get("llm_error_count", 0) or 0) - base_errs) == 0, f"1B/{mi}: LLM error")
                entry = store.checkpoint(runs_dir, arm, mi, {arm: last_code}, last_meta, freeze_id, base_id=base_id)
            rec = _grade_checkpoint(runs_dir, entry, arm, m, muts, base_names=set(base_names))
            return mi, rec, is_ne

        done = 0
        errs = 0
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_one, m): m["module_import"] for m in mods_list}
            for f in as_completed(futs):
                mi = futs[f]
                try:
                    _, r, is_ne = f.result()
                    done += 1
                    sb = r["passing_only_sandbox"]; mu = r["passing_only_mutation"]; p3 = r.get("p3_equiv_fp") or {}
                    print(
                        f"  [1B {done:2d}/20] {'NE' if is_ne else 'EM'} {mi:45s} | LC={sb['valid_line_coverage_pct']:5.1f}% "
                        f"Mut={mu['killed_total']:2d}/20 QTM={mu['quantum_killed']:2d}/{mu['quantum_fixed_mutants']:2d} | "
                        f"P3FP={p3.get('p3_total_fp',0)}/{p3.get('p3_total_triggered',0)} | +P3Tok={r['gen_meta'].get('p3_tokens',0)/1000:4.1f}k",
                        flush=True,
                    )
                except Exception as exc:
                    errs += 1
                    print(f"  [ERROR 1B] {mi}: {exc}\n{traceback.format_exc()[-400:]}", flush=True)
        ok = _build_1b_report()
        print(f"=== [STAGE 1B DONE] complete={ok} errs={errs} ===", flush=True)
        return ok and errs == 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Overnight Stage 1: Qwen NoObs_SameBudget (20) + B5_200t+QSemCov (20)")
    ap.add_argument("--part", choices=["all", "1a", "1b"], default="all")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS_FILE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    manifest = store.read_json(EXP2_DIR / "exp2_manifest.json")
    muts_raw = store.read_json(EXP2_DIR / "exp2_frozen_mutants.json")
    mutants_by_mod = muts_raw.get("mutants_by_module") or muts_raw
    env = load_env(BENCH_DIR / ".env")
    base_url = env.get("OPENAI_BASE_URL") or env.get("DEEPSEEK_BASE_URL") or "https://api.chat.csu.edu.cn/v1"
    keys = _load_api_keys(args.keys_file)
    if not args.dry_run and not args.report_only:
        store.require(len(keys) > 0, "No CSU API keys found")

    ok = True
    if args.part in ("all", "1a"):
        ok = run_part_1a_qwen_noobs(manifest, mutants_by_mod, base_url, keys, args.workers, args.dry_run, args.report_only) and ok
    if args.part in ("all", "1b"):
        ok = run_part_1b_b5_plugin(manifest, mutants_by_mod, base_url, keys, args.workers, args.dry_run, args.report_only) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
