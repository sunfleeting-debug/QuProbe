#!/usr/bin/env python3
"""Standalone Experiment 2 Follow-up: Fair Budget-Matched B6 + Orthogonal B6+QSemCov Plug-in.

Strictly ZERO bytes modified in any sealed directory (`exp2_unseen20_v2/runs_deepseek/`,
`exp2_unseen20_v2/sota_eval/`, `exp2_unseen20_v2/agent_eval/`) or frozen benchmark code.
All outputs are isolated under `exp2_unseen20_v2/b6_fair_and_plugin/`.

Arms:
  1. `B6_BudgetMatched`: Official Docker DeepSeek Harness (`dsh --profile headless --json`)
     with upfront budget disclosure in the task prompt AND real-time JSON-stream hard
     enforcement at `step_end` (`max_steps=12`, `max_tokens=250_000` — generously aligned
     relative to `QSemCov_Full`'s 10.9 avg calls / 113.6k avg tokens).
  2. `B6_plus_QSemCov`: Plugs the exact frozen `run_p3_qsemcov` (`qsemcov.py` + `EqGate`,
     `p3_budget=4`) directly on top of the frozen 20/20 `B6_deepseek_harness` suites
     (read-only) to test orthogonal gain & equivalence-gate safety over an unlimited
     ~2M-token autonomous coding agent.
"""
from __future__ import annotations

import os

for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import ast
import json
import math
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import exp2_run_store as store
from equiv_fp_eval import CONFIRMED_TRANSFORMS
from exp2_grading import IncompleteGrade
from fair_harness import filter_passing_test_functions, merge_test_snippets_safe
from qsemcov import run_qsemcov
from quantum_mutator import MutantSpec
from run_exp1_v3_baselines import (
    DSH_PATCH,
    _salvage_code_from_logs,
    audit_agent_leakage,
    build_agent_task_prompt,
)
from run_exp2_eval import (
    _compute_p3_equiv_fp,
    _grade_checkpoint,
    run_p3_qsemcov,
)
from run_g1_g2_g3_pilot import sha256_file, sha256_str
from run_phase3_baselines import load_env

DEFAULT_EXP2_DIR = BENCH_DIR / "exp2_unseen20_v2"
DEFAULT_OUT_DIR = DEFAULT_EXP2_DIR / "b6_fair_and_plugin"
ALL_ARMS = ["B6_BudgetMatched", "B6_plus_QSemCov"]


def _extract_all_test_nodeids(code: str) -> set[str]:
    """Extract both top-level `test_*` functions AND `ClassName::test_*` methods."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name.startswith("test_"):
                    names.add(f"{node.name}::{child.name}")
    return names


def _detect_dsh_gateway_error(stdout: str, stderr: str) -> str:
    """Detect transient campus gateway / rate-limit errors in dsh stream output."""
    combined = (stdout or "") + "\n" + (stderr or "")
    low = combined.lower()
    for pat in (
        "429 too many requests",
        "rate_limit",
        "\"status\":429",
        "status code 429",
        "500 internal server error",
        "502 bad gateway",
        "503 service unavailable",
        "504 gateway time-out",
        "econnreset",
        "etimedout",
        "connection timed out",
    ):
        if pat in low:
            return pat
    return ""


def run_B6_budget_matched(
    src: str,
    mod_import: str,
    docker_image: str,
    api_key: str,
    *,
    max_steps: int = 12,
    max_tokens: int = 250_000,
    timeout_sec: int = 900,
) -> tuple[str, dict[str, Any]]:
    """Run Docker DeepSeek Harness with upfront budget disclosure + real-time step/token cap."""
    t0 = time.perf_counter()
    td = Path(tempfile.mkdtemp(prefix="exp2_dsh_bm_"))
    cname = f"exp2-dshbm-{int(time.time()*1000)%10000000}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    try:
        (td / "target_source_readonly.py").write_text(src, encoding="utf-8")
        (td / "TASK.md").write_text(build_agent_task_prompt(mod_import, "python"), encoding="utf-8")
        shutil.copy2(DSH_PATCH, td / "dsh_patch.yml")

        short_prompt = (
            "Read TASK.md and target_source_readonly.py in the current directory. "
            f"BUDGET CONSTRAINT: You have a strict budget of at most {max_steps} agent steps "
            f"and {max_tokens:,} total tokens. Plan efficiently: read TASK.md and target_source_readonly.py "
            "in steps 1-2, write a complete runnable pytest suite to test_generated.py by steps 3-5, "
            "verify and repair it using 'python -m pytest -q test_generated.py', and finish within the "
            "budget. Do not search or read files outside this directory."
        )
        cmd = [
            "docker", "run", "--rm",
            "--name", cname,
            "-v", f"{str(td)}:/workspace",
            "-w", "/workspace",
            "-e", f"CSU_DEEPSEEK_API_KEY={api_key}",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "NO_PROXY=*",
            docker_image,
            "dsh", "--profile", "headless",
            "--patch", "/workspace/dsh_patch.yml",
            "--permission-mode", "workspace-write",
            "--approval-policy", "never",
            "--json", short_prompt,
        ]

        proc = subprocess.Popen(
            cmd,
            cwd=str(td),
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            assert proc.stderr is not None
            for chunk in proc.stderr:
                stderr_chunks.append(chunk)

        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_err.start()

        stop_reason = "completed_naturally"
        timed_out = False
        kill_lock = threading.Lock()
        killed_flag = {"done": False}

        def _kill_container(reason: str) -> None:
            nonlocal stop_reason, timed_out
            with kill_lock:
                if killed_flag["done"]:
                    return
                killed_flag["done"] = True
                if stop_reason == "completed_naturally":
                    stop_reason = reason
                if reason == "timeout":
                    timed_out = True
            try:
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True, timeout=20)
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass

        timer = threading.Timer(timeout_sec, _kill_container, args=("timeout",))
        timer.daemon = True
        timer.start()

        stdout_lines: list[str] = []
        in_tok = out_tok = steps = 0
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                stdout_lines.append(line)
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("type") == "status" and obj.get("phase") == "step_end":
                    steps += 1
                    u = obj.get("usage") or {}
                    in_tok += int(u.get("inputTokens", 0))
                    out_tok += int(u.get("outputTokens", 0))
                    tot_tok = in_tok + out_tok
                    if steps >= max_steps or tot_tok >= max_tokens:
                        reason = "max_steps_reached" if steps >= max_steps else "max_tokens_reached"
                        # Give workspace-write 1.0s to flush any file written during this step
                        time.sleep(1.0)
                        _kill_container(reason)
                        break
        finally:
            timer.cancel()
            try:
                proc.wait(timeout=15)
            except Exception:
                _kill_container("wait_timeout")
            t_err.join(timeout=5)

        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_chunks)
        rc = proc.returncode if proc.returncode is not None else -1

        test_code = ""
        cand = td / "test_generated.py"
        if cand.exists():
            test_code = cand.read_text(encoding="utf-8", errors="replace")
        else:
            for pyf in sorted(td.glob("test_*.py")):
                test_code = pyf.read_text(encoding="utf-8", errors="replace")
                break

        salvaged_from_log = False
        if not test_code:
            sal = _salvage_code_from_logs(stdout)
            if sal:
                test_code = sal
                salvaged_from_log = True

        gw_err = _detect_dsh_gateway_error(stdout, stderr)
        leak_audit = audit_agent_leakage(stdout)
        meta = {
            "rc": rc,
            "timed_out": timed_out,
            "budget_stop_reason": stop_reason,
            "budget_max_steps": max_steps,
            "budget_max_tokens": max_tokens,
            "salvaged_from_log": salvaged_from_log,
            "api_calls": steps,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "token_usage_complete": (steps > 0),
            "llm_error_count": 1 if gw_err else 0,
            "gateway_error_detected": gw_err,
            "gen_wall_sec": round(time.perf_counter() - t0, 2),
            "docker_image": docker_image,
            "stdout_tail": stdout[-500:],
            "stderr_tail": stderr[-300:],
            **leak_audit,
        }
        return test_code, meta
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        shutil.rmtree(td, ignore_errors=True)


def _load_frozen_b6_base_state(
    b6_dir: Path, mod_info: dict[str, Any]
) -> tuple[str, dict[str, Any], str]:
    """Load read-only frozen B6_deepseek_harness suite & build `base_state` for `run_p3_qsemcov`."""
    mi = mod_info["module_import"]
    gen_path = b6_dir / f"{mi}.generated.json"
    rec_path = b6_dir / f"{mi}.json"
    store.require(gen_path.exists() and rec_path.exists(), f"Missing frozen B6 record for {mi}")
    gen = store.read_json(gen_path)
    rec = store.read_json(rec_path)
    b6_code = gen["codes"]["B6_deepseek_harness"]
    store.require(
        sha256_str(b6_code) == rec["suite_sha256"],
        f"B6 suite sha256 mismatch for {mi}",
    )
    if (rec.get("sandbox") or {}).get("verdict") != "VALID_PASS":
        po_code = filter_passing_test_functions(
            b6_code, Path(mod_info["target_python"]), timeout_sec=90
        )
        if po_code and po_code.strip():
            b6_code = po_code
    sb = rec.get("passing_only_sandbox") or rec["sandbox"]
    seg0_code = merge_test_snippets_safe([b6_code])
    base_names = sorted(_extract_all_test_nodeids(seg0_code))
    base_state = {
        "module_import": mi,
        "base_code": b6_code,
        "base_test_names": base_names,
        "accepted_snippets": [b6_code],
        "covered_lines": sorted(sb.get("executed_lines") or []),
        "fp_cache": {},
        "exc_cache": {},
        "base_meta": dict(rec.get("gen_meta") or {}),
        "base_cov_pct": float(sb.get("valid_line_coverage_pct", 0.0)),
    }
    return b6_code, base_state, gen["sha256"]


def _write_or_verify_freeze(
    runs_dir: Path,
    exp2_dir: Path,
    b6_dir: Path,
    manifest: dict[str, Any],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    *,
    model: str,
    base_url: str,
    max_steps: int,
    max_tokens: int,
    p3_budget: int,
    b6_timeout: int,
) -> str:
    files_to_hash = {
        "run_exp2_b6_fair_and_plugin.py": Path(__file__),
        "run_exp2_eval.py": BENCH_DIR / "run_exp2_eval.py",
        "qsemcov.py": BENCH_DIR / "qsemcov.py",
        "quprobe_v5.py": BENCH_DIR / "quprobe_v5.py",
        "equiv_fp_eval.py": BENCH_DIR / "equiv_fp_eval.py",
        "exp2_grading.py": BENCH_DIR / "exp2_grading.py",
        "exp2_run_store.py": BENCH_DIR / "exp2_run_store.py",
        "dsh_csu_deepseek.patch.yml": DSH_PATCH,
        "exp2_manifest.json": exp2_dir / "exp2_manifest.json",
        "exp2_frozen_mutants.json": exp2_dir / "exp2_frozen_mutants.json",
    }
    fhashes = {k: sha256_file(p) for k, p in files_to_hash.items()}
    mod_inputs: dict[str, str] = {}
    for m in manifest["quantum_modules"]:
        mi = m["module_import"]
        fhashes["target/" + mi] = sha256_file(Path(m["module_path"]))
        b6_gen = b6_dir / f"{mi}.generated.json"
        if b6_gen.exists():
            fhashes["frozen_b6/" + mi] = sha256_file(b6_gen)
        mod_inputs[mi] = store.digest([m, mutants_by_mod[mi]])

    metadata = {
        "schema": store.SCHEMA,
        "experiment": "exp2_b6_fair_and_plugin",
        "model": model,
        "endpoint_sha256": sha256_str(base_url),
        "b6_max_steps": max_steps,
        "b6_max_tokens": max_tokens,
        "b6_timeout": b6_timeout,
        "p3_budget": p3_budget,
        "files": fhashes,
        "module_inputs": mod_inputs,
    }
    freeze_id = store.digest(metadata)
    freeze_path = runs_dir / store.FREEZE
    if freeze_path.exists():
        old = store.read_json(freeze_path)
        store.require(
            old.get("freeze_id") == freeze_id,
            f"Freeze mismatch in {freeze_path}; use a fresh --out-dir if parameters changed.",
        )
        return freeze_id
    payload = {**metadata, "freeze_id": freeze_id, "created_at": datetime.now().isoformat(timespec="seconds")}
    store.atomic_json(freeze_path, payload)
    return freeze_id


def _exact_wilcoxon_p(diffs: list[float]) -> float | None:
    nz = [d for d in diffs if abs(d) > 1e-12]
    if not nz:
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
    except Exception:
        return None


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test with p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _bootstrap_ci(diffs: list[float], n_boot: int = 5000, seed: int = 42) -> list[float]:
    if not diffs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return [round(lo, 2), round(hi, 2)]


def build_report(
    exp2_dir: Path,
    out_dir: Path,
    runs_dir: Path,
    manifest: dict[str, Any],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    planned_arms: list[str],
) -> tuple[bool, dict[str, Any]]:
    mods = [m["module_import"] for m in manifest["quantum_modules"]]

    def _load_records(root: Path, arm: str) -> dict[str, dict[str, Any]]:
        d = root / arm
        out: dict[str, dict[str, Any]] = {}
        if not d.is_dir():
            return out
        for mi in mods:
            p = d / f"{mi}.json"
            if p.exists():
                out[mi] = store.read_json(p)
        return out

    arms_data = {
        "QSemCov_Full": _load_records(exp2_dir / "runs_deepseek", "QSemCov_Full"),
        "B6_BudgetMatched": _load_records(runs_dir, "B6_BudgetMatched"),
        "B6_deepseek_harness": _load_records(exp2_dir / "agent_eval" / "runs_deepseek", "B6_deepseek_harness"),
        "B6_plus_QSemCov": _load_records(runs_dir, "B6_plus_QSemCov"),
    }

    missing: list[str] = []
    for arm in planned_arms:
        for mi in mods:
            if mi not in arms_data[arm]:
                missing.append(f"{arm}/{mi}")
    is_complete = (len(missing) == 0)

    def _summarize(arm: str, recs: dict[str, dict[str, Any]]) -> dict[str, Any]:
        if not recs:
            return {"arm": arm, "n": 0}
        ms = sorted(recs.keys())
        lcs, bcs, mut_pcts, qmut_pcts, toks, calls, walls = [], [], [], [], [], [], []
        mk = mt = qk = qt = cov_q = efp = echk = p3fp = p3chk = vpass = empty = gw_err = 0
        qsc_init, qsc_fin = [], []
        stop_reasons: dict[str, int] = {}
        for mi in ms:
            r = recs[mi]
            sb = r.get("passing_only_sandbox") or r["sandbox"]
            mu = r.get("passing_only_mutation") or r["mutation"]
            eq = r.get("equiv_fp") or {}
            p3 = r.get("p3_equiv_fp") or {}
            gm = r.get("gen_meta") or {}
            verdict = (r.get("sandbox") or {}).get("verdict", "")
            if verdict == "VALID_PASS":
                vpass += 1
            if verdict in ("EMPTY_OUTPUT", "INFRA_ERROR", "TIMEOUT") or sb.get("valid_line_coverage_pct", 0.0) == 0.0:
                empty += 1
            lcs.append(float(sb.get("valid_line_coverage_pct", 0.0)))
            bcs.append(float(sb.get("valid_branch_coverage_pct", 0.0)))
            mut_pcts.append(float(mu.get("fixed_mutation_score_pct", 0.0)))
            qmut_pcts.append(float(mu.get("fixed_quantum_mutation_score_pct", 0.0)))
            mk += int(mu.get("killed_total", 0))
            mt += int(mu.get("total_fixed_mutants", 0))
            qk += int(mu.get("quantum_killed", 0))
            qt += int(mu.get("quantum_fixed_mutants", 0))
            cov_q += int(mu.get("covered_quantum_mutants", 0))
            efp += int(eq.get("total_false_positives", 0))
            echk += int(eq.get("total_triggered_checks", 0))
            p3fp += int(p3.get("p3_total_fp", 0))
            p3chk += int(p3.get("p3_total_triggered", 0))
            toks.append(float(gm.get("total_tokens", 0)))
            calls.append(float(gm.get("api_calls", 0)))
            walls.append(float(gm.get("gen_wall_sec", 0)))
            if gm.get("gateway_error_detected") or int(gm.get("llm_error_count", 0) or 0) > 0:
                gw_err += 1
            if gm.get("qsemcov_initial_pct") is not None:
                qsc_init.append(float(gm["qsemcov_initial_pct"]))
            if gm.get("qsemcov_final_pct") is not None:
                qsc_fin.append(float(gm["qsemcov_final_pct"]))
            sr = gm.get("budget_stop_reason")
            if sr:
                stop_reasons[sr] = stop_reasons.get(sr, 0) + 1
        ck, ct = mk - qk, mt - qt
        avg_tok_k = statistics.mean(toks) / 1000.0 if toks else 0.0
        eff_qtm_per_100k = (qk / (sum(toks) / 100_000.0)) if sum(toks) > 0 else 0.0
        return {
            "arm": arm,
            "n": len(ms),
            "valid_pass": vpass,
            "empty_or_zero": empty,
            "gateway_errors": gw_err,
            "lc_pct": round(statistics.mean(lcs), 2),
            "bc_pct": round(statistics.mean(bcs), 2),
            "mut_killed": mk,
            "mut_total": mt,
            "mut_micro_pct": round(100.0 * mk / mt, 2) if mt else 0.0,
            "qtm_killed": qk,
            "qtm_total": qt,
            "qtm_micro_pct": round(100.0 * qk / qt, 2) if qt else 0.0,
            "qtm_macro_pct": round(statistics.mean(qmut_pcts), 2),
            "cls_killed": ck,
            "cls_total": ct,
            "cls_micro_pct": round(100.0 * ck / ct, 2) if ct else 0.0,
            "within_quantum_gap_pp": round((100.0 * ck / ct - 100.0 * qk / qt), 2) if (ct and qt) else 0.0,
            "cov_qtm": cov_q,
            "cond_qtm_pct": round(100.0 * qk / cov_q, 2) if cov_q else 0.0,
            "all_eqfp": f"{efp}/{echk}",
            "all_eqfp_pct": round(100.0 * efp / echk, 2) if echk else None,
            "p3_eqfp": f"{p3fp}/{p3chk}" if arm in ("QSemCov_Full", "B6_plus_QSemCov") else "N/A",
            "p3_eqfp_pct": round(100.0 * p3fp / p3chk, 2) if p3chk else None,
            "avg_calls": round(statistics.mean(calls), 1),
            "avg_tokens_k": round(avg_tok_k, 1),
            "avg_wall_sec": round(statistics.mean(walls), 1),
            "qtm_kills_per_100k_tok": round(eff_qtm_per_100k, 3),
            "qsemcov_initial_macro": round(statistics.mean(qsc_init), 2) if qsc_init else None,
            "qsemcov_final_macro": round(statistics.mean(qsc_fin), 2) if qsc_fin else None,
            "stop_reasons": stop_reasons,
        }

    def _paired(arm_a: str, arm_b: str) -> dict[str, Any]:
        ra, rb = arms_data[arm_a], arms_data[arm_b]
        shared = sorted(set(ra) & set(rb))
        if not shared:
            return {"pair": f"{arm_a} vs {arm_b}", "n": 0}
        dqmut, dmut = [], []
        w = t = l = 0
        only_a_tot = only_b_tot = only_a_q = only_b_q = 0
        for mi in shared:
            ma = ra[mi].get("passing_only_mutation") or ra[mi]["mutation"]
            mb = rb[mi].get("passing_only_mutation") or rb[mi]["mutation"]
            da = float(ma["fixed_quantum_mutation_score_pct"]) - float(mb["fixed_quantum_mutation_score_pct"])
            dm = float(ma["fixed_mutation_score_pct"]) - float(mb["fixed_mutation_score_pct"])
            dqmut.append(da)
            dmut.append(dm)
            if da > 1e-9:
                w += 1
            elif da < -1e-9:
                l += 1
            else:
                t += 1
            da_det = {d["mutant_id"]: d for d in (ra[mi].get("passing_only_mutation_details") or ra[mi].get("mutation_details") or [])}
            db_det = {d["mutant_id"]: d for d in (rb[mi].get("passing_only_mutation_details") or rb[mi].get("mutation_details") or [])}
            for mid, d1 in da_det.items():
                d2 = db_det.get(mid)
                if not d2:
                    continue
                k1, k2 = bool(d1.get("killed")), bool(d2.get("killed"))
                if k1 and not k2:
                    only_a_tot += 1
                    if d1.get("family") == "QUANTUM":
                        only_a_q += 1
                elif k2 and not k1:
                    only_b_tot += 1
                    if d1.get("family") == "QUANTUM":
                        only_b_q += 1
        return {
            "pair": f"{arm_a} vs {arm_b}",
            "n": len(shared),
            "delta_qmut_macro_pp": round(statistics.mean(dqmut), 2),
            "ci95_qmut_pp": _bootstrap_ci(dqmut),
            "wilcoxon_p_qmut": _exact_wilcoxon_p(dqmut),
            "delta_mut_macro_pp": round(statistics.mean(dmut), 2),
            "ci95_mut_pp": _bootstrap_ci(dmut),
            "wilcoxon_p_mut": _exact_wilcoxon_p(dmut),
            "wtl_qmut": f"{w}W/{t}T/{l}L",
            "mcnemar_total": {"only_a": only_a_tot, "only_b": only_b_tot, "p": _exact_mcnemar_p(only_a_tot, only_b_tot)},
            "mcnemar_qtm": {"only_a": only_a_q, "only_b": only_b_q, "p": _exact_mcnemar_p(only_a_q, only_b_q)},
        }

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "complete": is_complete,
        "missing": missing,
        "arms": {a: _summarize(a, arms_data[a]) for a in ["QSemCov_Full", "B6_BudgetMatched", "B6_deepseek_harness", "B6_plus_QSemCov"]},
        "paired": {
            "QSemCov_Full_vs_B6_BudgetMatched": _paired("QSemCov_Full", "B6_BudgetMatched"),
            "B6_plus_QSemCov_vs_B6_deepseek_harness": _paired("B6_plus_QSemCov", "B6_deepseek_harness"),
            "B6_plus_QSemCov_vs_QSemCov_Full": _paired("B6_plus_QSemCov", "QSemCov_Full"),
        },
    }
    store.atomic_json(out_dir / "B6_FAIR_AND_PLUGIN_SUMMARY.json", summary)

    lines = [
        "# Experiment 2 Follow-up: Budget-Matched `B6` & Orthogonal `B6 + Q-SemCov` Plug-in",
        "",
        f"- **Generated**: `{summary['generated_at']}` | **Status**: `{'COMPLETE' if is_complete else f'INCOMPLETE ({len(missing)} missing)'}`",
        "",
        "## Table 1: Overall Comparison (Unseen-20 Holdout)",
        "",
        "| Method | n | VP / Empty | LC / BC | **PO-Mut** | **PO-QMut** | `CLS−QTM` | All-EqFP | P3-EqFP | Avg Calls / Tok | QTM / 100k Tok |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ["QSemCov_Full", "B6_BudgetMatched", "B6_deepseek_harness", "B6_plus_QSemCov"]:
        s = summary["arms"][arm]
        if s["n"] == 0:
            lines.append(f"| `{arm}` | 0 | — | — | — | — | — | — | — | — | — |")
            continue
        all_fp = f"{s['all_eqfp']} ({s['all_eqfp_pct']}%)" if s["all_eqfp_pct"] is not None else s["all_eqfp"]
        p3_fp = f"{s['p3_eqfp']} ({s['p3_eqfp_pct']}%)" if s["p3_eqfp_pct"] is not None else s["p3_eqfp"]
        lines.append(
            f"| `{arm}` | {s['n']} | {s['valid_pass']} / {s['empty_or_zero']} | "
            f"{s['lc_pct']:.1f}% / {s['bc_pct']:.1f}% | "
            f"**{s['mut_micro_pct']:.1f}%** ({s['mut_killed']}/{s['mut_total']}) | "
            f"**{s['qtm_micro_pct']:.1f}%** ({s['qtm_killed']}/{s['qtm_total']}) | "
            f"{s['within_quantum_gap_pp']:+.1f}pp | {all_fp} | {p3_fp} | "
            f"{s['avg_calls']} / {s['avg_tokens_k']:.1f}k | **{s['qtm_kills_per_100k_tok']:.2f}** |"
        )

    lines += [
        "",
        "## Table 2: Key Paired Comparisons",
        "",
        "| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total (`only_A:only_B`, `p`) | McNemar QTM (`only_A:only_B`, `p`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, p in summary["paired"].items():
        if p["n"] == 0:
            continue
        wp = f"{p['wilcoxon_p_qmut']:.4g}" if p["wilcoxon_p_qmut"] is not None else "N/A"
        mt_ = p["mcnemar_total"]
        mq_ = p["mcnemar_qtm"]
        lines.append(
            f"| `{p['pair']}` | {p['n']} | `{p['delta_qmut_macro_pp']:+.2f}pp` `{p['ci95_qmut_pp']}` | "
            f"`{wp}` | `{p['wtl_qmut']}` | `{mt_['only_a']}:{mt_['only_b']}` (`p={mt_['p']:.4g}`) | "
            f"`{mq_['only_a']}:{mq_['only_b']}` (`p={mq_['p']:.4g}`) |"
        )

    store.atomic_text(out_dir / "B6_FAIR_AND_PLUGIN_REPORT.md", "\n".join(lines) + "\n")

    if is_complete and set(planned_arms) == set(ALL_ARMS):
        final_hashes = {}
        for arm in planned_arms:
            for mi in mods:
                for suf in (".generated.json", ".json", ".py"):
                    p = store.path_for(runs_dir, arm, mi, suf)
                    if p.exists():
                        final_hashes[f"{arm}/{mi}{suf}"] = sha256_file(p)
        final_hashes["B6_FAIR_AND_PLUGIN_SUMMARY.json"] = sha256_file(out_dir / "B6_FAIR_AND_PLUGIN_SUMMARY.json")
        final_hashes["B6_FAIR_AND_PLUGIN_REPORT.md"] = sha256_file(out_dir / "B6_FAIR_AND_PLUGIN_REPORT.md")
        store.atomic_json(
            out_dir / store.FINAL,
            {
                "sealed_at": datetime.now().isoformat(timespec="seconds"),
                "planned_arms": planned_arms,
                "files": final_hashes,
            },
        )
    return is_complete, summary


def _wait_until_unlocked(lock_dir: Path, poll_sec: int = 30) -> None:
    """Wait politely until another Experiment 2 directory releases `.exp2.lock`."""
    lock_file = lock_dir / ".exp2.lock"
    if not lock_file.exists():
        return
    while True:
        try:
            with store.exclusive_directory(lock_dir):
                return
        except RuntimeError:
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] Waiting for active run in {lock_dir} to finish...",
                flush=True,
            )
            time.sleep(poll_sec)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Budget-Matched B6 + Orthogonal B6+QSemCov Plug-in on Unseen-20.")
    ap.add_argument("--exp2-dir", type=Path, default=DEFAULT_EXP2_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=ALL_ARMS)
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--b6-max-steps", type=int, default=12)
    ap.add_argument("--b6-max-tokens", type=int, default=250_000)
    ap.add_argument("--b6-timeout", type=int, default=900)
    ap.add_argument("--p3-budget", type=int, default=4)
    ap.add_argument("--wait-for-lock", type=Path, default=None, help="Wait for .exp2.lock in this directory before starting.")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="0-API verification of freeze inputs & frozen B6 base_state.")
    args = ap.parse_args()

    exp2_dir = args.exp2_dir.resolve()
    out_dir = args.out_dir.resolve()
    runs_dir = out_dir / "runs_deepseek"
    b6_dir = exp2_dir / "agent_eval" / "runs_deepseek" / "B6_deepseek_harness"

    manifest = store.read_json(exp2_dir / "exp2_manifest.json")
    mutants_raw = store.read_json(exp2_dir / "exp2_frozen_mutants.json")
    mutants_by_mod = mutants_raw.get("mutants_by_module") or mutants_raw

    if args.report_only:
        ok, summary = build_report(exp2_dir, out_dir, runs_dir, manifest, mutants_by_mod, args.arms)
        print(f"Report written to {out_dir / 'B6_FAIR_AND_PLUGIN_REPORT.md'} (complete={ok})", flush=True)
        return 0 if ok else 1

    env = load_env(BENCH_DIR / ".env") if not args.dry_run else {}
    base_url = env.get("OPENAI_BASE_URL") or env.get("DEEPSEEK_BASE_URL") or "https://api.chat.csu.edu.cn/v1"
    api_key = env.get("OPENAI_API_KEY") or env.get("DEEPSEEK_API_KEY") or ""
    if not args.dry_run:
        store.require(bool(api_key), "Missing API key in .env")

    all_mods = manifest["quantum_modules"]
    if args.modules:
        sel = set(args.modules)
        all_mods = [m for m in all_mods if m["module_import"] in sel]
    # LPT ordering: heaviest modules first
    all_mods = sorted(
        all_mods,
        key=lambda m: int(m.get("exec_lines", 0)) + 2 * int(m.get("branch_headers", 0)),
        reverse=True,
    )

    if args.dry_run:
        print(f"[DRY-RUN] Checking {len(all_mods)} modules against frozen B6 suites in {b6_dir}...", flush=True)
        for m in all_mods:
            mi = m["module_import"]
            code, state, b6_sha = _load_frozen_b6_base_state(b6_dir, m)
            print(
                f"  OK {mi:45s} | len={len(code):6d} | base_tests={len(state['base_test_names']):3d} | "
                f"cov={state['base_cov_pct']:5.1f}% | b6_sha={b6_sha[:10]}",
                flush=True,
            )
        print("[DRY-RUN] 0-API verification PASSED.", flush=True)
        return 0

    if args.wait_for_lock is not None:
        _wait_until_unlocked(args.wait_for_lock.resolve())

    with store.exclusive_directory(runs_dir):
        freeze_id = _write_or_verify_freeze(
            runs_dir, exp2_dir, b6_dir, manifest, mutants_by_mod,
            model=args.model, base_url=base_url,
            max_steps=args.b6_max_steps, max_tokens=args.b6_max_tokens,
            p3_budget=args.p3_budget, b6_timeout=args.b6_timeout,
        )
        print(f"[START] freeze_id={freeze_id[:12]} arms={args.arms} mods={len(all_mods)} workers={args.workers}", flush=True)

        jobs = [(arm, m) for arm in args.arms for m in all_mods]

        def _run_one(arm: str, m: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
            mi = m["module_import"]
            muts = mutants_by_mod[mi]
            base_names: set[str] | None = None
            base_id: str | None = None
            b6_state: dict[str, Any] | None = None
            if arm == "B6_plus_QSemCov":
                _, b6_state, base_id = _load_frozen_b6_base_state(b6_dir, m)
                base_names = set(b6_state["base_test_names"])

            gen_path = store.path_for(runs_dir, arm, mi, ".generated.json")
            if gen_path.exists():
                entry = store.load_checkpoint(runs_dir, arm, mi, freeze_id, base_id)
            else:
                if arm == "B6_BudgetMatched":
                    src = Path(m["module_path"]).read_text(encoding="utf-8", errors="replace")
                    code, meta = run_B6_budget_matched(
                        src, mi, m["docker_image"], api_key,
                        max_steps=args.b6_max_steps,
                        max_tokens=args.b6_max_tokens,
                        timeout_sec=args.b6_timeout,
                    )
                    if meta.get("gateway_error_detected") and not code.strip():
                        raise RuntimeError(f"Transient gateway error ({meta['gateway_error_detected']}) produced empty suite")
                elif arm == "B6_plus_QSemCov":
                    assert b6_state is not None
                    code, meta = run_p3_qsemcov(
                        m, b6_state, base_url, api_key, args.model,
                        p3_budget=args.p3_budget,
                        enable_qsemcov=True,
                        enable_equiv_gate=True,
                    )
                else:
                    raise ValueError(f"Unknown arm: {arm}")
                entry = store.checkpoint(
                    runs_dir, arm, mi, {arm: code}, meta, freeze_id, base_id=base_id
                )

            rec = _grade_checkpoint(runs_dir, entry, arm, m, muts, base_names=base_names)
            return arm, mi, rec

        failures: list[str] = []
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_one, arm, m): (arm, m["module_import"]) for arm, m in jobs}
            for fut in as_completed(futs):
                arm, mi = futs[fut]
                try:
                    _, _, rec = fut.result()
                    done_cnt += 1
                    sb = rec.get("passing_only_sandbox") or rec["sandbox"]
                    mu = rec.get("passing_only_mutation") or rec["mutation"]
                    eq = rec.get("equiv_fp") or {}
                    p3 = rec.get("p3_equiv_fp") or {}
                    gm = rec.get("gen_meta") or {}
                    p3_str = f" P3FP={p3.get('p3_total_fp',0)}/{p3.get('p3_total_triggered',0)}" if arm == "B6_plus_QSemCov" else ""
                    stop_s = f" stop={gm.get('budget_stop_reason')}" if arm == "B6_BudgetMatched" else ""
                    print(
                        f"  [{done_cnt:2d}/{len(jobs)}] {arm:18s} | {mi:42s} | "
                        f"LC={sb.get('valid_line_coverage_pct',0):5.1f}% Mut={mu['killed_total']:2d}/{mu['total_fixed_mutants']:2d} "
                        f"QTM={mu['quantum_killed']:2d}/{mu['quantum_fixed_mutants']:2d} | "
                        f"AllFP={eq.get('total_false_positives',0)}/{eq.get('total_triggered_checks',0)}{p3_str} | "
                        f"Tok={gm.get('total_tokens',0)/1000:6.1f}k calls={gm.get('api_calls',0)}{stop_s}",
                        flush=True,
                    )
                    if done_cnt % 4 == 0:
                        build_report(exp2_dir, out_dir, runs_dir, manifest, mutants_by_mod, args.arms)
                except Exception as exc:
                    failures.append(f"{arm}/{mi}: {exc}")
                    print(f"  [ERROR] {arm} | {mi}: {exc}\n{traceback.format_exc()[-600:]}", flush=True)

        ok, _ = build_report(exp2_dir, out_dir, runs_dir, manifest, mutants_by_mod, args.arms)
        print(f"[DONE] ok={ok} failures={len(failures)} report={out_dir / 'B6_FAIR_AND_PLUGIN_REPORT.md'}", flush=True)
        return 0 if (ok and not failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
