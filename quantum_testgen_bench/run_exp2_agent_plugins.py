#!/usr/bin/env python3
"""Standalone Experiment 2 Cross-Agent Plug-in Generalization Study:
`B7_200t_plus_QSemCov` (Claude Code 200t + Q-SemCov/EqGate) &
`B8_plus_QSemCov` (Codex CLI + Q-SemCov/EqGate).

Strictly ZERO bytes modified in any sealed directory (`runs_deepseek/`, `sota_eval/`,
`agent_eval/`, `agent_200t_eval/`, `b6_fair_and_plugin/`, `ablation_pure_feedback/`) or
frozen benchmark code. All outputs live strictly in `exp2_unseen20_v2/agent_plugins_eval/`.

Uses the EXACT frozen `run_p3_qsemcov(..., p3_budget=4, enable_qsemcov=True,
enable_equiv_gate=True)` from `run_exp2_eval.py` (100% identical algorithm, prompt,
temperature=0.0, seed=42, EqGate, and grading stack to `B6_plus_QSemCov`).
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
import queue
import random
import statistics
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import exp2_run_store as store
from equiv_fp_eval import CONFIRMED_TRANSFORMS, evaluate_equiv_fp
from exp2_grading import IncompleteGrade, grade_test_suite
from fair_harness import filter_passing_test_functions, merge_test_snippets_safe
from qsemcov import run_qsemcov
from quantum_mutator import MutantSpec
from run_exp2_eval import (
    _compute_p3_equiv_fp,
    _grade_checkpoint,
    run_p3_qsemcov,
)
from run_g1_g2_g3_pilot import sha256_file, sha256_str
from run_phase3_baselines import load_env

DEFAULT_EXP2_DIR = BENCH_DIR / "exp2_unseen20_v2"
DEFAULT_OUT_DIR = DEFAULT_EXP2_DIR / "agent_plugins_eval"
DEFAULT_KEYS_FILE = Path(
    r"C:\Users\Lenovo\.gemini\antigravity\brain\d7b2ef8d-1ff2-4df6-bbcd-a00dd9c5e093\scratch\csu_api_keys.txt"
)

ALL_ARMS = ["B7_200t_plus_QSemCov", "B8_plus_QSemCov"]

ARM_BASE_CONFIG: dict[str, dict[str, str]] = {
    "B7_200t_plus_QSemCov": {
        "base_arm": "B7_claude_code_200t",
        "base_rel_dir": "agent_200t_eval/runs_deepseek/B7_claude_code_200t",
        "audit_route_cqc": "agent_200t_eval/B7_ROUTE_CQC_AUDIT.json",
    },
    "B8_plus_QSemCov": {
        "base_arm": "B8_codex_cli",
        "base_rel_dir": "agent_eval/runs_deepseek/B8_codex_cli",
        "audit_xeb": "agent_eval/B8_XEB_CLEAN_GRADE.json",
    },
}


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


def _extract_p3_only_suite(full_code: str, base_names: set[str]) -> str:
    """Keep all non-test top-level definitions/imports plus ONLY newly added P3 test functions."""
    try:
        tree = ast.parse(full_code or "")
    except SyntaxError:
        return ""
    lines = (full_code or "").splitlines(keepends=True)
    kept_chunks: list[str] = []
    n_p3_tests = 0
    for node in tree.body:
        start = node.lineno - 1
        end = node.end_lineno
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            if node.name in base_names:
                continue
            n_p3_tests += 1
            kept_chunks.append("".join(lines[start:end]))
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            has_new = any(
                isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef))
                and ch.name.startswith("test_")
                and f"{node.name}::{ch.name}" not in base_names
                for ch in node.body
            )
            if has_new:
                n_p3_tests += 1
                kept_chunks.append("".join(lines[start:end]))
        else:
            kept_chunks.append("".join(lines[start:end]))
    return "\n\n".join(kept_chunks) if n_p3_tests > 0 else ""


def _load_api_keys(keys_file: Path | None) -> list[str]:
    keys: list[str] = []
    if keys_file and keys_file.exists():
        for ln in keys_file.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s and not s.startswith("#") and s not in keys:
                keys.append(s)
    if not keys:
        env = load_env(BENCH_DIR / ".env")
        k_env = env.get("OPENAI_API_KEY") or env.get("DEEPSEEK_API_KEY") or ""
        if k_env:
            keys.append(k_env)
    return keys


def _load_frozen_agent_base_state(
    exp2_dir: Path, arm: str, mod_info: dict[str, Any]
) -> tuple[str, dict[str, Any], str, bool]:
    """Load read-only frozen base agent suite & build `base_state` for `run_p3_qsemcov`.

    Returns `(base_code, base_state, base_generation_sha256, is_non_empty_base)`.
    """
    cfg = ARM_BASE_CONFIG[arm]
    base_arm = cfg["base_arm"]
    base_dir = exp2_dir / cfg["base_rel_dir"]
    mi = mod_info["module_import"]

    gen_path = base_dir / f"{mi}.generated.json"
    rec_path = base_dir / f"{mi}.json"
    store.require(gen_path.exists(), f"Missing frozen {base_arm} generated.json for {mi}")
    gen = store.read_json(gen_path)
    agent_code = (gen.get("codes") or {}).get(base_arm, "")

    rec: dict[str, Any]
    if rec_path.exists():
        rec = store.read_json(rec_path)
        store.require(
            sha256_str(agent_code) == rec["suite_sha256"],
            f"{base_arm} suite sha256 mismatch for {mi}",
        )
    elif base_arm == "B7_claude_code_200t" and mi == "cirq.transformers.routing.route_circuit_cqc":
        audit_p = exp2_dir / cfg["audit_route_cqc"]
        store.require(audit_p.exists(), f"Missing B7 route_circuit_cqc audit at {audit_p}")
        rec = store.read_json(audit_p)
        py_p = base_dir / f"{mi}.py"
        if py_p.exists():
            store.require(
                sha256_str(agent_code) == sha256_file(py_p),
                f"B7 route_circuit_cqc .py checksum mismatch",
            )
    elif base_arm == "B8_codex_cli" and mi == "cirq.experiments.xeb_fitting":
        audit_p = exp2_dir / cfg["audit_xeb"]
        store.require(audit_p.exists(), f"Missing B8 xeb_fitting clean grade at {audit_p}")
        rec = store.read_json(audit_p)
        store.require(
            sha256_str(agent_code) == rec["original_py_sha256"],
            f"B8 xeb_fitting original_py_sha256 mismatch",
        )
    else:
        raise FileNotFoundError(f"Missing frozen graded record for {base_arm}/{mi}")

    is_non_empty = bool(agent_code and agent_code.strip())
    if is_non_empty:
        if (rec.get("sandbox") or {}).get("verdict") != "VALID_PASS":
            po_code = filter_passing_test_functions(
                agent_code, Path(mod_info["target_python"]), timeout_sec=90
            )
            if po_code and po_code.strip():
                agent_code = po_code
        sb = rec.get("passing_only_sandbox") or rec["sandbox"]
        seg0_code = merge_test_snippets_safe([agent_code])
        base_names = sorted(_extract_all_test_nodeids(seg0_code))
        accepted_snippets = [agent_code]
        covered_lines = sorted(sb.get("executed_lines") or [])
        base_cov_pct = float(sb.get("valid_line_coverage_pct", 0.0))
    else:
        base_names = []
        accepted_snippets = []
        covered_lines = []
        base_cov_pct = 0.0

    base_state = {
        "module_import": mi,
        "base_code": agent_code,
        "base_test_names": base_names,
        "accepted_snippets": accepted_snippets,
        "covered_lines": covered_lines,
        "fp_cache": {},
        "exc_cache": {},
        "base_meta": dict(rec.get("gen_meta") or {}),
        "base_cov_pct": base_cov_pct,
    }
    return agent_code, base_state, gen["sha256"], is_non_empty


def _write_or_verify_freeze(
    runs_dir: Path,
    exp2_dir: Path,
    manifest: dict[str, Any],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    *,
    model: str,
    base_url: str,
    p3_budget: int,
    planned_arms: list[str],
) -> str:
    files_to_hash = {
        "run_exp2_agent_plugins.py": Path(__file__),
        "run_exp2_eval.py": BENCH_DIR / "run_exp2_eval.py",
        "qsemcov.py": BENCH_DIR / "qsemcov.py",
        "quprobe_v5.py": BENCH_DIR / "quprobe_v5.py",
        "equiv_fp_eval.py": BENCH_DIR / "equiv_fp_eval.py",
        "exp2_grading.py": BENCH_DIR / "exp2_grading.py",
        "exp2_run_store.py": BENCH_DIR / "exp2_run_store.py",
        "exp2_manifest.json": exp2_dir / "exp2_manifest.json",
        "exp2_frozen_mutants.json": exp2_dir / "exp2_frozen_mutants.json",
    }
    fhashes = {k: sha256_file(p) for k, p in files_to_hash.items()}
    mod_inputs: dict[str, str] = {}
    for m in manifest["quantum_modules"]:
        mi = m["module_import"]
        fhashes["target/" + mi] = sha256_file(Path(m["module_path"]))
        for arm in planned_arms:
            cfg = ARM_BASE_CONFIG[arm]
            bgen = exp2_dir / cfg["base_rel_dir"] / f"{mi}.generated.json"
            if bgen.exists():
                fhashes[f"frozen_{cfg['base_arm']}/{mi}"] = sha256_file(bgen)
        mod_inputs[mi] = store.digest([m, mutants_by_mod[mi]])

    metadata = {
        "schema": store.SCHEMA,
        "experiment": "exp2_cross_agent_plugins_b7_200t_b8",
        "model": model,
        "endpoint_sha256": sha256_str(base_url),
        "p3_budget": p3_budget,
        "planned_arms": sorted(planned_arms),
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


def _grade_with_transparent_audit(
    out_dir: Path,
    runs_dir: Path,
    entry: dict[str, Any],
    arm: str,
    mod: dict[str, Any],
    muts: list[dict[str, Any]],
    base_names: set[str],
) -> dict[str, Any]:
    """Grade via frozen `_grade_checkpoint`, with transparent audit ONLY for the 2 known inherited edge cases."""
    mi = mod["module_import"]
    code = entry["codes"][arm]

    # Check if a transparent audit artifact already exists and matches this generation
    if arm == "B7_200t_plus_QSemCov" and mi == "cirq.transformers.routing.route_circuit_cqc":
        audit_p = out_dir / "B7_PLUGIN_ROUTE_CQC_AUDIT.json"
        if audit_p.exists():
            a = store.read_json(audit_p)
            if a.get("generation_sha256") == entry["sha256"] and a.get("suite_sha256") == sha256_str(code):
                return a
    if arm == "B8_plus_QSemCov" and mi == "cirq.experiments.xeb_fitting":
        audit_p = out_dir / "B8_PLUGIN_XEB_CLEAN_GRADE.json"
        if audit_p.exists():
            a = store.read_json(audit_p)
            if a.get("generation_sha256") == entry["sha256"] and a.get("suite_sha256") == sha256_str(code):
                return a

    try:
        return _grade_checkpoint(runs_dir, entry, arm, mod, muts, base_names=base_names)
    except IncompleteGrade as exc:
        # Known inherited Case 1: B7_200t base suite triggers infinite loop on M017_CLS_LCR_L425
        if (
            arm == "B7_200t_plus_QSemCov"
            and mi == "cirq.transformers.routing.route_circuit_cqc"
            and "M017_CLS_LCR_L425" in str(exc)
        ):
            muts_19 = [MutantSpec(**item) for item in muts if item["mutant_id"] != "M017_CLS_LCR_L425"]
            grade19 = grade_test_suite(code, mod, muts_19)
            eq = evaluate_equiv_fp(code, mi, Path(mod["target_python"]), override_file=mod["module_path"])
            store.validate_eq(eq, code, CONFIRMED_TRANSFORMS)
            p3_eq = _compute_p3_equiv_fp(eq, base_names)
            qsc = run_qsemcov(code, mi, Path(mod["module_path"]), Path(mod["target_python"]), timeout_sec=120)
            pm19 = grade19["passing_only_mutation"]
            # Conservative 20/20 view: M017_CLS_LCR_L425 counted as NOT killed (0)
            details20 = list(pm19["details"]) + [{
                "mutant_id": "M017_CLS_LCR_L425",
                "family": "CLASSICAL",
                "operator": "CLS_LCR",
                "killed": False,
                "covered": True,
                "note": "Excluded from strict 19-mutant grade due to inherited SWAP-cycle-breaker infinite loop; conservatively counted as unkilled in 20/20 aggregate.",
            }]
            mk20 = int(pm19["killed_total"])
            qk20 = int(pm19["quantum_killed"])
            qt20 = int(pm19["quantum_fixed_mutants"])
            ck20 = mk20 - qk20
            ct20 = 20 - qt20
            cov_f20 = int(pm19["covered_fixed_mutants"]) + 1
            cov_q20 = int(pm19["covered_quantum_mutants"])
            pm20_conservative = {
                "total_fixed_mutants": 20,
                "quantum_fixed_mutants": qt20,
                "classical_fixed_mutants": ct20,
                "killed_total": mk20,
                "quantum_killed": qk20,
                "classical_killed": ck20,
                "killed_timeout_count": 0,
                "fixed_mutation_score_pct": round(100.0 * mk20 / 20, 2),
                "fixed_quantum_mutation_score_pct": round(100.0 * qk20 / qt20, 2) if qt20 else 0.0,
                "fixed_classical_mutation_score_pct": round(100.0 * ck20 / ct20, 2) if ct20 else 0.0,
                "covered_fixed_mutants": cov_f20,
                "covered_quantum_mutants": cov_q20,
                "killed_on_covered": mk20,
                "quantum_killed_on_covered": qk20,
                "cond_mutation_score_pct": round(100.0 * mk20 / cov_f20, 2) if cov_f20 else 0.0,
                "cond_quantum_mutation_score_pct": round(100.0 * qk20 / cov_q20, 2) if cov_q20 else 0.0,
                "control_pytest_rc": pm19.get("control_pytest_rc", 0),
            }
            audit = {
                "audit_type": "B7_PLUGIN_ROUTE_CQC_19_NON_HANGING_CONSERVATIVE_20",
                "arm": arm,
                "baseline": arm,
                "module_import": mi,
                "framework": mod["framework"],
                "excluded_mutant": "M017_CLS_LCR_L425 (inherited SWAP-cycle-breaker infinite loop; 0 QTM affected)",
                "generation_sha256": entry["sha256"],
                "suite_sha256": sha256_str(code),
                "gen_meta": entry["gen_meta"],
                "sandbox": grade19["sandbox"],
                "passing_only_sandbox": grade19["passing_only_sandbox"],
                "testcase_stats": grade19["testcase_stats"],
                "passing_only_mutation_19_non_hanging": {k: v for k, v in pm19.items() if k != "details"},
                "passing_only_mutation_details_19": pm19["details"],
                "passing_only_mutation": pm20_conservative,
                "passing_only_mutation_details": details20,
                "equiv_fp": eq,
                "p3_equiv_fp": p3_eq,
                "qsemcov_posthoc": qsc,
            }
            store.atomic_json(out_dir / "B7_PLUGIN_ROUTE_CQC_AUDIT.json", audit)
            return audit
        raise
    except store.InvalidCache as exc:
        # Known inherited Case 2: B8 base suite causes unscorable_transformed_tests under EQ_CIRCUIT_GLOBAL_PHASE
        if (
            arm == "B8_plus_QSemCov"
            and mi == "cirq.experiments.xeb_fitting"
            and "unscorable_transformed_tests" in str(exc)
        ):
            grade20 = grade_test_suite(code, mod, [MutantSpec(**item) for item in muts])
            eq_full = evaluate_equiv_fp(code, mi, Path(mod["target_python"]), override_file=mod["module_path"])
            p3_only_code = _extract_p3_only_suite(code, base_names)
            if p3_only_code.strip():
                eq_p3_raw = evaluate_equiv_fp(p3_only_code, mi, Path(mod["target_python"]), override_file=mod["module_path"])
                p3_eq = _compute_p3_equiv_fp(eq_p3_raw, set())
            else:
                eq_p3_raw = {"incomplete": False, "status": "no_p3_tests_added", "total_triggered_checks": 0, "total_false_positives": 0}
                p3_eq = {"p3_total_triggered": 0, "p3_total_fp": 0, "p3_equiv_fp_pct": None, "per_transform": {}}
            qsc = run_qsemcov(code, mi, Path(mod["module_path"]), Path(mod["target_python"]), timeout_sec=120)
            pm20 = grade20["passing_only_mutation"]
            audit = {
                "audit_type": "B8_PLUGIN_XEB_CLEAN_GRADE_WITH_P3_EQFP",
                "arm": arm,
                "baseline": arm,
                "module_import": mi,
                "framework": mod["framework"],
                "note": "All 20 frozen mutants & coverage graded cleanly; full-suite EqFP inherited B8 unscorable_transformed_tests under EQ_CIRCUIT_GLOBAL_PHASE, so P3-only EqFP was graded directly on the newly added P3 tests.",
                "generation_sha256": entry["sha256"],
                "suite_sha256": sha256_str(code),
                "gen_meta": entry["gen_meta"],
                "sandbox": grade20["sandbox"],
                "passing_only_sandbox": grade20["passing_only_sandbox"],
                "testcase_stats": grade20["testcase_stats"],
                "passing_only_mutation": {k: v for k, v in pm20.items() if k != "details"},
                "passing_only_mutation_details": pm20["details"],
                "equiv_fp": eq_full,
                "p3_only_equiv_fp_raw": eq_p3_raw,
                "p3_equiv_fp": p3_eq,
                "qsemcov_posthoc": qsc,
            }
            store.atomic_json(out_dir / "B8_PLUGIN_XEB_CLEAN_GRADE.json", audit)
            return audit
        raise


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
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _bootstrap_ci(diffs: list[float], n_boot: int = 5000, seed: int = 42) -> list[float]:
    if not diffs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 2), round(means[int(0.975 * n_boot)], 2)]


def _normalize_b7_route_audit(audit: dict[str, Any]) -> dict[str, Any]:
    """Normalize B7_ROUTE_CQC_AUDIT.json into the same 20/20 conservative shape used across tables."""
    pm19 = audit["passing_only_mutation_19_non_hanging"]
    dets19 = audit.get("passing_only_mutation_details_19") or pm19.get("details") or []
    mk20 = int(pm19["killed_total"])
    qk20 = int(pm19["quantum_killed"])
    qt20 = int(pm19["quantum_fixed_mutants"])
    ck20 = mk20 - qk20
    ct20 = 20 - qt20
    cov_f20 = int(pm19["covered_fixed_mutants"]) + 1
    cov_q20 = int(pm19["covered_quantum_mutants"])
    return {
        **audit,
        "passing_only_mutation": {
            "total_fixed_mutants": 20,
            "quantum_fixed_mutants": qt20,
            "classical_fixed_mutants": ct20,
            "killed_total": mk20,
            "quantum_killed": qk20,
            "classical_killed": ck20,
            "fixed_mutation_score_pct": round(100.0 * mk20 / 20, 2),
            "fixed_quantum_mutation_score_pct": round(100.0 * qk20 / qt20, 2) if qt20 else 0.0,
            "fixed_classical_mutation_score_pct": round(100.0 * ck20 / ct20, 2) if ct20 else 0.0,
            "covered_fixed_mutants": cov_f20,
            "covered_quantum_mutants": cov_q20,
            "killed_on_covered": mk20,
            "quantum_killed_on_covered": qk20,
            "cond_mutation_score_pct": round(100.0 * mk20 / cov_f20, 2) if cov_f20 else 0.0,
            "cond_quantum_mutation_score_pct": round(100.0 * qk20 / cov_q20, 2) if cov_q20 else 0.0,
        },
        "passing_only_mutation_details": list(dets19) + [{
            "mutant_id": "M017_CLS_LCR_L425",
            "family": "CLASSICAL",
            "operator": "CLS_LCR",
            "killed": False,
            "covered": True,
        }],
    }


def build_report(
    exp2_dir: Path,
    out_dir: Path,
    runs_dir: Path,
    manifest: dict[str, Any],
    planned_arms: list[str],
) -> tuple[bool, dict[str, Any]]:
    mods = [m["module_import"] for m in manifest["quantum_modules"]]
    fw_by_mod = {m["module_import"]: m["framework"] for m in manifest["quantum_modules"]}

    def _load_arm(root: Path, arm: str, extra_audits: dict[str, Path] | None = None) -> dict[str, dict[str, Any]]:
        d = root / arm
        out: dict[str, dict[str, Any]] = {}
        for mi in mods:
            p = d / f"{mi}.json"
            if p.exists():
                out[mi] = store.read_json(p)
            elif extra_audits and mi in extra_audits and extra_audits[mi].exists():
                a = store.read_json(extra_audits[mi])
                if arm == "B7_claude_code_200t" and mi == "cirq.transformers.routing.route_circuit_cqc":
                    a = _normalize_b7_route_audit(a)
                out[mi] = a
        return out

    arms_data = {
        "QSemCov_Full": _load_arm(exp2_dir / "runs_deepseek", "QSemCov_Full"),
        "B6_deepseek_harness": _load_arm(exp2_dir / "agent_eval" / "runs_deepseek", "B6_deepseek_harness"),
        "B6_plus_QSemCov": _load_arm(exp2_dir / "b6_fair_and_plugin" / "runs_deepseek", "B6_plus_QSemCov"),
        "B7_claude_code_200t": _load_arm(
            exp2_dir / "agent_200t_eval" / "runs_deepseek",
            "B7_claude_code_200t",
            {"cirq.transformers.routing.route_circuit_cqc": exp2_dir / "agent_200t_eval" / "B7_ROUTE_CQC_AUDIT.json"},
        ),
        "B7_200t_plus_QSemCov": _load_arm(
            runs_dir,
            "B7_200t_plus_QSemCov",
            {"cirq.transformers.routing.route_circuit_cqc": out_dir / "B7_PLUGIN_ROUTE_CQC_AUDIT.json"},
        ),
        "B8_codex_cli": _load_arm(
            exp2_dir / "agent_eval" / "runs_deepseek",
            "B8_codex_cli",
            {"cirq.experiments.xeb_fitting": exp2_dir / "agent_eval" / "B8_XEB_CLEAN_GRADE.json"},
        ),
        "B8_plus_QSemCov": _load_arm(
            runs_dir,
            "B8_plus_QSemCov",
            {"cirq.experiments.xeb_fitting": out_dir / "B8_PLUGIN_XEB_CLEAN_GRADE.json"},
        ),
    }

    missing: list[str] = []
    for arm in planned_arms:
        for mi in mods:
            if mi not in arms_data[arm]:
                missing.append(f"{arm}/{mi}")
    is_complete = (len(missing) == 0)

    def _summarize(arm: str, recs: dict[str, dict[str, Any]], subset: list[str] | None = None) -> dict[str, Any]:
        ms = [mi for mi in (subset or mods) if mi in recs]
        if not ms:
            return {"arm": arm, "n": 0}
        lcs, bcs, mut_pcts, qmut_pcts = [], [], [], []
        tot_toks, base_toks, p3_toks, calls, p3_calls = [], [], [], [], []
        mk = mt = qk = qt = cov_q = efp = echk = p3fp = p3chk = vpass = empty = err_cnt = 0
        p3_mod_fp = p3_mod_chk = p3_tr_fp = p3_tr_chk = 0
        qsc_init, qsc_fin = [], []
        by_fw: dict[str, list[int]] = {}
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
            qk_i = int(mu.get("quantum_killed", 0))
            qt_i = int(mu.get("quantum_fixed_mutants", 0))
            qk += qk_i
            qt += qt_i
            cov_q += int(mu.get("covered_quantum_mutants", 0))
            fw = fw_by_mod.get(mi, "unknown")
            by_fw.setdefault(fw, [0, 0])
            by_fw[fw][0] += qk_i
            by_fw[fw][1] += qt_i
            if not eq.get("incomplete"):
                efp += int(eq.get("total_false_positives", 0))
                echk += int(eq.get("total_triggered_checks", 0))
            p3fp += int(p3.get("p3_total_fp", 0))
            p3chk += int(p3.get("p3_total_triggered", 0))
            for tname, td in (p3.get("per_transform") or {}).items():
                if tname == "EQ_CIRCUIT_TRANSPILE_REWRITE":
                    p3_tr_fp += int(td.get("p3_fp", 0))
                    p3_tr_chk += int(td.get("p3_triggered", 0))
                else:
                    p3_mod_fp += int(td.get("p3_fp", 0))
                    p3_mod_chk += int(td.get("p3_triggered", 0))
            tot_toks.append(float(gm.get("total_tokens", 0)))
            base_toks.append(float(gm.get("base_tokens", gm.get("total_tokens", 0))))
            p3_toks.append(float(gm.get("p3_tokens", 0)))
            calls.append(float(gm.get("api_calls", 0)))
            p3_calls.append(float(gm.get("p3_calls_used", 0)))
            if int(gm.get("llm_error_count", 0) or 0) > 0:
                err_cnt += 1
            if gm.get("qsemcov_initial_pct") is not None:
                qsc_init.append(float(gm["qsemcov_initial_pct"]))
            if gm.get("qsemcov_final_pct") is not None:
                qsc_fin.append(float(gm["qsemcov_final_pct"]))
        ck, ct = mk - qk, mt - qt
        avg_tot_k = statistics.mean(tot_toks) / 1000.0 if tot_toks else 0.0
        avg_p3_k = statistics.mean(p3_toks) / 1000.0 if p3_toks else 0.0
        avg_base_k = statistics.mean(base_toks) / 1000.0 if base_toks else 0.0
        overhead_pct = round(100.0 * sum(p3_toks) / sum(base_toks), 2) if sum(base_toks) > 0 else None
        return {
            "arm": arm,
            "n": len(ms),
            "valid_pass": vpass,
            "empty_or_zero": empty,
            "llm_error_runs": err_cnt,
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
            "p3_eqfp": f"{p3fp}/{p3chk}" if "plus_QSemCov" in arm or arm == "QSemCov_Full" else "N/A",
            "p3_eqfp_pct": round(100.0 * p3fp / p3chk, 2) if p3chk else None,
            "p3_modeled_eqfp": f"{p3_mod_fp}/{p3_mod_chk}",
            "p3_unseen_transpile_eqfp": f"{p3_tr_fp}/{p3_tr_chk}",
            "avg_calls": round(statistics.mean(calls), 1),
            "avg_p3_calls": round(statistics.mean(p3_calls), 1),
            "avg_base_tokens_k": round(avg_base_k, 1),
            "avg_p3_tokens_k": round(avg_p3_k, 1),
            "avg_total_tokens_k": round(avg_tot_k, 1),
            "p3_token_overhead_pct": overhead_pct,
            "qsemcov_initial_macro": round(statistics.mean(qsc_init), 2) if qsc_init else None,
            "qsemcov_final_macro": round(statistics.mean(qsc_fin), 2) if qsc_fin else None,
            "by_framework_qtm": {fw: f"{v[0]}/{v[1]} ({100.0*v[0]/v[1]:.1f}%)" for fw, v in sorted(by_fw.items())},
        }

    def _paired(arm_a: str, arm_b: str, subset: list[str] | None = None) -> dict[str, Any]:
        ra, rb = arms_data[arm_a], arms_data[arm_b]
        shared = [mi for mi in (subset or mods) if mi in ra and mi in rb]
        if not shared:
            return {"pair": f"{arm_a} vs {arm_b}", "n": 0}
        dqmut, dmut = [], []
        w = t = l = 0
        only_a_tot = only_b_tot = only_a_q = only_b_q = 0
        per_mod_gains = []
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
            mq_a = int(ma["quantum_killed"]); mq_b = int(mb["quantum_killed"]); qt = int(ma["quantum_fixed_mutants"])
            mt_a = int(ma["killed_total"]); mt_b = int(mb["killed_total"])
            if mq_a != mq_b or mt_a != mt_b:
                per_mod_gains.append({
                    "module": mi,
                    "mut": f"{mt_b}->{mt_a} ({mt_a-mt_b:+d})",
                    "qtm": f"{mq_b}/{qt}->{mq_a}/{qt} ({mq_a-mq_b:+d})",
                })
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
            "module_changes": per_mod_gains,
        }

    b7_non_empty = [
        mi for mi in mods
        if mi in arms_data["B7_claude_code_200t"]
        and (arms_data["B7_claude_code_200t"][mi].get("sandbox") or {}).get("verdict") == "VALID_PASS"
    ]
    b8_non_empty = [
        mi for mi in mods
        if mi in arms_data["B8_codex_cli"]
        and (arms_data["B8_codex_cli"][mi].get("sandbox") or {}).get("verdict") == "VALID_PASS"
    ]

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "complete": is_complete,
        "missing": missing,
        "arms_all20": {a: _summarize(a, arms_data[a]) for a in [
            "QSemCov_Full",
            "B6_deepseek_harness", "B6_plus_QSemCov",
            "B7_claude_code_200t", "B7_200t_plus_QSemCov",
            "B8_codex_cli", "B8_plus_QSemCov",
        ]},
        "arms_non_empty_subsets": {
            "B7_claude_code_200t_nonempty17": _summarize("B7_claude_code_200t", arms_data["B7_claude_code_200t"], b7_non_empty),
            "B7_200t_plus_QSemCov_nonempty17": _summarize("B7_200t_plus_QSemCov", arms_data["B7_200t_plus_QSemCov"], b7_non_empty),
            "B8_codex_cli_nonempty19": _summarize("B8_codex_cli", arms_data["B8_codex_cli"], b8_non_empty),
            "B8_plus_QSemCov_nonempty19": _summarize("B8_plus_QSemCov", arms_data["B8_plus_QSemCov"], b8_non_empty),
        },
        "paired_all20": {
            "B6_plus_QSemCov_vs_B6": _paired("B6_plus_QSemCov", "B6_deepseek_harness"),
            "B7_200t_plus_QSemCov_vs_B7_200t": _paired("B7_200t_plus_QSemCov", "B7_claude_code_200t"),
            "B8_plus_QSemCov_vs_B8": _paired("B8_plus_QSemCov", "B8_codex_cli"),
        },
        "paired_non_empty": {
            "B7_200t_plus_QSemCov_vs_B7_200t_nonempty17": _paired("B7_200t_plus_QSemCov", "B7_claude_code_200t", b7_non_empty),
            "B8_plus_QSemCov_vs_B8_nonempty19": _paired("B8_plus_QSemCov", "B8_codex_cli", b8_non_empty),
        },
    }
    store.atomic_json(out_dir / "AGENT_PLUGINS_SUMMARY.json", summary)

    lines = [
        "# Experiment 2: Cross-Agent Plug-in Generalization (`dsh` + `Claude Code 200t` + `Codex CLI`)",
        "",
        f"- **Generated**: `{summary['generated_at']}` | **Status**: `{'COMPLETE' if is_complete else f'INCOMPLETE ({len(missing)} missing)'}`",
        "",
        "## Table 1: Full Unseen-20 Comparison (Before vs. After `Q-SemCov + EqGate` Plug-in)",
        "",
        "| Method | n | VP / Empty | LC / BC | **PO-Mut (400)** | **PO-QMut (114)** | Macro QMut | `CLS−QTM` | All-EqFP | P3-EqFP (Modeled / Transpile) | +P3 Tok (+%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ["QSemCov_Full", "B6_deepseek_harness", "B6_plus_QSemCov", "B7_claude_code_200t", "B7_200t_plus_QSemCov", "B8_codex_cli", "B8_plus_QSemCov"]:
        s = summary["arms_all20"][arm]
        if s["n"] == 0:
            lines.append(f"| `{arm}` | 0 | — | — | — | — | — | — | — | — | — |")
            continue
        all_fp = f"{s['all_eqfp']} ({s['all_eqfp_pct']}%)" if s["all_eqfp_pct"] is not None else s["all_eqfp"]
        p3_fp = (
            f"{s['p3_eqfp']} ({s['p3_modeled_eqfp']} / {s['p3_unseen_transpile_eqfp']})"
            if s["p3_eqfp"] != "N/A" else "N/A"
        )
        oh = f"+{s['avg_p3_tokens_k']:.1f}k (+{s['p3_token_overhead_pct']:.1f}%)" if ("plus_QSemCov" in arm and s["p3_token_overhead_pct"] is not None) else f"{s['avg_total_tokens_k']:.1f}k total"
        lines.append(
            f"| `{arm}` | {s['n']} | {s['valid_pass']} / {s['empty_or_zero']} | "
            f"{s['lc_pct']:.1f}% / {s['bc_pct']:.1f}% | "
            f"**{s['mut_micro_pct']:.1f}%** ({s['mut_killed']}/{s['mut_total']}) | "
            f"**{s['qtm_micro_pct']:.1f}%** ({s['qtm_killed']}/{s['qtm_total']}) | "
            f"{s['qtm_macro_pct']:.1f}% | {s['within_quantum_gap_pp']:+.1f}pp | "
            f"{all_fp} | {p3_fp} | {oh} |"
        )

    lines += [
        "",
        "## Table 2: Paired Plug-in Gains (Full 20/20 AND Strict Non-Empty Passing-Suite Subsets)",
        "",
        "| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total (`+:-`, `p`) | McNemar QTM (`+:-`, `p`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for grp in (summary["paired_all20"], summary["paired_non_empty"]):
        for _, p in grp.items():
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

    store.atomic_text(out_dir / "AGENT_PLUGINS_REPORT.md", "\n".join(lines) + "\n")

    if is_complete and set(planned_arms) == set(ALL_ARMS):
        final_hashes: dict[str, str] = {}
        for arm in planned_arms:
            for mi in mods:
                for suf in (".generated.json", ".json", ".py"):
                    p = store.path_for(runs_dir, arm, mi, suf)
                    if p.exists():
                        final_hashes[f"runs_deepseek/{arm}/{mi}{suf}"] = sha256_file(p)
        for extra_name in (
            "B7_PLUGIN_ROUTE_CQC_AUDIT.json",
            "B8_PLUGIN_XEB_CLEAN_GRADE.json",
            "AGENT_PLUGINS_SUMMARY.json",
            "AGENT_PLUGINS_REPORT.md",
        ):
            ep = out_dir / extra_name
            if ep.exists():
                final_hashes[extra_name] = sha256_file(ep)
        fp = runs_dir / store.FREEZE
        if fp.exists():
            final_hashes[f"runs_deepseek/{store.FREEZE}"] = sha256_file(fp)
        store.atomic_json(
            out_dir / store.FINAL,
            {
                "sealed_at": datetime.now().isoformat(timespec="seconds"),
                "planned_arms": planned_arms,
                "files": final_hashes,
            },
        )
    return is_complete, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run cross-Agent Q-SemCov + EqGate plug-in on B7_200t & B8_codex_cli.")
    ap.add_argument("--exp2-dir", type=Path, default=DEFAULT_EXP2_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=ALL_ARMS)
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--p3-budget", type=int, default=4)
    ap.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS_FILE)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="0-API verification of all 40 frozen agent base states.")
    args = ap.parse_args()

    exp2_dir = args.exp2_dir.resolve()
    out_dir = args.out_dir.resolve()
    runs_dir = out_dir / "runs_deepseek"

    manifest = store.read_json(exp2_dir / "exp2_manifest.json")
    mutants_raw = store.read_json(exp2_dir / "exp2_frozen_mutants.json")
    mutants_by_mod = mutants_raw.get("mutants_by_module") or mutants_raw

    if args.report_only:
        ok, _ = build_report(exp2_dir, out_dir, runs_dir, manifest, args.arms)
        print(f"Report written to {out_dir / 'AGENT_PLUGINS_REPORT.md'} (complete={ok})", flush=True)
        return 0 if ok else 1

    env = load_env(BENCH_DIR / ".env")
    base_url = env.get("OPENAI_BASE_URL") or env.get("DEEPSEEK_BASE_URL") or "https://api.chat.csu.edu.cn/v1"
    keys = _load_api_keys(args.keys_file)
    if not args.dry_run:
        store.require(len(keys) > 0, "No CSU API keys found in keys-file or .env")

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
        print(f"[DRY-RUN] Checking {len(args.arms)} arms x {len(all_mods)} modules (keys={len(keys)})...", flush=True)
        for arm in args.arms:
            non_empty_cnt = 0
            for m in all_mods:
                mi = m["module_import"]
                code, state, bsha, non_empty = _load_frozen_agent_base_state(exp2_dir, arm, m)
                non_empty_cnt += int(non_empty)
                print(
                    f"  OK {arm:21s} | {mi:45s} | len={len(code):6d} | base_tests={len(state['base_test_names']):3d} | "
                    f"cov={state['base_cov_pct']:5.1f}% | base_sha={bsha[:10]}",
                    flush=True,
                )
            print(f"  --> {arm}: {non_empty_cnt}/{len(all_mods)} non-empty base suites verified", flush=True)
        print("[DRY-RUN] 0-API verification PASSED.", flush=True)
        return 0

    key_pool: queue.Queue[str] = queue.Queue()
    for k in keys:
        key_pool.put(k)
    effective_workers = min(args.workers, len(keys))

    with store.exclusive_directory(runs_dir):
        freeze_id = _write_or_verify_freeze(
            runs_dir, exp2_dir, manifest, mutants_by_mod,
            model=args.model, base_url=base_url,
            p3_budget=args.p3_budget, planned_arms=args.arms,
        )
        print(
            f"[START] freeze_id={freeze_id[:12]} arms={args.arms} mods={len(all_mods)} "
            f"workers={effective_workers} keys={len(keys)}",
            flush=True,
        )

        # Interleave arms so both B7_200t and B8 make steady LPT progress in parallel
        jobs = [(arm, m) for m in all_mods for arm in args.arms]

        def _run_one(arm: str, m: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
            mi = m["module_import"]
            muts = mutants_by_mod[mi]
            _, base_state, base_id, _ = _load_frozen_agent_base_state(exp2_dir, arm, m)
            base_names = set(base_state["base_test_names"])

            gen_path = store.path_for(runs_dir, arm, mi, ".generated.json")
            if gen_path.exists():
                entry = store.load_checkpoint(runs_dir, arm, mi, freeze_id, base_id)
            else:
                base_errs = int((base_state.get("base_meta") or {}).get("llm_error_count", 0) or 0)
                last_code, last_meta = "", {}
                for attempt in range(2):
                    k = key_pool.get()
                    try:
                        code, meta = run_p3_qsemcov(
                            m, base_state, base_url, k, args.model,
                            p3_budget=args.p3_budget,
                            enable_qsemcov=True,
                            enable_equiv_gate=True,
                        )
                    finally:
                        key_pool.put(k)
                    p3_errs = max(0, int(meta.get("llm_error_count", 0) or 0) - base_errs)
                    last_code, last_meta = code, meta
                    if p3_errs == 0 and code.strip():
                        break
                    print(
                        f"  [RETRY] {arm} | {mi}: attempt {attempt+1} p3_errs={p3_errs} chars={len(code)}",
                        flush=True,
                    )
                p3_errs_final = max(0, int(last_meta.get("llm_error_count", 0) or 0) - base_errs)
                store.require(
                    p3_errs_final == 0,
                    f"{arm}/{mi}: LLM errors persisted across retry (p3_errs={p3_errs_final})",
                )
                entry = store.checkpoint(
                    runs_dir, arm, mi, {arm: last_code}, last_meta, freeze_id, base_id=base_id
                )

            rec = _grade_with_transparent_audit(out_dir, runs_dir, entry, arm, m, muts, base_names)
            return arm, mi, rec

        failures: list[str] = []
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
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
                    eq_s = (
                        f"{eq.get('total_false_positives',0)}/{eq.get('total_triggered_checks',0)}"
                        if not eq.get("incomplete") else "INCOMPLETE"
                    )
                    print(
                        f"  [{done_cnt:2d}/{len(jobs)}] {arm:21s} | {mi:42s} | "
                        f"LC={sb.get('valid_line_coverage_pct',0):5.1f}% "
                        f"Mut={mu['killed_total']:2d}/{mu['total_fixed_mutants']:2d} "
                        f"QTM={mu['quantum_killed']:2d}/{mu['quantum_fixed_mutants']:2d} | "
                        f"AllFP={eq_s} P3FP={p3.get('p3_total_fp',0)}/{p3.get('p3_total_triggered',0)} | "
                        f"+P3Tok={gm.get('p3_tokens',0)/1000:5.1f}k calls={gm.get('p3_calls_used',0)}",
                        flush=True,
                    )
                    if done_cnt % 4 == 0:
                        build_report(exp2_dir, out_dir, runs_dir, manifest, args.arms)
                except Exception as exc:
                    failures.append(f"{arm}/{mi}: {exc}")
                    print(f"  [ERROR] {arm} | {mi}: {exc}\n{traceback.format_exc()[-600:]}", flush=True)

        ok, _ = build_report(exp2_dir, out_dir, runs_dir, manifest, args.arms)
        print(f"[DONE] ok={ok} failures={len(failures)} report={out_dir / 'AGENT_PLUGINS_REPORT.md'}", flush=True)
        return 0 if (ok and not failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
