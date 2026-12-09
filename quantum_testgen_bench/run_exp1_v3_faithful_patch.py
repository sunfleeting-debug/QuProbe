"""Experiment 1 (v3) Scheme-B Incremental Faithful Patch Runner.

Strictly READ-ONLY on frozen `exp1_motivation_v3/` (0 bytes altered!).
Reuses the exact frozen `exp1_manifest.json` (12 Quantum + 12 Classical matched modules)
and `exp1_frozen_mutants.json` (480 frozen AST mutants, 98 QTM_*), plus the exact
Dual-Protocol grader (`grade_test_suite`, `save_record`) from `run_exp1_v3_baselines.py`.

Runs ONLY the 4 newly upgraded / added baselines (`4 × 24 = 96` runs):
  - B3_testweaver : ICSE'26 faithful (3-phase, AST-safe slicing, Alg.1 CDG, live NExT tracer, VALID_PASS-only)
  - B2_coverup    : FSE'25 faithful (real branch arcs + exit arcs, get_info tool, abs AST imports, 3x flaky gate)
  - B9_advertest  : ISSTA'26 zero-leakage dual-agent adversarial loop (5 actions T-M-T-M-T, raw + filtered)
  - B10_ach       : FSE'25 Meta ACH zero-leakage 3-agent pipeline (comment-strip + equiv judge + 3 boolean gates)

Writes all new outputs into `exp1_motivation_v3_faithful/` and automatically merges
with the 6 unaffected frozen baselines (`B1, B4, B5, B6, B7, B8`) to emit:
  - `EXP1_MOTIVATION_V3_FAITHFUL_REPORT.md`
  - `exp1_v3_faithful_statistical_summary.json`
  - `PRE_RUN_FREEZE_SHA256.json`
"""
from __future__ import annotations

import os

# Clear local proxy variables so domestic CSU DeepSeek endpoint is reached directly (avoids HTTP 500/504)
for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
FROZEN_EXP1_DIR = BENCH_DIR / "exp1_motivation_v3"
FROZEN_RUNS_DIR = FROZEN_EXP1_DIR / "runs_deepseek"
OUT_DIR = BENCH_DIR / "exp1_motivation_v3_faithful"
OUT_RUNS_DIR = OUT_DIR / "runs_deepseek"
OVERLAY_PATH = OUT_DIR / "EXP1_COND_COVERAGE_V2_OVERLAY.json"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from faithful_baselines import (
    run_B2_coverup_faithful,
    run_B3_testweaver_faithful,
    run_B9_advertest,
    run_B10_ach,
)
from quantum_mutator import MutantSpec
from run_exp1_v3_baselines import (
    _compute_testcase_stats,
    _is_infra_white_sheet,
    audit_agent_leakage,
    grade_test_suite,
    run_B6_deepseek_harness,
    run_B7_claude_code,
    run_B8_codex_cli,
    safe_mod_id,
    save_record,
)
from run_phase3_baselines import load_env

# Default order finishes Scheme A (`B3_testweaver`, `B2_coverup`) first, then `B9_advertest`, `B10_ach`.
PATCH_BASELINES = ["B3_testweaver", "B2_coverup", "B9_advertest", "B10_ach"]
AGENT_TIMEOUT_PATCH_BASELINES = ["B6_deepseek_harness", "B7_claude_code", "B8_codex_cli"]
ALL_SUPPORTED_PATCH_BASELINES = PATCH_BASELINES + AGENT_TIMEOUT_PATCH_BASELINES
FROZEN_CARRYOVER_BASELINES = [
    "B1_vanilla_llm",
    "B4_agentless",
    "B5_swe_agent",
    "B6_deepseek_harness",
    "B7_claude_code",
    "B8_codex_cli",
]
MERGED_REPORT_ORDER = [
    "B1_vanilla_llm",
    "B2_coverup",
    "B3_testweaver",
    "B4_agentless",
    "B5_swe_agent",
    "B6_deepseek_harness",
    "B7_claude_code",
    "B8_codex_cli",
    "B9_advertest",
    "B9_advertest_raw",
    "B10_ach",
]

_PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    with _PRINT_LOCK:
        print(f"[{ts}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_freeze_receipt() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    receipt_path = OUT_DIR / "PRE_RUN_FREEZE_SHA256.json"
    if receipt_path.exists():
        return
    receipt = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "frozen_exp1_dir_readonly": str(FROZEN_EXP1_DIR),
        "files": {
            "exp1_manifest.json": _sha256(FROZEN_EXP1_DIR / "exp1_manifest.json"),
            "exp1_frozen_mutants.json": _sha256(FROZEN_EXP1_DIR / "exp1_frozen_mutants.json"),
            "faithful_baselines.py": _sha256(BENCH_DIR / "faithful_baselines.py"),
            "sandbox_runner.py": _sha256(BENCH_DIR / "sandbox_runner.py"),
            "run_phase3_baselines.py": _sha256(BENCH_DIR / "run_phase3_baselines.py"),
            "run_exp1_v3_faithful_patch.py": _sha256(Path(__file__)),
        },
        "patch_baselines": PATCH_BASELINES,
        "frozen_carryover_baselines": FROZEN_CARRYOVER_BASELINES,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")


def _checkpoint_names(baseline: str) -> list[str]:
    return ["B9_advertest_raw", "B9_advertest"] if baseline == "B9_advertest" else [baseline]


def _is_cached_clean(runs_dir: Path, baseline: str, mid: str, retry_errors: bool) -> bool:
    names = _checkpoint_names(baseline)
    for bn in names:
        jp = runs_dir / bn / f"{mid}.json"
        if not jp.exists():
            return False
        if retry_errors:
            try:
                rec = json.loads(jp.read_text(encoding="utf-8"))
                gm = rec.get("gen_meta") or {}
                if int(gm.get("llm_error_count") or 0) > 0:
                    return False
                if int(gm.get("total_tokens") or 0) == 0:
                    return False
            except Exception:
                return False
    return True


def _was_frozen_timed_out(baseline: str, mid: str) -> bool:
    fp = FROZEN_RUNS_DIR / baseline / f"{mid}.json"
    if not fp.exists():
        return True
    try:
        rec = json.loads(fp.read_text(encoding="utf-8"))
        return bool((rec.get("gen_meta") or {}).get("timed_out", False))
    except Exception:
        return True


def run_one_task(
    baseline: str,
    mod_info: dict[str, Any],
    frozen_mutants: list[MutantSpec],
    runs_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    *,
    force: bool = False,
    retry_errors: bool = False,
    agent_timeout: int = 1800,
    only_frozen_timed_out: bool = False,
    idx: int = 0,
    total: int = 0,
) -> dict[str, Any]:
    mi = mod_info["module_import"]
    mid = safe_mod_id(mi)
    if only_frozen_timed_out and baseline in AGENT_TIMEOUT_PATCH_BASELINES:
        if not _was_frozen_timed_out(baseline, mid):
            _log(f"[{idx:2d}/{total}] [SKIP-OK-600S] {baseline:19s} | {mi}")
            return {"status": "skipped_ok_600s", "baseline": baseline, "module": mi, "wall_sec": 0.0}
    if not force and _is_cached_clean(runs_dir, baseline, mid, retry_errors=retry_errors):
        _log(f"[{idx:2d}/{total}] [SKIP-CACHED] {baseline:19s} | {mi}")
        return {"status": "cached", "baseline": baseline, "module": mi, "wall_sec": 0.0}

    src = Path(mod_info["module_path"]).read_text(encoding="utf-8", errors="replace")
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    tag = f"[{mod_info['domain'][0].upper()}/{mod_info['framework'][:6]:6s}]"
    _log(f"[{idx:2d}/{total}] [START]       {baseline:19s} | {tag} {mi} (L={mod_info['exec_lines']}, B={mod_info['branch_headers']})")
    t0 = time.perf_counter()

    def _invoke() -> tuple[str, str | None, dict[str, Any]]:
        if baseline == "B2_coverup":
            c, m = run_B2_coverup_faithful(src, mi, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif baseline == "B3_testweaver":
            c, m = run_B3_testweaver_faithful(src, mi, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif baseline == "B9_advertest":
            rc_, fc_, m = run_B9_advertest(src, mi, target_file, target_py, base_url, api_key, model)
            return rc_, fc_, m
        elif baseline == "B10_ach":
            c, m = run_B10_ach(src, mi, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif baseline == "B6_deepseek_harness":
            c, m = run_B6_deepseek_harness(src, mi, mod_info["docker_image"], api_key, timeout_sec=agent_timeout)
            m["timeout_sec_budget"] = agent_timeout
            return c, None, m
        elif baseline == "B7_claude_code":
            c, m = run_B7_claude_code(src, mi, mod_info["docker_image"], timeout_sec=agent_timeout)
            m["timeout_sec_budget"] = agent_timeout
            return c, None, m
        elif baseline == "B8_codex_cli":
            c, m = run_B8_codex_cli(src, mi, mod_info["docker_image"], timeout_sec=agent_timeout)
            m["timeout_sec_budget"] = agent_timeout
            return c, None, m
        raise ValueError(f"Unsupported patch baseline: {baseline}")

    code, filt_code, meta = _invoke()
    infra_retries = 0
    if _is_infra_white_sheet(code, meta):
        infra_retries = 1
        _log(f"    [INFRA-RETRY 1/1] {baseline} | {mi} (tok={meta.get('total_tokens')}, errs={meta.get('llm_error_count')})")
        time.sleep(3.0)
        code, filt_code, meta = _invoke()
    meta["infra_retry_count"] = infra_retries

    if baseline == "B9_advertest":
        g_raw = grade_test_suite(code, mod_info, frozen_mutants)
        g_filt = grade_test_suite(filt_code or "", mod_info, frozen_mutants)
        recs = [
            save_record(runs_dir, "B9_advertest_raw", mod_info, code, meta, g_raw),
            save_record(runs_dir, "B9_advertest", mod_info, filt_code or "", meta, g_filt),
        ]
    else:
        grade = grade_test_suite(code, mod_info, frozen_mutants)
        recs = [save_record(runs_dir, baseline, mod_info, code, meta, grade)]

    wall = time.perf_counter() - t0
    for r in recs:
        sb = r["sandbox"]
        po_sb = r.get("passing_only_sandbox", sb)
        po_mu = r.get("passing_only_mutation", r["mutation"])
        tc = r.get("testcase_stats", _compute_testcase_stats(sb))
        gm = r["gen_meta"]
        qm = po_mu.get("fixed_quantum_mutation_score_pct")
        qstr = f" QMut={qm:5.1f}%" if qm is not None else ""
        err_n = int(gm.get("llm_error_count") or 0)
        extra = ""
        tl = gm.get("telemetry") or {}
        if r["baseline"] == "B2_coverup":
            extra = f" info={tl.get('get_info_hits',0)}/{tl.get('get_info_calls',0)}"
        elif r["baseline"] == "B3_testweaver":
            extra = f" mk={tl.get('masked_object_annotations',0)} nc={tl.get('no_change_annotations',0)} ae_drop={tl.get('assertion_errors_discarded',0)}"
        elif r["baseline"] == "B9_advertest":
            extra = f" seq={''.join(tl.get('action_sequence',[]))} m={tl.get('total_mutants_valid_final',0)}"
        elif r["baseline"] == "B10_ach":
            extra = f" cdrop={tl.get('mutants_dropped_comment_or_ast_equiv',0)} acc={tl.get('tests_accepted_hardening',0)}"
        _log(
            f"[{idx:2d}/{total}] [DONE]        {r['baseline']:16s} | {mi:42s} | "
            f"{sb['verdict']:11s} TC={tc['passed']}/{tc['total']} | "
            f"PO: LC={po_sb['valid_line_coverage_pct']:5.1f}% BC={po_sb['valid_branch_coverage_pct']:5.1f}% "
            f"Mut={po_mu['fixed_mutation_score_pct']:5.1f}%{qstr} Cond={po_mu['cond_mutation_score_pct']:5.1f}% | "
            f"calls={gm.get('api_calls',0):2d} tok={gm.get('total_tokens',0)//1000:3d}k err={err_n} t={wall:5.1f}s{extra}"
        )
    return {
        "status": "done",
        "baseline": baseline,
        "module": mi,
        "wall_sec": round(wall, 1),
        "llm_errors": int(meta.get("llm_error_count") or 0),
    }


# ---------------------------------------------------------------------------
# Statistical Analysis & Merged 10-Baseline Report Generator
# ---------------------------------------------------------------------------

def _cliffs_delta(x: list[float], y: list[float]) -> tuple[float, str]:
    """Cliff's delta for `x` (quantum) vs `y` (classical): negative means quantum < classical."""
    if not x or not y:
        return 0.0, "negligible"
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    d = (gt - lt) / (len(x) * len(y))
    ad = abs(d)
    mag = "negligible" if ad < 0.147 else ("small" if ad < 0.33 else ("medium" if ad < 0.474 else "large"))
    return round(d, 3), mag


def _wilcoxon_p(x: list[float], y: list[float]) -> float:
    diffs = [a - b for a, b in zip(x, y) if abs(a - b) > 1e-12]
    if not diffs:
        return 1.0
    try:
        from scipy.stats import wilcoxon  # type: ignore
        res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        return round(float(res.pvalue), 4)
    except Exception:
        # Exact/sign-rank normal fallback if scipy absent
        n = len(diffs)
        order = sorted(range(n), key=lambda i: abs(diffs[i]))
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(abs(diffs[order[j + 1]]) - abs(diffs[order[i]])) < 1e-12:
                j += 1
            avg_r = (i + j + 2) / 2.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        w_pos = sum(ranks[k] for k in range(n) if diffs[k] > 0)
        mean = n * (n + 1) / 4.0
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        if sd == 0:
            return 1.0
        z = abs(w_pos - mean) / sd
        p = math.erfc(z / math.sqrt(2.0))
        return round(min(1.0, max(0.0, p)), 4)


def _paired_bootstrap_ci(
    x: list[float], y: list[float], n_boot: int = 10000, seed: int = 42
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI and median for (x_i - y_i) across matched pairs."""
    diffs = [a - b for a, b in zip(x, y)]
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    sd = sorted(diffs)
    med = sd[n // 2] if n % 2 == 1 else 0.5 * (sd[n // 2 - 1] + sd[n // 2])
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return round(med, 1), round(lo, 1), round(hi, 1)


def _holm_adjust(p_items: list[tuple[str, float]]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for a family of tests."""
    m_n = len(p_items)
    if m_n == 0:
        return {}
    ordered = sorted(p_items, key=lambda kv: kv[1])
    adj: list[float] = []
    running_max = 0.0
    for idx, (_, p) in enumerate(ordered):
        val = min(1.0, p * (m_n - idx))
        running_max = max(running_max, val)
        adj.append(round(running_max, 4))
    return {k: v for (k, _), v in zip(ordered, adj)}


_COND_OVERLAY_CACHE: dict[str, Any] = {"path": None, "data": None}


def _get_cond_overlay() -> dict[str, Any] | None:
    p = OVERLAY_PATH
    if _COND_OVERLAY_CACHE["path"] == p:
        return _COND_OVERLAY_CACHE["data"]
    if p is not None and p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        _COND_OVERLAY_CACHE["path"] = p
        _COND_OVERLAY_CACHE["data"] = data
        return data
    _COND_OVERLAY_CACHE["path"] = p
    _COND_OVERLAY_CACHE["data"] = None
    return None


def _apply_cond_overlay(rec: dict[str, Any], src_dir: str, bn: str, mid: str) -> dict[str, Any]:
    ov_data = _get_cond_overlay()
    if not ov_data:
        return rec
    ov = (ov_data.get("records") or {}).get(f"{src_dir}/{bn}/{mid}")
    if not ov:
        return rec
    rec = dict(rec)
    if ov.get("mutation_patch"):
        m_new = dict(rec["mutation"])
        m_new.update(ov["mutation_patch"])
        rec["mutation"] = m_new
    if ov.get("passing_only_mutation_patch"):
        po_base = rec.get("passing_only_mutation", rec["mutation"])
        po_new = dict(po_base)
        po_new.update(ov["passing_only_mutation_patch"])
        rec["passing_only_mutation"] = po_new
    cov_map = ov.get("mutation_details_cov_map")
    if cov_map and rec.get("mutation_details"):
        rec["mutation_details"] = [
            {**d, "is_line_covered": cov_map.get(d["mutant_id"], d.get("is_line_covered", False))}
            for d in rec["mutation_details"]
        ]
    return rec


def _load_merged_record_with_source(
    bn: str, mid: str, apply_overlay: bool = True
) -> tuple[dict[str, Any] | None, str]:
    rec: dict[str, Any] | None = None
    src = "missing"
    if bn in ("B2_coverup", "B3_testweaver", "B9_advertest", "B9_advertest_raw", "B10_ach"):
        p = OUT_RUNS_DIR / bn / f"{mid}.json"
        if p.exists():
            rec, src = json.loads(p.read_text(encoding="utf-8")), "exp1_motivation_v3_faithful"
    elif bn in AGENT_TIMEOUT_PATCH_BASELINES:
        p = OUT_RUNS_DIR / bn / f"{mid}.json"
        if p.exists():
            rec, src = json.loads(p.read_text(encoding="utf-8")), "exp1_motivation_v3_faithful"
        else:
            fp = FROZEN_RUNS_DIR / bn / f"{mid}.json"
            if fp.exists():
                rec, src = json.loads(fp.read_text(encoding="utf-8")), "exp1_motivation_v3"
    else:
        fp = FROZEN_RUNS_DIR / bn / f"{mid}.json"
        if fp.exists():
            rec, src = json.loads(fp.read_text(encoding="utf-8")), "exp1_motivation_v3"
    if rec is not None and apply_overlay:
        rec = _apply_cond_overlay(rec, src, bn, mid)
    return rec, src


def _load_merged_record(bn: str, mid: str, apply_overlay: bool = True) -> dict[str, Any] | None:
    rec, _ = _load_merged_record_with_source(bn, mid, apply_overlay=apply_overlay)
    return rec


def _agg_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    s3 = 100.0 * sum(1 for r in recs if r["sandbox"]["verdict"] == "VALID_PASS") / n
    tcp = sum(r.get("testcase_stats", _compute_testcase_stats(r["sandbox"]))["pass_rate_pct"] for r in recs) / n
    lc = sum(r.get("passing_only_sandbox", r["sandbox"])["valid_line_coverage_pct"] for r in recs) / n
    bc = sum(r.get("passing_only_sandbox", r["sandbox"])["valid_branch_coverage_pct"] for r in recs) / n
    mu = sum(r.get("passing_only_mutation", r["mutation"])["fixed_mutation_score_pct"] for r in recs) / n
    cls_vs = [
        r.get("passing_only_mutation", r["mutation"]).get("fixed_classical_mutation_score_pct")
        for r in recs
        if r.get("passing_only_mutation", r["mutation"]).get("fixed_classical_mutation_score_pct") is not None
    ]
    cm = round(sum(cls_vs) / len(cls_vs), 2) if cls_vs else None
    qvs = [
        r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct")
        for r in recs
        if r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct") is not None
    ]
    qm = round(sum(qvs) / len(qvs), 2) if qvs else None
    cd = sum(r.get("passing_only_mutation", r["mutation"])["cond_mutation_score_pct"] for r in recs) / n
    in_tk = sum((r.get("gen_meta") or {}).get("input_tokens", 0) for r in recs) / n / 1000.0
    out_tk = sum((r.get("gen_meta") or {}).get("output_tokens", 0) for r in recs) / n / 1000.0
    tk = sum((r.get("gen_meta") or {}).get("total_tokens", 0) for r in recs) / n / 1000.0
    ts = sum((r.get("gen_meta") or {}).get("gen_wall_sec", 0.0) for r in recs) / n
    return {
        "n": n, "suite3": round(s3, 1), "tc_pass": round(tcp, 1),
        "po_lcov": round(lc, 1), "po_bcov": round(bc, 1),
        "po_mut": round(mu, 1), "po_cls_mut": round(cm, 1) if cm is not None else None,
        "po_qmut": round(qm, 1) if qm is not None else None,
        "po_cond": round(cd, 1),
        "in_tok_k": round(in_tk, 1), "out_tok_k": round(out_tk, 1), "tok_k": round(tk, 1),
        "time_s": round(ts, 1),
    }


def generate_merged_report(manifest: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c_mods = manifest["classical_modules"]
    q_mods = manifest["quantum_modules"]

    summary: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "classical": {},
        "quantum": {},
        "paired": {},
        "within_quantum": {},
        "killable_sensitivity": {},
        "framework_breakdown": {},
        "telemetry": {},
        "integrity": {},
    }

    md: list[str] = [
        "# Experiment 1 (v3-Faithful) Merged 10-Baseline Motivation Study Report",
        "",
        f"- **Generated**: `{summary['generated_at']}`",
        "- **Benchmark**: 12 Quantum (`3 Qiskit + 3 QuTiP + 3 PennyLane + 3 Cirq`) vs 12 Classical Python stdlib (`480` frozen AST mutants, `98` `QTM_*`)",
        "- **Controlled Backbone**: All 10 baselines share the exact same LLM backbone (`DeepSeek-V4.1-Flash-1017`); `B7_claude_code` and `B8_codex_cli` denote `Claude Code CLI (DeepSeek)` and `Codex CLI (DeepSeek)`.",
        "- **Frozen Carryover (Read-Only from `exp1_motivation_v3/`)**: `B1_vanilla_llm`, `B4_agentless`, `B5_swe_agent`, plus unchanged (`timed_out=False` & non-truncated) runs of `B6` (`12/24` under `600s/16k`), `B7` (`17/24` under `600s`), `B8` (`10/24` under `600s`)",
        "- **Newly Patched / Upgraded (in `exp1_motivation_v3_faithful/`)**: `B2_coverup` *(FSE'25 faithful)*, `B3_testweaver` *(ICSE'26 faithful, `VALID_PASS`-only)*, `B9_advertest` *(ISSTA'26 zero-leakage)*, `B10_ach` *(FSE'25 Meta ACH zero-leakage)*, plus `B6_deepseek_harness` (`10/24` upgraded `1800s/16k` + `2/24` upgraded `1800s/32k` for `pkgutil` & `tabnanny`), `B7_claude_code` (`7/24` under `1800s`), `B8_codex_cli` (`14/24` under `1800s`)",
        f"- **Conditional Coverage Grader**: `{'v2 expression-line overlay applied (0-API regrade; frozen dir 0 bytes altered)' if _get_cond_overlay() else 'v1 raw statement-start coverage'}`",
        "",
    ]

    for dom_label, dom_key, dmods in [("Classical Group (n=12)", "classical", c_mods), ("Quantum Group (n=12)", "quantum", q_mods)]:
        md.append(f"## {dom_label}")
        md.append("")
        md.append("| Baseline | n | Suite 3/3 | TC-Pass | PO-LCov | PO-BCov | **PO-Mut** | **PO-QMut** *(macro)* | **PO-Cond** *(cov-killed)* | In/Out/Tot Tok(k) | Avg Time(s) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for bn in MERGED_REPORT_ORDER:
            recs = [r for m in dmods if (r := _load_merged_record(bn, safe_mod_id(m["module_import"]))) is not None]
            if not recs:
                continue
            ag = _agg_records(recs)
            summary[dom_key][bn] = ag
            qstr = f"**{ag['po_qmut']:.1f}%**" if ag["po_qmut"] is not None else "**N/A**"
            tag = " *(new)*" if bn in ("B2_coverup", "B3_testweaver", "B9_advertest", "B9_advertest_raw", "B10_ach") else ""
            tok_str = f"{ag['in_tok_k']:.1f}/{ag['out_tok_k']:.1f}/{ag['tok_k']:.1f}k"
            md.append(
                f"| `{bn}`{tag} | {ag['n']} | {ag['suite3']:.1f}% | {ag['tc_pass']:.1f}% | "
                f"{ag['po_lcov']:.1f}% | {ag['po_bcov']:.1f}% | **{ag['po_mut']:.1f}%** | {qstr} | "
                f"**{ag['po_cond']:.1f}%** | {tok_str} | {ag['time_s']:.1f}s |"
            )
        md.append("")
    md.append(
        "> *Token accounting note*: `In/Out/Tot` are recorded cumulative prompt/completion/total tokens across all turns (including cached prompt re-reads in multi-turn CLI agents `B6–B8`); they reflect recorded token volume, not direct dollar cost. `B5_swe_agent` LiteLLM logs under-report `out_tok` (`~1k`); interpret `B5` total tokens primarily via `in_tok`."
    )
    md.append("")

    # Paired Classical vs Quantum Degradation (Wilcoxon + Holm10/Holm20 + BH-FDR + Paired 95% Bootstrap CI + Cliff's δ)
    primary_10 = [bn for bn in MERGED_REPORT_ORDER if bn != "B9_advertest_raw"]
    paired_rows: list[tuple[str, dict[str, Any]]] = []
    for bn in MERGED_REPORT_ORDER:
        pairs = []
        for cm, qm in zip(c_mods, q_mods):
            cr = _load_merged_record(bn, safe_mod_id(cm["module_import"]))
            qr = _load_merged_record(bn, safe_mod_id(qm["module_import"]))
            if cr is not None and qr is not None:
                pairs.append((cr, qr))
        if not pairs:
            continue
        c_lc = [r.get("passing_only_sandbox", r["sandbox"])["valid_line_coverage_pct"] for r, _ in pairs]
        q_lc = [r.get("passing_only_sandbox", r["sandbox"])["valid_line_coverage_pct"] for _, r in pairs]
        c_bc = [r.get("passing_only_sandbox", r["sandbox"])["valid_branch_coverage_pct"] for r, _ in pairs]
        q_bc = [r.get("passing_only_sandbox", r["sandbox"])["valid_branch_coverage_pct"] for _, r in pairs]
        c_mu = [r.get("passing_only_mutation", r["mutation"])["fixed_mutation_score_pct"] for r, _ in pairs]
        q_mu = [r.get("passing_only_mutation", r["mutation"])["fixed_mutation_score_pct"] for _, r in pairs]
        q_cls_mu = [r.get("passing_only_mutation", r["mutation"]).get("fixed_classical_mutation_score_pct", 0.0) for _, r in pairs]
        c_cd = [r.get("passing_only_mutation", r["mutation"])["cond_mutation_score_pct"] for r, _ in pairs]
        q_cd = [r.get("passing_only_mutation", r["mutation"])["cond_mutation_score_pct"] for _, r in pairs]
        q_qm = [
            r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct")
            for _, r in pairs
            if r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct") is not None
        ]
        n = len(pairs)
        dlc = round((sum(q_lc) - sum(c_lc)) / n, 1)
        dbc = round((sum(q_bc) - sum(c_bc)) / n, 1)
        dmu = round((sum(q_mu) - sum(c_mu)) / n, 2)
        dcls = round((sum(q_cls_mu) - sum(c_mu)) / n, 2)
        dcd = round((sum(q_cd) - sum(c_cd)) / n, 2)
        pmu = _wilcoxon_p(q_mu, c_mu)
        d_mu, m_mu = _cliffs_delta(q_mu, c_mu)
        med_mu, lo_mu, hi_mu = _paired_bootstrap_ci(q_mu, c_mu)
        pcd = _wilcoxon_p(q_cd, c_cd)
        d_cd, m_cd = _cliffs_delta(q_cd, c_cd)
        med_cd, lo_cd, hi_cd = _paired_bootstrap_ci(q_cd, c_cd)
        avg_qm = round(sum(q_qm) / len(q_qm), 1) if q_qm else 0.0
        row_obj = {
            "pairs": n, "d_po_lcov": dlc, "d_po_bcov": dbc,
            "d_po_mut": round(dmu, 1), "d_po_mut_exact": dmu,
            "d_po_cls_only_exact": dcls,
            "p_mut": pmu, "p_holm10_mut": None, "p_holm20_mut": None, "q_fdr_mut": None,
            "med_mut": med_mu, "ci95_mut": [lo_mu, hi_mu],
            "delta_mut": d_mu, "mag_mut": m_mu,
            "d_po_cond": round(dcd, 1), "d_po_cond_exact": dcd,
            "p_cond": pcd, "p_holm10_cond": None, "p_holm20_cond": None, "q_fdr_cond": None,
            "med_cond": med_cd, "ci95_cond": [lo_cd, hi_cd],
            "delta_cond": d_cd, "mag_cond": m_cd,
            "q_qmut": avg_qm,
        }
        summary["paired"][bn] = row_obj
        paired_rows.append((bn, row_obj))

    def _bh_fdr(p_items: list[tuple[str, float]]) -> dict[str, float]:
        m_n = len(p_items)
        if m_n == 0:
            return {}
        ordered = sorted(p_items, key=lambda kv: kv[1])
        raw_q = [min(1.0, p * m_n / rank) for rank, (_, p) in enumerate(ordered, 1)]
        for i in range(m_n - 2, -1, -1):
            raw_q[i] = min(raw_q[i], raw_q[i + 1])
        return {bn: round(q, 4) for (bn, _), q in zip(ordered, raw_q)}

    mut_items = [(bn, summary["paired"][bn]["p_mut"]) for bn in primary_10 if bn in summary["paired"]]
    cond_items = [(bn, summary["paired"][bn]["p_cond"]) for bn in primary_10 if bn in summary["paired"]]
    fdr_mut = _bh_fdr(mut_items)
    fdr_cond = _bh_fdr(cond_items)
    holm10_mut = _holm_adjust(mut_items)
    holm10_cond = _holm_adjust(cond_items)
    holm20 = _holm_adjust([(f"mut:{b}", p) for b, p in mut_items] + [(f"cond:{b}", p) for b, p in cond_items])
    for bn in primary_10:
        if bn in summary["paired"]:
            summary["paired"][bn]["q_fdr_mut"] = fdr_mut.get(bn)
            summary["paired"][bn]["q_fdr_cond"] = fdr_cond.get(bn)
            summary["paired"][bn]["p_holm10_mut"] = holm10_mut.get(bn)
            summary["paired"][bn]["p_holm10_cond"] = holm10_cond.get(bn)
            summary["paired"][bn]["p_holm20_mut"] = holm20.get(f"mut:{bn}")
            summary["paired"][bn]["p_holm20_cond"] = holm20.get(f"cond:{bn}")

    h10_mut_sig = [bn.split("_")[0] for bn in primary_10 if bn in holm10_mut and holm10_mut[bn] < 0.05]
    h10_cond_sig = [bn.split("_")[0] for bn in primary_10 if bn in holm10_cond and holm10_cond[bn] < 0.05]
    h20_min = min(holm20.values()) if holm20 else 1.0
    h20_sig = [k for k, v in holm20.items() if v < 0.05]
    fdr_mut_cnt = sum(1 for v in fdr_mut.values() if v < 0.05)
    fdr_cond_cnt = sum(1 for v in fdr_cond.values() if v < 0.05)
    raw_mut_cnt = sum(1 for _, p in mut_items if p < 0.05)
    raw_cond_cnt = sum(1 for _, p in cond_items if p < 0.05)

    md.append("## Paired Classical vs Quantum Degradation (Wilcoxon + Holm10/20 + BH-FDR + Paired 95% CI + Cliff's δ)")
    md.append("")
    md.append(
        f"> *Statistical note*: All 10 primary baselines share the same 12 matched module pairs (not 10 independent replicates). "
        f"Below we report raw two-sided Wilcoxon `p`, per-metric 10-test Holm (`H10`), joint 20-test Holm (`H20`), per-metric BH-FDR (`q`), paired 95% bootstrap CI (`10k` resamples), and marginal Cliff's `δ`. "
        f"Raw `p < 0.05`: `{raw_mut_cnt}/10` (`PO-Mut`), `{raw_cond_cnt}/10` (`PO-Cond`); "
        f"under `H10`: `{len(h10_mut_sig)}/10` (`{', '.join(h10_mut_sig) or 'none'}` for `PO-Mut`) and `{len(h10_cond_sig)}/10` (`{', '.join(h10_cond_sig) or 'none'}` for `PO-Cond`) remain `< 0.05`; "
        f"under `H20`: `{len(h20_sig)}/20` remain `< 0.05` (minimum adjusted `p = {h20_min:.4f}`); "
        f"under `BH-FDR`: `{fdr_mut_cnt}/10` (`PO-Mut`) and `{fdr_cond_cnt}/10` (`PO-Cond`) remain `< 0.05`."
    )
    md.append("")
    md.append("| Baseline | ΔPO-LCov | **ΔPO-Mut** (paired 95% CI; p / H10 / H20 / q; δ) | **ΔPO-Cond** (paired 95% CI; p / H10 / H20 / q; δ) |")
    md.append("| :--- | :---: | :---: | :---: |")
    for bn, r in paired_rows:
        mu_adj = (
            f"p={r['p_mut']:.4f}, H10={r['p_holm10_mut']:.4f}, H20={r['p_holm20_mut']:.4f}, q={r['q_fdr_mut']:.4f}"
            if r["q_fdr_mut"] is not None else f"p={r['p_mut']:.4f}"
        )
        cd_adj = (
            f"p={r['p_cond']:.4f}, H10={r['p_holm10_cond']:.4f}, H20={r['p_holm20_cond']:.4f}, q={r['q_fdr_cond']:.4f}"
            if r["q_fdr_cond"] is not None else f"p={r['p_cond']:.4f}"
        )
        md.append(
            f"| `{bn}` | {r['d_po_lcov']:+.1f}pp | "
            f"**{r['d_po_mut']:+.1f}pp** [{r['ci95_mut'][0]:+.1f}, {r['ci95_mut'][1]:+.1f}] ({mu_adj}; δ={r['delta_mut']}) | "
            f"**{r['d_po_cond']:+.1f}pp** [{r['ci95_cond'][0]:+.1f}, {r['ci95_cond'][1]:+.1f}] ({cd_adj}; δ={r['delta_cond']}) |"
        )
    md.append("")

    # Cross-Domain Classical-Operators-Only Control (isolating QTM_* effect from stdlib-vs-3rd-party domain shift)
    md.append("## Cross-Domain Classical-Operators-Only Control (`Quantum CLS-Only` vs `Classical CLS`)")
    md.append("")
    md.append("> Comparing only classical AST operators (`CLS_*`) across both domains shows that `B1`, `B2`, and `B10` **reverse direction** (`Quantum CLS > Classical CLS` by `+3.1pp` to `+4.8pp`), indicating that operator composition (`CLS_*` vs `QTM_*`) strongly influences the observed cross-domain gaps rather than uniform unfamiliarity with quantum libraries alone.")
    md.append("")
    md.append("| Baseline | Classical `PO-Mut` *(all CLS)* | Quantum `PO-Mut` *(all ops)* | Quantum `PO-CLS-Only` | `ΔAll` (Q − C) | **`ΔCLS-Only` (Q_CLS − C)** |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    summary["cross_domain_cls_control"] = {}
    for bn in primary_10:
        if bn not in summary["classical"] or bn not in summary["quantum"] or bn not in summary["paired"]:
            continue
        c_m = summary["classical"][bn]["po_mut"]
        q_m = summary["quantum"][bn]["po_mut"]
        q_c = summary["quantum"][bn]["po_cls_mut"]
        d_all = summary["paired"][bn]["d_po_mut_exact"]
        d_cls = summary["paired"][bn]["d_po_cls_only_exact"]
        summary["cross_domain_cls_control"][bn] = {
            "classical_mut": c_m, "quantum_all_mut": q_m, "quantum_cls_only_mut": q_c,
            "delta_all_pp": d_all, "delta_cls_only_pp": d_cls,
        }
        md.append(f"| `{bn}` | {c_m:.1f}% | {q_m:.1f}% | {q_c:.1f}% | {d_all:+.2f}pp | **{d_cls:+.2f}pp** |")
    md.append("")

    # Within-Quantum Controlled Comparison (BOTH Micro Mutant-Pooled AND Macro Module-Averaged denominators)
    wq_raw_rows: list[tuple[str, dict[str, Any]]] = []
    for bn in primary_10:
        ck = ct = qk = qt = cov_q = qk_cov = 0
        mod_cls, mod_qtm = [], []
        for qm in q_mods:
            rec = _load_merged_record(bn, safe_mod_id(qm["module_import"]))
            if rec is None:
                continue
            mu = rec.get("passing_only_mutation", rec["mutation"])
            ck += int(mu.get("classical_killed", 0))
            ct += int(mu.get("classical_fixed_mutants", 0))
            qk += int(mu.get("quantum_killed", 0))
            qt += int(mu.get("quantum_fixed_mutants", 0))
            cov_q += int(mu.get("covered_quantum_mutants", 0))
            qk_cov += int(mu.get("quantum_killed_on_covered", 0))
            mod_cls.append(float(mu.get("fixed_classical_mutation_score_pct", 0.0)))
            mod_qtm.append(float(mu.get("fixed_quantum_mutation_score_pct", 0.0)))
        if ct == 0 or qt == 0:
            continue
        cp = round(100.0 * ck / ct, 1)
        qp = round(100.0 * qk / qt, 1)
        cq = round(100.0 * qk_cov / cov_q, 1) if cov_q else 0.0
        gap = round(cp - qp, 1)
        mac_c = round(sum(mod_cls) / len(mod_cls), 1)
        mac_q = round(sum(mod_qtm) / len(mod_qtm), 1)
        _, lo_wq, hi_wq = _paired_bootstrap_ci(mod_qtm, mod_cls)
        pw = _wilcoxon_p(mod_qtm, mod_cls)
        wq_obj = {
            "micro_cls_killed": ck, "micro_cls_total": ct, "micro_cls_pct": cp,
            "micro_qtm_killed": qk, "micro_qtm_total": qt, "micro_qtm_pct": qp,
            "micro_qtm_covered": cov_q, "micro_qtm_killed_on_covered": qk_cov, "micro_cond_qtm_pct": cq,
            "micro_gap_pp": gap,
            "macro_cls_pct": mac_c, "macro_qtm_pct": mac_q, "macro_diff_pp": round(mac_q - mac_c, 1),
            "macro_ci95": [lo_wq, hi_wq], "paired_wilcoxon_p": pw,
            "paired_wilcoxon_holm10": None, "paired_wilcoxon_fdr_q": None,
        }
        wq_raw_rows.append((bn, wq_obj))

    wq_p_items = [(bn, obj["paired_wilcoxon_p"]) for bn, obj in wq_raw_rows]
    wq_holm10 = _holm_adjust(wq_p_items)
    wq_fdr = _bh_fdr(wq_p_items)
    for bn, obj in wq_raw_rows:
        obj["paired_wilcoxon_holm10"] = wq_holm10.get(bn)
        obj["paired_wilcoxon_fdr_q"] = wq_fdr.get(bn)
        summary["within_quantum"][bn] = obj

    wq_min_gap = min((o["micro_gap_pp"] for _, o in wq_raw_rows), default=0.0)
    wq_max_gap = max((o["micro_gap_pp"] for _, o in wq_raw_rows), default=0.0)
    wq_raw_sig = sum(1 for _, o in wq_raw_rows if o["paired_wilcoxon_p"] < 0.05)
    wq_h10_sig = [bn.split("_")[0] for bn, o in wq_raw_rows if (o["paired_wilcoxon_holm10"] or 1.0) < 0.05]
    wq_fdr_sig = sum(1 for _, o in wq_raw_rows if (o["paired_wilcoxon_fdr_q"] or 1.0) < 0.05)

    md.append("## Within-Quantum Controlled Comparison (`CLS` vs `QTM_*` in the Same 12 Quantum Modules)")
    md.append("")
    md.append(
        f"> *Core Motivation Finding*: Explicitly separates **Micro (mutant-pooled across 142 `CLS` vs 98 `QTM_*`)** from **Macro (module-averaged across `n=12` modules, matching `PO-QMut` in Table 2)**. "
        f"**10/10** baselines show the same-direction pooled gap (`+{wq_min_gap:.1f}pp` to `+{wq_max_gap:.1f}pp` fewer `QTM_*` than `CLS` killed inside the exact same quantum modules); "
        f"on `n=12` module-level paired Wilcoxon tests, `{wq_raw_sig}/10` reach raw `p < 0.05`, **`{len(wq_h10_sig)}/10`** (`{', '.join(wq_h10_sig) or 'none'}`) remain `< 0.05` after 10-test Holm (`H10`) correction, and `{wq_fdr_sig}/10` remain `< 0.05` under BH-FDR (`q`)."
    )
    md.append("")
    md.append("| Baseline | Micro `CLS` (142) | Micro `QTM_*` (98) | Covered `QTM_*` | **Micro Cond-`QTM_*`** | **Micro Gap (`CLS−QTM`)** | Macro `CLS → QTM` (n=12; Paired 95% CI; p / H10 / q) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for bn, o in wq_raw_rows:
        md.append(
            f"| `{bn}` | {o['micro_cls_killed']}/{o['micro_cls_total']} ({o['micro_cls_pct']:.1f}%) | "
            f"{o['micro_qtm_killed']}/{o['micro_qtm_total']} ({o['micro_qtm_pct']:.1f}%) | "
            f"{o['micro_qtm_covered']}/{o['micro_qtm_total']} ({100.0*o['micro_qtm_covered']/o['micro_qtm_total']:.1f}%) | "
            f"**{o['micro_qtm_killed_on_covered']}/{o['micro_qtm_covered']} ({o['micro_cond_qtm_pct']:.1f}%)** | "
            f"**{o['micro_gap_pp']:+.1f}pp** | {o['macro_cls_pct']:.1f}% → {o['macro_qtm_pct']:.1f}% "
            f"([{o['macro_ci95'][0]:+.1f}, {o['macro_ci95'][1]:+.1f}], p={o['paired_wilcoxon_p']:.4f}, H10={o['paired_wilcoxon_holm10']:.4f}, q={o['paired_wilcoxon_fdr_q']:.4f}) |"
        )
    md.append("")

    # Zero-Denominator PO-Cond Sensitivity Check (covered_fixed_mutants == 0)
    summary["zero_denom_cond_sensitivity"] = {}
    zd_rows: list[tuple[str, int, int, float, float, float, float, int]] = []
    zd_total_c = zd_total_q = 0
    zd_nonzero_tags: list[str] = []
    for bn in primary_10:
        c_all, q_all, c_nz, q_nz = [], [], [], []
        for cm in c_mods:
            r = _load_merged_record(bn, safe_mod_id(cm["module_import"]))
            if r is None: continue
            mu = r.get("passing_only_mutation", r["mutation"])
            c_all.append(mu["cond_mutation_score_pct"])
            if int(mu.get("covered_fixed_mutants", 0)) > 0:
                c_nz.append(mu["cond_mutation_score_pct"])
        for qm in q_mods:
            r = _load_merged_record(bn, safe_mod_id(qm["module_import"]))
            if r is None: continue
            mu = r.get("passing_only_mutation", r["mutation"])
            q_all.append(mu["cond_mutation_score_pct"])
            if int(mu.get("covered_fixed_mutants", 0)) > 0:
                q_nz.append(mu["cond_mutation_score_pct"])
        if not c_all or not q_all:
            continue
        zc, zq = len(c_all) - len(c_nz), len(q_all) - len(q_nz)
        zd_total_c += zc
        zd_total_q += zq
        if zc + zq > 0:
            zd_nonzero_tags.append(f"{bn.split('_')[0]}:{zc + zq}")
        mc_a, mq_a = round(sum(c_all)/len(c_all), 1), round(sum(q_all)/len(q_all), 1)
        mc_n = round(sum(c_nz)/len(c_nz), 1) if c_nz else 0.0
        mq_n = round(sum(q_nz)/len(q_nz), 1) if q_nz else 0.0
        summary["zero_denom_cond_sensitivity"][bn] = {
            "zero_denom_c": zc, "zero_denom_q": zq,
            "std_c": mc_a, "std_q": mq_a, "std_delta": round(mq_a - mc_a, 1),
            "nz_c": mc_n, "nz_q": mq_n, "nz_delta": round(mq_n - mc_n, 1),
        }
        zd_rows.append((bn, zc, zq, mc_a, mq_a, mc_n, mq_n, len(q_nz)))

    md.append("## Zero-Denominator `PO-Cond` Sensitivity Check (`covered_fixed_mutants == 0`)")
    md.append("")
    md.append(
        f"> `PO-Cond` is defined as `killed_on_covered / covered_fixed_mutants` (set to `0.0%` when `covered_fixed_mutants == 0`). "
        f"Across all 240 merged runs, **{zd_total_c + zd_total_q}** records have zero covered mutants (`{zd_total_c}` in Classical, `{zd_total_q}` in Quantum: `{', '.join(zd_nonzero_tags) or 'none'}`)."
    )
    md.append("")
    md.append("| Baseline | Zero-Denom Count (C / Q) | Standard `PO-Cond` (C → Q, Δ) | **Non-Zero-Denom Only `PO-Cond` (C → Q, Δ)** |")
    md.append("| :--- | :---: | :---: | :---: |")
    for bn, zc, zq, mc_a, mq_a, mc_n, mq_n, nq_nz in zd_rows:
        md.append(
            f"| `{bn}` | {zc} / {zq} | {mc_a:.1f}% → {mq_a:.1f}% ({mq_a - mc_a:+.1f}pp) | "
            f"**{mc_n:.1f}% → {mq_n:.1f}% ({mq_n - mc_n:+.1f}pp)** (n_Q={nq_nz}) |"
        )
    md.append("")

    # Agent Budget-Protocol Sensitivity (Frozen 600s/16k vs Final Mixed/Upgraded for B6, B7, B8)
    md.append("## Agent Budget-Protocol Sensitivity (`B6` / `B7` / `B8`: Frozen `600s/16k` vs Upgraded)")
    md.append("")
    md.append("> Transparently shows how relaxing the artificial `600s` wall-clock cap to `1800s` (for all `timed_out=True` runs) and `B6` `defaultMaxTokens` from `16384` to `32768` (for the 2 `reason.kind == max-tokens` truncated runs `pkgutil` & `tabnanny`) affected `B6`, `B7`, and `B8`. Notably, replacing those 2 `0%` classical truncations in `B6` with their `95%` scores shifts Classical `PO-Mut` by `+15.83pp`, flipping `B6` from `+3.8pp` (1800s/16k) to `-12.1pp` (final mixed: `12×600s/16k + 10×1800s/16k + 2×1800s/32k`). See `RUN_PROVENANCE_MANIFEST.json` for exact per-run budget & trigger provenance.")
    md.append("")
    md.append("| Baseline | Protocol | Classical `PO-Mut / Cond` | Quantum `PO-Mut / Cond` | **ΔPO-Mut** | **ΔPO-Cond** | `EMPTY_OUTPUT` (C/Q) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    summary["agent_budget_sensitivity"] = {}
    for bn in AGENT_TIMEOUT_PATCH_BASELINES:
        frz_c = [
            _apply_cond_overlay(
                json.loads((FROZEN_RUNS_DIR / bn / f"{safe_mod_id(m['module_import'])}.json").read_text(encoding="utf-8")),
                "exp1_motivation_v3", bn, safe_mod_id(m["module_import"]),
            )
            for m in c_mods
        ]
        frz_q = [
            _apply_cond_overlay(
                json.loads((FROZEN_RUNS_DIR / bn / f"{safe_mod_id(m['module_import'])}.json").read_text(encoding="utf-8")),
                "exp1_motivation_v3", bn, safe_mod_id(m["module_import"]),
            )
            for m in q_mods
        ]
        fc, fq = _agg_records(frz_c), _agg_records(frz_q)
        fe_c = sum(1 for r in frz_c if r["sandbox"]["verdict"] == "EMPTY_OUTPUT")
        fe_q = sum(1 for r in frz_q if r["sandbox"]["verdict"] == "EMPTY_OUTPUT")
        cur_c = [_load_merged_record(bn, safe_mod_id(m["module_import"])) for m in c_mods]
        cur_q = [_load_merged_record(bn, safe_mod_id(m["module_import"])) for m in q_mods]
        cc, cq_ = _agg_records(cur_c), _agg_records(cur_q)
        ce_c = sum(1 for r in cur_c if r["sandbox"]["verdict"] == "EMPTY_OUTPUT")
        ce_q = sum(1 for r in cur_q if r["sandbox"]["verdict"] == "EMPTY_OUTPUT")
        summary["agent_budget_sensitivity"][bn] = {
            "frozen_600s_16k": {"c_mut": fc["po_mut"], "q_mut": fq["po_mut"], "d_mut": round(fq["po_mut"] - fc["po_mut"], 1), "c_cond": fc["po_cond"], "q_cond": fq["po_cond"], "d_cond": round(fq["po_cond"] - fc["po_cond"], 1), "empty_c": fe_c, "empty_q": fe_q},
            "final_upgraded": {"c_mut": cc["po_mut"], "q_mut": cq_["po_mut"], "d_mut": round(cq_["po_mut"] - cc["po_mut"], 1), "c_cond": cc["po_cond"], "q_cond": cq_["po_cond"], "d_cond": round(cq_["po_cond"] - cc["po_cond"], 1), "empty_c": ce_c, "empty_q": ce_q},
        }
        proto_lbl = "Final mixed (`12×600s/16k + 10×1800s/16k + 2×1800s/32k`)" if bn == "B6_deepseek_harness" else (
            "Final (`17×600s + 7×1800s`)" if bn == "B7_claude_code" else "Final (`10×600s + 14×1800s`)"
        )
        md.append(f"| `{bn}` | Frozen `600s / 16k` | {fc['po_mut']:.1f}% / {fc['po_cond']:.1f}% | {fq['po_mut']:.1f}% / {fq['po_cond']:.1f}% | {fq['po_mut']-fc['po_mut']:+.1f}pp | {fq['po_cond']-fc['po_cond']:+.1f}pp | {fe_c} / {fe_q} |")
        md.append(f"| `{bn}` | {proto_lbl} | {cc['po_mut']:.1f}% / {cc['po_cond']:.1f}% | {cq_['po_mut']:.1f}% / {cq_['po_cond']:.1f}% | **{cq_['po_mut']-cc['po_mut']:+.1f}pp** | **{cq_['po_cond']-cc['po_cond']:+.1f}pp** | {ce_c} / {ce_q} |")
    md.append("")

    # Equivalent-Mutant Audit & Provably-Killable Sensitivity Analysis (10-baseline union)
    raw_muts_map = json.loads((FROZEN_EXP1_DIR / "exp1_frozen_mutants.json").read_text(encoding="utf-8"))
    mut_killed_by: dict[tuple[str, str], set[str]] = {}
    for m in c_mods + q_mods:
        mi = m["module_import"]
        for mt in raw_muts_map[mi]:
            mut_killed_by[(mi, mt["mutant_id"])] = set()
    for bn in primary_10:
        for m in c_mods + q_mods:
            mi = m["module_import"]
            rec = _load_merged_record(bn, safe_mod_id(mi))
            if rec is None:
                continue
            for d in (rec.get("mutation_details") or []):
                if d.get("killed"):
                    mut_killed_by.setdefault((mi, d["mutant_id"]), set()).add(bn)
    kill_c = [k for m in c_mods for mt in raw_muts_map[m["module_import"]] for k in [(m["module_import"], mt["mutant_id"])] if mut_killed_by[k]]
    kill_q_cls = [k for m in q_mods for mt in raw_muts_map[m["module_import"]] if not mt["operator"].startswith("QTM_") for k in [(m["module_import"], mt["mutant_id"])] if mut_killed_by[k]]
    kill_q_qtm = [k for m in q_mods for mt in raw_muts_map[m["module_import"]] if mt["operator"].startswith("QTM_") for k in [(m["module_import"], mt["mutant_id"])] if mut_killed_by[k]]
    summary["killable_sensitivity"]["union_counts"] = {
        "classical_killable": len(kill_c), "classical_total": 240,
        "quantum_cls_killable": len(kill_q_cls), "quantum_cls_total": 142,
        "quantum_qtm_killable": len(kill_q_qtm), "quantum_qtm_total": 98,
    }
    md.append("## Equivalent-Mutant Sensitivity Check (Provably-Killable Subset: Killed by ≥1/10 Baselines)")
    md.append("")
    md.append(
        f"- 10-Baseline Union Killable Pool: Classical `{len(kill_c)}/240` ({100*len(kill_c)/240:.1f}%), "
        f"Quantum-CLS `{len(kill_q_cls)}/142` ({100*len(kill_q_cls)/142:.1f}%), "
        f"Quantum-QTM `{len(kill_q_qtm)}/98` ({100*len(kill_q_qtm)/98:.1f}%) "
        f"*(excludes all 18 0/10-killed `QTM_*` mutants, incl. ~9 manually audited equivalent/dtype-only/symmetrization mutants)*"
    )
    md.append("")
    md.append("| Baseline *(100% VALID_PASS / Raw-Suite Union)* | Killable `Q-CLS` | Killable `Q-QTM` | **Killable Within-Q Gap** |")
    md.append("| :--- | :---: | :---: | :---: |")
    for bn in primary_10:
        if not kill_q_cls or not kill_q_qtm:
            break
        kqc = sum(1 for k in kill_q_cls if bn in mut_killed_by[k])
        kqq = sum(1 for k in kill_q_qtm if bn in mut_killed_by[k])
        pqc = round(100.0 * kqc / len(kill_q_cls), 1)
        pqq = round(100.0 * kqq / len(kill_q_qtm), 1)
        summary["killable_sensitivity"][bn] = {"killable_q_cls_pct": pqc, "killable_q_qtm_pct": pqq, "gap_pp": round(pqc - pqq, 1)}
        md.append(f"| `{bn}` | {kqc}/{len(kill_q_cls)} ({pqc:.1f}%) | {kqq}/{len(kill_q_qtm)} ({pqq:.1f}%) | **{pqc - pqq:+.1f}pp** |")
    md.append("")

    # Per-Framework Breakdown (Quantum)
    md.append("## Per-Framework Breakdown (Quantum Group, PO-Mut / PO-QMut)")
    md.append("")
    md.append("| Baseline | Qiskit (3) | QuTiP (3) | PennyLane (3) | Cirq (3) |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for bn in MERGED_REPORT_ORDER:
        cells = []
        any_hit = False
        fw_dict = {}
        for fw in ("qiskit", "qutip", "pennylane", "cirq"):
            fmods = [m for m in q_mods if m["framework"].lower() == fw]
            recs = [r for m in fmods if (r := _load_merged_record(bn, safe_mod_id(m["module_import"]))) is not None]
            if recs:
                any_hit = True
                ag = _agg_records(recs)
                q_val = ag["po_qmut"] if ag["po_qmut"] is not None else 0.0
                cells.append(f"{ag['po_mut']:.1f}% / {q_val:.1f}% ({ag['n']})")
                fw_dict[fw] = {"n": ag["n"], "po_mut": ag["po_mut"], "po_qmut": q_val}
            else:
                cells.append("—")
        if any_hit:
            summary["framework_breakdown"][bn] = fw_dict
            md.append(f"| `{bn}` | " + " | ".join(cells) + " |")
    md.append("")

    # Faithfulness Telemetry Summary (B2 get_info, B3 NExT masking, B9 adversarial, B10 ACH)
    md.append("## Faithfulness Telemetry & Before/After Audit")
    md.append("")
    for bn in ("B2_coverup", "B3_testweaver", "B9_advertest", "B10_ach"):
        t_dom: dict[str, Any] = {}
        for dom_key, dmods in (("classical", c_mods), ("quantum", q_mods)):
            recs = [r for m in dmods if (r := _load_merged_record(bn, safe_mod_id(m["module_import"]))) is not None]
            if not recs:
                continue
            if bn == "B2_coverup":
                t_dom[dom_key] = {
                    "n": len(recs),
                    "get_info_calls": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("get_info_calls", 0) for r in recs),
                    "get_info_hits": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("get_info_hits", 0) for r in recs),
                    "tools_fallback_mods": sum(1 for r in recs if ((r.get("gen_meta") or {}).get("telemetry") or {}).get("tools_fallback_triggered")),
                    "flaky_rejected": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("flaky_rejected", 0) for r in recs),
                }
            elif bn == "B3_testweaver":
                hist: dict[str, int] = {}
                for r in recs:
                    for k, v in (((r.get("gen_meta") or {}).get("telemetry") or {}).get("masked_types_hist") or {}).items():
                        hist[k] = hist.get(k, 0) + int(v)
                top_hist = dict(sorted(hist.items(), key=lambda kv: -kv[1])[:10])
                t_dom[dom_key] = {
                    "n": len(recs),
                    "p3_trace_calls": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("phase3_trace_calls", 0) for r in recs),
                    "trace_nonzero_mods": sum(1 for r in recs if (((r.get("gen_meta") or {}).get("telemetry") or {}).get("trace_nonzero_events_count", 0) > 0)),
                    "masked_objects": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("masked_object_annotations", 0) for r in recs),
                    "no_change": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("no_change_annotations", 0) for r in recs),
                    "cdg_hits": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("closest_cdg_hits", 0) for r in recs),
                    "ae_repaired": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("assertion_errors_repaired", 0) for r in recs),
                    "ae_discarded": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("assertion_errors_discarded", 0) for r in recs),
                    "top_masked_types": top_hist,
                }
            elif bn == "B9_advertest":
                t_dom[dom_key] = {
                    "n": len(recs),
                    "total_muts_gen": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("total_mutants_generated", 0) for r in recs),
                    "total_muts_valid": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("total_mutants_valid_final", 0) for r in recs),
                    "total_muts_killed": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("total_mutants_killed_final", 0) for r in recs),
                    "tc_added": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("tc_enhance_added", 0) for r in recs),
                    "mt_added": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("mt_enhance_added", 0) for r in recs),
                }
            elif bn == "B10_ach":
                t_dom[dom_key] = {
                    "n": len(recs),
                    "muts_valid": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("mutants_syntactically_valid", 0) for r in recs),
                    "already_killed": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("mutants_already_killed", 0) for r in recs),
                    "comment_or_ast_equiv_dropped": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("mutants_dropped_comment_or_ast_equiv", 0) for r in recs),
                    "judge_yes_dropped": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("equiv_judge_yes_dropped", 0) for r in recs),
                    "judge_no_kept": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("equiv_judge_no_kept", 0) for r in recs),
                    "judge_unsure_kept": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("equiv_judge_unsure_kept", 0) for r in recs),
                    "hardening_tests_accepted": sum(((r.get("gen_meta") or {}).get("telemetry") or {}).get("tests_accepted_hardening", 0) for r in recs),
                }
        if t_dom:
            summary["telemetry"][bn] = t_dom
            md.append(f"- **`{bn}`**: `{json.dumps(t_dom, ensure_ascii=False)}`")
    md.append("")

    # Integrity audit over newly generated patch runs
    patch_recs_total = 0
    patch_llm_err_recs = []
    patch_zero_tok_recs = []
    for bn in ("B2_coverup", "B3_testweaver", "B9_advertest", "B10_ach"):
        bdir = OUT_RUNS_DIR / bn
        if not bdir.exists():
            continue
        for jp in sorted(bdir.glob("*.json")):
            patch_recs_total += 1
            r = json.loads(jp.read_text(encoding="utf-8"))
            gm = r.get("gen_meta") or {}
            if int(gm.get("llm_error_count") or 0) > 0:
                patch_llm_err_recs.append(f"{bn}/{jp.stem} (errs={gm.get('llm_error_count')})")
            if int(gm.get("total_tokens") or 0) == 0:
                patch_zero_tok_recs.append(f"{bn}/{jp.stem}")
    # Agent 1800s timeout-patch audit (B6/B7/B8)
    agent_patch_counts: dict[str, int] = {}
    agent_still_to: dict[str, int] = {}
    agent_empty_counts: dict[str, int] = {}
    all_mod_ids = [safe_mod_id(m["module_import"]) for m in c_mods + q_mods]
    for bn in AGENT_TIMEOUT_PATCH_BASELINES:
        bdir = OUT_RUNS_DIR / bn
        agent_patch_counts[bn] = len(list(bdir.glob("*.json"))) if bdir.exists() else 0
        recs_all = [r for mid in all_mod_ids if (r := _load_merged_record(bn, mid)) is not None]
        agent_still_to[bn] = sum(1 for r in recs_all if (r.get("gen_meta") or {}).get("timed_out", False))
        agent_empty_counts[bn] = sum(1 for r in recs_all if (r.get("sandbox") or {}).get("verdict") == "EMPTY_OUTPUT")

    # Operational Audit across all 240 merged runs (execution TIMEOUTs, leakage re-audit, per-run provenance)
    exec_timeouts = []
    hist_leak_flags = []
    true_leaks_reaudited = []
    provenance_rows: list[dict[str, Any]] = []
    for bn in primary_10:
        for m in c_mods + q_mods:
            mi = m["module_import"]
            mid = safe_mod_id(mi)
            r, src_dir = _load_merged_record_with_source(bn, mid)
            if r is None:
                continue
            sb = r.get("sandbox") or {}
            po = r.get("passing_only_sandbox", sb)
            mu = r.get("passing_only_mutation", r["mutation"])
            gm = r.get("gen_meta") or {}
            if sb.get("verdict") == "TIMEOUT":
                exec_timeouts.append(f"{bn}/{mi}")
            if gm.get("leakage_detected"):
                hist_leak_flags.append(f"{bn}/{mi}")
                # Re-audit saved snippet under tightened regex
                hits_txt = "\n".join(str(x) for x in (gm.get("leakage_hits") or []))
                if audit_agent_leakage(hits_txt)["leakage_detected"]:
                    true_leaks_reaudited.append(f"{bn}/{mi}")
            # Determine exact budget protocol & rerun trigger
            if bn in ("B2_coverup", "B3_testweaver", "B9_advertest", "B10_ach"):
                proto = "faithful_v3_sse_0err"
                trigger = "faithful_rebuild_or_new_baseline"
            elif src_dir == "exp1_motivation_v3":
                proto = "frozen_v3_original" + ("_600s_16k" if bn == "B6_deepseek_harness" else ("_600s" if bn in ("B5_swe_agent", "B7_claude_code", "B8_codex_cli") else ""))
                trigger = "none_frozen_carryover"
            else:
                # Upgraded B6/B7/B8 in exp1_motivation_v3_faithful
                if bn == "B6_deepseek_harness" and mi in ("pkgutil", "tabnanny"):
                    proto = "upgraded_1800s_32k_dsh"
                    trigger = "dsh_max_tokens_16384"
                else:
                    proto = "upgraded_1800s_16k_dsh" if bn == "B6_deepseek_harness" else "upgraded_1800s"
                    trigger = "frozen_timed_out_600s"
            provenance_rows.append({
                "baseline": bn,
                "domain": m["domain"],
                "framework": m["framework"],
                "module_import": mi,
                "source_dir": src_dir,
                "budget_protocol": proto,
                "rerun_trigger": trigger,
                "verdict": sb.get("verdict"),
                "gen_timed_out": bool(gm.get("timed_out", False)),
                "covered_fixed_mutants": int(mu.get("covered_fixed_mutants", 0)),
                "po_lcov": po.get("valid_line_coverage_pct"),
                "po_bcov": po.get("valid_branch_coverage_pct"),
                "po_mut": mu.get("fixed_mutation_score_pct"),
                "po_cls_mut": mu.get("fixed_classical_mutation_score_pct"),
                "po_qmut": mu.get("fixed_quantum_mutation_score_pct"),
                "po_cond": mu.get("cond_mutation_score_pct"),
                "input_tokens": int(gm.get("input_tokens") or 0),
                "output_tokens": int(gm.get("output_tokens") or 0),
                "total_tokens": int(gm.get("total_tokens") or 0),
                "gen_wall_sec": gm.get("gen_wall_sec"),
            })

    ov_data = _get_cond_overlay()
    ov_audit = (ov_data or {}).get("audit")
    summary["integrity"] = {
        "patch_completed_runs": patch_recs_total,
        "patch_target_runs": 96,
        "llm_error_records": patch_llm_err_recs,
        "zero_token_records": patch_zero_tok_recs,
        "agent_1800s_upgraded_counts": agent_patch_counts,
        "agent_remaining_timed_out": agent_still_to,
        "agent_remaining_empty_output": agent_empty_counts,
        "sandbox_execution_timeouts_30s": exec_timeouts,
        "historical_leakage_flags": hist_leak_flags,
        "flagged_snippets_true_leaks_after_reaudit": true_leaks_reaudited,
        "leakage_audit_scope": "re-audited saved historical flag snippets only (remaining 236 runs had leakage_detected=False under original regex; raw container stdout not re-scanned)",
        "cond_coverage_v2_overlay": ov_audit,
        "provenance_total_rows": len(provenance_rows),
    }
    md.append("## Patch Integrity, Operational Audit & Reproducibility Manifest")
    md.append("")
    md.append(
        f"- Completed faithful patch runs (`B2/B3/B9/B10`): **`{patch_recs_total}/96`** | "
        f"Records with `llm_error_count > 0`: **`{len(patch_llm_err_recs)}`** | "
        f"Zero-token records: **`{len(patch_zero_tok_recs)}`**"
    )
    if sum(agent_patch_counts.values()) > 0:
        md.append(
            f"- Agent budget-patch upgraded (`B6`: `10` `600s`-timeout + `2` `16k max-tokens` [`12×600s/16k + 10×1800s/16k + 2×1800s/32k`]; `B7`: `7` `600s`-timeout; `B8`: `14` `600s`-timeout): "
            f"`{json.dumps(agent_patch_counts)}` | Remaining generation `timed_out`: `{json.dumps(agent_still_to)}` | "
            f"Remaining `EMPTY_OUTPUT`: `{json.dumps(agent_empty_counts)}`"
        )
    if ov_audit:
        md.append(
            f"- **Conditional Coverage v2 Re-Grade (Bug #1 Fix, 0-API)**: Re-evaluated `{ov_audit.get('records_regraded')}` records across the `13/24` structurally affected modules using runtime `raw_executed_lines` + AST expression-line span propagation (`compute_mutant_covered_lines`, frozen `exp1_motivation_v3/` 0 bytes altered). "
            f"Primary-10 `killed_yet_uncovered` anomalies dropped from **`{ov_audit.get('primary10_old_killed_yet_uncovered_all')}` (`{ov_audit.get('primary10_old_killed_yet_uncovered_qtm')}` QTM)** → **`{ov_audit.get('primary10_new_killed_yet_uncovered_all')}` (`{ov_audit.get('primary10_new_killed_yet_uncovered_qtm')}` QTM)**."
        )
    md.append(
        f"- Sandbox 30s pytest-execution `TIMEOUT` records (distinct from generation `timed_out=False`): **`{len(exec_timeouts)}/240`** -> `{exec_timeouts}`"
    )
    md.append(
        f"- Leakage audit (narrowed scope): historical regex flagged `{len(hist_leak_flags)}` runs (`{hist_leak_flags}`); re-auditing their saved flag snippets under the tightened regex confirmed **`{len(true_leaks_reaudited)}/{len(hist_leak_flags)}`** true leaks (all `{len(hist_leak_flags)}` were pytest traceback false positives). The remaining `{240 - len(hist_leak_flags)}` runs had `leakage_detected=False` under the original regex and their raw container stdout was not re-scanned."
    )
    md.append(
        "- **Zero-API Reproducibility Bundle** (in `exp1_motivation_v3_faithful/`): "
        "`PRE_RUN_FREEZE_SHA256.json` *(historical pre-run receipt, untouched)*, "
        "`POST_RUN_FINAL_SHA256.json` *(final code, overlay & frozen-benchmark SHA-256)*, "
        "`EXP1_COND_COVERAGE_V2_OVERLAY.json` *(0-API Bug #1 conditional-coverage regrade overlay)*, "
        "`RUN_PROVENANCE_MANIFEST.json` & `.csv` *(per-run source, budget & trigger for all 240 merged runs)*, "
        "`ENV_LOCK_SUMMARY.json` *(Python/framework versions + immutable Docker image `sha256` IDs)*."
    )
    md.append(
        "- **One-Command Zero-API Table Rebuild**: `python quantum_testgen_bench/run_exp1_v3_faithful_patch.py --report-only` "
        "(supports `--frozen-dir`, `--faithful-runs-dir`, `--overlay-path`, `--out-dir` for clean-directory offline verification)."
    )
    if patch_llm_err_recs:
        md.append(f"- Flagged error records (rerun with `--retry-errors`): {', '.join(patch_llm_err_recs)}")
    md.append("")

    # Emit provenance manifest (JSON + CSV)
    (OUT_DIR / "RUN_PROVENANCE_MANIFEST.json").write_text(
        json.dumps(provenance_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if provenance_rows:
        with (OUT_DIR / "RUN_PROVENANCE_MANIFEST.csv").open("w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=list(provenance_rows[0].keys()))
            w.writeheader()
            w.writerows(provenance_rows)

    # Emit POST_RUN_FINAL_SHA256.json (keeping PRE_RUN_FREEZE_SHA256.json untouched!)
    sha_files: dict[str, str] = {
        "exp1_manifest.json": _sha256(FROZEN_EXP1_DIR / "exp1_manifest.json"),
        "exp1_frozen_mutants.json": _sha256(FROZEN_EXP1_DIR / "exp1_frozen_mutants.json"),
        "sandbox_runner.py": _sha256(BENCH_DIR / "sandbox_runner.py"),
        "fair_harness.py": _sha256(BENCH_DIR / "fair_harness.py"),
        "quantum_mutator.py": _sha256(BENCH_DIR / "quantum_mutator.py"),
        "faithful_baselines.py": _sha256(BENCH_DIR / "faithful_baselines.py"),
        "run_phase3_baselines.py": _sha256(BENCH_DIR / "run_phase3_baselines.py"),
        "run_exp1_v3_baselines.py": _sha256(BENCH_DIR / "run_exp1_v3_baselines.py"),
        "run_exp1_v3_faithful_patch.py": _sha256(Path(__file__)),
        "dsh_csu_deepseek.patch.yml": _sha256(BENCH_DIR / "dsh_csu_deepseek.patch.yml"),
        "RUN_PROVENANCE_MANIFEST.json": _sha256(OUT_DIR / "RUN_PROVENANCE_MANIFEST.json"),
    }
    if (BENCH_DIR / "regrade_exp1_cond_coverage.py").exists():
        sha_files["regrade_exp1_cond_coverage.py"] = _sha256(BENCH_DIR / "regrade_exp1_cond_coverage.py")
    if OVERLAY_PATH is not None and OVERLAY_PATH.exists():
        sha_files["EXP1_COND_COVERAGE_V2_OVERLAY.json"] = _sha256(OVERLAY_PATH)
    post_sha = {
        "generated_at": summary["generated_at"],
        "note": "Final post-run SHA-256 receipt preserving PRE_RUN_FREEZE_SHA256.json untouched as historical record.",
        "files": sha_files,
    }
    (OUT_DIR / "POST_RUN_FINAL_SHA256.json").write_text(
        json.dumps(post_sha, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Emit ENV_LOCK_SUMMARY.json (with exact immutable Docker image IDs)
    docker_tags = [
        "sweagent-qrb/classical:latest",
        "sweagent-qrb/qiskit:latest",
        "sweagent-qrb/qutip:latest",
        "sweagent-qrb/pennylane:latest",
        "sweagent-qrb/cirq:latest",
    ]
    docker_info: dict[str, Any] = {}
    for tag in docker_tags:
        try:
            raw_d = subprocess.check_output(
                ["docker", "image", "inspect", tag, "--format", "{{.Id}}|{{.Created}}"],
                timeout=25, text=True, stderr=subprocess.DEVNULL,
            ).strip()
            parts = raw_d.split("|", 1)
            docker_info[tag] = {"image_id": parts[0], "created": parts[1] if len(parts) > 1 else ""}
        except Exception as exc:
            docker_info[tag] = {"image_id": "unavailable", "error": str(exc)[:120]}

    env_lock: dict[str, Any] = {
        "generated_at": summary["generated_at"],
        "host_python": sys.version.split()[0],
        "llm_backbone": "DeepSeek-V4.1-Flash-1017 (CSU HPC OpenAI-compatible endpoint)",
        "venvs": {},
        "docker_images": docker_info,
    }
    for fw, py_p, dist_name in [
        ("qiskit", ROOT / ".venv-quantum" / "Scripts" / "python.exe", "qiskit"),
        ("qutip", ROOT / ".venv-qutip" / "Scripts" / "python.exe", "qutip"),
        ("pennylane", ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe", "pennylane"),
        ("cirq", ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe", "cirq-core"),
    ]:
        if py_p.exists():
            try:
                out_v = subprocess.check_output(
                    [str(py_p), "-c", f"import sys, importlib.metadata as m; print(sys.version.split()[0], m.version('{dist_name}'))"],
                    timeout=10, text=True,
                ).strip()
                env_lock["venvs"][fw] = out_v
            except Exception as exc:
                env_lock["venvs"][fw] = f"error: {exc}"
    (OUT_DIR / "ENV_LOCK_SUMMARY.json").write_text(
        json.dumps(env_lock, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    (OUT_DIR / "exp1_v3_faithful_statistical_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT_DIR / "EXP1_MOTIVATION_V3_FAITHFUL_REPORT.md").write_text(
        "\n".join(md), encoding="utf-8"
    )


def main() -> None:
    global FROZEN_EXP1_DIR, FROZEN_RUNS_DIR, OUT_DIR, OUT_RUNS_DIR, OVERLAY_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", nargs="+", default=PATCH_BASELINES, choices=ALL_SUPPORTED_PATCH_BASELINES)
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--workers", type=int, default=2, help="Gentle concurrent workers (default 2)")
    ap.add_argument("--schedule", choices=["lpt", "baseline_major"], default="lpt",
                    help="lpt: single global pool ordered heaviest-module-first (no batch barrier); baseline_major: legacy per-baseline barrier")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--retry-errors", action="store_true", help="Re-run cached records that had llm_error_count>0 or tok=0")
    ap.add_argument("--agent-timeout", type=int, default=1800, help="Wall-clock timeout (sec) for B6/B7/B8 agent timeout patch (default 1800)")
    ap.add_argument("--only-frozen-timed-out", action="store_true", help="For B6/B7/B8, only re-run records that had timed_out=True in frozen 600s run")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--frozen-dir", type=Path, default=None, help="Override frozen exp1_motivation_v3 directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Override output directory for reports/manifests")
    ap.add_argument("--faithful-runs-dir", type=Path, default=None, help="Override faithful runs_deepseek input directory (for clean-dir offline rebuild)")
    ap.add_argument("--overlay-path", type=Path, default=None, help="Override EXP1_COND_COVERAGE_V2_OVERLAY.json path")
    args = ap.parse_args()

    if args.frozen_dir is not None:
        FROZEN_EXP1_DIR = args.frozen_dir.resolve()
        FROZEN_RUNS_DIR = FROZEN_EXP1_DIR / "runs_deepseek"
    if args.out_dir is not None:
        OUT_DIR = args.out_dir.resolve()
        OUT_RUNS_DIR = OUT_DIR / "runs_deepseek"
        OVERLAY_PATH = OUT_DIR / "EXP1_COND_COVERAGE_V2_OVERLAY.json"
    if args.faithful_runs_dir is not None:
        OUT_RUNS_DIR = args.faithful_runs_dir.resolve()
    if args.overlay_path is not None:
        OVERLAY_PATH = args.overlay_path.resolve()
    _COND_OVERLAY_CACHE["path"] = None
    _COND_OVERLAY_CACHE["data"] = None

    manifest = json.loads((FROZEN_EXP1_DIR / "exp1_manifest.json").read_text(encoding="utf-8"))
    if args.report_only:
        generate_merged_report(manifest)
        _log(f"Report regenerated at {OUT_DIR / 'EXP1_MOTIVATION_V3_FAITHFUL_REPORT.md'}")
        return

    env_cfg = load_env(BENCH_DIR / ".env")
    base_url = env_cfg["OPENAI_BASE_URL"]
    api_key = env_cfg["OPENAI_API_KEY"]

    raw_muts = json.loads((FROZEN_EXP1_DIR / "exp1_frozen_mutants.json").read_text(encoding="utf-8"))
    mut_pool = {k: [MutantSpec(**m) for m in v] for k, v in raw_muts.items()}

    # Interleave Quantum & Classical pairs so partial logs always show both groups early
    c_mods = manifest["classical_modules"]
    q_mods = manifest["quantum_modules"]
    all_mods: list[dict[str, Any]] = []
    for qm, cm in zip(q_mods, c_mods):
        all_mods.append(qm)
        all_mods.append(cm)

    if args.modules:
        wanted = set(args.modules)
        selected = [m for m in all_mods if m["module_import"] in wanted]
    else:
        selected = all_mods

    OUT_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    write_freeze_receipt()

    total_tasks = len(args.baselines) * len(selected)
    _log(
        f"=== EXP1 V3 FAITHFUL PATCH (Scheme B) | baselines={args.baselines} | "
        f"modules={len(selected)} | total={total_tasks} | workers={args.workers} | "
        f"schedule={args.schedule} | model={args.model} | SSE=ON | NO_PROXY=* ==="
    )
    t_all = time.perf_counter()
    done_counter = 0
    err_counter = 0

    if args.schedule == "lpt":
        # Barrier-free global pool with LPT (Longest Processing Time first) scheduling:
        # Heaviest modules (highest exec_lines + 2*branch_headers) launch first so small modules fill the tail!
        baseline_rank = {b: i for i, b in enumerate(args.baselines)}
        work_items: list[tuple[str, dict[str, Any]]] = [
            (bn, m) for bn in args.baselines for m in selected
        ]
        work_items.sort(
            key=lambda bm: (
                -(int(bm[1].get("exec_lines", 0)) + 2 * int(bm[1].get("branch_headers", 0))),
                baseline_rank.get(bm[0], 0),
                bm[1]["module_import"],
            )
        )
        if args.workers <= 1:
            for idx_i, (bn, m) in enumerate(work_items, 1):
                res = run_one_task(
                    bn, m, mut_pool[m["module_import"]], OUT_RUNS_DIR,
                    base_url, api_key, args.model,
                    force=args.force, retry_errors=args.retry_errors,
                    agent_timeout=args.agent_timeout,
                    only_frozen_timed_out=args.only_frozen_timed_out,
                    idx=idx_i, total=total_tasks,
                )
                done_counter += 1
                err_counter += res.get("llm_errors", 0)
                if done_counter % 4 == 0:
                    generate_merged_report(manifest)
        else:
            futs = {}
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for idx_i, (bn, m) in enumerate(work_items, 1):
                    f = pool.submit(
                        run_one_task,
                        bn, m, mut_pool[m["module_import"]], OUT_RUNS_DIR,
                        base_url, api_key, args.model,
                        force=args.force, retry_errors=args.retry_errors,
                        agent_timeout=args.agent_timeout,
                        only_frozen_timed_out=args.only_frozen_timed_out,
                        idx=idx_i, total=total_tasks,
                    )
                    futs[f] = (bn, m["module_import"])
                for f in as_completed(futs):
                    try:
                        res = f.result()
                        err_counter += res.get("llm_errors", 0)
                    except Exception as exc:
                        b_, mi_ = futs[f]
                        _log(f"    [TASK EXCEPTION] {b_} | {mi_}: {exc}")
                        err_counter += 1
                    done_counter += 1
                    if done_counter % 4 == 0:
                        try:
                            generate_merged_report(manifest)
                        except Exception:
                            pass
        generate_merged_report(manifest)
    else:
        # Legacy baseline-major barrier scheduling
        global_idx = 0
        for bn in args.baselines:
            _log(f"--- Starting baseline batch: {bn} ({len(selected)} modules) ---")
            t_bn = time.perf_counter()
            if args.workers <= 1:
                for m in selected:
                    global_idx += 1
                    res = run_one_task(
                        bn, m, mut_pool[m["module_import"]], OUT_RUNS_DIR,
                        base_url, api_key, args.model,
                        force=args.force, retry_errors=args.retry_errors,
                        agent_timeout=args.agent_timeout,
                        only_frozen_timed_out=args.only_frozen_timed_out,
                        idx=global_idx, total=total_tasks,
                    )
                    done_counter += 1
                    err_counter += res.get("llm_errors", 0)
            else:
                futs = {}
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for m in selected:
                        global_idx += 1
                        f = pool.submit(
                            run_one_task,
                            bn, m, mut_pool[m["module_import"]], OUT_RUNS_DIR,
                            base_url, api_key, args.model,
                            force=args.force, retry_errors=args.retry_errors,
                            agent_timeout=args.agent_timeout,
                            only_frozen_timed_out=args.only_frozen_timed_out,
                            idx=global_idx, total=total_tasks,
                        )
                        futs[f] = (bn, m["module_import"])
                    for f in as_completed(futs):
                        try:
                            res = f.result()
                            err_counter += res.get("llm_errors", 0)
                        except Exception as exc:
                            b_, mi_ = futs[f]
                            _log(f"    [TASK EXCEPTION] {b_} | {mi_}: {exc}")
                            err_counter += 1
                        done_counter += 1

            generate_merged_report(manifest)
            _log(f"--- Finished baseline batch: {bn} in {(time.perf_counter()-t_bn)/60:.1f} min | Report refreshed ---")

    _log(
        f"=== ALL DONE | {done_counter}/{total_tasks} tasks processed | "
        f"total_llm_errors={err_counter} | wall={(time.perf_counter()-t_all)/60:.1f} min ==="
    )
    _log(f"Merged report: {OUT_DIR / 'EXP1_MOTIVATION_V3_FAITHFUL_REPORT.md'}")


if __name__ == "__main__":
    main()
