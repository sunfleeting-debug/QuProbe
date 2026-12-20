"""Experiment 1 v3 (Motivation Study) Unified 8-Baseline Runner.

All 8 baselines use the EXACT SAME backbone model (CSU HPC DeepSeek-V4.1-Flash-1017),
NO artificial token cap (every method runs to its natural stopping condition),
identical 3x isolated sandbox grading, and identical offline frozen shared mutant pool:

  1. B1_vanilla_llm       : Direct LLM unit test gen + up to 3 error-repair turns; stop immediately on VALID_PASS.
  2. B2_coverup           : Faithful CoverUp (FSE'25) AST segment coverage loop (no 15-call cap, no +1-line early break).
  3. B3_testweaver        : Faithful TestWeaver (ICSE'26) slicing + closest test + next.py trace WITH error-repair retries;
                            graded BOTH as B3_testweaver_raw and fair B3_testweaver_filtered.
  4. B4_agentless         : Faithful Agentless (FSE'25) non-agent workflow (plan -> N=4 diverse samples -> execution filter & merge).
  5. B5_swe_agent         : Official SWE-agent v1.1.0 via Docker (sweagent-qrb/<fw>:latest) + CSU DeepSeek.
  6. B6_deepseek_harness  : Official DeepSeek Harness (@deepseek-ai/dsh --profile headless) + CSU DeepSeek.
  7. B7_claude_code       : Local Claude Code CLI (--bare --strict-mcp-config) via cc-switch -> CSU DeepSeek.
  8. B8_codex_cli         : Local Codex CLI (clean CODEX_HOME, --ephemeral) via cc-switch -> CSU DeepSeek.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "quantum_testgen_bench"
EXP_DIR = BENCH_DIR / "exp1_motivation_v3"
sys.path.insert(0, str(BENCH_DIR))

from sandbox_runner import run_test_in_sandbox, get_target_module_structure
from quantum_mutator import MutantSpec
from run_phase3_baselines import (
    BudgetedLLMClient,
    load_env,
    extract_python_code,
    extract_ast_segments,
    fast_check,
    run_tw_trace_subprocess,
    tw_slicing,
)
from fair_harness import (
    compact_source_with_line_numbers,
    extract_module_api_skeleton,
    merge_test_snippets_safe,
    filter_passing_test_functions,
    evaluate_against_frozen_mutants,
)

ALL_BASELINES = [
    "B1_vanilla_llm",
    "B2_coverup",
    "B3_testweaver",
    "B4_agentless",
    "B5_swe_agent",
    "B6_deepseek_harness",
    "B7_claude_code",
    "B8_codex_cli",
]

SWEAGENT_EXE = ROOT / ".venv-sweagent" / "Scripts" / "sweagent.exe"
SWEAGENT_CFG = BENCH_DIR / "sweagent_testgen.yaml"
DSH_PATCH = Path(os.environ.get("QPROBE_DSH_PATCH") or BENCH_DIR / "dsh_csu_deepseek.patch.yml")
CLEAN_CODEX_HOME = BENCH_DIR / ".codex_clean_home"
CLEAN_CLAUDE_SETTINGS = BENCH_DIR / ".claude_clean_settings.json"
EMPTY_MCP_CONFIG = BENCH_DIR / ".claude_empty_mcp.json"
_AGENT_CFG_LOCK = threading.Lock()


def safe_mod_id(mod_import: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", mod_import)


def run_proc_tree_safe(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_sec: int = 600,
    stdin_text: str | None = None,
) -> tuple[int, str, str, bool]:
    """Windows deadlock-proof subprocess runner.

    Redirects stdout/stderr to temp files (NEVER OS pipes, preventing grandchild pipe deadlocks)
    and kills the entire process tree via `taskkill /F /T /PID` on timeout.
    """
    log_dir = Path(tempfile.mkdtemp(prefix="proclog_"))
    out_p = log_dir / "stdout.txt"
    err_p = log_dir / "stderr.txt"
    in_p = log_dir / "stdin.txt"
    timed_out = False
    rc = -1
    try:
        if stdin_text is not None:
            in_p.write_text(stdin_text, encoding="utf-8")
            in_fh = open(in_p, "r", encoding="utf-8")
        else:
            in_fh = subprocess.DEVNULL
        with open(out_p, "w", encoding="utf-8", errors="replace") as out_fh, \
             open(err_p, "w", encoding="utf-8", errors="replace") as err_fh:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdin=in_fh,
                stdout=out_fh,
                stderr=err_fh,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            try:
                rc = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = -1
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True, timeout=15,
                    )
                else:
                    proc.kill()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    pass
        if stdin_text is not None and hasattr(in_fh, "close"):
            in_fh.close()
        stdout = out_p.read_text(encoding="utf-8", errors="replace") if out_p.exists() else ""
        stderr = err_p.read_text(encoding="utf-8", errors="replace") if err_p.exists() else ""
        return rc, stdout, stderr, timed_out
    finally:
        shutil.rmtree(log_dir, ignore_errors=True)


def ensure_clean_claude_settings() -> tuple[Path, Path]:
    """Build minimal Claude Code settings (ONLY env routing to cc-switch DeepSeek; ZERO hooks/plugins/MCPs)."""
    src = json.loads((Path.home() / ".claude" / "settings.json").read_text(encoding="utf-8"))
    src_env = src.get("env") or {}
    # Route all Claude slots (opus/sonnet/haiku) to the cc-switch DeepSeek alias so no sub-call hits GLM/Embedding
    ds_alias = src_env.get("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-5[1M]")
    clean_env = {
        "ANTHROPIC_BASE_URL": src_env.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:15722"),
        "ANTHROPIC_AUTH_TOKEN": src_env.get("ANTHROPIC_AUTH_TOKEN", ""),
        "ANTHROPIC_MODEL": ds_alias,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": ds_alias,
        "ANTHROPIC_DEFAULT_OPUS_MODEL_NAME": "DeepSeek",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": ds_alias,
        "ANTHROPIC_DEFAULT_SONNET_MODEL_NAME": "DeepSeek",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": ds_alias,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL_NAME": "DeepSeek",
        "API_TIMEOUT_MS": "300000",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    CLEAN_CLAUDE_SETTINGS.write_text(json.dumps({"env": clean_env}, indent=2), encoding="utf-8")
    EMPTY_MCP_CONFIG.write_text(json.dumps({"mcpServers": {}}, indent=2), encoding="utf-8")
    return CLEAN_CLAUDE_SETTINGS, EMPTY_MCP_CONFIG


def ensure_clean_codex_home() -> Path:
    CLEAN_CODEX_HOME.mkdir(parents=True, exist_ok=True)
    src_home = Path.home() / ".codex"
    for fn in ("auth.json", "cc-switch-model-catalog.json"):
        src = src_home / fn
        dst = CLEAN_CODEX_HOME / fn
        if src.exists():
            shutil.copy2(src, dst)
    cfg = (
        'model = "DeepSeek"\n'
        'model_provider = "custom"\n'
        'disable_response_storage = true\n'
        'model_catalog_json = "cc-switch-model-catalog.json"\n\n'
        '[model_providers.custom]\n'
        'name = "custom"\n'
        'base_url = "http://127.0.0.1:15722/v1"\n'
        'wire_api = "responses"\n'
        'requires_openai_auth = true\n'
    )
    (CLEAN_CODEX_HOME / "config.toml").write_text(cfg, encoding="utf-8")
    return CLEAN_CODEX_HOME


def audit_agent_leakage(log_text: str) -> dict[str, Any]:
    """Detect whether a CLI/Docker agent attempted to inspect or run external framework tests/ directories."""
    patterns = [
        r"(?:site-packages|external_repos)[\\/][^\s\"'\r\n;\|&]{0,100}[\\/]tests?[\\/]",
        r"\bpytest(?:\s+-[^\s]+)*\s+[^\s\"'\r\n;\|&]*site-packages[\\/]",
    ]
    hits = []
    for pat in patterns:
        for m in re.finditer(pat, log_text, flags=re.IGNORECASE):
            hits.append(m.group(0)[:120])
    return {"leakage_detected": len(hits) > 0, "leakage_hits": hits[:5]}


def _salvage_code_from_logs(log_text: str) -> str:
    """Fallback salvage: if an agent timed out without writing test_generated.py,
    recover the last complete Python code block containing `def test_` from its logs."""
    if not log_text:
        return ""
    # Unescape JSON-encoded newlines if log is JSON/JSONL
    candidates: list[str] = []
    for text_view in (log_text, log_text.replace("\\n", "\n").replace('\\"', '"')):
        for m in re.finditer(r"```(?:python|py)\s*\n(.*?)```", text_view, flags=re.DOTALL | re.IGNORECASE):
            blk = m.group(1).strip()
            if "def test_" in blk and len(blk) >= 40:
                candidates.append(blk)
    for blk in reversed(candidates):
        try:
            compile(blk, "<salvaged>", "exec")
            return blk
        except SyntaxError:
            continue
    return ""


def _is_infra_white_sheet(code: str, meta: dict[str, Any]) -> bool:
    """Detect pure infrastructure failure (zero tokens / gateway disconnect / CLI or Docker startup crash).
    Never triggers on legitimate agent timeouts or non-empty test outputs."""
    if code and code.strip():
        return False
    if meta.get("timed_out", False):
        return False
    if int(meta.get("total_tokens", 0)) == 0:
        return True
    if int(meta.get("rc", 0)) != 0 and int(meta.get("api_calls", 0)) == 0:
        return True
    return False


def build_agent_task_prompt(mod_import: str, target_py_cmd: str) -> str:
    return (
        f"You are writing a high-quality, deterministic pytest unit test suite for the installed Python module `{mod_import}`.\n\n"
        f"Workspace setup:\n"
        f"- `target_source_readonly.py` in the current directory contains the exact source code of `{mod_import}` for you to read.\n"
        f"- Do NOT modify `target_source_readonly.py`.\n"
        f"- Always import symbols from the real installed package `{mod_import}` (NEVER import from `target_source_readonly`).\n"
        f"- Write an initial runnable version of `test_generated.py` to disk within your first 1–2 turns, run `{target_py_cmd} -m pytest -q test_generated.py`, and then iteratively expand and refine `test_generated.py` on disk (after tests pass, do at most 2–3 refinement passes for edge cases and strong assertions, then finish cleanly — do not wait until the end to create the file).\n"
        f"- Cover functions, classes, branches, edge cases, error conditions, and meaningful value/behavioral invariants thoroughly.\n"
        f"- Keep tests fast, deterministic (fix random seeds if randomness is used), and self-contained. Do NOT install packages.\n"
        f"- STRICT RULE: Only inspect files inside the current working directory. Do NOT read or search external repositories, parent folders, or installed `tests/` directories.\n"
    )


# ---------------------------------------------------------------------------
# B1. Vanilla LLM (Normal Test Gen + Up to 3 Error-Repair Turns, Stop on Pass)
# ---------------------------------------------------------------------------

def run_B1_vanilla_llm(
    src: str, mod_import: str, target_file: Path, target_py: Path, base_url: str, api_key: str, model: str
) -> tuple[str, dict[str, Any]]:
    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=4, temperature=0.0, seed=42)
    compact_src = compact_source_with_line_numbers(src, max_lines=900)

    sys_msg = (
        "You are an expert Python software engineer. Write a comprehensive, standalone, deterministic pytest unit test file "
        "with top-level `def test_*` functions for the given module. "
        "Output ONLY a single Python code block (```python ... ```) containing all necessary imports and tests."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": (
            f"Write thorough pytest unit tests for the installed Python module `{mod_import}`.\n"
            f"Always import from `{mod_import}`.\n\n"
            f"Target module source:\n```python\n{compact_src}\n```"
        )},
    ]

    last_code = ""
    passing_code = ""
    rounds = []
    t0 = time.perf_counter()

    for attempt in range(4):  # 1 initial + up to 3 repair turns
        reply = llm.chat(messages)
        code = extract_python_code(reply)
        if not code:
            break
        last_code = code
        messages.append({"role": "assistant", "content": reply})
        res = fast_check(code, target_file, target_py)
        rounds.append({
            "attempt": attempt + 1,
            "verdict": res.verdict,
            "raw_line_cov": res.raw_line_coverage_pct,
        })
        if res.verdict == "VALID_PASS":
            passing_code = code
            break  # Natural developer stopping condition: stop immediately when pytest passes!
        if attempt < 3:
            messages.append({"role": "user", "content": (
                f"Running pytest failed with verdict={res.verdict}.\nError traceback:\n{res.error_excerpt}\n\n"
                "Fix the failing tests and return the complete corrected pytest file in a single ```python ... ``` block."
            )})

    meta = {
        "api_calls": llm.calls_used,
        "input_tokens": llm.prompt_tokens,
        "output_tokens": llm.completion_tokens,
        "total_tokens": llm.prompt_tokens + llm.completion_tokens,
        "gen_wall_sec": round(time.perf_counter() - t0, 2),
        "returned_models": sorted(llm.returned_models),
        "rounds": rounds,
    }
    return passing_code or last_code, meta


# ---------------------------------------------------------------------------
# B2. CoverUp (FSE'25 Faithful Full-Strength: No 15-Call Cap, No +1-Line Break)
# ---------------------------------------------------------------------------

def run_B2_coverup(
    src: str, mod_import: str, target_file: Path, target_py: Path, base_url: str, api_key: str, model: str
) -> tuple[str, dict[str, Any]]:
    # Natural completion across all AST segments (safety ceiling 100 calls only)
    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=100, temperature=0.0, seed=42)
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    api_skeleton = extract_module_api_skeleton(src, max_chars=2600)

    segments = extract_ast_segments(src, all_exec)
    if not segments:
        segments = [{
            "name": "_module",
            "start": 1,
            "end": len(src.splitlines()),
            "missing": sorted(all_exec),
            "code": compact_source_with_line_numbers(src, max_lines=900),
        }]

    sys_msg = (
        "You are CoverUp, an automated coverage-guided Python unit test generator. "
        "Write standalone top-level `def test_*` pytest functions (do not wrap tests in classes) covering ALL specified "
        "missing lines and branches in the given code segment with strong, deterministic assertions. "
        "Clean up any state after tests. Output ONLY a single ```python ... ``` code block."
    )

    covered_so_far: set[int] = set()
    accepted_snippets: list[str] = []
    seg_logs = []
    t0 = time.perf_counter()

    # Up to 2 outer passes over all segments with remaining uncovered lines (faithful CoverUp convergence)
    for pass_idx in range(2):
        progress_this_pass = 0
        for seg in segments:
            if llm.remaining() <= 0:
                break
            seg_all_lines = set(seg["missing"])
            seg_missing = sorted(seg_all_lines - covered_so_far)
            if not seg_missing:
                continue

            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": (
                    f"Module `{mod_import}`, segment `{seg['name']}` (lines {seg['start']}-{seg['end']}).\n"
                    f"Module API skeleton:\n```python\n{api_skeleton}\n```\n"
                    f"Uncovered lines in this segment that MUST be covered: {seg_missing[:40]}\n\n"
                    f"Segment source:\n```python\n{seg['code'][:7000]}\n```\n"
                    "Write self-contained pytest test function(s) that pass and execute ALL the uncovered lines and branches above."
                )},
            ]

            attempts = 0
            seg_accepted_once = False
            while attempts < 3 and llm.remaining() > 0:
                attempts += 1
                reply = llm.chat(messages)
                code = extract_python_code(reply)
                if not code:
                    break
                messages.append({"role": "assistant", "content": reply})
                res = fast_check(code, target_file, target_py)
                new_hits = set(res.executed_lines) - covered_so_far
                seg_logs.append({
                    "pass": pass_idx + 1,
                    "seg": seg["name"],
                    "attempt": attempts,
                    "verdict": res.verdict,
                    "new_lines": len(new_hits),
                })

                if res.verdict == "VALID_PASS":
                    if len(new_hits) > 0:
                        accepted_snippets.append(code)
                        covered_so_far |= set(res.executed_lines)
                        progress_this_pass += len(new_hits)
                        seg_accepted_once = True
                    still_miss = sorted(seg_all_lines - covered_so_far)
                    # Faithful CoverUp: do NOT break after +1 line if substantial lines remain in this segment!
                    if not still_miss or (seg_accepted_once and len(still_miss) <= 2):
                        break
                    if attempts < 3:
                        messages.append({"role": "user", "content": (
                            f"The previous test passed ({len(new_hits)} new lines covered), "
                            f"but these lines in `{seg['name']}` are STILL uncovered: {still_miss[:30]}.\n"
                            "Write additional/updated standalone pytest test function(s) specifically targeting those remaining uncovered lines and branches."
                        )})
                else:
                    if attempts < 3:
                        messages.append({"role": "user", "content": (
                            f"Executing the test failed ({res.verdict}):\n{res.error_excerpt}\n"
                            "Fix the error and return a complete passing ```python ... ``` test covering the missing lines."
                        )})

        if progress_this_pass == 0 or not (all_exec - covered_so_far):
            break

    final_code = merge_test_snippets_safe(accepted_snippets)
    if final_code and len(accepted_snippets) > 1:
        chk = fast_check(final_code, target_file, target_py)
        if chk.verdict != "VALID_PASS":
            safe = []
            for s in accepted_snippets:
                cand = merge_test_snippets_safe(safe + [s])
                if fast_check(cand, target_file, target_py).verdict == "VALID_PASS":
                    safe.append(s)
            final_code = merge_test_snippets_safe(safe)

    meta = {
        "api_calls": llm.calls_used,
        "input_tokens": llm.prompt_tokens,
        "output_tokens": llm.completion_tokens,
        "total_tokens": llm.prompt_tokens + llm.completion_tokens,
        "gen_wall_sec": round(time.perf_counter() - t0, 2),
        "returned_models": sorted(llm.returned_models),
        "segments_total": len(segments),
        "accepted_snippets": len(accepted_snippets),
        "covered_during_gen": len(covered_so_far),
        "total_exec_lines": len(all_exec),
        "log": seg_logs,
    }
    return final_code, meta


# ---------------------------------------------------------------------------
# B3. TestWeaver (ICSE'26 Faithful Full-Strength WITH Error Repair + Raw/Filtered)
# ---------------------------------------------------------------------------

def run_B3_testweaver(
    src: str, mod_import: str, target_file: Path, target_py: Path, base_url: str, api_key: str, model: str
) -> tuple[str, str, dict[str, Any]]:
    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=100, temperature=0.0, seed=42)
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    compact_src = compact_source_with_line_numbers(src, max_lines=900)

    all_tests: list[str] = []
    covered_lines_raw: set[int] = set()
    executed_records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    tw_telemetry = {
        "phase1_seed_calls": 0,
        "phase2_slice_calls": 0,
        "phase3_trace_calls": 0,
        "repair_calls": 0,
        "masked_object_annotations": 0,
        "no_change_annotations": 0,
        "assertion_error_accepted_count": 0,
    }

    sys_msg = (
        "You are TestWeaver, an automated Python regression test generator. "
        "Output ONLY a single standalone ```python ... ``` block containing all required imports "
        "and top-level `def test_*` pytest function(s) (do not wrap tests in classes)."
    )

    def _run_with_repair(messages: list[dict[str, str]], max_repairs: int = 2) -> tuple[str | None, Any]:
        for rep in range(max_repairs + 1):
            if llm.remaining() <= 0:
                return None, None
            if rep > 0:
                tw_telemetry["repair_calls"] += 1
            reply = llm.chat(messages)
            code = extract_python_code(reply)
            if not code:
                return None, None
            messages.append({"role": "assistant", "content": reply})
            res = fast_check(code, target_file, target_py)
            # TestWeaver accepts VALID_PASS (and in raw mode ASSERTION_FAIL); repair runtime/syntax/import errors!
            if res.verdict == "VALID_PASS":
                return code, res
            if res.verdict == "ASSERTION_FAIL":
                # Give 1 chance to fix wrong assertion oracle, else keep for raw as in ICSE'26 paper
                if rep < 1 and llm.remaining() > 0:
                    messages.append({"role": "user", "content": (
                        f"Your test failed with AssertionError:\n{res.error_excerpt}\n"
                        "Fix any incorrect expected value in your assertion so the test passes against the module behavior, "
                        "and return the complete ```python ... ``` test block."
                    )})
                    continue
                return code, res
            # Runtime / import / syntax error -> repair up to max_repairs
            if rep < max_repairs:
                messages.append({"role": "user", "content": (
                    f"Executing the test failed with {res.verdict}:\n{res.error_excerpt}\n"
                    "Fix the import/API/runtime error and return the complete corrected ```python ... ``` test block."
                )})
        return code, res

    # Phase 1: 2 diverse initial seed test sets (with error-repair retries)
    seed_prompts = [
        (
            f"Generate comprehensive initial pytest test functions for module `{mod_import}` covering its core public API and normal execution paths.\n\n"
            f"```python\n{compact_src}\n```"
        ),
        (
            f"Generate a second distinct set of pytest test functions for module `{mod_import}` targeting edge cases, optional parameters, and exception branches.\n\n"
            f"```python\n{compact_src}\n```"
        ),
    ]
    for sp in seed_prompts:
        tw_telemetry["phase1_seed_calls"] += 1
        code, res = _run_with_repair([{"role": "system", "content": sys_msg}, {"role": "user", "content": sp}], max_repairs=2)
        if code and res and res.verdict in ("VALID_PASS", "ASSERTION_FAIL"):
            if res.verdict == "ASSERTION_FAIL":
                tw_telemetry["assertion_error_accepted_count"] += 1
            all_tests.append(code)
            covered_lines_raw |= set(res.executed_lines)
            executed_records.append({"code": code, "executed_lines": res.executed_lines})

    # Phase 2/3: Backward Slicing + Closest Test + next.py Variable Trace over uncovered targets
    src_lines = src.splitlines()
    # Prioritize uncovered branch headers first, then remaining uncovered executable lines (up to 18 distinct targets)
    branch_headers = set(mod_struct["branch_header_lines"])
    missing_branches = sorted(branch_headers - covered_lines_raw)
    missing_other = sorted((all_exec - branch_headers) - covered_lines_raw)
    ordered_missing = missing_branches + missing_other
    # Select up to 18 well-spaced target lines naturally across the whole file
    if len(ordered_missing) > 18:
        step = max(1, len(ordered_missing) // 18)
        target_lines = ordered_missing[::step][:18]
    else:
        target_lines = ordered_missing

    for tgt_ln in target_lines:
        if llm.remaining() <= 0:
            break
        if tgt_ln in covered_lines_raw:
            continue
        try:
            sliced_code, _, _, _ = tw_slicing.slicing(src, tgt_ln, executed_records)
            if not sliced_code or len(sliced_code.strip()) < 20:
                sliced_code = "\n".join(src_lines[max(0, tgt_ln - 35): min(len(src_lines), tgt_ln + 15)])
        except Exception:
            sliced_code = "\n".join(src_lines[max(0, tgt_ln - 35): min(len(src_lines), tgt_ln + 15)])

        closest_test = ""
        if executed_records:
            closest_test = min(
                executed_records,
                key=lambda rec: min((abs(l - tgt_ln) for l in rec["executed_lines"]), default=10**9),
            )["code"]

        if closest_test:
            tw_telemetry["phase3_trace_calls"] += 1
            call_driver = (
                "\nfor _tw_k, _tw_v in list(locals().items()):\n"
                "    if _tw_k.startswith('test_') and callable(_tw_v):\n"
                "        try:\n"
                "            _tw_v()\n"
                "        except Exception:\n"
                "            pass\n"
            )
            trace_input = f"{sliced_code}\n\n{closest_test}\n{call_driver}"
            annotated_code = run_tw_trace_subprocess(trace_input, target_py, timeout_sec=15)
            tw_telemetry["masked_object_annotations"] += len(re.findall(r"<[A-Za-z_]\w*\s+object>", annotated_code))
            tw_telemetry["no_change_annotations"] += len(re.findall(r"\bNO_CHANGE\b", annotated_code))
        else:
            tw_telemetry["phase2_slice_calls"] += 1
            annotated_code = sliced_code

        tgt_line_text = src_lines[tgt_ln - 1].strip() if 0 < tgt_ln <= len(src_lines) else ""
        prompt = f"Module `{mod_import}`. Write pytest test(s) that execute uncovered line {tgt_ln}: `{tgt_line_text}`.\n"
        if closest_test:
            prompt += f"\nClosely related existing test:\n```python\n{closest_test[:2200]}\n```\n"
        prompt += (
            f"\nProgram slice with execution trace annotations:\n```python\n{annotated_code[:5500]}\n```\n"
            f"Analyze why line {tgt_ln} was not executed and output a new standalone ```python ... ``` pytest test."
        )
        code, res = _run_with_repair([{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}], max_repairs=2)
        if code and res and res.verdict in ("VALID_PASS", "ASSERTION_FAIL"):
            if res.verdict == "ASSERTION_FAIL":
                tw_telemetry["assertion_error_accepted_count"] += 1
            all_tests.append(code)
            covered_lines_raw |= set(res.executed_lines)
            executed_records.append({"code": code, "executed_lines": res.executed_lines})

    raw_merged = merge_test_snippets_safe(all_tests)

    # Fair filtered version: harvest ONLY individually passing test functions
    filt_segs = []
    for seg in all_tests:
        kept = filter_passing_test_functions(seg, target_py, timeout_sec=25)
        if kept.strip():
            filt_segs.append(kept)
    filtered_merged = merge_test_snippets_safe(filt_segs)
    if filtered_merged:
        chk = fast_check(filtered_merged, target_file, target_py)
        if chk.verdict != "VALID_PASS":
            safe = []
            for s in filt_segs:
                cand = merge_test_snippets_safe(safe + [s])
                if fast_check(cand, target_file, target_py).verdict == "VALID_PASS":
                    safe.append(s)
            filtered_merged = merge_test_snippets_safe(safe)

    meta = {
        "api_calls": llm.calls_used,
        "input_tokens": llm.prompt_tokens,
        "output_tokens": llm.completion_tokens,
        "total_tokens": llm.prompt_tokens + llm.completion_tokens,
        "gen_wall_sec": round(time.perf_counter() - t0, 2),
        "returned_models": sorted(llm.returned_models),
        "telemetry": tw_telemetry,
    }
    return raw_merged, filtered_merged, meta


# ---------------------------------------------------------------------------
# B4. Agentless (FSE'25 Non-Agent Workflow: Plan -> Multi-Sample -> Filter/Select)
# ---------------------------------------------------------------------------

def run_B4_agentless(
    src: str, mod_import: str, target_file: Path, target_py: Path, base_url: str, api_key: str, model: str
) -> tuple[str, dict[str, Any]]:
    """Faithful Agentless-style non-agent test generation workflow:
      Stage 1: Structured target analysis & branch/edge-case test plan (T=0.0).
      Stage 2: Multi-sample diverse generation (1 greedy T=0.0 + 3 diverse T=0.6) with up to 2 error-repair turns each.
      Stage 3: Execution-based per-function filtering + greedy coverage-maximizing regression merge.
    """
    t0 = time.perf_counter()
    compact_src = compact_source_with_line_numbers(src, max_lines=900)
    total_calls = 0
    total_in = 0
    total_out = 0
    models_seen: set[str] = set()

    # Stage 1: Decomposition & Test Plan (greedy T=0.0)
    planner = BudgetedLLMClient(base_url, api_key, model, max_calls=2, temperature=0.0, seed=42)
    plan_text = planner.chat([
        {"role": "system", "content": "You are an expert Python test architect. Produce a concise, concrete test plan."},
        {"role": "user", "content": (
            f"Analyze module `{mod_import}` and list:\n"
            "1. Every public function/class and its input contracts.\n"
            "2. All non-trivial branches, boundary inputs, and error-handling paths.\n"
            "3. Key behavioral / mathematical invariants that tests should assert.\n\n"
            f"```python\n{compact_src}\n```"
        )},
    ])
    total_calls += planner.calls_used
    total_in += planner.prompt_tokens
    total_out += planner.completion_tokens
    models_seen |= planner.returned_models

    # Stage 2: 4 diverse candidate samples (1 greedy + 3 sampled at T=0.6 with distinct seeds)
    sys_gen = (
        "You are an expert Python test engineer. Write a thorough, standalone, deterministic pytest unit test file "
        "with top-level `def test_*` functions (do not wrap tests in classes) implementing the test plan. "
        "Output ONLY a single ```python ... ``` code block."
    )
    sample_specs = [
        (0.0, 42, "Focus on comprehensive core API behavior and exact return-value / invariant assertions."),
        (0.6, 101, "Focus heavily on edge cases, optional flags, parameter combinations, and corner branches."),
        (0.6, 202, "Focus heavily on error handling (pytest.raises), invalid inputs, and boundary conditions."),
        (0.6, 303, "Focus on deep end-to-end properties, round-trip consistency, and hard-to-reach code paths."),
    ]
    harvested_candidates: list[tuple[int, str]] = []  # (num_covered_lines, passing_code)

    for temp, seed, focus in sample_specs:
        cli = BudgetedLLMClient(base_url, api_key, model, max_calls=3, temperature=temp, seed=seed)
        msgs = [
            {"role": "system", "content": sys_gen},
            {"role": "user", "content": (
                f"Module `{mod_import}`.\nFocus: {focus}\n\n"
                f"Test Plan:\n{plan_text[:3000]}\n\n"
                f"Module Source:\n```python\n{compact_src}\n```\n"
                "Output a complete, runnable pytest file."
            )},
        ]
        best_sample = ""
        for rep in range(3):
            reply = cli.chat(msgs)
            code = extract_python_code(reply)
            if not code:
                break
            msgs.append({"role": "assistant", "content": reply})
            res = fast_check(code, target_file, target_py)
            if res.verdict == "VALID_PASS":
                best_sample = code
                break
            if rep < 2:
                msgs.append({"role": "user", "content": (
                    f"Running pytest failed ({res.verdict}):\n{res.error_excerpt}\n"
                    "Fix the failing tests and return the complete corrected ```python ... ``` file."
                )})
            else:
                # Filter out only individually failing functions on final repair attempt
                kept = filter_passing_test_functions(code, target_py, timeout_sec=25)
                if kept.strip():
                    best_sample = kept

        total_calls += cli.calls_used
        total_in += cli.prompt_tokens
        total_out += cli.completion_tokens
        models_seen |= cli.returned_models

        if best_sample:
            chk = fast_check(best_sample, target_file, target_py)
            if chk.verdict == "VALID_PASS":
                harvested_candidates.append((len(chk.executed_lines), best_sample))

    # Stage 3: Greedy coverage-ordered merge of passing samples
    harvested_candidates.sort(key=lambda x: -x[0])
    chosen: list[str] = []
    cov_set: set[int] = set()
    for _, cand in harvested_candidates:
        chk = fast_check(cand, target_file, target_py)
        if not chosen or (set(chk.executed_lines) - cov_set):
            merged_try = merge_test_snippets_safe(chosen + [cand])
            chk_m = fast_check(merged_try, target_file, target_py)
            if chk_m.verdict == "VALID_PASS":
                chosen.append(cand)
                cov_set |= set(chk_m.executed_lines)

    final_code = merge_test_snippets_safe(chosen)
    meta = {
        "api_calls": total_calls,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "total_tokens": total_in + total_out,
        "gen_wall_sec": round(time.perf_counter() - t0, 2),
        "returned_models": sorted(models_seen),
        "samples_harvested": len(harvested_candidates),
        "samples_merged": len(chosen),
    }
    return final_code, meta


# ---------------------------------------------------------------------------
# B5. Official SWE-agent v1.1.0 (Docker + CSU DeepSeek)
# ---------------------------------------------------------------------------

def _list_docker_cids(image: str, job: str) -> set[str]:
    p = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"ancestor={image}", "--filter", f"label=quprobe.swe={job}"],
        capture_output=True, text=True,
    )
    return {x.strip() for x in p.stdout.splitlines() if x.strip()}


def _read_swe_suite(image, job):
    cids = _list_docker_cids(image, job)
    if len(cids) != 1:
        return ""
    try:
        p = subprocess.run(["docker", "exec", next(iter(cids)), "sh", "-c",
            "test -f /repo/test_generated.py && test ! -L /repo/test_generated.py && head -c 2000001 /repo/test_generated.py"],
            capture_output=True, timeout=5)
        if p.returncode == 0 and len(p.stdout) <= 2_000_000:
            return p.stdout.decode("utf-8-sig")
    except (subprocess.TimeoutExpired, OSError, UnicodeError):
        pass
    return ""


def delivery_instruction():
    return (
        "\nThe current directory already contains the source and a placeholder test_generated.py. "
        "Use relative paths and python. On the first turn inspect target_source_readonly.py, "
        "then use a bash heredoc to overwrite test_generated.py with a small runnable pytest suite "
        "on the second turn. Run python -m pytest -q test_generated.py in that same command. "
        "Put experiments in this file as tests, instead of separate exploratory scripts. "
        "Keep the passing tests on disk as you expand coverage. Use one tool call per response.\n"
    )


def run_B5_swe_agent(
    src: str, mod_import: str, docker_image: str, base_url: str, api_key: str, model: str,
    *, timeout_sec: int = 600, snapshots=None, early_delivery: bool = False
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    td = Path(tempfile.mkdtemp(prefix="exp1_sweagent_"))
    repo_dir = td / "repo"
    out_dir = td / "out"
    repo_dir.mkdir()
    archive = getattr(snapshots, 'archive', None)
    job = archive.trial if archive else uuid.uuid4().hex
    if snapshots is not None:
        snapshots.read_current = lambda: _read_swe_suite(docker_image, job)
    try:
        (repo_dir / "target_source_readonly.py").write_text(src, encoding="utf-8")
        # Pre-create & track test_generated.py so git diff captures it even on exit_cost before explicit submit!
        (repo_dir / "test_generated.py").write_text("# Write pytest unit tests below.\n", encoding="utf-8")
        subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "bench@local"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "bench"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)

        prob_path = td / "problem.md"
        prob_path.write_text(
            build_agent_task_prompt(mod_import, "python")
            + (delivery_instruction() if early_delivery else "")
            + "\nOnce all tests in `test_generated.py` pass with `python -m pytest -q test_generated.py`, immediately call `submit`.\n",
            encoding="utf-8",
        )

        reg_path = td / "registry.json"
        reg_path.write_text(json.dumps({
            f"openai/{model}": {
                "max_tokens": 128000,
                "max_input_tokens": 128000,
                "max_output_tokens": 8192,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
                "litellm_provider": "openai",
                "mode": "chat",
                "supports_function_calling": True,
            }
        }), encoding="utf-8")

        env = os.environ.copy()
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
            env.pop(k, None)
        env["NO_PROXY"] = "127.0.0.1,localhost"
        # SWE-agent logs contain Unicode even when piped on Windows.
        env["PYTHONUTF8"] = "1"
        env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        env["QUPROBE_SWE_JOB"] = job

        cmd = [
            str(SWEAGENT_EXE.with_name("python.exe")), str(BENCH_DIR / "swe_launch.py"), str(reg_path), "run",
            "--config", str(SWEAGENT_CFG),
            "--env.deployment.type", "docker",
            "--env.deployment.image", docker_image,
            "--env.deployment.pull", "never",
            "--env.repo.type", "local",
            "--env.repo.path", str(repo_dir),
            "--problem_statement.type", "text_file",
            "--problem_statement.path", str(prob_path),
            "--agent.model.name", f"openai/{model}",
            "--agent.model.api_base", base_url,
            "--agent.model.api_key", api_key,
            "--agent.model.per_instance_cost_limit", "0",
            "--agent.model.per_instance_call_limit", "0" if snapshots is not None else "30",
            "--agent.model.temperature", "0.0",
            "--output_dir", str(out_dir),
        ]

        rc, _stdout, stderr, timed_out = run_proc_tree_safe(cmd, cwd=ROOT, env=env, timeout_sec=timeout_sec)

        # Extract test_generated.py from .patch (apply cleanly onto repo_dir)
        test_code = ""
        patches = list(out_dir.rglob("*.patch"))
        if patches:
            patch_txt = patches[0].read_text(encoding="utf-8", errors="replace")
            if patch_txt.strip():
                p_apply = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", str(patches[0])],
                    cwd=str(repo_dir), capture_output=True, text=True,
                )
                if p_apply.returncode == 0:
                    cand = repo_dir / "test_generated.py"
                    if cand.exists():
                        test_code = cand.read_text(encoding="utf-8", errors="replace")
                    else:
                        for pyf in sorted(repo_dir.glob("test_*.py")):
                            test_code = pyf.read_text(encoding="utf-8", errors="replace")
                            break

        # Fallback: if SWE-agent wrote test_generated.py inside container before timeout, salvage it, then clean container!
        new_cids = _list_docker_cids(docker_image, job)
        for cid in new_cids:
            if snapshots is not None:
                snapshots.capture()
            elif not test_code:
                salvage = td / "salvaged_test.py"
                cp = subprocess.run(
                    ["docker", "cp", f"{cid}:/repo/test_generated.py", str(salvage)],
                    capture_output=True, text=True,
                )
                if cp.returncode == 0 and salvage.exists():
                    test_code = salvage.read_text(encoding="utf-8", errors="replace")
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)

        in_tok = out_tok = api_calls = 0
        exit_status = "timeout" if timed_out else "unknown"
        leak_audit = {"leakage_detected": False, "leakage_hits": []}
        trajs = list(out_dir.rglob("*.traj"))
        if trajs:
            traj_raw = trajs[0].read_text(encoding="utf-8", errors="replace")
            leak_audit = audit_agent_leakage(traj_raw)
            try:
                tdata = json.loads(traj_raw)
                ms = tdata.get("info", {}).get("model_stats", {}) or {}
                in_tok = int(ms.get("tokens_sent", 0))
                out_tok = int(ms.get("tokens_received", 0))
                api_calls = int(ms.get("api_calls", 0))
                exit_status = str(tdata.get("info", {}).get("exit_status", exit_status))
            except Exception:
                pass

        # Fallback 2: salvage last complete test block from trajectory if still empty
        salvaged_from_log = False
        if snapshots is not None:
            snapshots.observe(test_code)
            test_code = snapshots.latest
        elif not test_code and trajs:
            sal = _salvage_code_from_logs(trajs[0].read_text(encoding="utf-8", errors="replace"))
            if sal:
                test_code = sal
                salvaged_from_log = True

        meta = {
            "rc": rc,
            "exit_status": exit_status,
            "suite_snapshots": snapshots.records if snapshots is not None else None,
            "timed_out": timed_out,
            "salvaged_from_log": salvaged_from_log,
            "api_calls": api_calls,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "gen_wall_sec": round(time.perf_counter() - t0, 2),
            "docker_image": docker_image,
            "stderr_tail": stderr[-300:],
            **leak_audit,
        }
        return test_code, meta
    finally:
        # Guarantee zero orphaned Docker containers
        for cid in _list_docker_cids(docker_image, job):
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
        shutil.rmtree(td, ignore_errors=True)


# ---------------------------------------------------------------------------
# B6. DeepSeek Harness (@deepseek-ai/dsh --profile headless)
# ---------------------------------------------------------------------------

def _make_venv_env(base_env: dict[str, str], target_py: Path) -> dict[str, str]:
    """Prepend target venv Scripts/ dir to PATH so `python` and `pytest` resolve cleanly without backslashes."""
    env = base_env.copy()
    scripts_dir = str(target_py.parent)
    venv_root = str(target_py.parent.parent)
    env["VIRTUAL_ENV"] = venv_root
    env["PATH"] = scripts_dir + os.pathsep + env.get("PATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_B6_deepseek_harness(
    src: str, mod_import: str, docker_image: str, api_key: str, *, timeout_sec: int = 600,
    relay_port=None, relay_model=None, snapshots=None,
) -> tuple[str, dict[str, Any]]:
    """Run official DeepSeek Harness (@deepseek-ai/dsh --profile headless) inside isolated Python 3.13 Linux Docker."""
    t0 = time.perf_counter()
    td = Path(tempfile.mkdtemp(prefix="exp1_dsh_"))
    cname = f"exp1-dsh-{int(time.time()*1000)%10000000}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    if snapshots is not None:
        if getattr(snapshots, 'archive', None):
            cname = 'quprobe-fair-' + snapshots.archive.trial
        snapshots.workspace = td
    try:
        (td / "target_source_readonly.py").write_text(src, encoding="utf-8")
        (td / "TASK.md").write_text(build_agent_task_prompt(mod_import, "python"), encoding="utf-8")
        shutil.copy2(DSH_PATCH, td / "dsh_patch.yml")
        if relay_port:
            import yaml
            path = td / "dsh_patch.yml"
            cfg = yaml.safe_load(path.read_text(encoding="utf8"))
            provider = cfg[0]["config"]["providers"]["csu-deepseek"]
            provider["baseURL"] = f"http://host.docker.internal:{relay_port}/v1"
            provider["models"][0].update(id=relay_model, name=relay_model)
            cfg[1]["config"]["model"] = relay_model
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")

        short_prompt = (
            "Read TASK.md and target_source_readonly.py in the current directory. "
            "Write a comprehensive pytest test suite in test_generated.py, verify it passes using "
            "'python -m pytest -q test_generated.py', and finish. Do not search or read files outside this directory."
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
        rc, stdout, stderr, timed_out = run_proc_tree_safe(cmd, cwd=td, env=os.environ.copy(), timeout_sec=timeout_sec)

        in_tok = out_tok = steps = 0
        for line in stdout.splitlines():
            try:
                obj = json.loads(line)
                if obj.get("type") == "status" and obj.get("phase") == "step_end":
                    steps += 1
                    u = obj.get("usage") or {}
                    in_tok += int(u.get("inputTokens", 0))
                    out_tok += int(u.get("outputTokens", 0))
            except Exception:
                pass

        test_code = ""
        cand = td / "test_generated.py"
        if snapshots is not None:
            snapshots.capture()
            test_code = snapshots.latest
        elif cand.exists():
            test_code = cand.read_text(encoding="utf-8", errors="replace")
        else:
            for pyf in sorted(td.glob("test_*.py")):
                test_code = pyf.read_text(encoding="utf-8", errors="replace")
                break

        salvaged_from_log = False
        if not test_code and snapshots is None:
            sal = _salvage_code_from_logs(stdout)
            if sal:
                test_code = sal
                salvaged_from_log = True

        leak_audit = audit_agent_leakage(stdout)
        meta = {
            "rc": rc,
            "timed_out": timed_out,
            "suite_snapshots": snapshots.records if snapshots is not None else None,
            "salvaged_from_log": salvaged_from_log,
            "api_calls": steps,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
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


# ---------------------------------------------------------------------------
# B7. Claude Code CLI (Isolated Linux Docker + Clean Settings + Empty MCP -> DeepSeek)
# ---------------------------------------------------------------------------

def _resolve_agent_docker_image(docker_image_or_py: str | Path, mod_import: str) -> str:
    if isinstance(docker_image_or_py, str) and ("/" in docker_image_or_py or ":" in docker_image_or_py) and not Path(docker_image_or_py).exists():
        return docker_image_or_py
    root_pkg = (mod_import or "").split(".", 1)[0].lower()
    if root_pkg == "qiskit":
        return "sweagent-qrb/qiskit:latest"
    if root_pkg == "qutip":
        return "sweagent-qrb/qutip:latest"
    if root_pkg == "pennylane":
        return "sweagent-qrb/pennylane:latest"
    if root_pkg == "cirq":
        return "sweagent-qrb/cirq:latest"
    return "sweagent-qrb/classical:latest"


def _write_docker_claude_cfg(cfg_dir: Path) -> None:
    """Write minimal Claude Code settings for Docker pointing to host.docker.internal:15722."""
    with _AGENT_CFG_LOCK:
        clean_settings, empty_mcp = ensure_clean_claude_settings()
        cfg_obj = json.loads(clean_settings.read_text(encoding="utf-8"))
        mcp_txt = empty_mcp.read_text(encoding="utf-8")
    env_cfg = cfg_obj.get("env") or {}
    base_url = str(env_cfg.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:15722"))
    base_url = base_url.replace("127.0.0.1", "host.docker.internal").replace("localhost", "host.docker.internal")
    env_cfg["ANTHROPIC_BASE_URL"] = base_url
    cfg_obj["env"] = env_cfg
    (cfg_dir / "settings.json").write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
    (cfg_dir / "empty_mcp.json").write_text(mcp_txt, encoding="utf-8")


def _write_docker_codex_cfg(cfg_dir: Path) -> None:
    """Write minimal Codex CLI home for Docker pointing to host.docker.internal:15722/v1."""
    with _AGENT_CFG_LOCK:
        clean_home = ensure_clean_codex_home()
        shutil.copytree(clean_home, cfg_dir, dirs_exist_ok=True)
    cfg_p = cfg_dir / "config.toml"
    txt = cfg_p.read_text(encoding="utf-8")
    txt = txt.replace("127.0.0.1", "host.docker.internal").replace("localhost", "host.docker.internal")
    cfg_p.write_text(txt, encoding="utf-8")


def run_B7_claude_code(
    src: str, mod_import: str, docker_image: str | Path, *, timeout_sec: int = 600
) -> tuple[str, dict[str, Any]]:
    """Run Claude Code CLI inside isolated Python 3.13 Linux Docker (--user agent, zero host access)."""
    t0 = time.perf_counter()
    img_tag = _resolve_agent_docker_image(docker_image, mod_import)
    td = Path(tempfile.mkdtemp(prefix="exp1_claude_ws_"))
    cfg_dir = Path(tempfile.mkdtemp(prefix="exp1_claude_cfg_"))
    cname = f"exp1-claude-{int(time.time()*1000)%10000000}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    try:
        _write_docker_claude_cfg(cfg_dir)
        (td / "target_source_readonly.py").write_text(src, encoding="utf-8")
        (td / "TASK.md").write_text(build_agent_task_prompt(mod_import, "python"), encoding="utf-8")

        short_prompt = (
            "Read TASK.md and target_source_readonly.py in the current directory. "
            "Write a comprehensive pytest test suite in test_generated.py, verify it passes using "
            "'python -m pytest -q test_generated.py', and finish. Do not search or read files outside this directory."
        )
        cmd = [
            "docker", "run", "--rm",
            "--name", cname,
            "--user", "agent",
            "--add-host=host.docker.internal:host-gateway",
            "-v", f"{str(td)}:/workspace",
            "-v", f"{str(cfg_dir)}:/agent_cfg:ro",
            "-w", "/workspace",
            "-e", "HOME=/home/agent",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "NO_PROXY=host.docker.internal,127.0.0.1,localhost,*",
            img_tag,
            "claude", "-p", short_prompt,
            "--bare",
            "--settings", "/agent_cfg/settings.json",
            "--mcp-config", "/agent_cfg/empty_mcp.json",
            "--strict-mcp-config",
            "--dangerously-skip-permissions",
            "--disallowedTools", "WebSearch,WebFetch",
            "--output-format", "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--max-turns", "30",
        ]
        rc, stdout, stderr, timed_out = run_proc_tree_safe(cmd, cwd=td, env=os.environ.copy(), timeout_sec=timeout_sec)

        in_tok = out_tok = turns = 0
        fallback_in = fallback_out = fallback_turns = 0
        for line in stdout.splitlines():
            try:
                obj = json.loads(line)
                if obj.get("type") == "result":
                    u = obj.get("usage") or {}
                    in_tok = (
                        int(u.get("input_tokens", 0))
                        + int(u.get("cache_read_input_tokens", 0))
                        + int(u.get("cache_creation_input_tokens", 0))
                    )
                    out_tok = int(u.get("output_tokens", 0))
                    turns = int(obj.get("num_turns", 0))
                elif obj.get("type") == "assistant":
                    u = (obj.get("message") or {}).get("usage") or {}
                    if u:
                        fallback_turns += 1
                        fallback_in += (
                            int(u.get("input_tokens", 0))
                            + int(u.get("cache_read_input_tokens", 0))
                            + int(u.get("cache_creation_input_tokens", 0))
                        )
                        fallback_out += int(u.get("output_tokens", 0))
            except Exception:
                pass
        if in_tok == 0 and fallback_in > 0:
            in_tok, out_tok, turns = fallback_in, fallback_out, fallback_turns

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

        leak_audit = audit_agent_leakage(stdout)
        meta = {
            "rc": rc,
            "timed_out": timed_out,
            "salvaged_from_log": salvaged_from_log,
            "api_calls": turns,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "gen_wall_sec": round(time.perf_counter() - t0, 2),
            "docker_image": img_tag,
            "execution_mode": "docker",
            "stdout_tail": stdout[-500:],
            "stderr_tail": stderr[-300:],
            **leak_audit,
        }
        return test_code, meta
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        shutil.rmtree(td, ignore_errors=True)
        shutil.rmtree(cfg_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# B8. Codex CLI (Isolated Linux Docker + Clean CODEX_HOME, --ephemeral -> DeepSeek)
# ---------------------------------------------------------------------------

def run_B8_codex_cli(
    src: str, mod_import: str, docker_image: str | Path, *, timeout_sec: int = 600
) -> tuple[str, dict[str, Any]]:
    """Run Codex CLI inside isolated Python 3.13 Linux Docker (--user agent, zero host access)."""
    t0 = time.perf_counter()
    img_tag = _resolve_agent_docker_image(docker_image, mod_import)
    td = Path(tempfile.mkdtemp(prefix="exp1_codex_ws_"))
    cfg_dir = Path(tempfile.mkdtemp(prefix="exp1_codex_cfg_"))
    cname = f"exp1-codex-{int(time.time()*1000)%10000000}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    try:
        _write_docker_codex_cfg(cfg_dir)
        (td / "target_source_readonly.py").write_text(src, encoding="utf-8")
        (td / "TASK.md").write_text(build_agent_task_prompt(mod_import, "python"), encoding="utf-8")

        short_prompt = (
            "Read TASK.md and target_source_readonly.py in the current directory. "
            "Write a comprehensive pytest test suite in test_generated.py, verify it passes using "
            "'python -m pytest -q test_generated.py', and finish. Do not search or read files outside this directory."
        )
        cmd = [
            "docker", "run", "--rm",
            "--name", cname,
            "--user", "agent",
            "--add-host=host.docker.internal:host-gateway",
            "-v", f"{str(td)}:/workspace",
            "-v", f"{str(cfg_dir)}:/agent_codex_cfg:ro",
            "-w", "/workspace",
            "-e", "HOME=/home/agent",
            "-e", "CODEX_HOME=/home/agent/.codex",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "NO_PROXY=host.docker.internal,127.0.0.1,localhost,*",
            img_tag,
            "bash", "-lc",
            'mkdir -p /home/agent/.codex && cp -a /agent_codex_cfg/. /home/agent/.codex/ && '
            'chmod 600 /home/agent/.codex/auth.json 2>/dev/null || true; '
            'exec codex exec --skip-git-repo-check --ephemeral '
            '--dangerously-bypass-approvals-and-sandbox --json -C /workspace "$1"',
            "--", short_prompt,
        ]
        rc, stdout, stderr, timed_out = run_proc_tree_safe(
            cmd, cwd=td, env=os.environ.copy(), timeout_sec=timeout_sec
        )

        in_tok = out_tok = turns = 0
        for line in stdout.splitlines():
            try:
                obj = json.loads(line)
                if obj.get("type") == "turn.completed":
                    turns += 1
                    u = obj.get("usage") or {}
                    in_tok += int(u.get("input_tokens", 0))
                    out_tok += int(u.get("output_tokens", 0))
            except Exception:
                pass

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

        leak_audit = audit_agent_leakage(stdout)
        meta = {
            "rc": rc,
            "timed_out": timed_out,
            "salvaged_from_log": salvaged_from_log,
            "api_calls": turns,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "gen_wall_sec": round(time.perf_counter() - t0, 2),
            "docker_image": img_tag,
            "execution_mode": "docker",
            "stdout_tail": stdout[-500:],
            "stderr_tail": stderr[-300:],
            **leak_audit,
        }
        return test_code, meta
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        shutil.rmtree(td, ignore_errors=True)
        shutil.rmtree(cfg_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Unified Grading & Checkpointing
# ---------------------------------------------------------------------------

def _compute_testcase_stats(sbx: dict[str, Any]) -> dict[str, Any]:
    runs = sbx.get("per_run_summaries") or []
    if not runs:
        return {"passed": 0, "failed": 0, "errors": 0, "total": 0, "pass_rate_pct": 0.0}
    r0 = runs[0]
    p = int(r0.get("passed", 0))
    f = int(r0.get("failed", 0))
    e = int(r0.get("errors", 0))
    tot = p + f + e
    return {
        "passed": p,
        "failed": f,
        "errors": e,
        "total": tot,
        "pass_rate_pct": round(100.0 * p / tot, 2) if tot > 0 else 0.0,
    }


def grade_test_suite(
    test_code: str,
    mod_info: dict[str, Any],
    frozen_mutants: list[MutantSpec],
) -> dict[str, Any]:
    """Dual-Protocol Top-Venue Grader (Zero Extra LLM Cost, Uniform Across ALL Baselines):
      Protocol A (Suite-Level CI Gate): Strict 3/3 whole-suite pass -> Valid Cov & Fixed-Pool Mut.
      Protocol B (Function-Level Passing-Only): Uniformly filter out failing test functions across EVERY
        baseline, report Test-Case Pass Rate, and run identical 3x sandbox + Fixed-Pool Mut on passing subset.
    """
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    mod_import = mod_info["module_import"]

    def _empty_sbx(msg: str = "Empty test output") -> dict[str, Any]:
        return {
            "verdict": "EMPTY_OUTPUT",
            "quantum_failure_tag": "Q_API_OR_TYPE_CONSTRUCT_ERROR",
            "passed_runs": 0,
            "total_runs": 3,
            "flaky": False,
            "oracle_strength": "NONE",
            "num_asserts": 0,
            "valid_line_coverage_pct": 0.0,
            "valid_branch_coverage_pct": 0.0,
            "raw_line_coverage_pct": 0.0,
            "raw_branch_coverage_pct": 0.0,
            "fake_coverage_gap_pct": 0.0,
            "executed_lines_count": 0,
            "total_executable_lines": mod_info["exec_lines"],
            "covered_branch_headers": 0,
            "total_branch_headers": mod_info["branch_headers"],
            "wall_time_sec": 0.0,
            "error_excerpt": msg,
            "executed_lines": [],
            "per_run_summaries": [],
        }

    if not test_code or not test_code.strip():
        sbx = _empty_sbx()
        mut = evaluate_against_frozen_mutants(
            test_code="", module_import=mod_import, target_python=target_py,
            mutants=frozen_mutants, executed_lines=set(), suite_valid_pass=False,
        )
        return {
            "sandbox": sbx,
            "mutation": mut,
            "testcase_stats": _compute_testcase_stats(sbx),
            "passing_only_sandbox": sbx,
            "passing_only_mutation": mut,
        }

    res = run_test_in_sandbox(
        test_code=test_code,
        target_module_path=target_file,
        target_python=target_py,
        timeout_sec=30,
        rerun_count=3,
    )
    sbx = asdict(res)
    tc_stats = _compute_testcase_stats(sbx)
    mut = evaluate_against_frozen_mutants(
        test_code=test_code,
        module_import=mod_import,
        target_python=target_py,
        mutants=frozen_mutants,
        executed_lines=set(res.executed_lines),
        raw_executed_lines=set(res.raw_executed_lines),
        target_module_path=target_file,
        suite_valid_pass=(res.verdict == "VALID_PASS"),
        timeout_sec=45,
        max_workers=2,
    )

    # Protocol B: Uniform Function-Level Passing-Only evaluation
    if res.verdict == "VALID_PASS":
        po_sbx = sbx
        po_mut = mut
    else:
        kept_code = ""
        try:
            kept_code = filter_passing_test_functions(test_code, target_py, timeout_sec=30)
        except Exception:
            kept_code = ""
        if kept_code and kept_code.strip():
            po_res = run_test_in_sandbox(
                test_code=kept_code,
                target_module_path=target_file,
                target_python=target_py,
                timeout_sec=30,
                rerun_count=3,
            )
            po_sbx = asdict(po_res)
            po_mut = evaluate_against_frozen_mutants(
                test_code=kept_code,
                module_import=mod_import,
                target_python=target_py,
                mutants=frozen_mutants,
                executed_lines=set(po_res.executed_lines),
                raw_executed_lines=set(po_res.raw_executed_lines),
                target_module_path=target_file,
                suite_valid_pass=(po_res.verdict == "VALID_PASS"),
                timeout_sec=45,
                max_workers=2,
            )
        else:
            po_sbx = _empty_sbx("No individually passing test functions")
            po_mut = evaluate_against_frozen_mutants(
                test_code="", module_import=mod_import, target_python=target_py,
                mutants=frozen_mutants, executed_lines=set(), suite_valid_pass=False,
            )

    return {
        "sandbox": sbx,
        "mutation": mut,
        "testcase_stats": tc_stats,
        "passing_only_sandbox": po_sbx,
        "passing_only_mutation": po_mut,
    }


def save_record(
    runs_dir: Path,
    baseline_name: str,
    mod_info: dict[str, Any],
    test_code: str,
    gen_meta: dict[str, Any],
    grade: dict[str, Any],
) -> dict[str, Any]:
    bdir = runs_dir / baseline_name
    bdir.mkdir(parents=True, exist_ok=True)
    mid = safe_mod_id(mod_info["module_import"])
    (bdir / f"{mid}.py").write_text(test_code or "", encoding="utf-8")
    rec = {
        "baseline": baseline_name,
        "domain": mod_info["domain"],
        "framework": mod_info["framework"],
        "module_import": mod_info["module_import"],
        "exec_lines": mod_info["exec_lines"],
        "branch_headers": mod_info["branch_headers"],
        "gen_meta": gen_meta,
        "testcase_stats": grade.get("testcase_stats", _compute_testcase_stats(grade["sandbox"])),
        "sandbox": grade["sandbox"],
        "mutation": {k: v for k, v in grade["mutation"].items() if k != "details"},
        "mutation_details": grade["mutation"].get("details", []),
        "passing_only_sandbox": grade.get("passing_only_sandbox", grade["sandbox"]),
        "passing_only_mutation": {k: v for k, v in grade.get("passing_only_mutation", grade["mutation"]).items() if k != "details"},
        "passing_only_mutation_details": grade.get("passing_only_mutation", grade["mutation"]).get("details", []),
    }
    (bdir / f"{mid}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def run_one(
    baseline: str,
    mod_info: dict[str, Any],
    frozen_mutants: list[MutantSpec],
    runs_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    force: bool = False,
) -> list[dict[str, Any]]:
    mid = safe_mod_id(mod_info["module_import"])
    check_names = ["B3_testweaver_raw", "B3_testweaver_filtered"] if baseline == "B3_testweaver" else [baseline]
    if not force and all((runs_dir / bn / f"{mid}.json").exists() for bn in check_names):
        print(f"  [SKIP-CACHED] {baseline:20s} | {mod_info['module_import']}", flush=True)
        return [json.loads((runs_dir / bn / f"{mid}.json").read_text(encoding="utf-8")) for bn in check_names]

    src = Path(mod_info["module_path"]).read_text(encoding="utf-8", errors="replace")
    mod_import = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])

    print(f"  [RUN] {baseline:20s} | [{mod_info['domain']:9s}/{mod_info['framework']:9s}] {mod_import} ...", flush=True)

    def _invoke_once() -> tuple[str, str | None, dict[str, Any]]:
        if baseline == "B1_vanilla_llm":
            c, m = run_B1_vanilla_llm(src, mod_import, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif baseline == "B2_coverup":
            c, m = run_B2_coverup(src, mod_import, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif baseline == "B3_testweaver":
            rc_, fc_, m = run_B3_testweaver(src, mod_import, target_file, target_py, base_url, api_key, model)
            return rc_, fc_, m
        elif baseline == "B4_agentless":
            c, m = run_B4_agentless(src, mod_import, target_file, target_py, base_url, api_key, model)
            return c, None, m
        elif baseline == "B5_swe_agent":
            c, m = run_B5_swe_agent(src, mod_import, mod_info["docker_image"], base_url, api_key, model)
            return c, None, m
        elif baseline == "B6_deepseek_harness":
            c, m = run_B6_deepseek_harness(src, mod_import, mod_info["docker_image"], api_key)
            return c, None, m
        elif baseline == "B7_claude_code":
            c, m = run_B7_claude_code(src, mod_import, mod_info["docker_image"])
            return c, None, m
        elif baseline == "B8_codex_cli":
            c, m = run_B8_codex_cli(src, mod_import, mod_info["docker_image"])
            return c, None, m
        else:
            raise ValueError(f"Unknown baseline: {baseline}")

    code, filt_code, meta = _invoke_once()
    infra_retries = 0
    if _is_infra_white_sheet(code, meta):
        infra_retries = 1
        print(f"    [INFRA-RETRY 1/1] {baseline} on {mod_import} (rc={meta.get('rc')}, tok={meta.get('total_tokens')})", flush=True)
        time.sleep(2.0)
        code, filt_code, meta = _invoke_once()
    meta["infra_retry_count"] = infra_retries

    if baseline == "B3_testweaver":
        g_raw = grade_test_suite(code, mod_info, frozen_mutants)
        g_filt = grade_test_suite(filt_code or "", mod_info, frozen_mutants)
        recs = [
            save_record(runs_dir, "B3_testweaver_raw", mod_info, code, meta, g_raw),
            save_record(runs_dir, "B3_testweaver_filtered", mod_info, filt_code or "", meta, g_filt),
        ]
    else:
        grade = grade_test_suite(code, mod_info, frozen_mutants)
        recs = [save_record(runs_dir, baseline, mod_info, code, meta, grade)]

    for r in recs:
        sb = r["sandbox"]
        mu = r["mutation"]
        po_sb = r.get("passing_only_sandbox", sb)
        po_mu = r.get("passing_only_mutation", mu)
        tc = r.get("testcase_stats", _compute_testcase_stats(sb))
        gm = r["gen_meta"]
        print(
            f"    -> {r['baseline']:23s} | {sb['verdict']:14s} (TC {tc['passed']}/{tc['total']}={tc['pass_rate_pct']:5.1f}%) | "
            f"Suite: LC={sb['valid_line_coverage_pct']:5.1f}% Mut={mu['fixed_mutation_score_pct']:5.1f}% | "
            f"PassOnly: LC={po_sb['valid_line_coverage_pct']:5.1f}% BC={po_sb['valid_branch_coverage_pct']:5.1f}% "
            f"Mut={po_mu['fixed_mutation_score_pct']:5.1f}% ({po_mu['killed_total']}/{po_mu['total_fixed_mutants']}) | "
            f"Tok={gm.get('total_tokens', 0)//1000:>4d}k t={gm.get('gen_wall_sec', 0):5.1f}s",
            flush=True,
        )
    return recs


def summarize_runs(runs_dir: Path, selected_mods: list[dict[str, Any]]) -> None:
    report_baselines = [
        "B1_vanilla_llm",
        "B2_coverup",
        "B3_testweaver_raw",
        "B3_testweaver_filtered",
        "B4_agentless",
        "B5_swe_agent",
        "B6_deepseek_harness",
        "B7_claude_code",
        "B8_codex_cli",
    ]
    summary: dict[str, Any] = {}
    for domain in ("classical", "quantum"):
        dmods = [m for m in selected_mods if m["domain"] == domain]
        if not dmods:
            continue
        print(f"\n================ DUAL-PROTOCOL SUMMARY ({domain.upper()}, n={len(dmods)}) ================", flush=True)
        print(
            f"{'Baseline':23s} | {'Suite3/3':>8s} | {'S-Mut':>6s} | {'TC-Pass':>7s} | "
            f"{'PO-LCov':>7s} | {'PO-BCov':>7s} | {'PO-Mut':>6s} | {'PO-QMut':>7s} | {'PO-Cond':>7s} | {'Tok(k)':>7s} | {'Time(s)':>7s}",
            flush=True,
        )
        print("-" * 124, flush=True)
        summary[domain] = {}
        for bn in report_baselines:
            recs = []
            for m in dmods:
                p = runs_dir / bn / f"{safe_mod_id(m['module_import'])}.json"
                if p.exists():
                    recs.append(json.loads(p.read_text(encoding="utf-8")))
            if not recs:
                continue
            n = len(recs)
            pass_pct = 100.0 * sum(1 for r in recs if r["sandbox"]["verdict"] == "VALID_PASS") / n
            s_lcov = sum(r["sandbox"]["valid_line_coverage_pct"] for r in recs) / n
            s_bcov = sum(r["sandbox"]["valid_branch_coverage_pct"] for r in recs) / n
            s_mut = sum(r["mutation"]["fixed_mutation_score_pct"] for r in recs) / n
            tc_pass = sum(r.get("testcase_stats", _compute_testcase_stats(r["sandbox"]))["pass_rate_pct"] for r in recs) / n
            po_lcov = sum(r.get("passing_only_sandbox", r["sandbox"])["valid_line_coverage_pct"] for r in recs) / n
            po_bcov = sum(r.get("passing_only_sandbox", r["sandbox"])["valid_branch_coverage_pct"] for r in recs) / n
            po_mut = sum(r.get("passing_only_mutation", r["mutation"])["fixed_mutation_score_pct"] for r in recs) / n
            po_q_vals = [
                r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct")
                for r in recs
                if r.get("passing_only_mutation", r["mutation"]).get("fixed_quantum_mutation_score_pct") is not None
            ]
            po_qmut = (sum(po_q_vals) / len(po_q_vals)) if po_q_vals else None
            po_cond = sum(r.get("passing_only_mutation", r["mutation"])["cond_mutation_score_pct"] for r in recs) / n
            tok_k = sum(r["gen_meta"].get("total_tokens", 0) for r in recs) / n / 1000.0
            tsec = sum(r["gen_meta"].get("gen_wall_sec", 0.0) for r in recs) / n
            qstr = f"{po_qmut:6.1f}%" if po_qmut is not None else "    N/A"
            print(
                f"{bn:23s} | {pass_pct:7.1f}% | {s_mut:5.1f}% | {tc_pass:6.1f}% | "
                f"{po_lcov:6.1f}% | {po_bcov:6.1f}% | {po_mut:5.1f}% | {qstr} | {po_cond:6.1f}% | {tok_k:6.1f}k | {tsec:6.1f}s",
                flush=True,
            )
            summary[domain][bn] = {
                "n": n,
                "suite_pass3_pct": round(pass_pct, 2),
                "suite_valid_line_cov_pct": round(s_lcov, 2),
                "suite_valid_branch_cov_pct": round(s_bcov, 2),
                "suite_fixed_mut_pct": round(s_mut, 2),
                "testcase_pass_rate_pct": round(tc_pass, 2),
                "po_line_cov_pct": round(po_lcov, 2),
                "po_branch_cov_pct": round(po_bcov, 2),
                "po_fixed_mut_pct": round(po_mut, 2),
                "po_fixed_qmut_pct": round(po_qmut, 2) if po_qmut is not None else None,
                "po_cond_depth_pct": round(po_cond, 2),
                "avg_tokens_k": round(tok_k, 1),
                "avg_wall_sec": round(tsec, 1),
            }
    (runs_dir / "summary_latest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def regrade_cached_runs(runs_dir: Path, selected_mods: list[dict[str, Any]], mut_pool: dict[str, list[MutantSpec]], force: bool = False) -> None:
    """Re-grade all existing saved .py test suites under the uniform Dual-Protocol grader (0 LLM calls)."""
    report_baselines = [
        "B1_vanilla_llm",
        "B2_coverup",
        "B3_testweaver_raw",
        "B3_testweaver_filtered",
        "B4_agentless",
        "B5_swe_agent",
        "B6_deepseek_harness",
        "B7_claude_code",
        "B8_codex_cli",
    ]
    for m in selected_mods:
        mid = safe_mod_id(m["module_import"])
        fmuts = mut_pool[m["module_import"]]
        for bn in report_baselines:
            jp = runs_dir / bn / f"{mid}.json"
            pp = runs_dir / bn / f"{mid}.py"
            if not jp.exists():
                continue
            old = json.loads(jp.read_text(encoding="utf-8"))
            code = pp.read_text(encoding="utf-8", errors="replace") if pp.exists() else ""
            if not force and "passing_only_mutation" in old and "testcase_stats" in old:
                continue
            print(f"  [REGRADE] {bn:23s} | {m['module_import']} ...", flush=True)
            grade = grade_test_suite(code, m, fmuts)
            save_record(runs_dir, bn, m, code, old.get("gen_meta", {}), grade)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "sanity", "full"], default="sanity")
    ap.add_argument("--baselines", nargs="+", default=ALL_BASELINES)
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--regrade", action="store_true", help="Re-grade cached .py suites with Dual-Protocol grader (0 API calls)")
    args = ap.parse_args()

    env_cfg = load_env(BENCH_DIR / ".env")
    base_url = env_cfg["OPENAI_BASE_URL"]
    api_key = env_cfg["OPENAI_API_KEY"]

    manifest = json.loads((EXP_DIR / "exp1_manifest.json").read_text(encoding="utf-8"))
    raw_muts = json.loads((EXP_DIR / "exp1_frozen_mutants.json").read_text(encoding="utf-8"))
    mut_pool = {k: [MutantSpec(**m) for m in v] for k, v in raw_muts.items()}

    q_mods = manifest["quantum_modules"]
    c_mods = manifest["classical_modules"]
    all_mods = c_mods + q_mods

    if args.modules:
        selected = [m for m in all_mods if m["module_import"] in set(args.modules)]
    elif args.mode == "smoke":
        selected = [c_mods[0]]
    elif args.mode == "sanity":
        # 2 Classical + 2 Quantum (1 Qiskit + 1 PennyLane, paired with their exact 1-to-1 matched classical controls, reusing symtable!)
        q_pick = [q_mods[0], q_mods[7]]  # qiskit state_preparation + pennylane matrix_manipulation
        c_pick = [c_mods[0], c_mods[7]]  # netrc + symtable
        selected = c_pick + q_pick
    else:
        selected = all_mods

    runs_dir = EXP_DIR / "runs_deepseek"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.regrade:
        regrade_cached_runs(runs_dir, selected, mut_pool, force=args.force)
        summarize_runs(runs_dir, selected)
        return

    print(f"=== EXP1 V3 RUNNER | mode={args.mode} | modules={len(selected)} | baselines={len(args.baselines)} ===", flush=True)
    for m in selected:
        print(f"  Target: [{m['domain']:9s}/{m['framework']:9s}] {m['module_import']} (L={m['exec_lines']}, B={m['branch_headers']})", flush=True)

    for m in selected:
        fmuts = mut_pool[m["module_import"]]
        for b in args.baselines:
            run_one(b, m, fmuts, runs_dir, base_url, api_key, args.model, force=args.force)

    summarize_runs(runs_dir, selected)


if __name__ == "__main__":
    main()
