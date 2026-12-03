"""Clean-Room Leveled Fair Baselines Runner (`run_holdout_baselines.py`).

Eliminates ALL infrastructure asymmetries across compared methods:
  - `L1_plain_llm`: Full docstring-compacted source on Call 1, NO `rounds>=3` early stop, NO `12-15` fn cap.
  - `L2_coding_agent`: Full docstring-compacted source on Turn 1 (zero wasted pagination turns) + missing-line feedback.
  - `L2_qprompt`: Identical leveled `L2_coding_agent` + VERBATIM same `HIGH_LEVEL_QUANTUM_PRINCIPLES` as `L4_ours`.
  - `L3a_coverup`: Faithful CoverUp (FSE'25) AST segment loop upgraded with shared `merge_test_snippets_safe`.
  - `L3b_testweaver`: Faithful TestWeaver (ICSE'26) `slicing.py` + `next.py`, evaluated BOTH as `L3b_raw` AND
    as fair passing-only `L3b_filtered` (zero strawman!).

ALL methods share identical `budget=15`, `temperature=0.0`, `seed=42`, `enable_thinking=False`,
identical `3x` isolated sandbox (`30s` timeout), and identical OFFLINE FROZEN SHARED MUTANT POOL!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "quantum_testgen_bench"
sys.path.insert(0, str(BENCH_DIR))

from sandbox_runner import run_test_in_sandbox, get_target_module_structure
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
    HIGH_LEVEL_QUANTUM_PRINCIPLES,
    HIGH_LEVEL_CLASSICAL_PRINCIPLES,
    compact_source_with_line_numbers,
    extract_module_api_skeleton,
    merge_test_snippets_safe,
    filter_passing_test_functions,
    load_frozen_mutants,
    evaluate_against_frozen_mutants,
)


# ---------------------------------------------------------------------------
# 1. Leveled L1_plain_llm (Full Compact Source, No Early Stop, No Fn Cap)
# ---------------------------------------------------------------------------

def run_L1_leveled(
    src: str, mod_import: str, target_file: Path, target_py: Path, llm: BudgetedLLMClient
) -> tuple[str, dict]:
    compact_src = compact_source_with_line_numbers(src, max_lines=700)
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])

    sys_msg = (
        "You are an expert Python test engineer. Write comprehensive, standalone, runnable top-level `def test_*` "
        "pytest functions (do not wrap tests in classes) for the given module with thorough line/branch coverage "
        "and strong value/invariant assertions. "
        "Output ONLY a single Python code block (```python ... ```) with all necessary imports."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": (
            f"Write comprehensive pytest unit tests for module `{mod_import}` to achieve high line/branch coverage "
            f"and strong quantitative/behavioral assertions.\n\n"
            f"Target module source (docstring-compacted with exact original line numbers):\n"
            f"```python\n{compact_src}\n```"
        )},
    ]

    best_passing_code = ""
    best_passing_cov = -1.0
    last_code = ""
    rounds_meta = []

    while llm.remaining() > 0:
        reply = llm.chat(messages)
        code = extract_python_code(reply)
        if not code:
            break
        last_code = code
        messages.append({"role": "assistant", "content": reply})
        res = fast_check(code, target_file, target_py)
        rounds_meta.append({
            "call": llm.calls_used,
            "verdict": res.verdict,
            "raw_cov": res.raw_line_coverage_pct,
            "valid_cov": res.valid_line_coverage_pct,
        })
        if res.verdict == "VALID_PASS":
            if res.valid_line_coverage_pct >= best_passing_cov:
                best_passing_cov = res.valid_line_coverage_pct
                best_passing_code = code
            missing = sorted(all_exec - set(res.executed_lines))
            if res.valid_line_coverage_pct >= 97.0 or not missing:
                # One optional oracle-strengthening pass if calls remain, then done
                if len(rounds_meta) >= 2:
                    break
            if llm.remaining() <= 0:
                break
            messages.append({"role": "user", "content": (
                f"The previous suite PASSED ({res.valid_line_coverage_pct:.1f}% line, {res.valid_branch_coverage_pct:.1f}% branch). "
                f"Remaining uncovered lines (sample): {missing[:30]}.\n"
                "Expand the test suite by keeping all passing tests, covering the remaining uncovered lines/branches, "
                "and strengthening assertions to verify exact numerical/structural outputs. Return the complete updated pytest file."
            )})
        else:
            messages.append({"role": "user", "content": (
                f"Running pytest failed with verdict={res.verdict}.\nError excerpt:\n{res.error_excerpt}\n\n"
                "Fix the failing tests and return the complete corrected pytest file."
            )})

    return best_passing_code or last_code, {"rounds": rounds_meta}


# ---------------------------------------------------------------------------
# 2. Leveled L2_coding_agent & L2_qprompt (Full Compact Source on Turn 1!)
# ---------------------------------------------------------------------------

def run_L2_leveled(
    src: str,
    mod_import: str,
    target_file: Path,
    target_py: Path,
    llm: BudgetedLLMClient,
    is_quantum: bool = True,
    use_quantum_prompt: bool = False,
) -> tuple[str, dict]:
    lines = src.splitlines()
    compact_src = compact_source_with_line_numbers(src, max_lines=700)
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])

    principles = ""
    if use_quantum_prompt:
        principles = "\n" + (HIGH_LEVEL_QUANTUM_PRINCIPLES if is_quantum else HIGH_LEVEL_CLASSICAL_PRINCIPLES)

    sys_msg = (
        "You are an autonomous Python Testing Agent operating in a ReAct loop. "
        "Your goal is to write a high-coverage, strong-assertion, passing pytest test file using top-level `def test_*` "
        "functions (do not wrap tests in classes) for the target module.\n"
        f"{principles}\n"
        "On each turn, respond with ONE JSON action block (```json ... ```). To avoid JSON string-escaping issues, "
        "for `run_pytest` and `finish` you may EITHER put code in JSON OR put a ```python ... ``` block right after the JSON:\n"
        '1. ```json\n{"tool": "read_lines", "start": 1, "end": 120}\n``` (optional: inspect full raw docstrings)\n'
        '2. ```json\n{"tool": "run_pytest"}\n```\n```python\n<full pytest python code>\n```\n'
        '3. ```json\n{"tool": "finish"}\n```\n```python\n<final full pytest python code>\n```\n'
        "Always verify your final code passes with run_pytest before calling finish."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": (
            f"Target module: `{mod_import}` (total {len(lines)} lines; full executable source below with exact original line numbers).\n"
            f"```python\n{compact_src}\n```\n"
            f"You have at most {llm.max_calls} total turns. Write and iteratively improve your pytest suite now."
        )},
    ]

    best_passing_code = ""
    best_passing_cov = -1.0
    last_code = ""
    trace_log = []

    while llm.remaining() > 0:
        reply = llm.chat(messages)
        if not reply:
            break
        messages.append({"role": "assistant", "content": reply})

        action = None
        # Extract ```python ... ``` explicitly first (never let a closing ``` from ```json confuse untagged block regex!)
        py_tagged = re.findall(r"```(?:python|py)\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
        if py_tagged:
            fenced_py = max((b.strip() for b in py_tagged), key=len)
        else:
            # Strip ```json ... ``` blocks before falling back to untagged extract_python_code
            no_json = re.sub(r"```json\s*\n.*?```", "", reply, flags=re.DOTALL | re.IGNORECASE)
            fenced_py = extract_python_code(no_json)
        jblocks = re.findall(r"```json\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
        if not jblocks:
            jblocks = re.findall(r"```\s*\n(\s*\{.*?\})\s*```", reply, flags=re.DOTALL)
        for jb in jblocks:
            try:
                parsed = json.loads(jb.strip())
                if isinstance(parsed, dict) and "tool" in parsed:
                    action = parsed
                    break
            except Exception:
                # Tolerate minor JSON escaping error if tool name is recognizable & fenced python block exists
                m_tool = re.search(r'"tool"\s*:\s*"(run_pytest|finish|read_lines)"', jb)
                if m_tool and fenced_py:
                    action = {"tool": m_tool.group(1), "code": fenced_py}
                    break

        if action is None:
            if fenced_py:
                action = {"tool": "run_pytest", "code": fenced_py}
            else:
                messages.append({"role": "user", "content": "Invalid action format. Please respond with a ```json ... ``` tool call (and ```python ... ``` block for code)."})
                continue

        tool = action.get("tool")
        if tool in ("run_pytest", "finish") and not action.get("code") and fenced_py:
            action["code"] = fenced_py
        if tool == "read_lines":
            s = max(1, int(action.get("start", 1)))
            e = min(len(lines), int(action.get("end", s + 120)))
            snippet = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
            trace_log.append({"call": llm.calls_used, "tool": "read_lines", "range": [s, e]})
            messages.append({"role": "user", "content": f"Lines {s}-{e}:\n```python\n{snippet}\n```\nRemaining turns: {llm.remaining()}."})
        elif tool == "run_pytest":
            code = action.get("code", "")
            last_code = code
            res = fast_check(code, target_file, target_py)
            trace_log.append({
                "call": llm.calls_used, "tool": "run_pytest",
                "verdict": res.verdict, "raw_cov": res.raw_line_coverage_pct,
                "valid_cov": res.valid_line_coverage_pct,
            })
            if res.verdict == "VALID_PASS" and res.valid_line_coverage_pct >= best_passing_cov:
                best_passing_cov = res.valid_line_coverage_pct
                best_passing_code = code
            missing = sorted(all_exec - set(res.executed_lines))
            obs = (
                f"pytest verdict={res.verdict}, line_coverage={res.raw_line_coverage_pct}%, "
                f"branch_coverage={res.raw_branch_coverage_pct}%, "
                f"executed_lines={res.executed_lines_count}/{res.total_executable_lines}, "
                f"missing_lines_sample={missing[:25]}.\n"
            )
            if res.verdict != "VALID_PASS":
                obs += f"Error:\n{res.error_excerpt}\n"
            obs += f"Remaining turns: {llm.remaining()}. Expand coverage & strengthen assertions or call finish."
            messages.append({"role": "user", "content": obs})
        elif tool == "finish":
            code = action.get("code", "") or best_passing_code or last_code
            trace_log.append({"call": llm.calls_used, "tool": "finish"})
            if code:
                res = fast_check(code, target_file, target_py)
                if res.verdict == "VALID_PASS":
                    best_passing_code = code
            break
        else:
            messages.append({"role": "user", "content": f"Unknown tool `{tool}`. Use read_lines, run_pytest, or finish."})

    return best_passing_code or last_code, {"agent_trace": trace_log, "use_quantum_prompt": use_quantum_prompt}


# ---------------------------------------------------------------------------
# 3. Leveled L3a_coverup (Same Safe Merger + API Skeleton Context!)
# ---------------------------------------------------------------------------

def run_L3a_leveled(
    src: str, mod_import: str, target_file: Path, target_py: Path, llm: BudgetedLLMClient
) -> tuple[str, dict]:
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    api_skeleton = extract_module_api_skeleton(src, max_chars=2400)
    covered_so_far: set[int] = set()
    accepted_snippets: list[str] = []
    seg_logs = []

    segments = extract_ast_segments(src, all_exec)
    if not segments:
        segments = [{"name": "_module", "start": 1, "end": len(src.splitlines()), "missing": sorted(all_exec), "code": compact_source_with_line_numbers(src)}]

    sys_msg = (
        "You are CoverUp, an automated Python test generator. Write standalone top-level `def test_*` pytest functions "
        "(do not wrap tests in classes) covering the specified missing lines in the given code segment with meaningful "
        "assertions. Clean up after tests to avoid state pollution. Output ONLY a single ```python ... ``` code block."
    )

    for seg in segments:
        if llm.remaining() <= 0:
            break
        seg_missing = sorted(set(seg["missing"]) - covered_so_far)
        if not seg_missing:
            continue

        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": (
                f"Module `{mod_import}`, segment `{seg['name']}`.\n"
                f"Module API skeleton:\n```python\n{api_skeleton}\n```\n"
                f"Missing lines to cover: {seg_missing[:25]}\n\n"
                f"```python\n{seg['code'][:6000]}\n```\n"
                "Write self-contained pytest test(s) that pass and execute the missing lines."
            )},
        ]
        attempts = 0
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
                "seg": seg["name"], "attempt": attempts,
                "verdict": res.verdict, "new_lines": len(new_hits),
            })
            if res.verdict == "VALID_PASS" and len(new_hits) > 0:
                accepted_snippets.append(code)
                covered_so_far |= set(res.executed_lines)
                break
            elif res.verdict != "VALID_PASS":
                messages.append({"role": "user", "content": (
                    f"Executing the test failed ({res.verdict}):\n{res.error_excerpt}\n"
                    "Please fix the test so it passes and covers the missing lines."
                )})
            else:
                still_miss = sorted(set(seg_missing) - covered_so_far)
                messages.append({"role": "user", "content": (
                    f"The test passed, but did not increase coverage! Still missing lines: {still_miss[:20]}.\n"
                    "Modify the test to execute those missing lines."
                )})

    # Upgraded to the EXACT SAME collision-safe `__future__`-hoisting AST merger as L4_ours!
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
    return final_code, {"segments_attempted": len(seg_logs), "accepted_segments": len(accepted_snippets), "log": seg_logs}


# ---------------------------------------------------------------------------
# 4. Leveled L3b_testweaver (Produces BOTH L3b_raw & Fair L3b_filtered!)
# ---------------------------------------------------------------------------

def run_L3b_leveled(
    src: str, mod_import: str, target_file: Path, target_py: Path, llm: BudgetedLLMClient
) -> tuple[str, str, dict]:
    """Authentic TestWeaver (ICSE'26) using full compact source on Phase 1 & safe merger.
    Returns (raw_merged_code, fair_filtered_code, telemetry)."""
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    compact_src = compact_source_with_line_numbers(src, max_lines=700)
    all_tests: list[str] = []
    passing_only_tests: list[str] = []
    covered_lines_raw: set[int] = set()
    executed_records: list[dict[str, Any]] = []

    tw_telemetry = {
        "phase1_seed_calls": 0,
        "phase2_slice_calls": 0,
        "phase3_trace_calls": 0,
        "masked_object_annotations": 0,
        "no_change_annotations": 0,
        "assertion_error_accepted_count": 0,
        "passing_segments_count": 0,
    }

    sys_msg = (
        "You are an expert Python regression test generator. Output ONLY a single standalone ```python ... ``` block "
        "containing all required imports and top-level `def test_*` pytest function(s) (do not wrap tests in classes)."
    )

    p1_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": (
            f"Generate initial pytest test functions for module `{mod_import}` covering core functionality.\n\n"
            f"```python\n{compact_src}\n```"
        )},
    ]
    for _ in range(min(2, llm.remaining())):
        tw_telemetry["phase1_seed_calls"] += 1
        reply = llm.chat(p1_msgs)
        code = extract_python_code(reply)
        if not code:
            break
        p1_msgs.append({"role": "assistant", "content": reply})
        p1_msgs.append({"role": "user", "content": "Generate another distinct set of pytest test functions covering different branches of the module."})
        res = fast_check(code, target_file, target_py)
        if res.verdict in ("VALID_PASS", "ASSERTION_FAIL"):
            if res.verdict == "ASSERTION_FAIL":
                tw_telemetry["assertion_error_accepted_count"] += 1
            else:
                passing_only_tests.append(code)
            all_tests.append(code)
            covered_lines_raw |= set(res.executed_lines)
            executed_records.append({"code": code, "executed_lines": res.executed_lines})

    src_lines = src.splitlines()
    missing_list = sorted(all_exec - covered_lines_raw)
    step = max(1, len(missing_list) // max(1, llm.remaining()))
    target_lines = missing_list[::step]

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
            prompt += f"\nClosely related existing test:\n```python\n{closest_test[:2000]}\n```\n"
        prompt += (
            f"\nProgram slice with execution trace annotations:\n```python\n{annotated_code[:5500]}\n```\n"
            f"Analyze why line {tgt_ln} was not executed and output a new standalone ```python ... ``` pytest test."
        )
        reply = llm.chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}])
        code = extract_python_code(reply)
        if not code:
            continue
        res = fast_check(code, target_file, target_py)
        if res.verdict in ("VALID_PASS", "ASSERTION_FAIL"):
            if res.verdict == "ASSERTION_FAIL":
                tw_telemetry["assertion_error_accepted_count"] += 1
            else:
                passing_only_tests.append(code)
            all_tests.append(code)
            covered_lines_raw |= set(res.executed_lines)
            executed_records.append({"code": code, "executed_lines": res.executed_lines})

    tw_telemetry["passing_segments_count"] = len(passing_only_tests)
    raw_merged = merge_test_snippets_safe(all_tests)

    # Fair filtered version: extract ONLY passing functions from all_tests (never penalizes 1 bad assert across whole file!)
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

    return raw_merged, filtered_merged, tw_telemetry


# ---------------------------------------------------------------------------
# 5. Main Orchestrator
# ---------------------------------------------------------------------------

def _grade_and_save(
    out_dir: Path,
    subj: dict,
    method_id: str,
    gen_code: str,
    gen_sec: float,
    llm_stats: dict,
    extra_meta: dict,
    frozen_mutants_path: Path,
    with_mutation: bool,
):
    mod = subj["module_import"]
    safe = mod.replace(".", "__")
    target_file = Path(subj["abs_path"])
    target_py = Path(sys.executable) if subj["venv"] == "system" else (ROOT / subj["venv"] / "Scripts" / "python.exe")

    test_out = out_dir / f"test_{safe}__{method_id}.py"
    test_out.write_text(gen_code or "# empty\n", encoding="utf-8")

    if gen_code and gen_code.strip():
        sbx = run_test_in_sandbox(gen_code, target_file, target_py, rerun_count=3, timeout_sec=30)
    else:
        sbx = run_test_in_sandbox("def test_empty(): assert False, 'empty'\n", target_file, target_py, rerun_count=1, timeout_sec=10)

    mut_res = None
    if with_mutation:
        muts = load_frozen_mutants(frozen_mutants_path, mod)
        mut_res = evaluate_against_frozen_mutants(
            gen_code or "",
            mod,
            target_py,
            muts,
            executed_lines=set(sbx.executed_lines),
            suite_valid_pass=(sbx.verdict == "VALID_PASS"),
            timeout_sec=45,
            max_workers=2,
        )

    rec = {
        "domain": subj["domain"],
        "framework": subj["framework"],
        "module_import": mod,
        "method": method_id,
        "gen_wall_sec": gen_sec,
        "llm_stats": llm_stats,
        "method_meta": extra_meta,
        "sandbox": asdict(sbx),
        "frozen_mutation": {k: v for k, v in mut_res.items() if k != "details"} if mut_res else None,
        "frozen_mutation_details": mut_res.get("details") if mut_res else None,
    }
    ckpt = out_dir / f"{safe}__{method_id}.json"
    ckpt.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    m_str = (
        f"fixMut={rec['frozen_mutation']['fixed_mutation_score_pct']:5.1f}% "
        f"(Q={rec['frozen_mutation']['quantum_killed']}/{rec['frozen_mutation']['quantum_fixed_mutants']}, "
        f"C={rec['frozen_mutation']['classical_killed']}/{rec['frozen_mutation']['classical_fixed_mutants']}, "
        f"cond={rec['frozen_mutation']['cond_mutation_score_pct']:5.1f}%)"
        if rec["frozen_mutation"] else "mut=N/A"
    )
    print(
        f"  [DONE] ({subj['domain']:9s}) {method_id:15s} | {mod[-42:]:42s} | "
        f"{sbx.verdict:12s} | vL={sbx.valid_line_coverage_pct:5.1f}% vB={sbx.valid_branch_coverage_pct:5.1f}% | "
        f"{m_str} | tok={llm_stats['total_tokens']:6d} | calls={llm_stats['calls_used']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--budget", type=int, default=15)
    ap.add_argument("--methods", default="L1_plain_llm,L2_coding_agent,L2_qprompt,L3a_coverup,L3b_testweaver")
    ap.add_argument("--only-domain", choices=["ALL", "QUANTUM", "CLASSICAL"], default="ALL")
    ap.add_argument("--only-module", default="")
    ap.add_argument("--with-mutation", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--holdout-dir", default=str(BENCH_DIR / "cleanroom_holdout_v1"))
    ap.add_argument("--out-subdir", default="runs_deepseek_b15")
    args = ap.parse_args()

    env = load_env(BENCH_DIR / ".env")
    base_url = env.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    api_key = env.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    assert base_url and api_key, "Missing OPENAI_BASE_URL / OPENAI_API_KEY"

    holdout_dir = Path(args.holdout_dir)
    manifest = json.loads((holdout_dir / "holdout_20q_10c_manifest.json").read_text(encoding="utf-8"))
    frozen_mutants_path = holdout_dir / "holdout_frozen_mutants.json"
    out_dir = holdout_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    subjects = manifest["quantum_modules"] + manifest["classical_modules"]
    if args.only_domain != "ALL":
        subjects = [s for s in subjects if s["domain"] == args.only_domain]
    if args.only_module:
        subjects = [s for s in subjects if args.only_module in s["module_import"]]

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    print(f"=== Clean-Room Leveled Baselines: {methods} on {len(subjects)} holdout modules (model={args.model}, budget={args.budget}) ===", flush=True)

    for idx, subj in enumerate(subjects, 1):
        mod = subj["module_import"]
        safe = mod.replace(".", "__")
        target_file = Path(subj["abs_path"])
        target_py = Path(sys.executable) if subj["venv"] == "system" else (ROOT / subj["venv"] / "Scripts" / "python.exe")
        src = target_file.read_text(encoding="utf-8", errors="replace")
        is_q = (subj["domain"] == "QUANTUM")

        for m_name in methods:
            if m_name == "L3b_testweaver":
                ck_raw = out_dir / f"{safe}__L3b_raw.json"
                ck_flt = out_dir / f"{safe}__L3b_filtered.json"
                if ck_raw.exists() and ck_flt.exists() and not args.overwrite:
                    print(f"[{idx:2d}/{len(subjects)}] [SKIP] L3b_raw+filtered | {mod}", flush=True)
                    continue
                llm = BudgetedLLMClient(base_url, api_key, args.model, max_calls=args.budget, temperature=0.0)
                t0 = time.perf_counter()
                raw_code, flt_code, meta = run_L3b_leveled(src, mod, target_file, target_py, llm)
                sec = round(time.perf_counter() - t0, 2)
                _grade_and_save(out_dir, subj, "L3b_raw", raw_code, sec, llm.stats(), meta, frozen_mutants_path, args.with_mutation)
                _grade_and_save(out_dir, subj, "L3b_filtered", flt_code, sec, llm.stats(), meta, frozen_mutants_path, args.with_mutation)
                continue

            ckpt = out_dir / f"{safe}__{m_name}.json"
            if ckpt.exists() and not args.overwrite:
                print(f"[{idx:2d}/{len(subjects)}] [SKIP] {m_name:15s} | {mod}", flush=True)
                continue

            llm = BudgetedLLMClient(base_url, api_key, args.model, max_calls=args.budget, temperature=0.0)
            t0 = time.perf_counter()
            if m_name == "L1_plain_llm":
                code, meta = run_L1_leveled(src, mod, target_file, target_py, llm)
            elif m_name == "L2_coding_agent":
                code, meta = run_L2_leveled(src, mod, target_file, target_py, llm, is_quantum=is_q, use_quantum_prompt=False)
            elif m_name == "L2_qprompt":
                code, meta = run_L2_leveled(src, mod, target_file, target_py, llm, is_quantum=is_q, use_quantum_prompt=True)
            elif m_name == "L3a_coverup":
                code, meta = run_L3a_leveled(src, mod, target_file, target_py, llm)
            else:
                raise ValueError(f"Unknown method: {m_name}")
            sec = round(time.perf_counter() - t0, 2)
            _grade_and_save(out_dir, subj, m_name, code, sec, llm.stats(), meta, frozen_mutants_path, args.with_mutation)


if __name__ == "__main__":
    main()
