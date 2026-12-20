"""Unified Phase 3 Empirical Diagnostic Runner: 4 Baselines under Identical Fair Budget.

Baselines (from `quantum_testgen_selection/experiment_protocol.json`):
  - L1_plain_llm    : Bare LLM prompting + basic error-repair loop (no coverage map / no trace).
  - L2_coding_agent : Transparent open-source ReAct Coding Agent (read_lines, inspect_symbol, run_pytest, finish).
  - L3a_coverup     : CoverUp (FSE 2025) faithful loop: AST segmenting + missing-line/branch coverage feedback
                      + get_info lookup + pass-and-coverage-gain acceptance + integration check.
  - L3b_testweaver  : TestWeaver (ICSE 2026) faithful 3-phase pipeline importing authentic `slicing.py` and
                      `next.py` (`execute_and_trace`) directly from `baselines/TestWeaver/scripts/utils/codetransform/`,
                      measuring exact `<... object>` masking and `# NO_CHANGE` blindness on Classical vs Quantum code!

All 4 baselines are strictly evaluated by the identical Phase 2 Quantum-Aware Isolated Sandbox (`sandbox_runner.py`)
and Classical+Quantum AST Mutator (`quantum_mutator.py`). Supports per-(module, baseline) checkpoint resume.
"""
from __future__ import annotations

import argparse
import ast
import csv
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from token_guard import active, AccountingError
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "quantum_testgen_bench"
TW_SCRIPTS = ROOT / "baselines" / "TestWeaver" / "scripts"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(TW_SCRIPTS))

from quantum_mutator import evaluate_mutation_score, generate_mutants
from sandbox_runner import get_target_module_structure, run_test_in_sandbox

# Import authentic TestWeaver (ICSE 2026) slicing; execute_and_trace runs in target_py subprocess for exact env isolation
from utils.codetransform import slicing as tw_slicing


def run_tw_trace_subprocess(trace_input: str, target_py: Path, timeout_sec: int = 15) -> str:
    """Invoke authentic TestWeaver `utils.codetransform.next.execute_and_trace` inside target_py subprocess."""
    driver = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(TW_SCRIPTS)!r})\n"
        "from utils.codetransform.next import execute_and_trace\n"
        "src = Path(sys.argv[1]).read_text(encoding='utf-8')\n"
        "out = execute_and_trace(src)\n"
        "Path(sys.argv[2]).write_text(out, encoding='utf-8')\n"
    )
    with tempfile.TemporaryDirectory(prefix="tw_trace_") as td:
        td_p = Path(td)
        in_f = td_p / "in.py"
        out_f = td_p / "out.txt"
        drv_f = td_p / "drv.py"
        in_f.write_text(trace_input, encoding="utf-8")
        drv_f.write_text(driver, encoding="utf-8")
        try:
            subprocess.run([str(target_py), str(drv_f), str(in_f), str(out_f)], capture_output=True, text=True, timeout=timeout_sec)
            if out_f.exists():
                return out_f.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return f"# trace subprocess failed: {e}\n{trace_input}"
    return trace_input


# ---------------------------------------------------------------------------
# 1. OpenAI-Compatible Client (Zero External SDK Dependency + Full Token Accounting)
# ---------------------------------------------------------------------------

def load_env(env_path: Path) -> dict[str, str]:
    out = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


class BudgetedLLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        max_calls: int,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_calls = max_calls
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens  # None -> omit max_tokens so vLLM uses exact native maximum output ceiling
        self.calls_used = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.length_truncations = 0
        self.returned_models: set[str] = set()
        self.system_fingerprints: set[str] = set()
        self.wall_sec = 0.0
        self.error_count = 0
        self.errors: list[str] = []
        self._stream_supported = True

    def remaining(self) -> int:
        if active.get() and active.get().stopped:
            return 0
        return max(0, self.max_calls - self.calls_used)

    @staticmethod
    def _parse_sse_stream(resp) -> dict[str, Any]:
        """Parse OpenAI-compatible SSE stream into a standard chat completion dict."""
        content_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        model = None
        fingerprint = None
        finish_reason = None
        usage: dict[str, Any] = {}
        raw_non_sse: list[str] = []

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.startswith("data:"):
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except Exception:
                    continue
                if chunk.get("model"):
                    model = chunk["model"]
                if chunk.get("system_fingerprint"):
                    fingerprint = chunk["system_fingerprint"]
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(str(delta["content"]))
                    for tc in (delta.get("tool_calls") or []):
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_by_idx.setdefault(idx, {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        })
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        if tc.get("type"):
                            entry["type"] = tc["type"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
            else:
                raw_non_sse.append(line)

        if not content_parts and not tool_calls_by_idx and raw_non_sse:
            # Server ignored stream=True and returned plain JSON
            return json.loads("".join(raw_non_sse))

        msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
        if tool_calls_by_idx:
            msg["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
        return {
            "model": model,
            "system_fingerprint": fingerprint,
            "usage": usage,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        }

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        if self.calls_used >= self.max_calls:
            return ""
        eff_max_tokens = max_tokens if max_tokens is not None else (self.max_tokens if self.max_tokens is not None else 16384)
        body_dict: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": eff_max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        guard = active.get()
        if guard and not guard.admit(body_dict):
            return ""
        self.calls_used += 1
        if self._stream_supported and guard is None:
            body_dict["stream"] = True
            body_dict["stream_options"] = {"include_usage": True}

        url = f"{self.base_url}/chat/completions"
        last_err = None
        count_504 = 0
        for attempt in range(5):
            if attempt > 0:
                time.sleep(min(20, 2 ** attempt))
            payload = json.dumps(body_dict).encode("utf-8")
            t0 = time.perf_counter()
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "quantum-testgen-eval/1.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    if body_dict.get("stream"):
                        data = self._parse_sse_stream(resp)
                    else:
                        data = json.loads(resp.read().decode("utf-8"))
                self.wall_sec += time.perf_counter() - t0
                if data.get("model"):
                    self.returned_models.add(str(data["model"]))
                if data.get("system_fingerprint"):
                    self.system_fingerprints.add(str(data["system_fingerprint"]))
                usage = data.get("usage") or {}
                if guard:
                    guard.settle(usage)
                    guard.note_finish(data)
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                det = usage.get("completion_tokens_details") or {}
                self.reasoning_tokens += int(det.get("reasoning_tokens") or 0)
                choice = data["choices"][0]
                if choice.get("finish_reason") == "length":
                    self.length_truncations += 1
                msg = choice["message"]
                time.sleep(0.8)  # Polite pacing to avoid openresty HTTP 429
                return (msg.get("content") or "").strip()
            except urllib.error.HTTPError as e:
                if guard:
                    raise AccountingError(f"HTTP {e.code}, no verified usage; retry disabled") from e
                body_err = e.read().decode("utf-8", errors="replace")[:200]
                last_err = f"HTTP {e.code}: {body_err}"
                if e.code in (400, 422) and body_dict.get("stream"):
                    # Gateway rejected stream / stream_options -> cleanly fall back to non-streaming
                    self._stream_supported = False
                    body_dict.pop("stream", None)
                    body_dict.pop("stream_options", None)
                    continue
                if e.code == 504:
                    count_504 += 1
                    if count_504 >= 2:
                        break  # Cap 504 retries at 2 attempts instead of wasting 15 min x5
                if e.code == 429:
                    time.sleep(5 * (attempt + 1))
            except Exception as e:
                if guard:
                    raise AccountingError("invalid or interrupted response; retry disabled") from e
                last_err = e
        self.error_count += 1
        self.errors.append(str(last_err)[:220])
        print(f"    [LLM ERROR] {last_err}", flush=True)
        return ""

    def stats(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "returned_models": sorted(self.returned_models),
            "system_fingerprints": sorted(self.system_fingerprints),
            "calls_used": self.calls_used,
            "max_calls": self.max_calls,
            "max_tokens_setting": "SERVER_NATIVE_MAX" if self.max_tokens is None else self.max_tokens,
            "temperature": self.temperature,
            "seed": self.seed,
            "enable_thinking": False,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "length_truncations": self.length_truncations,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "llm_wall_sec": round(self.wall_sec, 2),
        }


# ---------------------------------------------------------------------------
# 2. Code Extraction, AST Helpers & Fast Single-Run Execution
# ---------------------------------------------------------------------------

def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest valid python block containing 'def test_'
        test_blocks = [b.strip() for b in blocks if "def test_" in b]
        if test_blocks:
            return max(test_blocks, key=len)
        return max((b.strip() for b in blocks), key=len)
    if "def test_" in text:
        idx = text.find("import ")
        if idx == -1:
            idx = text.find("from ")
        if idx == -1:
            idx = text.find("def test_")
        return text[idx:].strip()
    return ""


def numbered_code(src: str, max_lines: int = 750) -> str:
    lines = src.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"# ... (truncated, total {len(src.splitlines())} lines)"]
    return "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(lines))


def extract_ast_segments(src: str, missing_lines: set[int]) -> list[dict[str, Any]]:
    """CoverUp-style AST segmentation: functions & class methods containing uncovered lines."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    lines = src.splitlines()
    imports = [
        lines[n.lineno - 1]
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom)) and hasattr(n, "lineno")
    ]
    header = "\n".join(imports[:25])
    segs = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            s, e = node.lineno, getattr(node, "end_lineno", node.lineno)
            miss = sorted(l for l in missing_lines if s <= l <= e)
            if miss:
                code = header + "\n\n" + "\n".join(f"{i}: {lines[i-1]}" for i in range(s, min(e, len(lines)) + 1))
                segs.append({"name": node.name, "start": s, "end": e, "missing": miss, "code": code})
        elif isinstance(node, ast.ClassDef):
            cls_head = lines[node.lineno - 1]
            init_code = ""
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    is_, ie_ = item.lineno, getattr(item, "end_lineno", item.lineno)
                    init_code = "\n".join(f"{i}: {lines[i-1]}" for i in range(is_, min(ie_, len(lines)) + 1))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    s, e = item.lineno, getattr(item, "end_lineno", item.lineno)
                    miss = sorted(l for l in missing_lines if s <= l <= e)
                    if miss:
                        body = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, min(e, len(lines)) + 1))
                        code = f"{header}\n\n{node.lineno}: {cls_head}\n{init_code}\n    ...\n{body}"
                        segs.append({"name": f"{node.name}.{item.name}", "start": s, "end": e, "missing": miss, "code": code})
    # Prioritize public functions/classes/methods before private `_Class` or `_helper` methods
    def _is_private(seg_name: str) -> int:
        parts = seg_name.split(".")
        for p in parts:
            if p.startswith("_") and not (p.startswith("__") and p.endswith("__")):
                return 1
        return 0

    segs.sort(key=lambda x: (_is_private(x["name"]), -len(x["missing"])))
    return segs


def merge_test_snippets(snippets: list[str]) -> str:
    """Safely merge multiple pytest files by deduplicating function names."""
    if not snippets:
        return ""
    merged = []
    fn_counter = 0
    for idx, code in enumerate(snippets):
        if not code.strip():
            continue
        # Rename test functions uniquely to prevent name collisions
        def _rename(m):
            nonlocal fn_counter
            fn_counter += 1
            return f"def {m.group(1)}_seg{idx}_{fn_counter}("
        renamed = re.sub(r"\bdef\s+(test_\w+)\s*\(", _rename, code)
        merged.append(f"# === Segment {idx} ===\n{renamed}\n")
    return "\n".join(merged)


def fast_check(test_code: str, target_file: Path, target_python: Path):
    """Single-run isolated check used inside generation feedback loops (final grading always uses 3x!)."""
    return run_test_in_sandbox(test_code, target_file, target_python, rerun_count=1, timeout_sec=35)


# ---------------------------------------------------------------------------
# 3. Baseline Implementations (L1, L2, L3a, L3b) — Strictly Same Budget!
# ---------------------------------------------------------------------------

def run_L1_plain_llm(src: str, mod_import: str, target_file: Path, target_py: Path, llm: BudgetedLLMClient) -> tuple[str, dict]:
    """L1: Bare LLM prompting + basic error-repair loop."""
    sys_msg = (
        "You are an expert Python test engineer. Write standalone, runnable pytest unit tests for the given module. "
        "Keep the test suite concise and focused (at most 12-15 targeted test functions; avoid repetitive boilerplate). "
        "Output ONLY a single Python code block (```python ... ```) with all necessary imports."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": (
            f"Write comprehensive pytest unit tests for module `{mod_import}` to achieve high line/branch coverage "
            f"and strong assertions.\n\n```python\n{numbered_code(src)}\n```"
        )},
    ]
    best_code = ""
    best_pass = False
    rounds_meta = []

    while llm.remaining() > 0:
        reply = llm.chat(messages)
        code = extract_python_code(reply)
        if not code:
            break
        messages.append({"role": "assistant", "content": reply})
        res = fast_check(code, target_file, target_py)
        rounds_meta.append({"call": llm.calls_used, "verdict": res.verdict, "raw_cov": res.raw_line_coverage_pct})
        if res.verdict == "VALID_PASS":
            best_code = code
            best_pass = True
            if llm.remaining() <= 0 or len(rounds_meta) >= 3:
                break
            messages.append({"role": "user", "content": (
                "The previous tests passed. Expand the test file by keeping all passing tests and adding more tests "
                "for uncovered functions, branches, and edge cases. Return the complete updated pytest file."
            )})
        else:
            if not best_pass and res.verdict != "SYNTAX_OR_IMPORT_ERROR":
                best_code = code
            elif not best_code:
                best_code = code
            messages.append({"role": "user", "content": (
                f"Running pytest failed with verdict={res.verdict}.\nError excerpt:\n{res.error_excerpt}\n\n"
                "Fix the failing tests and return the complete corrected pytest file."
            )})
    return best_code, {"rounds": rounds_meta}


def run_L2_coding_agent(src: str, mod_import: str, target_file: Path, target_py: Path, llm: BudgetedLLMClient) -> tuple[str, dict]:
    """L2: Transparent Open-Source ReAct Coding Agent with file/symbol/pytest tools under identical LLM call budget."""
    lines = src.splitlines()
    sys_msg = (
        "You are an autonomous Python Testing Agent operating in a ReAct loop. "
        "Your goal is to write a high-coverage, strong, passing pytest test file for the target module.\n"
        "On each turn, respond with ONE JSON action block (```json ... ```) using one of these tools:\n"
        '1. {"tool": "read_lines", "start": 1, "end": 120}\n'
        '2. {"tool": "run_pytest", "code": "<full pytest python code>"}\n'
        '3. {"tool": "finish", "code": "<final full pytest python code>"}\n'
        "Always test your code with run_pytest before calling finish."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": (
            f"Target module: `{mod_import}` (total {len(lines)} lines).\n"
            f"First 120 lines preview:\n```python\n" + "\n".join(f"{i+1:4d}: {lines[i]}" for i in range(min(120, len(lines)))) + "\n```\n"
            f"You have at most {llm.max_calls} total turns. Start inspecting or testing now."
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
        jblocks = re.findall(r"```(?:json)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
        for jb in jblocks:
            try:
                action = json.loads(jb.strip())
                if isinstance(action, dict) and "tool" in action:
                    break
            except Exception:
                continue

        if action is None:
            # Fallback: extract python code block directly and test it
            code = extract_python_code(reply)
            if code:
                action = {"tool": "run_pytest", "code": code}
            else:
                messages.append({"role": "user", "content": "Invalid action format. Please respond with a ```json ... ``` tool call."})
                continue

        tool = action.get("tool")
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
            trace_log.append({"call": llm.calls_used, "tool": "run_pytest", "verdict": res.verdict, "raw_cov": res.raw_line_coverage_pct})
            if res.verdict == "VALID_PASS" and res.valid_line_coverage_pct >= best_passing_cov:
                best_passing_cov = res.valid_line_coverage_pct
                best_passing_code = code
            obs = (
                f"pytest verdict={res.verdict}, line_coverage={res.raw_line_coverage_pct}%, "
                f"executed_lines={res.executed_lines_count}/{res.total_executable_lines}.\n"
            )
            if res.verdict != "VALID_PASS":
                obs += f"Error:\n{res.error_excerpt}\n"
            obs += f"Remaining turns: {llm.remaining()}. Improve coverage/assertions or call finish."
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

    return best_passing_code or last_code, {"agent_trace": trace_log}


def run_L3a_coverup(src: str, mod_import: str, target_file: Path, target_py: Path, llm: BudgetedLLMClient) -> tuple[str, dict]:
    """L3a: CoverUp (FSE 2025) faithful loop: AST segments -> targeted missing lines -> pass & cov_gain acceptance."""
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    covered_so_far: set[int] = set()
    accepted_snippets: list[str] = []
    seg_logs = []

    segments = extract_ast_segments(src, all_exec)
    if not segments:
        segments = [{"name": "_module", "start": 1, "end": len(src.splitlines()), "missing": sorted(all_exec), "code": numbered_code(src)}]

    sys_msg = (
        "You are CoverUp, an automated Python test generator. Write a standalone pytest test function covering "
        "the specified missing lines in the given code segment. Make VERY SURE to clean up after the test to avoid "
        "state pollution. Output ONLY a single ```python ... ``` code block."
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
                f"Missing lines to cover: {seg_missing[:25]}\n\n"
                f"```python\n{seg['code'][:6000]}\n```\n"
                "Write a self-contained pytest test that passes and executes the missing lines."
            )},
        ]
        # Up to 3 attempts per segment within global budget
        attempts = 0
        seg_accepted = False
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
                "seg": seg["name"],
                "attempt": attempts,
                "verdict": res.verdict,
                "new_lines": len(new_hits),
            })
            # CoverUp exact acceptance rule: PASS AND coverage gain > 0!
            if res.verdict == "VALID_PASS" and len(new_hits) > 0:
                accepted_snippets.append(code)
                covered_so_far |= set(res.executed_lines)
                seg_accepted = True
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
        if not seg_accepted and not accepted_snippets and llm.remaining() == 0:
            pass

    final_code = merge_test_snippets(accepted_snippets)
    # CoverUp final integration check: drop any conflicting segment if merged suite fails
    if final_code and len(accepted_snippets) > 1:
        chk = fast_check(final_code, target_file, target_py)
        if chk.verdict != "VALID_PASS":
            # Keep individually passing subset greedily
            safe = []
            for s in accepted_snippets:
                cand = merge_test_snippets(safe + [s])
                if fast_check(cand, target_file, target_py).verdict == "VALID_PASS":
                    safe.append(s)
            final_code = merge_test_snippets(safe)
    return final_code, {"segments_attempted": len(seg_logs), "accepted_segments": len(accepted_snippets), "log": seg_logs}


def run_L3b_testweaver(src: str, mod_import: str, target_file: Path, target_py: Path, llm: BudgetedLLMClient) -> tuple[str, dict]:
    """L3b: TestWeaver (ICSE 2026) authentic 3-phase pipeline using real `slicing.py` & `next.py` (`execute_and_trace`).

    Also records exact quantum-blindness telemetry from authentic `TestWeaver` in-line trace annotations:
      - `masked_object_count`: occurrences of `<TypeName object>` produced by `next.py#L30`
      - `no_change_count`: occurrences of `NO_CHANGE` produced by `next.py#L213`
    """
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    all_tests: list[str] = []
    covered_lines_raw: set[int] = set()  # Note: original TestWeaver counts AssertionError lines as covered!
    executed_records: list[dict[str, Any]] = []

    tw_telemetry = {
        "phase1_seed_calls": 0,
        "phase2_slice_calls": 0,
        "phase3_trace_calls": 0,
        "masked_object_annotations": 0,
        "no_change_annotations": 0,
        "sample_blind_annotations": [],
        "assertion_error_accepted_count": 0,
    }

    sys_msg = (
        "You are an expert Python regression test generator. Output ONLY a single standalone ```python ... ``` block "
        "containing all required imports and pytest test function(s)."
    )

    # --- Phase 1: Seed test generation (2 calls) ---
    p1_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": (
            f"Generate an initial pytest test function for module `{mod_import}` covering core functionality.\n\n"
            f"```python\n{numbered_code(src, max_lines=220)}\n```"
        )},
    ]
    for _ in range(min(2, llm.remaining())):
        tw_telemetry["phase1_seed_calls"] += 1
        reply = llm.chat(p1_msgs)
        code = extract_python_code(reply)
        if not code:
            break
        p1_msgs.append({"role": "assistant", "content": reply})
        p1_msgs.append({"role": "user", "content": "Generate another distinct pytest test function covering different branches of the module."})
        res = fast_check(code, target_file, target_py)
        # Authentic TestWeaver eval_overall.py#L128 behavior: AssertionError is treated as executable!
        if res.verdict in ("VALID_PASS", "ASSERTION_FAIL"):
            if res.verdict == "ASSERTION_FAIL":
                tw_telemetry["assertion_error_accepted_count"] += 1
            all_tests.append(code)
            covered_lines_raw |= set(res.executed_lines)
            executed_records.append({"code": code, "executed_lines": res.executed_lines})

    # --- Phase 2 & Phase 3: Target uncovered lines with authentic backward slicing + execute_and_trace ---
    src_lines = src.splitlines()
    missing_list = sorted(all_exec - covered_lines_raw)
    # Pick spread-out uncovered target lines across the module
    step = max(1, len(missing_list) // max(1, llm.remaining()))
    target_lines = missing_list[::step]

    for tgt_ln in target_lines:
        if llm.remaining() <= 0:
            break
        if tgt_ln in covered_lines_raw:
            continue

        # Authentic TestWeaver backward slicing (`slicing.py`)
        try:
            sliced_code, _, _, _ = tw_slicing.slicing(src, tgt_ln, executed_records)
            if not sliced_code or len(sliced_code.strip()) < 20:
                sliced_code = "\n".join(src_lines[max(0, tgt_ln - 35): min(len(src_lines), tgt_ln + 15)])
        except Exception:
            sliced_code = "\n".join(src_lines[max(0, tgt_ln - 35): min(len(src_lines), tgt_ln + 15)])

        # Pick closest executed test (nearest covered line distance to tgt_ln)
        closest_test = ""
        if executed_records:
            def _dist(rec):
                ex = rec["executed_lines"]
                return min((abs(l - tgt_ln) for l in ex), default=10**9)
            closest_test = min(executed_records, key=_dist)["code"]

        # Phase 3: Run authentic TestWeaver `execute_and_trace` (`next.py`) on sliced code + closest test!
        annotated_code = ""
        if closest_test:
            tw_telemetry["phase3_trace_calls"] += 1
            # Build standalone traced snippet invoking closest test against sliced code (matching TestWeaver Phase 3)
            call_driver = (
                "\nfor _tw_k, _tw_v in list(locals().items()):\n"
                "    if _tw_k.startswith('test_') and callable(_tw_v):\n"
                "        try:\n"
                "            _tw_v()\n"
                "        except Exception:\n"
                "            pass\n"
            )
            trace_input = f"{sliced_code}\n\n{closest_test}\n{call_driver}"
            # Run authentic TestWeaver execute_and_trace inside isolated target_py subprocess
            annotated_code = run_tw_trace_subprocess(trace_input, target_py, timeout_sec=15)

            # Count authentic `<TypeName object>` and `NO_CHANGE` blindness in the produced cheatsheet!
            masked_hits = re.findall(r"<[A-Za-z_]\w*\s+object>", annotated_code)
            no_chg_hits = re.findall(r"\bNO_CHANGE\b", annotated_code)
            tw_telemetry["masked_object_annotations"] += len(masked_hits)
            tw_telemetry["no_change_annotations"] += len(no_chg_hits)
            if (masked_hits or no_chg_hits) and len(tw_telemetry["sample_blind_annotations"]) < 3:
                blind_lines = [ln for ln in annotated_code.splitlines() if (" object>" in ln or "NO_CHANGE" in ln)][:6]
                tw_telemetry["sample_blind_annotations"].append({"target_line": tgt_ln, "lines": blind_lines})
        else:
            tw_telemetry["phase2_slice_calls"] += 1
            annotated_code = sliced_code

        tgt_line_text = src_lines[tgt_ln - 1].strip() if 0 < tgt_ln <= len(src_lines) else ""
        prompt = (
            f"Module `{mod_import}`. Write a pytest test case that executes uncovered line {tgt_ln}: `{tgt_line_text}`.\n"
        )
        if closest_test:
            prompt += f"\nClosely related existing test:\n```python\n{closest_test[:2000]}\n```\n"
        prompt += (
            f"\nProgram slice with execution trace annotations:\n```python\n{annotated_code[:5500]}\n```\n"
            "Analyze why line {tgt_ln} was not executed and output a new standalone ```python ... ``` pytest test."
        ).replace("{tgt_ln}", str(tgt_ln))

        reply = llm.chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}])
        code = extract_python_code(reply)
        if not code:
            continue
        res = fast_check(code, target_file, target_py)
        if res.verdict in ("VALID_PASS", "ASSERTION_FAIL"):
            if res.verdict == "ASSERTION_FAIL":
                tw_telemetry["assertion_error_accepted_count"] += 1
            all_tests.append(code)
            covered_lines_raw |= set(res.executed_lines)
            executed_records.append({"code": code, "executed_lines": res.executed_lines})

    final_code = merge_test_snippets(all_tests)
    return final_code, tw_telemetry


# ---------------------------------------------------------------------------
# 4. Main Pilot Orchestrator
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="DeepSeek", help="Model ID on configured OpenAI-compatible gateway")
    ap.add_argument("--budget", type=int, default=6, help="Identical max LLM calls per module per baseline")
    ap.add_argument("--mode", choices=["default", "hardcore_matched", "fair_matched", "paired_branch"], default="default", help="Subject selection slice mode")
    ap.add_argument("--n-quantum", type=int, default=6, help="Number of Track M quantum modules (half Qiskit, half QuTiP)")
    ap.add_argument("--n-classical", type=int, default=4, help="Number of Track C classical control modules")
    ap.add_argument("--with-mutation", action="store_true", help="Run covered-line Classical+Quantum mutation testing")
    ap.add_argument("--only-domain", choices=["ALL", "QUANTUM", "CLASSICAL"], default="ALL", help="Optional domain filter for gentle 2-worker parallelization")
    ap.add_argument("--out-dir", default=str(BENCH_DIR / "pilot_outputs" / "phase3_pilot_v1"))
    args = ap.parse_args()

    env = load_env(BENCH_DIR / ".env")
    base_url = env.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    api_key = env.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    assert base_url and api_key, "Missing OPENAI_BASE_URL / OPENAI_API_KEY in quantum_testgen_bench/.env"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load deterministic slice from frozen Track M & Track C manifests
    with (BENCH_DIR / "track_m_quantum_modules_60.csv").open(encoding="utf-8-sig") as f:
        m_rows = list(csv.DictReader(f))
    with (BENCH_DIR / "track_c_classical_control_30.csv").open(encoding="utf-8-sig") as f:
        c_rows = list(csv.DictReader(f))

    if args.mode == "hardcore_matched":
        # Objective complexity-matched filter (150 <= exec_loc <= 400, branches >= 35, quantum_dim_count >= 3)
        m_filt = [
            r for r in m_rows
            if 150 <= int(r["exec_loc"]) <= 400 and int(r["num_branches"]) >= 35 and int(r["quantum_dim_count"]) >= 3
        ]
        c_filt = [
            r for r in c_rows
            if 150 <= int(r["exec_loc"]) <= 400 and int(r["num_branches"]) >= 35
        ]
    elif args.mode == "fair_matched":
        # Strict two-sided LOC & branch band matching (100..320 LOC, 30..80 branches, >=3 quantum dims)
        m_filt = [
            r for r in m_rows
            if 100 <= int(r["exec_loc"]) <= 320 and 30 <= int(r["num_branches"]) <= 80 and int(r["quantum_dim_count"]) >= 3
        ]
        c_filt = [
            r for r in c_rows
            if 100 <= int(r["exec_loc"]) <= 320 and 30 <= int(r["num_branches"]) <= 80
        ]
    elif args.mode == "paired_branch":
        # Strict deterministic 1-to-1 branch-count pairing (equal N Classical vs N Quantum, half Qiskit + half QuTiP)
        # Mechanically exclude CPython stdlib files shadowed by C extensions (e.g., `from _heapq import *`, `c_scanstring`)
        # or pre-imported by pytest (`fnmatch`), which prevent pure-Python line coverage instrumentation.
        c_shadow_re = re.compile(
            r"(from\s+_\w+\s+import\s+\*|import\s+_(?:heapq|json|pickle|csv|bisect|datetime|decimal|struct|io|functools)\b|c_make_scanner|c_scanstring)"
        )
        m_filt = [
            r for r in m_rows
            if int(r["num_branches"]) >= 15 and int(r["exec_loc"]) >= 70 and int(r["quantum_dim_count"]) >= 3
        ]
        c_filt = [
            r for r in c_rows
            if int(r["num_branches"]) >= 15 and int(r["exec_loc"]) >= 70
            and r["module_import"] != "fnmatch"
            and not c_shadow_re.search(Path(r["abs_path"]).read_text(encoding="utf-8", errors="replace"))
        ]
    else:
        m_filt, c_filt = m_rows, c_rows

    if args.mode == "paired_branch":
        n_pairs = min(args.n_quantum, args.n_classical)
        q_target_qiskit = n_pairs // 2
        q_target_qutip = n_pairs - q_target_qiskit
        cands = []
        for i, c in enumerate(c_filt):
            for j, q in enumerate(m_filt):
                dbr = abs(int(c["num_branches"]) - int(q["num_branches"]))
                dloc = abs(int(c["exec_loc"]) - int(q["exec_loc"]))
                pen = 0 if (int(c["num_branches"]) >= 20 and int(q["num_branches"]) >= 20) else 20
                cands.append((dbr, pen, dloc, c["module_import"], q["module_import"], i, j))
        cands.sort()
        used_c, used_q = set(), set()
        q_counts = {"qiskit": 0, "qutip": 0}
        q_sel, c_sel, paired_manifest = [], [], []
        for dbr, pen, dloc, _, _, i, j in cands:
            if len(paired_manifest) >= n_pairs:
                break
            fw = m_filt[j]["framework"]
            cap = q_target_qiskit if fw == "qiskit" else q_target_qutip
            if i in used_c or j in used_q or q_counts.get(fw, 0) >= cap:
                continue
            used_c.add(i)
            used_q.add(j)
            q_counts[fw] = q_counts.get(fw, 0) + 1
            c_sel.append(c_filt[i])
            q_sel.append(m_filt[j])
            paired_manifest.append({
                "pair_id": len(paired_manifest) + 1,
                "classical_module": c_filt[i]["module_import"],
                "classical_loc": int(c_filt[i]["exec_loc"]),
                "classical_branches": int(c_filt[i]["num_branches"]),
                "quantum_module": m_filt[j]["module_import"],
                "quantum_framework": fw,
                "quantum_loc": int(m_filt[j]["exec_loc"]),
                "quantum_branches": int(m_filt[j]["num_branches"]),
                "quantum_dim_count": int(m_filt[j]["quantum_dim_count"]),
                "branch_diff": dbr,
                "loc_diff": dloc,
            })
        manifest_path = out_dir / "paired_manifest.json"
        if not manifest_path.exists():
            manifest_path.write_text(json.dumps(paired_manifest, indent=2), encoding="utf-8")
    else:
        half_q = args.n_quantum // 2
        q_sel = [r for r in m_filt if r["framework"] == "qiskit"][:half_q] + [r for r in m_filt if r["framework"] == "qutip"][: args.n_quantum - half_q]
        c_sel = c_filt[: args.n_classical]

    print(f"Selected QUANTUM ({len(q_sel)}): avg_LOC={sum(int(r['exec_loc']) for r in q_sel)/max(len(q_sel),1):.1f}, avg_Br={sum(int(r['num_branches']) for r in q_sel)/max(len(q_sel),1):.1f}", flush=True)
    for r in q_sel:
        print(f"  [Q] {r['module_import']} (LOC={r['exec_loc']}, Br={r['num_branches']}, Q={r['quantum_dims']})", flush=True)
    print(f"Selected CLASSICAL ({len(c_sel)}): avg_LOC={sum(int(r['exec_loc']) for r in c_sel)/max(len(c_sel),1):.1f}, avg_Br={sum(int(r['num_branches']) for r in c_sel)/max(len(c_sel),1):.1f}", flush=True)
    for r in c_sel:
        print(f"  [C] {r['module_import']} (LOC={r['exec_loc']}, Br={r['num_branches']})", flush=True)

    subjects = []
    for r in q_sel:
        py_exe = ROOT / r["venv"] / "Scripts" / "python.exe"
        subjects.append({
            "domain": "QUANTUM",
            "framework": r["framework"],
            "module_import": r["module_import"],
            "target_file": Path(r["abs_path"]),
            "target_python": py_exe,
            "exec_loc": int(r["exec_loc"]),
            "num_branches": int(r["num_branches"]),
        })
    for r in c_sel:
        subjects.append({
            "domain": "CLASSICAL",
            "framework": "python_stdlib",
            "module_import": r["module_import"],
            "target_file": Path(r["abs_path"]),
            "target_python": Path(sys.executable),
            "exec_loc": int(r["exec_loc"]),
            "num_branches": int(r["num_branches"]),
        })

    if args.only_domain != "ALL":
        subjects = [s for s in subjects if s["domain"] == args.only_domain]

    baselines = [
        ("L1_plain_llm", run_L1_plain_llm),
        ("L2_coding_agent", run_L2_coding_agent),
        ("L3a_coverup", run_L3a_coverup),
        ("L3b_testweaver", run_L3b_testweaver),
    ]

    all_records = []
    for s_idx, subj in enumerate(subjects, 1):
        mod = subj["module_import"]
        safe_mod = mod.replace(".", "__")
        src = subj["target_file"].read_text(encoding="utf-8", errors="replace")
        print(f"\n[{s_idx}/{len(subjects)}] ({subj['domain']}) {mod} (LOC={subj['exec_loc']}, Br={subj['num_branches']})", flush=True)

        def _run_one_baseline(pair):
            b_id, b_fn = pair
            ckpt = out_dir / f"{safe_mod}__{b_id}.json"
            if ckpt.exists():
                rec = json.loads(ckpt.read_text(encoding="utf-8"))
                print(f"  [SKIP CACHED] {b_id:16s} | verdict={rec['sandbox']['verdict']:16s} | valid_cov={rec['sandbox']['valid_line_coverage_pct']:5.1f}%", flush=True)
                return rec

            llm = BudgetedLLMClient(base_url, api_key, args.model, max_calls=args.budget, temperature=0.0)
            t0 = time.perf_counter()
            gen_code, extra_meta = b_fn(src, mod, subj["target_file"], subj["target_python"], llm)
            gen_sec = round(time.perf_counter() - t0, 2)

            test_out_file = out_dir / f"test_{safe_mod}__{b_id}.py"
            test_out_file.write_text(gen_code or "# empty\n", encoding="utf-8")

            # Strict 3x final grading in isolated sandbox!
            if gen_code.strip():
                sbx = run_test_in_sandbox(gen_code, subj["target_file"], subj["target_python"], rerun_count=3, timeout_sec=30)
            else:
                sbx = run_test_in_sandbox("def test_empty(): assert False, 'empty generation'\n", subj["target_file"], subj["target_python"], rerun_count=1, timeout_sec=10)

            mut_res = None
            if args.with_mutation and sbx.verdict == "VALID_PASS" and sbx.executed_lines:
                muts = generate_mutants(
                    subj["target_file"],
                    max_quantum=5,
                    max_classical=5,
                    seed=42,
                    covered_lines=set(sbx.executed_lines),
                )
                if muts:
                    mut_res = evaluate_mutation_score(
                        gen_code, subj["target_file"], mod, subj["target_python"], muts
                    )

            rec = {
                "domain": subj["domain"],
                "framework": subj["framework"],
                "module_import": mod,
                "baseline": b_id,
                "gen_wall_sec": gen_sec,
                "llm_stats": llm.stats(),
                "baseline_meta": extra_meta,
                "sandbox": asdict(sbx),
                "mutation": {k: v for k, v in mut_res.items() if k != "details"} if mut_res else None,
            }
            ckpt.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

            m_str = f"mut={rec['mutation']['mutation_score_pct']:5.1f}%" if rec["mutation"] else "mut=  N/A"
            print(
                f"  [DONE] {b_id:16s} | verdict={sbx.verdict:16s} | oracle={sbx.oracle_strength:26s} | "
                f"valid_cov={sbx.valid_line_coverage_pct:5.1f}% (raw={sbx.raw_line_coverage_pct:5.1f}%) | {m_str} | "
                f"calls={llm.calls_used}/{args.budget}",
                flush=True,
            )
            return rec

        # Run baselines sequentially per module (each baseline already parallelizes 3x reruns & 4x mutants internally)
        # Prevents 16-way Windows CPU contention and eliminates artificial subprocess timeouts!
        mod_recs = [_run_one_baseline(pair) for pair in baselines]
        all_records.extend(mod_recs)

    # Aggregate Summary Table (Classical vs Quantum x 4 Baselines)
    summary = {}
    for dom in ("CLASSICAL", "QUANTUM"):
        summary[dom] = {}
        for b_id, _ in baselines:
            sub = [r for r in all_records if r["domain"] == dom and r["baseline"] == b_id]
            if not sub:
                continue
            n = len(sub)
            valid_pass = sum(1 for r in sub if r["sandbox"]["verdict"] == "VALID_PASS")
            avg_vcov = round(sum(r["sandbox"]["valid_line_coverage_pct"] for r in sub) / n, 2)
            avg_vbcov = round(sum(r["sandbox"]["valid_branch_coverage_pct"] for r in sub) / n, 2)
            avg_rcov = round(sum(r["sandbox"]["raw_line_coverage_pct"] for r in sub) / n, 2)
            avg_fake = round(sum(r["sandbox"]["fake_coverage_gap_pct"] for r in sub) / n, 2)
            mut_scores = [r["mutation"]["mutation_score_pct"] for r in sub if r.get("mutation")]
            avg_mut = round(sum(mut_scores) / len(mut_scores), 2) if mut_scores else 0.0
            avg_tok = round(sum(r["llm_stats"]["total_tokens"] for r in sub) / n, 1)
            weak_cnt = sum(1 for r in sub if r["sandbox"]["oracle_strength"] == "TRIVIAL_WEAK")
            summary[dom][b_id] = {
                "n_modules": n,
                "valid_pass_rate_pct": round(100.0 * valid_pass / n, 1),
                "avg_valid_line_cov_pct": avg_vcov,
                "avg_valid_branch_cov_pct": avg_vbcov,
                "avg_raw_line_cov_pct": avg_rcov,
                "avg_fake_cov_gap_pct": avg_fake,
                "avg_mutation_score_on_pass_pct": avg_mut,
                "trivial_weak_oracle_count": weak_cnt,
                "avg_total_tokens": avg_tok,
                "failure_tags": dict(
                    (t, sum(1 for r in sub if r["sandbox"]["quantum_failure_tag"] == t))
                    for t in sorted({r["sandbox"]["quantum_failure_tag"] for r in sub})
                ),
            }
            if b_id == "L3b_testweaver":
                summary[dom][b_id]["tw_total_masked_object_annotations"] = sum(
                    r["baseline_meta"].get("masked_object_annotations", 0) for r in sub
                )
                summary[dom][b_id]["tw_total_no_change_annotations"] = sum(
                    r["baseline_meta"].get("no_change_annotations", 0) for r in sub
                )
                summary[dom][b_id]["tw_assertion_error_accepted_total"] = sum(
                    r["baseline_meta"].get("assertion_error_accepted_count", 0) for r in sub
                )

    sum_name = "phase3_pilot_summary.json" if args.only_domain == "ALL" else f"phase3_pilot_summary_{args.only_domain.lower()}.json"
    sum_path = out_dir / sum_name
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ PHASE 3 PILOT SUMMARY (CLASSICAL vs QUANTUM) ================")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved full summary to: {sum_path}")


if __name__ == "__main__":
    main()
