"""Faithful Top-Venue Baselines for Quantum Unit Test Generation (Zero Evaluation Leakage).

Implements / upgrades four published SE venue baselines faithfully to their original papers
and official replication packages, under identical isolated subprocess execution:

  1. B2_coverup_faithful   : CoverUp (FSE 2025, arXiv:2403.16218, plasma-umass/coverup)
     - Static+dynamic line & branch-arc (src -> dst / exit) feedback via `lines_branches_do()`
     - Missing-only line-number tagging in code excerpts (`segment.py` Alg. 1, `line_limit=50`)
     - Relative-to-absolute multi-line AST import generation (`ast.unparse`)
     - Dynamic cross-file `get_info(name)` tool calling (official `codeinfo.py` inside `target_py`
       subprocess with `PYTHONUTF8=1`, native OpenAI `tools` + automatic fallback if unsupported)
     - Verbatim `GptV2Prompter` templates, `max_attempts=3`, `T=0.0`, 3x flaky gate on acceptance

  2. B3_testweaver_faithful: TestWeaver (ICSE 2026, arXiv:2508.01255, baselines/TestWeaver)
     - True 3-Phase pipeline: Phase 1 (AST segment seeds + fix_error) -> Phase 2 (pure backward
       slice + `<TARGET LINE>` + CoT `<thinking>/<answer>`) -> Phase 3 (ONLY Phase-2 survivors,
       Alg. 1 CDG closest test + live NExT inline trace + CoT `<thinking>/<answer>`)
     - AST-safe multi-line span expansion on official `slicing.py` output (never wipes slice with
       `"SYNTAX ERROR: ..."`!)
     - Package-aware NExT inline execution tracer hooking real `target_file` frames while keeping
       exact `next.py#L24-L30` primitive whitelist (`<TypeName object>` & `NO_CHANGE` semantics)
     - Authentic `find_closest_test()` via official `ControlFlowAnalyzer.find_conditional_lines`
     - Strict `VALID_PASS`-only acceptance matching actual `eval_overall.py#L237-L248` (`rc == 0`),
       correcting the earlier misreading of dead `execute()` at `eval_overall.py#L128`

  3. B9_advertest          : AdverTest (ISSTA 2026, arXiv:2602.08146, jmueducn/AdverTest)
     - 100% zero-leakage dual-agent adversarial loop (Test Agent T vs Mutant Agent M)
     - Verbatim `python_eval/prompt.py` prompt templates (single-line JSON LLM mutants)
     - Exact Alg. 1 survival rule: Delta = Fail(T, m) \\ Fail(T, P) == empty (pytest nodeid sets)
     - Exact Sec. 3.5 deferred batch mutation evaluation at round boundaries
     - Exact Sec. 3.6 dual-path MT_ENHANCE (uncovered lines + harder variants on survived lines)
     - Exact Paper Alg. 2 & README 5-action sequence `T -> M -> T -> M -> T` at `T=0.0` (fixes
       missing `or last_M == 1` bug in upstream `python_eval/generate_tests.py#L823`)
     - Isolated `sys.meta_path` mutant overlay (zero in-place package modification!)

  4. B10_ach               : Meta ACH (FSE 2025 Industry Track, arXiv:2501.12862)
     - 100% zero-leakage 3-agent mutation-guided hardening pipeline (verbatim Table 1 prompts)
     - Agent 1 (`Make a fault`) injects `# MUTANT <START>` / `# MUTANT <END>` faults
     - Deterministic survival gate (existing test suite must still pass on mutant)
     - Sec. 5.2 comment-stripping + AST canonicalization preprocessor (lifts equivalence P/R
       from 0.79/0.47 to 0.95/0.96 in the original paper by discarding misleading-comment edits)
     - Agent 2 (`Equivalence detector`) LLM-as-Judge (`yes` dropped; `no`/`unsure` kept per Sec. 5.3)
     - Agent 3 (`Make a test to catch fault`) + Assured LLMSE 3-way boolean gate:
       (1) Buildable -> (2) Valid Regression (3/3 non-flaky on original P) -> (3) Hardening (kills m)
"""
from __future__ import annotations

import ast
import copy
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import tokenize
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(r"c:\Users\Lenovo\Documents\ChatGPT\QuantumPaperWriting")
BENCH_DIR = ROOT / "quantum_testgen_bench"
TW_SCRIPTS = ROOT / "baselines" / "TestWeaver" / "scripts"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
if str(TW_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(TW_SCRIPTS))

from fair_harness import (
    compact_source_with_line_numbers,
    filter_passing_test_functions,
    merge_test_snippets_safe,
)
from run_phase3_baselines import BudgetedLLMClient, extract_python_code, fast_check
from sandbox_runner import get_target_module_structure, run_test_in_sandbox

# Official TestWeaver (ICSE 2026) program-analysis modules (read-only import)
from get_conditional_line import ControlFlowAnalyzer as TWControlFlowAnalyzer
from utils.codetransform import slicing as tw_slicing

OS_TRANSIENT_CRASH_RCS = {3221226091, -1073741205, 3221225781, -1073741515, 3221225477, -1073741819}


# ===========================================================================
# 0. Shared Helpers (Tool-Aware LLM Client, Isolated Mutant Runner, Formatting)
# ===========================================================================

class ToolAwareLLMClient(BudgetedLLMClient):
    """Extends BudgetedLLMClient with OpenAI `tools` (function calling) support
    and transparent fallback if a gateway rejects the `tools` parameter.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._tools_unsupported = False
        self.tool_invocations = 0

    def _raw_request(self, body_dict: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None, int | None]:
        req_body = dict(body_dict)
        if self._stream_supported:
            req_body["stream"] = True
            req_body["stream_options"] = {"include_usage": True}
        url = f"{self.base_url}/chat/completions"
        last_err: str | None = None
        last_code: int | None = None
        count_504 = 0
        for attempt in range(5):
            if attempt > 0:
                time.sleep(min(20, 2 ** attempt))
            payload = json.dumps(req_body).encode("utf-8")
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
                    if req_body.get("stream"):
                        data = self._parse_sse_stream(resp)
                    else:
                        data = json.loads(resp.read().decode("utf-8"))
                self.wall_sec += time.perf_counter() - t0
                if data.get("model"):
                    self.returned_models.add(str(data["model"]))
                if data.get("system_fingerprint"):
                    self.system_fingerprints.add(str(data["system_fingerprint"]))
                usage = data.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                det = usage.get("completion_tokens_details") or {}
                self.reasoning_tokens += int(det.get("reasoning_tokens") or 0)
                choice = (data.get("choices") or [{}])[0]
                if choice.get("finish_reason") == "length":
                    self.length_truncations += 1
                time.sleep(0.8)
                return data, None, 200
            except urllib.error.HTTPError as e:
                last_code = e.code
                body_txt = e.read().decode("utf-8", errors="replace")[:250]
                last_err = f"HTTP {e.code}: {body_txt}"
                if e.code in (400, 422) and req_body.get("stream") and "stream" in body_txt.lower():
                    self._stream_supported = False
                    req_body.pop("stream", None)
                    req_body.pop("stream_options", None)
                    continue
                if e.code in (400, 422, 501) and "tools" in req_body:
                    return None, last_err, e.code
                if e.code == 504:
                    count_504 += 1
                    if count_504 >= 2:
                        break
                if e.code == 429:
                    time.sleep(5 * (attempt + 1))
            except Exception as e:
                last_err = str(e)
        return None, last_err, last_code

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_dispatch: Callable[[str, dict[str, Any]], str],
        max_tool_rounds: int = 6,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat turn permitting up to `max_tool_rounds` tool-call rounds.
        Mutates `messages` by appending intermediate assistant/tool messages only;
        returns the final assistant text content (caller appends final assistant msg if needed).
        """
        eff_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        called_any_tool = False

        for _tr in range(max_tool_rounds + 1):
            if self.calls_used >= self.max_calls:
                return ""
            self.calls_used += 1

            use_tools = bool(tools) and (not self._tools_unsupported) and (_tr < max_tool_rounds)
            if _tr == max_tool_rounds and called_any_tool:
                messages.append({
                    "role": "user",
                    "content": (
                        "You have gathered sufficient symbol info. Stop calling tools now and respond ONLY "
                        "with the complete pytest Python script enclosed in ```python ... ``` backticks."
                    ),
                })
            body_dict: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "seed": self.seed,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if eff_max_tokens is not None:
                body_dict["max_tokens"] = eff_max_tokens
            if use_tools:
                body_dict["tools"] = tools
                body_dict["tool_choice"] = "auto"

            data, err, code = self._raw_request(body_dict)
            if data is None and use_tools and code in (400, 422, 501):
                # Gateway does not support native OpenAI `tools`; transparently retry without consuming extra call
                self._tools_unsupported = True
                body_dict.pop("tools", None)
                body_dict.pop("tool_choice", None)
                data, err, code = self._raw_request(body_dict)

            if data is None:
                self.error_count += 1
                self.errors.append(str(err)[:220])
                print(f"    [LLM ERROR] {err}", flush=True)
                return ""

            msg = (data["choices"][0] or {}).get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if tool_calls and _tr < max_tool_rounds:
                called_any_tool = True
                messages.append({
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": tool_calls,
                })
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except Exception:
                        parsed_args = {}
                    self.tool_invocations += 1
                    try:
                        result_str = tool_dispatch(fn_name, parsed_args)
                    except Exception as exc:
                        result_str = f"Error executing {fn_name}: {exc}"
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{self.tool_invocations}"),
                        "content": str(result_str)[:4000],
                    })
                continue

            return (msg.get("content") or "").strip()

        return ""


def extract_answer_python(text: str) -> str:
    """Extract Python code preferring TestWeaver `<answer>...</answer>` tags, else standard fenced block."""
    if not text:
        return ""
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        code = extract_python_code(m.group(1))
        if code:
            return code
    return extract_python_code(text)


def clean_pytest_error(error: str, max_chars: int = 1800) -> str:
    """Verbatim CoverUp `clean_error()` (coverup.py#L241-L257) to strip pytest boilerplate."""
    if not error:
        return ""
    if m := re.search(
        r"=====+ (?:FAILURES|ERRORS) ===+\n___+ [^\n]+ _+___\n\n?(.*)",
        error,
        re.DOTALL,
    ):
        error = m.group(1)
    if m := re.search(r"(.*\n)===+ short test summary info ===+", error, re.DOTALL):
        error = m.group(1)
    error = error.strip()
    return error[:max_chars] + ("\n... [truncated]" if len(error) > max_chars else "")


def strip_comments_and_canonical_ast(src: str, ignore_docstrings: bool = True) -> tuple[str, str | None]:
    """Meta ACH Sec. 5.2 comment-stripping preprocessor + AST canonicalizer.

    Returns (comment_stripped_text, canonical_ast_unparsed_or_None).
    Strips all `# ...` comments (including `# MUTANT <START>` / `# MUTANT <END>`)
    so misleading comment-only LLM edits are immediately caught as equivalent.
    """
    out_tokens = []
    try:
        tokgen = tokenize.generate_tokens(io.StringIO(src).readline)
        for tok in tokgen:
            if tok.type == tokenize.COMMENT:
                continue
            out_tokens.append(tok)
        stripped = tokenize.untokenize(out_tokens)
    except Exception:
        # Line-level fallback preserving string literals where possible
        stripped = "\n".join(
            ln for ln in src.splitlines()
            if not ln.lstrip().startswith("#")
        )

    try:
        tree = ast.parse(stripped)
        if ignore_docstrings:
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if (
                        node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    ):
                        node.body = node.body[1:] or [ast.Pass()]
        canon = ast.unparse(tree)
    except SyntaxError:
        canon = None
    return stripped, canon


def _resolve_relative_import(mod_import: str, imp: ast.ImportFrom, is_pkg_init: bool = False) -> str | None:
    """Resolve `from .sub import x` into an absolute dotted module path."""
    if imp.level == 0:
        return imp.module
    parts = mod_import.split(".")
    pkg_parts = parts if is_pkg_init else parts[:-1]
    up = imp.level - 1
    if up > len(pkg_parts):
        return imp.module
    base_parts = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
    if imp.module:
        return ".".join(base_parts + [imp.module]) if base_parts else imp.module
    return ".".join(base_parts) if base_parts else None


def get_absolute_imports_for_node(
    tree: ast.Module,
    node: ast.AST,
    mod_import: str,
    is_pkg_init: bool = False,
) -> list[str]:
    """Faithful CoverUp `codeinfo.get_global_imports()` (handles multi-line & relative imports)."""
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    if not names:
        return []

    def _iter_top_imports(n: ast.AST):
        if not isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.iter_child_nodes(n):
                yield from _iter_top_imports(child)
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            yield n

    result_nodes: list[ast.stmt] = []
    remaining = set(names)
    for imp in _iter_top_imports(tree):
        new_imp = None
        for alias in imp.names:
            bound = alias.asname if alias.asname else alias.name.split(".")[0]
            if bound in remaining or alias.name == "*":
                if new_imp is None:
                    new_imp = copy.copy(imp)
                    if isinstance(new_imp, ast.ImportFrom):
                        resolved = _resolve_relative_import(mod_import, new_imp, is_pkg_init=is_pkg_init)
                        if resolved is None:
                            new_imp = None
                            break
                        new_imp.module = resolved
                        new_imp.level = 0
                    new_imp.names = []
                    result_nodes.append(new_imp)
                new_imp.names.append(alias)
                remaining.discard(bound)
        if not remaining:
            break

    return [ast.unparse(imp) for imp in result_nodes]


def rewrite_relative_imports_in_source(src: str, mod_import: str, is_pkg_init: bool = False) -> str:
    """Convert relative `from .x import y` statements to absolute imports in a source snippet."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    lines = src.splitlines()
    edits: list[tuple[int, int, str]] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            resolved = _resolve_relative_import(mod_import, node, is_pkg_init=is_pkg_init)
            if resolved:
                nc = copy.copy(node)
                nc.module = resolved
                nc.level = 0
                s = node.lineno - 1
                e = getattr(node, "end_lineno", node.lineno)
                indent = lines[s][: len(lines[s]) - len(lines[s].lstrip())]
                edits.append((s, e, indent + ast.unparse(nc)))
    for s, e, rep in reversed(edits):
        lines[s:e] = [rep]
    return "\n".join(lines)


# --- Isolated Mutant Execution Worker (Zero In-Place Package Edits!) ---

_ISOLATED_MUTANT_WORKER = r'''
import importlib.abc, importlib.machinery, importlib.util, json, sys
from pathlib import Path

cfg = json.loads(sys.argv[1])
target_module = cfg["module_import"]
mutated_file = cfg.get("mutated_file")  # None -> run against original module
is_pkg_init = bool(cfg.get("is_pkg_init", False))
pkg_dir = cfg.get("pkg_dir")
test_file = cfg["test_file"]
out_json = cfg["out_json"]
extra_sys_path = cfg.get("extra_sys_path", [])

for p in reversed(extra_sys_path):
    if p and p not in sys.path:
        sys.path.insert(0, p)

if mutated_file:
    class _MutantOverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == target_module:
                loader = importlib.machinery.SourceFileLoader(fullname, mutated_file)
                kwargs = {"loader": loader}
                if is_pkg_init and pkg_dir:
                    kwargs["submodule_search_locations"] = [pkg_dir]
                return importlib.util.spec_from_file_location(fullname, mutated_file, **kwargs)
            return None

    sys.meta_path.insert(0, _MutantOverlayFinder())
    _top_pkg = target_module.split(".")[0]
    for _k in list(sys.modules.keys()):
        if (
            _k == target_module
            or _k.startswith(target_module + ".")
            or (_top_pkg in ("json", "fnmatch") and (_k == _top_pkg or _k.startswith(_top_pkg + ".")))
        ):
            sys.modules.pop(_k, None)

import pytest

class _FailCollector:
    def __init__(self):
        self.passed = 0
        self.failed_ids = []
        self.error_ids = []
        self.collect_errors = []
        self.first_error = ""

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed_ids.append(report.nodeid)
                if not self.first_error:
                    self.first_error = str(report.longrepr)[:1500]
        elif report.failed and report.when in ("setup", "teardown"):
            self.error_ids.append(f"ERROR:{report.when}:{report.nodeid}")
            if not self.first_error:
                self.first_error = str(report.longrepr)[:1500]

    def pytest_collectreport(self, report):
        if report.failed:
            self.collect_errors.append(f"COLLECT:{report.nodeid}")
            if not self.first_error:
                self.first_error = str(report.longrepr)[:1500]

plugin = _FailCollector()
rc = int(pytest.main(["-q", "--tb=short", "-o", "addopts=", test_file], plugins=[plugin]))
Path(out_json).write_text(json.dumps({
    "rc": rc,
    "passed": plugin.passed,
    "failed_ids": sorted(set(plugin.failed_ids)),
    "error_ids": sorted(set(plugin.error_ids)),
    "collect_errors": sorted(set(plugin.collect_errors)),
    "first_error": plugin.first_error,
}, ensure_ascii=False), encoding="utf-8")
'''


@dataclass
class MutantRunOutcome:
    valid: bool
    timed_out: bool
    rc: int
    passed: int
    fail_set: frozenset[str]
    collect_error: bool
    first_error: str = ""


def run_pytest_with_optional_mutant(
    test_code: str,
    mod_import: str,
    target_file: Path,
    target_py: Path,
    mutated_source: str | None = None,
    timeout_sec: int = 35,
) -> MutantRunOutcome:
    """Execute `test_code` via pytest in an isolated subprocess against either original module
    (`mutated_source=None`) or an in-memory overlay (`mutated_source=<str>`).
    NEVER modifies files inside the installed repository or virtualenv.
    """
    if mutated_source is not None:
        try:
            ast.parse(mutated_source)
        except SyntaxError as e:
            return MutantRunOutcome(False, False, 2, 0, frozenset(), True, f"Mutant SyntaxError: {e}")
    try:
        ast.parse(test_code)
    except SyntaxError as e:
        return MutantRunOutcome(False, False, 2, 0, frozenset(), True, f"Test SyntaxError: {e}")

    with tempfile.TemporaryDirectory(prefix="fb_mut_", ignore_cleanup_errors=True) as td:
        td_p = Path(td)
        tf = td_p / "test_suite.py"
        wf = td_p / "_worker.py"
        of = td_p / "out.json"
        tf.write_text(test_code, encoding="utf-8")
        wf.write_text(_ISOLATED_MUTANT_WORKER, encoding="utf-8")
        mf_str = None
        if mutated_source is not None:
            mf = td_p / "_mut_mod.py"
            mf.write_text(mutated_source, encoding="utf-8")
            mf_str = str(mf)

        cfg = {
            "module_import": mod_import,
            "mutated_file": mf_str,
            "is_pkg_init": (target_file.name == "__init__.py"),
            "pkg_dir": str(target_file.parent.resolve()),
            "test_file": str(tf),
            "out_json": str(of),
            "extra_sys_path": [],
        }
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        env["TMP"] = str(td_p)
        env["TEMP"] = str(td_p)

        proc = None
        for attempt in range(2):
            try:
                proc = subprocess.run(
                    [str(target_py), str(wf), json.dumps(cfg)],
                    cwd=str(td_p),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_sec,
                )
            except subprocess.TimeoutExpired:
                return MutantRunOutcome(False, True, -1, 0, frozenset(["__TIMEOUT__"]), False, "TimeoutExpired")
            if of.exists() and of.stat().st_size > 0:
                break
            if proc.returncode in OS_TRANSIENT_CRASH_RCS and attempt == 0:
                time.sleep(0.4)
                continue
            break

        if not of.exists() or of.stat().st_size == 0:
            err = ((proc.stderr if proc else "") or (proc.stdout if proc else ""))[:1200]
            return MutantRunOutcome(False, False, proc.returncode if proc else -1, 0, frozenset(["__CRASH__"]), True, err)

        try:
            data = json.loads(of.read_text(encoding="utf-8", errors="replace"))
        except Exception as exc:
            return MutantRunOutcome(False, False, -1, 0, frozenset(["__JSON_ERR__"]), True, str(exc))

        fails = set(data.get("failed_ids", [])) | set(data.get("error_ids", [])) | set(data.get("collect_errors", []))
        return MutantRunOutcome(
            valid=True,
            timed_out=False,
            rc=int(data.get("rc", -1)),
            passed=int(data.get("passed", 0)),
            fail_set=frozenset(fails),
            collect_error=bool(data.get("collect_errors")),
            first_error=data.get("first_error", ""),
        )


def _safe_append_test_snippet(base_code: str, new_code: str, target_file: Path, target_py: Path) -> str | None:
    """Merge `new_code` into `base_code` cleanly via AST rename; return merged code if VALID_PASS else None."""
    merged = merge_test_snippets_safe([base_code, new_code]) if base_code.strip() else new_code
    chk = fast_check(merged, target_file, target_py)
    if chk.verdict == "VALID_PASS":
        return merged
    return None


# ===========================================================================
# 1. B2_coverup_faithful — CoverUp (FSE 2025, arXiv:2403.16218)
# ===========================================================================

def coverup_format_ranges(lines: set[int], negative: set[int]) -> str:
    """Verbatim CoverUp `utils.format_ranges()`."""
    def _gen(lns: set[int]):
        it = iter(sorted(lns))
        a = next(it, None)
        while a is not None:
            b = a
            while (n := next(it, None)) is not None and not (set(range(b + 1, n + 1)) & negative):
                b = n
            yield str(a) if a == b else f"{a}-{b}"
            a = n
    return ", ".join(_gen(lines))


def coverup_format_branches(branches: set[tuple[int, int]]) -> list[str]:
    """Verbatim CoverUp `utils.format_branches()`."""
    return [f"{b[0]}->exit" if b[1] == 0 else f"{b[0]}->{b[1]}" for b in sorted(branches)]


def coverup_lines_branches_do(
    lines: set[int], neg_lines: set[int], branches: set[tuple[int, int]]
) -> str:
    """Verbatim CoverUp `utils.lines_branches_do()`."""
    relevant_branches = {b for b in branches if b[0] not in lines and b[1] not in lines} if branches else set()
    s = ""
    if lines:
        s += f"line{'s' if len(lines) > 1 else ''} {coverup_format_ranges(lines, neg_lines)}"
        if relevant_branches:
            s += " and "
    if relevant_branches:
        s += f"branch{'es' if len(relevant_branches) > 1 else ''} "
        s += ", ".join(coverup_format_branches(relevant_branches))
    if not s:
        return "no lines do"
    s += " does" if len(lines) + len(relevant_branches) == 1 else " do"
    return s


def compute_static_branch_arcs(src: str) -> tuple[set[tuple[int, int]], dict[int, int]]:
    """Build static AST branch-arc set `(src_line, dst_line)` (with `dst=0` for exit)
    and a mapping `header_span_line -> header_lineno` for multi-line branch headers.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set(), {}

    arcs: set[tuple[int, int]] = set()
    span_to_header: dict[int, int] = {}

    def _register_header_span(node: ast.AST, body_first_line: int) -> None:
        h = node.lineno
        test = getattr(node, "test", None) or getattr(node, "iter", None) or getattr(node, "subject", None)
        end_h = getattr(test, "end_lineno", h) if test is not None else h
        end_h = min(end_h, max(h, body_first_line - 1))
        for ln in range(h, end_h + 1):
            span_to_header[ln] = h

    def _first_exec_line(stmts: list[ast.stmt], fallback: int) -> int:
        for st in stmts:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            return st.lineno
        return fallback

    def _walk_block(stmts: list[ast.stmt], after_line: int) -> None:
        for idx, st in enumerate(stmts):
            nxt = _first_exec_line(stmts[idx + 1:], after_line)
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _walk_block(st.body, 0)
            elif isinstance(st, ast.ClassDef):
                _walk_block(st.body, 0)
            elif isinstance(st, ast.If):
                h = st.lineno
                t_line = _first_exec_line(st.body, nxt)
                f_line = _first_exec_line(st.orelse, nxt) if st.orelse else nxt
                _register_header_span(st, t_line if t_line > h else h + 1)
                if t_line != h:
                    arcs.add((h, t_line))
                if f_line != h and f_line != t_line:
                    arcs.add((h, f_line))
                _walk_block(st.body, nxt)
                if st.orelse:
                    _walk_block(st.orelse, nxt)
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                h = st.lineno
                b_line = _first_exec_line(st.body, h)
                e_line = _first_exec_line(st.orelse, nxt) if st.orelse else nxt
                _register_header_span(st, b_line if b_line > h else h + 1)
                if b_line != h:
                    arcs.add((h, b_line))
                if e_line != h and e_line != b_line:
                    arcs.add((h, e_line))
                _walk_block(st.body, h)
                if st.orelse:
                    _walk_block(st.orelse, nxt)
            elif isinstance(st, ast.With) or isinstance(st, ast.AsyncWith):
                _walk_block(st.body, nxt)
            elif isinstance(st, ast.Try):
                h = st.lineno
                b_line = _first_exec_line(st.body, nxt)
                fin_line = _first_exec_line(st.finalbody, nxt) if st.finalbody else nxt
                if b_line != h:
                    arcs.add((h, b_line))
                for handler in st.handlers:
                    hl = handler.lineno
                    if hl != h:
                        arcs.add((h, hl))
                    _walk_block(handler.body, fin_line)
                _walk_block(st.body, _first_exec_line(st.orelse, fin_line) if st.orelse else fin_line)
                if st.orelse:
                    _walk_block(st.orelse, fin_line)
                if st.finalbody:
                    _walk_block(st.finalbody, nxt)
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                h = st.lineno
                has_wildcard = False
                for case in st.cases:
                    cl = _first_exec_line(case.body, nxt)
                    if cl != h:
                        arcs.add((h, cl))
                    if isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None and case.guard is None:
                        has_wildcard = True
                    _walk_block(case.body, nxt)
                if not has_wildcard and nxt != h:
                    arcs.add((h, nxt))

    _walk_block(tree.body, 0)
    return arcs, span_to_header


_COVERUP_EXACT_COV_WORKER = r'''
import json, os, sys
from pathlib import Path

cfg = json.loads(sys.argv[1])
test_file = cfg["test_file"]
target_file = os.path.normcase(os.path.realpath(cfg["target_file"]))
out_json = cfg["out_json"]

_cache = {}
def _is_target(fn):
    hit = _cache.get(fn)
    if hit is None:
        try:
            hit = (os.path.normcase(os.path.realpath(fn)) == target_file)
        except Exception:
            hit = (os.path.normcase(os.path.abspath(fn)) == target_file)
        _cache[fn] = hit
    return hit

executed_lines = set()
executed_arcs = set()
prev_by_key = {}

USE_MON = hasattr(sys, "monitoring")
TOOL_ID = 3
if USE_MON:
    mon = sys.monitoring
    mon.use_tool_id(TOOL_ID, "coverup_branch")
    DISABLE = mon.DISABLE

    def _on_line(code, lineno):
        if not _is_target(code.co_filename):
            return DISABLE
        executed_lines.add(lineno)
        k = id(code)
        prev = prev_by_key.get(k)
        if prev is not None and prev != lineno:
            executed_arcs.add((prev, lineno))
        prev_by_key[k] = lineno
        return None

    def _on_return(code, instruction_offset, retval):
        if not _is_target(code.co_filename):
            return DISABLE
        prev = prev_by_key.pop(id(code), None)
        if prev is not None:
            executed_arcs.add((prev, 0))
        return None

    mon.register_callback(TOOL_ID, mon.events.LINE, _on_line)
    mon.register_callback(TOOL_ID, mon.events.PY_RETURN, _on_return)
    mon.set_events(TOOL_ID, mon.events.LINE | mon.events.PY_RETURN)
else:
    def _tracer(frame, event, arg):
        if not _is_target(frame.f_code.co_filename):
            return None
        fid = id(frame)
        if event == "line":
            ln = frame.f_lineno
            executed_lines.add(ln)
            prev = prev_by_key.get(fid)
            if prev is not None and prev != ln:
                executed_arcs.add((prev, ln))
            prev_by_key[fid] = ln
        elif event == "return":
            prev = prev_by_key.pop(fid, None)
            if prev is not None:
                executed_arcs.add((prev, 0))
        return _tracer

import pytest

class _Plug:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = 0
        self.outcomes = []

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1
                self.outcomes.append(str(report.longrepr)[:2200])
        elif report.failed and report.when in ("setup", "teardown"):
            self.errors += 1
            self.outcomes.append(str(report.longrepr)[:2200])

    def pytest_collectreport(self, report):
        if report.failed:
            self.errors += 1
            self.outcomes.append(str(report.longrepr)[:2200])

plug = _Plug()
if not USE_MON:
    sys.settrace(_tracer)
try:
    rc = int(pytest.main(["-q", "--tb=short", "-o", "addopts=", test_file], plugins=[plug]))
finally:
    if USE_MON:
        mon.set_events(TOOL_ID, 0)
        mon.free_tool_id(TOOL_ID)
    else:
        sys.settrace(None)

Path(out_json).write_text(json.dumps({
    "rc": rc,
    "passed": plug.passed,
    "failed": plug.failed,
    "errors": plug.errors,
    "error_text": "\n---\n".join(plug.outcomes)[:3000],
    "executed_lines": sorted(executed_lines),
    "executed_arcs": [list(a) for a in sorted(executed_arcs)],
}, ensure_ascii=False), encoding="utf-8")
'''


def _run_coverup_exec(
    test_code: str,
    target_file: Path,
    target_py: Path,
    static_arcs: set[tuple[int, int]],
    span_to_header: dict[int, int],
    exec_line_set: set[int],
    timeout_sec: int = 35,
) -> dict[str, Any]:
    """Run candidate test once with exact LINE + PY_RETURN arc tracking (incl. `h -> exit`)."""
    try:
        ast.parse(test_code)
    except SyntaxError as e:
        return {"ok": False, "verdict": "SYNTAX_OR_IMPORT_ERROR", "error": f"SyntaxError: {e}", "lines": set(), "branches": set()}

    with tempfile.TemporaryDirectory(prefix="cu_cov_", ignore_cleanup_errors=True) as td:
        td_p = Path(td)
        tf = td_p / "test_cu.py"
        wf = td_p / "_cu_worker.py"
        of = td_p / "out.json"
        tf.write_text(test_code, encoding="utf-8")
        wf.write_text(_COVERUP_EXACT_COV_WORKER, encoding="utf-8")
        cfg = {"test_file": str(tf), "target_file": str(target_file.resolve()), "out_json": str(of)}
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTEST_ADDOPTS"] = ""

        proc = None
        for attempt in range(2):
            try:
                proc = subprocess.run(
                    [str(target_py), str(wf), json.dumps(cfg)],
                    cwd=str(td_p),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_sec,
                )
            except subprocess.TimeoutExpired:
                return {"ok": False, "verdict": "TIMEOUT", "error": f"TimeoutExpired after {timeout_sec}s", "lines": set(), "branches": set()}
            if of.exists() and of.stat().st_size > 0:
                break
            if proc.returncode in OS_TRANSIENT_CRASH_RCS and attempt == 0:
                time.sleep(0.4)
                continue
            break

        if not of.exists() or of.stat().st_size == 0:
            err = ((proc.stderr if proc else "") or (proc.stdout if proc else ""))[:1500]
            return {"ok": False, "verdict": "RUNTIME_ERROR", "error": err, "lines": set(), "branches": set()}

        data = json.loads(of.read_text(encoding="utf-8", errors="replace"))
        ok = (data["rc"] == 0 and data["passed"] >= 1 and data["failed"] == 0 and data["errors"] == 0)
        ex_lines = set(data.get("executed_lines", [])) & exec_line_set
        raw_arcs = {tuple(a) for a in data.get("executed_arcs", [])}
        # Normalize multi-line branch header source lines to their canonical AST header lineno
        norm_arcs: set[tuple[int, int]] = set()
        for a, b in raw_arcs:
            ha = span_to_header.get(a, a)
            if (ha, b) in static_arcs:
                norm_arcs.add((ha, b))
            if (a, b) in static_arcs:
                norm_arcs.add((a, b))
        err_txt = clean_pytest_error(data.get("error_text", ""))
        verdict = "VALID_PASS" if ok else ("ASSERTION_FAIL" if "AssertionError" in err_txt else "RUNTIME_ERROR")
        return {"ok": ok, "verdict": verdict, "error": err_txt, "lines": ex_lines, "branches": norm_arcs}


@dataclass
class CoverUpSegment:
    name: str
    begin: int
    end: int  # exclusive, range() style
    lines_of_interest: set[int]
    missing_lines: set[int]
    executed_lines: set[int]
    missing_branches: set[tuple[int, int]]
    context: list[tuple[int, int]]
    imports: list[str]
    src_lines: list[str]

    def get_excerpt(self, *, tag_lines: bool = True, add_imports: bool = True) -> str:
        """Exact CoverUp `CodeSegment.get_excerpt()` (tags ONLY lines_of_interest!)."""
        out: list[str] = []
        if add_imports:
            for imp in self.imports:
                out.append(f"{'':10}  {imp}")
        for b, e in self.context:
            for i in range(b, e):
                if 1 <= i <= len(self.src_lines):
                    out.append(f"{'':10}  {self.src_lines[i - 1]}")
        for i in range(self.begin, self.end):
            if 1 <= i <= len(self.src_lines):
                if tag_lines and (i in self.lines_of_interest):
                    out.append(f"{i:10}: {self.src_lines[i - 1]}")
                else:
                    out.append(f"{'':10}  {self.src_lines[i - 1]}")
        return "\n".join(out)

    def lines_branches_missing_do(self) -> str:
        return coverup_lines_branches_do(self.missing_lines, self.executed_lines, self.missing_branches)


def coverup_get_missing_segments(
    src: str,
    mod_import: str,
    is_pkg_init: bool,
    missing_lines: set[int],
    executed_lines: set[int],
    missing_branches: set[tuple[int, int]],
    line_limit: int = 50,
) -> list[CoverUpSegment]:
    """Exact CoverUp Algorithm 1 (`segment.py#L78-L161`):
      - Includes `@decorator` lines via `find_first_line`.
      - Keeps classes <= `line_limit` intact; splits larger classes into methods + class header context.
      - Generates absolute AST imports via `get_absolute_imports_for_node` (multi-line safe).
      - Adds a fallback `_module_toplevel` segment if top-level statements remain uncovered.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    src_lines = src.splitlines()

    def _first_line(node: ast.AST) -> int:
        decs = getattr(node, "decorator_list", None) or []
        return min([node.lineno] + [d.lineno for d in decs if hasattr(d, "lineno")])

    def _find_enclosing(root: ast.AST, line: int):
        for child in ast.iter_child_nodes(root):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and hasattr(child, "lineno"):
                b = _first_line(child)
                e = getattr(child, "end_lineno", child.lineno)
                if b <= line <= e:
                    return (child, b, e + 1)
        return None

    br_lines: set[int] = set()
    for a, b in missing_branches:
        br_lines.add(a)
        if b != 0:
            br_lines.add(b)
    lines_of_interest = set(missing_lines) | br_lines
    lines_of_interest.discard(0)

    line_ranges: dict[tuple[int, int], tuple[ast.AST, str, list[tuple[int, int]], list[str]]] = {}
    lines_in_segments: set[int] = set()
    uncovered_toplevel: set[int] = set()

    for line in sorted(lines_of_interest):
        if line in lines_in_segments:
            continue
        enc = _find_enclosing(tree, line)
        if not enc:
            uncovered_toplevel.add(line)
            continue
        node, begin, end = enc
        ctx: list[tuple[int, int]] = []
        qual_parts = [getattr(node, "name", "seg")]
        while isinstance(node, ast.ClassDef) and (end - begin) > line_limit:
            inner = _find_enclosing(node, line)
            if not inner:
                break
            ctx.append((begin, node.lineno + 1))
            node, begin, end = inner
            qual_parts.append(getattr(node, "name", "m"))

        if isinstance(node, ast.ClassDef) and (end - begin) > line_limit:
            continue
        if (begin, end) in line_ranges:
            continue
        imports = get_absolute_imports_for_node(tree, node, mod_import, is_pkg_init=is_pkg_init)
        line_ranges[(begin, end)] = (node, ".".join(qual_parts), ctx, imports)
        lines_in_segments.update(range(begin, end))

    segs: list[CoverUpSegment] = []
    for (begin, end), (_node, qname, ctx, imports) in line_ranges.items():
        rset = set(range(begin, end))
        seg_ml = missing_lines & rset
        seg_mb = {b for b in missing_branches if b[0] in rset}
        if not seg_ml and not seg_mb:
            continue
        segs.append(CoverUpSegment(
            name=qname,
            begin=begin,
            end=end,
            lines_of_interest=lines_of_interest & rset,
            missing_lines=seg_ml,
            executed_lines=executed_lines & rset,
            missing_branches=seg_mb,
            context=ctx,
            imports=imports,
            src_lines=src_lines,
        ))

    if uncovered_toplevel and not segs:
        segs.append(CoverUpSegment(
            name="_module_toplevel",
            begin=1,
            end=len(src_lines) + 1,
            lines_of_interest=lines_of_interest,
            missing_lines=missing_lines,
            executed_lines=executed_lines,
            missing_branches=missing_branches,
            context=[],
            imports=[],
            src_lines=src_lines,
        ))

    def _is_private(name: str) -> int:
        return 1 if any(p.startswith("_") and not (p.startswith("__") and p.endswith("__")) for p in name.split(".")) else 0

    segs.sort(key=lambda s: (_is_private(s.name), -(len(s.missing_lines) + len(s.missing_branches))))
    return segs


def _coverup_get_info_subprocess(
    target_file: Path,
    target_py: Path,
    symbol_name: str,
    line_no: int,
    cache: dict[tuple[str, int], str],
) -> tuple[str, bool]:
    """Run official CoverUp `codeinfo.get_info()` inside `target_py` venv (`PYTHONUTF8=1`)."""
    key = (symbol_name.strip(), int(line_no))
    if key in cache:
        val = cache[key]
        return val, (not val.startswith("Unable to obtain"))
    driver = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(TW_SCRIPTS)!r})\n"
        "import codeinfo\n"
        "p = Path(sys.argv[1]).resolve()\n"
        "name = sys.argv[2]\n"
        "line = int(sys.argv[3])\n"
        "try:\n"
        "    mod = codeinfo.parse_file(p)\n"
        "    info = codeinfo.get_info(mod, name, line=line)\n"
        "except Exception as e:\n"
        "    info = None\n"
        "print(json.dumps({'info': info}, ensure_ascii=False))\n"
    )
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [str(target_py), "-c", driver, str(target_file), key[0], str(key[1])],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            info = json.loads(proc.stdout.strip().splitlines()[-1]).get("info")
            if info:
                res = '"..." below indicates omitted code.\n\n' + str(info)[:3500]
                cache[key] = res
                return res, True
    except Exception:
        pass
    miss = f"Unable to obtain information on {symbol_name}."
    cache[key] = miss
    return miss, False


_COVERUP_GET_INFO_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "get_info",
            "description": "Returns information about a symbol (class, function, method, or variable), following imports across modules.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "class, function or method name, as in 'f' for function f or 'C.foo' for method foo in class C.",
                    }
                },
                "required": ["name"],
            },
        },
    }
]


def run_B2_coverup_faithful(
    src: str,
    mod_import: str,
    target_file: Path,
    target_py: Path,
    base_url: str,
    api_key: str,
    model: str,
    *,
    max_calls: int = 100,
    line_limit: int = 50,
    max_attempts: int = 3,
    repeat_tests: int = 3,
    max_passes: int = 2,
) -> tuple[str, dict[str, Any]]:
    """Faithful CoverUp (FSE 2025, `gpt-v2` prompter + branch arcs + `get_info` tool + flaky repeat)."""
    llm = ToolAwareLLMClient(base_url, api_key, model, max_calls=max_calls, temperature=0.0, seed=42)
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    static_arcs, span_to_header = compute_static_branch_arcs(src)
    is_pkg_init = (target_file.name == "__init__.py")
    filename_hint = mod_import.replace(".", "/") + ("/__init__.py" if is_pkg_init else ".py")

    covered_lines: set[int] = set()
    covered_branches: set[tuple[int, int]] = set()
    accepted_snippets: list[str] = []
    seg_logs: list[dict[str, Any]] = []
    info_cache: dict[tuple[str, int], str] = {}
    telem = {
        "static_branch_arcs": len(static_arcs),
        "get_info_calls": 0,
        "get_info_hits": 0,
        "tools_fallback_triggered": False,
        "flaky_rejected": 0,
        "passes_executed": 0,
    }
    t0 = time.perf_counter()

    for pass_idx in range(max_passes):
        miss_l = all_exec - covered_lines
        miss_b = static_arcs - covered_branches
        if not miss_l and not miss_b:
            break
        segments = coverup_get_missing_segments(
            src, mod_import, is_pkg_init, miss_l, covered_lines, miss_b, line_limit=line_limit
        )
        if not segments:
            break
        telem["passes_executed"] += 1
        progress_this_pass = 0

        for seg in segments:
            if llm.remaining() <= 0:
                break
            cur_ml = seg.missing_lines - covered_lines
            cur_mb = seg.missing_branches - covered_branches
            if not cur_ml and not cur_mb:
                continue
            seg.missing_lines = cur_ml
            seg.missing_branches = cur_mb
            seg.executed_lines = covered_lines & set(range(seg.begin, seg.end))
            br_pts = {a for a, _ in cur_mb} | {b for _, b in cur_mb if b != 0}
            seg.lines_of_interest = cur_ml | br_pts

            # Verbatim GptV2Prompter.initial_prompt (src/coverup/prompt/gpt_v2.py#L13-L37)
            excerpt = seg.get_excerpt(tag_lines=True, add_imports=True)[:7500]
            init_prompt = (
                "You are an expert Python test-driven developer.\n"
                f"The code below, extracted from {filename_hint} (import as `{mod_import}`), does not achieve full coverage:\n"
                f"when tested, {seg.lines_branches_missing_do()} not execute.\n"
                "Create new standalone top-level pytest test functions (`def test_*`, do not wrap in classes) "
                "that execute all missing lines and branches, always making sure that each test is correct "
                "and indeed improves coverage.\n"
                "Use the get_info tool function as necessary.\n"
                "Always send entire Python test scripts when proposing a new test or correcting one you previously proposed.\n"
                "Be sure to include assertions in the test that verify any applicable postconditions.\n"
                "Please also make VERY SURE to clean up after the test, so as to avoid state pollution; "
                "use 'monkeypatch' or 'pytest-mock' if appropriate.\n"
                "Write as little top-level code as possible, and in particular do not include any top-level code "
                "calling into pytest.main or the test itself.\n"
                "Respond ONLY with the Python code enclosed in backticks, without any explanation.\n"
                f"```python\n{excerpt}\n```"
            )
            messages: list[dict[str, Any]] = [{"role": "user", "content": init_prompt}]

            def _dispatch(fn_name: str, fn_args: dict[str, Any], _seg_begin: int = seg.begin) -> str:
                if fn_name != "get_info":
                    return f"Unknown tool: {fn_name}"
                sym = str(fn_args.get("name", "")).strip()
                if not sym:
                    return "Missing required parameter 'name'."
                telem["get_info_calls"] += 1
                ans, hit = _coverup_get_info_subprocess(target_file, target_py, sym, _seg_begin, info_cache)
                if hit:
                    telem["get_info_hits"] += 1
                return ans

            attempts = 0
            while attempts < max_attempts and llm.remaining() > 0:
                attempts += 1
                reply = llm.chat_with_tools(messages, _COVERUP_GET_INFO_TOOL, _dispatch, max_tool_rounds=6)
                if not reply:
                    break
                code = extract_python_code(reply)
                if not code:
                    break
                messages.append({"role": "assistant", "content": reply})

                res = _run_coverup_exec(code, target_file, target_py, static_arcs, span_to_header, all_exec)
                gained_l = (seg.missing_lines - covered_lines) & res["lines"]
                gained_b = (seg.missing_branches - covered_branches) & res["branches"]
                global_new_l = res["lines"] - covered_lines
                global_new_b = res["branches"] - covered_branches

                seg_logs.append({
                    "pass": pass_idx + 1,
                    "seg": seg.name,
                    "attempt": attempts,
                    "verdict": res["verdict"],
                    "gained_lines": len(gained_l),
                    "gained_branches": len(gained_b),
                })

                if not res["ok"]:
                    if attempts < max_attempts:
                        # Verbatim GptV2Prompter.error_prompt
                        messages.append({"role": "user", "content": (
                            "Executing the test yields an error, shown below.\n"
                            "Modify or rewrite the test to correct it; respond only with the complete Python code in backticks.\n"
                            "Use the get_info tool function as necessary.\n\n"
                            f"{res['error']}"
                        )})
                    continue

                if not gained_l and not gained_b and not global_new_l and not global_new_b:
                    if attempts < max_attempts:
                        still_ml = seg.missing_lines - covered_lines
                        still_mb = seg.missing_branches - covered_branches
                        # Verbatim GptV2Prompter.missing_coverage_prompt
                        messages.append({"role": "user", "content": (
                            f"The tests still lack coverage: {coverup_lines_branches_do(still_ml, set(), still_mb)} not execute.\n"
                            "Modify it to correct that; respond only with the complete Python code in backticks.\n"
                            "Use the get_info tool function as necessary."
                        )})
                    continue

                # Flakiness repeat check (CoverUp Sec. 3.6) before accepting into suite
                if repeat_tests > 1:
                    rep_chk = run_test_in_sandbox(code, target_file, target_py, rerun_count=repeat_tests, timeout_sec=35)
                    if rep_chk.verdict != "VALID_PASS":
                        telem["flaky_rejected"] += 1
                        if attempts < max_attempts:
                            messages.append({"role": "user", "content": (
                                f"Executing the test {repeat_tests} times revealed an error/flakiness ({rep_chk.verdict}):\n"
                                f"{clean_pytest_error(rep_chk.error_excerpt)}\n"
                                "Modify or rewrite the test so it passes deterministically; respond only with complete Python code in backticks."
                            )})
                        continue

                accepted_snippets.append(code)
                covered_lines |= res["lines"]
                covered_branches |= res["branches"]
                progress_this_pass += len(global_new_l) + len(global_new_b)

                still_ml = seg.missing_lines - covered_lines
                still_mb = seg.missing_branches - covered_branches
                # CoverUp `coverup.py#L627` breaks on coverage gain; if substantial lines/branches remain, follow up once
                if (len(still_ml) + len(still_mb)) <= 2:
                    break
                if attempts < max_attempts:
                    messages.append({"role": "user", "content": (
                        f"The test passed, but the segment still lacks coverage: "
                        f"{coverup_lines_branches_do(still_ml, set(), still_mb)} not execute.\n"
                        "Write additional/updated standalone pytest test function(s) covering those remaining lines and branches; "
                        "respond only with the complete Python code in backticks."
                    )})

        if progress_this_pass == 0:
            break

    telem["tools_fallback_triggered"] = llm._tools_unsupported
    final_code = merge_test_snippets_safe(accepted_snippets)
    if final_code and len(accepted_snippets) > 1:
        chk = fast_check(final_code, target_file, target_py)
        if chk.verdict != "VALID_PASS":
            safe: list[str] = []
            for s in accepted_snippets:
                cand = merge_test_snippets_safe(safe + [s])
                if fast_check(cand, target_file, target_py).verdict == "VALID_PASS":
                    safe.append(s)
            final_code = merge_test_snippets_safe(safe)

    meta = {
        "baseline_version": "B2_coverup_faithful_v2",
        "llm_error_count": llm.error_count,
        "llm_errors": llm.errors[:10],
        "api_calls": llm.calls_used,
        "input_tokens": llm.prompt_tokens,
        "output_tokens": llm.completion_tokens,
        "total_tokens": llm.prompt_tokens + llm.completion_tokens,
        "gen_wall_sec": round(time.perf_counter() - t0, 2),
        "returned_models": sorted(llm.returned_models),
        "accepted_snippets": len(accepted_snippets),
        "covered_during_gen": len(covered_lines),
        "total_exec_lines": len(all_exec),
        "covered_branches_during_gen": len(covered_branches),
        "total_static_branches": len(static_arcs),
        "telemetry": telem,
        "log": seg_logs,
    }
    return final_code, meta


# ===========================================================================
# 2. B3_testweaver_faithful — TestWeaver (ICSE 2026, arXiv:2508.01255)
# ===========================================================================

def _build_ast_safe_backward_slice(
    src: str,
    mod_import: str,
    is_pkg_init: bool,
    target_line: int,
    executed_records: list[dict[str, Any]],
) -> tuple[list[int], str, bool]:
    """Compute backward slice via official `tw_slicing.slicing()` and expand multi-line
    AST statement spans so parentheses / docstrings are NEVER cut in half into `SyntaxError`.

    Returns `(kept_orig_linenos, rendered_slice_without_line_nums, used_fallback)`.
    """
    src_lines = src.splitlines()
    n_lines = len(src_lines)
    used_fallback = False

    try:
        _sliced, _, _, reachable = tw_slicing.slicing(src, target_line, executed_records)
        kept: set[int] = {int(x) for x in reachable if 1 <= int(x) <= n_lines}
        kept.add(target_line)
    except Exception:
        kept = set(range(max(1, target_line - 35), min(n_lines, target_line + 15) + 1))
        used_fallback = True

    try:
        tree = ast.parse(src)
    except SyntaxError:
        ordered = sorted(kept)
        return ordered, "\n".join(src_lines[i - 1] for i in ordered), True

    # Ensure enclosing class/function definitions and compound headers are kept intact
    def _header_end(node: ast.AST) -> int:
        body = getattr(node, "body", None) or []
        if body and hasattr(body[0], "lineno"):
            return max(node.lineno, body[0].lineno - 1)
        return node.lineno

    def _expand_node(node: ast.AST, parents: list[ast.AST]) -> None:
        if not hasattr(node, "lineno"):
            return
        s = node.lineno
        e = getattr(node, "end_lineno", s)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)):
            # If ANY kept line is inside this compound block, keep its complete header
            if any(s <= k <= e for k in kept):
                he = _header_end(node)
                decs = getattr(node, "decorator_list", None) or []
                first_l = min([s] + [d.lineno for d in decs if hasattr(d, "lineno")])
                kept.update(range(first_l, min(he, n_lines) + 1))
                for p in parents:
                    ps = p.lineno
                    pe = _header_end(p)
                    kept.update(range(ps, min(pe, n_lines) + 1))
                # Handle else:/elif:/except:/finally: headers cleanly
                if isinstance(node, ast.If) and node.orelse:
                    os_ = node.orelse[0].lineno
                    oe_ = getattr(node.orelse[-1], "end_lineno", os_)
                    if any(os_ <= k <= oe_ for k in kept) and not isinstance(node.orelse[0], ast.If):
                        for ln in range(max(s + 1, os_ - 4), os_):
                            if src_lines[ln - 1].lstrip().startswith("else:"):
                                kept.add(ln)
                                break
                if isinstance(node, ast.Try):
                    for h in node.handlers:
                        hs = h.lineno
                        he2 = getattr(h, "end_lineno", hs)
                        if any(hs <= k <= he2 for k in kept):
                            kept.update(range(hs, min(_header_end(h), n_lines) + 1))
                    if node.finalbody:
                        fs = node.finalbody[0].lineno
                        fe = getattr(node.finalbody[-1], "end_lineno", fs)
                        if any(fs <= k <= fe for k in kept):
                            for ln in range(max(s + 1, fs - 4), fs):
                                if src_lines[ln - 1].lstrip().startswith("finally:"):
                                    kept.add(ln)
                                    break
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, ast.stmt):
                    _expand_node(ch, parents + [node])
        elif isinstance(node, ast.stmt):
            # Simple statement (potentially multi-line Assign/Return/Call/Import): expand whole span
            if any(s <= k <= e for k in kept):
                kept.update(range(s, min(e, n_lines) + 1))

    for stmt in tree.body:
        _expand_node(stmt, [])

    # Drop half-empty tiny slices -> widen around enclosing function header + window
    if len(kept) < 4:
        kept.update(range(max(1, target_line - 25), min(n_lines, target_line + 10) + 1))
        used_fallback = True

    ordered = sorted(ln for ln in kept if 1 <= ln <= n_lines)
    # Build output text inserting `pass` after block headers whose body was pruned
    out_lines: list[str] = []
    for idx, ln in enumerate(ordered):
        raw = src_lines[ln - 1]
        out_lines.append(raw)
        stripped = raw.lstrip()
        indent = len(raw) - len(stripped)
        if stripped.rstrip().endswith(":") and not stripped.startswith("#") and stripped.strip() != ":":
            has_body = False
            for nxt_ln in ordered[idx + 1:]:
                nxt_raw = src_lines[nxt_ln - 1]
                nxt_st = nxt_raw.lstrip()
                if not nxt_st or nxt_st.startswith("#"):
                    continue
                if (len(nxt_raw) - len(nxt_st)) > indent:
                    has_body = True
                break
            if not has_body:
                out_lines.append(" " * (indent + 4) + "pass")

    rendered = "\n".join(out_lines)
    return ordered, rendered, used_fallback


# Real package-aware NExT inline tracer preserving exact `next.py#L24-L30, L187-L213` semantics!
_NEXT_PACKAGE_TRACE_WORKER = r'''
import copy, json, os, sys
from pathlib import Path
from types import FunctionType

cfg = json.loads(sys.argv[1])
test_file = cfg["test_file"]
target_file = os.path.normcase(os.path.realpath(cfg["target_file"]))
out_json = cfg["out_json"]
max_events = int(cfg.get("max_events", 3500))

_cache = {}
def _is_target(fn):
    hit = _cache.get(fn)
    if hit is None:
        try:
            hit = (os.path.normcase(os.path.realpath(fn)) == target_file)
        except Exception:
            hit = (os.path.normcase(os.path.abspath(fn)) == target_file)
        _cache[fn] = hit
    return hit

# Exact primitive whitelist from official TestWeaver `utils/codetransform/next.py#L24-L30`!
PRIMITIVE_TYPES = (int, float, str, bool, list, dict, set, tuple, type(None))

def _snapshot_value(v):
    if isinstance(v, PRIMITIVE_TYPES):
        try:
            r = repr(copy.deepcopy(v))
        except Exception:
            try:
                r = repr(v)
            except Exception:
                return f"<{type(v).__name__} object>", type(v).__name__
        if len(r) > 100:
            r = r[:97] + "..."
        return r, None
    tname = type(v).__name__
    return f"<{tname} object>", tname

raw_events = []  # list of (lineno, dict[var -> repr_str])
masked_types = {}

def _tracer(frame, event, arg):
    if len(raw_events) >= max_events:
        return None
    if not _is_target(frame.f_code.co_filename):
        return None
    if event == "line":
        fl = frame.f_locals
        if "__builtins__" not in fl and ".0" not in fl and len(fl) > 0:
            snap = {}
            for k, v in list(fl.items()):
                if k.startswith(("__class__", "__module__", "__qualname__", "__firstlineno__")) or k == "self":
                    continue
                if isinstance(v, FunctionType):
                    continue
                sv, mtype = _snapshot_value(v)
                snap[k] = sv
                if mtype is not None:
                    masked_types[mtype] = masked_types.get(mtype, 0) + 1
            raw_events.append((frame.f_lineno, snap))
    return _tracer

import pytest
sys.settrace(_tracer)
try:
    rc = int(pytest.main(["-q", "--tb=no", "-o", "addopts=", test_file]))
finally:
    sys.settrace(None)

# Compute exact NExT per-step variable delta & NO_CHANGE comments (`next.py#L187-L213`)
inline_comments = {}  # str(lineno) -> list of (step_idx, comment_body)
symtab = {}
step = 0
for i in range(len(raw_events)):
    ln, cur_snap = raw_events[i]
    # Look ahead 1 event inside same trace to capture post-line locals when available
    post_snap = raw_events[i + 1][1] if (i + 1 < len(raw_events)) else cur_snap
    if i > 0 and raw_events[i][0] == raw_events[i - 1][0] and cur_snap == raw_events[i - 1][1]:
        continue
    diff = {}
    for var, val in post_snap.items():
        if var not in symtab or symtab[var] != val:
            symtab[var] = val
            diff[var] = val
    body = "; ".join(f"{k}={v}" for k, v in list(diff.items())[:8]) if diff else "NO_CHANGE"
    key = str(ln)
    lst = inline_comments.setdefault(key, [])
    if len(lst) < 2:
        lst.append([step, body])
    else:
        lst[1] = [step, body]  # keep (first, last) matching next.py#L58-L75!
    step += 1

formatted = {}
for key, lst in inline_comments.items():
    if len(lst) == 1:
        formatted[key] = f"({lst[0][0]}) {lst[0][1]}"
    else:
        formatted[key] = f"({lst[0][0]}) {lst[0][1]}; ...; ({lst[1][0]}) {lst[1][1]}"

Path(out_json).write_text(json.dumps({
    "rc": rc,
    "events": len(raw_events),
    "comments": formatted,
    "masked_types_raw": masked_types,
}, ensure_ascii=False), encoding="utf-8")
'''


def _run_next_trace_on_target_file(
    closest_test: str,
    target_file: Path,
    target_py: Path,
    timeout_sec: int = 20,
) -> dict[str, Any]:
    """Execute `closest_test` on the real installed package and return NExT-style inline annotations
    keyed by 1-based original `target_file` line number.
    """
    with tempfile.TemporaryDirectory(prefix="tw_next_", ignore_cleanup_errors=True) as td:
        td_p = Path(td)
        tf = td_p / "test_closest.py"
        wf = td_p / "_next_worker.py"
        of = td_p / "out.json"
        tf.write_text(closest_test, encoding="utf-8")
        wf.write_text(_NEXT_PACKAGE_TRACE_WORKER, encoding="utf-8")
        cfg = {"test_file": str(tf), "target_file": str(target_file.resolve()), "out_json": str(of)}
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        try:
            proc = subprocess.run(
                [str(target_py), str(wf), json.dumps(cfg)],
                cwd=str(td_p),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            if of.exists() and of.stat().st_size > 0:
                data = json.loads(of.read_text(encoding="utf-8", errors="replace"))
                comments = {int(k): v for k, v in (data.get("comments") or {}).items()}
                return {"ok": True, "events": data.get("events", 0), "comments": comments}
        except Exception as e:
            return {"ok": False, "events": 0, "comments": {}, "error": str(e)}
    return {"ok": False, "events": 0, "comments": {}, "error": "no output"}


def _render_annotated_slice(
    src_lines: list[str],
    kept_linenos: list[int],
    target_line: int,
    inline_comments: dict[int, str] | None = None,
    mark_target: bool = True,
    header_imports: list[str] | None = None,
) -> tuple[str, int, int, dict[str, int]]:
    """Render kept original lines with line numbers, optional absolute header imports,
    `<TARGET LINE>` tags, and NExT inline `# (k) var=val` comments.
    Returns `(text, masked_count, no_change_count, masked_hist)`.
    """
    out: list[str] = []
    if header_imports:
        for imp in header_imports:
            out.append(f"      {imp}")
    masked_count = 0
    no_change_count = 0
    masked_hist: dict[str, int] = {}
    comments = inline_comments or {}

    for ln in kept_linenos:
        if not (1 <= ln <= len(src_lines)):
            continue
        raw = src_lines[ln - 1].rstrip()
        cmt = comments.get(ln)
        if cmt:
            for m in re.finditer(r"<([A-Za-z_]\w*)\s+object>", cmt):
                masked_count += 1
                t = m.group(1)
                masked_hist[t] = masked_hist.get(t, 0) + 1
            no_change_count += len(re.findall(r"\bNO_CHANGE\b", cmt))
            rendered = f"{ln:4d}: {raw}  # {cmt}"
        else:
            rendered = f"{ln:4d}: {raw}"
        if mark_target and ln == target_line:
            out.append("<TARGET LINE>")
            out.append(rendered)
            out.append("</TARGET LINE>")
        else:
            out.append(rendered)
    return "\n".join(out), masked_count, no_change_count, masked_hist


def find_closest_test_cdg(
    src: str,
    target_line: int,
    executed_records: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    """Faithful TestWeaver Paper Algorithm 1 (`arXiv:2508.01255` Sec. 3.3.2 & `data_utils.py#L441`):
    Uses official `ControlFlowAnalyzer.find_conditional_lines` to find Cond(l_t),
    then retrieves the passing test covering the conditional statement `c in Cond(l_t)`
    minimizing `|c - target_line|`.
    Returns `(best_record_or_None, match_kind)` where `match_kind` is `'cdg'|'enclosing'|'none'`.
    """
    if not executed_records:
        return None, "none"

    try:
        cond_lines = TWControlFlowAnalyzer().find_conditional_lines(src, target_line)
    except Exception:
        cond_lines = []

    if cond_lines:
        cond_set = set(cond_lines)
        ordered_conds = sorted(cond_lines, key=lambda c: abs(c - target_line))
        best_rec = None
        best_key = (10**9, 0)
        for rec in executed_records:
            ex = set(rec.get("executed_lines") or [])
            for c in ordered_conds:
                if c in ex:
                    delta = abs(c - target_line)
                    overlap = len(ex & cond_set)
                    cand_key = (delta, -overlap)
                    if cand_key < best_key:
                        best_key = cand_key
                        best_rec = rec
                    break  # Alg. 1 line 14: only consider the closest conditional covered
        if best_rec is not None:
            return best_rec, "cdg"

    # Secondary fallback: test covering lines inside the SAME enclosing function/class
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                s = node.lineno
                e = getattr(node, "end_lineno", s)
                if s <= target_line <= e:
                    in_scope = [
                        rec for rec in executed_records
                        if any(s <= l <= e for l in (rec.get("executed_lines") or []))
                    ]
                    if in_scope:
                        chosen = min(
                            in_scope,
                            key=lambda r: min((abs(l - target_line) for l in r["executed_lines"] if s <= l <= e), default=10**9),
                        )
                        return chosen, "enclosing"
    except Exception:
        pass

    return None, "none"


def _find_enclosing_names(src: str, target_line: int, fallback: str) -> tuple[str, str]:
    cls_name, fn_name = fallback, fallback
    try:
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.lineno <= target_line <= getattr(node, "end_lineno", node.lineno):
                    return node.name, node.name
            elif isinstance(node, ast.ClassDef):
                if node.lineno <= target_line <= getattr(node, "end_lineno", node.lineno):
                    cls_name = node.name
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if item.lineno <= target_line <= getattr(item, "end_lineno", item.lineno):
                                return cls_name, item.name
                    return cls_name, cls_name
    except Exception:
        pass
    return cls_name, fn_name


def run_B3_testweaver_faithful(
    src: str,
    mod_import: str,
    target_file: Path,
    target_py: Path,
    base_url: str,
    api_key: str,
    model: str,
    *,
    max_calls: int = 100,
    p1_line_limit: int = 100,
    p2_max_targets: int = 15,
    p2_retries: int = 2,
    p3_max_targets: int = 15,
    p3_retries: int = 2,
) -> tuple[str, dict[str, Any]]:
    """Faithful 3-Phase TestWeaver (ICSE 2026, arXiv:2508.01255).

    Strictly accepts ONLY `VALID_PASS` tests (matching real `eval_overall.py#L237-L248`),
    preserving AST-valid backward slices, Alg. 1 CDG closest-test retrieval, and real
    package-aware NExT inline variable tracing (`<TypeName object>` & `NO_CHANGE`).
    """
    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=max_calls, temperature=0.0, seed=42)
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    branch_headers = set(mod_struct["branch_header_lines"])
    src_lines = src.splitlines()
    is_pkg_init = (target_file.name == "__init__.py")
    mod_stem = mod_import.split(".")[-1]

    accepted_tests: list[str] = []
    covered_lines: set[int] = set()
    executed_records: list[dict[str, Any]] = []
    masked_hist_total: dict[str, int] = {}
    t0 = time.perf_counter()

    telem: dict[str, Any] = {
        "phase1_seed_calls": 0,
        "phase1_segments": 0,
        "phase2_slice_calls": 0,
        "phase2_targets_tried": 0,
        "phase2_targets_hit": 0,
        "phase3_trace_calls": 0,
        "phase3_targets_tried": 0,
        "phase3_targets_hit": 0,
        "repair_calls": 0,
        "assertion_errors_repaired": 0,
        "assertion_errors_discarded": 0,
        "closest_cdg_hits": 0,
        "closest_enclosing_hits": 0,
        "closest_none_count": 0,
        "slice_fallback_count": 0,
        "trace_ok_count": 0,
        "trace_nonzero_events_count": 0,
        "trace_fallback_count": 0,
        "masked_object_annotations": 0,
        "no_change_annotations": 0,
        "masked_types_hist": masked_hist_total,
    }

    sys_seed = (
        "You are an expert Python regression test generator. "
        "Respond ONLY with a single standalone ```python ... ``` code block containing all required imports "
        "and top-level `def test_*` pytest function(s) (do not wrap tests in classes)."
    )
    sys_exec = (
        "You are an expert Python programmer who excels at generating test cases and reasoning about "
        "program execution behaviors."
    )

    def _run_and_repair(
        messages: list[dict[str, str]],
        code_context_for_fix: str,
        max_repairs: int = 1,
        use_answer_tags: bool = False,
    ) -> tuple[str | None, Any]:
        saw_assert_fail = False
        code: str | None = None
        res: Any = None
        for rep in range(max_repairs + 1):
            if llm.remaining() <= 0:
                return None, None
            if rep > 0:
                telem["repair_calls"] += 1
            reply = llm.chat(messages)
            code = extract_answer_python(reply) if use_answer_tags else extract_python_code(reply)
            if not code:
                return None, None
            res = fast_check(code, target_file, target_py)
            if res.verdict == "VALID_PASS":
                if saw_assert_fail:
                    telem["assertion_errors_repaired"] += 1
                return code, res
            if res.verdict == "ASSERTION_FAIL":
                saw_assert_fail = True
            if rep < max_repairs and llm.remaining() > 0:
                # Official TestWeaver `prompt/fix_error.txt` template
                messages = [
                    {"role": "system", "content": sys_seed},
                    {"role": "user", "content": (
                        "Consider the following program under test:\n\n"
                        f"```python\n{code_context_for_fix[:4500]}\n```\n\n"
                        "The following test input was executed:\n\n"
                        f"```python\n{code[:3000]}\n```\n\n"
                        f"However, it produced the following error ({res.verdict}):\n\n"
                        f"{clean_pytest_error(res.error_excerpt, 1400)}\n\n"
                        "Please revise the test to eliminate the error so it passes against the module behavior.\n"
                        "Respond only with the complete corrected Python code, enclosed in triple backticks."
                    )},
                ]
                use_answer_tags = False
        if saw_assert_fail:
            telem["assertion_errors_discarded"] += 1
        return None, res

    def _record_pass(code: str, res: Any) -> None:
        accepted_tests.append(code)
        ex = sorted(set(res.executed_lines))
        covered_lines.update(ex)
        executed_records.append({"code": code, "executed_lines": ex})

    # === Phase 1: AST-Segment Seed Test Generation (`testweaver.py#L431-L515`) ===
    p1_segs = coverup_get_missing_segments(
        src, mod_import, is_pkg_init, all_exec, set(), set(), line_limit=p1_line_limit
    )
    telem["phase1_segments"] = len(p1_segs)
    # Allocate up to ~25% of budget to Phase 1 seeds so Phases 2 & 3 always have healthy headroom
    p1_call_cap = max(6, min(28, max_calls // 3))
    if not p1_segs:
        compact_src = compact_source_with_line_numbers(src, max_lines=900)
        for idx, desc in enumerate(["core public API and normal paths", "edge cases and exception paths"]):
            if llm.calls_used >= p1_call_cap or llm.remaining() <= 0:
                break
            telem["phase1_seed_calls"] += 1
            prompt = (
                f"Please write pytest test functions for module `{mod_import}` covering {desc}.\n"
                f"```python\n{compact_src}\n```"
            )
            c, r = _run_and_repair(
                [{"role": "system", "content": sys_seed}, {"role": "user", "content": prompt}],
                compact_src, max_repairs=1,
            )
            if c and r:
                _record_pass(c, r)
    else:
        for seg in p1_segs:
            if llm.calls_used >= p1_call_cap or llm.remaining() <= 0:
                break
            if not (seg.missing_lines - covered_lines):
                continue
            seg_code = seg.get_excerpt(tag_lines=False, add_imports=True)[:6000]
            telem["phase1_seed_calls"] += 1
            # Official `template_base_no_import.txt` wording adapted for multi-test pytest efficiency
            prompt = (
                f"Please write standalone pytest test function(s) (`def test_*`) for '{seg.name}' in module `{mod_import}` "
                "given the following program under test.\n\n"
                "Here is a program under test:\n----\n"
                f"```python\n{seg_code}\n```\n----\n\n"
                "<instructions>\n"
                "- Do NOT instantiate abstract classes directly. If needed, subclass and implement abstract methods.\n"
                f"- Always import symbols cleanly from `{mod_import}`.\n"
                "- Cover normal inputs, edge cases, and meaningful assertions.\n"
                "- Avoid undefined variables or functions.\n"
                "</instructions>"
            )
            c, r = _run_and_repair(
                [{"role": "system", "content": sys_seed}, {"role": "user", "content": prompt}],
                seg_code, max_repairs=1,
            )
            if c and r:
                _record_pass(c, r)

    def _select_ordered_targets(limit: int) -> list[int]:
        mb = sorted(branch_headers - covered_lines)
        mo = sorted((all_exec - branch_headers) - covered_lines)
        ordered = mb + mo
        if len(ordered) <= limit:
            return ordered
        step = max(1, len(ordered) // limit)
        return ordered[::step][:limit]

    # === Phase 2: Pure Backward-Slice Guided Generation (NO trace; `testweaver.py#L541-L666`) ===
    p2_targets = _select_ordered_targets(p2_max_targets)
    p2_call_ceiling = max(llm.calls_used + 8, int(max_calls * 0.65))
    for tgt_ln in p2_targets:
        if llm.calls_used >= p2_call_ceiling or llm.remaining() <= 0:
            break
        if tgt_ln in covered_lines:
            continue
        telem["phase2_targets_tried"] += 1
        kept_lns, _raw_sl, fb = _build_ast_safe_backward_slice(src, mod_import, is_pkg_init, tgt_ln, executed_records)
        if fb:
            telem["slice_fallback_count"] += 1
        slice_tagged, _, _, _ = _render_annotated_slice(src_lines, kept_lns, tgt_ln, None, mark_target=True)
        cls_name, fn_name = _find_enclosing_names(src, tgt_ln, mod_stem)
        tgt_text = src_lines[tgt_ln - 1].strip() if 1 <= tgt_ln <= len(src_lines) else ""

        # Official `template_line_no_import.txt` with `<TARGET LINE>` & `<thinking>/<answer>`
        prompt_p2 = (
            f"Please write standalone pytest test function(s) for '{fn_name}' (class/scope '{cls_name}') "
            f"in module `{mod_import}` given the sliced program under test.\n\n"
            "You are provided with the program slice:\n----\n"
            f"```python\n{slice_tagged[:5500]}\n```\n----\n\n"
            f"The existing tests fail to reach line {tgt_ln}: `{tgt_text}`, marked by <TARGET LINE> ... </TARGET LINE>.\n\n"
            "<instructions>\n"
            f"1. Analyze **why** line {tgt_ln} has not been reached.\n"
            "2. Describe a **step-by-step strategy** to satisfy all controlling conditions leading to that line.\n"
            f"3. Generate a new standalone `def test_*` pytest function (with all imports from `{mod_import}`) "
            f"that executes line {tgt_ln} and passes with accurate assertions.\n"
            "- Wrap your step-by-step reasoning inside `<thinking>` tags.\n"
            "- Wrap the final Python test inside `<answer>` tags with ```python ... ``` backticks.\n"
            "- If the class under test is abstract, create a concrete subclass rather than instantiating it directly.\n"
            "</instructions>"
        )
        msgs_p2 = [{"role": "system", "content": sys_exec}, {"role": "user", "content": prompt_p2}]
        for attempt in range(p2_retries):
            if llm.calls_used >= p2_call_ceiling or llm.remaining() <= 0:
                break
            telem["phase2_slice_calls"] += 1
            c, r = _run_and_repair(list(msgs_p2), slice_tagged, max_repairs=1, use_answer_tags=True)
            if c and r:
                _record_pass(c, r)
                if tgt_ln in covered_lines:
                    telem["phase2_targets_hit"] += 1
                    break
                msgs_p2.append({"role": "assistant", "content": f"```python\n{c[:2000]}\n```"})
                msgs_p2.append({"role": "user", "content": (
                    f"That test passed but STILL did not execute line {tgt_ln}: `{tgt_text}`. "
                    "Try a genuinely different input targeting the controlling branch conditions. "
                    "Return reasoning in `<thinking>` and complete ```python ... ``` code in `<answer>`."
                )})
            else:
                break

    # === Phase 3: Execution-Inlined Re-generation (ONLY Phase-2 survivors; `testweaver.py#L687-L788`) ===
    p3_targets = _select_ordered_targets(p3_max_targets)
    trace_cache: dict[int, dict[str, Any]] = {}
    for tgt_ln in p3_targets:
        if llm.remaining() <= 0:
            break
        if tgt_ln in covered_lines:
            continue
        closest_rec, match_kind = find_closest_test_cdg(src, tgt_ln, executed_records)
        if match_kind == "cdg":
            telem["closest_cdg_hits"] += 1
        elif match_kind == "enclosing":
            telem["closest_enclosing_hits"] += 1
        else:
            telem["closest_none_count"] += 1
            continue

        telem["phase3_targets_tried"] += 1
        kept_lns, _raw_sl, fb = _build_ast_safe_backward_slice(src, mod_import, is_pkg_init, tgt_ln, executed_records)
        if fb:
            telem["slice_fallback_count"] += 1

        rec_key = id(closest_rec)
        if rec_key not in trace_cache:
            trace_cache[rec_key] = _run_next_trace_on_target_file(closest_rec["code"], target_file, target_py)
        tr = trace_cache[rec_key]
        if tr.get("ok"):
            telem["trace_ok_count"] += 1
            if tr.get("events", 0) > 0:
                telem["trace_nonzero_events_count"] += 1
        else:
            telem["trace_fallback_count"] += 1

        # NEVER overwrite slice on trace error — always keep clean backward slice!
        annotated_slice, mk_cnt, nc_cnt, mk_hist = _render_annotated_slice(
            src_lines, kept_lns, tgt_ln, tr.get("comments"), mark_target=True
        )
        telem["masked_object_annotations"] += mk_cnt
        telem["no_change_annotations"] += nc_cnt
        for tname, cnt in mk_hist.items():
            masked_hist_total[tname] = masked_hist_total.get(tname, 0) + cnt

        cls_name, fn_name = _find_enclosing_names(src, tgt_ln, mod_stem)
        tgt_text = src_lines[tgt_ln - 1].strip() if 1 <= tgt_ln <= len(src_lines) else ""

        # Official `prompt/feedback_line.txt` wording (`testweaver.py#L743-L749`, Table 1.2)
        prompt_p3 = (
            f"Given the following Python program and the function '{fn_name}' within '{cls_name}' "
            f"(module `{mod_import}`), your task is to write a test case that executes the specific line {tgt_ln}: `{tgt_text}`.\n\n"
            f"You are provided with a closely related test case that nearly covers line {tgt_ln}:\n\n"
            f"```python\n{closest_rec['code'][:2400]}\n```\n\n"
            "Additionally, here is a *cheatsheet* containing the inline execution trace (`# (step) var=value`) "
            "for the above example test case on the program slice:\n"
            f"```python\n{annotated_slice[:5800]}\n```\n\n"
            "<instructions>\n"
            "Using the provided closest test case and trace annotations, please:\n"
            f"1. Locate line {tgt_ln} (marked by <TARGET LINE> ... </TARGET LINE>).\n"
            f"2. Analyze and explain **why** the given test case does **not** execute line {tgt_ln}.\n"
            "3. Outline a **step-by-step strategy** to flip the diverging condition so that line is executed.\n"
            f"4. Write a new standalone `def test_*` pytest function (with all imports from `{mod_import}`) "
            f"that successfully executes line {tgt_ln} and passes.\n"
            "- Enclose step-by-step reasoning within `<thinking>` tags.\n"
            "- Enclose final Python test case within `<answer>` tags using ```python ... ``` backticks.\n"
            "- If the class under test is abstract, create a concrete subclass instead of instantiating it directly.\n"
            "</instructions>"
        )
        msgs_p3 = [{"role": "system", "content": sys_exec}, {"role": "user", "content": prompt_p3}]
        for _att in range(p3_retries):
            if llm.remaining() <= 0:
                break
            telem["phase3_trace_calls"] += 1
            c, r = _run_and_repair(list(msgs_p3), annotated_slice, max_repairs=1, use_answer_tags=True)
            if c and r:
                _record_pass(c, r)
                if tgt_ln in covered_lines:
                    telem["phase3_targets_hit"] += 1
                    break
                msgs_p3.append({"role": "assistant", "content": f"```python\n{c[:2000]}\n```"})
                msgs_p3.append({"role": "user", "content": (
                    f"That test passed, yet line {tgt_ln}: `{tgt_text}` is still not executed. "
                    "Adjust the input to satisfy the flipped condition. Reply with `<thinking>` and `<answer>`."
                )})
            else:
                break

    final_code = merge_test_snippets_safe(accepted_tests)
    if final_code and len(accepted_tests) > 1:
        chk = fast_check(final_code, target_file, target_py)
        if chk.verdict != "VALID_PASS":
            safe: list[str] = []
            for s in accepted_tests:
                cand = merge_test_snippets_safe(safe + [s])
                if fast_check(cand, target_file, target_py).verdict == "VALID_PASS":
                    safe.append(s)
            final_code = merge_test_snippets_safe(safe)

    meta = {
        "baseline_version": "B3_testweaver_faithful_v2",
        "llm_error_count": llm.error_count,
        "llm_errors": llm.errors[:10],
        "api_calls": llm.calls_used,
        "input_tokens": llm.prompt_tokens,
        "output_tokens": llm.completion_tokens,
        "total_tokens": llm.prompt_tokens + llm.completion_tokens,
        "gen_wall_sec": round(time.perf_counter() - t0, 2),
        "returned_models": sorted(llm.returned_models),
        "accepted_snippets": len(accepted_tests),
        "covered_during_gen": len(covered_lines),
        "total_exec_lines": len(all_exec),
        "telemetry": telem,
    }
    return final_code, meta


# ===========================================================================
# 3. B9_advertest — AdverTest (ISSTA 2026, arXiv:2602.08146)
# ===========================================================================

def _parse_advertest_mutants(
    response: str,
    src_lines: list[str],
    mod_import: str,
    seen_sigs: set[tuple[int, str]],
    next_id: int,
) -> list[dict[str, Any]]:
    """Parse and syntax-validate single-line JSON mutants (`python_eval/mutant.py#L461`)."""
    if not response:
        return []
    text = response.strip()
    m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1)
    else:
        s, e = text.find("["), text.rfind("]")
        if s == -1 or e == -1 or e <= s:
            return []
        text = text[s : e + 1]
    try:
        raw = json.loads(text)
    except Exception:
        return []
    if not isinstance(raw, list):
        return []

    out: list[dict[str, Any]] = []
    n = len(src_lines)
    _, canon_orig = strip_comments_and_canonical_ast("\n".join(src_lines), ignore_docstrings=False)
    for item in raw:
        if not isinstance(item, dict):
            continue
        ln = item.get("line") or item.get("line_number")
        pre = str(item.get("precode", "")).strip()
        after = str(item.get("aftercode", "")).strip()
        if not (isinstance(ln, int) and pre and after):
            continue
        if pre == after or "\n" in after or after.startswith("#"):
            continue
        # Snap off-by-1/2 line numbers if precode matches uniquely nearby
        actual_ln = None
        if 1 <= ln <= n and src_lines[ln - 1].strip() == pre:
            actual_ln = ln
        else:
            for d in (-1, 1, -2, 2):
                cand = ln + d
                if 1 <= cand <= n and src_lines[cand - 1].strip() == pre:
                    actual_ln = cand
                    break
        if actual_ln is None:
            if 1 <= ln <= n and src_lines[ln - 1].strip() and not src_lines[ln - 1].lstrip().startswith("#"):
                actual_ln = ln
                pre = src_lines[ln - 1].strip()
            else:
                continue
        sig = (actual_ln, after)
        if sig in seen_sigs:
            continue
        # Apply single-line mutation and check AST syntax validity
        orig_raw = src_lines[actual_ln - 1]
        indent = orig_raw[: len(orig_raw) - len(orig_raw.lstrip())]
        mut_lines = list(src_lines)
        mut_lines[actual_ln - 1] = indent + after
        mut_src = "\n".join(mut_lines)
        try:
            ast.parse(mut_src)
        except SyntaxError:
            continue
        # Reject pure comment/whitespace equivalent mutations
        _, canon_mut = strip_comments_and_canonical_ast(mut_src, ignore_docstrings=False)
        if canon_orig is not None and canon_mut == canon_orig:
            continue
        seen_sigs.add(sig)
        out.append({
            "id": next_id + len(out),
            "line": actual_ln,
            "filepath": mod_import,
            "precode": pre,
            "aftercode": after,
            "mutated_source": mut_src,
            "survived": True,
            "valid": True,
        })
    return out


def _evaluate_advertest_mutants(
    test_code: str,
    mutants: list[dict[str, Any]],
    mod_import: str,
    target_file: Path,
    target_py: Path,
    timeout_sec: int = 30,
) -> tuple[float, int, int]:
    """AdverTest Algorithm 1: Delta = Fail(T, m) \\ Fail(T, P); survives iff Delta == empty."""
    if not mutants or not test_code.strip():
        return 0.0, 0, len(mutants)

    base_out = run_pytest_with_optional_mutant(test_code, mod_import, target_file, target_py, None, timeout_sec=timeout_sec)
    base_fails = base_out.fail_set

    def _check_one(m: dict[str, Any]) -> None:
        if not m.get("valid", True):
            return
        # Suite is strictly append-only; a mutant already killed by passing tests stays killed (mathematically identical, 2-3x faster)
        if m.get("killed_locked", False):
            return
        res = run_pytest_with_optional_mutant(
            test_code, mod_import, target_file, target_py, m["mutated_source"], timeout_sec=timeout_sec
        )
        if res.timed_out or (not res.valid):
            m["valid"] = False
            m["survived"] = False
            return
        # Exact Alg. 1 formula: Delta = Fail(T, m) \ Fail(T, P)
        delta = res.fail_set - base_fails
        if not delta and res.rc != base_out.rc and res.rc != 0:
            # Handle rare collection/import crash induced by the mutant
            m["survived"] = False
            m["killed_locked"] = True
        else:
            m["survived"] = (len(delta) == 0)
            if not m["survived"]:
                m["killed_locked"] = True

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(mutants)))) as pool:
        list(pool.map(_check_one, mutants))

    valid_muts = [m for m in mutants if m.get("valid", True)]
    killed = sum(1 for m in valid_muts if not m.get("survived", True))
    total = len(valid_muts)
    ms = round(100.0 * killed / total, 2) if total > 0 else 0.0
    return ms, killed, total


def run_B9_advertest(
    src: str,
    mod_import: str,
    target_file: Path,
    target_py: Path,
    base_url: str,
    api_key: str,
    model: str,
    *,
    max_calls: int = 100,
    init_num_mutants: int = 20,
    max_actions: int = 5,
    max_init_repairs: int = 3,
    seed: int = 42,
) -> tuple[str, str, dict[str, Any]]:
    """Faithful AdverTest (ISSTA 2026, arXiv:2602.08146 + official `jmueducn/AdverTest/python_eval/`).

    Zero leakage: ALL mutants are synthesized on the fly by Mutant Agent M from `src` only.
    Executes exact 5 alternating adversarial actions `T -> M -> T -> M -> T` after Round 0 init
    at `temperature=0.0` (fixing the missing `or last_M == 1` bug in upstream `python_eval/generate_tests.py#L823`).

    Returns `(raw_code, filtered_code, meta)` where `filtered_code` keeps only individually
    passing regression test functions (`VALID_PASS` on original P).
    """
    rng = random.Random(seed)
    # Match official jmueducn/AdverTest/python_eval/generate_tests.py#L69 max_tokens=8192 (prevents T=0 repetition blowup)
    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=max_calls, temperature=0.0, seed=seed, max_tokens=8192)
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    src_lines = src.splitlines()
    numbered_src = compact_source_with_line_numbers(src, max_lines=950)
    file_hint = mod_import.replace(".", "/") + (".py" if target_file.name != "__init__.py" else "/__init__.py")
    t0 = time.perf_counter()

    telem: dict[str, Any] = {
        "action_sequence": [],
        "init_mutants_valid": 0,
        "total_mutants_generated": 0,
        "total_mutants_valid_final": 0,
        "total_mutants_killed_final": 0,
        "final_internal_ms_pct": 0.0,
        "tc_enhance_calls": 0,
        "tc_enhance_added": 0,
        "tc_repair_calls": 0,
        "mt_enhance_calls": 0,
        "mt_enhance_added": 0,
        "round_history": [],
    }

    # --- Round 0a: Initial Test Generation (verbatim `python_eval/prompt.py:test_generation_prompt`) ---
    init_test_prompt = (
        "You are an expert Python developer and software tester.\n"
        "Generate comprehensive pytest test functions for the code below.\n\n"
        f"## Source file: `{file_hint}` (import as `{mod_import}`)\n"
        f"```python\n{numbered_src}\n```\n\n"
        "## Requirements\n"
        "1. Analyze every function/method: parameters, return types, branches, edge cases.\n"
        "2. Cover normal behaviour, boundary values, error/exception paths, and corner cases.\n"
        "3. Each test function must be independent top-level `def test_<function>_<scenario>():` (no test classes).\n"
        "4. Use `pytest.raises` for expected exceptions.\n"
        "5. Do NOT mock internal implementation details unless absolutely necessary.\n"
        "6. Do NOT import anything that is not available in the repository.\n"
        "7. All tests must be deterministic (no random, no network).\n\n"
        "## Output format\n"
        "Return ONLY a single Python code block (```python ... ```) containing the complete test file, "
        "starting with the necessary imports. Do NOT include any explanation outside the code block."
    )
    init_msgs = [{"role": "user", "content": init_test_prompt}]
    working_snippets: list[str] = []
    init_code = ""
    for rep in range(max_init_repairs + 1):
        if llm.remaining() <= 0:
            break
        reply = llm.chat(init_msgs)
        cand = extract_python_code(reply)
        if not cand:
            break
        init_msgs.append({"role": "assistant", "content": reply[:16000]})
        chk = fast_check(cand, target_file, target_py)
        if chk.verdict == "VALID_PASS":
            init_code = cand
            break
        # Keep runnable code (rc < 2) if later repairs fail, matching Sec. 3.2
        if chk.verdict != "SYNTAX_OR_IMPORT_ERROR":
            init_code = cand
        if rep < max_init_repairs and llm.remaining() > 0:
            telem["tc_repair_calls"] += 1
            init_msgs.append({"role": "user", "content": (
                f"Executing your test file failed ({chk.verdict}):\n"
                f"```\n{clean_pytest_error(chk.error_excerpt, 1500)}\n```\n"
                "Fix the failing tests and return the complete corrected ```python ... ``` file."
            )})
    if init_code:
        working_snippets.append(init_code)

    # --- Round 0b: Initial Mutant Generation (verbatim `python_eval/prompt.py:mutant_generation_prompt`) ---
    seen_sigs: set[tuple[int, str]] = set()
    mutants: list[dict[str, Any]] = []
    mut_init_prompt = (
        "You are an expert in mutation testing for Python code.\n"
        f"Generate {init_num_mutants} distinct mutants for the code below.\n\n"
        f"## Source file: `{file_hint}`\n"
        f"```python\n{numbered_src}\n```\n\n"
        "## Rules\n"
        "1. Each mutant is a single-line change that could represent a real bug.\n"
        "2. Mutants must be non-equivalent (the change must be observable by some test).\n"
        "3. Distribute mutants across different functions and lines.\n"
        "4. Use varied mutation operators: arithmetic, relational, logical, boundary, "
        "statement deletion, return value, exception handling, off-by-one, etc.\n"
        "5. Each mutant must compile (be syntactically valid Python).\n\n"
        "## Output format\n"
        "Return a JSON array (and NOTHING else) where each element is:\n"
        "```json\n"
        "[\n"
        "  {\n"
        '    "id": 1,\n'
        '    "line": 42,\n'
        f'    "filepath": "{file_hint}",\n'
        '    "precode": "<exact original source line, stripped>",\n'
        '    "aftercode": "<mutated source line, stripped>"\n'
        "  }\n"
        "]\n"
        "```"
    )
    for _att in range(2):
        if llm.remaining() <= 0:
            break
        resp = llm.chat([{"role": "user", "content": mut_init_prompt}])
        parsed = _parse_advertest_mutants(resp, src_lines, mod_import, seen_sigs, next_id=1)
        if parsed:
            mutants.extend(parsed)
            break
    telem["init_mutants_valid"] = len(mutants)
    telem["total_mutants_generated"] = len(mutants)

    def _current_suite() -> str:
        return merge_test_snippets_safe(working_snippets) if working_snippets else ""

    def _eval_state() -> tuple[float, int, int, list[int], float]:
        suite = _current_suite()
        ms, killed, total = _evaluate_advertest_mutants(suite, mutants, mod_import, target_file, target_py)
        sb = fast_check(suite, target_file, target_py) if suite.strip() else None
        cov_set = set(sb.executed_lines) if sb else set()
        uncov = sorted(all_exec - cov_set)
        lcov = round(100.0 * len(cov_set) / max(1, len(all_exec)), 2)
        return ms, killed, total, uncov, lcov

    ms, killed, total, uncovered, lcov = _eval_state()
    telem["round_history"].append({"stage": "init", "ms": ms, "killed": killed, "total": total, "lcov": lcov})

    # Build exact alternating sequence beginning and ending with T (`T, M, T, M, T` for max_actions=5)
    seq: list[str] = []
    for i in range(max_actions):
        seq.append("T" if i % 2 == 0 else "M")
    if seq and seq[-1] == "M":
        seq.append("T")  # Paper Alg. 2 line 9 / Java generate.py#L79 (`or last_M == 1`)

    for step_idx, action in enumerate(seq):
        if llm.remaining() <= 0:
            break
        telem["action_sequence"].append(action)

        if action == "T":
            survived = [m for m in mutants if m.get("valid", True) and m.get("survived", False)]
            if not survived:
                telem["round_history"].append({"stage": f"r{step_idx+1}_T", "added": 0, "note": "0 survived"})
                continue
            # Reserve modest headroom for remaining M & T rounds so the full adversarial loop completes
            rem_m = sum(1 for a in seq[step_idx + 1:] if a == "M")
            rem_t = 1 + sum(1 for a in seq[step_idx + 1:] if a == "T")
            avail_for_t = max(1, llm.remaining() - rem_m * 3)
            # Budget ~1.3 calls per targeted mutant (1 gen + occasional repair)
            per_round_mut_cap = max(2, int(avail_for_t / rem_t))
            # Spread across distinct lines first for diversity
            survived_sorted = sorted(survived, key=lambda m: (m["line"], m["id"]))
            if len(survived_sorted) > per_round_mut_cap:
                step_s = max(1, len(survived_sorted) // per_round_mut_cap)
                chosen_muts = survived_sorted[::step_s][:per_round_mut_cap]
            else:
                chosen_muts = survived_sorted

            added_t = 0
            existing_ref = _current_suite()
            for mut in chosen_muts:
                if llm.remaining() <= rem_m * 2:
                    break
                # Verbatim `python_eval/prompt.py:tc_enhance_prompt`
                tc_prompt = (
                    "You are an expert Python tester specialising in mutation testing.\n\n"
                    "A mutant SURVIVED — none of the existing tests detected the change below.\n"
                    "Your job: write ONE new standalone pytest test function (`def test_...():`) that KILLS this mutant "
                    "(i.e. the test passes on the original code but fails on the mutated code).\n\n"
                    f"## Original source (`{file_hint}`, import as `{mod_import}`)\n"
                    f"```python\n{numbered_src[:6500]}\n```\n\n"
                    f"## The survived mutant (line {mut['line']})\n"
                    f"- **Original line:** `{mut['precode']}`\n"
                    f"- **Mutated line:**  `{mut['aftercode']}`\n\n"
                    "## Existing tests (for reference — do NOT duplicate)\n"
                    f"```python\n{existing_ref[-3500:]}\n```\n\n"
                    "## Requirements\n"
                    "1. Analyse exactly what behaviour changes when the mutation is applied.\n"
                    "2. Design an input that produces a DIFFERENT output/side-effect under the mutant.\n"
                    "3. Write a single top-level `def test_...():` function with a clear assertion.\n"
                    "4. The test MUST pass on the original code.\n\n"
                    "## Output format\n"
                    "Return ONLY a single Python code block with the new test function (including any imports it needs)."
                )
                telem["tc_enhance_calls"] += 1
                resp = llm.chat([{"role": "user", "content": tc_prompt}])
                new_code = extract_python_code(resp)
                if not new_code:
                    continue
                chk = fast_check(new_code, target_file, target_py)
                # Sec. 3.5: validate against original P ONLY (deferred mutant evaluation at round end!)
                if chk.verdict != "VALID_PASS" and llm.remaining() > rem_m * 2:
                    telem["tc_repair_calls"] += 1
                    fix_resp = llm.chat([
                        {"role": "user", "content": tc_prompt},
                        {"role": "assistant", "content": resp[:12000]},
                        {"role": "user", "content": (
                            f"Your test caused {chk.verdict} on the original code:\n"
                            f"```\n{clean_pytest_error(chk.error_excerpt, 1200)}\n```\n"
                            "Please fix it so it passes cleanly on the original code and still targets the mutant. "
                            "Return ONLY the corrected ```python ... ``` block."
                        )},
                    ])
                    fixed = extract_python_code(fix_resp)
                    if fixed:
                        new_code = fixed
                        chk = fast_check(new_code, target_file, target_py)
                # Accept rc < 2 (VALID_PASS or ASSERTION_FAIL) into raw suite per `python_eval/enhance.py#L370`
                if chk.verdict in ("VALID_PASS", "ASSERTION_FAIL"):
                    working_snippets.append(new_code)
                    existing_ref = (existing_ref + "\n\n" + new_code)[-4000:]
                    added_t += 1
            telem["tc_enhance_added"] += added_t

        else:  # action == "M" (dual-path MT_ENHANCE, Sec. 3.6)
            added_m = 0
            # Path 1: Uncovered lines (`mt_enhance_prompt`)
            if uncovered and llm.remaining() > 0:
                lines_str = ", ".join(str(l) for l in uncovered[:30])
                p_uncov = (
                    "You are an expert in mutation testing for Python code.\n\n"
                    "The following source lines are NOT yet covered by the test suite.\n"
                    "Generate 10 new mutants specifically targeting these uncovered lines.\n\n"
                    f"## Source file: `{file_hint}`\n"
                    f"```python\n{numbered_src[:6500]}\n```\n\n"
                    f"## Uncovered lines\nLines: {lines_str}\n\n"
                    "## Rules\n"
                    "1. Each mutant must modify exactly one of the uncovered lines listed above.\n"
                    "2. Single-line change only; syntactically valid Python; non-equivalent.\n"
                    "3. Varied mutation operators.\n\n"
                    "## Output format\n"
                    f'Return ONLY a JSON array of objects `{{"id", "line", "filepath": "{file_hint}", "precode", "aftercode"}}`.'
                )
                telem["mt_enhance_calls"] += 1
                resp = llm.chat([{"role": "user", "content": p_uncov}])
                new_m = _parse_advertest_mutants(resp, src_lines, mod_import, seen_sigs, next_id=len(mutants) + 1)
                mutants.extend(new_m)
                added_m += len(new_m)

            # Path 2: Surviving mutant lines (`mt_enhance_survived_prompt`)
            surv_groups: dict[int, list[dict[str, Any]]] = {}
            for m in mutants:
                if m.get("valid", True) and m.get("survived", False):
                    surv_groups.setdefault(m["line"], []).append(m)
            if surv_groups and llm.remaining() > 0:
                gblocks = []
                for lno, mlst in list(surv_groups.items())[:10]:
                    tried = ", ".join(f"`{x['aftercode']}`" for x in mlst)
                    gblocks.append(f"- **Line {lno}**: already tried: {tried}")
                total_new = min(len(surv_groups) * 2, 16)
                p_surv = (
                    "You are an expert Software Test Engineer specialising in Mutation Testing.\n\n"
                    "Existing mutants on the lines below all SURVIVED (tests did not catch them).\n"
                    f"Generate {total_new} *additional* distinct mutants on these same lines that are "
                    "**different** from the ones already tried.\n\n"
                    f"## Source file: `{file_hint}`\n"
                    f"```python\n{numbered_src[:6500]}\n```\n\n"
                    "## Survived mutant lines (existing mutants shown)\n"
                    + "\n".join(gblocks)
                    + "\n\n## Rules\n"
                    "1. Each mutant must target one of the lines listed above.\n"
                    "2. Must be different from the already-tried mutants shown.\n"
                    "3. Single-line change; syntactically valid Python; non-equivalent.\n"
                    "4. Use varied mutation operators.\n\n"
                    f'Return ONLY a JSON array of objects `{{"id", "line", "filepath": "{file_hint}", "precode", "aftercode"}}`.'
                )
                telem["mt_enhance_calls"] += 1
                resp = llm.chat([{"role": "user", "content": p_surv}])
                new_m = _parse_advertest_mutants(resp, src_lines, mod_import, seen_sigs, next_id=len(mutants) + 1)
                mutants.extend(new_m)
                added_m += len(new_m)

            # Fallback: untouched executable lines (matching `python_eval/enhance.py#L265-L275`)
            if added_m == 0 and llm.remaining() > 0:
                mutated_lines_set = {m["line"] for m in mutants}
                untouched = sorted(all_exec - mutated_lines_set)
                if untouched:
                    sampled = sorted(rng.sample(untouched, min(8, len(untouched))))
                    p_ut = (
                        "You are an expert in mutation testing for Python code.\n"
                        f"Generate {len(sampled) * 2} distinct single-line non-equivalent mutants targeting lines: "
                        f"{', '.join(str(x) for x in sampled)}.\n\n"
                        f"```python\n{numbered_src[:6500]}\n```\n\n"
                        f'Return ONLY a JSON array of objects `{{"id", "line", "filepath": "{file_hint}", "precode", "aftercode"}}`.'
                    )
                    telem["mt_enhance_calls"] += 1
                    resp = llm.chat([{"role": "user", "content": p_ut}])
                    new_m = _parse_advertest_mutants(resp, src_lines, mod_import, seen_sigs, next_id=len(mutants) + 1)
                    mutants.extend(new_m)
                    added_m += len(new_m)

            telem["mt_enhance_added"] += added_m
            telem["total_mutants_generated"] = len(mutants)

        # Deferred batch re-evaluation at round boundary (skip expensive mutant rerun after final T)
        if step_idx < len(seq) - 1:
            ms, killed, total, uncovered, lcov = _eval_state()
        else:
            sb_end = fast_check(_current_suite(), target_file, target_py) if working_snippets else None
            lcov = round(100.0 * len(sb_end.executed_lines) / max(1, len(all_exec)), 2) if sb_end else 0.0
        telem["round_history"].append({
            "stage": f"r{step_idx+1}_{action}",
            "ms": ms,
            "killed": killed,
            "total": total,
            "lcov": lcov,
            "calls_used": llm.calls_used,
        })

    telem["total_mutants_valid_final"] = total
    telem["total_mutants_killed_final"] = killed
    telem["final_internal_ms_pct"] = ms

    raw_merged = merge_test_snippets_safe(working_snippets)
    # Harvest passing-only regression suite for fair Suite 3/3 comparison
    filt_parts: list[str] = []
    for sn in working_snippets:
        chk = fast_check(sn, target_file, target_py)
        if chk.verdict == "VALID_PASS":
            filt_parts.append(sn)
        else:
            kept = filter_passing_test_functions(sn, target_py, timeout_sec=25)
            if kept.strip():
                filt_parts.append(kept)
    filtered_merged = merge_test_snippets_safe(filt_parts)
    if filtered_merged and len(filt_parts) > 1:
        if fast_check(filtered_merged, target_file, target_py).verdict != "VALID_PASS":
            safe: list[str] = []
            for p in filt_parts:
                cand = merge_test_snippets_safe(safe + [p])
                if fast_check(cand, target_file, target_py).verdict == "VALID_PASS":
                    safe.append(p)
            filtered_merged = merge_test_snippets_safe(safe)

    meta = {
        "baseline_version": "B9_advertest_issta26_v1",
        "llm_error_count": llm.error_count,
        "llm_errors": llm.errors[:10],
        "api_calls": llm.calls_used,
        "input_tokens": llm.prompt_tokens,
        "output_tokens": llm.completion_tokens,
        "total_tokens": llm.prompt_tokens + llm.completion_tokens,
        "gen_wall_sec": round(time.perf_counter() - t0, 2),
        "returned_models": sorted(llm.returned_models),
        "raw_snippets": len(working_snippets),
        "filtered_snippets": len(filt_parts),
        "telemetry": telem,
    }
    return raw_merged, filtered_merged, meta


# ===========================================================================
# 4. B10_ach — Meta ACH (FSE 2025 Industry Track, arXiv:2501.12862)
# ===========================================================================

_ACH_GENERIC_CONCERN = (
    "Functional correctness and regression bugs: subtle semantic defects such as wrong arithmetic or "
    "comparison operator, flipped sign, dropped algebraic/numeric transformation or normalization step, "
    "off-by-one boundary error, swapped arguments, wrong return value or early return, inverted branch "
    "condition, missing validation/exception path, or silent state corruption."
)


def _extract_ach_function_targets(src: str, max_targets: int = 12) -> list[dict[str, Any]]:
    """Extract top-level functions and class methods sorted by public-first, length descending."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    lines = src.splitlines()
    items: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decs = node.decorator_list or []
            s = min([node.lineno] + [d.lineno for d in decs if hasattr(d, "lineno")])
            e = getattr(node, "end_lineno", node.lineno)
            if (e - s + 1) >= 3:
                items.append({
                    "name": node.name,
                    "start": s,
                    "end": e,
                    "indent": 0,
                    "code": "\n".join(lines[s - 1 : e]),
                })
        elif isinstance(node, ast.ClassDef):
            for ch in node.body:
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    decs = ch.decorator_list or []
                    s = min([ch.lineno] + [d.lineno for d in decs if hasattr(d, "lineno")])
                    e = getattr(ch, "end_lineno", ch.lineno)
                    if (e - s + 1) >= 3:
                        raw_first = lines[s - 1]
                        ind = len(raw_first) - len(raw_first.lstrip())
                        items.append({
                            "name": f"{node.name}.{ch.name}",
                            "start": s,
                            "end": e,
                            "indent": ind,
                            "code": "\n".join(lines[s - 1 : e]),
                        })

    def _priv(nm: str) -> int:
        return 1 if any(p.startswith("_") and not (p.startswith("__") and p.endswith("__")) for p in nm.split(".")) else 0

    items.sort(key=lambda x: (_priv(x["name"]), -(x["end"] - x["start"])))
    return items[:max_targets]


def _splice_mutated_snippet(full_src: str, target: dict[str, Any], mutated_block: str) -> str | None:
    """Splice an LLM-mutated function/method block back into `full_src`, fixing indentation if needed."""
    lines = full_src.splitlines()
    blk_lines = mutated_block.splitlines()
    # Drop leading/trailing empty lines
    while blk_lines and not blk_lines[0].strip():
        blk_lines.pop(0)
    while blk_lines and not blk_lines[-1].strip():
        blk_lines.pop()
    if not blk_lines:
        return None
    # For indented class methods, trim accidental leading top-level imports returned before `def`/`@`
    want_ind = int(target["indent"])
    if want_ind > 0:
        for i, ln in enumerate(blk_lines):
            st = ln.lstrip()
            if st.startswith(("@", "def ", "async def ")):
                blk_lines = blk_lines[i:]
                break
    # Detect minimum non-empty indentation in mutated_block
    non_empty = [l for l in blk_lines if l.strip()]
    cur_ind = min(len(l) - len(l.lstrip()) for l in non_empty)
    adjusted = [
        (" " * want_ind + l[cur_ind:]) if l.strip() else ""
        for l in blk_lines
    ]
    new_lines = lines[: target["start"] - 1] + adjusted + lines[target["end"] :]
    candidate = "\n".join(new_lines)
    try:
        ast.parse(candidate)
        return candidate
    except SyntaxError:
        return None


def _parse_ach_equiv_verdict(reply: str) -> str:
    """Parse Meta ACH Table 1 Equivalence Detector response -> 'yes' | 'no' | 'unsure'."""
    if not reply:
        return "unsure"
    first = reply.strip().splitlines()[0].strip().lower().strip("`'\"*.:! ")
    if first in ("yes", "{yes}") or first.startswith("yes ") or first.startswith("yes,"):
        return "yes"
    if first in ("no", "{no}") or first.startswith("no ") or first.startswith("no,"):
        return "no"
    low = reply.strip().lower()[:120]
    if re.search(r"\bnot equivalent\b|\bdifferent behaviour\b|\bdifferent behavior\b", low):
        return "no"
    if re.search(r"\bexact(ly)? the same\b|\bare equivalent\b", low):
        return "yes"
    return "unsure"


def run_B10_ach(
    src: str,
    mod_import: str,
    target_file: Path,
    target_py: Path,
    base_url: str,
    api_key: str,
    model: str,
    *,
    existing_tests: str | None = None,
    concern_text: str = _ACH_GENERIC_CONCERN,
    max_calls: int = 100,
    max_targets: int = 12,
    max_rounds: int = 1,
    max_test_attempts: int = 2,
    flaky_reruns: int = 3,
    seed: int = 42,
) -> tuple[str, dict[str, Any]]:
    """Faithful Meta ACH (FSE 2025 Industry Track, arXiv:2501.12862).

    Zero leakage: synthesizes mutants with Agent 1 (`Make a fault`), filters via
    (a) build & survival against current test suite, (b) Sec. 5.2 comment-stripping + AST
    canonicalization preprocessor, and (c) Agent 2 (`Equivalence detector`), then generates
    hardening tests via Agent 3 (`Make a test to catch fault`) verified by all 3 boolean
    Assured LLMSE gates: Buildable -> Valid Regression (3x non-flaky) -> Hardening (kills mutant).
    """
    llm = BudgetedLLMClient(base_url, api_key, model, max_calls=max_calls, temperature=0.0, seed=seed)
    numbered_src = compact_source_with_line_numbers(src, max_lines=950)
    t0 = time.perf_counter()

    telem: dict[str, Any] = {
        "seed_calls": 0,
        "fault_gen_calls": 0,
        "mutants_syntactically_valid": 0,
        "mutants_already_killed": 0,
        "mutants_surviving_raw": 0,
        "mutants_dropped_comment_or_ast_equiv": 0,
        "equiv_judge_calls": 0,
        "equiv_judge_yes_dropped": 0,
        "equiv_judge_no_kept": 0,
        "equiv_judge_unsure_kept": 0,
        "test_gen_calls": 0,
        "gate1_build_fail": 0,
        "gate2_orig_or_flaky_fail": 0,
        "gate3_did_not_kill": 0,
        "tests_accepted_hardening": 0,
    }

    # --- Step 0: Initial regression suite (if none provided) ---
    accepted_snippets: list[str] = []
    if existing_tests and existing_tests.strip():
        accepted_snippets.append(existing_tests)
    else:
        seed_sys = (
            "You are an expert Python test engineer. Write standalone top-level `def test_*` pytest functions "
            "(no test classes). Output ONLY a single ```python ... ``` code block."
        )
        seed_prompts = [
            f"Generate comprehensive initial pytest unit tests for module `{mod_import}` covering its core public API and normal paths.\n\n```python\n{numbered_src}\n```",
            f"Generate a second distinct set of pytest unit tests for module `{mod_import}` covering edge cases, optional flags, and exception paths.\n\n```python\n{numbered_src}\n```",
        ]
        for sp in seed_prompts:
            if llm.remaining() <= 0:
                break
            msgs = [{"role": "system", "content": seed_sys}, {"role": "user", "content": sp}]
            for rep in range(3):
                if llm.remaining() <= 0:
                    break
                telem["seed_calls"] += 1
                reply = llm.chat(msgs)
                cand = extract_python_code(reply)
                if not cand:
                    break
                msgs.append({"role": "assistant", "content": reply})
                chk = fast_check(cand, target_file, target_py)
                if chk.verdict == "VALID_PASS":
                    accepted_snippets.append(cand)
                    break
                if rep < 2 and llm.remaining() > 0:
                    msgs.append({"role": "user", "content": (
                        f"Executing the tests failed ({chk.verdict}):\n{clean_pytest_error(chk.error_excerpt, 1200)}\n"
                        "Fix and return the complete passing ```python ... ``` block."
                    )})
                else:
                    kept = filter_passing_test_functions(cand, target_py, timeout_sec=25)
                    if kept.strip():
                        accepted_snippets.append(kept)

    working_suite = merge_test_snippets_safe(accepted_snippets)
    if working_suite and len(accepted_snippets) > 1:
        if fast_check(working_suite, target_file, target_py).verdict != "VALID_PASS":
            safe0: list[str] = []
            for s in accepted_snippets:
                cand = merge_test_snippets_safe(safe0 + [s])
                if fast_check(cand, target_file, target_py).verdict == "VALID_PASS":
                    safe0.append(s)
            accepted_snippets = safe0
            working_suite = merge_test_snippets_safe(safe0)

    targets = _extract_ach_function_targets(src, max_targets=max_targets)
    if not targets:
        targets = [{"name": mod_import.split(".")[-1], "start": 1, "end": len(src.splitlines()), "indent": 0, "code": src}]

    _, orig_canon_full = strip_comments_and_canonical_ast(src, ignore_docstrings=True)
    seen_mut_canons: set[str] = set()

    for rnd in range(max_rounds):
        for tgt in targets:
            # Need at least 3 calls to do FaultGen -> EquivJudge -> TestGen
            if llm.remaining() < 3:
                break

            # --- Agent 1: Make a fault (Meta ACH Table 1 verbatim structure) ---
            extra_diversity = (
                "\nGenerate a DIFFERENT subtle fault from typical obvious crashes (e.g. target an internal computation, "
                "return value, sign, transformation, or edge-case condition)."
                if rnd > 0 else ""
            )
            make_fault_prompt = (
                f"CONTEXT: {concern_text}\n"
                "INSTRUCTION:\n"
                f"Here is a Python function/method `{tgt['name']}` from module `{mod_import}` and existing unit tests for the module.\n"
                f"```python\n{tgt['code'][:4500]}\n```\n"
                f"```python\n{working_suite[-3500:]}\n```\n"
                "Write a new version of this function/method containing ONE realistic, subtle bug matching the concern "
                "that is likely NOT caught by the existing tests. Keep the exact same function signature and syntax validity. "
                "Delimit the mutated part using the comment-pair `# MUTANT <START>` and `# MUTANT <END>`. "
                "Do NOT insert only comments — change executable code semantics."
                f"{extra_diversity}\n"
                "Return ONLY the complete mutated Python function/method inside a single ```python ... ``` code block."
            )
            telem["fault_gen_calls"] += 1
            f_reply = llm.chat([{"role": "user", "content": make_fault_prompt}])
            f_block = extract_python_code(f_reply)
            if not f_block:
                continue

            mut_full_src = _splice_mutated_snippet(src, tgt, f_block)
            if mut_full_src is None:
                continue
            telem["mutants_syntactically_valid"] += 1

            # --- Sec. 5.2 Comment-Stripping + AST Canonicalization Preprocessor ---
            orig_stripped_fn, orig_canon_fn = strip_comments_and_canonical_ast(tgt["code"], ignore_docstrings=True)
            mut_stripped_fn, mut_canon_fn = strip_comments_and_canonical_ast(f_block, ignore_docstrings=True)
            _, mut_canon_full = strip_comments_and_canonical_ast(mut_full_src, ignore_docstrings=True)
            if (
                (orig_canon_full is not None and mut_canon_full == orig_canon_full)
                or (orig_canon_fn is not None and mut_canon_fn == orig_canon_fn)
                or (mut_canon_full is not None and mut_canon_full in seen_mut_canons)
            ):
                telem["mutants_dropped_comment_or_ast_equiv"] += 1
                continue
            if mut_canon_full is not None:
                seen_mut_canons.add(mut_canon_full)

            # --- Deterministic Build & Survival Check against existing suite ---
            if working_suite.strip():
                surv_out = run_pytest_with_optional_mutant(
                    working_suite, mod_import, target_file, target_py, mut_full_src, timeout_sec=30
                )
                if not surv_out.valid or surv_out.timed_out or surv_out.rc != 0:
                    telem["mutants_already_killed"] += 1
                    continue
            telem["mutants_surviving_raw"] += 1

            # --- Agent 2: Equivalence detector (Meta ACH Table 1 verbatim prompt on comment-stripped code!) ---
            equiv_prompt = (
                "I'm going to show you two slightly different versions of a Python function/method "
                f"(`{tgt['name']}` from `{mod_import}`). Comments have been stripped.\n"
                f"Here is the first version:\n```python\n{orig_stripped_fn[:4000]}\n```\n"
                f"Here is the second version:\n```python\n{mut_stripped_fn[:4000]}\n```\n"
                "INSTRUCTION: If the first version will always do exactly the same thing as the second version, "
                "just respond with `yes`. However, if the two versions are not equivalent, respond with `no`, "
                "and give an explanation of how execution of the first version can produce "
                "a different behaviour to execution of the second version."
            )
            telem["equiv_judge_calls"] += 1
            eq_reply = llm.chat([{"role": "user", "content": equiv_prompt}])
            eq_verdict = _parse_ach_equiv_verdict(eq_reply)
            if eq_verdict == "yes":
                telem["equiv_judge_yes_dropped"] += 1
                continue
            elif eq_verdict == "no":
                telem["equiv_judge_no_kept"] += 1
            else:
                # Per Sec. 5.3: treating 'unsure' as non-equivalent yields 0.97 precision without discarding killable faults
                telem["equiv_judge_unsure_kept"] += 1

            # --- Agent 3: Make a test to catch fault (Meta ACH Table 1 verbatim structure) ---
            diff_hint = f"\nNon-equivalence hint from judge: {eq_reply[:400]}\n" if eq_verdict == "no" else ""
            marked_block = f_block if "# MUTANT" in f_block else f"# MUTANT <START>\n{f_block}\n# MUTANT <END>"
            make_test_prompt = (
                "What follows is two versions of a Python function/method under test "
                f"(`{tgt['name']}` in module `{mod_import}`): an original correct version and a mutated version "
                "containing a bug delimited by `# MUTANT <START>` and `# MUTANT <END>`.\n"
                f"This is the original version:\n```python\n{tgt['code'][:3800]}\n```\n"
                f"This is the mutated version:\n```python\n{marked_block[:3800]}\n```\n"
                f"{diff_hint}"
                f"Here are existing unit tests for the module:\n```python\n{working_suite[-3000:]}\n```\n"
                "Write NEW standalone top-level pytest test function(s) (`def test_*`, with all required imports, no test classes) "
                "that will FAIL on the mutated version, and PASS deterministically on the original correct version. "
                "Do NOT modify or repeat old passing tests unnecessarily — output ONLY the new test function(s) "
                "inside a single ```python ... ``` code block."
            )
            t_msgs = [{"role": "user", "content": make_test_prompt}]
            for tatt in range(max_test_attempts):
                if llm.remaining() <= 0:
                    break
                telem["test_gen_calls"] += 1
                t_reply = llm.chat(t_msgs)
                cand = extract_python_code(t_reply)
                if not cand:
                    telem["gate1_build_fail"] += 1
                    break
                t_msgs.append({"role": "assistant", "content": t_reply})

                # Gate 1 (Buildable): syntax + quick single-run execution
                try:
                    ast.parse(cand)
                except SyntaxError as se:
                    telem["gate1_build_fail"] += 1
                    if tatt + 1 < max_test_attempts:
                        t_msgs.append({"role": "user", "content": f"SyntaxError: {se}. Fix and return ```python ... ```."})
                    continue

                chk1 = fast_check(cand, target_file, target_py)
                if chk1.verdict == "SYNTAX_OR_IMPORT_ERROR":
                    telem["gate1_build_fail"] += 1
                    if tatt + 1 < max_test_attempts:
                        t_msgs.append({"role": "user", "content": (
                            f"Test failed to build/collect:\n{clean_pytest_error(chk1.error_excerpt, 1200)}\n"
                            "Fix and return complete ```python ... ``` code."
                        )})
                    continue
                if chk1.verdict != "VALID_PASS":
                    telem["gate2_orig_or_flaky_fail"] += 1
                    if tatt + 1 < max_test_attempts:
                        t_msgs.append({"role": "user", "content": (
                            f"Test FAILED on the ORIGINAL correct code ({chk1.verdict}):\n"
                            f"{clean_pytest_error(chk1.error_excerpt, 1200)}\n"
                            "Fix the test so it passes on the original code while failing on the mutant. "
                            "Return complete ```python ... ``` code."
                        )})
                    continue

                # Gate 3 (Hardening): MUST kill the target mutant (check before 3x flaky rerun to save wall time)
                kill_out = run_pytest_with_optional_mutant(
                    cand, mod_import, target_file, target_py, mut_full_src, timeout_sec=30
                )
                if kill_out.rc == 0 or not kill_out.valid or kill_out.timed_out:
                    telem["gate3_did_not_kill"] += 1
                    if tatt + 1 < max_test_attempts:
                        t_msgs.append({"role": "user", "content": (
                            "Your test passed on the original code, but it ALSO passed on the MUTATED code "
                            "(did NOT kill the mutant)! Strengthen the input and/or assertion so the mutated "
                            "behaviour triggers a failure while the original passes. Return complete ```python ... ``` code."
                        )})
                    continue

                # Gate 2 (Valid Regression / Non-Flaky): 3/3 independent passes on original P
                if flaky_reruns > 1:
                    chk_rep = run_test_in_sandbox(cand, target_file, target_py, rerun_count=flaky_reruns, timeout_sec=35)
                    if chk_rep.verdict != "VALID_PASS":
                        telem["gate2_orig_or_flaky_fail"] += 1
                        if tatt + 1 < max_test_attempts:
                            t_msgs.append({"role": "user", "content": (
                                f"Your test was flaky/failed across {flaky_reruns} reruns on original code ({chk_rep.verdict}). "
                                "Make it strictly deterministic and return complete ```python ... ``` code."
                            )})
                        continue

                # All 3 Assured LLMSE boolean gates passed! Merge with integration regression check
                merged_try = _safe_append_test_snippet(working_suite, cand, target_file, target_py)
                if merged_try is not None:
                    accepted_snippets.append(cand)
                    working_suite = merged_try
                    telem["tests_accepted_hardening"] += 1
                break

    meta = {
        "baseline_version": "B10_meta_ach_fse25_v1",
        "llm_error_count": llm.error_count,
        "llm_errors": llm.errors[:10],
        "api_calls": llm.calls_used,
        "input_tokens": llm.prompt_tokens,
        "output_tokens": llm.completion_tokens,
        "total_tokens": llm.prompt_tokens + llm.completion_tokens,
        "gen_wall_sec": round(time.perf_counter() - t0, 2),
        "returned_models": sorted(llm.returned_models),
        "accepted_snippets": len(accepted_snippets),
        "telemetry": telem,
    }
    return working_suite, meta
