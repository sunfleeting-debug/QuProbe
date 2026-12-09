"""Quantum-Aware Isolated Execution Sandbox (Phase 2 Core Infrastructure).

Grounded in:
  - CoverUp (FSE 2025) & TestGen-LLM (Meta FSE): strict isolation, 3x flaky rerun discipline, zero state pollution.
  - TestWeaver (ICSE 2026): dual coverage accounting (strict Valid Coverage vs raw coverage including AssertionError).
  - QTestBench / QuCheck / QMutPy: quantum assertion strength classification & quantum failure root-cause telemetry.

Features:
  1. Subprocess isolation on Windows/Linux (fresh temp cwd, PYTHONHASHSEED=0, hard OS timeout from experiment_protocol.json).
  2. 3x independent reruns -> distinguishes VALID_PASS (3/3), STATISTICAL_FLAKY (1/3 or 2/3), ASSERTION_FAIL,
     RUNTIME_ERROR, SYNTAX_OR_IMPORT_ERROR, TIMEOUT.
  3. Zero-dependency target-module-filtered Line & Branch (arc) coverage tracker (works in any Python 3.10–3.13 venv).
  4. Quantum Assertion Strength Classifier (NONE / TRIVIAL_WEAK / EXCEPTION_ONLY / NUMERIC_EXACT / QUANTUM_SEMANTIC_INVARIANT).
  5. Quantum Failure Root-Cause Auto-Tagger (Q_PRECONDITION_VIOLATION / Q_PHASE_OR_COMPLEX_ASSERTION /
     Q_STOCHASTIC_SHOT_FLAKY / Q_API_OR_TYPE_CONSTRUCT_ERROR / CLASSICAL_OTHER_ERROR).
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_PATH = ROOT / "quantum_testgen_selection" / "experiment_protocol.json"

# ---------------------------------------------------------------------------
# 1. Static AST Analyzer for Target Module (Executable Lines & Branch Lines)
# ---------------------------------------------------------------------------

def get_target_module_structure(target_module_path: Path | str) -> dict[str, Any]:
    """Compute exact AST executable line set and branch-bearing line set of a Python module."""
    target_module_path = Path(target_module_path)
    src = target_module_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)
    exec_lines: set[int] = set()
    branch_header_lines: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            # Skip module/class/function docstrings
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if hasattr(node, "lineno"):
                exec_lines.add(node.lineno)
        if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.Match)):
            if hasattr(node, "lineno"):
                branch_header_lines.add(node.lineno)

    # Approximate static possible branch arcs: each branch header can transition to >=2 distinct successor lines
    return {
        "target_file": str(target_module_path.resolve()),
        "executable_lines": sorted(exec_lines),
        "num_executable_lines": len(exec_lines),
        "branch_header_lines": sorted(branch_header_lines),
        "num_branch_headers": len(branch_header_lines),
    }


# ---------------------------------------------------------------------------
# 2. Quantum Assertion Strength Classifier (AST + Semantic Patterns)
# ---------------------------------------------------------------------------

QUANTUM_INVARIANT_RE = re.compile(
    r"\b(is_unitary|isherm|isbra|isket|isoper|issuper|equiv|state_fidelity|process_fidelity|"
    r"average_gate_fidelity|fidelity|purity|entropy|trace|\.tr\(|global_phase|unitary|"
    r"hermitian|dagger|\.dag\(|kraus|choi|commut|anticommut|norm|np\.linalg\.norm|"
    r"probabilities|counts|expect|check_unitary|check_hermitian|check_trace|check_phase)\b",
    re.IGNORECASE,
)
NUMERIC_ASSERT_RE = re.compile(
    r"\b(allclose|isclose|assert_allclose|assert_array_almost_equal|assert_almost_equal|"
    r"assertAlmostEqual|approx|pytest\.approx)\b",
    re.IGNORECASE,
)
TRIVIAL_WEAK_RE = re.compile(
    r"(is\s+not\s+None|is\s+None|isinstance\s*\(|type\s*\(|hasattr\s*\(|\.shape\b|\.dims\b|\.ndim\b|\.dtype\b|len\s*\()",
    re.IGNORECASE,
)


def classify_test_assertions(test_code: str) -> dict[str, Any]:
    """Classify the oracle strength of a candidate Python test file."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return {"oracle_strength": "SYNTAX_ERROR", "num_asserts": 0, "num_raises": 0, "details": []}

    lines = test_code.splitlines()
    assert_snippets: list[str] = []
    num_raises = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            seg = ast.get_source_segment(test_code, node) or (
                lines[node.lineno - 1].strip() if 0 < node.lineno <= len(lines) else ""
            )
            assert_snippets.append(seg)
        elif isinstance(node, ast.Call):
            fn_src = ast.get_source_segment(test_code, node.func) or ""
            if any(k in fn_src for k in ("assert_", "assertEqual", "assertAlmostEqual", "assertTrue", "assertFalse", "assertRaises")):
                seg = ast.get_source_segment(test_code, node) or fn_src
                assert_snippets.append(seg)
            if "pytest.raises" in fn_src or "assertRaises" in fn_src:
                num_raises += 1

    total_asserts = len(assert_snippets)
    if total_asserts == 0 and num_raises == 0:
        return {"oracle_strength": "NONE", "num_asserts": 0, "num_raises": 0, "details": []}
    if total_asserts == 0 and num_raises > 0:
        return {"oracle_strength": "EXCEPTION_ONLY", "num_asserts": 0, "num_raises": num_raises, "details": []}

    # Check if EVERY assert statement's top-level predicate is purely trivial/weak
    # (e.g., `assert fidelity(...) is not None`, `assert isinstance(x, Qobj)`, `assert x.shape == (2, 2)`)
    non_trivial_asserts = []
    for s in assert_snippets:
        cleaned = re.sub(r"^assert\s+", "", s.strip())
        # Strip trailing `is not None` / `is None` / `isinstance(...)` / `.shape` / `.dims` / `len(...)`
        is_pure_trivial = bool(
            re.search(r"\bis\s+(?:not\s+)?None\s*(?:,|$)", cleaned)
            or re.match(r"^(?:isinstance|hasattr|callable)\s*\(", cleaned)
            or re.match(r"^type\s*\([^)]+\)\s*(?:is|==)", cleaned)
            or re.match(r"^[A-Za-z_][\w\.\(\)]*\.(?:shape|dims|ndim|dtype)\s*(?:==|!=)", cleaned)
            or re.match(r"^len\s*\([^)]+\)\s*(?:==|!=|>|>=|<|<=)", cleaned)
        )
        if is_pure_trivial:
            continue
        non_trivial_asserts.append(s)

    if len(non_trivial_asserts) == 0:
        strength = "TRIVIAL_WEAK"
    else:
        non_trivial_blob = "\n".join(non_trivial_asserts)
        has_quantum_inv = bool(QUANTUM_INVARIANT_RE.search(non_trivial_blob)) or (
            bool(NUMERIC_ASSERT_RE.search(non_trivial_blob)) and bool(QUANTUM_INVARIANT_RE.search(test_code))
        )
        has_numeric = bool(NUMERIC_ASSERT_RE.search(non_trivial_blob))
        if has_quantum_inv:
            strength = "QUANTUM_SEMANTIC_INVARIANT"
        elif has_numeric:
            strength = "NUMERIC_EXACT"
        else:
            strength = "VALUE_OR_STATE_CHECK"

    return {
        "oracle_strength": strength,
        "num_asserts": total_asserts,
        "num_non_trivial_asserts": len(non_trivial_asserts),
        "num_raises": num_raises,
        "sample_asserts": assert_snippets[:5],
    }


# ---------------------------------------------------------------------------
# 3. Quantum Failure Mode Auto-Tagger
# ---------------------------------------------------------------------------

Q_PRECOND_RE = re.compile(
    r"(QiskitError|CircuitError|TranspilerError|QuantumFunctionError|WireError|DeviceError|"
    r"not\s+unitary|not\s+hermitian|incompatible\s+dims|wrong\s+number\s+of\s+qubits|"
    r"dimension|dimensions|dims\s+mismatch|qubit\s+index|out\s+of\s+range|not\s+normalized|"
    r"positive\s+semidefinite|trace\s+must|non-unitary|LinAlgError|singular\s+matrix|square\s+matrix)",
    re.IGNORECASE,
)
Q_PHASE_COMPLEX_RE = re.compile(
    r"(Arrays\s+are\s+not\s+almost\s+equal|Not\s+equal\s+to\s+tolerance|global_phase|"
    r"\d+\.\d+[+-]\d+\.\d+j|complex|Statevector|Operator|DensityMatrix|Qobj|fidelity|allclose|"
    r"allclose_up_to_global_phase|equal_up_to_global_phase)",
    re.IGNORECASE,
)
Q_TYPE_API_RE = re.compile(
    r"(TypeError|AttributeError|ImportError|ModuleNotFoundError|NameError|SyntaxError)",
    re.IGNORECASE,
)


def classify_quantum_failure(verdict: str, stderr_stdout: str) -> str:
    if verdict == "VALID_PASS":
        return "NONE_PASS"
    if verdict == "STATISTICAL_FLAKY":
        return "Q_STOCHASTIC_SHOT_FLAKY"
    if verdict == "TIMEOUT":
        return "TIMEOUT_OR_NONTERMINATING"
    if verdict == "SYNTAX_OR_IMPORT_ERROR":
        return "Q_API_OR_TYPE_CONSTRUCT_ERROR"
    if verdict == "ASSERTION_FAIL":
        if Q_PHASE_COMPLEX_RE.search(stderr_stdout):
            return "Q_PHASE_OR_COMPLEX_ASSERTION"
        return "ASSERTION_ORACLE_MISMATCH"
    if Q_PRECOND_RE.search(stderr_stdout):
        return "Q_PRECONDITION_VIOLATION"
    if Q_TYPE_API_RE.search(stderr_stdout):
        return "Q_API_OR_TYPE_CONSTRUCT_ERROR"
    return "CLASSICAL_OTHER_ERROR"


# ---------------------------------------------------------------------------
# 4. Isolated Subprocess Worker Script (Embedded, Zero External Deps)
# ---------------------------------------------------------------------------

WORKER_SCRIPT = r'''
import json, os, sys
from pathlib import Path

cfg = json.loads(sys.argv[1])
test_file = cfg["test_file"]
target_file = os.path.normcase(os.path.realpath(cfg["target_file"]))
extra_sys_path = cfg.get("extra_sys_path", [])
out_json = cfg["out_json"]

_fn_match_cache = {}
def _is_target_file(fn):
    hit = _fn_match_cache.get(fn)
    if hit is None:
        try:
            hit = (os.path.normcase(os.path.realpath(fn)) == target_file)
        except Exception:
            hit = (os.path.normcase(os.path.abspath(fn)) == target_file)
        _fn_match_cache[fn] = hit
    return hit

for p in reversed(extra_sys_path):
    if p and p not in sys.path:
        sys.path.insert(0, p)

executed_lines = set()
executed_arcs = set()
prev_line_by_code = {}

USE_MONITORING = hasattr(sys, "monitoring")
TOOL_ID = 2

if USE_MONITORING:
    mon = sys.monitoring
    mon.use_tool_id(TOOL_ID, "qsbx_cov")
    DISABLE = mon.DISABLE

    def _on_line(code, line_number):
        if not _is_target_file(code.co_filename):
            return DISABLE  # Permanently disable at C-level for non-target code objects!
        executed_lines.add(line_number)
        cid = id(code)
        prev = prev_line_by_code.get(cid)
        if prev is not None and prev != line_number:
            executed_arcs.add((prev, line_number))
        prev_line_by_code[cid] = line_number
        return None

    mon.register_callback(TOOL_ID, mon.events.LINE, _on_line)
    mon.set_events(TOOL_ID, mon.events.LINE)
else:
    prev_line_by_frame = {}
    def _tracer(frame, event, arg):
        if not _is_target_file(frame.f_code.co_filename):
            return None
        if event == "line":
            ln = frame.f_lineno
            executed_lines.add(ln)
            fid = id(frame)
            prev = prev_line_by_frame.get(fid)
            if prev is not None and prev != ln:
                executed_arcs.add((prev, ln))
            prev_line_by_frame[fid] = ln
        elif event == "return":
            prev_line_by_frame.pop(id(frame), None)
        return _tracer

import pytest

class _ResultPlugin:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = 0
        self.skipped = 0
        self.outcomes = []

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1
                self.outcomes.append({"nodeid": report.nodeid, "when": "call", "longrepr": str(report.longrepr)[:2000]})
            elif report.skipped:
                self.skipped += 1
        elif report.failed and report.when in ("setup", "teardown"):
            self.errors += 1
            self.outcomes.append({"nodeid": report.nodeid, "when": report.when, "longrepr": str(report.longrepr)[:2000]})

    def pytest_collectreport(self, report):
        if report.failed:
            self.errors += 1
            self.outcomes.append({"nodeid": report.nodeid, "when": "collect", "longrepr": str(report.longrepr)[:2000]})

plugin = _ResultPlugin()
if not USE_MONITORING:
    sys.settrace(_tracer)
try:
    exit_code = int(pytest.main(["-q", "--tb=short", "-o", "addopts=", test_file], plugins=[plugin]))
finally:
    if USE_MONITORING:
        mon.set_events(TOOL_ID, 0)
        mon.free_tool_id(TOOL_ID)
    else:
        sys.settrace(None)

payload = {
    "exit_code": exit_code,
    "passed": plugin.passed,
    "failed": plugin.failed,
    "errors": plugin.errors,
    "skipped": plugin.skipped,
    "outcomes": plugin.outcomes,
    "executed_lines": sorted(executed_lines),
    "executed_arcs": [list(a) for a in sorted(executed_arcs)],
}
Path(out_json).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
'''


@dataclass
class SandboxResult:
    verdict: str
    quantum_failure_tag: str
    passed_runs: int
    total_runs: int
    flaky: bool
    oracle_strength: str
    num_asserts: int
    valid_line_coverage_pct: float
    valid_branch_coverage_pct: float
    raw_line_coverage_pct: float
    raw_branch_coverage_pct: float
    fake_coverage_gap_pct: float
    executed_lines_count: int
    total_executable_lines: int
    covered_branch_headers: int
    total_branch_headers: int
    wall_time_sec: float
    error_excerpt: str = ""
    executed_lines: list[int] = field(default_factory=list)
    raw_executed_lines: list[int] = field(default_factory=list)
    executed_arcs: list[list[int]] = field(default_factory=list)
    per_run_summaries: list[dict[str, Any]] = field(default_factory=list)


def load_protocol_defaults() -> dict[str, Any]:
    if PROTOCOL_PATH.exists():
        return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")).get("fair_budget", {})
    return {"pytest_timeout_seconds": 30, "flaky_rerun_count": 3}


def run_test_in_sandbox(
    test_code: str,
    target_module_path: Path | str,
    target_python: Path | str,
    extra_sys_path: list[str] | None = None,
    timeout_sec: int | None = None,
    rerun_count: int | None = None,
) -> SandboxResult:
    """Execute candidate test code in a fully isolated subprocess with 3x flaky checks and dual coverage."""
    defaults = load_protocol_defaults()
    timeout_sec = int(timeout_sec if timeout_sec is not None else defaults.get("pytest_timeout_seconds", 30))
    rerun_count = int(rerun_count if rerun_count is not None else defaults.get("flaky_rerun_count", 3))

    target_path = Path(target_module_path).resolve()
    mod_struct = get_target_module_structure(target_path)
    exec_line_set = set(mod_struct["executable_lines"])
    branch_header_set = set(mod_struct["branch_header_lines"])

    assertion_info = classify_test_assertions(test_code)
    t0 = time.perf_counter()

    # Early syntax check
    try:
        ast.parse(test_code)
    except SyntaxError as e:
        return SandboxResult(
            verdict="SYNTAX_OR_IMPORT_ERROR",
            quantum_failure_tag="Q_API_OR_TYPE_CONSTRUCT_ERROR",
            passed_runs=0,
            total_runs=rerun_count,
            flaky=False,
            oracle_strength="SYNTAX_ERROR",
            num_asserts=0,
            valid_line_coverage_pct=0.0,
            valid_branch_coverage_pct=0.0,
            raw_line_coverage_pct=0.0,
            raw_branch_coverage_pct=0.0,
            fake_coverage_gap_pct=0.0,
            executed_lines_count=0,
            total_executable_lines=mod_struct["num_executable_lines"],
            covered_branch_headers=0,
            total_branch_headers=mod_struct["num_branch_headers"],
            wall_time_sec=round(time.perf_counter() - t0, 3),
            error_excerpt=f"SyntaxError: {e}",
        )

    run_records = []
    passed_runs = 0
    union_exec_lines: set[int] = set()
    union_raw_exec_lines: set[int] = set()
    union_arcs: set[tuple[int, int]] = set()
    all_error_texts: list[str] = []
    saw_timeout = False
    saw_collect_err = False
    saw_assertion_fail = False

    def _run_once(run_idx: int) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix=f"qsbx_r{run_idx}_", ignore_cleanup_errors=True) as tmp:
            tmp_dir = Path(tmp)
            test_file = tmp_dir / "test_candidate_isolated.py"
            worker_file = tmp_dir / "_sandbox_worker.py"
            out_json = tmp_dir / "result.json"

            test_file.write_text(test_code, encoding="utf-8")
            worker_file.write_text(WORKER_SCRIPT, encoding="utf-8")

            cfg = {
                "test_file": str(test_file),
                "target_file": str(target_path),
                "extra_sys_path": extra_sys_path or [],
                "out_json": str(out_json),
            }
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = "0"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTEST_ADDOPTS"] = ""
            env["TMP"] = str(tmp_dir)
            env["TEMP"] = str(tmp_dir)

            OS_TRANSIENT_CRASH_RCS = {3221226091, -1073741205, 3221225781, -1073741515, 3221225477, -1073741819}
            proc = None
            for _attempt in range(2):
                try:
                    proc = subprocess.run(
                        [str(target_python), str(worker_file), json.dumps(cfg)],
                        cwd=str(tmp_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout_sec,
                    )
                except subprocess.TimeoutExpired:
                    return {
                        "record": {"run": run_idx, "status": "TIMEOUT"},
                        "ok": False,
                        "timeout": True,
                        "collect_err": False,
                        "assert_fail": False,
                        "err_txt": f"TimeoutExpired after {timeout_sec}s",
                        "lines": set(),
                        "raw_lines": set(),
                        "arcs": set(),
                    }
                if out_json.exists() and out_json.stat().st_size > 0:
                    break
                if proc.returncode in OS_TRANSIENT_CRASH_RCS and _attempt == 0:
                    time.sleep(0.4)
                    continue
                break

            if not out_json.exists() or out_json.stat().st_size == 0:
                err_txt = (proc.stderr or proc.stdout or "")[:1500]
                return {
                    "record": {"run": run_idx, "status": "CRASH", "rc": proc.returncode},
                    "ok": False,
                    "timeout": False,
                    "collect_err": False,
                    "assert_fail": False,
                    "err_txt": err_txt,
                    "lines": set(),
                    "raw_lines": set(),
                    "arcs": set(),
                }

            try:
                res = json.loads(out_json.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:
                err_txt = f"JSONDecodeError: {exc}\n" + (proc.stderr or proc.stdout or "")[:1200]
                return {
                    "record": {"run": run_idx, "status": "CRASH", "rc": proc.returncode},
                    "ok": False,
                    "timeout": False,
                    "collect_err": False,
                    "assert_fail": False,
                    "err_txt": err_txt,
                    "lines": set(),
                    "raw_lines": set(),
                    "arcs": set(),
                }
            raw_lines = {int(x) for x in res.get("executed_lines", [])}
            ex_lines = raw_lines & exec_line_set
            ex_arcs = {tuple(a) for a in res.get("executed_arcs", [])}
            ok = (res["exit_code"] == 0 and res["passed"] >= 1 and res["failed"] == 0 and res["errors"] == 0)
            if ok:
                return {
                    "record": {"run": run_idx, "status": "PASS", "passed": res["passed"], "lines": len(ex_lines)},
                    "ok": True,
                    "timeout": False,
                    "collect_err": False,
                    "assert_fail": False,
                    "err_txt": "",
                    "lines": ex_lines,
                    "raw_lines": raw_lines,
                    "arcs": ex_arcs,
                }
            out_blob = "\n".join(o.get("longrepr", "") for o in res.get("outcomes", []))
            if not out_blob:
                out_blob = (proc.stdout + "\n" + proc.stderr)[:1500]
            return {
                "record": {
                    "run": run_idx,
                    "status": "FAIL",
                    "passed": res["passed"],
                    "failed": res["failed"],
                    "errors": res["errors"],
                    "lines": len(ex_lines),
                },
                "ok": False,
                "timeout": False,
                "collect_err": any(o.get("when") == "collect" for o in res.get("outcomes", [])),
                "assert_fail": ("AssertionError" in out_blob or "assert " in out_blob),
                "err_txt": out_blob,
                "lines": ex_lines,
                "raw_lines": raw_lines,
                "arcs": ex_arcs,
            }

    with ThreadPoolExecutor(max_workers=min(4, max(rerun_count, 1))) as pool:
        per_run_raw = list(pool.map(_run_once, range(rerun_count)))

    for item in per_run_raw:
        run_records.append(item["record"])
        union_exec_lines |= item["lines"]
        union_raw_exec_lines |= item.get("raw_lines", item["lines"])
        union_arcs |= item["arcs"]
        if item["ok"]:
            passed_runs += 1
        else:
            if item["err_txt"]:
                all_error_texts.append(item["err_txt"])
            saw_timeout = saw_timeout or item["timeout"]
            saw_collect_err = saw_collect_err or item["collect_err"]
            saw_assertion_fail = saw_assertion_fail or item["assert_fail"]

    # Determine strict verdict across all reruns
    if passed_runs == rerun_count:
        verdict = "VALID_PASS"
    elif 0 < passed_runs < rerun_count:
        verdict = "STATISTICAL_FLAKY"
    elif saw_timeout:
        verdict = "TIMEOUT"
    elif saw_collect_err:
        verdict = "SYNTAX_OR_IMPORT_ERROR"
    elif saw_assertion_fail:
        verdict = "ASSERTION_FAIL"
    else:
        verdict = "RUNTIME_ERROR"

    # Compute raw vs strict coverage
    tot_exec = max(len(exec_line_set), 1)
    raw_line_pct = round(100.0 * len(union_exec_lines) / tot_exec, 2)

    # Branch header coverage: count how many distinct outgoing arcs from branch headers were exercised
    # A branch header is counted as covered in proportion to distinct target transitions (capped at 2 per header)
    arcs_by_header: dict[int, set[int]] = {}
    for src_ln, dst_ln in union_arcs:
        if src_ln in branch_header_set:
            arcs_by_header.setdefault(src_ln, set()).add(dst_ln)
    covered_branch_headers = len(arcs_by_header)
    tot_branch_sides = max(len(branch_header_set) * 2, 1)
    exercised_branch_sides = sum(min(len(dsts), 2) for dsts in arcs_by_header.values())
    raw_branch_pct = round(100.0 * exercised_branch_sides / tot_branch_sides, 2) if branch_header_set else 100.0

    # Strict Valid Coverage: ONLY counted when verdict == VALID_PASS (3/3)!
    if verdict == "VALID_PASS":
        valid_line_pct = raw_line_pct
        valid_branch_pct = raw_branch_pct
    else:
        valid_line_pct = 0.0
        valid_branch_pct = 0.0

    fake_gap = round(raw_line_pct - valid_line_pct, 2)
    err_combined = "\n---\n".join(all_error_texts)[:2000]
    q_tag = classify_quantum_failure(verdict, err_combined)

    return SandboxResult(
        verdict=verdict,
        quantum_failure_tag=q_tag,
        passed_runs=passed_runs,
        total_runs=rerun_count,
        flaky=(verdict == "STATISTICAL_FLAKY"),
        oracle_strength=assertion_info["oracle_strength"],
        num_asserts=assertion_info["num_asserts"],
        valid_line_coverage_pct=valid_line_pct,
        valid_branch_coverage_pct=valid_branch_pct,
        raw_line_coverage_pct=raw_line_pct,
        raw_branch_coverage_pct=raw_branch_pct,
        fake_coverage_gap_pct=fake_gap,
        executed_lines_count=len(union_exec_lines),
        total_executable_lines=len(exec_line_set),
        covered_branch_headers=covered_branch_headers,
        total_branch_headers=len(branch_header_set),
        wall_time_sec=round(time.perf_counter() - t0, 3),
        error_excerpt=err_combined[:600],
        executed_lines=sorted(union_exec_lines),
        raw_executed_lines=sorted(union_raw_exec_lines),
        executed_arcs=[list(a) for a in sorted(union_arcs)],
        per_run_summaries=run_records,
    )


if __name__ == "__main__":
    print("Sandbox runner module loaded successfully. Protocol defaults:", load_protocol_defaults())
