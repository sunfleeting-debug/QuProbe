"""Clean-Room Shared Fair Benchmark Harness (`fair_harness.py`).

Guarantees 100% leveled infrastructure across ALL compared methods:
  - Identical docstring-compacted full-module view (`compact_source_with_line_numbers`)
  - Identical AST collision-safe & `__future__`-hoisting merger (`merge_test_snippets_safe`)
  - Identical `HIGH_LEVEL_QUANTUM_PRINCIPLES` shared verbatim by `L2_qprompt` and `L4_ours`
    (ZERO mutator operator hints, ZERO module-specific keywords!)
  - Identical offline frozen shared mutant evaluator (`evaluate_against_frozen_mutants`)
    computing BOTH Fixed-Pool Mutation Score (identical denominator!) and Conditional Oracle Depth.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "quantum_testgen_bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from quantum_mutator import MUTANT_WORKER_SCRIPT, MutantSpec

# ---------------------------------------------------------------------------
# 1. Clean, Domain-General Quantum Principles (Shared Verbatim: L2_qprompt & L4_ours)
#    STRICTLY ZERO mutator operator hints, ZERO module-specific keywords!
# ---------------------------------------------------------------------------

HIGH_LEVEL_QUANTUM_PRINCIPLES = (
    "QUANTUM SOFTWARE TESTING PRINCIPLES:\n"
    "- Verify quantitative outputs and domain invariants (such as numerical accuracy within appropriate tolerance, "
    "normalization and conservation laws, algebraic identities, and exact structural/functional properties) "
    "rather than checking only object existence, type, or shape.\n"
    "- Exercise non-trivial quantum inputs spanning general complex state spaces, multi-dimensional or composite "
    "structures, and invalid parameter preconditions.\n"
    "- Keep test instances computationally compact (small qubit/Hilbert dimensions and modest iteration counts) "
    "and deterministic (fixed random seeds) so tests execute rapidly and pass reliably across repeated runs.\n"
)

HIGH_LEVEL_CLASSICAL_PRINCIPLES = (
    "UNIT TESTING PRINCIPLES:\n"
    "- Verify exact return values, structural invariants, edge/boundary behaviors, and expected exception types "
    "rather than checking only object existence or type.\n"
    "- Keep tests fast, standalone, and 100% deterministic across repeated runs.\n"
)


# ---------------------------------------------------------------------------
# 2. Shared Docstring-Compacted Full-Module View (Same for ALL Methods!)
# ---------------------------------------------------------------------------

def compact_source_with_line_numbers(src: str, max_lines: int = 700) -> str:
    """Collapse multi-line docstrings to 1-line summaries while preserving 100% of executable code & exact line numbers."""
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        out = [f"{i:4d}: {ln}" for i, ln in enumerate(lines, 1)]
        return "\n".join(out[:max_lines])

    skip: dict[int, str | None] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ds = node.body[0]
                end_ln = getattr(ds, "end_lineno", ds.lineno)
                if end_ln - ds.lineno >= 2:
                    raw_doc = ds.value.value.strip()
                    first = raw_doc.splitlines()[0][:85] if raw_doc else ""
                    orig_line = lines[ds.lineno - 1]
                    indent = orig_line[: len(orig_line) - len(orig_line.lstrip())]
                    skip[ds.lineno] = f'{indent}"""{first} ..."""'
                    for ln in range(ds.lineno + 1, end_ln + 1):
                        skip[ln] = None

    out: list[str] = []
    for i, ln in enumerate(lines, 1):
        if i in skip:
            if skip[i] is not None:
                out.append(f"{i:4d}: {skip[i]}")
        elif ln.strip() and not ln.strip().startswith("#"):
            out.append(f"{i:4d}: {ln}")

    if len(out) > max_lines:
        half = max_lines // 2
        omitted = len(out) - max_lines
        return "\n".join(out[:half] + [f"... ({omitted} middle lines omitted) ..."] + out[-half:])
    return "\n".join(out)


def extract_module_api_skeleton(src: str, max_chars: int = 3200) -> str:
    """Extract compact imports + class headers + __init__/public method/function signatures."""
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.append(lines[node.lineno - 1])
        elif isinstance(node, ast.ClassDef):
            out.append(lines[node.lineno - 1])
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name == "__init__" or not item.name.startswith("_"):
                        sig_end = min(item.lineno + 3, getattr(item, "end_lineno", item.lineno))
                        for ln_no in range(item.lineno, sig_end + 1):
                            out.append(lines[ln_no - 1])
                            if lines[ln_no - 1].rstrip().endswith(":"):
                                break
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                sig_end = min(node.lineno + 3, getattr(node, "end_lineno", node.lineno))
                for ln_no in range(node.lineno, sig_end + 1):
                    out.append(lines[ln_no - 1])
                    if lines[ln_no - 1].rstrip().endswith(":"):
                        break
    return "\n".join(out)[:max_chars]


# ---------------------------------------------------------------------------
# 3. Shared AST Collision-Safe & `__future__`-Hoisting Segment Merger
# ---------------------------------------------------------------------------

def _is_pytest_fixture(node: ast.AST) -> bool:
    for dec in getattr(node, "decorator_list", []):
        s = ast.unparse(dec) if hasattr(ast, "unparse") else ""
        if "fixture" in s:
            return True
    return False


def _rename_segment_symbols_ast(code: str, seg_idx: int, seen_helpers: set[str]) -> tuple[str, set[str]]:
    """Namespace `test_*` functions always, and local helpers/classes/fixtures ONLY on collision."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        renamed = re.sub(r"\bdef\s+(test_\w+)\s*\(", lambda m: f"def {m.group(1)}_s{seg_idx}(", code)
        return renamed, set()

    local_renames: dict[str, str] = {}
    fixture_renames: dict[str, str] = {}
    defined_helpers: set[str] = set()
    test_counter = 0

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                test_counter += 1
                local_renames[node.name] = f"{node.name}_s{seg_idx}_{test_counter}"
            else:
                defined_helpers.add(node.name)
                if node.name in seen_helpers:
                    new_name = f"{node.name}_s{seg_idx}"
                    local_renames[node.name] = new_name
                    if _is_pytest_fixture(node):
                        fixture_renames[node.name] = new_name
        elif isinstance(node, ast.ClassDef):
            defined_helpers.add(node.name)
            if node.name in seen_helpers:
                local_renames[node.name] = f"{node.name}_s{seg_idx}"

    if not local_renames:
        return code, defined_helpers

    class _Renamer(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef):
            is_top = getattr(node, "col_offset", 1) == 0
            orig_name = node.name
            if is_top and node.name in local_renames:
                node.name = local_renames[node.name]
            if fixture_renames and (orig_name.startswith("test_") or _is_pytest_fixture(node)):
                for arg in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
                    if arg.arg in fixture_renames:
                        arg.arg = fixture_renames[arg.arg]
            return self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
            is_top = getattr(node, "col_offset", 1) == 0
            orig_name = node.name
            if is_top and node.name in local_renames:
                node.name = local_renames[node.name]
            if fixture_renames and (orig_name.startswith("test_") or _is_pytest_fixture(node)):
                for arg in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
                    if arg.arg in fixture_renames:
                        arg.arg = fixture_renames[arg.arg]
            return self.generic_visit(node)

        def visit_ClassDef(self, node: ast.ClassDef):
            if getattr(node, "col_offset", 1) == 0 and node.name in local_renames:
                node.name = local_renames[node.name]
            return self.generic_visit(node)

        def visit_Name(self, node: ast.Name):
            if node.id in local_renames:
                node.id = local_renames[node.id]
            return node

    try:
        new_tree = _Renamer().visit(tree)
        ast.fix_missing_locations(new_tree)
        return ast.unparse(new_tree), defined_helpers
    except Exception:
        renamed = re.sub(r"\bdef\s+(test_\w+)\s*\(", lambda m: f"def {m.group(1)}_s{seg_idx}(", code)
        return renamed, defined_helpers


def merge_test_snippets_safe(snippets: list[str]) -> str:
    """Collision-safe AST merger: hoists __future__ imports and namespaces test & colliding helper symbols."""
    if not snippets:
        return ""
    future_imports: list[str] = []
    merged = []
    seen_helpers: set[str] = set()
    for idx, code in enumerate(snippets):
        if not code or not code.strip():
            continue
        cleaned_lines = []
        for ln in code.splitlines():
            if re.match(r"^\s*from\s+__future__\s+import\s+", ln):
                stmt = ln.strip()
                if stmt not in future_imports:
                    future_imports.append(stmt)
            else:
                cleaned_lines.append(ln)
        cleaned_code = "\n".join(cleaned_lines)
        renamed, defs = _rename_segment_symbols_ast(cleaned_code, idx, seen_helpers)
        seen_helpers.update(defs)
        merged.append(f"# === Segment {idx} ===\n{renamed}\n")
    header = ("\n".join(future_imports) + "\n\n") if future_imports else ""
    return header + "\n".join(merged)


def split_test_file_ast(code: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a pytest file into (preamble_code, [(test_id, test_source), ...]).
    Supports BOTH top-level `def test_*` functions AND `class Test*:` test methods!
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "", []
    lines = code.splitlines()
    preamble = []
    tests = []
    def _node_start(n: ast.AST) -> int:
        decs = getattr(n, "decorator_list", None) or []
        return min([n.lineno] + [d.lineno for d in decs if hasattr(d, "lineno")])

    for node in tree.body:
        s, e = _node_start(node), getattr(node, "end_lineno", node.lineno)
        chunk = "\n".join(lines[s - 1 : e])
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            tests.append((node.name, chunk))
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            # Split class into header/fixtures/helpers + individual `def test_*` methods
            class_header_line = "\n".join(lines[s - 1 : node.lineno])
            class_helpers = []
            class_methods = []
            for item in node.body:
                ms, me = _node_start(item), getattr(item, "end_lineno", item.lineno)
                mchunk = "\n".join(lines[ms - 1 : me])
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                    class_methods.append((f"{node.name}::{item.name}", mchunk))
                else:
                    class_helpers.append(mchunk)
            if not class_methods:
                preamble.append(chunk)
            else:
                helper_body = ("\n\n".join(class_helpers) + "\n\n") if class_helpers else ""
                for tid, mchunk in class_methods:
                    wrapped = f"{class_header_line}\n{helper_body}{mchunk}"
                    tests.append((tid, wrapped))
        else:
            preamble.append(chunk)
    return "\n\n".join(preamble), tests


def _matches_test_id(tid: str, name_set: set[str]) -> bool:
    """Match either exact `Class::method` / `test_fn` OR bare method suffix."""
    if tid in name_set:
        return True
    bare = tid.split("::")[-1]
    return bare in name_set


def extract_passing_subset_ast(code: str, passed_names: list[str], failed_names: set[str]) -> tuple[str, str, list[tuple[str, str]]]:
    """Build clean pytest code containing ONLY passing tests (top-level `def test_*` or `class Test*` methods)."""
    preamble, tests = split_test_file_ast(code)
    pass_set = set(passed_names) - failed_names
    if not tests:
        # Safety fallback: if tests ran and ALL passed (e.g. non-standard collector), never wipe out passing code!
        if pass_set and not failed_names:
            return code, preamble, []
        return "", preamble, []

    kept_blocks: list[str] = []
    failed_blks: list[tuple[str, str]] = []
    # Re-group kept class methods under a single class definition if needed
    class_kept: dict[str, list[str]] = {}
    class_headers: dict[str, str] = {}
    for tid, blk in tests:
        is_fail = _matches_test_id(tid, failed_names)
        is_pass = (not is_fail) and _matches_test_id(tid, pass_set)
        if is_pass:
            if "::" in tid:
                cname = tid.split("::")[0]
                blines = blk.splitlines()
                class_headers[cname] = blines[0]
                class_kept.setdefault(cname, []).append("\n".join(blines[1:]))
            else:
                kept_blocks.append(blk)
        elif is_fail:
            failed_blks.append((tid, blk))

    for cname, bodies in class_kept.items():
        # Deduplicate repeated helper blocks if multiple methods kept in same class
        seen_lines: set[str] = set()
        merged_body_parts = []
        for b in bodies:
            if b not in seen_lines:
                seen_lines.add(b)
                merged_body_parts.append(b)
        kept_blocks.append(class_headers[cname] + "\n" + "\n\n".join(merged_body_parts))

    kept_code = (preamble + "\n\n" + "\n\n".join(kept_blocks)) if kept_blocks else ""
    return kept_code, preamble, failed_blks


# ---------------------------------------------------------------------------
# 4. Fair Per-Function Pass Filter (for L3b_filtered vs L3b_raw)
# ---------------------------------------------------------------------------

_FILTER_WORKER = r'''
import json, sys, pytest
tf = sys.argv[1]
passed, failed = [], []
class _Col:
    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            parts = report.nodeid.split("::")
            t = "::".join(parts[1:]).split("[")[0] if len(parts) > 1 else parts[-1].split("[")[0]
            if report.passed and t not in passed:
                passed.append(t)
            elif report.failed and t not in failed:
                failed.append(t)
        elif report.when == "setup" and report.failed:
            parts = report.nodeid.split("::")
            t = "::".join(parts[1:]).split("[")[0] if len(parts) > 1 else parts[-1].split("[")[0]
            if t not in failed:
                failed.append(t)
pytest.main(["-q", "--tb=no", "-o", "addopts=", tf], plugins=[_Col()])
print("FILTER_JSON:" + json.dumps({"passed": passed, "failed": failed}))
'''


def filter_passing_test_functions(test_code: str, target_python: Path, timeout_sec: int = 30) -> str:
    """Keep ONLY passing top-level `def test_*` functions from a multi-test file (fair L3b_filtered)."""
    if not test_code or not test_code.strip():
        return ""
    with tempfile.TemporaryDirectory(prefix="qfilt_") as tmp:
        tmp_dir = Path(tmp)
        tf = tmp_dir / "test_to_filter.py"
        wf = tmp_dir / "_filt_worker.py"
        tf.write_text(test_code, encoding="utf-8")
        wf.write_text(_FILTER_WORKER, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        try:
            proc = subprocess.run(
                [str(target_python), str(wf), str(tf)],
                cwd=str(tmp_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            for ln in reversed((proc.stdout or "").splitlines()):
                if ln.startswith("FILTER_JSON:"):
                    data = json.loads(ln[len("FILTER_JSON:"):])
                    kept, _, _ = extract_passing_subset_ast(test_code, data.get("passed", []), set(data.get("failed", [])))
                    return kept
        except Exception:
            return ""
    return ""


# ---------------------------------------------------------------------------
# 5. Offline Frozen Shared Mutant Pool Evaluator (Identical Exam Paper!)
# ---------------------------------------------------------------------------

def load_frozen_mutants(frozen_mutants_path: Path, module_import: str) -> list[MutantSpec]:
    data = json.loads(frozen_mutants_path.read_text(encoding="utf-8"))
    raw_list = data.get(module_import, [])
    return [MutantSpec(**m) for m in raw_list]


_UNCONDITIONAL_SIMPLE_STMTS = (
    ast.Return, ast.Assign, ast.AnnAssign, ast.AugAssign,
    ast.Expr, ast.Raise, ast.Assert, ast.Delete,
)


def compute_mutant_covered_lines(
    target_module_path: Path | str | None,
    executed_lines: set[int],
    raw_executed_lines: set[int] | None = None,
) -> set[int]:
    """Compute accurate line-execution evidence for mutant positions.

    Combines:
      1. Direct runtime executed lines (`raw_executed_lines` before statement-start intersection),
         capturing multi-line expressions/calls (`return [qp.CNOT(...), ...]`) and actually-taken
         comprehension/conditional lines directly from Python's tracer.
      2. Statement-start `executed_lines`.
      3. For constant-folded multi-line simple statements (`Assign`, `Return`, etc.) where Python emits
         bytecode only on `stmt.lineno`, propagates coverage to interior lines NOT enclosed in any lazy
         or conditional sub-expression (`Lambda`, `IfExp` branches, comprehensions, short-circuit `BoolOp` RHS).
    """
    cov: set[int] = {int(x) for x in executed_lines}
    if raw_executed_lines:
        cov |= {int(x) for x in raw_executed_lines}
    if not target_module_path or not cov:
        return cov
    try:
        src = Path(target_module_path).read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except Exception:
        return cov

    guarded_lines: set[int] = set()
    for node in ast.walk(tree):
        sub_nodes: list[ast.AST] = []
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            sub_nodes.append(node)
        elif isinstance(node, ast.IfExp):
            sub_nodes.extend([node.body, node.orelse])
        elif isinstance(node, ast.BoolOp) and len(node.values) > 1:
            sub_nodes.extend(node.values[1:])
        for sn in sub_nodes:
            s_ln = getattr(sn, "lineno", None)
            e_ln = getattr(sn, "end_lineno", None)
            if s_ln is not None and e_ln is not None:
                guarded_lines.update(range(int(s_ln), int(e_ln) + 1))

    propagated: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, _UNCONDITIONAL_SIMPLE_STMTS):
            s_ln = getattr(node, "lineno", None)
            e_ln = getattr(node, "end_lineno", None)
            if s_ln is not None and e_ln is not None and int(s_ln) in cov and int(e_ln) > int(s_ln):
                for ln in range(int(s_ln), int(e_ln) + 1):
                    if ln not in guarded_lines:
                        propagated.add(ln)
    return cov | propagated


def evaluate_against_frozen_mutants(
    test_code: str,
    module_import: str,
    target_python: Path,
    mutants: list[MutantSpec],
    executed_lines: set[int],
    suite_valid_pass: bool,
    timeout_sec: int = 45,
    max_workers: int = 2,
    raw_executed_lines: set[int] | None = None,
    target_module_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate a test suite against the EXACT SAME fixed offline mutant pool.

    Reports BOTH:
      - Fixed-Pool Mutation Score (`killed / total_fixed`) — identical denominator across all methods!
      - Conditional Oracle Depth (`killed_on_covered / covered_fixed`) — separates coverage vs assertion depth!
    If `suite_valid_pass` is False, every mutant is cleanly marked NOT_EVALUATED (0 killed) on the same fixed denominator.
    """
    tot_all = len(mutants)
    tot_q = sum(1 for m in mutants if m.family == "QUANTUM")
    tot_c = sum(1 for m in mutants if m.family == "CLASSICAL")

    if not suite_valid_pass or not test_code.strip() or tot_all == 0:
        return {
            "total_fixed_mutants": tot_all,
            "quantum_fixed_mutants": tot_q,
            "classical_fixed_mutants": tot_c,
            "killed_total": 0,
            "quantum_killed": 0,
            "classical_killed": 0,
            "killed_timeout_count": 0,
            "fixed_mutation_score_pct": 0.0,
            "fixed_quantum_mutation_score_pct": 0.0 if tot_q else None,
            "fixed_classical_mutation_score_pct": 0.0 if tot_c else None,
            "covered_fixed_mutants": 0,
            "covered_quantum_mutants": 0,
            "killed_on_covered": 0,
            "quantum_killed_on_covered": 0,
            "cond_mutation_score_pct": 0.0,
            "cond_quantum_mutation_score_pct": 0.0 if tot_q else None,
            "details": [
                {
                    "mutant_id": m.mutant_id, "family": m.family, "operator": m.operator,
                    "lineno": m.lineno, "equiv_risk": m.equiv_risk,
                    "is_line_covered": False, "killed": False, "status": "SUITE_FAILED",
                }
                for m in mutants
            ],
        }

    with tempfile.TemporaryDirectory(prefix="qmut_fixed_", ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        test_file = tmp_dir / "test_mut_target.py"
        worker_file = tmp_dir / "_mut_worker.py"
        test_file.write_text(test_code, encoding="utf-8")
        worker_file.write_text(MUTANT_WORKER_SCRIPT, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""

        OS_TRANSIENT_CRASH_RCS = {3221226091, -1073741205, 3221225781, -1073741515, 3221225477, -1073741819}
        mutant_cov_lines = compute_mutant_covered_lines(
            target_module_path, executed_lines, raw_executed_lines=raw_executed_lines
        )

        def _eval_one(m: MutantSpec) -> dict[str, Any]:
            is_cov = (m.lineno in mutant_cov_lines)
            mut_file = tmp_dir / f"{m.mutant_id}.py"
            mut_file.write_text(m.mutated_source, encoding="utf-8")
            cfg = {
                "module_import": module_import,
                "mutated_file": str(mut_file),
                "test_file": str(test_file),
                "extra_sys_path": [],
            }
            try:
                proc = None
                for _attempt in range(2):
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
                    if proc.returncode in OS_TRANSIENT_CRASH_RCS and _attempt == 0:
                        import time as _t
                        _t.sleep(0.4)
                        continue
                    break
                killed = (proc.returncode != 0)
                status = "KILLED" if killed else "SURVIVED"
            except subprocess.TimeoutExpired:
                killed = True
                status = "KILLED_TIMEOUT"

            return {
                "mutant_id": m.mutant_id,
                "family": m.family,
                "operator": m.operator,
                "lineno": m.lineno,
                "equiv_risk": m.equiv_risk,
                "is_line_covered": is_cov,
                "killed": killed,
                "status": status,
            }

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            details = list(pool.map(_eval_one, mutants))

    killed_total = sum(1 for d in details if d["killed"])
    killed_q = sum(1 for d in details if d["killed"] and d["family"] == "QUANTUM")
    killed_c = sum(1 for d in details if d["killed"] and d["family"] == "CLASSICAL")
    killed_to = sum(1 for d in details if d["status"] == "KILLED_TIMEOUT")

    cov_all = [d for d in details if d["is_line_covered"]]
    cov_q = [d for d in details if d["is_line_covered"] and d["family"] == "QUANTUM"]
    k_cov_all = sum(1 for d in cov_all if d["killed"])
    k_cov_q = sum(1 for d in cov_q if d["killed"])

    return {
        "total_fixed_mutants": tot_all,
        "quantum_fixed_mutants": tot_q,
        "classical_fixed_mutants": tot_c,
        "killed_total": killed_total,
        "quantum_killed": killed_q,
        "classical_killed": killed_c,
        "killed_timeout_count": killed_to,
        "fixed_mutation_score_pct": round(100.0 * killed_total / max(tot_all, 1), 2),
        "fixed_quantum_mutation_score_pct": round(100.0 * killed_q / tot_q, 2) if tot_q else None,
        "fixed_classical_mutation_score_pct": round(100.0 * killed_c / tot_c, 2) if tot_c else None,
        "covered_fixed_mutants": len(cov_all),
        "covered_quantum_mutants": len(cov_q),
        "killed_on_covered": k_cov_all,
        "quantum_killed_on_covered": k_cov_q,
        "cond_mutation_score_pct": round(100.0 * k_cov_all / len(cov_all), 2) if cov_all else 0.0,
        "cond_quantum_mutation_score_pct": round(100.0 * k_cov_q / len(cov_q), 2) if cov_q else None,
        "details": details,
    }
