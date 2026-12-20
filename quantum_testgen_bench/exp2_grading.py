"""Experiment 2 grading. Keep the historical Experiment 1 scorer reproducible."""
from __future__ import annotations

import ast
import importlib.abc
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path


class IncompleteGrade(RuntimeError):
    """A technical failure left no defensible score for this module and arm."""


def _pytest_worker(config: dict) -> int:
    target = config["module"]
    original = Path(config["original"])
    overlay = Path(config["overlay"]) if config.get("overlay") else None
    loaded = False

    class Overlay(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname != config["module"]:
                return None
            package_paths = [str(original.parent)] if original.name == "__init__.py" else None
            return importlib.util.spec_from_file_location(
                fullname, original, loader=self, submodule_search_locations=package_paths
            )

        def exec_module(self, module):
            nonlocal loaded
            loaded = True
            # Compile with overlay's path so inspect.getsource() resolves AST-unparsed line numbers
            # accurately (e.g. PennyLane @register_resources), while preserving module.__file__.
            exec(compile(overlay.read_bytes(), str(overlay), "exec"), module.__dict__)

    if overlay is not None:
        if target in sys.modules:
            raise RuntimeError(f"Target already imported before mutation overlay: {target}")
        sys.meta_path.insert(0, Overlay())

    import pytest
    passed, failures = [], []
    scorable, finished, collected = set(), set(), set()
    aborted = False

    def record_exception(nodeid, phase, excinfo):
        if excinfo is None:
            return
        exc = excinfo.value
        if isinstance(exc, (ImportError, OSError, MemoryError, subprocess.TimeoutExpired, SystemExit, KeyboardInterrupt, SyntaxError)):
            return
        if isinstance(exc, pytest.fail.Exception) and str(exc).lstrip().lower().startswith("timeout"):
            return
        frames = excinfo.traceback
        in_test = any(str(frame.path) == config["test"] for frame in frames)
        in_target = any(frame.frame.f_globals.get("__name__") == target for frame in frames)
        # During the test call body (after the identical suite passed the no-change AST control),
        # non-infra exceptions in test code (e.g. TypeError from a mutated dunder returning
        # NotImplemented, or ValueError/AttributeError/IndexError on a corrupted return value)
        # are genuine mutant kills even after the target frame has popped.
        if in_target or (phase == "call" and in_test) or (in_test and isinstance(exc, (AssertionError, pytest.fail.Exception))):
            scorable.add((phase, nodeid))

    class Outcomes:
        def pytest_collection_finish(self, session):
            collected.update(item.nodeid for item in session.items)

        def pytest_runtest_logfinish(self, nodeid, location):
            finished.add(nodeid)

        def pytest_keyboard_interrupt(self, excinfo):
            nonlocal aborted
            aborted = True

        def pytest_internalerror(self, excrepr, excinfo):
            nonlocal aborted
            aborted = True

        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_makereport(self, item, call):
            record_exception(item.nodeid, call.when, call.excinfo)

        def pytest_exception_interact(self, node, call, report):
            if report.when == "collect":
                record_exception(report.nodeid, "collect", call.excinfo)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                passed.append(report.nodeid)
            if report.failed:
                failures.append([report.when, report.nodeid])

        def pytest_collectreport(self, report):
            if report.failed:
                failures.append(["collect", report.nodeid])

    options = ["-q", "--tb=no", "-p", "no:cacheprovider", "-o", "addopts="]
    if config["stop_on_failure"]:
        options.append("-x")
    rc = int(pytest.main([*options, config["test"]], plugins=[Outcomes()]))
    Path(config["result"]).write_text(json.dumps({
        "rc": rc, "passed": passed, "failures": failures, "loaded": loaded,
        "completed": not aborted and finished == collected, "interrupted": aborted, "scorable": sorted(scorable),
    }), encoding="utf-8")
    return rc


def _run_scored_worker(python, directory, config, *, timeout, mutant=False):
    """Require both the process exit code and a matching structured pytest report."""
    errors = []
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_ADDOPTS": ""}
    for attempt in (1, 2):
        try:
            with tempfile.TemporaryDirectory(dir=directory) as attempt_dir:
                result = Path(attempt_dir) / "outcome.json"
                cfg = {**config, "result": str(result), "stop_on_failure": mutant}
                proc = subprocess.run(
                    [str(python), "-B", str(Path(__file__).resolve()), json.dumps(cfg)],
                    cwd=directory, env=env, capture_output=True, timeout=timeout,
                )
                if not result.is_file():
                    errors.append(f"process rc={proc.returncode}, missing pytest report")
                    continue
                evidence = json.loads(result.read_text(encoding="utf-8"))
                rc = evidence["rc"]
                failures = evidence["failures"]
                if proc.returncode != rc:
                    errors.append(f"process rc={proc.returncode}, pytest rc={rc}")
                    continue
                # An import-time test collection error can also be caused by an actual
                # mutant. Require successful control and evidence the overlay executed.
                failed_test = (rc == 1 and not evidence["interrupted"] and
                               any(phase in ("call", "setup", "teardown") for phase, _ in failures))
                failed_collection = rc in (1, 2) and any(phase == "collect" for phase, _ in failures)
                supported = all(item in evidence["scorable"] for item in failures)
                if rc == 0 and not failures and evidence["completed"]:
                    status = "SURVIVED"
                elif (failed_test or failed_collection) and (not mutant or (evidence["loaded"] and supported)):
                    status = "KILLED_COLLECTION" if failed_collection else "KILLED"
                elif not mutant and rc == 5 and not failures:
                    status = "NO_TESTS"
                else:
                    errors.append(f"pytest rc={rc}, failures={len(failures)}, attributable={supported}, overlay={evidence['loaded']}")
                    continue
                return {**evidence, "status": status, "attempts": attempt, "prior_errors": errors}
        except subprocess.TimeoutExpired:
            errors.append(f"timeout after {timeout}s")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    raise IncompleteGrade("INFRA_ERROR: " + " | ".join(errors))


def _mutation_score(suite, python, module, original, mutants, sandbox, template, directory):
    from fair_harness import compute_mutant_covered_lines

    if sandbox["verdict"] != "VALID_PASS" or not mutants:
        return template
    test = directory / "test_grade.py"
    test.write_text(suite, encoding="utf-8")
    cfg = {"module": module, "original": str(original), "test": str(test)}
    control_path = directory / "control_source.py"
    # Apply the same AST round trip used by the frozen mutator to the no-change control.
    control_path.write_text(ast.unparse(ast.parse(original.read_text(encoding="utf-8"))), encoding="utf-8")
    control = _run_scored_worker(python, directory, {**cfg, "overlay": str(control_path)}, timeout=120)
    if control["rc"] != 0 or not control["passed"]:
        raise IncompleteGrade(f"INFRA_ERROR: no-change mutation control failed, pytest rc={control['rc']}")
    covered = compute_mutant_covered_lines(original, set(sandbox["executed_lines"]),
                                            raw_executed_lines=set(sandbox["raw_executed_lines"]))

    def evaluate(item):
        idx, mutant = item
        path = directory / f"variant_{idx}.py"
        path.write_text(mutant.mutated_source, encoding="utf-8")
        try:
            ev = _run_scored_worker(python, directory, {**cfg, "overlay": str(path)}, timeout=120, mutant=True)
        except IncompleteGrade as exc:
            return {"mutant_id": mutant.mutant_id, "error": str(exc)}
        return {
            "mutant_id": mutant.mutant_id, "family": mutant.family, "operator": mutant.operator,
            "lineno": mutant.lineno, "equiv_risk": mutant.equiv_risk,
            "is_line_covered": mutant.lineno in covered, "killed": ev["status"].startswith("KILLED"),
            "status": ev["status"], "pytest_rc": ev["rc"], "failed_tests": ev["failures"],
            "overlay_loaded": ev["loaded"], "attempts": ev["attempts"], "prior_errors": ev["prior_errors"],
        }

    with ThreadPoolExecutor(max_workers=2) as pool:
        details = list(pool.map(evaluate, enumerate(mutants)))
    missing = [f"{d['mutant_id']} ({d['error']})" for d in details if "error" in d]
    if missing:
        raise IncompleteGrade("Unresolved mutant grades: " + ", ".join(missing))
    q = [d for d in details if d["family"] == "QUANTUM"]
    c = [d for d in details if d["family"] == "CLASSICAL"]
    cov = [d for d in details if d["is_line_covered"]]
    qcov = [d for d in q if d["is_line_covered"]]

    def kills(rows):
        return sum(d["killed"] for d in rows)

    def pct(rows, empty=None):
        return round(100 * kills(rows) / len(rows), 2) if rows else empty

    return {**template, "details": details, "control_pytest_rc": control["rc"],
            "killed_total": kills(details), "quantum_killed": kills(q), "classical_killed": kills(c),
            "fixed_mutation_score_pct": pct(details, 0.0), "fixed_quantum_mutation_score_pct": pct(q),
            "fixed_classical_mutation_score_pct": pct(c), "covered_fixed_mutants": len(cov),
            "covered_quantum_mutants": len(qcov), "killed_on_covered": kills(cov),
            "quantum_killed_on_covered": kills(qcov), "cond_mutation_score_pct": pct(cov, 0.0),
            "cond_quantum_mutation_score_pct": pct(qcov)}


def measure_generation_coverage(suite, mod_info):
    """Only run the unmodified target. No access to mutants or EqGate scores."""
    from sandbox_runner import run_test_in_sandbox
    if not suite.strip():
        return {"verdict": "EMPTY_OUTPUT", "valid_line_coverage_pct": 0.0}
    result = asdict(run_test_in_sandbox(
        suite, Path(mod_info["module_path"]).resolve(), Path(mod_info["target_python"]).resolve(),
        timeout_sec=90, rerun_count=3))
    if any(row.get("status") == "CRASH" for row in result["per_run_summaries"]):
        raise IncompleteGrade("INFRA_ERROR: coverage worker crashed")
    return result


def grade_test_suite(test_code, mod_info, frozen_mutants):
    from fair_harness import extract_passing_subset_ast
    from run_exp1_v3_baselines import _compute_testcase_stats, grade_test_suite as legacy_grade

    # Reuse the exact fixed denominators and empty-suite schema of Experiment 1.
    empty = legacy_grade("", mod_info, frozen_mutants)
    if not test_code.strip():
        return empty
    original = Path(mod_info["module_path"]).resolve()
    python = Path(mod_info["target_python"]).resolve()
    module = mod_info["module_import"]

    def sandbox(suite):
        return measure_generation_coverage(suite, mod_info)

    with tempfile.TemporaryDirectory(prefix="exp2_grade_") as tmp:
        directory = Path(tmp)
        sb = sandbox(test_code)
        mut = _mutation_score(test_code, python, module, original, frozen_mutants, sb, empty["mutation"], directory)
        po_sb, po_mut = sb, mut
        if sb["verdict"] != "VALID_PASS":
            test = directory / "test_grade.py"
            test.write_text(test_code, encoding="utf-8")
            evidence = _run_scored_worker(python, directory, {
                "module": module, "original": str(original), "test": str(test)
            }, timeout=120)
            def function_id(node):
                return node.partition("::")[2].split("[", 1)[0]
            passing = [function_id(node) for node in evidence["passed"]]
            failing = {function_id(node) for _, node in evidence["failures"]}
            kept, _, _ = extract_passing_subset_ast(test_code, passing, failing)
            po_sb = sandbox(kept) if kept.strip() else empty["passing_only_sandbox"]
            po_mut = _mutation_score(kept, python, module, original, frozen_mutants, po_sb, empty["mutation"], directory)
        return {"sandbox": sb, "mutation": mut, "testcase_stats": _compute_testcase_stats(sb),
                "passing_only_sandbox": po_sb, "passing_only_mutation": po_mut}


if __name__ == "__main__":
    sys.exit(_pytest_worker(json.loads(sys.argv[1])))
