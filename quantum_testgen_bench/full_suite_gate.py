"""Experimental full-suite gate. Only explicitly approved stand-alone circuit
comparison functions may ignore a single global phase. Never process controlled
embeddings, canonical constructors or API contracts requiring exact phase.
"""
import ast
import subprocess
import tempfile
from pathlib import Path

from quprobe_v5 import filter_equiv_stable_tests

_HELPER = """
def _quprobe_phase_close(actual, expected, **tol):
    import numpy as np
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        return False
    overlap = np.vdot(b, a)
    if not np.isfinite(overlap) or abs(overlap) == 0:
        return False
    return np.allclose(a, b * (overlap / abs(overlap)), **tol)
"""


def _sites(code, module, apis):
    """Yield eligible direct calls grouped by comparison helper."""
    tree = ast.parse(code)
    imports = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for item in node.names:
                imports.setdefault(item.asname or item.name.split(".")[0], set()).add((item.name, None))
        if isinstance(node, ast.ImportFrom) and not node.level:
            for item in node.names:
                imports.setdefault(item.asname or item.name, set()).add((node.module, item.name))
    if (imports.get("Operator") != {("qiskit.quantum_info", "Operator")}
            or imports.get("np") != {("numpy", None)}):
        return
    sources = {name for name, origins in imports.items()
               if len(origins) == 1 and next(iter(origins)) in {(module, api) for api in apis}}
    functions = [f for f in tree.body if isinstance(f, ast.FunctionDef)]
    sources.difference_update(f.name for f in functions)
    sources.difference_update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
                              and isinstance(n.ctx, ast.Store))
    if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in {"Operator", "np"}
           for n in ast.walk(tree)):
        return
    for fn in functions:
        if (fn.decorator_list or len(fn.args.args) < 2 or len(fn.body) != 3
                or fn.name in imports or fn.returns or any(a.annotation for a in fn.args.args)):
            continue
        assign, shape, check = fn.body
        if not (isinstance(assign, ast.Assign) and len(assign.targets) == 1
                and isinstance(assign.targets[0], ast.Name) and isinstance(shape, ast.Assert)
                and isinstance(check, ast.Assert) and isinstance(check.test, ast.Call)):
            continue
        circuit, target = [a.arg for a in fn.args.args[:2]]
        data = assign.targets[0].id + ".data"
        if (ast.unparse(assign.value) != f"Operator({circuit})"
                or ast.unparse(shape.test) != f"{data}.shape == {target}.shape"
                or ast.unparse(check.test.func) != "np.allclose"
                or [ast.unparse(a) for a in check.test.args] != [data, target]):
            continue
        refs = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == fn.name]
        verified = []
        if sum(f.name == fn.name for f in functions) != 1:
            continue
        for test in functions:
            if not test.name.startswith("test_") or any(a.arg in sources | {fn.name} for a in ast.walk(test)
                                                       if isinstance(a, ast.arg)):
                continue
            if any(isinstance(n, (ast.Import, ast.ImportFrom)) or
                   (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in sources | {fn.name})
                   for n in ast.walk(test)):
                continue
            for i, stmt in enumerate(test.body):
                if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                    continue
                call = stmt.value
                if ast.unparse(call.func) != fn.name or not call.args or not isinstance(call.args[0], ast.Name):
                    continue
                var = call.args[0].id
                previous = []
                for item in test.body[:i]:
                    if isinstance(item, ast.With) and all(
                            isinstance(ctx.context_expr, ast.Call)
                            and ast.unparse(ctx.context_expr.func) == "warnings.catch_warnings"
                            for ctx in item.items):
                        previous.extend(item.body)
                    else:
                        previous.append(item)
                bindings = [s for s in previous if isinstance(s, ast.Assign)
                            and len(s.targets) == 1 and ast.unparse(s.targets[0]) == var]
                if len(bindings) != 1 or not isinstance(bindings[0].value, ast.Call):
                    continue
                origin = bindings[0].value
                if ast.unparse(origin.func) not in sources:
                    continue
                # Allow only the binding, the comparison and read-only metadata checks.
                allowed = {bindings[0].targets[0], call.args[0]}
                for s in test.body:
                    if isinstance(s, ast.Assert) and isinstance(s.test, ast.Compare):
                        left = s.test.left
                        if isinstance(left, ast.Attribute) and left.attr == "num_qubits":
                            allowed.add(left.value)
                    if isinstance(s, ast.Assert) and isinstance(s.test, ast.Call):
                        if ast.unparse(s.test.func) == "isinstance" and s.test.args:
                            allowed.add(s.test.args[0])
                if all(n in allowed for n in ast.walk(test) if isinstance(n, ast.Name) and n.id == var):
                    verified.append((test.name, call.func))
        if verified:
            yield fn, verified, len(refs)


def discover_scopes(code, module, apis):
    return [fn.name for fn, calls, total in _sites(code, module, apis) if len(calls) == total]


def _specialize(code, module, apis, failing):
    """Redirect only reviewed uses to a private copy. Preserve the exact comparator."""
    edits, copies, audit = [], [], []
    for fn, calls, _ in _sites(code, module, apis):
        selected = [(test, node) for test, node in calls if test in failing]
        name = "_quprobe_standalone_" + fn.name
        if not selected or name in code or fn.args.kwonlyargs or fn.args.posonlyargs:
            continue
        if any(not isinstance(d, ast.Constant) for d in fn.args.defaults):
            continue
        call = fn.body[-1].test
        if any(k.arg not in ("atol", "rtol") for k in call.keywords):
            continue
        fn.name = name
        call.func = ast.Name(id="_quprobe_phase_close", ctx=ast.Load())
        copies.append(ast.unparse(fn))
        for test, node in selected:
            edits.append((node, name.encode()))
            audit.append(dict(test=test, line=node.lineno, helper=node.id))
    if not edits:
        return code, []
    return _replace_names(code, edits) + "\n\n" + "\n\n".join(copies), audit


def _replace_names(code, edits):
    offsets = [0]
    for line in code.encode("utf-8").splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    source = code.encode("utf-8")
    for node, replacement in sorted(edits, key=lambda e: (e[0].lineno, e[0].col_offset), reverse=True):
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        source = source[:start] + replacement + source[end:]
    return source.decode("utf-8")


def candidate(code, approved):
    """Only rewrite a unique direct np.allclose assertion per approved scope."""
    tree = ast.parse(code)
    if "_quprobe_phase_close" in code:
        return code
    edits = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name not in approved:
            continue
        matches = [s.test for s in fn.body if isinstance(s, ast.Assert)
                   and isinstance(s.test, ast.Call)
                   and ast.unparse(s.test.func) == "np.allclose"]
        if len(matches) != 1:
            continue
        call = matches[0]
        if len(call.args) != 2 or any(k.arg not in ("atol", "rtol") for k in call.keywords):
            continue
        edits.append((call.func, b"_quprobe_phase_close"))
    if not edits:
        return code
    return _replace_names(code, edits) + "\n" + _HELPER


def _passes(code, python):
    with tempfile.TemporaryDirectory() as td:
        Path(td, "test_suite.py").write_text(code, encoding="utf8")
        result = subprocess.run([str(python), "-m", "pytest", "-q", "test_suite.py"],
                                cwd=td, capture_output=True, timeout=120)
        return result.returncode == 0


def _evidence(meta):
    checks = meta.get("checks", {})
    if not checks or meta.get("status") not in {"VERIFIED_CLEAN", "REJECTED_SOME"}:
        return None
    failures = set()
    for transform, row in checks.items():
        failed = set(row["failed"])
        if row["rc"] != int(bool(failed)) or not failed.issubset(row["triggered"]):
            return None
        failures.update((transform, node) for node in failed)
    if bool(failures) != (meta["status"] == "REJECTED_SOME"):
        return None
    return {key: row["triggered"] for key, row in checks.items()}, failures


def refine(code, module, python, approved=(), *, apis=()):
    """Return original on inconclusive evidence; never use the gate's pruned suite."""
    def check(src):
        _, rejected, meta = filter_equiv_stable_tests(src, module, python, return_status=True)
        return meta, rejected

    report = {"status": "unchanged"}
    try:
        if not _passes(code, python):
            return code, {"status": "original_failed"}
        before, rejected = check(code)
        report["before"] = before
        report["rejections"] = [(x["name"], x["transform"]) for x in rejected]
        if before["status"] != "REJECTED_SOME":
            report["status"] = before["status"]
            return code, report
        if not any(x["transform"] == "GLOBAL_PHASE_CIRCUIT" for x in rejected):
            return code, report
        failing = {x["name"].split("[")[0] for x in rejected
                   if x["transform"] == "GLOBAL_PHASE_CIRCUIT"}
        # Limit repair to a failing test or a helper called directly by it.
        # A helper shared with another test must be reviewed separately.
        calls = {}
        for fn in ast.parse(code).body:
            if isinstance(fn, ast.FunctionDef):
                calls[fn.name] = {n.func.id for n in ast.walk(fn)
                                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        eligible = set(failing)
        for name in approved:
            callers = {fn for fn, names in calls.items() if name in names}
            if callers and callers <= failing:
                eligible.add(name)
        proposed = candidate(code, eligible.intersection(approved))
        if apis and "_quprobe_phase_close" not in code:
            proposed, sites = _specialize(proposed, module, apis, failing)
            report["specialized_calls"] = sites
            if sites and "def _quprobe_phase_close(" not in proposed:
                proposed += "\n" + _HELPER
        if proposed == code or not _passes(proposed, python):
            return code, report
        after, remaining = check(proposed)
        report["after"] = after
        old, new = _evidence(before), _evidence(after)
        if old and new and old[0] == new[0] and new[1] < old[1]:
            report["status"] = "partial_repair" if new[1] else "repaired"
            report["resolved_checks"] = sorted(old[1] - new[1])
            return proposed, report
    except (subprocess.TimeoutExpired, OSError, SyntaxError) as error:
        report["status"] = type(error).__name__
    return code, report
