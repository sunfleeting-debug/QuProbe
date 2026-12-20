"""Q-SemCov: White-Box Quantum Semantic Non-Degeneracy Coverage Analyzer.

A pure read-only dynamic program analysis (ZERO fault/mutant injection, ZERO
benchmark mutator coupling) that instruments a Python quantum module's AST to
measure three structural blind spots of classical line/branch coverage:

  1. AIC (Algebraic Identity Collapse):
     Conjugate / adjoint / transpose / inverse operations (`.conj()`, `.dag()`,
     `.adjoint()`, `.inverse()`, `.T`, `.H`, `np.conj(...)`, `transpose(...)`)
     whose execution collapsed to a mathematical identity (`op(x) == x` or purely
     real adjoint with `||Im(x)|| == 0`).
  2. TDS (Table / Dispatch Starvation):
     Constant lookup/dispatch dictionaries (>= 3 constant keys, e.g., Pauli
     phase tables, gate maps, label parsers) marked 100% line-covered at module
     import time whose keys were never queried during test execution.
  3. PCV (Phase / Complex-Subspace Vanishing):
     Explicit complex/phase expressions (`1j * ...`, `1j ** ...`, `exp(...)`
     with complex arguments) whose evaluated values during test execution never
     exhibited a non-zero imaginary component (`max |Im(val)| <= 1e-9`).

Records supported operations in pytest test calls. Direct table reads are scoped to the
instrumented target module. An unobserved key may be read by other consumers.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# AST Instrumentation (Pure Read-Only Observer Transformation)
# ---------------------------------------------------------------------------

AIC_METHOD_NAMES = frozenset({
    "conj", "conjugate", "dag", "adjoint", "inverse", "inv", "transpose",
})
AIC_PROP_NAMES = frozenset({"T", "H"})
AIC_FUNC_NAMES = frozenset({
    "conj", "conjugate", "transpose", "adjoint", "dagger", "dag", "inv", "pinv",
})
AIC_CONJ_SENSITIVE = frozenset({
    "conj", "conjugate", "dag", "adjoint", "H", "dagger",
})
PCV_FUNC_NAMES = frozenset({"exp", "expm"})


def _has_control_flow_expr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)):
            return True
    return False


def _has_complex_literal(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, complex):
            return True
    return False


def _is_const_key(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (str, int, float, bool, bytes))
    if isinstance(node, ast.Tuple):
        return all(_is_const_key(e) for e in node.elts)
    return False


def _extract_const_key(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_extract_const_key(e) for e in node.elts)
    return None


def _call_base_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


class _QSemCovInstrumentor(ast.NodeTransformer):
    """Instrument AIC, TDS, and PCV sites while preserving exact program semantics."""

    def __init__(self, source_lines: list[str]) -> None:
        self.source_lines = source_lines
        self.obligations: list[dict[str, Any]] = []
        self._scope_stack: list[str] = []
        self._class_self_data_attrs: list[set[str]] = []
        self._inside_annotation = False
        self._inside_pcv = False

    def _scope(self) -> str:
        return ".".join(self._scope_stack) if self._scope_stack else "<module>"

    def _snippet(self, node: ast.AST) -> str:
        ln = getattr(node, "lineno", 0)
        if 1 <= ln <= len(self.source_lines):
            return self.source_lines[ln - 1].strip()[:120]
        return ""

    def _add_ob(self, family: str, node: ast.AST, **extra: Any) -> int:
        oid = len(self.obligations)
        rec = {
            "id": oid,
            "family": family,
            "scope": self._scope(),
            "lineno": int(getattr(node, "lineno", 0)),
            "end_lineno": int(getattr(node, "end_lineno", getattr(node, "lineno", 0))),
            "snippet": self._snippet(node),
            **extra,
        }
        self.obligations.append(rec)
        return oid

    def _helper_attr(self, name: str) -> ast.Attribute:
        return ast.Attribute(
            value=ast.Name(id="__qsemcov__", ctx=ast.Load()),
            attr=name,
            ctx=ast.Load(),
        )

    # Track enclosing class / function names and skip type annotations + default args
    @staticmethod
    def _collect_self_assigned_attrs(class_node: ast.ClassDef) -> set[str]:
        """Collect attribute names assigned to `self.<attr>` in direct methods of `class_node`."""
        assigned: set[str] = set()

        def _walk_no_nested_class(n: ast.AST) -> None:
            for child in ast.iter_child_nodes(n):
                if isinstance(child, ast.ClassDef):
                    continue
                if (
                    isinstance(child, ast.Attribute)
                    and isinstance(child.ctx, ast.Store)
                    and isinstance(child.value, ast.Name)
                    and child.value.id == "self"
                ):
                    assigned.add(child.attr)
                _walk_no_nested_class(child)

        for stmt in class_node.body:
            if not isinstance(stmt, ast.ClassDef):
                _walk_no_nested_class(stmt)
        return assigned

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.bases = [self.visit(b) for b in node.bases]
        node.keywords = [self.visit(k) for k in node.keywords]
        self._scope_stack.append(node.name)
        self._class_self_data_attrs.append(self._collect_self_assigned_attrs(node))
        try:
            node.body = [self.visit(s) for s in node.body]
        finally:
            self._class_self_data_attrs.pop()
            self._scope_stack.pop()
        return node

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        # Skip annotations and default argument expressions to avoid side effects at def time
        self._scope_stack.append(node.name)
        node.body = [self.visit(s) for s in node.body]
        self._scope_stack.pop()
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._visit_func(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        if node.value is not None:
            node.value = self.visit(node.value)
        return node

    def visit_Dict(self, node: ast.Dict) -> ast.AST:
        # First visit children
        node.values = [self.visit(v) for v in node.values]
        if (
            len(node.keys) >= 3
            and all(_is_const_key(k) for k in node.keys)
            and not _has_control_flow_expr(node)
        ):
            const_keys = [_extract_const_key(k) for k in node.keys]
            # Avoid instrumenting giant non-dispatch dicts (> 128 entries) or pure numeric lookup tables
            # with >64 int keys that represent mathematical tables rather than symbolic dispatch;
            # keep <= 96 keys (covers all Pauli tables, gate maps, label tables).
            if len(const_keys) <= 96 and any(isinstance(k, (str, tuple)) for k in const_keys):
                key_strs = [repr(k) for k in const_keys]
                oid = self._add_ob("TDS", node, op="dict_table", keys=key_strs, num_keys=len(key_strs))
                return ast.copy_location(
                    ast.Call(
                        func=self._helper_attr("wrap_dict"),
                        args=[ast.Constant(value=oid), node],
                        keywords=[],
                    ),
                    node,
                )
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        node.value = self.visit(node.value)
        if (
            isinstance(node.ctx, ast.Load)
            and node.attr in AIC_PROP_NAMES
            and not _has_control_flow_expr(node.value)
        ):
            # Do not wrap `super().T` or class-stored data attributes like `self.H` (Hamiltonian) / `self.T` (Temp)
            if isinstance(node.value, ast.Call) and _call_base_name(node.value.func) == "super":
                return node
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and self._class_self_data_attrs
                and node.attr in self._class_self_data_attrs[-1]
            ):
                return node
            oid = self._add_ob("AIC", node, op=f".{node.attr}", conj_sensitive=(node.attr in AIC_CONJ_SENSITIVE))
            return ast.copy_location(
                ast.Call(
                    func=self._helper_attr("aic_prop"),
                    args=[ast.Constant(value=oid), node.value, ast.Constant(value=node.attr)],
                    keywords=[],
                ),
                node,
            )
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if not isinstance(node.ctx, ast.Load) or any(isinstance(x, (ast.Slice, ast.Starred)) for x in ast.walk(node.slice)):
            return self.generic_visit(node)
        node = self.generic_visit(node)
        return ast.copy_location(ast.Call(self._helper_attr("lookup"), [node.value, node.slice], []), node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if _has_control_flow_expr(node):
            return self.generic_visit(node)

        name = _call_base_name(node.func)
        if isinstance(node.func, ast.Attribute) and not node.keywords:
            if name == "get" and 1 <= len(node.args) <= 2 and not any(isinstance(a, ast.Starred) for a in node.args):
                visited = self.generic_visit(node)
                return ast.copy_location(ast.Call(self._helper_attr("observe_get"), [visited.func, *visited.args], []), node)
            if name in ("items", "values") and not node.args:
                visited = self.generic_visit(node)
                return ast.copy_location(ast.Call(self._helper_attr("view"), [visited.func], []), node)
        if name in AIC_METHOD_NAMES | AIC_FUNC_NAMES:
            func = node.func
            if isinstance(func, ast.Attribute) or (isinstance(func, ast.Name) and node.args):
                spelling = ast.unparse(func)
                visited = self.generic_visit(node)
                oid = self._add_ob("AIC", node, op=spelling, conj_sensitive=name in AIC_CONJ_SENSITIVE)
                return ast.copy_location(ast.Call(
                    self._helper_attr("aic_call"),
                    [ast.Constant(oid), visited.func, *visited.args], visited.keywords
                ), node)

        # 3. Check PCV exponential call: `np.exp(1j * ...)`, `expm(...)`
        cname = _call_base_name(node.func)
        if not self._inside_pcv and cname in PCV_FUNC_NAMES and len(node.args) >= 1:
            if _has_complex_literal(node):
                self._inside_pcv = True
                try:
                    visited = self.generic_visit(node)
                finally:
                    self._inside_pcv = False
                oid = self._add_ob("PCV", node, op=f"{cname}()")
                return ast.copy_location(
                    ast.Call(
                        func=self._helper_attr("pcv"),
                        args=[ast.Constant(value=oid), visited],
                        keywords=[],
                    ),
                    node,
                )

        return self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        if not self._inside_pcv and not _has_control_flow_expr(node) and _has_complex_literal(node):
            # Instrument the outermost complex binary expression (e.g. `rho_01_re + 1j * rho_01_im`, `1j ** (...)`)
            # Skip pure literal constants like `1 + 2j` (both operands constant)
            if not (isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant)):
                self._inside_pcv = True
                try:
                    visited = self.generic_visit(node)
                finally:
                    self._inside_pcv = False
                oid = self._add_ob("PCV", node, op=type(node.op).__name__)
                return ast.copy_location(
                    ast.Call(
                        func=self._helper_attr("pcv"),
                        args=[ast.Constant(value=oid), visited],
                        keywords=[],
                    ),
                    node,
                )
        return self.generic_visit(node)


def instrument_source_qsemcov(source: str) -> tuple[str, list[dict[str, Any]]]:
    """Return `(instrumented_source, obligations_metadata)` without touching disk."""
    tree = ast.parse(source)
    lines = source.splitlines()
    inst = _QSemCovInstrumentor(lines)
    new_tree = inst.visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree), inst.obligations


# ---------------------------------------------------------------------------
# Isolated Subprocess Worker
# ---------------------------------------------------------------------------

QSEMCOV_WORKER = r'''
import importlib.abc, importlib.util, json, sys, time, types
from pathlib import Path
import numpy as np
import pytest

cfg = json.loads(sys.stdin.read())
module_import = cfg["module_import"]
original_path = Path(cfg["original_path"])
inst_path = Path(cfg["inst_path"])
test_file = cfg["test_file"]
obligations = cfg["obligations"]
extra_sys_path = cfg.get("extra_sys_path") or []

for _p in reversed(extra_sys_path):
    if _p:
        while _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)


def _to_array(v):
    if isinstance(v, (bool, np.bool_)):
        return np.asarray(v, dtype=np.bool_)
    if isinstance(v, (int, float, complex, np.number)):
        return np.asarray(v)
    if isinstance(v, np.ndarray):
        if (np.issubdtype(v.dtype, np.number) or v.dtype == np.bool_) and v.size <= 16384:
            return v
        return None
    tn = type(v).__name__
    mod = getattr(type(v), "__module__", "")
    try:
        if tn == "Qobj" and hasattr(v, "full"):
            arr = np.asarray(v.full())
            return arr if arr.size <= 16384 else None
        if tn == "QobjEvo" and callable(v):
            q0 = v(0.0)
            if hasattr(q0, "full"):
                arr = np.asarray(q0.full())
                return arr if arr.size <= 16384 else None
        if "qutip" in mod and hasattr(v, "to_array") and hasattr(v, "shape"):
            shp = getattr(v, "shape", ())
            if shp and int(np.prod(shp)) <= 16384:
                arr = np.asarray(v.to_array())
                return arr if (np.issubdtype(arr.dtype, np.number) and arr.size <= 16384) else None
        if "scipy.sparse" in mod and hasattr(v, "toarray") and hasattr(v, "shape"):
            shp = getattr(v, "shape", ())
            if shp and int(np.prod(shp)) <= 16384:
                arr = np.asarray(v.toarray())
                return arr if ((np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_) and arr.size <= 16384) else None
        if "qiskit.quantum_info" in mod and hasattr(v, "data"):
            arr = np.asarray(v.data)
            return arr if ((np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_) and arr.size <= 16384) else None
        if tn == "QuantumCircuit" and getattr(v, "num_qubits", 99) <= 4:
            from qiskit.quantum_info import Operator
            return np.asarray(Operator(v).data)
        if "qiskit.circuit" in mod and hasattr(v, "to_matrix") and 0 < getattr(v, "num_qubits", 99) <= 4:
            arr = np.asarray(v.to_matrix())
            return arr if (np.issubdtype(arr.dtype, np.number) and arr.size <= 16384) else None
        if "cirq" in mod:
            import cirq as _cirq
            if _cirq.num_qubits(v) <= 4 and _cirq.has_unitary(v):
                return np.asarray(_cirq.unitary(v))
        if "pennylane" in mod and hasattr(v, "matrix"):
            w = getattr(v, "wires", None)
            if w is not None and 0 < len(w) <= 4:
                return np.asarray(v.matrix())
        if hasattr(type(v), "__complex__"):
            return np.asarray(complex(v))
    except Exception:
        return None
    return None


class _Observer:
    def __init__(self, obs_meta):
        self.active = False
        self._in_hook = False
        self.meta = {m["id"]: m for m in obs_meta}
        self.tables = {}
        self.canonical = {}
        self.bulk_views = set()
        self.registry_incomplete = False
        self.loaded = False
        self.aic_unknown = set()
        self.aic_non_algebraic = set()
        self.pcv_unknown = set()
        self.aic_exec = {}       # oid -> int
        self.aic_diff = {}       # oid -> bool (||op(x) - x|| > 1e-9 or bool array !=)
        self.aic_imag = {}       # oid -> bool (||Im(x)|| > 1e-9 or ||Im(y)|| > 1e-9)
        self.tds_hits = {}       # oid -> set(repr(key))
        self.pcv_exec = {}       # oid -> int
        self.pcv_max_imag = {}   # oid -> float
        self.pcv_nontriv = {}    # oid -> bool

    def wrap_dict(self, oid, d):
        # Built-in dicts have no weak references. Cap strong references and report
        # an incomplete measurement when the observer reaches the bound.
        if len(self.tables) < 4096:
            self.tables[id(d)] = (d, oid)
            self.canonical.setdefault(oid, {k: repr(k) for k in d})
        else:
            self.registry_incomplete = True
        return d

    def lookup(self, obj, key):
        result = obj[key]
        entry = self.tables.get(id(obj)) if self.active else None
        if entry is not None:
            self.record_tds(entry[1], key)
        return result

    def observe_get(self, fn, key, *defaults):
        entry = self.tables.get(id(getattr(fn, "__self__", None))) if self.active else None
        if entry is None:
            return fn(key, *defaults)
        missing = object()
        value = fn(key, missing)
        if value is missing:
            return defaults[0] if defaults else None
        self.record_tds(entry[1], key)
        return value

    def view(self, fn):
        result = fn()
        entry = self.tables.get(id(getattr(fn, "__self__", None))) if self.active else None
        if entry is not None:
            self.bulk_views.add(entry[1])
        return result

    def record_tds(self, oid, key):
        if type(key) in (str, int, bool, float, bytes) or isinstance(key, (np.str_, np.integer, np.floating, np.bytes_)) or (type(key) is tuple and all(type(k) in (str,int,bool,float,bytes) for k in key)):
            label = self.canonical[oid].get(key)
            if label is not None:
                self.tds_hits.setdefault(oid, set()).add(label)

    def _observe_aic(self, oid, x, y):
        if not self.active or self._in_hook:
            return
        cnt = self.aic_exec.get(oid, 0) + 1
        self.aic_exec[oid] = cnt
        if self.aic_diff.get(oid):
            return  # Already saturated; skip overhead!
        self._in_hook = True
        try:
            ax = _to_array(x)
            ay = _to_array(y)
            if ax is not None and ay is not None and ax.size and ay.size and np.all(np.isfinite(ax)) and np.all(np.isfinite(ay)):
                if ax.shape != ay.shape:
                    self.aic_diff[oid] = True
                elif ax.dtype == np.bool_ or ay.dtype == np.bool_:
                    if not np.array_equal(ax, ay):
                        self.aic_diff[oid] = True
                else:
                    try:
                        if float(np.max(np.abs(ax - ay))) > 1e-9:
                            self.aic_diff[oid] = True
                    except Exception:
                        self.aic_unknown.add(oid)
                try:
                    ix = float(np.max(np.abs(np.imag(ax)))) if np.iscomplexobj(ax) else 0.0
                    iy = float(np.max(np.abs(np.imag(ay)))) if np.iscomplexobj(ay) else 0.0
                    if max(ix, iy) > 1e-9:
                        self.aic_imag[oid] = True
                except Exception:
                    pass
            else:
                self.aic_unknown.add(oid)
        except Exception:
            self.aic_unknown.add(oid)
        finally:
            self._in_hook = False

    def aic_call(self, oid, fn, /, *args, **kwargs):
        self_obj = getattr(fn, "__self__", None)
        if self_obj is not None and not isinstance(self_obj, (types.ModuleType, type)):
            x = self_obj
        elif args:
            x = args[0]
        else:
            x = kwargs.get("a") if "a" in kwargs else kwargs.get("x")
        y = fn(*args, **kwargs)
        self._observe_aic(oid, x, y)
        return y

    def aic_prop(self, oid, x, attr):
        y = getattr(x, attr)
        if isinstance(x, types.ModuleType):
            self.aic_non_algebraic.add(oid)
            return y
        if not self.active or self._in_hook:
            return y
        self._in_hook = True
        try:
            is_alg = (
                isinstance(x, np.ndarray)
                or (hasattr(x, "shape") and hasattr(x, "dtype"))
                or type(x).__name__ in ("Qobj", "QobjEvo")
                or (_to_array(x) is not None)
            )
        except Exception:
            is_alg = False
        finally:
            self._in_hook = False
        if not is_alg:
            self.aic_non_algebraic.add(oid)
            return y
        self._observe_aic(oid, x, y)
        return y

    def pcv(self, oid, val):
        if not self.active or self._in_hook:
            return val
        cnt = self.pcv_exec.get(oid, 0) + 1
        self.pcv_exec[oid] = cnt
        if self.pcv_nontriv.get(oid):
            return val
        self._in_hook = True
        try:
            a = _to_array(val)
            if a is not None and a.size > 0 and np.all(np.isfinite(a)):
                mi = float(np.max(np.abs(np.imag(a)))) if np.iscomplexobj(a) else 0.0
                if mi > self.pcv_max_imag.get(oid, 0.0):
                    self.pcv_max_imag[oid] = mi
                if mi > 1e-9:
                    self.pcv_nontriv[oid] = True
            else:
                self.pcv_unknown.add(oid)
        except Exception:
            self.pcv_unknown.add(oid)
        finally:
            self._in_hook = False
        return val


observer = _Observer(obligations)


class _Overlay(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname != module_import:
            return None
        pkg = [str(original_path.parent)] if original_path.name == "__init__.py" else None
        return importlib.util.spec_from_file_location(
            fullname, str(original_path), loader=self, submodule_search_locations=pkg
        )

    def exec_module(self, module):
        observer.loaded = True
        module.__dict__["__qsemcov__"] = observer
        exec(compile(inst_path.read_bytes(), str(inst_path), "exec"), module.__dict__)


sys.modules.pop(module_import, None)
sys.meta_path.insert(0, _Overlay())


class _SemCovPlugin:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.rows = []

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_call(self, item):
        observer.active = True
        if cfg.get("batch_oracle"):
            self.rows = item.module._qp_rows
            item.module._qp_refs.clear()
        if cfg.get("return_probe"):
            self.rows = item.module._qo_rows
            item.module._qo_reset()

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_teardown(self, item, nextitem):
        observer.active = False

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            observer.active = False
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1


t0 = time.perf_counter()
plug = _SemCovPlugin()
rc = int(pytest.main(["-q", "--tb=no", "--no-header", "-p", "no:cacheprovider", "-o", "addopts=", test_file], plugins=[plug]))
wall = round(time.perf_counter() - t0, 3)

results = []
for ob in obligations:
    oid = ob["id"]
    fam = ob["family"]
    if fam == "AIC":
        ex = observer.aic_exec.get(oid, 0)
        diff = bool(observer.aic_diff.get(oid, False))
        imag = bool(observer.aic_imag.get(oid, False))
        satisfied = diff
        if diff:
            status = "SATISFIED"
        elif oid in observer.aic_unknown:
            status = "UNKNOWN"
        elif ex:
            status = "COLLAPSED"
        elif oid in observer.aic_non_algebraic:
            status = "NOT_ALGEBRAIC"
        else:
            status = "NOT_EXECUTED"
        results.append({
            **ob,
            "exec_count": ex,
            "diff_observed": diff,
            "imag_observed": imag,
            "satisfied": satisfied,
            "status": status,
        })
    elif fam == "TDS":
        all_keys = ob.get("keys") or []
        hits = sorted(observer.tds_hits.get(oid, set()) & set(all_keys))
        missed = [k for k in all_keys if k not in set(hits)]
        # Count each key as an atomic sub-obligation for granular coverage!
        satisfied = (len(missed) == 0 and len(all_keys) > 0)
        status = "SATISFIED" if satisfied else ("BULK_VIEW_UNKNOWN" if oid in observer.bulk_views else "NO_DIRECT_READ_FOR_SOME_KEYS")
        results.append({
            **ob,
            "bulk_view_observed": oid in observer.bulk_views,
            "hit_keys": hits,
            "missed_keys": missed,
            "hit_count": len(hits),
            "total_keys": len(all_keys),
            "satisfied": satisfied,
            "status": status,
        })
    elif fam == "PCV":
        ex = observer.pcv_exec.get(oid, 0)
        nontriv = bool(observer.pcv_nontriv.get(oid, False))
        mi = round(float(observer.pcv_max_imag.get(oid, 0.0)), 8)
        status = "SATISFIED" if nontriv else ("UNKNOWN" if oid in observer.pcv_unknown else ("COLLAPSED" if ex else "NOT_EXECUTED"))
        results.append({
            **ob,
            "exec_count": ex,
            "max_imag": mi,
            "satisfied": nontriv,
            "status": status,
        })

out = {
    "batch_oracle": plug.rows,
    "rc": rc,
    "passed": plug.passed,
    "failed": plug.failed,
    "wall_sec": wall,
    "obligations": results,
    "overlay_loaded": observer.loaded,
    "registry_incomplete": observer.registry_incomplete,
}
print("QSEMCOV_JSON:" + json.dumps(out, ensure_ascii=False))
'''


def summarize_qsemcov(raw: dict[str, Any]) -> dict[str, Any]:
    """Compute aggregate Q-SemCov coverage metrics (site-level & atomic-obligation-level)."""
    obs = raw.get("obligations") or []
    aic_all = [o for o in obs if o["family"] == "AIC"]
    aic = [o for o in aic_all if o.get("status") != "NOT_ALGEBRAIC"]
    aic_not_alg = len(aic_all) - len(aic)
    tds = [o for o in obs if o["family"] == "TDS"]
    pcv = [o for o in obs if o["family"] == "PCV"]

    aic_sat = sum(1 for o in aic if o["satisfied"])
    aic_col = sum(1 for o in aic if o["status"] == "COLLAPSED")
    aic_unk = sum(1 for o in aic if o["status"] == "UNKNOWN")
    pcv_sat = sum(1 for o in pcv if o["satisfied"])
    pcv_col = sum(1 for o in pcv if o["status"] == "COLLAPSED")
    pcv_unk = sum(1 for o in pcv if o["status"] == "UNKNOWN")
    tds_keys_tot = sum(o["total_keys"] for o in tds)
    tds_keys_hit = sum(o["hit_count"] for o in tds)
    tds_bulk_unk = sum(1 for o in tds if o.get("bulk_view_observed"))

    # Atomic obligation score: each algebraic AIC site (1) + each PCV site (1) + each TDS key (1)
    atomic_tot = len(aic) + len(pcv) + tds_keys_tot
    atomic_sat = aic_sat + pcv_sat + tds_keys_hit
    pct_atomic = round(100.0 * atomic_sat / atomic_tot, 2) if atomic_tot > 0 else None

    # Actionable unsatisfied obligations (prioritize EXECUTED-but-COLLAPSED & STARVED TDS keys!)
    gaps_aic_collapsed = [o for o in aic if o["status"] == "COLLAPSED"]
    gaps_aic_unexec = [o for o in aic if o["status"] == "NOT_EXECUTED"]
    gaps_pcv_collapsed = [o for o in pcv if o["status"] == "COLLAPSED"]
    gaps_pcv_unexec = [o for o in pcv if o["status"] == "NOT_EXECUTED"]
    gaps_tds = [o for o in tds if o["missed_keys"] and not o.get("bulk_view_observed")]

    return {
        "rc": raw.get("rc"),
        "passed": raw.get("passed", 0),
        "failed": raw.get("failed", 0),
        "wall_sec": raw.get("wall_sec", 0.0),
        "aic_total": len(aic),
        "aic_satisfied": aic_sat,
        "aic_collapsed": aic_col,
        "aic_unknown": aic_unk,
        "aic_not_algebraic": aic_not_alg,
        "tds_tables": len(tds),
        "tds_keys_total": tds_keys_tot,
        "tds_keys_hit": tds_keys_hit,
        "tds_bulk_unknown": tds_bulk_unk,
        "pcv_total": len(pcv),
        "pcv_satisfied": pcv_sat,
        "pcv_collapsed": pcv_col,
        "pcv_unknown": pcv_unk,
        "atomic_total": atomic_tot,
        "atomic_satisfied": atomic_sat,
        "qsemcov_pct": pct_atomic,
        "gaps": {
            "aic_collapsed": gaps_aic_collapsed,
            "aic_unexecuted": gaps_aic_unexec,
            "pcv_collapsed": gaps_pcv_collapsed,
            "pcv_unexecuted": gaps_pcv_unexec,
            "tds_starved": gaps_tds,
        },
        "obligations": obs,
    }


def run_qsemcov(
    test_code: str,
    module_import: str,
    module_path: Path | str,
    target_python: Path | str,
    timeout_sec: int = 90,
    extra_sys_path: list[str] | None = None,
    batch_oracle: bool = False,
    return_probe: bool = False,
) -> dict[str, Any]:
    """Instrument `module_path` with read-only Q-SemCov observers and run `test_code` once."""
    if not test_code or not test_code.strip():
        return {"error": "empty_test_code", "qsemcov_pct": None}
    orig = Path(module_path).resolve()
    src = orig.read_text(encoding="utf-8", errors="replace")
    try:
        inst_src, obligations = instrument_source_qsemcov(src)
    except SyntaxError as exc:
        return {"error": f"instrument_syntax_error:{exc}", "qsemcov_pct": None}

    with tempfile.TemporaryDirectory(prefix="qsemcov_") as td:
        tdp = Path(td)
        tf = tdp / "test_qsemcov_cand.py"
        inst_f = tdp / "inst_module.py"
        wf = tdp / "_qsemcov_worker.py"
        if return_probe and batch_oracle:
            raise ValueError("Use separate probe passes")
        if return_probe:
            from return_probe import instrument
            test_code = instrument(test_code, src, module_import)
        if batch_oracle:
            from batch_oracle import instrument
            test_code = instrument(test_code, src, module_import)
        tf.write_text(test_code, encoding="utf-8")
        inst_f.write_text(inst_src, encoding="utf-8")
        wf.write_text(QSEMCOV_WORKER, encoding="utf-8")
        cfg = {
            "batch_oracle": batch_oracle,
            "return_probe": return_probe,
            "module_import": module_import,
            "original_path": str(orig),
            "inst_path": str(inst_f),
            "test_file": str(tf),
            "obligations": obligations,
            "extra_sys_path": [str(Path(p).resolve()) for p in (extra_sys_path or [])],
        }
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        env["MPLBACKEND"] = "Agg"
        try:
            proc = subprocess.run(
                [str(target_python), "-B", str(wf)],
                input=json.dumps(cfg),
                cwd=str(tdp),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"qsemcov_timeout({timeout_sec}s)", "qsemcov_pct": None}
        except Exception as exc:
            return {"error": f"qsemcov_exc:{exc}", "qsemcov_pct": None}

        for ln in reversed((proc.stdout or "").splitlines()):
            if ln.startswith("QSEMCOV_JSON:"):
                raw = json.loads(ln[len("QSEMCOV_JSON:"):])
                if proc.returncode or raw["rc"] or not raw["passed"] or not raw["overlay_loaded"] or raw["registry_incomplete"]:
                    return {"error": "incomplete measurement", "qsemcov_pct": None,
                            **{k: raw[k] for k in ("rc","passed","failed","overlay_loaded","registry_incomplete")}}
                summary = summarize_qsemcov(raw)
                if batch_oracle:
                    summary["batch_oracle"] = raw["batch_oracle"]
                if return_probe:
                    summary["return_probe"] = raw["batch_oracle"]
                return summary
        return {
            "error": f"no_marker_rc={proc.returncode}",
            "stderr_tail": (proc.stderr or "")[-400:],
            "qsemcov_pct": None,
        }


def audit_shallow_oracles_ast(test_code: str, sem: dict[str, Any]) -> list[str]:
    """Identify scopes with satisfied Q-SemCov sites whose tests lack strong quantitative assertions."""
    if not test_code or not sem or sem.get("error"):
        return []
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return []
    # Collect scopes that have AIC/TDS/PCV obligations
    interesting_scopes: set[str] = set()
    for o in (sem.get("obligations") or []):
        sc = (o.get("scope") or "").split(".")[-1]
        if sc and not sc.startswith("_") and sc != "<module>":
            interesting_scopes.add(sc)
    if not interesting_scopes:
        return []

    strong_calls = {
        "assert_allclose", "assert_almost_equal", "assert_array_almost_equal",
        "assert_array_equal", "allclose", "isclose", "approx", "equiv",
    }
    scope_strong: dict[str, int] = {s: 0 for s in interesting_scopes}
    scope_called: dict[str, int] = {s: 0 for s in interesting_scopes}

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test_"):
            continue
        called_here: set[str] = set()
        has_quant = False
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                fn = _call_base_name(sub.func)
                if fn in interesting_scopes:
                    called_here.add(fn)
                if fn in strong_calls:
                    has_quant = True
            elif isinstance(sub, ast.Assert):
                txt = ast.unparse(sub.test) if hasattr(ast, "unparse") else ""
                # Ignore shallow shape/dim/isinstance/is not None/len assertions
                shallow = (
                    "isinstance(" in txt
                    or "is not None" in txt
                    or ".shape" in txt
                    or ".dim" in txt
                    or ".num_qubits" in txt
                    or "len(" in txt
                )
                if not shallow and ("==" in txt or "allclose" in txt or "isclose" in txt or "approx" in txt):
                    has_quant = True
        for sc in called_here:
            scope_called[sc] += 1
            if has_quant:
                scope_strong[sc] += 1

    weak = [sc for sc in sorted(interesting_scopes) if scope_called[sc] > 0 and scope_strong[sc] == 0]
    return weak


def saturated_oracle_focus(sem, round_index):
    """Use only complete, nonempty runtime measurements to switch objectives."""
    if not sem or sem.get("error") or not sem.get("atomic_total"):
        return ""
    if sem.get("atomic_satisfied") != sem["atomic_total"]:
        return ""
    task = (
        "Derive an independent expected result for two asymmetric inputs. "
        "Choose a pair with matching norms and different relative phases or operand order. "
        "Assert the predicted difference using a contract-valid observable."
        if round_index == 1 else
        "Exercise a distinct parameter boundary or optional execution path. "
        "Check the output against a small independent reference calculation. "
        "For circuit synthesis, compare the action on coherent superpositions across paths."
    )
    return (
        f"All measured semantic obligations are satisfied. Write standalone pytest functions "
        f"named test_qsc_r{round_index}_*. {task} "
        "Preserve exact coordinates when the API specifies them. For standalone circuits "
        "with phase freedom, allow one common phase across the entire operator. "
        "Apply the shallow-oracle diagnostics above where available."
    )


def format_qsemcov_obligations_for_prompt(
    sem: dict[str, Any],
    test_code: str = "",
    max_items: int = 16,
) -> str:
    """Render exact actionable Q-SemCov unsatisfied obligations for breadth-preserving LLM hardening."""
    if not sem or sem.get("error"):
        return ""
    gaps = sem.get("gaps") or {}
    lines: list[str] = []

    def _add(tag: str, msg: str) -> None:
        if len(lines) < max_items:
            lines.append(f"- [{tag}] {msg}")

    # Priority 1: Executed-but-collapsed AIC (highest yield — line already reached, just degenerate input!)
    for o in gaps.get("aic_collapsed") or []:
        _add(
            "AIC-COLLAPSED",
            f"L{o['lineno']} in `{o['scope']}` (`{o['op']}`): `{o['snippet']}` — "
            f"executed {o['exec_count']}x ONLY on degenerate inputs where `{o['op']}` collapsed to identity "
            f"(e.g. real/symmetric/self-inverse input)! "
            f"Choose a distinguishing input permitted by the public contract and assert a corresponding observable.",
        )

    # Priority 2: Executed-but-collapsed PCV
    for o in gaps.get("pcv_collapsed") or []:
        _add(
            "PCV-COLLAPSED",
            f"L{o['lineno']} in `{o['scope']}` (`{o['op']}`): `{o['snippet']}` — "
            f"executed {o['exec_count']}x ONLY with zero imaginary part (max |Im|={o['max_imag']})! "
            f"Use non-trivial complex/fractional parameters so the imaginary phase is nonzero and quantitatively verified.",
        )

    # Priority 3: Starved constant dispatch / lookup table keys (TDS)
    for o in gaps.get("tds_starved") or []:
        mk = o["missed_keys"]
        shown = ", ".join(mk[:12]) + (f", ... (+{len(mk)-12} more)" if len(mk) > 12 else "")
        _add(
            "TDS-UNEXERCISED-KEYS",
            f"L{o['lineno']} in `{o['scope']}` (`{o['hit_count']}/{o['total_keys']}` keys hit): "
            f"keys without an observed direct value read in this module: [{shown}]. "
            f"Invoke the public API to exercise EVERY listed key and assert its exact matrix/phase/gate semantics (not just shape/type)!",
        )

    # Priority 4: Satisfied TDS tables whose keys might still only have shallow assertions
    weak_scopes = audit_shallow_oracles_ast(test_code, sem) if test_code else []
    for sc in weak_scopes[:4]:
        _add(
            "SHALLOW-ORACLE-API",
            f"`{sc}` was called only in tests with shallow shape/type/dim checks — "
            f"add exact quantitative (contract-safe) matrix/phase/unitary assertions verifying its mathematical semantics!",
        )

    # Priority 5: Unexecuted AIC / PCV lines
    for o in (gaps.get("aic_unexecuted") or [])[:4]:
        _add(
            "AIC-UNREACHED",
            f"L{o['lineno']} in `{o['scope']}` (`{o['op']}`): `{o['snippet']}` — "
            f"never executed yet; reach this path with non-degenerate complex inputs.",
        )
    for o in (gaps.get("pcv_unexecuted") or [])[:4]:
        _add(
            "PCV-UNREACHED",
            f"L{o['lineno']} in `{o['scope']}` (`{o['op']}`): `{o['snippet']}` — "
            f"never executed yet; reach this path with nontrivial complex/phase parameters.",
        )

    if not lines:
        return ""
    header = (
        f"WHITE-BOX QUANTUM SEMANTIC COVERAGE (`Q-SemCov`) OBLIGATIONS "
        f"(current Q-SemCov={sem.get('qsemcov_pct')}%, "
        f"AIC={sem.get('aic_satisfied')}/{sem.get('aic_total')}, "
        f"TDS={sem.get('tds_keys_hit')}/{sem.get('tds_keys_total')}, "
        f"PCV={sem.get('pcv_satisfied')}/{sem.get('pcv_total')}):\n"
        "The following lines/lookup tables were marked covered (or skipped) by line coverage, "
        "yet white-box semantic instrumentation proved they collapsed to trivial/identity behavior or were never queried:"
    )
    return header + "\n" + "\n".join(lines)
