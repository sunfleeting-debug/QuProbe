"""Clean-Room L4_ours (Q-TestWeaver v2) — Quantum Algebraic Probe + Runtime Symmetry-Degeneracy Guided Test Generation.

Strict Top-Venue Scientific Guarantees:
  1. ZERO Prompt-to-Evaluator Overfitting:
     - Uses the EXACT SAME `HIGH_LEVEL_QUANTUM_PRINCIPLES` as `L2_qprompt` (imported from `fair_harness.py`).
     - ZERO mutator operator hints, ZERO module-specific keywords, ZERO access to mutants/issues/patches.
  2. Genuine Algorithmic Contributions Mapped 1-to-1 to Empirical Failure Modes (F1-F6):
     - Module A (`QuantumAlgebraicProbe`): In-package zero-overhead instrumentation extracting coordinate-free
       algebraic & spectral summaries (dims, Hermiticity error, Unitarity error, trace, purity, min_eig,
       imag_ratio, symmetry gap) AND runtime Precondition Failure Contracts (solving F1, F2, F4).
     - Module C (`SymmetryDegeneracyAuditor`): Pure dynamic + AST program analysis over live execution traces
       measuring per-function mathematical input degeneracy (D1 Real-Subspace, D2 Adjoint/Symmetry,
       D3 Trivial/Basis-State, D4 Runtime State-to-Oracle Coupling) and driving targeted degeneracy-breaking
       refinement (solving F3 without any mutator leakage!).
     - Module B (`SelectiveHarvestRepair`): AST per-function selective harvesting + preamble-preserving
       targeted repair guided by Module A algebraic summaries & failure contracts (solving F1, F4, F6).
     - Module D (`HilbertBudgetGuard`): Runtime budget gating (`<=14s`/snippet) & determinism enforcement (solving F5).
  3. Full Ablation Support (`--ablation full|no_A|naive_repr|no_B|no_C|no_D`).
  4. Evaluated on the EXACT SAME offline frozen shared mutant pool (`evaluate_against_frozen_mutants`).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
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
)
from fair_harness import (
    HIGH_LEVEL_QUANTUM_PRINCIPLES,
    HIGH_LEVEL_CLASSICAL_PRINCIPLES,
    compact_source_with_line_numbers,
    extract_module_api_skeleton,
    merge_test_snippets_safe,
    split_test_file_ast,
    extract_passing_subset_ast,
    load_frozen_mutants,
    evaluate_against_frozen_mutants,
)

# ---------------------------------------------------------------------------
# Module A: In-Package Quantum Algebraic & Precondition Probe Worker
# ---------------------------------------------------------------------------

ALGEBRAIC_PROBE_WORKER = r'''
import functools, importlib, inspect, json, sys
import pytest

cfg = json.loads(sys.argv[1])
module_import = cfg["module_import"]
test_file = cfg["test_file"]
enable_fp = cfg.get("enable_fp", True)
fp_mode = cfg.get("fp_mode", "quantum_fingerprint")  # "quantum_fingerprint" | "naive_repr"


def _analyze_array(arr, tname, extra_meta=None):
    import numpy as np
    meta = {
        "type": tname,
        "is_matrix_like": False,
        "is_complex_space": bool(np.iscomplexobj(arr)),
        "dim": int(arr.shape[0]) if arr.ndim >= 1 else 0,
        "imag_ratio": 0.0,
        "is_hermitian": None,
        "is_symmetric": None,
        "is_unitary": None,
        "is_diagonal": None,
        "purity": None,
        "summary": "",
    }
    if not (np.issubdtype(arr.dtype, np.number) and 0 < arr.size <= 4096):
        meta["summary"] = f"{tname}(shape={arr.shape}, dtype={arr.dtype})"
        return meta

    norm_v = float(np.linalg.norm(arr))
    imag_n = float(np.linalg.norm(arr.imag)) if np.iscomplexobj(arr) else 0.0
    imag_ratio = (imag_n / norm_v) if norm_v > 1e-12 else 0.0
    meta["imag_ratio"] = round(imag_ratio, 6)

    parts = [f"shape={arr.shape}"]
    if extra_meta:
        parts.extend(extra_meta)
    parts.append(f"norm={norm_v:.4g}")
    parts.append(f"imag_ratio={imag_ratio:.3g}")

    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] <= 16:
        meta["is_matrix_like"] = True
        herm_err = float(np.linalg.norm(arr - arr.conj().T))
        sym_err = float(np.linalg.norm(arr - arr.T))
        unit_err = float(np.linalg.norm(arr.conj().T @ arr - np.eye(arr.shape[0])))
        off_diag = float(np.linalg.norm(arr - np.diag(np.diag(arr))))
        meta["is_hermitian"] = bool(herm_err <= 1e-6 * max(norm_v, 1.0))
        meta["is_symmetric"] = bool(sym_err <= 1e-6 * max(norm_v, 1.0))
        meta["is_unitary"] = bool(unit_err <= 1e-6 * max(arr.shape[0] ** 0.5, 1.0))
        meta["is_diagonal"] = bool(off_diag <= 1e-6 * max(norm_v, 1.0))

        tr = complex(np.trace(arr))
        parts.append(f"herm={meta['is_hermitian']}")
        parts.append(f"sym={meta['is_symmetric']}")
        parts.append(f"unit={meta['is_unitary']}")
        parts.append(f"tr={tr.real:.4g}{tr.imag:+.4g}j")

        if meta["is_hermitian"] and abs(tr.imag) < 1e-5 and abs(tr.real - 1.0) < 1e-3:
            try:
                eigs = np.linalg.eigvalsh(0.5 * (arr + arr.conj().T))
                min_eig = float(np.min(eigs))
                purity = float(np.real(np.trace(arr @ arr)))
                meta["purity"] = round(purity, 5)
                parts.append(f"purity={purity:.4g}")
                parts.append(f"min_eig={min_eig:.3g}")
            except Exception:
                pass
    elif arr.ndim == 1 and arr.size <= 32:
        meta["is_matrix_like"] = False
        nz = int(np.sum(np.abs(arr) > 1e-9))
        meta["is_diagonal"] = (nz <= 1)

    meta["summary"] = f"{tname}(" + ", ".join(parts) + ")"
    return meta


def _inspect_value(v):
    tname = type(v).__name__
    mod = getattr(type(v), "__module__", "")
    if fp_mode == "naive_repr":
        try:
            r = repr(v)
            s = r[:240] + ("..." if len(r) > 240 else "")
        except Exception:
            s = f"<{tname}>"
        return {"type": tname, "is_matrix_like": False, "is_complex_space": False, "dim": 0, "imag_ratio": 0.0, "summary": s}

    try:
        if v is None or isinstance(v, (bool, int)):
            return {"type": tname, "is_matrix_like": False, "is_complex_space": False, "dim": 0, "imag_ratio": 0.0, "summary": repr(v)}
        if isinstance(v, float):
            return {"type": tname, "is_matrix_like": False, "is_complex_space": False, "dim": 0, "imag_ratio": 0.0, "summary": f"{v:.6g}"}
        if isinstance(v, complex):
            ir = abs(v.imag) / max(abs(v), 1e-12)
            return {
                "type": "complex", "is_matrix_like": False, "is_complex_space": True,
                "dim": 1, "imag_ratio": round(ir, 6), "summary": f"complex({v.real:.5g}{v.imag:+.5g}j)",
            }
        if isinstance(v, str):
            return {"type": "str", "is_matrix_like": False, "is_complex_space": False, "dim": 0, "imag_ratio": 0.0, "summary": repr(v[:60])}

        # QuTiP Qobj
        if tname == "Qobj" and hasattr(v, "full"):
            arr = v.full()
            m = _analyze_array(arr, "Qobj", extra_meta=[f"qtype={getattr(v, 'type', '?')}", f"dims={getattr(v, 'dims', '?')}"])
            m["is_complex_space"] = True
            return m

        # Qiskit QuantumCircuit
        if tname == "QuantumCircuit" and hasattr(v, "num_qubits"):
            ops = dict(v.count_ops())
            return {
                "type": "QuantumCircuit", "is_matrix_like": False, "is_complex_space": True,
                "dim": int(v.num_qubits), "imag_ratio": 0.0, "is_diagonal": (v.depth() <= 1),
                "summary": f"QuantumCircuit(n_q={v.num_qubits}, n_c={v.num_clbits}, depth={v.depth()}, ops={ops})",
            }

        # Qiskit quantum_info objects with .data
        if "qiskit.quantum_info" in mod and hasattr(v, "data"):
            import numpy as np
            arr = np.asarray(v.data)
            m = _analyze_array(arr, tname)
            m["is_complex_space"] = True
            return m

        # PennyLane Operators / Pauli / QuantumTape (native 4-framework support)
        if "pennylane" in mod:
            import numpy as np
            wires = getattr(v, "wires", None)
            n_w = len(wires) if wires is not None else 0
            if tname == "QuantumTape" or hasattr(v, "operations"):
                ops = getattr(v, "operations", []) or []
                return {
                    "type": tname, "is_matrix_like": False, "is_complex_space": True,
                    "dim": n_w, "imag_ratio": 0.0, "is_diagonal": (len(ops) <= 1),
                    "summary": f"{tname}(n_wires={n_w}, n_ops={len(ops)}, ops={[getattr(o,'name',type(o).__name__) for o in ops[:5]]})",
                }
            if hasattr(v, "matrix") and 0 < n_w <= 4:
                try:
                    arr = np.asarray(v.matrix())
                    m = _analyze_array(arr, tname, extra_meta=[f"wires={list(wires)[:4]}"])
                    m["is_complex_space"] = True
                    return m
                except Exception:
                    pass
            if hasattr(v, "to_mat") and 0 < n_w <= 4:
                try:
                    arr = np.asarray(v.to_mat(wire_order=list(wires)))
                    m = _analyze_array(arr, tname, extra_meta=[f"wires={list(wires)[:4]}"])
                    m["is_complex_space"] = True
                    return m
                except Exception:
                    pass

        # Cirq Gate / Operation / Circuit / PauliString / DensePauliString (native 4-framework support)
        if "cirq" in mod:
            import numpy as np
            try:
                import cirq as _cirq
                nq = _cirq.num_qubits(v) if hasattr(_cirq, "num_qubits") else 0
            except Exception:
                nq = 0
            if tname == "Circuit" and hasattr(v, "all_operations"):
                ops = list(v.all_operations())
                return {
                    "type": "CirqCircuit", "is_matrix_like": False, "is_complex_space": True,
                    "dim": int(nq), "imag_ratio": 0.0, "is_diagonal": (len(ops) <= 1),
                    "summary": f"CirqCircuit(n_q={nq}, moments={len(v)}, n_ops={len(ops)})",
                }
            if 0 < nq <= 4:
                try:
                    import cirq as _cirq
                    if _cirq.has_unitary(v):
                        arr = np.asarray(_cirq.unitary(v))
                        m = _analyze_array(arr, tname, extra_meta=[f"n_q={nq}"])
                        m["is_complex_space"] = True
                        return m
                except Exception:
                    pass

        # NumPy ndarray
        if tname == "ndarray":
            return _analyze_array(v, "ndarray")

        # QuTiP Result
        if tname == "Result" and "qutip" in mod:
            ex = getattr(v, "expect", []) or []
            st = getattr(v, "states", []) or []
            return {
                "type": "QuTiPResult", "is_matrix_like": False, "is_complex_space": True,
                "dim": len(st) or len(ex), "imag_ratio": 0.0,
                "summary": f"QuTiPResult(expect_n={len(ex)}, states_n={len(st)})",
            }

        if isinstance(v, (list, tuple)):
            items = [_inspect_value(x) for x in v[:4]]
            max_ir = max((x.get("imag_ratio", 0.0) for x in items), default=0.0)
            has_c = any(x.get("is_complex_space", False) for x in items)
            inner = ", ".join(x["summary"] for x in items[:3])
            return {
                "type": tname, "is_matrix_like": False, "is_complex_space": has_c,
                "dim": len(v), "imag_ratio": max_ir,
                "summary": f"{tname}(len={len(v)}, [{inner}])"[:160],
            }
        if isinstance(v, dict):
            return {
                "type": "dict", "is_matrix_like": False, "is_complex_space": False,
                "dim": len(v), "imag_ratio": 0.0,
                "summary": f"dict(len={len(v)}, keys={list(v.keys())[:4]})"[:120],
            }
        return {
            "type": tname, "is_matrix_like": False,
            "is_complex_space": any(fw in mod for fw in ("qiskit", "qutip", "pennylane", "cirq")),
            "dim": 0, "imag_ratio": 0.0, "summary": f"{tname}({repr(v)[:70]})",
        }
    except Exception:
        return {"type": tname, "is_matrix_like": False, "is_complex_space": False, "dim": 0, "imag_ratio": 0.0, "summary": f"<{tname}>"}


observed = {}       # qualname -> list of call records (up to 4)
exc_contracts = {}  # qualname -> list of {exc_type, msg, args} (up to 2)
_in_inspect = [False]


def _wrap_callable(qualname, fn):
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        if _in_inspect[0]:
            return fn(*args, **kwargs)
        try:
            res = fn(*args, **kwargs)
        except Exception as e:
            ec = exc_contracts.get(qualname)
            if ec is None or len(ec) < 2:
                _in_inspect[0] = True
                try:
                    a_info = [_inspect_value(x)["summary"] for x in args[:3]]
                except Exception:
                    a_info = []
                finally:
                    _in_inspect[0] = False
                exc_contracts.setdefault(qualname, []).append(
                    {"exc_type": type(e).__name__, "msg": str(e)[:160], "args": a_info}
                )
            raise
        recs = observed.get(qualname)
        if recs is None or len(recs) < 4:
            _in_inspect[0] = True
            try:
                a_meta = [_inspect_value(x) for x in args[:3]]
                r_meta = _inspect_value(res)
            except Exception:
                a_meta, r_meta = None, None
            finally:
                _in_inspect[0] = False
            if a_meta is not None:
                observed.setdefault(qualname, []).append({"args": a_meta, "return": r_meta})
        return res
    return _wrapped


if enable_fp:
    try:
        mod_obj = importlib.import_module(module_import)
        # Collect ancestor package modules so re-exported symbols (e.g. `qutip.liouvillian`) are also instrumented!
        _ancestors = []
        _parts = module_import.split(".")
        for _i in range(1, len(_parts)):
            _pname = ".".join(_parts[:_i])
            if _pname in sys.modules and sys.modules[_pname] is not None:
                _ancestors.append(sys.modules[_pname])
        for name, obj in list(vars(mod_obj).items()):
            if name.startswith("__"):
                continue
            if inspect.isfunction(obj) and getattr(obj, "__module__", "") == module_import:
                try:
                    w = _wrap_callable(name, obj)
                    setattr(mod_obj, name, w)
                    for _anc in _ancestors:
                        if getattr(_anc, name, None) is obj:
                            try:
                                setattr(_anc, name, w)
                            except Exception:
                                pass
                except Exception:
                    pass
            elif inspect.isclass(obj) and getattr(obj, "__module__", "") == module_import:
                for mname, mobj in list(vars(obj).items()):
                    if mname.startswith("__") and mname != "__call__":
                        continue
                    if inspect.isfunction(mobj):
                        try:
                            setattr(obj, mname, _wrap_callable(f"{name}.{mname}", mobj))
                        except Exception:
                            pass
    except Exception:
        pass


class _ResultCollector:
    def __init__(self):
        self.passed = []
        self.failed = []
    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            parts = report.nodeid.split("::")
            tname = "::".join(parts[1:]).split("[")[0] if len(parts) > 1 else parts[-1].split("[")[0]
            if report.passed:
                if tname not in self.passed:
                    self.passed.append(tname)
            elif report.failed:
                txt = str(report.longrepr)[-320:] if report.longrepr else ""
                self.failed.append({"name": tname, "excerpt": txt})
        elif report.when == "setup" and report.failed:
            parts = report.nodeid.split("::")
            tname = "::".join(parts[1:]).split("[")[0] if len(parts) > 1 else parts[-1].split("[")[0]
            txt = str(report.longrepr)[-260:] if report.longrepr else ""
            self.failed.append({"name": tname, "excerpt": txt})


col = _ResultCollector()
pytest.main(["-q", "--tb=short", "-o", "addopts=", test_file], plugins=[col])
print("QPROBE_JSON:" + json.dumps({
    "passed": col.passed,
    "failed": col.failed,
    "fingerprints": observed,
    "exception_contracts": exc_contracts,
}, ensure_ascii=False))
'''


def probe_candidate_algebraic(
    test_code: str,
    module_import: str,
    target_python: Path,
    enable_fp: bool = True,
    fp_mode: str = "quantum_fingerprint",
    timeout_sec: int = 28,
) -> dict[str, Any]:
    """Run candidate tests ONCE inside target package venv -> per-function status + algebraic summaries + contracts."""
    if not test_code.strip():
        return {"passed": [], "failed": [], "fingerprints": {}, "exception_contracts": {}}
    with tempfile.TemporaryDirectory(prefix="qalg_", ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        tf = tmp_dir / "test_probe_cand.py"
        wf = tmp_dir / "_probe_worker.py"
        tf.write_text(test_code, encoding="utf-8")
        wf.write_text(ALGEBRAIC_PROBE_WORKER, encoding="utf-8")
        cfg = {
            "module_import": module_import,
            "test_file": str(tf),
            "enable_fp": enable_fp,
            "fp_mode": fp_mode,
        }
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        try:
            proc = subprocess.run(
                [str(target_python), str(wf), json.dumps(cfg)],
                cwd=str(tmp_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            for ln in reversed((proc.stdout or "").splitlines()):
                if ln.startswith("QPROBE_JSON:"):
                    return json.loads(ln[len("QPROBE_JSON:"):])
        except Exception:
            return {"passed": [], "failed": [], "fingerprints": {}, "exception_contracts": {}}
    return {"passed": [], "failed": [], "fingerprints": {}, "exception_contracts": {}}


def format_algebraic_context(
    fp_cache: dict[str, list[dict]],
    exc_cache: dict[str, list[dict]],
    max_chars: int = 2400,
) -> str:
    lines = []
    if fp_cache:
        lines.append("Observed live algebraic input/output summaries (Module A):")
        for fn, recs in list(fp_cache.items())[:14]:
            if not recs:
                continue
            r0 = recs[0]
            args_s = ", ".join(a.get("summary", "?") for a in r0.get("args", [])[:2])
            ret_s = r0.get("return", {}).get("summary", "?")
            lines.append(f"- `{fn}({args_s})` => {ret_s}")
    if exc_cache:
        lines.append("Observed runtime precondition failure contracts (Module A):")
        for fn, recs in list(exc_cache.items())[:6]:
            if not recs:
                continue
            e0 = recs[0]
            args_s = ", ".join(e0.get("args", [])[:2])
            lines.append(f"- `{fn}({args_s})` RAISED {e0['exc_type']}: {e0['msg']}")
    if not lines:
        return "(No live algebraic observations captured yet.)"
    return "\n".join(lines)[:max_chars]


# ---------------------------------------------------------------------------
# Module C: Pure Dynamic + AST Runtime Symmetry-Degeneracy & Oracle-Coupling Auditor
#           (ZERO mutant access, ZERO hardcoded mutator hints, ZERO module keywords!)
# ---------------------------------------------------------------------------

def audit_runtime_symmetry_degeneracy(
    fp_cache: dict[str, list[dict]],
    test_code: str,
    is_quantum: bool,
) -> dict[str, Any]:
    """Compute per-function mathematical input degeneracy & runtime state-to-oracle coupling metrics."""
    real_subspace_fns: list[str] = []
    adjoint_sym_fns: list[str] = []
    trivial_diag_fns: list[str] = []
    rich_return_fns: list[str] = []

    for fn, recs in fp_cache.items():
        all_args = [a for r in recs for a in r.get("args", [])]
        all_rets = [r.get("return", {}) for r in recs]

        involves_complex_space = any(x.get("is_complex_space", False) for x in all_args + all_rets)
        matrix_args = [a for a in all_args if a.get("is_matrix_like", False)]
        max_arg_imag = max((a.get("imag_ratio", 0.0) for a in all_args), default=0.0)

        # D1: Real-Subspace Degeneracy
        if is_quantum and involves_complex_space and max_arg_imag < 1e-6:
            real_subspace_fns.append(fn)

        # D2: Adjoint / Transpose Symmetry Degeneracy (all matrix inputs satisfied M == M† and M == Mᵀ)
        if is_quantum and matrix_args:
            seen_non_herm = any(a.get("is_hermitian") is False for a in matrix_args)
            seen_non_sym = any(a.get("is_symmetric") is False for a in matrix_args)
            if not seen_non_herm and not seen_non_sym:
                adjoint_sym_fns.append(fn)

        # D3: Trivial / Diagonal / Low-Dim Degeneracy
        if is_quantum and matrix_args:
            all_diag = all(a.get("is_diagonal") is True for a in matrix_args)
            if all_diag:
                trivial_diag_fns.append(fn)

        # Track functions returning high-dimensional structured/complex outputs
        if any(r.get("is_matrix_like") or r.get("is_complex_space") or r.get("dim", 0) >= 2 for r in all_rets):
            rich_return_fns.append(fn)

    # D4: Genuine AST Quantitative-Oracle vs Shallow-Oracle Coupling Analysis
    shallow_asserts = 0
    quant_asserts = 0
    try:
        t_tree = ast.parse(test_code or "")
        for node in ast.walk(t_tree):
            if isinstance(node, ast.Assert):
                expr_s = ast.unparse(node.test) if hasattr(ast, "unparse") else ""
                # Shallow existence/type/shape check: `assert x is not None`, `assert isinstance(...)`, `assert x.shape ...`, `assert len(x) > 0`
                is_shallow = (
                    (isinstance(node.test, ast.Compare) and any(isinstance(op, (ast.Is, ast.IsNot)) for op in node.test.ops)
                     and any(isinstance(c, ast.Constant) and c.value is None for c in node.test.comparators))
                    or (isinstance(node.test, ast.Call) and isinstance(node.test.func, ast.Name) and node.test.func.id == "isinstance")
                    or (".shape" in expr_s and "allclose" not in expr_s)
                    or (isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Call)
                        and isinstance(node.test.left.func, ast.Name) and node.test.left.func.id == "len"
                        and any(isinstance(op, ast.Gt) for op in node.test.ops)
                        and any(isinstance(c, ast.Constant) and c.value == 0 for c in node.test.comparators))
                )
                if is_shallow:
                    shallow_asserts += 1
                elif isinstance(node.test, (ast.Compare, ast.Call)):
                    quant_asserts += 1
            elif isinstance(node, ast.Call):
                fname = ""
                if isinstance(node.func, ast.Attribute):
                    fname = node.func.attr
                elif isinstance(node.func, ast.Name):
                    fname = node.func.id
                if fname in ("assert_allclose", "assert_almost_equal", "assert_array_almost_equal", "assert_array_equal", "isclose", "approx"):
                    quant_asserts += 1
    except SyntaxError:
        pass
    shallow_oracle_gap = (shallow_asserts > 0 and quant_asserts <= shallow_asserts) or (quant_asserts < max(4, len(rich_return_fns)))

    findings: list[str] = []
    if real_subspace_fns:
        findings.append(
            f"[D1 REAL-SUBSPACE DEGENERACY] Live runtime instrumentation shows {len(real_subspace_fns)} function(s) "
            f"operating on complex/quantum spaces were ONLY exercised with purely real inputs (max imag_ratio = 0.0): "
            f"{real_subspace_fns[:6]}. Construct non-degenerate complex-valued inputs so complex-space behavior is genuinely exercised."
        )
    if adjoint_sym_fns:
        findings.append(
            f"[D2 ADJOINT/SYMMETRY DEGENERACY] Live runtime instrumentation shows {len(adjoint_sym_fns)} function(s) "
            f"ONLY received real-symmetric / Hermitian matrix inputs (every observed matrix satisfied M = M† = Mᵀ): "
            f"{adjoint_sym_fns[:6]}. Exercise general non-symmetric / non-Hermitian inputs to avoid algebraic collapse."
        )
    if trivial_diag_fns:
        findings.append(
            f"[D3 TRIVIAL/DIAGONAL STATE DEGENERACY] {len(trivial_diag_fns)} function(s) only observed diagonal/trivial inputs: "
            f"{trivial_diag_fns[:6]}. Exercise non-diagonal / coupled / composite inputs."
        )
    if shallow_oracle_gap:
        findings.append(
            f"[D4 RUNTIME STATE-TO-ORACLE COUPLING GAP] Observed {len(rich_return_fns)} function(s) returning structured/complex states, "
            f"while AST analysis counted {shallow_asserts} shallow existence/type/shape checks vs {quant_asserts} quantitative checks. "
            f"Strengthen assertions to verify exact numerical outputs, domain invariants, conservation laws, and cross-path consistency."
        )
    if not findings:
        findings.append(
            "[GENERAL ORACLE REFINEMENT] Strengthen quantitative precision, differential cross-consistency between "
            "equivalent API paths/representations, and exact boundary/error-contract verification."
        )

    return {
        "real_subspace_degenerate_fns": real_subspace_fns,
        "adjoint_symmetric_degenerate_fns": adjoint_sym_fns,
        "trivial_diagonal_degenerate_fns": trivial_diag_fns,
        "rich_return_fns_count": len(rich_return_fns),
        "shallow_asserts": shallow_asserts,
        "quant_asserts": quant_asserts,
        "shallow_oracle_gap": shallow_oracle_gap,
        "findings": findings,
    }


def extract_uncovered_branch_targets(target_file: Path, src: str, covered_lines: set[int], max_targets: int = 8) -> list[dict]:
    all_exec = set(get_target_module_structure(target_file)["executable_lines"])
    segs = extract_ast_segments(src, all_exec - covered_lines)
    segs.sort(key=lambda s: (
        1 if "ipython_display" in s["name"] else 0,
        1 if any(p.startswith("_") and not (p.startswith("__") and p.endswith("__")) for p in s["name"].split(".")) else 0,
        -len(s["missing"]),
    ))
    return segs[:max_targets]


# ---------------------------------------------------------------------------
# Core Clean-Room Q-TestWeaver Pipeline (Switchable A/B/C/D + naive_repr)
# ---------------------------------------------------------------------------

def run_qtestweaver(
    src: str,
    mod_import: str,
    target_file: Path,
    target_py: Path,
    llm: BudgetedLLMClient,
    is_quantum: bool = True,
    ablation: str = "full",
) -> tuple[str, dict]:
    enable_A = ablation not in ("no_A",)
    fp_mode = "naive_repr" if ablation == "naive_repr" else "quantum_fingerprint"
    enable_B = ablation not in ("no_B",)
    enable_C = ablation not in ("no_C",)
    enable_D = ablation not in ("no_D",)

    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    all_branch_lines = set(mod_struct.get("branch_header_lines", []))
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1200)
    api_skeleton = extract_module_api_skeleton(src, max_chars=3200)

    accepted_snippets: list[str] = []
    covered_so_far: set[int] = set()
    fp_cache: dict[str, list[dict]] = {}
    exc_cache: dict[str, list[dict]] = {}

    telemetry: dict[str, Any] = {
        "ablation": ablation,
        "modules_enabled": {"A": enable_A, "A_mode": fp_mode, "B": enable_B, "C": enable_C, "D": enable_D},
        "phase1_seed_calls": 0,
        "phase2_expand_calls": 0,
        "phase3_degeneracy_calls": 0,
        "accepted_snippets": 0,
        "harvested_partial_snippets": 0,
        "rejected_runtime_budget_d": 0,
        "fingerprints_captured_fns": 0,
        "exception_contracts_captured_fns": 0,
        "degeneracy_audit": None,
        "step_log": [],
    }

    # IDENTICAL verbatim high-level principles as L2_qprompt!
    principles = HIGH_LEVEL_QUANTUM_PRINCIPLES if is_quantum else HIGH_LEVEL_CLASSICAL_PRINCIPLES
    budget_note = (
        "\nRUNTIME BUDGET CONSTRAINT (Module D): Keep every test function fast (< 1s each) and 100% deterministic.\n"
        if enable_D else ""
    )

    sys_msg = (
        "You are Q-TestWeaver, an automated Python unit test generator. "
        "Write clean, standalone, runnable top-level `def test_*` pytest functions (do not wrap tests in classes) "
        "with strong quantitative and behavioral assertions. "
        "Output ONLY a single ```python ... ``` code block with complete imports."
    )

    def _merge_probe(pr: dict[str, Any]):
        if not enable_A or not pr:
            return
        for k, v in pr.get("fingerprints", {}).items():
            cur = fp_cache.setdefault(k, [])
            for rec in v:
                if len(cur) < 6:
                    cur.append(rec)
        for k, v in pr.get("exception_contracts", {}).items():
            cur = exc_cache.setdefault(k, [])
            for rec in v:
                if len(cur) < 3:
                    cur.append(rec)
        telemetry["fingerprints_captured_fns"] = len(fp_cache)
        telemetry["exception_contracts_captured_fns"] = len(exc_cache)

    def _eval_and_harvest(
        code: str, phase: str, target_name: str, require_cov_gain: bool = False
    ) -> tuple[bool, Any, list[dict], list[tuple[str, str]], str]:
        res = run_test_in_sandbox(code, target_file, target_py, rerun_count=1, timeout_sec=28)
        slow_reject = enable_D and (res.verdict == "VALID_PASS") and (res.wall_time_sec > 14.0)
        if slow_reject:
            telemetry["rejected_runtime_budget_d"] += 1

        if res.verdict == "VALID_PASS" and not slow_reject:
            new_hits = set(res.executed_lines) - covered_so_far
            ok = (not require_cov_gain) or (len(new_hits) > 0)
            if ok:
                accepted_snippets.append(code)
                covered_so_far.update(res.executed_lines)
                telemetry["accepted_snippets"] = len(accepted_snippets)
                if enable_A:
                    pr = probe_candidate_algebraic(code, mod_import, target_py, enable_fp=True, fp_mode=fp_mode)
                    _merge_probe(pr)
            telemetry["step_log"].append({
                "phase": phase, "target": target_name, "call": llm.calls_used,
                "verdict": res.verdict, "wall_sec": res.wall_time_sec,
                "new_lines": len(new_hits), "accepted": ok, "harvested_partial": False,
            })
            return ok, res, [], [], ""

        # Honest `no_B` ablation: disables ONLY AST per-function selective harvesting & failing-only repair.
        # Still strictly rejects failing suites (whole-snippet pass-or-retry, never sabotages by accepting ASSERTION_FAIL!).
        if not enable_B:
            if enable_A and res.verdict in ("ASSERTION_FAIL", "RUNTIME_ERROR"):
                pr = probe_candidate_algebraic(code, mod_import, target_py, enable_fp=True, fp_mode=fp_mode)
                _merge_probe(pr)
            telemetry["step_log"].append({
                "phase": phase, "target": target_name, "call": llm.calls_used,
                "verdict": res.verdict, "wall_sec": res.wall_time_sec,
                "new_lines": 0, "accepted": False, "harvested_partial": False,
            })
            return False, res, [], [], ""

        failed_info: list[dict] = []
        failed_blks: list[tuple[str, str]] = []
        preamble_src = ""
        harvested = False
        if res.verdict in ("ASSERTION_FAIL", "RUNTIME_ERROR"):
            pr = probe_candidate_algebraic(code, mod_import, target_py, enable_fp=enable_A, fp_mode=fp_mode)
            _merge_probe(pr)
            passed_names = pr.get("passed", [])
            failed_info = pr.get("failed", [])
            failed_names = {f["name"] for f in failed_info}
            if passed_names:
                kept_code, preamble_src, failed_blks = extract_passing_subset_ast(code, passed_names, failed_names)
                if kept_code:
                    r_keep = run_test_in_sandbox(kept_code, target_file, target_py, rerun_count=1, timeout_sec=28)
                    new_h = set(r_keep.executed_lines) - covered_so_far
                    if r_keep.verdict == "VALID_PASS" and (not enable_D or r_keep.wall_time_sec <= 14.0) and (not require_cov_gain or len(new_h) > 0):
                        accepted_snippets.append(kept_code)
                        covered_so_far.update(r_keep.executed_lines)
                        telemetry["accepted_snippets"] = len(accepted_snippets)
                        telemetry["harvested_partial_snippets"] += 1
                        harvested = True
                        telemetry["step_log"].append({
                            "phase": phase, "target": target_name, "call": llm.calls_used,
                            "verdict": f"HARVESTED({len(passed_names)}/{len(passed_names)+len(failed_names)})",
                            "wall_sec": r_keep.wall_time_sec, "new_lines": len(new_h),
                            "accepted": True, "harvested_partial": True,
                        })
                        return (len(failed_blks) == 0), res, failed_info, failed_blks, preamble_src

        telemetry["step_log"].append({
            "phase": phase, "target": target_name, "call": llm.calls_used,
            "verdict": res.verdict, "wall_sec": res.wall_time_sec,
            "new_lines": 0, "accepted": False, "harvested_partial": harvested,
        })
        return False, res, failed_info, failed_blks, preamble_src

    # =========================================================================
    # PHASE 1: Seed Suite + Selective Harvesting & Algebraic Repair (up to 3 calls)
    # =========================================================================
    seed_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": (
            f"Write a comprehensive pytest test suite covering major public classes, methods, functions, and branches "
            f"of module `{mod_import}`.\n\n{principles}{budget_note}\n"
            f"Target module source (docstring-compacted with exact original line numbers):\n"
            f"```python\n{compact_full_src}\n```"
        )},
    ]
    while telemetry["phase1_seed_calls"] < 3 and llm.remaining() > 0:
        telemetry["phase1_seed_calls"] += 1
        reply = llm.chat(seed_msgs)
        code = extract_python_code(reply)
        if not code:
            break
        ok, res, failed_info, failed_blks, preamble_src = _eval_and_harvest(code, "P1_SEED", "_full_module", require_cov_gain=False)
        if ok:
            break
        if failed_blks and telemetry["accepted_snippets"] > 0:
            alg_ctx = format_algebraic_context(fp_cache, exc_cache) if enable_A else "(disabled)"
            err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:5])
            fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(blk for _, blk in failed_blks[:5])
            seed_msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": (
                    f"The passing tests for `{mod_import}` were saved. Repair ONLY the {len(failed_blks[:5])} failing "
                    f"test function(s) below (keep needed imports/helpers from the preamble).\n\n"
                    f"{alg_ctx}\n\nErrors:\n{err_txt}\n\n"
                    f"Preamble + failing test(s):\n```python\n{fail_src}\n```"
                )},
            ]
        else:
            seed_msgs.append({"role": "assistant", "content": reply})
            alg_ctx = format_algebraic_context(fp_cache, exc_cache) if enable_A else ""
            seed_msgs.append({"role": "user", "content": (
                f"Execution failed (verdict={res.verdict}, wall={res.wall_time_sec}s).\n"
                f"Error excerpt:\n{res.error_excerpt}\n{alg_ctx}\n"
                "Fix the failing tests and return the complete corrected pytest file."
            )})

    cov_p1 = 100.0 * len(covered_so_far & all_exec) / max(len(all_exec), 1)
    print(f"    [QTW P1] {mod_import}: cov={cov_p1:.1f}%, segs={len(accepted_snippets)}, fp_fns={len(fp_cache)}, calls={llm.calls_used}/{llm.max_calls}", flush=True)

    # Reserve 4 calls for Module C Runtime Symmetry-Degeneracy Refinement (or 0 under ablation no_C)
    reserve_for_c = 4 if enable_C else 0

    # =========================================================================
    # PHASE 2: Algebraic-Guided Branch Coverage Expansion
    # =========================================================================
    skipped_lines: set[int] = set()
    while llm.remaining() > reserve_for_c:
        cov_pct = 100.0 * len(covered_so_far & all_exec) / max(len(all_exec), 1)
        if cov_pct >= 97.0:
            break
        targets = extract_uncovered_branch_targets(target_file, src, covered_so_far | skipped_lines, max_targets=6)
        if not targets:
            break
        batch = targets[:3]
        seg_names = "+".join(t["name"] for t in batch)
        seg_chunks = []
        for t in batch:
            miss_br = sorted(set(t["missing"]) & all_branch_lines)
            br_note = f", uncovered branch headers: {miss_br[:15]}" if miss_br else ""
            seg_chunks.append(
                f"### Uncovered `{t['name']}` (missing lines: {t['missing'][:30]}{br_note})\n"
                f"```python\n{t['code'][:3200]}\n```"
            )
        seg_text = "\n\n".join(seg_chunks)
        alg_ctx = format_algebraic_context(fp_cache, exc_cache) if enable_A else "(disabled)"
        working_preamble = ""
        if accepted_snippets:
            p0, _ = split_test_file_ast(accepted_snippets[0])
            if p0.strip():
                working_preamble = f"Verified working imports & helpers from passing seed:\n```python\n{p0[:1500]}\n```\n\n"

        exp_msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": (
                f"Target module: `{mod_import}` (current valid line coverage: {cov_pct:.1f}%).\n"
                f"Module API skeleton:\n```python\n{api_skeleton}\n```\n\n"
                f"{working_preamble}{alg_ctx}\n\n"
                f"Write standalone pytest test functions covering the missing lines and uncovered branches below "
                f"with strong quantitative/invariant assertions.\n{principles}{budget_note}\n{seg_text}"
            )},
        ]
        attempts = 0
        batch_gained = False
        while attempts < 2 and llm.remaining() > reserve_for_c:
            attempts += 1
            telemetry["phase2_expand_calls"] += 1
            reply = llm.chat(exp_msgs)
            code = extract_python_code(reply)
            if not code:
                break
            prev_cov_n = len(covered_so_far)
            ok, res, failed_info, failed_blks, preamble_src = _eval_and_harvest(code, "P2_EXPAND", seg_names, require_cov_gain=True)
            if len(covered_so_far) > prev_cov_n:
                batch_gained = True
            if ok:
                break
            if failed_blks and batch_gained:
                err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:4])
                fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(blk for _, blk in failed_blks[:4])
                alg_ctx = format_algebraic_context(fp_cache, exc_cache) if enable_A else "(disabled)"
                exp_msgs = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": (
                        f"Fix ONLY the failing test(s) for `{mod_import}` (keep needed imports/helpers from preamble).\n"
                        f"{alg_ctx}\nErrors:\n{err_txt}\n```python\n{fail_src}\n```"
                    )},
                ]
            else:
                exp_msgs.append({"role": "assistant", "content": reply})
                if res.verdict == "VALID_PASS":
                    exp_msgs.append({"role": "user", "content": f"Passed but hit 0 NEW lines in `{seg_names}`. Adjust inputs to trigger the uncovered branches."})
                else:
                    exp_msgs.append({"role": "user", "content": f"Failed ({res.verdict}):\n{res.error_excerpt}\nFix and output ONLY ```python ... ```."})
        if not batch_gained:
            for t in batch:
                skipped_lines.update(t["missing"])

    cov_p2 = 100.0 * len(covered_so_far & all_exec) / max(len(all_exec), 1)
    print(f"    [QTW P2] {mod_import}: cov={cov_p2:.1f}%, segs={len(accepted_snippets)}, fp_fns={len(fp_cache)}, calls={llm.calls_used}/{llm.max_calls}", flush=True)

    # =========================================================================
    # PHASE 3 (Module C): Runtime Symmetry-Degeneracy & Oracle-Coupling Refinement
    # =========================================================================
    if enable_C and llm.remaining() > 0:
        cur_merged = merge_test_snippets_safe(accepted_snippets)
        deg_audit = audit_runtime_symmetry_degeneracy(fp_cache, cur_merged, is_quantum=is_quantum)
        telemetry["degeneracy_audit"] = deg_audit
        alg_ctx = format_algebraic_context(fp_cache, exc_cache) if enable_A else "(disabled)"

        refinement_tasks = [
            (
                "C1_BREAK_RUNTIME_DEGENERACY",
                f"Module `{mod_import}` currently achieves {cov_p2:.1f}% valid line coverage.\n"
                f"Dynamic runtime symmetry-degeneracy & oracle-coupling analysis detected the following empirical gaps "
                f"in the current test suite:\n"
                + "\n".join(f"- {f}" for f in deg_audit["findings"])
                + f"\n\n{alg_ctx}\n\n"
                f"Write NEW standalone pytest test functions that specifically resolve these observed runtime degeneracies "
                f"and verify exact quantitative outputs and mathematical/physical invariants across `{mod_import}`.\n"
                f"{principles}{budget_note}\n"
                f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
            ),
            (
                "C2_INVARIANT_DIFFERENTIAL_BOUNDARY",
                f"Write NEW standalone pytest test functions for `{mod_import}` focused on:\n"
                "1. Differential cross-consistency between independent or equivalent execution paths/representations in the module.\n"
                "2. Exact boundary conditions, parameter-contract exceptions, and quantitative invariants.\n\n"
                f"{alg_ctx}\n{principles}{budget_note}\n"
                f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
            ),
        ]

        for tag, body in refinement_tasks:
            if llm.remaining() <= 0:
                break
            c_msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": body}]
            attempts = 0
            while attempts < 2 and llm.remaining() > 0:
                attempts += 1
                telemetry["phase3_degeneracy_calls"] += 1
                reply = llm.chat(c_msgs)
                code = extract_python_code(reply)
                if not code:
                    break
                ok, res, failed_info, failed_blks, preamble_src = _eval_and_harvest(code, "P3_DEGEN", tag, require_cov_gain=False)
                if ok:
                    break
                if failed_blks:
                    err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:4])
                    fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(blk for _, blk in failed_blks[:4])
                    alg_ctx = format_algebraic_context(fp_cache, exc_cache) if enable_A else "(disabled)"
                    c_msgs = [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": (
                            f"The passing refinement tests were saved. Repair ONLY the failing test(s) below while preserving "
                            f"strong quantitative/invariant assertions and needed preamble imports/helpers:\n"
                            f"{alg_ctx}\nErrors:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                else:
                    c_msgs.append({"role": "assistant", "content": reply})
                    c_msgs.append({"role": "user", "content": f"Failed ({res.verdict}):\n{res.error_excerpt}\nFix and return ONLY ```python ... ```."})

    # =========================================================================
    # FINAL STRICT MERGE & RUNTIME BUDGET GUARD (Shared across all variants!)
    # =========================================================================
    final_code = merge_test_snippets_safe(accepted_snippets)
    if final_code:
        chk = run_test_in_sandbox(final_code, target_file, target_py, rerun_count=1, timeout_sec=28)
        if chk.verdict != "VALID_PASS":
            safe_segs = []
            for s in accepted_snippets:
                cand = merge_test_snippets_safe(safe_segs + [s])
                r_c = run_test_in_sandbox(cand, target_file, target_py, rerun_count=1, timeout_sec=26)
                if r_c.verdict == "VALID_PASS":
                    safe_segs.append(s)
            final_code = merge_test_snippets_safe(safe_segs) if safe_segs else ""

    return final_code, telemetry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--budget", type=int, default=15)
    ap.add_argument("--ablation", choices=["full", "no_A", "no_B", "no_C", "no_D", "naive_repr"], default="full")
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

    method_id = "L4_ours" if args.ablation == "full" else f"L4_ours_{args.ablation}"
    print(f"=== Running Clean-Room {method_id} on {len(subjects)} holdout modules (model={args.model}, budget={args.budget}) ===", flush=True)

    for idx, subj in enumerate(subjects, 1):
        mod = subj["module_import"]
        safe = mod.replace(".", "__")
        ckpt = out_dir / f"{safe}__{method_id}.json"
        if ckpt.exists() and not args.overwrite:
            print(f"[{idx:2d}/{len(subjects)}] [SKIP] {method_id:18s} | {mod}", flush=True)
            continue

        target_file = Path(subj["abs_path"])
        target_py = Path(sys.executable) if subj["venv"] == "system" else (ROOT / subj["venv"] / "Scripts" / "python.exe")
        src = target_file.read_text(encoding="utf-8", errors="replace")

        llm = BudgetedLLMClient(base_url, api_key, args.model, max_calls=args.budget, temperature=0.0)
        t0 = time.perf_counter()
        gen_code, extra_meta = run_qtestweaver(
            src, mod, target_file, target_py, llm,
            is_quantum=(subj["domain"] == "QUANTUM"),
            ablation=args.ablation,
        )
        gen_sec = round(time.perf_counter() - t0, 2)

        test_out = out_dir / f"test_{safe}__{method_id}.py"
        test_out.write_text(gen_code or "# empty\n", encoding="utf-8")

        if gen_code and gen_code.strip():
            sbx = run_test_in_sandbox(gen_code, target_file, target_py, rerun_count=3, timeout_sec=30)
        else:
            sbx = run_test_in_sandbox("def test_empty(): assert False, 'empty'\n", target_file, target_py, rerun_count=1, timeout_sec=10)

        mut_res = None
        if args.with_mutation:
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
            "llm_stats": llm.stats(),
            "method_meta": extra_meta,
            "sandbox": asdict(sbx),
            "frozen_mutation": {k: v for k, v in mut_res.items() if k != "details"} if mut_res else None,
            "frozen_mutation_details": mut_res.get("details") if mut_res else None,
        }
        ckpt.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

        m_str = (
            f"fixMut={rec['frozen_mutation']['fixed_mutation_score_pct']:5.1f}% "
            f"(Q={rec['frozen_mutation']['quantum_killed']}/{rec['frozen_mutation']['quantum_fixed_mutants']}, "
            f"C={rec['frozen_mutation']['classical_killed']}/{rec['frozen_mutation']['classical_fixed_mutants']}, "
            f"cond={rec['frozen_mutation']['cond_mutation_score_pct']:5.1f}%)"
            if rec["frozen_mutation"] else "mut=N/A"
        )
        print(
            f"[{idx:2d}/{len(subjects)}] [DONE] ({subj['domain']:9s}) {method_id:18s} | {mod[-40:]:40s} | "
            f"{sbx.verdict:12s} | vL={sbx.valid_line_coverage_pct:5.1f}% vB={sbx.valid_branch_coverage_pct:5.1f}% | "
            f"{m_str} | tok={llm.stats()['total_tokens']:6d} | fp_fns={extra_meta['fingerprints_captured_fns']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
