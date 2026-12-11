"""Independent Documented-Contract Semantic-Equivalence Evaluator (`Equiv-FP%`).

Evaluates whether a passing quantum test suite falsely rejects **documented, contract-preserving,
physically equivalent implementations** (legitimate refactorings — NOT bugs), while explicitly
respecting software API coordinate conventions:

Confirmed Documented Software-API Equivalence Transforms (counted in primary `Equiv-FP%`):
  1. `EQ_PURE_STATE_GLOBAL_PHASE` (theta=0.91, disjoint from QuProbe v5 internal 0.73):
     Applies global phase ONLY to documented gauge-free pure-state / eigensolver APIs
     (`eigen*`, `groundstate`, `eigs`, `eigh`, `rand_ket`, `rand_statevector`, `state_prep*`, etc.).
     STRICTLY EXCLUDES documented canonical coordinate constructors (`basis`, `fock`, `ket`, `bra`,
     `bell_state`, `ghz_state`, `w_state`, `coherent`, `spin_coherent`, `Statevector.from_label`, etc.)
     where official docs fix specific coordinate amplitudes!
  2. `EQ_EIGENSPACE_SUBSPACE_ROTATION` (alpha=0.77, phi=-1.11, disjoint from v5 internal 0.67/0.91):
     Applies unitary basis rotation `V_deg -> V_deg @ U` inside degenerate eigensubspaces
     (relative gap threshold 1e-12, multiplicity >= 2) returned by eigensolvers.
  3. `EQ_CIRCUIT_GLOBAL_PHASE` (theta=0.91):
     Shifts standalone `QuantumCircuit.global_phase` (or Cirq `GlobalPhaseOperation`), excluding
     APIs whose contract explicitly fixes global phase (`global_phase`, `controlled`, `ctrl`).
  4. `EQ_CIRCUIT_TRANSPILE_REWRITE` (UNSEEN compiler-level equivalence — strictly NOT inside QuProbe v5!):
     Rewrites standalone Qiskit circuits via `transpile(..., basis_gates=["u","cx"])` verified unitary-
     equivalent up to global phase (`|Tr(U0† U1)|/d == 1`).
  5. `EQ_KRAUS_UNITARY_MIX` (alpha=0.77, phi=-1.11):
     Haar unitary mixing `K'_a = sum_b W_{ab} K_b` on returned `Kraus` channels / `_to_kraus` lists.

Disputed / Ambiguous Contract Stratum (reported SEPARATELY, NEVER lumped into confirmed FPs):
  - `EQ_UNCERTAIN_PURE_STATE_GLOBAL_PHASE`:
    Pure-state (`Qobj(ket|bra)` / `Statevector`) returns from APIs that are NEITHER documented canonical
    constructors NOR documented gauge-free solvers. Logged separately under `uncertain_contract_audit`
    with exact API names for transparent manual review.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

CONFIRMED_TRANSFORMS = [
    "EQ_PURE_STATE_GLOBAL_PHASE",
    "EQ_EIGENSPACE_SUBSPACE_ROTATION",
    "EQ_CIRCUIT_GLOBAL_PHASE",
    "EQ_CIRCUIT_TRANSPILE_REWRITE",
    "EQ_KRAUS_UNITARY_MIX",
]

UNCERTAIN_TRANSFORM = "EQ_UNCERTAIN_PURE_STATE_GLOBAL_PHASE"
EVALUATOR_VERSION = "equiv_fp_v3_pytest_evidence"


def is_complete_equiv_fp(result: Any, transforms: list[str] | None = None) -> bool:
    """Check a cached score before deriving P3 counts or publishing a final receipt."""
    if (not isinstance(result, dict) or result.get("evaluator_version") != EVALUATOR_VERSION
            or result.get("incomplete") is not False or "error" in result):
        return False
    rows = result.get("per_transform")
    if not isinstance(rows, dict) or set(rows) != set(transforms or CONFIRMED_TRANSFORMS):
        return False
    for row in [*rows.values(), result.get("uncertain_contract_audit")]:
        if not isinstance(row, dict):
            return False
        triggered, failed = row.get("triggered_test_names"), row.get("failing_tests")
        if (not isinstance(triggered, list) or not isinstance(failed, list)
                or type(row.get("triggered_tests")) is not int or type(row.get("false_positive_tests")) is not int
                or not all(isinstance(name, str) for name in [*triggered, *failed])
                or len(set(triggered)) != len(triggered) or len(set(failed)) != len(failed)
                or not set(failed).issubset(triggered)
                or len(triggered) != row.get("triggered_tests") or len(failed) != row.get("false_positive_tests")):
            return False
    return (type(result.get("total_triggered_checks")) is int and type(result.get("total_false_positives")) is int
            and result.get("total_triggered_checks") == sum(r["triggered_tests"] for r in rows.values())
            and result.get("total_false_positives") == sum(r["false_positive_tests"] for r in rows.values()))

# Used by both isolated pytest workers. Take the exception from the call hook:
# pytest's rendered traceback can omit or rewrite its type and message.
PYTEST_FAILURE_EVIDENCE = r'''
from subprocess import TimeoutExpired


class RunCompletion:
    def __init__(self):
        self.collected = None
        self.finished = set()
        self.interrupted = False

    def pytest_collection_finish(self, session):
        self.collected = {item.nodeid for item in session.items}

    def pytest_runtest_logfinish(self, nodeid, location):
        self.finished.add(nodeid)

    def pytest_keyboard_interrupt(self, excinfo):
        self.interrupted = True

    def pytest_internalerror(self, excrepr, excinfo):
        self.interrupted = True

    def complete(self):
        return not self.interrupted and self.finished == self.collected


def is_scoring_failure(excinfo, target_modules):
    if excinfo is None:
        return False
    exc = excinfo.value
    if isinstance(exc, (ImportError, OSError, TimeoutExpired, NameError, SyntaxError, MemoryError, SystemExit)):
        return False
    if isinstance(exc, pytest.fail.Exception):
        return not str(exc).lower().startswith("timeout")
    if isinstance(exc, AssertionError):
        return True
    # A runtime exception inside the focal API can itself witness a regression.
    # An unrelated exception originating in the test or its harness cannot.
    for entry in excinfo.traceback:
        name = entry.frame.f_globals.get("__name__", "")
        if any(name == mod or name.startswith(mod + ".") for mod in target_modules):
            return True
    return False
'''

EQUIV_FP_WORKER = r'''
import functools, importlib, importlib.abc, importlib.util, inspect, json, math, sys
import numpy as np
import pytest

cfg = json.loads(sys.argv[1])
module_import = cfg["module_import"]
test_file = cfg["test_file"]
extra_sys_path = cfg.get("extra_sys_path") or []
override_file = cfg.get("override_file")
for _p in reversed(extra_sys_path):
    if _p:
        while _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)
if override_file:
    class _SingleFileOverrideFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == module_import:
                return importlib.util.spec_from_file_location(fullname, override_file)
            return None
    sys.modules.pop(module_import, None)
    sys.meta_path.insert(0, _SingleFileOverrideFinder())

UNCERTAIN_EQ = "EQ_UNCERTAIN_PURE_STATE_GLOBAL_PHASE"

# Evaluation-only equivalence parameters (strictly disjoint from QuProbe v5 internal probe angles!)
EVAL_PHASE_THETA = 0.91
EVAL_KRAUS_ALPHA = 0.77
EVAL_KRAUS_PHI = -1.11

PHASE_EXACT_EXCLUSIONS = ("global_phase", "controlled", "ctrl", "raw_vector")

# Documented canonical coordinate constructors (official API docs fix exact amplitudes/signs!)
CANONICAL_STATE_EXACT_NAMES = {
    "basis", "fock", "ket", "bra", "zero_ket", "qutrit_basis", "state_number_ket",
    "enr_fock", "bell_state", "ghz_state", "w_state", "singlet_state", "coherent",
    "spin_coherent", "spin_state", "phase_basis", "from_label", "from_int",
    "from_instruction", "evolve", "__init__",
}

# Documented gauge-free pure-state / eigensolver APIs
CONFIRMED_GAUGE_STATE_HINTS = (
    "eigen", "groundstate", "eigs", "eigvals", "eigvecs", "diagonalize", "eigh",
    "rand_ket", "rand_statevector", "random_statevector", "state_prep", "prepare_state",
    "synth_state", "initialize_state", "haar_state",
)


def _classify_pure_state_api(fn_name):
    """Return one of: 'FIXED_CANONICAL_STATE' | 'CONFIRMED_GAUGE_FREE' | 'CONTRACT_UNCERTAIN'."""
    fn_low = (fn_name or "").lower()
    leaf = fn_low.split(".")[-1]
    if leaf in CANONICAL_STATE_EXACT_NAMES or any(ex in fn_low for ex in PHASE_EXACT_EXCLUSIONS):
        return "FIXED_CANONICAL_STATE"
    if any(h in fn_low for h in CONFIRMED_GAUGE_STATE_HINTS):
        return "CONFIRMED_GAUGE_FREE"
    return "CONTRACT_UNCERTAIN"


def _eval_unitary(r):
    W = np.eye(r, dtype=complex) * np.exp(1j * 0.57)
    if r >= 2:
        c, s = math.cos(EVAL_KRAUS_ALPHA), math.sin(EVAL_KRAUS_ALPHA)
        W[0, 0] = c
        W[0, 1] = np.exp(1j * EVAL_KRAUS_PHI) * s
        W[1, 0] = -np.exp(-1j * EVAL_KRAUS_PHI) * s
        W[1, 1] = c
    return W


def _extract_op_mat(args, kwargs):
    cands = list(args or ()) + list((kwargs or {}).values())
    for a in cands[:3]:
        try:
            if isinstance(a, np.ndarray) and a.ndim == 2 and a.shape[0] == a.shape[1] and a.size <= 4096:
                return np.asarray(a, dtype=complex)
            if type(a).__name__ == "Qobj" and hasattr(a, "full") and getattr(a, "shape", (0, 0))[0] == getattr(a, "shape", (0, 0))[1]:
                return np.asarray(a.full(), dtype=complex)
            if hasattr(a, "to_array") and "qutip.core.data" in (getattr(type(a), "__module__", "") or ""):
                m = np.asarray(a.to_array(), dtype=complex)
                if m.ndim == 2 and m.shape[0] == m.shape[1] and m.size <= 4096:
                    return m
            if hasattr(a, "data") and "qiskit.quantum_info" in (getattr(type(a), "__module__", "") or ""):
                m = np.asarray(a.data, dtype=complex)
                if m.ndim == 2 and m.shape[0] == m.shape[1] and m.size <= 4096:
                    return m
        except Exception:
            continue
    return None


def _rotate_degenerate_eigenspace(ret, fn_name, args=(), kwargs=None, near_mode=False):
    """Apply unitary basis rotation inside eigensubspaces:
    - near_mode=False (CONFIRMED EQ_EIGENSPACE_SUBSPACE_ROTATION):
        Groups ONLY strictly exact degenerate eigenvalues (|lam_i - lam_j| <= 1e-12 * scale) AND,
        whenever the input operator H is observable, verifies eigen-equation residual
        ||H V' - V' diag(e)|| <= 1e-11 * (||H|| + 1). Near-degenerate spectra like H=diag(0, 5e-9)
        are NEVER rotated into the confirmed FP denominator!
    - near_mode=True (UNCERTAIN_EQ audit bucket):
        Captures near-degenerate pairs (1e-12 < gap <= 1e-6) strictly inside `uncertain_contract_audit`
        for transparent reporting without polluting confirmed FP!
    """
    fn_low = (fn_name or "").lower()
    if not any(h in fn_low for h in ("eigen", "eigs", "eigh", "diagonalize")):
        return ret, False
    if not (isinstance(ret, tuple) and len(ret) == 2):
        return ret, False
    evals_raw, evecs_raw = ret
    try:
        ev = np.asarray(evals_raw, dtype=complex).ravel()
        if ev.size < 2:
            return ret, False
        if not near_mode:
            groups = []
            used = set()
            for i in range(ev.size):
                if i in used:
                    continue
                grp = [i]
                for j in range(i + 1, ev.size):
                    sc = max(abs(ev[i]), abs(ev[j]), 1.0)
                    if j not in used and abs(ev[i] - ev[j]) <= 1e-12 * sc:
                        grp.append(j)
                if len(grp) >= 2:
                    used.update(grp)
                    groups.append(grp)
        else:
            groups = []
            used = set()
            for i in range(ev.size):
                if i in used:
                    continue
                grp = [i]
                has_near_pair = False
                for j in range(i + 1, ev.size):
                    sc = max(abs(ev[i]), abs(ev[j]), 1.0)
                    gap = abs(ev[i] - ev[j])
                    if j not in used and gap <= 1e-6 * sc:
                        grp.append(j)
                        if gap > 1e-12 * sc:
                            has_near_pair = True
                if len(grp) >= 2 and has_near_pair:
                    used.update(grp)
                    groups.append(grp)
        if not groups:
            return ret, False
        H_op = _extract_op_mat(args, kwargs)
        if isinstance(evecs_raw, np.ndarray) and evecs_raw.ndim == 2 and evecs_raw.shape[1] == ev.size:
            V0 = np.array(evecs_raw, dtype=complex, copy=True)
            V = np.array(evecs_raw, dtype=complex, copy=True)
            for grp in groups:
                V[:, grp] = V[:, grp] @ _eval_unitary(len(grp))
            if (not near_mode) and H_op is not None and H_op.shape[0] == V.shape[0]:
                h_scale = max(float(np.linalg.norm(H_op)), 1.0)
                orig_res = float(np.linalg.norm(H_op @ V0 - V0 * ev[np.newaxis, :]))
                rot_res = float(np.linalg.norm(H_op @ V - V * ev[np.newaxis, :]))
                if rot_res > max(1e-11 * h_scale, 10.0 * orig_res + 1e-11):
                    return ret, False
            return (evals_raw, V), True
        if hasattr(evecs_raw, "__len__") and len(evecs_raw) == ev.size and type(evecs_raw[0]).__name__ == "Qobj":
            from qutip import Qobj
            out_vecs = list(evecs_raw)
            V0_cols = np.column_stack([np.asarray(evecs_raw[i].full(), dtype=complex).ravel() for i in range(ev.size)])
            V_cols = V0_cols.copy()
            for grp in groups:
                rot = V0_cols[:, grp] @ _eval_unitary(len(grp))
                V_cols[:, grp] = rot
                for pos, idx in enumerate(grp):
                    out_vecs[idx] = Qobj(rot[:, pos].reshape(evecs_raw[idx].shape), dims=evecs_raw[idx].dims)
            if (not near_mode) and H_op is not None and H_op.shape[0] == V_cols.shape[0]:
                h_scale = max(float(np.linalg.norm(H_op)), 1.0)
                orig_res = float(np.linalg.norm(H_op @ V0_cols - V0_cols * ev[np.newaxis, :]))
                rot_res = float(np.linalg.norm(H_op @ V_cols - V_cols * ev[np.newaxis, :]))
                if rot_res > max(1e-11 * h_scale, 10.0 * orig_res + 1e-11):
                    return ret, False
            if isinstance(evecs_raw, np.ndarray):
                arr_obj = np.empty(len(out_vecs), dtype=object)
                for k, v in enumerate(out_vecs):
                    arr_obj[k] = v
                return (evals_raw, arr_obj), True
            return (evals_raw, out_vecs), True
    except Exception:
        return ret, False
    return ret, False


skipped_canonical_apis = set()
observed_apis_by_eq = {}


def _apply_pure_state_phase(ret):
    tname = type(ret).__name__
    mod = getattr(type(ret), "__module__", "") or ""
    if tname == "Qobj" and getattr(ret, "type", "") in ("ket", "bra") and hasattr(ret, "full"):
        from qutip import Qobj
        phase = np.exp(-1j * EVAL_PHASE_THETA) if getattr(ret, "type", "") == "bra" else np.exp(1j * EVAL_PHASE_THETA)
        arr = np.asarray(ret.full(), dtype=complex)
        if float(np.linalg.norm(arr)) > 1e-12:
            return Qobj(phase * arr, dims=ret.dims), True
    elif tname == "Statevector" and "qiskit.quantum_info" in mod:
        phase = np.exp(1j * EVAL_PHASE_THETA)
        arr = np.asarray(ret.data, dtype=complex)
        if float(np.linalg.norm(arr)) > 1e-12:
            return type(ret)(phase * arr, dims=ret.dims()), True
    return ret, False


def _transform_leaf(ret, fn_name, eq_name, args=(), kwargs=None):
    fn_low = (fn_name or "").lower()
    if any(ex in fn_low for ex in PHASE_EXACT_EXCLUSIONS):
        return ret, False

    tname = type(ret).__name__
    mod = getattr(type(ret), "__module__", "") or ""

    if eq_name == "EQ_PURE_STATE_GLOBAL_PHASE":
        cls = _classify_pure_state_api(fn_name)
        if cls == "FIXED_CANONICAL_STATE":
            if (tname == "Qobj" and getattr(ret, "type", "") in ("ket", "bra")) or (tname == "Statevector" and "qiskit.quantum_info" in mod):
                skipped_canonical_apis.add(fn_name)
            return ret, False
        if cls != "CONFIRMED_GAUGE_FREE":
            return ret, False
        return _apply_pure_state_phase(ret)

    elif eq_name == UNCERTAIN_EQ:
        # 1) Unverified pure-state API
        cls = _classify_pure_state_api(fn_name)
        if cls == "CONTRACT_UNCERTAIN":
            res_p, fired_p = _apply_pure_state_phase(ret)
            if fired_p:
                return res_p, True
        # 2) Near-degenerate eigenspectrum (1e-12 < gap <= 1e-6): audited here, NEVER in confirmed FP!
        return _rotate_degenerate_eigenspace(ret, fn_name, args=args, kwargs=kwargs, near_mode=True)

    elif eq_name == "EQ_EIGENSPACE_SUBSPACE_ROTATION":
        return _rotate_degenerate_eigenspace(ret, fn_name, args=args, kwargs=kwargs, near_mode=False)

    elif eq_name == "EQ_CIRCUIT_GLOBAL_PHASE":
        if tname == "QuantumCircuit" and "qiskit" in mod and hasattr(ret, "global_phase"):
            try:
                pert = ret.copy()
                pert.global_phase = (float(pert.global_phase) + EVAL_PHASE_THETA) % (2.0 * math.pi)
                return pert, True
            except Exception:
                return ret, False
        elif tname == "Circuit" and "cirq" in mod:
            try:
                import cirq as _c
                pert = ret.copy()
                pert.append(_c.global_phase_operation(np.exp(1j * EVAL_PHASE_THETA)))
                return pert, True
            except Exception:
                return ret, False

    elif eq_name == "EQ_CIRCUIT_TRANSPILE_REWRITE":
        if tname == "QuantumCircuit" and "qiskit" in mod and hasattr(ret, "num_qubits"):
            try:
                nq = int(getattr(ret, "num_qubits", 0))
                if 0 < nq <= 4:
                    from qiskit import transpile
                    from qiskit.quantum_info import Operator
                    u0 = np.asarray(Operator(ret).data, dtype=complex)
                    rewritten = transpile(ret, basis_gates=["u", "cx"], optimization_level=1, seed_transpiler=42)
                    if str(rewritten) == str(ret):
                        rewritten = transpile(ret, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=42)
                    u1 = np.asarray(Operator(rewritten).data, dtype=complex)
                    d = u0.shape[0]
                    overlap = abs(np.trace(u0.conj().T @ u1)) / d
                    if abs(overlap - 1.0) <= 1e-6 and str(rewritten) != str(ret):
                        return rewritten, True
            except Exception:
                return ret, False

    elif eq_name == "EQ_KRAUS_UNITARY_MIX":
        if tname == "Kraus" and "qiskit.quantum_info" in mod and hasattr(ret, "data"):
            try:
                from qiskit.quantum_info import Kraus, SuperOp
                k_left, k_right = ret.data if (isinstance(ret.data, tuple) and len(ret.data) == 2) else (ret.data, None)
                if not (isinstance(k_left, list) and len(k_left) >= 1):
                    return ret, False
                st_l = np.stack([np.asarray(k, dtype=complex) for k in k_left], axis=0)
                W = _eval_unitary(st_l.shape[0])
                mx_l = np.tensordot(W, st_l, axes=([1], [0]))
                if k_right is None:
                    cand = Kraus([mx_l[i] for i in range(mx_l.shape[0])], input_dims=ret.input_dims(), output_dims=ret.output_dims())
                elif isinstance(k_right, list) and len(k_right) == len(k_left):
                    # Generalized two-sided Kraus (K_left, K_right): apply IDENTICAL unitary W to BOTH sides!
                    st_r = np.stack([np.asarray(k, dtype=complex) for k in k_right], axis=0)
                    mx_r = np.tensordot(W, st_r, axes=([1], [0]))
                    cand = Kraus(([mx_l[i] for i in range(mx_l.shape[0])], [mx_r[i] for i in range(mx_r.shape[0])]), input_dims=ret.input_dims(), output_dims=ret.output_dims())
                else:
                    return ret, False
                # Verify exact linear map (SuperOp) preservation BEFORE counting in confirmed denominator!
                if np.allclose(SuperOp(cand).data, SuperOp(ret).data, rtol=1e-6, atol=1e-8):
                    return cand, True
                return ret, False
            except Exception:
                return ret, False
        elif "kraus" in fn_low and isinstance(ret, tuple) and len(ret) == 2 and isinstance(ret[0], list) and len(ret[0]) >= 1 and ret[1] is None:
            try:
                arrs = [np.asarray(k, dtype=complex) for k in ret[0]]
                if all(a.ndim == 2 and a.size <= 256 for a in arrs) and len({a.shape for a in arrs}) == 1:
                    stack = np.stack(arrs, axis=0)
                    W = _eval_unitary(stack.shape[0])
                    mixed = np.tensordot(W, stack, axes=([1], [0]))
                    return ([mixed[i] for i in range(mixed.shape[0])], None), True
            except Exception:
                return ret, False

    return ret, False


def _transform_return(ret, fn_name, eq_name, args=(), kwargs=None):
    new_ret, fired = _transform_leaf(ret, fn_name, eq_name, args=args, kwargs=kwargs)
    if fired:
        return new_ret, True
    if eq_name != "EQ_EIGENSPACE_SUBSPACE_ROTATION" and isinstance(ret, tuple) and len(ret) > 0:
        elems = list(ret)
        any_f = False
        for i in range(min(len(elems), 4)):
            ne, f = _transform_leaf(elems[i], fn_name, eq_name, args=args, kwargs=kwargs)
            if f:
                elems[i] = ne
                any_f = True
        if any_f:
            return tuple(elems), True
    return ret, False


active_eq = [None]
current_node = [None]
triggered_nodes = {}  # eq_name -> set(nodeid)
_in_tx = [False]


def _wrap(fn_name, fn):
    @functools.wraps(fn)
    def _w(*args, **kwargs):
        if _in_tx[0]:
            return fn(*args, **kwargs)
        ret = fn(*args, **kwargs)
        eq = active_eq[0]
        if eq is not None and current_node[0] is not None:
            _in_tx[0] = True
            try:
                new_ret, fired = _transform_return(ret, fn_name, eq, args=args, kwargs=kwargs)
                if fired and current_node[0]:
                    triggered_nodes.setdefault(eq, set()).add(current_node[0])
                    observed_apis_by_eq.setdefault(eq, set()).add(fn_name)
                return new_ret
            except Exception:
                return ret
            finally:
                _in_tx[0] = False
        return ret
    return _w


def _rebind_parents(mod_name, attr, orig, wrapped):
    parts = mod_name.split(".")
    for i in range(1, len(parts)):
        pm = sys.modules.get(".".join(parts[:i]))
        if pm is not None and getattr(pm, attr, None) is orig:
            try:
                setattr(pm, attr, wrapped)
            except Exception:
                pass


def _install(mod_obj, mod_name):
    for name, obj in list(vars(mod_obj).items()):
        if name.startswith("__") and name.endswith("__"):
            continue
        if inspect.isfunction(obj) and getattr(obj, "__module__", "") == mod_name:
            w = _wrap(name, obj)
            setattr(mod_obj, name, w)
            _rebind_parents(mod_name, name, obj, w)
        elif inspect.isclass(obj) and getattr(obj, "__module__", "") == mod_name:
            for mname, mobj in list(vars(obj).items()):
                if mname.startswith("__") and mname not in ("__call__",):
                    continue
                if inspect.isfunction(mobj):
                    try:
                        setattr(obj, mname, _wrap(f"{name}.{mname}", mobj))
                    except Exception:
                        pass


''' + PYTEST_FAILURE_EVIDENCE + r'''
class _Plug:
    def __init__(self):
        self.passed = set()
        self.failed = set()
        self.invalid = set()
        self.phase_errors = set()

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item):
        current_node[0] = item.nodeid

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = (yield).get_result()
        if report.when == "call" and report.failed and not is_scoring_failure(call.excinfo, [module_import]):
            self.invalid.add(report.nodeid)

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed.add(report.nodeid)
            elif report.failed:
                self.failed.add(report.nodeid)
        elif report.failed:
            self.phase_errors.add(report.nodeid)

    def pytest_runtest_logfinish(self, nodeid, location):
        current_node[0] = None


target_mod = importlib.import_module(module_import)
_install(target_mod, module_import)
eq = active_eq[0] = cfg["transform"]
plug = _Plug()
completion = RunCompletion()
rc = int(pytest.main(["-q", "--tb=no", "--no-header", "-o", "addopts=", "-p", "no:cacheprovider", test_file], plugins=[plug, completion]))
with open(cfg["result_file"], "w", encoding="utf-8") as out:
    json.dump(dict(rc=rc, complete=completion.complete(), passed=sorted(plug.passed), failed=sorted(plug.failed),
                   invalid=sorted(plug.invalid), phase_errors=sorted(plug.phase_errors),
                   triggered=sorted(triggered_nodes.get(eq, ())),
                   apis=sorted(observed_apis_by_eq.get(eq, ())),
                   canonical=sorted(skipped_canonical_apis)), out)
sys.exit(rc)
'''


def _counts(triggered: set[str], failed: set[str], apis: list[str]) -> dict[str, Any]:
    return {
        "triggered_tests": len(triggered), "false_positive_tests": len(failed),
        "equiv_fp_pct": round(100 * len(failed) / len(triggered), 2) if triggered else None,
        "suite_false_positive": bool(failed),
        "triggered_test_names": sorted(n.partition("::")[2] for n in triggered),
        "failing_tests": sorted(n.partition("::")[2] for n in failed),
        "apis_observed": apis,
    }


def evaluate_equiv_fp(
    test_code: str,
    module_import: str,
    target_python: Path,
    transforms: list[str] | None = None,
    timeout_sec: int = 360,
    extra_sys_path: list[str] | None = None,
    override_file: Path | str | None = None,
    include_uncertain: bool = True,
) -> dict[str, Any]:
    def incomplete(error: str, stage: str, **details: Any) -> dict[str, Any]:
        return {"evaluator_version": EVALUATOR_VERSION, "incomplete": True, "error": error, "stage": stage, **details}

    if not test_code or not test_code.strip():
        return incomplete("empty_test_code", "baseline")
    requested = list(dict.fromkeys(transforms or CONFIRMED_TRANSFORMS))
    unknown = set(requested) - set(CONFIRMED_TRANSFORMS)
    if unknown:
        return incomplete("unknown_transform", "configuration", transforms=sorted(unknown))
    start = time.monotonic()
    per_eq = {}
    uncertain = _counts(set(), set(), [])
    base_passed: set[str] = set()
    canonical: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="equiv_fp_") as td:
        td_p = Path(td)
        wf = td_p / "_equiv_fp_worker.py"
        wf.write_text(EQUIV_FP_WORKER, encoding="utf-8")
        cfg = {
            "module_import": module_import,
            "extra_sys_path": [str(Path(p).resolve()) for p in (extra_sys_path or [])],
            "override_file": str(Path(override_file).resolve()) if override_file else None,
        }
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        env["MPLBACKEND"] = "Agg"
        # Each control and transform starts with the same fresh Python state.
        # Share the original end-to-end timeout across all subprocesses.
        for eq in [None, *requested, *([UNCERTAIN_TRANSFORM] if include_uncertain else [])]:
            stage = eq or "baseline"
            result = td_p / f"{stage}.json"
            case_dir = td_p / stage
            case_dir.mkdir()
            tf = case_dir / "test_equiv_cand.py"
            tf.write_text(test_code, encoding="utf-8")
            cfg["test_file"] = str(tf)
            try:
                proc = subprocess.run(
                    [str(target_python), str(wf), json.dumps(dict(cfg, transform=eq, result_file=str(result)))],
                    cwd=case_dir, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=max(0, timeout_sec - (time.monotonic() - start)),
                )
                if proc.returncode not in (0, 1) or not result.is_file():
                    return incomplete("pytest_or_worker_error", stage, returncode=proc.returncode,
                                      excerpt=(proc.stderr or proc.stdout or "")[-500:])
                ev = json.loads(result.read_text(encoding="utf-8"))
                if (not ev["complete"] or ev["rc"] != proc.returncode or ev["phase_errors"]
                        or bool(ev["failed"]) != bool(proc.returncode)):
                    return incomplete("invalid_pytest_outcome", stage, returncode=proc.returncode,
                                      phase_errors=ev["phase_errors"])
                passed, failed = set(ev["passed"]), set(ev["failed"])
                if eq is None:
                    if ev["invalid"] and not passed:
                        return incomplete("no_valid_baseline", stage, tests=ev["invalid"])
                    base_passed = passed
                    continue
                trig = base_passed.intersection(ev["triggered"])
                invalid = (base_passed - passed - failed) | base_passed.intersection(ev["invalid"])
                invalid |= (base_passed & failed) - trig
                if invalid:
                    return incomplete("unscorable_transformed_tests", stage, tests=sorted(invalid))
                counts = _counts(trig, trig & failed, ev["apis"])
                canonical.update(ev["canonical"])
                if eq == UNCERTAIN_TRANSFORM:
                    uncertain = counts
                else:
                    per_eq[eq] = counts
            except subprocess.TimeoutExpired:
                return incomplete("equiv_fp_timeout", stage)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                return incomplete(f"equiv_fp_exc:{exc}", stage)
    triggers = sum(v["triggered_tests"] for v in per_eq.values())
    fps = sum(v["false_positive_tests"] for v in per_eq.values())
    return {
        "evaluator_version": EVALUATOR_VERSION, "incomplete": False, "wall_sec": round(time.monotonic() - start, 2),
        "base_passed_tests": len(base_passed), "total_triggered_checks": triggers, "total_false_positives": fps,
        "overall_equiv_fp_pct": round(100 * fps / triggers, 2) if triggers else None, "per_transform": per_eq,
        "uncertain_contract_audit": uncertain, "skipped_canonical_state_apis": sorted(canonical),
    }
