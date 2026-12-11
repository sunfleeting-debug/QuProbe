"""QuProbe v2 Diagnostics & Shared Input/Oracle Toolbox for Controlled G1 vs G2 vs G3 Evaluation.

Scientific & Mathematical Rigor Guarantees (addressing all peer-review constraints):
  1. Single Shared Resource Pool (`SHARED_QUANTUM_TOOLBOX`):
     - `G2` (fixed-template baseline) and `G3` (diagnosis-guided selector) import the EXACT SAME
       word-for-word toolbox string (`I1-I6` legal non-degenerate input recipes and `O1-O4`
       algebraic/first-principles oracle patterns).
     - Any performance delta `G3 - G2` under identical call budget is attributable strictly to
       diagnosis-guided selection rather than extra recipes or prompt volume.
  2. Mathematically Honest Return-Value Perturbation Probes:
     - Explicitly separates true involutions (tau(tau(y)) == y) and their preserved algebraic
       invariants *by return type*:
         * DensityMatrix / Hermitian unit-trace PSD Qobj: ONLY trace- & PSD-preserving probes
           (`conj`, `transpose`, `swap_2q`, `rel_phase_sim`). NEVER applies `-y` (breaks Tr=1
           and PSD!) and NEVER labels `diag(y)` as a structure-preserving involution.
         * Square operator / unitary / SuperOp: `conj`, `transpose`, `adjoint` (skipped if y==y†),
           `swap_2q` (4x4 only), `rel_phase_sim` (non-involution unitary similarity).
         * Complex statevector / ket: `conj`, `rel_phase_vec` (preserves norm & basis probs).
           `global_phase` is recorded separately as informational only (NOT flagged as missing
           fault oracle, because many APIs treat global phase as physically unobservable).
         * Complex scalar: `conj` (flips imaginary part, preserves |y|).
         * Real scalar (e.g., concurrence, fidelity, entropy): `conj/T/dag` are inapplicable and
           skipped cleanly; diagnosis relies on *input-side* degeneracy checks rather than
           overclaiming internal Infection/Propagation attribution.
     - Scoped claim: tests ONLY whether the existing passing test suite detects a nontrivial
       output substitution (`||tau(y) - y|| > eps`). Does NOT claim full PIE root-cause separation.
  3. Honest Heuristic Input Diagnostics:
     - Per-parameter slot inspection (recursing into list/tuple containers like `c_ops`/`kraus_ops`),
       avoiding lumped `max(all_args)` masking.
     - Decoupled involution flags (`real_only`, `entry_phase_sparse`, `hermitian_only`,
       `symmetric_only`, `diagonal_or_basis_only`).
     - Joint multi-arg / multi-qubit checks (`commuting_pair`, `qubit_swap_symmetric`) reported
       explicitly as *joint* properties, NOT forced onto individual formal parameters.
     - Circuit gate-set richness (real/Clifford vs complex/non-Clifford/asymmetric 2q) and Pauli
       odd/even Y-count parity.
     - Domain feasibility: uses observed exception contracts as tentative *restrictions* only;
       all other parameter domains remain explicitly marked `unknown` (never claiming formal
       manifold inference from a single exception).
  4. ZERO Mutator Leakage: zero imports from `quantum_mutator.py`, zero AST mutant access,
     zero module-specific hardcoding.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# EXACT SHARED TOOLBOX (imported identically by BOTH G2 and G3!)
# ---------------------------------------------------------------------------

SHARED_QUANTUM_TOOLBOX = """\
Shared Quantum Non-Degenerate Input & Mathematical Oracle Toolbox (fixed seeds, small d <= 4):

Input Recipes (choose only forms permitted by the target API's documented contract):
- [I1] Complex-phase statevector (d=2..4): normalized vector with distinct magnitudes AND nontrivial relative phases (not 0 or pi), e.g., `psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)` or entangled 2-qubit `(|00> + exp(1j*pi/3)|11>)/sqrt(2)`.
- [I2] Complex mixed non-diagonal density matrix (d=2..4): construct via `rng = np.random.default_rng(seed); A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); rho = (A @ A.conj().T) / np.trace(A @ A.conj().T)` (Hermitian, PSD, Tr=1, complex off-diagonals).
- [I3] Generic complex unitary with entry-wise phases (d=2..4): construct via QR decomposition of a complex Ginibre matrix `Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); Q, R = np.linalg.qr(Z); ph = np.diag(R) / np.abs(np.diag(R)); U = Q * ph` (breaks real, Hermitian, symmetric, diagonal, and real-diagonal symmetries simultaneously, unlike H/X/Z/RX).
- [I4] General non-Hermitian, non-symmetric complex matrix/operator (d=2..4): distinct complex entries on both diagonal and off-diagonal (e.g., `rng.normal(size=(d,d)) + 1j * rng.normal(size=(d,d))` — use ONLY when the API accepts general operators, such as collapse ops, Kraus ops, effective Hamiltonians, or general linear maps).
- [I5] Non-commuting pairs & qubit-asymmetric multi-qubit inputs: pairs `(A, B)` with `||AB - BA|| > 0` (e.g., complex generic operators or `X` vs `Y + 0.5*Z`), and 2-qubit objects asymmetric under swapping qubit 0 and qubit 1 (e.g., asymmetric controlled gates or non-symmetric bipartite states).
- [I6] Phase-rich circuits & odd/even-Y Pauli strings: circuits including non-Clifford / complex-phase / asymmetric 2-qubit gates at incommensurate angles (e.g., `0.37, 0.73`), and Pauli observables containing an ODD number of `Y` factors (e.g., `IY`, `XYX`) as well as even `Y`.

Mathematical Oracle Patterns (avoid fragile mental arithmetic on complex matrices):
- [O1] First-principles small-dimension NumPy/SciPy reference: for `d <= 4`, verify returned complex arrays/scalars directly against explicit textbook linear algebra (`np.outer(psi, psi.conj())`, `U @ rho @ U.conj().T`, `scipy.linalg.expm`, explicit Kronecker/partial-trace sums) using `np.testing.assert_allclose(..., rtol=1e-6, atol=1e-7)`.
- [O2] Local-unitary / basis-change invariance & covariance: compare `f(x)` against `f(V @ x @ V.conj().T)` for a complex unitary `V` (e.g., scalar entanglement/entropy/spectrum invariants must match identically, and covariant maps must satisfy `f(V x V†) == V f(x) V†`), requiring zero mental calculation of complex outputs.
- [O3] Involution & adjoint equivariance / round-trip inversion: test algebraic identities such as `f(U†)` vs `f(U)†`, `f(x*)` vs `f(x)*` where mathematically valid, and forward-then-inverse recovery (`evolve(U)` followed by `evolve(U†)` returns `rho`, representation conversion round-trips `A -> B -> A`).
- [O4] Differential cross-path & exact boundary/contract verification: compare alternative solver methods/representations on the same complex input (e.g., dense vs sparse, method A vs method B), and check both exact complex element values (including imaginary parts, not just `shape`/`trace`/`is_unitary`) and documented exception contracts.
"""


# ---------------------------------------------------------------------------
# Subprocess Worker: Fine-Grained Per-Slot Input Diagnostics + Type-Aware
#                    Return-Value Perturbation Probe
# ---------------------------------------------------------------------------

DIAG_V2_WORKER = r'''
import functools, importlib, inspect, json, math, sys, time
import numpy as np
import pytest

cfg = json.loads(sys.argv[1])
module_import = cfg["module_import"]
test_file = cfg["test_file"]
run_return_probes = bool(cfg.get("run_return_probes", True))
max_probe_fns = int(cfg.get("max_probe_fns", 14))
max_probe_total_sec = float(cfg.get("max_probe_total_sec", 10.0))

REAL_CLIFFORD_GATES = {
    "h", "x", "z", "cx", "cnot", "cz", "swap", "id", "i", "ry", "barrier",
    "measure", "reset", "ccx", "toffoli", "paulix", "pauliz", "hadamard",
    "identity", "cswap", "fredkin",
}

# ---- Helpers to classify & extract numeric arrays across 4 quantum frameworks ----

def _classify_and_extract(v):
    """Return (kind, arr_or_None, extra_dict) for an arbitrary runtime object.

    kind in {
        'density_matrix', 'square_operator', 'statevector', 'nd_array',
        'complex_scalar', 'real_scalar', 'circuit', 'pauli', 'other'
    }
    """
    tname = type(v).__name__
    mod = getattr(type(v), "__module__", "") or ""

    if v is None or isinstance(v, (bool, str, bytes)):
        return "other", None, {"type": tname}
    if isinstance(v, (int, np.integer)):
        return "real_scalar", np.array(float(v)), {"type": tname}
    if isinstance(v, (float, np.floating)):
        return "real_scalar", np.array(float(v)), {"type": tname}
    if isinstance(v, (complex, np.complexfloating)):
        return "complex_scalar", np.array(complex(v)), {"type": tname}

    # Pauli objects (Qiskit / PennyLane / Cirq)
    if tname in ("Pauli", "SparsePauliOp", "PauliList", "PauliString", "DensePauliString", "PauliWord"):
        try:
            s = str(v)
        except Exception:
            s = ""
        # Count 'Y' per term if possible
        y_parities = set()
        if tname == "Pauli" and hasattr(v, "to_label"):
            lbl = v.to_label()
            y_parities.add("odd" if lbl.count("Y") % 2 == 1 else "even")
        elif tname == "SparsePauliOp" and hasattr(v, "paulis"):
            for p in list(v.paulis)[:8]:
                lbl = p.to_label()
                y_parities.add("odd" if lbl.count("Y") % 2 == 1 else "even")
        elif "Pauli" in tname:
            yc = s.count("Y")
            y_parities.add("odd" if yc % 2 == 1 else "even")
        return "pauli", None, {"type": tname, "y_parities": sorted(y_parities)}

    # Circuit objects (Qiskit / PennyLane / Cirq)
    if tname == "QuantumCircuit" and hasattr(v, "count_ops"):
        ops = {str(k).lower() for k in v.count_ops().keys()}
        non_real = sorted(ops - REAL_CLIFFORD_GATES)
        return "circuit", None, {
            "type": tname, "n_qubits": int(getattr(v, "num_qubits", 0)),
            "has_complex_or_nonclifford_gate": len(non_real) > 0,
            "ops_sample": sorted(ops)[:8],
        }
    if "pennylane" in mod and (tname == "QuantumTape" or hasattr(v, "operations")):
        ops = {str(getattr(o, "name", type(o).__name__)).lower() for o in (getattr(v, "operations", []) or [])}
        non_real = sorted(ops - REAL_CLIFFORD_GATES)
        w = getattr(v, "wires", None)
        return "circuit", None, {
            "type": tname, "n_qubits": len(w) if w is not None else 0,
            "has_complex_or_nonclifford_gate": len(non_real) > 0,
            "ops_sample": sorted(ops)[:8],
        }
    if "cirq" in mod and tname == "Circuit" and hasattr(v, "all_operations"):
        ops = {str(type(getattr(o, "gate", o)).__name__).lower() for o in list(v.all_operations())[:30]}
        has_complex = any(k not in ("hpowgate", "xpowgate", "zpowgate", "cxpowgate", "czpowgate", "swappowgate", "measurementgate", "identitygate") for k in ops)
        return "circuit", None, {
            "type": tname, "n_qubits": len(v.all_qubits()) if hasattr(v, "all_qubits") else 0,
            "has_complex_or_nonclifford_gate": has_complex,
            "ops_sample": sorted(ops)[:8],
        }

    # Numeric array extraction
    arr = None
    is_dm_hint = False
    is_ket_hint = False
    wrapper_kind = "raw"

    if tname == "Qobj" and hasattr(v, "full"):
        try:
            shape = getattr(v, "shape", (0, 0))
            if shape[0] * shape[1] <= 4096:
                arr = np.asarray(v.full())
                qtype = getattr(v, "type", "")
                if qtype in ("ket", "bra"):
                    is_ket_hint = True
                wrapper_kind = "qobj"
        except Exception:
            pass
    elif "qiskit.quantum_info" in mod and hasattr(v, "data"):
        try:
            a = np.asarray(v.data)
            if a.size <= 4096 and np.issubdtype(a.dtype, np.number):
                arr = a
                if tname == "DensityMatrix":
                    is_dm_hint = True
                elif tname == "Statevector":
                    is_ket_hint = True
                wrapper_kind = f"qiskit:{tname}"
        except Exception:
            pass
    elif "pennylane" in mod:
        wires = getattr(v, "wires", None)
        nw = len(wires) if wires is not None else 0
        if 0 < nw <= 4 and hasattr(v, "matrix"):
            try:
                arr = np.asarray(v.matrix())
                wrapper_kind = "pl_op"
            except Exception:
                pass
    elif "cirq" in mod:
        try:
            import cirq as _c
            if hasattr(_c, "num_qubits") and 0 < _c.num_qubits(v) <= 4 and _c.has_unitary(v):
                arr = np.asarray(_c.unitary(v))
                wrapper_kind = "cirq_op"
        except Exception:
            pass
    elif isinstance(v, np.ndarray) and 0 < v.size <= 4096 and np.issubdtype(v.dtype, np.number):
        arr = v
        wrapper_kind = "ndarray"

    if arr is None or arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
        return "other", None, {"type": tname}

    # Distinguish statevector (1D or nx1/1xn ket/bra) vs density matrix vs square operator
    if is_ket_hint or arr.ndim == 1:
        return "statevector", arr, {"type": tname, "wrapper": wrapper_kind}

    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] >= 2:
        norm_v = float(np.linalg.norm(arr))
        is_herm = norm_v > 0 and float(np.linalg.norm(arr - arr.conj().T)) <= 1e-6 * max(norm_v, 1.0)
        tr = complex(np.trace(arr))
        is_unit_tr = abs(tr.real - 1.0) < 1e-3 and abs(tr.imag) < 1e-5
        if is_dm_hint:
            return "density_matrix", arr, {"type": tname, "wrapper": wrapper_kind}
        if is_herm and is_unit_tr and arr.shape[0] <= 16:
            try:
                eigs = np.linalg.eigvalsh(0.5 * (arr + arr.conj().T))
                if float(np.min(eigs)) >= -1e-6:
                    return "density_matrix", arr, {"type": tname, "wrapper": wrapper_kind}
            except Exception:
                pass
        return "square_operator", arr, {"type": tname, "wrapper": wrapper_kind}

    return "nd_array", arr, {"type": tname, "wrapper": wrapper_kind}


def _swap_2q_matrix():
    return np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=complex)


SWAP_2Q = _swap_2q_matrix()


def _array_features(kind, arr):
    """Compute decoupled linear-algebraic degeneracy features for a single numeric input."""
    arr_c = np.asarray(arr, dtype=complex)
    norm_v = float(np.linalg.norm(arr_c))
    scale = max(norm_v, 1.0)
    feat = {
        "kind": kind,
        "shape": list(arr.shape),
        "is_complex_dtype": bool(np.iscomplexobj(arr)),
        "has_imag": False,
        "entry_phase_rich": False,
        "diag_has_imag": False,
        "non_hermitian": None,
        "non_symmetric": None,
        "non_diagonal": None,
        "has_nontrivial_rel_phase": None,
        "qubit_swap_asymmetric": None,
    }
    if norm_v <= 1e-12:
        return feat

    imag_norm = float(np.linalg.norm(arr_c.imag))
    feat["has_imag"] = (imag_norm / scale) > 1e-6

    # Entry-wise phase richness: fraction of significant nonzero entries with |Im|/|z| > 1e-4
    flat = arr_c.ravel()
    nz = flat[np.abs(flat) > 1e-7 * scale]
    if nz.size > 0:
        cx_frac = float(np.mean((np.abs(nz.imag) / np.abs(nz)) > 1e-4))
        feat["entry_phase_rich"] = cx_frac >= 0.5

    if kind == "statevector":
        vec = arr_c.ravel()
        nz_v = vec[np.abs(vec) > 1e-7 * scale]
        feat["non_diagonal"] = (nz_v.size >= 2)
        if nz_v.size >= 2:
            # Check relative phase between nonzero components modulo pi
            phases = np.angle(nz_v / nz_v[0])
            sin_rel = float(np.max(np.abs(np.sin(phases))))
            feat["has_nontrivial_rel_phase"] = sin_rel > 1e-4
        else:
            feat["has_nontrivial_rel_phase"] = False
        if vec.size == 4:
            feat["qubit_swap_asymmetric"] = float(np.linalg.norm(vec - SWAP_2Q @ vec)) > 1e-6 * scale

    elif kind in ("square_operator", "density_matrix"):
        d = arr_c.shape[0]
        feat["non_hermitian"] = float(np.linalg.norm(arr_c - arr_c.conj().T)) > 1e-6 * scale
        feat["non_symmetric"] = float(np.linalg.norm(arr_c - arr_c.T)) > 1e-6 * scale
        off = arr_c - np.diag(np.diag(arr_c))
        feat["non_diagonal"] = float(np.linalg.norm(off)) > 1e-6 * scale
        diag_v = np.diag(arr_c)
        diag_nz = diag_v[np.abs(diag_v) > 1e-7 * scale]
        if diag_nz.size > 0:
            feat["diag_has_imag"] = bool(np.any((np.abs(diag_nz.imag) / np.abs(diag_nz)) > 1e-4))
        if d == 4:
            sw = SWAP_2Q @ arr_c @ SWAP_2Q
            feat["qubit_swap_asymmetric"] = float(np.linalg.norm(arr_c - sw)) > 1e-6 * scale

    return feat


def _inspect_slot_values(val, max_elems=4):
    """Recursively unwrap list/tuple containers (e.g. c_ops, kraus_ops) so real ops inside lists are NOT missed."""
    items = []
    if isinstance(val, (list, tuple)):
        for elem in val[:max_elems]:
            k, a, ex = _classify_and_extract(elem)
            if k != "other":
                items.append((k, a, ex))
    else:
        k, a, ex = _classify_and_extract(val)
        if k != "other":
            items.append((k, a, ex))
    return items


# ---- Type-aware return-value perturbation constructors ----

def _rebuild_object(orig, new_arr):
    """Wrap mutated ndarray `new_arr` back into the original framework object type cleanly."""
    tname = type(orig).__name__
    mod = getattr(type(orig), "__module__", "") or ""
    if isinstance(orig, np.ndarray):
        return new_arr.astype(orig.dtype, copy=False) if np.iscomplexobj(orig) or not np.iscomplexobj(new_arr) else new_arr
    if tname == "Qobj" and hasattr(orig, "dims"):
        from qutip import Qobj
        return Qobj(new_arr, dims=orig.dims)
    if "qiskit.quantum_info" in mod and hasattr(orig, "data"):
        cls = type(orig)
        try:
            if hasattr(orig, "_op_shape"):
                return cls(new_arr, input_dims=orig.input_dims(), output_dims=orig.output_dims())
        except Exception:
            pass
        try:
            if hasattr(orig, "dims"):
                return cls(new_arr, dims=orig.dims())
        except Exception:
            pass
        try:
            return cls(new_arr)
        except Exception:
            return None
    if isinstance(orig, (complex, np.complexfloating)):
        return type(orig)(new_arr.item())
    return None


def _rel_phase_diag(d):
    # Deterministic incommensurate diagonal phases (preserves norm, trace, spectrum, Hermiticity, PSD, purity)
    angles = [0.0] + [0.73 * k + 0.31 for k in range(1, d)]
    return np.diag(np.exp(1j * np.array(angles)))


def _apply_return_perturbation(orig, probe_name):
    """Apply a mathematically typed perturbation to `orig`.
    Returns (perturbed_obj, is_nontrivial_bool, meta_note).
    NEVER applies `-y` to density matrices; NEVER labels non-involutions as involutions.
    """
    kind, arr, _ = _classify_and_extract(orig)
    if arr is None:
        return orig, False, "non_numeric"
    arr_c = np.asarray(arr, dtype=complex)
    norm_v = float(np.linalg.norm(arr_c))
    if norm_v <= 1e-12:
        return orig, False, "zero_norm"

    new_arr = None
    if kind == "density_matrix":
        # Strictly trace=1, Hermitian, PSD, purity-preserving probes ONLY!
        if probe_name == "conj":
            new_arr = arr_c.conj()
        elif probe_name == "transpose":
            new_arr = arr_c.T
        elif probe_name == "swap_2q" and arr_c.shape == (4, 4):
            new_arr = SWAP_2Q @ arr_c @ SWAP_2Q
        elif probe_name == "rel_phase_sim":
            D = _rel_phase_diag(arr_c.shape[0])
            new_arr = D @ arr_c @ D.conj().T
        else:
            return orig, False, "inapplicable_for_density_matrix"

    elif kind == "square_operator":
        if probe_name == "conj":
            new_arr = arr_c.conj()
        elif probe_name == "transpose":
            new_arr = arr_c.T
        elif probe_name == "adjoint":
            new_arr = arr_c.conj().T
        elif probe_name == "swap_2q" and arr_c.shape == (4, 4):
            new_arr = SWAP_2Q @ arr_c @ SWAP_2Q
        elif probe_name == "rel_phase_sim":
            D = _rel_phase_diag(arr_c.shape[0])
            new_arr = D @ arr_c @ D.conj().T
        elif probe_name == "neg":
            new_arr = -arr_c
        else:
            return orig, False, "inapplicable"

    elif kind == "statevector":
        if probe_name == "conj":
            new_arr = arr_c.conj()
        elif probe_name == "rel_phase_vec":
            v = arr_c.ravel()
            D = np.diag(_rel_phase_diag(v.size))
            new_arr = (D * v).reshape(arr_c.shape)
        elif probe_name == "global_phase":
            new_arr = np.exp(1j * 0.73) * arr_c
        else:
            return orig, False, "inapplicable"

    elif kind == "complex_scalar":
        if probe_name == "conj":
            new_arr = arr_c.conj()
        elif probe_name == "neg":
            new_arr = -arr_c
        else:
            return orig, False, "inapplicable"
    else:
        # real_scalar or generic nd_array: conj/T/dag inapplicable or skipped cleanly
        return orig, False, f"inapplicable_for_{kind}"

    if new_arr is None:
        return orig, False, "none"

    diff = float(np.linalg.norm(new_arr - arr_c))
    if diff <= 1e-6 * max(norm_v, 1.0):
        return orig, False, "trivial_fixed_point"

    rebuilt = _rebuild_object(orig, new_arr)
    if rebuilt is None:
        return orig, False, "rebuild_unsupported"
    return rebuilt, True, "applied"


PROBES_BY_KIND = {
    "density_matrix": [
        ("conj", "involution; preserves Hermiticity, Tr=1, PSD, purity"),
        ("transpose", "involution; preserves Hermiticity, Tr=1, PSD, spectrum, purity"),
        ("swap_2q", "involution; preserves Hermiticity, Tr=1, PSD, spectrum, purity"),
        ("rel_phase_sim", "unitary similarity (non-involution); preserves Tr=1, spectrum, purity, alters off-diag phases"),
    ],
    "square_operator": [
        ("conj", "involution; preserves shape, norm, |tr|, unitarity, Hermiticity"),
        ("transpose", "involution; preserves shape, norm, tr, spectrum, unitarity"),
        ("adjoint", "involution; preserves shape, norm, |tr|, unitarity"),
        ("swap_2q", "involution; preserves shape, norm, tr, spectrum, unitarity"),
        ("rel_phase_sim", "unitary similarity (non-involution); preserves tr, spectrum, unitarity"),
    ],
    "statevector": [
        ("conj", "involution; preserves norm and computational-basis probabilities"),
        ("rel_phase_vec", "diagonal unitary (non-involution); preserves norm and basis probs, alters relative phase"),
    ],
    "complex_scalar": [
        ("conj", "involution; preserves |y|, flips sign of Im(y)"),
    ],
}

# ---- Instrumentation state ----

current_test_node = [None]
active_probe = [None]  # None or (fn_name, probe_name)
probe_triggered = [False]

slot_stats = {}       # fn -> {slot_label -> list of feature dicts}
joint_stats = {}      # fn -> {"pairs_seen": int, "non_commuting_seen": bool, "swap_asym_seen": bool, "swap_checked": int}
circuit_stats = {}    # fn -> {"calls": int, "complex_or_nonclifford_seen": bool}
pauli_stats = {}      # fn -> set of y_parities
return_kinds = {}     # fn -> set of return kinds
fn_callers = {}       # fn -> set of pytest nodeids
exc_contracts = {}    # fn -> list of {exc_type, msg}
wrapped_registry = {} # fn_name -> (owner, attr, orig_fn)


def _record_call(fn_name, param_names, args, kwargs, ret):
    if current_test_node[0]:
        fn_callers.setdefault(fn_name, set()).add(current_test_node[0])

    ss = slot_stats.setdefault(fn_name, {})
    js = joint_stats.setdefault(fn_name, {"pairs_seen": 0, "non_commuting_seen": False, "swap_checked": 0, "swap_asym_seen": False})

    bound_items = []
    for i, a in enumerate(args):
        lbl = param_names[i] if i < len(param_names) else f"arg{i}"
        bound_items.append((lbl, a))
    for k, v in kwargs.items():
        bound_items.append((k, v))

    sq_mats_this_call = []
    for lbl, val in bound_items:
        # Cap total observations per slot for speed
        rec_list = ss.setdefault(lbl, [])
        if len(rec_list) >= 16:
            continue
        unwrapped = _inspect_slot_values(val)
        for kind, arr, ex in unwrapped:
            if kind == "circuit":
                cs = circuit_stats.setdefault(fn_name, {"calls": 0, "complex_or_nonclifford_seen": False})
                cs["calls"] += 1
                if ex.get("has_complex_or_nonclifford_gate"):
                    cs["complex_or_nonclifford_seen"] = True
            elif kind == "pauli":
                ps = pauli_stats.setdefault(fn_name, set())
                for yp in ex.get("y_parities", []):
                    ps.add(yp)
            elif arr is not None and kind in ("statevector", "square_operator", "density_matrix", "complex_scalar", "real_scalar"):
                if kind == "real_scalar":
                    # Only record scalar if slot already has complex observations or lightweight cap
                    continue
                ft = _array_features(kind, arr)
                rec_list.append(ft)
                if ft.get("qubit_swap_asymmetric") is not None:
                    js["swap_checked"] += 1
                    if ft["qubit_swap_asymmetric"]:
                        js["swap_asym_seen"] = True
                if kind in ("square_operator", "density_matrix") and arr.shape[0] <= 16:
                    sq_mats_this_call.append(np.asarray(arr, dtype=complex))

    # Joint pairwise non-commutativity check (explicitly kept separate from single-param slots!)
    if len(sq_mats_this_call) >= 2:
        for i in range(min(len(sq_mats_this_call), 3)):
            for j in range(i + 1, min(len(sq_mats_this_call), 3)):
                A, B = sq_mats_this_call[i], sq_mats_this_call[j]
                if A.shape == B.shape:
                    js["pairs_seen"] += 1
                    comm = float(np.linalg.norm(A @ B - B @ A))
                    denom = max(float(np.linalg.norm(A) * np.linalg.norm(B)), 1.0)
                    if comm > 1e-6 * denom:
                        js["non_commuting_seen"] = True

    rk, _, _ = _classify_and_extract(ret)
    return_kinds.setdefault(fn_name, set()).add(rk)


def _wrap_callable(fn_name, fn):
    try:
        sig = inspect.signature(fn)
        pnames = list(sig.parameters.keys())
    except Exception:
        pnames = []

    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        try:
            ret = fn(*args, **kwargs)
        except Exception as e:
            if active_probe[0] is None:
                el = exc_contracts.setdefault(fn_name, [])
                if len(el) < 6:
                    el.append({"exc_type": type(e).__name__, "msg": str(e)[:140]})
            raise
        if active_probe[0] is None:
            try:
                _record_call(fn_name, pnames, args, kwargs, ret)
            except Exception:
                pass
            return ret
        else:
            p_fn, p_name = active_probe[0]
            if p_fn == fn_name:
                try:
                    pert, nontrivial, _ = _apply_return_perturbation(ret, p_name)
                    if nontrivial:
                        probe_triggered[0] = True
                        return pert
                except Exception:
                    pass
            return ret

    return _wrapped


def _install_wrappers(mod_obj, mod_name):
    for name, obj in list(vars(mod_obj).items()):
        if name.startswith("__") and name.endswith("__"):
            continue
        if inspect.isfunction(obj) and getattr(obj, "__module__", "") == mod_name:
            setattr(mod_obj, name, _wrap_callable(name, obj))
        elif inspect.isclass(obj) and getattr(obj, "__module__", "") == mod_name:
            for mname, mobj in list(vars(obj).items()):
                if mname.startswith("__") and mname != "__init__":
                    continue
                if inspect.isfunction(mobj):
                    full = f"{name}.{mname}"
                    try:
                        setattr(obj, mname, _wrap_callable(full, mobj))
                    except Exception:
                        pass


class _TrackerPlugin:
    def __init__(self):
        self.passed = []
        self.failed = []

    def pytest_runtest_setup(self, item):
        current_test_node[0] = item.nodeid

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed.append(report.nodeid)
            elif report.failed:
                self.failed.append(report.nodeid)
        elif report.when == "setup" and report.failed:
            self.failed.append(report.nodeid)

    def pytest_runtest_teardown(self, item, nextitem):
        current_test_node[0] = None


t_start = time.perf_counter()
target_mod = importlib.import_module(module_import)
_install_wrappers(target_mod, module_import)

# Pass 1: Baseline instrumentation pass (collect per-slot input features + caller map)
plug = _TrackerPlugin()
pytest.main(["-q", "--tb=no", "--no-header", "-p", "no:cacheprovider", test_file], plugins=[plug])
passed_set = set(plug.passed)

# Pass 2: Fast in-process Type-Aware Return-Value Perturbation Probes
return_probe_findings = []
global_phase_notes = []
probe_stats = {"attempted": 0, "nontrivial": 0, "survived": 0, "killed": 0, "skipped_trivial_or_type": 0}

if run_return_probes and passed_set:
    # Prioritize functions returning complex structured quantum types
    cand_fns = []
    for fn_name, rks in return_kinds.items():
        if fn_name.endswith(".__init__"):
            continue
        callers = sorted(fn_callers.get(fn_name, set()) & passed_set)
        if not callers:
            continue
        for rk in ("density_matrix", "square_operator", "statevector", "complex_scalar"):
            if rk in rks:
                cand_fns.append((fn_name, rk, callers[:4]))
                break

    t_probe0 = time.perf_counter()
    for fn_name, rk, callers in cand_fns[:max_probe_fns]:
        if time.perf_counter() - t_probe0 > max_probe_total_sec:
            break
        for p_name, p_desc in PROBES_BY_KIND.get(rk, []):
            if time.perf_counter() - t_probe0 > max_probe_total_sec:
                break
            probe_stats["attempted"] += 1
            active_probe[0] = (fn_name, p_name)
            probe_triggered[0] = False
            p_plug = _TrackerPlugin()
            try:
                pytest.main(
                    ["-q", "--tb=no", "--no-header", "-x", "-p", "no:cacheprovider", *callers],
                    plugins=[p_plug],
                )
            except Exception:
                active_probe[0] = None
                continue
            active_probe[0] = None
            if not probe_triggered[0]:
                probe_stats["skipped_trivial_or_type"] += 1
                continue
            probe_stats["nontrivial"] += 1
            if len(p_plug.failed) == 0 and len(p_plug.passed) > 0:
                probe_stats["survived"] += 1
                short_callers = [c.split("::")[-1] for c in callers[:3]]
                return_probe_findings.append({
                    "fn": fn_name,
                    "return_kind": rk,
                    "probe": p_name,
                    "probe_properties": p_desc,
                    "callers": short_callers,
                })
            else:
                probe_stats["killed"] += 1

        # Optional informational check for statevector global phase sensitivity
        if rk == "statevector" and (time.perf_counter() - t_probe0 <= max_probe_total_sec):
            active_probe[0] = (fn_name, "global_phase")
            probe_triggered[0] = False
            gp_plug = _TrackerPlugin()
            try:
                pytest.main(["-q", "--tb=no", "--no-header", "-x", "-p", "no:cacheprovider", *callers[:2]], plugins=[gp_plug])
            except Exception:
                pass
            active_probe[0] = None
            if probe_triggered[0] and len(gp_plug.failed) > 0:
                global_phase_notes.append(fn_name)

# Summarize slot_stats compactly
slot_summary = {}
for fn_name, slots in slot_stats.items():
    fn_out = {}
    for lbl, fts in slots.items():
        if not fts:
            continue
        kinds = sorted({f["kind"] for f in fts})
        has_mat = any(f["kind"] in ("square_operator", "density_matrix") for f in fts)
        has_dm_only = all(f["kind"] == "density_matrix" for f in fts)
        has_vec = any(f["kind"] == "statevector" for f in fts)
        fn_out[lbl] = {
            "n_obs": len(fts),
            "kinds": kinds,
            "any_imag": any(f["has_imag"] for f in fts),
            "any_entry_phase_rich": any(f["entry_phase_rich"] for f in fts),
            "any_diag_imag": any(f["diag_has_imag"] for f in fts),
            "any_non_hermitian": any(f["non_hermitian"] is True for f in fts) if has_mat else None,
            "any_non_symmetric": any(f["non_symmetric"] is True for f in fts) if has_mat else None,
            "any_non_diagonal": any(f["non_diagonal"] is True for f in fts) if (has_mat or has_vec) else None,
            "any_rel_phase": any(f["has_nontrivial_rel_phase"] is True for f in fts) if has_vec else None,
            "all_observed_density_matrix": has_dm_only and has_mat,
        }
    if fn_out:
        slot_summary[fn_name] = fn_out

payload = {
    "wall_sec": round(time.perf_counter() - t_start, 3),
    "passed_count": len(plug.passed),
    "failed_count": len(plug.failed),
    "slot_summary": slot_summary,
    "joint_stats": joint_stats,
    "circuit_stats": circuit_stats,
    "pauli_stats": {k: sorted(v) for k, v in pauli_stats.items()},
    "return_kinds": {k: sorted(v) for k, v in return_kinds.items()},
    "exc_contracts": exc_contracts,
    "return_probe_findings": return_probe_findings,
    "return_probe_stats": probe_stats,
    "global_phase_sensitive_fns": global_phase_notes,
}
print("QPROBE_V2_JSON:" + json.dumps(payload, ensure_ascii=False))
'''


def run_diag_v2_probe(
    test_code: str,
    module_import: str,
    target_python: Path,
    run_return_probes: bool = True,
    max_probe_fns: int = 14,
    max_probe_total_sec: float = 10.0,
    timeout_sec: int = 35,
) -> dict[str, Any]:
    """Run fine-grained per-slot input diagnostics + type-aware return-value perturbation probes."""
    if not test_code or not test_code.strip():
        return {"error": "empty_test_code", "wall_sec": 0.0}
    with tempfile.TemporaryDirectory(prefix="qprobe_v2_") as td:
        td_p = Path(td)
        tf = td_p / "test_diag_cand.py"
        wf = td_p / "_diag_v2_worker.py"
        tf.write_text(test_code, encoding="utf-8")
        wf.write_text(DIAG_V2_WORKER, encoding="utf-8")
        cfg = {
            "module_import": module_import,
            "test_file": str(tf),
            "run_return_probes": run_return_probes,
            "max_probe_fns": max_probe_fns,
            "max_probe_total_sec": max_probe_total_sec,
        }
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        env["MPLBACKEND"] = "Agg"
        try:
            proc = subprocess.run(
                [str(target_python), str(wf), json.dumps(cfg)],
                cwd=str(td_p),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            for ln in reversed((proc.stdout or "").splitlines()):
                if ln.startswith("QPROBE_V2_JSON:"):
                    return json.loads(ln[len("QPROBE_V2_JSON:"):])
            return {
                "error": f"no_marker_rc={proc.returncode}",
                "stderr_tail": (proc.stderr or "")[-250:],
                "wall_sec": 0.0,
            }
        except subprocess.TimeoutExpired:
            return {"error": "probe_timeout", "wall_sec": float(timeout_sec)}
        except Exception as e:
            return {"error": f"probe_exc:{e}", "wall_sec": 0.0}


def _contract_hints_for_fn(exc_list: list[dict[str, str]]) -> dict[str, bool]:
    """Conservative tentative restrictions observed from runtime exceptions (NOT formal proofs!)."""
    blob = " ".join((e.get("msg", "") + " " + e.get("exc_type", "")) for e in exc_list).lower()
    return {
        "hints_hermitian_required": any(k in blob for k in ("hermitian", "self-adjoint", "density matrix", "isherm")),
        "hints_unitary_required": any(k in blob for k in ("unitary", "isunitary")),
        "hints_psd_required": any(k in blob for k in ("positive", "psd", "semidefinite", "trace")),
    }


def select_targeted_blindspots(diag: dict[str, Any], max_items: int = 10) -> dict[str, Any]:
    """Convert raw probe output into ranked, honestly scoped blind-spot selections
    paired directly with recipe IDs ([I1..I6] x [O1..O4]) from `SHARED_QUANTUM_TOOLBOX`.

    Priority:
      P1 (Highest): Nontrivial return-value perturbation survived existing passing assertions!
      P2: Per-slot real-only input (`any_imag == False`) on quantum matrix/statevector parameter.
      P3: Entry-wise phase sparsity (`any_imag == True` yet `any_entry_phase_rich == False` or
          real diagonal on square operator — catches RX-style partial complex inputs).
      P4: Decoupled adjoint-only (`any_non_hermitian == False`) or transpose-only
          (`any_non_symmetric == False`) on square operators, respecting tentative contract hints.
      P5: Diagonal/basis-only statevectors lacking relative phase.
      P6: Joint multi-arg commutativity / 2-qubit swap symmetry / circuit gate-set / odd-Y Pauli parity.
    """
    if "error" in diag:
        return {"items": [], "counts": {}, "prompt_block": "(Diagnostic probe unavailable on current suite.)"}

    items: list[dict[str, Any]] = []
    exc_map = diag.get("exc_contracts") or {}
    rkind_map = diag.get("return_kinds") or {}

    # P1: Return-value perturbation findings (scoped strictly to output-oracle sensitivity!)
    by_fn_ret: dict[str, list[dict]] = {}
    for rf in diag.get("return_probe_findings") or []:
        by_fn_ret.setdefault(rf["fn"], []).append(rf)
    for fn, rfs in by_fn_ret.items():
        probes_s = ", ".join(f"`{r['probe']}`" for r in rfs)
        rk = rfs[0]["return_kind"]
        callers = rfs[0]["callers"]
        prop_note = rfs[0]["probe_properties"]
        recipe_o = "[O1]+[O3]" if rk in ("square_operator", "statevector", "complex_scalar") else "[O1]+[O2]"
        items.append({
            "priority": 1,
            "code": "RET_PROBE_SURVIVED",
            "fn": fn,
            "slot": "<return>",
            "recipe": recipe_o,
            "text": (
                f"[P1 OUTPUT-ORACLE GAP] `{fn}` (return type: `{rk}`): replacing its nontrivial runtime "
                f"return value with {probes_s} ({prop_note}) STILL passed caller test(s) {callers}. "
                f"Apply {recipe_o} to assert exact complex element values / phase-or-orientation equivariance "
                f"(note: this checks whether assertions detect output perturbation)."
            ),
        })

    # P2-P5: Per-slot input degeneracy heuristics (marking unverified domains honestly as `unknown`)
    slot_summary = diag.get("slot_summary") or {}
    for fn, slots in slot_summary.items():
        if fn.startswith("_") and not (fn.startswith("__") and fn.endswith("__")):
            continue
        chints = _contract_hints_for_fn(exc_map.get(fn, []))
        rks = rkind_map.get(fn, [])
        ret_is_real_scalar = ("real_scalar" in rks) and not any(
            k in rks for k in ("density_matrix", "square_operator", "statevector", "complex_scalar")
        )
        oracle_rec = "[O2]+[O1]" if ret_is_real_scalar else "[O1]+[O3]"

        for lbl, st in slots.items():
            kinds = st.get("kinds", [])
            is_dm_only = st.get("all_observed_density_matrix", False)
            is_mat = any(k in ("square_operator", "density_matrix") for k in kinds)
            is_vec = "statevector" in kinds

            # P2: Strictly real-only input on this specific argument slot
            if (is_mat or is_vec) and not st.get("any_imag", False):
                if is_vec:
                    in_rec = "[I1]"
                elif is_dm_only or chints["hints_hermitian_required"] or chints["hints_psd_required"]:
                    in_rec = "[I2]"
                elif chints["hints_unitary_required"]:
                    in_rec = "[I3]"
                else:
                    in_rec = "[I3] or [I4] (domain_status=unknown; keep valid per API contract)"
                extra_note = (
                    " (returns real scalar, so output conjugation is inapplicable — pair with local-unitary invariance [O2]!)"
                    if ret_is_real_scalar else ""
                )
                items.append({
                    "priority": 2,
                    "code": "SLOT_REAL_ONLY",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"{in_rec} + {oracle_rec}",
                    "text": (
                        f"[P2 INPUT REAL-ONLY] `{fn}` parameter `{lbl}` ({st['n_obs']} obs, kinds={kinds}) "
                        f"received ONLY purely real values. Pair {in_rec} with {oracle_rec}{extra_note}."
                    ),
                })
                continue  # Don't spam secondary slot alerts when slot is already completely real

            # P3: Entry-wise phase sparsity (e.g., RX has imag off-diag but real diagonal mat[0,0])
            if is_mat and st.get("any_imag", False) and (not st.get("any_entry_phase_rich", False)):
                if not (is_dm_only or chints["hints_hermitian_required"]):
                    items.append({
                        "priority": 3,
                        "code": "SLOT_ENTRY_PHASE_SPARSE",
                        "fn": fn,
                        "slot": lbl,
                        "recipe": f"[I3]/[I4] + {oracle_rec}",
                        "text": (
                            f"[P3 PARTIAL-COMPLEX ENTRIES] `{fn}` parameter `{lbl}` had complex entries on "
                            f"some positions, but <50% of nonzero entries were strictly complex (diag_imag={st.get('any_diag_imag')}). "
                            f"If API permits non-Hermitian matrices (domain_status=unknown), apply [I3] (Ginibre-QR unitary) or [I4] + {oracle_rec}."
                        ),
                    })

            # P4a: Decoupled adjoint-only degeneracy (M == M† on all obs)
            if is_mat and st.get("any_non_hermitian") is False:
                if is_dm_only or chints["hints_hermitian_required"]:
                    # Respect domain restriction — do NOT push invalid non-Hermitian density matrix!
                    pass
                else:
                    items.append({
                        "priority": 4,
                        "code": "SLOT_HERMITIAN_ONLY",
                        "fn": fn,
                        "slot": lbl,
                        "recipe": f"[I3]/[I4] + {oracle_rec}",
                        "text": (
                            f"[P4 HERMITIAN-ONLY] `{fn}` parameter `{lbl}` only received Hermitian matrices (M == M†; "
                            f"domain_status=unknown). If API permits non-Hermitian inputs (e.g., general unitaries/operators), "
                            f"exercise [I3] or [I4] + {oracle_rec}."
                        ),
                    })

            # P4b: Decoupled transpose-only degeneracy (M == M^T on all obs)
            if is_mat and st.get("any_non_symmetric") is False:
                items.append({
                    "priority": 4,
                    "code": "SLOT_SYMMETRIC_ONLY",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"[I2]/[I3] + {oracle_rec}",
                    "text": (
                        f"[P4 SYMMETRIC-ONLY] `{fn}` parameter `{lbl}` only received symmetric matrices (M == M^T). "
                        f"Apply [I2] (complex Hermitian) or [I3] (generic unitary) + {oracle_rec}."
                    ),
                })

            # P5: Diagonal or trivial-phase statevector
            if is_vec and st.get("any_rel_phase") is False:
                items.append({
                    "priority": 5,
                    "code": "SLOT_TRIVIAL_REL_PHASE",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"[I1] + {oracle_rec}",
                    "text": (
                        f"[P5 RELATIVE-PHASE GAP] `{fn}` parameter `{lbl}` lacked statevectors with nontrivial "
                        f"relative phase (delta_phi not in {{0, pi}}). Apply [I1] + {oracle_rec}."
                    ),
                })
            elif is_mat and st.get("any_non_diagonal") is False:
                items.append({
                    "priority": 5,
                    "code": "SLOT_DIAGONAL_ONLY",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"[I2]/[I3] + {oracle_rec}",
                    "text": (
                        f"[P5 DIAGONAL-ONLY] `{fn}` parameter `{lbl}` only received diagonal matrices. "
                        f"Apply [I2] or [I3] + {oracle_rec}."
                    ),
                })

    # P6: Joint multi-arg, multi-qubit swap, circuit gate-set, and Pauli odd-Y parity
    for fn, js in (diag.get("joint_stats") or {}).items():
        if js.get("pairs_seen", 0) > 0 and not js.get("non_commuting_seen", False):
            items.append({
                "priority": 6,
                "code": "JOINT_COMMUTING_ONLY",
                "fn": fn,
                "slot": "<joint:pair>",
                "recipe": "[I5] + [O1]/[O4]",
                "text": (
                    f"[P6 JOINT COMMUTING PAIR] `{fn}` (joint multi-argument property across {js['pairs_seen']} calls) "
                    f"only saw commuting operator pairs (AB == BA). Apply [I5] + [O1]/[O4]."
                ),
            })
        if js.get("swap_checked", 0) > 0 and not js.get("swap_asym_seen", False):
            items.append({
                "priority": 6,
                "code": "JOINT_QUBIT_SWAP_SYMMETRIC",
                "fn": fn,
                "slot": "<joint:2q>",
                "recipe": "[I5] + [O1]",
                "text": (
                    f"[P6 JOINT 2Q-SWAP SYMMETRIC] `{fn}` 2-qubit inputs were all invariant under swapping "
                    f"qubit 0 and qubit 1. Apply [I5] asymmetric 2-qubit input + [O1]."
                ),
            })

    for fn, cs in (diag.get("circuit_stats") or {}).items():
        if cs.get("calls", 0) > 0 and not cs.get("complex_or_nonclifford_seen", False):
            items.append({
                "priority": 6,
                "code": "CIRCUIT_REAL_CLIFFORD_ONLY",
                "fn": fn,
                "slot": "<circuit>",
                "recipe": "[I6] + [O1]/[O3]",
                "text": (
                    f"[P6 CIRCUIT GATE-SET GAP] `{fn}` only received real/Clifford circuits. "
                    f"Apply [I6] (complex-phase / non-Clifford / asymmetric 2q gates) + [O1]/[O3]."
                ),
            })

    for fn, yps in (diag.get("pauli_stats") or {}).items():
        if "even" in yps and "odd" not in yps:
            items.append({
                "priority": 6,
                "code": "PAULI_EVEN_Y_ONLY",
                "fn": fn,
                "slot": "<pauli>",
                "recipe": "[I6] + [O1]",
                "text": (
                    f"[P6 PAULI Y-PARITY GAP] `{fn}` only received Pauli strings with an EVEN number of Y factors "
                    f"(where (-1j)**k == (+1j)**k). Apply [I6] with an ODD number of Y factors + [O1]."
                ),
            })

    # Sort deterministically: public APIs before private `_helper` methods, then priority asc
    def _is_private_fn(name: str) -> int:
        tail = name.split(".")[-1]
        return 1 if (tail.startswith("_") and not (tail.startswith("__") and tail.endswith("__"))) else 0

    items.sort(key=lambda x: (_is_private_fn(x["fn"]), x["priority"], x["fn"], x["slot"], x["code"]))

    # Diversify across functions so one function doesn't consume all slots
    selected: list[dict[str, Any]] = []
    fn_quota: dict[str, int] = {}
    for it in items:
        if len(selected) >= max_items:
            break
        cnt = fn_quota.get(it["fn"], 0)
        if cnt >= 2 and len(items) > max_items:
            continue
        selected.append(it)
        fn_quota[it["fn"]] = cnt + 1

    counts: dict[str, int] = {}
    for it in items:
        counts[it["code"]] = counts.get(it["code"], 0) + 1

    if selected:
        lines = [
            f"Targeted Diagnostic Blind Spots (selected top {len(selected)} of {len(items)} total heuristic findings; "
            f"probe stats: {diag.get('return_probe_stats', {})}):"
        ]
        for idx, it in enumerate(selected, 1):
            lines.append(f"{idx}. {it['text']}")
        gp_fns = diag.get("global_phase_sensitive_fns") or []
        if gp_fns:
            lines.append(
                f"Informational note: statevector tests for {gp_fns[:4]} failed under global-phase scaling "
                f"(keep exact phase checks only when the API specifies a canonical global phase)."
            )
        prompt_block = "\n".join(lines)
    else:
        prompt_block = (
            "No high-priority input-degeneracy or output-perturbation blind spots were detected on observed calls. "
            "Focus your budget on [O4] differential cross-path checks, edge-case boundaries, and any rarely-called public functions."
        )

    return {
        "total_findings": len(items),
        "selected_count": len(selected),
        "counts": counts,
        "selected": selected,
        "prompt_block": prompt_block,
    }
