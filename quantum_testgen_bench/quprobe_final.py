r"""QuProbe Final (v4.1): Full-Stack Three-Stage Runtime Quantum Test Strengthening Engine.

Addresses ALL THREE empirical failure modes from Experiment 1 across the FULL quantum software stack
(matrices, states, channels, time-dependent solvers, AND quantum circuits / transpiler passes):

  - Stage 1 (Public-API-Scoped Polymorphic Input Degeneracy Profiling):
      Decouples real-only, entry-phase-sparse, Hermitian-only, symmetric-only, diagonal/trivial-phase,
      commuting-pair, 2q-swap-symmetric, Clifford-only, and even-Y Pauli blind spots with exact
      runtime wrapper types (`observed_types`).
      * Physically-Grounded Domain Escalation:
          - Density matrices, observed Hermitian/PSD contracts, and physically Hermitian slots
            (`H`, `rho`, `obs`, `a_op`, ...) escalate safely via complex Hermitian (`[I2]`).
          - General operator / gate slots (`oper`, `target`, `U`, `A`, `B`, ...) escalate directly
            to Generic Complex Unitary (`[I3]`, Ginibre-QR), simultaneously breaking real, Hermitian
            (`M != M†`), symmetric, and diagonal symmetries in one valid quantum operator!
  - Stage 2 (Full-Stack Container- & Circuit-Aware Structure-Preserving Output Perturbation Probing):
      Applies invariant-preserving perturbations across:
        * Quantum arrays/objects (`DensityMatrix`, `Statevector`, `Qobj`, `QobjEvo`, `qutip.core.data`,
          `ndarray`, `complex`/`float` scalars) AND recursive containers (`tuple`, `list`, `dict`,
          `Result.states`) AND 1D real return vectors (`nd_array` `scale_1p17`).
        * Quantum circuits (`qiskit.QuantumCircuit`, `cirq.Circuit`, `pennylane.QuantumTape`):
          `circuit_inverse` (preserves `num_qubits`, `depth`, `size`, gate counts, flips $U \to U^\dagger$)
          and `circuit_global_phase` (preserves all syntactic/measurement-probability properties, shifts
          $U \to e^{i\theta}U$), catching syntactic-only transpiler tests!
  - Stage 3 (De-Degenerate-First Perturbation-Witness Coordinate Unmasking):
      Extracts exact top-k coordinates maximizing `|y[idx] - tau(y)[idx]|` (including `Operator(qc).data`
      for small `<= 3`-qubit circuits!) while NEVER locking in degenerate real outputs on functions that
      still suffer `SLOT_REAL_ONLY` input degeneracy (coupled `[P1+P2]` de-degenerate-first sequencing).
  - Strict Shared Resource Pool Parity:
      Imports `SHARED_QUANTUM_TOOLBOX` verbatim from `quprobe_diag_v2.py` (exact SHA-256 match).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from quprobe_diag_v2 import SHARED_QUANTUM_TOOLBOX

REAL_1D_PARAM_NAMES = frozenset({
    "eigenvalues", "eigvals", "evals", "eigs", "singvals", "svals",
    "tlist", "times", "time", "t", "ts", "dt",
    "angles", "angle", "theta", "thetas", "phi", "phis", "lam", "lams",
    "gamma", "gammas", "beta", "betas", "alpha", "alphas",
    "params", "parameters", "parameter_values", "weights", "probs", "probabilities",
    "frequencies", "freqs", "omegas", "omega", "wlist", "energies", "energy",
    "dims", "shape", "axes", "qubits", "wires", "indices", "idx", "order",
    "atol", "rtol", "tol", "eps", "seed", "shots", "steps", "nsteps",
    "levels", "cutoff", "cutoffs", "exponents", "rates", "x", "xs", "grid",
})

INT_TOPOLOGY_PARAM_NAMES = frozenset({
    "cnots", "edges", "layout", "coupling_map", "pairs", "connections",
    "qubits", "qargs", "cargs", "wires", "indices", "dims", "shape", "perm", "permutation",
})

HERMITIAN_FIRST_PARAM_NAMES = frozenset({
    "h", "h0", "h_sys", "hamiltonian", "ham",
    "rho", "rho0", "sigma", "dm", "density_matrix",
    "obs", "observable", "observables", "e_ops", "e_op",
    "a_op", "b_op", "a_ops", "b_ops", "herm",
})


def is_private_callable(fn_name: str) -> bool:
    for part in str(fn_name).split("."):
        if part.startswith("_") and not (part.startswith("__") and part.endswith("__")):
            return True
    return False


DIAG_FINAL_WORKER = r'''
import copy, functools, importlib, inspect, json, math, sys, time
import numpy as np
import pytest

cfg = json.loads(sys.argv[1])
module_import = cfg["module_import"]
test_file = cfg["test_file"]
run_return_probes = bool(cfg.get("run_return_probes", True))
max_probe_fns = int(cfg.get("max_probe_fns", 16))
max_probe_total_sec = float(cfg.get("max_probe_total_sec", 12.0))
target_fns_filter = set(cfg.get("target_fns") or [])

REAL_CLIFFORD_GATES = {
    "h", "x", "z", "cx", "cnot", "cz", "swap", "id", "i", "ry", "barrier",
    "measure", "reset", "ccx", "toffoli", "paulix", "pauliz", "hadamard",
    "identity", "cswap", "fredkin",
}

REAL_1D_PARAM_NAMES = {
    "eigenvalues", "eigvals", "evals", "eigs", "singvals", "svals",
    "tlist", "times", "time", "t", "ts", "dt",
    "angles", "angle", "theta", "thetas", "phi", "phis", "lam", "lams",
    "gamma", "gammas", "beta", "betas", "alpha", "alphas",
    "params", "parameters", "parameter_values", "weights", "probs", "probabilities",
    "frequencies", "freqs", "omegas", "omega", "wlist", "energies", "energy",
    "dims", "shape", "axes", "qubits", "wires", "indices", "idx", "order",
    "atol", "rtol", "tol", "eps", "seed", "shots", "steps", "nsteps",
    "levels", "cutoff", "cutoffs", "exponents", "rates", "x", "xs", "grid",
}

INT_TOPOLOGY_PARAM_NAMES = {
    "cnots", "edges", "layout", "coupling_map", "pairs", "connections",
    "qubits", "qargs", "cargs", "wires", "indices", "dims", "shape", "perm", "permutation",
}


def _is_private_name(fn_name):
    for part in str(fn_name).split("."):
        if part.startswith("_") and not (part.startswith("__") and part.endswith("__")):
            return True
    return False


def _qual_type_name(v):
    t = type(v)
    mod = getattr(t, "__module__", "") or ""
    nm = t.__name__
    if mod in ("builtins", ""):
        return nm
    return f"{mod}.{nm}"


def _fmt_num(val):
    if isinstance(val, (complex, np.complexfloating)):
        re = float(val.real)
        im = float(val.imag)
        if abs(im) <= 1e-12 * max(abs(re), 1.0):
            return f"{re:.10g}"
        sign = "+" if im >= 0 else "-"
        return f"({re:.10g}{sign}{abs(im):.10g}j)"
    return f"{float(val):.10g}"


def _is_qobjevo(v):
    return (
        type(v).__name__ == "QobjEvo"
        and callable(v)
        and hasattr(v, "conj")
        and hasattr(v, "trans")
        and hasattr(v, "dag")
    )


def _is_circuit_obj(v):
    tname = type(v).__name__
    mod = getattr(type(v), "__module__", "") or ""
    if tname == "QuantumCircuit" and "qiskit" in mod and hasattr(v, "num_qubits"):
        return "qiskit_circuit"
    if tname == "Circuit" and "cirq" in mod and hasattr(v, "all_qubits"):
        return "cirq_circuit"
    if "pennylane" in mod and (tname in ("QuantumTape", "QuantumScript") or (hasattr(v, "operations") and hasattr(v, "wires"))):
        return "pl_tape"
    return None


def _is_monotonic_real_grid(arr):
    if arr.ndim != 1 or arr.size < 3 or np.iscomplexobj(arr):
        return False
    try:
        r = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(r)):
            return False
        diffs = np.diff(r)
        return bool(np.all(diffs >= -1e-12) or np.all(diffs <= 1e-12))
    except Exception:
        return False


def _classify_and_extract(v, slot_hint=""):
    tname = type(v).__name__
    qtype_name = _qual_type_name(v)
    mod = getattr(type(v), "__module__", "") or ""

    if v is None or isinstance(v, (bool, str, bytes)):
        return "other", None, {"type": qtype_name}
    if isinstance(v, (int, np.integer)):
        return "real_scalar", np.array(float(v)), {"type": qtype_name, "access": ""}
    if isinstance(v, (float, np.floating)):
        return "real_scalar", np.array(float(v)), {"type": qtype_name, "access": ""}
    if isinstance(v, (complex, np.complexfloating)):
        return "complex_scalar", np.array(complex(v)), {"type": qtype_name, "access": ""}

    if _is_qobjevo(v):
        sample_arr = None
        try:
            q0 = v(0.0)
            if hasattr(q0, "full"):
                sh = getattr(q0, "shape", (0, 0))
                if sh[0] * sh[1] <= 4096:
                    sample_arr = np.asarray(q0.full())
        except Exception:
            try:
                q0 = v(0.17)
                if hasattr(q0, "full"):
                    sh = getattr(q0, "shape", (0, 0))
                    if sh[0] * sh[1] <= 4096:
                        sample_arr = np.asarray(q0.full())
            except Exception:
                pass
        return "qobjevo", sample_arr, {"type": qtype_name, "wrapper": "qobjevo", "access": "(0.0).full()"}

    if tname in ("Pauli", "SparsePauliOp", "PauliList", "PauliString", "DensePauliString", "PauliWord"):
        try:
            s = str(v)
        except Exception:
            s = ""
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
        return "pauli", None, {"type": qtype_name, "y_parities": sorted(y_parities)}

    ckind = _is_circuit_obj(v)
    if ckind == "qiskit_circuit" and hasattr(v, "count_ops"):
        ops = {str(k).lower() for k in v.count_ops().keys()}
        non_real = sorted(ops - REAL_CLIFFORD_GATES)
        return "circuit", None, {
            "type": qtype_name, "ckind": ckind,
            "n_qubits": int(getattr(v, "num_qubits", 0)),
            "has_complex_or_nonclifford_gate": len(non_real) > 0,
            "ops_sample": sorted(ops)[:8],
        }
    if ckind == "pl_tape":
        ops = {str(getattr(o, "name", type(o).__name__)).lower() for o in (getattr(v, "operations", []) or [])}
        non_real = sorted(ops - REAL_CLIFFORD_GATES)
        w = getattr(v, "wires", None)
        return "circuit", None, {
            "type": qtype_name, "ckind": ckind,
            "n_qubits": len(w) if w is not None else 0,
            "has_complex_or_nonclifford_gate": len(non_real) > 0,
            "ops_sample": sorted(ops)[:8],
        }
    if ckind == "cirq_circuit" and hasattr(v, "all_operations"):
        ops = {str(type(getattr(o, "gate", o)).__name__).lower() for o in list(v.all_operations())[:30]}
        has_complex = any(k not in ("hpowgate", "xpowgate", "zpowgate", "cxpowgate", "czpowgate", "swappowgate", "measurementgate", "identitygate") for k in ops)
        return "circuit", None, {
            "type": qtype_name, "ckind": ckind,
            "n_qubits": len(v.all_qubits()),
            "has_complex_or_nonclifford_gate": has_complex,
            "ops_sample": sorted(ops)[:8],
        }

    arr = None
    is_dm_hint = False
    is_ket_hint = False
    wrapper_kind = "raw"
    access_suffix = ""

    if tname == "Qobj" and hasattr(v, "full"):
        try:
            shape = getattr(v, "shape", (0, 0))
            if shape[0] * shape[1] <= 4096:
                arr = np.asarray(v.full())
                qtype = getattr(v, "type", "")
                if qtype in ("ket", "bra"):
                    is_ket_hint = True
                wrapper_kind = "qobj"
                access_suffix = ".full()"
        except Exception:
            pass
    elif "qutip.core.data" in mod and hasattr(v, "to_array"):
        try:
            shape = getattr(v, "shape", (0, 0))
            if shape[0] * shape[1] <= 4096:
                arr = np.asarray(v.to_array())
                if arr.ndim == 2 and (arr.shape[0] == 1 or arr.shape[1] == 1) and max(arr.shape) >= 2:
                    is_ket_hint = True
                wrapper_kind = "qutip_data"
                access_suffix = ".to_array()"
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
                access_suffix = ".data"
        except Exception:
            pass
    elif "pennylane" in mod:
        wires = getattr(v, "wires", None)
        nw = len(wires) if wires is not None else 0
        if 0 < nw <= 4 and hasattr(v, "matrix"):
            try:
                arr = np.asarray(v.matrix())
                wrapper_kind = "pl_op"
                access_suffix = ".matrix()"
            except Exception:
                pass
    elif "cirq" in mod:
        try:
            import cirq as _c
            if hasattr(_c, "num_qubits") and 0 < _c.num_qubits(v) <= 4 and _c.has_unitary(v):
                arr = np.asarray(_c.unitary(v))
                wrapper_kind = "cirq_op"
                access_suffix = " (cirq.unitary)"
        except Exception:
            pass
    elif isinstance(v, np.ndarray) and 0 < v.size <= 4096 and np.issubdtype(v.dtype, np.number):
        arr = v
        wrapper_kind = "ndarray"
        access_suffix = ""

    if arr is None or arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
        return "other", None, {"type": qtype_name}

    sl = (slot_hint or "").strip().lower()
    if wrapper_kind == "ndarray" and np.issubdtype(arr.dtype, np.integer) and sl in INT_TOPOLOGY_PARAM_NAMES:
        return "real_1d_param", arr, {"type": qtype_name, "wrapper": wrapper_kind, "access": access_suffix}

    if is_ket_hint:
        return "statevector", arr, {"type": qtype_name, "wrapper": wrapper_kind, "access": access_suffix}

    if arr.ndim == 1:
        if not np.iscomplexobj(arr):
            if sl in REAL_1D_PARAM_NAMES:
                return "real_1d_param", arr, {"type": qtype_name, "wrapper": wrapper_kind, "access": access_suffix}
            norm_1d = float(np.linalg.norm(arr))
            if abs(norm_1d - 1.0) > 1e-2 or _is_monotonic_real_grid(arr):
                return "real_1d_param", arr, {"type": qtype_name, "wrapper": wrapper_kind, "access": access_suffix}
        return "statevector", arr, {"type": qtype_name, "wrapper": wrapper_kind, "access": access_suffix}

    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] >= 2:
        norm_v = float(np.linalg.norm(arr))
        is_herm = norm_v > 0 and float(np.linalg.norm(arr - arr.conj().T)) <= 1e-6 * max(norm_v, 1.0)
        tr = complex(np.trace(arr))
        is_unit_tr = abs(tr.real - 1.0) < 1e-3 and abs(tr.imag) < 1e-5
        if is_dm_hint:
            return "density_matrix", arr, {"type": qtype_name, "wrapper": wrapper_kind, "access": access_suffix}
        if is_herm and is_unit_tr and arr.shape[0] <= 16:
            try:
                eigs = np.linalg.eigvalsh(0.5 * (arr + arr.conj().T))
                if float(np.min(eigs)) >= -1e-6:
                    return "density_matrix", arr, {"type": qtype_name, "wrapper": wrapper_kind, "access": access_suffix}
            except Exception:
                pass
        return "square_operator", arr, {"type": qtype_name, "wrapper": wrapper_kind, "access": access_suffix}

    return "nd_array", arr, {"type": qtype_name, "wrapper": wrapper_kind, "access": access_suffix}


SWAP_2Q = np.array([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
], dtype=complex)


def _array_features(kind, arr, type_qual=""):
    arr_c = np.asarray(arr, dtype=complex)
    norm_v = float(np.linalg.norm(arr_c))
    scale = max(norm_v, 1.0)
    feat = {
        "kind": kind,
        "type_qual": type_qual,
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
            phases = np.angle(nz_v / nz_v[0])
            sin_rel = float(np.max(np.abs(np.sin(phases))))
            feat["has_nontrivial_rel_phase"] = sin_rel > 1e-4
        else:
            feat["has_nontrivial_rel_phase"] = False
        if vec.size == 4:
            feat["qubit_swap_asymmetric"] = float(np.linalg.norm(vec - SWAP_2Q @ vec)) > 1e-6 * scale

    elif kind in ("square_operator", "density_matrix", "qobjevo"):
        if arr_c.ndim == 2 and arr_c.shape[0] == arr_c.shape[1]:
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


def _inspect_slot_values(val, slot_hint="", max_elems=4):
    items = []
    if isinstance(val, (list, tuple)):
        for elem in val[:max_elems]:
            if isinstance(elem, (list, tuple)):
                for sub in elem[:2]:
                    k, a, ex = _classify_and_extract(sub, slot_hint=slot_hint)
                    if k != "other":
                        items.append((k, a, ex))
            else:
                k, a, ex = _classify_and_extract(elem, slot_hint=slot_hint)
                if k != "other":
                    items.append((k, a, ex))
    else:
        k, a, ex = _classify_and_extract(val, slot_hint=slot_hint)
        if k != "other":
            items.append((k, a, ex))
    return items


def _rebuild_object(orig, new_arr):
    tname = type(orig).__name__
    mod = getattr(type(orig), "__module__", "") or ""
    if isinstance(orig, np.ndarray):
        return new_arr.astype(orig.dtype, copy=False) if np.iscomplexobj(orig) or not np.iscomplexobj(new_arr) else new_arr
    if tname == "Qobj" and hasattr(orig, "dims"):
        from qutip import Qobj
        return Qobj(new_arr, dims=orig.dims)
    if "qutip.core.data" in mod and hasattr(orig, "to_array"):
        try:
            from qutip.core import data as _qdata
            return _qdata.to(type(orig), _qdata.create(new_arr))
        except Exception:
            try:
                from qutip.core import data as _qdata
                return _qdata.create(new_arr)
            except Exception:
                return None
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
    if isinstance(orig, (float, np.floating)):
        return type(orig)(float(new_arr.item()))
    return None


def _rel_phase_diag(d):
    angles = [0.0] + [0.73 * k + 0.31 for k in range(1, d)]
    return np.diag(np.exp(1j * np.array(angles)))


def _extract_witness_payload(orig_arr, pert_arr, access_expr, max_coords=3):
    a0 = np.asarray(orig_arr)
    a1 = np.asarray(pert_arr)
    out = {
        "access": access_expr,
        "shape": list(a0.shape),
        "fro_norm": round(float(np.linalg.norm(a0)), 8),
        "max_imag": round(float(np.max(np.abs(a0.imag))), 8) if np.iscomplexobj(a0) else 0.0,
        "witness_coords": [],
    }
    if a0.ndim == 2 and a0.shape[0] == a0.shape[1]:
        out["trace"] = _fmt_num(np.trace(a0))
    if a0.ndim == 0:
        d = abs(complex(a1.item()) - complex(a0.item()))
        out["witness_coords"].append({
            "coord": "scalar",
            "orig": _fmt_num(a0.item()),
            "pert": _fmt_num(a1.item()),
            "delta": round(float(d), 6),
        })
        return out
    diff = np.abs(a1.astype(complex) - a0.astype(complex))
    flat_idx = np.argsort(-diff.ravel())
    picked = []
    for fi in flat_idx:
        dval = float(diff.ravel()[fi])
        if dval <= 1e-7:
            break
        coord = [int(c) for c in np.unravel_index(int(fi), a0.shape)]
        picked.append({
            "coord": coord,
            "orig": _fmt_num(a0[tuple(coord)]),
            "pert": _fmt_num(a1[tuple(coord)]),
            "delta": round(dval, 6),
        })
        if len(picked) >= max_coords:
            break
    out["witness_coords"] = picked
    return out


def _perturb_circuit_obj(orig, probe_name, access_prefix="res"):
    """Full-stack structure-preserving circuit perturbation (Qiskit / Cirq / PennyLane)."""
    ckind = _is_circuit_obj(orig)
    if not ckind:
        return orig, False, "not_circuit", None
    try:
        if ckind == "qiskit_circuit":
            nq = int(getattr(orig, "num_qubits", 0))
            if nq <= 0 or nq > 4:
                return orig, False, "circuit_too_wide", None
            if probe_name == "circuit_inverse":
                pert = orig.inverse()
            elif probe_name == "circuit_global_phase":
                pert = orig.copy()
                pert.global_phase = (float(orig.global_phase) + 0.73) % (2.0 * math.pi)
            else:
                return orig, False, "inapplicable_circuit_probe", None
            if nq <= 3:
                try:
                    from qiskit.quantum_info import Operator
                    u0 = np.asarray(Operator(orig).data, dtype=complex)
                    u1 = np.asarray(Operator(pert).data, dtype=complex)
                    norm_v = float(np.linalg.norm(u0))
                    if norm_v <= 1e-12 or float(np.linalg.norm(u1 - u0)) <= 1e-6 * max(norm_v, 1.0):
                        return orig, False, "trivial_circuit_fixed_point", None
                    w = _extract_witness_payload(u0, u1, f"Operator({access_prefix}).data")
                    return pert, True, f"applied_{ckind}", w
                except Exception:
                    # Non-unitary circuit (e.g. contains measurements); check structural diff for inverse only
                    if probe_name == "circuit_inverse" and str(orig) != str(pert):
                        return pert, True, f"applied_{ckind}_nonunitary", None
                    return orig, False, "circuit_operator_err", None
            return orig, False, "circuit_gt3q", None

        elif ckind == "cirq_circuit":
            qs = sorted(orig.all_qubits())
            if len(qs) <= 0 or len(qs) > 3:
                return orig, False, "circuit_too_wide", None
            if probe_name != "circuit_inverse":
                return orig, False, "inapplicable_cirq_probe", None
            import cirq as _c
            pert = _c.inverse(orig)
            u0 = np.asarray(_c.unitary(orig), dtype=complex)
            u1 = np.asarray(_c.unitary(pert), dtype=complex)
            norm_v = float(np.linalg.norm(u0))
            if norm_v <= 1e-12 or float(np.linalg.norm(u1 - u0)) <= 1e-6 * max(norm_v, 1.0):
                return orig, False, "trivial_circuit_fixed_point", None
            w = _extract_witness_payload(u0, u1, f"cirq.unitary({access_prefix})")
            return pert, True, f"applied_{ckind}", w

        elif ckind == "pl_tape":
            ws = getattr(orig, "wires", None)
            nw = len(ws) if ws is not None else 0
            if nw <= 0 or nw > 3 or not hasattr(orig, "adjoint"):
                return orig, False, "circuit_too_wide_or_no_adj", None
            if probe_name != "circuit_inverse":
                return orig, False, "inapplicable_pl_probe", None
            import pennylane as _qml
            pert = orig.adjoint()
            u0 = np.asarray(_qml.matrix(orig, wire_order=ws), dtype=complex)
            u1 = np.asarray(_qml.matrix(pert, wire_order=ws), dtype=complex)
            norm_v = float(np.linalg.norm(u0))
            if norm_v <= 1e-12 or float(np.linalg.norm(u1 - u0)) <= 1e-6 * max(norm_v, 1.0):
                return orig, False, "trivial_circuit_fixed_point", None
            w = _extract_witness_payload(u0, u1, f"qml.matrix({access_prefix})")
            return pert, True, f"applied_{ckind}", w
    except Exception:
        return orig, False, "circuit_perturb_err", None
    return orig, False, "unsupported_circuit", None


def _perturb_qobjevo(orig, probe_name, access_prefix="res"):
    try:
        if probe_name == "conj":
            pert = orig.conj()
        elif probe_name == "transpose":
            pert = orig.trans()
        elif probe_name == "adjoint":
            pert = orig.dag()
        else:
            return orig, False, "inapplicable_qobjevo", None
        t_eval = 0.0
        try:
            a0 = np.asarray(orig(0.0).full(), dtype=complex)
            a1 = np.asarray(pert(0.0).full(), dtype=complex)
        except Exception:
            t_eval = 0.17
            a0 = np.asarray(orig(0.17).full(), dtype=complex)
            a1 = np.asarray(pert(0.17).full(), dtype=complex)
        norm_v = float(np.linalg.norm(a0))
        if norm_v <= 1e-12:
            return orig, False, "zero_norm", None
        if float(np.linalg.norm(a1 - a0)) <= 1e-6 * max(norm_v, 1.0):
            return orig, False, "trivial_fixed_point", None
        w = _extract_witness_payload(a0, a1, f"{access_prefix}({t_eval}).full()")
        return pert, True, "applied_qobjevo", w
    except Exception:
        return orig, False, "qobjevo_err", None


def _apply_leaf_perturbation(orig, probe_name, access_prefix="res"):
    if _is_qobjevo(orig):
        return _perturb_qobjevo(orig, probe_name, access_prefix=access_prefix)
    if _is_circuit_obj(orig):
        return _perturb_circuit_obj(orig, probe_name, access_prefix=access_prefix)

    kind, arr, ex = _classify_and_extract(orig)
    if arr is None:
        return orig, False, "non_numeric", None
    acc_expr = f"{access_prefix}{ex.get('access', '')}"

    if kind == "real_scalar":
        if probe_name != "quant_perturb":
            return orig, False, "inapplicable_real_scalar", None
        if isinstance(orig, (int, np.integer)):
            return orig, False, "skip_int_scalar", None
        y = float(orig)
        if not math.isfinite(y):
            return orig, False, "non_finite", None
        if 0.0 <= y <= 1.0:
            y_pert = 0.73 if abs(y - 0.5) < 0.08 else (0.5 * y + 0.25)
        elif abs(y) <= 1e-6:
            y_pert = 0.13
        else:
            y_pert = y * 1.17
        if abs(y_pert - y) <= 1e-6 * max(abs(y), 1.0):
            return orig, False, "trivial_scalar", None
        w = _extract_witness_payload(np.array(y), np.array(y_pert), acc_expr)
        return type(orig)(y_pert), True, "applied_real_scalar", w

    if kind in ("nd_array", "real_1d_param"):
        arr_c = np.asarray(arr)
        norm_v = float(np.linalg.norm(arr_c))
        if not np.all(np.isfinite(arr_c)):
            return orig, False, "non_finite", None
        if probe_name == "conj" and np.iscomplexobj(arr_c):
            new_arr = arr_c.conj()
        elif probe_name == "scale_1p17":
            new_arr = (arr_c * 1.17) if norm_v > 1e-6 else (arr_c + 0.13)
        else:
            return orig, False, f"inapplicable_for_{kind}", None
        diff = float(np.linalg.norm(new_arr - arr_c))
        if diff <= 1e-6 * max(norm_v, 1.0):
            return orig, False, "trivial_fixed_point", None
        rebuilt = _rebuild_object(orig, new_arr)
        if rebuilt is None:
            return orig, False, "rebuild_unsupported", None
        w = _extract_witness_payload(arr_c, new_arr, acc_expr)
        return rebuilt, True, f"applied_{kind}", w

    arr_c = np.asarray(arr, dtype=complex)
    norm_v = float(np.linalg.norm(arr_c))
    if norm_v <= 1e-12:
        return orig, False, "zero_norm", None

    new_arr = None
    if kind == "density_matrix":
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
            return orig, False, "inapplicable_for_density_matrix", None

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
            return orig, False, "inapplicable", None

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
            return orig, False, "inapplicable", None

    elif kind == "complex_scalar":
        if probe_name == "conj":
            new_arr = arr_c.conj()
        elif probe_name == "neg":
            new_arr = -arr_c
        else:
            return orig, False, "inapplicable", None
    else:
        return orig, False, f"inapplicable_for_{kind}", None

    if new_arr is None:
        return orig, False, "none", None

    diff = float(np.linalg.norm(new_arr - arr_c))
    if diff <= 1e-6 * max(norm_v, 1.0):
        return orig, False, "trivial_fixed_point", None

    rebuilt = _rebuild_object(orig, new_arr)
    if rebuilt is None:
        return orig, False, "rebuild_unsupported", None
    w = _extract_witness_payload(arr_c, new_arr, acc_expr)
    return rebuilt, True, "applied", w


def _apply_return_perturbation(orig, probe_name):
    pert, ok, note, w = _apply_leaf_perturbation(orig, probe_name, access_prefix="res")
    if ok:
        return pert, True, note, w

    if isinstance(orig, (tuple, list)) and len(orig) > 0:
        elems = list(orig)
        for i in range(min(len(elems), 4)):
            p_el, ok_el, n_el, w_el = _apply_leaf_perturbation(elems[i], probe_name, access_prefix=f"res[{i}]")
            if ok_el:
                elems[i] = p_el
                out_c = tuple(elems) if isinstance(orig, tuple) else elems
                return out_c, True, f"container_seq[{i}]:{n_el}", w_el
        return orig, False, "container_seq_no_target", None

    if isinstance(orig, dict) and len(orig) > 0:
        for k in list(orig.keys())[:6]:
            p_v, ok_v, n_v, w_v = _apply_leaf_perturbation(orig[k], probe_name, access_prefix=f"res[{k!r}]")
            if ok_v:
                out_d = dict(orig)
                out_d[k] = p_v
                return out_d, True, f"container_dict[{k}]:{n_v}", w_v
        return orig, False, "container_dict_no_target", None

    if hasattr(orig, "states") and isinstance(getattr(orig, "states", None), list) and len(orig.states) > 0:
        p_st, ok_st, n_st, w_st = _apply_leaf_perturbation(orig.states[-1], probe_name, access_prefix="res.states[-1]")
        if ok_st:
            try:
                out_r = copy.copy(orig)
                new_states = list(orig.states)
                new_states[-1] = p_st
                out_r.states = new_states
                if hasattr(out_r, "final_state") and out_r.final_state is not None:
                    out_r.final_state = p_st
                return out_r, True, f"result_states:{n_st}", w_st
            except Exception:
                pass

    return orig, False, note, None


def _normalize_ret_kind(k, obj):
    if k == "circuit":
        return "circuit_ret"
    if k == "real_1d_param":
        return "nd_array"
    if k == "real_scalar" and isinstance(obj, (int, np.integer)):
        return None
    if k in ("density_matrix", "square_operator", "statevector", "qobjevo", "complex_scalar", "real_scalar", "nd_array"):
        return k
    return None


def _classify_return_structure(ret):
    rk, _, _ = _classify_and_extract(ret)
    nk = _normalize_ret_kind(rk, ret)
    if nk:
        return [nk]
    found = []
    if isinstance(ret, (tuple, list)):
        for el in ret[:4]:
            ek, _, _ = _classify_and_extract(el)
            nek = _normalize_ret_kind(ek, el)
            if nek:
                found.append(nek)
    elif isinstance(ret, dict):
        for v in list(ret.values())[:6]:
            ek, _, _ = _classify_and_extract(v)
            nek = _normalize_ret_kind(ek, v)
            if nek:
                found.append(nek)
    elif hasattr(ret, "states") and isinstance(getattr(ret, "states", None), list) and len(ret.states) > 0:
        ek, _, _ = _classify_and_extract(ret.states[-1])
        nek = _normalize_ret_kind(ek, ret.states[-1])
        if nek in ("density_matrix", "square_operator", "statevector"):
            found.append(nek)
    return found


PROBES_BY_KIND = {
    "density_matrix": [
        ("conj", "involution; preserves Hermiticity, Tr=1, PSD, purity"),
        ("transpose", "involution; preserves Hermiticity, Tr=1, PSD, spectrum, purity"),
        ("swap_2q", "involution; preserves Hermiticity, Tr=1, PSD, spectrum, purity"),
        ("rel_phase_sim", "unitary similarity; preserves Tr=1, spectrum, purity, alters off-diag phases"),
    ],
    "square_operator": [
        ("conj", "involution; preserves shape, norm, |tr|, unitarity, Hermiticity"),
        ("transpose", "involution; preserves shape, norm, tr, spectrum, unitarity"),
        ("adjoint", "involution; preserves shape, norm, |tr|, unitarity"),
        ("swap_2q", "involution; preserves shape, norm, tr, spectrum, unitarity"),
        ("rel_phase_sim", "unitary similarity; preserves tr, spectrum, unitarity"),
    ],
    "qobjevo": [
        ("conj", "time-dependent operator conjugation; preserves dims, structure"),
        ("transpose", "time-dependent operator transpose; preserves dims, spectrum"),
        ("adjoint", "time-dependent operator adjoint; preserves dims, unitarity"),
    ],
    "circuit_ret": [
        ("circuit_inverse", "structure-preserving circuit inversion (U -> U†); preserves num_qubits, depth, size"),
        ("circuit_global_phase", "global phase shift (U -> exp(i*0.73)*U); preserves gate structure & basis probabilities"),
    ],
    "statevector": [
        ("conj", "involution; preserves norm and computational-basis probabilities"),
        ("rel_phase_vec", "diagonal unitary; preserves norm and basis probs, alters relative phase"),
    ],
    "complex_scalar": [
        ("conj", "involution; preserves |y|, flips sign of Im(y)"),
    ],
    "real_scalar": [
        ("quant_perturb", "domain-bounded quantitative shift; preserves [0,1] range, sign, and finiteness"),
    ],
    "nd_array": [
        ("conj", "involution; preserves shape and norm, flips Im(y)"),
        ("scale_1p17", "quantitative 1.17x scaling; preserves shape, dtype, sign, and finiteness"),
    ],
}

current_test_node = [None]
active_probe = [None]
probe_triggered = [False]
probe_last_note = [""]
probe_witness_rec = [None]

slot_stats = {}
joint_stats = {}
circuit_stats = {}
pauli_stats = {}
return_kinds = {}
fn_callers = {}
exc_contracts = {}
call_counts = {}


def _record_call(fn_name, param_names, args, kwargs, ret):
    call_counts[fn_name] = call_counts.get(fn_name, 0) + 1
    if current_test_node[0]:
        fn_callers.setdefault(fn_name, set()).add(current_test_node[0])

    ss = slot_stats.setdefault(fn_name, {})
    js = joint_stats.setdefault(fn_name, {"pairs_seen": 0, "non_commuting_seen": False, "swap_checked": 0, "swap_asym_seen": False})

    bound_items = []
    for i, a in enumerate(args):
        lbl = param_names[i] if i < len(param_names) else f"arg{i}"
        if lbl in ("self", "cls"):
            continue
        bound_items.append((lbl, a))
    for k, v in kwargs.items():
        bound_items.append((k, v))

    sq_mats_this_call = []
    for lbl, val in bound_items:
        rec_list = ss.setdefault(lbl, [])
        if len(rec_list) >= 16:
            continue
        unwrapped = _inspect_slot_values(val, slot_hint=lbl)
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
            elif arr is not None and kind in ("statevector", "square_operator", "density_matrix", "qobjevo", "complex_scalar"):
                ft = _array_features(kind, arr, type_qual=ex.get("type", ""))
                rec_list.append(ft)
                if ft.get("qubit_swap_asymmetric") is not None:
                    js["swap_checked"] += 1
                    if ft["qubit_swap_asymmetric"]:
                        js["swap_asym_seen"] = True
                if kind in ("square_operator", "density_matrix", "qobjevo") and arr.ndim == 2 and arr.shape[0] <= 16:
                    sq_mats_this_call.append(np.asarray(arr, dtype=complex))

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

    for rk in _classify_return_structure(ret):
        return_kinds.setdefault(fn_name, set()).add(rk)


_in_probe_hook = [False]


def _wrap_callable(fn_name, fn):
    try:
        sig = inspect.signature(fn)
        pnames = list(sig.parameters.keys())
    except Exception:
        pnames = []

    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        if _in_probe_hook[0]:
            return fn(*args, **kwargs)
        try:
            ret = fn(*args, **kwargs)
        except Exception as e:
            if active_probe[0] is None:
                el = exc_contracts.setdefault(fn_name, [])
                if len(el) < 6:
                    el.append({"exc_type": type(e).__name__, "msg": str(e)[:140]})
            raise
        if active_probe[0] is None:
            _in_probe_hook[0] = True
            try:
                _record_call(fn_name, pnames, args, kwargs, ret)
            except Exception:
                pass
            finally:
                _in_probe_hook[0] = False
            return ret
        else:
            p_fn, p_name = active_probe[0]
            if p_fn == fn_name:
                _in_probe_hook[0] = True
                try:
                    pert, nontrivial, note, w_payload = _apply_return_perturbation(ret, p_name)
                    if nontrivial:
                        probe_triggered[0] = True
                        probe_last_note[0] = note
                        if probe_witness_rec[0] is None and w_payload is not None:
                            caller_short = (current_test_node[0] or "").split("::")[-1]
                            probe_witness_rec[0] = {"caller": caller_short, **w_payload}
                        return pert
                except Exception:
                    pass
                finally:
                    _in_probe_hook[0] = False
            return ret

    return _wrapped


def _rebind_parent_exports(mod_name, attr_name, orig_obj, wrapped_obj):
    """Also rebind package re-exports (e.g. `from qiskit.synthesis.qft import synth_qft_full`)."""
    parts = mod_name.split(".")
    for i in range(1, len(parts)):
        pname = ".".join(parts[:i])
        pmod = sys.modules.get(pname)
        if pmod is not None and getattr(pmod, attr_name, None) is orig_obj:
            try:
                setattr(pmod, attr_name, wrapped_obj)
            except Exception:
                pass


def _install_wrappers(mod_obj, mod_name):
    for name, obj in list(vars(mod_obj).items()):
        if name.startswith("__") and name.endswith("__"):
            continue
        if inspect.isfunction(obj) and getattr(obj, "__module__", "") == mod_name:
            w = _wrap_callable(name, obj)
            setattr(mod_obj, name, w)
            _rebind_parent_exports(mod_name, name, obj, w)
        elif inspect.isclass(obj) and getattr(obj, "__module__", "") == mod_name:
            for mname, mobj in list(vars(obj).items()):
                if mname.startswith("__") and mname not in ("__init__", "__call__"):
                    continue
                if inspect.isfunction(mobj):
                    full = f"{name}.{mname}"
                    try:
                        setattr(obj, mname, _wrap_callable(full, mobj))
                    except Exception:
                        pass
                elif isinstance(mobj, property) and mobj.fset is not None and not _is_private_name(mname):
                    full = f"{name}.{mname}"
                    try:
                        wfset = _wrap_callable(full, mobj.fset)
                        setattr(obj, mname, property(mobj.fget, wfset, mobj.fdel, mobj.__doc__))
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


def _order_callers_newest_first(callers_iter, max_callers=12):
    def _key(nodeid):
        short = nodeid.split("::")[-1].lower()
        is_new = 0 if ("_g3" in short or "_qp_" in short or "_r2_" in short or "_r1_" in short) else 1
        return (is_new, len(short), short)
    return sorted(callers_iter, key=_key)[:max_callers]


t_start = time.perf_counter()
target_mod = importlib.import_module(module_import)
_install_wrappers(target_mod, module_import)

plug = _TrackerPlugin()
pytest.main(["-q", "--tb=no", "--no-header", "-p", "no:cacheprovider", test_file], plugins=[plug])
passed_set = set(plug.passed)

return_probe_findings = []
global_phase_notes = []
probe_stats = {"attempted": 0, "nontrivial": 0, "survived": 0, "killed": 0, "skipped_trivial_or_type": 0}

KIND_ORDER = (
    "density_matrix", "square_operator", "qobjevo", "circuit_ret",
    "statevector", "complex_scalar", "nd_array", "real_scalar",
)

if run_return_probes and passed_set:
    cand_fns = []
    for fn_name, rks in return_kinds.items():
        if fn_name.endswith(".__init__"):
            continue
        if target_fns_filter and fn_name not in target_fns_filter:
            continue
        callers = _order_callers_newest_first(fn_callers.get(fn_name, set()) & passed_set, max_callers=12)
        if not callers:
            continue
        priv = 1 if _is_private_name(fn_name) else 0
        for pri_k, rk in enumerate(KIND_ORDER):
            if rk in rks:
                cand_fns.append((priv, pri_k, fn_name, rk, callers))
                break

    cand_fns.sort(key=lambda x: (x[0], x[1], x[2]))
    pub_cands = [c for c in cand_fns if c[0] == 0]
    priv_cands = [c for c in cand_fns if c[0] == 1]
    if target_fns_filter:
        ordered_cands = cand_fns[:max_probe_fns]
    elif pub_cands:
        ordered_cands = pub_cands[:max_probe_fns]
    else:
        ordered_cands = priv_cands[:max_probe_fns]

    t_probe0 = time.perf_counter()
    for priv, _, fn_name, rk, callers in ordered_cands:
        if time.perf_counter() - t_probe0 > max_probe_total_sec:
            break
        for p_name, p_desc in PROBES_BY_KIND.get(rk, []):
            if time.perf_counter() - t_probe0 > max_probe_total_sec:
                break
            probe_stats["attempted"] += 1
            active_probe[0] = (fn_name, p_name)
            probe_triggered[0] = False
            probe_last_note[0] = ""
            probe_witness_rec[0] = None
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
                short_callers = [c.split("::")[-1] for c in callers[:4]]
                return_probe_findings.append({
                    "fn": fn_name,
                    "is_private": bool(priv),
                    "return_kind": rk,
                    "probe": p_name,
                    "probe_properties": p_desc,
                    "probe_note": probe_last_note[0],
                    "callers": short_callers,
                    "witness": probe_witness_rec[0],
                })
            else:
                probe_stats["killed"] += 1

        if rk == "statevector" and not target_fns_filter and (time.perf_counter() - t_probe0 <= max_probe_total_sec):
            active_probe[0] = (fn_name, "global_phase")
            probe_triggered[0] = False
            probe_witness_rec[0] = None
            gp_plug = _TrackerPlugin()
            try:
                pytest.main(["-q", "--tb=no", "--no-header", "-x", "-p", "no:cacheprovider", *callers[:2]], plugins=[gp_plug])
            except Exception:
                pass
            active_probe[0] = None
            if probe_triggered[0] and len(gp_plug.failed) > 0:
                global_phase_notes.append(fn_name)

slot_summary = {}
for fn_name, slots in slot_stats.items():
    fn_out = {}
    for lbl, fts in slots.items():
        if not fts:
            continue
        kinds = sorted({f["kind"] for f in fts})
        types = sorted({f.get("type_qual", "") for f in fts if f.get("type_qual")})[:3]
        has_mat = any(f["kind"] in ("square_operator", "density_matrix", "qobjevo") for f in fts)
        has_dm_only = all(f["kind"] == "density_matrix" for f in fts)
        has_vec = any(f["kind"] == "statevector" for f in fts)
        fn_out[lbl] = {
            "n_obs": len(fts),
            "kinds": kinds,
            "types": types,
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

short_callers_map = {
    fn: [c.split("::")[-1] for c in _order_callers_newest_first(cs & passed_set, max_callers=6)]
    for fn, cs in fn_callers.items()
    if (cs & passed_set)
}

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
    "fn_callers": short_callers_map,
    "call_counts": call_counts,
    "return_probe_findings": return_probe_findings,
    "return_probe_stats": probe_stats,
    "global_phase_sensitive_fns": global_phase_notes,
}
print("QPROBE_FINAL_JSON:" + json.dumps(payload, ensure_ascii=False))
'''


def run_diag_final_probe(
    test_code: str,
    module_import: str,
    target_python: Path,
    run_return_probes: bool = True,
    max_probe_fns: int = 16,
    max_probe_total_sec: float = 20.0,
    timeout_sec: int = 120,
    target_fns: list[str] | None = None,
) -> dict[str, Any]:
    if not test_code or not test_code.strip():
        return {"error": "empty_test_code", "wall_sec": 0.0}
    with tempfile.TemporaryDirectory(prefix="qprobe_fin_") as td:
        td_p = Path(td)
        tf = td_p / "test_diag_cand.py"
        wf = td_p / "_diag_final_worker.py"
        tf.write_text(test_code, encoding="utf-8")
        wf.write_text(DIAG_FINAL_WORKER, encoding="utf-8")
        cfg = {
            "module_import": module_import,
            "test_file": str(tf),
            "run_return_probes": run_return_probes,
            "max_probe_fns": max_probe_fns,
            "max_probe_total_sec": max_probe_total_sec,
            "target_fns": list(target_fns) if target_fns else [],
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
                if ln.startswith("QPROBE_FINAL_JSON:"):
                    return json.loads(ln[len("QPROBE_FINAL_JSON:"):])
            return {
                "error": f"no_marker_rc={proc.returncode}",
                "stderr_tail": (proc.stderr or "")[-250:],
                "wall_sec": 0.0,
            }
        except subprocess.TimeoutExpired:
            return {"error": "probe_timeout", "wall_sec": float(timeout_sec)}
        except Exception as e:
            return {"error": f"probe_exc:{e}", "wall_sec": 0.0}


def format_unmasked_witness_lines(rfs: list[dict[str, Any]], max_coords: int = 3) -> str:
    lines: list[str] = []
    seen_coords: set[str] = set()
    w0 = None
    for rf in rfs:
        w = rf.get("witness")
        if w and w.get("witness_coords"):
            if w0 is None:
                w0 = w
            for c in w["witness_coords"]:
                ckey = f"{w.get('caller')}:{c['coord']}"
                if ckey in seen_coords:
                    continue
                seen_coords.add(ckey)
                coord_s = "scalar" if c["coord"] == "scalar" else f"{w.get('access', 'res')}[{', '.join(str(x) for x in c['coord'])}]"
                lines.append(
                    f"     * in `{w.get('caller')}` -> `{coord_s}` == `{c['orig']}` "
                    f"(under `{rf['probe']}` becomes `{c['pert']}`, |delta|={c['delta']})"
                )
                if len(lines) >= max_coords:
                    break
        if len(lines) >= max_coords:
            break
    if not lines or w0 is None:
        return ""
    tr_s = f", trace={w0['trace']}" if "trace" in w0 else ""
    hdr = f"   Unmasked runtime witness (shape={w0['shape']}, fro_norm={w0['fro_norm']}, max_imag={w0['max_imag']}{tr_s}):"
    return hdr + "\n" + "\n".join(lines)


def extract_clean_imports_only(code: str, max_chars: int = 1000) -> str:
    if not code:
        return ""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    lines = code.splitlines()
    imp_chunks: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imp_chunks.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    return "\n".join(imp_chunks)[:max_chars]


def extract_named_test_sources(
    test_code: str,
    test_names: list[str],
    max_tests: int = 3,
    max_chars: int = 1800,
) -> str:
    if not test_code or not test_names:
        return ""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return ""
    lines = test_code.splitlines()
    test_defs: dict[str, tuple[str, ast.FunctionDef]] = {}
    helper_defs: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            src = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            if node.name.startswith("test_"):
                test_defs[node.name] = (src, node)
            elif node.name.startswith("_") and len(src) <= 450:
                helper_defs[node.name] = src

    picked: list[tuple[str, str]] = []
    used_helpers: dict[str, str] = {}
    seen: set[str] = set()
    used_chars = 0
    for nm in test_names:
        if len(picked) >= max_tests or nm in seen or nm not in test_defs:
            continue
        tsrc, tnode = test_defs[nm]
        if len(tsrc) > 850:
            continue
        needed_h = []
        for sub in ast.walk(tnode):
            if isinstance(sub, ast.Name) and sub.id in helper_defs and sub.id not in used_helpers:
                needed_h.append((sub.id, helper_defs[sub.id]))
        h_cost = sum(len(s) for _, s in needed_h)
        if used_chars + len(tsrc) + h_cost > max_chars and picked:
            continue
        for hid, hsrc in needed_h:
            used_helpers[hid] = hsrc
        picked.append((nm, tsrc))
        seen.add(nm)
        used_chars += len(tsrc) + h_cost

    if not picked:
        return ""
    chunks = []
    if used_helpers:
        chunks.append("# Verified helper(s):\n```python\n" + "\n\n".join(used_helpers.values()) + "\n```")
    for nm, tsrc in picked:
        chunks.append(f"# Passing test `{nm}`:\n```python\n{tsrc}\n```")
    return "\n\n".join(chunks)


def extract_caller_anchor_snippets(
    test_code: str,
    selected_items: list[dict[str, Any]],
    fn_callers: dict[str, list[str]],
    max_anchors: int = 2,
    max_chars: int = 1400,
) -> str:
    if not test_code or not selected_items:
        return ""
    cands_ordered: list[str] = []
    for it in selected_items:
        wc = it.get("witness_caller")
        if wc:
            cands_ordered.append(wc)
        for c in (it.get("callers") or []):
            cands_ordered.append(c)
        for c in (fn_callers.get(it.get("fn", "")) or []):
            cands_ordered.append(c)
    body = extract_named_test_sources(test_code, cands_ordered, max_tests=max_anchors, max_chars=max_chars)
    if not body:
        return ""
    return (
        "Verified Passing Caller Anchor(s) from Current Suite (reuse their working API call pattern "
        "rather than guessing signatures):\n\n" + body
    )


def _contract_hints_for_fn(exc_list: list[dict[str, str]]) -> dict[str, bool]:
    blob = " ".join((e.get("msg", "") + " " + e.get("exc_type", "")) for e in exc_list).lower()
    return {
        "hints_hermitian_required": any(k in blob for k in ("hermitian", "self-adjoint", "density matrix", "isherm")),
        "hints_unitary_required": any(k in blob for k in ("unitary", "isunitary")),
        "hints_psd_required": any(k in blob for k in ("positive", "psd", "semidefinite", "trace")),
    }


def select_targeted_blindspots_final(
    diag: dict[str, Any],
    max_items: int = 6,
    tabu_keys: set[tuple[str, str, str]] | None = None,
    uncovered_targets: list[dict[str, Any]] | None = None,
    all_branch_lines: set[int] | None = None,
) -> dict[str, Any]:
    if "error" in diag:
        return {
            "total_findings": 0,
            "selected_count": 0,
            "counts": {},
            "selected": [],
            "p1_fns": [],
            "target_fns_for_verify": [],
            "prompt_block": "(Diagnostic probe unavailable; focus on [O4] differential & boundary checks across public APIs.)",
        }

    tabu = tabu_keys or set()
    items: list[dict[str, Any]] = []
    exc_map = diag.get("exc_contracts") or {}
    rkind_map = diag.get("return_kinds") or {}
    fn_callers = diag.get("fn_callers") or {}
    slot_summary = diag.get("slot_summary") or {}
    has_any_public_slot = any(not is_private_callable(fn) for fn in slot_summary)

    # Pre-scan which functions still have REAL-ONLY input degeneracy on matrix/statevector slots!
    real_only_slots_by_fn: dict[str, list[str]] = {}
    for fn, slots in slot_summary.items():
        if has_any_public_slot and is_private_callable(fn):
            continue
        for lbl, st in slots.items():
            lbl_low = lbl.strip().lower()
            if lbl_low in REAL_1D_PARAM_NAMES or lbl_low in INT_TOPOLOGY_PARAM_NAMES:
                continue
            kinds = st.get("kinds", [])
            is_mat_or_vec = any(k in ("square_operator", "density_matrix", "qobjevo", "statevector") for k in kinds)
            if is_mat_or_vec and not st.get("any_imag", False):
                real_only_slots_by_fn.setdefault(fn, []).append(lbl)

    # P1: Survived output perturbations WITH DE-DEGENERATE-FIRST STAGE 3 GATING!
    by_fn_ret: dict[str, list[dict]] = {}
    for rf in diag.get("return_probe_findings") or []:
        by_fn_ret.setdefault(rf["fn"], []).append(rf)
    p1_fns: list[str] = []
    coupled_real_fns: set[str] = set()

    for fn, rfs in by_fn_ret.items():
        if is_private_callable(fn) and any(not is_private_callable(k) for k in by_fn_ret):
            continue
        p1_fns.append(fn)
        probes_s = ", ".join(f"`{r['probe']}`" for r in rfs[:3])
        rk = rfs[0]["return_kind"]
        callers = rfs[0]["callers"]
        prop_note = rfs[0]["probe_properties"]
        w_caller = next((r["witness"]["caller"] for r in rfs if r.get("witness") and r["witness"].get("caller")), "")

        # DEFECT A FIX: If `fn` returns a quantum matrix/state AND STILL suffers `SLOT_REAL_ONLY` input degeneracy,
        # do NOT freeze degenerate real outputs from old BASE callers! First de-degenerate the input, then let
        # Stage 3 in-loop verification unmask the TRUE complex witness coordinates on the new test!
        deg_slots = real_only_slots_by_fn.get(fn, [])
        w_max_imag = max((float((r.get("witness") or {}).get("max_imag", 0.0)) for r in rfs), default=0.0)
        is_deg_quantum_return = (
            bool(deg_slots)
            and rk in ("square_operator", "density_matrix", "qobjevo", "statevector")
        )

        if is_deg_quantum_return:
            coupled_real_fns.add(fn)
            # Determine safe non-degenerate upgrade recipe for the degenerate slots
            chints = _contract_hints_for_fn(exc_map.get(fn, []))
            slot_recs = []
            for sl_nm in deg_slots[:2]:
                sl_st = (slot_summary.get(fn) or {}).get(sl_nm, {})
                sl_low = sl_nm.strip().lower()
                if "statevector" in sl_st.get("kinds", []):
                    rec_s = "[I1]"
                elif sl_st.get("all_observed_density_matrix") or sl_low in HERMITIAN_FIRST_PARAM_NAMES or chints["hints_hermitian_required"] or chints["hints_psd_required"]:
                    rec_s = "[I2] (complex Hermitian with nonzero imaginary off-diagonals, H = H†)"
                else:
                    rec_s = "[I3] (generic complex unitary, non-Hermitian & non-symmetric)"
                slot_recs.append(f"`{sl_nm}` -> {rec_s}")
            items.append({
                "priority": 1,
                "code": "COUPLED_DEGEN_AND_ORACLE_GAP",
                "fn": fn,
                "slot": ",".join(deg_slots[:2]),
                "recipe": "[I2]/[I3] + [O1]/[O3]",
                "callers": callers,
                "witness_caller": w_caller,
                "probes": [r["probe"] for r in rfs[:3]],
                "text": (
                    f"[P1+P2 DE-DEGENERATE FIRST, THEN UNMASK] `{fn}` (return `{rk}`): BOTH (a) parameter(s) "
                    f"{', '.join(slot_recs)} received ONLY purely real inputs, AND (b) output perturbation(s) {probes_s} "
                    f"survived {callers[:2]}. Do NOT freeze real outputs from old real inputs! First create a NEW test "
                    f"upgrading {', '.join(deg_slots[:2])} to non-degenerate complex inputs (preserving valid API types/contracts) "
                    f"with independent invariants [O1]/[O2]/[O3] — our Stage-3 verifier will unmask exact complex witness "
                    f"coordinates on your new non-degenerate test automatically!"
                ),
            })
            continue

        # Already non-degenerate (or circuit/gradient/real-scalar return): show Stage 3 unmasked witness immediately!
        w_block = format_unmasked_witness_lines(rfs, max_coords=3)
        w_suffix = ("\n" + w_block) if w_block else ""
        if rk == "circuit_ret":
            recipe_o = "[O1]+[O3]"
            extra_adv = (
                "Assert exact unitary equivalence (`Operator(res).data` / `cirq.unitary(res)` / `qml.matrix(res)`), "
                "NOT merely `num_qubits`/`depth`/`count_ops`, and check global phase if the pass preserves it!"
            )
        elif rk == "real_scalar":
            recipe_o = "[O1]+[O2]"
            extra_adv = "Assert exact quantitative value + basis-change invariance [O2]."
        elif rk == "nd_array":
            recipe_o = "[O1]+[O4]"
            extra_adv = "Assert exact vector entries + finite-difference / first-principles reference [O1]/[O4]."
        else:
            recipe_o = "[O1]+[O3]" if rk in ("square_operator", "qobjevo", "statevector", "complex_scalar") else "[O1]+[O2]"
            extra_adv = "NEVER use self-cancelling checks like `y != y.conj()` or `fn(x, m1) == fn(x, m2)`!"

        items.append({
            "priority": 1,
            "code": "RET_PROBE_SURVIVED",
            "fn": fn,
            "slot": "<return>",
            "recipe": recipe_o,
            "callers": callers,
            "witness_caller": w_caller,
            "probes": [r["probe"] for r in rfs[:3]],
            "text": (
                f"[P1 OUTPUT-ORACLE GAP + UNMASKED WITNESS] `{fn}` (kind: `{rk}`): replacing its runtime return value "
                f"with {probes_s} ({prop_note}) STILL passed {callers[:3]}. "
                f"Clone caller `{w_caller or (callers[0] if callers else fn)}` (keeping exact inputs/seed) and assert the "
                f"unmasked witness coordinates below (`np.testing.assert_allclose(..., rtol=1e-6, atol=1e-7)`) PLUS "
                f"independent invariants {recipe_o}. {extra_adv}{w_suffix}"
            ),
        })

    # P2-P5: Per-slot input degeneracy (DEFECT B FIXED: generic unitary [I3] for non-Hermitian-named operators!)
    for fn, slots in slot_summary.items():
        if has_any_public_slot and is_private_callable(fn):
            continue
        chints = _contract_hints_for_fn(exc_map.get(fn, []))
        rks = rkind_map.get(fn, [])
        ret_is_real_scalar = ("real_scalar" in rks) and not any(
            k in rks for k in ("density_matrix", "square_operator", "qobjevo", "statevector", "complex_scalar", "circuit_ret")
        )
        oracle_rec = "[O2]+[O1]" if ret_is_real_scalar else "[O1]+[O3]"
        callers = fn_callers.get(fn, [])

        for lbl, st in slots.items():
            lbl_low = lbl.strip().lower()
            if lbl_low in REAL_1D_PARAM_NAMES or lbl_low in INT_TOPOLOGY_PARAM_NAMES:
                continue
            kinds = st.get("kinds", [])
            obs_types = st.get("types", [])
            type_str = f", types={obs_types}" if obs_types else ""
            is_dm_only = st.get("all_observed_density_matrix", False)
            is_mat = any(k in ("square_operator", "density_matrix", "qobjevo") for k in kinds)
            is_vec = "statevector" in kinds
            is_herm_required = (
                is_dm_only
                or (lbl_low in HERMITIAN_FIRST_PARAM_NAMES)
                or chints["hints_hermitian_required"]
                or chints["hints_psd_required"]
            )

            # Skip duplicate P2 if already merged into coupled P1+P2 for this function & slot
            if fn in coupled_real_fns and lbl in real_only_slots_by_fn.get(fn, [])[:2]:
                continue

            # P2: Strictly real-only input
            if (is_mat or is_vec) and not st.get("any_imag", False):
                if is_vec:
                    in_rec = "[I1]"
                elif is_dm_only or chints["hints_psd_required"]:
                    in_rec = "[I2] (complex mixed non-diagonal density matrix)"
                elif is_herm_required:
                    in_rec = "[I2] (complex Hermitian with nonzero imaginary off-diagonals, H = H†)"
                else:
                    # DEFECT B FIX: General operator/gate slots upgrade directly to Ginibre-QR unitary [I3]
                    # (simultaneously breaks real, Hermitian M!=M†, symmetric, AND diagonal degeneracies!)
                    in_rec = "[I3] (generic complex non-Hermitian unitary via Ginibre-QR; or [I4] if general operator)"
                extra_note = (
                    " (returns real scalar — pair with local-unitary invariance [O2] + exact reference [O1]!)"
                    if ret_is_real_scalar else ""
                )
                items.append({
                    "priority": 2,
                    "code": "SLOT_REAL_ONLY",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"{in_rec} + {oracle_rec}",
                    "callers": callers,
                    "text": (
                        f"[P2 INPUT REAL-ONLY] `{fn}` parameter `{lbl}` ({st['n_obs']} obs, kinds={kinds}{type_str}) "
                        f"received ONLY purely real values. Match observed runtime type and pair {in_rec} with {oracle_rec}{extra_note}."
                    ),
                })
                continue

            # P3a: General operator slot only saw Hermitian matrices (M == M† -> target.dag() == target is SILENT!)
            if is_mat and st.get("any_non_hermitian") is False and not is_herm_required:
                items.append({
                    "priority": 3,
                    "code": "SLOT_HERMITIAN_ONLY",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"[I3] + {oracle_rec}",
                    "callers": callers,
                    "text": (
                        f"[P3 HERMITIAN-ONLY (M == M†)] `{fn}` parameter `{lbl}` (kinds={kinds}{type_str}) ONLY received "
                        f"Hermitian matrices, so adjoint/dagger faults (`M.dag()`) are algebraically silent! "
                        f"Feed a generic complex non-Hermitian unitary [I3] (or [I4] if non-unitary allowed) + {oracle_rec}."
                    ),
                })
                continue

            # P3b: Entry-wise phase sparsity
            if is_mat and st.get("any_imag", False) and (not st.get("any_entry_phase_rich", False)) and not is_herm_required:
                items.append({
                    "priority": 3,
                    "code": "SLOT_ENTRY_PHASE_SPARSE",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"[I3]/[I4] + {oracle_rec}",
                    "callers": callers,
                    "text": (
                        f"[P3 PARTIAL-COMPLEX ENTRIES] `{fn}` parameter `{lbl}` (kinds={kinds}{type_str}) had <50% strictly complex entries. "
                        f"Apply [I3] (Ginibre-QR unitary) or [I4] + {oracle_rec}."
                    ),
                })

            if is_mat and st.get("any_non_symmetric") is False:
                items.append({
                    "priority": 4,
                    "code": "SLOT_SYMMETRIC_ONLY",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"[I2]/[I3] + {oracle_rec}",
                    "callers": callers,
                    "text": (
                        f"[P4 SYMMETRIC-ONLY] `{fn}` parameter `{lbl}` (kinds={kinds}{type_str}) only received symmetric matrices (M == M^T). "
                        f"Apply [I2] (complex Hermitian) or [I3] (generic unitary) + {oracle_rec}."
                    ),
                })

            if is_vec and st.get("any_rel_phase") is False:
                items.append({
                    "priority": 5,
                    "code": "SLOT_TRIVIAL_REL_PHASE",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"[I1] + {oracle_rec}",
                    "callers": callers,
                    "text": (
                        f"[P5 RELATIVE-PHASE GAP] `{fn}` parameter `{lbl}` (kinds={kinds}{type_str}) lacked statevectors with nontrivial "
                        f"relative phase. Apply [I1] + {oracle_rec}."
                    ),
                })
            elif is_mat and st.get("any_non_diagonal") is False:
                items.append({
                    "priority": 5,
                    "code": "SLOT_DIAGONAL_ONLY",
                    "fn": fn,
                    "slot": lbl,
                    "recipe": f"[I2]/[I3] + {oracle_rec}",
                    "callers": callers,
                    "text": (
                        f"[P5 DIAGONAL-ONLY] `{fn}` parameter `{lbl}` (kinds={kinds}{type_str}) only received diagonal matrices. "
                        f"Apply [I2] or [I3] + {oracle_rec}."
                    ),
                })

    # P6: Joint multi-arg, 2q swap, circuit gate-set, Pauli odd-Y
    for fn, js in (diag.get("joint_stats") or {}).items():
        if has_any_public_slot and is_private_callable(fn):
            continue
        callers = fn_callers.get(fn, [])
        if js.get("pairs_seen", 0) > 0 and not js.get("non_commuting_seen", False):
            items.append({
                "priority": 6,
                "code": "JOINT_COMMUTING_ONLY",
                "fn": fn,
                "slot": "<joint:pair>",
                "recipe": "[I5] + [O1]/[O4]",
                "callers": callers,
                "text": (
                    f"[P6 JOINT COMMUTING PAIR] `{fn}` ({js['pairs_seen']} calls) only saw commuting operator pairs (AB == BA). "
                    f"Apply [I5] non-commuting complex pair + [O1]/[O4]."
                ),
            })
        if js.get("swap_checked", 0) > 0 and not js.get("swap_asym_seen", False):
            items.append({
                "priority": 6,
                "code": "JOINT_QUBIT_SWAP_SYMMETRIC",
                "fn": fn,
                "slot": "<joint:2q>",
                "recipe": "[I5] + [O1]",
                "callers": callers,
                "text": (
                    f"[P6 JOINT 2Q-SWAP SYMMETRIC] `{fn}` 2-qubit inputs were all invariant under swapping qubit 0 and qubit 1. "
                    f"Apply [I5] asymmetric 2-qubit input + [O1]."
                ),
            })

    for fn, cs in (diag.get("circuit_stats") or {}).items():
        if has_any_public_slot and is_private_callable(fn):
            continue
        if cs.get("calls", 0) > 0 and not cs.get("complex_or_nonclifford_seen", False):
            items.append({
                "priority": 6,
                "code": "CIRCUIT_REAL_CLIFFORD_ONLY",
                "fn": fn,
                "slot": "<circuit>",
                "recipe": "[I6] + [O1]/[O3]",
                "callers": fn_callers.get(fn, []),
                "text": (
                    f"[P6 CIRCUIT GATE-SET GAP] `{fn}` only received real/Clifford circuits. "
                    f"Apply [I6] (complex-phase / non-Clifford / asymmetric 2q gates) + [O1]/[O3]."
                ),
            })

    for fn, yps in (diag.get("pauli_stats") or {}).items():
        if has_any_public_slot and is_private_callable(fn):
            continue
        if "even" in yps and "odd" not in yps:
            items.append({
                "priority": 6,
                "code": "PAULI_EVEN_Y_ONLY",
                "fn": fn,
                "slot": "<pauli>",
                "recipe": "[I6] + [O1]",
                "callers": fn_callers.get(fn, []),
                "text": (
                    f"[P6 PAULI Y-PARITY GAP] `{fn}` only received Pauli strings with an EVEN number of Y factors. "
                    f"Apply [I6] with an ODD number of Y factors + [O1]."
                ),
            })

    # P7: Uncovered / boundary-branch targets
    br_set = all_branch_lines or set()
    for ut in (uncovered_targets or [])[:3]:
        nm = ut.get("name", "")
        miss = ut.get("missing") or []
        if not nm or not miss:
            continue
        miss_br = sorted(set(miss) & br_set)
        br_info = f" (branch headers: {miss_br[:6]})" if miss_br else ""
        items.append({
            "priority": 7,
            "code": "UNCOVERED_BRANCH_BOUNDARY",
            "fn": nm,
            "slot": "<branch>",
            "recipe": "[O4] + [O1]",
            "callers": fn_callers.get(nm, []),
            "text": (
                f"[P7 UNCOVERED/BOUNDARY BRANCH] `{nm}` still has uncovered lines {miss[:10]}{br_info}. "
                f"Apply [O4] (threshold/sign boundary cases, alternative parameter types/modes, documented exceptions) + [O1]."
            ),
        })

    def _sort_key(x: dict[str, Any]) -> tuple:
        in_tabu = 1 if (x["code"], x["fn"], x["slot"]) in tabu else 0
        priv = 1 if is_private_callable(x["fn"]) else 0
        return (in_tabu, priv, x["priority"], x["fn"], x["slot"], x["code"])

    items.sort(key=_sort_key)

    # Diversify across functions so one function doesn't consume all slots (max 1 per fn when >=6 distinct fns!)
    distinct_fns = {it["fn"] for it in items}
    per_fn_cap = 1 if len(distinct_fns) >= max_items else 2
    selected: list[dict[str, Any]] = []
    fn_quota: dict[str, int] = {}
    for it in items:
        if len(selected) >= max_items:
            break
        cnt = fn_quota.get(it["fn"], 0)
        if cnt >= per_fn_cap:
            continue
        selected.append(it)
        fn_quota[it["fn"]] = cnt + 1

    counts: dict[str, int] = {}
    for it in items:
        counts[it["code"]] = counts.get(it["code"], 0) + 1

    verify_fns = list(dict.fromkeys(
        it["fn"] for it in selected if it["priority"] <= 5 and not it["fn"].endswith(".__init__")
    ))[:6]

    if selected:
        lines = [
            f"Targeted Diagnostic Blind Spots (selected top {len(selected)} of {len(items)} findings; "
            f"return-probe stats: {diag.get('return_probe_stats', {})}):"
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
            "Focus your budget on [O4] differential cross-path checks, relational/threshold boundary cases, "
            "and exact quantitative assertions [O1] across public APIs."
        )

    return {
        "total_findings": len(items),
        "selected_count": len(selected),
        "counts": counts,
        "selected": selected,
        "p1_fns": p1_fns,
        "target_fns_for_verify": verify_fns,
        "prompt_block": prompt_block,
    }
