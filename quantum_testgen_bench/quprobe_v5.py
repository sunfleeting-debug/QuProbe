"""QuProbe v5: Contract-Aware Equivalence-Stable & Fault-Sensitive Runtime Witness Engine.

Upgrades `quprobe_final.py` (v4.1) with the core algorithmic contributions required for
ICSE / FSE / ISSTA rigor while strictly preserving v4.1's verified breakthroughs
(`blochredfield 0/6 -> 2/6 QTM`, `metrics 2/5 -> 3/5 QTM`, `cnot_unit_objective 20/20`):

1. **Contract-Aware Equivalence-Stable & Fault-Sensitive Observable Selection (Greedy Set Cover)**:
   Instead of emitting raw top-3 coordinate entries (`argmax |y_k - tau(y)_k|`) — which
   break on physically equivalent implementations (e.g., standalone Hadamard `H` vs
   `exp(0.73i) * H`, or equivalent Kraus decompositions) — QuProbe v5 classifies each
   probed return value into an API output contract class `T` with an explicit legitimate
   equivalence group `G_equiv(T)` and candidate observable library `O(T)`:
     - `PURE_STATE` / `EIGENVECTOR`: `G_equiv = {exp(i*theta)*v}`; selects Pauli expectations
       (`<Y>`, `<X⊗Y>`, ...) or gauge-invariant projectors `v[i]*conj(v[j])`; rejects raw `v[k]`.
     - `STANDALONE_CIRCUIT`: `G_equiv = {exp(i*theta)*U}`; treats global phase as legitimate
       equivalence (NOT a fault probe!); selects Heisenberg Pauli transfer elements
       `Re Tr(U† P U Q)/d`, normalized Hilbert-Schmidt overlap `|Tr(U_ref† U)|/d`, or
       gauge-invariant bilinear invariants `U[i,j]*conj(U[p,q])`; rejects raw `U[i,j]`.
     - `KRAUS_CHANNEL`: `G_equiv = {K_a -> sum_b W_{ab} K_b}` (Haar unitary mixing); selects
       channel-action Pauli expectations or Choi matrix entries; rejects raw `K[0][i,j]`.
     - `DENSITY_MATRIX`: already phase-invariant (`G_equiv = {id}`); prefers Pauli/Hermitian
       observables before fixed-basis complex entries.
     - `SUPEROP_OR_QOBJEVO` / `FIXED_UNITARY` / `FIXED_ARRAY_OR_SCALAR`: `G_equiv = {id}`;
       selects clean physical observables or tolerance-bounded complex/quantitative coordinates.
   Admissibility filter keeps ONLY observables satisfying BOTH:
     (a) Equivalence-stability: `max_{g in G_equiv} |o(g(y)) - o(y)| <= eps_equiv (1e-6)`, AND
     (b) Fault-sensitivity: `exists tau in S_surv` with `|o(tau(y)) - o(y)| > delta_fault (1e-4)`,
   then runs greedy minimum-cost set cover over all surviving fault perturbations `S_surv`.
   If no admissible observable exists, explicitly reports `NO_ADMISSIBLE_WITNESS`.

2. **Orthogonal Stage 1 Circuit Gate-Set & Matrix Symmetry Taxonomy**:
   Splits `REAL_CLIFFORD_GATES` into orthogonal `REAL_MATRIX_GATES` (includes `ry`, `ccx`/`toffoli`,
   `cswap`) vs `CLIFFORD_GATES` (excludes arbitrary-angle `ry`, `ccx`, `measure`, `reset`),
   emitting distinct `CIRCUIT_REAL_GATES_ONLY` vs `CIRCUIT_CLIFFORD_ONLY` diagnostics.

3. **Explicit 4-State Probe Outcome Tracking (`KILLED_BY_SUITE`, `SURVIVED`, `NOT_TRIGGERED`,
   `ERROR_OR_TIMEOUT`)**:
   Every probe execution is logged with its exact status and caller binding. Timeouts/errors
   set `probe_incomplete=True` so callers NEVER conflate probe failure with assertion strength.

4. **Cross-Process Witness Stability Check**:
   Optional secondary verification under distinct `PYTHONHASHSEED=1337` filters non-deterministic
   or flaky observables before presenting them to the LLM.
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import os
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import numpy as np

# Re-export exact same SHARED_QUANTUM_TOOLBOX (identical SHA-256) and param heuristics
from quprobe_final import (
    HERMITIAN_FIRST_PARAM_NAMES,
    INT_TOPOLOGY_PARAM_NAMES,
    REAL_1D_PARAM_NAMES,
    SHARED_QUANTUM_TOOLBOX,
    extract_caller_anchor_snippets,
    extract_clean_imports_only,
    extract_named_test_sources,
    is_private_callable,
)


# ===========================================================================
# Shared Pure-Python Contract & Admissible Observable Selection Core
# (Importable directly for unit testing AND embedded verbatim in worker!)
# ===========================================================================

_OBSERVABLE_CORE_SRC = r'''
import math as _math
import numpy as _np

# Orthogonal Stage 1 gate sets (never conflate real-matrix gates with Clifford gates!)
REAL_MATRIX_GATES = {
    "h", "x", "z", "cx", "cnot", "cz", "swap", "id", "i",
    "ry", "ccx", "toffoli", "cswap", "fredkin", "cry", "ch", "rxx_real_none",
    "paulix", "pauliz", "hadamard", "identity",
    "barrier", "measure", "reset",
}
REAL_MATRIX_GATES.discard("rxx_real_none")

# Strictly unitary Clifford subgroup (excludes arbitrary-angle ry, toffoli/ccx, cswap, measure, reset)
CLIFFORD_GATES = {
    "h", "s", "sdg", "x", "y", "z", "cx", "cnot", "cy", "cz", "swap", "id", "i",
    "sx", "sxdg", "ecr", "iswap",
    "paulix", "pauliy", "pauliz", "hadamard", "identity",
}

NON_UNITARY_META_OPS = {"barrier", "measure", "reset", "snapshot", "delay"}

CIRQ_REAL_GATES = {
    "hpowgate", "xpowgate", "zpowgate", "cxpowgate", "czpowgate", "swappowgate",
    "ccxpowgate", "cczpowgate", "cswappowgate", "ry", "identitygate", "measurementgate", "resetchannel",
}
CIRQ_CLIFFORD_GATES = {
    "hpowgate", "xpowgate", "ypowgate", "zpowgate", "cxpowgate", "czpowgate",
    "swappowgate", "iswappowgate", "identitygate", "singlequbitcliffordgate",
}

PHASE_EXACT_FN_HINTS = (
    "global_phase", "controlled", "ctrl", "to_matrix", "unitary_matrix",
    "matrix_rep", "objective", "grad", "tensor", "super", "liouvill", "choi", "ptm", "chi",
)
EIG_FN_HINTS = ("eigen", "groundstate", "eigs", "eigvals", "eigvecs", "diagonalize", "eigh")

# Documented canonical coordinate constructors (official API docs fix exact amplitudes/signs;
# applying global-phase shifts to these constructors violates software API contracts!).
CANONICAL_STATE_EXACT_NAMES = {
    "basis", "fock", "ket", "bra", "zero_ket", "qutrit_basis", "state_number_ket",
    "enr_fock", "bell_state", "ghz_state", "w_state", "singlet_state", "coherent",
    "spin_coherent", "spin_state", "phase_basis", "from_label", "from_int",
    "from_instruction", "evolve", "__init__",
}

# Documented gauge-free pure-state APIs (physical state/preparation/random-state APIs where
# global phase is genuinely uncontracted up to physical state equivalence).
GAUGE_FREE_STATE_HINTS = (
    "rand_ket", "rand_statevector", "random_statevector", "state_prep", "prepare_state",
    "synth_state", "initialize_state", "haar_state",
)

_I2 = _np.array([[1, 0], [0, 1]], dtype=complex)
_X2 = _np.array([[0, 1], [1, 0]], dtype=complex)
_Y2 = _np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z2 = _np.array([[1, 0], [0, -1]], dtype=complex)
_P1 = {"I": _I2, "X": _X2, "Y": _Y2, "Z": _Z2}


def _pauli_from_label(lbl):
    m = _np.array([[1.0]], dtype=complex)
    for ch in lbl:
        m = _np.kron(m, _P1[ch])
    return m


def _pauli_code_expr(lbl):
    if len(lbl) == 1:
        tbl = {
            "I": "np.eye(2, dtype=complex)",
            "X": "np.array([[0, 1], [1, 0]], dtype=complex)",
            "Y": "np.array([[0, -1j], [1j, 0]], dtype=complex)",
            "Z": "np.array([[1, 0], [0, -1]], dtype=complex)",
        }
        return tbl[lbl]
    parts = [_pauli_code_expr(ch) for ch in lbl]
    expr = parts[0]
    for p in parts[1:]:
        expr = f"np.kron({expr}, {p})"
    return expr


def _candidate_pauli_labels(dim):
    if dim == 2:
        return ["Y", "X", "Z"]
    if dim == 4:
        return ["IY", "YI", "XY", "YX", "YZ", "ZY", "IX", "XI", "XZ", "ZX", "IZ", "ZI"]
    if dim == 8:
        return ["IIY", "IYI", "YII", "XYI", "IXY", "YIZ", "ZYI", "IIX", "IIZ"]
    return []


def _fmt_obs_val(val):
    value = complex(val)
    return repr(value.real) if value.imag == 0 else repr(value)


def _group_eigenvalue_indices(eigvals, tol=1e-12):
    """Partition eigenvalue indices into EXACT degenerate groups {|lam_i - lam_j| <= max(tol, tol*scale)}, preserving order."""
    ev = _np.asarray(eigvals, dtype=complex).ravel()
    groups = []
    used = set()
    for i in range(ev.size):
        if i in used:
            continue
        grp = [i]
        used.add(i)
        for j in range(i + 1, ev.size):
            scale = max(abs(ev[i]), abs(ev[j]), 1.0)
            if j not in used and abs(ev[i] - ev[j]) <= tol * scale:
                grp.append(j)
                used.add(j)
        groups.append(grp)
    return groups


def _has_near_degenerate_gap(eigvals, exact_tol=1e-12, near_tol=1e-6):
    """Return True if any eigenvalue pair lies in the ambiguous near-degenerate band (exact_tol, near_tol]."""
    ev = _np.asarray(eigvals, dtype=complex).ravel()
    for i in range(ev.size):
        for j in range(i + 1, ev.size):
            scale = max(abs(ev[i]), abs(ev[j]), 1.0)
            gap = abs(ev[i] - ev[j])
            if exact_tol * scale < gap <= near_tol * scale:
                return True
    return False


def infer_output_contract(fn_name, ret_kind, arr=None, type_qual="", eigvals=None):
    """Map (fn_name, ret_kind, arr, type_qual, eigvals) to documented software API contract & G_equiv.

    Explicitly separates:
      - `EIGENSPACE`               : eigensolver matrix with >=1 EXACT degenerate eigenvalue group (<=1e-12; G_equiv = block U(m_g))
      - `EIGEN_NONDEGENERATE_BASIS`: eigensolver matrix with ALL cleanly distinct eigenvalues (G_equiv = per-column U(1) phase ONLY)
      - `EIGENVECTOR`              : single non-degenerate eigenvector (G_equiv = U(1) global phase)
      - `PURE_STATE`               : documented gauge-free physical state solver/prep (G_equiv = U(1))
      - `FIXED_CANONICAL_STATE`    : documented canonical basis/state constructor (basis, fock, ket, bell_state, coherent, ...) -> G_equiv = {id}
      - `CONTRACT_UNCERTAIN`       : unverified pure state, near-degenerate spectrum (1e-12 < gap <= 1e-6), or 2D eigensolver matrix without eigenvalues
      - `KRAUS_CHANNEL`            : Kraus channel representation (single-sided or generalized two-sided; G_equiv = Haar unitary mixing U(r))
      - `STANDALONE_CIRCUIT`       : standalone circuit synthesis/decomposition (G_equiv = U(1) + transpilation rewrite)
      - `FIXED_UNITARY` / `DENSITY_MATRIX` / `SUPEROP_OR_QOBJEVO` / `FIXED_ARRAY_OR_SCALAR` : G_equiv = {id}
    """
    fn_low = (fn_name or "").lower()
    leaf = fn_low.split(".")[-1]
    tq_low = (type_qual or "").lower()

    if ret_kind == "kraus_channel" or "kraus" in tq_low:
        return "KRAUS_CHANNEL"
    if ret_kind == "circuit_ret":
        if any(h in fn_low for h in ("global_phase", "controlled", "ctrl")):
            return "FIXED_UNITARY"
        return "STANDALONE_CIRCUIT"
    if ret_kind == "eigenspace":
        return "EIGENSPACE"
    if any(h in fn_low for h in EIG_FN_HINTS):
        if eigvals is not None:
            if _has_near_degenerate_gap(eigvals):
                # Near-degenerate spectrum (e.g. H = diag(0, 5e-9)): NEVER fabricate cross-column rotation!
                return "CONTRACT_UNCERTAIN"
            groups = _group_eigenvalue_indices(eigvals, tol=1e-12)
            if any(len(g) >= 2 for g in groups):
                return "EIGENSPACE"
            if arr is not None:
                a_chk = _np.asarray(arr, dtype=complex)
                if a_chk.ndim == 2 and a_chk.shape[1] >= 2:
                    return "EIGEN_NONDEGENERATE_BASIS"
            return "EIGENVECTOR"
        if ret_kind == "statevector":
            return "EIGENVECTOR"
        if arr is not None:
            a_chk = _np.asarray(arr, dtype=complex)
            if a_chk.ndim == 1 or (a_chk.ndim == 2 and min(a_chk.shape) == 1):
                return "EIGENVECTOR"
            # Without eigenvalues, NEVER assume distinct columns share an eigenvalue!
            if a_chk.ndim == 2 and a_chk.shape[1] >= 2:
                return "CONTRACT_UNCERTAIN"
    if ret_kind == "statevector":
        if leaf in CANONICAL_STATE_EXACT_NAMES or any(h in fn_low for h in ("global_phase", "raw_vector")):
            return "FIXED_CANONICAL_STATE"
        if any(h in fn_low for h in GAUGE_FREE_STATE_HINTS):
            return "PURE_STATE"
        return "CONTRACT_UNCERTAIN"
    if ret_kind == "density_matrix":
        return "DENSITY_MATRIX"
    if ret_kind == "qobjevo":
        return "SUPEROP_OR_QOBJEVO"
    if ret_kind == "square_operator":
        return "FIXED_ARRAY_OR_SCALAR"
    return "FIXED_ARRAY_OR_SCALAR"


def _kraus_mixing_unitary(r, alpha=0.61, phi=0.83):
    W = _np.eye(r, dtype=complex) * _np.exp(1j * 0.41)
    if r >= 2:
        c, s = _math.cos(alpha), _math.sin(alpha)
        W[0, 0] = c
        W[0, 1] = _np.exp(1j * phi) * s
        W[1, 0] = -_np.exp(-1j * phi) * s
        W[1, 1] = c
    return W


def _kraus_to_choi(k_stack):
    """Choi matrix Lambda = sum_a |K_L,a>><<K_R,a| using Qiskit column-major vectorization (`order='F'`).
    Matches `qiskit.quantum_info.Choi(Kraus(...)).data` to machine precision (0.0 error) for BOTH
    standard 3D `(r, d_out, d_in)` and generalized two-sided 4D `(2, r, d_out, d_in)` Kraus stacks.
    """
    if k_stack.ndim == 4 and k_stack.shape[0] == 2:
        kl, kr = k_stack[0], k_stack[1]
        r, d_out, d_in = kl.shape
        choi = _np.zeros((d_out * d_in, d_out * d_in), dtype=complex)
        for a in range(r):
            vl = kl[a].reshape(-1, order="F")
            vr = kr[a].reshape(-1, order="F")
            choi += _np.outer(vl, vr.conj())
        return choi
    r, d_out, d_in = k_stack.shape
    choi = _np.zeros((d_out * d_in, d_out * d_in), dtype=complex)
    for a in range(r):
        v = k_stack[a].reshape(-1, order="F")
        choi += _np.outer(v, v.conj())
    return choi


def _canonical_complex_probe_dm(d):
    """Deterministic full-rank complex non-diagonal density matrix of dimension d."""
    v = _np.array([_np.exp(1j * (0.71 * k + 0.19 * k * k)) * (1.0 + 0.3 * k) for k in range(d)], dtype=complex)
    v = v / _np.linalg.norm(v)
    rho = 0.7 * _np.outer(v, v.conj()) + 0.3 * (_np.eye(d, dtype=complex) / d)
    return rho


def _kraus_apply_dm(k_stack, rho):
    if k_stack.ndim == 4 and k_stack.shape[0] == 2:
        kl, kr = k_stack[0], k_stack[1]
        out = _np.zeros((kl.shape[1], kr.shape[1]), dtype=complex)
        for a in range(kl.shape[0]):
            out += kl[a] @ rho @ kr[a].conj().T
        return out
    out = _np.zeros((k_stack.shape[1], k_stack.shape[1]), dtype=complex)
    for a in range(k_stack.shape[0]):
        K = k_stack[a]
        out += K @ rho @ K.conj().T
    return out


def generate_equiv_variants(contract, orig_arr, eigvals=None):
    """Return list of (equiv_label, transformed_array) for legitimate equivalence group G_equiv(T).

    For eigensolver matrices (`EIGEN_NONDEGENERATE_BASIS` or `EIGENSPACE` with `eigvals`),
    strictly respects exact eigenvalue grouping (tol=1e-12) so every variant preserves
    `H @ V' == V' @ diag(eigvals)` with ZERO cross-group mixing!
    """
    a = _np.asarray(orig_arr, dtype=complex)
    if contract == "CONTRACT_UNCERTAIN" and a.ndim == 2 and a.shape[1] >= 2:
        # 2D eigensolver matrix with unknown or near-degenerate spectrum: NEVER apply cross-column rotation!
        return []
    if contract in ("PURE_STATE", "EIGENVECTOR", "STANDALONE_CIRCUIT", "CONTRACT_UNCERTAIN"):
        return [
            ("global_phase_0.73", _np.exp(1j * 0.73) * a),
            ("global_phase_-1.29", _np.exp(-1j * 1.29) * a),
        ]
    if contract == "EIGEN_NONDEGENERATE_BASIS" and a.ndim == 2 and a.shape[1] >= 1:
        k = a.shape[1]
        ph1 = _np.exp(1j * (0.73 + 0.41 * _np.arange(k)))
        ph2 = _np.exp(1j * (-1.29 + 0.53 * _np.arange(k)))
        return [
            ("per_col_phase_1", a * ph1[_np.newaxis, :]),
            ("per_col_phase_2", a * ph2[_np.newaxis, :]),
        ]
    if contract == "EIGENSPACE" and a.ndim == 2 and a.shape[1] >= 2:
        if eigvals is not None and _np.asarray(eigvals).ravel().size == a.shape[1]:
            groups = _group_eigenvalue_indices(eigvals, tol=1e-12)
            v1 = _np.array(a, dtype=complex, copy=True)
            v2 = _np.array(a, dtype=complex, copy=True)
            for gi, grp in enumerate(groups):
                if len(grp) == 1:
                    col = grp[0]
                    v1[:, col] = _np.exp(1j * (0.73 + 0.41 * gi)) * v1[:, col]
                    v2[:, col] = _np.exp(1j * (-1.29 + 0.53 * gi)) * v2[:, col]
                else:
                    U1 = _kraus_mixing_unitary(len(grp), alpha=0.67 + 0.11 * gi, phi=0.91)
                    U2 = _kraus_mixing_unitary(len(grp), alpha=1.13 + 0.07 * gi, phi=-0.47)
                    v1[:, grp] = v1[:, grp] @ U1
                    v2[:, grp] = v2[:, grp] @ U2
            return [
                ("block_eigenspace_U1", v1),
                ("block_eigenspace_U2", v2),
            ]
        # Explicit pre-sliced single degenerate eigensubspace (no eigvals needed)
        m = a.shape[1]
        U1 = _kraus_mixing_unitary(m, alpha=0.67, phi=0.91)
        U2 = _kraus_mixing_unitary(m, alpha=1.13, phi=-0.47)
        return [
            ("subspace_unitary_U1", a @ U1),
            ("subspace_unitary_U2", a @ U2),
        ]
    if contract == "KRAUS_CHANNEL" and a.ndim == 3:
        r = a.shape[0]
        W1 = _kraus_mixing_unitary(r, alpha=0.61, phi=0.83)
        W2 = _kraus_mixing_unitary(r, alpha=1.07, phi=-0.52)
        k1 = _np.tensordot(W1, a, axes=([1], [0]))
        k2 = _np.tensordot(W2, a, axes=([1], [0]))
        return [("kraus_mix_W1", k1), ("kraus_mix_W2", k2)]
    if contract == "KRAUS_CHANNEL" and a.ndim == 4 and a.shape[0] == 2:
        r = a.shape[1]
        W1 = _kraus_mixing_unitary(r, alpha=0.61, phi=0.83)
        W2 = _kraus_mixing_unitary(r, alpha=1.07, phi=-0.52)
        k1 = _np.stack([_np.tensordot(W1, a[0], axes=([1], [0])), _np.tensordot(W1, a[1], axes=([1], [0]))], axis=0)
        k2 = _np.stack([_np.tensordot(W2, a[0], axes=([1], [0])), _np.tensordot(W2, a[1], axes=([1], [0]))], axis=0)
        return [("kraus_twosided_mix_W1", k1), ("kraus_twosided_mix_W2", k2)]
    return []


def select_admissible_observables(
    contract,
    orig_arr,
    fault_arrs,
    access_expr="res",
    max_observables=3,
    eps_equiv=1e-6,
    delta_fault=1e-4,
    eigvals=None,
    _return_eval_fns=False,
):
    """Contract-aware two-sided witness selection via greedy minimum-cost set cover.

    Args:
        contract: output contract class from `infer_output_contract`.
        orig_arr: original runtime array (or 3D Kraus stack `(r, d_out, d_in)`).
        fault_arrs: dict `{probe_name: perturbed_arr}` of surviving fault perturbations.
        access_expr: Python expression yielding the array from `res` (e.g. `Operator(res).data`).
        max_observables: maximum observables selected by greedy set cover.
        eps_equiv: maximum allowed shift under legitimate equivalence `G_equiv(T)`.
        delta_fault: minimum required shift under a target fault perturbation `tau`.
        eigvals: optional 1D eigenvalue array when `orig_arr` is an eigenvector matrix.

    Returns:
        dict with `contract`, `witness_status`, `selected_observables`, `covered_probes`,
        `uncovered_probes`, `equiv_transforms_checked`, `candidates_evaluated`,
        `rejected_equiv_sensitive`, `rejected_fault_insensitive`.
    """
    a0 = _np.asarray(orig_arr, dtype=complex)
    faults = {k: _np.asarray(v, dtype=complex) for k, v in (fault_arrs or {}).items()}
    equivs = generate_equiv_variants(contract, a0, eigvals=eigvals)
    equiv_labels = [lbl for lbl, _ in equivs]

    # Build candidate observable functions: (name, family, cost, fn(arr)->complex/float, code_expr)
    candidates = []

    if contract == "CONTRACT_UNCERTAIN" and a0.ndim == 2 and a0.shape[1] >= 2:
        # 2D eigensolver matrix with unknown or near-degenerate eigenvalues (e.g. H=diag(0, 5e-9)):
        # NEVER flatten to a 1D ket or apply unverified cross-column rotations!
        return {
            "contract": contract,
            "witness_status": "CONTRACT_UNCERTAIN_NO_ROTATION",
            "equiv_transforms_checked": equiv_labels,
            "candidates_evaluated": 0,
            "rejected_equiv_sensitive": [],
            "rejected_fault_insensitive": 0,
            "selected_observables": [],
            "covered_probes": [],
            "uncovered_probes": sorted(faults.keys()),
        }

    if contract in ("PURE_STATE", "EIGENVECTOR", "CONTRACT_UNCERTAIN"):
        v0 = a0.ravel()
        d = v0.size
        # 1) Pauli expectations (lowest cost, maximally interpretable, algebraically U(1)-invariant!)
        for plbl in _candidate_pauli_labels(d):
            P = _pauli_from_label(plbl)
            p_code = _pauli_code_expr(plbl)
            def _make_pauli_state(Pmat):
                def _ev(arr):
                    v = arr.ravel()
                    return float(_np.real(_np.vdot(v, Pmat @ v)))
                return _ev
            candidates.append((
                f"Pauli<{plbl}>",
                "pauli_expectation",
                1.0,
                _make_pauli_state(P),
                f"np.real(np.vdot(np.asarray({access_expr}).ravel(), {p_code} @ np.asarray({access_expr}).ravel()))",
            ))

        # 2) Gauge-invariant projector / bilinear coherence rho[i,j] = v[i] * conj(v[j]) (arbitrary dimension d!)
        rho0 = _np.outer(v0, v0.conj())
        best_pairs = {}
        for pname, fa in faults.items():
            fv = fa.ravel()
            if fv.size == d:
                frho = _np.outer(fv, fv.conj())
                df = _np.abs(frho - rho0)
                for fi in _np.argsort(-df.ravel())[:4]:
                    dv = float(df.ravel()[fi])
                    if dv <= 1e-7:
                        break
                    ij = tuple(int(c) for c in _np.unravel_index(int(fi), (d, d)))
                    if dv > best_pairs.get(ij, 0.0):
                        best_pairs[ij] = dv
        for (i, j), _ in sorted(best_pairs.items(), key=lambda kv: -kv[1])[:4]:
            def _make_bilin_state(ii, jj):
                def _ev(arr):
                    v = arr.ravel()
                    return complex(v[ii] * _np.conj(v[jj]))
                return _ev
            candidates.append((
                f"Projector[{i},{j}]",
                "gauge_invariant_projector",
                1.6,
                _make_bilin_state(i, j),
                f"(np.asarray({access_expr}).ravel()[{i}] * np.conj(np.asarray({access_expr}).ravel()[{j}]))",
            ))

        # 3) Raw top-1 coordinate (evaluated honestly so admissibility filter rejects it under G_equiv!)
        if faults:
            first_f = next(iter(faults.values())).ravel()
            if first_f.size == d:
                idx_max = int(_np.argmax(_np.abs(first_f - v0)))
                def _make_raw_vec(ii):
                    return lambda arr: complex(arr.ravel()[ii])
                candidates.append((
                    f"RawCoord[{idx_max}]",
                    "raw_coordinate",
                    2.5,
                    _make_raw_vec(idx_max),
                    f"np.asarray({access_expr}).ravel()[{idx_max}]",
                ))

    elif contract in ("EIGENSPACE", "EIGEN_NONDEGENERATE_BASIS") and a0.ndim == 2 and a0.shape[1] >= 1:
        # Per-eigenvalue-group projector P_g = V[:, g] @ V[:, g].conj().T:
        #   - For non-degenerate group |g|=1: rank-1 projector v_j v_j† (invariant to per-column phase e^{i*theta_j}, catches swaps & conj!)
        #   - For degenerate group |g|>=2: subspace projector sum_{j in g} v_j v_j† (invariant to ALL U in U(|g|), catches cross-group swaps & conj!)
        d, k = a0.shape
        if eigvals is not None and _np.asarray(eigvals).ravel().size == k:
            eig_groups = _group_eigenvalue_indices(eigvals)
        elif contract == "EIGEN_NONDEGENERATE_BASIS":
            eig_groups = [[j] for j in range(k)]
        else:
            eig_groups = [list(range(k))]

        single_slice_only = (len(eig_groups) == 1 and len(eig_groups[0]) == k and eigvals is None)
        for grp in eig_groups:
            g_tag = "" if single_slice_only else f"g={grp}"
            cols_expr = f"np.asarray({access_expr})" if single_slice_only else f"np.asarray({access_expr})[:, {grp}]"
            V0_g = a0[:, grp]
            P0_g = V0_g @ V0_g.conj().T

            # 1) Group subspace Pauli trace Tr(P_g @ P) for small Hilbert dims
            for plbl in _candidate_pauli_labels(d):
                Pm = _pauli_from_label(plbl)
                p_code = _pauli_code_expr(plbl)
                def _make_grp_pauli(Pmat, cols):
                    def _ev(arr):
                        Vg = arr[:, cols]
                        return float(_np.real(_np.trace((Vg @ Vg.conj().T) @ Pmat)))
                    return _ev
                nm = f"SubspacePauli<{plbl}>" if not g_tag else f"SubspacePauli[{g_tag}]<{plbl}>"
                candidates.append((
                    nm,
                    "subspace_pauli_trace",
                    1.0,
                    _make_grp_pauli(Pm, grp),
                    f"np.real(np.trace(({cols_expr} @ {cols_expr}.conj().T) @ {p_code}))",
                ))

            # 2) Group projector matrix entries P_g[i,j] = (V_g @ V_g†)[i,j]
            best_sp = {}
            for pname, fa in faults.items():
                if fa.shape == a0.shape:
                    Vf_g = fa[:, grp]
                    Pf_g = Vf_g @ Vf_g.conj().T
                    df = _np.abs(Pf_g - P0_g)
                    for fi in _np.argsort(-df.ravel())[:6]:
                        dv = float(df.ravel()[fi])
                        if dv <= 1e-7:
                            break
                        ij = tuple(int(c) for c in _np.unravel_index(int(fi), (d, d)))
                        if dv > best_sp.get(ij, 0.0):
                            best_sp[ij] = dv
            for (i, j), _ in sorted(best_sp.items(), key=lambda kv: -kv[1])[:4]:
                def _make_grp_proj(ii, jj, cols):
                    def _ev(arr):
                        Vg = arr[:, cols]
                        return complex((Vg @ Vg.conj().T)[ii, jj])
                    return _ev
                nm = f"SubspaceProjector[{i},{j}]" if not g_tag else f"SubspaceProjector[{g_tag}][{i},{j}]"
                candidates.append((
                    nm,
                    "subspace_projector",
                    1.4,
                    _make_grp_proj(i, j, grp),
                    f"({cols_expr} @ {cols_expr}.conj().T)[{i}, {j}]",
                ))

        # 3) Fragile single-column rank-1 projector inside a degenerate group + raw coordinate
        #    (tested honestly so admissibility filter rejects them under U(m) / U(1)!)
        deg_grps = [g for g in eig_groups if len(g) >= 2]
        if deg_grps:
            c0 = deg_grps[0][0]
            candidates.append((
                "SingleEigProj[0,1]" if d > 1 else "SingleEigProj[0,0]",
                "single_eigenvector_projector_fragile",
                2.2,
                (lambda arr, cc=c0: complex(arr[0, cc] * _np.conj(arr[1, cc]))) if d > 1 else (lambda arr, cc=c0: complex(arr[0, cc] * _np.conj(arr[0, cc]))),
                f"(np.asarray({access_expr})[0, {c0}] * np.conj(np.asarray({access_expr})[1, {c0}]))" if d > 1 else f"abs(np.asarray({access_expr})[0, {c0}])**2",
            ))
        candidates.append((
            "RawEigVec[0,0]",
            "raw_coordinate",
            2.5,
            lambda arr: complex(arr[0, 0]),
            f"np.asarray({access_expr})[0, 0]",
        ))

    elif contract in ("STANDALONE_CIRCUIT", "FIXED_UNITARY"):
        d = a0.shape[0]
        # 1) Heisenberg Pauli transfer matrix Re Tr(U† P U Q) / d (global-phase invariant!)
        if a0.ndim == 2 and a0.shape[0] == a0.shape[1] and d in (2, 4, 8):
            plbls = _candidate_pauli_labels(d)
            if d == 2:
                pairs = [("Y", "X"), ("X", "Y"), ("Y", "Z"), ("Z", "Y"), ("X", "Z"), ("Z", "X"), ("Y", "Y"), ("X", "X"), ("Z", "Z")]
            elif d == 4:
                pairs = [
                    ("IY", "IX"), ("IX", "IY"), ("YI", "XI"), ("XI", "YI"),
                    ("IY", "IZ"), ("IZ", "IY"), ("YI", "ZI"), ("ZI", "YI"),
                    ("XY", "XZ"), ("YZ", "XZ"), ("YX", "ZX"), ("IY", "YI"), ("IX", "ZI"),
                ]
            else:
                pairs = [("IIY", "IIX"), ("IIX", "IIY"), ("IYI", "IIZ"), ("YII", "IIX"), ("XYI", "IIZ")]
            for p_l, q_l in pairs:
                Pm, Qm = _pauli_from_label(p_l), _pauli_from_label(q_l)
                p_c, q_c = _pauli_code_expr(p_l), _pauli_code_expr(q_l)
                def _make_heis(Pmat, Qmat, dim_u):
                    def _ev(arr):
                        return float(_np.real(_np.trace(arr.conj().T @ Pmat @ arr @ Qmat)) / dim_u)
                    return _ev
                candidates.append((
                    f"Heisenberg({p_l},{q_l})",
                    "heisenberg_pauli",
                    1.0,
                    _make_heis(Pm, Qm, d),
                    f"np.real(np.trace(np.asarray({access_expr}).conj().T @ {p_c} @ np.asarray({access_expr}) @ {q_c})) / {d}",
                ))

        # 2) Gauge-invariant bilinear unitary entry U[i,j] * conj(U[p,q]) anchored at max |U[p,q]|!
        if a0.ndim == 2 and a0.size > 0:
            anc_flat = int(_np.argmax(_np.abs(a0.ravel())))
            ap, aq = (int(c) for c in _np.unravel_index(anc_flat, a0.shape))
            base_bilin = a0 * _np.conj(a0[ap, aq])
            best_b = {}
            for pname, fa in faults.items():
                if fa.shape == a0.shape:
                    fb = fa * _np.conj(fa[ap, aq])
                    df = _np.abs(fb - base_bilin)
                    for fi in _np.argsort(-df.ravel())[:4]:
                        dv = float(df.ravel()[fi])
                        if dv <= 1e-7:
                            break
                        ij = tuple(int(c) for c in _np.unravel_index(int(fi), a0.shape))
                        if dv > best_b.get(ij, 0.0):
                            best_b[ij] = dv
            for (i, j), _ in sorted(best_b.items(), key=lambda kv: -kv[1])[:4]:
                def _make_bilin_u(ii, jj, pp, qq):
                    return lambda arr: complex(arr[ii, jj] * _np.conj(arr[pp, qq]))
                candidates.append((
                    f"GaugeBilinear[{i},{j}]*conj[{ap},{aq}]",
                    "gauge_invariant_bilinear",
                    1.6,
                    _make_bilin_u(i, j, ap, aq),
                    f"(np.asarray({access_expr})[{i}, {j}] * np.conj(np.asarray({access_expr})[{ap}, {aq}]))",
                ))

            # 3) Raw top-2 coordinates (REJECTED by admissibility filter on STANDALONE_CIRCUIT, ALLOWED on FIXED_UNITARY!)
            best_raw = {}
            for pname, fa in faults.items():
                if fa.shape == a0.shape:
                    df = _np.abs(fa - a0)
                    for fi in _np.argsort(-df.ravel())[:2]:
                        dv = float(df.ravel()[fi])
                        if dv <= 1e-7:
                            break
                        ij = tuple(int(c) for c in _np.unravel_index(int(fi), a0.shape))
                        if dv > best_raw.get(ij, 0.0):
                            best_raw[ij] = dv
            for (i, j), _ in sorted(best_raw.items(), key=lambda kv: -kv[1])[:2]:
                def _make_raw_u(ii, jj):
                    return lambda arr: complex(arr[ii, jj])
                candidates.append((
                    f"RawCoord[{i},{j}]",
                    "raw_coordinate",
                    2.2,
                    _make_raw_u(i, j),
                    f"np.asarray({access_expr})[{i}, {j}]",
                ))

    elif contract == "KRAUS_CHANNEL" and (a0.ndim == 3 or (a0.ndim == 4 and a0.shape[0] == 2)):
        is_twosided = (a0.ndim == 4)
        r, d_out, d_in = (a0.shape[1], a0.shape[2], a0.shape[3]) if is_twosided else a0.shape
        res_obj_expr = access_expr[:-5] if access_expr.endswith(".data") else access_expr
        # 1) Action on deterministic complex probe density matrix -> Pauli expectation (Kraus-mixing invariant!)
        rho_p = _canonical_complex_probe_dm(d_in)
        rho_p_expr = (
            "(lambda _v: 0.7 * np.outer(_v / np.linalg.norm(_v), (_v / np.linalg.norm(_v)).conj()) "
            f"+ 0.3 * np.eye({d_in}, dtype=complex) / {d_in})("
            f"np.array([np.exp(1j * (0.71 * k + 0.19 * k * k)) * (1.0 + 0.3 * k) for k in range({d_in})], dtype=complex))"
        )
        if d_out in (2, 4, 8):
            for plbl in _candidate_pauli_labels(d_out):
                Pm = _pauli_from_label(plbl)
                def _make_kraus_pauli(Pmat, rhop, two_s):
                    def _ev(k_stack):
                        out_dm = _kraus_apply_dm(k_stack, rhop)
                        val = _np.trace(out_dm @ Pmat)
                        return complex(val) if two_s else float(_np.real(val))
                    return _ev
                expr_act = (
                    f"(lambda _rho: complex(np.trace(sum(np.asarray(Kl, dtype=complex) @ _rho @ np.asarray(Kr, dtype=complex).conj().T for Kl, Kr in zip({access_expr}[0], {access_expr}[1])) @ {_pauli_code_expr(plbl)})))({rho_p_expr})"
                    if is_twosided
                    else f"(lambda _rho: float(np.real(np.trace(sum(np.asarray(K, dtype=complex) @ _rho @ np.asarray(K, dtype=complex).conj().T for K in ({access_expr}[0] if isinstance({access_expr}, tuple) else {access_expr})) @ {_pauli_code_expr(plbl)}))))({rho_p_expr})"
                )
                candidates.append((
                    f"ChannelAction<{plbl}>",
                    "channel_pauli_action",
                    1.0,
                    _make_kraus_pauli(Pm, rho_p, is_twosided),
                    expr_act,
                ))
        # 2) Choi matrix entries (100% Kraus-mixing invariant for ANY single-sided or generalized two-sided Kraus!)
        choi0 = _kraus_to_choi(a0)
        best_c = {}
        for pname, fa in faults.items():
            if fa.shape == a0.shape:
                cf = _kraus_to_choi(fa)
                df = _np.abs(cf - choi0)
                for fi in _np.argsort(-df.ravel())[:4]:
                    dv = float(df.ravel()[fi])
                    if dv <= 1e-7:
                        break
                    ij = tuple(int(c) for c in _np.unravel_index(int(fi), choi0.shape))
                    if dv > best_c.get(ij, 0.0):
                        best_c[ij] = dv
        for (i, j), _ in sorted(best_c.items(), key=lambda kv: -kv[1])[:4]:
            def _make_choi_ij(ii, jj):
                return lambda k_stack: complex(_kraus_to_choi(k_stack)[ii, jj])
            candidates.append((
                f"Choi[{i},{j}]",
                "choi_matrix_entry",
                1.4,
                _make_choi_ij(i, j),
                f"Choi({res_obj_expr}).data[{i}, {j}]",
            ))
        # 3) Raw Kraus[0][i,j] (tested honestly so admissibility filter rejects it under Kraus mixing!)
        if r >= 1:
            def _make_raw_k0(two_s):
                return (lambda k_stack: complex(k_stack[0, 0, 0, 0])) if two_s else (lambda k_stack: complex(k_stack[0, 0, 0]))
            candidates.append((
                "RawKraus[0][0,0]",
                "raw_coordinate",
                2.5,
                _make_raw_k0(is_twosided),
                f"{access_expr}[0][0][0, 0]" if is_twosided else f"{access_expr}[0][0, 0]",
            ))

    elif contract == "DENSITY_MATRIX" and a0.ndim == 2:
        d = a0.shape[0]
        # 1) Pauli expectations (cost 1.0)
        for plbl in _candidate_pauli_labels(d):
            Pm = _pauli_from_label(plbl)
            p_code = _pauli_code_expr(plbl)
            def _make_dm_pauli(Pmat):
                return lambda arr: float(_np.real(_np.trace(arr @ Pmat)))
            candidates.append((
                f"Pauli<{plbl}>",
                "pauli_expectation",
                1.0,
                _make_dm_pauli(Pm),
                f"np.real(np.trace(np.asarray({access_expr}) @ {p_code}))",
            ))
        # 2) Antisymmetric Hermitian imaginary-coherence 2*Im(rho[i,j]) (cost 1.4, works for any d!)
        best_dm = {}
        for pname, fa in faults.items():
            if fa.shape == a0.shape:
                df = _np.abs(fa - a0)
                for fi in _np.argsort(-df.ravel())[:6]:
                    dv = float(df.ravel()[fi])
                    if dv <= 1e-7:
                        break
                    ij = tuple(int(c) for c in _np.unravel_index(int(fi), a0.shape))
                    if dv > best_dm.get(ij, 0.0):
                        best_dm[ij] = dv
        for (i, j), _ in sorted(best_dm.items(), key=lambda kv: -kv[1])[:4]:
            if i != j:
                def _make_dm_im(ii, jj):
                    return lambda arr: float(2.0 * _np.imag(arr[ii, jj]))
                candidates.append((
                    f"HermitianImProbe[{i},{j}]",
                    "hermitian_observable",
                    1.4,
                    _make_dm_im(i, j),
                    f"float(2.0 * np.imag(np.asarray({access_expr})[{i}, {j}]))",
                ))
            def _make_dm_coord(ii, jj):
                return lambda arr: complex(arr[ii, jj])
            candidates.append((
                f"Coord[{i},{j}]",
                "fixed_basis_coordinate",
                2.0,
                _make_dm_coord(i, j),
                f"{access_expr}[{i}, {j}]",
            ))

    else:
        # SUPEROP_OR_QOBJEVO / FIXED_ARRAY_OR_SCALAR
        if a0.ndim == 0:
            candidates.append((
                "ScalarValue",
                "exact_scalar",
                1.0,
                lambda arr: complex(arr.item()) if _np.iscomplexobj(arr) else float(_np.real(arr.item())),
                f"{access_expr}",
            ))
        else:
            if a0.ndim == 2 and a0.shape[0] == a0.shape[1] and a0.shape[0] in (2, 4, 8):
                d = a0.shape[0]
                for plbl in _candidate_pauli_labels(d):
                    Pm = _pauli_from_label(plbl)
                    p_code = _pauli_code_expr(plbl)
                    def _make_op_pauli(Pmat, dim_o):
                        return lambda arr: complex(_np.trace(arr @ Pmat) / dim_o)
                    candidates.append((
                        f"PauliTrace<{plbl}>",
                        "pauli_trace_observable",
                        1.2,
                        _make_op_pauli(Pm, d),
                        f"np.trace(np.asarray({access_expr}) @ {p_code}) / {d}",
                    ))
            best_c = {}
            for pname, fa in faults.items():
                if fa.shape == a0.shape:
                    df = _np.abs(fa - a0)
                    for fi in _np.argsort(-df.ravel())[:6]:
                        dv = float(df.ravel()[fi])
                        if dv <= 1e-7:
                            break
                        coord = tuple(int(c) for c in _np.unravel_index(int(fi), a0.shape))
                        if dv > best_c.get(coord, 0.0):
                            best_c[coord] = dv
            for coord, _ in sorted(best_c.items(), key=lambda kv: -kv[1])[:6]:
                c_idx = ", ".join(str(x) for x in coord)
                def _make_arr_coord(cc):
                    return lambda arr: complex(arr[cc])
                candidates.append((
                    f"Coord[{c_idx}]",
                    "fixed_basis_coordinate",
                    1.8,
                    _make_arr_coord(coord),
                    f"{access_expr}[{c_idx}]",
                ))

    # --- Two-Sided Admissibility Filter ---
    # Explicitly tag algebraic-proof tier vs finite-sample verification vs exact fixed contract!
    _ALGEBRAICALLY_INVARIANT_FAMILIES = {
        "pauli_expectation",
        "gauge_invariant_projector",
        "subspace_pauli_trace",
        "subspace_projector",
        "heisenberg_pauli",
        "gauge_invariant_bilinear",
        "channel_pauli_action",
        "choi_matrix_entry",
    }
    admissible = []
    admissible_fn_by_name = {}
    rejected_equiv = []
    rejected_insens = 0

    for name, family, cost, fn_ev, expr_str in candidates:
        try:
            v0 = fn_ev(a0)
        except Exception:
            continue
        if not _math.isfinite(abs(v0)):
            continue
        scale0 = max(abs(v0), 1.0)

        # (a) Equivalence-stability check across ALL g in G_equiv(T)
        max_eq_err = 0.0
        eq_ok = True
        for _, ea in equivs:
            try:
                ve = fn_ev(ea)
                err = abs(ve - v0)
                if err > max_eq_err:
                    max_eq_err = err
                if not _math.isfinite(err) or err > eps_equiv * scale0:
                    eq_ok = False
            except Exception:
                eq_ok = False
                break
        if not eq_ok:
            rejected_equiv.append({
                "name": name, "family": family, "max_equiv_err": round(float(max_eq_err), 6),
            })
            continue

        # (b) Fault-sensitivity check across surviving fault perturbations S_surv
        cov_deltas = {}
        for pname, fa in faults.items():
            try:
                vf = fn_ev(fa)
                df = abs(vf - v0)
                if _math.isfinite(df) and df > delta_fault * scale0:
                    cov_deltas[pname] = {"pert": _fmt_obs_val(vf), "delta": round(float(df), 6)}
            except Exception:
                continue
        if not cov_deltas:
            rejected_insens += 1
            continue

        if not equivs:
            inv_tier = "FIXED_CONTRACT_EXACT"
        elif family in _ALGEBRAICALLY_INVARIANT_FAMILIES:
            inv_tier = "ALGEBRAICALLY_INVARIANT_CONSERVATIVE" if contract == "CONTRACT_UNCERTAIN" else "ALGEBRAICALLY_INVARIANT"
        else:
            inv_tier = "FINITE_SAMPLE_VERIFIED"

        admissible_fn_by_name[name] = fn_ev
        admissible.append({
            "name": name,
            "family": family,
            "invariance_tier": inv_tier,
            "cost": cost,
            "expr": expr_str,
            "orig": _fmt_obs_val(v0),
            "orig_complex": [float(_np.real(v0)), float(_np.imag(v0))],
            "max_equiv_err": round(float(max_eq_err), 10),
            "fault_deltas": cov_deltas,
        })

    # --- Greedy Minimum-Cost Set Cover over S_surv + Multi-Component Diversity Fill ---
    uncovered = set(faults.keys())
    selected = []
    used_names = set()
    # Phase A: Cover all uncovered surviving fault probes with minimum cost
    while uncovered and len(selected) < max_observables:
        best_cand = None
        best_score = None
        for c in admissible:
            if c["name"] in used_names:
                continue
            newly = set(c["fault_deltas"].keys()) & uncovered
            if not newly:
                continue
            max_d = max(c["fault_deltas"][p]["delta"] for p in newly)
            sc = (len(newly) / c["cost"], -c["cost"], min(max_d, 10.0))
            if best_score is None or sc > best_score:
                best_score = sc
                best_cand = c
        if best_cand is None:
            break
        newly = sorted(set(best_cand["fault_deltas"].keys()) & uncovered)
        sel_item = dict(best_cand)
        sel_item["covered_probes"] = newly
        sel_item["max_fault_delta"] = max(best_cand["fault_deltas"][p]["delta"] for p in newly)
        selected.append(sel_item)
        used_names.add(best_cand["name"])
        uncovered -= set(newly)

    # Phase B: For multi-component vectors/matrices (e.g., 12-dim gradient or 4x4 superoperator),
    # fill up to `max_observables` (3) with additional distinct admissible observables so
    # multi-component outputs are not collapsed to a single scalar coordinate!
    if a0.ndim >= 1 and a0.size >= 4 and len(selected) < max_observables:
        remaining_adm = [c for c in admissible if c["name"] not in used_names]
        remaining_adm.sort(
            key=lambda c: (
                c["cost"],
                -len(c["fault_deltas"]),
                -max((v["delta"] for v in c["fault_deltas"].values()), default=0.0),
            )
        )
        for c in remaining_adm:
            if len(selected) >= max_observables:
                break
            cov_p = sorted(c["fault_deltas"].keys())
            sel_item = dict(c)
            sel_item["covered_probes"] = cov_p
            sel_item["max_fault_delta"] = max((v["delta"] for v in c["fault_deltas"].values()), default=0.0)
            selected.append(sel_item)
            used_names.add(c["name"])

    covered_all = sorted(set(faults.keys()) - uncovered)
    status = "ADMISSIBLE_SELECTED" if selected else "NO_ADMISSIBLE_WITNESS"
    res_out = {
        "contract": contract,
        "witness_status": status,
        "equiv_transforms_checked": equiv_labels,
        "candidates_evaluated": len(candidates),
        "rejected_equiv_sensitive": rejected_equiv,
        "rejected_fault_insensitive": rejected_insens,
        "selected_observables": selected,
        "covered_probes": covered_all,
        "uncovered_probes": sorted(uncovered),
    }
    if _return_eval_fns:
        res_out["_selected_eval_fns"] = [admissible_fn_by_name[s["name"]] for s in selected if s["name"] in admissible_fn_by_name]
    return res_out


def compare_fixed_vs_adaptive_on_trace(
    contract,
    orig_arr,
    fault_arrs,
    access_expr="res",
    eigvals=None,
    eps_equiv=1e-6,
    delta_fault=1e-4,
    adaptive_res=None,
    adaptive_ms=None,
    adaptive_eval_fns=None,
):
    """Strictly paired trace-level comparison of Static Fixed-Contract assertion vs Stage 3a Greedy Selection
    on the EXACT SAME (contract, orig_arr, fault_arrs, eigvals) runtime call snapshot!

    Separates:
      - `adaptive_select_ms`: Stage 3a candidate search + greedy set-cover selection time
      - `adaptive_eval_ms`  : runtime cost of evaluating ONLY the selected <=3 assertions on the same inputs
      - `fixed_eval_ms`     : runtime cost of evaluating the static fixed-contract assertion on the same inputs
    """
    import time as _tm
    a0 = _np.asarray(orig_arr, dtype=complex)
    faults = {k: _np.asarray(v, dtype=complex) for k, v in (fault_arrs or {}).items()}
    equivs = generate_equiv_variants(contract, a0, eigvals=eigvals)

    # 1) Measure Adaptive Stage 3a selection time (or reuse already-computed result + wall ms)
    if adaptive_res is None:
        t_a = _tm.perf_counter()
        adaptive_res = select_admissible_observables(
            contract=contract, orig_arr=a0, fault_arrs=faults,
            access_expr=access_expr, max_observables=3,
            eps_equiv=eps_equiv, delta_fault=delta_fault, eigvals=eigvals,
            _return_eval_fns=True,
        )
        adaptive_ms = round((_tm.perf_counter() - t_a) * 1000.0, 3)
        adaptive_eval_fns = adaptive_res.pop("_selected_eval_fns", [])
    else:
        if adaptive_ms is None:
            adaptive_ms = 0.0
        if adaptive_eval_fns is None:
            adaptive_eval_fns = adaptive_res.pop("_selected_eval_fns", [])

    # 1b) Measure ONLY post-selection assertion evaluation time of the selected <=3 observables
    #     on the exact same (a0, equivs, faults) loop as the fixed-contract baseline!
    t_ae = _tm.perf_counter()
    if adaptive_eval_fns:
        try:
            ref_vals = [fn(a0) for fn in adaptive_eval_fns]
            for _, ea in equivs:
                _ = [abs(fn(ea) - r0) for fn, r0 in zip(adaptive_eval_fns, ref_vals)]
            for pname, fa in faults.items():
                if fa.shape == a0.shape:
                    _ = [abs(fn(fa) - r0) for fn, r0 in zip(adaptive_eval_fns, ref_vals)]
        except Exception:
            pass
    adaptive_eval_ms = round((_tm.perf_counter() - t_ae) * 1000.0, 3)

    # 2) Measure Static Fixed-Contract Baseline on identical (orig_arr, equivs, faults)
    t_f = _tm.perf_counter()
    fixed_rule = "exact_array"
    fixed_scalar_checks = int(a0.size)

    def _fixed_eval(arr):
        arr_c = _np.asarray(arr, dtype=complex)
        if contract in ("PURE_STATE", "EIGENVECTOR") or (contract == "CONTRACT_UNCERTAIN" and arr_c.ndim == 1):
            v = arr_c.ravel()
            return _np.outer(v, v.conj())
        if contract in ("EIGEN_NONDEGENERATE_BASIS", "EIGENSPACE") and arr_c.ndim == 2:
            if eigvals is not None and _np.asarray(eigvals).ravel().size == arr_c.shape[1]:
                grps = _group_eigenvalue_indices(eigvals, tol=1e-12)
            elif contract == "EIGEN_NONDEGENERATE_BASIS":
                grps = [[i] for i in range(arr_c.shape[1])]
            else:
                grps = [list(range(arr_c.shape[1]))]
            return _np.stack([arr_c[:, g] @ arr_c[:, g].conj().T for g in grps], axis=0)
        if contract == "STANDALONE_CIRCUIT" and arr_c.ndim == 2 and arr_c.shape[0] == arr_c.shape[1]:
            # Normalized HS overlap |Tr(U_ref^dag U)| / d (1 scalar check, global-phase invariant)
            return _np.array([abs(_np.trace(a0.conj().T @ arr_c)) / max(a0.shape[0], 1)], dtype=float)
        if contract == "KRAUS_CHANNEL" and (arr_c.ndim == 3 or (arr_c.ndim == 4 and arr_c.shape[0] == 2)):
            return _kraus_to_choi(arr_c)
        return arr_c

    if contract in ("PURE_STATE", "EIGENVECTOR") or (contract == "CONTRACT_UNCERTAIN" and a0.ndim == 1):
        fixed_rule = "full_rank1_projector"
    elif contract in ("EIGEN_NONDEGENERATE_BASIS", "EIGENSPACE") and a0.ndim == 2:
        fixed_rule = "full_per_group_projectors"
    elif contract == "STANDALONE_CIRCUIT" and a0.ndim == 2 and a0.shape[0] == a0.shape[1]:
        fixed_rule = "hs_normalized_overlap"
    elif contract == "KRAUS_CHANNEL":
        fixed_rule = "full_choi_matrix"
    elif contract == "CONTRACT_UNCERTAIN" and a0.ndim == 2 and a0.shape[1] >= 2:
        fixed_rule = "contract_uncertain_skipped"

    fixed_covered = []
    fixed_equiv_max_err = 0.0
    fixed_equiv_ok = True
    if fixed_rule != "contract_uncertain_skipped":
        try:
            ref_obj = _fixed_eval(a0)
            fixed_scalar_checks = int(ref_obj.size)
            ref_scale = max(float(_np.linalg.norm(ref_obj)), 1.0)
            for _, ea in equivs:
                e_obj = _fixed_eval(ea)
                e_err = float(_np.linalg.norm(e_obj - ref_obj))
                if e_err > fixed_equiv_max_err:
                    fixed_equiv_max_err = e_err
                if e_err > eps_equiv * ref_scale:
                    fixed_equiv_ok = False
            if fixed_equiv_ok:
                for pname, fa in faults.items():
                    if fa.shape == a0.shape:
                        f_obj = _fixed_eval(fa)
                        f_diff = float(_np.linalg.norm(f_obj - ref_obj))
                        if f_diff > delta_fault * ref_scale:
                            fixed_covered.append(pname)
        except Exception:
            fixed_equiv_ok = False
    else:
        fixed_scalar_checks = 0
    fixed_ms = round((_tm.perf_counter() - t_f) * 1000.0, 3)

    sel_obs = adaptive_res.get("selected_observables") or []
    local_pauli_cnt = sum(
        1 for o in sel_obs
        if o.get("family") in ("pauli_expectation", "subspace_pauli_trace", "heisenberg_pauli", "channel_pauli_action", "pauli_trace_observable")
    )
    adp_cov = sorted(adaptive_res.get("covered_probes") or [])
    fix_cov = sorted(fixed_covered)
    return {
        "contract": contract,
        "n_surviving_probes": len(faults),
        "fixed_rule": fixed_rule,
        "fixed_equiv_ok": fixed_equiv_ok,
        "fixed_equiv_max_err": round(float(fixed_equiv_max_err), 10),
        "fixed_covered_probes": fix_cov,
        "fixed_scalar_checks": fixed_scalar_checks,
        "fixed_eval_ms": fixed_ms,
        "adaptive_covered_probes": adp_cov,
        "adaptive_scalar_checks": len(sel_obs),
        "adaptive_local_pauli_count": local_pauli_cnt,
        "adaptive_select_ms": round(float(adaptive_ms), 3),
        "adaptive_eval_ms": round(float(adaptive_eval_ms), 3),
        "coverage_delta_adp_minus_fix": len(adp_cov) - len(fix_cov),
        "scalar_check_reduction": fixed_scalar_checks - len(sel_obs),
    }
'''

# Execute shared core in module namespace so unit tests & callers can directly import:
# `infer_output_contract`, `generate_equiv_variants`, `select_admissible_observables`,
# `REAL_MATRIX_GATES`, `CLIFFORD_GATES`, etc.!
exec(_OBSERVABLE_CORE_SRC, globals())


# ===========================================================================
# Subprocess Diagnostic Worker (Stage 1 + Stage 2 + Stage 3 Admissible Witness)
# ===========================================================================

DIAG_V5_WORKER = _OBSERVABLE_CORE_SRC + r'''

import copy, functools, hashlib, importlib, inspect, json, math, pickle, sys, time
import numpy as np
import pytest

cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.load(sys.stdin)
module_import = cfg["module_import"]
test_file = cfg["test_file"]
run_return_probes = bool(cfg.get("run_return_probes", True))
max_probe_fns = int(cfg.get("max_probe_fns", 16))
max_probe_total_sec = float(cfg.get("max_probe_total_sec", 12.0))
target_fns_filter = set(cfg.get("target_fns") or [])
stability_check_callers = set(cfg.get("stability_check_callers") or [])
stability_check_specs = list(cfg.get("stability_check_specs") or [])
run_stage3a = bool(cfg.get("run_stage3a", True))

stab_specs_by_pos = {}
for _sp in stability_check_specs:
    _pk = (str(_sp.get("nodeid", "")), str(_sp.get("fn", "")), int(_sp.get("call_idx", 0)))
    stab_specs_by_pos.setdefault(_pk, []).append(_sp)
stab_functions = {(nid, fn) for nid, fn, _ in stab_specs_by_pos}
input_mismatches = set()
stability_eval_results = {}  # call_site_id -> {obs_name: {"ok": bool, "val": [re, im], "err": str}}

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


def _extract_kraus_stack(v):
    tname = type(v).__name__
    mod = getattr(type(v), "__module__", "") or ""
    if tname == "Kraus" and "qiskit.quantum_info" in mod and hasattr(v, "data"):
        try:
            ks = v.data
            if isinstance(ks, tuple) and len(ks) == 2:
                k_left, k_right = ks
            else:
                k_left, k_right = ks, None
            if isinstance(k_left, list) and 1 <= len(k_left) <= 16:
                arrs_l = [np.asarray(k, dtype=complex) for k in k_left]
                if all(a.ndim == 2 and a.size <= 256 for a in arrs_l) and len({a.shape for a in arrs_l}) == 1:
                    if k_right is None:
                        return np.stack(arrs_l, axis=0)
                    if isinstance(k_right, list) and len(k_right) == len(k_left):
                        arrs_r = [np.asarray(k, dtype=complex) for k in k_right]
                        if all(a.ndim == 2 and a.size <= 256 for a in arrs_r) and len({a.shape for a in arrs_r}) == 1 and arrs_r[0].shape == arrs_l[0].shape:
                            return np.stack([np.stack(arrs_l, axis=0), np.stack(arrs_r, axis=0)], axis=0)
        except Exception:
            pass
    return None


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

    k_stack = _extract_kraus_stack(v)
    if k_stack is not None:
        return "kraus_channel", k_stack, {"type": qtype_name, "wrapper": "qiskit:Kraus", "access": ".data"}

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

    # Orthogonal circuit gate-set inspection: separate REAL-ONLY from CLIFFORD-ONLY!
    ckind = _is_circuit_obj(v)
    if ckind == "qiskit_circuit" and hasattr(v, "count_ops"):
        ops = {str(k).lower() for k in v.count_ops().keys()}
        unitary_ops = ops - NON_UNITARY_META_OPS
        has_complex = len(unitary_ops - REAL_MATRIX_GATES) > 0
        has_non_clifford = len(unitary_ops - CLIFFORD_GATES) > 0
        return "circuit", None, {
            "type": qtype_name, "ckind": ckind,
            "n_qubits": int(getattr(v, "num_qubits", 0)),
            "has_complex_gate": has_complex,
            "has_non_clifford_gate": has_non_clifford,
            "ops_sample": sorted(ops)[:8],
        }
    if ckind == "pl_tape":
        ops = {str(getattr(o, "name", type(o).__name__)).lower() for o in (getattr(v, "operations", []) or [])}
        unitary_ops = ops - NON_UNITARY_META_OPS
        has_complex = len(unitary_ops - REAL_MATRIX_GATES) > 0
        has_non_clifford = len(unitary_ops - CLIFFORD_GATES) > 0
        w = getattr(v, "wires", None)
        return "circuit", None, {
            "type": qtype_name, "ckind": ckind,
            "n_qubits": len(w) if w is not None else 0,
            "has_complex_gate": has_complex,
            "has_non_clifford_gate": has_non_clifford,
            "ops_sample": sorted(ops)[:8],
        }
    if ckind == "cirq_circuit" and hasattr(v, "all_operations"):
        ops = {str(type(getattr(o, "gate", o)).__name__).lower() for o in list(v.all_operations())[:30]}
        unitary_ops = ops - {"measurementgate", "resetchannel"}
        has_complex = any(k not in CIRQ_REAL_GATES for k in unitary_ops)
        has_non_clifford = any(k not in CIRQ_CLIFFORD_GATES for k in unitary_ops)
        return "circuit", None, {
            "type": qtype_name, "ckind": ckind,
            "n_qubits": len(v.all_qubits()),
            "has_complex_gate": has_complex,
            "has_non_clifford_gate": has_non_clifford,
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
    if tname == "Kraus" and "qiskit.quantum_info" in mod:
        try:
            from qiskit.quantum_info import Kraus
            if new_arr.ndim == 4 and new_arr.shape[0] == 2:
                k_l = [new_arr[0, i] for i in range(new_arr.shape[1])]
                k_r = [new_arr[1, i] for i in range(new_arr.shape[1])]
                return Kraus((k_l, k_r), input_dims=orig.input_dims(), output_dims=orig.output_dims())
            return Kraus([new_arr[i] for i in range(new_arr.shape[0])], input_dims=orig.input_dims(), output_dims=orig.output_dims())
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


def _pack_raw_witness(orig_arr, pert_arr, access_expr, ret_kind, type_qual):
    # The caller may mutate the returned array before observable selection runs.
    a0 = np.array(orig_arr, dtype=complex, copy=True)
    a1 = np.array(pert_arr, dtype=complex, copy=True)
    return {
        "orig_arr": a0,
        "pert_arr": a1,
        "access": access_expr,
        "ret_kind": ret_kind,
        "type_qual": type_qual,
        "shape": list(a0.shape),
        "fro_norm": round(float(np.linalg.norm(a0)), 8),
        "max_imag": round(float(np.max(np.abs(a0.imag))), 8) if np.iscomplexobj(a0) else 0.0,
    }


def _perturb_circuit_obj(orig, probe_name, access_prefix="res"):
    ckind = _is_circuit_obj(orig)
    if not ckind:
        return orig, False, "not_circuit", None
    tq = _qual_type_name(orig)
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
                    w = _pack_raw_witness(u0, u1, f"Operator({access_prefix}).data", "circuit_ret", tq)
                    return pert, True, f"applied_{ckind}", w
                except Exception:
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
            w = _pack_raw_witness(u0, u1, f"cirq.unitary({access_prefix})", "circuit_ret", tq)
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
            w = _pack_raw_witness(u0, u1, f"qml.matrix({access_prefix})", "circuit_ret", tq)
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
        w = _pack_raw_witness(a0, a1, f"{access_prefix}({t_eval}).full()", "qobjevo", _qual_type_name(orig))
        return pert, True, "applied_qobjevo", w
    except Exception:
        return orig, False, "qobjevo_err", None


def _rebuild_array_perturbation(orig, arr, new_arr, access, ret_kind, type_qual):
    rebuilt = _rebuild_object(orig, new_arr)
    if rebuilt is None:
        return orig, False, "rebuild_unsupported", None
    # Rebuilding may cast to a lower precision or truncate to integer. Measure
    # the object the caller actually receives, including any resulting fixed point.
    _, delivered, _ = _classify_and_extract(rebuilt)
    if delivered is None or not np.all(np.isfinite(delivered)):
        return orig, False, "non_numeric_or_non_finite", None
    delta = np.asarray(delivered, dtype=complex) - arr
    if np.linalg.norm(delta) <= 1e-6 * max(float(np.linalg.norm(arr)), 1.0):
        return orig, False, "trivial_fixed_point", None
    witness = _pack_raw_witness(arr, delivered, access, ret_kind, type_qual)
    return rebuilt, True, "applied", witness


def _apply_leaf_perturbation(orig, probe_name, access_prefix="res"):
    if _is_qobjevo(orig):
        return _perturb_qobjevo(orig, probe_name, access_prefix=access_prefix)
    if _is_circuit_obj(orig):
        return _perturb_circuit_obj(orig, probe_name, access_prefix=access_prefix)

    kind, arr, ex = _classify_and_extract(orig)
    if arr is None:
        return orig, False, "non_numeric", None
    acc_expr = f"{access_prefix}{ex.get('access', '')}"
    tq = ex.get("type", "")

    if kind == "kraus_channel":
        k0 = np.asarray(arr, dtype=complex)
        if probe_name == "conj":
            k1 = k0.conj()
        elif probe_name == "transpose":
            k1 = np.swapaxes(k0, -2, -1)
        elif probe_name == "adjoint":
            k1 = np.swapaxes(k0.conj(), -2, -1)
        else:
            return orig, False, "inapplicable_kraus", None
        # Check physical Choi difference (supports BOTH single-sided 3D and generalized two-sided 4D Kraus!)
        c0, c1 = _kraus_to_choi(k0), _kraus_to_choi(k1)
        if float(np.linalg.norm(c1 - c0)) <= 1e-6 * max(float(np.linalg.norm(c0)), 1.0):
            return orig, False, "trivial_kraus_choi_fixed_point", None
        rebuilt = _rebuild_object(orig, k1)
        if rebuilt is None:
            return orig, False, "rebuild_kraus_unsupported", None
        w = _pack_raw_witness(k0, k1, acc_expr, "kraus_channel", tq)
        return rebuilt, True, "applied_kraus_channel", w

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
        rebuilt = type(orig)(y_pert)
        if not math.isfinite(rebuilt) or abs(float(rebuilt) - y) <= 1e-6 * max(abs(y), 1.0):
            return orig, False, "trivial_scalar", None
        w = _pack_raw_witness(y, rebuilt, acc_expr, "real_scalar", tq)
        return rebuilt, True, "applied_real_scalar", w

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
        return _rebuild_array_perturbation(orig, arr_c, new_arr, acc_expr, "nd_array", tq)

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

    return _rebuild_array_perturbation(orig, arr_c, new_arr, acc_expr, kind, tq)


def _apply_return_perturbation(orig, probe_name):
    pert, ok, note, w = _apply_leaf_perturbation(orig, probe_name, access_prefix="res")
    if ok:
        return pert, True, note, w

    if isinstance(orig, (tuple, list)) and len(orig) > 0:
        elems = list(orig)
        for i in range(min(len(elems), 4)):
            p_el, ok_el, n_el, w_el = _apply_leaf_perturbation(elems[i], probe_name, access_prefix=f"res[{i}]")
            if ok_el:
                # If (evals, evecs) 2-tuple returned by eigensolver and evecs (i==1) was perturbed, attach eigvals!
                if i == 1 and len(elems) == 2 and w_el is not None:
                    try:
                        ev_cand = np.asarray(elems[0], dtype=complex).ravel()
                        oa = w_el.get("orig_arr")
                        if oa is not None and oa.ndim == 2 and ev_cand.size == oa.shape[1]:
                            w_el["eigvals"] = ev_cand
                    except Exception:
                        pass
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
    if k in ("density_matrix", "square_operator", "qobjevo", "kraus_channel", "circuit_ret", "statevector", "complex_scalar", "real_scalar", "nd_array"):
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


# NOTE: `circuit_global_phase` is REMOVED from fault probes (it belongs to G_equiv for standalone circuits!).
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
    "kraus_channel": [
        ("conj", "elementwise Kraus conjugation; preserves CPTP, changes Choi imaginary part"),
        ("transpose", "Kraus transpose; preserves trace-norm, changes channel action"),
        ("adjoint", "Kraus adjoint; maps channel to dual/adjoint map"),
    ],
    "circuit_ret": [
        ("circuit_inverse", "structure-preserving circuit inversion (U -> U†); preserves num_qubits, depth, size"),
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
probe_witness_recs = []  # list of per-call-site witness payloads captured during active probe run
probe_call_counts = {}   # (full_nodeid, fn_name) -> 0-based invocation counter within active probe run
stab_call_counts = {}    # (full_nodeid, fn_name) -> 0-based invocation counter during cross-process stability check
stability_capture = {}   # call-site key (and fn_name fallback) -> array snapshot for cross-process stability check

slot_stats = {}
joint_stats = {}
circuit_stats = {}
pauli_stats = {}
return_kinds = {}
fn_callers = {}
exc_contracts = {}
call_counts = {}


def _canonical_nodeid(raw_nodeid):
    s = str(raw_nodeid or "")
    parts = s.split("::")
    return "::".join(parts[1:]) if len(parts) > 1 else s


def _input_fingerprint(args, kwargs):
    # Hash the serialized inputs locally, including array tails, dtype and nested
    # arguments. Only the digest crosses processes. Refuse an unavailable identity.
    try:
        return hashlib.sha256(pickle.dumps((args, kwargs), protocol=5)).hexdigest()
    except Exception:
        return ""


def _extract_leaf_unperturbed_snapshot(obj, access_prefix="res"):
    if _is_qobjevo(obj):
        for t_eval in (0.0, 0.17):
            try:
                q0 = obj(t_eval)
                if hasattr(q0, "full"):
                    sh = getattr(q0, "shape", (0, 0))
                    if sh[0] * sh[1] <= 4096:
                        return f"{access_prefix}({t_eval}).full()", np.asarray(q0.full(), dtype=complex)
            except Exception:
                continue
        return None
    ckind = _is_circuit_obj(obj)
    if ckind == "qiskit_circuit":
        try:
            nq = int(getattr(obj, "num_qubits", 0))
            if 0 < nq <= 4:
                from qiskit.quantum_info import Operator
                return f"Operator({access_prefix}).data", np.asarray(Operator(obj).data, dtype=complex)
        except Exception:
            return None
    elif ckind == "cirq_circuit":
        try:
            nq = len(obj.all_qubits())
            if 0 < nq <= 4:
                import cirq as _cirq
                return f"cirq.unitary({access_prefix})", np.asarray(_cirq.unitary(obj), dtype=complex)
        except Exception:
            return None
    elif ckind == "pl_tape":
        try:
            nw = len(getattr(obj, "wires", []))
            if 0 < nw <= 4:
                import pennylane as _qml
                return f"qml.matrix({access_prefix})", np.asarray(_qml.matrix(obj), dtype=complex)
        except Exception:
            return None
    kind, arr, ex = _classify_and_extract(obj)
    if arr is not None:
        return f"{access_prefix}{ex.get('access', '')}", np.asarray(arr, dtype=complex)
    return None


def _extract_unperturbed_snapshots(ret):
    """Extract numeric snapshots directly from UNPERTURBED return objects (works for real, complex,
    scalar, Kraus, Qobj, QobjEvo, circuits, and tuples without relying on any perturbation probe!).
    """
    snaps = {}
    leaf = _extract_leaf_unperturbed_snapshot(ret, "res")
    if leaf is not None:
        snaps[leaf[0]] = leaf[1]
        return snaps
    if isinstance(ret, tuple) and len(ret) > 0:
        for idx in range(min(len(ret), 4)):
            sl = _extract_leaf_unperturbed_snapshot(ret[idx], f"res[{idx}]")
            if sl is not None:
                snaps[sl[0]] = sl[1]
    elif isinstance(ret, dict) and len(ret) > 0:
        for k, v in list(ret.items())[:4]:
            sl = _extract_leaf_unperturbed_snapshot(v, f"res[{k!r}]")
            if sl is not None:
                snaps[sl[0]] = sl[1]
    return snaps


def _eval_observable_expr_on_ret(expr_str, ret_obj):
    # Unified restricted globals dict so nested lambdas & comprehensions (e.g. Kraus ChannelAction)
    # can resolve approved names (`np`, `res`, `Operator`, `Choi`, `cirq`, `qml`) without NameError!
    safe_builtins = {
        "abs": abs, "float": float, "complex": complex, "sum": sum, "zip": zip,
        "range": range, "isinstance": isinstance, "tuple": tuple, "list": list, "len": len,
    }
    eval_globals = {"__builtins__": safe_builtins, "np": np, "res": ret_obj}
    if "Operator(" in expr_str or "Choi(" in expr_str:
        try:
            from qiskit.quantum_info import Operator, Choi
            eval_globals["Operator"] = Operator
            eval_globals["Choi"] = Choi
        except Exception:
            pass
    if "cirq." in expr_str:
        try:
            import cirq
            eval_globals["cirq"] = cirq
        except Exception:
            pass
    if "qml." in expr_str:
        try:
            import pennylane as qml
            eval_globals["qml"] = qml
        except Exception:
            pass
    val = eval(expr_str, eval_globals)
    if isinstance(val, np.ndarray):
        if val.ndim != 0:
            raise ValueError(f"non-scalar array shape {val.shape}")
        val = val.item()
    if isinstance(val, bool) or not isinstance(val, (int, float, complex, np.number)):
        raise ValueError("observable did not return a numeric scalar")
    c = complex(val)
    if not (math.isfinite(c.real) and math.isfinite(c.imag)):
        raise ValueError("non-finite observable value")
    return [float(c.real), float(c.imag)]


def _record_stability(specs, input_fp, ret):
    for sp in specs:
        csid = sp["call_site_id"]
        if not input_fp or input_fp != sp.get("input_fp"):
            input_mismatches.add(csid)
            continue
        obs_map = {}
        for obs in sp["observables"]:
            try:
                val = _eval_observable_expr_on_ret(obs["expr"], ret)
                obs_map[obs["name"]] = {"ok": True, "val": val}
            except Exception as exc:
                obs_map[obs["name"]] = {"ok": False, "err": f"{type(exc).__name__}:{str(exc)[:100]}"}
        stability_eval_results[csid] = obs_map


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
                cs = circuit_stats.setdefault(fn_name, {"calls": 0, "complex_gate_seen": False, "non_clifford_seen": False})
                cs["calls"] += 1
                if ex.get("has_complex_gate"):
                    cs["complex_gate_seen"] = True
                if ex.get("has_non_clifford_gate"):
                    cs["non_clifford_seen"] = True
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
        # Identify the invocation before a target can mutate its arguments or recurse.
        target_probe = active_probe[0] and active_probe[0][0] == fn_name
        matched_specs = ()
        in_fp = ""
        if target_probe or stability_check_callers:
            nid = _canonical_nodeid(current_test_node[0])
            key = (nid, fn_name)
            if target_probe or key in stab_functions:
                counts = probe_call_counts if target_probe else stab_call_counts
                cidx = counts.get(key, 0)
                counts[key] = cidx + 1
                matched_specs = stab_specs_by_pos.get((nid, fn_name, cidx), ())
                if matched_specs or (target_probe and len(probe_witness_recs) < 12):
                    _in_probe_hook[0] = True
                    try:
                        in_fp = _input_fingerprint(args, kwargs)
                    finally:
                        _in_probe_hook[0] = False
        try:
            ret = fn(*args, **kwargs)
        except Exception as e:
            if active_probe[0] is None:
                el = exc_contracts.setdefault(fn_name, [])
                if len(el) < 6:
                    el.append({"exc_type": type(e).__name__, "msg": str(e)[:140]})
            raise
        if stability_check_callers:
            _in_probe_hook[0] = True
            try:
                _record_stability(matched_specs, in_fp, ret)
            finally:
                _in_probe_hook[0] = False
            return ret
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
                        if w_payload is not None and len(probe_witness_recs) < 12:
                            caller_short = (current_test_node[0] or "").split("::")[-1]
                            probe_witness_recs.append({
                                "nodeid": nid,
                                "caller": caller_short,
                                "call_idx": cidx,
                                "input_fp": in_fp,
                                **w_payload,
                            })
                        return pert
                except Exception:
                    pass
                finally:
                    _in_probe_hook[0] = False
            return ret

    return _wrapped


def _rebind_parent_exports(mod_name, attr_name, orig_obj, wrapped_obj):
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
        self.passed_phases = {}

    def pytest_runtest_logstart(self, nodeid, location):
        current_test_node[0] = nodeid

    def pytest_runtest_logreport(self, report):
        phases = self.passed_phases.setdefault(report.nodeid, set())
        if report.passed and not hasattr(report, "wasxfail"):
            phases.add(report.when)
        elif report.failed:
            self.failed.append(report.nodeid)
        if report.when == "teardown":
            if phases == {"setup", "call", "teardown"}:
                self.passed.append(report.nodeid)
            del self.passed_phases[report.nodeid]

    def pytest_runtest_logfinish(self, nodeid, location):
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

if stability_check_callers:
    # Fast cross-process per-observable stability check mode (runs ONLY exact targeted nodeids!)
    plug = _TrackerPlugin()
    targets = [f"{test_file}::{nid}" for nid in sorted(stability_check_callers)]
    rc = pytest.main(["-q", "--tb=no", "--no-header", "-p", "no:cacheprovider", *targets], plugins=[plug])
    # A failed sibling does not invalidate a fully passed node. Collection and
    # session errors, on the other hand, do not establish a completed replay.
    if rc != pytest.ExitCode.OK and not (rc == pytest.ExitCode.TESTS_FAILED and plug.failed):
        sys.exit(int(rc))
    print("QPROBE_V5_STAB_JSON:" + json.dumps({
        "stability_eval_results": stability_eval_results,
        "passed_nodeids": sorted({_canonical_nodeid(n) for n in plug.passed}),
        "input_mismatches": sorted(input_mismatches),
    }))
    sys.exit(0)

plug = _TrackerPlugin()
pytest.main(["-q", "--tb=no", "--no-header", "-p", "no:cacheprovider", test_file], plugins=[plug])
passed_set = set(plug.passed)

# Explicit 4-state probe tracking!
probe_status_log = []
probe_stats = {
    "attempted": 0,
    "KILLED_BY_SUITE": 0,
    "SURVIVED": 0,
    "NOT_TRIGGERED": 0,
    "ERROR_OR_TIMEOUT": 0,
}
probe_budget_exhausted = False
global_phase_notes = []

KIND_ORDER = (
    "density_matrix", "kraus_channel", "square_operator", "qobjevo", "circuit_ret",
    "statevector", "complex_scalar", "nd_array", "real_scalar",
)

# Collect surviving fault perturbations per function, then run joint Greedy Set-Cover Observable Selection!
survived_raw_by_fn = {}  # fn_name -> list of raw survival dicts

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
            probe_budget_exhausted = True
            break
        short_callers = [c.split("::")[-1] for c in callers[:4]]
        for p_name, p_desc in PROBES_BY_KIND.get(rk, []):
            if time.perf_counter() - t_probe0 > max_probe_total_sec:
                probe_budget_exhausted = True
                break
            probe_stats["attempted"] += 1
            active_probe[0] = (fn_name, p_name)
            probe_triggered[0] = False
            probe_last_note[0] = ""
            probe_witness_recs.clear()
            probe_call_counts.clear()
            p_plug = _TrackerPlugin()
            try:
                pytest.main(
                    ["-q", "--tb=no", "--no-header", "-x", "-p", "no:cacheprovider", *callers],
                    plugins=[p_plug],
                )
            except Exception as exc:
                active_probe[0] = None
                probe_stats["ERROR_OR_TIMEOUT"] += 1
                probe_status_log.append({
                    "fn": fn_name, "return_kind": rk, "probe": p_name,
                    "status": "ERROR_OR_TIMEOUT", "note": str(exc)[:120], "callers": short_callers,
                })
                continue
            active_probe[0] = None
            if not probe_triggered[0]:
                probe_stats["NOT_TRIGGERED"] += 1
                probe_status_log.append({
                    "fn": fn_name, "return_kind": rk, "probe": p_name,
                    "status": "NOT_TRIGGERED", "note": probe_last_note[0], "callers": short_callers,
                })
                continue
            if len(p_plug.failed) == 0 and len(p_plug.passed) > 0:
                probe_stats["SURVIVED"] += 1
                probe_status_log.append({
                    "fn": fn_name, "return_kind": rk, "probe": p_name,
                    "status": "SURVIVED", "note": probe_last_note[0], "callers": short_callers,
                })
                survived_raw_by_fn.setdefault(fn_name, []).append({
                    "fn": fn_name,
                    "is_private": bool(priv),
                    "return_kind": rk,
                    "probe": p_name,
                    "probe_properties": p_desc,
                    "probe_note": probe_last_note[0],
                    "callers": short_callers,
                    "raw_witnesses": list(probe_witness_recs),
                })
            else:
                probe_stats["KILLED_BY_SUITE"] += 1
                probe_status_log.append({
                    "fn": fn_name, "return_kind": rk, "probe": p_name,
                    "status": "KILLED_BY_SUITE", "note": probe_last_note[0], "callers": short_callers,
                })

        # Informational-only global-phase fragility check (for statevector & standalone circuit)
        if rk in ("statevector", "circuit_ret") and not target_fns_filter and (time.perf_counter() - t_probe0 <= max_probe_total_sec):
            gp_probe = "global_phase" if rk == "statevector" else "circuit_global_phase"
            active_probe[0] = (fn_name, gp_probe)
            probe_triggered[0] = False
            probe_witness_recs.clear()
            probe_call_counts.clear()
            gp_plug = _TrackerPlugin()
            try:
                pytest.main(["-q", "--tb=no", "--no-header", "-x", "-p", "no:cacheprovider", *callers[:2]], plugins=[gp_plug])
            except Exception:
                pass
            active_probe[0] = None
            if probe_triggered[0] and len(gp_plug.failed) > 0:
                global_phase_notes.append(fn_name)

# Run Contract-Aware Equivalence-Stable Observable Selection strictly per aligned call-site!
# Keyed by (full_nodeid, fn_name, call_idx, input_fp, access) + verified orig_arr equality so two
# distinct calls inside the same test (e.g. op(0) vs op(1)) are NEVER merged into one fault_map!
return_probe_findings = []
observable_selection_telemetry = {}

for fn_name, surv_list in survived_raw_by_fn.items():
    rk = surv_list[0]["return_kind"]
    # Collect all call-site witness observations across surviving probes
    site_buckets = {}  # (nodeid, fn_name, call_idx, input_fp, access) -> list[(surv_entry, rw)]
    for x in surv_list:
        for rw in (x.get("raw_witnesses") or []):
            skey = (rw.get("nodeid", ""), fn_name, int(rw.get("call_idx", 0)), rw.get("input_fp", ""), rw.get("access", ""))
            site_buckets.setdefault(skey, []).append((x, rw))

    if not site_buckets:
        return_probe_findings.append({
            "fn": fn_name,
            "is_private": surv_list[0]["is_private"],
            "return_kind": rk,
            "probes": [x["probe"] for x in surv_list],
            "probe": surv_list[0]["probe"],
            "probe_properties": surv_list[0]["probe_properties"],
            "probe_note": surv_list[0]["probe_note"],
            "callers": surv_list[0]["callers"],
            "witness": None,
        })
        continue

    # Rank call-site buckets by richness (most distinct probes, complex output, earliest call_idx)
    ranked_sites = sorted(
        site_buckets.items(),
        key=lambda kv: (
            -len({x["probe"] for x, _ in kv[1]}),
            0 if float(kv[1][0][1].get("max_imag", 0.0)) > 1e-6 else 1,
            kv[0][2],
            kv[0][0],
        ),
    )[:4]

    multi_site = len(ranked_sites) > 1
    for skey, pairs in ranked_sites:
        s_nodeid, _, s_cidx, s_ifp, s_access = skey
        first_surv, primary_rw = pairs[0]
        anchor_caller = primary_rw["caller"]
        anchor_orig = primary_rw["orig_arr"]
        anchor_tq = primary_rw.get("type_qual", "")
        anchor_eigvals = primary_rw.get("eigvals")
        contract = infer_output_contract(fn_name, primary_rw.get("ret_kind", rk), anchor_orig, anchor_tq, eigvals=anchor_eigvals)
        fault_map = {}
        aligned_survs = []
        unaligned_probes = []
        max_orig_diff = 0.0
        for x, rw in pairs:
            p_nm = x["probe"]
            if p_nm in fault_map:
                continue
            cand_orig = rw["orig_arr"]
            if cand_orig.shape == anchor_orig.shape and np.allclose(cand_orig, anchor_orig, rtol=1e-7, atol=1e-8):
                diff_o = float(np.linalg.norm(cand_orig - anchor_orig))
                if diff_o > max_orig_diff:
                    max_orig_diff = diff_o
                fault_map[p_nm] = rw["pert_arr"]
                aligned_survs.append(x)
            else:
                unaligned_probes.append(p_nm)

        if not fault_map:
            continue
        # Unified canonical call-site ID used consistently across diagnosis, stability check, prompts & Table 9!
        call_site_id = f"{s_nodeid}::{fn_name}#{s_cidx}:{s_ifp}::{s_access}"
        tel_key = call_site_id

        if not run_stage3a:
            observable_selection_telemetry[tel_key] = {
                "fn": fn_name,
                "call_site_id": call_site_id,
                "nodeid": s_nodeid,
                "call_idx": s_cidx,
                "input_fp": s_ifp,
                "access": s_access,
                "orig_alignment_max_diff": round(max_orig_diff, 12),
                "unaligned_probes": sorted(set(unaligned_probes)),
                "contract": contract,
                "witness_status": "DISABLED_FIXED_CONTRACT_ABLATION",
                "stability_status": "NOT_APPLICABLE",
                "equiv_transforms_checked": [],
                "candidates_evaluated": 0,
                "rejected_equiv_sensitive": [],
                "selected_count_before_stability": 0,
                "selected_count_after_stability": 0,
                "selected_count": 0,
                "covered_probes": [],
                "uncovered_probes": sorted(fault_map.keys()),
                "paired_fixed_vs_adaptive": None,
            }
            w_out = {
                "nodeid": s_nodeid,
                "caller": anchor_caller,
                "call_idx": s_cidx,
                "input_fp": s_ifp,
                "call_site_id": call_site_id,
                "orig_alignment_max_diff": round(max_orig_diff, 12),
                "unaligned_probes": sorted(set(unaligned_probes)),
                "access": s_access,
                "contract": contract,
                "witness_status": "DISABLED_FIXED_CONTRACT_ABLATION",
                "stability_status": "NOT_APPLICABLE",
                "shape": primary_rw["shape"],
                "fro_norm": primary_rw["fro_norm"],
                "max_imag": primary_rw["max_imag"],
                "equiv_transforms_checked": [],
                "rejected_equiv_sensitive": [],
                "selected_observables": [],
                "covered_probes": [],
                "uncovered_probes": sorted(fault_map.keys()),
            }
        else:
            t_s3a = time.perf_counter()
            obs_sel = select_admissible_observables(
                contract=contract,
                orig_arr=anchor_orig,
                fault_arrs=fault_map,
                access_expr=s_access,
                max_observables=3,
                eigvals=anchor_eigvals,
                _return_eval_fns=True,
            )
            s3a_ms = round((time.perf_counter() - t_s3a) * 1000.0, 3)
            sel_eval_fns = obs_sel.pop("_selected_eval_fns", [])
            n_sel_pre = len(obs_sel["selected_observables"])
            paired_cmp = compare_fixed_vs_adaptive_on_trace(
                contract=contract,
                orig_arr=anchor_orig,
                fault_arrs=fault_map,
                access_expr=s_access,
                eigvals=anchor_eigvals,
                adaptive_res=obs_sel,
                adaptive_ms=s3a_ms,
                adaptive_eval_fns=sel_eval_fns,
            )
            paired_cmp["call_site_id"] = call_site_id
            paired_cmp["orig_alignment_max_diff"] = round(max_orig_diff, 12)
            paired_cmp["adaptive_selected_before_stability"] = n_sel_pre
            paired_cmp["adaptive_retained_after_stability"] = n_sel_pre
            paired_cmp["adaptive_covered_probes_before_stability"] = list(paired_cmp.get("adaptive_covered_probes") or [])
            paired_cmp["adaptive_covered_probes_after_stability"] = list(paired_cmp.get("adaptive_covered_probes") or [])
            paired_cmp["stability_status"] = "PENDING"
            observable_selection_telemetry[tel_key] = {
                "fn": fn_name,
                "call_site_id": call_site_id,
                "nodeid": s_nodeid,
                "call_idx": s_cidx,
                "input_fp": s_ifp,
                "access": s_access,
                "orig_alignment_max_diff": round(max_orig_diff, 12),
                "unaligned_probes": sorted(set(unaligned_probes)),
                "contract": obs_sel["contract"],
                "witness_status": obs_sel["witness_status"],
                "stability_status": "PENDING",
                "equiv_transforms_checked": obs_sel["equiv_transforms_checked"],
                "candidates_evaluated": obs_sel["candidates_evaluated"],
                "rejected_equiv_sensitive": obs_sel["rejected_equiv_sensitive"],
                "selected_count_before_stability": n_sel_pre,
                "selected_count_after_stability": n_sel_pre,
                "selected_count": n_sel_pre,
                "covered_probes": obs_sel["covered_probes"],
                "uncovered_probes": obs_sel["uncovered_probes"],
                "paired_fixed_vs_adaptive": paired_cmp,
            }
            w_out = {
                "nodeid": s_nodeid,
                "caller": anchor_caller,
                "call_idx": s_cidx,
                "input_fp": s_ifp,
                "call_site_id": call_site_id,
                "orig_alignment_max_diff": round(max_orig_diff, 12),
                "unaligned_probes": sorted(set(unaligned_probes)),
                "access": s_access,
                "contract": obs_sel["contract"],
                "witness_status": obs_sel["witness_status"],
                "stability_status": "PENDING",
                "shape": primary_rw["shape"],
                "fro_norm": primary_rw["fro_norm"],
                "max_imag": primary_rw["max_imag"],
                "equiv_transforms_checked": obs_sel["equiv_transforms_checked"],
                "rejected_equiv_sensitive": obs_sel["rejected_equiv_sensitive"],
                "selected_observables": obs_sel["selected_observables"],
                "covered_probes": obs_sel["covered_probes"],
                "uncovered_probes": obs_sel["uncovered_probes"],
                "paired_fixed_vs_adaptive": paired_cmp,
            }
        return_probe_findings.append({
            "fn": fn_name,
            "call_site_id": call_site_id,
            "is_private": first_surv["is_private"],
            "return_kind": rk,
            "probes": sorted(fault_map.keys()),
            "probe": aligned_survs[0]["probe"],
            "probe_properties": aligned_survs[0]["probe_properties"],
            "probe_note": aligned_survs[0]["probe_note"],
            "callers": first_surv["callers"],
            "witness": w_out,
        })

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
    "probe_incomplete": bool(probe_budget_exhausted or probe_stats["ERROR_OR_TIMEOUT"] > 0),
    "probe_budget_exhausted": bool(probe_budget_exhausted),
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
    "probe_status_log": probe_status_log,
    "observable_selection_telemetry": observable_selection_telemetry,
    "global_phase_sensitive_fns": global_phase_notes,
}
print("QPROBE_V5_JSON:" + json.dumps(payload))
'''


def _verify_witness_stability_cross_process(
    test_file: Path,
    worker_file: Path,
    module_import: str,
    target_python: Path,
    payload: dict[str, Any],
    timeout_sec: int = 90,
) -> dict[str, Any]:
    """Run a fast second process with PYTHONHASHSEED=1337 and re-evaluate EACH selected observable
    expression on the live return from a fully passed caller with matching
    `(nodeid, fn, call_idx, input_fp)`.

    Fail-closed guarantee:
      - Zero 256-element truncation: checks exact selected expressions on arbitrary-size arrays (e.g. 32x32 res[31,0]).
      - Per-observable filtering: drops ONLY drifted observables (`|v2 - v1| > 1e-6 + 1e-5 * |v1|`) while keeping
        genuinely stable observables on the same call-site!
      - Missing snapshot / eval error / subprocess timeout / missing marker: ALL unverified observables are
        REMOVED from `selected_observables` (moved to `unverified_observables`) and NEVER enter LLM prompts or
        post-stability retained counts!
    """
    findings = payload.get("return_probe_findings") or []
    tel_map = payload.get("observable_selection_telemetry") or {}
    callers_to_check: set[str] = set()
    specs: list[dict[str, Any]] = []
    for f in findings:
        w = f.get("witness")
        if not w or not w.get("selected_observables"):
            continue
        nid = w.get("nodeid")
        if not nid:
            continue
        callers_to_check.add(nid)
        specs.append({
            "call_site_id": w.get("call_site_id") or "",
            "nodeid": nid,
            "fn": f["fn"],
            "call_idx": int(w.get("call_idx", 0)),
            "input_fp": w.get("input_fp"),
            "observables": [
                {"name": o["name"], "expr": o["expr"]}
                for o in w["selected_observables"]
            ],
        })

    def _sync_counts(w: dict[str, Any], tel_rec: dict[str, Any] | None, n_kept: int, n_flaky: int, n_unver: int) -> None:
        kept_cov_list = list(w.get("covered_probes") or [])
        pc = w.get("paired_fixed_vs_adaptive")
        if isinstance(pc, dict):
            pc["adaptive_retained_after_stability"] = n_kept
            pc["adaptive_dropped_flaky"] = n_flaky
            pc["adaptive_unverified_count"] = n_unver
            pc["adaptive_covered_probes_after_stability"] = kept_cov_list
            pc["stability_status"] = w["stability_status"]
        if isinstance(tel_rec, dict):
            tel_rec["stability_status"] = w["stability_status"]
            tel_rec["witness_status"] = w["witness_status"]
            tel_rec["covered_probes"] = kept_cov_list
            tel_rec["uncovered_probes"] = list(w.get("uncovered_probes") or [])
            tel_rec["selected_count_after_stability"] = n_kept
            tel_rec["selected_count_dropped_flaky"] = n_flaky
            tel_rec["selected_count_unverified"] = n_unver
            tel_rec["selected_count"] = n_kept
            if isinstance(tel_rec.get("paired_fixed_vs_adaptive"), dict):
                tel_rec["paired_fixed_vs_adaptive"]["adaptive_retained_after_stability"] = n_kept
                tel_rec["paired_fixed_vs_adaptive"]["adaptive_dropped_flaky"] = n_flaky
                tel_rec["paired_fixed_vs_adaptive"]["adaptive_unverified_count"] = n_unver
                tel_rec["paired_fixed_vs_adaptive"]["adaptive_covered_probes_after_stability"] = kept_cov_list
                tel_rec["paired_fixed_vs_adaptive"]["stability_status"] = w["stability_status"]

    def _fail_closed_all(reason_status: str, note_str: str) -> dict[str, Any]:
        tot_unver_obs = 0
        tot_unver_sites = 0
        for f in findings:
            w = f.get("witness")
            if not w:
                continue
            w.pop("orig_snapshot", None)
            sel = w.get("selected_observables") or []
            if not sel:
                continue
            tot_unver_sites += 1
            tot_unver_obs += len(sel)
            w["unverified_observables"] = [o["name"] for o in sel]
            w["dropped_flaky_observables"] = []
            w["selected_observables"] = []
            w["uncovered_probes"] = sorted(set(w.get("uncovered_probes") or []) | set(w.get("covered_probes") or []))
            w["covered_probes"] = []
            w["witness_status"] = reason_status
            w["stability_status"] = reason_status
            _sync_counts(w, tel_map.get(w.get("call_site_id") or ""), 0, 0, len(sel))
        return {
            "checked": len(callers_to_check),
            "verified_stable_obs": 0,
            "flaky_dropped_obs": 0,
            "unverified_obs": tot_unver_obs,
            "verified_stable": 0,
            "flaky_dropped": 0,
            "unverified_missing_snapshot": tot_unver_sites,
            "note": note_str,
        }

    if not specs:
        return _fail_closed_all("UNVERIFIED_MISSING_SNAPSHOT", "no_replay_targets")

    cfg = {
        "module_import": module_import,
        "test_file": str(test_file),
        "stability_check_callers": sorted(callers_to_check),
        "stability_check_specs": specs,
    }
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "1337"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_ADDOPTS"] = ""
    env["MPLBACKEND"] = "Agg"
    try:
        proc = subprocess.run(
            [str(target_python), str(worker_file)],
            input=json.dumps(cfg),
            cwd=str(test_file.parent),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        if proc.returncode:
            return _fail_closed_all("UNVERIFIED_STABILITY_ERROR", f"stab_worker_rc={proc.returncode}")
        replay = {}
        for ln in reversed((proc.stdout or "").splitlines()):
            if ln.startswith("QPROBE_V5_STAB_JSON:"):
                replay = json.loads(ln[len("QPROBE_V5_STAB_JSON:"):])
                break
        stab_eval_map = replay.get("stability_eval_results")
        if not isinstance(stab_eval_map, dict) or not isinstance(replay.get("passed_nodeids"), list):
            return _fail_closed_all("UNVERIFIED_STABILITY_ERROR", "incomplete_replay_report")
        passed_nodeids = set(replay["passed_nodeids"])
        mismatched_sites = set(replay.get("input_mismatches", []))
    except subprocess.TimeoutExpired:
        return _fail_closed_all("UNVERIFIED_STABILITY_TIMEOUT", f"stab_timeout_{timeout_sec}s")
    except Exception as exc:
        return _fail_closed_all("UNVERIFIED_STABILITY_ERROR", f"stab_err:{exc}")

    tot_kept_obs = 0
    tot_flaky_obs = 0
    tot_unver_obs = 0
    sites_stable = 0
    sites_unver = 0

    for f in findings:
        w = f.get("witness")
        if not w:
            continue
        w.pop("orig_snapshot", None)
        sel = w.get("selected_observables") or []
        if not sel:
            continue
        csid = w.get("call_site_id") or ""
        missing_status = "UNVERIFIED_MISSING_SNAPSHOT"
        obs_evals = stab_eval_map.get(csid)
        if w.get("nodeid") not in passed_nodeids:
            missing_status = "UNVERIFIED_CALLER_NOT_PASSED"
            obs_evals = None
        elif not w.get("input_fp") or csid in mismatched_sites:
            missing_status = "UNVERIFIED_INPUT_FINGERPRINT"
            obs_evals = None

        kept_obs = []
        flaky_obs = []
        unver_obs = []
        for o in sel:
            oname = o["name"]
            ev_rec = obs_evals.get(oname) if isinstance(obs_evals, dict) else None
            if not ev_rec or not ev_rec.get("ok"):
                unver_obs.append(o)
                continue
            oc1 = o.get("orig_complex")
            oc2 = ev_rec.get("val")
            if not (isinstance(oc1, list) and len(oc1) == 2 and isinstance(oc2, list) and len(oc2) == 2):
                unver_obs.append(o)
                continue
            v1 = complex(float(oc1[0]), float(oc1[1]))
            v2 = complex(float(oc2[0]), float(oc2[1]))
            if abs(v2 - v1) <= 1e-6 + 1e-5 * abs(v1):
                kept_obs.append(o)
            else:
                flaky_obs.append(o)

        w["selected_observables"] = kept_obs
        w["dropped_flaky_observables"] = [o["name"] for o in flaky_obs]
        w["unverified_observables"] = [o["name"] for o in unver_obs]

        # Recompute covered probes strictly from KEPT verified-stable observables!
        all_probes = set(w.get("covered_probes") or []) | set(w.get("uncovered_probes") or [])
        kept_cov = sorted({p for o in kept_obs for p in (o.get("covered_probes") or [])})
        w["covered_probes"] = kept_cov
        w["uncovered_probes"] = sorted(all_probes - set(kept_cov))

        if kept_obs and not flaky_obs and not unver_obs:
            w["stability_status"] = "VERIFIED_STABLE"
            w["witness_status"] = "ADMISSIBLE_SELECTED"
            sites_stable += 1
        elif kept_obs:
            w["stability_status"] = "PARTIALLY_VERIFIED_STABLE"
            w["witness_status"] = "ADMISSIBLE_SELECTED"
            sites_stable += 1
        elif flaky_obs:
            w["stability_status"] = "DROPPED_NON_DETERMINISTIC"
            w["witness_status"] = "DROPPED_NON_DETERMINISTIC"
        else:
            w["stability_status"] = missing_status
            w["witness_status"] = missing_status
            sites_unver += 1

        tot_kept_obs += len(kept_obs)
        tot_flaky_obs += len(flaky_obs)
        tot_unver_obs += len(unver_obs)
        _sync_counts(w, tel_map.get(csid), len(kept_obs), len(flaky_obs), len(unver_obs))

    return {
        "checked": len(callers_to_check),
        "verified_stable_obs": tot_kept_obs,
        "flaky_dropped_obs": tot_flaky_obs,
        "unverified_obs": tot_unver_obs,
        "verified_stable": sites_stable,
        "flaky_dropped": tot_flaky_obs,
        "unverified_missing_snapshot": sites_unver,
    }


def run_diag_v5_probe(
    test_code: str,
    module_import: str,
    target_python: Path,
    run_return_probes: bool = True,
    max_probe_fns: int = 16,
    max_probe_total_sec: float = 20.0,
    timeout_sec: int = 150,
    target_fns: list[str] | None = None,
    verify_witness_stability: bool = True,
    run_stage3a: bool = True,
) -> dict[str, Any]:
    if not test_code or not test_code.strip():
        return {"error": "empty_test_code", "probe_incomplete": True, "wall_sec": 0.0}
    with tempfile.TemporaryDirectory(prefix="qprobe_v5_") as td:
        td_p = Path(td)
        tf = td_p / "test_diag_cand.py"
        wf = td_p / "_diag_v5_worker.py"
        tf.write_text(test_code, encoding="utf-8")
        wf.write_text(DIAG_V5_WORKER, encoding="utf-8")
        cfg = {
            "module_import": module_import,
            "test_file": str(tf),
            "run_return_probes": run_return_probes,
            "max_probe_fns": max_probe_fns,
            "max_probe_total_sec": max_probe_total_sec,
            "target_fns": list(target_fns) if target_fns else [],
            "run_stage3a": bool(run_stage3a),
        }
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        env["MPLBACKEND"] = "Agg"
        try:
            proc = subprocess.run(
                [str(target_python), str(wf)],
                input=json.dumps(cfg),
                cwd=str(td_p),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            payload = None
            for ln in reversed((proc.stdout or "").splitlines()):
                if ln.startswith("QPROBE_V5_JSON:"):
                    payload = json.loads(ln[len("QPROBE_V5_JSON:"):])
                    break
            if proc.returncode or payload is None:
                return {
                    "error": f"worker_exit_rc={proc.returncode}" if proc.returncode else "no_marker_rc=0",
                    "probe_incomplete": True,
                    "stderr_tail": (proc.stderr or "")[-250:],
                    "wall_sec": 0.0,
                }
            if verify_witness_stability and payload.get("return_probe_findings"):
                stab = _verify_witness_stability_cross_process(
                    tf, wf, module_import, target_python, payload, timeout_sec=max(60, min(90, timeout_sec))
                )
                payload["witness_stability_audit"] = stab
            else:
                tel_map = payload.get("observable_selection_telemetry") or {}
                for f in (payload.get("return_probe_findings") or []):
                    w = f.get("witness")
                    if w:
                        w.pop("orig_snapshot", None)
                        if w.get("stability_status") == "PENDING":
                            w["stability_status"] = "SKIPPED"
                        if isinstance(w.get("paired_fixed_vs_adaptive"), dict) and w["paired_fixed_vs_adaptive"].get("stability_status") == "PENDING":
                            w["paired_fixed_vs_adaptive"]["stability_status"] = "SKIPPED"
                        tel_rec = tel_map.get(w.get("call_site_id") or "")
                        if isinstance(tel_rec, dict) and tel_rec.get("stability_status") == "PENDING":
                            tel_rec["stability_status"] = "SKIPPED"
                            if isinstance(tel_rec.get("paired_fixed_vs_adaptive"), dict):
                                tel_rec["paired_fixed_vs_adaptive"]["stability_status"] = "SKIPPED"
            return payload
        except subprocess.TimeoutExpired:
            return {"error": "probe_timeout", "probe_incomplete": True, "wall_sec": float(timeout_sec)}
        except Exception as e:
            return {"error": f"probe_exc:{e}", "probe_incomplete": True, "wall_sec": 0.0}


_VERIFIED_WITNESS_STATUSES = {"VERIFIED_STABLE", "PARTIALLY_VERIFIED_STABLE"}


def format_admissible_witness_lines(rfs: list[dict[str, Any]], max_obs: int = 3) -> str:
    """Format Contract-Aware Equivalence-Stable & Fault-Sensitive observable witnesses for the LLM."""
    lines: list[str] = []
    notices: list[str] = []
    for rf in rfs:
        w = rf.get("witness")
        if not w:
            continue
        status = w.get("witness_status", "")
        if status == "NO_ADMISSIBLE_WITNESS":
            rej = w.get("rejected_equiv_sensitive") or []
            rej_s = f" (rejected {len(rej)} equivalence-fragile candidates)" if rej else ""
            notices.append(
                f"     * [NO_ADMISSIBLE_WITNESS under contract `{w.get('contract')}`{rej_s}]: "
                f"do NOT hardcode raw coordinates; assert independent algebraic/physical invariants instead!"
            )
            continue
        if status == "DROPPED_NON_DETERMINISTIC":
            notices.append(
                f"     * [DROPPED_NON_DETERMINISTIC in `{w.get('caller')}`]: return value varied across runs; "
                f"fix random seeds or assert deterministic structural/statistical invariants."
            )
            continue
        stability = w.get("stability_status")
        if stability not in _VERIFIED_WITNESS_STATUSES:
            if w.get("selected_observables") or status.startswith("UNVERIFIED_"):
                notices.append(
                    f"     * [{stability or status} in `{w.get('nodeid') or w.get('caller')}`] "
                    "Use independent algebraic or physical invariants for this call."
                )
            continue
        for obs in (w.get("selected_observables") or []):
            cov_s = ", ".join(obs.get("covered_probes") or [])
            # Show first covered probe's perturbed value for clarity
            p0 = (obs.get("covered_probes") or [""])[0]
            fd = (obs.get("fault_deltas") or {}).get(p0) or {}
            pert_s = f"under `{p0}` -> `{fd.get('pert')}`, |delta|={fd.get('delta')}" if fd else f"|delta|={obs.get('max_fault_delta')}"
            eq_note = f", max_equiv_err={obs.get('max_equiv_err')}" if w.get("equiv_transforms_checked") else ""
            site_lbl = w.get("call_site_id") or w.get("caller")
            expected = _fmt_obs_val(complex(*obs["orig_complex"]))
            lines.append(
                f"     * in `{site_lbl}` [{w.get('contract')}, {obs.get('name')}, cost={obs.get('cost')}{eq_note}] "
                f"`np.testing.assert_allclose({obs['expr']}, {expected}, rtol=1e-5, atol=1e-6)` ({pert_s}; covers: {cov_s})"
            )
            if len(lines) >= max_obs:
                break
        if len(lines) >= max_obs:
            break
    return "\n".join((lines + notices)[:max_obs])


def _contract_hints_for_fn(exc_list: list[dict[str, str]]) -> dict[str, bool]:
    blob = " ".join((e.get("msg", "") + " " + e.get("exc_type", "")) for e in exc_list).lower()
    return {
        "hints_hermitian_required": any(k in blob for k in ("hermitian", "self-adjoint", "density matrix", "isherm")),
        "hints_unitary_required": any(k in blob for k in ("unitary", "isunitary")),
        "hints_psd_required": any(k in blob for k in ("positive", "psd", "semidefinite", "trace")),
    }


def select_targeted_blindspots_v5(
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
            "probe_incomplete": True,
            "prompt_block": "(Diagnostic probe errored/timed out — probe status UNKNOWN; focus on [O4] differential & boundary checks across public APIs.)",
        }

    tabu = tabu_keys or set()
    items: list[dict[str, Any]] = []
    exc_map = diag.get("exc_contracts") or {}
    rkind_map = diag.get("return_kinds") or {}
    fn_callers = diag.get("fn_callers") or {}
    slot_summary = diag.get("slot_summary") or {}
    has_any_public_slot = any(not is_private_callable(fn) for fn in slot_summary)

    # Pre-scan real-only input degeneracy on matrix/statevector slots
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

    # P1: Survived output perturbations WITH DE-DEGENERATE-FIRST GATING + ADMISSIBLE OBSERVABLE WITNESSES!
    by_fn_ret: dict[str, list[dict]] = {}
    for rf in diag.get("return_probe_findings") or []:
        by_fn_ret.setdefault(rf["fn"], []).append(rf)
    p1_fns: list[str] = []
    coupled_real_fns: set[str] = set()

    for fn, rfs in by_fn_ret.items():
        if is_private_callable(fn) and any(not is_private_callable(k) for k in by_fn_ret):
            continue
        p1_fns.append(fn)
        all_probes = []
        for r in rfs:
            for p_ in (r.get("probes") or [r["probe"]]):
                if p_ not in all_probes:
                    all_probes.append(p_)
        probes_s = ", ".join(f"`{p}`" for p in all_probes[:4])
        rk = rfs[0]["return_kind"]
        callers = rfs[0]["callers"]
        prop_note = rfs[0]["probe_properties"]
        witnesses = [r["witness"] for r in rfs if r.get("witness")]
        verified = [w for w in witnesses if w.get("stability_status") in _VERIFIED_WITNESS_STATUSES]
        anchor = next(iter(verified or witnesses), {})
        w_caller = anchor.get("caller", "")
        contract = anchor.get("contract", "")

        deg_slots = real_only_slots_by_fn.get(fn, [])
        is_deg_quantum_return = (
            bool(deg_slots)
            and rk in ("square_operator", "density_matrix", "qobjevo", "statevector")
        )

        if is_deg_quantum_return:
            coupled_real_fns.add(fn)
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
                "probes": all_probes[:4],
                "text": (
                    f"[P1+P2 DE-DEGENERATE FIRST, THEN ADMISSIBLE WITNESS] `{fn}` (return `{rk}`): BOTH (a) parameter(s) "
                    f"{', '.join(slot_recs)} received ONLY purely real inputs, AND (b) output perturbation(s) {probes_s} "
                    f"survived {callers[:2]}. Do NOT freeze real outputs from old real inputs! First create a NEW test "
                    f"upgrading {', '.join(deg_slots[:2])} to non-degenerate complex inputs (preserving valid API types/contracts) "
                    f"with independent invariants [O1]/[O2]/[O3] — our Stage-3 verifier will select equivalence-stable complex "
                    f"observables on your new non-degenerate test automatically!"
                ),
            })
            continue

        w_block = format_admissible_witness_lines(rfs, max_obs=3)
        w_suffix = ("\n" + w_block) if w_block else ""
        witness_advice = (
            "For each numeric assertion below, reproduce the named caller's inputs, seed and call index. "
            if verified else ""
        )
        if contract == "STANDALONE_CIRCUIT" or rk == "circuit_ret":
            recipe_o = "[O1]+[O3]"
            extra_adv = (
                "Assert GLOBAL-PHASE-INVARIANT unitary observables (Heisenberg Pauli transfer `Tr(U† P U Q)/d`, "
                "normalized overlap `|Tr(U_ref† U)|/d`, or gauge-invariant bilinear `U[i,j]*conj(U[p,q])`) — "
                "do NOT lock raw global phase unless the API contract explicitly requires exact global phase!"
            )
        elif contract == "EIGENSPACE":
            recipe_o = "[O1]+[O3]"
            extra_adv = (
                "Degenerate eigensubspace detected! Assert SUBSPACE-ROTATION-INVARIANT observables: "
                "eigenvalue residual `||A @ v - lam * v|| < 1e-6` AND degenerate eigensubspace projector "
                "`P_lam = V @ V.conj().T` (invariant under any unitary change of basis `V -> V @ U`), NOT individual raw eigenvectors!"
            )
        elif contract in ("PURE_STATE", "EIGENVECTOR"):
            recipe_o = "[O1]+[O3]"
            extra_adv = (
                "Assert GLOBAL-PHASE-INVARIANT physical observables (Pauli expectation `<Y>`, `<X⊗Y>`, or rank-1 projector "
                "`v[i]*conj(v[j])`) so equivalent global-phase implementations pass while conjugation/relative-phase bugs fail!"
            )
        elif contract == "CONTRACT_UNCERTAIN":
            recipe_o = "[O1]+[O3]"
            extra_adv = (
                "Phase convention of this pure-state API is CONTRACT_UNCERTAIN: prefer algebraically gauge-invariant "
                "observables (`<Y>`, `np.outer(v, np.conj(v))`) unless the docstring explicitly fixes exact amplitudes."
            )
        elif contract == "FIXED_CANONICAL_STATE":
            recipe_o = "[O1]+[O3]"
            extra_adv = (
                "Documented canonical state constructor (fixed coordinate convention): exact complex vector entries "
                "(`np.testing.assert_allclose`) and Pauli/projector invariants are both valid."
            )
        elif contract == "KRAUS_CHANNEL":
            recipe_o = "[O1]+[O3]"
            extra_adv = (
                "Assert KRAUS-REPRESENTATION-INVARIANT observables (channel action on a complex probe state or Choi matrix), "
                "NOT raw Kraus matrix entries!"
            )
        elif rk == "real_scalar":
            recipe_o = "[O1]+[O2]"
            extra_adv = "Assert exact quantitative value + basis-change invariance [O2]."
        elif rk == "nd_array":
            recipe_o = "[O1]+[O4]"
            extra_adv = "Assert tolerance-bounded vector entries + finite-difference / first-principles reference [O1]/[O4]."
        else:
            recipe_o = "[O1]+[O3]" if rk in ("square_operator", "qobjevo", "complex_scalar") else "[O1]+[O2]"
            extra_adv = "NEVER use self-cancelling checks like `y != y.conj()` or `fn(x, m1) == fn(x, m2)`!"

        items.append({
            "priority": 1,
            "code": "RET_PROBE_SURVIVED",
            "fn": fn,
            "slot": "<return>",
            "recipe": recipe_o,
            "callers": callers,
            "witness_caller": w_caller,
            "probes": all_probes[:4],
            "text": (
                f"[P1 OUTPUT-ORACLE GAP + ADMISSIBLE OBSERVABLE WITNESS] `{fn}` (kind: `{rk}`, contract: `{contract or rk}`): "
                f"replacing its runtime return value with {probes_s} ({prop_note}) STILL passed {callers[:3]}. "
                f"{witness_advice}Assert independent invariants {recipe_o}. {extra_adv}{w_suffix}"
            ),
        })

    # P2-P5: Per-slot input degeneracy (identical clean v4.1 Defect B fix + explicit Hermitian vs Symmetric notes)
    for fn, slots in slot_summary.items():
        if has_any_public_slot and is_private_callable(fn):
            continue
        chints = _contract_hints_for_fn(exc_map.get(fn, []))
        rks = rkind_map.get(fn, [])
        ret_is_real_scalar = ("real_scalar" in rks) and not any(
            k in rks for k in ("density_matrix", "kraus_channel", "square_operator", "qobjevo", "statevector", "complex_scalar", "circuit_ret")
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

            if fn in coupled_real_fns and lbl in real_only_slots_by_fn.get(fn, [])[:2]:
                continue

            if (is_mat or is_vec) and not st.get("any_imag", False):
                if is_vec:
                    in_rec = "[I1]"
                elif is_dm_only or chints["hints_psd_required"]:
                    in_rec = "[I2] (complex mixed non-diagonal density matrix)"
                elif is_herm_required:
                    in_rec = "[I2] (complex Hermitian with nonzero imaginary off-diagonals, H = H†)"
                else:
                    in_rec = "[I3] (generic complex non-Hermitian unitary via Ginibre-QR; or [I4] if general operator)"
                extra_note = (
                    " (returns real scalar — pair with local-unitary invariance [O2] + exact reference [O1]!)"
                    if ret_is_real_scalar else ""
                )
                cls_note = (
                    f" Invoke via the verified caller pattern in {callers[:2]} (do NOT guess raw internal class constructors!)."
                    if ("." in fn and callers) else ""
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
                        f"received ONLY purely real values (M == M*). Match observed runtime type and pair {in_rec} with {oracle_rec}{extra_note}.{cls_note}"
                    ),
                })
                continue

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
                        f"Hermitian matrices (even complex Hermitian matrices satisfy M == M† while M != M^T, silently masking `.dag()` bugs!). "
                        f"Feed a generic complex non-Hermitian unitary [I3] (or [I4] if non-unitary allowed) + {oracle_rec}."
                    ),
                })
                continue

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
                        f"[P4 SYMMETRIC-ONLY (M == M^T)] `{fn}` parameter `{lbl}` (kinds={kinds}{type_str}) only received transpose-symmetric matrices. "
                        f"Apply [I2] (complex Hermitian with imaginary off-diagonals) or [I3] (generic unitary) + {oracle_rec}."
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

    # P6: Joint multi-arg, 2q swap, ORTHOGONAL circuit gate-sets, Pauli odd-Y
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
        if cs.get("calls", 0) > 0 and not cs.get("complex_gate_seen", False):
            items.append({
                "priority": 6,
                "code": "CIRCUIT_REAL_GATES_ONLY",
                "fn": fn,
                "slot": "<circuit:real>",
                "recipe": "[I6:complex] + [O1]/[O3]",
                "callers": fn_callers.get(fn, []),
                "text": (
                    f"[P6 CIRCUIT REAL-MATRIX GATES ONLY] `{fn}` only received circuits with purely real-matrix gates "
                    f"(e.g., H/X/Z/CX/RY/CCX), which mask complex phase & conjugation faults! Add complex-phase gates "
                    f"(S, T, RZ(0.37), PhaseShift, U) + gauge-invariant unitary observables [O1]/[O3]."
                ),
            })
        if cs.get("calls", 0) > 0 and not cs.get("non_clifford_seen", False):
            items.append({
                "priority": 6,
                "code": "CIRCUIT_CLIFFORD_ONLY",
                "fn": fn,
                "slot": "<circuit:clifford>",
                "recipe": "[I6:nonclifford] + [O1]/[O3]",
                "callers": fn_callers.get(fn, []),
                "text": (
                    f"[P6 CIRCUIT CLIFFORD-ONLY] `{fn}` only received Clifford-subgroup gates (H/S/X/Y/Z/CX/CZ/SWAP). "
                    f"Add non-Clifford gates (T, RZ(0.37), RY(0.41), CCX/Toffoli) + gauge-invariant unitary checks [O1]/[O3]."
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

    # P7: Uncovered / boundary-branch targets (always attach verified public caller anchors!)
    br_set = all_branch_lines or set()
    any_pub_callers: list[str] = []
    for f_k, c_list in fn_callers.items():
        if not is_private_callable(f_k) and c_list:
            any_pub_callers.extend(c_list[:2])
    any_pub_callers = list(dict.fromkeys(any_pub_callers))[:4]
    for ut in (uncovered_targets or [])[:3]:
        nm = ut.get("name", "")
        miss = ut.get("missing") or []
        if not nm or not miss:
            continue
        miss_br = sorted(set(miss) & br_set)
        br_info = f" (branch headers: {miss_br[:6]})" if miss_br else ""
        ut_callers = fn_callers.get(nm) or any_pub_callers
        via_note = (
            f" Exercise through the verified high-level caller pattern in anchor(s) {ut_callers[:2]} "
            f"(do NOT guess raw internal class constructors or call private methods directly!)."
            if ("." in nm or is_private_callable(nm)) and ut_callers else ""
        )
        items.append({
            "priority": 7,
            "code": "UNCOVERED_BRANCH_BOUNDARY",
            "fn": nm,
            "slot": "<branch>",
            "recipe": "[O4] + [O1]",
            "callers": ut_callers,
            "text": (
                f"[P7 UNCOVERED/BOUNDARY BRANCH] `{nm}` still has uncovered lines {miss[:10]}{br_info}. "
                f"Apply [O4] (differential cross-checks against independent reference implementations, alternative algorithm/parameter modes, "
                f"threshold/sign boundaries, and documented exceptions) + [O1].{via_note}"
            ),
        })

    def _sort_key(x: dict[str, Any]) -> tuple:
        in_tabu = 1 if (x["code"], x["fn"], x["slot"]) in tabu else 0
        priv = 1 if is_private_callable(x["fn"]) else 0
        return (in_tabu, priv, x["priority"], x["fn"], x["slot"], x["code"])

    items.sort(key=_sort_key)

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

    probe_incomplete = bool(diag.get("probe_incomplete", False))
    p_stats = diag.get("return_probe_stats", {})
    inc_note = " [NOTE: probe budget/error incomplete — treat unprobed functions as UNKNOWN]" if probe_incomplete else ""

    if selected:
        lines = [
            f"Targeted Diagnostic Blind Spots (selected top {len(selected)} of {len(items)} findings; "
            f"4-state probe stats: {p_stats}{inc_note}):"
        ]
        for idx, it in enumerate(selected, 1):
            lines.append(f"{idx}. {it['text']}")
        gp_fns = diag.get("global_phase_sensitive_fns") or []
        if gp_fns:
            lines.append(
                f"Equivalence-fragility warning: existing tests for {gp_fns[:4]} failed under global-phase scaling "
                f"(avoid locking raw global phase unless explicitly required by API contract)."
            )
        prompt_block = "\n".join(lines)
    else:
        prompt_block = (
            f"No high-priority input-degeneracy or output-perturbation blind spots were detected on probed calls "
            f"(4-state probe stats: {p_stats}{inc_note}). "
            f"Focus your budget on [O4] differential cross-path checks, relational/threshold boundary cases, "
            f"and equivalence-stable quantitative assertions [O1] across public APIs."
        )

    return {
        "total_findings": len(items),
        "selected_count": len(selected),
        "counts": counts,
        "selected": selected,
        "p1_fns": p1_fns,
        "target_fns_for_verify": verify_fns,
        "probe_incomplete": probe_incomplete,
        "prompt_block": prompt_block,
    }


# ===========================================================================
# Stage 3b: Execution-Side Equivalence-Stability Gate (Internal G_equiv)
# Uses internal angles (theta=0.73, kraus=0.61/0.83), strictly disjoint from
# independent evaluation harness (`equiv_fp_eval.py`: 0.91, 0.77/-1.11).
# ===========================================================================

_EQUIV_GATE_WORKER = r'''
import functools, importlib, inspect, json, math, sys
import numpy as np
import pytest

cfg = json.loads(sys.argv[1])
module_import = cfg["module_import"]
test_file = cfg["test_file"]

INTERNAL_THETA = 0.73
INTERNAL_KRAUS_ALPHA = 0.61
INTERNAL_KRAUS_PHI = 0.83
PHASE_EXACT_EXCLUSIONS = ("global_phase", "controlled", "ctrl", "raw_vector")
CANONICAL_STATE_EXACT_NAMES = {
    "basis", "fock", "ket", "bra", "zero_ket", "qutrit_basis", "state_number_ket",
    "enr_fock", "bell_state", "ghz_state", "w_state", "singlet_state", "coherent",
    "spin_coherent", "spin_state", "phase_basis", "from_label", "from_int",
    "from_instruction", "evolve", "__init__",
}
CONFIRMED_GAUGE_STATE_HINTS = (
    "eigen", "groundstate", "eigs", "eigvals", "eigvecs", "diagonalize", "eigh",
    "rand_ket", "rand_statevector", "random_statevector", "state_prep", "prepare_state",
    "synth_state", "initialize_state", "haar_state",
)


def _kraus_u(r):
    W = np.eye(r, dtype=complex) * np.exp(1j * 0.41)
    if r >= 2:
        c, s = math.cos(INTERNAL_KRAUS_ALPHA), math.sin(INTERNAL_KRAUS_ALPHA)
        W[0, 0] = c
        W[0, 1] = np.exp(1j * INTERNAL_KRAUS_PHI) * s
        W[1, 0] = -np.exp(-1j * INTERNAL_KRAUS_PHI) * s
        W[1, 1] = c
    return W


def _is_confirmed_gauge_state_fn(fn_name):
    fn_low = (fn_name or "").lower()
    leaf = fn_low.split(".")[-1]
    if leaf in CANONICAL_STATE_EXACT_NAMES or any(ex in fn_low for ex in PHASE_EXACT_EXCLUSIONS):
        return False
    return any(h in fn_low for h in CONFIRMED_GAUGE_STATE_HINTS)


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


def _rotate_degenerate_eigenspace(ret, fn_name, args=(), kwargs=None):
    """Apply unitary basis rotation U strictly inside EXACT degenerate eigensubspaces (<=1e-12)
    and verify operator eigen-equation residual ||H V' - V' diag(e)|| <= 1e-11*(||H||+1) whenever H is observable.
    Near-degenerate spectra (e.g. H=diag(0, 5e-9)) are NEVER rotated as confirmed equivalence!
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
        # Group strictly EXACT degenerate eigenvalues (|lam_i - lam_j| <= 1e-12 * scale)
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
        if not groups:
            return ret, False
        H_op = _extract_op_mat(args, kwargs)
        # Case A: evecs is 2D ndarray (columns are eigenvectors)
        if isinstance(evecs_raw, np.ndarray) and evecs_raw.ndim == 2 and evecs_raw.shape[1] == ev.size:
            V0 = np.array(evecs_raw, dtype=complex, copy=True)
            V = np.array(evecs_raw, dtype=complex, copy=True)
            for grp in groups:
                U = _kraus_u(len(grp))
                V[:, grp] = V[:, grp] @ U
            if H_op is not None and H_op.shape[0] == V.shape[0]:
                h_scale = max(float(np.linalg.norm(H_op)), 1.0)
                orig_res = float(np.linalg.norm(H_op @ V0 - V0 * ev[np.newaxis, :]))
                rot_res = float(np.linalg.norm(H_op @ V - V * ev[np.newaxis, :]))
                if rot_res > max(1e-11 * h_scale, 10.0 * orig_res + 1e-11):
                    return ret, False
            return (evals_raw, V), True
        # Case B: evecs is list/ndarray of Qobj kets
        if hasattr(evecs_raw, "__len__") and len(evecs_raw) == ev.size and type(evecs_raw[0]).__name__ == "Qobj":
            from qutip import Qobj
            out_vecs = list(evecs_raw)
            V0_cols = np.column_stack([np.asarray(evecs_raw[i].full(), dtype=complex).ravel() for i in range(ev.size)])
            V_cols = V0_cols.copy()
            for grp in groups:
                rot = V0_cols[:, grp] @ _kraus_u(len(grp))
                V_cols[:, grp] = rot
                for pos, idx in enumerate(grp):
                    out_vecs[idx] = Qobj(rot[:, pos].reshape(evecs_raw[idx].shape), dims=evecs_raw[idx].dims)
            if H_op is not None and H_op.shape[0] == V_cols.shape[0]:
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


def _tx_leaf(ret, fn_name, eq_name, args=(), kwargs=None):
    fn_low = (fn_name or "").lower()
    if any(ex in fn_low for ex in PHASE_EXACT_EXCLUSIONS):
        return ret, False
    tname = type(ret).__name__
    mod = getattr(type(ret), "__module__", "") or ""
    if eq_name == "GLOBAL_PHASE_STATE":
        if not _is_confirmed_gauge_state_fn(fn_name):
            return ret, False
        if tname == "Qobj" and getattr(ret, "type", "") in ("ket", "bra") and hasattr(ret, "full"):
            from qutip import Qobj
            ph = np.exp(-1j * INTERNAL_THETA) if getattr(ret, "type", "") == "bra" else np.exp(1j * INTERNAL_THETA)
            arr = np.asarray(ret.full(), dtype=complex)
            if float(np.linalg.norm(arr)) > 1e-12:
                return Qobj(ph * arr, dims=ret.dims), True
        elif tname == "Statevector" and "qiskit.quantum_info" in mod:
            arr = np.asarray(ret.data, dtype=complex)
            if float(np.linalg.norm(arr)) > 1e-12:
                return type(ret)(np.exp(1j * INTERNAL_THETA) * arr, dims=ret.dims()), True
    elif eq_name == "EIGENSPACE_UNITARY_ROT":
        return _rotate_degenerate_eigenspace(ret, fn_name, args=args, kwargs=kwargs)
    elif eq_name == "GLOBAL_PHASE_CIRCUIT":
        if tname == "QuantumCircuit" and "qiskit" in mod and hasattr(ret, "global_phase"):
            try:
                p = ret.copy()
                p.global_phase = (float(p.global_phase) + INTERNAL_THETA) % (2.0 * math.pi)
                return p, True
            except Exception:
                return ret, False
        elif tname == "Circuit" and "cirq" in mod:
            try:
                import cirq as _c
                p = ret.copy()
                p.append(_c.global_phase_operation(np.exp(1j * INTERNAL_THETA)))
                return p, True
            except Exception:
                return ret, False
    elif eq_name == "KRAUS_UNITARY_MIX":
        if tname == "Kraus" and "qiskit.quantum_info" in mod and hasattr(ret, "data"):
            try:
                from qiskit.quantum_info import Kraus, SuperOp
                k_left, k_right = ret.data if (isinstance(ret.data, tuple) and len(ret.data) == 2) else (ret.data, None)
                if not (isinstance(k_left, list) and len(k_left) >= 1):
                    return ret, False
                st_l = np.stack([np.asarray(k, dtype=complex) for k in k_left], axis=0)
                W = _kraus_u(st_l.shape[0])
                mx_l = np.tensordot(W, st_l, axes=([1], [0]))
                if k_right is None:
                    cand = Kraus([mx_l[i] for i in range(mx_l.shape[0])], input_dims=ret.input_dims(), output_dims=ret.output_dims())
                elif isinstance(k_right, list) and len(k_right) == len(k_left):
                    # Generalized two-sided Kraus (K_left, K_right): mix BOTH sides with IDENTICAL unitary W!
                    st_r = np.stack([np.asarray(k, dtype=complex) for k in k_right], axis=0)
                    mx_r = np.tensordot(W, st_r, axes=([1], [0]))
                    cand = Kraus(([mx_l[i] for i in range(mx_l.shape[0])], [mx_r[i] for i in range(mx_r.shape[0])]), input_dims=ret.input_dims(), output_dims=ret.output_dims())
                else:
                    return ret, False
                # Verify SuperOp equivalence BEFORE returning!
                if np.allclose(SuperOp(cand).data, SuperOp(ret).data, rtol=1e-6, atol=1e-8):
                    return cand, True
                return ret, False
            except Exception:
                return ret, False
        elif "kraus" in fn_low and isinstance(ret, tuple) and len(ret) == 2 and isinstance(ret[0], list) and ret[0] and ret[1] is None:
            try:
                arrs = [np.asarray(k, dtype=complex) for k in ret[0]]
                if all(a.ndim == 2 and a.size <= 256 for a in arrs) and len({a.shape for a in arrs}) == 1:
                    st = np.stack(arrs, axis=0)
                    mx = np.tensordot(_kraus_u(st.shape[0]), st, axes=([1], [0]))
                    return ([mx[i] for i in range(mx.shape[0])], None), True
            except Exception:
                return ret, False
    return ret, False


def _tx(ret, fn_name, eq_name, args=(), kwargs=None):
    nr, ok = _tx_leaf(ret, fn_name, eq_name, args=args, kwargs=kwargs)
    if ok:
        return nr, True
    if eq_name != "EIGENSPACE_UNITARY_ROT" and isinstance(ret, tuple) and ret:
        el = list(ret)
        any_f = False
        for i in range(min(len(el), 4)):
            ne, f = _tx_leaf(el[i], fn_name, eq_name, args=args, kwargs=kwargs)
            if f:
                el[i] = ne
                any_f = True
        if any_f:
            return tuple(el), True
    return ret, False


active_eq = [None]
cur_node = [None]
trig_map = {}
_in_tx = [False]


def _wrap(fn_name, fn):
    @functools.wraps(fn)
    def _w(*args, **kwargs):
        if _in_tx[0]:
            return fn(*args, **kwargs)
        ret = fn(*args, **kwargs)
        eq = active_eq[0]
        if eq is not None:
            _in_tx[0] = True
            try:
                nr, f = _tx(ret, fn_name, eq, args=args, kwargs=kwargs)
                if f and cur_node[0]:
                    trig_map.setdefault(eq, set()).add(cur_node[0])
                return nr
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


target_mod = importlib.import_module(module_import)
for name, obj in list(vars(target_mod).items()):
    if name.startswith("__") and name.endswith("__"):
        continue
    if inspect.isfunction(obj) and getattr(obj, "__module__", "") == module_import:
        w = _wrap(name, obj)
        setattr(target_mod, name, w)
        _rebind_parents(module_import, name, obj, w)
    elif inspect.isclass(obj) and getattr(obj, "__module__", "") == module_import:
        for mname, mobj in list(vars(obj).items()):
            if mname.startswith("__") and mname not in ("__call__",):
                continue
            if inspect.isfunction(mobj):
                try:
                    setattr(obj, mname, _wrap(f"{name}.{mname}", mobj))
                except Exception:
                    pass


class _P:
    def __init__(self):
        self.failed = set()

    def pytest_runtest_setup(self, item):
        cur_node[0] = item.nodeid

    def pytest_runtest_logreport(self, report):
        if report.when in ("call", "setup") and report.failed:
            self.failed.add(report.nodeid)

    def pytest_runtest_teardown(self, item, nextitem):
        cur_node[0] = None


rejected = {}  # test_name -> eq_name
checks = {}
triggered_all = {}  # eq_name -> sorted list of test names
for eq in ("GLOBAL_PHASE_STATE", "EIGENSPACE_UNITARY_ROT", "GLOBAL_PHASE_CIRCUIT", "KRAUS_UNITARY_MIX"):
    active_eq[0] = eq
    trig_map[eq] = set()
    p = _P()
    rc = pytest.main(["-q", "--tb=no", "--no-header", "-p", "no:cacheprovider", test_file], plugins=[p])
    active_eq[0] = None
    checks[eq] = dict(triggered=sorted(trig_map[eq]), failed=sorted(p.failed), rc=int(rc))
    triggered_all[eq] = sorted(nid.split("::")[-1] for nid in trig_map[eq])
    for nid in (trig_map[eq] & p.failed):
        tname = nid.split("::")[-1]
        rejected.setdefault(tname, eq)

print("QPROBE_EQGATE_JSON:" + json.dumps({"rejected": rejected, "triggered": triggered_all, "checks": checks}, ensure_ascii=False))
'''


def filter_equiv_stable_tests(
    snippet_code: str,
    module_import: str,
    target_python: Path,
    timeout_sec: int = 120,
    return_status: bool = False,
):
    """Execution-side Equivalence-Stability Gate: reject & extract candidate tests that fail under G_equiv.

    When `return_status=True`, returns `(kept_snippet_code, rejected_list, gate_meta)` where `gate_meta["status"]`
    is explicitly one of:
      - `VERIFIED_CLEAN`       : gate triggered >=1 confirmed gauge transform and 0 tests failed
      - `REJECTED_SOME`        : gate rejected >=1 fragile test(s) for Attempt-2 repair
      - `NOT_TRIGGERED`        : gate ran cleanly, 0 confirmed gauge transforms triggered
      - `GATE_ERROR_OR_TIMEOUT`: gate subprocess timed out, errored, or failed to emit JSON (NEVER disguised as clean!)
    """
    def _ret(k: str, r: list[dict[str, str]], meta: dict[str, Any]):
        return (k, r, meta) if return_status else (k, r)

    if not snippet_code or not snippet_code.strip():
        return _ret(snippet_code, [], {"status": "NOT_TRIGGERED", "triggered_count": 0, "error": ""})
    try:
        tree = ast.parse(snippet_code)
    except SyntaxError as exc:
        return _ret(snippet_code, [], {"status": "GATE_ERROR_OR_TIMEOUT", "triggered_count": 0, "error": f"syntax_error:{exc}"})

    with tempfile.TemporaryDirectory(prefix="qprobe_eqgate_") as td:
        td_p = Path(td)
        tf = td_p / "test_eqgate_cand.py"
        wf = td_p / "_eqgate_worker.py"
        tf.write_text(snippet_code, encoding="utf-8")
        wf.write_text(_EQUIV_GATE_WORKER, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""
        env["MPLBACKEND"] = "Agg"
        try:
            proc = subprocess.run(
                [str(target_python), str(wf), json.dumps({"module_import": module_import, "test_file": str(tf)})],
                cwd=str(td_p),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            payload = None
            for ln in reversed((proc.stdout or "").splitlines()):
                if ln.startswith("QPROBE_EQGATE_JSON:"):
                    payload = json.loads(ln[len("QPROBE_EQGATE_JSON:"):])
                    break
            if payload is None:
                return _ret(snippet_code, [], {
                    "status": "GATE_ERROR_OR_TIMEOUT",
                    "triggered_count": 0,
                    "error": f"no_marker_rc={proc.returncode}:{(proc.stderr or '')[-200:]}",
                })
            rej_map: dict[str, str] = payload.get("rejected") or {}
            trig_by_eq: dict[str, list[str]] = payload.get("triggered") or {}
            trig_count = sum(len(v) for v in trig_by_eq.values())
        except subprocess.TimeoutExpired:
            return _ret(snippet_code, [], {"status": "GATE_ERROR_OR_TIMEOUT", "triggered_count": 0, "error": f"timeout({timeout_sec}s)"})
        except Exception as exc:
            return _ret(snippet_code, [], {"status": "GATE_ERROR_OR_TIMEOUT", "triggered_count": 0, "error": f"exc:{exc}"})

    if not rej_map:
        st = "VERIFIED_CLEAN" if trig_count > 0 else "NOT_TRIGGERED"
        return _ret(snippet_code, [], {"status": st, "triggered_count": trig_count, "triggered_by_eq": trig_by_eq, "checks": payload["checks"], "error": ""})

    lines = snippet_code.splitlines()
    kept_parts: list[str] = []
    rejected_items: list[dict[str, str]] = []
    kept_test_count = 0
    for node in tree.body:
        src_blk = "\n".join(lines[node.lineno - 1 : node.end_lineno])
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            if node.name in rej_map:
                rejected_items.append({
                    "name": node.name,
                    "transform": rej_map[node.name],
                    "source": src_blk,
                })
                continue
            kept_test_count += 1
        kept_parts.append(src_blk)

    kept_code = "\n\n".join(kept_parts) + "\n" if kept_test_count > 0 else ""
    return _ret(kept_code, rejected_items, {
        "status": "REJECTED_SOME",
        "checks": payload["checks"],
        "triggered_count": trig_count,
        "triggered_by_eq": trig_by_eq,
        "rejected_count": len(rejected_items),
        "error": "",
    })

