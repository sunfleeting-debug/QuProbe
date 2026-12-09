"""Deterministic unit tests for ``qiskit.synthesis.multi_controlled.mcx_synthesis``.

These tests import the *installed* package (never the read-only source copy in this
directory) and validate structure, error handling and the actual unitary behaviour of
every public synthesis routine plus the module level helpers.

The behavioural checks rely on a small, self-contained ideal MCX reference because the
multi-controlled X gate is a simple permutation on the computational basis.
"""

from __future__ import annotations

from math import pi

import numpy as np
import pytest

from qiskit.circuit import AncillaRegister, QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector

from qiskit.synthesis.multi_controlled.mcx_synthesis import (
    _build_logn_depth_ccx_ladder,
    _linear_depth_ladder_ops,
    _n_parallel_ccx_x,
    _synth_mcx_special_cases,
    synth_c3x,
    synth_c4x,
    synth_mcx_1_clean_b95,
    synth_mcx_1_clean_kg24,
    synth_mcx_1_dirty_kg24,
    synth_mcx_1_kg24,
    synth_mcx_2_clean_kg24,
    synth_mcx_2_dirty_kg24,
    synth_mcx_2_kg24,
    synth_mcx_gray_code,
    synth_mcx_n_clean_m15,
    synth_mcx_n_dirty_i15,
    synth_mcx_noaux_hp24,
    synth_mcx_noaux_v24,
)

ATOL = 1e-9

# --------------------------------------------------------------------------------------
# Public synthesis functions (name, callable)
# --------------------------------------------------------------------------------------
PUBLIC_FUNCS = [
    ("synth_mcx_n_dirty_i15", synth_mcx_n_dirty_i15),
    ("synth_mcx_n_clean_m15", synth_mcx_n_clean_m15),
    ("synth_mcx_1_clean_b95", synth_mcx_1_clean_b95),
    ("synth_mcx_gray_code", synth_mcx_gray_code),
    ("synth_mcx_noaux_v24", synth_mcx_noaux_v24),
    ("synth_mcx_noaux_hp24", synth_mcx_noaux_hp24),
    ("synth_mcx_1_kg24", synth_mcx_1_kg24),
    ("synth_mcx_1_clean_kg24", synth_mcx_1_clean_kg24),
    ("synth_mcx_1_dirty_kg24", synth_mcx_1_dirty_kg24),
    ("synth_mcx_2_kg24", synth_mcx_2_kg24),
    ("synth_mcx_2_clean_kg24", synth_mcx_2_clean_kg24),
    ("synth_mcx_2_dirty_kg24", synth_mcx_2_dirty_kg24),
]

# Ancilla-free routines whose full unitary must equal the ideal MCX matrix exactly.
ANCILLA_FREE = [
    ("synth_mcx_gray_code", synth_mcx_gray_code),
    ("synth_mcx_noaux_v24", synth_mcx_noaux_v24),
    ("synth_mcx_noaux_hp24", synth_mcx_noaux_hp24),
    ("synth_c3x", synth_c3x),
    ("synth_c4x", synth_c4x),
]


# --------------------------------------------------------------------------------------
# Reference model / assertion helpers
# --------------------------------------------------------------------------------------
def ideal_mcx_matrix(num_ctrl_qubits: int) -> np.ndarray:
    """Dense unitary of a `k`-controlled X on qubits ``0..k`` (little endian)."""
    k = num_ctrl_qubits
    dim = 1 << (k + 1)
    matrix = np.zeros((dim, dim), dtype=complex)
    all_ctrl = (1 << k) - 1
    for basis in range(dim):
        if basis & all_ctrl == all_ctrl:
            target = basis ^ (1 << k)
        else:
            target = basis
        matrix[target, basis] = 1.0
    return matrix


def assert_full_mcx(circuit: QuantumCircuit, num_ctrl_qubits: int) -> None:
    """Assert the whole circuit unitary is exactly the ideal MCX (no ancillas used)."""
    k = num_ctrl_qubits
    assert circuit.num_qubits == k + 1
    unitary = Operator(circuit).data
    assert np.allclose(unitary, ideal_mcx_matrix(k), atol=ATOL)


def assert_subspace_mcx(circuit: QuantumCircuit, num_ctrl_qubits: int) -> None:
    """Assert the circuit is exactly MCX on the subspace where all ancillas are ``|0>``.

    Every computational basis state with zeroed ancilla register must be mapped to the
    corresponding MCX basis state (still with zeroed ancillas) with unit amplitude.
    """
    k = num_ctrl_qubits
    n = circuit.num_qubits
    unitary = Operator(circuit).data
    all_ctrl = (1 << k) - 1
    for basis in range(1 << n):
        if basis >> (k + 1):  # any ancilla bit set -> skip
            continue
        expected = basis ^ (1 << k) if basis & all_ctrl == all_ctrl else basis
        column = unitary[:, basis]
        magnitudes = np.abs(column)
        assert magnitudes[expected] == pytest.approx(1.0, abs=ATOL)
        assert np.count_nonzero(magnitudes > ATOL) == 1
        assert column[expected] == pytest.approx(1.0 + 0.0j, abs=ATOL)


def subspace_structure(circuit: QuantumCircuit, num_ctrl_qubits: int):
    """Return ``(is_permutation, ancilla_was_dirtied, phases)`` on the ancilla-``|0>`` subspace."""
    k = num_ctrl_qubits
    n = circuit.num_qubits
    unitary = Operator(circuit).data
    is_permutation = True
    dirtied = False
    phases = set()
    for basis in range(1 << n):
        if basis >> (k + 1):
            continue
        column = unitary[:, basis]
        nonzero = np.flatnonzero(np.abs(column) > ATOL)
        if len(nonzero) != 1 or abs(abs(column[nonzero[0]]) - 1.0) > ATOL:
            is_permutation = False
            continue
        out = int(nonzero[0])
        if out >> (k + 1):
            dirtied = True
        phases.add(complex(np.round(column[out] / abs(column[out]), 6)))
    return is_permutation, dirtied, phases


def signature(circuit: QuantumCircuit):
    """A cheap structural fingerprint used to compare equivalent synthesis variants."""
    return (
        circuit.num_qubits,
        tuple(sorted(circuit.count_ops().items())),
        tuple(sorted((r.name, r.size) for r in circuit.qregs)),
    )


# --------------------------------------------------------------------------------------
# Basic contract tests
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,func", PUBLIC_FUNCS, ids=[n for n, _ in PUBLIC_FUNCS])
def test_public_functions_return_quantum_circuit(name, func):
    circuit = func(5)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= 6


@pytest.mark.parametrize("name,func", PUBLIC_FUNCS, ids=[n for n, _ in PUBLIC_FUNCS])
def test_negative_control_count_raises_qiskit_error(name, func):
    with pytest.raises(QiskitError, match=f"{name} cannot be called with a negative number"):
        func(-1)
    with pytest.raises(QiskitError, match=f"{name} cannot be called with a negative number"):
        func(-100)


DELEGATING_FUNCS = [
    ("synth_mcx_n_clean_m15", synth_mcx_n_clean_m15),
    ("synth_mcx_1_clean_b95", synth_mcx_1_clean_b95),
    ("synth_mcx_gray_code", synth_mcx_gray_code),
    ("synth_mcx_1_kg24", synth_mcx_1_kg24),
    ("synth_mcx_1_clean_kg24", synth_mcx_1_clean_kg24),
    ("synth_mcx_1_dirty_kg24", synth_mcx_1_dirty_kg24),
    ("synth_mcx_2_kg24", synth_mcx_2_kg24),
    ("synth_mcx_2_clean_kg24", synth_mcx_2_clean_kg24),
    ("synth_mcx_2_dirty_kg24", synth_mcx_2_dirty_kg24),
]


@pytest.mark.parametrize("name,func", PUBLIC_FUNCS, ids=[n for n, _ in PUBLIC_FUNCS])
def test_zero_one_two_controls_are_exact_mcx(name, func):
    for k in (0, 1, 2):
        circuit = func(k)
        assert circuit.num_qubits == k + 1
        assert_full_mcx(circuit, k)


@pytest.mark.parametrize("name,func", DELEGATING_FUNCS, ids=[n for n, _ in DELEGATING_FUNCS])
def test_functions_with_explicit_special_cases_delegate(name, func):
    for k in (0, 1, 2):
        assert signature(func(k)) == signature(_synth_mcx_special_cases(k))


def test_special_cases_explicit():
    x_circuit = _synth_mcx_special_cases(0)
    assert x_circuit.num_qubits == 1
    assert dict(x_circuit.count_ops()) == {"x": 1}

    cx_circuit = _synth_mcx_special_cases(1)
    assert cx_circuit.num_qubits == 2
    assert dict(cx_circuit.count_ops()) == {"cx": 1}

    ccx_circuit = _synth_mcx_special_cases(2)
    assert ccx_circuit.num_qubits == 3
    assert dict(ccx_circuit.count_ops()) == {"ccx": 1}


@pytest.mark.parametrize("bad", [3, 4, 10, -1])
def test_special_cases_reject_other_counts(bad):
    with pytest.raises(QiskitError, match="should be called with only 0, 1, or 2 controls"):
        _synth_mcx_special_cases(bad)


# --------------------------------------------------------------------------------------
# Behavioral correctness (unitary) across the whole parameter range
# --------------------------------------------------------------------------------------
EXACT_SUBSPACE_CASES = [
    (synth_mcx_n_dirty_i15, [0, 1, 2, 3, 4, 5]),
    (synth_mcx_n_clean_m15, [0, 1, 2, 3, 4, 5]),
    (synth_mcx_1_clean_b95, [0, 1, 2, 3, 4, 5, 6]),
    (synth_mcx_gray_code, [0, 1, 2, 3, 4, 5, 6]),
    (synth_mcx_noaux_v24, [0, 1, 2, 3, 4, 5, 6]),
    (synth_mcx_noaux_hp24, [0, 1, 2, 3, 4, 5, 6]),
    (synth_mcx_1_kg24, [0, 1, 2, 3, 4, 5, 6]),
    (synth_mcx_2_kg24, [0, 1, 2, 3, 4, 5]),
    (synth_mcx_1_clean_kg24, [3, 4, 5, 6]),
    (synth_mcx_1_dirty_kg24, [3, 4, 5, 6]),
    (synth_mcx_2_clean_kg24, [3, 4, 5]),
    (synth_mcx_2_dirty_kg24, [3, 4, 5]),
]


@pytest.mark.parametrize(
    "func,k",
    [pytest.param(f, k, id=f"{f.__name__}-k{k}") for f, ks in EXACT_SUBSPACE_CASES for k in ks],
)
def test_exact_mcx_on_ancilla_zero_subspace(func, k):
    assert_subspace_mcx(func(k), k)


@pytest.mark.parametrize(
    "name,func",
    [("synth_mcx_gray_code", synth_mcx_gray_code),
     ("synth_mcx_noaux_v24", synth_mcx_noaux_v24),
     ("synth_mcx_noaux_hp24", synth_mcx_noaux_hp24)],
)
@pytest.mark.parametrize("k", [0, 1, 2, 3, 4, 5, 6])
def test_full_unitary_matches_ideal_for_ancilla_free(name, func, k):
    assert_full_mcx(func(k), k)


@pytest.mark.parametrize("k", [3, 4])
def test_c3x_c4x_are_exact(k):
    func = synth_c3x if k == 3 else synth_c4x
    circuit = func()
    assert circuit.num_qubits == k + 1
    assert_full_mcx(circuit, k)


def test_ancilla_free_circuits_are_self_inverse():
    for func in (synth_mcx_gray_code, synth_mcx_noaux_v24, synth_mcx_noaux_hp24):
        for k in (3, 4, 5):
            circuit = func(k)
            squared = Operator(circuit) @ Operator(circuit)
            assert np.allclose(squared.data, np.eye(2 ** (k + 1)), atol=ATOL)


def test_b95_small_cases_reuse_c3x_c4x():
    assert signature(synth_mcx_1_clean_b95(3)) == signature(synth_c3x())
    assert signature(synth_mcx_1_clean_b95(4)) == signature(synth_c4x())
    assert np.allclose(Operator(synth_mcx_1_clean_b95(3)).data, Operator(synth_c3x()).data)
    assert np.allclose(Operator(synth_mcx_1_clean_b95(4)).data, Operator(synth_c4x()).data)


def test_statevector_random_input_matches_ideal():
    """Seeded statevector check on a superposition (independent of the operator check)."""
    rng = np.random.default_rng(20240617)
    k = 4
    circuit = synth_mcx_gray_code(k)
    dim = 1 << (k + 1)
    raw = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    state = Statevector(raw / np.linalg.norm(raw))
    evolved = state.evolve(circuit)
    expected = ideal_mcx_matrix(k) @ state.data
    assert np.allclose(evolved.data, expected, atol=1e-9)


# --------------------------------------------------------------------------------------
# Structural invariants: qubit counts and gate counts / bounds
# --------------------------------------------------------------------------------------
def test_qubit_count_formulas():
    for k in range(0, 9):
        expected = (k + 1) if k <= 3 else (2 * k - 1)
        assert synth_mcx_n_dirty_i15(k).num_qubits == expected

        expected = (k + 1) if k <= 2 else (2 * k - 1)
        assert synth_mcx_n_clean_m15(k).num_qubits == expected

        if k <= 2:
            expected = k + 1
        elif k == 3:
            expected = 4
        elif k == 4:
            expected = 5
        else:
            expected = k + 2
        assert synth_mcx_1_clean_b95(k).num_qubits == expected

        for func in (synth_mcx_gray_code, synth_mcx_noaux_v24, synth_mcx_noaux_hp24):
            assert func(k).num_qubits == k + 1

        assert synth_mcx_1_kg24(k).num_qubits == (k + 1 if k <= 2 else k + 2)
        assert synth_mcx_2_kg24(k).num_qubits == (k + 1 if k <= 2 else k + 3)
        assert synth_mcx_1_clean_kg24(k).num_qubits == (k + 1 if k <= 2 else k + 2)
        assert synth_mcx_1_dirty_kg24(k).num_qubits == (k + 1 if k <= 2 else k + 2)
        assert synth_mcx_2_clean_kg24(k).num_qubits == (k + 1 if k <= 2 else k + 3)
        assert synth_mcx_2_dirty_kg24(k).num_qubits == (k + 1 if k <= 2 else k + 3)


@pytest.mark.parametrize("k", [4, 5, 6, 7, 8])
def test_n_dirty_i15_cx_count_is_8k_minus_6(k):
    ops = synth_mcx_n_dirty_i15(k).count_ops()
    assert ops.get("cx", 0) == 8 * k - 6
    assert ops.get("ccx", 0) == 0


@pytest.mark.parametrize("k", [3, 4, 5, 6, 7, 8])
def test_n_clean_m15_uses_expected_toffoli_ladder(k):
    ops = synth_mcx_n_clean_m15(k).count_ops()
    assert ops.get("rccx", 0) == 2 * (k - 2)
    assert ops.get("ccx", 0) == 1


@pytest.mark.parametrize("k", [5, 6, 7, 8])
def test_b95_cx_count_within_documented_bound(k):
    ops = synth_mcx_1_clean_b95(k).count_ops()
    assert 0 < ops.get("cx", 0) <= 16 * k - 24


@pytest.mark.parametrize("k", [3, 4, 5, 6, 7, 8])
def test_gray_code_exponential_cx_count(k):
    ops = synth_mcx_gray_code(k).count_ops()
    assert ops.get("cx", 0) == 2 ** k - 2
    assert ops.get("cu1", 0) == 2 ** k - 1
    assert ops.get("h", 0) == 2


def test_gray_code_hadamard_bracketing():
    circuit = synth_mcx_gray_code(5)
    last = circuit.num_qubits - 1
    assert circuit.data[0].operation.name == "h"
    assert circuit.data[0].qubits[0]._index == last
    assert circuit.data[-1].operation.name == "h"
    assert circuit.data[-1].qubits[0]._index == last


@pytest.mark.parametrize("k", [3, 4, 5, 6, 7, 8])
def test_kg24_one_ancilla_gate_counts(k):
    clean_ops = synth_mcx_1_clean_kg24(k).count_ops()
    assert clean_ops.get("rccx", 0) == 2 * (k - 2)
    assert clean_ops.get("ccx", 0) == 1

    dirty_ops = synth_mcx_1_dirty_kg24(k).count_ops()
    assert dirty_ops.get("rccx", 0) == 4 * k - 10
    assert dirty_ops.get("ccx", 0) == 2


@pytest.mark.parametrize("k", [3, 4, 5, 6, 7, 8])
def test_kg24_two_ancilla_gate_counts(k):
    clean_ops = synth_mcx_2_clean_kg24(k).count_ops()
    assert clean_ops.get("rccx", 0) == 2 * (k - 2)
    assert clean_ops.get("ccx", 0) == 1

    dirty_ops = synth_mcx_2_dirty_kg24(k).count_ops()
    assert dirty_ops.get("rccx", 0) == 4 * k - 10
    assert dirty_ops.get("ccx", 0) == 2


def test_kg24_register_layout_and_names():
    one = synth_mcx_1_kg24(5)
    assert one.name == "mcx_linear_depth"
    assert [(r.name, r.size) for r in one.qregs] == [("ctrl", 5), ("targ", 1), ("anc", 1)]
    anc_one = [r for r in one.qregs if r.name == "anc"]
    assert len(anc_one) == 1 and isinstance(anc_one[0], AncillaRegister)

    two = synth_mcx_2_kg24(5)
    assert two.name == "mcx_logn_depth"
    assert [(r.name, r.size) for r in two.qregs] == [("ctrl", 5), ("targ", 1), ("anc", 2)]
    anc_two = [r for r in two.qregs if r.name == "anc"]
    assert isinstance(anc_two[0], AncillaRegister)


def test_kg24_clean_dirty_wrappers_are_consistent():
    for k in (3, 4, 5, 6):
        assert signature(synth_mcx_1_clean_kg24(k)) == signature(synth_mcx_1_kg24(k, clean=True))
        assert signature(synth_mcx_1_dirty_kg24(k)) == signature(synth_mcx_1_kg24(k, clean=False))
        assert signature(synth_mcx_2_clean_kg24(k)) == signature(synth_mcx_2_kg24(k, clean=True))
        assert signature(synth_mcx_2_dirty_kg24(k)) == signature(synth_mcx_2_kg24(k, clean=False))


# --------------------------------------------------------------------------------------
# synth_mcx_n_dirty_i15 keyword variants: relative_phase / action_only
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_relative_phase_is_a_permutation_up_to_fourth_root_phase(k):
    circuit = synth_mcx_n_dirty_i15(k, relative_phase=True)
    is_permutation, dirtied, phases = subspace_structure(circuit, k)
    assert is_permutation
    assert not dirtied  # the reset part still restores a clean ancilla
    fourth_roots = {1.0 + 0j, -1.0 + 0j, 0 + 1j, 0 - 1j}
    for phase in phases:
        assert min(abs(phase - root) for root in fourth_roots) < 1e-6
    # relative-phase optimisation genuinely changes the gate for k >= 3
    assert phases - {1.0 + 0j}, "expected at least one non-trivial relative phase"


@pytest.mark.parametrize("k", [4, 5, 6])
def test_action_only_leaves_ancilla_dirty(k):
    circuit = synth_mcx_n_dirty_i15(k, action_only=True)
    is_permutation, dirtied, _ = subspace_structure(circuit, k)
    assert is_permutation
    assert dirtied, "action-only circuit should not reset the ancilla"


def test_relative_phase_action_only_combination_is_valid_unitary():
    for k in (4, 5, 6):
        circuit = synth_mcx_n_dirty_i15(k, relative_phase=True, action_only=True)
        assert circuit.num_qubits == 2 * k - 1
        assert Operator(circuit).is_unitary()


def test_n_dirty_keyword_variants_default_matches_plain_call():
    plain = synth_mcx_n_dirty_i15(5)
    explicit = synth_mcx_n_dirty_i15(5, relative_phase=False, action_only=False)
    assert signature(plain) == signature(explicit)
    assert np.allclose(Operator(plain).data, Operator(explicit).data)


# --------------------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_n_parallel_ccx_x_structure(n):
    circuit = _n_parallel_ccx_x(n)
    assert circuit.num_qubits == 3 * n
    assert circuit.name == f"ccxn_{n}"
    ops = circuit.count_ops()
    assert ops.get("rccx", 0) == n
    assert ops.get("x", 0) == n
    assert Operator(circuit).is_unitary()


@pytest.mark.parametrize("n", [1, 2, 3])
def test_n_parallel_ccx_x_apply_x_false(n):
    circuit = _n_parallel_ccx_x(n, apply_x=False)
    assert circuit.num_qubits == 3 * n
    ops = circuit.count_ops()
    assert ops.get("rccx", 0) == n
    assert ops.get("x", 0) is None or ops.get("x", 0) == 0


@pytest.mark.parametrize("bad", [2, 1, 0, -3])
def test_linear_depth_ladder_ops_rejects_small_input(bad):
    with pytest.raises(QiskitError, match="n_ctrls >= 3"):
        _linear_depth_ladder_ops(bad)


@pytest.mark.parametrize("k,expected_final", [(3, 2), (4, 1), (5, 0), (6, 0), (9, 0), (10, 0)])
def test_linear_depth_ladder_ops_structure(k, expected_final):
    circuit, final_ctrl = _linear_depth_ladder_ops(k)
    assert circuit.num_qubits == k + 1
    assert final_ctrl == expected_final
    assert 0 <= final_ctrl < k
    assert Operator(circuit).is_unitary()


@pytest.mark.parametrize("k", [3, 4, 5, 6, 7, 8, 9, 10])
def test_build_logn_depth_ccx_ladder_structure(k):
    ctrls = list(range(k))
    circuit, final_ctrls = _build_logn_depth_ccx_ladder(k, ctrls)
    assert circuit.num_qubits == k + 1
    assert final_ctrls == sorted(final_ctrls)
    assert len(set(final_ctrls)) == len(final_ctrls)
    assert all(0 <= idx < k for idx in final_ctrls)
    assert Operator(circuit).is_unitary()


def test_build_logn_depth_ccx_ladder_known_final_ctrls():
    expected = {3: [2], 4: [1], 5: [0], 6: [0, 5], 7: [0, 4], 8: [0, 3], 9: [0, 2], 10: [0, 1]}
    for k, want in expected.items():
        _, final_ctrls = _build_logn_depth_ccx_ladder(k, list(range(k)))
        assert final_ctrls == want


def test_build_logn_depth_ccx_ladder_skip_cond_clean_differs():
    for k in (3, 5, 8):
        full, _ = _build_logn_depth_ccx_ladder(k, list(range(k)), skip_cond_clean=False)
        skipped, _ = _build_logn_depth_ccx_ladder(k, list(range(k)), skip_cond_clean=True)
        # skipping the conditionally-clean step removes exactly one gate for these sizes
        assert full.count_ops().get("rccx", 0) == skipped.count_ops().get("rccx", 0) + 1


# --------------------------------------------------------------------------------------
# Determinism / reproducibility
# --------------------------------------------------------------------------------------
def test_synthesis_is_deterministic():
    for name, func in PUBLIC_FUNCS:
        first = func(5)
        second = func(5)
        assert signature(first) == signature(second)
        assert np.array_equal(Operator(first).data, Operator(second).data)


# --------------------------------------------------------------------------------------
# Additional invariants (refinement pass): unitarity, gate alphabets, wrapper internals
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,func", PUBLIC_FUNCS, ids=[n for n, _ in PUBLIC_FUNCS])
def test_synthesis_circuits_are_unitary(name, func):
    for k in (3, 4, 5):
        circuit = func(k)
        if circuit.num_qubits <= 8:  # keep the dense operator small
            assert Operator(circuit).is_unitary()


@pytest.mark.parametrize("k", [4, 5, 6, 7, 8])
def test_n_dirty_i15_has_no_explicit_toffoli(k):
    ops = synth_mcx_n_dirty_i15(k).count_ops()
    assert "ccx" not in ops
    assert "rccx" not in ops


@pytest.mark.parametrize("k", [3, 4, 5, 6, 7, 8])
def test_linear_depth_ladder_gate_alphabet(k):
    circuit, final_ctrl = _linear_depth_ladder_ops(k)
    assert set(circuit.count_ops()) <= {"rccx", "x"}
    assert isinstance(final_ctrl, int)


@pytest.mark.parametrize("k", [3, 4, 5, 6, 7, 8, 9, 10])
def test_build_logn_depth_ladder_gate_alphabet(k):
    circuit, _ = _build_logn_depth_ccx_ladder(k, list(range(k)))
    assert set(circuit.count_ops()) <= {"rccx", "x"}


def test_dirty_wrappers_expose_ancilla_register():
    for func, size in ((synth_mcx_1_dirty_kg24, 1), (synth_mcx_2_dirty_kg24, 2)):
        circuit = func(5)
        anc = [r for r in circuit.qregs if r.name == "anc"]
        assert len(anc) == 1
        assert isinstance(anc[0], AncillaRegister)
        assert anc[0].size == size


@pytest.mark.parametrize("k", [0, 1, 2, 3, 4])
def test_keyword_variants_are_always_unitary(k):
    for relative_phase in (False, True):
        for action_only in (False, True):
            circuit = synth_mcx_n_dirty_i15(
                k, relative_phase=relative_phase, action_only=action_only
            )
            assert Operator(circuit).is_unitary()

@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_gray_code_cu1_angles_use_scaled_lambda(k):
    circuit = synth_mcx_gray_code(k)
    expected = pi / (2 ** (k - 1))
    angles = [float(i.operation.params[0]) for i in circuit.data if i.operation.name == "cu1"]
    assert len(angles) == 2 ** k - 1
    assert all(abs(abs(angle) - expected) < 1e-12 for angle in angles)
    assert any(angle > 0 for angle in angles) and any(angle < 0 for angle in angles)


@pytest.mark.parametrize("k", [4, 5, 6])
def test_keyword_variants_produce_different_circuits(k):
    default = synth_mcx_n_dirty_i15(k)
    relative_phase = synth_mcx_n_dirty_i15(k, relative_phase=True)
    action_only = synth_mcx_n_dirty_i15(k, action_only=True)
    assert signature(default) != signature(relative_phase)
    assert signature(default) != signature(action_only)
    assert signature(relative_phase) != signature(action_only)


def test_each_call_builds_a_fresh_circuit():
    for name, func in PUBLIC_FUNCS:
        assert func(4) is not func(4)