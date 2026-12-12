# Deterministic pytest suite for
# cirq.transformers.analytical_decompositions.quantum_shannon_decomposition
#
# Imports always come from the real installed package (never target_source_readonly).

import numpy as np
import pytest
import scipy.linalg

import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import (
    _global_phase_difference,
    _msb_demuxer,
    _multiplexed_cossin,
    _nth_gray,
    _recursive_decomposition,
    _single_qubit_decomposition,
    _TwoQubitGate,
    quantum_shannon_decomposition,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _random_unitary(dim: int, seed: int) -> np.ndarray:
    return cirq.testing.random_unitary(dim, random_state=seed)


def _unitary_of(qubits, ops) -> np.ndarray:
    return cirq.Circuit(ops).unitary(qubit_order=qubits)


# --------------------------------------------------------------------------- #
# public API: error conditions
# --------------------------------------------------------------------------- #
def test_non_unitary_matrix_raises_value_error():
    qubits = cirq.LineQubit.range(1)
    bad = np.array([[1.0, 1.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="unitary"):
        list(quantum_shannon_decomposition(qubits, bad))


def test_non_square_matrix_raises_value_error():
    qubits = cirq.LineQubit.range(2)
    bad = np.zeros((2, 4), dtype=complex)
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition(qubits, bad))


def test_non_power_of_two_shape_raises_value_error():
    u = _random_unitary(3, 1)
    with pytest.raises(ValueError, match=r"2\^n x 2\^n"):
        list(quantum_shannon_decomposition(cirq.LineQubit.range(2), u))


def test_one_by_one_matrix_raises_at_least_four():
    # A (1x1) unitary passes the shape/power-of-two test but is rejected by the
    # recursive step, which requires size at least 4.
    with pytest.raises(ValueError, match="at least 4"):
        list(quantum_shannon_decomposition([], np.array([[1.0 + 0j]])))


def test_atol_relaxes_unitarity_check():
    q = cirq.LineQubit(0)
    u = (1 + 5e-4) * np.eye(2)
    with pytest.raises(ValueError, match="unitary"):
        list(quantum_shannon_decomposition([q], u))
    # A loose tolerance should let the (slightly non-unitary) matrix through.
    ops = list(quantum_shannon_decomposition([q], u, atol=1e-2))
    assert isinstance(ops, list)


def test_atol_strict_raises_for_small_deviation():
    q = cirq.LineQubit(0)
    u = (1 + 1e-3) * np.eye(2)
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition([q], u, atol=1e-9))


# --------------------------------------------------------------------------- #
# public API: single qubit (2x2) base case
# --------------------------------------------------------------------------- #
def test_identity_single_qubit_yields_nothing():
    q = cirq.LineQubit(0)
    assert list(quantum_shannon_decomposition([q], np.eye(2))) == []


def test_global_phase_single_qubit():
    q = cirq.LineQubit(0)
    phase = 0.7
    u = np.exp(1j * phase) * np.eye(2)
    ops = list(quantum_shannon_decomposition([q], u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)
    assert not ops[0].qubits
    np.testing.assert_allclose(ops[0].gate.coefficient, np.exp(1j * phase), atol=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_single_qubit_random_preserves_unitary(seed):
    q = cirq.LineQubit(0)
    u = _random_unitary(2, seed)
    ops = list(quantum_shannon_decomposition([q], u))
    np.testing.assert_allclose(_unitary_of([q], ops), u, atol=1e-8)


@pytest.mark.parametrize(
    "gate",
    [
        cirq.X,
        cirq.Y,
        cirq.Z,
        cirq.S,
        cirq.T,
        cirq.H,
        cirq.rz(0.3),
        cirq.ry(0.7),
        cirq.rx(0.9),
        cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5),
    ],
)
def test_single_qubit_known_gates(gate):
    q = cirq.LineQubit(0)
    u = cirq.unitary(gate)
    ops = list(quantum_shannon_decomposition([q], u))
    assert len(ops) <= 3
    assert all(len(op.qubits) <= 1 for op in ops)
    np.testing.assert_allclose(_unitary_of([q], ops), u, atol=1e-8)


def test_single_qubit_global_phase_is_preserved():
    q = cirq.LineQubit(0)
    phase = 1.1
    u = np.exp(1j * phase) * cirq.unitary(cirq.H)
    ops = list(quantum_shannon_decomposition([q], u))
    np.testing.assert_allclose(_unitary_of([q], ops), u, atol=1e-8)


# --------------------------------------------------------------------------- #
# public API: multi-qubit recursive case
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_qubits,seed", [(2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)])
def test_n_qubit_random_preserves_unitary(n_qubits, seed):
    qubits = cirq.LineQubit.range(n_qubits)
    u = _random_unitary(2**n_qubits, seed)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_unitary_of(qubits, ops), u, atol=1e-5)


@pytest.mark.parametrize("gate", [cirq.CNOT, cirq.CZ, cirq.ISWAP, cirq.SWAP])
def test_known_two_qubit_gates(gate):
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(gate)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_unitary_of(qubits, ops), u, atol=1e-7)


def test_known_three_qubit_gate_toffoli():
    qubits = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.CCX)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_unitary_of(qubits, ops), u, atol=1e-5)


def test_multiqubit_global_phase_preserved():
    qubits = cirq.LineQubit.range(2)
    phase = 0.9
    u = np.exp(1j * phase) * _random_unitary(4, 31)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_unitary_of(qubits, ops), u, atol=1e-5)


def test_no_generic_matrix_gates_remain_in_output():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, 7)
    ops = list(quantum_shannon_decomposition(qubits, u))
    assert ops  # non-trivial decomposition
    assert all(not isinstance(op.gate, cirq.MatrixGate) for op in ops)


def test_output_ops_only_act_on_supplied_qubits():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, 8)
    ops = list(quantum_shannon_decomposition(qubits, u))
    qset = set(qubits)
    for op in ops:
        assert set(op.qubits) <= qset


def test_named_qubits_are_supported():
    qubits = [cirq.NamedQubit(f"q{i}") for i in range(3)]
    u = _random_unitary(8, 4)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_unitary_of(qubits, ops), u, atol=1e-5)


def test_decomposition_is_deterministic():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, 3)
    first = list(quantum_shannon_decomposition(qubits, u))
    second = list(quantum_shannon_decomposition(qubits, u))
    assert [str(op) for op in first] == [str(op) for op in second]


# --------------------------------------------------------------------------- #
# _single_qubit_decomposition
# --------------------------------------------------------------------------- #
def test_single_qubit_decomposition_identity_is_empty():
    q = cirq.LineQubit(0)
    assert list(_single_qubit_decomposition(q, np.eye(2))) == []


def test_single_qubit_decomposition_global_phase_branch():
    q = cirq.LineQubit(0)
    phase = 0.4
    ops = list(_single_qubit_decomposition(q, np.exp(1j * phase) * np.eye(2)))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_single_qubit_decomposition_random_matches_unitary(seed):
    q = cirq.LineQubit(0)
    u = _random_unitary(2, seed)
    ops = list(_single_qubit_decomposition(q, u))
    assert 0 < len(ops) <= 3
    np.testing.assert_allclose(_unitary_of([q], ops), u, atol=1e-9)


def test_single_qubit_decomposition_zero_diagonal_element_branch():
    # X has u[0, 0] == 0, exercising the fallback global-phase computation.
    q = cirq.LineQubit(0)
    u = cirq.unitary(cirq.X)
    ops = list(_single_qubit_decomposition(q, u))
    np.testing.assert_allclose(_unitary_of([q], ops), u, atol=1e-9)


# --------------------------------------------------------------------------- #
# _recursive_decomposition
# --------------------------------------------------------------------------- #
def test_recursive_decomposition_rejects_size_two():
    with pytest.raises(ValueError, match="at least 4"):
        list(_recursive_decomposition(cirq.LineQubit.range(1), np.eye(2)))


def test_recursive_decomposition_rejects_size_one():
    with pytest.raises(ValueError, match="at least 4"):
        list(_recursive_decomposition([], np.eye(1, dtype=complex)))


def test_recursive_decomposition_rejects_non_power_of_two():
    with pytest.raises(ValueError, match=r"2\^n"):
        list(_recursive_decomposition(cirq.LineQubit.range(2), np.eye(3, dtype=complex)))


def test_recursive_decomposition_size_four_yields_matrix_gate():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, 11)
    ops = list(_recursive_decomposition(qubits, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.MatrixGate)
    assert ops[0].qubits == tuple(qubits)
    np.testing.assert_allclose(cirq.unitary(ops[0].gate), u, atol=1e-9)


@pytest.mark.parametrize("seed", [12, 13])
def test_recursive_decomposition_size_eight_matches_unitary(seed):
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed)
    ops = list(_recursive_decomposition(qubits, u))
    np.testing.assert_allclose(_unitary_of(qubits, ops), u, atol=1e-6)


# --------------------------------------------------------------------------- #
# _msb_demuxer
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [21, 22])
def test_msb_demuxer_reconstructs_block_diagonal(seed):
    qubits = cirq.LineQubit.range(3)
    u1 = _random_unitary(4, seed)
    u2 = _random_unitary(4, seed + 100)
    ops = list(_msb_demuxer(qubits, u1, u2))
    expected = scipy.linalg.block_diag(u1, u2)
    np.testing.assert_allclose(_unitary_of(qubits, ops), expected, atol=1e-6)


# --------------------------------------------------------------------------- #
# _multiplexed_cossin
# --------------------------------------------------------------------------- #
def test_multiplexed_cossin_ry_zero_angles_only_cz():
    qubits = cirq.LineQubit.range(2)
    ops = list(_multiplexed_cossin(qubits, [0.0, 0.0], cirq.ry))
    assert len(ops) == 1
    assert ops[0].gate == cirq.CZ


def test_multiplexed_cossin_rz_zero_angles_only_cnot():
    qubits = cirq.LineQubit.range(2)
    ops = list(_multiplexed_cossin(qubits, [0.0, 0.0], cirq.rz))
    assert len(ops) == 2
    assert all(op.gate == cirq.CNOT for op in ops)


def test_multiplexed_cossin_nonzero_angles_emit_rotations():
    qubits = cirq.LineQubit.range(3)
    angles = [0.1, 0.2, 0.3, 0.4]
    ops = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    assert any(op.gate == cirq.CZ for op in ops)
    qset = set(qubits)
    assert all(set(op.qubits) <= qset for op in ops)


def _multiplexed_rz_reference(qubits, angles):
    """Reference for the code's multiplexed Rz: sum_c |c><c| (x) Rz(2*theta_c).

    ``qubits[0]`` is the main (most significant) qubit and ``qubits[1:]`` are the
    control qubits, with the control register read in big-endian order.
    """
    n_controls = len(qubits) - 1
    diag = np.zeros(2 ** len(qubits), dtype=complex)
    for idx in range(len(diag)):
        main_bit = idx >> n_controls
        control = idx & ((1 << n_controls) - 1)
        diag[idx] = np.exp(1j * (2 * main_bit - 1) * angles[control])
    return np.diag(diag)


@pytest.mark.parametrize("n_qubits", [2, 3, 4])
def test_multiplexed_cossin_rz_matches_multiplexed_reference(n_qubits):
    qubits = cirq.LineQubit.range(n_qubits)
    angles = list(np.linspace(-0.5, 0.9, 2 ** (n_qubits - 1)))
    ops = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    expected = _multiplexed_rz_reference(qubits, angles)
    np.testing.assert_allclose(_unitary_of(qubits, ops), expected, atol=1e-9)


@pytest.mark.parametrize("n_qubits", [2, 3])
def test_multiplexed_cossin_rz_uniform_angles_are_single_rotation(n_qubits):
    qubits = cirq.LineQubit.range(n_qubits)
    theta = 0.37
    ops = list(_multiplexed_cossin(qubits, [theta] * 2 ** (n_qubits - 1), cirq.rz))
    expected = np.kron(cirq.unitary(cirq.rz(2 * theta)), np.eye(2 ** (n_qubits - 1)))
    np.testing.assert_allclose(_unitary_of(qubits, ops), expected, atol=1e-9)


def test_multiplexed_cossin_default_rot_func_is_ry():
    qubits = cirq.LineQubit.range(2)
    ops_default = list(_multiplexed_cossin(qubits, [0.1, 0.2]))
    ops_ry = list(_multiplexed_cossin(qubits, [0.1, 0.2], cirq.ry))
    assert [str(op) for op in ops_default] == [str(op) for op in ops_ry]


# --------------------------------------------------------------------------- #
# _global_phase_difference
# --------------------------------------------------------------------------- #
def test_global_phase_difference_zero_for_exact_match():
    q = cirq.LineQubit(0)
    u = cirq.unitary(cirq.X)
    assert abs(_global_phase_difference(u, [cirq.X(q)])) < 1e-9


def test_global_phase_difference_recovers_phase():
    q = cirq.LineQubit(0)
    phase = 0.35
    u = np.exp(1j * phase) * cirq.unitary(cirq.X)
    np.testing.assert_allclose(_global_phase_difference(u, [cirq.X(q)]), phase, atol=1e-9)


# --------------------------------------------------------------------------- #
# _nth_gray
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "n,expected",
    [(0, 0), (1, 1), (2, 3), (3, 2), (4, 6), (5, 7), (6, 5), (7, 4), (8, 12)],
)
def test_nth_gray_known_values(n, expected):
    assert _nth_gray(n) == expected


def test_nth_gray_consecutive_differ_by_single_bit():
    for n in range(64):
        assert bin(_nth_gray(n) ^ _nth_gray(n + 1)).count("1") == 1


# --------------------------------------------------------------------------- #
# _TwoQubitGate
# --------------------------------------------------------------------------- #
def test_two_qubit_gate_attributes_and_mutability():
    matrix = np.eye(4, dtype=complex)
    gate = _TwoQubitGate(location=2, matrix=matrix)
    assert gate.location == 2
    np.testing.assert_array_equal(gate.matrix, matrix)
    replacement = np.zeros((4, 4), dtype=complex)
    gate.matrix = replacement
    assert gate.matrix is replacement
