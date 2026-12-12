from __future__ import annotations

# === Segment 0 ===
"""Deterministic pytest suite for
``cirq.transformers.analytical_decompositions.quantum_shannon_decomposition``.

The module under test is imported from the installed ``cirq`` package (never from
``target_source_readonly``).  Tests cover the public decomposition entry point as
well as the private helpers that implement the individual algorithmic stages.

All randomness is seeded so the suite is fully deterministic.
"""
import importlib
import inspect
import numpy as np
import pytest
from scipy.linalg import block_diag
import cirq
qsd = importlib.import_module('cirq.transformers.analytical_decompositions.quantum_shannon_decomposition')
ATOL = 1e-08

def _ops_unitary(ops, qubits) -> np.ndarray:
    """Unitary of ``ops`` in the computational basis ordered by ``qubits``."""
    return cirq.Circuit(ops).unitary(qubit_order=list(qubits))

def _assert_matches(u: np.ndarray, ops, qubits, atol: float=ATOL) -> np.ndarray:
    """Assert the decomposition reproduces ``u`` *including* global phase."""
    actual = _ops_unitary(ops, qubits)
    assert actual.shape == u.shape
    np.testing.assert_allclose(actual, u, atol=atol)
    return actual

def _random_unitary(n: int, seed: int) -> np.ndarray:
    return cirq.testing.random_unitary(n, random_state=seed)

def _multiplexed_expected(angles, rot_func, num_qubits: int) -> np.ndarray:
    """Reference operator for a rotation multiplexed on ``num_qubits - 1`` controls.

    For every control-register value ``c`` the main (most significant) qubit gets
    ``rot_func(2 * angles[c])``.  The returned matrix uses cirq's big-endian qubit
    ordering where the main qubit is the most significant one.
    """
    n_angles = len(angles)
    dim = 2 * n_angles
    expected = np.zeros((dim, dim), dtype=np.complex128)
    for c, angle in enumerate(angles):
        block = cirq.unitary(rot_func(2 * angle))
        for m in range(2):
            for mp in range(2):
                expected[m * n_angles + c, mp * n_angles + c] = block[m, mp]
    return expected

def test_returns_lazy_generator_s0_1():
    u = np.eye(2)
    result = qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], u)
    assert inspect.isgenerator(result)
    bad = np.array([[1.0, 0.0], [0.0, 2.0]])
    generator = qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], bad)
    with pytest.raises(ValueError, match='unitary'):
        list(generator)

def test_default_atol_signature_s0_2():
    params = inspect.signature(qsd.quantum_shannon_decomposition).parameters
    assert list(params) == ['qubits', 'u', 'atol']
    assert params['atol'].default == 1e-08

@pytest.mark.parametrize('n_qubits', [1, 2, 3, 4])
def test_random_unitary_reconstruction_s0_3(n_qubits):
    qubits = cirq.LineQubit.range(n_qubits)
    u = _random_unitary(2 ** n_qubits, seed=1000 + n_qubits)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u, atol=ATOL))
    _assert_matches(u, ops, qubits)

@pytest.mark.parametrize('seed', [0, 1, 2, 3, 4])
def test_reconstruction_is_stable_across_seeds_two_qubits_s0_4(seed):
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=seed)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    _assert_matches(u, ops, qubits)

@pytest.mark.parametrize('u', [cirq.unitary(cirq.X), cirq.unitary(cirq.Y), cirq.unitary(cirq.Z), cirq.unitary(cirq.H), cirq.unitary(cirq.S), cirq.unitary(cirq.T), cirq.unitary(cirq.rz(0.7)), cirq.unitary(cirq.ry(-0.4)), cirq.unitary(cirq.rx(1.3)), np.exp(1j * 0.9) * np.eye(2), -np.eye(2), np.eye(2)], ids=lambda u: f'det={np.linalg.det(u):.3f}')
def test_known_single_qubit_unitaries_s0_5(u):
    qubit = cirq.LineQubit(2)
    ops = list(qsd.quantum_shannon_decomposition([qubit], u))
    _assert_matches(u, ops, [qubit])

@pytest.mark.parametrize('u', [cirq.unitary(cirq.CNOT), cirq.unitary(cirq.CZ), cirq.unitary(cirq.SWAP), cirq.unitary(cirq.ISWAP), np.kron(cirq.unitary(cirq.H), cirq.unitary(cirq.T)), np.exp(1j * 1.2) * np.eye(4), np.eye(4)], ids=['cnot', 'cz', 'swap', 'iswap', 'kron', 'global_phase', 'identity'])
def test_known_two_qubit_unitaries_s0_6(u):
    qubits = cirq.LineQubit.range(2)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    _assert_matches(u, ops, qubits)

@pytest.mark.parametrize('n_qubits', [2, 3])
def test_reconstruction_of_circuit_derived_unitary_s0_7(n_qubits):
    """A unitary produced by a real circuit decomposes back to the same matrix."""
    qubits = cirq.LineQubit.range(n_qubits)
    circuit = cirq.Circuit(cirq.H(qubits[0]), cirq.CNOT(qubits[0], qubits[1]) if n_qubits > 1 else cirq.I(qubits[0]), cirq.T(qubits[-1]), cirq.rx(0.37)(qubits[0]))
    if n_qubits > 2:
        circuit.append(cirq.CZ(qubits[1], qubits[2]))
        circuit.append(cirq.ry(-0.8)(qubits[1]))
    u = circuit.unitary(qubit_order=qubits)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    _assert_matches(u, ops, qubits)

def test_tighter_atol_does_not_change_well_conditioned_result_s0_8():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=123)
    loose = list(qsd.quantum_shannon_decomposition(qubits, u, atol=1e-06))
    tight = list(qsd.quantum_shannon_decomposition(qubits, u, atol=1e-12))
    np.testing.assert_allclose(_ops_unitary(loose, qubits), _ops_unitary(tight, qubits), atol=1e-09)

def test_global_phase_is_preserved_exactly_s0_9():
    qubits = cirq.LineQubit.range(3)
    base = _random_unitary(8, seed=11)
    phase = np.exp(1j * 0.876)
    ops = list(qsd.quantum_shannon_decomposition(qubits, phase * base))
    actual = _assert_matches(phase * base, ops, qubits)
    ratio = np.vdot(base.ravel(), actual.ravel()) / np.vdot(base.ravel(), base.ravel())
    assert np.isclose(ratio, phase, atol=1e-07)

def test_decomposition_does_not_leave_matrix_gates_s0_10():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=7)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    assert ops, 'non-trivial decomposition must produce operations'
    assert all((isinstance(op, cirq.Operation) for op in ops))
    assert not any((isinstance(op.gate, cirq.MatrixGate) for op in ops))

def test_all_gates_belong_to_documented_gate_set_s0_11():
    allowed = (cirq.GlobalPhaseGate, cirq.ZPowGate, cirq.YPowGate, cirq.XPowGate, cirq.CZPowGate, cirq.CXPowGate, cirq.PhasedXPowGate, cirq.PhasedXZGate)
    qubits = cirq.LineQubit.range(3)
    for seed in range(3):
        u = _random_unitary(8, seed=seed)
        ops = list(qsd.quantum_shannon_decomposition(qubits, u))
        for op in ops:
            assert isinstance(op.gate, allowed), f'unexpected gate {op.gate!r}'

def test_operations_only_act_on_requested_qubits_s0_12():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=5)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    allowed_qubits = set(qubits)
    for op in ops:
        assert set(op.qubits) <= allowed_qubits

@pytest.mark.parametrize('qubits', [[cirq.GridQubit(0, 0), cirq.GridQubit(0, 1), cirq.GridQubit(1, 0)], [cirq.NamedQubit('alpha'), cirq.NamedQubit('beta')], [cirq.LineQubit(3), cirq.LineQubit(10)]], ids=['grid', 'named', 'sparse_line'])
def test_works_with_various_qubit_types_s0_13(qubits):
    u = _random_unitary(2 ** len(qubits), seed=99)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    assert all((set(op.qubits) <= set(qubits) for op in ops))
    _assert_matches(u, ops, qubits)

def test_identity_reconstructs_identity_for_multiple_sizes_s0_14():
    for n_qubits in (1, 2, 3):
        qubits = cirq.LineQubit.range(n_qubits)
        ops = list(qsd.quantum_shannon_decomposition(qubits, np.eye(2 ** n_qubits)))
        _assert_matches(np.eye(2 ** n_qubits), ops, qubits)

def test_non_unitary_matrix_raises_value_error_s0_15():
    qubits = cirq.LineQubit.range(2)
    non_unitary = np.diag([1.0, 1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match='unitary'):
        list(qsd.quantum_shannon_decomposition(qubits, non_unitary))

def test_non_unitary_single_qubit_raises_value_error_s0_16():
    with pytest.raises(ValueError, match='unitary'):
        list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], np.array([[1.0, 0], [0, 2]])))

def test_non_power_of_two_shape_raises_value_error_s0_17():
    with pytest.raises(ValueError, match='2\\^n x 2\\^n'):
        list(qsd.quantum_shannon_decomposition(cirq.LineQubit.range(2), np.eye(3)))

def test_non_square_matrix_raises_value_error_s0_18():
    bad = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        list(qsd.quantum_shannon_decomposition(cirq.LineQubit.range(2), bad))

def test_one_by_one_matrix_is_rejected_by_recursive_step_s0_19():
    with pytest.raises(ValueError, match='at least 4'):
        list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], np.eye(1)))

def test_wrong_number_of_qubits_for_matrix_size_raises_s0_20():
    with pytest.raises(ValueError):
        list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], np.eye(4)))

def test_single_qubit_matrix_with_no_qubits_raises_index_error_s0_21():
    with pytest.raises(IndexError):
        list(qsd.quantum_shannon_decomposition([], np.eye(2)))

def test_atol_is_forwarded_to_unitarity_check_s0_22():
    u = np.eye(2, dtype=np.complex128)
    u[0, 1] = 1e-06
    with pytest.raises(ValueError, match='unitary'):
        list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], u, atol=1e-08))
    ops = list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], u, atol=0.0001))
    assert isinstance(ops, list)

def test_single_qubit_decomposition_generic_produces_three_ops_s0_23():
    qubit = cirq.LineQubit(0)
    u = cirq.unitary(cirq.PhasedXPowGate(phase_exponent=0.3, exponent=0.4))
    ops = list(qsd._single_qubit_decomposition(qubit, u))
    assert len(ops) == 3
    assert isinstance(ops[0].gate, cirq.ZPowGate)
    assert isinstance(ops[1].gate, cirq.YPowGate)
    assert isinstance(ops[2].gate, cirq.ZPowGate)
    _assert_matches(u, ops, [qubit])

@pytest.mark.parametrize('u, expected_gate_types', [(cirq.unitary(cirq.ry(0.4)), (cirq.YPowGate,)), (-cirq.unitary(cirq.H), (cirq.ZPowGate, cirq.YPowGate)), (cirq.unitary(cirq.X), (cirq.ZPowGate, cirq.YPowGate)), (cirq.unitary(cirq.Y), (cirq.YPowGate,)), (cirq.unitary(cirq.Z), (cirq.ZPowGate,)), (cirq.unitary(cirq.S), (cirq.ZPowGate,)), (cirq.unitary(cirq.T), (cirq.ZPowGate,)), (cirq.unitary(cirq.ZPowGate(exponent=0.25, global_shift=0.3)), (cirq.ZPowGate,)), (np.exp(1j * 0.9) * np.eye(2), (cirq.GlobalPhaseGate,)), (1j * np.eye(2), (cirq.GlobalPhaseGate,)), (np.eye(2), ())], ids=['pure_y', 'z_then_y', 'x_gate', 'y_gate', 'z_gate', 's_gate', 't_gate', 'zpow_global_shift', 'global_phase', 'i_global_phase', 'identity'])
def test_single_qubit_decomposition_special_branches_s0_24(u, expected_gate_types):
    qubit = cirq.LineQubit(0)
    ops = list(qsd._single_qubit_decomposition(qubit, u))
    assert len(ops) == len(expected_gate_types)
    for op, gate_type in zip(ops, expected_gate_types):
        assert isinstance(op.gate, gate_type)
    _assert_matches(u, ops, [qubit])

@pytest.mark.parametrize('seed', range(8))
def test_single_qubit_decomposition_random_preserves_unitary_s0_25(seed):
    qubit = cirq.LineQubit(0)
    u = _random_unitary(2, seed=500 + seed)
    ops = list(qsd._single_qubit_decomposition(qubit, u))
    _assert_matches(u, ops, [qubit])

def test_single_qubit_decomposition_global_phase_value_s0_26():
    qubit = cirq.LineQubit(0)
    ops = list(qsd._single_qubit_decomposition(qubit, np.exp(1j * 0.9) * np.eye(2)))
    assert len(ops) == 1
    np.testing.assert_allclose(ops[0].gate.coefficient, np.exp(1j * 0.9), atol=1e-12)

@pytest.mark.parametrize('n', [1, 2])
def test_recursive_decomposition_rejects_small_matrices_s0_27(n):
    with pytest.raises(ValueError, match='at least 4'):
        list(qsd._recursive_decomposition(cirq.LineQubit.range(2), np.eye(n)))

@pytest.mark.parametrize('n', [3, 6, 12])
def test_recursive_decomposition_rejects_non_power_of_two_s0_28(n):
    with pytest.raises(ValueError, match='2\\^n x 2\\^n'):
        list(qsd._recursive_decomposition(cirq.LineQubit.range(4), np.eye(n)))

def test_recursive_decomposition_two_qubit_yields_single_matrix_gate_s0_29():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=21)
    ops = list(qsd._recursive_decomposition(qubits, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.MatrixGate)
    assert ops[0].qubits == tuple(qubits)
    np.testing.assert_allclose(cirq.unitary(ops[0].gate), u, atol=1e-12)

def test_recursive_decomposition_three_qubit_reconstruction_s0_30():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=22)
    ops = list(qsd._recursive_decomposition(qubits, u))
    assert ops
    _assert_matches(u, ops, qubits)

def test_recursive_decomposition_four_qubit_contains_matrix_gates_s0_31():
    qubits = cirq.LineQubit.range(4)
    u = _random_unitary(16, seed=23)
    ops = list(qsd._recursive_decomposition(qubits, u))
    assert any((isinstance(op.gate, cirq.MatrixGate) for op in ops))
    _assert_matches(u, ops, qubits, atol=1e-07)

@pytest.mark.parametrize('num_qubits', [3, 4])
def test_msb_demuxer_reconstructs_block_diagonal_s0_32(num_qubits):
    qubits = cirq.LineQubit.range(num_qubits)
    half = 2 ** (num_qubits - 1)
    u1 = _random_unitary(half, seed=31)
    u2 = _random_unitary(half, seed=32)
    ops = list(qsd._msb_demuxer(qubits, u1, u2))
    target = block_diag(u1, u2)
    _assert_matches(target, ops, qubits, atol=1e-07)

def test_msb_demuxer_preserves_hermitian_fast_path_s0_33():
    qubits = cirq.LineQubit.range(3)
    u1 = _random_unitary(4, seed=41)
    u2 = u1.copy()
    ops = list(qsd._msb_demuxer(qubits, u1, u2))
    _assert_matches(block_diag(u1, u2), ops, qubits, atol=1e-08)

def test_msb_demuxer_degenerate_eigenvalues_triggers_gram_schmidt_s0_34():
    qubits = cirq.LineQubit.range(3)
    u1 = np.diag([1.0, 1.0, 1j, 1j]).astype(np.complex128)
    u2 = np.eye(4)
    ops = list(qsd._msb_demuxer(qubits, u1, u2))
    _assert_matches(block_diag(u1, u2), ops, qubits, atol=1e-08)

def test_msb_demuxer_requires_at_least_three_qubits_s0_35():
    with pytest.raises(ValueError, match='at least 4'):
        list(qsd._msb_demuxer(cirq.LineQubit.range(2), np.eye(2), np.eye(2)))

def test_msb_demuxer_accepts_real_matrices_and_normalizes_dtype_s0_36():
    qubits = cirq.LineQubit.range(3)
    u1 = np.eye(4, dtype=np.float64)
    u2 = np.eye(4, dtype=np.float64)
    ops = list(qsd._msb_demuxer(qubits, u1, u2))
    _assert_matches(np.eye(8), ops, qubits)

@pytest.mark.parametrize('num_qubits', [2, 3, 4])
def test_multiplexed_cossin_rz_is_exact_control_diagonal_s0_37(num_qubits):
    qubits = cirq.LineQubit.range(num_qubits)
    angles = list(np.linspace(0.1, 0.9, 2 ** (num_qubits - 1)))
    ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.rz))
    actual = _ops_unitary(ops, qubits)
    expected = _multiplexed_expected(angles, cirq.rz, num_qubits)
    np.testing.assert_allclose(actual, expected, atol=1e-10)

@pytest.mark.parametrize('num_qubits', [2, 3, 4])
def test_multiplexed_cossin_ry_differs_by_diagonal_phases_s0_38(num_qubits):
    qubits = cirq.LineQubit.range(num_qubits)
    angles = list(np.linspace(0.1, 0.9, 2 ** (num_qubits - 1)))
    ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.ry))
    actual = _ops_unitary(ops, qubits)
    expected = _multiplexed_expected(angles, cirq.ry, num_qubits)
    residual = actual @ expected.conj().T
    np.testing.assert_allclose(residual, np.diag(np.diag(residual)), atol=1e-10)
    np.testing.assert_allclose(np.abs(np.diag(residual)), np.ones(len(residual)), atol=1e-10)

@pytest.mark.parametrize('num_qubits', [2, 3])
def test_multiplexed_cossin_uses_expected_entangler_counts_s0_39(num_qubits):
    qubits = cirq.LineQubit.range(num_qubits)
    n_angles = 2 ** (num_qubits - 1)
    angles = list(np.linspace(0.1, 0.9, n_angles))
    ry_ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.ry))
    assert sum((isinstance(op.gate, cirq.CZPowGate) for op in ry_ops)) == n_angles - 1
    assert not any((isinstance(op.gate, cirq.CXPowGate) for op in ry_ops))
    rz_ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.rz))
    assert sum((isinstance(op.gate, cirq.CXPowGate) for op in rz_ops)) == n_angles
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in rz_ops))

def test_multiplexed_cossin_first_rotation_is_twice_the_mean_angle_s0_40():
    qubits = cirq.LineQubit.range(3)
    angles = [0.2, 0.4, 0.6, 0.8]
    ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.ry))
    expected_angle = 2 * float(np.mean(angles))
    np.testing.assert_allclose(cirq.unitary(ops[0]), cirq.unitary(cirq.ry(expected_angle)), atol=1e-10)

def test_multiplexed_cossin_zero_angles_yields_nothing_s0_41():
    qubits = cirq.LineQubit.range(3)
    ops = list(qsd._multiplexed_cossin(qubits, [0.0, 0.0, 0.0, 0.0], cirq.ry))
    assert all((isinstance(op.gate, cirq.CZPowGate) for op in ops))
    assert len(ops) == 3

def test_multiplexed_cossin_single_qubit_ry_doubles_angle_s0_42():
    qubit = cirq.LineQubit(0)
    ops = list(qsd._multiplexed_cossin([qubit], [0.3], cirq.ry))
    assert len(ops) == 1
    np.testing.assert_allclose(cirq.unitary(ops[0]), cirq.unitary(cirq.ry(0.6)), atol=1e-12)

def test_multiplexed_cossin_single_qubit_rz_needs_a_control_s0_43():
    with pytest.raises(IndexError):
        list(qsd._multiplexed_cossin([cirq.LineQubit(0)], [0.3], cirq.rz))

def test_multiplexed_cossin_empty_angles_yields_nothing_s0_44():
    qubits = cirq.LineQubit.range(3)
    assert list(qsd._multiplexed_cossin(qubits, [], cirq.rz)) == []

def test_global_phase_difference_matching_is_zero_s0_45():
    assert np.isclose(qsd._global_phase_difference(np.eye(4), []), 0.0, atol=1e-12)

def test_global_phase_difference_detects_scalar_phase_s0_46():
    assert np.isclose(qsd._global_phase_difference(np.exp(1j * 0.7) * np.eye(4), []), 0.7, atol=1e-12)

def test_global_phase_difference_minus_identity_is_pi_s0_47():
    result = qsd._global_phase_difference(-np.eye(4), [])
    assert np.isclose(abs(result), np.pi, atol=1e-12)

def test_global_phase_difference_with_real_operations_s0_48():
    qubit = cirq.LineQubit(0)
    u = cirq.unitary(cirq.X)
    assert np.isclose(qsd._global_phase_difference(u, [cirq.X(qubit)]), 0.0, atol=1e-12)

def test_global_phase_difference_with_negative_operation_s0_49():
    qubit = cirq.LineQubit(0)
    u = -cirq.unitary(cirq.X)
    result = qsd._global_phase_difference(u, [cirq.X(qubit)])
    assert np.isclose(abs(result), np.pi, atol=1e-12)

def test_global_phase_difference_of_own_single_qubit_decomposition_s0_50():
    qubit = cirq.LineQubit(0)
    u = _random_unitary(2, seed=77)
    ops = list(qsd._single_qubit_decomposition(qubit, u))
    assert np.isclose(qsd._global_phase_difference(u, ops), 0.0, atol=1e-12)

def test_nth_gray_known_values_s0_51():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    assert [qsd._nth_gray(i) for i in range(len(expected))] == expected

def test_nth_gray_is_a_permutation_and_single_bit_transitions_s0_52():
    for order in (1, 2, 3, 4, 5):
        limit = 2 ** order
        codes = [qsd._nth_gray(i) for i in range(limit)]
        assert sorted(codes) == list(range(limit))
        for i in range(limit - 1):
            xor = qsd._nth_gray(i) ^ qsd._nth_gray(i + 1)
            assert xor > 0 and xor & xor - 1 == 0

def test_two_qubit_gate_container_is_mutable_s0_53():
    matrix = np.eye(4)
    gate = qsd._TwoQubitGate(location=2, matrix=matrix)
    assert gate.location == 2
    np.testing.assert_allclose(gate.matrix, matrix)
    replacement = np.diag([1.0, 1.0, 1.0, -1.0])
    gate.matrix = replacement
    np.testing.assert_allclose(gate.matrix, replacement)

# === Segment 1 ===
import importlib
import inspect
import numpy as np
import pytest
from scipy.linalg import block_diag
import cirq
qsc_mod = importlib.import_module('cirq.transformers.analytical_decompositions.quantum_shannon_decomposition')
quantum_shannon_decomposition = qsc_mod.quantum_shannon_decomposition
_recursive_decomposition = qsc_mod._recursive_decomposition
_global_phase_difference = qsc_mod._global_phase_difference
_single_qubit_decomposition = qsc_mod._single_qubit_decomposition
_msb_demuxer = qsc_mod._msb_demuxer
_nth_gray = qsc_mod._nth_gray
_multiplexed_cossin = qsc_mod._multiplexed_cossin

def _circuit_unitary(ops_list, qubits):
    """Build circuit from ops and return its unitary."""
    c = cirq.Circuit(ops_list)
    return cirq.unitary(c)

def _assert_circuit_matches_unitary(ops_list, qubits, u_ref, rtol=1e-06, atol=1e-07):
    """Assert circuit unitary matches u_ref up to global phase (HS overlap)."""
    U = _circuit_unitary(ops_list, qubits)
    d = U.shape[0]
    overlap = abs(np.trace(u_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def _assert_circuit_matches_unitary_exact_phase(ops_list, qubits, u_ref, rtol=1e-06, atol=1e-07):
    """Assert circuit unitary matches u_ref exactly (including global phase)."""
    U = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(U, u_ref, rtol=rtol, atol=atol)

def _random_complex_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_nth_gray_exact_values_s1_1():
    """_nth_gray(n) = n ^ (n >> 1) - exact integer semantics."""
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e
    assert _nth_gray(0) == 0
    assert _nth_gray(1) == 1
    assert _nth_gray(2) == 3
    assert _nth_gray(3) == 2
    assert _nth_gray(7) == 4
    assert _nth_gray(15) == 8
    assert _nth_gray(16) == 24
    for n in range(31):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert bin(diff).count('1') == 1

def test_qsc_r1_single_qubit_decomposition_exact_phase_s1_2():
    """Single-qubit decomposition preserves global phase exactly."""
    q = cirq.LineQubit(0)
    U = _random_complex_unitary(2, seed=42)
    ops_list = list(_single_qubit_decomposition(q, U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_qubit_decomposition_phase_rich_s1_3():
    """Single-qubit decomposition with phase-rich non-Clifford angles."""
    q = cirq.LineQubit(0)
    U = cirq.unitary(cirq.MatrixGate(np.array([[np.exp(1j * 0.37), 0], [0, np.exp(1j * 0.73)]], dtype=complex)))
    ops_list = list(_single_qubit_decomposition(q, U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_qubit_decomposition_zero_offdiag_s1_4():
    """Single-qubit decomposition with u[0,0]=0 (uses u[1,0] branch)."""
    q = cirq.LineQubit(0)
    U = np.array([[0, np.exp(1j * 0.5)], [np.exp(1j * 0.3), 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_qubit_decomposition_rz_only_s1_5():
    """Single-qubit decomposition with only Rz component (phi_1=0)."""
    q = cirq.LineQubit(0)
    U = cirq.unitary(cirq.rz(0.7))
    ops_list = list(_single_qubit_decomposition(q, U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_qubit_decomposition_ry_only_s1_6():
    """Single-qubit decomposition with only Ry component (phi_0=phi_2=0)."""
    q = cirq.LineQubit(0)
    U = cirq.unitary(cirq.ry(0.6))
    ops_list = list(_single_qubit_decomposition(q, U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_global_phase_difference_exact_s1_7():
    """_global_phase_difference returns exact phase difference."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=7)
    phase = 0.42
    ops_list = [cirq.MatrixGate(U * np.exp(1j * phase)).on(q0, q1)]
    diff = _global_phase_difference(U, ops_list)
    i, j = np.unravel_index(np.argmax(np.abs(U)), U.shape)
    new_U = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(np.exp(1j * diff) * new_U[i, j], U[i, j], rtol=1e-06, atol=1e-07)

def test_qsc_r1_global_phase_difference_zero_s1_8():
    """_global_phase_difference is zero when phases match."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=11)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    diff = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(np.exp(1j * diff), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_4x4_exact_s1_9():
    """_recursive_decomposition for 4x4 yields MatrixGate matching u."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=23)
    ops_list = list(_recursive_decomposition([q0, q1], U))
    _assert_circuit_matches_unitary(ops_list, [q0, q1], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_8x8_exact_s1_10():
    """_recursive_decomposition for 8x8 produces correct unitary."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    U = _random_complex_unitary(8, seed=29)
    ops_list = list(_recursive_decomposition([q0, q1, q2], U))
    _assert_circuit_matches_unitary(ops_list, [q0, q1, q2], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_raises_small_s1_11():
    """_recursive_decomposition raises ValueError for n<=2."""
    q0 = cirq.LineQubit(0)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition([q0], np.eye(2, dtype=complex)))

def test_qsc_r1_recursive_decomposition_raises_non_pow2_s1_12():
    """_recursive_decomposition raises ValueError for non-power-of-2 shape."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition([q0, q1, q2], np.eye(6, dtype=complex)))

def test_qsc_r1_qsd_2x2_exact_phase_s1_13():
    """quantum_shannon_decomposition for 2x2 preserves global phase exactly."""
    q = cirq.LineQubit(0)
    U = _random_complex_unitary(2, seed=31)
    ops_list = list(quantum_shannon_decomposition([q], U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_4x4_exact_phase_s1_14():
    """quantum_shannon_decomposition for 4x4 preserves global phase exactly."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=37)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q0, q1], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_8x8_exact_phase_s1_15():
    """quantum_shannon_decomposition for 8x8 preserves global phase exactly."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    U = _random_complex_unitary(8, seed=41)
    ops_list = list(quantum_shannon_decomposition([q0, q1, q2], U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q0, q1, q2], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_raises_non_unitary_s1_16():
    """quantum_shannon_decomposition raises ValueError for non-unitary input."""
    q0, q1 = cirq.LineQubit.range(2)
    bad = np.array([[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition([q0, q1], bad))

def test_qsc_r1_qsd_raises_non_pow2_s1_17():
    """quantum_shannon_decomposition raises ValueError for non-power-of-2 shape."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    bad = np.eye(6, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition([q0, q1, q2], bad))

def test_qsc_r1_qsd_global_phase_4x4_s1_18():
    """quantum_shannon_decomposition preserves nontrivial global phase."""
    q0, q1 = cirq.LineQubit.range(2)
    U = np.exp(1j * 0.77) * _random_complex_unitary(4, seed=43)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q0, q1], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_global_phase_8x8_s1_19():
    """quantum_shannon_decomposition preserves nontrivial global phase for 8x8."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    U = np.exp(1j * 1.23) * _random_complex_unitary(8, seed=47)
    ops_list = list(quantum_shannon_decomposition([q0, q1, q2], U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q0, q1, q2], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_adjoint_roundtrip_4x4_s1_20():
    """Decompose U and U^dagger; their circuits should be adjoints."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=53)
    ops_u = list(quantum_shannon_decomposition([q0, q1], U))
    ops_ud = list(quantum_shannon_decomposition([q0, q1], U.conj().T))
    U_circ = cirq.unitary(cirq.Circuit(ops_u))
    Ud_circ = cirq.unitary(cirq.Circuit(ops_ud))
    prod = U_circ @ Ud_circ
    d = prod.shape[0]
    overlap = abs(np.trace(prod)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_adjoint_roundtrip_8x8_s1_21():
    """Decompose U and U^dagger for 8x8; product is identity up to phase."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    U = _random_complex_unitary(8, seed=59)
    ops_u = list(quantum_shannon_decomposition([q0, q1, q2], U))
    ops_ud = list(quantum_shannon_decomposition([q0, q1, q2], U.conj().T))
    U_circ = cirq.unitary(cirq.Circuit(ops_u))
    Ud_circ = cirq.unitary(cirq.Circuit(ops_ud))
    prod = U_circ @ Ud_circ
    d = prod.shape[0]
    overlap = abs(np.trace(prod)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_basis_change_covariance_4x4_s1_22():
    """Decompose V U V^dag; circuit unitary should match V U V^dag."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=73)
    V = _random_complex_unitary(4, seed=79)
    U_transformed = V @ U @ V.conj().T
    ops_list = list(quantum_shannon_decomposition([q0, q1], U_transformed))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q0, q1], U_transformed, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_cross_path_4x4_s1_23():
    """Compare quantum_shannon_decomposition vs _recursive_decomposition for 4x4."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=83)
    ops_qsd = list(quantum_shannon_decomposition([q0, q1], U))
    ops_rec = list(_recursive_decomposition([q0, q1], U))
    U_qsd = cirq.unitary(cirq.Circuit(ops_qsd))
    U_rec = cirq.unitary(cirq.Circuit(ops_rec))
    d = 4
    np.testing.assert_allclose(abs(np.trace(U.conj().T @ U_qsd)) / d, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.trace(U.conj().T @ U_rec)) / d, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_asymmetric_2qubit_4x4_s1_24():
    """Asymmetric 2-qubit unitary (not symmetric under qubit swap)."""
    q0, q1 = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.MatrixGate(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, np.exp(1j * 0.37), 0], [0, 0, 0, np.exp(1j * 0.73)]], dtype=complex)))
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert not np.allclose(swap @ U @ swap, U)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q0, q1], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_non_clifford_angles_4x4_s1_25():
    """Non-Clifford incommensurate angles 0.37, 0.73."""
    q0, q1 = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.MatrixGate(np.array([[np.cos(0.37), 0, -np.sin(0.37), 0], [0, np.cos(0.73), 0, -np.sin(0.73)], [np.sin(0.37), 0, np.cos(0.37), 0], [0, np.sin(0.73), 0, np.cos(0.73)]], dtype=complex)))
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q0, q1], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_even_y_pauli_observable_s1_26():
    """Even number of Y factors in Pauli observable."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=97)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    U_circ = cirq.unitary(cirq.Circuit(ops_list))
    P = cirq.unitary(cirq.Y(q0) * cirq.Y(q1))
    ref = np.trace(U.conj().T @ P @ U) / 4
    got = np.trace(U_circ.conj().T @ P @ U_circ) / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_complex_statevector_evolution_4x4_s1_27():
    """Evolve complex-phase statevector through decomposed circuit."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=101)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    U_circ = cirq.unitary(cirq.Circuit(ops_list))
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.0, 0.0], dtype=complex)
    psi /= np.linalg.norm(psi)
    ref = U @ psi
    got = U_circ @ psi
    overlap = abs(np.vdot(ref, got)) / np.linalg.norm(ref)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_entangled_state_evolution_4x4_s1_28():
    """Evolve entangled Bell-like state through decomposed circuit."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=103)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    U_circ = cirq.unitary(cirq.Circuit(ops_list))
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    ref = U @ psi
    got = U_circ @ psi
    overlap = abs(np.vdot(ref, got)) / np.linalg.norm(ref)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_density_matrix_evolution_4x4_s1_29():
    """Evolve complex mixed density matrix through decomposed circuit."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=107)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    U_circ = cirq.unitary(cirq.Circuit(ops_list))
    rng = np.random.default_rng(109)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    ref = U @ rho @ U.conj().T
    got = U_circ @ rho @ U_circ.conj().T
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(got)), np.sort(np.linalg.eigvalsh(ref)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_adjoint_equivariance_4x4_s1_30():
    """f(U^dagger) should be adjoint of f(U) up to global phase."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=113)
    ops_u = list(quantum_shannon_decomposition([q0, q1], U))
    ops_ud = list(quantum_shannon_decomposition([q0, q1], U.conj().T))
    U_circ = cirq.unitary(cirq.Circuit(ops_u))
    Ud_circ = cirq.unitary(cirq.Circuit(ops_ud))
    prod = Ud_circ @ U_circ
    d = 4
    overlap = abs(np.trace(prod)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_2x2_first_principles_s1_31():
    """2x2 decomposition matches explicit reference."""
    q = cirq.LineQubit(0)
    theta = 0.37
    phi = 0.73
    U = np.array([[np.cos(theta), -np.sin(theta) * np.exp(1j * phi)], [np.sin(theta) * np.exp(-1j * phi), np.cos(theta)]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([q], U))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_atol_parameter_s1_32():
    """quantum_shannon_decomposition respects atol parameter."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=127)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U, atol=1e-06))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q0, q1], U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qsd_returns_operations_s1_33():
    """quantum_shannon_decomposition yields cirq.Operation objects."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=131)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    assert len(ops_list) > 0
    for op in ops_list:
        assert isinstance(op, cirq.Operation)

def test_qsc_r1_qsd_8x8_operations_are_valid_s1_34():
    """8x8 decomposition yields valid operations on correct qubits."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    U = _random_complex_unitary(8, seed=137)
    ops_list = list(quantum_shannon_decomposition([q0, q1, q2], U))
    assert len(ops_list) > 0
    for op in ops_list:
        assert isinstance(op, cirq.Operation)
        for q in op.qubits:
            assert q in (q0, q1, q2)

def test_qsc_r1_qsd_rejects_non_hermitian_non_unitary_s1_35():
    """Non-Hermitian, non-unitary complex matrix is rejected."""
    q0, q1 = cirq.LineQubit.range(2)
    rng = np.random.default_rng(139)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition([q0, q1], A))

def test_qsc_r1_qsd_basis_change_covariance_8x8_s1_36():
    """Decompose V U V^dag for 8x8; circuit matches."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    U = _random_complex_unitary(8, seed=149)
    V = _random_complex_unitary(8, seed=151)
    U_transformed = V @ U @ V.conj().T
    ops_list = list(quantum_shannon_decomposition([q0, q1, q2], U_transformed))
    _assert_circuit_matches_unitary_exact_phase(ops_list, [q0, q1, q2], U_transformed, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_non_commuting_pair_4x4_s1_37():
    """Decompose non-commuting pair A, B; verify both match."""
    q0, q1 = cirq.LineQubit.range(2)
    A = _random_complex_unitary(4, seed=157)
    B = _random_complex_unitary(4, seed=163)
    assert not np.allclose(A @ B, B @ A)
    ops_a = list(quantum_shannon_decomposition([q0, q1], A))
    ops_b = list(quantum_shannon_decomposition([q0, q1], B))
    _assert_circuit_matches_unitary_exact_phase(ops_a, [q0, q1], A, rtol=1e-06, atol=1e-07)
    _assert_circuit_matches_unitary_exact_phase(ops_b, [q0, q1], B, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_roundtrip_inversion_4x4_s1_38():
    """evolve(U) followed by evolve(U^dagger) returns rho."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_complex_unitary(4, seed=167)
    ops_u = list(quantum_shannon_decomposition([q0, q1], U))
    ops_ud = list(quantum_shannon_decomposition([q0, q1], U.conj().T))
    U_circ = cirq.unitary(cirq.Circuit(ops_u))
    Ud_circ = cirq.unitary(cirq.Circuit(ops_ud))
    rng = np.random.default_rng(173)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_rt = Ud_circ @ (U_circ @ rho @ U_circ.conj().T) @ Ud_circ.conj().T
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(rho_rt)), np.sort(np.linalg.eigvalsh(rho)), rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import importlib
import inspect
import numpy as np
import pytest
from scipy.linalg import block_diag
import cirq
qsc = importlib.import_module('cirq.transformers.analytical_decompositions.quantum_shannon_decomposition')

def _rand_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_unitary_s2(ops_list, qubits):
    c = cirq.Circuit(ops_list)
    return cirq.unitary(c)

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_qsc_r2_nth_gray_exact_values_s2_1():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert qsc._nth_gray(n) == e

def test_qsc_r2_nth_gray_adjacent_differ_by_one_bit_s2_2():
    for n in range(31):
        a = qsc._nth_gray(n)
        b = qsc._nth_gray(n + 1)
        diff = a ^ b
        assert diff != 0
        assert diff & diff - 1 == 0

def test_qsc_r2_single_qubit_decomposition_generic_complex_s2_3():
    q = cirq.LineQubit(0)
    U = _rand_unitary(2, seed=42)
    ops_list = list(qsc._single_qubit_decomposition(q, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_phase_rich_s2_4():
    q = cirq.LineQubit(0)
    U = np.array([[0.6, 0.8 * np.exp(1j * np.pi / 3)], [-0.8 * np.exp(-1j * np.pi / 5), 0.6 * np.exp(1j * np.pi / 7)]], dtype=complex)
    U, _ = np.linalg.qr(U)
    ops_list = list(qsc._single_qubit_decomposition(q, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_zero_00_branch_s2_5():
    q = cirq.LineQubit(0)
    U = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    ops_list = list(qsc._single_qubit_decomposition(q, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_identity_branch_s2_6():
    q = cirq.LineQubit(0)
    U = np.eye(2, dtype=complex)
    ops_list = list(qsc._single_qubit_decomposition(q, U))
    assert ops_list == []

def test_qsc_r2_global_phase_difference_exact_s2_7():
    U = _rand_unitary(4, seed=7)
    phase = 0.42
    ops_list = [cirq.MatrixGate(U * np.exp(1j * phase)).on(cirq.LineQubit(0), cirq.LineQubit(1))]
    diff = qsc._global_phase_difference(U, ops_list)
    np.testing.assert_allclose(np.exp(1j * diff), np.exp(-1j * phase), rtol=1e-06, atol=1e-07)

def test_qsc_r2_global_phase_difference_zero_s2_8():
    U = _rand_unitary(4, seed=11)
    ops_list = [cirq.MatrixGate(U).on(cirq.LineQubit(0), cirq.LineQubit(1))]
    diff = qsc._global_phase_difference(U, ops_list)
    np.testing.assert_allclose(diff, 0.0, atol=1e-07)

def test_qsc_r2_msb_demuxer_missing_arg_raises_s2_9():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u1 = np.eye(2, dtype=complex)
    with pytest.raises(TypeError):
        list(qsc._msb_demuxer(qubits, u1))

def test_qsc_r2_recursive_decomposition_2qubit_s2_10():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=13)
    ops_list = list(qsc._recursive_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_recursive_decomposition_3qubit_s2_11():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=17)
    ops_list = list(qsc._recursive_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_recursive_decomposition_bad_shape_raises_s2_12():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(qsc._recursive_decomposition(qubits, U))

def test_qsc_r2_recursive_decomposition_too_small_raises_s2_13():
    qubits = [cirq.LineQubit(0)]
    U = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(qsc._recursive_decomposition(qubits, U))

def test_qsc_r2_qsd_single_qubit_s2_14():
    q = cirq.LineQubit(0)
    U = _rand_unitary(2, seed=21)
    ops_list = list(qsc.quantum_shannon_decomposition([q], U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_two_qubit_s2_15():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=23)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_s2_16():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=29)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_non_unitary_raises_s2_17():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(qsc.quantum_shannon_decomposition(qubits, U))

def test_qsc_r2_qsd_bad_shape_raises_s2_18():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(qsc.quantum_shannon_decomposition(qubits, U))

def test_qsc_r2_qsd_phase_rich_2qubit_s2_19():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    U = _rand_unitary(4, seed=31)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_heisenberg_pauli_transfer_s2_20():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 4
    paulis = [cirq.unitary(p) for p in [cirq.I, cirq.X, cirq.Y, cirq.Z]]
    for P in paulis:
        for Q in paulis:
            P2 = np.kron(P, Q)
            lhs = np.real(np.trace(Uc.conj().T @ P2 @ Uc @ P2)) / d
            rhs = np.real(np.trace(U.conj().T @ P2 @ U @ P2)) / d
            np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_global_phase_preserved_s2_21():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=41)
    U_phased = U * np.exp(1j * 0.83)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U_phased))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U_phased, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_cnot_2qubit_s2_22():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = cirq.unitary(cirq.CNOT)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_swap_asymmetry_s2_23():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=43)
    SWAP = cirq.unitary(cirq.SWAP)
    U_swapped = SWAP @ U @ SWAP
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U_swapped))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc1, U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Uc2, U_swapped, rtol=1e-06, atol=1e-07)
    assert not np.allclose(U, U_swapped, atol=0.001)

def test_qsc_r2_qsd_adjoint_equivariance_s2_24():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=47)
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U.conj().T))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc2, Uc1.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_phase_rich_s2_25():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=61)
    U = U * np.exp(1j * 0.37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_atol_parameter_s2_26():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=67)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U, atol=1e-06))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-05, atol=1e-06)

def test_qsc_r2_qsd_returns_operations_s2_27():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=71)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    assert len(ops_list) > 0
    for op in ops_list:
        assert isinstance(op, cirq.Operation)

def test_qsc_r2_qsd_controlled_phase_gate_s2_28():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = cirq.unitary(cirq.CZ)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_entangling_gate_s2_29():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = cirq.unitary(cirq.ISWAP ** 0.5)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_ghz_like_s2_30():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=79)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_odd_y_pauli_observable_s2_31():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=83)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    P = np.kron(cirq.unitary(cirq.I), cirq.unitary(cirq.Y))
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0
    lhs = psi.conj() @ Uc.conj().T @ P @ Uc @ psi
    rhs = psi.conj() @ U.conj().T @ P @ U @ psi
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_even_y_pauli_observable_s2_32():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=89)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    P = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y))
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0
    lhs = psi.conj() @ Uc.conj().T @ P @ Uc @ psi
    rhs = psi.conj() @ U.conj().T @ P @ U @ psi
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_xyx_pauli_observable_s2_33():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=97)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    P = np.kron(np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y)), cirq.unitary(cirq.X))
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0
    lhs = psi.conj() @ Uc.conj().T @ P @ Uc @ psi
    rhs = psi.conj() @ U.conj().T @ P @ U @ psi
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_local_unitary_invariance_s2_34():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=101)
    V = _rand_unitary(4, seed=103)
    U_conj = V @ U @ V.conj().T
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U_conj))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc1, U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Uc2, U_conj, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_round_trip_inversion_s2_35():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _rand_unitary(4, seed=107)
    ops_fwd = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops_inv = list(qsc.quantum_shannon_decomposition(qubits, U.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_non_commuting_pair_s2_36():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    A = _rand_unitary(4, seed=113)
    B = _rand_unitary(4, seed=127)
    comm = A @ B - B @ A
    assert np.linalg.norm(comm) > 0.001
    opsA = list(qsc.quantum_shannon_decomposition(qubits, A))
    opsB = list(qsc.quantum_shannon_decomposition(qubits, B))
    UcA = cirq.unitary(cirq.Circuit(opsA))
    UcB = cirq.unitary(cirq.Circuit(opsB))
    comm_c = UcA @ UcB - UcB @ UcA
    np.testing.assert_allclose(comm_c, comm, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_heisenberg_transfer_s2_37():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=131)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 8
    paulis = [cirq.unitary(p) for p in [cirq.I, cirq.X, cirq.Y, cirq.Z]]
    for P in paulis:
        for Q in paulis:
            P2 = np.kron(np.kron(P, Q), cirq.unitary(cirq.Z))
            lhs = np.real(np.trace(Uc.conj().T @ P2 @ Uc @ P2)) / d
            rhs = np.real(np.trace(U.conj().T @ P2 @ U @ P2)) / d
            np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_adjoint_s2_38():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=137)
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U.conj().T))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc2, Uc1.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_global_phase_s2_39():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=139)
    U_phased = U * np.exp(1j * 0.73)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U_phased))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U_phased, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_identity_s2_40():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = np.eye(8, dtype=complex)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_ghz_circuit_s2_41():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    c = cirq.Circuit([cirq.H(qubits[0]), cirq.CNOT(qubits[0], qubits[1]), cirq.CNOT(qubits[1], qubits[2])])
    U = cirq.unitary(c)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_phase_rich_circuit_s2_42():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    c = cirq.Circuit([cirq.ry(0.37)(qubits[0]), cirq.rz(0.73)(qubits[1]), cirq.CNOT(qubits[0], qubits[2]), cirq.ry(0.37)(qubits[2]), cirq.CZ(qubits[1], qubits[2]), cirq.rx(0.73)(qubits[0])])
    U = cirq.unitary(c)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_asymmetric_s2_43():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=149)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_round_trip_s2_44():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=151)
    ops_fwd = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops_inv = list(qsc.quantum_shannon_decomposition(qubits, U.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_local_unitary_invariance_s2_45():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=167)
    V = _rand_unitary(8, seed=173)
    U_conj = V @ U @ V.conj().T
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U_conj))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc1, U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Uc2, U_conj, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_non_commuting_s2_46():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    A = _rand_unitary(8, seed=179)
    B = _rand_unitary(8, seed=181)
    comm = A @ B - B @ A
    assert np.linalg.norm(comm) > 0.001
    opsA = list(qsc.quantum_shannon_decomposition(qubits, A))
    opsB = list(qsc.quantum_shannon_decomposition(qubits, B))
    UcA = cirq.unitary(cirq.Circuit(opsA))
    UcB = cirq.unitary(cirq.Circuit(opsB))
    comm_c = UcA @ UcB - UcB @ UcA
    np.testing.assert_allclose(comm_c, comm, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_differential_cross_path_s2_47():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=191)
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U @ U.conj().T))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc1, U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Uc2, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_odd_y_pauli_s2_48():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=193)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    P = np.kron(np.kron(cirq.unitary(cirq.I), cirq.unitary(cirq.Y)), cirq.unitary(cirq.I))
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0
    lhs = psi.conj() @ Uc.conj().T @ P @ Uc @ psi
    rhs = psi.conj() @ U.conj().T @ P @ U @ psi
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_even_y_pauli_s2_49():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=197)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    P = np.kron(np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.I)), cirq.unitary(cirq.Y))
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0
    lhs = psi.conj() @ Uc.conj().T @ P @ Uc @ psi
    rhs = psi.conj() @ U.conj().T @ P @ U @ psi
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_xyx_pauli_s2_50():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=199)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    P = np.kron(np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y)), cirq.unitary(cirq.X))
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0
    lhs = psi.conj() @ Uc.conj().T @ P @ Uc @ psi
    rhs = psi.conj() @ U.conj().T @ P @ U @ psi
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_returns_operations_s2_51():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=223)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    assert len(ops_list) > 0
    for op in ops_list:
        assert isinstance(op, cirq.Operation)

def test_qsc_r2_qsd_three_qubit_atol_s2_52():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=227)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U, atol=1e-06))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-05, atol=1e-06)

def test_qsc_r2_qsd_three_qubit_swap_asymmetry_s2_53():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=229)
    SWAP02 = np.eye(8, dtype=complex)
    perm = [0, 4, 2, 6, 1, 5, 3, 7]
    SWAP02 = np.zeros((8, 8), dtype=complex)
    for i, p in enumerate(perm):
        SWAP02[p, i] = 1.0
    U_swapped = SWAP02 @ U @ SWAP02
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U_swapped))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc1, U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Uc2, U_swapped, rtol=1e-06, atol=1e-07)
    assert not np.allclose(U, U_swapped, atol=0.001)

def test_qsc_r2_qsd_three_qubit_adjoint_equivariance_s2_54():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=233)
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U.conj().T))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc2, Uc1.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_hs_overlap_s2_55():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=239)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_phase_rich_global_phase_s2_56():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=241)
    U_phased = U * np.exp(1j * 0.37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U_phased))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U_phased, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_round_trip_phase_rich_s2_57():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=251)
    U = U * np.exp(1j * 0.73)
    ops_fwd = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops_inv = list(qsc.quantum_shannon_decomposition(qubits, U.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_differential_cross_path_phase_rich_s2_58():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=257)
    U = U * np.exp(1j * 0.37)
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U @ U.conj().T))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc1, U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Uc2, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_non_commuting_phase_rich_s2_59():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    A = _rand_unitary(8, seed=263)
    B = _rand_unitary(8, seed=269)
    A = A * np.exp(1j * 0.37)
    B = B * np.exp(1j * 0.73)
    comm = A @ B - B @ A
    assert np.linalg.norm(comm) > 0.001
    opsA = list(qsc.quantum_shannon_decomposition(qubits, A))
    opsB = list(qsc.quantum_shannon_decomposition(qubits, B))
    UcA = cirq.unitary(cirq.Circuit(opsA))
    UcB = cirq.unitary(cirq.Circuit(opsB))
    comm_c = UcA @ UcB - UcB @ UcA
    np.testing.assert_allclose(comm_c, comm, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_local_unitary_invariance_phase_rich_s2_60():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=271)
    V = _rand_unitary(8, seed=277)
    U = U * np.exp(1j * 0.37)
    V = V * np.exp(1j * 0.73)
    U_conj = V @ U @ V.conj().T
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U_conj))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc1, U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Uc2, U_conj, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_heisenberg_transfer_phase_rich_s2_61():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=281)
    U = U * np.exp(1j * 0.37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 8
    paulis = [cirq.unitary(p) for p in [cirq.I, cirq.X, cirq.Y, cirq.Z]]
    for P in paulis:
        for Q in paulis:
            P2 = np.kron(np.kron(P, Q), cirq.unitary(cirq.Z))
            lhs = np.real(np.trace(Uc.conj().T @ P2 @ Uc @ P2)) / d
            rhs = np.real(np.trace(U.conj().T @ P2 @ U @ P2)) / d
            np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_odd_y_pauli_phase_rich_s2_62():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=283)
    U = U * np.exp(1j * 0.37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    P = np.kron(np.kron(cirq.unitary(cirq.I), cirq.unitary(cirq.Y)), cirq.unitary(cirq.I))
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0
    lhs = psi.conj() @ Uc.conj().T @ P @ Uc @ psi
    rhs = psi.conj() @ U.conj().T @ P @ U @ psi
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_even_y_pauli_phase_rich_s2_63():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=293)
    U = U * np.exp(1j * 0.37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    P = np.kron(np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.I)), cirq.unitary(cirq.Y))
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0
    lhs = psi.conj() @ Uc.conj().T @ P @ Uc @ psi
    rhs = psi.conj() @ U.conj().T @ P @ U @ psi
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_xyx_pauli_phase_rich_s2_64():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=307)
    U = U * np.exp(1j * 0.37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    P = np.kron(np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y)), cirq.unitary(cirq.X))
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0
    lhs = psi.conj() @ Uc.conj().T @ P @ Uc @ psi
    rhs = psi.conj() @ U.conj().T @ P @ U @ psi
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_returns_operations_phase_rich_s2_65():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=313)
    U = U * np.exp(1j * 0.37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    assert len(ops_list) > 0
    for op in ops_list:
        assert isinstance(op, cirq.Operation)

def test_qsc_r2_qsd_three_qubit_atol_phase_rich_s2_66():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=317)
    U = U * np.exp(1j * 0.37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U, atol=1e-06))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-05, atol=1e-06)

def test_qsc_r2_qsd_three_qubit_swap_asymmetry_phase_rich_s2_67():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=331)
    U = U * np.exp(1j * 0.37)
    perm = [0, 4, 2, 6, 1, 5, 3, 7]
    SWAP02 = np.zeros((8, 8), dtype=complex)
    for i, p in enumerate(perm):
        SWAP02[p, i] = 1.0
    U_swapped = SWAP02 @ U @ SWAP02
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U_swapped))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc1, U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Uc2, U_swapped, rtol=1e-06, atol=1e-07)
    assert not np.allclose(U, U_swapped, atol=0.001)

def test_qsc_r2_qsd_three_qubit_adjoint_equivariance_phase_rich_s2_68():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=337)
    U = U * np.exp(1j * 0.37)
    ops1 = list(qsc.quantum_shannon_decomposition(qubits, U))
    ops2 = list(qsc.quantum_shannon_decomposition(qubits, U.conj().T))
    Uc1 = cirq.unitary(cirq.Circuit(ops1))
    Uc2 = cirq.unitary(cirq.Circuit(ops2))
    np.testing.assert_allclose(Uc2, Uc1.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_hs_overlap_phase_rich_s2_69():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _rand_unitary(8, seed=347)
    U = U * np.exp(1j * 0.37)
    ops_list = list(qsc.quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)
