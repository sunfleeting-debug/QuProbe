# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _unitary_of_ops(ops, qubits):
    """Helper: compute unitary of a list of operations on given qubits."""
    circuit = cirq.Circuit(ops)
    return circuit.unitary(qubit_order=qubits)

def _random_unitary(n, seed=42):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    return q * (d / np.abs(d))

def test_nth_gray_basic_values_s0_1():
    assert _nth_gray(0) == 0
    assert _nth_gray(1) == 1
    assert _nth_gray(2) == 3
    assert _nth_gray(3) == 2
    assert _nth_gray(4) == 6
    assert _nth_gray(5) == 7
    assert _nth_gray(6) == 5
    assert _nth_gray(7) == 4

def test_nth_gray_consecutive_differ_by_one_bit_s0_2():
    for n in range(64):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert bin(diff).count('1') == 1

def test_nth_gray_is_permutation_s0_3():
    vals = sorted((_nth_gray(n) for n in range(16)))
    assert vals == list(range(16))

def test_single_qubit_decomposition_identity_s0_4():
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, np.eye(2, dtype=complex)))
    u = _unitary_of_ops(ops, [q]) if ops else np.eye(2, dtype=complex)
    np.testing.assert_allclose(u, np.eye(2), atol=1e-08)

def test_single_qubit_decomposition_preserves_unitary_s0_5():
    q = cirq.LineQubit(0)
    for seed in range(5):
        u = _random_unitary(2, seed=seed)
        ops = list(_single_qubit_decomposition(q, u))
        u_rec = _unitary_of_ops(ops, [q]) if ops else np.eye(2, dtype=complex)
        np.testing.assert_allclose(u_rec, u, atol=1e-07)

def test_single_qubit_decomposition_global_phase_only_s0_6():
    q = cirq.LineQubit(0)
    phase = 0.7
    u = np.exp(1j * phase) * np.eye(2, dtype=complex)
    ops = list(_single_qubit_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, [q]) if ops else np.eye(2, dtype=complex)
    np.testing.assert_allclose(u_rec, u, atol=1e-07)

def test_single_qubit_decomposition_diagonal_phase_s0_7():
    q = cirq.LineQubit(0)
    u = np.diag([1.0, np.exp(1j * 0.5)]).astype(complex)
    ops = list(_single_qubit_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, [q]) if ops else np.eye(2, dtype=complex)
    np.testing.assert_allclose(u_rec, u, atol=1e-07)

def test_single_qubit_decomposition_zero_00_entry_s0_8():
    q = cirq.LineQubit(0)
    u = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    ops = list(_single_qubit_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, [q]) if ops else np.eye(2, dtype=complex)
    np.testing.assert_allclose(u_rec, u, atol=1e-07)

def test_global_phase_difference_identical_s0_9():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=1)
    ops = [cirq.MatrixGate(u).on(q0, q1)]
    diff = _global_phase_difference(u, ops)
    assert abs(diff) < 1e-08

def test_global_phase_difference_known_phase_s0_10():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=2)
    phase = 0.3
    ops = [cirq.MatrixGate(np.exp(1j * phase) * u).on(q0, q1)]
    diff = _global_phase_difference(u, ops)
    assert np.isclose(np.exp(1j * diff), np.exp(-1j * phase), atol=1e-07)

def test_recursive_decomposition_rejects_non_power_of_two_s0_11():
    q = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(q, np.eye(3, dtype=complex)))

def test_recursive_decomposition_rejects_small_s0_12():
    q = cirq.LineQubit(0)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(q, np.eye(2, dtype=complex)))

def test_recursive_decomposition_two_qubit_yields_matrix_gate_s0_13():
    q = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=3)
    ops = list(_recursive_decomposition(q, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops[0]), u, atol=1e-08)

def test_recursive_decomposition_three_qubit_unitary_s0_14():
    q = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=4)
    ops = list(_recursive_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-06)

def test_msb_demuxer_three_qubit_s0_15():
    q = cirq.LineQubit.range(3)
    u1 = _random_unitary(4, seed=7)
    u2 = _random_unitary(4, seed=8)
    ops = list(_msb_demuxer(q, u1, u2))
    u_rec = _unitary_of_ops(ops, q)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    idx = np.unravel_index(np.argmax(np.abs(expected)), expected.shape)
    ratio = u_rec[idx] / expected[idx]
    np.testing.assert_allclose(u_rec, ratio * expected, atol=1e-06)

def test_qsd_rejects_non_unitary_s0_16():
    q = cirq.LineQubit.range(2)
    bad = np.ones((4, 4), dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(q, bad))

def test_qsd_rejects_non_power_of_two_shape_s0_17():
    q = cirq.LineQubit.range(2)
    bad = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(q, bad))

def test_qsd_single_qubit_identity_s0_18():
    q = cirq.LineQubit(0)
    ops = list(quantum_shannon_decomposition([q], np.eye(2, dtype=complex)))
    u_rec = _unitary_of_ops(ops, [q]) if ops else np.eye(2, dtype=complex)
    np.testing.assert_allclose(u_rec, np.eye(2), atol=1e-08)

def test_qsd_single_qubit_random_s0_19():
    q = cirq.LineQubit(0)
    for seed in range(4):
        u = _random_unitary(2, seed=seed + 100)
        ops = list(quantum_shannon_decomposition([q], u))
        u_rec = _unitary_of_ops(ops, [q]) if ops else np.eye(2, dtype=complex)
        np.testing.assert_allclose(u_rec, u, atol=1e-07)

def test_qsd_two_qubit_random_s0_20():
    q = cirq.LineQubit.range(2)
    for seed in range(3):
        u = _random_unitary(4, seed=seed + 200)
        ops = list(quantum_shannon_decomposition(q, u))
        u_rec = _unitary_of_ops(ops, q)
        np.testing.assert_allclose(u_rec, u, atol=1e-06)

def test_qsd_three_qubit_random_s0_21():
    q = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=300)
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-05)

def test_qsd_two_qubit_cnot_s0_22():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-07)

def test_qsd_two_qubit_swap_s0_23():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.SWAP)
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-07)

def test_qsd_three_qubit_toffoli_s0_24():
    q = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.TOFFOLI)
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-06)

def test_qsd_preserves_global_phase_s0_25():
    q = cirq.LineQubit.range(2)
    base = _random_unitary(4, seed=400)
    phase = 0.9
    u = np.exp(1j * phase) * base
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-06)

def test_qsd_three_qubit_global_phase_s0_26():
    q = cirq.LineQubit.range(3)
    base = _random_unitary(8, seed=500)
    phase = -1.2
    u = np.exp(1j * phase) * base
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-05)

def test_qsd_returns_operations_s0_27():
    q = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=600)
    ops = list(quantum_shannon_decomposition(q, u))
    assert len(ops) > 0
    for op in ops:
        assert isinstance(op, cirq.Operation)

def test_qsd_three_qubit_identity_s0_28():
    q = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(q, np.eye(8, dtype=complex)))
    u_rec = _unitary_of_ops(ops, q) if ops else np.eye(8, dtype=complex)
    np.testing.assert_allclose(u_rec, np.eye(8), atol=1e-06)

def test_qsd_three_qubit_diagonal_s0_29():
    q = cirq.LineQubit.range(3)
    diag = np.exp(1j * np.linspace(0, 2 * np.pi, 8, endpoint=False))
    u = np.diag(diag).astype(complex)
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-06)

def test_qsd_three_qubit_permutation_s0_30():
    q = cirq.LineQubit.range(3)
    perm = np.array([2, 0, 1, 3, 5, 7, 4, 6])
    u = np.zeros((8, 8), dtype=complex)
    for i, p in enumerate(perm):
        u[i, p] = 1.0
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-06)

def test_qsd_atol_parameter_s0_31():
    q = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=700)
    ops = list(quantum_shannon_decomposition(q, u, atol=1e-06))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-05)

def test_qsd_three_qubit_controlled_phase_s0_32():
    q = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.ControlledGate(cirq.Z, num_controls=2))
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-06)

def test_qsd_three_qubit_ccx_phase_preserved_s0_33():
    q = cirq.LineQubit.range(3)
    base = cirq.unitary(cirq.TOFFOLI)
    phase = 0.45
    u = np.exp(1j * phase) * base
    ops = list(quantum_shannon_decomposition(q, u))
    u_rec = _unitary_of_ops(ops, q)
    np.testing.assert_allclose(u_rec, u, atol=1e-06)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _unitary_of_ops_s1(ops, qubits):
    """Helper: compute unitary of a list of operations on given qubits."""
    circuit = cirq.Circuit(ops)
    return circuit.unitary(qubit_order=qubits)

def _random_unitary_s1(n, seed=42):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    return q * (d / np.abs(d))

def test_two_qubit_gate_attrs_s1_1():
    m = np.eye(4, dtype=complex)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    np.testing.assert_array_equal(g.matrix, m)
    g2 = _TwoQubitGate(location=3, matrix=m)
    assert g.location == g2.location
    np.testing.assert_array_equal(g.matrix, g2.matrix)

def test_multiplexed_cossin_single_angle_s1_2():
    q = cirq.LineQubit.range(2)
    angles = [0.5]
    result = list(_multiplexed_cossin(q, angles, cirq.ry))
    u_rec = _unitary_of_ops_s1(result, q)
    np.testing.assert_allclose(u_rec @ u_rec.conj().T, np.eye(4), atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from scipy.linalg import cossin
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s2(dim: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _circuit_unitary(ops_list, qubits):
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def _assert_unitary_up_to_global_phase(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    """Assert u and v are equal up to a global phase."""
    d = u.shape[0]
    overlap = np.trace(u.conj().T @ v) / d
    np.testing.assert_allclose(abs(overlap), 1.0, atol=atol)
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(v, phase * u, atol=atol)

def test_qsc_r1_msb_demuxer_degenerate_eigenvalue_orthogonalization_s2_1():
    """Exercise line 312: repeated eigenvalues in non-Hermitian u = u1 @ u2^dagger.

    We construct u1, u2 such that u = u1 @ u2^dagger is non-Hermitian and has
    repeated eigenvalues, forcing the Gram-Schmidt branch at line 312 to run
    with genuinely complex, non-identity V columns.
    """
    lam = np.array([1.0 + 0j, 1.0 + 0j, -1.0 + 0j, -1.0 + 0j])
    rng = np.random.default_rng(7)
    S = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    S = S + 2.0 * np.eye(4)
    u_target = S @ np.diag(lam) @ np.linalg.inv(S)
    assert not np.allclose(u_target, u_target.conj().T)
    V_rot = _random_unitary_s2(4, seed=11)
    diag_vals = np.array([1.0, 1.0, np.exp(1j * 0.7), np.exp(1j * 1.3)])
    u_unitary = V_rot @ np.diag(diag_vals) @ V_rot.conj().T
    assert np.allclose(u_unitary @ u_unitary.conj().T, np.eye(4), atol=1e-10)
    u1 = u_unitary
    u2 = np.eye(4, dtype=complex)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(expected, actual, atol=1e-05)

def test_qsc_r1_msb_demuxer_non_hermitian_complex_repeated_eigenvalues_s2_2():
    """Force line 312 with a genuinely non-Hermitian u = u1 @ u2^dagger.

    Note: u1 @ u2^dagger is always unitary when u1, u2 are unitary, hence
    normal. However, np.linalg.eig on a unitary with repeated eigenvalues
    can return non-orthogonal eigenvectors within the degenerate subspace,
    triggering the Gram-Schmidt branch. We construct such a case explicitly
    and verify the demuxer output matches the block-diagonal target.
    """
    rng = np.random.default_rng(123)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    rot = q * ph
    eigs = np.array([np.exp(1j * 0.4), np.exp(1j * 0.4), np.exp(1j * 1.1), np.exp(1j * 2.3)])
    u_unitary = rot @ np.diag(eigs) @ rot.conj().T
    assert not np.allclose(u_unitary, u_unitary.conj().T)
    u1 = u_unitary
    u2 = np.eye(4, dtype=complex)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(expected, actual, atol=1e-05)

def test_qsc_r1_msb_demuxer_general_complex_unitary_pair_s2_3():
    """Exercise _msb_demuxer with two distinct generic complex unitaries."""
    u1 = _random_unitary_s2(4, seed=21)
    u2 = _random_unitary_s2(4, seed=22)
    u = u1 @ u2.conj().T
    assert not np.allclose(u, u.conj().T)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(expected, actual, atol=1e-05)

def test_qsc_r1_nth_gray_exact_values_s2_4():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, val in enumerate(expected):
        assert _nth_gray(n) == val

def test_qsc_r1_single_qubit_decomposition_complex_phase_s2_5():
    """Decompose a generic complex 1-qubit unitary and verify exact matrix."""
    u = _random_unitary_s2(2, seed=31)
    assert np.max(np.abs(u.imag)) > 0.1
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, atol=1e-06)

def test_qsc_r1_single_qubit_decomposition_zero_top_left_s2_6():
    """Exercise the branch where |u[0,0]| < 1e-9 (line 246-247)."""
    u = np.array([[0.0, np.exp(1j * 0.7)], [np.exp(1j * 0.3), 0.0]], dtype=complex)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-10)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, atol=1e-06)

def test_qsc_r1_single_qubit_decomposition_rz_only_s2_7():
    """Exercise the branch where only phi_0 is nonzero (line 261-263)."""
    phi = 0.6
    u = np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, atol=1e-06)

def test_qsc_r1_single_qubit_decomposition_ry_only_s2_8():
    """Exercise the branch where only phi_1 is nonzero (line 256-260)."""
    theta = 0.8
    u = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, atol=1e-06)

def test_qsc_r1_global_phase_difference_complex_s2_9():
    """Verify _global_phase_difference returns the exact phase difference."""
    u = _random_unitary_s2(4, seed=41)
    phase = 0.73
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(u)(q0, q1), cirq.global_phase_operation(np.exp(1j * phase))]
    diff = _global_phase_difference(u, ops_list)
    new_u = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(np.exp(1j * diff) * new_u, u, atol=1e-06)

def test_qsc_r1_global_phase_difference_zero_s2_10():
    """When operations exactly implement u, phase difference is 0."""
    u = _random_unitary_s2(4, seed=42)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(u)(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(diff, 0.0, atol=1e-06)

def test_qsc_r1_recursive_decomposition_2q_s2_11():
    """_recursive_decomposition on 2 qubits yields a MatrixGate."""
    u = _random_unitary_s2(4, seed=51)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(_recursive_decomposition(qubits, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops_list[0]), u, atol=1e-06)

def test_qsc_r1_recursive_decomposition_3q_s2_12():
    """_recursive_decomposition on 3 qubits produces a valid decomposition."""
    u = _random_unitary_s2(8, seed=52)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(u, actual, atol=1e-05)

def test_qsc_r1_recursive_decomposition_invalid_shape_s2_13():
    """_recursive_decomposition raises ValueError for non-power-of-2 shape."""
    qubits = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, u))

def test_qsc_r1_recursive_decomposition_too_small_s2_14():
    """_recursive_decomposition raises ValueError for size <= 2."""
    qubits = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

def test_qsc_r1_qsd_1q_complex_s2_15():
    """quantum_shannon_decomposition on 1 qubit preserves exact matrix."""
    u = _random_unitary_s2(2, seed=61)
    q = cirq.LineQubit(0)
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, atol=1e-06)

def test_qsc_r1_qsd_2q_complex_s2_16():
    """quantum_shannon_decomposition on 2 qubits preserves matrix up to phase."""
    u = _random_unitary_s2(4, seed=62)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(u, actual, atol=1e-05)

def test_qsc_r1_qsd_3q_complex_s2_17():
    """quantum_shannon_decomposition on 3 qubits preserves matrix up to phase."""
    u = _random_unitary_s2(8, seed=63)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(u, actual, atol=1e-05)

def test_qsc_r1_qsd_non_unitary_raises_s2_18():
    """quantum_shannon_decomposition raises ValueError for non-unitary input."""
    u = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=complex)
    q = cirq.LineQubit(0)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition([q], u))

def test_qsc_r1_qsd_non_power_of_two_raises_s2_19():
    """quantum_shannon_decomposition raises ValueError for non-2^n shape."""
    u = np.eye(3, dtype=complex)
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, u))

def test_qsc_r1_two_qubit_gate_attrs_s2_20():
    """_TwoQubitGate stores location and matrix correctly."""
    m = _random_unitary_s2(4, seed=71)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    np.testing.assert_allclose(g.matrix, m, atol=1e-10)

def test_qsc_r1_qsd_preserves_global_phase_2q_s2_21():
    """Verify global phase is preserved (not just up to phase) for 2q."""
    u = _random_unitary_s2(4, seed=81)
    u_phased = np.exp(1j * 0.5) * u
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, u_phased))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u_phased, atol=1e-05)

def test_qsc_r1_qsd_adjoint_roundtrip_s2_22():
    """Decomposing U and U^dagger both yield valid circuits."""
    u = _random_unitary_s2(4, seed=82)
    qubits = cirq.LineQubit.range(2)
    ops_u = list(quantum_shannon_decomposition(qubits, u))
    ops_ud = list(quantum_shannon_decomposition(qubits, u.conj().T))
    cu = cirq.unitary(cirq.Circuit(ops_u))
    cud = cirq.unitary(cirq.Circuit(ops_ud))
    _assert_unitary_up_to_global_phase(u, cu, atol=1e-05)
    _assert_unitary_up_to_global_phase(u.conj().T, cud, atol=1e-05)
    _assert_unitary_up_to_global_phase(np.eye(4), cu @ cud, atol=1e-05)

def test_qsc_r1_msb_demuxer_hermitian_branch_s2_23():
    """Exercise the Hermitian branch (line 303-305) of _msb_demuxer."""
    u1 = _random_unitary_s2(4, seed=91)
    u2 = u1
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(expected, actual, atol=1e-05)

def test_qsc_r1_msb_demuxer_hermitian_non_identity_s2_24():
    """Exercise Hermitian branch with non-identity u = u1 @ u2^dagger."""
    rng = np.random.default_rng(92)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    rot = q * ph
    eigs = np.array([1.0, 1.0, -1.0, -1.0])
    u1 = rot @ np.diag(eigs) @ rot.conj().T
    assert np.allclose(u1, u1.conj().T, atol=1e-10)
    u2 = np.eye(4, dtype=complex)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(expected, actual, atol=1e-05)

def test_qsc_r1_qsd_3q_phase_preservation_s2_25():
    """3q decomposition preserves global phase exactly."""
    u = _random_unitary_s2(8, seed=102)
    u_phased = np.exp(1j * 1.23) * u
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, u_phased))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u_phased, atol=1e-05)

def test_qsc_r1_qsd_4q_small_s2_26():
    """quantum_shannon_decomposition on 4 qubits (dim 16) works."""
    u = _random_unitary_s2(16, seed=121)
    qubits = cirq.LineQubit.range(4)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(u, actual, atol=0.0001)

def test_qsc_r1_single_qubit_decomposition_phase_rich_s2_27():
    """Single-qubit decomposition with a phase-rich unitary (S*T-like)."""
    u = cirq.unitary(cirq.rz(0.37)) @ cirq.unitary(cirq.ry(0.73)) @ cirq.unitary(cirq.rz(1.11))
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, atol=1e-06)

def test_qsc_r1_global_phase_difference_phase_rich_s2_28():
    """_global_phase_difference with a phase-rich 2q unitary."""
    u = _random_unitary_s2(4, seed=131)
    q0, q1 = cirq.LineQubit.range(2)
    extra = 1.7
    ops_list = [cirq.MatrixGate(u)(q0, q1), cirq.global_phase_operation(np.exp(1j * extra))]
    diff = _global_phase_difference(u, ops_list)
    new_u = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(np.exp(1j * diff) * new_u, u, atol=1e-06)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _circuit_unitary_s3(ops_list, qubits):
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def _assert_unitary_up_to_global_phase_s3(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    """Assert u and v are equal up to a global phase."""
    d = u.shape[0]
    overlap = np.trace(u.conj().T @ v) / d
    np.testing.assert_allclose(abs(overlap), 1.0, atol=atol)
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(v, phase * u, atol=atol)

def test_qsc_r1_single_qubit_decomposition_pure_global_phase_s3_1():
    """Exercise the branch where only global phase is nonzero (line 264-266)."""
    phase = 0.9
    u = np.exp(1j * phase) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    if actual.shape == (1, 1):
        np.testing.assert_allclose(actual[0, 0], np.exp(1j * phase), atol=1e-06)
    else:
        _assert_unitary_up_to_global_phase_s3(u, actual, atol=1e-06)

def test_qsc_r1_single_qubit_decomposition_identity_s3_2():
    """Exercise the branch where all angles are zero (line 267-269)."""
    u = np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert ops_list == []
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    if actual.shape == (1, 1):
        np.testing.assert_allclose(actual[0, 0], 1.0, atol=1e-06)
    else:
        _assert_unitary_up_to_global_phase_s3(u, actual, atol=1e-06)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_unitary_s4(ops_list, qubits):
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def _assert_unitary_equal_up_to_phase(u, v, atol=1e-06):
    d = u.shape[0]
    overlap = abs(np.trace(u.conj().T @ v)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def _assert_unitary_equal_exact(u, v, atol=1e-06):
    np.testing.assert_allclose(u, v, rtol=1e-06, atol=atol)

def test_qsc_r2_nth_gray_values_s4_1():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e

def test_qsc_r2_nth_gray_involution_and_adjacent_diff_s4_2():
    for n in range(32):
        g = _nth_gray(n)
        if n > 0:
            diff = g ^ _nth_gray(n - 1)
            assert diff != 0
            assert diff & diff - 1 == 0
        assert 0 <= g < 64

def test_qsc_r2_single_qubit_decomposition_generic_unitary_s4_3():
    q = cirq.LineQubit(0)
    u = _random_unitary_s4(2, seed=7)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_single_qubit_decomposition_zero_00_entry_s4_4():
    q = cirq.LineQubit(0)
    u = np.array([[0, 1j], [1, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_single_qubit_decomposition_z_only_s4_5():
    q = cirq.LineQubit(0)
    u = np.diag([1.0, -1.0]).astype(complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_single_qubit_decomposition_y_only_s4_6():
    q = cirq.LineQubit(0)
    u = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_single_qubit_decomposition_phase_rich_s4_7():
    q = cirq.LineQubit(0)
    u = _random_unitary_s4(2, seed=13)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_global_phase_difference_zero_s4_8():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=21)
    ops_list = [cirq.MatrixGate(u).on(q0, q1)]
    phase = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-06)

def test_qsc_r2_global_phase_difference_nonzero_s4_9():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=22)
    phase_shift = 0.37
    ops_list = [cirq.MatrixGate(u).on(q0, q1), cirq.global_phase_operation(np.exp(1j * phase_shift))]
    phase = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(np.angle(np.exp(1j * (phase + phase_shift))), 0.0, atol=1e-06)

def test_qsc_r2_global_phase_difference_identity_ops_s4_10():
    q0, q1 = cirq.LineQubit.range(2)
    u = np.eye(4, dtype=complex)
    ops_list = [cirq.I(q0), cirq.I(q1)]
    phase = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-06)

def test_qsc_r2_recursive_decomposition_2qubit_s4_11():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=31)
    ops_list = list(_recursive_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_recursive_decomposition_3qubit_s4_12():
    q0, q1, q2 = cirq.LineQubit.range(3)
    u = _random_unitary_s4(8, seed=32)
    ops_list = list(_recursive_decomposition([q0, q1, q2], u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_recursive_decomposition_invalid_shape_s4_13():
    q0, q1 = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition([q0, q1], u))

def test_qsc_r2_recursive_decomposition_too_small_s4_14():
    q0 = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition([q0], u))

def test_qsc_r2_msb_demuxer_3qubit_s4_15():
    q0, q1, q2 = cirq.LineQubit.range(3)
    u1 = _random_unitary_s4(4, seed=43)
    u2 = _random_unitary_s4(4, seed=44)
    ops_list = list(_msb_demuxer([q0, q1, q2], u1, u2))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    _assert_unitary_equal_exact(expected, u_rec, atol=1e-06)

def test_qsc_r2_qsd_1qubit_s4_16():
    q0 = cirq.LineQubit(0)
    u = _random_unitary_s4(2, seed=51)
    ops_list = list(quantum_shannon_decomposition([q0], u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_qsd_2qubit_s4_17():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=52)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_qsd_3qubit_s4_18():
    q0, q1, q2 = cirq.LineQubit.range(3)
    u = _random_unitary_s4(8, seed=53)
    ops_list = list(quantum_shannon_decomposition([q0, q1, q2], u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_qsd_2qubit_cz_s4_19():
    q0, q1 = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CZ)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_qsd_2qubit_swap_s4_20():
    q0, q1 = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.SWAP)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_qsd_2qubit_non_unitary_raises_s4_21():
    q0, q1 = cirq.LineQubit.range(2)
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition([q0, q1], u))

def test_qsc_r2_qsd_invalid_shape_raises_s4_22():
    q0, q1 = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition([q0, q1], u))

def test_qsc_r2_qsd_3qubit_phase_rich_s4_23():
    q0, q1, q2 = cirq.LineQubit.range(3)
    u = _random_unitary_s4(8, seed=54)
    ops_list = list(quantum_shannon_decomposition([q0, q1, q2], u))
    circuit = cirq.Circuit(ops_list)
    u_rec = cirq.unitary(circuit)
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_qsd_2qubit_adjoint_equivariance_s4_24():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=55)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    ops_list_dag = list(quantum_shannon_decomposition([q0, q1], u.conj().T))
    u_rec_dag = cirq.unitary(cirq.Circuit(ops_list_dag))
    _assert_unitary_equal_exact(u_rec.conj().T, u_rec_dag, atol=1e-06)

def test_qsc_r2_qsd_matches_matrix_gate_2qubit_s4_25():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=71)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    u_qsd = cirq.unitary(cirq.Circuit(ops_list))
    u_direct = cirq.unitary(cirq.MatrixGate(u).on(q0, q1))
    _assert_unitary_equal_exact(u_direct, u_qsd, atol=1e-06)

def test_qsc_r2_qsd_matches_matrix_gate_3qubit_s4_26():
    q0, q1, q2 = cirq.LineQubit.range(3)
    u = _random_unitary_s4(8, seed=72)
    ops_list = list(quantum_shannon_decomposition([q0, q1, q2], u))
    u_qsd = cirq.unitary(cirq.Circuit(ops_list))
    u_direct = cirq.unitary(cirq.MatrixGate(u).on(q0, q1, q2))
    _assert_unitary_equal_exact(u_direct, u_qsd, atol=1e-06)

def test_qsc_r2_qsd_qubit_swap_asymmetry_s4_27():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=73)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    u_swapped = swap @ u @ swap
    ops_list = list(quantum_shannon_decomposition([q0, q1], u_swapped))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_equal_exact(u_swapped, u_rec, atol=1e-06)
    assert not np.allclose(u, u_swapped, atol=1e-06)

def test_qsc_r2_qsd_non_commuting_composition_s4_28():
    q0, q1 = cirq.LineQubit.range(2)
    u1 = _random_unitary_s4(4, seed=74)
    u2 = _random_unitary_s4(4, seed=75)
    assert not np.allclose(u1 @ u2, u2 @ u1, atol=1e-06)
    ops1 = list(quantum_shannon_decomposition([q0, q1], u1))
    ops2 = list(quantum_shannon_decomposition([q0, q1], u2))
    u_rec1 = cirq.unitary(cirq.Circuit(ops1))
    u_rec2 = cirq.unitary(cirq.Circuit(ops2))
    _assert_unitary_equal_exact(u1 @ u2, u_rec1 @ u_rec2, atol=1e-06)
    _assert_unitary_equal_exact(u2 @ u1, u_rec2 @ u_rec1, atol=1e-06)

def test_qsc_r2_qsd_atol_parameter_s4_29():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=76)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u, atol=1e-06))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_equal_exact(u, u_rec, atol=1e-05)

def test_qsc_r2_recursive_decomposition_3qubit_phase_rich_s4_30():
    q0, q1, q2 = cirq.LineQubit.range(3)
    u = _random_unitary_s4(8, seed=82)
    ops_list = list(_recursive_decomposition([q0, q1, q2], u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_equal_exact(u, u_rec, atol=1e-06)

def test_qsc_r2_global_phase_difference_complex_phase_s4_31():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=83)
    phase_val = 1.23
    ops_list = [cirq.MatrixGate(u).on(q0, q1), cirq.global_phase_operation(np.exp(1j * phase_val))]
    diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(np.angle(np.exp(1j * (diff + phase_val))), 0.0, atol=1e-06)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_unitary_s5(ops_list, qubits):
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def _assert_unitary_equal_up_to_phase_s5(u, v, atol=1e-06):
    d = u.shape[0]
    overlap = abs(np.trace(u.conj().T @ v)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def _assert_unitary_equal_exact_s5(u, v, atol=1e-06):
    np.testing.assert_allclose(u, v, rtol=1e-06, atol=atol)

def _unitary_of_ops_s5(ops_list, qubits):
    """Return the unitary of the operation list, handling the empty case."""
    ops_list = list(ops_list)
    if not ops_list:
        return np.eye(2 ** len(qubits), dtype=complex)
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def test_qsc_r2_single_qubit_decomposition_identity_s5_1():
    q = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    u_rec = _unitary_of_ops_s5(ops_list, [q])
    _assert_unitary_equal_exact_s5(u, u_rec, atol=1e-06)
