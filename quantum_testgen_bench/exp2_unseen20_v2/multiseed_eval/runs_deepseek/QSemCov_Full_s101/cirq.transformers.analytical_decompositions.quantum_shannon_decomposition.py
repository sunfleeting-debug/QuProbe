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
    assert u.shape == v.shape
    overlap = abs(np.trace(u.conj().T @ v)) / u.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def _assert_unitary_exact_phase(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    np.testing.assert_allclose(u, v, rtol=1e-06, atol=atol)

def test_qsc_r1_msb_demuxer_degenerate_eigenvalue_gram_schmidt_complex_s2_1():
    """Exercise L312 with a non-Hermitian u = u1 @ u2^dagger having repeated eigenvalues.

    The Gram-Schmidt branch (L309-313) only runs when u is not Hermitian and has
    (near-)degenerate eigenvalues.  We construct u1, u2 so that u = u1 @ u2^dagger
    is a non-Hermitian unitary with a repeated eigenvalue, forcing the inner loop
    to execute with a genuinely complex, non-identity V[:, j].conj().
    """
    rng = np.random.default_rng(7)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    q = q * ph
    diag = np.array([1.0, 1.0, 1j, 1j], dtype=complex)
    u = q @ np.diag(diag) @ q.conj().T
    assert not np.allclose(u, u.conj().T)
    evals = np.linalg.eigvals(u)
    assert np.min(np.abs(evals[:, None] - evals[None, :] + np.eye(4))) < 1e-06
    u1 = u
    u2 = np.eye(4, dtype=complex)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(expected, actual, atol=1e-05)

def test_qsc_r1_msb_demuxer_complex_nonhermitian_general_s2_2():
    """Non-degenerate non-Hermitian complex u1, u2: exercises eig branch with complex V."""
    u1 = _random_unitary_s2(4, seed=11)
    u2 = _random_unitary_s2(4, seed=13)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(expected, actual, atol=1e-05)

def test_qsc_r1_msb_demuxer_hermitian_branch_s2_3():
    """Hermitian u = u1 @ u2^dagger triggers eigh branch (L305)."""
    u1 = _random_unitary_s2(4, seed=17)
    u2 = u1.copy()
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(expected, actual, atol=1e-05)

def test_qsc_r1_nth_gray_values_s2_4():
    assert _nth_gray(0) == 0
    assert _nth_gray(1) == 1
    assert _nth_gray(2) == 3
    assert _nth_gray(3) == 2
    assert _nth_gray(4) == 6
    assert _nth_gray(5) == 7
    assert _nth_gray(6) == 5
    assert _nth_gray(7) == 4
    for n in range(16):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert bin(diff).count('1') == 1

def test_qsc_r1_single_qubit_decomposition_complex_phase_s2_5():
    """Complex non-Hermitian single-qubit unitary with nontrivial phase."""
    u = _random_unitary_s2(2, seed=23)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_exact_phase(u, actual, atol=1e-06)

def test_qsc_r1_single_qubit_decomposition_zero_00_entry_s2_6():
    """Exercise the u[0,0] ~ 0 branch (L246-247)."""
    u = np.array([[0.0, 1j], [1.0, 0.0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_exact_phase(u, actual, atol=1e-06)

def test_qsc_r1_single_qubit_decomposition_rz_only_s2_7():
    """Pure Z rotation branch (phi_1 == 0, phi_2 == 0)."""
    q = cirq.LineQubit(0)
    u = cirq.unitary(cirq.rz(0.37))
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_exact_phase(u, actual, atol=1e-06)

def test_qsc_r1_global_phase_difference_nonzero_s2_8():
    """Verify _global_phase_difference returns the exact phase offset."""
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s2(4, seed=29)
    phase = 0.42
    ops_list = [cirq.MatrixGate(u * np.exp(1j * phase)).on(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    expected = -phase
    delta = (diff - expected + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(delta, 0.0, atol=1e-06)

def test_qsc_r1_global_phase_difference_zero_s2_9():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s2(4, seed=31)
    ops_list = [cirq.MatrixGate(u).on(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(diff, 0.0, atol=1e-06)

def test_qsc_r1_recursive_decomposition_2q_s2_10():
    """n == 4 yields a single MatrixGate."""
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s2(4, seed=37)
    ops_list = list(_recursive_decomposition([q0, q1], u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops_list[0]), u, atol=1e-06)

def test_qsc_r1_recursive_decomposition_3q_s2_11():
    """n == 8 exercises cossin + demuxer + multiplexed_cossin."""
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary_s2(8, seed=41)
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(u, actual, atol=1e-05)

def test_qsc_r1_recursive_decomposition_invalid_shapes_s2_12():
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition([q0, q1], np.eye(3)))
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition([q0], np.eye(2)))

def test_qsc_r1_quantum_shannon_decomposition_1q_s2_13():
    q = cirq.LineQubit(0)
    u = _random_unitary_s2(2, seed=43)
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_exact_phase(u, actual, atol=1e-06)

def test_qsc_r1_quantum_shannon_decomposition_2q_s2_14():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s2(4, seed=47)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(u, actual, atol=1e-05)

def test_qsc_r1_quantum_shannon_decomposition_3q_s2_15():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary_s2(8, seed=53)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_up_to_global_phase(u, actual, atol=1e-05)

def test_qsc_r1_quantum_shannon_decomposition_invalid_unitary_s2_16():
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition([q0, q1], np.eye(4) * 2))

def test_qsc_r1_quantum_shannon_decomposition_invalid_shape_s2_17():
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition([q0, q1], np.eye(3)))

def test_qsc_r1_msb_demuxer_missing_arg_contract_s2_18():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s2(4, seed=61)
    with pytest.raises(TypeError):
        list(_msb_demuxer([q0, q1], u))

def test_qsc_r1_multiplexed_cossin_too_many_args_contract_s2_19():
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(TypeError):
        list(_multiplexed_cossin([q0, q1], [0.3, 0.7], cirq.ry, 1.0))

def test_qsc_r1_phase_preservation_complex_2q_s2_20():
    """Verify global phase is preserved exactly for a complex 2-qubit unitary."""
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s2(4, seed=67)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_exact_phase(u, actual, atol=1e-05)

def test_qsc_r1_phase_preservation_complex_3q_s2_21():
    """Verify global phase is preserved exactly for a complex 3-qubit unitary."""
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary_s2(8, seed=71)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_exact_phase(u, actual, atol=1e-05)

def test_qsc_r1_entangled_state_action_s2_22():
    """Apply decomposed unitary to an entangled complex state and compare."""
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s2(4, seed=73)
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    expected = u @ psi
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    actual_u = cirq.unitary(circuit)
    actual = actual_u @ psi
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-06)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s3(dim: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _assert_unitary_up_to_global_phase_s3(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    assert u.shape == v.shape
    overlap = abs(np.trace(u.conj().T @ v)) / u.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def _assert_unitary_exact_phase_s3(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    np.testing.assert_allclose(u, v, rtol=1e-06, atol=atol)

def test_qsc_r1_two_qubit_gate_attrs_s3_1():
    mat = _random_unitary_s3(4, seed=59)
    g = _TwoQubitGate(location=3, matrix=mat)
    assert g.location == 3
    np.testing.assert_allclose(g.matrix, mat, atol=1e-12)
    g2 = _TwoQubitGate(location=3, matrix=mat.copy())
    assert g.location == g2.location
    np.testing.assert_allclose(g.matrix, g2.matrix, atol=1e-12)
    g3 = _TwoQubitGate(location=4, matrix=mat.copy())
    assert g.location != g3.location

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s4(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _circuit_unitary_s4(ops_iter) -> np.ndarray:
    ops_list = list(ops_iter)
    qubits = sorted({q for op in ops_list for q in op.qubits})
    if not qubits:
        return np.array([[1.0 + 0j]])
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def _assert_unitary_close(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    """Compare two unitaries up to global phase."""
    d = u.shape[0]
    overlap = abs(np.trace(u.conj().T @ v)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def test_qsc_r2_nth_gray_values_and_involution_s4_1():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e
    for n in range(15):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert diff != 0 and diff & diff - 1 == 0
    vals = {_nth_gray(n) for n in range(16)}
    assert vals == set(range(16))

def test_qsc_r2_single_qubit_decomposition_generic_complex_unitary_s4_2():
    q = cirq.LineQubit(0)
    for seed in (1, 7, 42):
        u = _random_unitary_s4(2, seed=seed)
        ops_list = list(_single_qubit_decomposition(q, u))
        circuit = cirq.Circuit(ops_list)
        u_dec = cirq.unitary(circuit)
        np.testing.assert_allclose(u_dec, u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_branch_phi2_zero_s4_3():
    q = cirq.LineQubit(0)
    u = np.diag([np.exp(1j * 0.3), np.exp(1j * 1.1)])
    ops_list = list(_single_qubit_decomposition(q, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(u_dec, u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_branch_phi1_phi2_zero_s4_4():
    q = cirq.LineQubit(0)
    u = np.diag([np.exp(1j * 0.4), np.exp(-1j * 0.4)])
    ops_list = list(_single_qubit_decomposition(q, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(u_dec, u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_identity_empty_s4_5():
    q = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert ops_list == []

def test_qsc_r2_single_qubit_decomposition_zero_00_entry_s4_6():
    q = cirq.LineQubit(0)
    u = np.array([[0.0, np.exp(1j * 0.2)], [np.exp(1j * 0.5), 0.0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(u_dec, u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_global_phase_difference_exact_s4_7():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    u = _random_unitary_s4(4, seed=3)
    phase = 0.37
    ops_list = [cirq.MatrixGate(np.exp(1j * phase) * u).on(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(np.exp(1j * diff), np.exp(-1j * phase), rtol=1e-06, atol=1e-07)

def test_qsc_r2_global_phase_difference_zero_for_identical_s4_8():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    u = _random_unitary_s4(4, seed=11)
    ops_list = [cirq.MatrixGate(u).on(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(diff, 0.0, atol=1e-07)

def test_qsc_r2_msb_demuxer_hermitian_branch_s4_9():
    qs = cirq.LineQubit.range(3)
    u1 = _random_unitary_s4(4, seed=5)
    u2 = u1.copy()
    ops_list = list(_msb_demuxer(qs, u1, u2))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    expected = np.block([[u1, np.zeros((4, 4))], [np.zeros((4, 4)), u2]])
    _assert_unitary_close(expected, u_dec)

def test_qsc_r2_msb_demuxer_non_hermitian_branch_s4_10():
    qs = cirq.LineQubit.range(3)
    u1 = _random_unitary_s4(4, seed=13)
    u2 = _random_unitary_s4(4, seed=17)
    ops_list = list(_msb_demuxer(qs, u1, u2))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    expected = np.block([[u1, np.zeros((4, 4))], [np.zeros((4, 4)), u2]])
    _assert_unitary_close(expected, u_dec)

def test_qsc_r2_recursive_decomposition_two_qubit_s4_11():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=31)
    ops_list = list(_recursive_decomposition(qs, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops_list[0]), u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_recursive_decomposition_three_qubit_s4_12():
    qs = cirq.LineQubit.range(3)
    u = _random_unitary_s4(8, seed=37)
    ops_list = list(_recursive_decomposition(qs, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_close(u, u_dec)

def test_qsc_r2_recursive_decomposition_invalid_shapes_s4_13():
    qs = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qs, np.eye(3, dtype=complex)))
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qs, np.eye(2, dtype=complex)))

def test_qsc_r2_qsd_single_qubit_s4_14():
    q = cirq.LineQubit(0)
    u = _random_unitary_s4(2, seed=41)
    ops_list = list(quantum_shannon_decomposition([q], u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(u_dec, u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_two_qubit_generic_complex_s4_15():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=43)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_close(u, u_dec)

def test_qsc_r2_qsd_three_qubit_generic_complex_s4_16():
    qs = cirq.LineQubit.range(3)
    u = _random_unitary_s4(8, seed=47)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_close(u, u_dec)

def test_qsc_r2_qsd_preserves_global_phase_s4_17():
    qs = cirq.LineQubit.range(2)
    u = np.exp(1j * 0.6) * _random_unitary_s4(4, seed=53)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(u_dec, u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_non_unitary_raises_s4_18():
    qs = cirq.LineQubit.range(2)
    bad = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qs, bad))

def test_qsc_r2_qsd_non_power_of_two_shape_raises_s4_19():
    qs = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qs, np.eye(3, dtype=complex)))

def test_qsc_r2_qsd_controlled_phase_and_swap_s4_20():
    qs = cirq.LineQubit.range(2)
    for gate in (cirq.CZ, cirq.SWAP, cirq.CNOT):
        u = cirq.unitary(gate)
        ops_list = list(quantum_shannon_decomposition(qs, u))
        u_dec = cirq.unitary(cirq.Circuit(ops_list))
        _assert_unitary_close(u, u_dec)

def test_qsc_r2_qsd_adjoint_roundtrip_s4_21():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=59)
    ops_fwd = list(quantum_shannon_decomposition(qs, u))
    ops_adj = list(quantum_shannon_decomposition(qs, u.conj().T))
    u_fwd = cirq.unitary(cirq.Circuit(ops_fwd))
    u_adj = cirq.unitary(cirq.Circuit(ops_adj))
    prod = u_adj @ u_fwd
    _assert_unitary_close(np.eye(4, dtype=complex), prod)

def test_qsc_r2_qsd_action_on_superposition_state_s4_22():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=61)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    psi = np.array([1, 1j, 1, 1j], dtype=complex) / 2.0
    np.testing.assert_allclose(u_dec @ psi, u @ psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_three_qubit_global_phase_preserved_s4_23():
    qs = cirq.LineQubit.range(3)
    u = np.exp(1j * 0.9) * _random_unitary_s4(8, seed=67)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(u_dec, u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_qubit_order_asymmetry_s4_24():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    u = _random_unitary_s4(4, seed=71)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_close(u, u_dec)
    swap = cirq.unitary(cirq.SWAP)
    assert not np.allclose(swap @ u @ swap, u, atol=0.001)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s5(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _circuit_unitary_s5(ops_iter) -> np.ndarray:
    ops_list = list(ops_iter)
    qubits = sorted({q for op in ops_list for q in op.qubits})
    if not qubits:
        return np.array([[1.0 + 0j]])
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def _assert_unitary_close_s5(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    """Compare two unitaries up to global phase."""
    d = u.shape[0]
    overlap = abs(np.trace(u.conj().T @ v)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def test_qsc_r2_single_qubit_decomposition_global_phase_only_s5_1():
    q = cirq.LineQubit(0)
    u = np.exp(1j * 0.7) * np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.GlobalPhaseGate)
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    assert u_dec.shape == (1, 1)
    np.testing.assert_allclose(u_dec[0, 0], np.exp(1j * 0.7), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_identity_two_qubit_s5_2():
    qs = cirq.LineQubit.range(2)
    u = np.eye(4, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_dec = cirq.unitary(cirq.Circuit(ops_list))
    if u_dec.shape == (1, 1):
        np.testing.assert_allclose(u_dec[0, 0], 1.0, rtol=1e-06, atol=1e-07)
    else:
        _assert_unitary_close_s5(u, u_dec)
