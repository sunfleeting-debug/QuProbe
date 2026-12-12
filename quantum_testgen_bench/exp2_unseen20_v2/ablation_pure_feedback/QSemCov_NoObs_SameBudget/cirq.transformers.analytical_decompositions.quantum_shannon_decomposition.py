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

def _random_unitary_s2(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_unitary(ops_list, qubits):
    c = cirq.Circuit(ops_list)
    return cirq.unitary(c)

def test_qsc_noobs_r1_nth_gray_exact_values_s2_1():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e
    for n in range(15):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert bin(diff).count('1') == 1

def test_qsc_noobs_r1_single_qubit_decomposition_complex_phase_s2_2():
    q = cirq.LineQubit(0)
    U = _random_unitary_s2(2, seed=42)
    ops_list = list(_single_qubit_decomposition(q, U))
    U_rec = _circuit_unitary(ops_list, [q])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_single_qubit_decomposition_identity_s2_3():
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, np.eye(2, dtype=complex)))
    U_rec = _circuit_unitary(ops_list, [q]) if ops_list else np.eye(2, dtype=complex)
    np.testing.assert_allclose(U_rec, np.eye(2, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_single_qubit_decomposition_zero_diagonal_s2_4():
    q = cirq.LineQubit(0)
    U = np.array([[0, 1j], [1j, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    U_rec = _circuit_unitary(ops_list, [q])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_global_phase_difference_exact_s2_5():
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_unitary_s2(4, seed=7)
    phase = 0.37
    ops_list = [cirq.MatrixGate(U * np.exp(1j * phase)).on(q0, q1)]
    diff = _global_phase_difference(U, ops_list)
    expected = np.angle(U[0, 0]) - np.angle((U * np.exp(1j * phase))[0, 0])
    np.testing.assert_allclose(diff, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_global_phase_difference_zero_s2_6():
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_unitary_s2(4, seed=11)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    diff = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(diff, 0.0, atol=1e-07)

def test_qsc_noobs_r1_msb_demuxer_reconstruction_s2_7():
    qubits = cirq.LineQubit.range(3)
    u1 = _random_unitary_s2(4, seed=1)
    u2 = _random_unitary_s2(4, seed=2)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    U_rec = _circuit_unitary(ops_list, qubits)
    target = np.block([[u1, np.zeros((4, 4), dtype=complex)], [np.zeros((4, 4), dtype=complex), u2]])
    overlap = np.trace(target.conj().T @ U_rec) / 8
    np.testing.assert_allclose(np.abs(overlap), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_msb_demuxer_hermitian_case_s2_8():
    qubits = cirq.LineQubit.range(3)
    u2 = _random_unitary_s2(4, seed=3)
    u1 = u2
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    U_rec = _circuit_unitary(ops_list, qubits)
    target = np.block([[u1, np.zeros((4, 4), dtype=complex)], [np.zeros((4, 4), dtype=complex), u2]])
    overlap = np.trace(target.conj().T @ U_rec) / 8
    np.testing.assert_allclose(np.abs(overlap), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_recursive_decomposition_4x4_s2_9():
    qubits = cirq.LineQubit.range(2)
    U = _random_unitary_s2(4, seed=5)
    ops_list = list(_recursive_decomposition(qubits, U))
    U_rec = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_recursive_decomposition_8x8_s2_10():
    qubits = cirq.LineQubit.range(3)
    U = _random_unitary_s2(8, seed=6)
    ops_list = list(_recursive_decomposition(qubits, U))
    U_rec = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_recursive_decomposition_invalid_shape_s2_11():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, np.eye(3, dtype=complex)))

def test_qsc_noobs_r1_recursive_decomposition_too_small_s2_12():
    qubits = cirq.LineQubit.range(1)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, np.eye(2, dtype=complex)))

def test_qsc_noobs_r1_qsd_2qubit_complex_s2_13():
    qubits = cirq.LineQubit.range(2)
    U = _random_unitary_s2(4, seed=13)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    U_rec = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qsd_3qubit_complex_s2_14():
    qubits = cirq.LineQubit.range(3)
    U = _random_unitary_s2(8, seed=17)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    U_rec = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qsd_1qubit_s2_15():
    qubits = cirq.LineQubit.range(1)
    U = _random_unitary_s2(2, seed=19)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    U_rec = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qsd_non_unitary_raises_s2_16():
    qubits = cirq.LineQubit.range(2)
    U = np.eye(4, dtype=complex) * 2.0
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, U))

def test_qsc_noobs_r1_qsd_invalid_shape_raises_s2_17():
    qubits = cirq.LineQubit.range(2)
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, U))

def test_qsc_noobs_r1_qsd_global_phase_preserved_s2_18():
    qubits = cirq.LineQubit.range(2)
    U = _random_unitary_s2(4, seed=23)
    phase = np.exp(1j * 0.73)
    ops_list = list(quantum_shannon_decomposition(qubits, phase * U))
    U_rec = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(U_rec, phase * U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qsd_adjoint_roundtrip_s2_19():
    qubits = cirq.LineQubit.range(2)
    U = _random_unitary_s2(4, seed=31)
    ops_fwd = list(quantum_shannon_decomposition(qubits, U))
    ops_inv = list(quantum_shannon_decomposition(qubits, U.conj().T))
    U_fwd = _circuit_unitary(ops_fwd, qubits)
    U_inv = _circuit_unitary(ops_inv, qubits)
    np.testing.assert_allclose(U_inv, U_fwd.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_inv @ U_fwd, np.eye(4, dtype=complex), rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s3(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_unitary_s3(ops_list, qubits):
    c = cirq.Circuit(ops_list)
    return cirq.unitary(c)

def _multiplexed_expected_ry(n_qubits, angles):
    """Multiplexed RY with target = qubits[0] (LSB); block k at rows/cols {k, k+half}."""
    d = 2 ** n_qubits
    half = d // 2
    expected = np.zeros((d, d), dtype=complex)
    for k in range(half):
        block = cirq.unitary(cirq.ry(angles[k]))
        expected[k, k] = block[0, 0]
        expected[k, k + half] = block[0, 1]
        expected[k + half, k] = block[1, 0]
        expected[k + half, k + half] = block[1, 1]
    return expected

def test_qsc_noobs_r1_two_qubit_gate_attrs_s3_1():
    U = _random_unitary_s3(4, seed=29)
    g = _TwoQubitGate(location=3, matrix=U)
    assert g.location == 3
    np.testing.assert_allclose(g.matrix, U, rtol=1e-06, atol=1e-07)
    g2 = _TwoQubitGate(location=3, matrix=U)
    assert g.location == g2.location
    np.testing.assert_allclose(g.matrix, g2.matrix, rtol=1e-06, atol=1e-07)
    g3 = _TwoQubitGate(location=4, matrix=U)
    assert g.location != g3.location

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _circuit_unitary_s4(ops_list, qubits):
    """Build unitary from a list of operations on given qubits."""
    qset = list(qubits)
    circuit = cirq.Circuit(ops_list)
    return circuit.unitary(qubit_order=qset)

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def _random_unitary_s4(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_nth_gray_exact_values_s4_1():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e
    for n in range(31):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert bin(diff).count('1') == 1

def test_qsc_noobs_r2_single_qubit_decomposition_roundtrip_s4_2():
    q = cirq.LineQubit(0)
    for seed in [1, 2, 3, 7, 11]:
        U = _random_unitary_s4(2, seed)
        ops_list = list(_single_qubit_decomposition(q, U))
        U_rec = _circuit_unitary_s4(ops_list, [q])
        np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_decomposition_identity_s4_3():
    q = cirq.LineQubit(0)
    U = np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    U_rec = _circuit_unitary_s4(ops_list, [q]) if ops_list else np.eye(2, dtype=complex)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_decomposition_zero_00_entry_s4_4():
    q = cirq.LineQubit(0)
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    U_rec = _circuit_unitary_s4(ops_list, [q])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_decomposition_global_phase_only_s4_5():
    q = cirq.LineQubit(0)
    theta = 0.37
    U = np.exp(1j * theta) * np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    U_rec = _circuit_unitary_s4(ops_list, [q]) if ops_list else np.eye(2, dtype=complex)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_global_phase_difference_exact_s4_6():
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 42)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    phase = _global_phase_difference(U, ops_list)
    assert abs(phase) < 1e-06

def test_qsc_noobs_r2_global_phase_difference_known_phase_s4_7():
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 5)
    theta = 0.73
    U_phased = np.exp(1j * theta) * U
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    phase = _global_phase_difference(U_phased, ops_list)
    diff = (phase - theta) % (2 * np.pi)
    assert min(diff, 2 * np.pi - diff) < 1e-06

def test_qsc_noobs_r2_recursive_decomposition_4x4_s4_8():
    q0, q1 = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 13)
    ops_list = list(_recursive_decomposition([q0, q1], U))
    U_rec = _circuit_unitary_s4(ops_list, [q0, q1])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_recursive_decomposition_8x8_s4_9():
    qs = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, 17)
    ops_list = list(_recursive_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_recursive_decomposition_size_2_raises_s4_10():
    q0 = cirq.LineQubit(0)
    U = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition([q0], U))

def test_qsc_noobs_r2_recursive_decomposition_non_power_of_2_raises_s4_11():
    qs = cirq.LineQubit.range(2)
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qs, U))

def test_qsc_noobs_r2_msb_demuxer_3_qubits_s4_12():
    qs = cirq.LineQubit.range(3)
    U1 = _random_unitary_s4(4, 41)
    U2 = _random_unitary_s4(4, 42)
    ops_list = list(_msb_demuxer(qs, U1, U2))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = U1
    expected[4:, 4:] = U2
    np.testing.assert_allclose(U_rec, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_1_qubit_s4_13():
    q = cirq.LineQubit(0)
    U = _random_unitary_s4(2, 101)
    ops_list = list(quantum_shannon_decomposition([q], U))
    U_rec = _circuit_unitary_s4(ops_list, [q])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_s4_14():
    qs = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 102)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_3_qubit_s4_15():
    qs = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, 103)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_non_unitary_raises_s4_16():
    qs = cirq.LineQubit.range(2)
    U = np.ones((4, 4), dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qs, U))

def test_qsc_noobs_r2_qsd_non_power_of_2_raises_s4_17():
    qs = cirq.LineQubit.range(2)
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qs, U))

def test_qsc_noobs_r2_qsd_phase_preserved_s4_18():
    qs = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 104)
    theta = 0.5
    U_phased = np.exp(1j * theta) * U
    ops_list = list(quantum_shannon_decomposition(qs, U_phased))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U_phased, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_entangled_input_s4_19():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_identity_s4_20():
    qs = cirq.LineQubit.range(2)
    U = np.eye(4, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs) if ops_list else np.eye(4, dtype=complex)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_cnot_s4_21():
    qs = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.CNOT)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_swap_asymmetry_s4_22():
    qs = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 105)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U_swapped = SWAP @ U @ SWAP
    assert not np.allclose(U, U_swapped, atol=0.001)

def test_qsc_noobs_r2_qsd_action_on_plus_state_s4_23():
    qs = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 106)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    plus = np.ones(4, dtype=complex) / 2
    np.testing.assert_allclose(U_rec @ plus, U @ plus, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_action_on_plusi_state_s4_24():
    qs = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 107)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    plusi = np.array([1, 1j, 1, 1j], dtype=complex) / 2
    np.testing.assert_allclose(U_rec @ plusi, U @ plusi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_vs_recursive_consistency_s4_25():
    qs = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 300)
    ops_qsd = list(quantum_shannon_decomposition(qs, U))
    ops_rec = list(_recursive_decomposition(qs, U))
    U_qsd = _circuit_unitary_s4(ops_qsd, qs)
    U_rec = _circuit_unitary_s4(ops_rec, qs)
    np.testing.assert_allclose(U_qsd, U_rec, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_adjoint_roundtrip_s4_26():
    qs = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, 301)
    ops_fwd = list(quantum_shannon_decomposition(qs, U))
    ops_inv = list(quantum_shannon_decomposition(qs, U.conj().T))
    U_fwd = _circuit_unitary_s4(ops_fwd, qs)
    U_inv = _circuit_unitary_s4(ops_inv, qs)
    np.testing.assert_allclose(U_fwd @ U_inv, np.eye(4, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_3_qubit_phase_preserved_s4_27():
    qs = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, 302)
    theta = 1.23
    U_phased = np.exp(1j * theta) * U
    ops_list = list(quantum_shannon_decomposition(qs, U_phased))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U_phased, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_3_qubit_asymmetric_s4_28():
    qs = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, 500)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_1_qubit_global_phase_s4_29():
    q = cirq.LineQubit(0)
    theta = 0.9
    U = np.exp(1j * theta) * np.eye(2, dtype=complex)
    ops_list = list(quantum_shannon_decomposition([q], U))
    U_rec = _circuit_unitary_s4(ops_list, [q]) if ops_list else np.eye(2, dtype=complex)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_1_qubit_phase_gate_s4_30():
    q = cirq.LineQubit(0)
    U = cirq.unitary(cirq.T)
    ops_list = list(quantum_shannon_decomposition([q], U))
    U_rec = _circuit_unitary_s4(ops_list, [q])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_cz_s4_31():
    qs = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.CZ)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_swap_s4_32():
    qs = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.SWAP)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_iswap_s4_33():
    qs = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.ISWAP)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_s4_34():
    qs = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ry(0.37).on(qs[0]), cirq.rz(0.73).on(qs[1]), cirq.CNOT(qs[0], qs[1]), cirq.ry(0.51).on(qs[1]), cirq.CZ(qs[0], qs[1])])
    U = circuit.unitary(qubit_order=qs)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_3_qubit_phase_rich_s4_35():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.ry(0.37).on(qs[0]), cirq.rz(0.73).on(qs[1]), cirq.CNOT(qs[0], qs[1]), cirq.ry(0.51).on(qs[2]), cirq.CZ(qs[1], qs[2]), cirq.CNOT(qs[0], qs[2])])
    U = circuit.unitary(qubit_order=qs)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_xy_pauli_s4_36():
    qs = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.X(qs[0]) * cirq.Y(qs[1]))
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_xyx_pauli_s4_37():
    qs = cirq.LineQubit.range(3)
    U = cirq.unitary(cirq.X(qs[0]) * cirq.Y(qs[1]) * cirq.X(qs[2]))
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_even_y_pauli_s4_38():
    qs = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.Y(qs[0]) * cirq.Y(qs[1]))
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_complex_phase_state_s4_39():
    qs = cirq.LineQubit.range(2)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    U = np.eye(4, dtype=complex)
    U[:2, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_3_qubit_complex_phase_s4_40():
    qs = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, 600)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_s4_41():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_2_s4_42():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_3_s4_43():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_4_s4_44():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_5_s4_45():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_6_s4_46():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_7_s4_47():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_8_s4_48():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_9_s4_49():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_10_s4_50():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_11_s4_51():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_12_s4_52():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_13_s4_53():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_14_s4_54():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_15_s4_55():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_16_s4_56():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_17_s4_57():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_18_s4_58():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_19_s4_59():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2_qubit_phase_rich_entangled_20_s4_60():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    U = np.eye(4, dtype=complex)
    U[:, 0] = psi
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s4(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _circuit_unitary_s5(ops_list, qubits):
    qset = list(qubits)
    circuit = cirq.Circuit(ops_list)
    return circuit.unitary(qubit_order=qset)

def _hs_overlap_s5(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def _random_unitary_s5(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_msb_demuxer_hermitian_path_s5_1():
    qs = cirq.LineQubit.range(3)
    U1 = _random_unitary_s5(4, 21)
    U2 = U1.copy()
    ops_list = list(_msb_demuxer(qs, U1, U2))
    U_rec = _circuit_unitary_s5(ops_list, qs)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = U1
    expected[4:, 4:] = U2
    np.testing.assert_allclose(_hs_overlap_s5(U_rec, expected), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_msb_demuxer_non_hermitian_path_s5_2():
    qs = cirq.LineQubit.range(3)
    U1 = _random_unitary_s5(4, 31)
    U2 = _random_unitary_s5(4, 32)
    ops_list = list(_msb_demuxer(qs, U1, U2))
    U_rec = _circuit_unitary_s5(ops_list, qs)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = U1
    expected[4:, 4:] = U2
    np.testing.assert_allclose(_hs_overlap_s5(U_rec, expected), 1.0, rtol=1e-06, atol=1e-07)
