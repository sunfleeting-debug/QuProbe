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

def _rand_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_unitary(ops_list, qubits):
    c = cirq.Circuit(ops_list)
    return cirq.unitary(c)

def test_fceg_r1_nth_gray_exact_values_s2_1():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e
    vals = {_nth_gray(n) for n in range(16)}
    assert vals == set(range(16))

def test_fceg_r1_single_qubit_decomposition_phase_invariant_s2_2():
    q = cirq.LineQubit(0)
    U = _rand_unitary(2, seed=42)
    ops_list = list(_single_qubit_decomposition(q, U))
    U_rec = _circuit_unitary(ops_list, [q])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_single_qubit_decomposition_offdiag_zero_s2_3():
    q = cirq.LineQubit(0)
    U = np.array([[0, 1j], [1j, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    U_rec = _circuit_unitary(ops_list, [q])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_global_phase_difference_exact_s2_4():
    q0, q1 = cirq.LineQubit.range(2)
    U = _rand_unitary(4, seed=7)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    diff = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(diff, 0.0, atol=1e-09)
    phase = 0.37
    U2 = U * np.exp(1j * phase)
    diff2 = _global_phase_difference(U2, ops_list)
    np.testing.assert_allclose(np.exp(1j * diff2), np.exp(1j * phase), atol=1e-09)

def test_fceg_r1_recursive_decomposition_4x4_s2_5():
    q0, q1 = cirq.LineQubit.range(2)
    U = _rand_unitary(4, seed=11)
    ops_list = list(_recursive_decomposition([q0, q1], U))
    U_rec = _circuit_unitary(ops_list, [q0, q1])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_recursive_decomposition_8x8_s2_6():
    qs = cirq.LineQubit.range(3)
    U = _rand_unitary(8, seed=13)
    ops_list = list(_recursive_decomposition(qs, U))
    U_rec = _circuit_unitary(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_msb_demuxer_reconstruction_s2_7():
    qs = cirq.LineQubit.range(3)
    u1 = _rand_unitary(4, seed=21)
    u2 = _rand_unitary(4, seed=22)
    ops_list = list(_msb_demuxer(qs, u1, u2))
    U_rec = _circuit_unitary(ops_list, qs)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    np.testing.assert_allclose(U_rec, expected, rtol=1e-06, atol=1e-07)

def test_fceg_r1_quantum_shannon_decomposition_2q_s2_8():
    q0, q1 = cirq.LineQubit.range(2)
    U = _rand_unitary(4, seed=31)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    U_rec = _circuit_unitary(ops_list, [q0, q1])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_quantum_shannon_decomposition_3q_s2_9():
    qs = cirq.LineQubit.range(3)
    U = _rand_unitary(8, seed=33)
    ops_list = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary(ops_list, qs)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_quantum_shannon_decomposition_1q_s2_10():
    q = cirq.LineQubit(0)
    U = _rand_unitary(2, seed=41)
    ops_list = list(quantum_shannon_decomposition([q], U))
    U_rec = _circuit_unitary(ops_list, [q])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_quantum_shannon_decomposition_non_unitary_raises_s2_11():
    q0, q1 = cirq.LineQubit.range(2)
    bad = np.eye(4, dtype=complex) * 2.0
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition([q0, q1], bad))

def test_fceg_r1_quantum_shannon_decomposition_bad_shape_raises_s2_12():
    qs = cirq.LineQubit.range(2)
    bad = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qs, bad))

def test_fceg_r1_recursive_decomposition_bad_shape_raises_s2_13():
    qs = cirq.LineQubit.range(2)
    bad = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qs, bad))

def test_fceg_r1_recursive_decomposition_too_small_raises_s2_14():
    q = cirq.LineQubit(0)
    bad = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition([q], bad))

def test_fceg_r1_msb_demuxer_missing_arg_raises_s2_15():
    qs = cirq.LineQubit.range(2)
    u1 = _rand_unitary(4, seed=51)
    with pytest.raises(TypeError):
        list(_msb_demuxer(qs, u1))

def test_fceg_r1_two_qubit_gate_attrs_s2_16():
    m = _rand_unitary(4, seed=61)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    np.testing.assert_allclose(g.matrix, m, rtol=1e-12, atol=1e-12)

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

def _circuit_unitary_s3(ops):
    qs = sorted({q for op in ops for q in op.qubits})
    if not qs:
        return np.eye(1, dtype=complex)
    return cirq.Circuit(ops).unitary(qubit_order=qs)

def test_fceg_r2_nth_gray_boundaries_s3_1():
    assert _nth_gray(0) == 0
    assert _nth_gray(1) == 1
    assert _nth_gray(2) == 3
    assert _nth_gray(3) == 2
    assert _nth_gray(4) == 6
    assert _nth_gray(7) == 4
    for n in range(16):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert bin(diff).count('1') == 1

def test_fceg_r2_single_qubit_decomposition_roundtrip_s3_2():
    U = _random_unitary_s3(2, seed=42)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, U))
    U_rec = _circuit_unitary_s3(ops)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r2_single_qubit_decomposition_phase_boundary_s3_3():
    U = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, U))
    U_rec = _circuit_unitary_s3(ops)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r2_global_phase_difference_exact_s3_4():
    U = _random_unitary_s3(4, seed=7)
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    ops = [cirq.MatrixGate(U).on(q0, q1)]
    diff = _global_phase_difference(U, ops)
    assert abs(diff) < 1e-06
    phase = 0.37
    U2 = np.exp(1j * phase) * U
    diff2 = _global_phase_difference(U2, ops)
    assert abs((diff2 - phase + np.pi) % (2 * np.pi) - np.pi) < 1e-06

def test_fceg_r2_recursive_decomposition_4x4_roundtrip_s3_5():
    U = _random_unitary_s3(4, seed=11)
    qs = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops = list(_recursive_decomposition(qs, U))
    U_rec = _circuit_unitary_s3(ops)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r2_recursive_decomposition_invalid_size_s3_6():
    qs = [cirq.LineQubit(0)]
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition(qs, np.eye(2, dtype=complex)))
    qs2 = [cirq.LineQubit(0), cirq.LineQubit(1)]
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qs2, np.eye(3, dtype=complex)))

def test_fceg_r2_quantum_shannon_decomposition_roundtrip_s3_7():
    U = _random_unitary_s3(4, seed=17)
    qs = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops = list(quantum_shannon_decomposition(qs, U))
    U_rec = _circuit_unitary_s3(ops)
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_fceg_r2_quantum_shannon_decomposition_invalid_inputs_s3_8():
    qs = [cirq.LineQubit(0), cirq.LineQubit(1)]
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qs, np.ones((4, 4), dtype=complex)))
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qs, np.eye(3, dtype=complex)))

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s4(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_unitary_s4(ops):
    qs = sorted({q for op in ops for q in op.qubits})
    if not qs:
        return np.eye(1, dtype=complex)
    return cirq.Circuit(ops).unitary(qubit_order=qs)

def test_fceg_r2_msb_demuxer_roundtrip_s4_1():
    u1 = _random_unitary_s4(4, seed=3)
    u2 = _random_unitary_s4(4, seed=5)
    qs = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops = list(_msb_demuxer(qs, u1, u2))
    U_rec = _circuit_unitary_s4(ops)
    expected = np.block([[u1, np.zeros((4, 4), dtype=complex)], [np.zeros((4, 4), dtype=complex), u2]])
    overlap = abs(np.trace(expected.conj().T @ U_rec)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
