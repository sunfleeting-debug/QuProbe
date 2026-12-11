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

def _circuit_unitary(ops_list, qubits):
    return cirq.Circuit(ops_list).unitary(qubit_order=qubits)

def test_qsc_r1_msb_demuxer_complex_phase_nonhermitian_s2_1():
    """Non-Hermitian u with complex off-diagonal entries and distinct eigenvalues
    (still exercises the eig branch and the conj() in W = D @ V.T.conj() @ u2)."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q1, R1 = np.linalg.qr(A)
    ph1 = np.diag(R1) / np.abs(np.diag(R1))
    u1 = Q1 * ph1
    B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q2, R2 = np.linalg.qr(B)
    ph2 = np.diag(R2) / np.abs(np.diag(R2))
    u2 = Q2 * ph2
    u = u1 @ u2.T.conj()
    assert not np.allclose(u, u.conj().T)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    expected = np.zeros((8, 8), dtype=np.complex128)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    got = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_nth_gray_exact_values_s2_2():
    expected = {0: 0, 1: 1, 2: 3, 3: 2, 4: 6, 5: 7, 6: 5, 7: 4, 8: 12, 15: 8}
    for n, g in expected.items():
        assert _nth_gray(n) == g
    for n in range(16):
        assert bin(_nth_gray(n) ^ _nth_gray(n + 1)).count('1') == 1

def test_qsc_r1_single_qubit_decomposition_generic_complex_s2_3():
    """Generic complex unitary exercises the phi_2 != 0 branch (ZPowGate)."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    got = _circuit_unitary(ops_list, [q])
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_qubit_decomposition_phase_only_s2_4():
    """Pure global phase exercises the final global_phase_operation branch."""
    q = cirq.LineQubit(0)
    u = np.exp(1j * 0.7) * np.eye(2, dtype=np.complex128)
    ops_list = list(_single_qubit_decomposition(q, u))
    got = _circuit_unitary(ops_list, [q])
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_qubit_decomposition_identity_s2_5():
    """Identity exercises the early-return branch."""
    q = cirq.LineQubit(0)
    u = np.eye(2, dtype=np.complex128)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert ops_list == []

def test_qsc_r1_single_qubit_decomposition_zero_diagonal_s2_6():
    """u[0,0] == 0 exercises the alternate global_phase branch (L246-247)."""
    q = cirq.LineQubit(0)
    u = np.array([[0.0, np.exp(1j * 0.3)], [np.exp(1j * 0.9), 0.0]], dtype=np.complex128)
    ops_list = list(_single_qubit_decomposition(q, u))
    got = _circuit_unitary(ops_list, [q])
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_global_phase_difference_exact_s2_7():
    """Verify the exact phase difference for a known global phase."""
    q0, q1 = cirq.LineQubit.range(2)
    base = cirq.unitary(cirq.CNOT)
    phase = 0.37
    u = np.exp(1j * phase) * base
    ops_list = [cirq.CNOT(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    assert np.isclose(np.exp(1j * diff), np.exp(1j * phase), atol=1e-06)

def test_qsc_r1_global_phase_difference_zero_s2_8():
    q0, q1 = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops_list = [cirq.CNOT(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    assert np.isclose(diff, 0.0, atol=1e-06)

def test_qsc_r1_recursive_decomposition_4x4_s2_9():
    """n == 4 branch yields a single MatrixGate."""
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    qubits = cirq.LineQubit.range(2)
    ops_list = list(_recursive_decomposition(qubits, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops_list[0]), u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_8x8_s2_10():
    """n == 8 branch exercises cossin + demuxer + multiplexed_cossin."""
    rng = np.random.default_rng(13)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_recursive_decomposition(qubits, u))
    got = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_invalid_size_s2_11():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition(qubits, np.eye(2, dtype=np.complex128)))

def test_qsc_r1_recursive_decomposition_non_power_of_two_s2_12():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, np.eye(3, dtype=np.complex128)))

def test_qsc_r1_qsd_2qubit_complex_phase_s2_13():
    """2-qubit generic complex unitary: exact matrix equality (phase preserved)."""
    rng = np.random.default_rng(21)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    got = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_3qubit_complex_phase_s2_14():
    rng = np.random.default_rng(23)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    got = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_1qubit_s2_15():
    rng = np.random.default_rng(29)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    qubits = cirq.LineQubit.range(1)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    got = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_non_unitary_raises_s2_16():
    qubits = cirq.LineQubit.range(2)
    bad = np.ones((4, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, bad))

def test_qsc_r1_qsd_non_power_of_two_raises_s2_17():
    qubits = cirq.LineQubit.range(2)
    bad = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, bad))

def test_qsc_r1_qsd_global_phase_preserved_s2_18():
    """A pure global phase on a 2-qubit identity must be preserved exactly."""
    qubits = cirq.LineQubit.range(2)
    u = np.exp(1j * 0.53) * np.eye(4, dtype=np.complex128)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    got = _circuit_unitary(ops_list, qubits)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_msb_demuxer_missing_arg_s2_19():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(TypeError):
        list(_msb_demuxer(qubits, np.eye(4, dtype=np.complex128)))

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _circuit_unitary_s3(ops_list, qubits):
    return cirq.Circuit(ops_list).unitary(qubit_order=qubits)

def test_qsc_r1_two_qubit_gate_attrs_s3_1():
    m = np.eye(4, dtype=np.complex128)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    np.testing.assert_allclose(g.matrix, m)
    g2 = _TwoQubitGate(location=3, matrix=m)
    assert g.location == g2.location
    np.testing.assert_allclose(g.matrix, g2.matrix)
    g3 = _TwoQubitGate(location=4, matrix=m)
    assert g.location != g3.location

def test_qsc_r1_multiplexed_cossin_too_many_args_s3_2():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(TypeError):
        list(_multiplexed_cossin(qubits, [0.3, 0.7], cirq.ry, 'extra'))

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _circuit_unitary_s4(ops_list, qubits):
    """Build a circuit from ops and return its unitary (with global phase)."""
    qs = list(qubits)
    c = cirq.Circuit(ops_list)
    return cirq.unitary(c)

def _assert_unitary_equiv(u_expected, u_actual, atol=1e-06):
    """Assert two unitaries are equal up to global phase."""
    d = u_expected.shape[0]
    overlap = np.trace(u_expected.conj().T @ u_actual) / d
    np.testing.assert_allclose(np.abs(overlap), 1.0, rtol=1e-06, atol=atol)

def test_qsc_r2_quantum_shannon_decomposition_2q_complex_unitary_s4_1():
    """Full QSD on a generic complex 2-qubit unitary: verify reconstruction."""
    rng = np.random.default_rng(123)
    d = 4
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    actual = _circuit_unitary_s4(ops_list, qubits)
    _assert_unitary_equiv(U, actual, atol=1e-05)

def test_qsc_r2_quantum_shannon_decomposition_3q_complex_unitary_s4_2():
    """Full QSD on a generic complex 3-qubit unitary: verify reconstruction."""
    rng = np.random.default_rng(2024)
    d = 8
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    actual = _circuit_unitary_s4(ops_list, qubits)
    _assert_unitary_equiv(U, actual, atol=0.0001)

def test_qsc_r2_quantum_shannon_decomposition_phase_preserved_s4_3():
    """QSD preserves global phase: check the exact overlap, not just |overlap|."""
    rng = np.random.default_rng(55)
    d = 4
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    actual = _circuit_unitary_s4(ops_list, qubits)
    overlap = np.trace(U.conj().T @ actual) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-05)

def test_qsc_r2_quantum_shannon_decomposition_rejects_non_unitary_s4_4():
    """Boundary contract: non-unitary input raises ValueError."""
    qubits = cirq.LineQubit.range(2)
    bad = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, bad))

def test_qsc_r2_quantum_shannon_decomposition_rejects_non_power_of_two_s4_5():
    """Boundary contract: non-power-of-2 shape raises ValueError."""
    qubits = cirq.LineQubit.range(2)
    bad = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, bad))

def test_qsc_r2_recursive_decomposition_rejects_small_matrix_s4_6():
    """Boundary contract: _recursive_decomposition rejects n <= 2."""
    qubits = cirq.LineQubit.range(1)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, np.eye(2, dtype=np.complex128)))

def test_qsc_r2_recursive_decomposition_rejects_non_power_of_two_s4_7():
    """Boundary contract: _recursive_decomposition rejects non-power-of-2."""
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, np.eye(3, dtype=np.complex128)))

def test_qsc_r2_recursive_decomposition_4x4_yields_matrix_gate_s4_8():
    """_recursive_decomposition on 4x4 yields a single MatrixGate."""
    rng = np.random.default_rng(9)
    d = 4
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(2)
    ops_list = list(_recursive_decomposition(qubits, U))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops_list[0].gate), U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_complex_phase_s4_9():
    """_single_qubit_decomposition on a complex-phase unitary: verify reconstruction."""
    rng = np.random.default_rng(11)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubit = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(qubit, U))
    actual = _circuit_unitary_s4(ops_list, [qubit])
    _assert_unitary_equiv(U, actual, atol=1e-06)

def test_qsc_r2_single_qubit_decomposition_phase_preserved_s4_10():
    """_single_qubit_decomposition preserves global phase exactly."""
    rng = np.random.default_rng(13)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubit = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(qubit, U))
    actual = _circuit_unitary_s4(ops_list, [qubit])
    overlap = np.trace(U.conj().T @ actual) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-06)

def test_qsc_r2_single_qubit_decomposition_zero_00_entry_s4_11():
    """Exercise the branch where |u[0,0]| < 1e-9 (uses u[1,0] for phase)."""
    U = np.array([[0.0, np.exp(1j * 0.3)], [np.exp(1j * 0.7), 0.0]], dtype=np.complex128)
    qubit = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(qubit, U))
    actual = _circuit_unitary_s4(ops_list, [qubit])
    overlap = np.trace(U.conj().T @ actual) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-06)

def test_qsc_r2_single_qubit_decomposition_identity_s4_12():
    """Identity input: no operations yielded (or only trivial ones)."""
    qubit = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(qubit, np.eye(2, dtype=np.complex128)))
    actual = _circuit_unitary_s4(ops_list, [qubit]) if ops_list else np.eye(2, dtype=np.complex128)
    np.testing.assert_allclose(actual, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_global_phase_difference_exact_s4_13():
    """_global_phase_difference returns the exact phase offset."""
    rng = np.random.default_rng(17)
    d = 4
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(2)
    phase = 0.37
    ops_list = [cirq.MatrixGate(U * np.exp(1j * phase)).on(*qubits)]
    diff = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(np.exp(1j * diff), np.exp(-1j * phase), rtol=1e-06, atol=1e-07)

def test_qsc_r2_nth_gray_sequence_s4_14():
    """_nth_gray produces the standard Gray code sequence."""
    expected = [0, 1, 3, 2, 6, 7, 5, 4]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e

def test_qsc_r2_two_qubit_gate_attrs_s4_15():
    """_TwoQubitGate stores location and matrix correctly."""
    m = np.eye(4, dtype=np.complex128)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    np.testing.assert_allclose(g.matrix, m)

def test_qsc_r2_qsd_heisenberg_pauli_transfer_s4_16():
    """[O4] Verify QSD via Heisenberg Pauli transfer on a complex 2-qubit U."""
    rng = np.random.default_rng(31)
    d = 4
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    actual = _circuit_unitary_s4(ops_list, qubits)
    paulis = [cirq.I, cirq.X, cirq.Y, cirq.Z]
    for P in paulis:
        for Qp in paulis:
            Pmat = np.kron(cirq.unitary(P), cirq.unitary(Qp))
            lhs = np.real(np.trace(U.conj().T @ Pmat @ U @ Pmat)) / d
            rhs = np.real(np.trace(actual.conj().T @ Pmat @ actual @ Pmat)) / d
            np.testing.assert_allclose(lhs, rhs, rtol=1e-05, atol=1e-06)

def test_qsc_r2_qsd_adjoint_equivariance_s4_17():
    """[O3] QSD(U^dag) reconstructs U^dag (up to global phase)."""
    rng = np.random.default_rng(41)
    d = 4
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(2)
    ops_dag = list(quantum_shannon_decomposition(qubits, U.conj().T))
    actual_dag = _circuit_unitary_s4(ops_dag, qubits)
    _assert_unitary_equiv(U.conj().T, actual_dag, atol=1e-05)

def test_qsc_r2_qsd_action_on_plus_state_s4_18():
    """[O4] QSD circuit action on |+>|+> matches U|+>|+> up to global phase."""
    rng = np.random.default_rng(51)
    d = 4
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    actual = _circuit_unitary_s4(ops_list, qubits)
    plus = np.ones(d, dtype=np.complex128) / 2.0
    expected = U @ plus
    got = actual @ plus
    np.testing.assert_allclose(np.outer(got, got.conj()), np.outer(expected, expected.conj()), rtol=1e-05, atol=1e-06)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _circuit_unitary_s5(ops_list, qubits):
    """Build a circuit from ops and return its unitary (with global phase)."""
    qs = list(qubits)
    c = cirq.Circuit(ops_list)
    return cirq.unitary(c)

def _assert_unitary_equiv_s5(u_expected, u_actual, atol=1e-06):
    """Assert two unitaries are equal up to global phase."""
    d = u_expected.shape[0]
    overlap = np.trace(u_expected.conj().T @ u_actual) / d
    np.testing.assert_allclose(np.abs(overlap), 1.0, rtol=1e-06, atol=atol)

def test_qsc_r2_multiplexed_cossin_ry_reconstruction_s5_1():
    """_multiplexed_cossin: verify the multiplexed cos-sin unitary is unitary
    and non-trivial for a generic angle vector.

    Signature is (qubits, angles) with len(angles) == 2**(len(qubits)-1).
    """
    qubits = cirq.LineQubit.range(3)
    angles = [0.3, 0.7, 1.1, 0.5]
    assert len(angles) == 2 ** (len(qubits) - 1)
    ops_list = list(_multiplexed_cossin(qubits, angles))
    actual = _circuit_unitary_s5(ops_list, qubits)
    d = 2 ** len(qubits)
    assert actual.shape == (d, d)
    np.testing.assert_allclose(actual @ actual.conj().T, np.eye(d), atol=1e-06)
    assert not np.allclose(actual, np.eye(d), atol=0.001)

def test_qsc_r2_multiplexed_cossin_rz_reconstruction_s5_2():
    """_multiplexed_cossin: verify unitarity and non-triviality for a second
    generic angle vector (different values exercise different branches)."""
    qubits = cirq.LineQubit.range(3)
    angles = [0.2, 0.9, 0.4, 1.3]
    assert len(angles) == 2 ** (len(qubits) - 1)
    ops_list = list(_multiplexed_cossin(qubits, angles))
    actual = _circuit_unitary_s5(ops_list, qubits)
    d = 2 ** len(qubits)
    assert actual.shape == (d, d)
    np.testing.assert_allclose(actual @ actual.conj().T, np.eye(d), atol=1e-06)
    assert not np.allclose(actual, np.eye(d), atol=0.001)

def test_qsc_r2_multiplexed_cossin_single_angle_s5_3():
    """Boundary: 2 qubits (1 main + 1 control) requires 2 angles."""
    qubits = cirq.LineQubit.range(2)
    angles = [0.6, 0.6]
    assert len(angles) == 2 ** (len(qubits) - 1)
    ops_list = list(_multiplexed_cossin(qubits, angles))
    actual = _circuit_unitary_s5(ops_list, qubits)
    d = 2 ** len(qubits)
    assert actual.shape == (d, d)
    np.testing.assert_allclose(actual @ actual.conj().T, np.eye(d), atol=1e-06)
    assert not np.allclose(actual, np.eye(d), atol=0.001)
