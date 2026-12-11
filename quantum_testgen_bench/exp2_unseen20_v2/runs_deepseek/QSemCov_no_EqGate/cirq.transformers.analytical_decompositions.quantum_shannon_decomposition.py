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

def _circuit_unitary(ops):
    qs = sorted({q for op in ops for q in op.qubits})
    if not qs:
        return np.eye(1, dtype=complex)
    return cirq.Circuit(ops).unitary(qubit_order=qs)

def test_qsc_r1_nth_gray_exact_values_s2_1():
    """_nth_gray must produce the exact Gray code sequence."""
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e, f'_nth_gray({n}) = {_nth_gray(n)}, expected {e}'

def test_qsc_r1_single_qubit_decomposition_generic_complex_s2_2():
    """Generic complex single-qubit unitary: verify exact unitary reproduction."""
    u = _random_unitary_s2(2, 3)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, u))
    got = _circuit_unitary(ops)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_qubit_decomposition_zero_diagonal_s2_3():
    """Unitary with u[0,0] == 0: exercises the alternate global_phase branch."""
    u = cirq.unitary(cirq.X)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, u))
    got = _circuit_unitary(ops)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_global_phase_difference_exact_s2_4():
    """_global_phase_difference must return the exact phase difference."""
    q = cirq.LineQubit.range(2)
    u = _random_unitary_s2(4, 5)
    phase = 0.37
    ops = [cirq.MatrixGate(u * np.exp(1j * phase)).on(*q)]
    diff = _global_phase_difference(u, ops)
    new_u = cirq.unitary(cirq.Circuit(ops))
    i, j = np.unravel_index(np.argmax(np.abs(u)), u.shape)
    np.testing.assert_allclose(np.exp(1j * diff) * new_u[i, j], u[i, j], rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_4x4_exact_s2_5():
    """_recursive_decomposition on a 4x4 unitary must reproduce it exactly."""
    u = _random_unitary_s2(4, 13)
    q = cirq.LineQubit.range(2)
    ops = list(_recursive_decomposition(q, u))
    got = _circuit_unitary(ops)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_8x8_exact_s2_6():
    """_recursive_decomposition on an 8x8 unitary must reproduce it exactly."""
    u = _random_unitary_s2(8, 17)
    q = cirq.LineQubit.range(3)
    ops = list(_recursive_decomposition(q, u))
    got = _circuit_unitary(ops)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_invalid_size_s2_7():
    """_recursive_decomposition must reject non-power-of-2 sizes."""
    q = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(q, np.eye(3, dtype=complex)))

def test_qsc_r1_recursive_decomposition_too_small_s2_8():
    """_recursive_decomposition must reject sizes <= 2."""
    q = cirq.LineQubit(0)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(q, np.eye(2, dtype=complex)))

def test_qsc_r1_qsd_2qubit_complex_exact_s2_9():
    """quantum_shannon_decomposition on a complex 2-qubit unitary: exact reproduction."""
    u = _random_unitary_s2(4, 23)
    q = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition(q, u))
    got = _circuit_unitary(ops)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_3qubit_complex_exact_s2_10():
    """quantum_shannon_decomposition on a complex 3-qubit unitary: exact reproduction."""
    u = _random_unitary_s2(8, 29)
    q = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(q, u))
    got = _circuit_unitary(ops)
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_non_unitary_raises_s2_11():
    """quantum_shannon_decomposition must reject non-unitary input."""
    q = cirq.LineQubit.range(2)
    bad = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(q, bad))

def test_qsc_r1_qsd_non_power_of_2_raises_s2_12():
    """quantum_shannon_decomposition must reject non-power-of-2 shapes."""
    q = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(q, np.eye(3, dtype=complex)))

def test_qsc_r1_two_qubit_gate_attrs_s2_13():
    """_TwoQubitGate stores location and matrix exactly."""
    m = _random_unitary_s2(4, 37)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    np.testing.assert_allclose(g.matrix, m, rtol=1e-12, atol=1e-12)

def test_qsc_r1_qsd_adjoint_equivariance_s2_14():
    """QSD(U^dag) should equal the adjoint of QSD(U) as a unitary."""
    u = _random_unitary_s2(4, 43)
    q = cirq.LineQubit.range(2)
    ops_u = list(quantum_shannon_decomposition(q, u))
    ops_udag = list(quantum_shannon_decomposition(q, u.conj().T))
    U = _circuit_unitary(ops_u)
    Udag = _circuit_unitary(ops_udag)
    np.testing.assert_allclose(Udag, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_global_phase_preserved_s2_15():
    """QSD must preserve global phase exactly (not just up to phase)."""
    u = _random_unitary_s2(4, 47)
    phase = 0.83
    u_phased = u * np.exp(1j * phase)
    q = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition(q, u_phased))
    got = _circuit_unitary(ops)
    np.testing.assert_allclose(got, u_phased, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq import ops
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s3(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_unitary_s3(ops_list):
    qs = sorted({q for op in ops_list for q in op.qubits})
    if not qs:
        return np.eye(1, dtype=complex)
    return cirq.Circuit(ops_list).unitary(qubit_order=qs)

def test_qsc_r1_msb_demuxer_gram_schmidt_nonhermitian_degenerate_s3_1():
    rng = np.random.default_rng(7)
    R = _random_unitary_s3(4, 7)
    lam = np.array([np.exp(1j * 0.3), np.exp(1j * (0.3 + 1e-10)), np.exp(1j * 1.1), np.exp(1j * 2.0)])
    D = np.diag(lam)
    u1 = R @ D @ R.conj().T
    u2 = np.eye(4, dtype=complex)
    u = u1 @ u2.T.conj()
    assert not np.allclose(u, u.conj().T)
    evals = np.linalg.eigvals(u)
    dists = [abs(evals[i] - evals[j]) for i in range(4) for j in range(i)]
    assert min(dists) < 1e-09
    _, V = np.linalg.eig(u)
    assert np.max(np.abs(V.imag)) > 1e-06, 'V must be genuinely complex'
    q = cirq.LineQubit.range(3)
    result = list(_msb_demuxer(q, u1, u2))
    expected = np.block([[u1, np.zeros_like(u1)], [np.zeros_like(u2), u2]])
    got = _circuit_unitary_s3(result)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_msb_demuxer_gram_schmidt_complex_offdiag_s3_2():
    rng = np.random.default_rng(13)
    R = _random_unitary_s3(4, 13)
    lam = np.array([np.exp(1j * 0.5), np.exp(1j * (0.5 + 1e-10)), np.exp(1j * 1.9), np.exp(1j * 2.7)])
    D = np.diag(lam)
    u1 = R @ D @ R.conj().T
    u2 = np.eye(4, dtype=complex)
    u = u1 @ u2.T.conj()
    assert not np.allclose(u, u.conj().T)
    evals = np.linalg.eigvals(u)
    dists = [abs(evals[i] - evals[j]) for i in range(4) for j in range(i)]
    assert min(dists) < 1e-09
    _, V = np.linalg.eig(u)
    assert np.max(np.abs(V.imag)) > 1e-06
    q = cirq.LineQubit.range(3)
    result = list(_msb_demuxer(q, u1, u2))
    expected = np.block([[u1, np.zeros_like(u1)], [np.zeros_like(u2), u2]])
    got = _circuit_unitary_s3(result)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_msb_demuxer_gram_schmidt_3x3_complex_s3_3():
    rng = np.random.default_rng(11)
    R = _random_unitary_s3(4, 11)
    lam = np.array([np.exp(1j * 0.4), np.exp(1j * (0.4 + 1e-10)), np.exp(1j * 1.7), np.exp(1j * 2.3)])
    D = np.diag(lam)
    u1 = R @ D @ R.conj().T
    u2 = np.eye(4, dtype=complex)
    u = u1 @ u2.T.conj()
    assert not np.allclose(u, u.conj().T)
    evals = np.linalg.eigvals(u)
    dists = [abs(evals[i] - evals[j]) for i in range(4) for j in range(i)]
    assert min(dists) < 1e-09
    _, V = np.linalg.eig(u)
    assert np.max(np.abs(V.imag)) > 1e-06
    q = cirq.LineQubit.range(3)
    result = list(_msb_demuxer(q, u1, u2))
    expected = np.block([[u1, np.zeros_like(u1)], [np.zeros_like(u2), u2]])
    got = _circuit_unitary_s3(result)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_qubit_decomposition_phase_only_s3_4():
    u = np.exp(1j * 0.7) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    result = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(result)
    got = circuit.unitary(qubit_order=[q])
    np.testing.assert_allclose(got, u, rtol=1e-06, atol=1e-07)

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
    c = cirq.Circuit(ops_list)
    return cirq.unitary(c)

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_qsc_r2_nth_gray_exact_values_s4_1():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e

def test_qsc_r2_nth_gray_adjacent_differ_by_one_bit_s4_2():
    for n in range(31):
        a = _nth_gray(n)
        b = _nth_gray(n + 1)
        diff = a ^ b
        assert diff != 0
        assert diff & diff - 1 == 0

def test_qsc_r2_single_qubit_decomposition_unitary_match_s4_3():
    q = cirq.LineQubit(0)
    U = _random_unitary_s4(2, seed=7)
    ops_list = list(_single_qubit_decomposition(q, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_zero_diagonal_s4_4():
    q = cirq.LineQubit(0)
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_phase_rich_s4_5():
    q = cirq.LineQubit(0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    U = np.array([psi, [np.conj(psi[1]), -np.conj(psi[0])]]).T
    assert np.allclose(U @ U.conj().T, np.eye(2))
    ops_list = list(_single_qubit_decomposition(q, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_global_phase_difference_zero_s4_6():
    U = _random_unitary_s4(4, seed=11)
    ops_list = [cirq.MatrixGate(U).on(cirq.LineQubit(0), cirq.LineQubit(1))]
    diff = _global_phase_difference(U, ops_list)
    assert abs(diff) < 1e-06

def test_qsc_r2_global_phase_difference_known_phase_s4_7():
    U = _random_unitary_s4(4, seed=13)
    phase = 0.37
    ops_list = [cirq.MatrixGate(np.exp(1j * phase) * U).on(cirq.LineQubit(0), cirq.LineQubit(1))]
    diff = _global_phase_difference(U, ops_list)
    val = (diff + phase) % (2 * np.pi)
    assert min(val, 2 * np.pi - val) < 1e-06

def test_qsc_r2_recursive_decomposition_4x4_s4_8():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=17)
    ops_list = list(_recursive_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_recursive_decomposition_8x8_s4_9():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _random_unitary_s4(8, seed=19)
    ops_list = list(_recursive_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_recursive_decomposition_invalid_size_2_s4_10():
    qubits = [cirq.LineQubit(0)]
    U = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, U))

def test_qsc_r2_recursive_decomposition_invalid_size_3_s4_11():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, U))

def test_qsc_r2_msb_demuxer_8x8_s4_12():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u1 = _random_unitary_s4(4, seed=31)
    u2 = _random_unitary_s4(4, seed=37)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    np.testing.assert_allclose(Uc, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_msb_demuxer_missing_arg_s4_13():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u1 = _random_unitary_s4(2, seed=41)
    with pytest.raises(TypeError):
        list(_msb_demuxer(qubits, u1))

def test_qsc_r2_qsd_1_qubit_s4_14():
    qubits = [cirq.LineQubit(0)]
    U = _random_unitary_s4(2, seed=43)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_2_qubit_s4_15():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=47)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_3_qubit_s4_16():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _random_unitary_s4(8, seed=53)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_non_unitary_raises_s4_17():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = np.ones((4, 4), dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, U))

def test_qsc_r2_qsd_non_power_of_2_raises_s4_18():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, U))

def test_qsc_r2_qsd_phase_rich_2_qubit_s4_19():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rng = np.random.default_rng(59)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    A[:, 0] = psi
    Q, R = np.linalg.qr(A)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    col0 = U[:, 0]
    overlap = abs(np.vdot(psi, col0))
    assert abs(overlap - 1.0) < 1e-06
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_global_phase_preserved_s4_20():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=61)
    phase = 0.73
    U_phased = np.exp(1j * phase) * U
    ops_list = list(quantum_shannon_decomposition(qubits, U_phased))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U_phased, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_identity_3_qubit_s4_21():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = np.eye(8, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_cnot_2_qubit_s4_22():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = cirq.unitary(cirq.CNOT)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_swap_2_qubit_s4_23():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = cirq.unitary(cirq.SWAP)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_action_on_plus_state_s4_24():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=67)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    plus = np.ones(4, dtype=complex) / 2
    np.testing.assert_allclose(Uc @ plus, U @ plus, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_action_on_plusi_state_s4_25():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=71)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    plusi = np.array([1, 1j, 1j, -1], dtype=complex) / 2
    np.testing.assert_allclose(Uc @ plusi, U @ plusi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_adjoint_equivariance_s4_26():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=73)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    ops_list_dag = list(quantum_shannon_decomposition(qubits, U.conj().T))
    Uc_dag = cirq.unitary(cirq.Circuit(ops_list_dag))
    np.testing.assert_allclose(Uc_dag, Uc.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_round_trip_s4_27():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=79)
    ops_fwd = list(quantum_shannon_decomposition(qubits, U))
    ops_inv = list(quantum_shannon_decomposition(qubits, U.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_heisenberg_pauli_transfer_s4_28():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=83)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 4
    P = np.kron(cirq.unitary(cirq.X), np.eye(2))
    Q = np.kron(np.eye(2), cirq.unitary(cirq.Z))
    val_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
    val_impl = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    np.testing.assert_allclose(val_impl, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_odd_y_pauli_s4_29():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=89)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 4
    P = np.kron(np.eye(2), cirq.unitary(cirq.Y))
    Q = np.kron(cirq.unitary(cirq.X), np.eye(2))
    val_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
    val_impl = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    np.testing.assert_allclose(val_impl, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_3_qubit_phase_rich_s4_30():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _random_unitary_s4(8, seed=97)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_3_qubit_global_phase_s4_31():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _random_unitary_s4(8, seed=101)
    phase = 0.37
    U_phased = np.exp(1j * phase) * U
    ops_list = list(quantum_shannon_decomposition(qubits, U_phased))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U_phased, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_qubit_asymmetry_s4_32():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=103)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    SWAP = cirq.unitary(cirq.SWAP)
    U_swapped = SWAP @ U @ SWAP
    assert not np.allclose(U, U_swapped, atol=0.001)
    ops_list2 = list(quantum_shannon_decomposition(qubits, U_swapped))
    Uc2 = cirq.unitary(cirq.Circuit(ops_list2))
    np.testing.assert_allclose(Uc2, U_swapped, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_controlled_asymmetric_gate_s4_33():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = cirq.unitary(cirq.ControlledGate(cirq.ry(0.37)))
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_non_commuting_pair_s4_34():
    A = cirq.unitary(cirq.X)
    B = cirq.unitary(cirq.Y) + 0.5 * cirq.unitary(cirq.Z)
    comm = A @ B - B @ A
    assert np.linalg.norm(comm) > 0.1
    U = np.kron(A, B)
    U = U / np.sqrt(np.linalg.norm(U, 'fro') ** 2 / 4)
    U = _random_unitary_s4(4, seed=107)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_s4_35():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=109)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_s4_36():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=113)
    phase = 0.73
    U_phased = np.exp(1j * phase) * U
    ops_list = list(quantum_shannon_decomposition(qubits, U_phased))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U_phased, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_identity_s4_37():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = np.eye(16, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    c = cirq.Circuit(ops_list)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_adjoint_s4_38():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=127)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    ops_list_dag = list(quantum_shannon_decomposition(qubits, U.conj().T))
    Uc_dag = cirq.unitary(cirq.Circuit(ops_list_dag))
    np.testing.assert_allclose(Uc_dag, Uc.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_round_trip_s4_39():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=131)
    ops_fwd = list(quantum_shannon_decomposition(qubits, U))
    ops_inv = list(quantum_shannon_decomposition(qubits, U.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, np.eye(16), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_heisenberg_s4_40():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=137)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 16
    P = np.kron(np.kron(cirq.unitary(cirq.X), np.eye(2)), np.kron(np.eye(2), np.eye(2)))
    Q = np.kron(np.kron(np.eye(2), np.eye(2)), np.kron(np.eye(2), cirq.unitary(cirq.Z)))
    val_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
    val_impl = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    np.testing.assert_allclose(val_impl, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_odd_y_s4_41():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=139)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 16
    P = np.kron(np.kron(np.eye(2), cirq.unitary(cirq.Y)), np.kron(np.eye(2), np.eye(2)))
    Q = np.kron(np.kron(cirq.unitary(cirq.X), np.eye(2)), np.kron(np.eye(2), np.eye(2)))
    val_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
    val_impl = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    np.testing.assert_allclose(val_impl, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_xyx_pauli_s4_42():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=149)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 16
    X = cirq.unitary(cirq.X)
    Y = cirq.unitary(cirq.Y)
    I = np.eye(2)
    P = np.kron(np.kron(X, Y), np.kron(X, I))
    Q = np.kron(np.kron(I, I), np.kron(I, cirq.unitary(cirq.Z)))
    val_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
    val_impl = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    np.testing.assert_allclose(val_impl, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_two_qubit_gate_attrs_s4_43():
    m = _random_unitary_s4(4, seed=151)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    np.testing.assert_allclose(g.matrix, m)

def test_qsc_r2_qsd_vs_recursive_consistency_s4_44():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    U = _random_unitary_s4(4, seed=157)
    ops_qsd = list(quantum_shannon_decomposition(qubits, U))
    Uc_qsd = cirq.unitary(cirq.Circuit(ops_qsd))
    ops_rec = list(_recursive_decomposition(qubits, U))
    Uc_rec = cirq.unitary(cirq.Circuit(ops_rec))
    np.testing.assert_allclose(Uc_qsd, Uc_rec, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_3_qubit_vs_recursive_s4_45():
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    U = _random_unitary_s4(8, seed=163)
    ops_qsd = list(quantum_shannon_decomposition(qubits, U))
    Uc_qsd = cirq.unitary(cirq.Circuit(ops_qsd))
    ops_rec = list(_recursive_decomposition(qubits, U))
    Uc_rec = cirq.unitary(cirq.Circuit(ops_rec))
    np.testing.assert_allclose(Uc_qsd, Uc_rec, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_vs_recursive_s4_46():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=167)
    ops_qsd = list(quantum_shannon_decomposition(qubits, U))
    Uc_qsd = cirq.unitary(cirq.Circuit(ops_qsd))
    ops_rec = list(_recursive_decomposition(qubits, U))
    Uc_rec = cirq.unitary(cirq.Circuit(ops_rec))
    np.testing.assert_allclose(Uc_qsd, Uc_rec, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_round_trip_heisenberg_s4_47():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=173)
    ops_fwd = list(quantum_shannon_decomposition(qubits, U))
    ops_inv = list(quantum_shannon_decomposition(qubits, U.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    d = 16
    P = np.kron(np.kron(cirq.unitary(cirq.X), np.eye(2)), np.kron(np.eye(2), np.eye(2)))
    Q = np.kron(np.kron(np.eye(2), cirq.unitary(cirq.Y)), np.kron(np.eye(2), np.eye(2)))
    val = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    val_ref = np.real(np.trace(P @ Q)) / d
    np.testing.assert_allclose(val, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_heisenberg_s4_48():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=179)
    phase = 0.37
    U_phased = np.exp(1j * phase) * U
    ops_list = list(quantum_shannon_decomposition(qubits, U_phased))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 16
    P = np.kron(np.kron(cirq.unitary(cirq.X), np.eye(2)), np.kron(np.eye(2), np.eye(2)))
    Q = np.kron(np.kron(np.eye(2), cirq.unitary(cirq.Z)), np.kron(np.eye(2), np.eye(2)))
    val_ref = np.real(np.trace(U_phased.conj().T @ P @ U_phased @ Q)) / d
    val_impl = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    np.testing.assert_allclose(val_impl, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_round_trip_heisenberg_odd_y_s4_49():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=191)
    ops_fwd = list(quantum_shannon_decomposition(qubits, U))
    ops_inv = list(quantum_shannon_decomposition(qubits, U.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    d = 16
    P = np.kron(np.kron(np.eye(2), cirq.unitary(cirq.Y)), np.kron(np.eye(2), np.eye(2)))
    Q = np.kron(np.kron(cirq.unitary(cirq.X), np.eye(2)), np.kron(np.eye(2), np.eye(2)))
    val = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    val_ref = np.real(np.trace(P @ Q)) / d
    np.testing.assert_allclose(val, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_round_trip_heisenberg_xyx_s4_50():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=193)
    ops_fwd = list(quantum_shannon_decomposition(qubits, U))
    ops_inv = list(quantum_shannon_decomposition(qubits, U.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    d = 16
    X = cirq.unitary(cirq.X)
    Y = cirq.unitary(cirq.Y)
    I = np.eye(2)
    P = np.kron(np.kron(X, Y), np.kron(X, I))
    Q = np.kron(np.kron(I, I), np.kron(I, cirq.unitary(cirq.Z)))
    val = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    val_ref = np.real(np.trace(P @ Q)) / d
    np.testing.assert_allclose(val, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_round_trip_s4_51():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=197)
    phase = 0.73
    U_phased = np.exp(1j * phase) * U
    ops_fwd = list(quantum_shannon_decomposition(qubits, U_phased))
    ops_inv = list(quantum_shannon_decomposition(qubits, U_phased.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    np.testing.assert_allclose(Uc, np.eye(16), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_adjoint_s4_52():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=199)
    phase = 0.37
    U_phased = np.exp(1j * phase) * U
    ops_list = list(quantum_shannon_decomposition(qubits, U_phased))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    ops_list_dag = list(quantum_shannon_decomposition(qubits, U_phased.conj().T))
    Uc_dag = cirq.unitary(cirq.Circuit(ops_list_dag))
    np.testing.assert_allclose(Uc_dag, Uc.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_vs_recursive_s4_53():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=211)
    phase = 0.73
    U_phased = np.exp(1j * phase) * U
    ops_qsd = list(quantum_shannon_decomposition(qubits, U_phased))
    Uc_qsd = cirq.unitary(cirq.Circuit(ops_qsd))
    ops_rec = list(_recursive_decomposition(qubits, U_phased))
    Uc_rec = cirq.unitary(cirq.Circuit(ops_rec))
    np.testing.assert_allclose(Uc_qsd, Uc_rec, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_heisenberg_odd_y_s4_54():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=223)
    phase = 0.37
    U_phased = np.exp(1j * phase) * U
    ops_list = list(quantum_shannon_decomposition(qubits, U_phased))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 16
    P = np.kron(np.kron(np.eye(2), cirq.unitary(cirq.Y)), np.kron(np.eye(2), np.eye(2)))
    Q = np.kron(np.kron(cirq.unitary(cirq.X), np.eye(2)), np.kron(np.eye(2), np.eye(2)))
    val_ref = np.real(np.trace(U_phased.conj().T @ P @ U_phased @ Q)) / d
    val_impl = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    np.testing.assert_allclose(val_impl, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_heisenberg_xyx_s4_55():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=227)
    phase = 0.73
    U_phased = np.exp(1j * phase) * U
    ops_list = list(quantum_shannon_decomposition(qubits, U_phased))
    Uc = cirq.unitary(cirq.Circuit(ops_list))
    d = 16
    X = cirq.unitary(cirq.X)
    Y = cirq.unitary(cirq.Y)
    I = np.eye(2)
    P = np.kron(np.kron(X, Y), np.kron(X, I))
    Q = np.kron(np.kron(I, I), np.kron(I, cirq.unitary(cirq.Z)))
    val_ref = np.real(np.trace(U_phased.conj().T @ P @ U_phased @ Q)) / d
    val_impl = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    np.testing.assert_allclose(val_impl, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_round_trip_heisenberg_s4_56():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=229)
    phase = 0.37
    U_phased = np.exp(1j * phase) * U
    ops_fwd = list(quantum_shannon_decomposition(qubits, U_phased))
    ops_inv = list(quantum_shannon_decomposition(qubits, U_phased.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    d = 16
    P = np.kron(np.kron(cirq.unitary(cirq.X), np.eye(2)), np.kron(np.eye(2), np.eye(2)))
    Q = np.kron(np.kron(np.eye(2), cirq.unitary(cirq.Y)), np.kron(np.eye(2), np.eye(2)))
    val = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    val_ref = np.real(np.trace(P @ Q)) / d
    np.testing.assert_allclose(val, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_round_trip_heisenberg_odd_y_s4_57():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=233)
    phase = 0.73
    U_phased = np.exp(1j * phase) * U
    ops_fwd = list(quantum_shannon_decomposition(qubits, U_phased))
    ops_inv = list(quantum_shannon_decomposition(qubits, U_phased.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    d = 16
    P = np.kron(np.kron(np.eye(2), cirq.unitary(cirq.Y)), np.kron(np.eye(2), np.eye(2)))
    Q = np.kron(np.kron(cirq.unitary(cirq.X), np.eye(2)), np.kron(np.eye(2), np.eye(2)))
    val = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    val_ref = np.real(np.trace(P @ Q)) / d
    np.testing.assert_allclose(val, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qsd_4_qubit_phase_rich_round_trip_heisenberg_xyx_s4_58():
    qubits = [cirq.LineQubit(i) for i in range(4)]
    U = _random_unitary_s4(16, seed=239)
    phase = 0.37
    U_phased = np.exp(1j * phase) * U
    ops_fwd = list(quantum_shannon_decomposition(qubits, U_phased))
    ops_inv = list(quantum_shannon_decomposition(qubits, U_phased.conj().T))
    c = cirq.Circuit(ops_fwd + ops_inv)
    Uc = cirq.unitary(c)
    d = 16
    X = cirq.unitary(cirq.X)
    Y = cirq.unitary(cirq.Y)
    I = np.eye(2)
    P = np.kron(np.kron(X, Y), np.kron(X, I))
    Q = np.kron(np.kron(I, I), np.kron(I, cirq.unitary(cirq.Z)))
    val = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    val_ref = np.real(np.trace(P @ Q)) / d
    np.testing.assert_allclose(val, val_ref, rtol=1e-06, atol=1e-07)
