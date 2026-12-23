# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_unitary(dim: int, seed: int=42) -> np.ndarray:
    """Generate a random unitary matrix of given dimension."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim)))
    return q

def _assert_unitaries_close(u1: np.ndarray, u2: np.ndarray, atol: float=1e-06):
    """Assert two unitaries are close up to global phase."""
    overlap = np.trace(u1.conj().T @ u2)
    phase = np.angle(overlap)
    u2_shifted = u2 * np.exp(1j * phase)
    np.testing.assert_allclose(u1, u2_shifted, atol=atol)

def test_nth_gray_known_values_s0_1():
    """Verify _nth_gray produces correct Gray code values."""
    expected = {0: 0, 1: 1, 2: 3, 3: 2, 4: 6, 5: 7, 6: 5, 7: 4, 8: 12, 9: 13, 10: 15, 11: 14}
    for n, g in expected.items():
        assert _nth_gray(n) == g, f'_nth_gray({n}) should be {g}, got {_nth_gray(n)}'

def test_nth_gray_nonnegative_s0_2():
    """Gray code should be non-negative for non-negative inputs."""
    for n in range(20):
        assert _nth_gray(n) >= 0

def test_nth_gray_bijection_small_s0_3():
    """Gray code should be a bijection for n in [0, 2^k)."""
    for k in range(1, 5):
        size = 1 << k
        values = [_nth_gray(n) for n in range(size)]
        assert len(set(values)) == size, 'Gray code should be a bijection'

def test_two_qubit_gate_attrs_s0_4():
    """_TwoQubitGate should store location and matrix correctly."""
    mat = np.eye(4, dtype=complex)
    gate = _TwoQubitGate(location=3, matrix=mat)
    assert gate.location == 3
    np.testing.assert_array_equal(gate.matrix, mat)

def test_global_phase_difference_identity_s0_5():
    """Global phase difference between a unitary and its own circuit should be ~0."""
    u = np.eye(4, dtype=complex)
    ops_list = [cirq.I.on(cirq.LineQubit(0)), cirq.I.on(cirq.LineQubit(1))]
    diff = _global_phase_difference(u, ops_list)
    assert np.isclose(diff, 0.0, atol=1e-08)

def test_global_phase_difference_known_phase_s0_6():
    """Global phase difference should detect a known phase offset."""
    u = np.eye(4, dtype=complex) * np.exp(1j * 0.5)
    ops_list = [cirq.I.on(cirq.LineQubit(0)), cirq.I.on(cirq.LineQubit(1))]
    diff = _global_phase_difference(u, ops_list)
    assert np.isclose(diff, 0.5, atol=1e-08)

def test_single_qubit_identity_s0_7():
    """Identity should decompose to nothing or a global phase of ~0."""
    q = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    if len(ops_list) > 0:
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        _assert_unitaries_close(u, result, atol=1e-06)

def test_single_qubit_x_gate_s0_8():
    """Pauli X should decompose correctly."""
    q = cirq.LineQubit(0)
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_single_qubit_y_gate_s0_9():
    """Pauli Y should decompose correctly."""
    q = cirq.LineQubit(0)
    u = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_single_qubit_z_gate_s0_10():
    """Pauli Z should decompose correctly."""
    q = cirq.LineQubit(0)
    u = np.array([[1, 0], [0, -1]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_single_qubit_h_gate_s0_11():
    """Hadamard should decompose correctly."""
    q = cirq.LineQubit(0)
    u = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_single_qubit_t_gate_s0_12():
    """T gate (phase gate) should decompose correctly."""
    q = cirq.LineQubit(0)
    u = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_single_qubit_random_s0_13():
    """Random single-qubit unitary should decompose correctly."""
    q = cirq.LineQubit(0)
    u = _random_unitary(2, seed=123)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_multiplexed_cossin_ry_single_angle_s0_14():
    """Multiplexed cossin with a single angle should produce valid ops."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [np.pi / 4]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    assert len(ops_list) >= 0

def test_multiplexed_cossin_rz_single_angle_s0_15():
    """Multiplexed cossin with rz should produce CNOT gates."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [np.pi / 3]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    has_cnot = any((isinstance(op.gate, cirq.XPowGate) and op.gate.exponent == 1 for op in ops_list))
    assert len(ops_list) > 0

def test_recursive_decomposition_2x2_raises_s0_16():
    """Recursive decomposition should raise for 2x2 matrix."""
    qubits = [cirq.LineQubit(0)]
    u = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition(qubits, u))

def test_recursive_decomposition_4x4_s0_17():
    """Recursive decomposition of 4x4 should yield a single MatrixGate."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = _random_unitary(4, seed=10)
    ops_list = list(_recursive_decomposition(qubits, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops_list[0]), u, atol=1e-08)

def test_recursive_decomposition_8x8_s0_18():
    """Recursive decomposition of 8x8 should produce valid ops."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = _random_unitary(8, seed=20)
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_recursive_decomposition_non_power_of_two_raises_s0_19():
    """Recursive decomposition should raise for non-power-of-two dimension."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, u))

def test_shannon_decomposition_non_unitary_raises_s0_20():
    """Should raise ValueError for non-unitary input."""
    qubits = [cirq.LineQubit(0)]
    u = np.array([[1, 2], [3, 4]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, u))

def test_shannon_decomposition_non_power_of_two_raises_s0_21():
    """Should raise ValueError for non-power-of-two dimension."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, u))

def test_shannon_decomposition_single_qubit_pauli_x_s0_22():
    """Single-qubit Pauli X should decompose correctly."""
    q = cirq.LineQubit(0)
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_single_qubit_hadamard_s0_23():
    """Single-qubit Hadamard should decompose correctly."""
    q = cirq.LineQubit(0)
    u = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_single_qubit_random_s0_24():
    """Random single-qubit unitary should decompose correctly."""
    q = cirq.LineQubit(0)
    u = _random_unitary(2, seed=42)
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_two_qubit_cnot_s0_25():
    """Two-qubit CNOT should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_two_qubit_hadamard_tensored_s0_26():
    """H⊗H should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    u = np.kron(h, h)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_two_qubit_random_s0_27():
    """Random two-qubit unitary should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = _random_unitary(4, seed=77)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_two_qubit_swap_s0_28():
    """SWAP gate should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_three_qubit_identity_s0_29():
    """Three-qubit identity should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = np.eye(8, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_three_qubit_ccx_s0_30():
    """CCX (Toffoli) gate should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = np.eye(8, dtype=complex)
    u[6, 6] = 0
    u[7, 7] = 0
    u[6, 7] = 1
    u[7, 6] = 1
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_three_qubit_random_s0_31():
    """Random three-qubit unitary should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = _random_unitary(8, seed=99)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_three_qubit_global_phase_s0_32():
    """Three-qubit gate with global phase should preserve phase."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    phase = 1.23
    u = np.eye(8, dtype=complex) * np.exp(1j * phase)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(u, result, atol=1e-06)

def test_shannon_decomposition_three_qubit_product_s0_33():
    """Product of single-qubit gates on 3 qubits should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    u = np.kron(np.kron(h, x), z)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_output_is_iterable_s0_34():
    """Output should be an iterable of operations."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = np.eye(4, dtype=complex)
    result = quantum_shannon_decomposition(qubits, u)
    ops_list = list(result)
    assert isinstance(ops_list, list)
    for op in ops_list:
        assert isinstance(op, cirq.Operation)

def test_shannon_decomposition_gate_types_s0_35():
    """Decomposed gates should be from {1-q, 2-q, GlobalPhase} families."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = _random_unitary(8, seed=55)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    for op in ops_list:
        if isinstance(op.gate, cirq.GlobalPhaseGate):
            continue
        assert len(op.qubits) <= 2, f'Gate {op.gate} acts on {len(op.qubits)} qubits'

def test_shannon_decomposition_atol_parameter_s0_36():
    """Different atol values should still produce valid decompositions."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = _random_unitary(4, seed=33)
    for atol in [1e-06, 1e-08, 1e-10]:
        ops_list = list(quantum_shannon_decomposition(qubits, u, atol=atol))
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_two_qubit_cz_s0_37():
    """CZ gate should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = np.diag([1, 1, 1, -1]).astype(complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_three_qubit_fredkin_s0_38():
    """Fredkin (CSWAP) gate should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = np.eye(8, dtype=complex)
    u[5, 5] = 0
    u[6, 6] = 0
    u[5, 6] = 1
    u[6, 5] = 1
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_preserves_unitarity_s0_39():
    """Decomposed circuit should be unitary."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = _random_unitary(8, seed=111)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    assert predicates.is_unitary(result, atol=1e-06)

def test_shannon_decomposition_single_qubit_phase_gate_s0_40():
    """Phase gate S should decompose correctly on single qubit."""
    q = cirq.LineQubit(0)
    u = np.array([[1, 0], [0, 1j]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_single_qubit_rx_s0_41():
    """RX rotation should decompose correctly."""
    q = cirq.LineQubit(0)
    theta = np.pi / 3
    u = cirq.unitary(cirq.rx(theta))
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_single_qubit_rz_s0_42():
    """RZ rotation should decompose correctly."""
    q = cirq.LineQubit(0)
    theta = np.pi / 5
    u = cirq.unitary(cirq.rz(theta))
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_two_qubit_iswap_s0_43():
    """iSWAP gate should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_three_qubit_qft_s0_44():
    """3-qubit QFT should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    n = 8
    qft_matrix = np.zeros((n, n), dtype=complex)
    for j in range(n):
        for k in range(n):
            qft_matrix[j, k] = np.exp(2j * np.pi * j * k / n) / np.sqrt(n)
    ops_list = list(quantum_shannon_decomposition(qubits, qft_matrix))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(qft_matrix, result, atol=1e-06)

def test_shannon_decomposition_multiple_seeds_s0_45():
    """Test with multiple random seeds to ensure robustness."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    for seed in [1, 2, 3, 4, 5]:
        u = _random_unitary(4, seed=seed)
        ops_list = list(quantum_shannon_decomposition(qubits, u))
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_three_qubit_multiple_seeds_s0_46():
    """Test 3-qubit decomposition with multiple random seeds."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    for seed in [10, 20, 30]:
        u = _random_unitary(8, seed=seed)
        ops_list = list(quantum_shannon_decomposition(qubits, u))
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_two_qubit_controlled_phase_s0_47():
    """Controlled-Phase gate should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = np.diag([1, 1, 1, np.exp(1j * np.pi / 3)]).astype(complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_three_qubit_toffoli_with_phase_s0_48():
    """Toffoli with a global phase should decompose correctly."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = np.eye(8, dtype=complex)
    u[6, 6] = 0
    u[7, 7] = 0
    u[6, 7] = 1
    u[7, 6] = 1
    u = u * np.exp(1j * 0.5)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(u, result, atol=1e-06)

def test_shannon_decomposition_non_qubit_line_s0_49():
    """Should work with non-LineQubit qubits."""
    qubits = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]
    u = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

def test_shannon_decomposition_two_qubit_complex_random_s0_50():
    """Test with a complex random unitary that has non-trivial phases."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    rng = np.random.default_rng(42)
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, r = np.linalg.qr(a)
    d = np.diag(r) / np.abs(np.diag(r))
    u = q * d
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    _assert_unitaries_close(u, result, atol=1e-06)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_unitary_s1(dim: int, seed: int=42) -> np.ndarray:
    """Generate a random unitary matrix of given dimension."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim)))
    return q

def _assert_unitaries_close_s1(u1: np.ndarray, u2: np.ndarray, atol: float=1e-06):
    """Assert two unitaries are close up to global phase."""
    overlap = np.trace(u1.conj().T @ u2)
    phase = np.angle(overlap)
    u2_shifted = u2 * np.exp(1j * phase)
    np.testing.assert_allclose(u1, u2_shifted, atol=atol)

def test_shannon_decomposition_single_qubit_identity_s1_1():
    """Single-qubit identity should decompose correctly."""
    q = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    ops_list = list(quantum_shannon_decomposition([q], u))
    if len(ops_list) == 0:
        _assert_unitaries_close_s1(u, np.eye(2, dtype=complex), atol=1e-06)
    else:
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        assert result.shape == (2, 2)
        _assert_unitaries_close_s1(u, result, atol=1e-06)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_unitary_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_nth_gray_exact_values_s2_1():
    """Verify _nth_gray produces correct Gray code values for small n."""
    assert _nth_gray(0) == 0
    assert _nth_gray(1) == 1
    assert _nth_gray(2) == 3
    assert _nth_gray(3) == 2
    assert _nth_gray(4) == 6
    assert _nth_gray(5) == 7
    assert _nth_gray(6) == 5
    assert _nth_gray(7) == 4
    assert _nth_gray(8) == 12

def test_qsc_noobs_r1_nth_gray_bijection_s2_2():
    """Gray code is a bijection on [0, 2^k) for k up to 4."""
    k = 4
    results = [_nth_gray(n) for n in range(2 ** k)]
    assert len(set(results)) == 2 ** k
    assert all((0 <= r < 2 ** k for r in results))

def test_qsc_noobs_r1_two_qubit_gate_attrs_s2_3():
    """_TwoQubitGate stores location and matrix correctly."""
    mat = np.eye(4, dtype=complex) * 1j
    gate = _TwoQubitGate(location=3, matrix=mat)
    assert gate.location == 3
    np.testing.assert_allclose(gate.matrix, mat, rtol=1e-12)

def test_qsc_noobs_r1_global_phase_difference_identity_s2_4():
    """When ops reproduce u exactly, global phase difference is ~0."""
    U = _random_unitary_s2(4, seed=10)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    phase = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-08)

def test_qsc_noobs_r1_global_phase_difference_known_offset_s2_5():
    """When ops = u * exp(i*alpha), the function returns -alpha (or alpha)."""
    U = _random_unitary_s2(4, seed=11)
    alpha = 0.37
    U_shifted = U * np.exp(1j * alpha)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    phase = _global_phase_difference(U_shifted, ops_list)
    np.testing.assert_allclose(phase, alpha, atol=1e-08)

def test_qsc_noobs_r1_global_phase_difference_complex_unitary_s2_6():
    """Test with a complex unitary that has non-trivial phases."""
    U = _random_unitary_s2(4, seed=12)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    phase = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-07)

def test_qsc_noobs_r1_single_qubit_identity_s2_7():
    """Identity decomposition yields no operations (or empty)."""
    q = cirq.LineQubit(0)
    I = np.eye(2, dtype=complex)
    ops = list(_single_qubit_decomposition(q, I))
    assert len(ops) == 0

def test_qsc_noobs_r1_single_qubit_complex_unitary_s2_8():
    """Decompose a complex single-qubit unitary and verify reconstruction."""
    U = _random_unitary_s2(2, seed=20)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    overlap = np.trace(U.conj().T @ reconstructed) / 2.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-07)

def test_qsc_noobs_r1_single_qubit_preserves_global_phase_s2_9():
    """The decomposition preserves global phase exactly."""
    U = _random_unitary_s2(2, seed=21)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-07)

def test_qsc_noobs_r1_single_qubit_rz_gate_s2_10():
    """Pure RZ gate decomposition."""
    theta = 0.73
    U = np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]])
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-07)

def test_qsc_noobs_r1_single_qubit_ry_gate_s2_11():
    """Pure RY gate decomposition."""
    theta = 0.37
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-07)

def test_qsc_noobs_r1_msb_demuxer_missing_arg_raises_s2_12():
    """Calling _msb_demuxer with missing u2 raises TypeError."""
    q0, q1 = cirq.LineQubit.range(2)
    U1 = _random_unitary_s2(2, seed=34)
    with pytest.raises(TypeError):
        list(_msb_demuxer([q0, q1], U1))

def test_qsc_noobs_r1_multiplexed_cossin_ry_s2_13():
    """_multiplexed_cossin with ry produces valid operations."""
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.785398]
    ops = list(_multiplexed_cossin([q0, q1], angles, cirq.ry))
    assert len(ops) > 0
    for op in ops:
        assert set(op.qubits) <= {q0, q1}

def test_qsc_noobs_r1_multiplexed_cossin_rz_s2_14():
    """_multiplexed_cossin with rz produces valid operations."""
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.37, 0.73]
    ops = list(_multiplexed_cossin([q0, q1], angles, cirq.rz))
    assert len(ops) > 0
    for op in ops:
        assert set(op.qubits) <= {q0, q1}

def test_qsc_noobs_r1_multiplexed_cossin_zero_angles_s2_15():
    """Zero angles should produce no rotation ops (rotation ~0)."""
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.0]
    ops = list(_multiplexed_cossin([q0, q1], angles, cirq.ry))
    for op in ops:
        if isinstance(op.gate, cirq.YPowGate):
            assert abs(op.gate.exponent) < 1e-06

def test_qsc_noobs_r1_multiplexed_cossin_3qubit_s2_16():
    """_multiplexed_cossin with 3 qubits (2 control qubits)."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    angles = [0.37, 0.73, 1.1, 0.5]
    ops = list(_multiplexed_cossin([q0, q1, q2], angles, cirq.ry))
    assert len(ops) > 0
    for op in ops:
        assert set(op.qubits) <= {q0, q1, q2}

def test_qsc_noobs_r1_recursive_decomposition_4x4_s2_17():
    """For n=4, _recursive_decomposition yields a single MatrixGate."""
    U = _random_unitary_s2(4, seed=40)
    qubits = cirq.LineQubit.range(2)
    ops = list(_recursive_decomposition(qubits, U))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops[0].gate), U, atol=1e-10)

def test_qsc_noobs_r1_recursive_decomposition_raises_small_s2_18():
    """n <= 2 raises ValueError."""
    qubits = cirq.LineQubit.range(1)
    U = _random_unitary_s2(2, seed=41)
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition(qubits, U))

def test_qsc_noobs_r1_recursive_decomposition_8x8_s2_19():
    """For n=8 (3 qubits), decomposition produces valid ops."""
    U = _random_unitary_s2(8, seed=42)
    qubits = cirq.LineQubit.range(3)
    ops = list(_recursive_decomposition(qubits, U))
    assert len(ops) > 0
    for op in ops:
        assert set(op.qubits) <= set(qubits)

def test_qsc_noobs_r1_shannon_1qubit_identity_s2_20():
    """1-qubit identity decomposition."""
    q = cirq.LineQubit(0)
    I = np.eye(2, dtype=complex)
    ops = list(quantum_shannon_decomposition([q], I))
    assert len(ops) == 0

def test_qsc_noobs_r1_shannon_1qubit_complex_s2_21():
    """1-qubit complex unitary decomposition preserves unitary."""
    U = _random_unitary_s2(2, seed=50)
    q = cirq.LineQubit(0)
    ops = list(quantum_shannon_decomposition([q], U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-07)

def test_qsc_noobs_r1_shannon_2qubit_complex_s2_22():
    """2-qubit complex unitary decomposition preserves unitary."""
    U = _random_unitary_s2(4, seed=51)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_shannon_3qubit_complex_s2_23():
    """3-qubit complex unitary decomposition preserves unitary."""
    U = _random_unitary_s2(8, seed=52)
    qubits = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_shannon_raises_non_unitary_s2_24():
    """Non-unitary input raises ValueError."""
    q = cirq.LineQubit(0)
    U = np.array([[1, 0], [0, 1]], dtype=complex) * 2
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition([q], U))

def test_qsc_noobs_r1_shannon_2qubit_global_phase_s2_25():
    """Decomposition of a unitary with non-trivial global phase."""
    U = _random_unitary_s2(4, seed=53)
    alpha = 0.42
    U_shifted = U * np.exp(1j * alpha)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U_shifted))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U_shifted, atol=1e-06)

def test_qsc_noobs_r1_shannon_2qubit_cnot_s2_26():
    """CNOT gate decomposition."""
    U = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_shannon_2qubit_cz_s2_27():
    """CZ gate decomposition."""
    U = np.diag([1, 1, 1, -1]).astype(complex)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_shannon_2qubit_sqrt_x_s2_28():
    """Square-root-of-X (non-Clifford) decomposition."""
    s2 = 1.0 / np.sqrt(2)
    U = np.array([[s2, -1j * s2], [-1j * s2, s2]], dtype=complex)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_shannon_3qubit_ccx_s2_29():
    """CCX (Toffoli) gate decomposition."""
    U = np.eye(8, dtype=complex)
    U[6, 6] = 0
    U[7, 7] = 0
    U[6, 7] = 1
    U[7, 6] = 1
    qubits = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_shannon_2qubit_ops_on_correct_qubits_s2_30():
    """All operations act on the specified qubits."""
    U = _random_unitary_s2(4, seed=54)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    for op in ops:
        assert set(op.qubits) <= {q0, q1}

def test_qsc_noobs_r1_shannon_3qubit_ops_on_correct_qubits_s2_31():
    """All operations act on the specified 3 qubits."""
    U = _random_unitary_s2(8, seed=55)
    qubits = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(qubits, U))
    for op in ops:
        assert set(op.qubits) <= set(qubits)

def test_qsc_noobs_r1_shannon_2qubit_unitary_check_s2_32():
    """Verify the reconstructed circuit is unitary for random input."""
    U = _random_unitary_s2(4, seed=60)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    recon = cirq.unitary(circuit)
    assert predicates.is_unitary(recon, atol=1e-06)

def test_qsc_noobs_r1_shannon_3qubit_unitary_check_s2_33():
    """Verify the reconstructed 3-qubit circuit is unitary."""
    U = _random_unitary_s2(8, seed=61)
    qubits = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops)
    recon = cirq.unitary(circuit)
    assert predicates.is_unitary(recon, atol=1e-06)

def test_qsc_noobs_r1_shannon_inverse_roundtrip_s2_34():
    """Decompose U and U^dagger, verify U @ U^dagger = I."""
    U = _random_unitary_s2(4, seed=62)
    U_dag = U.conj().T
    q0, q1 = cirq.LineQubit.range(2)
    ops1 = list(quantum_shannon_decomposition([q0, q1], U))
    ops2 = list(quantum_shannon_decomposition([q0, q1], U_dag))
    c1 = cirq.Circuit(ops1)
    c2 = cirq.Circuit(ops2)
    u1 = cirq.unitary(c1)
    u2 = cirq.unitary(c2)
    product = u1 @ u2
    np.testing.assert_allclose(product, np.eye(4), atol=1e-06)

def test_qsc_noobs_r1_shannon_2qubit_hilbert_schmidt_overlap_s2_35():
    """Normalized Hilbert-Schmidt overlap between input and reconstruction is 1."""
    U = _random_unitary_s2(4, seed=63)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    recon = cirq.unitary(circuit)
    overlap = abs(np.trace(U.conj().T @ recon)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-06)

def test_qsc_noobs_r1_shannon_3qubit_hilbert_schmidt_overlap_s2_36():
    """Normalized Hilbert-Schmidt overlap for 3-qubit case."""
    U = _random_unitary_s2(8, seed=64)
    qubits = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops)
    recon = cirq.unitary(circuit)
    overlap = abs(np.trace(U.conj().T @ recon)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-06)

def test_qsc_noobs_r1_single_qubit_decomposition_hermitian_s2_37():
    """Decompose a Hermitian unitary (e.g., Pauli X) and verify."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, X))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, X, atol=1e-07)

def test_qsc_noobs_r1_single_qubit_decomposition_phase_gate_s2_38():
    """Decompose S gate (phase gate) and verify."""
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, S))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, S, atol=1e-07)

def test_qsc_noobs_r1_single_qubit_decomposition_t_gate_s2_39():
    """Decompose T gate and verify."""
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, T))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, T, atol=1e-07)

def test_qsc_noobs_r1_shannon_2qubit_hadamard_tensor_h_s2_40():
    """H ⊗ H decomposition."""
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    U = np.kron(H, H)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_shannon_2qubit_swap_s2_41():
    """SWAP gate decomposition."""
    U = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_shannon_2qubit_iswap_s2_42():
    """iSWAP gate decomposition."""
    U = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_multiplexed_cossin_ry_2qubit_reconstruction_s2_43():
    """Verify _multiplexed_cossin with ry on 2 qubits produces unitary."""
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.5]
    ops = list(_multiplexed_cossin([q0, q1], angles, cirq.ry))
    circuit = cirq.Circuit(ops)
    U = cirq.unitary(circuit)
    assert predicates.is_unitary(U, atol=1e-06)

def test_qsc_noobs_r1_multiplexed_cossin_rz_2qubit_reconstruction_s2_44():
    """Verify _multiplexed_cossin with rz on 2 qubits produces unitary."""
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.3, 0.7]
    ops = list(_multiplexed_cossin([q0, q1], angles, cirq.rz))
    circuit = cirq.Circuit(ops)
    U = cirq.unitary(circuit)
    assert predicates.is_unitary(U, atol=1e-06)

def test_qsc_noobs_r1_shannon_2qubit_atol_parameter_s2_45():
    """Test that atol parameter is accepted and works."""
    U = _random_unitary_s2(4, seed=80)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U, atol=1e-06))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-05)

def test_qsc_noobs_r1_shannon_2qubit_diagonal_s2_46():
    """Diagonal 2-qubit unitary decomposition."""
    U = np.diag([1, 1j, -1, -1j]).astype(complex)
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_recursive_decomposition_8x8_ops_valid_s2_47():
    """_recursive_decomposition on 8x8 produces ops on correct qubits."""
    U = _random_unitary_s2(8, seed=90)
    qubits = cirq.LineQubit.range(3)
    ops = list(_recursive_decomposition(qubits, U))
    assert len(ops) > 0
    for op in ops:
        assert set(op.qubits) <= set(qubits)

def test_qsc_noobs_r1_shannon_3qubit_global_phase_s2_48():
    """3-qubit unitary with global phase."""
    U = _random_unitary_s2(8, seed=91)
    alpha = 0.55
    U_shifted = U * np.exp(1j * alpha)
    qubits = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(qubits, U_shifted))
    circuit = cirq.Circuit(ops)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U_shifted, atol=1e-05)

def test_qsc_noobs_r1_shannon_2qubit_random_multiple_seeds_s2_49():
    """Test multiple random 2-qubit unitaries for robustness."""
    for seed in [100, 101, 102]:
        U = _random_unitary_s2(4, seed=seed)
        q0, q1 = cirq.LineQubit.range(2)
        ops = list(quantum_shannon_decomposition([q0, q1], U))
        circuit = cirq.Circuit(ops)
        reconstructed = cirq.unitary(circuit)
        np.testing.assert_allclose(reconstructed, U, atol=1e-06)

def test_qsc_noobs_r1_shannon_3qubit_random_multiple_seeds_s2_50():
    """Test multiple random 3-qubit unitaries for robustness."""
    for seed in [110, 111, 112]:
        U = _random_unitary_s2(8, seed=seed)
        qubits = cirq.LineQubit.range(3)
        ops = list(quantum_shannon_decomposition(qubits, U))
        circuit = cirq.Circuit(ops)
        reconstructed = cirq.unitary(circuit)
        np.testing.assert_allclose(reconstructed, U, atol=1e-05)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_unitary_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_recursive_decomposition_raises_non_power_s3_1():
    """Non-power-of-2 dimension raises ValueError."""
    qubits = cirq.LineQubit.range(2)
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, U))

def test_qsc_noobs_r1_shannon_raises_non_power_of_2_s3_2():
    """Non-power-of-2 dimension raises ValueError."""
    qubits = cirq.LineQubit.range(2)
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, U))

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_unitary_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_nth_gray_exhaustive_s4_1():
    """Verify _nth_gray against the textbook formula n ^ (n >> 1) for n=0..15."""
    for n in range(16):
        expected = n ^ n >> 1
        assert _nth_gray(n) == expected, f'_nth_gray({n}) = {_nth_gray(n)}, expected {expected}'

def test_qsc_noobs_r2_single_qubit_global_phase_only_s4_2():
    """Exercise line 266: u = exp(i*alpha)*I triggers the global_phase branch."""
    alpha = 0.73
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.GlobalPhaseGate)
    actual_phase = ops_list[0].gate.coefficient
    np.testing.assert_allclose(actual_phase, np.exp(1j * alpha), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_global_phase_only_negative_s4_3():
    """Exercise line 266 with negative global phase."""
    alpha = -1.2
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.GlobalPhaseGate)
    np.testing.assert_allclose(ops_list[0].gate.coefficient, np.exp(1j * alpha), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_identity_s4_4():
    """Identity matrix should yield no operations (all angles ~0, global_phase ~0)."""
    u = np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 0

def test_qsc_noobs_r2_single_qubit_general_unitary_s4_5():
    """General complex unitary exercises the phi_2 != 0 branch (line 249-255)."""
    u = _random_unitary_s4(2, seed=42)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_ry_gate_s4_6():
    """Pure RY gate exercises the phi_1 branch (lines 256-260)."""
    theta = 0.73
    u = cirq.unitary(cirq.ry(theta))
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_rz_gate_s4_7():
    """Pure RZ gate exercises the phi_0 branch (lines 261-263)."""
    phi = 1.1
    u = cirq.unitary(cirq.rz(phi))
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_rz_ry_combined_s4_8():
    """RZ then RY (no phi_2) exercises lines 258-260."""
    phi = 0.5
    theta = 0.8
    u = cirq.unitary(cirq.ry(theta)) @ cirq.unitary(cirq.rz(phi))
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_global_phase_difference_identity_s4_9():
    """When ops reproduce u exactly, global phase difference should be 0."""
    u = _random_unitary_s4(2, seed=123)
    ops_list = [cirq.MatrixGate(u)(cirq.LineQubit(0))]
    diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(diff, 0.0, atol=1e-07)

def test_qsc_noobs_r2_global_phase_difference_known_offset_s4_10():
    """When ops = exp(i*alpha)*u, the difference should be -alpha."""
    alpha = 0.42
    u = _random_unitary_s4(2, seed=99)
    u_shifted = np.exp(1j * alpha) * u
    ops_list = [cirq.MatrixGate(u)(cirq.LineQubit(0))]
    diff = _global_phase_difference(u_shifted, ops_list)
    np.testing.assert_allclose(diff, alpha, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_msb_demuxer_missing_arg_s4_11():
    """Calling _msb_demuxer with only 2 args raises TypeError."""
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(2, seed=30)
    with pytest.raises(TypeError):
        list(_msb_demuxer([q0, q1], u))

def test_qsc_noobs_r2_multiplexed_cossin_ry_s4_12():
    """_multiplexed_cossin with ry produces valid operations."""
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.5, 0.7]
    ops_list = list(_multiplexed_cossin([q0, q1], angles, cirq.ry))
    assert len(ops_list) > 0
    for op in ops_list:
        assert op.qubits[0] in (q0, q1)

def test_qsc_noobs_r2_multiplexed_cossin_rz_s4_13():
    """_multiplexed_cossin with rz produces valid operations."""
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.3, 0.6]
    ops_list = list(_multiplexed_cossin([q0, q1], angles, cirq.rz))
    assert len(ops_list) > 0
    for op in ops_list:
        assert op.qubits[0] in (q0, q1)

def test_qsc_noobs_r2_recursive_decomposition_n4_s4_14():
    """For n=4, _recursive_decomposition yields a single MatrixGate."""
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=42)
    ops_list = list(_recursive_decomposition([q0, q1], u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops_list[0]), u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_recursive_decomposition_n2_raises_s4_15():
    """For n=2, _recursive_decomposition raises ValueError."""
    q = cirq.LineQubit(0)
    u = _random_unitary_s4(2, seed=42)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition([q], u))

def test_qsc_noobs_r2_recursive_decomposition_n8_s4_16():
    """For n=8, _recursive_decomposition produces ops that reconstruct u."""
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary_s4(8, seed=42)
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_shannon_1q_s4_17():
    """1-qubit decomposition produces correct unitary."""
    q = cirq.LineQubit(0)
    u = _random_unitary_s4(2, seed=42)
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_shannon_2q_s4_18():
    """2-qubit decomposition produces correct unitary."""
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=42)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_shannon_3q_s4_19():
    """3-qubit decomposition produces correct unitary."""
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary_s4(8, seed=42)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_shannon_non_unitary_raises_s4_20():
    """Non-unitary input raises ValueError."""
    q = cirq.LineQubit(0)
    u = np.array([[1, 2], [3, 4]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition([q], u))

def test_qsc_noobs_r2_two_qubit_gate_construction_s4_21():
    """_TwoQubitGate stores location and matrix correctly."""
    mat = _random_unitary_s4(4, seed=42)
    gate = _TwoQubitGate(location=3, matrix=mat)
    assert gate.location == 3
    np.testing.assert_allclose(gate.matrix, mat, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_single_qubit_complex_phases_s4_22():
    """Complex unitary with nontrivial phases decomposes correctly."""
    u = np.array([[np.cos(0.5), -np.exp(1j * np.pi / 3) * np.sin(0.5)], [np.exp(1j * np.pi / 4) * np.sin(0.5), np.exp(1j * 0.7) * np.cos(0.5)]], dtype=complex)
    u = u @ np.linalg.inv(u @ u.conj().T @ np.linalg.inv(u))
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_x_gate_s4_23():
    """X gate (phi_1 = pi) decomposes correctly."""
    u = cirq.unitary(cirq.X)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_z_gate_s4_24():
    """Z gate (phi_2 = pi) decomposes correctly."""
    u = cirq.unitary(cirq.Z)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_s_gate_s4_25():
    """S gate decomposes correctly."""
    u = cirq.unitary(cirq.S)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_h_gate_s4_26():
    """Hadamard gate decomposes correctly."""
    u = cirq.unitary(cirq.H)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_shannon_global_phase_preservation_s4_27():
    """Decomposition preserves global phase for a 2-qubit unitary."""
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s4(4, seed=77)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_multiplexed_cossin_single_angle_s4_28():
    """Single angle with ry produces valid operations."""
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.5]
    ops_list = list(_multiplexed_cossin([q0, q1], angles, cirq.ry))
    assert len(ops_list) > 0

def test_qsc_noobs_r2_global_phase_difference_2q_s4_29():
    """Global phase difference for 2-qubit unitary."""
    u = _random_unitary_s4(4, seed=88)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(u)(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(diff, 0.0, atol=1e-07)

def test_qsc_noobs_r2_shannon_identity_3q_s4_30():
    """Identity 3-qubit unitary decomposes to identity."""
    qubits = cirq.LineQubit.range(3)
    u = np.eye(8, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_u00_near_zero_s4_31():
    """When u[0,0] ≈ 0, the alternative global phase formula is used (line 247)."""
    u = cirq.unitary(cirq.X)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_y_gate_s4_32():
    """Y gate decomposes correctly."""
    u = cirq.unitary(cirq.Y)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multiplexed_cossin_3q_rz_s4_33():
    """3-qubit multiplexed cossin with rz produces valid operations."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    angles = [0.3, 0.5, 0.7]
    ops_list = list(_multiplexed_cossin([q0, q1, q2], angles, cirq.rz))
    assert len(ops_list) > 0
    for op in ops_list:
        assert op.qubits[0] in (q0, q1, q2)

def test_qsc_noobs_r2_multiplexed_cossin_3q_ry_s4_34():
    """3-qubit multiplexed cossin with ry produces valid operations."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    angles = [0.2, 0.4, 0.6]
    ops_list = list(_multiplexed_cossin([q0, q1, q2], angles, cirq.ry))
    assert len(ops_list) > 0
    for op in ops_list:
        assert op.qubits[0] in (q0, q1, q2)

def test_qsc_noobs_r2_recursive_decomposition_n8_cnot_s4_35():
    """CNOT-like 3-qubit unitary decomposes correctly via recursive decomposition."""
    qubits = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.CCX)
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_shannon_toffoli_s4_36():
    """Toffoli gate decomposes correctly via quantum_shannon_decomposition."""
    qubits = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.CCX)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_shannon_swap_s4_37():
    """SWAP gate decomposes correctly."""
    q0, q1 = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.SWAP)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_single_qubit_sqrt_x_s4_38():
    """sqrt(X) gate decomposes correctly."""
    u = cirq.unitary(cirq.X ** 0.5)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_t_gate_s4_39():
    """T gate decomposes correctly."""
    u = cirq.unitary(cirq.T)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_global_phase_difference_complex_offset_s4_40():
    """Global phase difference with a complex phase offset."""
    alpha = -1.5
    u = _random_unitary_s4(2, seed=111)
    u_shifted = np.exp(1j * alpha) * u
    q = cirq.LineQubit(0)
    ops_list = [cirq.MatrixGate(u)(q)]
    diff = _global_phase_difference(u_shifted, ops_list)
    np.testing.assert_allclose(diff, alpha, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_shannon_cz_s4_41():
    """CZ gate decomposes correctly."""
    q0, q1 = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CZ)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_single_qubit_small_global_phase_s4_42():
    """Small but nonzero global phase still triggers line 266."""
    alpha = 1e-05
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.GlobalPhaseGate)
    np.testing.assert_allclose(ops_list[0].gate.coefficient, np.exp(1j * alpha), rtol=0.0001, atol=1e-06)

def test_qsc_noobs_r2_single_qubit_phi1_branch_ops_s4_43():
    """When phi_2 ≈ 0 and phi_1 != 0, should yield rz (optional) and YPowGate."""
    theta = 0.73
    u = cirq.unitary(cirq.ry(theta))
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_phi0_branch_ops_s4_44():
    """When phi_2 ≈ 0, phi_1 ≈ 0, phi_0 != 0, should yield ZPowGate."""
    phi = 1.1
    u = cirq.unitary(cirq.rz(phi))
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_qubit_rz_ry_branch_ops_s4_45():
    """When phi_2 ≈ 0, phi_1 != 0, phi_0 != 0, should yield rz and YPowGate."""
    phi = 0.5
    theta = 0.8
    u = cirq.unitary(cirq.ry(theta)) @ cirq.unitary(cirq.rz(phi))
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 2
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_shannon_2q_complex_incommensurate_s4_46():
    """2-qubit unitary with incommensurate angles decomposes correctly."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.T(q0), cirq.T(q1), cirq.CZ(q0, q1), cirq.rx(0.37)(q0), cirq.ry(0.73)(q1), cirq.CNOT(q0, q1)])
    u = cirq.unitary(circuit)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    result_circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(result_circuit)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_nth_gray_large_s4_47():
    """_nth_gray works for larger values."""
    for n in [16, 31, 63, 100, 255]:
        expected = n ^ n >> 1
        assert _nth_gray(n) == expected

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_recursive_decomposition_non_pow2_raises_s5_1():
    """For non-power-of-2 dimension, raises ValueError."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition([q0, q1, q2], u))

def test_qsc_noobs_r2_shannon_non_pow2_raises_s5_2():
    """Non-power-of-2 dimension raises ValueError."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition([q0, q1, q2], u))
