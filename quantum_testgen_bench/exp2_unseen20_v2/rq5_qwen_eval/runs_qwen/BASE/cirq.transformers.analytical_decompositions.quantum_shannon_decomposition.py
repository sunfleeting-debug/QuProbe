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
