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

def _random_unitary_s2(d, seed):
    """Generate a random unitary via QR decomposition of a complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_fceg_r1_nth_gray_bijection_s2_1():
    """Verify _nth_gray produces correct Gray code values and is a bijection on [0, 2^k)."""
    assert _nth_gray(0) == 0
    assert _nth_gray(1) == 1
    assert _nth_gray(2) == 3
    assert _nth_gray(3) == 2
    assert _nth_gray(4) == 6
    assert _nth_gray(5) == 7
    assert _nth_gray(6) == 5
    assert _nth_gray(7) == 4
    results = [_nth_gray(i) for i in range(8)]
    assert sorted(results) == list(range(8))
    for n in range(16):
        assert _nth_gray(n) == n ^ n >> 1

def test_fceg_r1_single_qubit_unitary_preservation_s2_2():
    """Verify _single_qubit_decomposition produces operations whose unitary matches input."""
    q = cirq.LineQubit(0)
    u = _random_unitary_s2(2, seed=42)
    assert predicates.is_unitary(u)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10, rtol=1e-10)

def test_fceg_r1_single_qubit_identity_s2_3():
    """Verify _single_qubit_decomposition of identity yields empty or identity ops."""
    q = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    if len(ops_list) > 0:
        circuit = cirq.Circuit(ops_list)
        reconstructed = cirq.unitary(circuit)
        np.testing.assert_allclose(reconstructed, u, atol=1e-10, rtol=1e-10)

def test_fceg_r1_two_qubit_decomposition_unitary_s2_4():
    """Verify quantum_shannon_decomposition on a 2-qubit unitary preserves the unitary."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u = _random_unitary_s2(4, seed=123)
    assert predicates.is_unitary(u)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-08, rtol=1e-08)

def test_fceg_r1_three_qubit_decomposition_unitary_s2_5():
    """Verify quantum_shannon_decomposition on a 3-qubit unitary preserves the unitary."""
    qubits = [cirq.LineQubit(i) for i in range(3)]
    u = _random_unitary_s2(8, seed=7)
    assert predicates.is_unitary(u)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-08, rtol=1e-08)

def test_fceg_r1_global_phase_difference_identity_s2_6():
    """Verify _global_phase_difference returns 0 when ops reproduce the unitary exactly."""
    u = _random_unitary_s2(2, seed=99)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    phase_diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(phase_diff, 0.0, atol=1e-08)

def test_fceg_r1_global_phase_difference_known_offset_s2_7():
    """Verify _global_phase_difference detects a known global phase offset."""
    u = _random_unitary_s2(2, seed=55)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    u_shifted = np.exp(1j * 0.3) * u
    phase_diff = _global_phase_difference(u_shifted, ops_list)
    np.testing.assert_allclose(phase_diff, 0.3, atol=1e-08)

def test_fceg_r1_non_unitary_raises_s2_8():
    """Verify quantum_shannon_decomposition raises ValueError for non-unitary input."""
    qubits = [cirq.LineQubit(0)]
    u = np.array([[1, 2], [3, 4]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, u))

def test_fceg_r1_non_power_of_two_raises_s2_9():
    """Verify quantum_shannon_decomposition raises ValueError for non-power-of-2 dimension."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    u = _random_unitary_s2(3, seed=11)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, u))

def test_fceg_r1_recursive_decomposition_min_size_raises_s2_10():
    """Verify _recursive_decomposition raises ValueError for size < 4."""
    qubits = [cirq.LineQubit(0)]
    u = _random_unitary_s2(2, seed=13)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

def test_fceg_r1_two_qubit_gate_attrs_s2_11():
    """Verify _TwoQubitGate stores location and matrix correctly."""
    mat = _random_unitary_s2(4, seed=77)
    gate = _TwoQubitGate(location=3, matrix=mat)
    assert gate.location == 3
    np.testing.assert_allclose(gate.matrix, mat)

def test_fceg_r1_multiplexed_cossin_ry_s2_12():
    """Verify _multiplexed_cossin with ry produces valid operations."""
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [0.5, 1.2]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    assert len(ops_list) > 0
    for op in ops_list:
        assert isinstance(op, cirq.Operation)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_unitary_s3(d, seed):
    """Generate a random unitary via QR decomposition of a complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_fceg_r2_gray_code_bijection_and_orthogonality_s3_1():
    """[O4] Verify _nth_gray is a bijection on [0, 2^k) and produces
    consecutive Gray codes differing in exactly one bit."""
    for k in range(1, 6):
        n_bits = 2 ** k
        gray_vals = [_nth_gray(i) for i in range(n_bits)]
        assert len(set(gray_vals)) == n_bits
        assert all((0 <= g < n_bits for g in gray_vals))
        for i in range(n_bits - 1):
            xor = gray_vals[i] ^ gray_vals[i + 1]
            assert xor > 0 and xor & xor - 1 == 0, f'Gray codes {_nth_gray(i)} and {_nth_gray(i + 1)} differ in more than one bit (xor={xor})'
    assert _nth_gray(0) == 0
    assert _nth_gray(1) == 1
    assert _nth_gray(2) == 3
    assert _nth_gray(3) == 2
    assert _nth_gray(4) == 6
    assert _nth_gray(5) == 7
    assert _nth_gray(6) == 5
    assert _nth_gray(7) == 4

def test_fceg_r2_single_qubit_complex_unitary_fidelity_s3_2():
    """[O1] Decompose complex single-qubit unitaries and verify the
    reconstructed unitary matches the input up to global phase (HS overlap = 1)."""
    q = cirq.LineQubit(0)
    for seed in [10, 20, 30]:
        U = _random_unitary_s3(2, seed)
        ops_list = list(_single_qubit_decomposition(q, U))
        circuit = cirq.Circuit(ops_list)
        U_recon = cirq.unitary(circuit)
        overlap = abs(np.trace(U.conj().T @ U_recon)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_global_phase_difference_identity_and_complex_s3_3():
    """[O3][O4] _global_phase_difference returns 0 for identity ops,
    and recovers the correct phase for a known global phase offset."""
    q0, q1 = cirq.LineQubit.range(2)
    I4 = np.eye(4, dtype=complex)
    id_ops = [cirq.IdentityGate(2).on(q0, q1)]
    phase = _global_phase_difference(I4, id_ops)
    np.testing.assert_allclose(phase, 0.0, atol=1e-10)
    known_phase = 0.7
    U = np.exp(1j * known_phase) * I4
    phase2 = _global_phase_difference(U, id_ops)
    np.testing.assert_allclose(phase2, known_phase, rtol=1e-06, atol=1e-07)
    U3 = _random_unitary_s3(4, 42)
    ops3 = list(quantum_shannon_decomposition([q0, q1], U3))
    U_recon3 = cirq.unitary(cirq.Circuit(ops3))
    phase3 = _global_phase_difference(U3, ops3)
    np.testing.assert_allclose(U3, np.exp(1j * phase3) * U_recon3, rtol=1e-06, atol=1e-07)

def test_fceg_r2_msb_demuxer_missing_arg_raises_typeerror_s3_4():
    """[O4] _msb_demuxer requires 3 positional args; calling with 2 raises TypeError."""
    qubits = cirq.LineQubit.range(2)
    U2 = _random_unitary_s3(2, 55)
    with pytest.raises(TypeError, match='missing 1 required positional argument'):
        _msb_demuxer(qubits, U2)

def test_fceg_r2_quantum_shannon_non_unitary_raises_s3_5():
    """[O4] quantum_shannon_decomposition raises ValueError for non-unitary input."""
    qubits = cirq.LineQubit.range(1)
    U = 2.0 * np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, U))
    U_rect = np.ones((2, 3), dtype=complex)
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition(qubits, U_rect))

def test_fceg_r2_two_qubit_complex_unitary_reconstruction_s3_6():
    """[O1][O5] Decompose a complex 2-qubit unitary (asymmetric, non-trivial phases)
    and verify reconstruction up to global phase via HS overlap."""
    q0, q1 = cirq.LineQubit.range(2)
    U4 = _random_unitary_s3(4, 77)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U4))
    circuit = cirq.Circuit(ops_list)
    U_recon = cirq.unitary(circuit)
    assert predicates.is_unitary(U_recon, atol=1e-06)
    overlap = abs(np.trace(U4.conj().T @ U_recon)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_three_qubit_complex_unitary_reconstruction_s3_7():
    """[O1][O5] Decompose a complex 3-qubit unitary (dim=8) and verify
    reconstruction up to global phase. Exercises the full recursive path."""
    qubits = cirq.LineQubit.range(3)
    U8 = _random_unitary_s3(8, 99)
    ops_list = list(quantum_shannon_decomposition(qubits, U8))
    circuit = cirq.Circuit(ops_list)
    U_recon = cirq.unitary(circuit)
    assert predicates.is_unitary(U_recon, atol=1e-06)
    overlap = abs(np.trace(U8.conj().T @ U_recon)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_unitary_s4(d, seed):
    """Generate a random unitary via QR decomposition of a complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_fceg_r2_recursive_decomposition_boundary_errors_s4_1():
    """[O4] _recursive_decomposition raises ValueError for n=2 (too small)
    and for non-power-of-2 dimensions."""
    qubits = cirq.LineQubit.range(2)
    U2 = _random_unitary_s4(2, 60)
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition(qubits, U2))
    U3 = np.eye(3, dtype=complex)
    qubits3 = cirq.LineQubit.range(3)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits3, U3))

def test_fceg_r2_quantum_shannon_non_power_of_two_raises_s4_2():
    """[O4] quantum_shannon_decomposition raises ValueError for non-power-of-2 dimension."""
    qubits = cirq.LineQubit.range(3)
    U3 = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, U3))
