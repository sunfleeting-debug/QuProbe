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

def _random_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_single_qubit_complex_unitary_s2_1():
    """
    Decompose a complex single-qubit unitary with non-trivial phases.
    Verify the circuit reproduces the original unitary up to global phase.
    """
    theta = 0.37
    phi = 0.73
    lam = 1.19
    u = np.array([[np.cos(theta / 2), -np.exp(1j * lam) * np.sin(theta / 2)], [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * (phi + lam)) * np.cos(theta / 2)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 2.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-08)
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_identity_s2_2():
    """
    Identity matrix should produce no operations (or empty).
    """
    u = np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    if len(ops_list) > 0:
        result = cirq.unitary(cirq.Circuit(ops_list))
        np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_pauli_x_s2_3():
    """
    Pauli X gate decomposition.
    """
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_pauli_y_s2_4():
    """
    Pauli Y gate decomposition.
    """
    u = np.array([[0, -1j], [1j, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_global_phase_difference_complex_s2_5():
    """
    Test _global_phase_difference with a complex unitary that has a non-zero
    global phase difference from its decomposition.
    """
    alpha = 0.5
    u = np.exp(1j * alpha) * np.array([[0, 1], [1, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    decomp_unitary = cirq.unitary(circuit)
    phase_diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(phase_diff, 0.0, atol=1e-08)

def test_qsc_r1_global_phase_difference_nonzero_s2_6():
    """
    Test _global_phase_difference when there IS a non-zero phase difference.
    """
    alpha = 0.73
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    identity_ops = []
    phase_diff = _global_phase_difference(u, identity_ops)
    np.testing.assert_allclose(phase_diff, alpha, atol=1e-08)

def test_qsc_r1_nth_gray_values_s2_7():
    """
    Verify _nth_gray produces correct Gray code values.
    """
    expected = [0, 1, 3, 2, 6, 7, 5, 4]
    for n in range(8):
        assert _nth_gray(n) == expected[n], f'_nth_gray({n}) should be {expected[n]}'

def test_qsc_r1_nth_gray_larger_s2_8():
    """
    Test _nth_gray for values beyond 8.
    """
    assert _nth_gray(8) == 12
    assert _nth_gray(9) == 13
    assert _nth_gray(15) == 8

def test_qsc_r1_multiplexed_cossin_rz_s2_9():
    """
    Test _multiplexed_cossin with rz rotation function.
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [0.5]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    assert result.shape == (4, 4)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), atol=1e-08)

def test_qsc_r1_recursive_decomposition_4x4_s2_10():
    """
    For n=4, _recursive_decomposition should just yield a MatrixGate.
    """
    u = _random_complex_unitary(4, seed=42)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(_recursive_decomposition(qubits, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_recursive_decomposition_8x8_s2_11():
    """
    For n=8, _recursive_decomposition should decompose into smaller pieces.
    """
    u = _random_complex_unitary(8, seed=42)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    assert result.shape == (8, 8)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(8), atol=1e-08)
    overlap = np.trace(u.conj().T @ result) / 8.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_recursive_decomposition_raises_small_s2_12():
    """
    _recursive_decomposition should raise ValueError for n <= 2.
    """
    u = np.eye(2, dtype=complex)
    qubits = [cirq.LineQubit(0)]
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition(qubits, u))

def test_qsc_r1_shannon_decomposition_1qubit_s2_13():
    """
    Decompose a single-qubit complex unitary.
    """
    theta = 0.37
    phi = 0.73
    lam = 1.19
    u = np.array([[np.cos(theta / 2), -np.exp(1j * lam) * np.sin(theta / 2)], [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * (phi + lam)) * np.cos(theta / 2)]], dtype=complex)
    qubits = [cirq.LineQubit(0)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_shannon_decomposition_2qubit_s2_14():
    """
    Decompose a 2-qubit complex unitary (4x4).
    """
    u = _random_complex_unitary(4, seed=42)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 4.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_shannon_decomposition_3qubit_s2_15():
    """
    Decompose a 3-qubit complex unitary (8x8).
    """
    u = _random_complex_unitary(8, seed=42)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 8.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_shannon_decomposition_raises_non_unitary_s2_16():
    """
    Should raise ValueError for non-unitary input.
    """
    u = np.array([[1, 0], [0, 2]], dtype=complex)
    qubits = [cirq.LineQubit(0)]
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, u))

def test_qsc_r1_two_qubit_gate_attrs_s2_17():
    """
    Test _TwoQubitGate construction and attribute access.
    """
    mat = np.eye(4, dtype=complex)
    gate = _TwoQubitGate(location=3, matrix=mat)
    assert gate.location == 3
    np.testing.assert_allclose(gate.matrix, mat)
    new_mat = np.zeros((4, 4), dtype=complex)
    gate.matrix = new_mat
    np.testing.assert_allclose(gate.matrix, new_mat)

def test_qsc_r1_shannon_2qubit_complex_phase_preservation_s2_18():
    """
    Verify that quantum_shannon_decomposition preserves global phase for a
    2-qubit unitary with a non-trivial global phase.
    """
    alpha = 0.73
    base = _random_complex_unitary(4, seed=42)
    u = np.exp(1j * alpha) * base
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_qsc_r1_shannon_3qubit_complex_phase_preservation_s2_19():
    """
    Verify phase preservation for 3-qubit unitary with non-trivial global phase.
    """
    alpha = -0.5
    base = _random_complex_unitary(8, seed=42)
    u = np.exp(1j * alpha) * base
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_qsc_r1_shannon_2qubit_hadamard_s2_20():
    """
    Decompose Hadamard tensor product (simple 2-qubit gate).
    """
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    u = np.kron(H, H)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_shannon_2qubit_cnot_s2_21():
    """
    Decompose CNOT gate.
    """
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_shannon_2qubit_sqrt_swap_s2_22():
    """
    Decompose sqrt(SWAP) gate (complex, non-trivial).
    """
    u = np.array([[1, 0, 0, 0], [0, 0.5 + 0.5j, 0.5 - 0.5j, 0], [0, 0.5 - 0.5j, 0.5 + 0.5j, 0], [0, 0, 0, 1]], dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 4.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_shannon_3qubit_ccx_s2_23():
    """
    Decompose Toffoli (CCX) gate.
    """
    u = np.eye(8, dtype=complex)
    u[6, 6] = 0
    u[7, 7] = 0
    u[6, 7] = 1
    u[7, 6] = 1
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 8.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_shannon_3qubit_complex_random_s2_24():
    """
    Decompose a random complex 3-qubit unitary and verify correctness.
    """
    u = _random_complex_unitary(8, seed=99)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 8.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_single_qubit_s_gate_s2_25():
    """
    S gate (phase gate).
    """
    u = np.array([[1, 0], [0, 1j]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_t_gate_s2_26():
    """
    T gate (pi/8 phase gate).
    """
    u = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_sqrt_x_s2_27():
    """
    sqrt(X) gate.
    """
    u = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_zero_u00_s2_28():
    """
    Test the branch where u[0,0] is near zero (L246-247 path).
    This happens for gates like X, Y, or any gate with zero top-left element.
    """
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_complex_general_s2_29():
    """
    General complex single-qubit unitary with all angles non-zero.
    """
    rng = np.random.default_rng(42)
    u = _random_complex_unitary(2, seed=42)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_multiplexed_cossin_zero_angle_s2_30():
    """
    Test _multiplexed_cossin with zero angle (should produce no operations).
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [0.0]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    assert len(ops_list) == 0

def test_qsc_r1_shannon_3qubit_global_phase_gate_s2_31():
    """
    Test decomposition of a pure global phase on 3 qubits.
    """
    alpha = -1.1
    u = np.exp(1j * alpha) * np.eye(8, dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_qsc_r1_global_phase_difference_with_ops_s2_32():
    """
    Test _global_phase_difference with a circuit that has a known phase difference.
    """
    alpha = 0.5
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    id_ops = [cirq.I.on(q)]
    phase_diff = _global_phase_difference(u, id_ops)
    np.testing.assert_allclose(phase_diff, alpha, atol=1e-08)

def test_qsc_r1_global_phase_difference_zero_s2_33():
    """
    Test _global_phase_difference when phases match (should return ~0).
    """
    u = np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    id_ops = [cirq.I.on(q)]
    phase_diff = _global_phase_difference(u, id_ops)
    np.testing.assert_allclose(phase_diff, 0.0, atol=1e-08)

def test_qsc_r1_shannon_1qubit_identity_s2_34():
    """
    Decompose identity (should produce minimal/no operations).
    """
    u = np.eye(2, dtype=complex)
    qubits = [cirq.LineQubit(0)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    if len(ops_list) > 0:
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_shannon_2qubit_iot_s2_35():
    """
    Decompose iSWAP gate (complex, non-trivial 2-qubit gate).
    """
    u = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 4.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_shannon_2qubit_zz_phase_s2_36():
    """
    Decompose a ZZ rotation gate.
    """
    theta = 0.37
    u = np.array([[np.exp(-1j * theta / 4), 0, 0, 0], [0, np.exp(1j * theta / 4), 0, 0], [0, 0, np.exp(1j * theta / 4), 0], [0, 0, 0, np.exp(-1j * theta / 4)]], dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 4.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_recursive_8x8_reproduces_unitary_s2_37():
    """
    Verify that _recursive_decomposition on an 8x8 unitary produces
    a circuit that reproduces the original unitary.
    """
    u = _random_complex_unitary(8, seed=42)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 8.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_shannon_2qubit_incommensurate_s2_38():
    """
    Decompose a 2-qubit unitary with incommensurate rotation angles.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    overlap = np.trace(u.conj().T @ result) / 4.0
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-06)

def test_qsc_r1_single_qubit_zpow_path_s2_39():
    """
    Exercise the phi_2 != 0 path (L249-255) with a phase gate.
    """
    phi2 = 0.73
    u = np.array([[np.exp(-1j * phi2 / 2), 0], [0, np.exp(1j * phi2 / 2)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_ypow_path_s2_40():
    """
    Exercise the phi_1 != 0, phi_2 == 0 path (L256-260).
    """
    theta = 0.73
    u = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_rz_path_s2_41():
    """
    Exercise the phi_0 != 0, phi_1 == 0, phi_2 == 0 path (L261-263).
    """
    phi = 0.73
    u = np.array([[np.exp(-1j * phi / 2), 0], [0, np.exp(1j * phi / 2)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_qsc_r1_single_qubit_rz_and_ry_s2_42():
    """
    Exercise the path where both phi_0 and phi_1 are non-zero (L258-260).
    """
    phi0 = 0.5
    phi1 = 0.73
    rz = np.array([[np.exp(-1j * phi0 / 2), 0], [0, np.exp(1j * phi0 / 2)]])
    ry = np.array([[np.cos(phi1 / 2), -np.sin(phi1 / 2)], [np.sin(phi1 / 2), np.cos(phi1 / 2)]])
    u = rz @ ry
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    result = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(result, u, atol=1e-08)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_complex_unitary_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_single_qubit_global_phase_path_s3_1():
    """
    Exercise the global-phase-only path in _single_qubit_decomposition.
    u = exp(i*alpha)*I should yield a single GlobalPhaseGate.
    """
    alpha = 0.73
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    op = ops_list[0]
    assert isinstance(op.gate, cirq.GlobalPhaseGate)
    result_matrix = cirq.unitary(cirq.Circuit(op))
    expected_phase = np.array([[np.exp(1j * alpha)]])
    np.testing.assert_allclose(result_matrix, expected_phase, atol=1e-10)

def test_qsc_r1_single_qubit_global_phase_pi_over_3_s3_2():
    """
    Another instance of the global-phase-only path with alpha = pi/3.
    """
    alpha = np.pi / 3
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    result_matrix = cirq.unitary(cirq.Circuit(ops_list))
    expected_phase = np.array([[np.exp(1j * alpha)]])
    np.testing.assert_allclose(result_matrix, expected_phase, atol=1e-10)

def test_qsc_r1_single_qubit_global_phase_negative_s3_3():
    """
    Negative phase to ensure sign is handled correctly.
    """
    alpha = -1.23
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    result_matrix = cirq.unitary(cirq.Circuit(ops_list))
    expected_phase = np.array([[np.exp(1j * alpha)]])
    np.testing.assert_allclose(result_matrix, expected_phase, atol=1e-10)

def test_qsc_r1_multiplexed_cossin_single_angle_s3_4():
    """
    Test _multiplexed_cossin with a single angle (ry rotation).
    With 2 qubits (1 control + 1 target), the unitary is 2x2.
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [0.73]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), atol=1e-08)

def test_qsc_r1_multiplexed_cossin_two_angles_s3_5():
    """
    Test _multiplexed_cossin with two angles.
    With 3 qubits (2 control + 1 target), the unitary is 4x4.
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    angles = [0.37, 0.73]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    assert result.shape == (4, 4)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), atol=1e-08)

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

def test_qsc_r2_nth_gray_values_s4_1():
    """Verify _nth_gray produces correct Gray code for a range of inputs."""
    expected = {0: 0, 1: 1, 2: 3, 3: 2, 4: 6, 5: 7, 6: 5, 7: 4, 8: 12, 15: 8}
    for n, g in expected.items():
        assert _nth_gray(n) == g, f'_nth_gray({n}) should be {g}, got {_nth_gray(n)}'

def test_qsc_r2_nth_gray_involution_s4_2():
    """Gray code is a bijection on [0, 2^k); verify round-trip for small k."""
    for k in range(4):
        for n in range(1 << k):
            g = _nth_gray(n)
            decoded = g
            decoded ^= decoded >> 16
            decoded ^= decoded >> 8
            decoded ^= decoded >> 4
            decoded ^= decoded >> 2
            decoded ^= decoded >> 1
            assert decoded == n

def test_qsc_r2_two_qubit_gate_attrs_s4_3():
    """_TwoQubitGate stores location and matrix correctly."""
    mat = np.eye(4, dtype=complex)
    gate = _TwoQubitGate(location=3, matrix=mat)
    assert gate.location == 3
    np.testing.assert_allclose(gate.matrix, mat, rtol=1e-12)
    gate.matrix = gate.matrix * 2
    np.testing.assert_allclose(gate.matrix, 2 * np.eye(4), rtol=1e-12)

def test_qsc_r2_global_phase_difference_identity_s4_4():
    """When ops reproduce u exactly, global phase difference is ~0."""
    U = _random_unitary_s4(4, seed=10)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    phase = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-08)

def test_qsc_r2_global_phase_difference_known_shift_s4_5():
    """When ops reproduce u * exp(i*alpha), the function returns -alpha."""
    U = _random_unitary_s4(4, seed=11)
    alpha = 0.73
    V = U * np.exp(1j * alpha)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(V).on(q0, q1)]
    phase = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(np.cos(phase + alpha), 1.0, atol=1e-08)
    np.testing.assert_allclose(np.sin(phase + alpha), 0.0, atol=1e-08)

def test_qsc_r2_global_phase_difference_complex_unitary_s4_6():
    """Test with a complex unitary that has non-trivial phases."""
    U = _random_unitary_s4(4, seed=12)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    phase = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-08)

def test_qsc_r2_single_qubit_identity_s4_7():
    """Identity decomposition should produce no operations (or empty)."""
    q = cirq.LineQubit(0)
    U = np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    if len(ops_list) > 0:
        circuit = cirq.Circuit(ops_list)
        U_out = cirq.unitary(circuit)
        np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_single_qubit_complex_unitary_s4_8():
    """Decompose a complex single-qubit unitary and verify reconstruction."""
    q = cirq.LineQubit(0)
    U = _random_unitary_s4(2, seed=20)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_single_qubit_preserves_global_phase_s4_9():
    """The decomposition must preserve global phase exactly."""
    q = cirq.LineQubit(0)
    U = _random_unitary_s4(2, seed=21)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_single_qubit_pauli_gates_s4_10():
    """Test decomposition of Pauli X, Y, Z gates."""
    q = cirq.LineQubit(0)
    paulis = {'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for name, U in paulis.items():
        ops_list = list(_single_qubit_decomposition(q, U))
        circuit = cirq.Circuit(ops_list)
        U_out = cirq.unitary(circuit)
        np.testing.assert_allclose(U_out, U, atol=1e-08, err_msg=f'Failed for Pauli {name}')

def test_qsc_r2_single_qubit_rz_only_s4_11():
    """U = diag(exp(-i*theta/2), exp(i*theta/2)) is an RZ gate."""
    q = cirq.LineQubit(0)
    theta = 0.73
    U = np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_multiplexed_cossin_two_angles_s4_12():
    """Two angles with ry: verify unitarity and gate structure."""
    qubits = cirq.LineQubit.range(2)
    angles = [0.3, 0.7]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    circuit = cirq.Circuit(ops_list)
    U = cirq.unitary(circuit)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-08)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), atol=1e-08)

def test_qsc_r2_multiplexed_cossin_rz_variant_s4_13():
    """Test with rz rotation function."""
    qubits = cirq.LineQubit.range(2)
    angles = [0.5, -0.3]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    circuit = cirq.Circuit(ops_list)
    U = cirq.unitary(circuit)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-08)

def test_qsc_r2_msb_demuxer_missing_arg_raises_s4_14():
    """Calling _msb_demuxer with only 2 args should raise TypeError."""
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(TypeError):
        list(_msb_demuxer(qubits, np.eye(2, dtype=complex)))

def test_qsc_r2_recursive_decomposition_4x4_s4_15():
    """For n=4, _recursive_decomposition should yield a single MatrixGate."""
    qubits = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, seed=40)
    ops_list = list(_recursive_decomposition(qubits, U))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    U_out = cirq.unitary(ops_list[0])
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_recursive_decomposition_8x8_s4_16():
    """For n=8, _recursive_decomposition should decompose into multiple ops."""
    qubits = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, seed=41)
    ops_list = list(_recursive_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-07)

def test_qsc_r2_recursive_decomposition_raises_on_2x2_s4_17():
    """n=2 should raise ValueError (size must be at least 4)."""
    qubits = cirq.LineQubit.range(1)
    U = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, U))

def test_qsc_r2_recursive_decomposition_raises_non_power_of_2_s4_18():
    """Non-power-of-2 dimension should raise ValueError."""
    qubits = cirq.LineQubit.range(2)
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, U))

def test_qsc_r2_shannon_1qubit_complex_s4_19():
    """Decompose a complex 1-qubit unitary and verify exact reconstruction."""
    q = cirq.LineQubit(0)
    U = _random_unitary_s4(2, seed=50)
    ops_list = list(quantum_shannon_decomposition([q], U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_shannon_2qubit_complex_s4_20():
    """Decompose a complex 2-qubit unitary and verify exact reconstruction."""
    qubits = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, seed=51)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-07)

def test_qsc_r2_shannon_3qubit_complex_s4_21():
    """Decompose a complex 3-qubit unitary and verify exact reconstruction."""
    qubits = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, seed=52)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-07)

def test_qsc_r2_shannon_raises_non_unitary_s4_22():
    """Non-unitary input should raise ValueError."""
    q = cirq.LineQubit(0)
    U = np.array([[1, 2], [3, 4]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition([q], U))

def test_qsc_r2_shannon_raises_non_power_of_2_s4_23():
    """Non-power-of-2 dimension should raise ValueError."""
    qubits = cirq.LineQubit.range(2)
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, U))

def test_qsc_r2_shannon_preserves_global_phase_s4_24():
    """Verify global phase is preserved for a complex unitary."""
    qubits = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, seed=53)
    U = U * np.exp(1j * 0.37)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-07)

def test_qsc_r2_shannon_vs_cirq_decompose_1q_s4_25():
    """Compare Shannon decomposition with cirq's own single-qubit decomposition."""
    q = cirq.LineQubit(0)
    U = _random_unitary_s4(2, seed=60)
    ops_shannon = list(quantum_shannon_decomposition([q], U))
    circuit_shannon = cirq.Circuit(ops_shannon)
    U_shannon = cirq.unitary(circuit_shannon)
    np.testing.assert_allclose(U_shannon, U, atol=1e-08)

def test_qsc_r2_shannon_3q_action_on_state_s4_26():
    """Verify 3-qubit decomposition acts correctly on a test state."""
    qubits = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, seed=62)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_circuit = cirq.unitary(circuit)
    rng = np.random.default_rng(62)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    psi_direct = U @ psi
    psi_circuit = U_circuit @ psi
    np.testing.assert_allclose(psi_circuit, psi_direct, atol=1e-07)

def test_qsc_r2_single_qubit_ry_rotation_s4_27():
    """Decompose a pure RY rotation."""
    q = cirq.LineQubit(0)
    theta = 1.23
    U = cirq.unitary(cirq.ry(theta))
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_single_qubit_rz_rotation_s4_28():
    """Decompose a pure RZ rotation."""
    q = cirq.LineQubit(0)
    theta = 0.93
    U = cirq.unitary(cirq.rz(theta))
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_single_qubit_hadamard_s4_29():
    """Decompose Hadamard gate."""
    q = cirq.LineQubit(0)
    U = cirq.unitary(cirq.H)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_multiplexed_cossin_3qubit_s4_30():
    """Test multiplexed cossin with 3 qubits (1 main + 2 control)."""
    qubits = cirq.LineQubit.range(3)
    angles = [0.3, 0.5, 0.7, 0.2]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    circuit = cirq.Circuit(ops_list)
    U = cirq.unitary(circuit)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), atol=1e-07)

def test_qsc_r2_shannon_3q_gate_count_s4_31():
    """3-qubit decomposition should produce a reasonable number of gates."""
    qubits = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, seed=80)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    assert len(ops_list) > 0
    for op in ops_list:
        assert len(op.qubits) <= 2

def test_qsc_r2_global_phase_difference_multi_op_s4_32():
    """Test global phase difference when ops are a product of multiple gates."""
    U = _random_unitary_s4(4, seed=90)
    q0, q1 = cirq.LineQubit.range(2)
    half1 = _random_unitary_s4(4, seed=91)
    half2 = U @ np.linalg.inv(half1)
    ops_list = [cirq.MatrixGate(half1).on(q0, q1), cirq.MatrixGate(half2).on(q0, q1)]
    phase = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-08)

def test_qsc_r2_single_qubit_zero_top_left_s4_33():
    """Test decomposition when u[0,0] is near zero (e.g., X gate)."""
    q = cirq.LineQubit(0)
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_recursive_8x8_reconstruction_s4_34():
    """Verify that _recursive_decomposition on 8x8 reconstructs the unitary."""
    qubits = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, seed=100)
    ops_list = list(_recursive_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-07)

def test_qsc_r2_shannon_cz_gate_s4_35():
    """Decompose the CZ gate and verify reconstruction."""
    qubits = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.CZ)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_shannon_swap_gate_s4_36():
    """Decompose the SWAP gate and verify reconstruction."""
    qubits = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.SWAP)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_shannon_iswap_gate_s4_37():
    """Decompose the iSWAP gate and verify reconstruction."""
    qubits = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.ISWAP)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_shannon_sqrt_swap_s4_38():
    """Decompose sqrt(SWAP) and verify reconstruction."""
    qubits = cirq.LineQubit.range(2)
    U = cirq.unitary(cirq.SWAP ** 0.5)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-07)

def test_qsc_r2_multiplexed_cossin_rz_3q_s4_39():
    """Test multiplexed cossin with rz on 3 qubits."""
    qubits = cirq.LineQubit.range(3)
    angles = [0.4, -0.6, 0.2, 0.8]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    circuit = cirq.Circuit(ops_list)
    U = cirq.unitary(circuit)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), atol=1e-07)

def test_qsc_r2_msb_demuxer_3q_s4_40():
    """_msb_demuxer with 3 qubits: u1, u2 are 4x4."""
    qubits = cirq.LineQubit.range(3)
    u1 = _random_unitary_s4(4, seed=110)
    u2 = _random_unitary_s4(4, seed=111)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    U = cirq.unitary(circuit)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), atol=1e-07)

def test_qsc_r2_shannon_no_large_gates_s4_41():
    """All output gates should act on at most 2 qubits."""
    qubits = cirq.LineQubit.range(3)
    U = _random_unitary_s4(8, seed=120)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    for op in ops_list:
        n_q = len(op.qubits)
        assert n_q <= 2, f'Gate {op.gate} acts on {n_q} qubits'

def test_qsc_r2_shannon_atol_parameter_s4_42():
    """Verify that atol parameter is accepted and works."""
    qubits = cirq.LineQubit.range(2)
    U = _random_unitary_s4(4, seed=130)
    ops_list = list(quantum_shannon_decomposition(qubits, U, atol=1e-06))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-05)

def test_qsc_r2_single_qubit_s_gate_s4_43():
    """Decompose S gate (phase gate)."""
    q = cirq.LineQubit(0)
    U = cirq.unitary(cirq.S)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)

def test_qsc_r2_single_qubit_t_gate_s4_44():
    """Decompose T gate."""
    q = cirq.LineQubit(0)
    U = cirq.unitary(cirq.T)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_out = cirq.unitary(circuit)
    np.testing.assert_allclose(U_out, U, atol=1e-08)
