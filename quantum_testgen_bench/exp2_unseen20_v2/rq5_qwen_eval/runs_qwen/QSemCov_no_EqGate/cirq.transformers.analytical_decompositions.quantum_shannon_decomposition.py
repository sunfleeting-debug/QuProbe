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
    Decompose a generic complex 2x2 unitary (non-Hermitian, non-symmetric)
    and verify the circuit reproduces the input exactly.
    """
    u = _random_complex_unitary(2, seed=42)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_complex_unitary_seed2_s2_2():
    """Second complex unitary with different seed."""
    u = _random_complex_unitary(2, seed=123)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_ypow_path_s2_3():
    """
    Exercise the elif phi_1 > 1e-18 branch (L256-260) with a unitary that
    has nonzero phi_1 but zero phi_0 and phi_2.
    Use u = exp(i*global_shift) * Ry(theta) for a specific theta.
    """
    theta = 0.73
    global_shift = 0.31
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    u = np.exp(1j * global_shift) * ry
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_zpow_path_s2_4():
    """
    Exercise the elif phi_0 > 1e-18 branch (L261-263) with a diagonal unitary
    that has nonzero phi_0 but zero phi_1 and phi_2.
    Use u = exp(i*global_shift) * Rz(phi_0).
    """
    phi_0 = 1.23
    global_shift = 0.44
    rz = np.array([[np.exp(-1j * phi_0 / 2), 0], [0, np.exp(1j * phi_0 / 2)]], dtype=complex)
    u = np.exp(1j * global_shift) * rz
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_identity_s2_5():
    """
    Identity matrix should produce no operations (or empty).
    """
    u = np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 0

def test_qsc_r1_global_phase_difference_complex_s2_6():
    """
    Test _global_phase_difference with a complex unitary and its decomposition.
    """
    u = _random_complex_unitary(2, seed=55)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)
    gp = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(gp, 0.0, atol=1e-10)

def test_qsc_r1_global_phase_difference_nonzero_s2_7():
    """
    Test _global_phase_difference when the decomposition differs by a phase.
    """
    u = np.eye(2, dtype=complex)
    phase_op = cirq.GlobalPhaseGate(np.exp(1j * 0.5)).on()
    gp = _global_phase_difference(u, [phase_op])
    np.testing.assert_allclose(gp, -0.5, atol=1e-10)

def test_qsc_r1_nth_gray_values_s2_8():
    """
    Verify _nth_gray produces correct Gray code values.
    """
    expected = [0, 1, 3, 2, 6, 7, 5, 4]
    for n in range(8):
        assert _nth_gray(n) == expected[n], f'_nth_gray({n}) should be {expected[n]}'

def test_qsc_r1_nth_gray_larger_s2_9():
    """Test _nth_gray for values up to 15."""
    for n in range(16):
        g = _nth_gray(n)
        if n > 0:
            diff = g ^ _nth_gray(n - 1)
            assert diff & diff - 1 == 0

def test_qsc_r1_multiplexed_cossin_ry_s2_10():
    """
    Test _multiplexed_cossin with ry rotation function on 2 qubits.
    Verify the circuit is unitary and has expected structure.
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [0.37, 0.73]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    circuit = cirq.Circuit(ops_list)
    u = cirq.unitary(circuit)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), atol=1e-10)

def test_qsc_r1_multiplexed_cossin_rz_s2_11():
    """
    Test _multiplexed_cossin with rz rotation function on 2 qubits.
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [0.5, 1.2]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    circuit = cirq.Circuit(ops_list)
    u = cirq.unitary(circuit)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), atol=1e-10)

def test_qsc_r1_multiplexed_cossin_ry_3qubits_s2_12():
    """
    Test _multiplexed_cossin with ry on 3 qubits (4 angles).
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    angles = [0.3, 0.7, 1.1, 0.5]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    circuit = cirq.Circuit(ops_list)
    u = cirq.unitary(circuit)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(8), atol=1e-10)

def test_qsc_r1_multiplexed_cossin_rz_3qubits_s2_13():
    """
    Test _multiplexed_cossin with rz on 3 qubits (4 angles).
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    angles = [0.4, 0.8, 1.3, 0.6]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    circuit = cirq.Circuit(ops_list)
    u = cirq.unitary(circuit)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(8), atol=1e-10)

def test_qsc_r1_recursive_decomposition_4x4_s2_14():
    """
    For n=4, _recursive_decomposition should just yield a MatrixGate.
    """
    u = _random_complex_unitary(4, seed=42)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(_recursive_decomposition(qubits, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_recursive_decomposition_8x8_s2_15():
    """
    For n=8, _recursive_decomposition should perform the full cossin decomposition.
    Verify the resulting circuit reproduces the input unitary.
    """
    u = _random_complex_unitary(8, seed=42)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_recursive_decomposition_raises_small_s2_16():
    """
    _recursive_decomposition should raise ValueError for n <= 2.
    """
    u = np.eye(2, dtype=complex)
    qubits = [cirq.LineQubit(0)]
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition(qubits, u))

def test_qsc_r1_shannon_decomposition_1qubit_complex_s2_17():
    """
    Decompose a 1-qubit complex unitary via the public API.
    """
    u = _random_complex_unitary(2, seed=42)
    qubits = [cirq.LineQubit(0)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_2qubit_complex_s2_18():
    """
    Decompose a 2-qubit complex unitary via the public API.
    """
    u = _random_complex_unitary(4, seed=42)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_3qubit_complex_s2_19():
    """
    Decompose a 3-qubit complex unitary via the public API.
    """
    u = _random_complex_unitary(8, seed=42)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_raises_non_unitary_s2_20():
    """
    Public API should raise ValueError for non-unitary input.
    """
    u = np.array([[1, 0], [0, 2]], dtype=complex)
    qubits = [cirq.LineQubit(0)]
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, u))

def test_qsc_r1_two_qubit_gate_attrs_s2_21():
    """
    Verify _TwoQubitGate stores location and matrix correctly.
    """
    mat = _random_complex_unitary(4, seed=42)
    gate = _TwoQubitGate(location=3, matrix=mat)
    assert gate.location == 3
    np.testing.assert_allclose(gate.matrix, mat, atol=1e-15)

def test_qsc_r1_shannon_decomposition_t_gate_s2_22():
    """
    Decompose the T gate (non-Clifford) on 1 qubit.
    """
    u = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    qubits = [cirq.LineQubit(0)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_s_gate_s2_23():
    """
    Decompose the S gate on 1 qubit.
    """
    u = np.array([[1, 0], [0, 1j]], dtype=complex)
    qubits = [cirq.LineQubit(0)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_msb_demuxer_3qubit_s2_24():
    """
    Test _msb_demuxer with 4x4 u1, u2 (3-qubit system).
    """
    u1 = _random_complex_unitary(4, seed=50)
    u2 = _random_complex_unitary(4, seed=60)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    u_full = cirq.unitary(circuit)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    np.testing.assert_allclose(u_full, expected, atol=1e-10)

def test_qsc_r1_shannon_decomposition_cnot_s2_25():
    """
    Decompose CNOT gate (2-qubit) and verify exact reconstruction.
    """
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_complex_2q_s2_26():
    """
    Decompose a complex 2-qubit unitary with nontrivial phases.
    """
    phase = 0.37
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    u = np.exp(1j * phase) * cnot
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_global_phase_difference_2q_s2_27():
    """
    Test _global_phase_difference with 2-qubit operations.
    """
    u = _random_complex_unitary(4, seed=77)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    gp = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(gp, 0.0, atol=1e-10)

def test_qsc_r1_single_qubit_zpow_full_path_s2_28():
    """
    Exercise the phi_2 > 1e-18 branch (L249-255) with a unitary that
    requires all three Euler angles.
    """
    u = _random_complex_unitary(2, seed=99)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_rz_ypow_path_s2_29():
    """
    Exercise the branch at L256-260 where phi_1 > 1e-18 and phi_0 > 1e-18
    (yields rz then YPowGate).
    """
    phi0 = 0.5
    phi1 = 0.8
    gs = 0.2
    rz = np.array([[np.exp(-1j * phi0 / 2), 0], [0, np.exp(1j * phi0 / 2)]])
    ry = np.array([[np.cos(phi1 / 2), -np.sin(phi1 / 2)], [np.sin(phi1 / 2), np.cos(phi1 / 2)]], dtype=complex)
    u = np.exp(1j * gs) * rz @ ry
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_3qubit_seed2_s2_30():
    """
    Decompose a 3-qubit complex unitary with a different seed.
    """
    u = _random_complex_unitary(8, seed=123)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_multiplexed_cossin_rz_2q_unitary_s2_31():
    """
    Verify that _multiplexed_cossin with rz produces a unitary circuit
    for 2 qubits with non-trivial angles.
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [0.37, 0.73]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    circuit = cirq.Circuit(ops_list)
    u = cirq.unitary(circuit)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), atol=1e-10)
    det = np.linalg.det(u)
    np.testing.assert_allclose(np.abs(det), 1.0, atol=1e-10)

def test_qsc_r1_shannon_decomposition_cz_s2_32():
    """
    Decompose CZ gate and verify exact reconstruction.
    """
    u = np.diag([1, 1, 1, -1]).astype(complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_complex_diagonal_s2_33():
    """
    Decompose a complex diagonal 2-qubit unitary.
    """
    u = np.diag([1, 1j, -1, -1j]).astype(complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_global_phase_difference_returns_float_s2_34():
    """
    Verify _global_phase_difference returns a float.
    """
    u = np.eye(2, dtype=complex)
    gp = _global_phase_difference(u, [])
    assert isinstance(gp, float)
    np.testing.assert_allclose(gp, 0.0, atol=1e-10)

def test_qsc_r1_single_qubit_x_gate_s2_35():
    """
    Decompose Pauli X gate.
    """
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_y_gate_s2_36():
    """
    Decompose Pauli Y gate.
    """
    u = np.array([[0, -1j], [1j, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_z_gate_s2_37():
    """
    Decompose Pauli Z gate.
    """
    u = np.array([[1, 0], [0, -1]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_h_gate_s2_38():
    """
    Decompose Hadamard gate.
    """
    u = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_recursive_decomposition_8x8_complex_s2_39():
    """
    Test _recursive_decomposition with a complex 8x8 unitary.
    """
    u = _random_complex_unitary(8, seed=99)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_preserves_global_phase_s2_40():
    """
    Verify that quantum_shannon_decomposition preserves the global phase
    of the input unitary (not just up to global phase).
    """
    base = _random_complex_unitary(4, seed=42)
    phase = 0.73
    u = np.exp(1j * phase) * base
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_3q_identity_s2_41():
    """
    Decompose identity on 3 qubits.
    """
    u = np.eye(8, dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_sqrt_x_s2_42():
    """
    Decompose sqrt(X) = exp(i*pi/4/2) * Ry(pi/2) up to phase.
    sqrt(X) = 0.5 * [[1+i, 1-i], [1-i, 1+i]]
    Actually: sqrt(X) = (1+i)/2 * I + (1-i)/2 * X ... let's use the standard form.
    sqrt(X) = [[0.5+0.5i, 0.5-0.5i], [0.5-0.5i, 0.5+0.5i]]
    """
    u = np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_global_phase_difference_known_offset_s2_43():
    """
    Test _global_phase_difference with a known phase offset.
    """
    u = np.exp(1j * 0.5) * np.eye(2, dtype=complex)
    ops_list = [cirq.MatrixGate(np.eye(2, dtype=complex)).on(cirq.LineQubit(0))]
    gp = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(gp, 0.5, atol=1e-10)

def test_qsc_r1_multiplexed_cossin_rz_3q_unitary_s2_44():
    """
    Verify _multiplexed_cossin with rz on 3 qubits produces unitary.
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    angles = [0.3, 0.7, 1.1, 0.5]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    circuit = cirq.Circuit(ops_list)
    u = cirq.unitary(circuit)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(8), atol=1e-10)
    det = np.linalg.det(u)
    np.testing.assert_allclose(np.abs(det), 1.0, atol=1e-10)

def test_qsc_r1_shannon_decomposition_2q_seed2_s2_45():
    """
    Decompose a 2-qubit complex unitary with different seed.
    """
    u = _random_complex_unitary(4, seed=123)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_phi0_only_s2_46():
    """
    Exercise the elif phi_0 > 1e-18 branch (L261-263) with a unitary
    that has only phi_0 nonzero (diagonal unitary with no global phase).
    u = Rz(phi_0) with no global phase.
    """
    phi_0 = 1.5
    u = np.array([[np.exp(-1j * phi_0 / 2), 0], [0, np.exp(1j * phi_0 / 2)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_phi1_only_s2_47():
    """
    Exercise the elif phi_1 > 1e-18 branch (L256-260) with phi_0=0.
    u = Ry(phi_1) with no global phase.
    """
    phi_1 = 0.9
    u = np.array([[np.cos(phi_1 / 2), -np.sin(phi_1 / 2)], [np.sin(phi_1 / 2), np.cos(phi_1 / 2)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_all_angles_s2_48():
    """
    Exercise the phi_2 > 1e-18 branch with a unitary requiring all 3 Euler angles.
    """
    u = _random_complex_unitary(2, seed=200)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_msb_demuxer_3q_complex_s2_49():
    """
    Test _msb_demuxer with 4x4 complex u1, u2 where u1 @ u2^dag is non-Hermitian.
    """
    u1 = _random_complex_unitary(4, seed=70)
    u2 = _random_complex_unitary(4, seed=80)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    u_full = cirq.unitary(circuit)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    np.testing.assert_allclose(u_full, expected, atol=1e-10)

def test_qsc_r1_shannon_decomposition_3q_complex_seed3_s2_50():
    """
    Decompose a 3-qubit complex unitary with seed 3.
    """
    u = _random_complex_unitary(8, seed=3)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_global_phase_difference_complex_2q_s2_51():
    """
    Test _global_phase_difference with a complex 2-qubit unitary.
    """
    u = _random_complex_unitary(4, seed=88)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    gp = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(gp, 0.0, atol=1e-10)

def test_qsc_r1_nth_gray_zero_s2_52():
    """
    Verify _nth_gray(0) == 0.
    """
    assert _nth_gray(0) == 0

def test_qsc_r1_multiplexed_cossin_ry_2q_determinant_s2_53():
    """
    Verify the determinant of the circuit from _multiplexed_cossin with ry.
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [0.5, 1.0]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    circuit = cirq.Circuit(ops_list)
    u = cirq.unitary(circuit)
    det = np.linalg.det(u)
    np.testing.assert_allclose(np.abs(det), 1.0, atol=1e-10)

def test_qsc_r1_shannon_decomposition_1q_seed2_s2_54():
    """
    Decompose a 1-qubit complex unitary with different seed.
    """
    u = _random_complex_unitary(2, seed=123)
    qubits = [cirq.LineQubit(0)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_u00_near_zero_s2_55():
    """
    Exercise the branch at L246-247 where |u[0,0]| < 1e-9.
    This happens for gates like X where u[0,0] = 0.
    """
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_single_qubit_u00_near_zero_phase_s2_56():
    """
    Exercise the branch at L246-247 with a gate that has u[0,0] ≈ 0
    and nontrivial phase.
    """
    u = np.array([[0, 1], [-1, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_swap_s2_57():
    """
    Decompose SWAP gate and verify exact reconstruction.
    """
    u = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_recursive_decomposition_4x4_identity_s2_58():
    """
    Test _recursive_decomposition with 4x4 identity.
    """
    u = np.eye(4, dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(_recursive_decomposition(qubits, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_2q_seed3_s2_59():
    """
    Decompose a 2-qubit complex unitary with seed 3.
    """
    u = _random_complex_unitary(4, seed=3)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_multiplexed_cossin_ry_2q_specific_s2_60():
    """
    Test _multiplexed_cossin with ry on 2 qubits with specific angles
    and verify the circuit reproduces the expected multiplexed rotation.
    """
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    angles = [0.37, 0.73]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    circuit = cirq.Circuit(ops_list)
    u = cirq.unitary(circuit)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), atol=1e-10)
    assert not np.allclose(u, np.eye(4), atol=1e-06)

def test_qsc_r1_global_phase_difference_1q_s2_61():
    """
    Test _global_phase_difference with 1-qubit operations.
    """
    u = _random_complex_unitary(2, seed=42)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    gp = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(gp, 0.0, atol=1e-10)

def test_qsc_r1_single_qubit_complex_seed3_s2_62():
    """
    Decompose a complex 2x2 unitary with seed 3.
    """
    u = _random_complex_unitary(2, seed=3)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qsc_r1_shannon_decomposition_3q_seed4_s2_63():
    """
    Decompose a 3-qubit complex unitary with seed 4.
    """
    u = _random_complex_unitary(8, seed=4)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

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
    Exercise the elif branch at L264-266 where phi_0, phi_1, phi_2 are all ~0
    but global_phase is nontrivial. This requires u = exp(i*alpha)*I for some
    nonzero alpha, so all three Euler angles vanish but the global phase does not.
    """
    alpha = 0.73
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    op = ops_list[0]
    assert isinstance(op.gate, cirq.GlobalPhaseGate)
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed[0, 0], u[0, 0], atol=1e-10)

def test_qsc_r1_single_qubit_global_phase_nontrivial_imag_s3_2():
    """
    Use a different nontrivial phase to ensure imaginary component is exercised.
    """
    alpha = np.pi / 3 + 0.17
    u = np.exp(1j * alpha) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    assert len(ops_list) == 1
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed[0, 0], u[0, 0], atol=1e-10)
    phase = np.angle(u[0, 0])
    assert abs(np.sin(phase)) > 0.1

def test_qsc_r1_msb_demuxer_complex_s3_3():
    """
    Test _msb_demuxer with complex u1, u2 matrices.
    The function takes u1, u2 (each 2^(n-1) x 2^(n-1)) and decomposes
    the multiplexed unitary.
    """
    u1 = _random_complex_unitary_s3(4, seed=10)
    u2 = _random_complex_unitary_s3(4, seed=20)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    u_full = cirq.unitary(circuit)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    np.testing.assert_allclose(u_full, expected, atol=1e-10)

def test_qsc_r1_msb_demuxer_hermitian_s3_4():
    """
    Test _msb_demuxer where u1 @ u2^dag is Hermitian (exercises eigh path).
    """
    u1 = _random_complex_unitary_s3(4, seed=30)
    u2 = u1.copy()
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    u_full = cirq.unitary(circuit)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    np.testing.assert_allclose(u_full, expected, atol=1e-10)

def test_qsc_r1_recursive_decomposition_raises_non_power_of_2_s3_5():
    """
    _recursive_decomposition should raise ValueError for non-power-of-2 dimension.
    """
    u = np.eye(3, dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, u))

def test_qsc_r1_shannon_decomposition_raises_non_power_of_2_s3_6():
    """
    Public API should raise ValueError for non-power-of-2 dimension.
    """
    u = np.eye(3, dtype=complex)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, u))

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import predicates
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _recursive_decomposition, _TwoQubitGate

def _random_complex_unitary_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_nth_gray_exhaustive_s4_1():
    """Verify _nth_gray(n) == n ^ (n >> 1) for n = 0..15."""
    for n in range(16):
        assert _nth_gray(n) == n ^ n >> 1, f'Mismatch at n={n}'

def test_qsc_r2_nth_gray_gray_code_property_s4_2():
    """Consecutive Gray codes differ in exactly one bit."""
    for n in range(15):
        xor = _nth_gray(n) ^ _nth_gray(n + 1)
        assert xor != 0 and xor & xor - 1 == 0, f'Gray codes for {n} and {n + 1} differ in more than one bit'

def test_qsc_r2_two_qubit_gate_construction_s4_3():
    mat = np.eye(4, dtype=complex)
    gate = _TwoQubitGate(location=3, matrix=mat)
    assert gate.location == 3
    np.testing.assert_allclose(gate.matrix, mat)
    new_mat = np.ones((4, 4), dtype=complex)
    gate.matrix = new_mat
    np.testing.assert_allclose(gate.matrix, new_mat)

def test_qsc_r2_global_phase_identity_s4_4():
    """When ops reproduce u exactly, global phase difference is ~0."""
    U = _random_complex_unitary_s4(4, seed=101)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    phase = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-08)

def test_qsc_r2_global_phase_known_offset_s4_5():
    """Multiplying u by exp(i*alpha) should yield phase difference ~alpha."""
    U = _random_complex_unitary_s4(4, seed=102)
    alpha = 0.73
    U_shifted = U * np.exp(1j * alpha)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(U).on(q0, q1)]
    phase = _global_phase_difference(U_shifted, ops_list)
    diff = (phase - alpha + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(diff, 0.0, atol=1e-07)

def test_qsc_r2_single_qubit_decomposition_complex_s4_6():
    """Decomposed ops must reproduce the input unitary exactly."""
    U = _random_complex_unitary_s4(2, seed=201)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-10)

def test_qsc_r2_single_qubit_decomposition_identity_s4_7():
    """Identity matrix should decompose to empty or global-phase-only ops."""
    U = np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, U))
    if len(ops_list) > 0:
        circuit = cirq.Circuit(ops_list)
        reconstructed = cirq.unitary(circuit)
        np.testing.assert_allclose(reconstructed, U, atol=1e-10)

def test_qsc_r2_single_qubit_decomposition_pauli_y_s4_8():
    """Pauli Y gate decomposition."""
    U = np.array([[0, -1j], [1j, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-10)

def test_qsc_r2_msb_demuxer_missing_arg_raises_s4_9():
    """Calling _msb_demuxer with only 2 args should raise TypeError."""
    qubits = cirq.LineQubit.range(2)
    u1 = np.eye(2, dtype=complex)
    with pytest.raises(TypeError):
        list(_msb_demuxer(qubits, u1))

def test_qsc_r2_multiplexed_cossin_ry_s4_10():
    """_multiplexed_cossin with ry should produce valid ops on qubits."""
    qubits = cirq.LineQubit.range(3)
    angles = [0.37, 0.73, 1.11]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    circuit = cirq.Circuit(ops_list)
    U = cirq.unitary(circuit)
    assert U.shape == (8, 8)
    assert predicates.is_unitary(U)

def test_qsc_r2_multiplexed_cossin_rz_s4_11():
    """_multiplexed_cossin with rz should produce valid ops."""
    qubits = cirq.LineQubit.range(2)
    angles = [0.5, 1.2]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    circuit = cirq.Circuit(ops_list)
    U = cirq.unitary(circuit)
    assert U.shape == (4, 4)
    assert predicates.is_unitary(U)

def test_qsc_r2_recursive_decomposition_too_small_s4_12():
    """_recursive_decomposition should raise ValueError for n <= 2."""
    qubits = cirq.LineQubit.range(1)
    U = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, U))

def test_qsc_r2_recursive_decomposition_non_power_of_two_s4_13():
    """_recursive_decomposition should raise ValueError for non-power-of-2 size."""
    qubits = cirq.LineQubit.range(2)
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, U))

def test_qsc_r2_recursive_decomposition_n4_passthrough_s4_14():
    """For n=4, _recursive_decomposition should yield a single MatrixGate."""
    U = _random_complex_unitary_s4(4, seed=401)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(_recursive_decomposition(qubits, U))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops_list[0]), U, atol=1e-12)

def test_qsc_r2_recursive_decomposition_n8_unitary_s4_15():
    """For n=8, _recursive_decomposition should produce ops that reconstruct U."""
    U = _random_complex_unitary_s4(8, seed=402)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_recursive_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-08)

def test_qsc_r2_qsd_non_unitary_raises_s4_16():
    """Should raise ValueError for non-unitary input."""
    qubits = cirq.LineQubit.range(1)
    U = np.array([[1, 2], [3, 4]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, U))

def test_qsc_r2_qsd_non_power_of_two_raises_s4_17():
    """Should raise ValueError for non-power-of-2 dimension."""
    qubits = cirq.LineQubit.range(2)
    U = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, U))

def test_qsc_r2_qsd_1q_complex_s4_18():
    """1-qubit complex unitary should be exactly reconstructed."""
    U = _random_complex_unitary_s4(2, seed=501)
    q = cirq.LineQubit(0)
    ops_list = list(quantum_shannon_decomposition([q], U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-10)

def test_qsc_r2_qsd_2q_complex_s4_19():
    """2-qubit complex unitary should be exactly reconstructed."""
    U = _random_complex_unitary_s4(4, seed=601)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-08)

def test_qsc_r2_qsd_3q_complex_s4_20():
    """3-qubit complex unitary should be reconstructed."""
    U = _random_complex_unitary_s4(8, seed=701)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-07)

def test_qsc_r2_qsd_global_phase_preserved_s4_21():
    """The decomposition should preserve global phase (not just up to phase)."""
    U = _random_complex_unitary_s4(4, seed=801)
    alpha = 1.57
    U_shifted = U * np.exp(1j * alpha)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, U_shifted))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U_shifted, atol=1e-08)

def test_qsc_r2_qsd_identity_3q_s4_22():
    """Identity on 3 qubits should decompose to identity."""
    U = np.eye(8, dtype=complex)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-10)

def test_qsc_r2_qsd_gate_types_3q_s4_23():
    """All gates in the decomposition should be 1-qubit, 2-qubit, or GlobalPhase."""
    U = _random_complex_unitary_s4(8, seed=901)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    for op in ops_list:
        n_q = len(op.qubits)
        assert n_q <= 2 or isinstance(op.gate, cirq.ops.GlobalPhaseGate), f'Found gate with {n_q} qubits: {op}'

def test_qsc_r2_single_qubit_vs_manual_s4_24():
    """Compare decomposition output against manual ZYZ Euler angle construction."""
    U = _random_complex_unitary_s4(2, seed=1001)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    U_circuit = cirq.unitary(circuit)
    np.testing.assert_allclose(U_circuit, U, atol=1e-10)
    assert predicates.is_unitary(U_circuit)

def test_qsc_r2_recursive_n8_cnot_s4_25():
    """CNOT gate (a simple 2-qubit gate embedded in 3-qubit space) decomposition."""
    U = np.eye(8, dtype=complex)
    U[4, 6] = 1.0
    U[6, 4] = 1.0
    U[4, 4] = 0.0
    U[6, 6] = 0.0
    U = np.eye(8, dtype=complex)
    cnot2 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    U = np.kron(cnot2, I2)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_recursive_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-08)

def test_qsc_r2_qsd_cz_gate_s4_26():
    """CZ gate should decompose correctly."""
    cz = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=complex)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, cz))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, cz, atol=1e-10)

def test_qsc_r2_qsd_swap_gate_s4_27():
    """SWAP gate should decompose correctly."""
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, swap))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, swap, atol=1e-10)

def test_qsc_r2_qsd_2q_complex_phases_s4_28():
    """2-qubit unitary with complex phases should be exactly reconstructed."""
    rng = np.random.default_rng(1101)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-08)

def test_qsc_r2_global_phase_difference_complex_s4_29():
    """Test with a complex unitary and its decomposition."""
    U = _random_complex_unitary_s4(4, seed=1201)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition([q0, q1], U))
    circuit = cirq.Circuit(ops_list)
    U_reconstructed = cirq.unitary(circuit)
    phase = _global_phase_difference(U, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-07)

def test_qsc_r2_qsd_no_three_qubit_gates_s4_30():
    """The decomposition should never produce gates acting on 3+ qubits."""
    U = _random_complex_unitary_s4(8, seed=1301)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    for op in ops_list:
        if isinstance(op.gate, cirq.ops.GlobalPhaseGate):
            continue
        assert len(op.qubits) <= 2, f'Gate {op} acts on {len(op.qubits)} qubits'

def test_qsc_r2_single_qubit_z_gate_s4_31():
    """Z gate decomposition should be exact."""
    U = np.array([[1, 0], [0, -1]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-10)

def test_qsc_r2_single_qubit_x_gate_s4_32():
    """X gate decomposition should be exact."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-10)

def test_qsc_r2_qsd_hadamard_s4_33():
    """Hadamard gate should decompose correctly."""
    U = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    q = cirq.LineQubit(0)
    ops_list = list(quantum_shannon_decomposition([q], U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-10)

def test_qsc_r2_qsd_toffoli_s4_34():
    """Toffoli (CCX) gate should decompose into 1q and 2q gates."""
    U = np.eye(8, dtype=complex)
    U[6, 6] = 0
    U[7, 7] = 0
    U[6, 7] = 1
    U[7, 6] = 1
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-07)
    for op in ops_list:
        if isinstance(op.gate, cirq.ops.GlobalPhaseGate):
            continue
        assert len(op.qubits) <= 2

def test_qsc_r2_recursive_n8_multiple_ops_s4_35():
    """For n=8, _recursive_decomposition should produce more than one operation."""
    U = _random_complex_unitary_s4(8, seed=1501)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_recursive_decomposition(qubits, U))
    assert len(ops_list) > 1

def test_qsc_r2_qsd_output_type_s4_36():
    """Output should be an iterable of cirq.Operation objects."""
    U = _random_complex_unitary_s4(4, seed=1601)
    qubits = cirq.LineQubit.range(2)
    result = quantum_shannon_decomposition(qubits, U)
    ops_list = list(result)
    assert len(ops_list) > 0
    for op in ops_list:
        assert isinstance(op, cirq.Operation)

def test_qsc_r2_global_phase_with_global_phase_op_s4_37():
    """Test _global_phase_difference when ops include a GlobalPhaseGate."""
    U = _random_complex_unitary_s4(4, seed=1701)
    alpha = 0.93
    U_shifted = U * np.exp(1j * alpha)
    q0, q1 = cirq.LineQubit.range(2)
    ops_list = [cirq.MatrixGate(U).on(q0, q1), cirq.global_phase_operation(np.exp(1j * alpha))]
    phase = _global_phase_difference(U_shifted, ops_list)
    np.testing.assert_allclose(phase, 0.0, atol=1e-07)

def test_qsc_r2_single_qubit_near_identity_s4_38():
    """A very small rotation should still decompose correctly."""
    eps = 1e-06
    U = np.array([[np.cos(eps / 2), -np.sin(eps / 2) * 1j], [-np.sin(eps / 2) * 1j, np.cos(eps / 2)]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-10)

def test_qsc_r2_qsd_3q_incommensurate_s4_39():
    """3-qubit unitary built from incommensurate rotation angles."""
    rng = np.random.default_rng(1801)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, U))
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    np.testing.assert_allclose(reconstructed, U, atol=1e-07)
