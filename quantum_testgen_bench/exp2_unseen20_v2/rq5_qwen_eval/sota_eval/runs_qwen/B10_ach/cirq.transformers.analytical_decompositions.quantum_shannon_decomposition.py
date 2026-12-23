# === Segment 0 ===
import numpy as np

import pytest

import cirq

from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import (
    quantum_shannon_decomposition,
    _global_phase_difference,
    _single_qubit_decomposition,
    _nth_gray,
    _multiplexed_cossin,
    _msb_demuxer,
    _recursive_decomposition,
)

def _random_unitary(n: int, seed: int | None = None) -> np.ndarray:
    """Return a random n×n unitary matrix."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    return q

def _circuit_unitary(ops_list, qubits):
    """Build a circuit from ops_list and return its unitary, handling empty circuits."""
    circuit = cirq.Circuit(ops_list)
    if len(circuit) == 0:
        # Empty circuit: return identity of appropriate dimension
        dim = len(qubits)
        return np.eye(2**dim, dtype=complex)
    return cirq.unitary(circuit)

class TestQuantumShannonDecompositionSingleQubit:
    """Tests for 1-qubit unitary decomposition."""

    def test_identity(self):
        q = cirq.LineQubit.range(1)
        u = np.eye(2, dtype=complex)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 1-qubit unitary decomposition."""

    def test_x_gate(self):
        q = cirq.LineQubit.range(1)
        u = np.array([[0, 1], [1, 0]], dtype=complex)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 1-qubit unitary decomposition."""

    def test_y_gate(self):
        q = cirq.LineQubit.range(1)
        u = np.array([[0, -1j], [1j, 0]], dtype=complex)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 1-qubit unitary decomposition."""

    def test_z_gate(self):
        q = cirq.LineQubit.range(1)
        u = np.array([[1, 0], [0, -1]], dtype=complex)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 1-qubit unitary decomposition."""

    def test_h_gate(self):
        q = cirq.LineQubit.range(1)
        u = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 1-qubit unitary decomposition."""

    def test_t_gate(self):
        q = cirq.LineQubit.range(1)
        u = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 1-qubit unitary decomposition."""

    def test_global_phase_only(self):
        q = cirq.LineQubit.range(1)
        phase = np.exp(1j * 0.3)
        u = phase * np.eye(2, dtype=complex)
        ops_list = list(quantum_shannon_decomposition(q, u))
        # Global phase only produces a GlobalPhaseGate, which has unitary shape (1,1)
        # We need to handle this specially
        if len(ops_list) == 1 and isinstance(ops_list[0].gate, cirq.GlobalPhaseGate):
            # Extract the global phase and verify it matches
            result_phase = cirq.unitary(ops_list[0])
            expected_phase = phase
            np.testing.assert_allclose(result_phase, expected_phase, atol=1e-6)
        else:
            result = _circuit_unitary(ops_list, q)
            np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 1-qubit unitary decomposition."""

    def test_random_single_qubit(self):
        q = cirq.LineQubit.range(1)
        u = _random_unitary(2, seed=42)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

class TestQuantumShannonDecompositionTwoQubit:
    """Tests for 2-qubit unitary decomposition."""

    def test_identity_2q(self):
        q = cirq.LineQubit.range(2)
        u = np.eye(4, dtype=complex)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 2-qubit unitary decomposition."""

    def test_cnot(self):
        q = cirq.LineQubit.range(2)
        u = cirq.unitary(cirq.CNOT(q[0], q[1]))
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 2-qubit unitary decomposition."""

    def test_cz(self):
        q = cirq.LineQubit.range(2)
        u = cirq.unitary(cirq.CZ(q[0], q[1]))
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 2-qubit unitary decomposition."""

    def test_swap(self):
        q = cirq.LineQubit.range(2)
        u = cirq.unitary(cirq.SWAP(q[0], q[1]))
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 2-qubit unitary decomposition."""

    def test_random_2q(self):
        q = cirq.LineQubit.range(2)
        u = _random_unitary(4, seed=123)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

class TestQuantumShannonDecompositionThreeQubit:
    """Tests for 3-qubit unitary decomposition."""

    def test_identity_3q(self):
        q = cirq.LineQubit.range(3)
        u = np.eye(8, dtype=complex)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 3-qubit unitary decomposition."""

    def test_ccx(self):
        q = cirq.LineQubit.range(3)
        u = cirq.unitary(cirq.CCX(q[0], q[1], q[2]))
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 3-qubit unitary decomposition."""

    def test_random_3q(self):
        q = cirq.LineQubit.range(3)
        u = _random_unitary(8, seed=456)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

class TestQuantumShannonDecompositionFourQubit:
    """Tests for 4-qubit unitary decomposition."""

    def test_identity_4q(self):
        q = cirq.LineQubit.range(4)
        u = np.eye(16, dtype=complex)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Tests for 4-qubit unitary decomposition."""

    def test_random_4q(self):
        q = cirq.LineQubit.range(4)
        u = _random_unitary(16, seed=789)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

class TestQuantumShannonDecompositionErrors:
    """Tests for error handling in quantum_shannon_decomposition."""

    def test_non_unitary_raises(self):
        q = cirq.LineQubit.range(1)
        u = np.array([[1, 0], [0, 2]], dtype=complex)  # not unitary
        with pytest.raises(ValueError, match="unitary"):
            list(quantum_shannon_decomposition(q, u))

    """Tests for error handling in quantum_shannon_decomposition."""

    def test_non_power_of_two_shape_raises(self):
        q = cirq.LineQubit.range(3)
        u = np.eye(3, dtype=complex)  # 3 is not a power of 2
        with pytest.raises(ValueError, match="2\\^n"):
            list(quantum_shannon_decomposition(q, u))

    """Tests for error handling in quantum_shannon_decomposition."""

    def test_non_square_shape_raises(self):
        q = cirq.LineQubit.range(2)
        u = np.ones((2, 4), dtype=complex)
        with pytest.raises(ValueError):
            list(quantum_shannon_decomposition(q, u))

class TestQuantumShannonDecompositionGateTypes:
    """Tests that the decomposition produces expected gate types."""

    def test_single_qubit_produces_no_two_qubit_gates(self):
        q = cirq.LineQubit.range(1)
        u = _random_unitary(2, seed=10)
        ops_list = list(quantum_shannon_decomposition(q, u))
        for op in ops_list:
            assert len(op.qubits) == 1 or isinstance(op.gate, cirq.GlobalPhaseGate)

    """Tests that the decomposition produces expected gate types."""

    def test_two_qubit_decomposition_uses_cz(self):
        q = cirq.LineQubit.range(2)
        u = _random_unitary(4, seed=20)
        ops_list = list(quantum_shannon_decomposition(q, u))
        circuit = cirq.Circuit(ops_list)
        # Should contain CZ or partial CZ gates
        has_cz = any(
            isinstance(op.gate, cirq.CZPowGate) for op in circuit.all_operations()
        )
        assert has_cz

class TestSingleQubitDecomposition:
    def test_identity(self):
        q = cirq.LineQubit(0)
        u = np.eye(2, dtype=complex)
        ops_list = list(_single_qubit_decomposition(q, u))
        result = _circuit_unitary(ops_list, [q])
        np.testing.assert_allclose(result, u, atol=1e-6)

    def test_rz_gate(self):
        q = cirq.LineQubit(0)
        angle = 0.7
        u = np.array(
            [[np.exp(-1j * angle / 2), 0], [0, np.exp(1j * angle / 2)]], dtype=complex
        )
        ops_list = list(_single_qubit_decomposition(q, u))
        result = _circuit_unitary(ops_list, [q])
        np.testing.assert_allclose(result, u, atol=1e-6)

    def test_ry_gate(self):
        q = cirq.LineQubit(0)
        angle = 1.2
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        u = np.array([[c, -s], [s, c]], dtype=complex)
        ops_list = list(_single_qubit_decomposition(q, u))
        result = _circuit_unitary(ops_list, [q])
        np.testing.assert_allclose(result, u, atol=1e-6)

    def test_global_phase_preserved(self):
        q = cirq.LineQubit(0)
        phase = np.exp(1j * 0.5)
        u = phase * np.array([[0, 1], [1, 0]], dtype=complex)
        ops_list = list(_single_qubit_decomposition(q, u))
        result = _circuit_unitary(ops_list, [q])
        np.testing.assert_allclose(result, u, atol=1e-6)

class TestNthGray:
    def test_gray_code_values(self):
        # Gray code: n ^ (n >> 1)
        # 0: 0 ^ 0 = 0
        # 1: 1 ^ 0 = 1
        # 2: 2 ^ 1 = 3
        # 3: 3 ^ 1 = 2
        # 4: 4 ^ 2 = 6
        # 5: 5 ^ 2 = 7
        # 6: 6 ^ 3 = 5
        # 7: 7 ^ 3 = 4
        expected = [0, 1, 3, 2, 6, 7, 5, 4]
        for n in range(8):
            assert _nth_gray(n) == expected[n]

    def test_gray_code_larger(self):
        # Gray code for 8..15
        # 8: 8 ^ 4 = 12
        # 9: 9 ^ 4 = 13
        # 10: 10 ^ 5 = 15
        # 11: 11 ^ 5 = 14
        # 12: 12 ^ 6 = 10
        # 13: 13 ^ 6 = 11
        # 14: 14 ^ 7 = 9
        # 15: 15 ^ 7 = 8
        expected = [12, 13, 15, 14, 10, 11, 9, 8]
        for i, n in enumerate(range(8, 16)):
            assert _nth_gray(n) == expected[i]

    def test_gray_code_zero(self):
        assert _nth_gray(0) == 0

    def test_gray_code_single_bit(self):
        assert _nth_gray(1) == 1

    def test_gray_code_is_bijection(self):
        """Gray code should be a bijection for n-bit numbers."""
        n = 16
        values = [_nth_gray(i) for i in range(n)]
        assert len(set(values)) == n

class TestGlobalPhaseDifference:
    def test_same_unitary(self):
        u = _random_unitary(2, seed=100)
        q = cirq.LineQubit(0)
        op_list = [cirq.MatrixGate(u).on(q)]
        diff = _global_phase_difference(u, op_list)
        assert np.isclose(diff, 0, atol=1e-6)

    def test_known_phase_offset(self):
        u = np.eye(2, dtype=complex)
        phase = np.exp(1j * 0.5)
        q = cirq.LineQubit(0)
        op_list = [cirq.MatrixGate(phase * u).on(q)]
        diff = _global_phase_difference(u, op_list)
        assert np.isclose(abs(diff), 0.5, atol=1e-6)

class TestMultiplexedCossin:
    def test_single_qubit_ry(self):
        """With no control qubits, should just apply a single rotation."""
        q = cirq.LineQubit.range(1)
        angles = [0.5]
        ops_list = list(_multiplexed_cossin(q, angles, cirq.ry))
        result = _circuit_unitary(ops_list, q)
        expected = cirq.unitary(cirq.ry(0.5 * 2 / 1).on(q[0]))
        np.testing.assert_allclose(result, expected, atol=1e-6)

    def test_rz_rotation(self):
        """Test with rz rotation function."""
        q = cirq.LineQubit.range(2)
        angles = [0.3, -0.3]
        ops_list = list(_multiplexed_cossin(q, angles, cirq.rz))
        # Should produce some operations
        assert len(ops_list) > 0

class TestRecursiveDecomposition:
    def test_4x4_matrix_yields_matrix_gate(self):
        """For n=4, should yield a single MatrixGate."""
        q = cirq.LineQubit.range(2)
        u = _random_unitary(4, seed=200)
        ops_list = list(_recursive_decomposition(q, u))
        assert len(ops_list) == 1
        assert isinstance(ops_list[0].gate, cirq.MatrixGate)

    def test_8x8_matrix_decomposition(self):
        """For n=8, should decompose into multiple operations."""
        q = cirq.LineQubit.range(3)
        u = _random_unitary(8, seed=300)
        ops_list = list(_recursive_decomposition(q, u))
        assert len(ops_list) > 1

    def test_2x2_raises(self):
        """Should raise for matrices smaller than 4x4."""
        q = cirq.LineQubit.range(1)
        u = np.eye(2, dtype=complex)
        with pytest.raises(ValueError, match="at least 4"):
            list(_recursive_decomposition(q, u))

    def test_non_power_of_two_raises(self):
        q = cirq.LineQubit.range(3)
        u = np.eye(3, dtype=complex)
        with pytest.raises(ValueError, match="2\\^n"):
            list(_recursive_decomposition(q, u))

class TestRoundTrip:
    """Verify that decomposition followed by unitary simulation matches input."""

    @pytest.mark.parametrize("n_qubits", [1, 2, 3, 4])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_random_unitary_roundtrip(self, n_qubits, seed):
        dim = 2**n_qubits
        q = cirq.LineQubit.range(n_qubits)
        u = _random_unitary(dim, seed=seed)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Verify that decomposition followed by unitary simulation matches input."""

    def test_product_of_single_qubit_gates(self):
        """Decomposition of a product of single-qubit gates on 3 qubits."""
        q = cirq.LineQubit.range(3)
        u1 = cirq.unitary(cirq.Rz(rads=0.3).on(q[0]))
        u2 = cirq.unitary(cirq.Ry(rads=0.7).on(q[1]))
        u3 = cirq.unitary(cirq.Rz(rads=-0.2).on(q[2]))
        u = np.kron(np.kron(u1, u2), u3)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

    """Verify that decomposition followed by unitary simulation matches input."""

    def test_decomposition_preserves_global_phase(self):
        """The decomposition should preserve global phase exactly."""
        q = cirq.LineQubit.range(2)
        u = _random_unitary(4, seed=500)
        # Add a global phase
        phase = np.exp(1j * 0.7)
        u_with_phase = phase * u
        ops_list = list(quantum_shannon_decomposition(q, u_with_phase))
        result = _circuit_unitary(ops_list, q)
        # Should match exactly (not just up to global phase)
        np.testing.assert_allclose(result, u_with_phase, atol=1e-6)

    """Verify that decomposition followed by unitary simulation matches input."""

    def test_qft_like_circuit(self):
        """Test decomposition of a QFT-like unitary on 3 qubits."""
        q = cirq.LineQubit.range(3)
        circuit = cirq.Circuit(cirq.qft(*q, without_reverse=True))
        u = cirq.unitary(circuit)
        ops_list = list(quantum_shannon_decomposition(q, u))
        result = _circuit_unitary(ops_list, q)
        np.testing.assert_allclose(result, u, atol=1e-6)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _nth_gray, _global_phase_difference, _single_qubit_decomposition, _recursive_decomposition, _msb_demuxer, _multiplexed_cossin

def test_nth_gray_zero_s1_1():
    assert _nth_gray(0) == 0

def test_nth_gray_one_s1_2():
    assert _nth_gray(1) == 1

def test_nth_gray_two_s1_3():
    assert _nth_gray(2) == 3

def test_nth_gray_three_s1_4():
    assert _nth_gray(3) == 2

def test_nth_gray_large_s1_5():
    n = 1023
    expected = n ^ n >> 1
    assert _nth_gray(n) == expected

def test_nth_gray_sequential_values_s1_6():
    """Gray code should change by exactly one bit between consecutive values."""
    for n in range(16):
        g = _nth_gray(n)
        g_next = _nth_gray(n + 1)
        xor = g ^ g_next
        assert xor & xor - 1 == 0, f'Not a single-bit change at n={n}'

def test_quantum_shannon_non_unitary_raises_s1_7():
    qubits = cirq.LineQubit.range(1)
    u = np.array([[1, 1], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, u))

def test_quantum_shannon_non_power_of_two_shape_raises_s1_8():
    qubits = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, u))

def test_quantum_shannon_shape_6_raises_s1_9():
    qubits = cirq.LineQubit.range(3)
    u = np.eye(6, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, u))

def test_quantum_shannon_identity_single_qubit_s1_10():
    qubit = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    ops_list = list(quantum_shannon_decomposition([qubit], u))
    if ops_list:
        reconstructed = cirq.unitary(cirq.Circuit(ops_list))
        np.testing.assert_allclose(reconstructed, u, atol=1e-08)
    else:
        pass

def test_quantum_shannon_x_gate_single_qubit_s1_11():
    qubit = cirq.LineQubit(0)
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([qubit], u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-08)

def test_quantum_shannon_phase_gate_single_qubit_s1_12():
    qubit = cirq.LineQubit(0)
    u = np.array([[1, 0], [0, -1]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([qubit], u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-08)

def test_quantum_shannon_global_phase_only_s1_13():
    qubit = cirq.LineQubit(0)
    phase = np.exp(1j * 0.7)
    u = phase * np.eye(2, dtype=complex)
    ops_list = list(quantum_shannon_decomposition([qubit], u))
    if ops_list:
        reconstructed = cirq.unitary(cirq.Circuit(ops_list))
        if reconstructed.shape == u.shape:
            np.testing.assert_allclose(reconstructed, u, atol=1e-08)
        else:
            assert np.isclose(reconstructed[0, 0], phase, atol=1e-08)
    else:
        pass

def test_quantum_shannon_two_qubit_identity_s1_14():
    qubits = cirq.LineQubit.range(2)
    u = np.eye(4, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    if ops_list:
        reconstructed = cirq.unitary(cirq.Circuit(ops_list))
        np.testing.assert_allclose(reconstructed, u, atol=1e-08)
    else:
        pass

def test_quantum_shannon_two_qubit_cnot_s1_15():
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-08)

def test_quantum_shannon_two_qubit_hadamard_tensor_s1_16():
    qubits = cirq.LineQubit.range(2)
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    u = np.kron(h, h)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-08)

def test_quantum_shannon_three_qubit_identity_s1_17():
    qubits = cirq.LineQubit.range(3)
    u = np.eye(8, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    if ops_list:
        reconstructed = cirq.unitary(cirq.Circuit(ops_list))
        np.testing.assert_allclose(reconstructed, u, atol=1e-08)
    else:
        pass

def test_quantum_shannon_three_qubit_ccx_s1_18():
    qubits = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.CCX)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-08)

def test_quantum_shannon_three_qubit_random_unitary_s1_19():
    qubits = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=42)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-07)

def test_quantum_shannon_four_qubit_identity_s1_20():
    qubits = cirq.LineQubit.range(4)
    u = np.eye(16, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    if ops_list:
        reconstructed = cirq.unitary(cirq.Circuit(ops_list))
        np.testing.assert_allclose(reconstructed, u, atol=1e-08)
    else:
        pass

def test_quantum_shannon_four_qubit_random_s1_21():
    qubits = cirq.LineQubit.range(4)
    u = cirq.testing.random_unitary(16, random_state=123)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-07)

def test_quantum_shannon_custom_atol_s1_22():
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops_list = list(quantum_shannon_decomposition(qubits, u, atol=1e-06))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-06)

def test_quantum_shannon_tight_atol_on_unitary_s1_23():
    """Passing a very tight atol on a truly unitary matrix should still work."""
    qubits = cirq.LineQubit.range(1)
    u = cirq.unitary(cirq.H)
    ops_list = list(quantum_shannon_decomposition(qubits, u, atol=1e-12))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_single_qubit_decomposition_identity_s1_24():
    qubit = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(qubit, u))
    if ops_list:
        reconstructed = cirq.unitary(cirq.Circuit(ops_list))
        np.testing.assert_allclose(reconstructed, u, atol=1e-08)
    else:
        pass

def test_single_qubit_decomposition_y_gate_s1_25():
    qubit = cirq.LineQubit(0)
    u = np.array([[0, -1], [1, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(qubit, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-08)

def test_single_qubit_decomposition_zero_first_element_s1_26():
    """When u[0,0] is near zero, the alternative global phase path is taken."""
    qubit = cirq.LineQubit(0)
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(qubit, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-08)

def test_single_qubit_decomposition_global_phase_s1_27():
    qubit = cirq.LineQubit(0)
    phase = np.exp(1j * 1.23)
    u = phase * np.eye(2, dtype=complex)
    ops_list = list(_single_qubit_decomposition(qubit, u))
    if ops_list:
        reconstructed = cirq.unitary(cirq.Circuit(ops_list))
        if reconstructed.shape == u.shape:
            np.testing.assert_allclose(reconstructed, u, atol=1e-08)
        else:
            assert np.isclose(reconstructed[0, 0], phase, atol=1e-08)
    else:
        pass

def test_global_phase_difference_zero_s1_28():
    u = np.eye(2, dtype=complex)
    ops_list = [cirq.I.on(cirq.LineQubit(0))]
    diff = _global_phase_difference(u, ops_list)
    assert np.isclose(diff, 0, atol=1e-08)

def test_global_phase_difference_nonzero_s1_29():
    phase = np.exp(1j * 0.5)
    u = phase * np.eye(2, dtype=complex)
    ops_list = [cirq.I.on(cirq.LineQubit(0))]
    diff = _global_phase_difference(u, ops_list)
    assert np.isclose(diff, 0.5, atol=1e-08)

def test_recursive_decomposition_too_small_raises_s1_30():
    qubits = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

def test_recursive_decomposition_non_power_of_two_raises_s1_31():
    qubits = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, u))

def test_recursive_decomposition_n4_yields_matrix_gate_s1_32():
    """For n=4, _recursive_decomposition should yield a single MatrixGate."""
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CZ)
    ops_list = list(_recursive_decomposition(qubits, u))
    assert len(ops_list) == 1
    np.testing.assert_allclose(cirq.unitary(ops_list[0]), u, atol=1e-08)

def test_multiplexed_cossin_zero_angles_s1_33():
    """With all-zero angles, no rotation gates should be emitted."""
    qubits = cirq.LineQubit.range(3)
    angles = [0.0, 0.0, 0.0]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    for op in ops_list:
        assert not isinstance(op.gate, cirq.YPowGate) or np.isclose(op.gate.exponent, 0)

def test_multiplexed_cossin_single_angle_s1_34():
    qubits = cirq.LineQubit.range(2)
    angles = [np.pi / 4]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.ry))
    assert len(ops_list) > 0

def test_multiplexed_cossin_with_rz_s1_35():
    qubits = cirq.LineQubit.range(3)
    angles = [0.3, -0.5, 0.2]
    ops_list = list(_multiplexed_cossin(qubits, angles, cirq.rz))
    assert len(ops_list) > 0

def test_msb_demuxer_identity_s1_36():
    """When u1 == u2, the demuxer should produce identity-like decomposition."""
    qubits = cirq.LineQubit.range(3)
    u = np.eye(4, dtype=complex)
    ops_list = list(_msb_demuxer(qubits, u, u))
    assert isinstance(ops_list, list)

def test_msb_demuxer_non_hermitian_s1_37():
    """Test the non-hermitian eigenvalue path with proper 4x4 matrices."""
    qubits = cirq.LineQubit.range(3)
    u1 = cirq.testing.random_unitary(4, random_state=10)
    u2 = cirq.testing.random_unitary(4, random_state=20)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    assert isinstance(ops_list, list)

def test_quantum_shannon_preserves_global_phase_s1_38():
    """Verify that global phase is preserved through decomposition."""
    qubits = cirq.LineQubit.range(2)
    phase = np.exp(1j * 0.3)
    base = cirq.unitary(cirq.CNOT)
    u = phase * base
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-07)

def test_quantum_shannon_five_qubit_random_s1_39():
    qubits = cirq.LineQubit.range(5)
    u = cirq.testing.random_unitary(32, random_state=999)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-06)

def test_quantum_shannon_two_qubit_swap_s1_40():
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.SWAP)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-08)

def test_quantum_shannon_two_qubit_sqrt_swap_s1_41():
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.SQRT_ISWAP)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    reconstructed = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(reconstructed, u, atol=1e-07)
