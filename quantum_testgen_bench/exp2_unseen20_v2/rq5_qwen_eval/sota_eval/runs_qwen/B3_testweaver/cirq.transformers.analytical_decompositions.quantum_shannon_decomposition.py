# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_single_qubit_identity_s0_1():
    """Test decomposition of a 1-qubit identity gate (2x2 matrix)."""
    qubits = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    if len(ops_list) > 0:
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        np.testing.assert_allclose(result, u, atol=1e-06)

def test_single_qubit_x_gate_s0_2():
    """Test decomposition of a single-qubit X gate."""
    qubits = cirq.LineQubit.range(1)
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_single_qubit_h_gate_s0_3():
    """Test decomposition of a single-qubit random unitary."""
    qubits = cirq.LineQubit.range(1)
    u = cirq.testing.random_unitary(2)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_two_qubit_cnot_s0_4():
    """Test decomposition of a 2-qubit CNOT gate."""
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_two_qubit_identity_s0_5():
    """Test decomposition of a 2-qubit identity gate."""
    qubits = cirq.LineQubit.range(2)
    u = np.eye(4, dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    if len(ops_list) > 0:
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        np.testing.assert_allclose(result, u, atol=1e-06)

def test_two_qubit_random_unitary_s0_6():
    """Test decomposition of a random 2-qubit unitary."""
    qubits = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_three_qubit_random_unitary_s0_7():
    """Test decomposition of a random 3-qubit unitary."""
    qubits = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_four_qubit_random_unitary_s0_8():
    """Test decomposition of a random 4-qubit unitary."""
    qubits = cirq.LineQubit.range(4)
    u = cirq.testing.random_unitary(16)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_identity_decomposition_s1_1():
    """Identity matrix should yield no operations."""
    qubit = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    result = list(_single_qubit_decomposition(qubit, u))
    assert len(result) == 0

def test_rz_gate_decomposition_s1_2():
    """A pure Rz gate should decompose into a ZPowGate."""
    qubit = cirq.LineQubit(0)
    angle = 0.7
    u = cirq.unitary(cirq.Z ** (angle / np.pi))
    result = list(_single_qubit_decomposition(qubit, u))
    assert len(result) >= 1
    reconstructed = np.eye(2, dtype=complex)
    for op in result:
        reconstructed = cirq.unitary(op) @ reconstructed
    overlap = np.abs(np.vdot(reconstructed.flatten(), u.flatten())) / (np.linalg.norm(reconstructed) * np.linalg.norm(u))
    assert np.isclose(overlap, 1.0, atol=1e-09)

def test_ry_gate_decomposition_s1_3():
    """A pure Ry gate should decompose into operations."""
    qubit = cirq.LineQubit(0)
    angle = 1.2
    u = cirq.unitary(cirq.ry(angle))
    result = list(_single_qubit_decomposition(qubit, u))
    assert len(result) >= 1
    reconstructed = np.eye(2, dtype=complex)
    for op in result:
        reconstructed = cirq.unitary(op) @ reconstructed
    overlap = np.abs(np.vdot(reconstructed.flatten(), u.flatten())) / (np.linalg.norm(reconstructed) * np.linalg.norm(u))
    assert np.isclose(overlap, 1.0, atol=1e-09)

def test_rx_gate_decomposition_s1_4():
    """An Rx gate (which requires full ZYZ decomposition) should decompose into rz, ry, ZPowGate."""
    qubit = cirq.LineQubit(0)
    angle = 0.9
    u = cirq.unitary(cirq.rx(angle))
    result = list(_single_qubit_decomposition(qubit, u))
    assert len(result) == 3
    reconstructed = np.eye(2, dtype=complex)
    for op in result:
        reconstructed = cirq.unitary(op) @ reconstructed
    overlap = np.abs(np.vdot(reconstructed.flatten(), u.flatten())) / (np.linalg.norm(reconstructed) * np.linalg.norm(u))
    assert np.isclose(overlap, 1.0, atol=1e-09)

def test_hadamard_decomposition_s1_5():
    """Hadamard gate should decompose correctly."""
    qubit = cirq.LineQubit(0)
    u = cirq.unitary(cirq.H)
    result = list(_single_qubit_decomposition(qubit, u))
    assert len(result) >= 1
    reconstructed = np.eye(2, dtype=complex)
    for op in result:
        reconstructed = cirq.unitary(op) @ reconstructed
    overlap = np.abs(np.vdot(reconstructed.flatten(), u.flatten())) / (np.linalg.norm(reconstructed) * np.linalg.norm(u))
    assert np.isclose(overlap, 1.0, atol=1e-09)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_raises_on_non_unitary_s2_1():
    qubits = cirq.LineQubit.range(2)
    non_unitary_matrix = np.eye(4) * 2.0
    with pytest.raises(ValueError, match='Expected input matrix u to be unitary, but it fails cirq.is_unitary check'):
        list(quantum_shannon_decomposition(qubits, non_unitary_matrix))

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_non_power_of_two_dimension_s3_1():
    """Test that a ValueError is raised when the input matrix dimension is not a power of 2."""
    u = np.eye(3, dtype=complex)
    qubits = [cirq.LineQubit(0)]
    with pytest.raises(ValueError, match='Expected input matrix u to be a \\(2\\^n x 2\\^n\\) shaped numpy array'):
        list(quantum_shannon_decomposition(qubits, u))

# === Segment 4 ===
import pytest
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition

def test_recursive_decomposition_raises_value_error_for_non_power_of_two_shape_s4_1():
    """Test that _recursive_decomposition raises ValueError when the input matrix
    does not have a (2^n x 2^n) shape."""
    qubits = cirq.LineQubit.range(2)
    u = np.eye(3)
    with pytest.raises(ValueError, match='Expected input matrix u to be a \\(2\\^n x 2\\^n\\) shaped numpy array'):
        list(_recursive_decomposition(qubits, u))

# === Segment 5 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_global_phase_only_s5_1():
    """Test that line 266 is reached when the unitary is a pure global phase."""
    qubit = cirq.LineQubit(0)
    theta = np.pi / 4
    u = np.exp(1j * theta) * np.eye(2)
    ops_list = list(_single_qubit_decomposition(qubit, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.GlobalPhaseGate)
    expected_phase = np.exp(1j * theta)
    actual_phase = ops_list[0].gate.coefficient
    assert np.isclose(actual_phase, expected_phase)

# === Segment 6 ===
import importlib
import typing
from unittest import mock
import numpy as np
import pytest
import cirq

def test_type_checking_import_cirq_s6_1():
    """Test that line 41 (import cirq inside TYPE_CHECKING block) is executed."""
    module_path = 'cirq.transformers.analytical_decompositions.quantum_shannon_decomposition'
    mod = importlib.import_module(module_path)
    with mock.patch.object(typing, 'TYPE_CHECKING', True):
        importlib.reload(mod)
    qubits = cirq.LineQubit.range(1)
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(mod.quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

# === Segment 7 ===
import numpy as np
import pytest
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition
import cirq

def test_recursive_decomposition_raises_on_small_matrix_s7_1():
    """Test that _recursive_decomposition raises ValueError for matrices with n <= 2."""
    qubits = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='Expected input matrix u for recursive step to have size at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_msb_demuxer_hermitian_condition_s8_1():
    """Test decomposition that triggers the Hermitian eigh path in _msb_demuxer."""
    qubits = cirq.LineQubit.range(3)
    u = np.kron(np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.X)), cirq.unitary(cirq.X))
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)
if __name__ == '__main__':
    pytest.main([__file__])
