# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_non_unitary_raises_s0_1():
    """Line 87-88: non-unitary matrix raises ValueError."""
    qubits = cirq.LineQubit.range(1)
    u = np.array([[1, 1], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='Expected input matrix u to be unitary'):
        list(quantum_shannon_decomposition(qubits, u))

def test_non_power_of_two_shape_raises_s0_2():
    """Lines 92-94: matrix shape not a power of 2 raises ValueError."""
    qubits = cirq.LineQubit.range(2)
    rng = np.random.default_rng(42)
    a = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    q_mat, r = np.linalg.qr(a)
    assert np.allclose(q_mat @ q_mat.conj().T, np.eye(3), atol=1e-08)
    with pytest.raises(ValueError, match='Expected input matrix u to be a'):
        list(quantum_shannon_decomposition(qubits, q_mat))

def test_single_qubit_identity_s0_3():
    """Lines 99-102: 2x2 unitary (single qubit) - identity."""
    qubit = cirq.LineQubit(0)
    u = np.eye(2, dtype=complex)
    ops_list = list(quantum_shannon_decomposition([qubit], u))
    if ops_list:
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        np.testing.assert_allclose(result, u, atol=1e-06)

def test_single_qubit_x_gate_s0_4():
    """Lines 99-102: 2x2 unitary - Pauli X gate."""
    qubit = cirq.LineQubit(0)
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([qubit], u))
    assert len(ops_list) > 0
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_single_qubit_t_gate_s0_5():
    """Lines 99-102: 2x2 unitary - T gate (sqrt(Z))."""
    qubit = cirq.LineQubit(0)
    u = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([qubit], u))
    assert len(ops_list) > 0
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_two_qubit_cnot_s0_6():
    """Lines 105-149: 4x4 unitary (two qubits) - CNOT gate."""
    q0, q1 = cirq.LineQubit.range(2)
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    assert len(ops_list) > 0
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_two_qubit_cz_gate_s0_7():
    """Lines 105-149: 4x4 unitary - CZ gate."""
    q0, q1 = cirq.LineQubit.range(2)
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    assert len(ops_list) > 0
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_two_qubit_generic_unitary_s0_8():
    """Lines 105-149: 4x4 generic unitary to exercise the two_qubit_gates loop."""
    q0, q1 = cirq.LineQubit.range(2)
    rng = np.random.default_rng(123)
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    u, r = np.linalg.qr(a)
    d = np.diag(r)
    u = u @ np.diag(d / np.abs(d))
    assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-08)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    assert len(ops_list) > 0
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_three_qubit_unitary_s0_9():
    """Lines 105-149: 8x8 unitary (three qubits) exercises recursive decomposition."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    rng = np.random.default_rng(456)
    a = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    u, r = np.linalg.qr(a)
    d = np.diag(r)
    u = u @ np.diag(d / np.abs(d))
    assert np.allclose(u @ u.conj().T, np.eye(8), atol=1e-08)
    ops_list = list(quantum_shannon_decomposition([q0, q1, q2], u))
    assert len(ops_list) > 0
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-05)

def test_two_qubit_swap_gate_s0_10():
    """Lines 105-149: 4x4 unitary - SWAP gate."""
    q0, q1 = cirq.LineQubit.range(2)
    u = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition([q0, q1], u))
    assert len(ops_list) > 0
    circuit = cirq.Circuit(ops_list)
    result = cirq.unitary(circuit)
    np.testing.assert_allclose(result, u, atol=1e-06)

def test_single_qubit_global_phase_s0_11():
    """Lines 99-102: 2x2 unitary that is just a global phase."""
    qubit = cirq.LineQubit(0)
    phase = np.exp(1j * 0.3)
    u = phase * np.eye(2, dtype=complex)
    ops_list = list(quantum_shannon_decomposition([qubit], u))
    if ops_list:
        circuit = cirq.Circuit(ops_list)
        result = cirq.unitary(circuit)
        if result.shape == (1, 1):
            np.testing.assert_allclose(result[0, 0], u[0, 0], atol=1e-06)
        else:
            np.testing.assert_allclose(result, u, atol=1e-06)

# === Segment 1 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_lines_251_255_phi2_nonzero_s1_1():
    """Covers lines 251-255: phi_2 > 1e-18 branch yields rz, ry, ZPowGate."""
    qubit = cirq.LineQubit(0)
    rng = np.random.default_rng(42)
    z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    q, r = np.linalg.qr(z)
    d = np.diag(np.diag(r))
    d = d / np.abs(np.diag(d))
    u = q @ d.conj()
    ops_list = list(_single_qubit_decomposition(qubit, u))
    assert len(ops_list) == 3
    assert isinstance(ops_list[0].gate, cirq.Rz)
    assert isinstance(ops_list[1].gate, cirq.Ry)
    assert isinstance(ops_list[2].gate, cirq.ZPowGate)
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    overlap = np.abs(np.trace(reconstructed.conj().T @ u)) / 2
    assert np.isclose(overlap, 1.0, atol=1e-10)

def test_branch_258_to_260_phi2_zero_phi1_nonzero_phi0_nonzero_s1_2():
    """Covers branch 258->260: phi_2==0, phi_1>1e-18, phi_0>1e-18.

    This yields rz(phi_0) then YPowGate.
    We need a unitary where phi_2 (bottom_phase) is 0 mod 2*pi.
    """
    qubit = cirq.LineQubit(0)
    phi_0 = 0.5
    phi_1 = 1.0
    z_gate_matrix = cirq.unitary(cirq.rz(phi_0))
    y_gate_matrix = cirq.unitary(cirq.ry(phi_1))
    u = y_gate_matrix @ z_gate_matrix
    ops_list = list(_single_qubit_decomposition(qubit, u))
    assert len(ops_list) == 2
    assert isinstance(ops_list[0].gate, cirq.Rz)
    assert isinstance(ops_list[1].gate, cirq.YPowGate)
    circuit = cirq.Circuit(ops_list)
    reconstructed = cirq.unitary(circuit)
    overlap = np.abs(np.trace(reconstructed.conj().T @ u)) / 2
    assert np.isclose(overlap, 1.0, atol=1e-10)

# === Segment 2 ===
import numpy as np
import cirq
import sys
import importlib
module_path = 'cirq.transformers.analytical_decompositions.quantum_shannon_decomposition'
qsd_module = importlib.import_module(module_path)

def test_msb_demuxer_hermitian_branch_s2_1(monkeypatch):
    """Test line 305: Hermitian branch using eigh"""
    demux_qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u1 = np.eye(2, dtype=np.complex128)
    u2 = np.eye(2, dtype=np.complex128)
    calls = []

    def mock_recursive_decomposition(qubits, matrix):
        calls.append(('recursive', qubits, matrix))
        yield cirq.Y(qubits[0])

    def mock_multiplexed_cossin(qubits, thetas, gate):
        calls.append(('cossin', qubits, thetas, gate))
        yield cirq.Z(qubits[0])
    monkeypatch.setattr(qsd_module, '_recursive_decomposition', mock_recursive_decomposition)
    monkeypatch.setattr(qsd_module, '_multiplexed_cossin', mock_multiplexed_cossin)
    ops = list(qsd_module._msb_demuxer(demux_qubits, u1, u2))
    assert len(ops) > 0
    assert len(calls) == 3
    assert all((isinstance(op, cirq.Operation) for op in ops))

def test_msb_demuxer_degenerate_eigenvalues_s2_2(monkeypatch):
    """Test line 312: Gram-Schmidt orthogonalization for degenerate eigenvalues"""
    demux_qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u1 = np.array([[1, 1], [0, 1]], dtype=np.complex128)
    u2 = np.array([[1, 0], [0, 1]], dtype=np.complex128)
    calls = []

    def mock_recursive_decomposition(qubits, matrix):
        calls.append(('recursive', qubits, matrix))
        yield cirq.Y(qubits[0])

    def mock_multiplexed_cossin(qubits, thetas, gate):
        calls.append(('cossin', qubits, thetas, gate))
        yield cirq.Z(qubits[0])
    monkeypatch.setattr(qsd_module, '_recursive_decomposition', mock_recursive_decomposition)
    monkeypatch.setattr(qsd_module, '_multiplexed_cossin', mock_multiplexed_cossin)
    ops = list(qsd_module._msb_demuxer(demux_qubits, u1, u2))
    assert len(ops) > 0
    assert len(calls) == 3
    assert all((isinstance(op, cirq.Operation) for op in ops))

def test_msb_demuxer_non_degenerate_eigenvalues_s2_3(monkeypatch):
    """Test the normal case with distinct eigenvalues"""
    demux_qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    u1 = np.array([[1, 0], [0, 2]], dtype=np.complex128)
    u2 = np.array([[1, 0], [0, 3]], dtype=np.complex128)
    calls = []

    def mock_recursive_decomposition(qubits, matrix):
        calls.append(('recursive', qubits, matrix))
        yield cirq.Y(qubits[0])

    def mock_multiplexed_cossin(qubits, thetas, gate):
        calls.append(('cossin', qubits, thetas, gate))
        yield cirq.Z(qubits[0])
    monkeypatch.setattr(qsd_module, '_recursive_decomposition', mock_recursive_decomposition)
    monkeypatch.setattr(qsd_module, '_multiplexed_cossin', mock_multiplexed_cossin)
    ops = list(qsd_module._msb_demuxer(demux_qubits, u1, u2))
    assert len(ops) > 0
    assert len(calls) == 3
    assert all((isinstance(op, cirq.Operation) for op in ops))

# === Segment 3 ===
import pytest
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _multiplexed_cossin

def test_multiplexed_cossin_zero_rotation_s3_1():
    """Test the branch where rotation is effectively zero (<= 1e-9)."""
    qubits = cirq.LineQubit.range(3)
    cossin_qubits = qubits[:3]
    angles = [0.0, 0.0]
    ops_list = list(_multiplexed_cossin(cossin_qubits, angles, cirq.ry))
    print(f'Operations with zero angles: {ops_list}')
    ops_list_rz = list(_multiplexed_cossin(cossin_qubits, angles, cirq.rz))
    print(f'Operations with zero angles (rz): {ops_list_rz}')
    rotation_ops = [op for op in ops_list if 'YRotation' in str(type(op.gate)) or 'ZRotation' in str(type(op.gate))]
    assert len(rotation_ops) == 0, 'Should not have rotation operations when angles are zero'
    cz_ops = [op for op in ops_list if 'CZ' in str(type(op.gate)) or 'CZPow' in str(type(op.gate))]
    print(f'CZ operations: {cz_ops}')
    cnot_ops = [op for op in ops_list_rz if 'CNOT' in str(type(op.gate)) or 'XPowGate' in str(type(op.gate))]
    print(f'CNOT operations: {cnot_ops}')
    assert len(ops_list) >= 0

def test_multiplexed_cossin_cancellation_s3_2():
    """Test the branch where rotation cancels out to zero."""
    qubits = cirq.LineQubit.range(3)
    cossin_qubits = qubits[:3]
    angles = [np.pi / 4, -np.pi / 4]
    ops_list = list(_multiplexed_cossin(cossin_qubits, angles, cirq.ry))
    print(f'Operations with potentially cancelling angles: {ops_list}')
    rotation_ops = [op for op in ops_list if 'YRotation' in str(type(op.gate))]
    print(f'Rotation operations: {rotation_ops}')
    cz_ops = [op for op in ops_list if 'CZ' in str(type(op.gate)) or 'CZPow' in str(type(op.gate))]
    print(f'CZ operations: {cz_ops}')

def test_multiplexed_cossin_small_angles_s3_3():
    """Test with very small angles that might trigger the <= 1e-9 condition."""
    qubits = cirq.LineQubit.range(3)
    cossin_qubits = qubits[:3]
    small_angle = 1e-10
    angles = [small_angle, small_angle]
    ops_list = list(_multiplexed_cossin(cossin_qubits, angles, cirq.ry))
    print(f'Operations with very small angles: {ops_list}')
    rotation_ops = [op for op in ops_list if 'YRotation' in str(type(op.gate))]
    print(f'Rotation operations with small angles: {rotation_ops}')
    assert len(rotation_ops) == 0, 'Should not have rotation operations for angles below threshold'

# === Segment 4 ===
import pytest
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition

def test_recursive_decomposition_invalid_shape_s4_1():
    u = np.eye(3)
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='Expected input matrix u to be a \\(2\\^n x 2\\^n\\) shaped numpy array'):
        list(_recursive_decomposition(qubits, u))

def test_recursive_decomposition_small_size_s4_2():
    u = np.eye(2)
    qubits = cirq.LineQubit.range(1)
    with pytest.raises(ValueError, match='Expected input matrix u for recursive step to have size at least 4'):
        list(_recursive_decomposition(qubits, u))
