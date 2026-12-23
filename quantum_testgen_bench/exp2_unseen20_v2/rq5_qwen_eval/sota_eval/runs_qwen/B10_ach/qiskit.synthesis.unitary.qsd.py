# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero

def _random_unitary(n):
    """Generate a random unitary matrix of size n x n."""
    z = np.random.randn(n, n) + 1j * np.random.randn(n, n)
    q, r = np.linalg.qr(z)
    d = np.diag(r) / np.abs(np.diag(r))
    return q @ np.diag(d)

def test_qs_decomposition_1q_identity_s0_1_s0_1_s0_1():
    """Test decomposition of a 1-qubit identity matrix."""
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_1q_x_gate_s0_2_s0_2_s0_2():
    """Test decomposition of the Pauli-X gate."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_1q_phase_gate_s0_3_s0_3_s0_3():
    """Test decomposition of a phase gate."""
    mat = np.array([[1, 0], [0, 1j]], dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_1q_custom_decomposer_s0_4_s0_4_s0_4():
    """Test decomposition with a custom OneQubitEulerDecomposer."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    decomposer = OneQubitEulerDecomposer()
    circ = qs_decomposition(mat, decomposer_1q=decomposer)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_2q_cnot_s0_5_s0_5_s0_5():
    """Test decomposition of the 2-qubit CNOT gate."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_2q_identity_s0_6_s0_6_s0_6():
    """Test decomposition of the 2-qubit identity."""
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_2q_custom_decomposer_s0_7_s0_7_s0_7():
    """Test 2-qubit decomposition with a custom TwoQubitBasisDecomposer."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    decomposer = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=decomposer)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_random_s0_8_s0_8_s0_8():
    """Test decomposition of a random 3-qubit unitary."""
    np.random.seed(42)
    mat = _random_unitary(8)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_4q_random_s0_9_s0_9_s0_9():
    """Test decomposition of a random 4-qubit unitary."""
    np.random.seed(123)
    mat = _random_unitary(16)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_3q_identity_s0_10_s0_10_s0_10():
    """Test decomposition of the 3-qubit identity."""
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_hadamard_tensor_s0_11_s0_11_s0_11():
    """Test decomposition of H⊗H⊗H."""
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    mat = np.kron(np.kron(h, h), h)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_3q_ccx_s0_12_s0_12_s0_12():
    """Test decomposition of the Toffoli (CCX) gate."""
    mat = np.eye(8, dtype=complex)
    mat[6, 6] = 0
    mat[7, 7] = 0
    mat[6, 7] = 1
    mat[7, 6] = 1
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_3q_opt_a1_false_s0_13_s0_13_s0_13():
    """Test decomposition with opt_a1=False."""
    np.random.seed(7)
    mat = _random_unitary(8)
    circ = qs_decomposition(mat, opt_a1=False)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_3q_opt_a2_false_s0_14_s0_14_s0_14():
    """Test decomposition with opt_a2=False."""
    np.random.seed(7)
    mat = _random_unitary(8)
    circ = qs_decomposition(mat, opt_a2=False)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_3q_both_opts_false_s0_15_s0_15_s0_15():
    """Test decomposition with both opt_a1=False and opt_a2=False."""
    np.random.seed(7)
    mat = _random_unitary(8)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_2q_unitary_gate_s0_16_s0_16_s0_16():
    """Test decomposition of a random 2-qubit unitary."""
    np.random.seed(99)
    mat = _random_unitary(4)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_3q_circuit_has_correct_qubits_s0_17_s0_17_s0_17():
    """Test that the output circuit has the correct number of qubits."""
    np.random.seed(55)
    mat = _random_unitary(8)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3

def test_qs_decomposition_1q_arbitrary_rotation_s0_18_s0_18_s0_18():
    """Test decomposition of an arbitrary single-qubit rotation."""
    theta, phi, lam = (0.3, 0.7, 1.2)
    mat = np.array([[np.cos(theta / 2), -np.exp(1j * lam) * np.sin(theta / 2)], [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * (phi + lam)) * np.cos(theta / 2)]], dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_diagonal_s0_19_s0_19_s0_19():
    """Test decomposition of a diagonal 3-qubit unitary."""
    phases = np.exp(1j * np.array([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]))
    mat = np.diag(phases)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_3q_block_diagonal_s0_20_s0_20_s0_20():
    """Test decomposition of a block-diagonal 3-qubit unitary (triggers opt_a2=False path)."""
    u1 = _random_unitary(4)
    u2 = _random_unitary(4)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u1
    mat[4:, 4:] = u2
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_block_zxz_decomp_s0_21_s0_21_s0_21():
    """Test the _block_zxz_decomp helper function."""
    np.random.seed(10)
    mat = _random_unitary(8)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    X = mat[:n, :n]
    Y = mat[:n, n:]
    U21 = mat[n:, :n]
    U22 = mat[n:, n:]
    reconstructed_B = 2 * (A1.conj().T @ X) - np.eye(n)
    np.testing.assert_allclose(B, reconstructed_B, atol=1e-10)

def test_closest_unitary_s0_22_s0_22_s0_22():
    """Test the _closest_unitary helper function."""
    np.random.seed(20)
    u = _random_unitary(4)
    result = _closest_unitary(u)
    np.testing.assert_allclose(result, u, atol=1e-10)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), atol=1e-10)

def test_closest_unitary_non_unitary_s0_23_s0_23_s0_23():
    """Test _closest_unitary with a non-unitary matrix."""
    mat = np.array([[2, 1], [0, 1]], dtype=complex)
    result = _closest_unitary(mat)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), atol=1e-10)

def test_extract_multiplex_blocks_s0_24_s0_24_s0_24():
    """Test the _extract_multiplex_blocks helper function."""
    np.random.seed(30)
    mat = _random_unitary(8)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_identity_s0_25_s0_25_s0_25():
    """Test _extract_multiplex_blocks on identity matrix."""
    mat = np.eye(8, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    np.testing.assert_allclose(um00, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(um11, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(um01, np.zeros((4, 4)), atol=1e-10)
    np.testing.assert_allclose(um10, np.zeros((4, 4)), atol=1e-10)

def test_off_diagonals_are_zero_true_s0_26_s0_26_s0_26():
    """Test _off_diagonals_are_zero with zero matrices."""
    zero = np.zeros((4, 4))
    assert _off_diagonals_are_zero(zero, zero) is True

def test_off_diagonals_are_zero_false_s0_27_s0_27_s0_27():
    """Test _off_diagonals_are_zero with non-zero matrices."""
    nonzero = np.ones((4, 4))
    zero = np.zeros((4, 4))
    assert _off_diagonals_are_zero(nonzero, zero) is False
    assert _off_diagonals_are_zero(zero, nonzero) is False

def test_off_diagonals_are_zero_near_zero_s0_28_s0_28_s0_28():
    """Test _off_diagonals_are_zero with near-zero matrices."""
    near_zero = np.full((4, 4), 1e-15)
    zero = np.zeros((4, 4))
    assert _off_diagonals_are_zero(near_zero, zero) is True

def test_get_ucrz_s0_29_s0_29_s0_29():
    """Test the _get_ucrz helper function."""
    angles = np.array([0.5, 1.0, 1.5])
    circ = _get_ucrz(4, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4

def test_get_ucrz_zero_angles_s0_30_s0_30_s0_30():
    """Test _get_ucrz with all zero angles."""
    angles = np.array([0.0, 0.0, 0.0])
    circ = _get_ucrz(4, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4

def test_get_ucrz_all_type_s0_31_s0_31_s0_31():
    """Test _get_ucrz with _vw_type='all'."""
    angles = np.array([0.5, 1.0])
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_demultiplex_s0_32_s0_32_s0_32():
    """Test the _demultiplex helper function."""
    np.random.seed(40)
    um0 = _random_unitary(4)
    um1 = _random_unitary(4)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (4, 4)
    assert wmat.shape == (4, 4)

def test_qs_decomposition_3q_unitary_check_s0_33_s0_33_s0_33():
    """Verify that the decomposed circuit is indeed unitary for a 3-qubit case."""
    np.random.seed(50)
    mat = _random_unitary(8)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result @ result.conj().T, np.eye(8), atol=1e-08)

def test_qs_decomposition_2q_hadamard_tensor_s0_34_s0_34_s0_34():
    """Test decomposition of H⊗H."""
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    mat = np.kron(h, h)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_swap_s0_35_s0_35_s0_35():
    """Test decomposition of a SWAP-like gate on 3 qubits."""
    mat = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bits = format(i, '03b')
        swapped = bits[2] + bits[1] + bits[0]
        j = int(swapped, 2)
        mat[j, i] = 1
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_3q_with_both_custom_decomposers_s0_36_s0_36_s0_36():
    """Test with both custom decomposers provided."""
    np.random.seed(60)
    mat = _random_unitary(8)
    decomposer_1q = OneQubitEulerDecomposer()
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=decomposer_1q, decomposer_2q=decomposer_2q)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)

def test_qs_decomposition_1q_with_opt_a1_s0_37_s0_37_s0_37():
    """Test 1-qubit decomposition with opt_a1=True (should still work)."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_2q_with_opt_a2_s0_38_s0_38_s0_38():
    """Test 2-qubit decomposition with opt_a2=True."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(mat, opt_a2=True)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_z_rotations_s0_39_s0_39_s0_39():
    """Test decomposition of a diagonal unitary with Z-rotations on 3 qubits."""
    rz1 = np.array([[np.exp(-1j * 0.3), 0], [0, np.exp(1j * 0.3)]])
    rz2 = np.array([[np.exp(-1j * 0.5), 0], [0, np.exp(1j * 0.5)]])
    rz3 = np.array([[np.exp(-1j * 0.7), 0], [0, np.exp(1j * 0.7)]])
    mat = np.kron(np.kron(rz1, rz2), rz3)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-08)
'Second set of pytest unit tests for qiskit.synthesis.unitary.qsd covering\nedge cases, optional flags, and exception paths.'
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero, _apply_a2

def _random_unitary_s1(n):
    """Return a Haar-random unitary of size n x n using QR decomposition."""
    rng = np.random.default_rng(42)
    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(z)
    d = np.diag(r) / np.abs(np.diag(r))
    q = q * d
    return q

def _identity_unitary(n):
    return np.eye(n, dtype=complex)

def test_identity_2x2_returns_empty_circuit_s1_1_s0_40_s0_40():
    """Identity on 1 qubit should return a circuit with no gates."""
    circ = qs_decomposition(np.eye(2))
    assert circ.data == []
    assert circ.num_qubits == 1

def test_identity_4x4_returns_empty_circuit_s1_2_s0_41_s0_41():
    """Identity on 2 qubits should return a circuit with no gates."""
    circ = qs_decomposition(np.eye(4))
    assert circ.data == []
    assert circ.num_qubits == 2

def test_identity_8x8_returns_empty_circuit_s1_3_s0_42_s0_42():
    """Identity on 3 qubits should return a circuit with no gates."""
    circ = qs_decomposition(np.eye(8))
    assert circ.data == []
    assert circ.num_qubits == 3

def test_2x2_pauli_x_s1_4_s0_43_s0_43():
    """Pauli-X is a valid 2×2 unitary."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_2x2_phase_gate_s1_5_s0_44_s0_44():
    """S gate (phase gate)."""
    mat = np.array([[1, 0], [0, 1j]], dtype=complex)
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_2x2_with_custom_decomposer_s1_6_s0_45_s0_45():
    """Pass a custom OneQubitEulerDecomposer for a 2×2 matrix."""
    mat = _random_unitary_s1(2)
    dec = OneQubitEulerDecomposer('U')
    circ = qs_decomposition(mat, decomposer_1q=dec)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_4x4_cnot_s1_7_s0_46_s0_46():
    """CNOT gate decomposition."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_4x4_with_opt_a2_true_and_depth_gt0_s1_8_s0_47_s0_47():
    """When opt_a2=True and _depth>0, a UnitaryGate wrapper is used for 2q."""
    mat = _random_unitary_s1(4)
    circ = qs_decomposition(mat, opt_a2=True, _depth=1)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_4x4_with_opt_a2_false_s1_9_s0_48_s0_48():
    """opt_a2=False on a 4×4 matrix should still decompose correctly."""
    mat = _random_unitary_s1(4)
    circ = qs_decomposition(mat, opt_a2=False)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_4x4_with_custom_2q_decomposer_s1_10_s0_49_s0_49():
    """Pass a custom TwoQubitBasisDecomposer for a 4×4 matrix."""
    mat = _random_unitary_s1(4)
    dec = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=dec)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_8x8_random_unitary_s1_11_s0_50_s0_50():
    """Decompose a random 3-qubit unitary and verify correctness."""
    mat = _random_unitary_s1(8)
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_8x8_opt_a1_false_s1_12_s0_51_s0_51():
    """opt_a1=False should still produce a correct decomposition."""
    mat = _random_unitary_s1(8)
    circ = qs_decomposition(mat, opt_a1=False)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_8x8_opt_a2_false_s1_13_s0_52_s0_52():
    """opt_a2=False should still produce a correct decomposition."""
    mat = _random_unitary_s1(8)
    circ = qs_decomposition(mat, opt_a2=False)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_8x8_both_opt_flags_false_s1_14_s0_53_s0_53():
    """Both opt_a1=False and opt_a2=False."""
    mat = _random_unitary_s1(8)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_16x16_random_unitary_s1_15_s0_54_s0_54():
    """Decompose a random 4-qubit unitary."""
    mat = _random_unitary_s1(16)
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-07)

def test_block_diagonal_8x8_s1_16_s0_55_s0_55():
    """A block-diagonal 8×8 unitary (controlled structure) should decompose."""
    u4 = _random_unitary_s1(4)
    v4 = _random_unitary_s1(4)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u4
    mat[4:, 4:] = v4
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_block_diagonal_8x8_opt_a2_explicit_false_s1_17_s0_56_s0_56():
    """Explicitly set opt_a2=False on a block-diagonal matrix."""
    u4 = _random_unitary_s1(4)
    v4 = _random_unitary_s1(4)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u4
    mat[4:, 4:] = v4
    circ = qs_decomposition(mat, opt_a2=False)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_deprecated_callable_decomposer_1q_s1_18_s0_57_s0_57():
    """Passing a plain callable (not OneQubitEulerDecomposer) as decomposer_1q
    should emit a DeprecationWarning."""
    mat = _random_unitary_s1(8)
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        qs_decomposition(mat, decomposer_1q=lambda m: OneQubitEulerDecomposer()(m))

def test_deprecated_callable_decomposer_2q_s1_19_s0_58_s0_58():
    """Passing a plain callable (not TwoQubitBasisDecomposer) as decomposer_2q
    should emit a DeprecationWarning."""
    mat = _random_unitary_s1(8)
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        qs_decomposition(mat, decomposer_2q=lambda m: TwoQubitBasisDecomposer(CXGate())(m))

def test_no_warning_with_proper_decomposer_types_s1_20_s0_59_s0_59():
    """Using the correct decomposer types should NOT emit deprecation warnings."""
    mat = _random_unitary_s1(8)
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        qs_decomposition(mat, decomposer_1q=OneQubitEulerDecomposer(), decomposer_2q=TwoQubitBasisDecomposer(CXGate()))

def test_closest_unitary_already_unitary_s1_21_s0_60_s0_60():
    """If the input is already unitary, _closest_unitary should return it."""
    mat = _random_unitary_s1(4)
    result = _closest_unitary(mat)
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_closest_unitary_non_unitary_s1_22_s0_61_s0_61():
    """A non-unitary matrix should be projected to the nearest unitary."""
    mat = np.array([[2, 0], [0, 1]], dtype=complex)
    result = _closest_unitary(mat)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), atol=1e-10)

def test_closest_unitary_identity_s1_23_s0_62_s0_62():
    """Identity input should return identity."""
    result = _closest_unitary(np.eye(4))
    np.testing.assert_allclose(result, np.eye(4), atol=1e-10)

def test_block_zxz_decomp_2x2_s1_24_s0_63_s0_63():
    """Block ZXZ decomposition on a 2×2 unitary."""
    mat = _random_unitary_s1(2)
    A1, A2, B, C = _block_zxz_decomp(mat)
    assert A1.shape == (1, 1)
    assert A2.shape == (1, 1)
    assert B.shape == (1, 1)
    assert C.shape == (1, 1)

def test_block_zxz_decomp_4x4_s1_25_s0_64_s0_64():
    """Block ZXZ decomposition on a 4×4 unitary."""
    mat = _random_unitary_s1(4)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_8x8_s1_26_s0_65_s0_65():
    """Block ZXZ decomposition on an 8×8 unitary."""
    mat = _random_unitary_s1(8)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_extract_multiplex_blocks_4x4_ctrl0_s1_27_s0_66_s0_66():
    """Extract multiplex blocks from a 4×4 unitary with ctrl_index=0."""
    mat = _random_unitary_s1(4)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)

def test_extract_multiplex_blocks_8x8_ctrl1_s1_28_s0_67_s0_67():
    """Extract multiplex blocks from an 8×8 unitary with ctrl_index=1."""
    mat = _random_unitary_s1(8)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_identity_s1_29_s0_68_s0_68():
    """For identity, off-diagonal blocks should be zero."""
    mat = np.eye(4)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), atol=1e-12)

def test_off_diagonals_zero_true_s1_30_s0_69_s0_69():
    """Both blocks are zero → should return True."""
    z = np.zeros((2, 2))
    assert _off_diagonals_are_zero(z, z) is True

def test_off_diagonals_zero_false_um01_s1_31_s0_70_s0_70():
    """um01 is non-zero → should return False."""
    z = np.zeros((2, 2))
    nz = np.ones((2, 2))
    assert _off_diagonals_are_zero(nz, z) is False

def test_off_diagonals_zero_false_um10_s1_32_s0_71_s0_71():
    """um10 is non-zero → should return False."""
    z = np.zeros((2, 2))
    nz = np.ones((2, 2))
    assert _off_diagonals_are_zero(z, nz) is False

def test_off_diagonals_zero_custom_atol_s1_33_s0_72_s0_72():
    """Very small off-diagonal values should pass with a large atol."""
    tiny = np.full((2, 2), 1e-06)
    z = np.zeros((2, 2))
    assert _off_diagonals_are_zero(tiny, z, atol=0.0001) is True
    assert _off_diagonals_are_zero(tiny, z, atol=1e-08) is False

def test_get_ucrz_single_angle_s1_34_s0_73_s0_73():
    """Single angle → 1-qubit target, no controls."""
    circ = _get_ucrz(1, [np.pi / 4])
    assert circ.num_qubits == 1
    assert len(circ.data) == 1

def test_get_ucrz_two_qubits_s1_35_s0_74_s0_74():
    """Two qubits → 1 control, 1 target."""
    circ = _get_ucrz(2, [0.1, 0.2])
    assert circ.num_qubits == 2
    gate_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in gate_names
    assert 'cx' in gate_names

def test_get_ucrz_zero_angles_s1_36_s0_75_s0_75():
    """All-zero angles should produce no rz gates (only cx for structure)."""
    circ = _get_ucrz(3, [0.0, 0.0, 0.0])
    gate_names = [inst.operation.name for inst in circ.data]
    assert 'rz' not in gate_names

def test_get_ucrz_vw_type_all_s1_37_s0_76_s0_76():
    """_vw_type='all' should add an extra CX at the end."""
    circ_all = _get_ucrz(3, [0.5, 0.5, 0.5], _vw_type='all')
    circ_default = _get_ucrz(3, [0.5, 0.5, 0.5])
    assert len(circ_all.data) >= len(circ_default.data)

def test_demultiplex_vw_type_all_s1_38_s0_77_s0_77():
    """_vw_type='all' should decompose both V and W."""
    n = 2
    um0 = _random_unitary_s1(n)
    um1 = _random_unitary_s1(n)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (n, n)
    assert wmat.shape == (n, n)

def test_demultiplex_vw_type_only_w_s1_39_s0_78_s0_78():
    """_vw_type='only_w' should decompose only W."""
    n = 2
    um0 = _random_unitary_s1(n)
    um1 = _random_unitary_s1(n)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_vw_type_only_v_s1_40_s0_79_s0_79():
    """_vw_type='only_v' should decompose only V."""
    n = 2
    um0 = _random_unitary_s1(n)
    um1 = _random_unitary_s1(n)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_with_opt_a1_s1_41_s0_80_s0_80():
    """opt_a1=True should still produce a valid circuit."""
    n = 2
    um0 = _random_unitary_s1(n)
    um1 = _random_unitary_s1(n)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_with_ctrl_index_s1_42_s0_81_s0_81():
    """Explicit _ctrl_index should be accepted."""
    n = 2
    um0 = _random_unitary_s1(n)
    um1 = _random_unitary_s1(n)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='all', _ctrl_index=0)
    assert isinstance(circ, QuantumCircuit)

def test_apply_a2_no_qsd2q_gates_s1_43_s0_82_s0_82():
    """If there are no qsd2q gates, _apply_a2 should return the circuit unchanged."""
    circ = QuantumCircuit(2)
    circ.cx(0, 1)
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)

def test_apply_a2_single_qsd2q_s1_44_s0_83_s0_83():
    """A circuit with exactly one qsd2q gate should have it renamed to 'Unitary'."""
    mat = _random_unitary_s1(4)
    circ = QuantumCircuit(2)
    ug = UnitaryGate(mat)
    ug.name = 'qsd2q'
    circ.append(ug, [0, 1])
    result = _apply_a2(circ)
    names = [inst.operation.name for inst in result.data]
    assert 'Unitary' in names

def test_non_unitary_2x2_s1_45_s0_84_s0_84():
    """A non-unitary 2×2 matrix should still be decomposed (closest unitary)."""
    mat = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_near_identity_8x8_s1_46_s0_85_s0_85():
    """A matrix very close to identity should decompose correctly."""
    mat = np.eye(8, dtype=complex)
    mat[0, 0] = 1 + 1e-14
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

@pytest.mark.parametrize('n_qubits', [1, 2, 3])
def test_random_unitary_correctness_s1_47_s0_86_s0_86(n_qubits):
    """Parametrized test for random unitaries of different sizes."""
    dim = 2 ** n_qubits
    mat = _random_unitary_s1(dim)
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

@pytest.mark.parametrize('opt_a1', [True, False])
@pytest.mark.parametrize('opt_a2', [True, False])
def test_all_flag_combinations_8x8_s1_48_s0_87_s0_87(opt_a1, opt_a2):
    """Test all four combinations of opt_a1 and opt_a2 on an 8×8 unitary."""
    mat = _random_unitary_s1(8)
    circ = qs_decomposition(mat, opt_a1=opt_a1, opt_a2=opt_a2)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_output_circuit_qubit_count_s1_49_s0_88_s0_88():
    """The output circuit should have the correct number of qubits."""
    for n in [1, 2, 3, 4]:
        dim = 2 ** n
        mat = _random_unitary_s1(dim)
        circ = qs_decomposition(mat)
        assert circ.num_qubits == n

def test_output_circuit_is_quantum_circuit_s1_50_s0_89_s0_89():
    """The return type should be QuantumCircuit."""
    mat = _random_unitary_s1(4)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)

def test_complex_phase_unitary_s1_51_s0_90_s0_90():
    """A diagonal unitary with complex phases."""
    mat = np.diag([1, 1j, -1, -1j]).astype(complex)
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_both_decomposers_provided_s1_52_s0_91_s0_91():
    """Provide both decomposer_1q and decomposer_2q for an 8×8 unitary."""
    mat = _random_unitary_s1(8)
    d1 = OneQubitEulerDecomposer()
    d2 = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=d1, decomposer_2q=d2)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_depth_parameter_positive_s1_53_s0_92_s0_92():
    """Passing _depth > 0 should still produce a correct decomposition."""
    mat = _random_unitary_s1(8)
    circ = qs_decomposition(mat, _depth=2)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_controlled_random_unitary_s1_54_s0_93_s0_93():
    """A controlled-U gate (block diagonal with random 4×4 block)."""
    u4 = _random_unitary_s1(4)
    mat = np.eye(8, dtype=complex)
    mat[4:, 4:] = u4
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)
import numpy as np
from qiskit.synthesis.unitary.qsd import _extract_multiplex_blocks

def test_extract_multiplex_blocks_k1_s1_1_s0_94():
    """Test _extract_multiplex_blocks with k=1 on a 4-qubit (16x16) unitary.
    The mutant uses k+nqubits-1 instead of k+nqubits in the second moveaxis,
    which moves the wrong axis and produces incorrect block extraction."""
    np.random.seed(42)
    n = 4
    dim = 2 ** n
    from scipy.stats import unitary_group
    umat = unitary_group.rvs(dim)
    k = 1
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, k)
    nqubits = n
    halfdim = dim // 2
    utensor = umat.reshape((2,) * (2 * nqubits))
    utensor = np.moveaxis(utensor, k, 0)
    utensor = np.moveaxis(utensor, k + nqubits, nqubits)
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    expected_um00 = ud4[0, :, 0, :]
    expected_um11 = ud4[1, :, 1, :]
    expected_um01 = ud4[0, :, 1, :]
    expected_um10 = ud4[1, :, 0, :]
    np.testing.assert_allclose(um00, expected_um00, atol=1e-10)
    np.testing.assert_allclose(um11, expected_um11, atol=1e-10)
    np.testing.assert_allclose(um01, expected_um01, atol=1e-10)
    np.testing.assert_allclose(um10, expected_um10, atol=1e-10)

def test_extract_multiplex_blocks_k2_s1_2_s0_95():
    """Test _extract_multiplex_blocks with k=2 on a 4-qubit (16x16) unitary.
    The mutant's off-by-one in the second moveaxis will move the wrong axis."""
    from scipy.stats import unitary_group
    np.random.seed(123)
    n = 4
    dim = 2 ** n
    umat = unitary_group.rvs(dim)
    k = 2
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, k)
    nqubits = n
    halfdim = dim // 2
    utensor = umat.reshape((2,) * (2 * nqubits))
    utensor = np.moveaxis(utensor, k, 0)
    utensor = np.moveaxis(utensor, k + nqubits, nqubits)
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    expected_um00 = ud4[0, :, 0, :]
    expected_um11 = ud4[1, :, 1, :]
    expected_um01 = ud4[0, :, 1, :]
    expected_um10 = ud4[1, :, 0, :]
    np.testing.assert_allclose(um00, expected_um00, atol=1e-10)
    np.testing.assert_allclose(um11, expected_um11, atol=1e-10)
    np.testing.assert_allclose(um01, expected_um01, atol=1e-10)
    np.testing.assert_allclose(um10, expected_um10, atol=1e-10)

# === Segment 1 ===
def test_block_zxz_decomp_returns_conjugate_transpose_s1_1():
    """Test that _block_zxz_decomp returns C (conjugate transpose of Cdg), not Cdg itself.
    The mutant returns Cdg instead of C, which differs by conjugate transpose."""
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.synthesis.unitary.qsd import _block_zxz_decomp
    np.random.seed(99)
    dim = 4
    n = dim // 2
    umat = unitary_group.rvs(dim)
    A1, A2, B, C = _block_zxz_decomp(umat)
    X = umat[:n, :n]
    Y = umat[:n, n:]
    U21 = umat[n:, :n]
    U22 = umat[n:, n:]
    import scipy.linalg
    VX, S, WXdg = scipy.linalg.svd(X)
    Sigma = np.diag(S)
    VXdg = VX.conj().T
    UX = VX @ WXdg
    VY, S, WYdg = scipy.linalg.svd(Y)
    Sigma = np.diag(S)
    VYdg = VY.conj().T
    UY = VY @ WYdg
    UYdg = UY.conj().T
    Cdg_expected = 1j * UYdg @ UX
    C_expected = Cdg_expected.conj().T
    np.testing.assert_allclose(C, C_expected, atol=1e-10)
    assert not np.allclose(C, Cdg_expected, atol=1e-10), 'C should be Cdg.conj().T, not Cdg itself'
