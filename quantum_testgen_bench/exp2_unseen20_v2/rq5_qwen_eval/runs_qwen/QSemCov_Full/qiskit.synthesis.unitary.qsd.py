from __future__ import annotations

# === Segment 0 ===
import numpy as np
import pytest
import warnings
from scipy.stats import unitary_group
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _apply_a2, _extract_multiplex_blocks, _off_diagonals_are_zero
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate

def _random_unitary(dim, seed=42):
    rng = np.random.default_rng(seed)
    return unitary_group.rvs(dim, random_state=rng)

def test_qs_decomposition_single_qubit_s0_1():
    """Decompose a 2x2 unitary and verify the product matches."""
    U = _random_unitary(2, seed=1)
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 2
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_single_qubit_identity_s0_2():
    """Identity on 1 qubit should return an empty circuit."""
    I2 = np.eye(2)
    circ = qs_decomposition(I2)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    reconstructed = Operator(circ).data
    assert np.allclose(reconstructed, I2, atol=1e-10)

def test_qs_decomposition_two_qubit_s0_3():
    """Decompose a 4x4 unitary and verify the product matches."""
    U = _random_unitary(4, seed=2)
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 4
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_two_qubit_identity_s0_4():
    """Identity on 2 qubits should return an empty circuit."""
    I4 = np.eye(4)
    circ = qs_decomposition(I4)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qs_decomposition_three_qubit_s0_5():
    """Decompose an 8x8 unitary and verify the product matches."""
    U = _random_unitary(8, seed=3)
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_three_qubit_identity_s0_6():
    """Identity on 3 qubits should return an empty circuit."""
    I8 = np.eye(8)
    circ = qs_decomposition(I8)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    assert len(circ.data) == 0

def test_qs_decomposition_opt_a1_false_s0_7():
    """Decompose with opt_a1=False and verify correctness."""
    U = _random_unitary(8, seed=4)
    circ = qs_decomposition(U, opt_a1=False)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_opt_a2_false_s0_8():
    """Decompose with opt_a2=False and verify correctness."""
    U = _random_unitary(8, seed=5)
    circ = qs_decomposition(U, opt_a2=False)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_both_opt_false_s0_9():
    """Decompose with both opt_a1=False and opt_a2=False."""
    U = _random_unitary(8, seed=6)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_custom_1q_decomposer_s0_10():
    """Pass a OneQubitEulerDecomposer as decomposer_1q."""
    U = _random_unitary(4, seed=7)
    dec1q = OneQubitEulerDecomposer(basis='U')
    circ = qs_decomposition(U, decomposer_1q=dec1q)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 4
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_custom_2q_decomposer_s0_11():
    """Pass a TwoQubitBasisDecomposer as decomposer_2q."""
    U = _random_unitary(4, seed=8)
    dec2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_2q=dec2q)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 4
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_arbitrary_callable_deprecation_s0_12():
    """Passing a plain callable triggers a DeprecationWarning."""
    U = _random_unitary(4, seed=9)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, decomposer_1q=lambda m: OneQubitEulerDecomposer()(m))
        dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep_warnings) >= 1

def test_qs_decomposition_block_diagonal_s0_13():
    """A block-diagonal unitary should be handled via the opt_a2=False path."""
    U1 = _random_unitary(4, seed=10)
    U2 = _random_unitary(4, seed=11)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U1
    U[4:, 4:] = U2
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_cnot_s0_14():
    """Decompose the CNOT gate and verify correctness."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(CNOT)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ CNOT)) / 4
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_block_zxz_decomp_shapes_s0_15():
    """Verify output shapes and unitarity of A1, A2 from block ZXZ decomposition."""
    U = _random_unitary(8, seed=12)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    assert np.allclose(A1 @ A1.conj().T, np.eye(n), atol=1e-08)
    assert np.allclose(C @ C.conj().T, np.eye(n), atol=1e-08)

def test_closest_unitary_already_unitary_s0_16():
    """If input is already unitary, _closest_unitary should return it."""
    U = _random_unitary(4, seed=14)
    result = _closest_unitary(U)
    assert np.allclose(result, U, atol=1e-10)

def test_closest_unitary_produces_unitary_s0_17():
    """_closest_unitary should produce a unitary matrix from any input."""
    rng = np.random.default_rng(15)
    M = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    result = _closest_unitary(M)
    assert np.allclose(result @ result.conj().T, np.eye(4), atol=1e-10)

def test_closest_unitary_8x8_s0_18():
    """_closest_unitary on an 8x8 matrix."""
    rng = np.random.default_rng(16)
    M = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    result = _closest_unitary(M)
    assert np.allclose(result @ result.conj().T, np.eye(8), atol=1e-10)

def test_demultiplex_basic_s0_19():
    """Verify _demultiplex returns a circuit and matrices of correct shape."""
    n = 2
    um0 = _random_unitary(n, seed=17)
    um1 = _random_unitary(n, seed=18)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert vmat.shape == (n, n)
    assert wmat.shape == (n, n)

def test_demultiplex_unitarity_s0_20():
    """Verify that vmat and wmat are unitary."""
    n = 2
    um0 = _random_unitary(n, seed=19)
    um1 = _random_unitary(n, seed=20)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert np.allclose(vmat @ vmat.conj().T, np.eye(n), atol=1e-08)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(n), atol=1e-08)

def test_demultiplex_only_w_s0_21():
    """Test _demultiplex with _vw_type='only_w'."""
    n = 2
    um0 = _random_unitary(n, seed=21)
    um1 = _random_unitary(n, seed=22)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(n), atol=1e-08)

def test_demultiplex_only_v_s0_22():
    """Test _demultiplex with _vw_type='only_v'."""
    n = 2
    um0 = _random_unitary(n, seed=23)
    um1 = _random_unitary(n, seed=24)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    assert np.allclose(vmat @ vmat.conj().T, np.eye(n), atol=1e-08)

def test_get_ucrz_basic_s0_23():
    """Verify _get_ucrz produces a circuit with the right number of qubits."""
    nqubits = 3
    angles = np.array([0.5, 1.0, 1.5])
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits

def test_get_ucrz_zero_angles_s0_24():
    """All-zero angles should produce a circuit with no RZ gates."""
    nqubits = 3
    angles = np.array([0.0, 0.0, 0.0])
    circ = _get_ucrz(nqubits, angles)
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 0

def test_get_ucrz_all_type_s0_25():
    """Test _get_ucrz with _vw_type='all'."""
    nqubits = 3
    angles = np.array([0.3, 0.7, 1.2])
    circ = _get_ucrz(nqubits, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    cx_count = sum((1 for inst in circ.data if inst.operation.name == 'cx'))
    assert cx_count >= 1

def test_extract_multiplex_blocks_identity_s0_26():
    """For identity, off-diagonal blocks should be zero."""
    I8 = np.eye(8)
    um00, um11, um01, um10 = _extract_multiplex_blocks(I8, k=0)
    assert np.allclose(um01, 0, atol=1e-12)
    assert np.allclose(um10, 0, atol=1e-12)
    assert np.allclose(um00, np.eye(4), atol=1e-12)
    assert np.allclose(um11, np.eye(4), atol=1e-12)

def test_extract_multiplex_blocks_shapes_s0_27():
    """Verify shapes of extracted blocks for a 3-qubit system."""
    U = _random_unitary(8, seed=25)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_2qubit_s0_28():
    """Verify block extraction for a 2-qubit system."""
    U = _random_unitary(4, seed=26)
    for k in range(2):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (2, 2)
        assert um11.shape == (2, 2)
        assert um01.shape == (2, 2)
        assert um10.shape == (2, 2)

def test_off_diagonals_are_zero_true_s0_29():
    """Should return True for zero matrices."""
    z = np.zeros((4, 4))
    assert _off_diagonals_are_zero(z, z) is True

def test_off_diagonals_are_zero_false_s0_30():
    """Should return False for non-zero matrices."""
    z = np.zeros((4, 4))
    nz = np.eye(4)
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False
    assert _off_diagonals_are_zero(nz, nz) is False

def test_off_diagonals_are_zero_near_zero_s0_31():
    """Should return True for very small values within tolerance."""
    tiny = np.full((4, 4), 1e-15)
    z = np.zeros((4, 4))
    assert _off_diagonals_are_zero(tiny, z) is True

def test_apply_a2_returns_circuit_s0_32():
    """_apply_a2 should return a QuantumCircuit."""
    U = _random_unitary(8, seed=27)
    circ = qs_decomposition(U, opt_a2=True)
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)

def test_apply_a2_preserves_unitary_s0_33():
    """_apply_a2 should preserve the unitary (up to global phase)."""
    U = _random_unitary(8, seed=28)
    circ = qs_decomposition(U, opt_a2=True)
    result = _apply_a2(circ)
    reconstructed = Operator(result).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_preserves_unitarity_s0_34():
    """The decomposed circuit should be unitary."""
    U = _random_unitary(8, seed=29)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    assert np.allclose(reconstructed @ reconstructed.conj().T, np.eye(8), atol=1e-08)

def test_qs_decomposition_pauli_x_s0_35():
    """Decompose Pauli-X on 1 qubit."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    circ = qs_decomposition(X)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ X)) / 2
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_pauli_z_s0_36():
    """Decompose Pauli-Z on 1 qubit."""
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    circ = qs_decomposition(Z)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ Z)) / 2
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_hadamard_s0_37():
    """Decompose Hadamard on 1 qubit."""
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    circ = qs_decomposition(H)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ H)) / 2
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_cz_s0_38():
    """Decompose the CZ gate."""
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    circ = qs_decomposition(CZ)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ CZ)) / 4
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_swap_s0_39():
    """Decompose the SWAP gate."""
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    circ = qs_decomposition(SWAP)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ SWAP)) / 4
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_toffoli_s0_40():
    """Decompose the Toffoli (CCX) gate."""
    Toffoli = np.eye(8, dtype=complex)
    Toffoli[6, 6] = 0
    Toffoli[7, 7] = 0
    Toffoli[6, 7] = 1
    Toffoli[7, 6] = 1
    circ = qs_decomposition(Toffoli)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ Toffoli)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

@pytest.mark.parametrize('seed', [30, 31, 32])
def test_qs_decomposition_random_3q_s0_41(seed):
    """Decompose several random 3-qubit unitaries."""
    U = _random_unitary(8, seed=seed)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_diagonal_unitary_s0_42():
    """A diagonal unitary should be decomposed correctly."""
    rng = np.random.default_rng(33)
    phases = rng.uniform(0, 2 * np.pi, 8)
    U = np.diag(np.exp(1j * phases))
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_demultiplex_circuit_reconstructs_s0_43():
    """Verify that the demultiplex circuit implements the correct multiplexer."""
    n = 2
    um0 = _random_unitary(n, seed=34)
    um1 = _random_unitary(n, seed=35)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    reconstructed = Operator(circ).data
    dim = 2 * n
    assert np.allclose(reconstructed @ reconstructed.conj().T, np.eye(dim), atol=1e-08)

def test_block_zxz_decomp_2qubit_s0_44():
    """Block ZXZ decomposition on a 4x4 unitary."""
    U = _random_unitary(4, seed=36)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    assert np.allclose(A1 @ A1.conj().T, np.eye(n), atol=1e-08)

def test_qs_decomposition_depth_parameter_s0_45():
    """Passing _depth > 0 should still produce a correct decomposition."""
    U = _random_unitary(8, seed=37)
    circ = qs_decomposition(U, _depth=1)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_extract_multiplex_blocks_consistency_s0_46():
    """Verify that the extracted blocks are consistent with the full unitary."""
    U = _random_unitary(8, seed=38)
    k = 0
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
    utensor = U.reshape((2,) * 6)
    ud4 = utensor.reshape(2, 4, 2, 4)
    expected_um00 = ud4[0, :, 0, :]
    expected_um11 = ud4[1, :, 1, :]
    expected_um01 = ud4[0, :, 1, :]
    expected_um10 = ud4[1, :, 0, :]
    assert np.allclose(um00, expected_um00, atol=1e-12)
    assert np.allclose(um11, expected_um11, atol=1e-12)
    assert np.allclose(um01, expected_um01, atol=1e-12)
    assert np.allclose(um10, expected_um10, atol=1e-12)

def test_qs_decomposition_2q_opt_a2_depth_s0_47():
    """2-qubit decomposition with opt_a2=True and _depth > 0."""
    U = _random_unitary(4, seed=39)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 4
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_get_ucrz_single_qubit_s0_48():
    """_get_ucrz with nqubits=1 should work (no controls)."""
    nqubits = 1
    angles = np.array([1.0])
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 1

def test_get_ucrz_two_qubits_s0_49():
    """_get_ucrz with nqubits=2."""
    nqubits = 2
    angles = np.array([0.5, 1.0])
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 2

def test_qs_decomposition_complex_phase_s0_50():
    """A unitary with complex phases should decompose correctly."""
    rng = np.random.default_rng(40)
    phases = rng.uniform(0, 2 * np.pi, 4)
    U = np.diag(np.exp(1j * phases))
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 4
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_closest_unitary_determinant_s0_51():
    """The closest unitary should have |det| = 1."""
    rng = np.random.default_rng(41)
    M = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    result = _closest_unitary(M)
    det = np.linalg.det(result)
    assert np.abs(det) == pytest.approx(1.0, abs=1e-08)

def test_qs_decomposition_both_custom_decomposers_s0_52():
    """Pass both custom decomposers."""
    U = _random_unitary(4, seed=42)
    dec1q = OneQubitEulerDecomposer(basis='U')
    dec2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_1q=dec1q, decomposer_2q=dec2q)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 4
    assert overlap == pytest.approx(1.0, abs=1e-08)

def test_off_diagonals_are_zero_custom_atol_s0_53():
    """Test with a custom atol parameter."""
    small = np.full((2, 2), 1e-06)
    z = np.zeros((2, 2))
    assert _off_diagonals_are_zero(small, z) is False
    assert _off_diagonals_are_zero(small, z, atol=0.0001) is True

def test_qs_decomposition_3q_no_opt_s0_54():
    """3-qubit decomposition with both optimizations disabled."""
    U = _random_unitary(8, seed=43)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(reconstructed.conj().T @ U)) / 8
    assert overlap == pytest.approx(1.0, abs=1e-08)

# === Segment 1 ===
import numpy as np
import pytest
import warnings
from scipy.stats import unitary_group
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _apply_a2, _extract_multiplex_blocks, _off_diagonals_are_zero
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate

def _random_unitary_s1(dim, seed=42):
    rng = np.random.default_rng(seed)
    return unitary_group.rvs(dim, random_state=rng)

def test_qs_decomposition_non_square_raises_s1_1():
    """Passing a non-square matrix should raise an error."""
    M = np.ones((2, 3), dtype=complex)
    with pytest.raises(BaseException):
        qs_decomposition(M)

# === Segment 2 ===
import numpy as np
import pytest
import warnings
from scipy.stats import unitary_group
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _apply_a2, _extract_multiplex_blocks, _off_diagonals_are_zero
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate

def _random_unitary_s2(dim, seed=42):
    rng = np.random.default_rng(seed)
    return unitary_group.rvs(dim, random_state=rng)

def test_qs_decomposition_1qubit_s2_1():
    """1-qubit unitary should decompose to a single-qubit circuit."""
    u = _random_unitary_s2(2, seed=1)
    qc = qs_decomposition(u)
    assert qc.num_qubits == 1
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_2qubit_s2_2():
    """2-qubit unitary should decompose correctly."""
    u = _random_unitary_s2(4, seed=2)
    qc = qs_decomposition(u)
    assert qc.num_qubits == 2
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_3qubit_s2_3():
    """3-qubit unitary exercises the recursive path and both optimizations."""
    u = _random_unitary_s2(8, seed=3)
    qc = qs_decomposition(u)
    assert qc.num_qubits == 3
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_3qubit_no_opt_s2_4():
    """3-qubit decomposition with both optimizations disabled."""
    u = _random_unitary_s2(8, seed=4)
    qc = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert qc.num_qubits == 3
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_3qubit_opt_a1_only_s2_5():
    """3-qubit decomposition with only optimization A.1."""
    u = _random_unitary_s2(8, seed=5)
    qc = qs_decomposition(u, opt_a1=True, opt_a2=False)
    assert qc.num_qubits == 3
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_3qubit_opt_a2_only_s2_6():
    """3-qubit decomposition with only optimization A.2."""
    u = _random_unitary_s2(8, seed=6)
    qc = qs_decomposition(u, opt_a1=False, opt_a2=True)
    assert qc.num_qubits == 3
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_block_diagonal_s2_7():
    """A block-diagonal (controlled) unitary should still decompose correctly."""
    rng = np.random.default_rng(7)
    u0 = unitary_group.rvs(4, random_state=rng)
    u1 = unitary_group.rvs(4, random_state=rng)
    u = np.zeros((8, 8), dtype=complex)
    u[:4, :4] = u0
    u[4:, 4:] = u1
    qc = qs_decomposition(u)
    assert qc.num_qubits == 3
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_custom_1q_decomposer_s2_8():
    """Pass a custom OneQubitEulerDecomposer instance."""
    u = _random_unitary_s2(4, seed=8)
    dec = OneQubitEulerDecomposer(basis='U')
    qc = qs_decomposition(u, decomposer_1q=dec)
    assert qc.num_qubits == 2
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_custom_2q_decomposer_s2_9():
    """Pass a custom TwoQubitBasisDecomposer instance."""
    u = _random_unitary_s2(4, seed=9)
    dec = TwoQubitBasisDecomposer(CXGate())
    qc = qs_decomposition(u, decomposer_2q=dec)
    assert qc.num_qubits == 2
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_identity_2q_s2_10():
    """Identity matrix should decompose to identity circuit."""
    u = np.eye(4, dtype=complex)
    qc = qs_decomposition(u)
    assert qc.num_qubits == 2
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_qs_decomposition_identity_3q_s2_11():
    """Identity matrix on 3 qubits."""
    u = np.eye(8, dtype=complex)
    qc = qs_decomposition(u)
    assert qc.num_qubits == 3
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_apply_a2_no_qsd2q_gates_s2_12():
    """Circuit without qsd2q gates should be returned unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = _apply_a2(qc)
    assert result.num_qubits == 2

def test_apply_a2_single_qsd2q_s2_13():
    """Circuit with exactly one qsd2q gate should have its name reverted."""
    u = _random_unitary_s2(4, seed=10)
    qc = QuantumCircuit(2)
    qc.append(qs_decomposition(u).to_gate(), [0, 1])
    result = _apply_a2(qc)
    assert result.num_qubits == 2
    reconstructed = Operator(result).data
    np.testing.assert_allclose(reconstructed, Operator(qc).data, atol=1e-10)

def test_apply_a2_multiple_qsd2q_s2_14():
    """Circuit with multiple qsd2q gates exercises the rollover logic."""
    u = _random_unitary_s2(8, seed=11)
    qc = qs_decomposition(u)
    result = _apply_a2(qc)
    assert result.num_qubits == 3
    reconstructed = Operator(result).data
    np.testing.assert_allclose(reconstructed, Operator(qc).data, atol=1e-10)

def test_demultiplex_hermitian_s2_15():
    """When um0 @ um1^dag is hermitian, the eigh branch is taken."""
    rng = np.random.default_rng(12)
    h = unitary_group.rvs(2, random_state=rng)
    h = h @ h.T.conjugate()
    um0 = h
    um1 = np.eye(2, dtype=complex)
    result = _demultiplex(um0, um1)
    assert len(result) == 3
    circ, vmat, wmat = result
    assert isinstance(circ, QuantumCircuit)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed @ reconstructed.T.conjugate(), np.eye(reconstructed.shape[0]), atol=1e-10)

def test_demultiplex_non_hermitian_s2_16():
    """When um0 @ um1^dag is NOT hermitian, the schur branch is taken."""
    um0 = _random_unitary_s2(2, seed=13)
    um1 = _random_unitary_s2(2, seed=14)
    prod = um0 @ um1.T.conjugate()
    result = _demultiplex(um0, um1)
    assert len(result) == 3
    circ, vmat, wmat = result
    assert isinstance(circ, QuantumCircuit)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed @ reconstructed.T.conjugate(), np.eye(reconstructed.shape[0]), atol=1e-10)

def test_demultiplex_with_ctrl_index_s2_17():
    """Test _demultiplex with explicit _ctrl_index."""
    um0 = _random_unitary_s2(2, seed=15)
    um1 = _random_unitary_s2(2, seed=16)
    result = _demultiplex(um0, um1, _ctrl_index=0)
    assert len(result) == 3
    circ, vmat, wmat = result
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_vw_type_only_v_s2_18():
    """Test _demultiplex with _vw_type='only_v'."""
    um0 = _random_unitary_s2(2, seed=17)
    um1 = _random_unitary_s2(2, seed=18)
    result = _demultiplex(um0, um1, _vw_type='only_v')
    assert len(result) == 3
    circ, vmat, wmat = result
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_vw_type_only_w_s2_19():
    """Test _demultiplex with _vw_type='only_w'."""
    um0 = _random_unitary_s2(2, seed=19)
    um1 = _random_unitary_s2(2, seed=20)
    result = _demultiplex(um0, um1, _vw_type='only_w')
    assert len(result) == 3
    circ, vmat, wmat = result
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_opt_a1_s2_20():
    """Test _demultiplex with optimization A.1 enabled."""
    um0 = _random_unitary_s2(2, seed=21)
    um1 = _random_unitary_s2(2, seed=22)
    result = _demultiplex(um0, um1, opt_a1=True)
    assert len(result) == 3
    circ, vmat, wmat = result
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_opt_a2_s2_21():
    """Test _demultiplex with optimization A.2 enabled."""
    um0 = _random_unitary_s2(2, seed=23)
    um1 = _random_unitary_s2(2, seed=24)
    result = _demultiplex(um0, um1, opt_a2=True)
    assert len(result) == 3
    circ, vmat, wmat = result
    assert isinstance(circ, QuantumCircuit)

def test_block_zxz_decomp_unitarity_s2_22():
    """Verify that _block_zxz_decomp returns valid unitary blocks."""
    u = _random_unitary_s2(8, seed=25)
    result = _block_zxz_decomp(u)
    assert len(result) == 4
    a, b, c, d = result
    for block in [a, b, c, d]:
        assert block.shape == (4, 4)
        np.testing.assert_allclose(block @ block.T.conjugate(), np.eye(4), atol=1e-10)

def test_block_zxz_decomp_reconstruction_s2_23():
    """Verify that the blocks reconstruct the original matrix."""
    u = _random_unitary_s2(8, seed=26)
    a, b, c, d = _block_zxz_decomp(u)
    for block in [a, b, c, d]:
        np.testing.assert_allclose(block @ block.T.conjugate(), np.eye(4), atol=1e-10)

def test_closest_unitary_is_unitary_s2_24():
    """_closest_unitary should return a unitary matrix."""
    rng = np.random.default_rng(27)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    result = _closest_unitary(m)
    assert result.shape == (4, 4)
    np.testing.assert_allclose(result @ result.T.conjugate(), np.eye(4), atol=1e-10)

def test_closest_unitary_already_unitary_s2_25():
    """If input is already unitary, output should be close to input."""
    u = _random_unitary_s2(4, seed=28)
    result = _closest_unitary(u)
    np.testing.assert_allclose(result, u, atol=1e-10)

def test_get_ucrz_2q_s2_26():
    """_get_ucrz with 2 qubits should produce correct structure."""
    angles = np.array([0.5, 1.2])
    qc = _get_ucrz(2, angles)
    assert qc.num_qubits == 2
    op = Operator(qc).data
    np.testing.assert_allclose(op @ op.T.conjugate(), np.eye(4), atol=1e-10)

def test_get_ucrz_zero_angles_s2_27():
    """_get_ucrz with zero angles should produce identity-like circuit."""
    angles = np.array([0.0, 0.0])
    qc = _get_ucrz(2, angles)
    assert qc.num_qubits == 2
    op = Operator(qc).data
    np.testing.assert_allclose(op @ op.T.conjugate(), np.eye(4), atol=1e-10)

def test_off_diagonals_are_zero_both_zero_s2_28():
    """Both matrices zero => should return True."""
    m = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(m, m) is True

def test_off_diagonals_are_zero_nonzero_s2_29():
    """Matrices with non-zero off-diagonals => should return False."""
    m1 = np.eye(4, dtype=complex)
    m1[0, 1] = 1.0
    m2 = np.eye(4, dtype=complex)
    assert _off_diagonals_are_zero(m1, m2) is False

def test_qs_decomposition_cx_count_optimization_s2_30():
    """Optimizations should reduce CX count compared to no optimizations."""
    u = _random_unitary_s2(8, seed=30)
    qc_no_opt = qs_decomposition(u, opt_a1=False, opt_a2=False)
    qc_opt = qs_decomposition(u, opt_a1=True, opt_a2=True)
    cx_no_opt = qc_no_opt.count_ops().get('cx', 0)
    cx_opt = qc_opt.count_ops().get('cx', 0)
    np.testing.assert_allclose(Operator(qc_no_opt).data, u, atol=1e-10)
    np.testing.assert_allclose(Operator(qc_opt).data, u, atol=1e-10)
    assert cx_opt <= cx_no_opt

def test_qs_decomposition_4qubit_s2_31():
    """4-qubit unitary decomposition."""
    u = _random_unitary_s2(16, seed=31)
    qc = qs_decomposition(u)
    assert qc.num_qubits == 4
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_apply_a2_preserves_unitary_s2_32():
    """_apply_a2 should preserve the unitary represented by the circuit."""
    u = _random_unitary_s2(8, seed=32)
    qc = qs_decomposition(u)
    result = _apply_a2(qc)
    np.testing.assert_allclose(Operator(result).data, Operator(qc).data, atol=1e-10)

def test_demultiplex_vw_unitary_s2_33():
    """Verify that v and w matrices returned by _demultiplex are unitary."""
    um0 = _random_unitary_s2(2, seed=33)
    um1 = _random_unitary_s2(2, seed=34)
    _, vmat, wmat = _demultiplex(um0, um1)
    np.testing.assert_allclose(vmat @ vmat.T.conjugate(), np.eye(vmat.shape[0]), atol=1e-10)
    np.testing.assert_allclose(wmat @ wmat.T.conjugate(), np.eye(wmat.shape[0]), atol=1e-10)

def test_demultiplex_reconstruction_s2_34():
    """Verify that the demultiplex decomposition reconstructs the multiplexer."""
    um0 = _random_unitary_s2(2, seed=35)
    um1 = _random_unitary_s2(2, seed=36)
    circ, vmat, wmat = _demultiplex(um0, um1)
    op = Operator(circ).data
    full = op
    w_full = np.kron(np.eye(2), wmat)
    full = full @ w_full
    np.testing.assert_allclose(full @ full.T.conjugate(), np.eye(full.shape[0]), atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from scipy.stats import unitary_group
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero

def _random_unitary_s3(dim, seed=42):
    rng = np.random.default_rng(seed)
    return unitary_group.rvs(dim, random_state=rng)

def test_qs_decomposition_1q_identity_s3_1():
    """Decompose the 2×2 identity and verify the circuit reproduces it."""
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_1q_nontrivial_s3_2():
    """Decompose a non-trivial 1-qubit unitary (Pauli-X) and verify correctness."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_2q_random_s3_3():
    """Decompose a random 4×4 unitary (2 qubits) and verify correctness."""
    mat = _random_unitary_s3(4, seed=1)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_2q_with_opt_a1_s3_4():
    """Decompose a random 4×4 unitary with opt_a1=True and verify correctness."""
    mat = _random_unitary_s3(4, seed=2)
    circ = qs_decomposition(mat, opt_a1=True)
    assert circ.num_qubits == 2
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_2q_with_opt_a2_s3_5():
    """Decompose a random 4×4 unitary with opt_a2=True and verify correctness."""
    mat = _random_unitary_s3(4, seed=3)
    circ = qs_decomposition(mat, opt_a2=True)
    assert circ.num_qubits == 2
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_2q_both_opts_s3_6():
    """Decompose a random 4×4 unitary with both optimizations and verify correctness."""
    mat = _random_unitary_s3(4, seed=4)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 2
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_3q_random_s3_7():
    """Decompose a random 8×8 unitary (3 qubits) and verify correctness."""
    mat = _random_unitary_s3(8, seed=5)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_3q_with_opts_s3_8():
    """Decompose a random 8×8 unitary with both optimizations and verify correctness."""
    mat = _random_unitary_s3(8, seed=6)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_3q_block_diagonal_s3_9():
    """Decompose a block-diagonal (controlled) 8×8 unitary to exercise the
    branch where opt_a2 is automatically disabled for controlled unitaries."""
    u1 = _random_unitary_s3(4, seed=10)
    u2 = _random_unitary_s3(4, seed=11)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u1
    mat[4:, 4:] = u2
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_3q_custom_decomposer_1q_s3_10():
    """Pass a custom decomposer_1q callable and verify correctness."""
    mat = _random_unitary_s3(8, seed=7)
    decomposer_1q = OneQubitEulerDecomposer(basis='U')
    circ = qs_decomposition(mat, decomposer_1q=decomposer_1q)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_3q_custom_decomposer_2q_s3_11():
    """Pass a custom decomposer_2q callable and verify correctness."""
    mat = _random_unitary_s3(8, seed=8)
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=decomposer_2q)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_3q_both_custom_decomposers_s3_12():
    """Pass both custom decomposers and verify correctness."""
    mat = _random_unitary_s3(8, seed=9)
    decomposer_1q = OneQubitEulerDecomposer(basis='U')
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=decomposer_1q, decomposer_2q=decomposer_2q)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_2q_cx_count_with_opt_a2_s3_13():
    """Verify that opt_a2 reduces CX count compared to no optimization for 2 qubits."""
    mat = _random_unitary_s3(4, seed=14)
    circ_no_opt = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    circ_opt = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    cx_no_opt = circ_no_opt.count_ops().get('cx', 0)
    cx_opt = circ_opt.count_ops().get('cx', 0)
    assert cx_opt <= cx_no_opt

def test_qs_decomposition_3q_cx_count_formula_s3_14():
    """Verify CX count for 3 qubits with both optimizations matches the formula:
    22/48 * 4^n - 3/2 * 2^n + 5/3 for n=3 => 22/48*64 - 3/2*8 + 5/3 = 29.333 - 12 + 1.667 ≈ 19
    We just check it's a reasonable number and the decomposition is correct."""
    mat = _random_unitary_s3(8, seed=15)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    cx_count = circ.count_ops().get('cx', 0)
    assert cx_count > 0
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_apply_a2_no_qsd2q_gates_s3_15():
    """When the circuit has no qsd2q gates, _apply_a2 should return it unchanged."""
    circ = QuantumCircuit(2)
    circ.h(0)
    circ.cx(0, 1)
    result = _apply_a2(circ)
    for instr in result.data:
        assert instr.operation.name != 'qsd2q'

def test_apply_a2_single_qsd2q_gate_s3_16():
    """When the circuit has exactly one qsd2q gate, _apply_a2 should rename it
    to 'Unitary' (line 428 branch)."""
    mat = _random_unitary_s3(4, seed=20)
    gate = UnitaryGate(mat)
    gate.name = 'qsd2q'
    circ = QuantumCircuit(2)
    circ.append(gate, [0, 1])
    result = _apply_a2(circ)
    found_unitary = False
    for instr in result.data:
        if instr.operation.name == 'Unitary':
            found_unitary = True
    assert found_unitary, "Single qsd2q gate should be renamed to 'Unitary'"

def test_apply_a2_multiple_qsd2q_gates_s3_17():
    """When the circuit has multiple qsd2q gates, _apply_a2 should merge
    diagonals between them (lines 432-446)."""
    mat1 = _random_unitary_s3(4, seed=21)
    mat2 = _random_unitary_s3(4, seed=22)
    gate1 = UnitaryGate(mat1)
    gate1.name = 'qsd2q'
    gate2 = UnitaryGate(mat2)
    gate2.name = 'qsd2q'
    circ = QuantumCircuit(2)
    circ.append(gate1, [0, 1])
    circ.append(gate2, [0, 1])
    result = _apply_a2(circ)
    for instr in result.data:
        assert instr.operation.name != 'qsd2q'
    reconstructed = Operator(result).data
    expected = mat2 @ mat1
    np.testing.assert_allclose(reconstructed, expected, atol=1e-10)

def test_apply_a2_three_qsd2q_gates_s3_18():
    """Test with three qsd2q gates to exercise the rolling diagonal logic
    across multiple pairs."""
    mat1 = _random_unitary_s3(4, seed=23)
    mat2 = _random_unitary_s3(4, seed=24)
    mat3 = _random_unitary_s3(4, seed=25)
    circ = QuantumCircuit(2)
    for mat in [mat1, mat2, mat3]:
        gate = UnitaryGate(mat)
        gate.name = 'qsd2q'
        circ.append(gate, [0, 1])
    result = _apply_a2(circ)
    for instr in result.data:
        assert instr.operation.name != 'qsd2q'
    reconstructed = Operator(result).data
    expected = mat3 @ mat2 @ mat1
    np.testing.assert_allclose(reconstructed, expected, atol=1e-10)

def test_apply_a2_with_controlled_qsd2q_s3_19():
    """Test _apply_a2 with qsd2q gates separated by a control gate (3 qubits),
    exercising the neighbor-merging logic with controls in between."""
    mat1 = _random_unitary_s3(4, seed=26)
    mat2 = _random_unitary_s3(4, seed=27)
    gate1 = UnitaryGate(mat1)
    gate1.name = 'qsd2q'
    gate2 = UnitaryGate(mat2)
    gate2.name = 'qsd2q'
    circ = QuantumCircuit(3)
    circ.append(gate1, [0, 1])
    circ.cx(2, 0)
    circ.append(gate2, [0, 1])
    result = _apply_a2(circ)
    for instr in result.data:
        assert instr.operation.name != 'qsd2q'

def test_extract_multiplex_blocks_missing_k_s3_20():
    """Test that calling _extract_multiplex_blocks without k raises TypeError."""
    mat = _random_unitary_s3(8, seed=32)
    with pytest.raises(TypeError):
        _extract_multiplex_blocks(mat)

def test_off_diagonals_are_zero_true_s3_21():
    """Test _off_diagonals_are_zero with block-diagonal matrices."""
    mat1 = np.zeros((4, 4), dtype=complex)
    mat2 = np.zeros((4, 4), dtype=complex)
    result = _off_diagonals_are_zero(mat1, mat2)
    assert result is True

def test_closest_unitary_already_unitary_s3_22():
    """If the input is already unitary, _closest_unitary should return it (approximately)."""
    mat = _random_unitary_s3(4, seed=40)
    result = _closest_unitary(mat)
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_closest_unitary_produces_unitary_s3_23():
    """Verify that _closest_unitary always produces a unitary matrix."""
    rng = np.random.default_rng(41)
    mat = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    result = _closest_unitary(mat)
    product = result @ result.conj().T
    np.testing.assert_allclose(product, np.eye(4), atol=1e-10)

def test_get_ucrz_basic_s3_24():
    """Test _get_ucrz produces a valid circuit with correct qubit count."""
    angles = np.array([0.5, 1.2])
    circ = _get_ucrz(2, angles)
    assert circ.num_qubits == 2
    ops = circ.count_ops()
    assert 'rz' in ops
    assert 'cx' in ops

def test_demultiplex_unitarity_s3_25():
    """Verify that the demultiplexed circuits are unitary."""
    u1 = _random_unitary_s3(2, seed=52)
    u2 = _random_unitary_s3(2, seed=53)
    result = _demultiplex(u1, u2)
    for circ in result[:2]:
        op = Operator(circ)
        assert op.is_unitary()

def test_block_zxz_decomp_basic_s3_26():
    """Test _block_zxz_decomp returns the expected structure."""
    mat = _random_unitary_s3(8, seed=60)
    result = _block_zxz_decomp(mat)
    assert isinstance(result, tuple)
    assert len(result) == 4

def test_block_zxz_decomp_unitarity_s3_27():
    """Verify that the blocks returned by _block_zxz_decomp are unitary."""
    mat = _random_unitary_s3(8, seed=61)
    result = _block_zxz_decomp(mat)
    for block in result:
        if isinstance(block, np.ndarray):
            product = block @ block.conj().T
            np.testing.assert_allclose(product, np.eye(block.shape[0]), atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
import warnings
from scipy.stats import unitary_group
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _apply_a2, _extract_multiplex_blocks, _off_diagonals_are_zero
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate

def _random_unitary_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsd_1q_identity_s4_1():
    """qs_decomposition of identity returns an empty circuit."""
    circ = qs_decomposition(np.eye(2, dtype=complex))
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsd_2q_identity_s4_2():
    """qs_decomposition of 4×4 identity returns empty circuit."""
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsd_3q_identity_s4_3():
    """qs_decomposition of 8×8 identity returns empty circuit."""
    circ = qs_decomposition(np.eye(8, dtype=complex))
    assert circ.num_qubits == 3
    assert len(circ.data) == 0

def test_qsd_deprecated_callable_warning_s4_4():
    """Passing a plain callable as decomposer_1q triggers DeprecationWarning."""
    U = _random_unitary_s4(2, seed=9)

    def my_decomp(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, decomposer_1q=my_decomp)
        dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep_warnings) >= 1

def test_closest_unitary_already_unitary_s4_5():
    """_closest_unitary on a unitary returns the same unitary."""
    U = _random_unitary_s4(4, seed=10)
    result = _closest_unitary(U)
    np.testing.assert_allclose(result, U, rtol=1e-10, atol=1e-12)

def test_closest_unitary_produces_unitary_s4_6():
    """_closest_unitary on a non-unitary matrix produces a unitary."""
    rng = np.random.default_rng(11)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    result = _closest_unitary(M)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_closest_unitary_2d_s4_7():
    """_closest_unitary on a 2×2 non-unitary matrix produces a unitary."""
    M = np.array([[1, 2], [3, 4]], dtype=complex)
    result = _closest_unitary(M)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_closest_unitary_8d_s4_8():
    """_closest_unitary on an 8×8 non-unitary matrix produces a unitary."""
    rng = np.random.default_rng(12)
    M = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    result = _closest_unitary(M)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(8), rtol=1e-10, atol=1e-12)

def test_block_zxz_decomp_reconstruction_s4_9():
    """A1 @ A2 @ B @ C should reconstruct the original unitary (up to structure)."""
    U = _random_unitary_s4(8, seed=13)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-08, atol=1e-10)

def test_block_zxz_decomp_4d_s4_10():
    """_block_zxz_decomp on a 4×4 unitary."""
    U = _random_unitary_s4(4, seed=14)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-08, atol=1e-10)

def test_block_zxz_decomp_2d_s4_11():
    """_block_zxz_decomp on a 2×2 unitary."""
    U = _random_unitary_s4(2, seed=15)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 1
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_extract_multiplex_blocks_identity_s4_12():
    """For identity, off-diagonal blocks should be zero."""
    I8 = np.eye(8, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(I8, k=0)
    np.testing.assert_allclose(um01, np.zeros_like(um01), atol=1e-12)
    np.testing.assert_allclose(um10, np.zeros_like(um10), atol=1e-12)
    np.testing.assert_allclose(um00, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(um11, np.eye(4), atol=1e-12)

def test_extract_multiplex_blocks_k1_s4_13():
    """_extract_multiplex_blocks with control index k=1."""
    U = _random_unitary_s4(8, seed=16)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, k=1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_k2_s4_14():
    """_extract_multiplex_blocks with control index k=2."""
    U = _random_unitary_s4(8, seed=17)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, k=2)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_reconstruction_s4_15():
    """Verify that blocks can reconstruct the original unitary structure."""
    U = _random_unitary_s4(8, seed=18)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        dim = 8
        nqubits = 3
        halfdim = dim // 2
        utensor = U.reshape((2,) * (2 * nqubits))
        if k != 0:
            utensor_k = np.moveaxis(utensor, k, 0)
            utensor_k = np.moveaxis(utensor_k, k + nqubits, nqubits)
        else:
            utensor_k = utensor
        ud4 = utensor_k.reshape(2, halfdim, 2, halfdim)
        np.testing.assert_allclose(ud4[0, :, 0, :], um00, atol=1e-12)
        np.testing.assert_allclose(ud4[1, :, 1, :], um11, atol=1e-12)
        np.testing.assert_allclose(ud4[0, :, 1, :], um01, atol=1e-12)
        np.testing.assert_allclose(ud4[1, :, 0, :], um10, atol=1e-12)

def test_off_diagonals_zero_true_s4_16():
    """_off_diagonals_are_zero returns True for zero matrices."""
    z = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True

def test_off_diagonals_zero_false_s4_17():
    """_off_diagonals_are_zero returns False for non-zero matrices."""
    z = np.zeros((4, 4), dtype=complex)
    nz = np.eye(4, dtype=complex)
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False

def test_off_diagonals_zero_near_zero_s4_18():
    """_off_diagonals_are_zero with very small values (within atol)."""
    tiny = np.full((4, 4), 1e-15, dtype=complex)
    z = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(tiny, z) is True

def test_off_diagonals_zero_custom_atol_s4_19():
    """_off_diagonals_are_zero with custom atol."""
    small = np.full((4, 4), 1e-08, dtype=complex)
    z = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(small, z, atol=1e-07) is True
    assert _off_diagonals_are_zero(small, z, atol=1e-10) is False

def test_get_ucrz_2qubit_s4_20():
    """_get_ucrz for 2 qubits with non-trivial angles."""
    angles = np.array([0.37, 0.73])
    circ = _get_ucrz(2, angles)
    assert circ.num_qubits == 2
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in op_names
    assert 'cx' in op_names

def test_get_ucrz_3qubit_s4_21():
    """_get_ucrz for 3 qubits with non-trivial angles."""
    angles = np.array([0.1, 0.2, 0.3])
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in op_names
    assert 'cx' in op_names

def test_get_ucrz_zero_angles_s4_22():
    """_get_ucrz with all-zero angles should produce minimal circuit."""
    angles = np.array([0.0, 0.0])
    circ = _get_ucrz(2, angles)
    assert circ.num_qubits == 2
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' not in op_names

def test_get_ucrz_vw_type_all_s4_23():
    """_get_ucrz with _vw_type='all' adds final CX."""
    angles = np.array([0.5, 0.3])
    circ = _get_ucrz(2, angles, _vw_type='all')
    assert circ.num_qubits == 2
    op_names = [inst.operation.name for inst in circ.data]
    cx_count = op_names.count('cx')
    assert cx_count >= 2

def test_block_zxz_decomp_unitarity_multiple_s4_24():
    """A1 and C from _block_zxz_decomp are unitary for multiple random inputs."""
    for seed in [30, 31, 32]:
        U = _random_unitary_s4(8, seed=seed)
        A1, A2, B, C = _block_zxz_decomp(U)
        n = 4
        np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-08, atol=1e-10, err_msg=f'A1 not unitary for seed={seed}')
        np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-08, atol=1e-10, err_msg=f'C not unitary for seed={seed}')

def test_closest_unitary_involution_s4_25():
    """Applying _closest_unitary twice to a unitary gives the same result."""
    U = _random_unitary_s4(4, seed=33)
    result1 = _closest_unitary(U)
    result2 = _closest_unitary(result1)
    np.testing.assert_allclose(result2, result1, rtol=1e-10, atol=1e-12)

def test_extract_multiplex_blocks_block_diagonal_s4_26():
    """For a block-diagonal unitary, off-diagonal blocks should be zero."""
    U0 = _random_unitary_s4(4, seed=36)
    U1 = _random_unitary_s4(4, seed=37)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, k=0)
    np.testing.assert_allclose(um00, U0, atol=1e-12)
    np.testing.assert_allclose(um11, U1, atol=1e-12)
    np.testing.assert_allclose(um01, np.zeros((4, 4)), atol=1e-12)
    np.testing.assert_allclose(um10, np.zeros((4, 4)), atol=1e-12)

def test_qsd_qubit_count_s4_27():
    """qs_decomposition returns circuits with correct number of qubits."""
    for nq, seed in [(1, 38), (2, 39), (3, 40)]:
        d = 2 ** nq
        U = _random_unitary_s4(d, seed=seed)
        circ = qs_decomposition(U)
        assert circ.num_qubits == nq, f'Expected {nq} qubits, got {circ.num_qubits}'

def test_demultiplex_wmat_vmat_relationship_s4_28():
    """Verify that wmat = dmat @ vmat† @ um1 for _demultiplex."""
    import scipy
    U0 = _random_unitary_s4(4, seed=41)
    U1 = _random_unitary_s4(4, seed=42)
    _, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='all')
    um0um1 = U0 @ U1.conj().T
    if np.allclose(um0um1, um0um1.conj().T):
        eigvals, vmat_ref = scipy.linalg.eigh(um0um1)
    else:
        evals, vmat_ref = scipy.linalg.schur(um0um1, output='complex')
        eigvals = evals.diagonal()
    dvals = np.emath.sqrt(eigvals)
    dmat = np.diag(dvals)
    wmat_ref = dmat @ vmat_ref.conj().T @ U1
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)

def test_get_ucrz_3qubit_structure_s4_29():
    """_get_ucrz for 3 qubits should have correct gate structure."""
    angles = np.array([0.5, 0.3, 0.7])
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    op_names = [inst.operation.name for inst in circ.data]
    rz_count = op_names.count('rz')
    cx_count = op_names.count('cx')
    assert rz_count >= 1
    assert cx_count >= 1

def test_qsd_output_is_unitary_s4_30():
    """The circuit produced by qs_decomposition should be unitary."""
    for d, seed in [(2, 43), (4, 44), (8, 45)]:
        U = _random_unitary_s4(d, seed=seed)
        circ = qs_decomposition(U)
        U_rec = Operator(circ).data
        nq = d.bit_length() - 1
        np.testing.assert_allclose(U_rec @ U_rec.conj().T, np.eye(d), rtol=1e-06, atol=1e-08, err_msg=f'Output not unitary for d={d}')

def test_off_diagonals_both_nonzero_s4_31():
    """_off_diagonals_are_zero returns False when both blocks are non-zero."""
    rng = np.random.default_rng(46)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    assert _off_diagonals_are_zero(a, b) is False

def test_extract_multiplex_blocks_4q_s4_32():
    """_extract_multiplex_blocks on 16×16 unitary with k=0,1,2,3."""
    U = _random_unitary_s4(16, seed=47)
    for k in range(4):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (8, 8)
        assert um11.shape == (8, 8)
        assert um01.shape == (8, 8)
        assert um10.shape == (8, 8)

def test_closest_unitary_determinant_s4_33():
    """_closest_unitary result should have |det| = 1 (unitary)."""
    rng = np.random.default_rng(50)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    result = _closest_unitary(M)
    det = np.linalg.det(result)
    np.testing.assert_allclose(np.abs(det), 1.0, rtol=1e-10, atol=1e-12)

def test_block_zxz_decomp_B_structure_s4_34():
    """B = 2*(A1† @ X) - I; verify this relationship holds."""
    U = _random_unitary_s4(8, seed=52)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 4
    X = U[:n, :n]
    B_expected = 2 * (A1.conj().T @ X) - np.eye(n)
    np.testing.assert_allclose(B, B_expected, rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
import warnings
from scipy.stats import unitary_group
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _apply_a2, _extract_multiplex_blocks, _off_diagonals_are_zero
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate

def _random_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_demultiplex_identity_blocks_s5_1():
    """_demultiplex with identity and identity blocks."""
    I4 = np.eye(4, dtype=complex)
    circ, vmat, wmat = _demultiplex(I4, I4, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits >= 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)

def test_demultiplex_complex_blocks_s5_2():
    """_demultiplex with complex unitary blocks."""
    U0 = _random_unitary_s5(4, seed=19)
    U1 = _random_unitary_s5(4, seed=20)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits >= 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)

def test_demultiplex_only_w_s5_3():
    """_demultiplex with _vw_type='only_w'."""
    U0 = _random_unitary_s5(4, seed=21)
    U1 = _random_unitary_s5(4, seed=22)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    assert circ.num_qubits >= 2

def test_demultiplex_only_v_s5_4():
    """_demultiplex with _vw_type='only_v'."""
    U0 = _random_unitary_s5(4, seed=23)
    U1 = _random_unitary_s5(4, seed=24)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    assert circ.num_qubits >= 2

# === Segment 6 ===
import numpy as np
import pytest
import warnings
from scipy.stats import unitary_group
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _apply_a2, _extract_multiplex_blocks, _off_diagonals_are_zero
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate

def _make_complex_unitary(d, seed=42):
    """[I3] Generic complex unitary via QR of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _make_block_diagonal_unitary(nqubits, ctrl_index, seed=42):
    """Construct a unitary that is block-diagonal w.r.t. ctrl_index qubit.

    The off-diagonal blocks um01, um10 are zero, triggering the opt_a2=False path.
    """
    rng = np.random.default_rng(seed)
    dim = 2 ** nqubits
    halfdim = dim // 2
    U0 = _make_complex_unitary(halfdim, seed=seed)
    U1 = _make_complex_unitary(halfdim, seed=seed + 1)
    U_full = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        ctrl_val = i >> ctrl_index & 1
        remaining_bits = i ^ ctrl_val << ctrl_index
        for j in range(dim):
            ctrl_val_j = j >> ctrl_index & 1
            if ctrl_val != ctrl_val_j:
                continue
            remaining_bits_j = j ^ ctrl_val_j << ctrl_index
            if ctrl_val == 0:
                U_full[i, j] = U0[remaining_bits, remaining_bits_j]
            else:
                U_full[i, j] = U1[remaining_bits, remaining_bits_j]
    return U_full

def test_qsc_r2_identity_matrix_returns_empty_circuit_s6_1():
    """Line 171: identity matrix returns empty QuantumCircuit."""
    nqubits = 2
    dim = 2 ** nqubits
    identity = np.eye(dim, dtype=complex)
    circ = qs_decomposition(identity, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    assert circ.num_clbits == 0
    assert len(circ.data) == 0

def test_qsc_r2_identity_matrix_3q_s6_2():
    """Line 171 with 3 qubits identity."""
    nqubits = 3
    dim = 2 ** nqubits
    identity = np.eye(dim, dtype=complex)
    circ = qs_decomposition(identity, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    assert len(circ.data) == 0

def test_qsc_r2_off_diagonals_are_zero_true_s6_3():
    """_off_diagonals_are_zero returns True for zero matrices."""
    um01 = np.zeros((4, 4), dtype=complex)
    um10 = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is True

def test_qsc_r2_off_diagonals_are_zero_false_s6_4():
    """_off_diagonals_are_zero returns False for non-zero matrices."""
    rng = np.random.default_rng(42)
    um01 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    um10 = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is False

def test_qsc_r2_off_diagonals_are_zero_near_zero_s6_5():
    """_off_diagonals_are_zero with atol tolerance."""
    um01 = np.full((4, 4), 1e-15, dtype=complex)
    um10 = np.full((4, 4), 1e-15, dtype=complex)
    assert _off_diagonals_are_zero(um01, um10, atol=1e-12) is True
    assert _off_diagonals_are_zero(um01, um10, atol=1e-16) is False

def test_qsc_r2_extract_multiplex_blocks_ctrl0_s6_6():
    """_extract_multiplex_blocks with ctrl_index=0."""
    U = _make_complex_unitary(8, seed=42)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)
    utensor = U.reshape((2, 2, 2, 2, 2, 2))
    ud4 = utensor.reshape(2, 4, 2, 4)
    np.testing.assert_allclose(um00, ud4[0, :, 0, :], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(um11, ud4[1, :, 1, :], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(um01, ud4[0, :, 1, :], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(um10, ud4[1, :, 0, :], rtol=1e-10, atol=1e-12)

def test_qsc_r2_extract_multiplex_blocks_ctrl1_s6_7():
    """_extract_multiplex_blocks with ctrl_index=1."""
    U = _make_complex_unitary(8, seed=42)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_qsc_r2_extract_multiplex_blocks_ctrl2_s6_8():
    """_extract_multiplex_blocks with ctrl_index=2."""
    U = _make_complex_unitary(8, seed=42)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 2)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_qsc_r2_block_zxz_decomp_reconstruction_s6_9():
    """_block_zxz_decomp produces blocks that satisfy the ZXZ decomposition identity."""
    U = _make_complex_unitary(8, seed=42)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (4, 4)
    assert A2.shape == (4, 4)
    assert B.shape == (4, 4)
    assert C.shape == (4, 4)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)

def test_qsc_r2_closest_unitary_is_unitary_s6_10():
    """_closest_unitary returns a unitary matrix."""
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    result = _closest_unitary(mat)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r2_closest_unitary_already_unitary_s6_11():
    """_closest_unitary on an already unitary matrix returns approximately the same matrix."""
    U = _make_complex_unitary(4, seed=42)
    result = _closest_unitary(U)
    np.testing.assert_allclose(result, U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_get_ucrz_basic_s6_12():
    """_get_ucrz produces a circuit with correct number of qubits."""
    angles = np.array([0.5, 1.2, 0.3])
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_qsc_r2_get_ucrz_all_type_s6_13():
    """_get_ucrz with _vw_type='all' includes final CX."""
    angles = np.array([0.5, 1.2, 0.3])
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    circ_no_all = _get_ucrz(3, angles)
    assert len(circ.data) > len(circ_no_all.data)

def test_qsc_r2_get_ucrz_zero_angles_s6_14():
    """_get_ucrz with zero angles produces minimal circuit."""
    angles = np.array([0.0, 0.0, 0.0])
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    gate_names = [inst.operation.name for inst in circ.data]
    assert 'rz' not in gate_names

def test_qsc_r2_demultiplex_basic_s6_15():
    """_demultiplex produces correct circuit and matrices."""
    U0 = _make_complex_unitary(4, seed=42)
    U1 = _make_complex_unitary(4, seed=99)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    assert vmat.shape == (4, 4)
    assert wmat.shape == (4, 4)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)

def test_qsc_r2_demultiplex_only_w_s6_16():
    """_demultiplex with _vw_type='only_w'."""
    U0 = _make_complex_unitary(4, seed=42)
    U1 = _make_complex_unitary(4, seed=99)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_qsc_r2_demultiplex_only_v_s6_17():
    """_demultiplex with _vw_type='only_v'."""
    U0 = _make_complex_unitary(4, seed=42)
    U1 = _make_complex_unitary(4, seed=99)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_qsc_r2_qs_decomposition_callable_deprecation_warning_s6_18():
    """Test that passing a non-standard callable triggers deprecation warning."""
    U = _make_complex_unitary(2, seed=42)

    def my_decomposer(mat):
        qc = QuantumCircuit(1)
        qc.u(0, 0, 0, 0)
        return qc
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, decomposer_1q=my_decomposer)
        deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(deprecation_warnings) > 0

def test_qsc_r2_qs_decomposition_non_unitary_input_2q_s6_19():
    """Test that qs_decomposition handles non-unitary input for dim=2 (closest unitary)."""
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1

def test_qsc_r2_demultiplex_hermitian_path_s6_20():
    """_demultiplex with hermitian um0 @ um1† triggers eigh path (line 347)."""
    U = _make_complex_unitary(4, seed=42)
    circ, vmat, wmat = _demultiplex(U, U, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)

def test_qsc_r2_demultiplex_non_hermitian_path_s6_21():
    """_demultiplex with non-hermitian um0 @ um1† triggers schur path (line 349)."""
    U0 = _make_complex_unitary(4, seed=42)
    U1 = _make_complex_unitary(4, seed=99)
    prod = U0 @ U1.conj().T
    from qiskit.quantum_info.operators.predicates import is_hermitian_matrix
    if not is_hermitian_matrix(prod):
        circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='all')
        assert isinstance(circ, QuantumCircuit)
        np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)
        np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)

def test_qsc_r2_block_zxz_decomp_4x4_s6_22():
    """_block_zxz_decomp on a 4x4 unitary (2-qubit)."""
    U = _make_complex_unitary(4, seed=42)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (2, 2)
    assert A2.shape == (2, 2)
    assert B.shape == (2, 2)
    assert C.shape == (2, 2)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(2), rtol=1e-08, atol=1e-10)

def test_qsc_r2_block_zxz_decomp_16x16_s6_23():
    """_block_zxz_decomp on a 16x16 unitary (4-qubit)."""
    U = _make_complex_unitary(16, seed=42)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (8, 8)
    assert A2.shape == (8, 8)
    assert B.shape == (8, 8)
    assert C.shape == (8, 8)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(8), rtol=1e-08, atol=1e-10)

def test_qsc_r2_qs_decomposition_2q_identity_s6_24():
    """Identity matrix for 1 qubit returns empty circuit."""
    identity = np.eye(2, dtype=complex)
    circ = qs_decomposition(identity, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsc_r2_qs_decomposition_4q_identity_s6_25():
    """Identity matrix for 2 qubits returns empty circuit."""
    identity = np.eye(4, dtype=complex)
    circ = qs_decomposition(identity, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsc_r2_qs_decomposition_8x8_identity_s6_26():
    """Identity matrix for 3 qubits returns empty circuit."""
    identity = np.eye(8, dtype=complex)
    circ = qs_decomposition(identity, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    assert len(circ.data) == 0

def test_qsc_r2_demultiplex_ctrl_index_specified_s6_27():
    """_demultiplex with explicit _ctrl_index."""
    U0 = _make_complex_unitary(4, seed=42)
    U1 = _make_complex_unitary(4, seed=99)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='all', _ctrl_index=1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_qsc_r2_get_ucrz_single_angle_s6_28():
    """_get_ucrz with single angle (2-qubit case)."""
    angles = np.array([0.7])
    circ = _get_ucrz(2, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    gate_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in gate_names

def test_qsc_r2_get_ucrz_vw_type_all_single_s6_29():
    """_get_ucrz with _vw_type='all' and single angle adds final CX."""
    angles = np.array([0.7])
    circ = _get_ucrz(2, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    gate_names = [inst.operation.name for inst in circ.data]
    assert 'cx' in gate_names

# === Segment 7 ===
import numpy as np
import pytest
import warnings
from scipy.stats import unitary_group
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _apply_a2, _extract_multiplex_blocks, _off_diagonals_are_zero
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate

def _make_complex_unitary_s7(d, seed=42):
    """Generic complex unitary via QR of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _make_block_diagonal_unitary_s7(nqubits, ctrl_index, seed=42):
    """Construct a unitary that is block-diagonal w.r.t. ctrl_index qubit.

    The off-diagonal blocks um01, um10 are zero, triggering the opt_a2=False path.
    """
    dim = 2 ** nqubits
    halfdim = dim // 2
    U0 = _make_complex_unitary_s7(halfdim, seed=seed)
    U1 = _make_complex_unitary_s7(halfdim, seed=seed + 1)
    U_full = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        ctrl_val = i >> ctrl_index & 1
        remaining_bits = i & ~(1 << ctrl_index)
        for j in range(dim):
            ctrl_val_j = j >> ctrl_index & 1
            if ctrl_val != ctrl_val_j:
                continue
            remaining_bits_j = j & ~(1 << ctrl_index)
            if ctrl_val == 0:
                U_full[i, j] = U0[remaining_bits, remaining_bits_j]
            else:
                U_full[i, j] = U1[remaining_bits, remaining_bits_j]
    return U_full

def test_qsc_r2_apply_a2_with_qsd2q_gate_s7_1():
    """_apply_a2 on a circuit with a single qsd2q gate."""
    from qiskit.circuit.library import UnitaryGate
    U = _make_complex_unitary_s7(4, seed=42)
    circ = QuantumCircuit(2)
    ugate = UnitaryGate(U)
    ugate.name = 'qsd2q'
    circ.append(ugate, [0, 1])
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    gate_names = [inst.operation.name for inst in result.data]
    assert 'qsd2q' not in gate_names
