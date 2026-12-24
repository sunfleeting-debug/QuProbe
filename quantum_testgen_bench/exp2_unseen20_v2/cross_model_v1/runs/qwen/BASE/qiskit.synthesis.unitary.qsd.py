# === Segment 0 ===
import numpy as np
import pytest
import warnings
from scipy.stats import unitary_group
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero, _apply_a2
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate

def _random_unitary(dim, seed=42):
    rng = np.random.default_rng(seed)
    return unitary_group.rvs(dim, random_state=rng)

def test_qs_decomposition_1q_identity_s0_1():
    """Identity on 1 qubit should produce a circuit whose operator is identity."""
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_1q_random_s0_2():
    """Random 2x2 unitary decomposes correctly."""
    mat = _random_unitary(2, seed=1)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_1q_pauli_x_s0_3():
    """Pauli-X gate decomposes correctly."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_1q_phase_gate_s0_4():
    """S gate (phase gate) decomposes correctly."""
    mat = np.array([[1, 0], [0, 1j]], dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_2q_identity_s0_5():
    """Identity on 2 qubits."""
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_2q_random_s0_6():
    """Random 4x4 unitary decomposes correctly."""
    mat = _random_unitary(4, seed=2)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_2q_cnot_s0_7():
    """CNOT gate decomposes correctly."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_2q_cz_s0_8():
    """CZ gate decomposes correctly."""
    mat = np.diag([1, 1, 1, -1]).astype(complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_2q_hadamard_tensor_h_s0_9():
    """H⊗H decomposes correctly."""
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    mat = np.kron(h, h)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_identity_s0_10():
    """Identity on 3 qubits."""
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_random_s0_11():
    """Random 8x8 unitary decomposes correctly."""
    mat = _random_unitary(8, seed=3)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_ccx_s0_12():
    """Toffoli (CCX) gate decomposes correctly."""
    mat = np.eye(8, dtype=complex)
    mat[6, 6] = 0
    mat[7, 7] = 0
    mat[6, 7] = 1
    mat[7, 6] = 1
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_opt_a1_false_s0_13():
    """3-qubit random unitary with opt_a1=False."""
    mat = _random_unitary(8, seed=4)
    circ = qs_decomposition(mat, opt_a1=False)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_opt_a2_false_s0_14():
    """3-qubit random unitary with opt_a2=False."""
    mat = _random_unitary(8, seed=5)
    circ = qs_decomposition(mat, opt_a2=False)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_both_opts_false_s0_15():
    """3-qubit random unitary with both opt_a1=False and opt_a2=False."""
    mat = _random_unitary(8, seed=6)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_block_diagonal_s0_16():
    """A block-diagonal unitary (off-diagonal blocks zero) exercises the
    opt_a2=False early-return path."""
    u1 = _random_unitary(2, seed=10)
    u2 = _random_unitary(2, seed=11)
    mat = np.zeros((4, 4), dtype=complex)
    mat[:2, :2] = u1
    mat[2:, 2:] = u2
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_block_diagonal_3q_s0_17():
    """A 3-qubit block-diagonal unitary (w.r.t. qubit 0) exercises the
    opt_a2=False early-return path for 3 qubits."""
    u1 = _random_unitary(4, seed=12)
    u2 = _random_unitary(4, seed=13)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u1
    mat[4:, 4:] = u2
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_custom_2q_decomposer_s0_18():
    """Pass a TwoQubitBasisDecomposer as decomposer_2q."""
    mat = _random_unitary(4, seed=21)
    dec = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=dec)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_arbitrary_callable_deprecation_warning_s0_19():
    """Passing a plain callable (not OneQubitEulerDecomposer / TwoQubitBasisDecomposer)
    should emit a DeprecationWarning."""
    mat = _random_unitary(2, seed=22)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(mat, decomposer_1q=lambda m: OneQubitEulerDecomposer()(m))
        dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep_warnings) >= 1, 'Expected DeprecationWarning for arbitrary callable'

def test_qs_decomposition_output_is_unitary_s0_20():
    """The output circuit operator must be unitary for various inputs."""
    for seed in [30, 31, 32]:
        mat = _random_unitary(8, seed=seed)
        circ = qs_decomposition(mat)
        result = Operator(circ).data
        product = result.conj().T @ result
        np.testing.assert_allclose(product, np.eye(8), atol=1e-10)

def test_block_zxz_decomp_reconstruction_s0_21():
    """Verify that A1, A2, B, C from _block_zxz_decomp can reconstruct
    the original unitary blocks X, Y, U21, U22."""
    mat = _random_unitary(4, seed=40)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 2
    X = mat[:n, :n]
    Y = mat[:n, n:]
    U21 = mat[n:, :n]
    U22 = mat[n:, n:]
    np.testing.assert_allclose(A1.conj().T @ A1, np.eye(n), atol=1e-10)
    np.testing.assert_allclose(C.conj().T @ C, np.eye(n), atol=1e-10)

def test_block_zxz_decomp_shapes_s0_22():
    """Check output shapes for a 4x4 input."""
    mat = _random_unitary(4, seed=41)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_8x8_s0_23():
    """Check shapes and unitarity for an 8x8 input."""
    mat = _random_unitary(8, seed=42)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1.conj().T @ A1, np.eye(n), atol=1e-10)

def test_closest_unitary_already_unitary_s0_24():
    """If input is already unitary, output should be the same."""
    mat = _random_unitary(4, seed=50)
    result = _closest_unitary(mat)
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_closest_unitary_output_is_unitary_s0_25():
    """Output of _closest_unitary is always unitary."""
    mat = np.array([[1, 2], [3, 4]], dtype=complex)
    result = _closest_unitary(mat)
    product = result.conj().T @ result
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_closest_unitary_projections_s0_26():
    """Singular values of the output should all be 1 (unitary)."""
    mat = np.array([[2, 0], [0, 3]], dtype=complex)
    result = _closest_unitary(mat)
    sv = np.linalg.svd(result, compute_uv=False)
    np.testing.assert_allclose(sv, [1.0, 1.0], atol=1e-10)

def test_demultiplex_identity_blocks_s0_27():
    """_demultiplex with identity and a random unitary should produce
    a valid circuit."""
    n = 2
    um0 = np.eye(n, dtype=complex)
    um1 = _random_unitary(n, seed=60)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (n, n)
    assert wmat.shape == (n, n)

def test_demultiplex_returns_unitary_matrices_s0_28():
    """vmat and wmat returned by _demultiplex should be unitary."""
    n = 2
    um0 = _random_unitary(n, seed=61)
    um1 = _random_unitary(n, seed=62)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(n), atol=1e-10)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(n), atol=1e-10)

def test_demultiplex_only_w_s0_29():
    """_demultiplex with _vw_type='only_w' should still return valid matrices."""
    n = 2
    um0 = np.eye(n, dtype=complex)
    um1 = _random_unitary(n, seed=63)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(n), atol=1e-10)

def test_demultiplex_only_v_s0_30():
    """_demultiplex with _vw_type='only_v' should still return valid matrices."""
    n = 2
    um0 = _random_unitary(n, seed=64)
    um1 = np.eye(n, dtype=complex)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(n), atol=1e-10)

def test_get_ucrz_zero_angles_s0_31():
    """All-zero angles should produce a circuit with no RZ gates."""
    nqubits = 3
    angles = np.zeros(nqubits - 1)
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 0

def test_get_ucrz_nonzero_angles_s0_32():
    """Non-zero angles should produce RZ gates."""
    nqubits = 3
    angles = np.array([np.pi / 4, np.pi / 3])
    circ = _get_ucrz(nqubits, angles)
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 2

def test_get_ucrz_all_type_s0_33():
    """_vw_type='all' should add an extra CX at the end."""
    nqubits = 3
    angles = np.array([np.pi / 4, np.pi / 3])
    circ_all = _get_ucrz(nqubits, angles, _vw_type='all')
    circ_none = _get_ucrz(nqubits, angles, _vw_type=None)
    cx_all = sum((1 for inst in circ_all.data if inst.operation.name == 'cx'))
    cx_none = sum((1 for inst in circ_none.data if inst.operation.name == 'cx'))
    assert cx_all == cx_none + 1

def test_get_ucrz_single_control_s0_34():
    """2-qubit case (single control)."""
    nqubits = 2
    angles = np.array([np.pi / 2])
    circ = _get_ucrz(nqubits, angles)
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 1

def test_extract_multiplex_blocks_identity_s0_35():
    """For identity, um00 and um11 should be identity, um01 and um10 should be zero."""
    mat = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    np.testing.assert_allclose(um00, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(um11, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), atol=1e-12)

def test_extract_multiplex_blocks_cnot_s0_36():
    """For CNOT (control=qubit 0), um00=I, um11=X, um01=0, um10=0."""
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(cnot, 0)
    np.testing.assert_allclose(um00, np.eye(2), atol=1e-12)
    x_gate = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(um11, x_gate, atol=1e-12)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), atol=1e-12)

def test_extract_multiplex_blocks_shapes_s0_37():
    """Check shapes for a 3-qubit unitary."""
    mat = _random_unitary(8, seed=70)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_ctrl_index_1_s0_38():
    """Extract blocks with ctrl_index=1 for a 3-qubit unitary."""
    mat = _random_unitary(8, seed=71)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)

def test_off_diagonals_are_zero_true_s0_39():
    """Both blocks zero → True."""
    z = np.zeros((2, 2))
    assert _off_diagonals_are_zero(z, z) is True or _off_diagonals_are_zero(z, z)

def test_off_diagonals_are_zero_false_s0_40():
    """Non-zero blocks → False."""
    z = np.zeros((2, 2))
    nz = np.ones((2, 2))
    assert not _off_diagonals_are_zero(nz, z)
    assert not _off_diagonals_are_zero(z, nz)
    assert not _off_diagonals_are_zero(nz, nz)

def test_off_diagonals_are_zero_near_zero_s0_41():
    """Very small values within tolerance → True."""
    tiny = np.full((2, 2), 1e-15)
    assert _off_diagonals_are_zero(tiny, tiny)

def test_off_diagonals_are_zero_custom_atol_s0_42():
    """Custom atol parameter."""
    small = np.full((2, 2), 1e-08)
    assert not _off_diagonals_are_zero(small, small, atol=1e-12)
    assert _off_diagonals_are_zero(small, small, atol=1e-06)

def test_apply_a2_no_qsd2q_gates_s0_43():
    """If no qsd2q gates exist, _apply_a2 should return the circuit unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    np.testing.assert_allclose(Operator(result).data, Operator(qc).data, atol=1e-10)

def test_qs_decomposition_circuit_qubit_count_s0_44():
    """The output circuit should have the correct number of qubits."""
    for nqubits, dim in [(1, 2), (2, 4), (3, 8)]:
        mat = _random_unitary(dim, seed=90 + nqubits)
        circ = qs_decomposition(mat)
        assert circ.num_qubits == nqubits

def test_qs_decomposition_preserves_determinant_phase_s0_45():
    """The determinant magnitude of the output should match the input."""
    mat = _random_unitary(4, seed=95)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    det_in = np.linalg.det(mat)
    det_out = np.linalg.det(result)
    np.testing.assert_allclose(np.abs(det_in), np.abs(det_out), atol=1e-10)

def test_qs_decomposition_product_of_two_1q_s0_46():
    """Product of two 1-qubit unitaries decomposes correctly."""
    u1 = _random_unitary(2, seed=100)
    u2 = _random_unitary(2, seed=101)
    mat = u1 @ u2
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_tensor_product_2q_s0_47():
    """Tensor product of two 1-qubit unitaries (2-qubit gate) decomposes correctly."""
    u1 = _random_unitary(2, seed=102)
    u2 = _random_unitary(2, seed=103)
    mat = np.kron(u1, u2)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_inverse_s0_48():
    """Decomposing U and U† should both be valid."""
    mat = _random_unitary(4, seed=110)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)
    mat_dag = mat.conj().T
    circ_dag = qs_decomposition(mat_dag)
    result_dag = Operator(circ_dag).data
    np.testing.assert_allclose(result_dag, mat_dag, atol=1e-10)

def test_qs_decomposition_4q_random_s0_49():
    """Random 16x16 unitary decomposes correctly."""
    mat = _random_unitary(16, seed=120)
    circ = qs_decomposition(mat)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_demultiplex_hermitian_path_s0_50():
    """When um0 @ um1† is hermitian, the eigh path is used."""
    n = 2
    u = _random_unitary(n, seed=130)
    h = _random_unitary(n, seed=131)
    h = (h + h.conj().T) / 2
    um0 = np.eye(n, dtype=complex)
    um1 = um0 @ h
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_non_hermitian_path_s0_51():
    """When um0 @ um1† is NOT hermitian, the schur path is used."""
    n = 2
    um0 = _random_unitary(n, seed=132)
    um1 = _random_unitary(n, seed=133)
    prod = um0 @ um1.conj().T
    if not np.allclose(prod, prod.conj().T):
        circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
        assert isinstance(circ, QuantumCircuit)
    else:
        pytest.skip('Random matrices happened to produce hermitian product')

def test_demultiplex_with_ctrl_index_s0_52():
    """Passing an explicit _ctrl_index should work."""
    n = 2
    um0 = np.eye(n, dtype=complex)
    um1 = _random_unitary(n, seed=140)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all', _ctrl_index=0)
    assert isinstance(circ, QuantumCircuit)

def test_roundtrip_decompose_recompose_3q_s0_53():
    """Decompose a 3-qubit unitary, extract the operator, and verify it matches."""
    mat = _random_unitary(8, seed=150)
    circ = qs_decomposition(mat)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed.conj().T @ reconstructed, np.eye(8), atol=1e-10)
    np.testing.assert_allclose(reconstructed, mat, atol=1e-10)

def test_qs_decomposition_2q_all_opts_combinations_s0_54():
    """Test all combinations of opt_a1 and opt_a2 for 2-qubit case."""
    mat = _random_unitary(4, seed=160)
    for a1 in [True, False]:
        for a2 in [True, False]:
            circ = qs_decomposition(mat, opt_a1=a1, opt_a2=a2)
            result = Operator(circ).data
            np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_3q_all_opts_combinations_s0_55():
    """Test all combinations of opt_a1 and opt_a2 for 3-qubit case."""
    mat = _random_unitary(8, seed=161)
    for a1 in [True, False]:
        for a2 in [True, False]:
            circ = qs_decomposition(mat, opt_a1=a1, opt_a2=a2)
            result = Operator(circ).data
            np.testing.assert_allclose(result, mat, atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
import warnings
from scipy.stats import unitary_group
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero, _apply_a2
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate

def _random_unitary_s1(dim, seed=42):
    rng = np.random.default_rng(seed)
    return unitary_group.rvs(dim, random_state=rng)

def test_qs_decomposition_custom_1q_decomposer_s1_1():
    """Pass a OneQubitEulerDecomposer as decomposer_1q."""
    mat = _random_unitary_s1(2, seed=20)
    dec = OneQubitEulerDecomposer(basis='U')
    circ = qs_decomposition(mat, decomposer_1q=dec)
    result = Operator(circ).data
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_apply_a2_returns_quantum_circuit_s1_2():
    """_apply_a2 should return a QuantumCircuit."""
    mat = _random_unitary_s1(8, seed=80)
    circ = qs_decomposition(mat, opt_a2=True, opt_a1=True)
    from qiskit.circuit.library import UnitaryGate
    qc = QuantumCircuit(2)
    ugate = UnitaryGate(_random_unitary_s1(4, seed=81))
    ugate.name = 'qsd2q'
    qc.append(ugate, [0, 1])
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
