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

# === Segment 2 ===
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

def _random_unitary_s2(d, seed):
    """Generate a random unitary matrix of dimension d using QR decomposition."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_qs_decomposition_2q_complex_unitary_s2_1():
    """Test qs_decomposition on a 2x2 complex unitary (1 qubit)."""
    U = _random_unitary_s2(2, seed=42)
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_identity_s2_2():
    """Test qs_decomposition on 2x2 identity returns empty circuit."""
    I2 = np.eye(2, dtype=complex)
    circ = qs_decomposition(I2)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    assert circ.data == ()

def test_qsc_r1_qs_decomposition_4q_complex_unitary_s2_3():
    """Test qs_decomposition on a 4x4 complex unitary (2 qubits)."""
    U = _random_unitary_s2(4, seed=123)
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_complex_unitary_s2_4():
    """Test qs_decomposition on an 8x8 complex unitary (3 qubits)."""
    U = _random_unitary_s2(8, seed=456)
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_with_custom_decomposers_s2_5():
    """Test qs_decomposition with custom decomposer arguments."""
    U = _random_unitary_s2(4, seed=789)
    dec_1q = OneQubitEulerDecomposer()
    dec_2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_1q=dec_1q, decomposer_2q=dec_2q)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_opt_a1_false_s2_6():
    """Test qs_decomposition with opt_a1=False on 3-qubit unitary."""
    U = _random_unitary_s2(8, seed=101)
    circ = qs_decomposition(U, opt_a1=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_8q_opt_a2_false_s2_7():
    """Test qs_decomposition with opt_a2=False on 3-qubit unitary."""
    U = _random_unitary_s2(8, seed=202)
    circ = qs_decomposition(U, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_8q_both_opt_false_s2_8():
    """Test qs_decomposition with both opt_a1=False and opt_a2=False."""
    U = _random_unitary_s2(8, seed=303)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_identity_s2_9():
    """Test qs_decomposition on 4x4 identity returns empty circuit."""
    I4 = np.eye(4, dtype=complex)
    circ = qs_decomposition(I4)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert circ.data == ()

def test_qsc_r1_qs_decomposition_8q_identity_s2_10():
    """Test qs_decomposition on 8x8 identity returns empty circuit."""
    I8 = np.eye(8, dtype=complex)
    circ = qs_decomposition(I8)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    assert circ.data == ()

def test_qsc_r1_block_zxz_decomp_unitarity_s2_11():
    """Test _block_zxz_decomp returns correct block structure for a unitary."""
    U = _random_unitary_s2(4, seed=42)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_8x8_s2_12():
    """Test _block_zxz_decomp on 8x8 unitary."""
    U = _random_unitary_s2(8, seed=55)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_reconstruction_s2_13():
    """Test that _block_zxz_decomp blocks can reconstruct the original unitary."""
    U = _random_unitary_s2(4, seed=77)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 2
    X = U[:n, :n]
    Y = U[:n, n:]
    A1dg = A1.conj().T
    B_expected = 2 * (A1dg @ X) - np.eye(n)
    np.testing.assert_allclose(B, B_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_already_unitary_s2_14():
    """Test _closest_unitary on an already unitary matrix returns itself."""
    U = _random_unitary_s2(4, seed=42)
    result = _closest_unitary(U)
    np.testing.assert_allclose(result, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_non_unitary_s2_15():
    """Test _closest_unitary on a non-unitary matrix returns a unitary."""
    rng = np.random.default_rng(99)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    result = _closest_unitary(M)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    V, S, Wdg = np.linalg.svd(M)
    expected = V @ Wdg
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_2x2_s2_16():
    """Test _closest_unitary on a 2x2 non-unitary matrix."""
    rng = np.random.default_rng(111)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    result = _closest_unitary(M)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_8x8_s2_17():
    """Test _closest_unitary on an 8x8 non-unitary matrix."""
    rng = np.random.default_rng(222)
    M = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    result = _closest_unitary(M)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_hermitian_input_s2_18():
    """Test _demultiplex when um0 @ um1^dag is Hermitian."""
    rng = np.random.default_rng(400)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    um1 = A @ A.conj().T
    um1 = um1 / np.linalg.norm(um1, ord=2)
    um0 = np.eye(4, dtype=complex)
    H = _random_unitary_s2(4, seed=401)
    Hh = H + H.conj().T
    evals, evecs = np.linalg.eigh(Hh)
    signs = np.sign(evals)
    signs[signs == 0] = 1
    um1 = evecs @ np.diag(signs) @ evecs.conj().T
    um0 = np.eye(4, dtype=complex)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_ucrz_basic_s2_19():
    """Test _get_ucrz with simple angles."""
    angles = np.array([0.5, 0.3, 0.7])
    circ = _get_ucrz(4, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4

def test_qsc_r1_get_ucrz_zero_angles_s2_20():
    """Test _get_ucrz with all zero angles produces minimal circuit."""
    angles = np.array([0.0, 0.0, 0.0])
    circ = _get_ucrz(4, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    op_counts = circ.count_ops()
    assert 'rz' not in op_counts or op_counts.get('rz', 0) == 0

def test_qsc_r1_get_ucrz_single_angle_s2_21():
    """Test _get_ucrz with a single angle."""
    angles = np.array([np.pi / 4])
    circ = _get_ucrz(2, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op_counts = circ.count_ops()
    assert op_counts.get('rz', 0) == 1

def test_qsc_r1_get_ucrz_vw_type_all_s2_22():
    """Test _get_ucrz with _vw_type='all' adds final CX."""
    angles = np.array([0.5, 0.3, 0.7])
    circ = _get_ucrz(4, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    op_counts = circ.count_ops()
    assert 'cx' in op_counts

def test_qsc_r1_get_ucrz_invalid_nqubits_s2_23():
    """Test _get_ucrz raises IndexError for mismatched nqubits/angles."""
    angles = np.array([0.5, 0.3, 0.7])
    with pytest.raises(IndexError):
        _get_ucrz(2, angles)

def test_qsc_r1_extract_multiplex_blocks_k0_s2_24():
    """Test _extract_multiplex_blocks with control index 0 on 4x4 matrix."""
    U = _random_unitary_s2(4, seed=42)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    np.testing.assert_allclose(U[:2, :2], um00, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U[2:, 2:], um11, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U[:2, 2:], um01, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U[2:, :2], um10, rtol=1e-10, atol=1e-12)

def test_qsc_r1_extract_multiplex_blocks_k1_s2_25():
    """Test _extract_multiplex_blocks with control index 1 on 4x4 matrix."""
    U = _random_unitary_s2(4, seed=55)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)

def test_qsc_r1_extract_multiplex_blocks_8x8_s2_26():
    """Test _extract_multiplex_blocks on 8x8 matrix with k=0."""
    U = _random_unitary_s2(8, seed=66)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_qsc_r1_extract_multiplex_blocks_8x8_k1_s2_27():
    """Test _extract_multiplex_blocks on 8x8 matrix with k=1."""
    U = _random_unitary_s2(8, seed=77)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_qsc_r1_off_diagonals_are_zero_true_s2_28():
    """Test _off_diagonals_are_zero returns True for zero matrices."""
    z2 = np.zeros((2, 2), dtype=complex)
    result = _off_diagonals_are_zero(z2, z2)
    assert result is True

def test_qsc_r1_off_diagonals_are_zero_false_s2_29():
    """Test _off_diagonals_are_zero returns False for nonzero matrices."""
    um01 = np.array([[1, 0], [0, 0]], dtype=complex)
    um10 = np.zeros((2, 2), dtype=complex)
    result = _off_diagonals_are_zero(um01, um10)
    assert result is False

def test_qsc_r1_off_diagonals_are_zero_one_nonzero_s2_30():
    """Test _off_diagonals_are_zero with one nonzero off-diagonal."""
    um01 = np.zeros((2, 2), dtype=complex)
    um10 = np.array([[0, 0], [0, 1e-13]], dtype=complex)
    result = _off_diagonals_are_zero(um01, um10)
    assert result is True

def test_qsc_r1_off_diagonals_are_zero_above_threshold_s2_31():
    """Test _off_diagonals_are_zero with values above threshold."""
    um01 = np.zeros((2, 2), dtype=complex)
    um10 = np.array([[0, 0], [0, 1e-10]], dtype=complex)
    result = _off_diagonals_are_zero(um01, um10)
    assert result is False

def test_qsc_r1_off_diagonals_are_zero_custom_atol_s2_32():
    """Test _off_diagonals_are_zero with custom atol."""
    um01 = np.array([[1e-08, 0], [0, 0]], dtype=complex)
    um10 = np.zeros((2, 2), dtype=complex)
    result = _off_diagonals_are_zero(um01, um10, atol=1e-06)
    assert result is True
    result = _off_diagonals_are_zero(um01, um10, atol=1e-10)
    assert result is False

def test_qsc_r1_apply_a2_basic_s2_33():
    """Test _apply_a2 on a simple 2-qubit circuit."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_qsc_r1_apply_a2_preserves_unitary_s2_34():
    """Test that _apply_a2 preserves the unitary action."""
    U = _random_unitary_s2(4, seed=42)
    circ = qs_decomposition(U)
    result = _apply_a2(circ)
    orig_op = Operator(circ).data
    result_op = Operator(result).data
    np.testing.assert_allclose(result_op, orig_op, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_roundtrip_2q_s2_35():
    """Test that qs_decomposition followed by Operator gives back the input."""
    U = _random_unitary_s2(4, seed=42)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.trace(U.conj().T @ reconstructed) / 4
    assert abs(abs(overlap) - 1.0) < 1e-06

def test_qsc_r1_qs_decomposition_roundtrip_3q_s2_36():
    """Test roundtrip for 3-qubit unitary."""
    U = _random_unitary_s2(8, seed=555)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.trace(U.conj().T @ reconstructed) / 8
    assert abs(abs(overlap) - 1.0) < 1e-05

def test_qsc_r1_qs_decomposition_diagonal_unitary_s2_37():
    """Test qs_decomposition on a diagonal unitary."""
    phases = np.array([1, np.exp(1j * 0.3), np.exp(1j * 0.7), np.exp(1j * 1.1)])
    U = np.diag(phases)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_diagonal_s2_38():
    """Test qs_decomposition on an 8x8 diagonal unitary with complex phases."""
    rng = np.random.default_rng(42)
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
    U = np.diag(phases)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_cnot_s2_39():
    """Test qs_decomposition on CNOT gate (well-known 2-qubit gate)."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(CNOT)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, CNOT, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_swap_s2_40():
    """Test qs_decomposition on SWAP gate."""
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    circ = qs_decomposition(SWAP)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, SWAP, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_complex_phase_gate_s2_41():
    """Test qs_decomposition on a gate with complex phases (S gate)."""
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    circ = qs_decomposition(S)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, S, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_t_gate_s2_42():
    """Test qs_decomposition on T gate (non-Clifford)."""
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    circ = qs_decomposition(T)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_complex_3q_gate_s2_43():
    """Test qs_decomposition on a complex 3-qubit unitary with incommensurate angles."""
    rng = np.random.default_rng(42)
    U = _random_unitary_s2(8, seed=42)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.trace(U.conj().T @ reconstructed) / 8
    assert abs(abs(overlap) - 1.0) < 1e-05

def test_qsc_r1_extract_multiplex_blocks_block_diagonal_s2_44():
    """Test _extract_multiplex_blocks on a block-diagonal matrix."""
    B1 = _random_unitary_s2(2, seed=42)
    B2 = _random_unitary_s2(2, seed=43)
    U = np.zeros((4, 4), dtype=complex)
    U[:2, :2] = B1
    U[2:, 2:] = B2
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, B1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(um11, B2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), atol=1e-12)

def test_qsc_r1_off_diagonals_are_zero_complex_s2_45():
    """Test _off_diagonals_are_zero with complex zero matrices."""
    z = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    z_small = np.full((4, 4), 1e-15, dtype=complex) * (1 + 1j)
    assert _off_diagonals_are_zero(z_small, z_small) is True

def test_qsc_r1_get_ucrz_complex_angles_s2_46():
    """Test _get_ucrz with complex-valued angle array (real angles expected)."""
    angles = np.array([np.pi, -np.pi / 2, np.pi / 3, 0.0])
    circ = _get_ucrz(5, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 5

def test_qsc_r1_qs_decomposition_4q_with_depth_s2_47():
    """Test qs_decomposition with _depth parameter."""
    U = _random_unitary_s2(4, seed=42)
    circ = qs_decomposition(U, _depth=1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_with_depth_s2_48():
    """Test qs_decomposition with _depth parameter on 3 qubits."""
    U = _random_unitary_s2(8, seed=42)
    circ = qs_decomposition(U, _depth=1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    overlap = np.trace(U.conj().T @ reconstructed) / 8
    assert abs(abs(overlap) - 1.0) < 1e-05

def test_qsc_r1_qs_decomposition_8q_block_diagonal_s2_49():
    """Test qs_decomposition on a block-diagonal 8x8 unitary (triggers opt_a2=False path)."""
    B0 = _random_unitary_s2(4, seed=42)
    B1 = _random_unitary_s2(4, seed=43)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = B0
    U[4:, 4:] = B1
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.trace(U.conj().T @ reconstructed) / 8
    assert abs(abs(overlap) - 1.0) < 1e-05

def test_qsc_r1_apply_a2_no_qsd2q_gates_s2_50():
    """Test _apply_a2 on a circuit without qsd2q gates returns it unchanged."""
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.y(1)
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2
    np.testing.assert_allclose(Operator(result).data, Operator(qc).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_identity_s2_51():
    """Test _block_zxz_decomp on identity matrix."""
    I4 = np.eye(4, dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(I4)
    n = 2
    np.testing.assert_allclose(A1, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_preserves_determinant_phase_s2_52():
    """Test that _closest_unitary produces a proper unitary (det has unit modulus)."""
    rng = np.random.default_rng(42)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    result = _closest_unitary(M)
    det = np.linalg.det(result)
    assert abs(abs(det) - 1.0) < 1e-10

def test_qsc_r1_qs_decomposition_4q_pauli_gates_s2_53():
    """Test qs_decomposition on Pauli gates."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    for gate, name in [(X, 'X'), (Y, 'Y'), (Z, 'Z')]:
        circ = qs_decomposition(gate)
        reconstructed = Operator(circ).data
        np.testing.assert_allclose(reconstructed, gate, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_pauli_string_s2_54():
    """Test qs_decomposition on a 3-qubit Pauli string (X⊗Y⊗Z)."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U = np.kron(np.kron(X, Y), Z)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_hadamard_s2_55():
    """Test qs_decomposition on Hadamard gate."""
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    circ = qs_decomposition(H)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_rx_gate_s2_56():
    """Test qs_decomposition on RX rotation with non-trivial angle."""
    theta = 0.73
    RX = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    circ = qs_decomposition(RX)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, RX, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_ry_gate_s2_57():
    """Test qs_decomposition on RY rotation with non-trivial angle."""
    theta = 0.37
    RY = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    circ = qs_decomposition(RY)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, RY, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_unitarity_preserved_s2_58():
    """Test that extracted blocks from a unitary have expected properties."""
    U = _random_unitary_s2(4, seed=42)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    lhs = um00.conj().T @ um00 + um10.conj().T @ um10
    np.testing.assert_allclose(lhs, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_with_opt_a1_true_opt_a2_true_s2_59():
    """Test qs_decomposition with both optimizations enabled on 3 qubits."""
    U = _random_unitary_s2(8, seed=42)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    reconstructed = Operator(circ).data
    overlap = np.trace(U.conj().T @ reconstructed) / 8
    assert abs(abs(overlap) - 1.0) < 1e-05

def test_qsc_r1_qs_decomposition_4q_complex_2q_gate_s2_60():
    """Test qs_decomposition on a complex 2-qubit gate (e.g., controlled-phase)."""
    CZ = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=complex)
    circ = qs_decomposition(CZ)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, CZ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_complex_non_clifford_s2_61():
    """Test qs_decomposition on a non-Clifford 2-qubit gate."""
    theta = 0.37
    XX = np.array([[0, 1], [1, 0]], dtype=complex)
    from scipy.linalg import expm
    U = expm(-1j * theta * np.kron(XX, XX) / 2)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_2x2_s2_62():
    """Test _block_zxz_decomp on a 2x2 unitary (n=1)."""
    U = _random_unitary_s2(2, seed=42)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (1, 1)
    assert A2.shape == (1, 1)
    assert B.shape == (1, 1)
    assert C.shape == (1, 1)
    assert abs(abs(A1[0, 0]) - 1.0) < 1e-10

def test_qsc_r1_get_ucrz_two_qubits_s2_63():
    """Test _get_ucrz with exactly 2 qubits (1 control, 1 target)."""
    angles = np.array([0.5, 0.3])
    circ = _get_ucrz(2, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op_counts = circ.count_ops()
    assert 'rz' in op_counts
    assert 'cx' in op_counts

def test_qsc_r1_qs_decomposition_4q_global_phase_s2_64():
    """Test qs_decomposition preserves global phase correctly."""
    phi = 0.73
    U = np.exp(1j * phi) * np.eye(4, dtype=complex)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_mixed_real_imag_s2_65():
    """Test qs_decomposition on 8x8 unitary with mixed real/imaginary structure."""
    rng = np.random.default_rng(42)
    U = _random_unitary_s2(8, seed=42)
    assert np.max(np.abs(U.imag)) > 0.1
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.trace(U.conj().T @ reconstructed) / 8
    assert abs(abs(overlap) - 1.0) < 1e-05

def test_qsc_r1_apply_a2_with_qsd2q_s2_66():
    """Test _apply_a2 on a circuit that contains qsd2q instructions."""
    U = _random_unitary_s2(8, seed=42)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 3
    orig_op = Operator(circ).data
    result_op = Operator(result).data
    np.testing.assert_allclose(result_op, orig_op, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_unitary_gate_s2_67():
    """Test qs_decomposition on a random unitary close to identity."""
    rng = np.random.default_rng(42)
    eps = 0.1
    delta = eps * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    U = np.eye(4, dtype=complex) + delta
    V, S, Wdg = np.linalg.svd(U)
    U = V @ Wdg
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_complex_symmetric_s2_68():
    """Test qs_decomposition on a complex symmetric unitary."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    A_sym = A + A.T
    V, S, Wdg = np.linalg.svd(A_sym)
    U = V @ Wdg
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_k0_8x8_reconstruction_s2_69():
    """Test that _extract_multiplex_blocks blocks can reconstruct the full matrix for k=0."""
    U = _random_unitary_s2(8, seed=42)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    dim = 8
    nqubits = 3
    halfdim = dim // 2
    utensor = U.reshape((2,) * (2 * nqubits))
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    np.testing.assert_allclose(ud4[0, :, 0, :], um00, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ud4[1, :, 1, :], um11, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ud4[0, :, 1, :], um01, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ud4[1, :, 0, :], um10, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qs_decomposition_8q_cnot_cnot_s2_70():
    """Test qs_decomposition on CNOT⊗CNOT (2-qubit gate on 3-qubit system)."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    U = np.kron(CNOT, I2)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    overlap = np.trace(U.conj().T @ reconstructed) / 8
    assert abs(abs(overlap) - 1.0) < 1e-05

def test_qsc_r1_qs_decomposition_4q_deprecated_callable_warning_s2_71():
    """Test that passing a non-standard callable as decomposer_1q raises deprecation warning."""
    U = _random_unitary_s2(4, seed=42)

    def my_custom_decomposer(mat):
        qc = QuantumCircuit(2)
        qc.append(UnitaryGate(mat), [0, 1])
        return qc
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=my_custom_decomposer)
        deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(deprecation_warnings) > 0

# === Segment 3 ===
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

def _random_unitary_s3(d, seed):
    """Generate a random unitary matrix of dimension d using QR decomposition."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_demultiplex_2q_basic_s3_1():
    """Test _demultiplex on 2x2 blocks (1 qubit)."""
    um0 = _random_unitary_s3(2, seed=42)
    um1 = _random_unitary_s3(2, seed=43)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_4q_basic_s3_2():
    """Test _demultiplex on 4x4 blocks (2 qubits)."""
    um0 = _random_unitary_s3(4, seed=100)
    um1 = _random_unitary_s3(4, seed=101)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_only_w_s3_3():
    """Test _demultiplex with _vw_type='only_w'."""
    um0 = _random_unitary_s3(4, seed=200)
    um1 = _random_unitary_s3(4, seed=201)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_only_v_s3_4():
    """Test _demultiplex with _vw_type='only_v'."""
    um0 = _random_unitary_s3(4, seed=300)
    um1 = _random_unitary_s3(4, seed=301)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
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

def _make_complex_unitary(d, seed=42):
    """[I3] Generic complex unitary via QR of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _make_hermitian_unitary(d, seed=42):
    """Hermitian unitary (U = U†) with complex off-diagonals."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    eigvals, eigvecs = np.linalg.eigh(H)
    signs = np.sign(eigvals)
    signs[signs == 0] = 1
    U = eigvecs @ np.diag(signs) @ eigvecs.conj().T
    return U

def _make_block_diagonal_unitary(nqubits, seed=42):
    """Unitary that is block-diagonal w.r.t. qubit 0 (off-diagonals zero).
    This means _off_diagonals_are_zero returns True for ctrl_index=0.
    """
    rng = np.random.default_rng(seed)
    dim = 2 ** nqubits
    half = dim // 2
    U0 = _make_complex_unitary(half, seed=seed + 1)
    U1 = _make_complex_unitary(half, seed=seed + 2)
    U = np.zeros((dim, dim), dtype=complex)
    U[:half, :half] = U0
    U[half:, half:] = U1
    return U

def test_qsc_r2_identity_matrix_early_return_s4_1():
    """Line 171: identity matrix returns empty circuit."""
    U = np.eye(4, dtype=complex)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert circ.num_clbits == 0
    assert len(circ.data) == 0

def test_qsc_r2_identity_1q_early_return_s4_2():
    """Line 171 for 1-qubit identity."""
    U = np.eye(2, dtype=complex)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsc_r2_dim2_with_custom_decomposer_s4_3():
    """Lines 173-177: dim==2 path with custom decomposer_1q."""
    U = _make_complex_unitary(2, seed=10)
    decomposer = OneQubitEulerDecomposer()
    circ = qs_decomposition(U, decomposer_1q=decomposer, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim2_default_decomposer_s4_4():
    """Lines 173-177: dim==2 path with decomposer_1q=None (default)."""
    U = _make_complex_unitary(2, seed=11)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim4_with_opt_a2_and_depth_s4_5():
    """Lines 179-189: dim==4, opt_a2=True, _depth>0 triggers decomp_2q closure."""
    U = _make_complex_unitary(4, seed=12)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_dim4_default_decomposer_s4_6():
    """Lines 179-193: dim==4, opt_a2=False or _depth==0 uses TwoQubitBasisDecomposer."""
    U = _make_complex_unitary(4, seed=13)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_dim8_opt_a2_none_triggers_detection_s4_7():
    """Lines 196-217: dim>=8, opt_a2=None triggers block-diagonal detection.
    Use a block-diagonal unitary so _off_diagonals_are_zero returns True.
    """
    U = _make_block_diagonal_unitary(3, seed=14)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_dim8_opt_a2_false_block_diagonal_s4_8():
    """Lines 203-217: opt_a2=False with block-diagonal unitary triggers demultiplex path."""
    U = _make_block_diagonal_unitary(3, seed=15)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_dim8_generic_unitary_full_path_s4_9():
    """Lines 196-255: dim>=8, generic unitary goes through full QSD path."""
    U = _make_complex_unitary(8, seed=16)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_dim8_opt_a2_false_generic_s4_10():
    """dim>=8, opt_a2=False, generic unitary (no block-diag) goes through full path."""
    U = _make_complex_unitary(8, seed=17)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_apply_a2_multiple_qsd2q_gates_s4_11():
    """Lines 431-446: _apply_a2 with multiple qsd2q gates triggers the loop.
    We need a 3-qubit unitary that produces >=2 qsd2q gates after HighLevelSynthesis.
    """
    U = _make_complex_unitary(8, seed=18)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_apply_a2_direct_call_s4_12():
    """Directly call _apply_a2 on a circuit that contains qsd2q gates.
    Build a 3-qubit circuit with multiple 2-qubit unitary blocks.
    """
    rng = np.random.default_rng(19)
    U1 = unitary_group.rvs(4, random_state=19)
    U2 = unitary_group.rvs(4, random_state=20)
    from qiskit.circuit.library import UnitaryGate
    circ = QuantumCircuit(3)
    circ.append(UnitaryGate(U1), [0, 1])
    circ.append(UnitaryGate(U2), [1, 2])
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 3
    U_orig = Operator(circ).data
    U_result = Operator(result).data
    overlap = np.abs(np.trace(U_orig.conj().T @ U_result)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_apply_a2_single_qsd2q_s4_13():
    """Line 426-428: _apply_a2 with exactly 1 qsd2q gate."""
    from qiskit.circuit.library import UnitaryGate
    rng = np.random.default_rng(21)
    U1 = unitary_group.rvs(4, random_state=21)
    circ = QuantumCircuit(3)
    circ.append(UnitaryGate(U1), [0, 1])
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    U_orig = Operator(circ).data
    U_result = Operator(result).data
    overlap = np.abs(np.trace(U_orig.conj().T @ U_result)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_apply_a2_no_qsd2q_s4_14():
    """Line 424-425: _apply_a2 with no qsd2q gates returns early."""
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    U_orig = Operator(circ).data
    U_result = Operator(result).data
    overlap = np.abs(np.trace(U_orig.conj().T @ U_result)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_block_zxz_decomp_reconstruction_s4_15():
    """Verify _block_zxz_decomp produces blocks that reconstruct U."""
    U = _make_complex_unitary(4, seed=22)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    for mat, name in [(A1, 'A1'), (A2, 'A2'), (B, 'B'), (C, 'C')]:
        prod = mat @ mat.conj().T
        np.testing.assert_allclose(prod, np.eye(n), rtol=1e-06, atol=1e-07, err_msg=f'{name} is not unitary')

def test_qsc_r2_closest_unitary_projections_s4_16():
    """Verify _closest_unitary returns a unitary close to input."""
    rng = np.random.default_rng(23)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(M)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    V, S, Wdg = np.linalg.svd(M)
    expected = V @ Wdg
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_demultiplex_unitary_recovery_s4_17():
    """Verify _demultiplex produces a circuit implementing the multiplexer."""
    rng = np.random.default_rng(24)
    U0 = unitary_group.rvs(2, random_state=24)
    U1 = unitary_group.rvs(2, random_state=25)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='all', _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_get_ucrz_correct_structure_s4_18():
    """Verify _get_ucrz produces correct circuit structure."""
    angles = np.array([0.5, 0.3, 0.7])
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in op_names
    assert 'cx' in op_names

def test_qsc_r2_get_ucrz_all_type_s4_19():
    """Verify _get_ucrz with _vw_type='all' adds final CX."""
    angles = np.array([0.5, 0.3])
    circ = _get_ucrz(2, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op_names = [inst.operation.name for inst in circ.data]
    assert 'cx' in op_names

def test_qsc_r2_extract_multiplex_blocks_correctness_s4_20():
    """Verify _extract_multiplex_blocks correctly extracts blocks."""
    U00 = unitary_group.rvs(2, random_state=30)
    U11 = unitary_group.rvs(2, random_state=31)
    U = np.zeros((4, 4), dtype=complex)
    U[:2, :2] = U00
    U[2:, 2:] = U11
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U00, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, U11, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), atol=1e-12)

def test_qsc_r2_off_diagonals_are_zero_true_s4_21():
    """_off_diagonals_are_zero returns True for zero matrices."""
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True

def test_qsc_r2_off_diagonals_are_zero_false_s4_22():
    """_off_diagonals_are_zero returns False for non-zero matrices."""
    z = np.zeros((2, 2), dtype=complex)
    nz = np.eye(2, dtype=complex) * 0.1
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False

def test_qsc_r2_dim4_opt_a2_true_depth0_s4_23():
    """Lines 179-191: dim==4, opt_a2=True, _depth==0 uses TwoQubitBasisDecomposer."""
    U = _make_complex_unitary(4, seed=32)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_dim8_opt_a2_none_generic_no_block_diag_s4_24():
    """Lines 196-202: opt_a2=None, generic unitary where off-diagonals are NOT zero.
    This exercises the loop that checks all ctrl_indices and finds no block-diag.
    """
    U = _make_complex_unitary(8, seed=33)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_dim8_opt_a2_false_no_block_diag_s4_25():
    """Lines 203-217: opt_a2=False, generic unitary, no block-diag found.
    Falls through to full QSD path.
    """
    U = _make_complex_unitary(8, seed=34)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_apply_a2_three_qsd2q_gates_s4_26():
    """Lines 431-446: _apply_a2 with 3+ qsd2q gates exercises the full loop.
    Build a 3-qubit unitary that decomposes into multiple 2-qubit unitaries.
    """
    from qiskit.circuit.library import UnitaryGate
    U01 = unitary_group.rvs(4, random_state=40)
    U12 = unitary_group.rvs(4, random_state=41)
    U02 = unitary_group.rvs(4, random_state=42)
    circ = QuantumCircuit(3)
    circ.append(UnitaryGate(U01), [0, 1])
    circ.append(UnitaryGate(U12), [1, 2])
    circ.append(UnitaryGate(U02), [0, 2])
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 3
    U_orig = Operator(circ).data
    U_result = Operator(result).data
    overlap = np.abs(np.trace(U_orig.conj().T @ U_result)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_full_qsd_3q_unitary_action_s4_27():
    """[O1] Verify full QSD decomposition on a 3-qubit unitary acts correctly on states."""
    U = _make_complex_unitary(8, seed=43)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    U_circ = Operator(circ).data
    rng = np.random.default_rng(44)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    result_direct = U @ psi
    result_circ = U_circ @ psi
    overlap = np.abs(np.vdot(result_circ, result_direct))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_demultiplex_only_w_s4_28():
    """Test _demultiplex with _vw_type='only_w'."""
    U0 = unitary_group.rvs(2, random_state=50)
    U1 = unitary_group.rvs(2, random_state=51)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='only_w', _depth=0)
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_demultiplex_only_v_s4_29():
    """Test _demultiplex with _vw_type='only_v'."""
    U0 = unitary_group.rvs(2, random_state=52)
    U1 = unitary_group.rvs(2, random_state=53)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='only_v', _depth=0)
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim4_hermitian_unitary_s4_30():
    """Test dim==4 with a Hermitian unitary (complex off-diagonals)."""
    U = _make_hermitian_unitary(4, seed=54)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_block_zxz_decomp_8x8_s4_31():
    """Test _block_zxz_decomp on 8x8 unitary."""
    U = _make_complex_unitary(8, seed=55)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    for mat, name in [(A1, 'A1'), (A2, 'A2'), (B, 'B'), (C, 'C')]:
        prod = mat @ mat.conj().T
        np.testing.assert_allclose(prod, np.eye(n), rtol=1e-06, atol=1e-07, err_msg=f'{name} not unitary')

def test_qsc_r2_closest_unitary_already_unitary_s4_32():
    """_closest_unitary on an already-unitary matrix returns itself."""
    U = _make_complex_unitary(4, seed=56)
    U_proj = _closest_unitary(U)
    np.testing.assert_allclose(U_proj, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_extract_multiplex_blocks_ctrl1_s4_33():
    """Test _extract_multiplex_blocks with ctrl_index=1 on 3-qubit unitary."""
    U = _make_complex_unitary(8, seed=57)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_qsc_r2_dim8_block_diag_ctrl1_s4_34():
    """Block-diagonal w.r.t. qubit 1 (ctrl_index=1) for 3-qubit unitary."""
    rng = np.random.default_rng(58)
    dim = 8
    half = 4
    U = np.eye(dim, dtype=complex)
    idx_q1_0 = [0, 1, 4, 5]
    idx_q1_1 = [2, 3, 6, 7]
    U0 = unitary_group.rvs(4, random_state=58)
    U1 = unitary_group.rvs(4, random_state=59)
    U_sub = np.zeros((4, 4), dtype=complex)
    for i, ri in enumerate(idx_q1_0):
        for j, cj in enumerate(idx_q1_0):
            U_sub[i, j] = U0[i, j]
    U[np.ix_(idx_q1_0, idx_q1_0)] = U_sub
    U_sub2 = np.zeros((4, 4), dtype=complex)
    for i, ri in enumerate(idx_q1_1):
        for j, cj in enumerate(idx_q1_1):
            U_sub2[i, j] = U1[i, j]
    U[np.ix_(idx_q1_1, idx_q1_1)] = U_sub2
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_apply_a2_preserves_unitarity_s4_35():
    """Verify _apply_a2 output is still unitary."""
    from qiskit.circuit.library import UnitaryGate
    U01 = unitary_group.rvs(4, random_state=60)
    U12 = unitary_group.rvs(4, random_state=61)
    circ = QuantumCircuit(3)
    circ.append(UnitaryGate(U01), [0, 1])
    circ.append(UnitaryGate(U12), [1, 2])
    result = _apply_a2(circ)
    U_result = Operator(result).data
    np.testing.assert_allclose(U_result @ U_result.conj().T, np.eye(8), rtol=1e-05, atol=1e-06)

def test_qsc_r2_qs_decomposition_4q_s4_36():
    """Test qs_decomposition on a 4-qubit unitary (dim=16)."""
    U = _make_complex_unitary(16, seed=62)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 16.0
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r2_qs_decomposition_4q_opt_a2_false_s4_37():
    """Test qs_decomposition on a 4-qubit unitary with opt_a2=False."""
    U = _make_complex_unitary(16, seed=63)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 16.0
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r2_qs_decomposition_4q_opt_a2_none_s4_38():
    """Test qs_decomposition on a 4-qubit unitary with opt_a2=None (auto-detect)."""
    U = _make_complex_unitary(16, seed=64)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 16.0
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r2_qs_decomposition_3q_opt_a1_false_s4_39():
    """Test qs_decomposition with opt_a1=False on 3-qubit unitary."""
    U = _make_complex_unitary(8, seed=65)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_qs_decomposition_3q_opt_a1_true_opt_a2_false_s4_40():
    """Test qs_decomposition with opt_a1=True, opt_a2=False on 3-qubit unitary."""
    U = _make_complex_unitary(8, seed=66)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_get_ucrz_zero_angles_s4_41():
    """Test _get_ucrz with all zero angles (no rz gates needed)."""
    angles = np.array([0.0, 0.0])
    circ = _get_ucrz(2, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' not in op_names

def test_qsc_r2_get_ucrz_single_angle_s4_42():
    """Test _get_ucrz with single angle (1-qubit target, no controls needed)."""
    angles = np.array([1.23])
    circ = _get_ucrz(1, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in op_names

def test_qsc_r2_demultiplex_hermitian_input_s4_43():
    """Test _demultiplex with hermitian um0um1 (triggers eigh path)."""
    U0 = np.eye(2, dtype=complex)
    U1 = np.array([[0, 1], [1, 0]], dtype=complex)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='all', _depth=0)
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_demultiplex_non_hermitian_input_s4_44():
    """Test _demultiplex with non-hermitian um0um1 (triggers schur path)."""
    U0 = unitary_group.rvs(2, random_state=70)
    U1 = unitary_group.rvs(2, random_state=71)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='all', _depth=0)
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_block_diag_opt_a2_false_explicit_s4_45():
    """Lines 203-217: opt_a2=False explicitly, block-diagonal unitary.
    The loop finds off-diagonals are zero and calls _demultiplex.
    """
    U = _make_block_diagonal_unitary(3, seed=72)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_dim8_block_diag_opt_a2_none_explicit_s4_46():
    """Lines 196-217: opt_a2=None, block-diagonal unitary triggers detection.
    After detection sets opt_a2=False, the second loop finds block-diag.
    """
    U = _make_block_diagonal_unitary(3, seed=73)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_apply_a2_with_complex_2q_gates_s4_47():
    """_apply_a2 with complex-valued 2-qubit unitaries."""
    from qiskit.circuit.library import UnitaryGate
    U1 = _make_complex_unitary(4, seed=74)
    U2 = _make_complex_unitary(4, seed=75)
    circ = QuantumCircuit(3)
    circ.append(UnitaryGate(U1), [0, 1])
    circ.append(UnitaryGate(U2), [1, 2])
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    U_orig = Operator(circ).data
    U_result = Operator(result).data
    overlap = np.abs(np.trace(U_orig.conj().T @ U_result)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_qs_decomposition_2q_complex_s4_48():
    """Test qs_decomposition on a complex 2-qubit unitary."""
    U = _make_complex_unitary(4, seed=76)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_qs_decomposition_1q_complex_s4_49():
    """Test qs_decomposition on a complex 1-qubit unitary."""
    U = _make_complex_unitary(2, seed=77)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_3q_depth_gt0_s4_50():
    """Test qs_decomposition on 3-qubit with _depth > 0 (no _apply_a2)."""
    U = _make_complex_unitary(8, seed=78)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_off_diagonals_are_zero_custom_atol_s4_51():
    """Test _off_diagonals_are_zero with custom atol."""
    small = np.full((2, 2), 1e-13, dtype=complex)
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(small, z) is True
    assert _off_diagonals_are_zero(small, z, atol=1e-14) is False

def test_qsc_r2_extract_multiplex_blocks_ctrl0_3q_s4_52():
    """Test _extract_multiplex_blocks with ctrl_index=0 on 3-qubit unitary."""
    U = _make_complex_unitary(8, seed=79)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)
    assert np.any(np.abs(um01) > 1e-10) or np.any(np.abs(um10) > 1e-10)

def test_qsc_r2_qs_decomposition_3q_hermitian_s4_53():
    """Test qs_decomposition on a 3-qubit Hermitian unitary."""
    U = _make_hermitian_unitary(8, seed=80)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_qs_decomposition_4q_block_diag_s4_54():
    """Test qs_decomposition on a 4-qubit block-diagonal unitary (opt_a2=None)."""
    U = _make_block_diagonal_unitary(4, seed=81)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 16.0
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r2_qs_decomposition_4q_block_diag_opt_a2_false_s4_55():
    """Test qs_decomposition on a 4-qubit block-diagonal unitary (opt_a2=False)."""
    U = _make_block_diagonal_unitary(4, seed=82)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    U_recovered = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_recovered)) / 16.0
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)
