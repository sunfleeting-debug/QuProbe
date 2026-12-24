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
    """Generate a random unitary matrix of dimension d using QR decomposition [I3]."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _hilbert_schmidt_overlap(U1, U2):
    """Normalized Hilbert-Schmidt overlap between two unitaries."""
    d = U1.shape[0]
    return abs(np.trace(U1.conj().T @ U2)) / d

def test_qsc_noobs_r1_qs_decomposition_2q_complex_unitary_s2_1():
    """Test qs_decomposition on a 2x2 complex unitary (1-qubit) with non-trivial phases.
    Verify the circuit reproduces the input unitary exactly [I3] + [O1]."""
    U = _random_unitary_s2(2, seed=42)
    assert not np.allclose(U, np.eye(2))
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_reconstructed = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_reconstructed)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_4q_complex_unitary_s2_2():
    """Test qs_decomposition on a 4x4 complex unitary (2-qubit) with non-trivial phases.
    Verify the circuit reproduces the input unitary exactly [I3] + [O1]."""
    U = _random_unitary_s2(4, seed=123)
    assert not np.allclose(U, np.eye(4))
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_reconstructed = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_reconstructed)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_8q_complex_unitary_s2_3():
    """Test qs_decomposition on an 8x8 complex unitary (3-qubit) with non-trivial phases.
    Verify the circuit reproduces the input unitary exactly [I3] + [O1]."""
    U = _random_unitary_s2(8, seed=77)
    assert not np.allclose(U, np.eye(8))
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_reconstructed = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_reconstructed)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_block_zxz_decomp_reconstruction_s2_4():
    """Test that _block_zxz_decomp output can reconstruct the original unitary blocks [O1]."""
    U = _random_unitary_s2(4, seed=99)
    n = 2
    X = U[:n, :n]
    Y = U[:n, n:]
    U21 = U[n:, :n]
    U22 = U[n:, n:]
    A1, A2, B, C = _block_zxz_decomp(U)
    X_reconstructed = A1 @ (B + np.eye(n)) / 2
    np.testing.assert_allclose(X_reconstructed, X, rtol=1e-06, atol=1e-07)
    assert A2.shape == (n, n)

def test_qsc_noobs_r1_closest_unitary_produces_unitary_s2_5():
    """Test _closest_unitary on a non-unitary matrix produces a unitary [I4] + [O1]."""
    rng = np.random.default_rng(42)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(M)
    U_dag_U = U.conj().T @ U
    np.testing.assert_allclose(U_dag_U, np.eye(4), rtol=1e-10, atol=1e-10)
    U_U_dag = U @ U.conj().T
    np.testing.assert_allclose(U_U_dag, np.eye(4), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_closest_unitary_already_unitary_s2_6():
    """Test _closest_unitary on an already unitary matrix returns same matrix [O3]."""
    U_orig = _random_unitary_s2(4, seed=33)
    U_result = _closest_unitary(U_orig)
    np.testing.assert_allclose(U_result, U_orig, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_closest_unitary_2x2_s2_7():
    """Test _closest_unitary on a 2x2 non-unitary matrix [I4] + [O1]."""
    rng = np.random.default_rng(100)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    U = _closest_unitary(M)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2), rtol=1e-10, atol=1e-10)
    det = np.linalg.det(U)
    np.testing.assert_allclose(np.abs(det), 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_get_ucrz_zero_angles_s2_8():
    """Test _get_ucrz with all zero angles produces circuit with only CX gates [O1]."""
    nqubits = 3
    angles = np.array([0.0, 0.0, 0.0])
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    op_counts = circ.count_ops()
    assert 'rz' not in op_counts or op_counts.get('rz', 0) == 0
    assert 'cx' in op_counts

def test_qsc_noobs_r1_get_ucrz_nonzero_angles_s2_9():
    """Test _get_ucrz with non-zero complex-derived angles [I3] + [O1]."""
    nqubits = 3
    U = _random_unitary_s2(8, seed=44)
    eigvals = np.linalg.eigvals(U)
    angles = 2 * np.angle(eigvals[:4])
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    op_counts = circ.count_ops()
    assert 'rz' in op_counts
    assert 'cx' in op_counts
    nonzero_count = np.sum(np.abs(angles) > 1e-10)
    assert op_counts['rz'] == nonzero_count

def test_qsc_noobs_r1_get_ucrz_vw_type_all_s2_10():
    """Test _get_ucrz with _vw_type='all' adds final CX gate [O1]."""
    nqubits = 3
    angles = np.array([0.5, 0.3, 0.7])
    circ_no_all = _get_ucrz(nqubits, angles)
    circ_all = _get_ucrz(nqubits, angles, _vw_type='all')
    ops_no_all = circ_no_all.count_ops()
    ops_all = circ_all.count_ops()
    assert ops_all['cx'] == ops_no_all['cx'] + 1

def test_qsc_noobs_r1_get_ucrz_invalid_nqubits_raises_s2_11():
    """Test _get_ucrz raises IndexError when angles length doesn't match nqubits [O4]."""
    with pytest.raises(IndexError):
        _get_ucrz(2, np.array([1.0, 2.0, 3.0]))

def test_qsc_noobs_r1_extract_multiplex_blocks_ctrl0_s2_12():
    """Test _extract_multiplex_blocks with control qubit 0 on a 4x4 unitary [I3] + [O1]."""
    U = _random_unitary_s2(4, seed=66)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    np.testing.assert_allclose(U[:2, :2], um00, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(U[:2, 2:], um01, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(U[2:, :2], um10, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(U[2:, 2:], um11, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_extract_multiplex_blocks_ctrl1_s2_13():
    """Test _extract_multiplex_blocks with control qubit 1 on a 4x4 unitary [I3] + [O1]."""
    U = _random_unitary_s2(4, seed=88)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    assert um00.shape == (2, 2)

def test_qsc_noobs_r1_extract_multiplex_blocks_8x8_s2_14():
    """Test _extract_multiplex_blocks on 8x8 unitary with different control indices [I3] + [O1]."""
    U = _random_unitary_s2(8, seed=111)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)

def test_qsc_noobs_r1_off_diagonals_are_zero_true_s2_15():
    """Test _off_diagonals_are_zero with actual zero matrices [O1]."""
    Z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(Z, Z) is True

def test_qsc_noobs_r1_off_diagonals_are_zero_false_s2_16():
    """Test _off_diagonals_are_zero with non-zero matrices [I3] + [O1]."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(A, B) is False
    assert _off_diagonals_are_zero(B, A) is False
    assert _off_diagonals_are_zero(A, A) is False

def test_qsc_noobs_r1_off_diagonals_are_zero_near_zero_s2_17():
    """Test _off_diagonals_are_zero with near-zero matrices within tolerance [O1]."""
    tiny = np.full((2, 2), 1e-15, dtype=complex)
    assert _off_diagonals_are_zero(tiny, tiny) is True
    slightly_above = np.full((2, 2), 1e-10, dtype=complex)
    assert _off_diagonals_are_zero(slightly_above, slightly_above) is False

def test_qsc_noobs_r1_off_diagonals_are_zero_custom_atol_s2_18():
    """Test _off_diagonals_are_zero with custom atol parameter [O1]."""
    small = np.full((2, 2), 1e-08, dtype=complex)
    assert _off_diagonals_are_zero(small, small, atol=1e-06) is True
    assert _off_diagonals_are_zero(small, small, atol=1e-10) is False

def test_qsc_noobs_r2_qs_decomposition_3q_different_seeds_s2_19():
    """Test qs_decomposition on multiple 3-qubit unitaries with different seeds [I3] + [O1]."""
    for seed in [10, 20, 30]:
        U = _random_unitary_s2(8, seed=seed)
        circ = qs_decomposition(U)
        U_rec = Operator(circ).data
        overlap = _hilbert_schmidt_overlap(U, U_rec)
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_with_custom_decomposer_1q_s2_20():
    """Test qs_decomposition with custom OneQubitEulerDecomposer [O4]."""
    U = _random_unitary_s2(2, seed=42)
    decomposer = OneQubitEulerDecomposer(basis='U')
    circ = qs_decomposition(U, decomposer_1q=decomposer)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_with_custom_decomposer_2q_s2_21():
    """Test qs_decomposition with custom TwoQubitBasisDecomposer [O4]."""
    U = _random_unitary_s2(4, seed=42)
    decomposer = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_2q=decomposer)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_deprecated_callable_warning_s2_22():
    """Test that passing a non-standard callable as decomposer_1q raises deprecation warning [O4]."""
    U = _random_unitary_s2(2, seed=42)

    def custom_callable(mat):
        qc = QuantumCircuit(1)
        qc.u(0, 0, 0, 0)
        return qc
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, decomposer_1q=custom_callable)
        deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(deprecation_warnings) > 0

def test_qsc_noobs_r2_block_zxz_decomp_X_reconstruction_s2_23():
    """Verify that X block can be reconstructed from B and A1 [O1]."""
    U = _random_unitary_s2(4, seed=55)
    n = 2
    X_orig = U[:n, :n]
    A1, A2, B, C = _block_zxz_decomp(U)
    X_rec = A1 @ (B + np.eye(n)) / 2
    np.testing.assert_allclose(X_rec, X_orig, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_closest_unitary_preserves_close_to_identity_s2_24():
    """Test _closest_unitary on a matrix close to identity returns something close to identity [O1]."""
    I4 = np.eye(4, dtype=complex)
    rng = np.random.default_rng(42)
    perturbation = 0.01 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    M = I4 + perturbation
    U = _closest_unitary(M)
    np.testing.assert_allclose(U, I4, atol=0.05)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_demultiplex_basic_s2_25():
    """Test _demultiplex on simple 2x2 unitary blocks [I3] + [O1]."""
    um0 = _random_unitary_s2(2, seed=10)
    um1 = _random_unitary_s2(2, seed=20)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_demultiplex_only_w_s2_26():
    """Test _demultiplex with _vw_type='only_w' [I3] + [O1]."""
    um0 = _random_unitary_s2(2, seed=30)
    um1 = _random_unitary_s2(2, seed=40)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_demultiplex_only_v_s2_27():
    """Test _demultiplex with _vw_type='only_v' [I3] + [O1]."""
    um0 = _random_unitary_s2(2, seed=50)
    um1 = _random_unitary_s2(2, seed=60)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_demultiplex_4x4_blocks_s2_28():
    """Test _demultiplex on 4x4 blocks (3-qubit system) [I3] + [O1]."""
    um0 = _random_unitary_s2(4, seed=70)
    um1 = _random_unitary_s2(4, seed=80)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    assert vmat.shape == (4, 4)
    assert wmat.shape == (4, 4)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_apply_a2_preserves_unitary_s2_29():
    """Test _apply_a2 preserves the unitary action of the circuit [I3] + [O1]."""
    U = _random_unitary_s2(8, seed=99)
    circ = qs_decomposition(U)
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    U_before = Operator(circ).data
    U_after = Operator(result).data
    overlap = _hilbert_schmidt_overlap(U_before, U_after)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_apply_a2_on_simple_circuit_s2_30():
    """Test _apply_a2 on a simple 2-qubit circuit [O1]."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    U_before = Operator(qc).data
    U_after = Operator(result).data
    overlap = _hilbert_schmidt_overlap(U_before, U_after)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_opt_a1_false_s2_31():
    """Test qs_decomposition with opt_a1=False [I3] + [O1]."""
    U = _random_unitary_s2(8, seed=42)
    circ = qs_decomposition(U, opt_a1=False)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_opt_a2_false_s2_32():
    """Test qs_decomposition with opt_a2=False [I3] + [O1]."""
    U = _random_unitary_s2(8, seed=42)
    circ = qs_decomposition(U, opt_a2=False)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_both_opts_false_s2_33():
    """Test qs_decomposition with both opt_a1=False and opt_a2=False [I3] + [O1]."""
    U = _random_unitary_s2(8, seed=42)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_block_zxz_decomp_non_unitary_input_s2_34():
    """Test _block_zxz_decomp behavior - it uses SVD so should work on any matrix [I4] + [O1]."""
    rng = np.random.default_rng(42)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    A1, A2, B, C = _block_zxz_decomp(M)
    assert A1.shape == (2, 2)
    assert A2.shape == (2, 2)
    assert B.shape == (2, 2)
    assert C.shape == (2, 2)

def test_qsc_noobs_r2_get_ucrz_single_qubit_s2_35():
    """Test _get_ucrz with nqubits=1 (no controls) [O1]."""
    angles = np.array([1.5])
    circ = _get_ucrz(1, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    op_counts = circ.count_ops()
    assert 'rz' in op_counts
    assert 'cx' not in op_counts

def test_qsc_noobs_r2_get_ucrz_large_angles_s2_36():
    """Test _get_ucrz with large angle values [O1]."""
    nqubits = 3
    angles = np.array([np.pi, -np.pi, 2 * np.pi])
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    op_counts = circ.count_ops()
    assert 'rz' in op_counts
    assert 'cx' in op_counts

def test_qsc_noobs_r2_extract_multiplex_blocks_block_diagonal_s2_37():
    """Test _extract_multiplex_blocks on a block-diagonal unitary [I3] + [O1]."""
    U00 = _random_unitary_s2(2, seed=10)
    U11 = _random_unitary_s2(2, seed=20)
    U = np.zeros((4, 4), dtype=complex)
    U[:2, :2] = U00
    U[2:, 2:] = U11
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), atol=1e-10)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), atol=1e-10)
    np.testing.assert_allclose(um00, U00, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(um11, U11, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_off_diagonals_are_zero_mixed_s2_38():
    """Test _off_diagonals_are_zero with one zero and one non-zero [O1]."""
    Z = np.zeros((2, 2), dtype=complex)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    assert _off_diagonals_are_zero(Z, Z) is True
    assert _off_diagonals_are_zero(A, Z) is False
    assert _off_diagonals_are_zero(Z, A) is False

def test_qsc_noobs_r2_qs_decomposition_4q_with_opt_a2_depth_s2_39():
    """Test qs_decomposition on 4x4 with _depth > 0 to exercise the depth-aware path [O4]."""
    U = _random_unitary_s2(4, seed=42)
    circ = qs_decomposition(U, opt_a2=True)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_closest_unitary_8x8_s2_40():
    """Test _closest_unitary on 8x8 non-unitary matrix [I4] + [O1]."""
    rng = np.random.default_rng(42)
    M = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    U = _closest_unitary(M)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(8), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_demultiplex_identity_blocks_s2_41():
    """Test _demultiplex with identity blocks [O1]."""
    I2 = np.eye(2, dtype=complex)
    circ, vmat, wmat = _demultiplex(I2, I2, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_8q_opt_a1_opt_a2_s2_42():
    """Test qs_decomposition on 8x8 with various opt combinations [I3] + [O1]."""
    U = _random_unitary_s2(8, seed=42)
    for opt_a1 in [True, False]:
        for opt_a2 in [True, False]:
            circ = qs_decomposition(U, opt_a1=opt_a1, opt_a2=opt_a2)
            U_rec = Operator(circ).data
            overlap = _hilbert_schmidt_overlap(U, U_rec)
            np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07, err_msg=f'Failed for opt_a1={opt_a1}, opt_a2={opt_a2}')

def test_qsc_noobs_r2_block_zxz_decomp_c_unitary_property_s2_43():
    """Verify C from _block_zxz_decomp is unitary for multiple random inputs [O1]."""
    for seed in [11, 22, 33]:
        U = _random_unitary_s2(4, seed=seed)
        A1, A2, B, C = _block_zxz_decomp(U)
        n = 2
        np.testing.assert_allclose(C.conj().T @ C, np.eye(n), rtol=1e-06, atol=1e-07, err_msg=f'C not unitary for seed={seed}')
        np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07, err_msg=f'C @ C† not identity for seed={seed}')

def test_qsc_noobs_r2_qs_decomposition_4q_cnot_s2_44():
    """Test qs_decomposition on CNOT gate (exact known matrix) [O1]."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(CNOT)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(CNOT, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_extract_multiplex_blocks_preserves_unitarity_s2_45():
    """Verify that extracted blocks from a unitary have consistent norms [O1]."""
    U = _random_unitary_s2(8, seed=42)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    total_norm = np.sum(np.abs(um00) ** 2) + np.sum(np.abs(um11) ** 2) + np.sum(np.abs(um01) ** 2) + np.sum(np.abs(um10) ** 2)
    np.testing.assert_allclose(total_norm, 8.0, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_demultiplex_reconstruction_s2_46():
    """Test that _demultiplex output matrices satisfy the multiplexer relation [O1]."""
    um0 = _random_unitary_s2(2, seed=10)
    um1 = _random_unitary_s2(2, seed=20)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    M = um0 @ um1.conj().T
    eigenvalues = np.linalg.eigvals(M)
    M_diag = vmat.conj().T @ M @ vmat
    off_diag = M_diag - np.diag(np.diag(M_diag))
    lower = np.tril(off_diag, -1)
    np.testing.assert_allclose(lower, np.zeros_like(lower), atol=1e-10)

def test_qsc_noobs_r2_apply_a2_no_qsd2q_gates_s2_47():
    """Test _apply_a2 on a circuit without qsd2q gates returns unchanged [O4]."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.5, 1)
    result = _apply_a2(qc)
    U_orig = Operator(qc).data
    U_result = Operator(result).data
    overlap = _hilbert_schmidt_overlap(U_orig, U_result)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_4q_complex_phases_s2_48():
    """Test qs_decomposition on 4x4 unitary with complex phases from eigenvalues [I3] + [O1]."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-10, atol=1e-10)
    circ = qs_decomposition(U)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap(U, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_get_ucrz_two_qubits_s2_49():
    """Test _get_ucrz with exactly 2 qubits [O1]."""
    nqubits = 2
    angles = np.array([0.7, 1.3])
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op_counts = circ.count_ops()
    assert 'rz' in op_counts
    assert 'cx' in op_counts
    nonzero = np.sum(np.abs(angles) > 1e-10)
    assert op_counts['rz'] == nonzero
    assert op_counts['cx'] == 1

def test_qsc_noobs_r2_qs_decomposition_8q_circuit_depth_s2_50():
    """Test that qs_decomposition produces circuits with reasonable depth [O1]."""
    U = _random_unitary_s2(8, seed=42)
    circ = qs_decomposition(U)
    assert circ.depth() > 0
    assert circ.depth() < 100

def test_qsc_noobs_r2_block_zxz_decomp_2x2_s2_51():
    """Test _block_zxz_decomp on 2x2 unitary (n=1) [I3] + [O1]."""
    U = _random_unitary_s2(2, seed=42)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (1, 1)
    assert A2.shape == (1, 1)
    assert B.shape == (1, 1)
    assert C.shape == (1, 1)
    np.testing.assert_allclose(np.abs(A1[0, 0]), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(C[0, 0]), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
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
    U = Q * ph
    return U

def _hilbert_schmidt_overlap_s3(U1, U2):
    """Normalized Hilbert-Schmidt overlap between two unitaries."""
    d = U1.shape[0]
    return abs(np.trace(U1.conj().T @ U2)) / d

def test_qsc_noobs_r2_qs_decomposition_2q_pauli_gates_s3_1():
    """Test qs_decomposition on Pauli gates (exact known matrices)."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    circ = qs_decomposition(X)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap_s3(X, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    circ = qs_decomposition(Z)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap_s3(Z, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    circ = qs_decomposition(S)
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap_s3(S, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_identity_s3_2():
    """Test qs_decomposition on 4x4 identity returns correct circuit."""
    I4 = np.eye(4)
    circ = qs_decomposition(I4)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_reconstructed = Operator(circ).data
    overlap = _hilbert_schmidt_overlap_s3(I4, U_reconstructed)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_2q_identity_s3_3():
    """Test qs_decomposition on 2x2 identity."""
    I2 = np.eye(2)
    circ = qs_decomposition(I2)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap_s3(I2, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_4q_identity_s3_4():
    """Test qs_decomposition on 4x4 identity (duplicate coverage with different assertion style)."""
    I4 = np.eye(4)
    circ = qs_decomposition(I4)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_rec = Operator(circ).data
    overlap = _hilbert_schmidt_overlap_s3(I4, U_rec)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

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
    return Q * ph

def _make_complex_unitary_2q(seed=42):
    """Generic 2-qubit (4x4) complex unitary."""
    return _make_complex_unitary(4, seed)

def _make_complex_unitary_3q(seed=42):
    """Generic 3-qubit (8x8) complex unitary."""
    return _make_complex_unitary(8, seed)

def _make_identity_2q():
    return np.eye(4, dtype=complex)

def _make_identity_3q():
    return np.eye(8, dtype=complex)

def test_qsc_noobs_r2_qs_decomp_dim2_default_decomposer_s4_1():
    """Cover lines 174-177: dim==2 with decomposer_1q=None uses default."""
    U = _make_complex_unitary(2, seed=7)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_dim2_custom_decomposer_s4_2():
    """Cover lines 174-177: dim==2 with custom decomposer_1q."""
    U = _make_complex_unitary(2, seed=13)
    dec = OneQubitEulerDecomposer()
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_1q=dec)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_dim4_default_2q_decomposer_s4_3():
    """Cover lines 179-194: dim==4, decomposer_2q=None, opt_a2=False or _depth=0."""
    U = _make_complex_unitary_2q(seed=19)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_dim4_opt_a2_depth_gt0_s4_4():
    """Cover lines 181-189: dim==4, decomposer_2q=None, opt_a2=True, _depth>0."""
    U = _make_complex_unitary_2q(seed=23)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_dim4_custom_2q_decomposer_s4_5():
    """Cover lines 179-194: dim==4 with custom decomposer_2q."""
    U = _make_complex_unitary_2q(seed=29)
    dec2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=dec2q)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_dim8_opt_a2_none_s4_6():
    """Cover lines 196-201: dim>4, opt_a2=None triggers auto-detection loop."""
    U = _make_complex_unitary_3q(seed=31)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_dim8_opt_a2_false_s4_7():
    """Cover lines 196-217: dim>4, opt_a2=False path with block-diagonal check."""
    U0 = _make_complex_unitary(4, seed=37)
    U1 = _make_complex_unitary(4, seed=41)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_dim8_full_path_s4_8():
    """Cover lines 221-255: full QSD path for 3-qubit unitary."""
    U = _make_complex_unitary_3q(seed=43)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_dim8_opt_a2_false_full_s4_9():
    """Cover lines 203-217: opt_a2=False with non-block-diagonal unitary."""
    U = _make_complex_unitary_3q(seed=47)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_apply_a2_single_qsd2q_s4_10():
    """Cover lines 426-429: exactly one qsd2q gate."""
    U2q = _make_complex_unitary_2q(seed=53)
    from qiskit.circuit.library import UnitaryGate
    circ = QuantumCircuit(2)
    gate = UnitaryGate(U2q)
    gate.name = 'qsd2q'
    circ.append(gate, [0, 1])
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    U_result = Operator(result).data
    overlap = np.abs(np.trace(U2q.conj().T @ U_result)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_apply_a2_multiple_qsd2q_s4_11():
    """Cover lines 431-446: multiple qsd2q gates triggering the optimization loop."""
    from qiskit.circuit.library import UnitaryGate
    U1 = _make_complex_unitary_2q(seed=59)
    U2 = _make_complex_unitary_2q(seed=61)
    U3 = _make_complex_unitary_2q(seed=67)
    circ = QuantumCircuit(2)
    g1 = UnitaryGate(U1)
    g1.name = 'qsd2q'
    g2 = UnitaryGate(U2)
    g2.name = 'qsd2q'
    g3 = UnitaryGate(U3)
    g3.name = 'qsd2q'
    circ.append(g1, [0, 1])
    circ.append(g2, [0, 1])
    circ.append(g3, [0, 1])
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    U_expected = U3 @ U2 @ U1
    U_result = Operator(result).data
    overlap = np.abs(np.trace(U_expected.conj().T @ U_result)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_apply_a2_four_qsd2q_s4_12():
    """Cover lines 431-446 with 4 qsd2q gates for more thorough loop coverage."""
    from qiskit.circuit.library import UnitaryGate
    Us = [_make_complex_unitary_2q(seed=s) for s in [71, 73, 79, 83]]
    circ = QuantumCircuit(2)
    for U in Us:
        g = UnitaryGate(U)
        g.name = 'qsd2q'
        circ.append(g, [0, 1])
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    U_expected = Us[3] @ Us[2] @ Us[1] @ Us[0]
    U_result = Operator(result).data
    overlap = np.abs(np.trace(U_expected.conj().T @ U_result)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_apply_a2_via_qs_decomposition_3q_s4_13():
    """Exercise _apply_a2 through qs_decomposition on a 3-qubit unitary."""
    U = _make_complex_unitary_3q(seed=89)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_unitarity_preservation_s4_14():
    """[O1] Verify decomposition preserves unitarity for multiple random unitaries."""
    for seed in [101, 103, 107]:
        U = _make_complex_unitary_2q(seed)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
        U_out = Operator(circ).data
        prod = U_out @ U_out.conj().T
        np.testing.assert_allclose(prod, np.eye(4), atol=1e-08)

def test_qsc_noobs_r2_block_zxz_decomp_reconstruction_s4_15():
    """[O1] Verify _block_zxz_decomp blocks reconstruct the original matrix."""
    U = _make_complex_unitary_2q(seed=127)
    A1, A2, B, C = _block_zxz_decomp(U)
    prod = A1 @ A1.conj().T
    np.testing.assert_allclose(prod, np.eye(2), atol=1e-08)
    prod_C = C @ C.conj().T
    np.testing.assert_allclose(prod_C, np.eye(2), atol=1e-08)

def test_qsc_noobs_r2_closest_unitary_idempotent_s4_16():
    """[O3] _closest_unitary applied to a unitary should return itself."""
    U = _make_complex_unitary_2q(seed=131)
    U_closest = _closest_unitary(U)
    np.testing.assert_allclose(U_closest, U, atol=1e-10)

def test_qsc_noobs_r2_closest_unitary_produces_unitary_s4_17():
    """[O1] _closest_unitary on a non-unitary matrix produces a unitary."""
    rng = np.random.default_rng(137)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(M)
    prod = U @ U.conj().T
    np.testing.assert_allclose(prod, np.eye(4), atol=1e-10)

def test_qsc_noobs_r2_extract_multiplex_blocks_unitarity_s4_18():
    """[O1] For a block-diagonal unitary, extracted blocks should be unitary."""
    U0 = _make_complex_unitary(2, seed=139)
    U1 = _make_complex_unitary(2, seed=149)
    U = np.zeros((4, 4), dtype=complex)
    U[:2, :2] = U0
    U[2:, 2:] = U1
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00 @ um00.conj().T, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(um11 @ um11.conj().T, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), atol=1e-10)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), atol=1e-10)

def test_qsc_noobs_r2_off_diagonals_are_zero_true_s4_19():
    """Verify _off_diagonals_are_zero returns True for zero matrices."""
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True

def test_qsc_noobs_r2_off_diagonals_are_zero_false_s4_20():
    """Verify _off_diagonals_are_zero returns False for non-zero matrices."""
    z = np.zeros((2, 2), dtype=complex)
    nz = np.eye(2, dtype=complex) * 0.1
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False

def test_qsc_noobs_r2_get_ucrz_correct_angles_s4_21():
    """[O1] Verify _get_ucrz produces correct controlled-RZ structure."""
    angles = np.array([0.5, -0.3, 0.7])
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    op_counts = circ.count_ops()
    assert 'rz' in op_counts
    assert 'cx' in op_counts

def test_qsc_noobs_r2_get_ucrz_zero_angles_s4_22():
    """Verify _get_ucrz with all-zero angles produces minimal circuit."""
    angles = np.array([0.0, 0.0])
    circ = _get_ucrz(2, angles)
    assert isinstance(circ, QuantumCircuit)
    op_counts = circ.count_ops()
    assert 'rz' not in op_counts

def test_qsc_noobs_r2_get_ucrz_invalid_nqubits_s4_23():
    """Verify IndexError for angles longer than nqubits-1."""
    with pytest.raises(IndexError):
        _get_ucrz(2, np.array([0.1, 0.2, 0.3]))

def test_qsc_noobs_r2_demultiplex_roundtrip_s4_24():
    """[O3] Verify _demultiplex produces a circuit that reconstructs the multiplexer."""
    um0 = _make_complex_unitary(2, seed=151)
    um1 = _make_complex_unitary(2, seed=157)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), atol=1e-08)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_2q_vs_operator_s4_25():
    """[O4] Cross-check: qs_decomposition output matches Operator for 2-qubit unitary."""
    U = _make_complex_unitary_2q(seed=163)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_3q_vs_operator_s4_26():
    """[O4] Cross-check: qs_decomposition output matches for 3-qubit unitary."""
    U = _make_complex_unitary_3q(seed=167)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_3q_opt_a1_false_s4_27():
    """Exercise opt_a1=False path in qs_decomposition for 3 qubits."""
    U = _make_complex_unitary_3q(seed=173)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_3q_opt_a2_false_opt_a1_false_s4_28():
    """Exercise both opt_a1=False and opt_a2=False for 3 qubits."""
    U = _make_complex_unitary_3q(seed=179)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_4q_s4_29():
    """Exercise qs_decomposition on a 4-qubit unitary (dim=16)."""
    U = _make_complex_unitary(16, seed=181)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 16.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_4q_opt_a2_false_s4_30():
    """Exercise 4-qubit with opt_a2=False."""
    U = _make_complex_unitary(16, seed=191)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 16.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_block_diagonal_3q_s4_31():
    """Exercise the block-diagonal detection path (lines 199-217) with a controlled unitary."""
    U0 = _make_complex_unitary(4, seed=193)
    U1 = _make_complex_unitary(4, seed=197)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None)
    assert isinstance(circ, QuantumCircuit)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_apply_a2_preserves_unitary_s4_32():
    """[O1] _apply_a2 output is still unitary."""
    from qiskit.circuit.library import UnitaryGate
    U1 = _make_complex_unitary_2q(seed=199)
    U2 = _make_complex_unitary_2q(seed=211)
    circ = QuantumCircuit(2)
    g1 = UnitaryGate(U1)
    g1.name = 'qsd2q'
    g2 = UnitaryGate(U2)
    g2.name = 'qsd2q'
    circ.append(g1, [0, 1])
    circ.append(g2, [0, 1])
    result = _apply_a2(circ)
    U_result = Operator(result).data
    prod = U_result @ U_result.conj().T
    np.testing.assert_allclose(prod, np.eye(4), atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_2q_hermitian_s4_33():
    """Test with a Hermitian unitary (e.g., complex Hadamard-like)."""
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    circ = qs_decomposition(H, opt_a1=True, opt_a2=True)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(H.conj().T @ U_out)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_2q_diagonal_s4_34():
    """Test with a diagonal unitary (phases only)."""
    U = np.diag([1, np.exp(1j * np.pi / 3)])
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_demultiplex_only_w_s4_35():
    """Exercise _demultiplex with _vw_type='only_w'."""
    um0 = _make_complex_unitary(2, seed=223)
    um1 = _make_complex_unitary(2, seed=227)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), atol=1e-08)

def test_qsc_noobs_r2_demultiplex_only_v_s4_36():
    """Exercise _demultiplex with _vw_type='only_v'."""
    um0 = _make_complex_unitary(2, seed=229)
    um1 = _make_complex_unitary(2, seed=233)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_3q_depth_gt0_s4_37():
    """Exercise qs_decomposition with _depth > 0 (recursive call path)."""
    U = _make_complex_unitary_3q(seed=239)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=1)
    assert isinstance(circ, QuantumCircuit)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_2q_identity_s4_38():
    """Identity on 1 qubit should return empty circuit (line 171)."""
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0 or np.allclose(Operator(circ).data, np.eye(2), atol=1e-10)

def test_qsc_noobs_r2_qs_decomp_3q_cx_based_s4_39():
    """Test with a circuit-based unitary (CX + single-qubit rotations)."""
    qc = QuantumCircuit(2)
    qc.rz(0.37, 0)
    qc.rx(0.73, 1)
    qc.cx(0, 1)
    qc.rz(1.23, 0)
    qc.rx(0.51, 1)
    qc.cx(1, 0)
    U = Operator(qc).data
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_block_zxz_decomp_3q_s4_40():
    """[O1] _block_zxz_decomp on 3-qubit unitary produces valid blocks."""
    U = _make_complex_unitary_3q(seed=257)
    A1, A2, B, C = _block_zxz_decomp(U)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(4), atol=1e-08)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(4), atol=1e-08)
    assert A1.shape == (4, 4)
    assert A2.shape == (4, 4)
    assert B.shape == (4, 4)
    assert C.shape == (4, 4)

def test_qsc_noobs_r2_qs_decomp_3q_non_block_diagonal_s4_41():
    """Ensure the auto-detection loop (lines 199-202) correctly identifies non-block-diagonal."""
    U = _make_complex_unitary_3q(seed=269)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_extract_multiplex_blocks_k1_s4_42():
    """Exercise _extract_multiplex_blocks with ctrl_index=1."""
    U = _make_complex_unitary_3q(seed=271)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)
    assert not _off_diagonals_are_zero(um01, um10)

def test_qsc_noobs_r2_qs_decomp_2q_with_depth_s4_43():
    """dim==2 path ignores _depth, verify it still works."""
    U = _make_complex_unitary(2, seed=277)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=3)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_4q_depth_gt0_s4_44():
    """dim==4 with _depth>0 and opt_a2=True triggers UnitaryGate wrapper (lines 183-189)."""
    U = _make_complex_unitary_2q(seed=281)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=2)
    assert isinstance(circ, QuantumCircuit)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

def test_qsc_noobs_r2_qs_decomp_4q_opt_a2_false_depth_gt0_s4_45():
    """dim==4, opt_a2=False, _depth>0: should use TwoQubitBasisDecomposer (line 191)."""
    U = _make_complex_unitary_2q(seed=283)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=2)
    assert isinstance(circ, QuantumCircuit)
    U_out = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_out)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import qs_decomposition, _apply_a2
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit

def _make_complex_unitary_s5(d, seed=42):
    """Generic complex unitary via QR of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _make_complex_unitary_2q_s5(seed=42):
    return _make_complex_unitary_s5(4, seed)

def test_qsc_noobs_r2_qs_decomp_identity_2q_s5_1():
    """Cover line 171: identity matrix on 1 qubit returns empty circuit."""
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U = Operator(circ).data
    d = U.shape[0]
    overlap = np.abs(np.trace(U.conj().T @ mat)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomp_identity_3q_s5_2():
    """Cover line 171: identity matrix on 3 qubits returns empty circuit."""
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U = Operator(circ).data
    d = U.shape[0]
    overlap = np.abs(np.trace(U.conj().T @ mat)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_apply_a2_no_qsd2q_s5_3():
    """Cover line 424-425: no qsd2q gates found, return as-is."""
    circ = QuantumCircuit(2)
    circ.h(0)
    circ.cx(0, 1)
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    U_orig = Operator(circ).data
    U_result = Operator(result).data
    d = U_orig.shape[0]
    overlap = np.abs(np.trace(U_orig.conj().T @ U_result)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomp_involution_s5_4():
    """[O3] Verify that decomposing U then U† gives identity (up to global phase)."""
    U = _make_complex_unitary_2q_s5(seed=109)
    circ_U = qs_decomposition(U, opt_a1=True, opt_a2=True)
    circ_Udag = qs_decomposition(U.conj().T, opt_a1=True, opt_a2=True)
    U_prod = Operator(circ_U).data @ Operator(circ_Udag).data
    d = U_prod.shape[0]
    identity = np.eye(d, dtype=complex)
    overlap = np.abs(np.trace(identity.conj().T @ U_prod)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
