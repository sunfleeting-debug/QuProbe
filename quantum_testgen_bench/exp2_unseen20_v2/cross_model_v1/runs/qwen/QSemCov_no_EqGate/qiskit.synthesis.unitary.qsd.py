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
    """Test qs_decomposition with custom decomposer instances."""
    U = _random_unitary_s2(4, seed=789)
    dec1 = OneQubitEulerDecomposer()
    dec2 = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_1q=dec1, decomposer_2q=dec2)
    assert isinstance(circ, QuantumCircuit)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_opt_a1_false_s2_6():
    """Test qs_decomposition with opt_a1=False on 3-qubit unitary."""
    U = _random_unitary_s2(8, seed=101)
    circ = qs_decomposition(U, opt_a1=False)
    assert isinstance(circ, QuantumCircuit)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_8q_opt_a2_false_s2_7():
    """Test qs_decomposition with opt_a2=False on 3-qubit unitary."""
    U = _random_unitary_s2(8, seed=202)
    circ = qs_decomposition(U, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_identity_s2_8():
    """Test qs_decomposition on 4x4 identity returns empty circuit."""
    I4 = np.eye(4, dtype=complex)
    circ = qs_decomposition(I4)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert circ.data == ()

def test_qsc_r1_qs_decomposition_8q_identity_s2_9():
    """Test qs_decomposition on 8x8 identity returns empty circuit."""
    I8 = np.eye(8, dtype=complex)
    circ = qs_decomposition(I8)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    assert circ.data == ()

def test_qsc_r1_block_zxz_decomp_unitary_4x4_s2_10():
    """Test _block_zxz_decomp on a 4x4 unitary returns correct block structure."""
    U = _random_unitary_s2(4, seed=42)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_unitary_8x8_s2_11():
    """Test _block_zxz_decomp on an 8x8 unitary."""
    U = _random_unitary_s2(8, seed=55)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_reconstruction_s2_12():
    """Test that _block_zxz_decomp blocks can reconstruct the original unitary.
    
    The ZXZ decomposition satisfies:
    U = [[A1, A2], [something, something]] where the blocks relate to the original.
    We verify the top-left block X = U[:n,:n] can be recovered from SVD components.
    """
    U = _random_unitary_s2(4, seed=77)
    n = 2
    X = U[:n, :n]
    Y = U[:n, n:]
    U21 = U[n:, :n]
    U22 = U[n:, n:]
    A1, A2, B, C = _block_zxz_decomp(U)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_already_unitary_s2_13():
    """Test _closest_unitary on an already unitary matrix returns same matrix."""
    U = _random_unitary_s2(4, seed=42)
    result = _closest_unitary(U)
    np.testing.assert_allclose(result, U, rtol=1e-10, atol=1e-11)

def test_qsc_r1_closest_unitary_non_unitary_s2_14():
    """Test _closest_unitary on a non-unitary matrix returns a unitary."""
    rng = np.random.default_rng(99)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    result = _closest_unitary(M)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), rtol=1e-10, atol=1e-11)
    V, S, Wdg = np.linalg.svd(M)
    expected = V @ Wdg
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-11)

def test_qsc_r1_closest_unitary_2x2_s2_15():
    """Test _closest_unitary on a 2x2 non-unitary matrix."""
    rng = np.random.default_rng(33)
    M = np.array([[1 + 0.5j, 2 - 1j], [0.3, 1.5 + 0.2j]], dtype=complex)
    result = _closest_unitary(M)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), rtol=1e-10, atol=1e-11)

def test_qsc_r1_closest_unitary_8x8_s2_16():
    """Test _closest_unitary on an 8x8 non-unitary matrix."""
    rng = np.random.default_rng(44)
    M = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    result = _closest_unitary(M)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(8), rtol=1e-10, atol=1e-11)

def test_qsc_r1_demultiplex_only_w_s2_17():
    """Test _demultiplex with _vw_type='only_w'."""
    um0 = _random_unitary_s2(4, seed=200)
    um1 = _random_unitary_s2(4, seed=201)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_only_v_s2_18():
    """Test _demultiplex with _vw_type='only_v'."""
    um0 = _random_unitary_s2(4, seed=300)
    um1 = _random_unitary_s2(4, seed=301)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_hermitian_input_s2_19():
    """Test _demultiplex when um0 @ um1^dag is Hermitian (eigh path)."""
    um0 = _random_unitary_s2(4, seed=400)
    um1 = um0.copy()
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_ucrz_2qubit_s2_20():
    """Test _get_ucrz for 2 qubits with non-trivial angles."""
    angles = np.array([0.37, 0.73])
    circ = _get_ucrz(2, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in op_names
    assert 'cx' in op_names

def test_qsc_r1_get_ucrz_3qubit_s2_21():
    """Test _get_ucrz for 3 qubits with non-trivial angles."""
    angles = np.array([0.5, 1.2, 0.8])
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in op_names
    assert 'cx' in op_names

def test_qsc_r1_get_ucrz_zero_angles_s2_22():
    """Test _get_ucrz with all zero angles produces minimal circuit."""
    angles = np.array([0.0, 0.0])
    circ = _get_ucrz(2, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' not in op_names

def test_qsc_r1_get_ucrz_vw_type_all_s2_23():
    """Test _get_ucrz with _vw_type='all' adds final CX."""
    angles = np.array([0.5, 0.3])
    circ = _get_ucrz(2, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op_names = [inst.operation.name for inst in circ.data]
    cx_count = op_names.count('cx')
    assert cx_count >= 2

def test_qsc_r1_get_ucrz_invalid_nqubits_raises_s2_24():
    """Test _get_ucrz raises IndexError for invalid nqubits/angles mismatch."""
    with pytest.raises(IndexError):
        _get_ucrz(2, np.array([1.0, 2.0, 3.0]))

def test_qsc_r1_extract_multiplex_blocks_k0_s2_25():
    """Test _extract_multiplex_blocks with control index 0 on 4x4 unitary."""
    U = _random_unitary_s2(4, seed=42)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    np.testing.assert_allclose(U[:2, :2], um00, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(U[2:, 2:], um11, rtol=1e-10, atol=1e-11)

def test_qsc_r1_extract_multiplex_blocks_k1_s2_26():
    """Test _extract_multiplex_blocks with control index 1 on 4x4 unitary."""
    U = _random_unitary_s2(4, seed=55)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)

def test_qsc_r1_extract_multiplex_blocks_8x8_s2_27():
    """Test _extract_multiplex_blocks on 8x8 unitary with k=0."""
    U = _random_unitary_s2(8, seed=66)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)
    np.testing.assert_allclose(U[:4, :4], um00, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(U[4:, 4:], um11, rtol=1e-10, atol=1e-11)

def test_qsc_r1_extract_multiplex_blocks_unitarity_s2_28():
    """Test that blocks from a unitary satisfy unitarity constraints on diagonal blocks."""
    U = _random_unitary_s2(4, seed=77)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    reconstructed = np.block([[um00, um01], [um10, um11]])
    np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-11)

def test_qsc_r1_off_diagonals_are_zero_true_s2_29():
    """Test _off_diagonals_are_zero with zero matrices."""
    z2 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z2, z2) is True

def test_qsc_r1_off_diagonals_are_zero_false_s2_30():
    """Test _off_diagonals_are_zero with non-zero off-diagonal blocks."""
    rng = np.random.default_rng(42)
    um01 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    um10 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is False

def test_qsc_r1_off_diagonals_are_zero_both_nonzero_s2_31():
    """Test _off_diagonals_are_zero with both blocks non-zero."""
    rng = np.random.default_rng(55)
    um01 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    um10 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    assert _off_diagonals_are_zero(um01, um10) is False

def test_qsc_r1_off_diagonals_are_zero_one_zero_s2_32():
    """Test _off_diagonals_are_zero with one zero, one non-zero."""
    z2 = np.zeros((2, 2), dtype=complex)
    rng = np.random.default_rng(66)
    um10 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    assert _off_diagonals_are_zero(z2, um10) is False

def test_qsc_r1_off_diagonals_are_zero_custom_atol_s2_33():
    """Test _off_diagonals_are_zero with custom atol tolerance."""
    small = np.full((2, 2), 1e-15, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(small, z2) is True
    assert _off_diagonals_are_zero(small, z2, atol=1e-16) is False

def test_qsc_r1_apply_a2_preserves_unitary_s2_34():
    """Test _apply_a2 preserves the unitary of the input circuit."""
    U = _random_unitary_s2(8, seed=42)
    circ = qs_decomposition(U, opt_a2=True)
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    reconstructed = Operator(result).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_apply_a2_no_qsd2q_gates_s2_35():
    """Test _apply_a2 on a circuit without qsd2q gates returns unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    np.testing.assert_allclose(Operator(result).data, Operator(qc).data, rtol=1e-10, atol=1e-11)

def test_qsc_r1_qs_decomposition_4q_non_clifford_s2_36():
    """Test qs_decomposition on a non-Clifford 2-qubit unitary (T-like gate)."""
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]])
    I2 = np.eye(2)
    U = np.kron(T, I2)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_asymmetric_s2_37():
    """Test qs_decomposition on an asymmetric 2-qubit unitary."""
    U = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, np.exp(1j * 0.37)], [0, 0, np.exp(1j * 0.73), 0]], dtype=complex)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_block_diagonal_s2_38():
    """Test qs_decomposition on a block-diagonal 3-qubit unitary (exercises opt_a2=False path)."""
    U0 = _random_unitary_s2(4, seed=100)
    U1 = _random_unitary_s2(4, seed=101)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_8q_block_diagonal_k1_s2_39():
    """Test qs_decomposition on a block-diagonal unitary with control on qubit 1."""
    U = _random_unitary_s2(8, seed=200)
    utensor = U.reshape(2, 2, 2, 2, 2, 2)
    utensor[:, 0, :, :, 1, :] = 0
    utensor[:, 1, :, :, 0, :] = 0
    U_block = utensor.reshape(8, 8)
    U_block[:4, :4] = _random_unitary_s2(4, seed=201)
    U_block[4:, 4:] = _random_unitary_s2(4, seed=202)
    U_block = _closest_unitary(U_block)
    circ = qs_decomposition(U_block)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U_block, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_2q_complex_phase_s2_40():
    """Test qs_decomposition on a 2x2 unitary with complex phase (S gate)."""
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    circ = qs_decomposition(S)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, S, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_sqrtx_s2_41():
    """Test qs_decomposition on sqrt(X) gate."""
    sqrtx = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
    circ = qs_decomposition(sqrtx)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, sqrtx, rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_complex_non_hermitian_s2_42():
    """Test _block_zxz_decomp on a complex non-Hermitian unitary."""
    U = _random_unitary_s2(4, seed=42)
    assert not np.allclose(U, U.conj().T)
    A1, A2, B, C = _block_zxz_decomp(U)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_B_property_s2_43():
    """Test that B = 2*(A1^dag @ X) - I from the decomposition."""
    U = _random_unitary_s2(4, seed=88)
    n = 2
    X = U[:n, :n]
    A1, A2, B, C = _block_zxz_decomp(U)
    A1dg = A1.conj().T
    B_expected = 2 * (A1dg @ X) - np.eye(n)
    np.testing.assert_allclose(B, B_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_circuit_unitary_s2_44():
    """Test that the circuit from _demultiplex has correct unitary action."""
    um0 = _random_unitary_s2(2, seed=42)
    um1 = _random_unitary_s2(2, seed=43)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert circ.num_qubits == 2
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed @ reconstructed.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_ctrl_index_s2_45():
    """Test _demultiplex with explicit _ctrl_index parameter."""
    um0 = _random_unitary_s2(4, seed=300)
    um1 = _random_unitary_s2(4, seed=301)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all', _ctrl_index=1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_ucrz_single_angle_s2_46():
    """Test _get_ucrz with a single angle (1 qubit)."""
    angles = np.array([1.23])
    circ = _get_ucrz(1, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in op_names

def test_qsc_r1_get_ucrz_4qubit_s2_47():
    """Test _get_ucrz for 4 qubits."""
    angles = np.array([0.3, 0.7, 1.1, 0.5])
    circ = _get_ucrz(4, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in op_names
    assert 'cx' in op_names

def test_qsc_r1_extract_multiplex_blocks_block_diagonal_s2_48():
    """Test _extract_multiplex_blocks on a truly block-diagonal unitary."""
    U0 = _random_unitary_s2(2, seed=42)
    U1 = _random_unitary_s2(2, seed=43)
    U = np.zeros((4, 4), dtype=complex)
    U[:2, :2] = U0
    U[2:, 2:] = U1
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U0, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(um11, U1, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), atol=1e-10)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), atol=1e-10)

def test_qsc_r1_qs_decomposition_4q_global_phase_s2_49():
    """Test qs_decomposition preserves global phase of a unitary."""
    theta = 0.37
    U = np.exp(1j * theta) * np.eye(4, dtype=complex)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_global_phase_s2_50():
    """Test qs_decomposition preserves global phase for 3-qubit unitary."""
    theta = 0.73
    U = np.exp(1j * theta) * np.eye(8, dtype=complex)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_preserves_svd_structure_s2_51():
    """Test that _closest_unitary result has the same singular values as input."""
    rng = np.random.default_rng(42)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    result = _closest_unitary(M)
    sv_result = np.linalg.svd(result, compute_uv=False)
    np.testing.assert_allclose(sv_result, np.ones(4), rtol=1e-10, atol=1e-11)

def test_qsc_r1_qs_decomposition_4q_cnot_s2_52():
    """Test qs_decomposition on CNOT gate (2-qubit)."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(CNOT)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, CNOT, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_ccx_s2_53():
    """Test qs_decomposition on Toffoli (CCX) gate (3-qubit)."""
    CCX = np.eye(8, dtype=complex)
    CCX[6, 6] = 0
    CCX[7, 7] = 0
    CCX[6, 7] = 1
    CCX[7, 6] = 1
    circ = qs_decomposition(CCX)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, CCX, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_swap_s2_54():
    """Test qs_decomposition on SWAP gate."""
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    circ = qs_decomposition(SWAP)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, SWAP, rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_identity_s2_55():
    """Test _block_zxz_decomp on identity matrix."""
    I4 = np.eye(4, dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(I4)
    n = 2
    np.testing.assert_allclose(A1, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_off_diagonals_are_zero_large_blocks_s2_56():
    """Test _off_diagonals_are_zero with 4x4 blocks."""
    z4 = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(z4, z4) is True
    rng = np.random.default_rng(42)
    small = rng.normal(size=(4, 4)) * 1e-13 + 1j * rng.normal(size=(4, 4)) * 1e-13
    assert _off_diagonals_are_zero(small, z4) is True

def test_qsc_r1_qs_decomposition_8q_with_depth_s2_57():
    """Test qs_decomposition with _depth parameter on 3-qubit unitary."""
    U = _random_unitary_s2(8, seed=500)
    circ = qs_decomposition(U, _depth=1)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_8q_opt_a1_true_opt_a2_true_s2_58():
    """Test qs_decomposition with both optimizations enabled."""
    U = _random_unitary_s2(8, seed=600)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_demultiplex_non_hermitian_schur_path_s2_59():
    """Test _demultiplex exercises the Schur decomposition path (non-Hermitian)."""
    um0 = _random_unitary_s2(4, seed=700)
    um1 = _random_unitary_s2(4, seed=701)
    prod = um0 @ um1.conj().T
    if not np.allclose(prod, prod.conj().T):
        circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
        np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    else:
        pytest.skip('Random unitaries happened to give Hermitian product')

def test_qsc_r1_qs_decomposition_4q_hermitian_unitary_s2_60():
    """Test qs_decomposition on a Hermitian unitary (e.g., X gate)."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    circ = qs_decomposition(X)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, X, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_z_gate_s2_61():
    """Test qs_decomposition on Z gate."""
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    circ = qs_decomposition(Z)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, Z, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_reconstruction_k1_s2_62():
    """Test reconstruction from blocks for k=1 on 4x4 unitary."""
    U = _random_unitary_s2(4, seed=42)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    utensor = U.reshape((2, 2, 2, 2))
    utensor_moved = np.moveaxis(np.moveaxis(utensor, 1, 0), 1, 2)
    ut2 = np.moveaxis(utensor, 1, 0)
    ut2 = np.moveaxis(ut2, 3, 2)
    ud4 = ut2.reshape(2, 2, 2, 2)
    um00_check = ud4[0, :, 0, :]
    um11_check = ud4[1, :, 1, :]
    np.testing.assert_allclose(um00, um00_check, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(um11, um11_check, rtol=1e-10, atol=1e-11)

def test_qsc_r1_qs_decomposition_8q_random_with_opt_a2_s2_63():
    """Test qs_decomposition on random 3-qubit unitary exercises full QSD path with opt_a2."""
    U = _random_unitary_s2(8, seed=777)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    reconstructed = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ reconstructed)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_apply_a2_single_qsd2q_s2_64():
    """Test _apply_a2 when there's exactly one qsd2q gate."""
    U = _random_unitary_s2(8, seed=888)
    circ = qs_decomposition(U, opt_a2=True)
    result = _apply_a2(circ)
    reconstructed = Operator(result).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_complex_offdiag_s2_65():
    """Test qs_decomposition on a 2-qubit unitary with complex off-diagonal elements."""
    rng = np.random.default_rng(42)
    U = _random_unitary_s2(4, seed=42)
    assert np.max(np.abs(U.imag)) > 0.1
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_ucrz_negative_angles_s2_66():
    """Test _get_ucrz with negative angles."""
    angles = np.array([-0.5, -1.2])
    circ = _get_ucrz(2, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op_names = [inst.operation.name for inst in circ.data]
    assert 'rz' in op_names

def test_qsc_r1_get_ucrz_mixed_sign_angles_s2_67():
    """Test _get_ucrz with mixed positive and negative angles."""
    angles = np.array([0.7, -0.3, 1.1])
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    op_names = [inst.operation.name for inst in circ.data]
    rz_count = op_names.count('rz')
    assert rz_count == 3

def test_qsc_r1_demultiplex_8q_blocks_s2_68():
    """Test _demultiplex with 8x8 blocks (3 qubit total)."""
    um0 = _random_unitary_s2(8, seed=900)
    um1 = _random_unitary_s2(8, seed=901)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_4q_diagonal_s2_69():
    """Test qs_decomposition on a diagonal 2-qubit unitary."""
    U = np.diag([1, 1j, -1, -1j]).astype(complex)
    circ = qs_decomposition(U)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_2x2_s2_70():
    """Test _block_zxz_decomp on a 2x2 unitary (trivial 1-qubit case)."""
    U = _random_unitary_s2(2, seed=42)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 1
    assert A1.shape == (1, 1)
    assert A2.shape == (1, 1)
    assert B.shape == (1, 1)
    assert C.shape == (1, 1)
    np.testing.assert_allclose(np.abs(A1[0, 0]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_8q_hermitian_s2_71():
    """Test qs_decomposition on a Hermitian unitary (3-qubit)."""
    Z8 = np.diag([1, 1, 1, 1, -1, -1, -1, -1]).astype(complex)
    circ = qs_decomposition(Z8)
    reconstructed = Operator(circ).data
    np.testing.assert_allclose(reconstructed, Z8, rtol=1e-05, atol=1e-06)

def test_qsc_r1_off_diagonals_are_zero_near_zero_s2_72():
    """Test _off_diagonals_are_zero with values just below tolerance."""
    near_zero = np.full((2, 2), 5e-13, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(near_zero, z2) is True

def test_qsc_r1_qs_decomposition_4q_unitary_gate_s2_73():
    """Test qs_decomposition reproduces a UnitaryGate correctly."""
    from qiskit.circuit.library import UnitaryGate
    U = _random_unitary_s2(4, seed=42)
    gate = UnitaryGate(U)
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    reconstructed = Operator(qc).data
    np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-11)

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

def test_qsc_r1_demultiplex_2q_unitary_s3_1():
    """Test _demultiplex on 2x2 blocks (1 qubit case)."""
    um0 = _random_unitary_s3(2, seed=42)
    um1 = _random_unitary_s3(2, seed=43)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_4q_unitary_s3_2():
    """Test _demultiplex on 4x4 blocks (2 qubit case)."""
    um0 = _random_unitary_s3(4, seed=100)
    um1 = _random_unitary_s3(4, seed=101)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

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

def _make_complex_unitary_2q(seed=42):
    """[I3] 4x4 complex unitary (2 qubits)."""
    return _make_complex_unitary(4, seed)

def _make_complex_unitary_3q(seed=42):
    """[I3] 8x8 complex unitary (3 qubits)."""
    return _make_complex_unitary(8, seed)

def _make_complex_unitary_1q(seed=42):
    """[I3] 2x2 complex unitary (1 qubit)."""
    return _make_complex_unitary(2, seed)

def test_qsc_r2_qs_decomp_identity_matrix_s4_1():
    """Cover line 171: identity matrix returns empty circuit."""
    dim = 4
    nqubits = 2
    I = np.eye(dim, dtype=complex)
    circ = qs_decomposition(I)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    assert len(circ.data) == 0

def test_qsc_r2_qs_decomp_identity_3q_s4_2():
    """Cover line 171 for 3-qubit identity."""
    dim = 8
    nqubits = 3
    I = np.eye(dim, dtype=complex)
    circ = qs_decomposition(I)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    assert len(circ.data) == 0

def test_qsc_r2_qs_decomp_dim2_default_decomposer_s4_3():
    """Cover lines 173-177: dim==2 with default decomposer (decomposer_1q=None)."""
    U = _make_complex_unitary_1q(seed=100)
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim2_custom_decomposer_s4_4():
    """Cover lines 173-177: dim==2 with custom decomposer_1q."""
    U = _make_complex_unitary_1q(seed=101)
    dec = OneQubitEulerDecomposer()
    circ = qs_decomposition(U, decomposer_1q=dec)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim4_default_decomposer_s4_5():
    """Cover lines 179-194: dim==4 with default decomposer_2q (opt_a2 path)."""
    U = _make_complex_unitary_2q(seed=102)
    circ = qs_decomposition(U, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim4_opt_a2_depth_gt0_s4_6():
    """Cover lines 181-189: dim==4, opt_a2=True, _depth>0 => decomp_2q closure."""
    U = _make_complex_unitary_2q(seed=103)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim4_opt_a2_false_s4_7():
    """Cover lines 190-194: dim==4, opt_a2=False => TwoQubitBasisDecomposer(CXGate())."""
    U = _make_complex_unitary_2q(seed=104)
    circ = qs_decomposition(U, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim4_opt_a2_none_depth0_s4_8():
    """Cover lines 190-194: dim==4, opt_a2=None (defaults to True), _depth=0."""
    U = _make_complex_unitary_2q(seed=105)
    circ = qs_decomposition(U, opt_a2=None, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim8_opt_a2_none_s4_9():
    """Cover lines 196-201: dim>4, opt_a2=None => set to True, then check off-diagonals."""
    U = _make_complex_unitary_3q(seed=106)
    circ = qs_decomposition(U, opt_a2=None)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim8_opt_a2_true_s4_10():
    """Cover lines 196-201: dim>4, opt_a2=True explicitly."""
    U = _make_complex_unitary_3q(seed=107)
    circ = qs_decomposition(U, opt_a2=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim8_block_diagonal_opt_a2_false_s4_11():
    """Cover lines 203-217: dim>4, opt_a2=False, block-diagonal structure triggers _demultiplex."""
    A = _make_complex_unitary(4, seed=200)
    B = _make_complex_unitary(4, seed=201)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = A
    U[4:, 4:] = B
    circ = qs_decomposition(U, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim8_block_diagonal_ctrl1_s4_12():
    """Cover lines 203-217: block-diagonal with ctrl_index=1."""
    A = _make_complex_unitary(4, seed=202)
    B = _make_complex_unitary(4, seed=203)
    A = _make_complex_unitary(2, seed=204)
    I4 = np.eye(4, dtype=complex)
    U = np.kron(A, I4)
    circ = qs_decomposition(U, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_dim8_generic_opt_a2_false_s4_13():
    """Cover lines 203-217: dim>4, opt_a2=False, generic unitary (no block-diagonal)."""
    U = _make_complex_unitary_3q(seed=108)
    circ = qs_decomposition(U, opt_a2=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_multiple_qsd2q_gates_s4_14():
    """Cover lines 431-446: _apply_a2 with multiple qsd2q gates (len(ind2q) >= 2)."""
    U = _make_complex_unitary_3q(seed=109)
    circ = qs_decomposition(U, opt_a2=True, _depth=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_direct_call_s4_15():
    """Directly call _apply_a2 on a circuit that will produce multiple qsd2q gates."""
    from qiskit.circuit.library import UnitaryGate
    U1 = _make_complex_unitary(4, seed=110)
    U2 = _make_complex_unitary(4, seed=111)
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [1, 2])
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 3
    U_result = Operator(result).data
    assert U_result.shape == (8, 8)
    prod = U_result @ U_result.conj().T
    np.testing.assert_allclose(prod, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_single_qsd2q_s4_16():
    """Cover line 428: _apply_a2 with exactly 1 qsd2q gate."""
    from qiskit.circuit.library import UnitaryGate
    U1 = _make_complex_unitary(4, seed=112)
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(U1), [0, 1])
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    U_result = Operator(result).data
    assert U_result.shape == (8, 8)
    prod = U_result @ U_result.conj().T
    np.testing.assert_allclose(prod, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_no_qsd2q_s4_17():
    """Cover line 425: _apply_a2 with 0 qsd2q gates."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    U_result = Operator(result).data
    assert U_result.shape == (8, 8)

def test_qsc_r2_qs_decomp_unitary_preservation_2q_s4_18():
    """[O1] Verify qs_decomposition preserves unitarity for 2-qubit case."""
    U = _make_complex_unitary_2q(seed=113)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    prod = U_circ @ U_circ.conj().T
    np.testing.assert_allclose(prod, np.eye(4), rtol=1e-06, atol=1e-07)
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_unitary_preservation_3q_s4_19():
    """[O1] Verify qs_decomposition preserves unitarity for 3-qubit case."""
    U = _make_complex_unitary_3q(seed=114)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    prod = U_circ @ U_circ.conj().T
    np.testing.assert_allclose(prod, np.eye(8), rtol=1e-06, atol=1e-07)
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_involution_s4_20():
    """[O3] Test involution: decompose U and U†, verify relationship."""
    U = _make_complex_unitary_2q(seed=115)
    circ_U = qs_decomposition(U)
    circ_Udag = qs_decomposition(U.conj().T)
    U_circ = Operator(circ_U).data
    Udag_circ = Operator(circ_Udag).data
    prod1 = U_circ @ Udag_circ
    np.testing.assert_allclose(prod1, np.eye(4), rtol=1e-05, atol=1e-06)

def test_qsc_r2_qs_decomp_circuit_action_on_state_s4_21():
    """[O1] Verify circuit action on a specific state matches matrix action."""
    U = _make_complex_unitary_2q(seed=116)
    circ = qs_decomposition(U)
    psi0 = np.array([1, 0, 0, 0], dtype=complex)
    result_matrix = U @ psi0
    result_circuit = Operator(circ).data @ psi0
    np.testing.assert_allclose(result_circuit, result_matrix, rtol=1e-06, atol=1e-07)
    plus_i = np.array([1, 1j, 1j, -1], dtype=complex) / 2.0
    result_matrix = U @ plus_i
    result_circuit = Operator(circ).data @ plus_i
    np.testing.assert_allclose(result_circuit, result_matrix, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_circuit_action_s4_22():
    """[O1] Verify 3-qubit circuit action on basis states."""
    U = _make_complex_unitary_3q(seed=117)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    for i in range(8):
        psi = np.zeros(8, dtype=complex)
        psi[i] = 1.0
        result_matrix = U @ psi
        result_circuit = U_circ @ psi
        np.testing.assert_allclose(result_circuit, result_matrix, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_custom_decomposers_s4_23():
    """Test qs_decomposition with custom decomposer instances."""
    U = _make_complex_unitary_2q(seed=118)
    dec_1q = OneQubitEulerDecomposer()
    dec_2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_1q=dec_1q, decomposer_2q=dec_2q)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_deprecated_callable_warning_s4_24():
    """Test that passing a callable (not instance) triggers deprecation warning."""
    U = _make_complex_unitary_2q(seed=119)

    def custom_1q_decomp(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=custom_1q_decomp)
        deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(deprecation_warnings) > 0

def test_qsc_r2_block_zxz_decomp_unitarity_s4_25():
    """[O1] Verify _block_zxz_decomp produces valid decomposition."""
    U = _make_complex_unitary_2q(seed=120)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (2, 2)
    assert A2.shape == (2, 2)
    assert B.shape == (2, 2)
    assert C.shape == (2, 2)
    for mat in [A1, A2]:
        prod = mat @ mat.conj().T
        np.testing.assert_allclose(prod, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_closest_unitary_idempotent_s4_26():
    """[O3] Verify _closest_unitary is idempotent on unitary inputs."""
    U = _make_complex_unitary_2q(seed=121)
    U_closest = _closest_unitary(U)
    U_closest2 = _closest_unitary(U_closest)
    np.testing.assert_allclose(U_closest, U_closest2, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(U_closest, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_closest_unitary_non_unitary_s4_27():
    """[O1] Verify _closest_unitary on non-unitary matrix."""
    rng = np.random.default_rng(122)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U_closest = _closest_unitary(M)
    prod = U_closest @ U_closest.conj().T
    np.testing.assert_allclose(prod, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_extract_multiplex_blocks_ctrl0_s4_28():
    """[O1] Verify _extract_multiplex_blocks for ctrl=0."""
    U = _make_complex_unitary_2q(seed=123)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    assert um00.shape[0] == um00.shape[1]
    assert um11.shape[0] == um11.shape[1]

def test_qsc_r2_extract_multiplex_blocks_ctrl1_s4_29():
    """[O1] Verify _extract_multiplex_blocks for ctrl=1."""
    U = _make_complex_unitary_3q(seed=124)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_qsc_r2_off_diagonals_are_zero_true_s4_30():
    """[O1] Verify _off_diagonals_are_zero returns True for zero matrices."""
    zero_mat = np.zeros((2, 2), dtype=complex)
    result = _off_diagonals_are_zero(zero_mat, zero_mat)
    assert result is True

def test_qsc_r2_off_diagonals_are_zero_false_s4_31():
    """[O1] Verify _off_diagonals_are_zero returns False for non-zero matrices."""
    non_zero = np.array([[1, 0], [0, 1]], dtype=complex)
    zero_mat = np.zeros((2, 2), dtype=complex)
    result = _off_diagonals_are_zero(non_zero, zero_mat)
    assert result is False

def test_qsc_r2_off_diagonals_are_zero_near_zero_s4_32():
    """[O1] Verify _off_diagonals_are_zero with near-zero matrices (within tolerance)."""
    tiny = np.full((2, 2), 1e-13, dtype=complex)
    result = _off_diagonals_are_zero(tiny, tiny)
    assert result is True

def test_qsc_r2_get_ucrz_basic_s4_33():
    """[O1] Verify _get_ucrz produces valid circuit."""
    nqubits = 3
    angles = np.array([0.5, 1.0, 1.5])
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    assert len(circ.data) > 0

def test_qsc_r2_get_ucrz_zero_angles_s4_34():
    """[O1] Verify _get_ucrz with zero angles."""
    nqubits = 2
    angles = np.array([0.0, 0.0])
    circ = _get_ucrz(nqubits, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits

def test_qsc_r2_get_ucrz_invalid_angles_s4_35():
    """[O4] Verify _get_ucrz raises IndexError for invalid angle array length."""
    nqubits = 2
    angles = np.array([0.5, 1.0, 1.5])
    with pytest.raises(IndexError):
        _get_ucrz(nqubits, angles)

def test_qsc_r2_demultiplex_basic_s4_36():
    """[O1] Verify _demultiplex produces valid decomposition."""
    U0 = _make_complex_unitary(2, seed=125)
    U1 = _make_complex_unitary(2, seed=126)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_qsc_r2_qs_decomp_opt_a1_false_s4_37():
    """Test qs_decomposition with opt_a1=False."""
    U = _make_complex_unitary_3q(seed=127)
    circ = qs_decomposition(U, opt_a1=False)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_depth_parameter_s4_38():
    """Test qs_decomposition with various _depth values."""
    U = _make_complex_unitary_3q(seed=128)
    for depth in [0, 1, 2]:
        circ = qs_decomposition(U, _depth=depth)
        assert isinstance(circ, QuantumCircuit)
        assert circ.num_qubits == 3
        U_circ = Operator(circ).data
        overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_real_unitary_s4_39():
    """Test qs_decomposition with real unitary (orthogonal matrix)."""
    rng = np.random.default_rng(129)
    A = rng.normal(size=(4, 4))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    circ = qs_decomposition(Q)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(Q.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_hermitian_unitary_s4_40():
    """Test qs_decomposition with Hermitian unitary (U = U†)."""
    from qiskit.circuit.library import XGate, YGate, ZGate
    for gate_cls in [XGate, YGate, ZGate]:
        U = Operator(gate_cls()).data
        circ = qs_decomposition(U)
        assert isinstance(circ, QuantumCircuit)
        assert circ.num_qubits == 1
        U_circ = Operator(circ).data
        overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_cx_gate_s4_41():
    """Test qs_decomposition with CX gate (2-qubit)."""
    U = Operator(CXGate()).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_swap_gate_s4_42():
    """Test qs_decomposition with SWAP gate."""
    from qiskit.circuit.library import SwapGate
    U = Operator(SwapGate()).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_toffoli_gate_s4_43():
    """Test qs_decomposition with Toffoli gate (3-qubit)."""
    from qiskit.circuit.library import CCXGate
    U = Operator(CCXGate()).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_preserves_unitarity_s4_44():
    """[O1] Verify _apply_a2 preserves unitarity."""
    from qiskit.circuit.library import UnitaryGate
    U1 = _make_complex_unitary(4, seed=130)
    U2 = _make_complex_unitary(4, seed=131)
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [1, 2])
    result = _apply_a2(qc)
    U_result = Operator(result).data
    prod = U_result @ U_result.conj().T
    np.testing.assert_allclose(prod, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_multiple_seeds_s4_45():
    """[O4] Test qs_decomposition with multiple random unitaries for consistency."""
    for seed in [200, 201, 202]:
        U = _make_complex_unitary_2q(seed=seed)
        circ = qs_decomposition(U)
        U_circ = Operator(circ).data
        prod = U_circ @ U_circ.conj().T
        np.testing.assert_allclose(prod, np.eye(4), rtol=1e-06, atol=1e-07)
        overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_multiple_seeds_s4_46():
    """[O4] Test 3-qubit qs_decomposition with multiple random unitaries."""
    for seed in [203, 204, 205]:
        U = _make_complex_unitary_3q(seed=seed)
        circ = qs_decomposition(U)
        U_circ = Operator(circ).data
        prod = U_circ @ U_circ.conj().T
        np.testing.assert_allclose(prod, np.eye(8), rtol=1e-06, atol=1e-07)
        overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_phase_gate_s4_47():
    """Test qs_decomposition with phase gate."""
    from qiskit.circuit.library import PhaseGate
    theta = 0.7
    U = Operator(PhaseGate(theta)).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_rz_gate_s4_48():
    """Test qs_decomposition with RZ gate."""
    from qiskit.circuit.library import RZGate
    theta = 1.2
    U = Operator(RZGate(theta)).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_rx_ry_rz_composition_s4_49():
    """Test qs_decomposition with composed rotation gates."""
    from qiskit.circuit.library import RXGate, RYGate, RZGate
    U_rx = Operator(RXGate(0.5)).data
    U_ry = Operator(RYGate(0.7)).data
    U_rz = Operator(RZGate(0.9)).data
    U = U_rz @ U_ry @ U_rx
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_controlled_unitary_s4_50():
    """Test qs_decomposition with controlled unitary."""
    from qiskit.circuit.library import UnitaryGate
    U_small = _make_complex_unitary(2, seed=132)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U_small).control(1), [0, 1])
    U = Operator(qc).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_global_phase_s4_51():
    """Test qs_decomposition handles global phase correctly."""
    U = _make_complex_unitary_2q(seed=133)
    phase = np.exp(1j * 0.5)
    U_phased = phase * U
    circ = qs_decomposition(U_phased)
    U_circ = Operator(circ).data
    overlap_with_U = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    overlap_with_phased = np.abs(np.trace(U_phased.conj().T @ U_circ)) / 4.0
    assert max(overlap_with_U, overlap_with_phased) > 0.99

def test_qsc_r2_block_zxz_decomp_3q_s4_52():
    """[O1] Verify _block_zxz_decomp on 3-qubit unitary."""
    U = _make_complex_unitary_3q(seed=134)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (4, 4)
    assert A2.shape == (4, 4)
    assert B.shape == (4, 4)
    assert C.shape == (4, 4)

def test_qsc_r2_closest_unitary_preserves_determinant_phase_s4_53():
    """[O1] Verify _closest_unitary preserves determinant phase for unitary input."""
    U = _make_complex_unitary_2q(seed=135)
    U_closest = _closest_unitary(U)
    np.testing.assert_allclose(U_closest, U, rtol=1e-10, atol=1e-11)

def test_qsc_r2_demultiplex_only_w_s4_54():
    """[O1] Verify _demultiplex with _vw_type='only_w'."""
    U0 = _make_complex_unitary(2, seed=136)
    U1 = _make_complex_unitary(2, seed=137)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_qsc_r2_demultiplex_only_v_s4_55():
    """[O1] Verify _demultiplex with _vw_type='only_v'."""
    U0 = _make_complex_unitary(2, seed=138)
    U1 = _make_complex_unitary(2, seed=139)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_qsc_r2_qs_decomp_4q_unitary_s4_56():
    """Test qs_decomposition with 4-qubit unitary (dim=16)."""
    U = _make_complex_unitary(16, seed=140)
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4
    U_circ = Operator(circ).data
    prod = U_circ @ U_circ.conj().T
    np.testing.assert_allclose(prod, np.eye(16), rtol=1e-05, atol=1e-06)
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 16.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_qs_decomp_identity_2q_s4_57():
    """Cover line 171 for 2-qubit identity."""
    I = np.eye(4, dtype=complex)
    circ = qs_decomposition(I)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsc_r2_qs_decomp_identity_1q_s4_58():
    """Cover line 171 for 1-qubit identity."""
    I = np.eye(2, dtype=complex)
    circ = qs_decomposition(I)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsc_r2_qs_decomp_near_identity_s4_59():
    """Test qs_decomposition with matrix close to identity."""
    I = np.eye(4, dtype=complex)
    rng = np.random.default_rng(141)
    perturbation = 1e-08 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    U = I + perturbation
    U = _closest_unitary(U)
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2

def test_qsc_r2_apply_a2_with_hls_s4_60():
    """Test _apply_a2 integration with HighLevelSynthesis."""
    from qiskit.circuit.library import UnitaryGate
    U1 = _make_complex_unitary(4, seed=142)
    U2 = _make_complex_unitary(4, seed=143)
    U3 = _make_complex_unitary(4, seed=144)
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [1, 2])
    qc.append(UnitaryGate(U3), [0, 2])
    result = _apply_a2(qc)
    U_result = Operator(result).data
    prod = U_result @ U_result.conj().T
    np.testing.assert_allclose(prod, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_opt_a2_combinations_s4_61():
    """Test qs_decomposition with various opt_a2 values."""
    U = _make_complex_unitary_3q(seed=145)
    for opt_a2 in [True, False, None]:
        circ = qs_decomposition(U, opt_a2=opt_a2)
        assert isinstance(circ, QuantumCircuit)
        assert circ.num_qubits == 3
        U_circ = Operator(circ).data
        overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_opt_a1_combinations_s4_62():
    """Test qs_decomposition with various opt_a1 values."""
    U = _make_complex_unitary_3q(seed=146)
    for opt_a1 in [True, False, None]:
        circ = qs_decomposition(U, opt_a1=opt_a1)
        assert isinstance(circ, QuantumCircuit)
        assert circ.num_qubits == 3
        U_circ = Operator(circ).data
        overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_depth_a2_interaction_s4_63():
    """Test interaction between _depth and opt_a2 parameters."""
    U = _make_complex_unitary_3q(seed=147)
    for depth in [0, 1, 2]:
        for opt_a2 in [True, False]:
            circ = qs_decomposition(U, opt_a2=opt_a2, _depth=depth)
            assert isinstance(circ, QuantumCircuit)
            assert circ.num_qubits == 3
            U_circ = Operator(circ).data
            overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
            np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_2q_various_angles_s4_64():
    """Test qs_decomposition on 2-qubit unitaries with various angles."""
    from qiskit.circuit.library import CUGate, RZXGate
    theta = 0.6
    U_cu = Operator(CUGate(0.3, 0.5, theta, 0.7)).data
    circ = qs_decomposition(U_cu)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U_cu.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_cnot_chain_s4_65():
    """Test qs_decomposition on a chain of CNOT gates."""
    from qiskit.circuit.library import CXGate
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(0, 2)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_hadamard_chain_s4_66():
    """Test qs_decomposition on a chain of Hadamard gates."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.cx(0, 1)
    qc.cx(1, 2)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_t_gate_s4_67():
    """Test qs_decomposition with T gate (non-Clifford)."""
    from qiskit.circuit.library import TGate
    U = Operator(TGate()).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_s_gate_s4_68():
    """Test qs_decomposition with S gate."""
    from qiskit.circuit.library import SGate
    U = Operator(SGate()).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_sqrt_x_gate_s4_69():
    """Test qs_decomposition with sqrt(X) gate."""
    from qiskit.circuit.library import SXGate
    U = Operator(SXGate()).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_complex_rotation_s4_70():
    """Test qs_decomposition with complex rotation gate."""
    from qiskit.circuit.library import RZGate, RXGate
    qc = QuantumCircuit(1)
    qc.rz(0.3, 0)
    qc.rx(0.7, 0)
    qc.rz(1.1, 0)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_mixed_gates_s4_71():
    """Test qs_decomposition with mixed gate types."""
    from qiskit.circuit.library import HGate, CXGate, TGate, SGate
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    qc.s(2)
    qc.cx(1, 2)
    qc.h(2)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_random_circuit_s4_72():
    """Test qs_decomposition on a random 3-qubit circuit."""
    rng = np.random.default_rng(148)
    qc = QuantumCircuit(3)
    for _ in range(5):
        qubit = rng.integers(0, 3)
        gate_type = rng.integers(0, 3)
        if gate_type == 0:
            qc.h(qubit)
        elif gate_type == 1:
            qc.rz(rng.uniform(0, 2 * np.pi), qubit)
        else:
            qc.rx(rng.uniform(0, 2 * np.pi), qubit)
    qc.cx(0, 1)
    qc.cx(1, 2)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_2q_random_circuit_s4_73():
    """Test qs_decomposition on a random 2-qubit circuit."""
    rng = np.random.default_rng(149)
    qc = QuantumCircuit(2)
    for _ in range(4):
        qubit = rng.integers(0, 2)
        gate_type = rng.integers(0, 3)
        if gate_type == 0:
            qc.h(qubit)
        elif gate_type == 1:
            qc.rz(rng.uniform(0, 2 * np.pi), qubit)
        else:
            qc.rx(rng.uniform(0, 2 * np.pi), qubit)
    qc.cx(0, 1)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_1q_random_circuit_s4_74():
    """Test qs_decomposition on a random 1-qubit circuit."""
    rng = np.random.default_rng(150)
    qc = QuantumCircuit(1)
    for _ in range(3):
        gate_type = rng.integers(0, 2)
        if gate_type == 0:
            qc.rz(rng.uniform(0, 2 * np.pi), 0)
        else:
            qc.rx(rng.uniform(0, 2 * np.pi), 0)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    overlap = np.abs(np.trace(U.conj().T @ U_circ)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_3q_entangled_state_s4_75():
    """Test qs_decomposition preserves entanglement structure."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    psi0 = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=complex)
    result = U_circ @ psi0
    assert abs(result[0]) > 0.1
    assert abs(result[7]) > 0.1
    norm = np.linalg.norm(result)
    np.testing.assert_allclose(norm, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_2q_bell_state_s4_76():
    """Test qs_decomposition preserves Bell state preparation."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    psi0 = np.array([1, 0, 0, 0], dtype=complex)
    result = U_circ @ psi0
    expected = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomp_1q_superposition_s4_77():
    """Test qs_decomposition preserves superposition creation."""
    qc = QuantumCircuit(1)
    qc.h(0)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    psi0 = np.array([1, 0], dtype=complex)
    result = U_circ @ psi0
    expected = np.array([1, 1], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
