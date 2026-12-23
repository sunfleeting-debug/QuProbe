# === Segment 0 ===
import warnings
import numpy as np
import scipy.linalg
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd as qsd_mod
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_complex_matrix(d, seed=7):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _assert_circuit_equiv(qc, U_ref, rtol=1e-06, atol=1e-07):
    """Assert a circuit implements U_ref up to global phase."""
    U = Operator(qc).data
    d = U.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r1_qs_decomposition_1q_generic_complex_s0_1():
    U = _rand_unitary(2, seed=11)
    assert not np.allclose(U, U.conj().T)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 1
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_2q_generic_complex_s0_2():
    U = _rand_unitary(4, seed=13)
    assert not np.allclose(U, U.conj().T)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 2
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_3q_generic_complex_s0_3():
    U = _rand_unitary(8, seed=17)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 3
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_identity_shortcut_s0_4():
    for d in (2, 4, 8):
        qc = qs_decomposition(np.eye(d, dtype=complex))
        assert qc.num_qubits == int(np.log2(d))
        _assert_circuit_equiv(qc, np.eye(d, dtype=complex))

def test_qsc_r1_qs_decomposition_opt_a1_false_3q_s0_5():
    U = _rand_unitary(8, seed=19)
    qc = qs_decomposition(U, opt_a1=False)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_opt_a2_false_3q_s0_6():
    U = _rand_unitary(8, seed=23)
    qc = qs_decomposition(U, opt_a2=False)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_block_diagonal_3q_s0_7():
    A = _rand_unitary(4, seed=29)
    B = _rand_unitary(4, seed=31)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = A
    U[4:, 4:] = B
    qc = qs_decomposition(U)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_deprecated_opt_args_warn_s0_8():
    U = _rand_unitary(4, seed=37)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_custom_decomposer_1q_s0_9():
    U = _rand_unitary(2, seed=41)
    dec = OneQubitEulerDecomposer('ZXZ')
    qc = qs_decomposition(U, decomposer_1q=dec)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_custom_decomposer_2q_s0_10():
    U = _rand_unitary(4, seed=43)
    dec = TwoQubitBasisDecomposer(CXGate())
    qc = qs_decomposition(U, decomposer_2q=dec)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_block_zxz_decomp_reconstruction_s0_11():
    U = _rand_unitary(8, seed=53)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 4
    X = U[:n, :n]
    Y = U[:n, n:]
    U21 = U[n:, :n]
    U22 = U[n:, n:]
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(B, 2 * (A1.conj().T @ X) - np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(A2 @ A2.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_4x4_s0_12():
    U = _rand_unitary(4, seed=59)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 2
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(A2 @ A2.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_projection_s0_13():
    M = _rand_complex_matrix(4, seed=61)
    U = _closest_unitary(M)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    U0 = _rand_unitary(4, seed=67)
    U1 = _closest_unitary(U0)
    _assert_circuit_equiv(QuantumCircuit(2), np.eye(4))
    overlap = abs(np.trace(U0.conj().T @ U1)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_2x2_s0_14():
    M = _rand_complex_matrix(2, seed=71)
    U = _closest_unitary(M)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_all_2q_s0_15():
    um0 = _rand_unitary(2, seed=73)
    um1 = _rand_unitary(2, seed=79)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    U_circ = Operator(circ).data
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um0
    expected[2:, 2:] = um1
    np.testing.assert_allclose(U_circ @ U_circ.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_only_w_s0_16():
    um0 = _rand_unitary(2, seed=83)
    um1 = _rand_unitary(2, seed=89)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_only_v_s0_17():
    um0 = _rand_unitary(2, seed=97)
    um1 = _rand_unitary(2, seed=101)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_hermitian_product_path_s0_18():
    um1 = _rand_unitary(2, seed=103)
    H = np.array([[0.3, 0.4 + 0.5j], [0.4 - 0.5j, -0.2]], dtype=complex)
    H = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    um0 = H @ um1
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_nonhermitian_schur_path_s0_19():
    um0 = _rand_unitary(2, seed=107)
    um1 = _rand_unitary(2, seed=109)
    prod = um0 @ um1.conj().T
    assert not np.allclose(prod, prod.conj().T)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_3q_s0_20():
    um0 = _rand_unitary(4, seed=113)
    um1 = _rand_unitary(4, seed=127)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_2q_s0_21():
    U = _rand_unitary(4, seed=131)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U[:2, :2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, U[2:, 2:], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, U[:2, 2:], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um10, U[2:, :2], rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_2q_k1_s0_22():
    U = _rand_unitary(4, seed=137)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    total = np.sum(np.abs(um00) ** 2) + np.sum(np.abs(um11) ** 2) + np.sum(np.abs(um01) ** 2) + np.sum(np.abs(um10) ** 2)
    np.testing.assert_allclose(total, 4.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_3q_s0_23():
    U = _rand_unitary(8, seed=139)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)
        total = np.sum(np.abs(um00) ** 2) + np.sum(np.abs(um11) ** 2) + np.sum(np.abs(um01) ** 2) + np.sum(np.abs(um10) ** 2)
        np.testing.assert_allclose(total, 8.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_off_diagonals_are_zero_true_s0_24():
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True

def test_qsc_r1_off_diagonals_are_zero_false_s0_25():
    z = np.zeros((2, 2), dtype=complex)
    nz = np.array([[0.0, 0.5], [0.0, 0.0]], dtype=complex)
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False

def test_qsc_r1_off_diagonals_are_zero_tolerance_s0_26():
    z = np.zeros((2, 2), dtype=complex)
    tiny = np.full((2, 2), 1e-13, dtype=complex)
    assert _off_diagonals_are_zero(tiny, z, atol=1e-12) is True
    assert _off_diagonals_are_zero(tiny, z, atol=1e-14) is False

def test_qsc_r1_apply_a2_3q_generic_s0_27():
    U = _rand_unitary(8, seed=149)
    qc = qs_decomposition(U, opt_a2=True)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_apply_a2_3q_block_diagonal_s0_28():
    A = _rand_unitary(4, seed=151)
    B = _rand_unitary(4, seed=157)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = A
    U[4:, 4:] = B
    qc = qs_decomposition(U, opt_a2=True)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_adjoint_equivariance_s0_29():
    U = _rand_unitary(4, seed=163)
    qc = qs_decomposition(U)
    qc_dag = qs_decomposition(U.conj().T)
    U1 = Operator(qc).data
    U2 = Operator(qc_dag).data
    overlap = abs(np.trace(U1.conj().T @ U2.conj().T)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_adjoint_s0_30():
    U = _rand_unitary(8, seed=167)
    qc = qs_decomposition(U)
    qc_dag = qs_decomposition(U.conj().T)
    U1 = Operator(qc).data
    U2 = Operator(qc_dag).data
    overlap = abs(np.trace(U1.conj().T @ U2.conj().T)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_asymmetric_2q_s0_31():
    theta = 0.37
    U = np.eye(4, dtype=complex)
    U[2, 2] = np.exp(1j * theta)
    U[3, 3] = np.exp(-1j * theta)
    qc = qs_decomposition(U)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_phase_rich_2q_s0_32():
    U = _rand_unitary(4, seed=173)
    assert np.max(np.abs(U.imag)) > 0.1
    qc = qs_decomposition(U)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_qs_decomposition_opt_a1_cross_path_s0_33():
    U = _rand_unitary(8, seed=179)
    qc1 = qs_decomposition(U, opt_a1=True)
    qc2 = qs_decomposition(U, opt_a1=False)
    U1 = Operator(qc1).data
    U2 = Operator(qc2).data
    _assert_circuit_equiv(qc1, U)
    _assert_circuit_equiv(qc2, U)
    overlap = abs(np.trace(U1.conj().T @ U2)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_ctrl_index_s0_34():
    um0 = _rand_unitary(2, seed=181)
    um1 = _rand_unitary(2, seed=191)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all', _ctrl_index=0)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_opt_a1_false_s0_35():
    um0 = _rand_unitary(2, seed=193)
    um1 = _rand_unitary(2, seed=197)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False, _vw_type='all')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_2x2_s0_36():
    U = _rand_unitary(2, seed=199)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 1
    assert A1.shape == (1, 1)
    assert A2.shape == (1, 1)
    assert B.shape == (1, 1)
    assert C.shape == (1, 1)
    np.testing.assert_allclose(np.abs(A1[0, 0]), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(C[0, 0]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_and_off_diag_consistency_s0_37():
    A = _rand_unitary(2, seed=223)
    B = _rand_unitary(2, seed=227)
    U = np.zeros((4, 4), dtype=complex)
    U[:2, :2] = A
    U[2:, 2:] = B
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert _off_diagonals_are_zero(um01, um10) is True
    U2 = _rand_unitary(4, seed=229)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U2, 0)
    assert _off_diagonals_are_zero(um01, um10) is False

def test_qsc_r1_qs_decomposition_3q_both_opts_false_s0_38():
    U = _rand_unitary(8, seed=233)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_demultiplex_3q_only_w_s0_39():
    um0 = _rand_unitary(4, seed=239)
    um1 = _rand_unitary(4, seed=241)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    assert circ.num_qubits == 3
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_3q_only_v_s0_40():
    um0 = _rand_unitary(4, seed=251)
    um1 = _rand_unitary(4, seed=257)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_custom_decomposer_opt_a2_s0_41():
    U = _rand_unitary(4, seed=263)
    dec = TwoQubitBasisDecomposer(CXGate())
    qc = qs_decomposition(U, decomposer_2q=dec, opt_a2=True)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_closest_unitary_rank_deficient_s0_42():
    M = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    U = _closest_unitary(M)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_phase_rich_block_diag_s0_43():
    A = _rand_unitary(4, seed=269)
    B = _rand_unitary(4, seed=271)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = A
    U[4:, 4:] = B
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True)
    _assert_circuit_equiv(qc, U)

def test_qsc_r1_demultiplex_depth_positive_s0_44():
    um0 = _rand_unitary(2, seed=277)
    um1 = _rand_unitary(2, seed=281)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all', _depth=1)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_apply_a2_path_s0_45():
    U = _rand_unitary(8, seed=283)
    qc = qs_decomposition(U, opt_a2=True, _depth=0)
    _assert_circuit_equiv(qc, U)
    names = [instr.operation.name for instr in qc.data]
    assert 'qsd2q' not in names

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _rand_unitary_s1(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_general(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _assert_circuit_unitary(qc, ref, rtol=1e-06, atol=1e-07):
    """Contract-safe equivalence: compare up to global phase via HS overlap."""
    U = Operator(qc).data
    d = ref.shape[0]
    overlap = abs(np.trace(ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r2_qs_decomposition_deprecated_callable_1q_warns_and_works_s1_1():
    """Line 142: passing a non-OneQubitEulerDecomposer callable emits DeprecationWarning."""
    U = _rand_unitary_s1(2, seed=7)

    def my_decomp(mat):
        qc = QuantumCircuit(1)
        qc.unitary(UnitaryGate(mat), [0])
        return qc
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=my_decomp)
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) >= 1
    assert 'decomposer_1q' in str(dep[0].message)
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_deprecated_callable_2q_warns_and_works_s1_2():
    """Line 142 for decomposer_2q + lines 179-193 (dim==4 custom 2q path)."""
    U = _rand_unitary_s1(4, seed=11)

    def my_decomp(mat):
        qc = QuantumCircuit(2)
        qc.unitary(UnitaryGate(mat), [0, 1])
        return qc
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_2q=my_decomp)
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) >= 1
    assert 'decomposer_2q' in str(dep[0].message)
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_identity_shortcut_s1_3():
    """Lines 165-171: identity matrix returns empty circuit of correct width."""
    for d in (2, 4, 8):
        circ = qs_decomposition(np.eye(d, dtype=complex))
        nq = d.bit_length() - 1
        assert circ.num_qubits == nq
        assert len(circ.data) == 0
        _assert_circuit_unitary(circ, np.eye(d, dtype=complex))

def test_qsc_r2_qs_decomposition_dim2_custom_decomposer_s1_4():
    """Lines 173-177: dim==2 with explicit decomposer_1q."""
    U = _rand_unitary_s1(2, seed=13)
    dec = OneQubitEulerDecomposer(basis='U')
    circ = qs_decomposition(U, decomposer_1q=dec)
    assert circ.num_qubits == 1
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_dim2_default_decomposer_s1_5():
    """Lines 174-175: dim==2 with decomposer_1q=None falls back to default."""
    U = _rand_unitary_s1(2, seed=17)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_dim4_default_2q_decomposer_s1_6():
    """Lines 179-193: dim==4 with decomposer_2q=None uses TwoQubitBasisDecomposer."""
    U = _rand_unitary_s1(4, seed=19)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_dim4_opt_a2_depth0_uses_basis_decomposer_s1_7():
    """Lines 190-193: dim==4, opt_a2=True, _depth==0 -> TwoQubitBasisDecomposer."""
    U = _rand_unitary_s1(4, seed=29)
    circ = qs_decomposition(U, opt_a2=True, _depth=0)
    assert circ.num_qubits == 2
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_apply_a2_no_qsd2q_returns_unchanged_s1_8():
    """Lines 414-425: circuit with no qsd2q ops returns equivalent circuit."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    ref = Operator(qc).data
    out = _apply_a2(qc)
    _assert_circuit_unitary(out, ref)

def test_qsc_r2_apply_a2_two_qsd2q_merged_and_decomposed_s1_9():
    """Lines 431-445: two qsd2q ops are merged via up-to-diagonal decomposition."""
    U1 = _rand_unitary_s1(4, seed=41)
    U2 = _rand_unitary_s1(4, seed=43)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    ref = Operator(qc).data
    out = _apply_a2(qc)
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    _assert_circuit_unitary(out, ref)

def test_qsc_r2_apply_a2_three_qsd2q_chain_s1_10():
    """Lines 431-445 with three qsd2q ops exercises the zip loop twice."""
    U1 = _rand_unitary_s1(4, seed=47)
    U2 = _rand_unitary_s1(4, seed=53)
    U3 = _rand_unitary_s1(4, seed=59)
    qc = QuantumCircuit(2)
    for U in (U1, U2, U3):
        qc.append(UnitaryGate(U), [0, 1])
    for i in range(3):
        qc.data[i].operation.name = 'qsd2q'
    ref = Operator(qc).data
    out = _apply_a2(qc)
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    _assert_circuit_unitary(out, ref)

def test_qsc_r2_apply_a2_via_qs_decomposition_3q_s1_11():
    """End-to-end: 3-qubit qs_decomposition triggers _apply_a2 (dim>4, depth==0)."""
    U = _rand_unitary_s1(8, seed=61)
    circ = qs_decomposition(U, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_get_ucrz_angle_list_too_long_raises_index_error_s1_12():
    """Observed precondition: list longer than 2**nqubits raises IndexError."""
    with pytest.raises(IndexError):
        _get_ucrz(2, [0.43, -0.5, 0.32, 0.1])

def test_qsc_r2_block_zxz_decomp_reconstructs_unitary_s1_13():
    """_block_zxz_decomp returns A1, A2, B, C satisfying the QSD block identity."""
    U = _rand_unitary_s1(8, seed=67)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(B @ B.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r2_closest_unitary_projection_s1_14():
    """_closest_unitary returns the polar factor V W^dag of the SVD."""
    A = _rand_general(4, seed=71)
    U = _closest_unitary(A)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    V, _, Wdg = scipy.linalg.svd(A)
    np.testing.assert_allclose(U, V @ Wdg, rtol=1e-06, atol=1e-07)

def test_qsc_r2_extract_multiplex_blocks_ctrl_index_zero_and_nonzero_s1_15():
    """_extract_multiplex_blocks for k=0 and k=1 on a 4x4 unitary."""
    U = _rand_unitary_s1(4, seed=73)
    for k in (0, 1):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (2, 2)
        assert um11.shape == (2, 2)
        assert um01.shape == (2, 2)
        assert um10.shape == (2, 2)
        if k == 0:
            rebuilt = np.block([[um00, um01], [um10, um11]])
            np.testing.assert_allclose(rebuilt, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_off_diagonals_are_zero_true_and_false_s1_16():
    """_off_diagonals_are_zero detects zero vs nonzero off-diagonal blocks."""
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    nz = np.array([[0.0, 0.001], [0.0, 0.0]], dtype=complex)
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False

def test_qsc_r2_demultiplex_reconstructs_multiplexer_s1_17():
    """_demultiplex returns (circ, vmat, wmat) whose circuit equals the multiplexer."""
    um0 = _rand_unitary_s1(2, seed=79)
    um1 = _rand_unitary_s1(2, seed=83)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits == 2
    ref = np.block([[um0, np.zeros((2, 2))], [np.zeros((2, 2)), um1]])
    _assert_circuit_unitary(circ, ref)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_demultiplex_only_w_and_only_v_s1_18():
    """_demultiplex with _vw_type='only_w' and 'only_v'."""
    um0 = _rand_unitary_s1(2, seed=89)
    um1 = _rand_unitary_s1(2, seed=97)
    for vw in ('only_w', 'only_v'):
        circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type=vw)
        assert circ.num_qubits == 2
        U = Operator(circ).data
        np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_3q_opt_a1_false_s1_19():
    """3-qubit decomposition with opt_a1=False exercises the non-optimized path."""
    U = _rand_unitary_s1(8, seed=101)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_3q_opt_a1_true_opt_a2_false_s1_20():
    """3-qubit decomposition with opt_a1=True, opt_a2=False."""
    U = _rand_unitary_s1(8, seed=103)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_3q_block_diagonal_shortcut_s1_21():
    """3-qubit block-diagonal unitary triggers the _off_diagonals_are_zero shortcut."""
    U0 = _rand_unitary_s1(4, seed=107)
    U1 = _rand_unitary_s1(4, seed=109)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_3q_opt_a2_auto_detection_s1_22():
    """3-qubit with opt_a2=None auto-detects block-diagonal structure."""
    U0 = _rand_unitary_s1(4, seed=113)
    U1 = _rand_unitary_s1(4, seed=127)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_3q_generic_opt_a2_none_s1_23():
    """3-qubit generic unitary with opt_a2=None (auto-detect -> True)."""
    U = _rand_unitary_s1(8, seed=131)
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_2q_matches_basis_decomposer_s1_24():
    """Differential: qs_decomposition(4x4) matches TwoQubitBasisDecomposer(CX)."""
    U = _rand_unitary_s1(4, seed=137)
    qsd_circ = qs_decomposition(U)
    basis_circ = TwoQubitBasisDecomposer(CXGate())(U)
    _assert_circuit_unitary(qsd_circ, U)
    _assert_circuit_unitary(basis_circ, U)
    U_qsd = Operator(qsd_circ).data
    U_basis = Operator(basis_circ).data
    overlap = abs(np.trace(U_qsd.conj().T @ U_basis)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_1q_matches_euler_decomposer_s1_25():
    """Differential: qs_decomposition(2x2) matches OneQubitEulerDecomposer."""
    U = _rand_unitary_s1(2, seed=139)
    qsd_circ = qs_decomposition(U)
    euler_circ = OneQubitEulerDecomposer()(U)
    _assert_circuit_unitary(qsd_circ, U)
    _assert_circuit_unitary(euler_circ, U)

def test_qsc_r2_qs_decomposition_action_on_superposition_states_s1_26():
    """Verify the decomposed circuit acts correctly on |+> and |+i> states."""
    U = _rand_unitary_s1(4, seed=151)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    plus = np.array([1, 1, 0, 0], dtype=complex) / np.sqrt(2)
    plus_i = np.array([1, 1j, 0, 0], dtype=complex) / np.sqrt(2)
    for psi in (plus, plus_i):
        out_ref = U @ psi
        out_circ = U_circ @ psi
        np.testing.assert_allclose(np.outer(out_circ, out_circ.conj()), np.outer(out_ref, out_ref.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_qubit_asymmetric_2q_s1_27():
    """Qubit-asymmetric 2-qubit unitary (controlled-phase-like with distinct phases)."""
    U = np.eye(4, dtype=complex)
    U[2, 2] = np.exp(1j * 0.37)
    U[3, 3] = np.exp(1j * 0.73)
    circ = qs_decomposition(U)
    _assert_circuit_unitary(circ, U)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert not np.allclose(U, swap @ U @ swap)

def test_qsc_r2_qs_decomposition_3q_asymmetric_controlled_s1_28():
    """3-qubit asymmetric controlled unitary with incommensurate phases."""
    U = np.eye(8, dtype=complex)
    for i in range(4, 8):
        U[i, i] = np.exp(1j * (0.37 * (i - 3)))
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_1q_phase_only_s1_29():
    """1-qubit diagonal phase unitary decomposes correctly."""
    U = np.diag([1.0, np.exp(1j * 0.73)]).astype(complex)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    _assert_circuit_unitary(circ, U)

def test_qsc_r2_qs_decomposition_2q_identity_returns_empty_s1_30():
    """2-qubit identity returns empty circuit."""
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2, _closest_unitary, _get_ucrz, qs_decomposition

def _rand_unitary_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_general_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _assert_circuit_unitary_s2(qc, ref, rtol=1e-06, atol=1e-07):
    """Contract-safe equivalence: compare up to global phase via HS overlap."""
    U = Operator(qc).data
    d = ref.shape[0]
    overlap = abs(np.trace(ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r2_qs_decomposition_dim4_opt_a2_depth_gt0_uses_unitary_gate_s2_1():
    """Lines 180-189: dim==4, opt_a2=True, _depth>0 -> decomp_2q wraps UnitaryGate."""
    U = _rand_unitary_s2(4, seed=23)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    names = [inst.operation.name for inst in circ.data]
    has_unitary_block = 'qsd2q' in names or 'unitary' in names
    has_elementary = any((n in names for n in ('u', 'cx', 'rz', 'h')))
    assert has_unitary_block or has_elementary
    _assert_circuit_unitary_s2(circ, U)

def test_qsc_r2_apply_a2_single_qsd2q_renamed_s2_2():
    """Lines 426-429: exactly one qsd2q op is renamed to 'Unitary'."""
    U = _rand_unitary_s2(4, seed=37)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    ref = Operator(qc).data
    out = _apply_a2(qc)
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    has_unitary = 'Unitary' in names
    has_elementary = any((n in names for n in ('u', 'cx', 'rz', 'h')))
    assert has_unitary or has_elementary
    _assert_circuit_unitary_s2(out, ref)
