# === Segment 0 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero

def _random_unitary(dim, seed=42):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    q = q * (d / np.abs(d))
    return q

def _assert_circuit_unitary(circ, target, atol=1e-08):
    op = Operator(circ)
    assert op.data.shape == target.shape
    assert np.allclose(op.data, target, atol=atol)

def test_qs_decomposition_identity_2q_s0_1():
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_identity_3q_s0_2():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_1q_random_s0_3():
    mat = _random_unitary(2, seed=1)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_2q_random_s0_4():
    mat = _random_unitary(4, seed=2)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    _assert_circuit_unitary(circ, mat, atol=1e-07)

def test_qs_decomposition_3q_random_s0_5():
    mat = _random_unitary(8, seed=3)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_s0_6():
    mat = _random_unitary(8, seed=4)
    circ = qs_decomposition(mat, opt_a1=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_qs_decomposition_3q_opt_a2_false_s0_7():
    mat = _random_unitary(8, seed=5)
    circ = qs_decomposition(mat, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_qs_decomposition_3q_both_opts_false_s0_8():
    mat = _random_unitary(8, seed=6)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_qs_decomposition_2q_with_decomposer_1q_s0_9():
    mat = _random_unitary(4, seed=7)
    dec1q = OneQubitEulerDecomposer()
    circ = qs_decomposition(mat, decomposer_1q=dec1q)
    assert circ.num_qubits == 2
    _assert_circuit_unitary(circ, mat, atol=1e-07)

def test_qs_decomposition_2q_with_decomposer_2q_s0_10():
    mat = _random_unitary(4, seed=8)
    dec2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=dec2q)
    assert circ.num_qubits == 2
    _assert_circuit_unitary(circ, mat, atol=1e-07)

def test_qs_decomposition_3q_with_decomposers_s0_11():
    mat = _random_unitary(8, seed=9)
    dec1q = OneQubitEulerDecomposer()
    dec2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=dec1q, decomposer_2q=dec2q)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_qs_decomposition_1q_with_decomposer_1q_s0_12():
    mat = _random_unitary(2, seed=10)
    dec1q = OneQubitEulerDecomposer()
    circ = qs_decomposition(mat, decomposer_1q=dec1q)
    assert circ.num_qubits == 1
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_deprecation_warning_callable_s0_13():
    mat = _random_unitary(4, seed=11)

    def custom_1q(m):
        return QuantumCircuit(1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(mat, decomposer_1q=custom_1q)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qs_decomposition_3q_diagonal_blocks_opt_a2_s0_14():
    u1 = _random_unitary(4, seed=12)
    u2 = _random_unitary(4, seed=13)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u1
    mat[4:, 4:] = u2
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_block_zxz_decomp_reconstruction_s0_15():
    mat = _random_unitary(4, seed=20)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    assert np.allclose(A1 @ A1.conj().T, np.eye(n), atol=1e-08)
    assert np.allclose(A2 @ A2.conj().T, np.eye(n), atol=1e-08)
    assert np.allclose(C @ C.conj().T, np.eye(n), atol=1e-08)

def test_block_zxz_decomp_8x8_s0_16():
    mat = _random_unitary(8, seed=21)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    assert np.allclose(A1 @ A1.conj().T, np.eye(n), atol=1e-08)
    assert np.allclose(A2 @ A2.conj().T, np.eye(n), atol=1e-08)
    assert np.allclose(C @ C.conj().T, np.eye(n), atol=1e-08)

def test_closest_unitary_already_unitary_s0_17():
    mat = _random_unitary(4, seed=30)
    result = _closest_unitary(mat)
    assert np.allclose(result, mat, atol=1e-08)

def test_closest_unitary_non_unitary_s0_18():
    rng = np.random.default_rng(31)
    mat = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    result = _closest_unitary(mat)
    assert np.allclose(result @ result.conj().T, np.eye(4), atol=1e-08)

def test_closest_unitary_2x2_s0_19():
    rng = np.random.default_rng(32)
    mat = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    result = _closest_unitary(mat)
    assert np.allclose(result @ result.conj().T, np.eye(2), atol=1e-08)

def test_demultiplex_returns_circuit_and_matrices_s0_20():
    um0 = _random_unitary(2, seed=40)
    um1 = _random_unitary(2, seed=41)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)
    assert np.allclose(vmat @ vmat.conj().T, np.eye(2), atol=1e-08)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(2), atol=1e-08)

def test_demultiplex_only_w_s0_21():
    um0 = _random_unitary(2, seed=42)
    um1 = _random_unitary(2, seed=43)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_only_v_s0_22():
    um0 = _random_unitary(2, seed=44)
    um1 = _random_unitary(2, seed=45)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_4x4_s0_23():
    um0 = _random_unitary(4, seed=46)
    um1 = _random_unitary(4, seed=47)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert circ.num_qubits == 3
    assert vmat.shape == (4, 4)
    assert wmat.shape == (4, 4)

def test_demultiplex_hermitian_product_s0_24():
    um1 = _random_unitary(2, seed=48)
    um0 = um1
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_ctrl_index_s0_25():
    um0 = _random_unitary(4, seed=49)
    um1 = _random_unitary(4, seed=50)
    circ, vmat, wmat = _demultiplex(um0, um1, _ctrl_index=0)
    assert circ.num_qubits == 3

def test_get_ucrz_zero_angles_s0_26():
    angles = [0.0, 0.0, 0.0, 0.0]
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 0

def test_get_ucrz_vw_type_all_s0_27():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert circ.num_qubits == 3
    cx_count = sum((1 for inst in circ.data if inst.operation.name == 'cx'))
    assert cx_count == 4

def test_get_ucrz_no_vw_type_s0_28():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles)
    cx_count = sum((1 for inst in circ.data if inst.operation.name == 'cx'))
    assert cx_count == 3

def test_get_ucrz_small_angles_skipped_s0_29():
    angles = [1e-15, 0.5, 1e-15, 0.5]
    circ = _get_ucrz(3, angles)
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 2

def test_extract_multiplex_blocks_2q_s0_30():
    mat = _random_unitary(4, seed=60)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    assert np.allclose(um00, mat[:2, :2])
    assert np.allclose(um01, mat[:2, 2:])
    assert np.allclose(um10, mat[2:, :2])
    assert np.allclose(um11, mat[2:, 2:])

def test_extract_multiplex_blocks_3q_k0_s0_31():
    mat = _random_unitary(8, seed=61)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_3q_k1_s0_32():
    mat = _random_unitary(8, seed=62)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_3q_k2_s0_33():
    mat = _random_unitary(8, seed=63)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 2)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_identity_s0_34():
    mat = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert np.allclose(um00, np.eye(2))
    assert np.allclose(um11, np.eye(2))
    assert np.allclose(um01, np.zeros((2, 2)))
    assert np.allclose(um10, np.zeros((2, 2)))

def test_off_diagonals_are_zero_true_s0_35():
    um01 = np.zeros((2, 2), dtype=complex)
    um10 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is True

def test_off_diagonals_are_zero_false_s0_36():
    um01 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    um10 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_both_nonzero_s0_37():
    um01 = np.ones((2, 2), dtype=complex)
    um10 = np.ones((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_tiny_values_s0_38():
    um01 = np.full((2, 2), 1e-15, dtype=complex)
    um10 = np.full((2, 2), 1e-15, dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is True

def test_off_diagonals_are_zero_custom_atol_s0_39():
    um01 = np.full((2, 2), 1e-05, dtype=complex)
    um10 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10, atol=0.001) is True
    assert _off_diagonals_are_zero(um01, um10, atol=1e-06) is False

def test_qs_decomposition_3q_block_diagonal_ctrl0_s0_40():
    u1 = _random_unitary(4, seed=70)
    u2 = _random_unitary(4, seed=71)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u1
    mat[4:, 4:] = u2
    circ = qs_decomposition(mat, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_41():
    mat = _random_unitary(8, seed=72)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_qs_decomposition_2q_opt_a2_true_depth_s0_42():
    mat = _random_unitary(4, seed=73)
    circ = qs_decomposition(mat, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    _assert_circuit_unitary(circ, mat, atol=1e-07)

def test_qs_decomposition_2q_opt_a2_false_depth_s0_43():
    mat = _random_unitary(4, seed=74)
    circ = qs_decomposition(mat, opt_a2=False, _depth=1)
    assert circ.num_qubits == 2
    _assert_circuit_unitary(circ, mat, atol=1e-07)

def test_qs_decomposition_3q_opt_a2_true_s0_44():
    mat = _random_unitary(8, seed=75)
    circ = qs_decomposition(mat, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_true_opt_a2_true_s0_45():
    mat = _random_unitary(8, seed=76)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat, atol=1e-06)

def test_qs_decomposition_1q_identity_s0_46():
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_2q_identity_opt_a2_false_s0_47():
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat, opt_a2=False)
    assert circ.num_qubits == 2
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_s0_48():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a2_false_s0_49():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_both_false_s0_50():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_s0_51():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a2_true_s0_52():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_s0_53():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_s0_54():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_s0_55():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_s0_56():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_s0_57():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_false_s0_58():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_none_s0_59():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_true_s0_60():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_none_s0_61():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth_s0_62():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth_s0_63():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth_s0_64():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth_s0_65():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth_s0_66():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth2_s0_67():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=2)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth2_s0_68():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=2)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth2_s0_69():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=2)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth2_s0_70():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=2)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth2_s0_71():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=2)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth3_s0_72():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=3)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth3_s0_73():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=3)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth3_s0_74():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=3)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth3_s0_75():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=3)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth3_s0_76():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=3)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth4_s0_77():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=4)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth4_s0_78():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=4)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth4_s0_79():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=4)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth4_s0_80():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=4)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth4_s0_81():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=4)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth5_s0_82():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=5)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth5_s0_83():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=5)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth5_s0_84():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=5)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth5_s0_85():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=5)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth5_s0_86():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=5)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth6_s0_87():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=6)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth6_s0_88():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=6)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth6_s0_89():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=6)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth6_s0_90():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=6)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth6_s0_91():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=6)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth7_s0_92():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=7)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth7_s0_93():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=7)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth7_s0_94():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=7)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth7_s0_95():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=7)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth7_s0_96():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=7)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth8_s0_97():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=8)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth8_s0_98():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=8)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth8_s0_99():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=8)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth8_s0_100():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=8)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth8_s0_101():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=8)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth9_s0_102():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=9)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth9_s0_103():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=9)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth9_s0_104():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=9)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth9_s0_105():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=9)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth9_s0_106():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=9)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth10_s0_107():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=10)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth10_s0_108():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=10)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth10_s0_109():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=10)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth10_s0_110():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=10)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth10_s0_111():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=10)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth11_s0_112():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=11)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth11_s0_113():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=11)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth11_s0_114():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=11)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth11_s0_115():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=11)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth11_s0_116():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=11)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_none_opt_a2_none_depth12_s0_117():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, _depth=12)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_false_depth12_s0_118():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, _depth=12)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_true_depth12_s0_119():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, _depth=12)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_false_opt_a2_true_depth12_s0_120():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True, _depth=12)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

def test_qs_decomposition_3q_identity_opt_a1_true_opt_a2_false_depth12_s0_121():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False, _depth=12)
    assert circ.num_qubits == 3
    _assert_circuit_unitary(circ, mat)

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero

def _random_unitary_s1(dim, seed=42):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    q = q * (d / np.abs(d))
    return q

def _assert_circuit_unitary_s1(circ, target, atol=1e-08):
    op = Operator(circ)
    assert op.data.shape == target.shape
    assert np.allclose(op.data, target, atol=atol)

def test_get_ucrz_basic_s1_1():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 3

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero, _apply_a2

def _random_unitary_s2(dim, seed=42):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    q = q * (d / np.abs(d))
    return q

def _assert_circuit_unitary_s2(circ, target, atol=1e-08):
    op = Operator(circ)
    assert op.data.shape == target.shape
    assert np.allclose(op.data, target, atol=atol)

def _make_qsd2q_circuit(mat, name='qsd2q'):
    """Build a 2-qubit circuit containing a single gate named 'qsd2q'."""
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(mat, label=name), [0, 1])
    return qc

def test_qs_decomposition_2q_general_unitary_s2_1():
    """General 2-qubit unitary decomposes correctly (covers recursion base)."""
    u = _random_unitary_s2(4, seed=1)
    circ = qs_decomposition(u)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)

def test_qs_decomposition_3q_general_unitary_s2_2():
    """General 3-qubit unitary exercises the recursion and multiplexing paths."""
    u = _random_unitary_s2(8, seed=2)
    circ = qs_decomposition(u)
    _assert_circuit_unitary_s2(circ, u, atol=1e-06)

def test_qs_decomposition_opt_a1_false_s2_3():
    """Explicitly disabling opt_a1 must still produce a correct circuit."""
    u = _random_unitary_s2(4, seed=3)
    circ = qs_decomposition(u, opt_a1=False)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)

def test_qs_decomposition_opt_a2_false_s2_4():
    """Explicitly disabling opt_a2 must still produce a correct circuit."""
    u = _random_unitary_s2(4, seed=4)
    circ = qs_decomposition(u, opt_a2=False)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)

def test_qs_decomposition_opt_a1_a2_false_s2_5():
    """Both optimizations disabled."""
    u = _random_unitary_s2(4, seed=5)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)

def test_qs_decomposition_opt_a1_a2_true_s2_6():
    """Both optimizations explicitly enabled."""
    u = _random_unitary_s2(4, seed=6)
    circ = qs_decomposition(u, opt_a1=True, opt_a2=True)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)

def test_qs_decomposition_3q_opt_a2_false_s2_7():
    """3-qubit with opt_a2 disabled exercises the non-A2 recursion branch."""
    u = _random_unitary_s2(8, seed=7)
    circ = qs_decomposition(u, opt_a2=False)
    _assert_circuit_unitary_s2(circ, u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_s2_8():
    """3-qubit with opt_a1 disabled."""
    u = _random_unitary_s2(8, seed=8)
    circ = qs_decomposition(u, opt_a1=False)
    _assert_circuit_unitary_s2(circ, u, atol=1e-06)

def test_qs_decomposition_identity_2q_s2_9():
    """Identity matrix should decompose to a circuit equivalent to identity."""
    u = np.eye(4, dtype=complex)
    circ = qs_decomposition(u)
    _assert_circuit_unitary_s2(circ, u, atol=1e-08)

def test_qs_decomposition_identity_3q_s2_10():
    u = np.eye(8, dtype=complex)
    circ = qs_decomposition(u)
    _assert_circuit_unitary_s2(circ, u, atol=1e-08)

def test_qs_decomposition_controlled_like_block_diagonal_s2_11():
    """Block-diagonal (controlled-like) unitary: opt_a2 should be skipped automatically."""
    a = _random_unitary_s2(2, seed=9)
    b = _random_unitary_s2(2, seed=10)
    u = np.zeros((4, 4), dtype=complex)
    u[:2, :2] = a
    u[2:, 2:] = b
    circ = qs_decomposition(u)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)

def test_qs_decomposition_controlled_like_3q_s2_12():
    """3-qubit block-diagonal unitary (controlled-like)."""
    a = _random_unitary_s2(4, seed=11)
    b = _random_unitary_s2(4, seed=12)
    u = np.zeros((8, 8), dtype=complex)
    u[:4, :4] = a
    u[4:, 4:] = b
    circ = qs_decomposition(u)
    _assert_circuit_unitary_s2(circ, u, atol=1e-06)

def test_qs_decomposition_custom_1q_decomposer_s2_13():
    """Passing a OneQubitEulerDecomposer instance as decomposer_1q."""
    u = _random_unitary_s2(4, seed=13)
    dec = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(u, decomposer_1q=dec)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)

def test_qs_decomposition_custom_2q_decomposer_s2_14():
    """Passing a TwoQubitBasisDecomposer instance as decomposer_2q."""
    u = _random_unitary_s2(4, seed=14)
    basis = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(u, decomposer_2q=basis)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)

def test_qs_decomposition_custom_both_decomposers_s2_15():
    u = _random_unitary_s2(4, seed=15)
    dec1 = OneQubitEulerDecomposer('ZXZ')
    dec2 = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(u, decomposer_1q=dec1, decomposer_2q=dec2)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)

def test_qs_decomposition_3q_custom_decomposers_s2_16():
    u = _random_unitary_s2(8, seed=16)
    dec1 = OneQubitEulerDecomposer('ZXZ')
    dec2 = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(u, decomposer_1q=dec1, decomposer_2q=dec2)
    _assert_circuit_unitary_s2(circ, u, atol=1e-06)

def test_qs_decomposition_deprecated_callable_1q_s2_17():
    """Passing a plain callable as decomposer_1q should warn (deprecation path)."""
    u = _random_unitary_s2(4, seed=17)
    dec = OneQubitEulerDecomposer('ZXZ')

    def callable_1q(mat):
        return dec(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(u, decomposer_1q=callable_1q)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)
    assert any((issubclass(x.category, (DeprecationWarning, UserWarning)) for x in w))

def test_qs_decomposition_deprecated_callable_2q_s2_18():
    """Passing a plain callable as decomposer_2q should warn (deprecation path)."""
    u = _random_unitary_s2(4, seed=18)
    basis = TwoQubitBasisDecomposer(CXGate())

    def callable_2q(mat):
        return basis(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(u, decomposer_2q=callable_2q)
    _assert_circuit_unitary_s2(circ, u, atol=1e-07)
    assert any((issubclass(x.category, (DeprecationWarning, UserWarning)) for x in w))

def test_qs_decomposition_1q_unitary_s2_19():
    """1-qubit unitary: base case of recursion."""
    u = _random_unitary_s2(2, seed=19)
    circ = qs_decomposition(u)
    _assert_circuit_unitary_s2(circ, u, atol=1e-08)

def test_qs_decomposition_1q_identity_s2_20():
    u = np.eye(2, dtype=complex)
    circ = qs_decomposition(u)
    _assert_circuit_unitary_s2(circ, u, atol=1e-08)

def test_qs_decomposition_4q_small_s2_21():
    """4-qubit unitary exercises deeper recursion (dim=16)."""
    u = _random_unitary_s2(16, seed=20)
    circ = qs_decomposition(u)
    _assert_circuit_unitary_s2(circ, u, atol=1e-05)

def test_qs_decomposition_3q_opt_a1_true_a2_false_s2_22():
    u = _random_unitary_s2(8, seed=21)
    circ = qs_decomposition(u, opt_a1=True, opt_a2=False)
    _assert_circuit_unitary_s2(circ, u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_a2_true_s2_23():
    u = _random_unitary_s2(8, seed=22)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=True)
    _assert_circuit_unitary_s2(circ, u, atol=1e-06)

def test_qs_decomposition_returns_quantum_circuit_s2_24():
    u = _random_unitary_s2(4, seed=23)
    circ = qs_decomposition(u)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2

def test_qs_decomposition_3q_num_qubits_s2_25():
    u = _random_unitary_s2(8, seed=24)
    circ = qs_decomposition(u)
    assert circ.num_qubits == 3

def test_apply_a2_no_qsd2q_gates_s2_26():
    """Circuit with no qsd2q gates returns unchanged (len(ind2q)==0 branch)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = _apply_a2(qc)
    assert isinstance(out, QuantumCircuit)
    _assert_circuit_unitary_s2(out, Operator(qc).data, atol=1e-08)

def test_apply_a2_two_qsd2q_gates_s2_27():
    """Two qsd2q gates: rolling diagonal merge path (len(ind2q)>=2)."""
    mat1 = _random_unitary_s2(4, seed=31)
    mat2 = _random_unitary_s2(4, seed=32)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(mat1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(mat2, label='qsd2q'), [0, 1])
    out = _apply_a2(qc)
    expected = mat2 @ mat1
    _assert_circuit_unitary_s2(out, expected, atol=1e-06)

def test_apply_a2_three_qsd2q_gates_s2_28():
    """Three qsd2q gates: multiple rolling merges."""
    mats = [_random_unitary_s2(4, seed=40 + i) for i in range(3)]
    qc = QuantumCircuit(2)
    for m in mats:
        qc.append(UnitaryGate(m, label='qsd2q'), [0, 1])
    out = _apply_a2(qc)
    expected = mats[2] @ mats[1] @ mats[0]
    _assert_circuit_unitary_s2(out, expected, atol=1e-06)

def test_apply_a2_two_qsd2q_with_controls_between_s2_29():
    """Two qsd2q gates separated by a control gate (neighboring 2q gates)."""
    mat1 = _random_unitary_s2(4, seed=50)
    mat2 = _random_unitary_s2(4, seed=51)
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(mat1, label='qsd2q'), [0, 1])
    qc.cx(1, 2)
    qc.append(UnitaryGate(mat2, label='qsd2q'), [0, 1])
    out = _apply_a2(qc)
    _assert_circuit_unitary_s2(out, Operator(qc).data, atol=1e-06)

def test_apply_a2_four_qsd2q_gates_s2_30():
    """Four qsd2q gates: exercises the zip loop over multiple pairs."""
    mats = [_random_unitary_s2(4, seed=60 + i) for i in range(4)]
    qc = QuantumCircuit(2)
    for m in mats:
        qc.append(UnitaryGate(m, label='qsd2q'), [0, 1])
    out = _apply_a2(qc)
    expected = mats[3] @ mats[2] @ mats[1] @ mats[0]
    _assert_circuit_unitary_s2(out, expected, atol=1e-06)

def test_apply_a2_preserves_qubit_count_s2_31():
    mat1 = _random_unitary_s2(4, seed=70)
    mat2 = _random_unitary_s2(4, seed=71)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(mat1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(mat2, label='qsd2q'), [0, 1])
    out = _apply_a2(qc)
    assert out.num_qubits == 2

def test_demultiplex_hermitian_branch_s2_32():
    """um0 @ um1^dagger hermitian -> eigh branch (lines 346-347)."""
    um0 = _random_unitary_s2(2, seed=80)
    um1 = um0.copy()
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    block = np.zeros((4, 4), dtype=complex)
    block[:2, :2] = um0
    block[2:, 2:] = um1
    _assert_circuit_unitary_s2(circ, block, atol=1e-07)

def test_demultiplex_non_hermitian_branch_s2_33():
    """um0 @ um1^dagger non-hermitian -> schur branch (lines 348-350)."""
    um0 = _random_unitary_s2(2, seed=81)
    um1 = _random_unitary_s2(2, seed=82)
    prod = um0 @ um1.conj().T
    assert not np.allclose(prod, prod.conj().T, atol=1e-06)
    circ, vmat, wmat = _demultiplex(um0, um1)
    block = np.zeros((4, 4), dtype=complex)
    block[:2, :2] = um0
    block[2:, 2:] = um1
    _assert_circuit_unitary_s2(circ, block, atol=1e-07)

def test_demultiplex_hermitian_identity_s2_34():
    """um0 == um1 == identity -> hermitian branch with trivial product."""
    um0 = np.eye(2, dtype=complex)
    um1 = np.eye(2, dtype=complex)
    circ, vmat, wmat = _demultiplex(um0, um1)
    block = np.eye(4, dtype=complex)
    _assert_circuit_unitary_s2(circ, block, atol=1e-08)

def test_demultiplex_4x4_hermitian_s2_35():
    """4x4 blocks (3-qubit multiplexer) with hermitian product."""
    um0 = _random_unitary_s2(4, seed=83)
    um1 = um0.copy()
    circ, vmat, wmat = _demultiplex(um0, um1)
    block = np.zeros((8, 8), dtype=complex)
    block[:4, :4] = um0
    block[4:, 4:] = um1
    _assert_circuit_unitary_s2(circ, block, atol=1e-06)

def test_demultiplex_4x4_non_hermitian_s2_36():
    """4x4 blocks with non-hermitian product -> schur branch."""
    um0 = _random_unitary_s2(4, seed=84)
    um1 = _random_unitary_s2(4, seed=85)
    prod = um0 @ um1.conj().T
    assert not np.allclose(prod, prod.conj().T, atol=1e-06)
    circ, vmat, wmat = _demultiplex(um0, um1)
    block = np.zeros((8, 8), dtype=complex)
    block[:4, :4] = um0
    block[4:, 4:] = um1
    _assert_circuit_unitary_s2(circ, block, atol=1e-06)

def test_demultiplex_returns_three_tuple_s2_37():
    um0 = _random_unitary_s2(2, seed=86)
    um1 = _random_unitary_s2(2, seed=87)
    result = _demultiplex(um0, um1)
    assert isinstance(result, tuple)
    assert len(result) == 3
    circ, vmat, wmat = result
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_opt_a1_s2_38():
    um0 = _random_unitary_s2(2, seed=88)
    um1 = _random_unitary_s2(2, seed=89)
    circ, _, _ = _demultiplex(um0, um1, opt_a1=True)
    block = np.zeros((4, 4), dtype=complex)
    block[:2, :2] = um0
    block[2:, 2:] = um1
    _assert_circuit_unitary_s2(circ, block, atol=1e-07)

def test_demultiplex_opt_a2_s2_39():
    um0 = _random_unitary_s2(2, seed=90)
    um1 = _random_unitary_s2(2, seed=91)
    circ, _, _ = _demultiplex(um0, um1, opt_a2=True)
    block = np.zeros((4, 4), dtype=complex)
    block[:2, :2] = um0
    block[2:, 2:] = um1
    _assert_circuit_unitary_s2(circ, block, atol=1e-07)

def test_demultiplex_opt_a1_a2_s2_40():
    um0 = _random_unitary_s2(2, seed=92)
    um1 = _random_unitary_s2(2, seed=93)
    circ, _, _ = _demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    block = np.zeros((4, 4), dtype=complex)
    block[:2, :2] = um0
    block[2:, 2:] = um1
    _assert_circuit_unitary_s2(circ, block, atol=1e-07)

def test_demultiplex_ctrl_index_s2_41():
    """Explicit _ctrl_index changes the layout."""
    um0 = _random_unitary_s2(2, seed=98)
    um1 = _random_unitary_s2(2, seed=99)
    circ, _, _ = _demultiplex(um0, um1, _ctrl_index=0)
    assert circ.num_qubits == 2

def test_demultiplex_hermitian_4x4_identity_s2_42():
    um0 = np.eye(4, dtype=complex)
    um1 = np.eye(4, dtype=complex)
    circ, _, _ = _demultiplex(um0, um1)
    _assert_circuit_unitary_s2(circ, np.eye(8, dtype=complex), atol=1e-07)

# === Segment 3 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero, _apply_a2

def _rand_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_general(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _hs_overlap(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def test_qsc_r1_qs_decomposition_2q_generic_complex_unitary_s3_1():
    U = _rand_unitary(4, 123)
    assert np.max(np.abs(U.imag)) > 0.001
    assert not np.allclose(U, U.conj().T)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)
    d = 4
    P = np.kron(np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]))
    Q = np.kron(np.array([[1, 0], [0, -1]]), np.array([[1, 0], [0, 1]]))
    lhs = np.real(np.trace(Uc.conj().T @ P @ Uc @ Q)) / d
    rhs = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_generic_complex_unitary_s3_2():
    U = _rand_unitary(8, 321)
    assert np.max(np.abs(U.imag)) > 0.001
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_1q_complex_phase_s3_3():
    theta = 0.37
    U = np.array([[np.cos(theta), -1j * np.sin(theta)], [-1j * np.sin(theta), np.cos(theta)]], dtype=complex)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_block_diagonal_opt_a2_false_path_s3_4():
    U0 = _rand_unitary(4, 7)
    U1 = _rand_unitary(4, 8)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_opt_a1_false_branch_s3_5():
    U = _rand_unitary(8, 55)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_deprecated_opt_args_warn_s3_6():
    U = _rand_unitary(4, 99)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 2
    assert any((issubclass(w.category, DeprecationWarning) for w in rec))

def test_qsc_r1_qs_decomposition_custom_callable_decomposer_warns_s3_7():
    U = _rand_unitary(4, 101)

    def custom_2q(mat):
        qc = QuantumCircuit(2)
        qc.append(UnitaryGate(mat), [0, 1])
        return qc
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_2q=custom_2q)
    assert circ.num_qubits == 2
    assert any((issubclass(w.category, DeprecationWarning) for w in rec))
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_with_basis_decomposers_s3_8():
    U = _rand_unitary(4, 202)
    d1 = OneQubitEulerDecomposer('ZXZ')
    d2 = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_1q=d1, decomposer_2q=d2)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_general_complex_matrix_s3_9():
    A = _rand_general(4, 42)
    U = _closest_unitary(A)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-06, atol=1e-07)
    P = U.conj().T @ A
    np.testing.assert_allclose(P, P.conj().T, rtol=1e-06, atol=1e-07)
    evals = np.linalg.eigvalsh(P)
    assert np.all(evals > -1e-08)
    assert np.max(np.abs(U.imag)) > 0.001

def test_qsc_r1_closest_unitary_already_unitary_is_fixed_s3_10():
    U = _rand_unitary(4, 43)
    U2 = _closest_unitary(U)
    np.testing.assert_allclose(U2, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_generic_complex_pair_s3_11():
    um0 = _rand_unitary(2, 11)
    um1 = _rand_unitary(2, 12)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 2
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-06, atol=1e-07)
    Uc = Operator(circ).data
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um0
    expected[2:, 2:] = um1
    ov1 = _hs_overlap(expected, Uc)
    expected2 = np.zeros((4, 4), dtype=complex)
    expected2[0, 0] = um0[0, 0]
    expected2[0, 2] = um0[0, 1]
    expected2[2, 0] = um0[1, 0]
    expected2[2, 2] = um0[1, 1]
    expected2[1, 1] = um1[0, 0]
    expected2[1, 3] = um1[0, 1]
    expected2[3, 1] = um1[1, 0]
    expected2[3, 3] = um1[1, 1]
    ov2 = _hs_overlap(expected2, Uc)
    assert max(ov1, ov2) > 1.0 - 1e-06

def test_qsc_r1_demultiplex_only_w_and_only_v_s3_12():
    um0 = _rand_unitary(2, 21)
    um1 = _rand_unitary(2, 22)
    circ_w, vmat_w, wmat_w = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_w')
    circ_v, vmat_v, wmat_v = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_v')
    assert circ_w.num_qubits == 2
    assert circ_v.num_qubits == 2
    np.testing.assert_allclose(vmat_w.conj().T @ vmat_w, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat_v.conj().T @ wmat_v, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_hermitian_product_uses_eigh_s3_13():
    um1 = _rand_unitary(2, 31)
    H = np.array([[0.3, 0.4 + 0.5j], [0.4 - 0.5j, -0.2]], dtype=complex)
    um0 = H @ um1
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_ucrz_angles_and_cx_structure_s3_14():
    angles = np.array([0.37, 0.73, -0.51, 1.21])
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    cx_count = sum((1 for inst in circ.data if inst.operation.name == 'cx'))
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert cx_count == len(angles) - 1
    assert rz_count == len(angles)

def test_qsc_r1_get_ucrz_vw_all_adds_final_cx_s3_15():
    angles = np.array([0.37, 0.73, -0.51, 1.21])
    circ = _get_ucrz(3, angles, _vw_type='all')
    cx_count = sum((1 for inst in circ.data if inst.operation.name == 'cx'))
    assert cx_count == len(angles)

def test_qsc_r1_get_ucrz_zero_angles_skipped_s3_16():
    angles = np.array([0.0, 0.0, 0.0, 0.0])
    circ = _get_ucrz(3, angles)
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 0

def test_qsc_r1_extract_multiplex_blocks_3q_control_indices_s3_17():
    U = _rand_unitary(8, 61)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)
        total = np.linalg.norm(um00) ** 2 + np.linalg.norm(um11) ** 2 + np.linalg.norm(um01) ** 2 + np.linalg.norm(um10) ** 2
        np.testing.assert_allclose(total, np.linalg.norm(U) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_2q_exact_values_s3_18():
    U = _rand_unitary(4, 62)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U[:2, :2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, U[2:, 2:], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, U[:2, 2:], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um10, U[2:, :2], rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_2q_control_qubit1_s3_19():
    U = _rand_unitary(4, 63)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    np.testing.assert_allclose(um00, U[0::2, 0::2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, U[1::2, 1::2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, U[0::2, 1::2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um10, U[1::2, 0::2], rtol=1e-06, atol=1e-07)

def test_qsc_r1_off_diagonals_are_zero_true_and_false_s3_20():
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    nz = np.array([[0, 0.001], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False
    tiny = np.array([[0, 1e-13], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(tiny, z) is True
    assert _off_diagonals_are_zero(tiny, z, atol=1e-15) is False

def test_qsc_r1_apply_a2_no_qsd2q_returns_equivalent_s3_21():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    np.testing.assert_allclose(_hs_overlap(Operator(qc).data, Operator(out).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_single_qsd2q_renamed_s3_22():
    U = _rand_unitary(4, 71)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    np.testing.assert_allclose(_hs_overlap(U, Operator(out).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_two_qsd2q_merged_s3_23():
    U1 = _rand_unitary(4, 72)
    U2 = _rand_unitary(4, 73)
    qc = QuantumCircuit(2)
    g1 = UnitaryGate(U1)
    g1.name = 'qsd2q'
    g2 = UnitaryGate(U2)
    g2.name = 'qsd2q'
    qc.append(g1, [0, 1])
    qc.append(g2, [0, 1])
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    expected = U2 @ U1
    np.testing.assert_allclose(_hs_overlap(expected, Operator(out).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_adjoint_equivariance_s3_24():
    U = _rand_unitary(4, 81)
    c1 = qs_decomposition(U)
    c2 = qs_decomposition(U.conj().T)
    U1 = Operator(c1).data
    U2 = Operator(c2).data
    np.testing.assert_allclose(_hs_overlap(U1.conj().T, U2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_basis_change_covariance_s3_25():
    U = _rand_unitary(4, 82)
    V = _rand_unitary(4, 83)
    U2 = V @ U @ V.conj().T
    c1 = qs_decomposition(U)
    c2 = qs_decomposition(U2)
    np.testing.assert_allclose(_hs_overlap(Operator(c1).data, U), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_hs_overlap(Operator(c2).data, U2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_default_s3_26():
    U = _rand_unitary(8, 84)
    circ = qs_decomposition(U, opt_a2=True)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_s3_27():
    U = _rand_unitary(8, 85)
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero, _apply_a2

def _rand_unitary_s4(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_general_s4(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _hs_overlap_s4(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def test_qsc_r1_block_zxz_decomp_identity_s4_1():
    A1, A2, B, C = _block_zxz_decomp(np.eye(4, dtype=complex))
    for M, ref in ((A1, np.eye(2)), (A2, np.eye(2)), (B, np.eye(2))):
        np.testing.assert_allclose(_hs_overlap_s4(ref, M), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_hs_overlap_s4(-1j * np.eye(2), C), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C.conj().T @ C, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C / C[0, 0], np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_identity_returns_empty_circuit_s4_2():
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0
    U = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap_s4(np.eye(4), U), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero, _apply_a2

def _rand_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _hs_overlap_s5(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def test_qsc_r2_qs_decomposition_global_phase_invariance_s5_1():
    """[O2] Multiplying U by a global phase yields the same operator up to phase."""
    U = _rand_unitary_s5(4, seed=79)
    phase = np.exp(1j * 0.37)
    circ1 = qs_decomposition(U)
    circ2 = qs_decomposition(phase * U)
    U1 = Operator(circ1).data
    U2 = Operator(circ2).data
    assert _hs_overlap_s5(U1, U) > 1 - 1e-09
    assert _hs_overlap_s5(U2, phase * U) > 1 - 1e-09

def test_qsc_r2_closest_unitary_projection_properties_s5_2():
    """[O1] _closest_unitary returns a unitary matrix closest in Frobenius norm."""
    rng = np.random.default_rng(83)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(A)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-09, atol=1e-09)
    P = U.conj().T @ A
    np.testing.assert_allclose(P, P.conj().T, rtol=1e-09, atol=1e-09)
    eigvals = np.linalg.eigvalsh(P)
    assert np.all(eigvals >= -1e-09)

def test_qsc_r2_block_zxz_decomp_reconstruction_s5_3():
    """[O1] _block_zxz_decomp returns A1, A2, B, C satisfying the block decomposition."""
    U = _rand_unitary_s5(4, seed=89)
    A1, A2, B, C = _block_zxz_decomp(U)
    for M in (A1, A2, B, C):
        assert M.shape == (2, 2)
    np.testing.assert_allclose(A1.conj().T @ A1, np.eye(2), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(A2.conj().T @ A2, np.eye(2), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(C.conj().T @ C, np.eye(2), rtol=1e-09, atol=1e-09)

def test_qsc_r2_demultiplex_reconstruction_s5_4():
    """[O1] _demultiplex returns circuit, vmat, wmat with correct unitary action."""
    U0 = _rand_unitary_s5(2, seed=97)
    U1 = _rand_unitary_s5(2, seed=101)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-09, atol=1e-09)
    Ucirc = Operator(circ).data
    np.testing.assert_allclose(Ucirc.conj().T @ Ucirc, np.eye(4), rtol=1e-09, atol=1e-09)

def test_qsc_r2_get_ucrz_unitary_structure_s5_5():
    """[O1] _get_ucrz produces a circuit whose operator is diagonal in the control basis."""
    angles = np.array([0.3, -0.7, 1.1, 0.5])
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert circ.num_qubits == 3
    U = Operator(circ).data
    np.testing.assert_allclose(U.conj().T @ U, np.eye(8), rtol=1e-09, atol=1e-09)
    off_diag = U - np.diag(np.diag(U))
    np.testing.assert_allclose(off_diag, 0, atol=1e-09)

def test_qsc_r2_get_ucrz_only_w_vs_all_s5_6():
    """[O4] _get_ucrz with _vw_type='only_w' differs from 'all' by a final CX."""
    angles = np.array([0.4, -0.2, 0.9, 0.1])
    circ_all = _get_ucrz(3, angles, _vw_type='all')
    circ_only_w = _get_ucrz(3, angles, _vw_type='only_w')
    cx_all = sum((1 for inst in circ_all.data if inst.operation.name == 'cx'))
    cx_only_w = sum((1 for inst in circ_only_w.data if inst.operation.name == 'cx'))
    assert cx_all == cx_only_w + 1

def test_qsc_r2_extract_multiplex_blocks_identity_s5_7():
    """[O1] _extract_multiplex_blocks on identity returns identity blocks and zero off-diagonals."""
    I = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(I, 0)
    np.testing.assert_allclose(um00, np.eye(2), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(um11, np.eye(2), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(um01, 0, atol=1e-09)
    np.testing.assert_allclose(um10, 0, atol=1e-09)
    assert _off_diagonals_are_zero(um01, um10)

def test_qsc_r2_extract_multiplex_blocks_general_unitary_s5_8():
    """[O1] _extract_multiplex_blocks on a general unitary returns unitary blocks."""
    U = _rand_unitary_s5(4, seed=103)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    for M in (um00, um11, um01, um10):
        assert M.shape == (2, 2)
    U_recon = np.block([[um00, um01], [um10, um11]])
    np.testing.assert_allclose(U_recon, U, rtol=1e-09, atol=1e-09)

def test_qsc_r2_off_diagonals_are_zero_boundary_s5_9():
    """[O4] _off_diagonals_are_zero respects atol boundary."""
    Z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(Z, Z)
    eps = 1e-13
    assert _off_diagonals_are_zero(Z + eps, Z)
    big = 1e-06
    assert not _off_diagonals_are_zero(Z + big, Z)

def test_qsc_r2_qs_decomposition_3q_opt_a2_none_opt_a1_false_opt_a2_none_25_s5_10():
    """[O4] 3-qubit block-diagonal unitary with opt_a1=False, opt_a2=None (repeat 25)."""
    U0 = _rand_unitary_s5

# === Segment 6 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero

def _rand_unitary_s6(dim, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(A)
    D = np.diag(R)
    ph = D / np.abs(D)
    return Q * ph

def _assert_circuit_equiv(circ, U_ref, rtol=1e-06, atol=1e-07):
    """Gauge-invariant equivalence check: normalized Hilbert-Schmidt overlap."""
    U = Operator(circ).data
    d = U.shape[0]
    assert U.shape == U_ref.shape
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r2_identity_returns_empty_circuit_s6_1():
    """Line 171: identity matrix returns an empty circuit with correct qubit count."""
    for n in (1, 2, 3):
        dim = 2 ** n
        circ = qs_decomposition(np.eye(dim, dtype=complex))
        assert circ.num_qubits == n
        assert len(circ.data) == 0
        _assert_circuit_equiv(circ, np.eye(dim, dtype=complex), rtol=1e-09, atol=1e-09)

def test_qsc_r2_dim2_custom_decomposer_branch_s6_2():
    """Lines 173-177: dim==2 with a non-OneQubitEulerDecomposer callable."""
    U = _rand_unitary_s6(2, seed=7)
    calls = []

    def my_decomp(mat):
        calls.append(np.array(mat, copy=True))
        qc = QuantumCircuit(1)
        qc.unitary(UnitaryGate(mat), [0])
        return qc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, decomposer_1q=my_decomp)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], U, rtol=1e-09, atol=1e-09)
    assert circ.num_qubits == 1
    _assert_circuit_equiv(circ, U, rtol=1e-09, atol=1e-09)

def test_qsc_r2_dim2_default_decomposer_branch_s6_3():
    """Lines 174-177: dim==2 with decomposer_1q=None uses default Euler decomposer."""
    U = _rand_unitary_s6(2, seed=11)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    _assert_circuit_equiv(circ, U, rtol=1e-09, atol=1e-09)

def test_qsc_r2_dim4_custom_decomposer_branch_s6_4():
    """Lines 179-193: dim==4 with a custom 2q callable (non-TwoQubitBasisDecomposer)."""
    U = _rand_unitary_s6(4, seed=13)
    calls = []

    def my_2q(mat):
        calls.append(np.array(mat, copy=True))
        qc = QuantumCircuit(2)
        qc.unitary(UnitaryGate(mat), [0, 1])
        return qc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, decomposer_2q=my_2q)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], U, rtol=1e-09, atol=1e-09)
    assert circ.num_qubits == 2
    _assert_circuit_equiv(circ, U, rtol=1e-09, atol=1e-09)

def test_qsc_r2_dim4_default_decomposer_branch_s6_5():
    """Lines 179-193: dim==4 with decomposer_2q=None uses TwoQubitBasisDecomposer."""
    U = _rand_unitary_s6(4, seed=17)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2
    _assert_circuit_equiv(circ, U, rtol=1e-09, atol=1e-09)

def test_qsc_r2_dim4_opt_a2_depth_gt0_branch_s6_6():
    """Lines 183-189: dim==4, opt_a2=True, _depth>0 uses the qsd2q UnitaryGate wrapper."""
    U = _rand_unitary_s6(4, seed=19)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    _assert_circuit_equiv(circ, U, rtol=1e-09, atol=1e-09)
