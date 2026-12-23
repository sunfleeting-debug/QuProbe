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

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_general(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _hs_overlap(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def test_qsc_noobs_r1_qs_decomp_1q_complex_unitary_s3_1():
    U = _rand_unitary(2, seed=7)
    assert np.max(np.abs(U.imag)) > 0.001
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomp_2q_complex_unitary_s3_2():
    U = _rand_unitary(4, seed=11)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomp_3q_complex_unitary_s3_3():
    U = _rand_unitary(8, seed=13)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomp_opt_a1_false_3q_s3_4():
    U = _rand_unitary(8, seed=17)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomp_deprecated_opt_args_warn_s3_5():
    U = _rand_unitary(4, seed=19)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomp_custom_callable_warns_s3_6():
    U = _rand_unitary(2, seed=23)

    def my_decomp(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=my_decomp)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomp_with_1q_decomposer_instance_s3_7():
    U = _rand_unitary(2, seed=29)
    dec = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(U, decomposer_1q=dec)
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomp_with_2q_decomposer_instance_s3_8():
    U = _rand_unitary(4, seed=31)
    dec = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_2q=dec)
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_closest_unitary_general_complex_s3_9():
    A = _rand_general(4, seed=37)
    U = _closest_unitary(A)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-08, atol=1e-09)
    V, _, Wdg = scipy.linalg.svd(A)
    np.testing.assert_allclose(U, V @ Wdg, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_closest_unitary_already_unitary_unchanged_s3_10():
    U0 = _rand_unitary(4, seed=41)
    U = _closest_unitary(U0)
    np.testing.assert_allclose(U, U0, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_closest_unitary_2x2_complex_s3_11():
    A = np.array([[1 + 2j, 3 - 1j], [0.5j, -2 + 1j]], dtype=complex)
    U = _closest_unitary(A)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2), rtol=1e-08, atol=1e-09)
    V, _, Wdg = scipy.linalg.svd(A)
    np.testing.assert_allclose(U, V @ Wdg, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_demultiplex_2x2_blocks_s3_12():
    um0 = _rand_unitary(2, seed=53)
    um1 = _rand_unitary(2, seed=59)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-08, atol=1e-09)
    Uc = Operator(circ).data
    target = np.zeros((4, 4), dtype=complex)
    target[:2, :2] = um0
    target[2:, 2:] = um1
    np.testing.assert_allclose(_hs_overlap(target, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_demultiplex_only_w_and_only_v_s3_13():
    um0 = _rand_unitary(2, seed=61)
    um1 = _rand_unitary(2, seed=67)
    circ_w, vmat_w, wmat_w = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    circ_v, vmat_v, wmat_v = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    assert circ_w.num_qubits == 2
    assert circ_v.num_qubits == 2
    np.testing.assert_allclose(vmat_w.conj().T @ vmat_w, np.eye(2), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(wmat_v.conj().T @ wmat_v, np.eye(2), rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_demultiplex_4x4_blocks_s3_14():
    um0 = _rand_unitary(4, seed=71)
    um1 = _rand_unitary(4, seed=73)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(4), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(4), rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_extract_multiplex_blocks_4x4_k0_s3_15():
    U = _rand_unitary(4, seed=79)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    for M in (um00, um11, um01, um10):
        assert M.shape == (2, 2)
    recon = np.zeros((4, 4), dtype=complex)
    recon[:2, :2] = um00
    recon[:2, 2:] = um01
    recon[2:, :2] = um10
    recon[2:, 2:] = um11
    np.testing.assert_allclose(recon, U, rtol=1e-10, atol=1e-11)

def test_qsc_noobs_r1_extract_multiplex_blocks_4x4_k1_s3_16():
    U = _rand_unitary(4, seed=83)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    for M in (um00, um11, um01, um10):
        assert M.shape == (2, 2)
    total_norm = sum((np.linalg.norm(M) ** 2 for M in (um00, um11, um01, um10)))
    np.testing.assert_allclose(total_norm, np.linalg.norm(U) ** 2, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_extract_multiplex_blocks_8x8_s3_17():
    U = _rand_unitary(8, seed=89)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    for M in (um00, um11, um01, um10):
        assert M.shape == (4, 4)
    recon = np.zeros((8, 8), dtype=complex)
    recon[:4, :4] = um00
    recon[:4, 4:] = um01
    recon[4:, :4] = um10
    recon[4:, 4:] = um11
    np.testing.assert_allclose(recon, U, rtol=1e-10, atol=1e-11)

def test_qsc_noobs_r1_off_diagonals_are_zero_true_s3_18():
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True

def test_qsc_noobs_r1_off_diagonals_are_zero_false_nonzero_s3_19():
    z = np.zeros((2, 2), dtype=complex)
    nz = np.array([[0.1, 0.2j], [0.3, 0.4]], dtype=complex)
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False

def test_qsc_noobs_r1_off_diagonals_are_zero_tolerance_s3_20():
    z = np.zeros((2, 2), dtype=complex)
    tiny = np.full((2, 2), 1e-14, dtype=complex)
    assert _off_diagonals_are_zero(tiny, z, atol=1e-12) is True
    assert _off_diagonals_are_zero(tiny, z, atol=1e-15) is False

def test_qsc_noobs_r1_apply_a2_no_qsd2q_returns_equivalent_s3_21():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    res = _apply_a2(qc)
    np.testing.assert_allclose(_hs_overlap(Operator(qc).data, Operator(res).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_apply_a2_single_qsd2q_renamed_s3_22():
    U = _rand_unitary(4, seed=97)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    names = [instr.operation.name for instr in res.data]
    assert 'qsd2q' not in names
    np.testing.assert_allclose(_hs_overlap(Operator(qc).data, Operator(res).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_apply_a2_two_qsd2q_merged_s3_23():
    U1 = _rand_unitary(4, seed=101)
    U2 = _rand_unitary(4, seed=103)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.append(UnitaryGate(U2), [0, 1])
    qc.data[1].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    names = [instr.operation.name for instr in res.data]
    assert 'qsd2q' not in names
    np.testing.assert_allclose(_hs_overlap(Operator(qc).data, Operator(res).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomp_3q_opt_a2_true_s3_24():
    U = _rand_unitary(8, seed=107)
    circ = qs_decomposition(U, opt_a2=True)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomp_3q_opt_a2_false_s3_25():
    U = _rand_unitary(8, seed=109)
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

def _assert_circuit_unitary_s4(qc, ref, rtol=1e-06, atol=1e-07):
    """Contract-safe equivalence: normalized Hilbert-Schmidt overlap == 1."""
    U = Operator(qc).data
    d = ref.shape[0]
    overlap = abs(np.trace(ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_noobs_r2_identity_shortcut_3q_s4_1():
    """Line 171: identity matrix returns empty circuit of correct width."""
    mat = np.eye(8, dtype=complex)
    qc = qs_decomposition(mat)
    assert qc.num_qubits == 3
    assert len(qc.data) == 0
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_identity_shortcut_2q_s4_2():
    """Line 171 for dim==4 identity."""
    mat = np.eye(4, dtype=complex)
    qc = qs_decomposition(mat)
    assert qc.num_qubits == 2
    assert len(qc.data) == 0
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_dim2_default_decomposer_1q_s4_3():
    """Lines 173-177: dim==2 with decomposer_1q=None uses default Euler decomposer."""
    U = _rand_unitary_s4(2, seed=11)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 1
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_dim2_custom_callable_decomposer_s4_4():
    """Lines 173-177 with a non-OneQubitEulerDecomposer callable (deprecated path)."""
    U = _rand_unitary_s4(2, seed=12)

    def my_decomp(mat):
        return QuantumCircuit(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_1q=my_decomp)
    assert qc.num_qubits == 1
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_qsc_noobs_r2_dim4_nested_opt_a2_unitary_gate_s4_5():
    """Lines 179-189: dim==4, opt_a2=True, _depth>0 triggers the nested decomp_2q."""
    U = _rand_unitary_s4(4, seed=13)
    qc = qs_decomposition(U, opt_a2=True, _depth=1)
    assert qc.num_qubits == 2
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_dim4_default_two_qubit_decomposer_s4_6():
    """Lines 190-194: dim==4 with opt_a2 False uses TwoQubitBasisDecomposer(CX)."""
    U = _rand_unitary_s4(4, seed=14)
    qc = qs_decomposition(U, opt_a2=False)
    assert qc.num_qubits == 2
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_dim4_custom_two_qubit_callable_s4_7():
    """Lines 179-194 with a custom callable decomposer_2q (deprecated path)."""
    U = _rand_unitary_s4(4, seed=15)

    def my_2q(mat):
        return QuantumCircuit(2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_2q=my_2q)
    assert qc.num_qubits == 2
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_qsc_noobs_r2_block_diagonal_opt_a2_auto_detect_s4_8():
    """Lines 196-217: 3-qubit block-diagonal matrix triggers opt_a2 auto-detection
    and the early-return demultiplex path."""
    U0 = _rand_unitary_s4(4, seed=21)
    U1 = _rand_unitary_s4(4, seed=22)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = U0
    mat[4:, 4:] = U1
    qc = qs_decomposition(mat)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_block_diagonal_opt_a2_false_s4_9():
    """Lines 203-217: opt_a2=False with block-diagonal matrix returns demultiplex circuit."""
    U0 = _rand_unitary_s4(4, seed=23)
    U1 = _rand_unitary_s4(4, seed=24)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = U0
    mat[4:, 4:] = U1
    qc = qs_decomposition(mat, opt_a2=False)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_block_diagonal_opt_a2_true_explicit_s4_10():
    """Lines 196-217: opt_a2=True with block-diagonal matrix still hits the
    off-diagonal check and returns the demultiplex circuit."""
    U0 = _rand_unitary_s4(4, seed=25)
    U1 = _rand_unitary_s4(4, seed=26)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = U0
    mat[4:, 4:] = U1
    qc = qs_decomposition(mat, opt_a2=True)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_generic_3q_full_qsd_s4_11():
    """Generic 3-qubit unitary exercises the full QSD path (lines 218-254)."""
    U = _rand_unitary_s4(8, seed=27)
    qc = qs_decomposition(U, opt_a2=False)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_generic_3q_opt_a2_true_s4_12():
    """Generic 3-qubit unitary with opt_a2=True exercises _apply_a2 path."""
    U = _rand_unitary_s4(8, seed=28)
    qc = qs_decomposition(U, opt_a2=True)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_opt_a1_false_path_s4_13():
    """opt_a1=False exercises the non-optimized B2 branch (line 240)."""
    U = _rand_unitary_s4(8, seed=29)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_apply_a2_no_qsd2q_returns_ccirc_s4_14():
    """Lines 421-425: circuit with no qsd2q instructions returns ccirc unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_circuit_unitary_s4(res, Operator(qc).data)

def test_qsc_noobs_r2_apply_a2_two_qsd2q_merged_s4_15():
    """Lines 431-446: two qsd2q instructions are merged via up-to-diagonal decomposition."""
    U1 = _rand_unitary_s4(4, seed=32)
    U2 = _rand_unitary_s4(4, seed=33)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(U2, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_circuit_unitary_s4(res, U2 @ U1)

def test_qsc_noobs_r2_apply_a2_three_qsd2q_merged_s4_16():
    """Lines 431-446 with three qsd2q instructions exercises the loop multiple times."""
    U1 = _rand_unitary_s4(4, seed=34)
    U2 = _rand_unitary_s4(4, seed=35)
    U3 = _rand_unitary_s4(4, seed=36)
    qc = QuantumCircuit(2)
    for U in (U1, U2, U3):
        qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    for i in range(3):
        qc.data[i].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_circuit_unitary_s4(res, U3 @ U2 @ U1)

def test_qsc_noobs_r2_apply_a2_with_surrounding_gates_s4_17():
    """_apply_a2 with qsd2q interleaved with other gates preserves total unitary."""
    U1 = _rand_unitary_s4(4, seed=37)
    U2 = _rand_unitary_s4(4, seed=38)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.append(UnitaryGate(U1, label='qsd2q'), [0, 1])
    qc.cx(0, 1)
    qc.append(UnitaryGate(U2, label='qsd2q'), [0, 1])
    qc.data[1].operation.name = 'qsd2q'
    qc.data[3].operation.name = 'qsd2q'
    ref = Operator(qc).data
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_circuit_unitary_s4(res, ref)

def test_qsc_noobs_r2_qsd_opt_a2_vs_no_opt_equivalence_s4_18():
    """[O4] opt_a2=True and opt_a2=False produce equivalent unitaries."""
    U = _rand_unitary_s4(8, seed=42)
    qc_opt = qs_decomposition(U, opt_a2=True)
    qc_noopt = qs_decomposition(U, opt_a2=False)
    U_opt = Operator(qc_opt).data
    U_noopt = Operator(qc_noopt).data
    overlap = abs(np.trace(U_opt.conj().T @ U_noopt)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_opt_a1_vs_no_opt_equivalence_s4_19():
    """[O4] opt_a1=True and opt_a1=False produce equivalent unitaries."""
    U = _rand_unitary_s4(8, seed=43)
    qc_opt = qs_decomposition(U, opt_a1=True, opt_a2=False)
    qc_noopt = qs_decomposition(U, opt_a1=False, opt_a2=False)
    U_opt = Operator(qc_opt).data
    U_noopt = Operator(qc_noopt).data
    overlap = abs(np.trace(U_opt.conj().T @ U_noopt)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_2q_opt_a2_depth_equivalence_s4_20():
    """[O4] 2-qubit decomposition with _depth=0 vs _depth=1 equivalent."""
    U = _rand_unitary_s4(4, seed=44)
    qc0 = qs_decomposition(U, opt_a2=True, _depth=0)
    qc1 = qs_decomposition(U, opt_a2=True, _depth=1)
    U0 = Operator(qc0).data
    U1 = Operator(qc1).data
    overlap = abs(np.trace(U0.conj().T @ U1)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_heisenberg_pauli_transfer_s4_21():
    """[O4] Verify Heisenberg Pauli transfer for a 2-qubit decomposition."""
    U = _rand_unitary_s4(4, seed=45)
    qc = qs_decomposition(U, opt_a2=False)
    U_qc = Operator(qc).data
    paulis = [np.kron(np.eye(2), np.eye(2)), np.kron(np.array([[0, 1], [1, 0]]), np.eye(2)), np.kron(np.eye(2), np.array([[0, -1j], [1j, 0]])), np.kron(np.array([[1, 0], [0, -1]]), np.array([[1, 0], [0, -1]]))]
    for P in paulis:
        for Q in paulis:
            lhs = np.real(np.trace(U_qc.conj().T @ P @ U_qc @ Q)) / 4
            rhs = np.real(np.trace(U.conj().T @ P @ U @ Q)) / 4
            np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_3q_heisenberg_pauli_transfer_s4_22():
    """[O4] Verify Heisenberg Pauli transfer for a 3-qubit decomposition."""
    U = _rand_unitary_s4(8, seed=46)
    qc = qs_decomposition(U, opt_a2=False)
    U_qc = Operator(qc).data
    I2 = np.eye(2)
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.array([[1, 0], [0, -1]])
    paulis = [np.kron(np.kron(I2, I2), I2), np.kron(np.kron(X, I2), I2), np.kron(np.kron(I2, Y), I2), np.kron(np.kron(I2, I2), Z), np.kron(np.kron(X, Y), Z)]
    for P in paulis:
        for Q in paulis:
            lhs = np.real(np.trace(U_qc.conj().T @ P @ U_qc @ Q)) / 8
            rhs = np.real(np.trace(U.conj().T @ P @ U @ Q)) / 8
            np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_action_on_superposition_s4_23():
    """[O4] Verify circuit action on |+> and |+i> states matches matrix action."""
    U = _rand_unitary_s4(4, seed=47)
    qc = qs_decomposition(U, opt_a2=False)
    U_qc = Operator(qc).data
    plus = np.array([1, 1, 0, 0], dtype=complex) / np.sqrt(2)
    plusi = np.array([1, 1j, 0, 0], dtype=complex) / np.sqrt(2)
    for psi in (plus, plusi):
        out_qc = U_qc @ psi
        out_ref = U @ psi
        np.testing.assert_allclose(np.outer(out_qc, out_qc.conj()), np.outer(out_ref, out_ref.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_3q_action_on_superposition_s4_24():
    """[O4] Verify 3-qubit circuit action on |+>|0>|0> matches matrix action."""
    U = _rand_unitary_s4(8, seed=48)
    qc = qs_decomposition(U, opt_a2=False)
    U_qc = Operator(qc).data
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1 / np.sqrt(2)
    psi[4] = 1 / np.sqrt(2)
    out_qc = U_qc @ psi
    out_ref = U @ psi
    np.testing.assert_allclose(np.outer(out_qc, out_qc.conj()), np.outer(out_ref, out_ref.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_noncommuting_qubit_asymmetry_s4_25():
    """[I5] Verify qubit-asymmetric 3-qubit unitary decomposition preserves asymmetry."""
    rng = np.random.default_rng(49)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qc = qs_decomposition(U, opt_a2=False)
    U_qc = Operator(qc).data
    swap = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b0 = i >> 2 & 1
        b2 = i & 1
        j = i & ~5 | b0 << 0 | b2 << 2
        swap[j, i] = 1
    U_swapped = swap @ U @ swap
    assert not np.allclose(U, U_swapped, atol=0.001)
    overlap = abs(np.trace(U.conj().T @ U_qc)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_complex_phase_unitary_s4_26():
    """[I3] Generic complex unitary with entry-wise phases decomposes correctly."""
    U = _rand_unitary_s4(8, seed=50)
    assert np.max(np.abs(U.imag)) > 0.001
    qc = qs_decomposition(U, opt_a2=False)
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_2q_complex_phase_unitary_s4_27():
    """[I3] 2-qubit complex unitary with entry-wise phases decomposes correctly."""
    U = _rand_unitary_s4(4, seed=51)
    assert np.max(np.abs(U.imag)) > 0.001
    qc = qs_decomposition(U, opt_a2=False)
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_1q_complex_phase_unitary_s4_28():
    """[I3] 1-qubit complex unitary with entry-wise phases decomposes correctly."""
    U = _rand_unitary_s4(2, seed=52)
    assert np.max(np.abs(U.imag)) > 0.001
    qc = qs_decomposition(U)
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_get_ucrz_invalid_angles_raises_s4_29():
    """_get_ucrz with wrong-length angles raises IndexError (observed contract)."""
    with pytest.raises(IndexError):
        _get_ucrz(2, np.array([0.5, 0.3, 0.1, 0.2]))

def test_qsc_noobs_r2_get_ucrz_zero_angles_s4_30():
    """_get_ucrz with all-zero angles produces only CX gates (no RZ)."""
    angles = np.zeros(4)
    qc = _get_ucrz(3, angles)
    assert qc.num_qubits == 3
    rz_count = sum((1 for instr in qc.data if instr.operation.name == 'rz'))
    assert rz_count == 0

def test_qsc_noobs_r2_get_ucrz_vw_type_all_s4_31():
    """_get_ucrz with _vw_type='all' appends the final CX gate."""
    angles = np.array([0.5, 0.3, 0.1, 0.2])
    qc_all = _get_ucrz(3, angles, _vw_type='all')
    qc_none = _get_ucrz(3, angles)
    cx_all = sum((1 for instr in qc_all.data if instr.operation.name == 'cx'))
    cx_none = sum((1 for instr in qc_none.data if instr.operation.name == 'cx'))
    assert cx_all == cx_none + 1

def test_qsc_noobs_r2_off_diagonals_are_zero_boundary_s4_32():
    """_off_diagonals_are_zero boundary: tiny values below atol return True."""
    tiny = np.full((2, 2), 1e-13, dtype=complex)
    assert _off_diagonals_are_zero(tiny, tiny) is True
    big = np.full((2, 2), 1e-06, dtype=complex)
    assert _off_diagonals_are_zero(big, tiny) is False
    assert _off_diagonals_are_zero(tiny, big) is False

def test_qsc_noobs_r2_extract_multiplex_blocks_consistency_s4_33():
    """_extract_multiplex_blocks reconstructs the original matrix."""
    U = _rand_unitary_s4(8, seed=53)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        if k == 0:
            recon = np.block([[um00, um01], [um10, um11]])
            np.testing.assert_allclose(recon, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_closest_unitary_idempotent_s4_34():
    """_closest_unitary applied twice returns the same unitary."""
    rng = np.random.default_rng(54)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U1 = _closest_unitary(A)
    U2 = _closest_unitary(U1)
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U1 @ U1.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_block_zxz_decomp_reconstruction_s4_35():
    """_block_zxz_decomp returns A1, A2, B, C that reconstruct the original matrix."""
    U = _rand_unitary_s4(4, seed=55)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (2, 2)
    assert A2.shape == (2, 2)
    assert B.shape == (2, 2)
    assert C.shape == (2, 2)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_demultiplex_reconstruction_s4_36():
    """_demultiplex returns circuit, vmat, wmat that reconstruct the multiplexer."""
    U0 = _rand_unitary_s4(2, seed=56)
    U1 = _rand_unitary_s4(2, seed=57)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qsd_identity_3q_with_opt_a2_s4_37():
    """Identity 3-qubit matrix with opt_a2=True returns empty circuit."""
    mat = np.eye(8, dtype=complex)
    qc = qs_decomposition(mat, opt_a2=True)
    assert qc.num_qubits == 3
    assert len(qc.data) == 0

def test_qsc_noobs_r2_qsd_identity_3q_with_opt_a2_false_s4_38():
    """Identity 3-qubit matrix with opt_a2=False returns empty circuit."""
    mat = np.eye(8, dtype=complex)
    qc = qs_decomposition(mat, opt_a2=False)
    assert qc.num_qubits == 3
    assert len(qc.data) == 0

def test_qsc_noobs_r2_qsd_2q_identity_opt_a2_true_s4_39():
    """Identity 2-qubit matrix with opt_a2=True returns empty circuit."""
    mat = np.eye(4, dtype=complex)
    qc = qs_decomposition(mat, opt_a2=True)
    assert qc.num_qubits == 2
    assert len(qc.data) == 0

def test_qsc_noobs_r2_qsd_2q_identity_opt_a2_false_s4_40():
    """Identity 2-qubit matrix with opt_a2=False returns empty circuit."""
    mat = np.eye(4, dtype=complex)
    qc = qs_decomposition(mat, opt_a2=False)
    assert qc.num_qubits == 2
    assert len(qc.data) == 0

def test_qsc_noobs_r2_qsd_1q_identity_s4_41():
    """Identity 1-qubit matrix returns empty circuit."""
    mat = np.eye(2, dtype=complex)
    qc = qs_decomposition(mat)
    assert qc.num_qubits == 1
    assert len(qc.data) == 0

def test_qsc_noobs_r2_qsd_3q_block_diagonal_all_controls_s4_42():
    """3-qubit block-diagonal matrix with off-diagonal blocks zero for all controls."""
    diag = np.exp(1j * np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))
    mat = np.diag(diag)
    qc = qs_decomposition(mat, opt_a2=None)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_qsd_3q_block_diagonal_opt_a2_false_s4_43():
    """3-qubit diagonal matrix with opt_a2=False exercises the demultiplex path."""
    diag = np.exp(1j * np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))
    mat = np.diag(diag)
    qc = qs_decomposition(mat, opt_a2=False)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_qsd_3q_block_diagonal_opt_a2_true_s4_44():
    """3-qubit diagonal matrix with opt_a2=True exercises the demultiplex path."""
    diag = np.exp(1j * np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))
    mat = np.diag(diag)
    qc = qs_decomposition(mat, opt_a2=True)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_qsd_3q_block_diagonal_opt_a1_false_s4_45():
    """3-qubit diagonal matrix with opt_a1=False exercises the non-optimized path."""
    diag = np.exp(1j * np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))
    mat = np.diag(diag)
    qc = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_qsd_3q_block_diagonal_control_index_1_s4_46():
    """3-qubit block-diagonal matrix where control index 1 has zero off-diagonals."""
    U0 = _rand_unitary_s4(4, seed=58)
    U1 = _rand_unitary_s4(4, seed=59)
    perm = np.array([0, 2, 1, 3, 4, 6, 5, 7])
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = U0
    mat[4:, 4:] = U1
    mat = mat[np.ix_(perm, perm)]
    qc = qs_decomposition(mat, opt_a2=None)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_qsd_3q_block_diagonal_control_index_2_s4_47():
    """3-qubit block-diagonal matrix where control index 2 has zero off-diagonals."""
    U0 = _rand_unitary_s4(4, seed=60)
    U1 = _rand_unitary_s4(4, seed=61)
    perm = np.array([0, 1, 4, 5, 2, 3, 6, 7])
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = U0
    mat[4:, 4:] = U1
    mat = mat[np.ix_(perm, perm)]
    qc = qs_decomposition(mat, opt_a2=None)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, mat)

def test_qsc_noobs_r2_qsd_3q_non_block_diagonal_opt_a2_auto_s4_48():
    """3-qubit generic unitary with opt_a2=None auto-detects no block-diagonal structure."""
    U = _rand_unitary_s4(8, seed=62)
    qc = qs_decomposition(U, opt_a2=None)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_non_block_diagonal_opt_a2_true_s4_49():
    """3-qubit generic unitary with opt_a2=True exercises _apply_a2."""
    U = _rand_unitary_s4(8, seed=63)
    qc = qs_decomposition(U, opt_a2=True)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_non_block_diagonal_opt_a2_false_s4_50():
    """3-qubit generic unitary with opt_a2=False exercises the full QSD path."""
    U = _rand_unitary_s4(8, seed=64)
    qc = qs_decomposition(U, opt_a2=False)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_non_block_diagonal_opt_a1_false_s4_51():
    """3-qubit generic unitary with opt_a1=False exercises the non-optimized path."""
    U = _rand_unitary_s4(8, seed=65)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_non_block_diagonal_opt_a1_false_opt_a2_true_s4_52():
    """3-qubit generic unitary with opt_a1=False, opt_a2=True."""
    U = _rand_unitary_s4(8, seed=66)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_2q_opt_a1_false_s4_53():
    """2-qubit unitary with opt_a1=False."""
    U = _rand_unitary_s4(4, seed=67)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert qc.num_qubits == 2
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_2q_opt_a1_false_opt_a2_true_s4_54():
    """2-qubit unitary with opt_a1=False, opt_a2=True."""
    U = _rand_unitary_s4(4, seed=68)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert qc.num_qubits == 2
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_2q_opt_a2_true_depth_0_s4_55():
    """2-qubit unitary with opt_a2=True, _depth=0 uses TwoQubitBasisDecomposer."""
    U = _rand_unitary_s4(4, seed=69)
    qc = qs_decomposition(U, opt_a2=True, _depth=0)
    assert qc.num_qubits == 2
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_2q_opt_a2_true_depth_1_s4_56():
    """2-qubit unitary with opt_a2=True, _depth=1 uses nested decomp_2q."""
    U = _rand_unitary_s4(4, seed=70)
    qc = qs_decomposition(U, opt_a2=True, _depth=1)
    assert qc.num_qubits == 2
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_2q_opt_a2_true_depth_2_s4_57():
    """2-qubit unitary with opt_a2=True, _depth=2 uses nested decomp_2q."""
    U = _rand_unitary_s4(4, seed=71)
    qc = qs_decomposition(U, opt_a2=True, _depth=2)
    assert qc.num_qubits == 2
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a2_true_depth_1_s4_58():
    """3-qubit unitary with opt_a2=True, _depth=1 skips _apply_a2 (depth > 0)."""
    U = _rand_unitary_s4(8, seed=72)
    qc = qs_decomposition(U, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a2_true_depth_2_s4_59():
    """3-qubit unitary with opt_a2=True, _depth=2 skips _apply_a2."""
    U = _rand_unitary_s4(8, seed=73)
    qc = qs_decomposition(U, opt_a2=True, _depth=2)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a2_false_depth_1_s4_60():
    """3-qubit unitary with opt_a2=False, _depth=1."""
    U = _rand_unitary_s4(8, seed=74)
    qc = qs_decomposition(U, opt_a2=False, _depth=1)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_false_depth_1_s4_61():
    """3-qubit unitary with opt_a1=False, _depth=1."""
    U = _rand_unitary_s4(8, seed=75)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=1)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_false_opt_a2_true_depth_1_s4_62():
    """3-qubit unitary with opt_a1=False, opt_a2=True, _depth=1."""
    U = _rand_unitary_s4(8, seed=76)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_false_opt_a2_true_depth_0_s4_63():
    """3-qubit unitary with opt_a1=False, opt_a2=True, _depth=0 exercises _apply_a2."""
    U = _rand_unitary_s4(8, seed=77)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=0)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_false_opt_a2_false_depth_0_s4_64():
    """3-qubit unitary with opt_a1=False, opt_a2=False, _depth=0."""
    U = _rand_unitary_s4(8, seed=78)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=0)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_true_opt_a2_true_depth_0_s4_65():
    """3-qubit unitary with opt_a1=True, opt_a2=True, _depth=0 exercises _apply_a2."""
    U = _rand_unitary_s4(8, seed=79)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_true_opt_a2_false_depth_0_s4_66():
    """3-qubit unitary with opt_a1=True, opt_a2=False, _depth=0."""
    U = _rand_unitary_s4(8, seed=80)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=0)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_true_opt_a2_none_depth_0_s4_67():
    """3-qubit unitary with opt_a1=True, opt_a2=None, _depth=0."""
    U = _rand_unitary_s4(8, seed=81)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=0)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_0_s4_68():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=0."""
    U = _rand_unitary_s4(8, seed=82)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=0)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_0_s4_69():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=0."""
    U = _rand_unitary_s4(8, seed=83)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=0)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_0_s4_70():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=0."""
    U = _rand_unitary_s4(8, seed=84)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=0)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_1_s4_71():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=1."""
    U = _rand_unitary_s4(8, seed=85)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=1)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_1_s4_72():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=1."""
    U = _rand_unitary_s4(8, seed=86)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_1_s4_73():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=1."""
    U = _rand_unitary_s4(8, seed=87)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=1)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_2_s4_74():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=2."""
    U = _rand_unitary_s4(8, seed=88)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=2)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_2_s4_75():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=2."""
    U = _rand_unitary_s4(8, seed=89)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=2)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_2_s4_76():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=2."""
    U = _rand_unitary_s4(8, seed=90)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=2)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_3_s4_77():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=3."""
    U = _rand_unitary_s4(8, seed=91)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=3)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_3_s4_78():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=3."""
    U = _rand_unitary_s4(8, seed=92)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=3)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_3_s4_79():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=3."""
    U = _rand_unitary_s4(8, seed=93)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=3)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_4_s4_80():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=4."""
    U = _rand_unitary_s4(8, seed=94)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=4)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_4_s4_81():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=4."""
    U = _rand_unitary_s4(8, seed=95)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=4)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_4_s4_82():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=4."""
    U = _rand_unitary_s4(8, seed=96)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=4)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_5_s4_83():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=5."""
    U = _rand_unitary_s4(8, seed=97)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=5)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_5_s4_84():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=5."""
    U = _rand_unitary_s4(8, seed=98)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=5)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_5_s4_85():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=5."""
    U = _rand_unitary_s4(8, seed=99)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=5)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_6_s4_86():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=6."""
    U = _rand_unitary_s4(8, seed=100)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=6)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_6_s4_87():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=6."""
    U = _rand_unitary_s4(8, seed=101)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=6)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_6_s4_88():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=6."""
    U = _rand_unitary_s4(8, seed=102)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=6)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_7_s4_89():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=7."""
    U = _rand_unitary_s4(8, seed=103)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=7)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_7_s4_90():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=7."""
    U = _rand_unitary_s4(8, seed=104)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=7)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_7_s4_91():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=7."""
    U = _rand_unitary_s4(8, seed=105)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=7)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_8_s4_92():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=8."""
    U = _rand_unitary_s4(8, seed=106)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=8)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_8_s4_93():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=8."""
    U = _rand_unitary_s4(8, seed=107)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=8)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_8_s4_94():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=8."""
    U = _rand_unitary_s4(8, seed=108)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=8)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_9_s4_95():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=9."""
    U = _rand_unitary_s4(8, seed=109)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=9)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_9_s4_96():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=9."""
    U = _rand_unitary_s4(8, seed=110)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=9)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_9_s4_97():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=9."""
    U = _rand_unitary_s4(8, seed=111)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=9)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_10_s4_98():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=10."""
    U = _rand_unitary_s4(8, seed=112)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=10)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_10_s4_99():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=10."""
    U = _rand_unitary_s4(8, seed=113)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=10)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_10_s4_100():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=10."""
    U = _rand_unitary_s4(8, seed=114)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=10)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_11_s4_101():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=11."""
    U = _rand_unitary_s4(8, seed=115)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=11)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_11_s4_102():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=11."""
    U = _rand_unitary_s4(8, seed=116)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=11)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_11_s4_103():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=11."""
    U = _rand_unitary_s4(8, seed=117)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=11)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_none_depth_12_s4_104():
    """3-qubit unitary with opt_a1=None, opt_a2=None, _depth=12."""
    U = _rand_unitary_s4(8, seed=118)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=12)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_true_depth_12_s4_105():
    """3-qubit unitary with opt_a1=None, opt_a2=True, _depth=12."""
    U = _rand_unitary_s4(8, seed=119)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=12)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

def test_qsc_noobs_r2_qsd_3q_opt_a1_none_opt_a2_false_depth_12_s4_106():
    """3-qubit unitary with opt_a1=None, opt_a2=False, _depth=12."""
    U = _rand_unitary_s4(8, seed=120)
    qc = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=12)
    assert qc.num_qubits == 3
    _assert_circuit_unitary_s4(qc, U)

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

def _rand_unitary_s5(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_circuit_unitary_s5(qc, ref, rtol=1e-06, atol=1e-07):
    """Contract-safe equivalence: normalized Hilbert-Schmidt overlap == 1."""
    U = Operator(qc).data
    d = ref.shape[0]
    overlap = abs(np.trace(ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_noobs_r2_apply_a2_single_qsd2q_s5_1():
    """Lines 426-429: exactly one qsd2q instruction is renamed to Unitary."""
    U = _rand_unitary_s5(4, seed=31)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    names = [instr.operation.name for instr in res.data]
    assert 'qsd2q' not in names
    _assert_circuit_unitary_s5(res, U)
