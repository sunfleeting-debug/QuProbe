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
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_nonunitary(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def test_qsc_r1_closest_unitary_adjoint_equivariance_s3_1():
    U = _rand_unitary(4, seed=7)
    cu = _closest_unitary(U)
    cu_dag = _closest_unitary(U.conj().T)
    np.testing.assert_allclose(cu, U, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(cu_dag, U.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(cu_dag, cu.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r1_closest_unitary_nonunitary_exact_s3_2():
    A = _rand_nonunitary(3, seed=11)
    V, S, Wdg = scipy.linalg.svd(A)
    expected = V @ Wdg
    result = _closest_unitary(A)
    np.testing.assert_allclose(result, expected, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(3), rtol=1e-09, atol=1e-10)
    assert not np.allclose(A @ A.conj().T, np.eye(3), atol=0.001)

def test_qsc_r1_closest_unitary_conj_relation_s3_3():
    A = _rand_nonunitary(3, seed=13)
    cu = _closest_unitary(A)
    cu_conj = _closest_unitary(A.conj())
    np.testing.assert_allclose(cu_conj, cu.conj(), rtol=1e-09, atol=1e-10)

def test_qsc_r1_demultiplex_adjoint_roundtrip_s3_4():
    um0 = _rand_unitary(2, seed=23)
    um1 = _rand_unitary(2, seed=29)
    circ, vmat, wmat = _demultiplex(um0, um1)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    op = Operator(circ)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um0
    expected[2:, 2:] = um1
    overlap = abs(np.trace(expected.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_conj_relation_s3_5():
    um0 = _rand_unitary(2, seed=31)
    um1 = _rand_unitary(2, seed=37)
    circ, vmat, wmat = _demultiplex(um0, um1)
    circ_c, vmat_c, wmat_c = _demultiplex(um0.conj(), um1.conj())
    np.testing.assert_allclose(vmat_c @ vmat_c.conj().T, vmat @ vmat.conj().T, rtol=1e-07, atol=1e-08)

def test_qsc_r1_get_ucrz_vw_type_all_s3_6():
    angles = np.array([0.3, 0.7])
    circ_all = _get_ucrz(2, angles, _vw_type='all')
    circ_none = _get_ucrz(2, angles)
    assert circ_all.count_ops().get('cx', 0) == circ_none.count_ops().get('cx', 0) + 1

def test_qsc_r1_qs_decomposition_complex_phase_exact_s3_7():
    U = _rand_unitary(4, seed=53)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(np.imag(op.data)) > 0.001)

def test_qsc_r1_qs_decomposition_2q_exact_entries_s3_8():
    U = _rand_unitary(4, seed=59)
    circ = qs_decomposition(U)
    op = Operator(circ)
    phase = np.trace(U.conj().T @ op.data) / 4
    phase = phase / abs(phase)
    np.testing.assert_allclose(op.data, phase * U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_exact_s3_9():
    U = _rand_unitary(4, seed=61)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    U_recon = np.zeros((4, 4), dtype=complex)
    U_recon[:2, :2] = um00
    U_recon[:2, 2:] = um01
    U_recon[2:, :2] = um10
    U_recon[2:, 2:] = um11
    np.testing.assert_allclose(U_recon, U, rtol=1e-09, atol=1e-10)

def test_qsc_r1_extract_multiplex_blocks_k1_s3_10():
    U = _rand_unitary(4, seed=67)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (2, 2)
    assert not np.allclose(um00, 0)
    assert not np.allclose(um11, 0)

def test_qsc_r1_extract_multiplex_blocks_3q_s3_11():
    U = _rand_unitary(8, seed=71)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)
    U_recon = np.zeros((8, 8), dtype=complex)
    U_recon[:4, :4] = um00
    U_recon[:4, 4:] = um01
    U_recon[4:, :4] = um10
    U_recon[4:, 4:] = um11
    np.testing.assert_allclose(U_recon, U, rtol=1e-09, atol=1e-10)

def test_qsc_r1_off_diagonals_are_zero_exact_s3_12():
    z = np.zeros((2, 2), dtype=complex)
    nz = np.array([[1, 0], [0, 1]], dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False
    assert _off_diagonals_are_zero(nz, nz) is False
    tiny = np.array([[1e-15, 0], [0, 1e-15]], dtype=complex)
    assert _off_diagonals_are_zero(tiny, tiny) is True
    big = np.array([[1e-10, 0], [0, 1e-10]], dtype=complex)
    assert _off_diagonals_are_zero(big, big) is False

def test_qsc_r1_off_diagonals_are_zero_custom_atol_s3_13():
    m = np.array([[1e-05, 0], [0, 1e-05]], dtype=complex)
    assert _off_diagonals_are_zero(m, m, atol=0.0001) is True
    assert _off_diagonals_are_zero(m, m, atol=1e-06) is False

def test_qsc_r1_qs_decomposition_identity_s3_14():
    circ = qs_decomposition(np.eye(4))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomposition_1q_s3_15():
    U = _rand_unitary(2, seed=73)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_exact_s3_16():
    U = _rand_unitary(8, seed=79)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_s3_17():
    U = _rand_unitary(16, seed=83)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 4
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_opt_a1_false_s3_18():
    U = _rand_unitary(8, seed=89)
    circ = qs_decomposition(U, opt_a1=False)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_opt_a2_false_s3_19():
    U = _rand_unitary(8, seed=97)
    circ = qs_decomposition(U, opt_a2=False)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_deprecated_opt_a1_s3_20():
    U = _rand_unitary(4, seed=101)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, opt_a1=True)
        dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep_warnings) >= 1

def test_qsc_r1_qs_decomposition_deprecated_opt_a2_s3_21():
    U = _rand_unitary(4, seed=103)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, opt_a2=True)
        dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep_warnings) >= 1

def test_qsc_r1_qs_decomposition_custom_decomposer_1q_s3_22():
    U = _rand_unitary(2, seed=107)
    dec = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(U, decomposer_1q=dec)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_custom_decomposer_2q_s3_23():
    U = _rand_unitary(4, seed=109)
    dec = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_2q=dec)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_only_w_s3_24():
    um0 = _rand_unitary(2, seed=127)
    um1 = _rand_unitary(2, seed=131)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_w')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_demultiplex_only_v_s3_25():
    um0 = _rand_unitary(2, seed=137)
    um1 = _rand_unitary(2, seed=139)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_v')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_demultiplex_ctrl_index_s3_26():
    um0 = _rand_unitary(2, seed=149)
    um1 = _rand_unitary(2, seed=151)
    circ, vmat, wmat = _demultiplex(um0, um1, _ctrl_index=0)
    assert circ.num_qubits == 2

def test_qsc_r1_demultiplex_hermitian_product_s3_27():
    um1 = _rand_unitary(2, seed=157)
    H = np.array([[0.5, 0.5], [0.5, -0.5]], dtype=complex)
    um0 = H @ um1
    circ, vmat, wmat = _demultiplex(um0, um1)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_demultiplex_3q_s3_28():
    um0 = _rand_unitary(4, seed=163)
    um1 = _rand_unitary(4, seed=167)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_exact_matrix_s3_29():
    U = _rand_unitary(4, seed=173)
    circ = qs_decomposition(U)
    op = Operator(circ)
    phase = np.trace(U.conj().T @ op.data) / 4
    phase = phase / abs(phase)
    np.testing.assert_allclose(op.data, phase * U, rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(np.imag(op.data)) > 0.001)

def test_qsc_r1_qs_decomposition_3q_exact_matrix_s3_30():
    U = _rand_unitary(8, seed=179)
    circ = qs_decomposition(U)
    op = Operator(circ)
    phase = np.trace(U.conj().T @ op.data) / 8
    phase = phase / abs(phase)
    np.testing.assert_allclose(op.data, phase * U, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_heisenberg_pauli_transfer_s3_31():
    U = _rand_unitary(4, seed=181)
    circ = qs_decomposition(U)
    op = Operator(circ)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = [I, X, Y, Z]
    for P in paulis:
        for Q in paulis:
            P2 = np.kron(P, I)
            Q2 = np.kron(Q, I)
            val = np.real(np.trace(op.data.conj().T @ P2 @ op.data @ Q2)) / 4
            val_ref = np.real(np.trace(U.conj().T @ P2 @ U @ Q2)) / 4
            np.testing.assert_allclose(val, val_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_1q_exact_entries_s3_32():
    U = _rand_unitary(2, seed=191)
    circ = qs_decomposition(U)
    op = Operator(circ)
    phase = np.trace(U.conj().T @ op.data) / 2
    phase = phase / abs(phase)
    np.testing.assert_allclose(op.data, phase * U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_exact_svd_s3_33():
    A = _rand_nonunitary(4, seed=197)
    V, S, Wdg = scipy.linalg.svd(A)
    expected = V @ Wdg
    result = _closest_unitary(A)
    np.testing.assert_allclose(result, expected, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), rtol=1e-09, atol=1e-10)

def test_qsc_r1_qs_decomposition_phase_rich_circuit_s3_34():
    qc = QuantumCircuit(2)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.rz(1.11, 0)
    qc.ry(1.57, 1)
    qc.cx(1, 0)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_phase_rich_s3_35():
    qc = QuantumCircuit(3)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.rz(1.11, 2)
    qc.cx(1, 2)
    qc.ry(1.57, 0)
    qc.cx(2, 0)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_local_unitary_invariance_s3_36():
    U = _rand_unitary(4, seed=199)
    V = _rand_unitary(2, seed=211)
    V2 = np.kron(V, np.eye(2))
    U_transformed = V2 @ U @ V2.conj().T
    circ = qs_decomposition(U_transformed)
    op = Operator(circ)
    overlap = abs(np.trace(U_transformed.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_cross_path_opt_a1_s3_37():
    U = _rand_unitary(8, seed=227)
    circ1 = qs_decomposition(U, opt_a1=True)
    circ2 = qs_decomposition(U, opt_a1=False)
    op1 = Operator(circ1)
    op2 = Operator(circ2)
    overlap = abs(np.trace(op1.data.conj().T @ op2.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_cross_path_opt_a2_s3_38():
    U = _rand_unitary(8, seed=229)
    circ1 = qs_decomposition(U, opt_a2=True)
    circ2 = qs_decomposition(U, opt_a2=False)
    op1 = Operator(circ1)
    op2 = Operator(circ2)
    overlap = abs(np.trace(op1.data.conj().T @ op2.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_entangled_state_action_s3_39():
    U = _rand_unitary(4, seed=233)
    circ = qs_decomposition(U)
    op = Operator(circ)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    result = op.data @ psi
    expected = U @ psi
    phase = np.vdot(expected, result) / abs(np.vdot(expected, result))
    np.testing.assert_allclose(result, phase * expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_density_matrix_action_s3_40():
    U = _rand_unitary(4, seed=239)
    circ = qs_decomposition(U)
    op = Operator(circ)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    result = op.data @ rho @ op.data.conj().T
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_noncommuting_pair_s3_41():
    A = _rand_unitary(4, seed=241)
    B = _rand_unitary(4, seed=251)
    comm = A @ B - B @ A
    assert np.linalg.norm(comm) > 0.001
    U = A @ B
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_odd_y_pauli_s3_42():
    U = _rand_unitary(4, seed=257)
    circ = qs_decomposition(U)
    op = Operator(circ)
    I = np.eye(2, dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P = np.kron(I, Y)
    val = np.real(np.trace(op.data.conj().T @ P @ op.data @ P)) / 4
    val_ref = np.real(np.trace(U.conj().T @ P @ U @ P)) / 4
    np.testing.assert_allclose(val, val_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_even_y_pauli_s3_43():
    U = _rand_unitary(4, seed=263)
    circ = qs_decomposition(U)
    op = Operator(circ)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P = np.kron(Y, Y)
    val = np.real(np.trace(op.data.conj().T @ P @ op.data @ P)) / 4
    val_ref = np.real(np.trace(U.conj().T @ P @ U @ P)) / 4
    np.testing.assert_allclose(val, val_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_xyx_pauli_s3_44():
    U = _rand_unitary(8, seed=269)
    circ = qs_decomposition(U)
    op = Operator(circ)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P = np.kron(np.kron(X, Y), X)
    val = np.real(np.trace(op.data.conj().T @ P @ op.data @ P)) / 8
    val_ref = np.real(np.trace(U.conj().T @ P @ U @ P)) / 8
    np.testing.assert_allclose(val, val_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_asymmetric_2q_s3_45():
    qc = QuantumCircuit(2)
    qc.crz(0.73, 0, 1)
    U = Operator(qc).data
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert not np.allclose(SWAP @ U @ SWAP, U, atol=0.001)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_asymmetric_s3_46():
    qc = QuantumCircuit(3)
    qc.crz(0.37, 0, 1)
    qc.cry(0.73, 1, 2)
    qc.cx(2, 0)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_phase_rich_s3_47():
    qc = QuantumCircuit(4)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.rz(1.11, 2)
    qc.cx(1, 2)
    qc.ry(1.57, 3)
    qc.cx(2, 3)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_global_phase_s3_48():
    U = _rand_unitary(4, seed=271)
    U_phased = np.exp(1j * 0.7) * U
    circ = qs_decomposition(U_phased)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_hermitian_input_s3_49():
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    U = np.kron(H, H)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_self_inverse_s3_50():
    U = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_diagonal_unitary_s3_51():
    phases = np.array([1, np.exp(1j * 0.3), np.exp(1j * 0.7), np.exp(1j * 1.1)])
    U = np.diag(phases)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_permutation_s3_52():
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    circ = qs_decomposition(SWAP)
    op = Operator(circ)
    overlap = abs(np.trace(SWAP.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_controlled_phase_s3_53():
    qc = QuantumCircuit(2)
    qc.cp(0.73, 0, 1)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_controlled_phase_s3_54():
    qc = QuantumCircuit(3)
    qc.cp(0.37, 0, 1)
    qc.cp(0.73, 1, 2)
    qc.cp(1.11, 0, 2)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_controlled_phase_s3_55():
    qc = QuantumCircuit(4)
    qc.cp(0.37, 0, 1)
    qc.cp(0.73, 1, 2)
    qc.cp(1.11, 2, 3)
    qc.cp(1.57, 0, 3)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_2q_opt_a2_depth_s3_56():
    U = _rand_unitary(4, seed=277)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a2_depth_s3_57():
    U = _rand_unitary(8, seed=281)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_opt_a2_depth_s3_58():
    U = _rand_unitary(16, seed=283)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_s3_59():
    U = _rand_unitary(8, seed=293)
    circ = qs_decomposition(U, opt_a1=False)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_s3_60():
    U = _rand_unitary(8, seed=307)
    circ = qs_decomposition(U, opt_a2=False)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_opt_a1_false_s3_61():
    U = _rand_unitary(16, seed=311)
    circ = qs_decomposition(U, opt_a1=False)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_4q_opt_a2_false_s3_62():
    U = _rand_unitary(16, seed=313)
    circ = qs_decomposition(U, opt_a2=False)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_4q_both_opt_false_s3_63():
    U = _rand_unitary(16, seed=317)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_3q_nonunitary_s3_64():
    A = _rand_nonunitary(8, seed=337)
    circ = qs_decomposition(A)
    op = Operator(circ)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(8), rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_nonunitary_s3_65():
    A = _rand_nonunitary(16, seed=347)
    circ = qs_decomposition(A)
    op = Operator(circ)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(16), rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_3q_identity_approx_s3_66():
    U = np.eye(8) + 1e-12 * _rand_nonunitary(8, seed=353)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3

def test_qsc_r1_qs_decomposition_2q_global_phase_only_s3_67():
    U = np.exp(1j * 0.5) * np.eye(4)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2

def test_qsc_r1_qs_decomposition_3q_global_phase_only_s3_68():
    U = np.exp(1j * 0.5) * np.eye(8)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3

def test_qsc_r1_qs_decomposition_2q_swap_s3_69():
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    circ = qs_decomposition(SWAP)
    op = Operator(circ)
    overlap = abs(np.trace(SWAP.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_toffoli_s3_70():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_3q_fredkin_s3_71():
    qc = QuantumCircuit(3)
    qc.cswap(0, 1, 2)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_ghz_prep_s3_72():
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(2, 3)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_4q_qft_s3_73():
    qc = QuantumCircuit(4)
    for i in range(4):
        qc.h(i)
        for j in range(i + 1, 4):
            qc.cp(np.pi / 2 ** (j - i), j, i)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_2q_random_seed_42_s3_74():
    U = _rand_unitary(4, seed=42)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_random_seed_42_s3_75():
    U = _rand_unitary(8, seed=42)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_random_seed_42_s3_76():
    U = _rand_unitary(16, seed=42)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_2q_imaginary_entries_s3_77():
    U = _rand_unitary(4, seed=359)
    circ = qs_decomposition(U)
    op = Operator(circ)
    phase = np.trace(U.conj().T @ op.data) / 4
    phase = phase / abs(phase)
    np.testing.assert_allclose(np.imag(op.data), np.imag(phase * U), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.real(op.data), np.real(phase * U), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_imaginary_entries_s3_78():
    U = _rand_unitary(8, seed=367)
    circ = qs_decomposition(U)
    op = Operator(circ)
    phase = np.trace(U.conj().T @ op.data) / 8
    phase = phase / abs(phase)
    np.testing.assert_allclose(np.imag(op.data), np.imag(phase * U), rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_4q_imaginary_entries_s3_79():
    U = _rand_unitary(16, seed=373)
    circ = qs_decomposition(U)
    op = Operator(circ)
    phase = np.trace(U.conj().T @ op.data) / 16
    phase = phase / abs(phase)
    np.testing.assert_allclose(np.imag(op.data), np.imag(phase * U), rtol=0.0001, atol=1e-05)

def test_qsc_r1_qs_decomposition_2q_hermitian_adjoint_s3_80():
    U = _rand_unitary(4, seed=379)
    U = (U + U.conj().T) / 2
    U = _closest_unitary(U)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_hermitian_adjoint_s3_81():
    U = _rand_unitary(8, seed=383)
    U = (U + U.conj().T) / 2
    U = _closest_unitary(U)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_qs_decomposition_2q_symmetric_s3_82():
    U = _rand_unitary(4, seed=389)
    U = (U + U.T) / 2
    U = _closest_unitary(U)
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_real_s3_83():
    rng = np.random.default_rng(397)
    A = rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(A)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    circ = qs_decomposition(U)
    op = Operator(circ)
    overlap = abs(np.trace(U.conj().T @ op.data)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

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

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_qsc_r2_dim2_default_decomposer_matches_unitary_s4_1():
    U = _rand_unitary_s4(2, seed=11)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    Ucirc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U, Ucirc), 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r2_dim4_default_two_qubit_decomposer_s4_2():
    U = _rand_unitary_s4(4, seed=21)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim4_opt_a2_depth_gt0_uses_unitary_gate_s4_3():
    U = _rand_unitary_s4(4, seed=22)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim4_opt_a2_false_uses_basis_decomposer_s4_4():
    U = _rand_unitary_s4(4, seed=23)
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_opt_a2_autodetect_block_diagonal_s4_5():
    rng = np.random.default_rng(31)
    U0 = _rand_unitary_s4(4, seed=32)
    U1 = _rand_unitary_s4(4, seed=33)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_opt_a2_false_explicit_s4_6():
    U = _rand_unitary_s4(8, seed=34)
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_opt_a2_true_explicit_s4_7():
    U = _rand_unitary_s4(8, seed=35)
    circ = qs_decomposition(U, opt_a2=True)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_opt_a1_false_path_s4_8():
    U = _rand_unitary_s4(8, seed=36)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_deprecation_warning_for_arbitrary_callable_1q_s4_9():
    U = _rand_unitary_s4(2, seed=41)

    def my_decomp(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=my_decomp)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_deprecation_warning_for_arbitrary_callable_2q_s4_10():
    U = _rand_unitary_s4(4, seed=42)

    def my_decomp(mat):
        return TwoQubitBasisDecomposer(CXGate())(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_2q=my_decomp)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    np.testing.assert_allclose(_hs_overlap(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_demultiplex_all_opt_a1_s4_11():
    um0 = _rand_unitary_s4(2, seed=55)
    um1 = _rand_unitary_s4(2, seed=56)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='all')
    assert circ.num_qubits == 2
    M = np.zeros((4, 4), dtype=complex)
    M[:2, :2] = um0
    M[2:, 2:] = um1
    Ucirc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(M, Ucirc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_demultiplex_hermitian_product_uses_eigh_s4_12():
    um1 = _rand_unitary_s4(2, seed=57)
    um0 = um1
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='all')
    M = np.zeros((4, 4), dtype=complex)
    M[:2, :2] = um0
    M[2:, 2:] = um1
    np.testing.assert_allclose(_hs_overlap(M, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_demultiplex_non_hermitian_product_uses_schur_s4_13():
    um0 = _rand_unitary_s4(2, seed=58)
    um1 = _rand_unitary_s4(2, seed=59)
    prod = um0 @ um1.conj().T
    assert not np.allclose(prod, prod.conj().T, atol=1e-08)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='all')
    M = np.zeros((4, 4), dtype=complex)
    M[:2, :2] = um0
    M[2:, 2:] = um1
    np.testing.assert_allclose(_hs_overlap(M, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_no_qsd2q_returns_ccirc_s4_14():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    res = _apply_a2(qc)
    assert isinstance(res, QuantumCircuit)
    assert res.num_qubits == 2

def test_qsc_r2_apply_a2_single_qsd2q_renames_to_unitary_s4_15():
    U = _rand_unitary_s4(4, seed=61)
    qc = QuantumCircuit(2, name='qsd2q')
    qc.append(UnitaryGate(U), [0, 1])
    outer = QuantumCircuit(2)
    outer.append(qc.to_instruction(), [0, 1])
    res = _apply_a2(outer)
    assert isinstance(res, QuantumCircuit)
    names = [inst.operation.name for inst in res.data]
    assert 'Unitary' in names or 'unitary' in [n.lower() for n in names]

def test_qsc_r2_apply_a2_multiple_qsd2q_merges_s4_16():
    U1 = _rand_unitary_s4(4, seed=62)
    U2 = _rand_unitary_s4(4, seed=63)
    qc1 = QuantumCircuit(2, name='qsd2q')
    qc1.append(UnitaryGate(U1), [0, 1])
    qc2 = QuantumCircuit(2, name='qsd2q')
    qc2.append(UnitaryGate(U2), [0, 1])
    outer = QuantumCircuit(2)
    outer.append(qc1.to_instruction(), [0, 1])
    outer.append(qc2.to_instruction(), [0, 1])
    res = _apply_a2(outer)
    assert isinstance(res, QuantumCircuit)
    names = [inst.operation.name for inst in res.data]
    assert 'qsd2q' not in names

def test_qsc_r2_get_ucrz_default_no_final_cx_s4_17():
    angles = np.array([0.3, 0.7, 1.1, 0.0])
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    cx_count = sum((1 for inst in circ.data if inst.operation.name == 'cx'))
    assert cx_count == 3

def test_qsc_r2_get_ucrz_all_includes_final_cx_s4_18():
    angles = np.array([0.3, 0.7, 1.1, 0.5])
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert circ.num_qubits == 3
    cx_count = sum((1 for inst in circ.data if inst.operation.name == 'cx'))
    assert cx_count == 4

def test_qsc_r2_get_ucrz_zero_angles_skips_rz_s4_19():
    angles = np.zeros(4)
    circ = _get_ucrz(3, angles)
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 0

def test_qsc_r2_extract_multiplex_blocks_k0_s4_20():
    U = _rand_unitary_s4(4, seed=71)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    np.testing.assert_allclose(um00, U[:2, :2], atol=1e-12)
    np.testing.assert_allclose(um11, U[2:, 2:], atol=1e-12)
    np.testing.assert_allclose(um01, U[:2, 2:], atol=1e-12)
    np.testing.assert_allclose(um10, U[2:, :2], atol=1e-12)

def test_qsc_r2_extract_multiplex_blocks_k1_s4_21():
    U = _rand_unitary_s4(4, seed=72)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (2, 2)
    utensor = U.reshape((2,) * 4)
    utensor = np.moveaxis(utensor, 1, 0)
    utensor = np.moveaxis(utensor, 2, 2)
    utensor2 = U.reshape((2,) * 4)
    utensor2 = np.moveaxis(utensor2, 1, 0)
    utensor2 = np.moveaxis(utensor2, 3, 2)
    ud4 = utensor2.reshape(2, 2, 2, 2)
    np.testing.assert_allclose(um00, ud4[0, :, 0, :], atol=1e-12)
    np.testing.assert_allclose(um11, ud4[1, :, 1, :], atol=1e-12)
    np.testing.assert_allclose(um01, ud4[0, :, 1, :], atol=1e-12)
    np.testing.assert_allclose(um10, ud4[1, :, 0, :], atol=1e-12)

def test_qsc_r2_off_diagonals_are_zero_true_s4_22():
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True

def test_qsc_r2_off_diagonals_are_zero_false_s4_23():
    a = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(a, z) is False
    assert _off_diagonals_are_zero(z, a) is False

def test_qsc_r2_off_diagonals_are_zero_atol_boundary_s4_24():
    tiny = np.array([[1e-13, 0.0], [0.0, 1e-13]], dtype=complex)
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(tiny, z, atol=1e-12) is True
    big = np.array([[1e-06, 0.0], [0.0, 1e-06]], dtype=complex)
    assert _off_diagonals_are_zero(big, z, atol=1e-12) is False

def test_qsc_r2_block_zxz_decomp_identities_s4_25():
    U = _rand_unitary_s4(4, seed=81)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 2
    X = U[:n, :n]
    Y = U[:n, n:]
    U21 = U[n:, :n]
    U22 = U[n:, n:]
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), atol=1e-09)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), atol=1e-09)
    A1dg = A1.conj().T
    B_expected = 2 * (A1dg @ X) - np.eye(n)
    np.testing.assert_allclose(B, B_expected, atol=1e-09)
    assert A2.shape == (n, n)

def test_qsc_r2_closest_unitary_on_unitary_is_identity_s4_26():
    U = _rand_unitary_s4(4, seed=91)
    res = _closest_unitary(U)
    np.testing.assert_allclose(res, U, atol=1e-09)

def test_qsc_r2_closest_unitary_on_non_unitary_s4_27():
    rng = np.random.default_rng(92)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    res = _closest_unitary(M)
    np.testing.assert_allclose(res @ res.conj().T, np.eye(4), atol=1e-09)
    V, _, Wdg = scipy.linalg.svd(M)
    np.testing.assert_allclose(res, V @ Wdg, atol=1e-09)

def test_qsc_r2_dim8_differential_opt_a1_true_vs_false_s4_28():
    U = _rand_unitary_s4(8, seed=101)
    circ_a1 = qs_decomposition(U, opt_a1=True, opt_a2=False)
    circ_no_a1 = qs_decomposition(U, opt_a1=False, opt_a2=False)
    Ua = Operator(circ_a1).data
    Un = Operator(circ_no_a1).data
    np.testing.assert_allclose(_hs_overlap(U, Ua), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_hs_overlap(U, Un), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_hs_overlap(Ua, Un), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim2_identity_returns_empty_s4_29():
    circ = qs_decomposition(np.eye(2, dtype=complex))
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsc_r2_demultiplex_vmat_wmat_unitary_s4_30():
    um0 = _rand_unitary_s4(2, seed=121)
    um1 = _rand_unitary_s4(2, seed=122)
    _, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='all')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), atol=1e-09)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), atol=1e-09)
