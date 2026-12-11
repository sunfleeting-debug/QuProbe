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

def _rand_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_nonunitary(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(V.conj().T @ U)) / d

def test_qsc_r1_closest_unitary_nonunitary_input_s3_1():
    A = _rand_nonunitary(4, 7)
    res = _closest_unitary(A)
    V, S, Wdg = scipy.linalg.svd(A)
    expected = V @ Wdg
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(res @ res.conj().T, np.eye(4), rtol=1e-09, atol=1e-10)
    assert not np.allclose(res, A, atol=0.001)

def test_qsc_r1_closest_unitary_already_unitary_s3_2():
    U = _rand_unitary(4, 11)
    res = _closest_unitary(U)
    np.testing.assert_allclose(res, U, rtol=1e-09, atol=1e-10)

def test_qsc_r1_get_ucrz_only_w_vs_all_s3_3():
    angles = np.array([0.5, 0.25])
    circ_all = _get_ucrz(2, angles, _vw_type='all')
    circ_w = _get_ucrz(2, angles, _vw_type='only_w')
    n_cx_all = sum((1 for inst in circ_all.data if inst.operation.name == 'cx'))
    n_cx_w = sum((1 for inst in circ_w.data if inst.operation.name == 'cx'))
    assert n_cx_all == n_cx_w + 1

def test_qsc_r1_extract_multiplex_blocks_exact_s3_4():
    U = _rand_unitary(4, 23)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    halfdim = 2
    utensor = U.reshape((2,) * 4)
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    np.testing.assert_allclose(um00, ud4[0, :, 0, :], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(um11, ud4[1, :, 1, :], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(um01, ud4[0, :, 1, :], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(um10, ud4[1, :, 0, :], rtol=1e-12, atol=1e-13)

def test_qsc_r1_extract_multiplex_blocks_k1_s3_5():
    U = _rand_unitary(4, 29)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    halfdim = 2
    utensor = U.reshape((2,) * 4)
    utensor = np.moveaxis(utensor, 1, 0)
    utensor = np.moveaxis(utensor, 1 + 2, 2)
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    np.testing.assert_allclose(um00, ud4[0, :, 0, :], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(um11, ud4[1, :, 1, :], rtol=1e-12, atol=1e-13)

def test_qsc_r1_off_diagonals_are_zero_exact_s3_6():
    z = np.zeros((2, 2), dtype=complex)
    nz = np.array([[0.001, 0], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False
    tiny = np.array([[1e-15, 0], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(tiny, tiny) is True

def test_qsc_r1_demultiplex_reconstruction_s3_7():
    um0 = _rand_unitary(2, 31)
    um1 = _rand_unitary(2, 37)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    U = Operator(circ).data
    d = 4
    expected = np.zeros((d, d), dtype=complex)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    if i == k:
                        expected[i * 2 + j, k * 2 + l] = (um0 if i == 0 else um1)[j, l]
    np.testing.assert_allclose(U, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r1_demultiplex_only_w_only_v_s3_8():
    um0 = _rand_unitary(2, 41)
    um1 = _rand_unitary(2, 43)
    circ_w, vmat_w, wmat_w = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    circ_v, vmat_v, wmat_v = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    np.testing.assert_allclose(vmat_w @ vmat_w.conj().T, np.eye(2), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(wmat_w @ wmat_w.conj().T, np.eye(2), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(vmat_v @ vmat_v.conj().T, np.eye(2), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(wmat_v @ wmat_v.conj().T, np.eye(2), rtol=1e-08, atol=1e-09)

def test_qsc_r1_demultiplex_hermitian_branch_s3_9():
    um0 = _rand_unitary(2, 47)
    um1 = um0.copy()
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    U = Operator(circ).data
    d = 4
    expected = np.zeros((d, d), dtype=complex)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    if i == k:
                        expected[i * 2 + j, k * 2 + l] = um0[j, l]
    np.testing.assert_allclose(U, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r1_qs_decomposition_2q_general_unitary_s3_10():
    U = _rand_unitary(4, 53)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_1q_general_unitary_s3_11():
    U = _rand_unitary(2, 59)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_general_unitary_s3_12():
    U = _rand_unitary(8, 61)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_identity_s3_13():
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomposition_1q_identity_s3_14():
    circ = qs_decomposition(np.eye(2, dtype=complex))
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomposition_3q_diagonal_multiplex_s3_15():
    U0 = _rand_unitary(4, 71)
    U1 = _rand_unitary(4, 73)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_s3_16():
    U = _rand_unitary(8, 79)
    circ = qs_decomposition(U, opt_a1=False)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_s3_17():
    U = _rand_unitary(8, 83)
    circ = qs_decomposition(U, opt_a2=False)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_opt_a2_false_s3_18():
    U = _rand_unitary(4, 89)
    circ = qs_decomposition(U, opt_a2=False)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_opt_a1_false_s3_19():
    U = _rand_unitary(4, 97)
    circ = qs_decomposition(U, opt_a1=False)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_custom_decomposer_1q_s3_20():
    U = _rand_unitary(4, 101)
    dec1q = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(U, decomposer_1q=dec1q)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_custom_decomposer_2q_s3_21():
    U = _rand_unitary(4, 103)
    dec2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_2q=dec2q)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_1q_custom_decomposer_s3_22():
    U = _rand_unitary(2, 107)
    dec1q = OneQubitEulerDecomposer('U3')
    circ = qs_decomposition(U, decomposer_1q=dec1q)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_deprecated_callable_warns_s3_23():
    U = _rand_unitary(2, 109)

    def custom_1q(mat):
        return QuantumCircuit(1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, decomposer_1q=custom_1q)
        assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qsc_r1_qs_decomposition_opt_a1_deprecated_s3_24():
    U = _rand_unitary(4, 113)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, opt_a1=True)
        assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qsc_r1_qs_decomposition_opt_a2_deprecated_s3_25():
    U = _rand_unitary(4, 127)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, opt_a2=True)
        assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qsc_r1_qs_decomposition_phase_rich_2q_s3_26():
    theta = 0.37
    phi = 0.73
    RY = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    RZ = np.array([[np.exp(-1j * phi / 2), 0], [0, np.exp(1j * phi / 2)]], dtype=complex)
    U = np.kron(RY, RZ)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_phase_rich_3q_s3_27():
    theta = 0.37
    phi = 0.73
    RY = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    RZ = np.array([[np.exp(-1j * phi / 2), 0], [0, np.exp(1j * phi / 2)]], dtype=complex)
    U = np.kron(np.kron(RY, RZ), RY)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_closest_unitary_complex_phase_s3_28():
    A = np.array([[1j, 0], [0, 2j]], dtype=complex)
    res = _closest_unitary(A)
    expected = np.diag([1j, 1j])
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-10)

def test_qsc_r1_block_zxz_decomp_complex_phase_s3_29():
    U = _rand_unitary(4, 131)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert np.any(np.abs(A1.imag) > 1e-06)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(2), rtol=1e-08, atol=1e-09)

def test_qsc_r1_qs_decomposition_4q_general_unitary_s3_30():
    U = _rand_unitary(16, 137)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_4q_opt_a2_false_s3_31():
    U = _rand_unitary(16, 139)
    circ = qs_decomposition(U, opt_a2=False)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_4q_opt_a1_false_s3_32():
    U = _rand_unitary(16, 149)
    circ = qs_decomposition(U, opt_a1=False)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_4q_block_diagonal_s3_33():
    U0 = _rand_unitary(8, 151)
    U1 = _rand_unitary(8, 157)
    U = np.zeros((16, 16), dtype=complex)
    U[:8, :8] = U0
    U[8:, 8:] = U1
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_controlled_unitary_s3_34():
    U0 = np.eye(4, dtype=complex)
    U1 = _rand_unitary(4, 163)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_identity_opt_a2_false_s3_35():
    circ = qs_decomposition(np.eye(4, dtype=complex), opt_a2=False)
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomposition_1q_identity_opt_a1_false_s3_36():
    circ = qs_decomposition(np.eye(2, dtype=complex), opt_a1=False)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsc_r1_demultiplex_3q_s3_37():
    um0 = _rand_unitary(4, 167)
    um1 = _rand_unitary(4, 173)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    U = Operator(circ).data
    d = 8
    expected = np.zeros((d, d), dtype=complex)
    for i in range(2):
        for j in range(4):
            for k in range(2):
                for l in range(4):
                    if i == k:
                        expected[i * 4 + j, k * 4 + l] = (um0 if i == 0 else um1)[j, l]
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_3q_only_w_s3_38():
    um0 = _rand_unitary(4, 179)
    um1 = _rand_unitary(4, 181)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-07, atol=1e-08)

def test_qsc_r1_demultiplex_3q_only_v_s3_39():
    um0 = _rand_unitary(4, 191)
    um1 = _rand_unitary(4, 193)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-07, atol=1e-08)

def test_qsc_r1_demultiplex_ctrl_index_s3_40():
    um0 = _rand_unitary(2, 197)
    um1 = _rand_unitary(2, 199)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all', _ctrl_index=0)
    U = Operator(circ).data
    d = 4
    expected = np.zeros((d, d), dtype=complex)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    if j == l:
                        expected[i * 2 + j, k * 2 + l] = (um0 if j == 0 else um1)[i, k]
    np.testing.assert_allclose(U, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r1_get_ucrz_only_v_s3_41():
    angles = np.array([0.5, 0.25])
    circ = _get_ucrz(2, angles, _vw_type='only_v')
    n_cx = sum((1 for inst in circ.data if inst.operation.name == 'cx'))
    assert n_cx == 1

def test_qsc_r1_extract_multiplex_blocks_3q_s3_42():
    U = _rand_unitary(8, 211)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)

def test_qsc_r1_off_diagonals_are_zero_custom_atol_s3_43():
    a = np.array([[1e-05, 0], [0, 0]], dtype=complex)
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(a, z, atol=0.0001) is True
    assert _off_diagonals_are_zero(a, z, atol=1e-06) is False

def test_qsc_r1_qs_decomposition_2q_hermitian_s3_44():
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    U = np.kron(H, H)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_cnot_s3_45():
    U = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_swap_s3_46():
    U = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_toffoli_s3_47():
    U = np.eye(8, dtype=complex)
    U[6, 6] = 0
    U[7, 7] = 0
    U[6, 7] = 1
    U[7, 6] = 1
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_fredkin_s3_48():
    U = np.eye(8, dtype=complex)
    U[4, 4] = 1
    U[5, 5] = 0
    U[6, 6] = 0
    U[7, 7] = 1
    U[5, 6] = 1
    U[6, 5] = 1
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_phase_gate_s3_49():
    phi = 0.37
    U = np.diag([1, 1, 1, np.exp(1j * phi)]).astype(complex)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_nonhermitian_s3_50():
    U = _rand_unitary(4, 223)
    assert not np.allclose(U, U.conj().T, atol=0.001)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_nonhermitian_s3_51():
    U = _rand_unitary(8, 227)
    assert not np.allclose(U, U.conj().T, atol=0.001)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_adjoint_equivariance_s3_52():
    U = _rand_unitary(4, 229)
    circ = qs_decomposition(U.conj().T)
    U_circ = Operator(circ).data
    assert _hs_overlap(U.conj().T, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_conjugate_equivariance_s3_53():
    U = _rand_unitary(4, 233)
    circ = qs_decomposition(U.conj())
    U_circ = Operator(circ).data
    assert _hs_overlap(U.conj(), U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_transpose_equivariance_s3_54():
    U = _rand_unitary(4, 239)
    circ = qs_decomposition(U.T)
    U_circ = Operator(circ).data
    assert _hs_overlap(U.T, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_roundtrip_s3_55():
    U = _rand_unitary(4, 241)
    circ_fwd = qs_decomposition(U)
    circ_inv = qs_decomposition(U.conj().T)
    U_fwd = Operator(circ_fwd).data
    U_inv = Operator(circ_inv).data
    product = U_inv @ U_fwd
    assert _hs_overlap(np.eye(4), product) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_roundtrip_s3_56():
    U = _rand_unitary(8, 251)
    circ_fwd = qs_decomposition(U)
    circ_inv = qs_decomposition(U.conj().T)
    U_fwd = Operator(circ_fwd).data
    U_inv = Operator(circ_inv).data
    product = U_inv @ U_fwd
    assert _hs_overlap(np.eye(8), product) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_local_unitary_invariance_s3_57():
    U = _rand_unitary(4, 257)
    V = _rand_unitary(4, 263)
    U_transformed = V @ U @ V.conj().T
    circ = qs_decomposition(U_transformed)
    U_circ = Operator(circ).data
    assert _hs_overlap(U_transformed, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_pauli_transfer_s3_58():
    U = _rand_unitary(4, 269)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    paulis = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    d = 4
    for P in paulis:
        for Q in paulis:
            P2 = np.kron(P, np.eye(2, dtype=complex))
            Q2 = np.kron(Q, np.eye(2, dtype=complex))
            val_ref = np.real(np.trace(U.conj().T @ P2 @ U @ Q2)) / d
            val_circ = np.real(np.trace(U_circ.conj().T @ P2 @ U_circ @ Q2)) / d
            np.testing.assert_allclose(val_ref, val_circ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_pauli_transfer_s3_59():
    U = _rand_unitary(8, 271)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    paulis = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    d = 8
    for P in paulis:
        for Q in paulis:
            P3 = np.kron(np.kron(P, np.eye(2, dtype=complex)), np.eye(2, dtype=complex))
            Q3 = np.kron(np.kron(Q, np.eye(2, dtype=complex)), np.eye(2, dtype=complex))
            val_ref = np.real(np.trace(U.conj().T @ P3 @ U @ Q3)) / d
            val_circ = np.real(np.trace(U_circ.conj().T @ P3 @ U_circ @ Q3)) / d
            np.testing.assert_allclose(val_ref, val_circ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_odd_y_pauli_s3_60():
    U = _rand_unitary(4, 277)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    IY = np.kron(np.eye(2, dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex))
    state = U[:, 0]
    state_circ = U_circ[:, 0]
    val_ref = np.real(state.conj() @ IY @ state)
    val_circ = np.real(state_circ.conj() @ IY @ state_circ)
    np.testing.assert_allclose(val_ref, val_circ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_even_y_pauli_s3_61():
    U = _rand_unitary(4, 281)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    YY = np.kron(np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex))
    state = U[:, 0]
    state_circ = U_circ[:, 0]
    val_ref = np.real(state.conj() @ YY @ state)
    val_circ = np.real(state_circ.conj() @ YY @ state_circ)
    np.testing.assert_allclose(val_ref, val_circ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_entangled_state_s3_62():
    U = _rand_unitary(4, 283)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    out_ref = U @ bell
    out_circ = U_circ @ bell
    np.testing.assert_allclose(np.outer(out_ref, out_ref.conj()), np.outer(out_circ, out_circ.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_entangled_state_s3_63():
    U = _rand_unitary(8, 293)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    ghz = np.zeros(8, dtype=complex)
    ghz[0] = 1 / np.sqrt(2)
    ghz[7] = 1 / np.sqrt(2)
    out_ref = U @ ghz
    out_circ = U_circ @ ghz
    np.testing.assert_allclose(np.outer(out_ref, out_ref.conj()), np.outer(out_circ, out_circ.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_density_matrix_action_s3_64():
    U = _rand_unitary(4, 307)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    rng = np.random.default_rng(311)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    out_ref = U @ rho @ U.conj().T
    out_circ = U_circ @ rho @ U_circ.conj().T
    np.testing.assert_allclose(out_ref, out_circ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_density_matrix_action_s3_65():
    U = _rand_unitary(8, 313)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    rng = np.random.default_rng(317)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    out_ref = U @ rho @ U.conj().T
    out_circ = U_circ @ rho @ U_circ.conj().T
    np.testing.assert_allclose(out_ref, out_circ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_noncommuting_pair_s3_66():
    U = _rand_unitary(4, 331)
    V = _rand_unitary(4, 337)
    assert not np.allclose(U @ V, V @ U, atol=0.001)
    circ_U = qs_decomposition(U)
    circ_V = qs_decomposition(V)
    U_circ = Operator(circ_U).data
    V_circ = Operator(circ_V).data
    comm_ref = U @ V - V @ U
    comm_circ = U_circ @ V_circ - V_circ @ U_circ
    np.testing.assert_allclose(np.linalg.norm(comm_ref), np.linalg.norm(comm_circ), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_asymmetric_s3_67():
    A = _rand_unitary(2, 347)
    B = _rand_unitary(2, 349)
    U = np.kron(A, B)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_asymmetric_s3_68():
    A = _rand_unitary(2, 353)
    B = _rand_unitary(2, 359)
    C = _rand_unitary(2, 367)
    U = np.kron(np.kron(A, B), C)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_swap_qubit_asymmetry_s3_69():
    U = _rand_unitary(4, 373)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U_swapped = SWAP @ U @ SWAP
    assert not np.allclose(U, U_swapped, atol=0.001)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_controlled_phase_s3_70():
    phi = 0.37
    U = np.diag([1, 1, 1, np.exp(1j * phi)]).astype(complex)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_controlled_ry_s3_71():
    theta = 0.73
    RY = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    U = np.eye(4, dtype=complex)
    U[2:, 2:] = RY
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_controlled_rz_s3_72():
    theta = 0.37
    RZ = np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=complex)
    U = np.eye(4, dtype=complex)
    U[2:, 2:] = RZ
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_controlled_s_s3_73():
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    U = np.eye(4, dtype=complex)
    U[2:, 2:] = S
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_controlled_t_s3_74():
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    U = np.eye(4, dtype=complex)
    U[2:, 2:] = T
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_phase_rich_non_clifford_s3_75():
    theta = 0.37
    phi = 0.73
    RY = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    RZ = np.array([[np.exp(-1j * phi / 2), 0], [0, np.exp(1j * phi / 2)]], dtype=complex)
    U = np.kron(RY, RZ)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_phase_rich_non_clifford_s3_76():
    theta = 0.37
    phi = 0.73
    RY = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    RZ = np.array([[np.exp(-1j * phi / 2), 0], [0, np.exp(1j * phi / 2)]], dtype=complex)
    U = np.kron(np.kron(RY, RZ), RY)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_complex_phase_statevector_s3_77():
    U = _rand_unitary(4, 379)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0, 0], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    out_ref = U @ psi
    out_circ = U_circ @ psi
    np.testing.assert_allclose(np.outer(out_ref, out_ref.conj()), np.outer(out_circ, out_circ.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_complex_phase_statevector_s3_78():
    U = _rand_unitary(8, 383)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1 / np.sqrt(2)
    psi[7] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    out_ref = U @ psi
    out_circ = U_circ @ psi
    np.testing.assert_allclose(np.outer(out_ref, out_ref.conj()), np.outer(out_circ, out_circ.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_hermitian_input_s3_79():
    U = _rand_unitary(4, 389)
    U = (U + U.conj().T) / 2
    U = _closest_unitary(U)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_symmetric_input_s3_80():
    U = _rand_unitary(4, 397)
    U = U @ U.T
    U = _closest_unitary(U)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_real_input_s3_81():
    rng = np.random.default_rng(401)
    A = rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    circ = qs_decomposition(Q.astype(complex))
    U_circ = Operator(circ).data
    assert _hs_overlap(Q.astype(complex), U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_diagonal_input_s3_82():
    phases = np.array([0.1, 0.2, 0.3, 0.4])
    U = np.diag(np.exp(1j * phases)).astype(complex)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_diagonal_input_s3_83():
    phases = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    U = np.diag(np.exp(1j * phases)).astype(complex)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_identity_like_s3_84():
    U = np.eye(4, dtype=complex) + 1e-13 * np.ones((4, 4), dtype=complex)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2

def test_qsc_r1_qs_decomposition_1q_phase_gate_s3_85():
    U = np.array([[1, 0], [0, np.exp(1j * 0.37)]], dtype=complex)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_1q_nonhermitian_s3_86():
    U = _rand_unitary(2, 409)
    assert not np.allclose(U, U.conj().T, atol=0.001)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_1q_adjoint_equivariance_s3_87():
    U = _rand_unitary(2, 419)
    circ = qs_decomposition(U.conj().T)
    U_circ = Operator(circ).data
    assert _hs_overlap(U.conj().T, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_1q_roundtrip_s3_88():
    U = _rand_unitary(2, 421)
    circ_fwd = qs_decomposition(U)
    circ_inv = qs_decomposition(U.conj().T)
    U_fwd = Operator(circ_fwd).data
    U_inv = Operator(circ_inv).data
    product = U_inv @ U_fwd
    assert _hs_overlap(np.eye(2), product) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_1q_pauli_transfer_s3_89():
    U = _rand_unitary(2, 431)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    paulis = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    d = 2
    for P in paulis:
        for Q in paulis:
            val_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
            val_circ = np.real(np.trace(U_circ.conj().T @ P @ U_circ @ Q)) / d
            np.testing.assert_allclose(val_ref, val_circ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_1q_odd_y_pauli_s3_90():
    U = _rand_unitary(2, 433)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    state = U[:, 0]
    state_circ = U_circ[:, 0]
    val_ref = np.real(state.conj() @ Y @ state)
    val_circ = np.real(state_circ.conj() @ Y @ state_circ)
    np.testing.assert_allclose(val_ref, val_circ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_1q_complex_phase_statevector_s3_91():
    U = _rand_unitary(2, 439)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    out_ref = U @ psi
    out_circ = U_circ @ psi
    np.testing.assert_allclose(np.outer(out_ref, out_ref.conj()), np.outer(out_circ, out_circ.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_1q_density_matrix_action_s3_92():
    U = _rand_unitary(2, 443)
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    rng = np.random.default_rng(449)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    out_ref = U @ rho @ U.conj().T
    out_circ = U_circ @ rho @ U_circ.conj().T
    np.testing.assert_allclose(out_ref, out_circ, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_1q_local_unitary_invariance_s3_93():
    U = _rand_unitary(2, 457)
    V = _rand_unitary(2, 461)
    U_transformed = V @ U @ V.conj().T
    circ = qs_decomposition(U_transformed)
    U_circ = Operator(circ).data
    assert _hs_overlap(U_transformed, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_1q_conjugate_equivariance_s3_94():
    U = _rand_unitary(2, 463)
    circ = qs_decomposition(U.conj())
    U_circ = Operator(circ).data
    assert _hs_overlap(U.conj(), U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_1q_transpose_equivariance_s3_95():
    U = _rand_unitary(2, 467)
    circ = qs_decomposition(U.T)
    U_circ = Operator(circ).data
    assert _hs_overlap(U.T, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_controlled_u_s3_96():
    U1 = _rand_unitary(2, 479)
    U = np.eye(4, dtype=complex)
    U[2:, 2:] = U1
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_3q_controlled_u_s3_97():
    U2 = _rand_unitary(4, 487)
    U = np.eye(8, dtype=complex)
    U[4:, 4:] = U2
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

def test_qsc_r1_qs_decomposition_2q_swap_controlled_s3_98():
    U = np.eye(4, dtype=complex)
    U[2, 2] = 0
    U[3, 3] = 0
    U[2, 3] = 1
    U[3, 2] = 1
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    assert _hs_overlap(U, U_circ) > 1 - 1e-06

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

def _hs_overlap_s4(U, V):
    d = U.shape[0]
    return abs(np.trace(V.conj().T @ U)) / d

def test_qsc_r2_identity_returns_empty_circuit_s4_1():
    for d in (2, 4, 8):
        mat = np.eye(d, dtype=complex)
        circ = qs_decomposition(mat)
        assert isinstance(circ, QuantumCircuit)
        assert circ.num_qubits == int(np.log2(d))
        assert len(circ.data) == 0
        op = Operator(circ).data
        np.testing.assert_allclose(op, np.eye(d), rtol=1e-09, atol=1e-09)

def test_qsc_r2_dim2_default_decomposer_s4_2():
    U = _rand_unitary_s4(2, seed=11)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    op = Operator(circ).data
    assert _hs_overlap_s4(U, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_dim2_explicit_decomposer_s4_3():
    U = _rand_unitary_s4(2, seed=12)
    dec = OneQubitEulerDecomposer()
    circ = qs_decomposition(U, decomposer_1q=dec)
    op = Operator(circ).data
    assert _hs_overlap_s4(U, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_dim4_depth_gt0_opt_a2_false_uses_basis_decomposer_s4_4():
    U = _rand_unitary_s4(4, seed=22)
    circ = qs_decomposition(U, opt_a2=False, _depth=1)
    assert circ.num_qubits == 2
    op = Operator(circ).data
    assert _hs_overlap_s4(U, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_dim4_default_opt_a2_none_depth0_s4_5():
    U = _rand_unitary_s4(4, seed=23)
    circ = qs_decomposition(U)
    op = Operator(circ).data
    assert _hs_overlap_s4(U, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_opt_a2_autodetect_block_diagonal_returns_demultiplex_s4_6():
    U0 = _rand_unitary_s4(4, seed=31)
    U1 = _rand_unitary_s4(4, seed=32)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = U0
    mat[4:, 4:] = U1
    circ = qs_decomposition(mat, opt_a2=None)
    assert circ.num_qubits == 3
    op = Operator(circ).data
    assert _hs_overlap_s4(mat, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_opt_a2_false_explicit_block_diagonal_s4_7():
    U0 = _rand_unitary_s4(4, seed=33)
    U1 = _rand_unitary_s4(4, seed=34)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = U0
    mat[4:, 4:] = U1
    circ = qs_decomposition(mat, opt_a2=False)
    assert circ.num_qubits == 3
    op = Operator(circ).data
    assert _hs_overlap_s4(mat, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_opt_a2_autodetect_generic_8x8_s4_8():
    U = _rand_unitary_s4(8, seed=35)
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    op = Operator(circ).data
    assert _hs_overlap_s4(U, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_opt_a2_true_generic_8x8_s4_9():
    U = _rand_unitary_s4(8, seed=36)
    circ = qs_decomposition(U, opt_a2=True)
    assert circ.num_qubits == 3
    op = Operator(circ).data
    assert _hs_overlap_s4(U, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_opt_a1_false_path_s4_10():
    U = _rand_unitary_s4(8, seed=37)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert circ.num_qubits == 3
    op = Operator(circ).data
    assert _hs_overlap_s4(U, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_deprecation_warning_custom_callable_s4_11():
    U = _rand_unitary_s4(2, seed=41)

    def custom_1q(mat):
        return QuantumCircuit(1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(U, decomposer_1q=custom_1q)
        dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep) >= 1

def test_qsc_r2_apply_a2_no_qsd2q_returns_unchanged_s4_12():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    res = _apply_a2(qc)
    assert isinstance(res, QuantumCircuit)
    op_in = Operator(qc).data
    op_out = Operator(res).data
    assert _hs_overlap_s4(op_in, op_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_apply_a2_single_qsd2q_renamed_to_unitary_s4_13():
    U = _rand_unitary_s4(4, seed=51)
    qc = QuantumCircuit(2, name='qsd2q')
    qc.append(UnitaryGate(U), [0, 1])
    outer = QuantumCircuit(2)
    outer.append(qc.to_instruction(), [0, 1])
    res = _apply_a2(outer)
    assert isinstance(res, QuantumCircuit)
    names = [inst.operation.name for inst in res.data]
    assert 'qsd2q' not in names
    assert 'Unitary' in names
    op_in = Operator(outer).data
    op_out = Operator(res).data
    assert _hs_overlap_s4(op_in, op_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_apply_a2_multiple_qsd2q_merges_s4_14():
    U1 = _rand_unitary_s4(4, seed=61)
    U2 = _rand_unitary_s4(4, seed=62)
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
    op_in = Operator(outer).data
    op_out = Operator(res).data
    assert _hs_overlap_s4(op_in, op_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_apply_a2_three_qsd2q_merges_s4_15():
    Us = [_rand_unitary_s4(4, seed=70 + i) for i in range(3)]
    outer = QuantumCircuit(2)
    for U in Us:
        qc = QuantumCircuit(2, name='qsd2q')
        qc.append(UnitaryGate(U), [0, 1])
        outer.append(qc.to_instruction(), [0, 1])
    res = _apply_a2(outer)
    names = [inst.operation.name for inst in res.data]
    assert 'qsd2q' not in names
    op_in = Operator(outer).data
    op_out = Operator(res).data
    assert _hs_overlap_s4(op_in, op_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_qs_decomposition_3q_matches_operator_s4_16():
    U = _rand_unitary_s4(8, seed=81)
    circ = qs_decomposition(U)
    op = Operator(circ).data
    assert _hs_overlap_s4(U, op) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_qs_decomposition_adjoint_equivariance_s4_17():
    U = _rand_unitary_s4(4, seed=82)
    circ = qs_decomposition(U)
    circ_dag = qs_decomposition(U.conj().T)
    op = Operator(circ).data
    op_dag = Operator(circ_dag).data
    assert _hs_overlap_s4(op.conj().T, op_dag) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_qs_decomposition_action_on_plus_state_s4_18():
    U = _rand_unitary_s4(4, seed=83)
    circ = qs_decomposition(U)
    plus = np.ones(4, dtype=complex) / 2.0
    out_circ = Operator(circ).data @ plus
    out_ref = U @ plus
    overlap = abs(np.vdot(out_ref, out_circ)) / (np.linalg.norm(out_ref) * np.linalg.norm(out_circ))
    assert overlap == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_apply_a2_asymmetric_2q_s4_19():
    rng = np.random.default_rng(91)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert not np.allclose(U, swap @ U @ swap, atol=1e-06)
    qc = QuantumCircuit(2, name='qsd2q')
    qc.append(UnitaryGate(U), [0, 1])
    outer = QuantumCircuit(2)
    outer.append(qc.to_instruction(), [0, 1])
    res = _apply_a2(outer)
    op_in = Operator(outer).data
    op_out = Operator(res).data
    assert _hs_overlap_s4(op_in, op_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_get_ucrz_all_vw_type_s4_20():
    angles = np.array([0.3, 0.7, 1.1, 0.2])
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert circ.num_qubits == 3
    names = {inst.operation.name for inst in circ.data}
    assert 'rz' in names
    assert 'cx' in names

def test_qsc_r2_get_ucrz_only_w_s4_21():
    angles = np.array([0.3, 0.7, 1.1, 0.2])
    circ = _get_ucrz(3, angles, _vw_type='only_w')
    assert circ.num_qubits == 3
    names = {inst.operation.name for inst in circ.data}
    assert 'rz' in names

def test_qsc_r2_get_ucrz_only_v_s4_22():
    angles = np.array([0.3, 0.7, 1.1, 0.2])
    circ = _get_ucrz(3, angles, _vw_type='only_v')
    assert circ.num_qubits == 3
    names = {inst.operation.name for inst in circ.data}
    assert 'rz' in names

def test_qsc_r2_extract_multiplex_blocks_k_nonzero_s4_23():
    U = _rand_unitary_s4(4, seed=101)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    all_entries = np.concatenate([um00.ravel(), um11.ravel(), um01.ravel(), um10.ravel()])
    assert all_entries.shape[0] == 16

def test_qsc_r2_extract_multiplex_blocks_k_zero_s4_24():
    U = _rand_unitary_s4(4, seed=102)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U[:2, :2], rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(um11, U[2:, 2:], rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(um01, U[:2, 2:], rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(um10, U[2:, :2], rtol=1e-09, atol=1e-09)

def test_qsc_r2_off_diagonals_are_zero_true_s4_25():
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True

def test_qsc_r2_off_diagonals_are_zero_false_s4_26():
    a = np.array([[0, 0.001], [0, 0]], dtype=complex)
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(a, z) is False

def test_qsc_r2_off_diagonals_are_zero_atol_s4_27():
    a = np.array([[0, 1e-13], [0, 0]], dtype=complex)
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(a, z, atol=1e-12) is True

def test_qsc_r2_closest_unitary_is_unitary_s4_28():
    rng = np.random.default_rng(111)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(A)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-09, atol=1e-09)

def test_qsc_r2_block_zxz_decomp_reconstruction_s4_29():
    U = _rand_unitary_s4(4, seed=121)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (2, 2)
    assert A2.shape == (2, 2)
    assert B.shape == (2, 2)
    assert C.shape == (2, 2)
    np.testing.assert_allclose(A1.conj().T @ A1, np.eye(2), rtol=1e-08, atol=1e-08)
    np.testing.assert_allclose(C.conj().T @ C, np.eye(2), rtol=1e-08, atol=1e-08)

def test_qsc_r2_demultiplex_reconstruction_s4_30():
    U0 = _rand_unitary_s4(2, seed=131)
    U1 = _rand_unitary_s4(2, seed=132)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-07, atol=1e-07)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-07, atol=1e-07)

def test_qsc_r2_demultiplex_only_w_s4_31():
    U0 = _rand_unitary_s4(2, seed=141)
    U1 = _rand_unitary_s4(2, seed=142)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    assert circ.num_qubits == 2

def test_qsc_r2_demultiplex_only_v_s4_32():
    U0 = _rand_unitary_s4(2, seed=151)
    U1 = _rand_unitary_s4(2, seed=152)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    assert circ.num_qubits == 2

def test_qsc_r2_qs_decomposition_4q_s4_33():
    U = _rand_unitary_s4(16, seed=161)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 4
    op = Operator(circ).data
    assert _hs_overlap_s4(U, op) == pytest.approx(1.0, abs=1e-05)

def test_qsc_r2_opt_a1_differential_consistency_s4_34():
    U = _rand_unitary_s4(8, seed=171)
    circ_a1 = qs_decomposition(U, opt_a1=True, opt_a2=True)
    circ_no_a1 = qs_decomposition(U, opt_a1=False, opt_a2=True)
    op_a1 = Operator(circ_a1).data
    op_no_a1 = Operator(circ_no_a1).data
    assert _hs_overlap_s4(U, op_a1) == pytest.approx(1.0, abs=1e-06)
    assert _hs_overlap_s4(U, op_no_a1) == pytest.approx(1.0, abs=1e-06)
    assert _hs_overlap_s4(op_a1, op_no_a1) == pytest.approx(1.0, abs=1e-06)
