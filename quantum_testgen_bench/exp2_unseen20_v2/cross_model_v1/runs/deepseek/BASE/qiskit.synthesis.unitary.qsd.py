from __future__ import annotations

# === Segment 0 ===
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

def _random_unitary(dim, seed=42):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.abs(d)
    return q * ph

def _assert_unitary_close(mat, expected, atol=1e-08):
    assert mat.shape == expected.shape
    assert np.allclose(mat, expected, atol=atol)

def _circuit_unitary(circ):
    return Operator(circ).data

def test_closest_unitary_returns_exact_unitary_for_unitary_input_s0_1():
    u = _random_unitary(4, seed=1)
    out = _closest_unitary(u)
    _assert_unitary_close(out, u, atol=1e-10)
    assert np.allclose(out.conj().T @ out, np.eye(4), atol=1e-10)

def test_closest_unitary_projects_nonunitary_to_unitary_s0_2():
    rng = np.random.default_rng(7)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    out = _closest_unitary(mat)
    assert np.allclose(out.conj().T @ out, np.eye(4), atol=1e-10)
    v, _, wdg = scipy.linalg.svd(mat)
    expected = v @ wdg
    _assert_unitary_close(out, expected, atol=1e-10)

def test_block_zxz_decomp_identity_s0_3():
    u = np.eye(4, dtype=complex)
    a1, a2, b, c = _block_zxz_decomp(u)
    assert np.allclose(a1.conj().T @ a1, np.eye(2), atol=1e-10)
    assert np.allclose(a2.conj().T @ a2, np.eye(2), atol=1e-10)
    assert np.allclose(c.conj().T @ c, np.eye(2), atol=1e-10)

def test_extract_multiplex_blocks_diagonal_matrix_s0_4():
    a = _random_unitary(2, seed=3)
    b = _random_unitary(2, seed=4)
    mat = np.zeros((4, 4), dtype=complex)
    mat[:2, :2] = a
    mat[2:, 2:] = b
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    _assert_unitary_close(um00, a, atol=1e-10)
    _assert_unitary_close(um11, b, atol=1e-10)
    assert np.allclose(um01, 0, atol=1e-10)
    assert np.allclose(um10, 0, atol=1e-10)
    assert _off_diagonals_are_zero(um01, um10)

def test_extract_multiplex_blocks_general_unitary_has_nonzero_offdiag_s0_5():
    u = _random_unitary(4, seed=5)
    um00, um11, um01, um10 = _extract_multiplex_blocks(u, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    recon = np.block([[um00, um01], [um10, um11]])
    _assert_unitary_close(recon, u, atol=1e-10)
    assert not _off_diagonals_are_zero(um01, um10)

def test_extract_multiplex_blocks_three_qubits_s0_6():
    u = _random_unitary(8, seed=6)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(u, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)

def test_off_diagonals_are_zero_tolerance_s0_7():
    z = np.zeros((2, 2), dtype=complex)
    small = np.full((2, 2), 1e-13, dtype=complex)
    big = np.full((2, 2), 1e-06, dtype=complex)
    assert _off_diagonals_are_zero(z, z)
    assert _off_diagonals_are_zero(small, small)
    assert not _off_diagonals_are_zero(big, z)
    assert not _off_diagonals_are_zero(z, big)

def test_get_ucrz_identity_angles_s0_8():
    angles = [0.0, 0.0, 0.0, 0.0]
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    u = _circuit_unitary(circ)
    assert np.allclose(u.conj().T @ u, np.eye(8), atol=1e-10)

def test_get_ucrz_nonzero_angles_is_unitary_s0_9():
    angles = [0.1, -0.2, 0.3, -0.4]
    circ = _get_ucrz(3, angles)
    u = _circuit_unitary(circ)
    assert np.allclose(u.conj().T @ u, np.eye(8), atol=1e-10)

def test_get_ucrz_vw_type_all_adds_final_cx_s0_10():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ_default = _get_ucrz(3, angles)
    circ_all = _get_ucrz(3, angles, _vw_type='all')
    cx_default = sum((1 for inst in circ_default.data if inst.operation.name == 'cx'))
    cx_all = sum((1 for inst in circ_all.data if inst.operation.name == 'cx'))
    assert cx_all == cx_default + 1

def test_get_ucrz_two_qubits_s0_11():
    angles = [0.5, -0.5]
    circ = _get_ucrz(2, angles)
    assert circ.num_qubits == 2
    u = _circuit_unitary(circ)
    assert np.allclose(u.conj().T @ u, np.eye(4), atol=1e-10)

def test_demultiplex_reconstructs_multiplexer_s0_12():
    um0 = _random_unitary(2, seed=10)
    um1 = _random_unitary(2, seed=11)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 2
    u = _circuit_unitary(circ)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um0
    expected[2:, 2:] = um1
    _assert_unitary_close(u, expected, atol=1e-08)

def test_demultiplex_returns_unitary_v_and_w_s0_13():
    um0 = _random_unitary(2, seed=12)
    um1 = _random_unitary(2, seed=13)
    _, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False)
    assert np.allclose(vmat.conj().T @ vmat, np.eye(2), atol=1e-10)
    assert np.allclose(wmat.conj().T @ wmat, np.eye(2), atol=1e-10)

def test_demultiplex_vw_type_only_w_s0_14():
    um0 = _random_unitary(2, seed=14)
    um1 = _random_unitary(2, seed=15)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False, _vw_type='only_w')
    assert circ.num_qubits == 2
    u = _circuit_unitary(circ)
    assert np.allclose(u.conj().T @ u, np.eye(4), atol=1e-08)

def test_demultiplex_vw_type_only_v_s0_15():
    um0 = _random_unitary(2, seed=16)
    um1 = _random_unitary(2, seed=17)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False, _vw_type='only_v')
    assert circ.num_qubits == 2
    u = _circuit_unitary(circ)
    assert np.allclose(u.conj().T @ u, np.eye(4), atol=1e-08)

def test_demultiplex_hermitian_product_branch_s0_16():
    um = _random_unitary(2, seed=18)
    circ, _, _ = _demultiplex(um, um, opt_a1=False, opt_a2=False)
    u = _circuit_unitary(circ)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um
    expected[2:, 2:] = um
    _assert_unitary_close(u, expected, atol=1e-08)

def test_qs_decomposition_1q_identity_s0_17():
    circ = qs_decomposition(np.eye(2, dtype=complex))
    assert circ.num_qubits == 1
    _assert_unitary_close(_circuit_unitary(circ), np.eye(2), atol=1e-10)

def test_qs_decomposition_1q_random_unitary_s0_18():
    u = _random_unitary(2, seed=20)
    circ = qs_decomposition(u)
    assert circ.num_qubits == 1
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-08)

def test_qs_decomposition_1q_with_custom_decomposer_s0_19():
    u = _random_unitary(2, seed=21)
    decomp = OneQubitEulerDecomposer(basis='ZXZ')
    circ = qs_decomposition(u, decomposer_1q=decomp)
    assert circ.num_qubits == 1
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-08)

def test_qs_decomposition_2q_identity_s0_20():
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    _assert_unitary_close(_circuit_unitary(circ), np.eye(4), atol=1e-10)

def test_qs_decomposition_2q_random_unitary_s0_21():
    u = _random_unitary(4, seed=22)
    circ = qs_decomposition(u)
    assert circ.num_qubits == 2
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-08)

def test_qs_decomposition_2q_with_custom_decomposer_s0_22():
    u = _random_unitary(4, seed=23)
    decomp = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(u, decomposer_2q=decomp)
    assert circ.num_qubits == 2
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-08)

def test_qs_decomposition_2q_cx_gate_s0_23():
    cx = CXGate().to_matrix()
    circ = qs_decomposition(cx)
    assert circ.num_qubits == 2
    _assert_unitary_close(_circuit_unitary(circ), cx, atol=1e-08)

def test_qs_decomposition_3q_identity_s0_24():
    circ = qs_decomposition(np.eye(8, dtype=complex))
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), np.eye(8), atol=1e-10)

def test_qs_decomposition_3q_random_unitary_s0_25():
    u = _random_unitary(8, seed=24)
    circ = qs_decomposition(u)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_block_diagonal_s0_26():
    a = _random_unitary(4, seed=25)
    b = _random_unitary(4, seed=26)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = a
    mat[4:, 4:] = b
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), mat, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_s0_27():
    u = _random_unitary(8, seed=27)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a2_false_s0_28():
    u = _random_unitary(8, seed=28)
    circ = qs_decomposition(u, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_deprecation_opt_a1_s0_29():
    u = _random_unitary(4, seed=29)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(u, opt_a1=True)
    dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert len(dep) >= 1

def test_qs_decomposition_deprecation_opt_a2_s0_30():
    u = _random_unitary(4, seed=30)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(u, opt_a2=True)
    dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert len(dep) >= 1

def test_qs_decomposition_deprecation_custom_callable_s0_31():
    u = _random_unitary(2, seed=31)

    def custom_decomp(mat):
        return QuantumCircuit(1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(u, decomposer_1q=custom_decomp)
    dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert len(dep) >= 1

def test_apply_a2_no_qsd2q_gates_s0_32():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    _assert_unitary_close(_circuit_unitary(out), _circuit_unitary(qc), atol=1e-10)

def test_apply_a2_single_qsd2q_gate_s0_33():
    u = _random_unitary(4, seed=32)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(u), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    _assert_unitary_close(_circuit_unitary(out), u, atol=1e-08)

def test_apply_a2_two_qsd2q_gates_s0_34():
    u1 = _random_unitary(4, seed=33)
    u2 = _random_unitary(4, seed=34)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(u1), [0, 1])
    qc.append(UnitaryGate(u2), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    _assert_unitary_close(_circuit_unitary(out), u2 @ u1, atol=1e-06)

def test_qs_decomposition_3q_opt_a2_true_s0_35():
    u = _random_unitary(8, seed=35)
    circ = qs_decomposition(u, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_custom_decomposers_s0_36():
    u = _random_unitary(8, seed=37)
    decomp_1q = OneQubitEulerDecomposer(basis='ZXZ')
    decomp_2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(u, decomposer_1q=decomp_1q, decomposer_2q=decomp_2q)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_true_s0_37():
    u = _random_unitary(8, seed=38)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_true_opt_a2_false_s0_38():
    u = _random_unitary(8, seed=39)
    circ = qs_decomposition(u, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

def test_qs_decomposition_3q_opt_a1_false_opt_a2_false_s0_131():
    u = _random_unitary(8, seed=40)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close(_circuit_unitary(circ), u, atol=1e-06)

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

def _random_unitary_s1(dim, seed=42):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.abs(d)
    return q * ph

def _circuit_unitary_s1(circ):
    return Operator(circ).data

def _assert_unitary_close_s1(mat, expected, atol=1e-08):
    assert mat.shape == expected.shape
    assert np.allclose(mat, expected, atol=atol)

def test_qs_decomposition_single_qubit_matches_input_s1_1():
    mat = _random_unitary_s1(2, seed=7)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-08)

def test_qs_decomposition_two_qubit_default_options_s1_2():
    mat = _random_unitary_s1(4, seed=11)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-08)

def test_qs_decomposition_two_qubit_opt_a1_only_s1_3():
    mat = _random_unitary_s1(4, seed=13)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-08)

def test_qs_decomposition_two_qubit_opt_a2_only_s1_4():
    mat = _random_unitary_s1(4, seed=17)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True)
    assert circ.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-08)

def test_qs_decomposition_two_qubit_both_opts_disabled_s1_5():
    mat = _random_unitary_s1(4, seed=19)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-08)

def test_qs_decomposition_three_qubit_default_s1_6():
    mat = _random_unitary_s1(8, seed=23)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-07)

def test_qs_decomposition_three_qubit_no_optimizations_s1_7():
    mat = _random_unitary_s1(8, seed=29)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-07)

def test_qs_decomposition_three_qubit_opt_a1_only_s1_8():
    mat = _random_unitary_s1(8, seed=31)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-07)

def test_qs_decomposition_three_qubit_opt_a2_only_s1_9():
    mat = _random_unitary_s1(8, seed=37)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-07)

def test_qs_decomposition_controlled_block_diagonal_skips_a2_s1_10():
    u0 = _random_unitary_s1(2, seed=41)
    u1 = _random_unitary_s1(2, seed=43)
    mat = np.zeros((4, 4), dtype=complex)
    mat[:2, :2] = u0
    mat[2:, 2:] = u1
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-08)

def test_qs_decomposition_identity_and_diagonal_s1_11():
    ident = np.eye(4, dtype=complex)
    circ = qs_decomposition(ident)
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), ident, atol=1e-08)
    diag = np.diag([1.0, -1.0, 1j, -1j]).astype(complex)
    circ_d = qs_decomposition(diag)
    _assert_unitary_close_s1(_circuit_unitary_s1(circ_d), diag, atol=1e-08)

def test_qs_decomposition_custom_one_qubit_decomposer_s1_12():
    mat = _random_unitary_s1(4, seed=47)
    decomposer = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=decomposer)
    assert circ.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-08)

def test_qs_decomposition_custom_two_qubit_decomposer_s1_13():
    mat = _random_unitary_s1(4, seed=53)
    basis = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=basis)
    assert circ.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-08)

def test_qs_decomposition_deprecated_callable_decomposers_warn_s1_14():
    mat = _random_unitary_s1(4, seed=59)
    decomposer_1q = OneQubitEulerDecomposer('ZXZ')
    basis = TwoQubitBasisDecomposer(CXGate())

    def callable_1q(m):
        return decomposer_1q(m)

    def callable_2q(m):
        return basis(m)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(mat, decomposer_1q=callable_1q, decomposer_2q=callable_2q)
    assert circ.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(circ), mat, atol=1e-08)
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_apply_a2_no_two_qubit_gates_returns_equivalent_circuit_s1_15():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(out), _circuit_unitary_s1(qc), atol=1e-08)

def test_apply_a2_two_two_qubit_gates_rolls_diagonal_s1_16():
    mat1 = _random_unitary_s1(4, seed=67)
    mat2 = _random_unitary_s1(4, seed=71)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(mat1), [0, 1])
    qc.append(UnitaryGate(mat2), [0, 1])
    expected = mat2 @ mat1
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    _assert_unitary_close_s1(_circuit_unitary_s1(out), expected, atol=1e-07)
    names = [instr.operation.name for instr in out.data]
    assert 'qsd2q' not in names

def test_apply_a2_three_two_qubit_gates_chain_s1_17():
    mats = [_random_unitary_s1(4, seed=s) for s in (73, 79, 83)]
    qc = QuantumCircuit(2)
    for m in mats:
        qc.append(UnitaryGate(m), [0, 1])
    expected = mats[2] @ mats[1] @ mats[0]
    out = _apply_a2(qc)
    _assert_unitary_close_s1(_circuit_unitary_s1(out), expected, atol=1e-07)
    names = [instr.operation.name for instr in out.data]
    assert 'qsd2q' not in names

def test_apply_a2_two_qubit_gates_separated_by_controls_s1_18():
    mat1 = _random_unitary_s1(4, seed=89)
    mat2 = _random_unitary_s1(4, seed=97)
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(mat1), [0, 1])
    qc.cx(1, 2)
    qc.append(UnitaryGate(mat2), [0, 1])
    expected = _circuit_unitary_s1(qc)
    out = _apply_a2(qc)
    assert out.num_qubits == 3
    _assert_unitary_close_s1(_circuit_unitary_s1(out), expected, atol=1e-07)

def test_closest_unitary_projects_to_unitary_s1_19():
    rng = np.random.default_rng(149)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    out = _closest_unitary(mat)
    assert out.shape == (4, 4)
    _assert_unitary_close_s1(out.conj().T @ out, np.eye(4), atol=1e-08)

def test_closest_unitary_preserves_already_unitary_s1_20():
    mat = _random_unitary_s1(4, seed=151)
    out = _closest_unitary(mat)
    _assert_unitary_close_s1(out, mat, atol=1e-08)

def test_block_zxz_decomp_returns_four_unitaries_s1_21():
    mat = _random_unitary_s1(4, seed=157)
    parts = _block_zxz_decomp(mat)
    assert len(parts) == 4
    for p in parts:
        assert p.shape == (2, 2)
        _assert_unitary_close_s1(p.conj().T @ p, np.eye(2), atol=1e-08)

def test_off_diagonals_are_zero_true_and_false_s1_22():
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    a = np.eye(2, dtype=complex)
    b = np.array([[0, 1], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(a, b) is False

def test_get_ucrz_structure_and_unitary_s1_23():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    u = _circuit_unitary_s1(circ)
    _assert_unitary_close_s1(u.conj().T @ u, np.eye(8), atol=1e-08)
    cx_count = sum((1 for instr in circ.data if instr.operation.name == 'cx'))
    assert cx_count == 3
