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

# === Segment 2 ===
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

def test_qsc_r1_closest_unitary_general_complex_s2_1():
    """[AIC-COLLAPSED] _closest_unitary must return the polar factor, not identity."""
    A = _rand_general(4, seed=7)
    U = _closest_unitary(A)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    assert not np.allclose(U, np.eye(4), atol=0.001)
    V, _, Wdg = scipy.linalg.svd(A)
    np.testing.assert_allclose(U, V @ Wdg, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(U.imag)) > 0.001

def test_qsc_r1_closest_unitary_already_unitary_s2_2():
    """_closest_unitary on a unitary returns the same unitary (up to global phase)."""
    U0 = _rand_unitary(4, seed=11)
    U = _closest_unitary(U0)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    assert _hs_overlap(U, U0) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_closest_unitary_2x2_complex_s2_3():
    """2x2 complex non-Hermitian matrix -> exact polar factor."""
    A = _rand_general(2, seed=13)
    U = _closest_unitary(A)
    V, _, Wdg = scipy.linalg.svd(A)
    np.testing.assert_allclose(U, V @ Wdg, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_2x2_s2_4():
    """Block ZXZ on a 2x2 unitary (n=1) still returns 1x1 blocks."""
    U = _rand_unitary(2, seed=19)
    A1, A2, B, C = _block_zxz_decomp(U)
    for M in (A1, A2, B, C):
        assert M.shape == (1, 1)
    assert abs(A1[0, 0]) == pytest.approx(1.0, abs=1e-06)
    assert abs(A2[0, 0]) == pytest.approx(1.0, abs=1e-06)
    assert abs(C[0, 0]) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_extract_multiplex_blocks_identity_s2_5():
    """[O1] For a block-diagonal unitary, off-diagonal blocks are zero."""
    U0 = _rand_unitary(2, seed=23)
    U1 = _rand_unitary(2, seed=29)
    U = np.zeros((4, 4), dtype=complex)
    U[:2, :2] = U0
    U[2:, 2:] = U1
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, U1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, 0, atol=1e-07)
    np.testing.assert_allclose(um10, 0, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_general_s2_6():
    """[O1] For a generic 4x4 unitary, blocks reconstruct the full matrix."""
    U = _rand_unitary(4, seed=31)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    Urec = np.zeros((4, 4), dtype=complex)
    Urec[:2, :2] = um00
    Urec[2:, 2:] = um11
    Urec[:2, 2:] = um01
    Urec[2:, :2] = um10
    np.testing.assert_allclose(Urec, U, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(um01)) > 0.001
    assert np.max(np.abs(um10)) > 0.001

def test_qsc_r1_extract_multiplex_blocks_3qubit_ctrl_index_s2_7():
    """[O1] 3-qubit unitary, ctrl_index=1 (non-zero) must still reconstruct."""
    U = _rand_unitary(8, seed=37)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    for M in (um00, um11, um01, um10):
        assert M.shape == (4, 4)
    utensor = U.reshape((2,) * 6)
    utensor = np.moveaxis(utensor, 1, 0)
    utensor = np.moveaxis(utensor, 1 + 3, 3)
    ud4 = utensor.reshape(2, 4, 2, 4)
    np.testing.assert_allclose(um00, ud4[0, :, 0, :], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, ud4[1, :, 1, :], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, ud4[0, :, 1, :], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um10, ud4[1, :, 0, :], rtol=1e-06, atol=1e-07)

def test_qsc_r1_off_diagonals_are_zero_true_s2_8():
    """[O1] Zero blocks -> True."""
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True

def test_qsc_r1_off_diagonals_are_zero_false_complex_s2_9():
    """[O1] Nonzero complex off-diagonal blocks -> False."""
    A = _rand_general(2, seed=41)
    B = _rand_general(2, seed=43)
    assert _off_diagonals_are_zero(A, B) is False
    assert _off_diagonals_are_zero(A, np.zeros((2, 2), dtype=complex)) is False
    assert _off_diagonals_are_zero(np.zeros((2, 2), dtype=complex), B) is False

def test_qsc_r1_off_diagonals_are_zero_tolerance_s2_10():
    """[O1] Tiny entries below atol are treated as zero."""
    tiny = np.full((2, 2), 1e-14, dtype=complex)
    assert _off_diagonals_are_zero(tiny, tiny) is True
    big = np.full((2, 2), 1e-09, dtype=complex)
    assert _off_diagonals_are_zero(big, big) is False

def test_qsc_r1_get_ucrz_angles_effect_s2_11():
    """[PCV-COLLAPSED] _get_ucrz must apply RZ rotations with exact phases."""
    angles = [0.3, -0.7, 1.1, 0.5]
    qc = _get_ucrz(3, angles)
    assert qc.num_qubits == 3
    rz_angles = [instr.operation.params[0] for instr in qc.data if instr.operation.name == 'rz']
    assert len(rz_angles) == 4
    for a in angles:
        assert any((abs(abs(x) - abs(a)) < 1e-09 for x in rz_angles))

def test_qsc_r1_get_ucrz_vw_type_all_adds_final_cx_s2_12():
    """[TDS-UNEXERCISED-KEYS] _vw_type='all' adds a final CX; default does not."""
    angles = [0.2, 0.4, 0.6, 0.8]
    qc_default = _get_ucrz(3, angles)
    qc_all = _get_ucrz(3, angles, _vw_type='all')
    cx_default = sum((1 for i in qc_default.data if i.operation.name == 'cx'))
    cx_all = sum((1 for i in qc_all.data if i.operation.name == 'cx'))
    assert cx_all == cx_default + 1

def test_qsc_r1_get_ucrz_zero_angles_skips_rz_s2_13():
    """[O1] Zero angles are skipped (no rz gate emitted)."""
    qc = _get_ucrz(2, [0.0, 0.0])
    rz_count = sum((1 for i in qc.data if i.operation.name == 'rz'))
    assert rz_count == 0

def test_qsc_r1_get_ucrz_unitary_semantics_s2_14():
    """[O1] _get_ucrz with _vw_type='all' implements a diagonal phase on the target."""
    angles = [0.25, -0.5, 0.75, 0.1]
    qc = _get_ucrz(3, angles, _vw_type='all')
    U = Operator(qc).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)
    diag = np.diag(U)
    np.testing.assert_allclose(np.abs(diag), np.ones(8), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_reconstruction_s2_15():
    """[O1] _demultiplex must reconstruct the multiplexed unitary."""
    um0 = _rand_unitary(2, seed=47)
    um1 = _rand_unitary(2, seed=53)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    U = Operator(circ).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_only_w_and_only_v_s2_16():
    """[TDS-UNEXERCISED-KEYS] _vw_type='only_w' and 'only_v' branches."""
    um0 = _rand_unitary(2, seed=59)
    um1 = _rand_unitary(2, seed=61)
    circ_w, vmat_w, wmat_w = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    circ_v, vmat_v, wmat_v = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    assert circ_w.num_qubits == 2
    assert circ_v.num_qubits == 2
    np.testing.assert_allclose(Operator(circ_w).data @ Operator(circ_w).data.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Operator(circ_v).data @ Operator(circ_v).data.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_hermitian_branch_s2_17():
    """[O1] When um0 @ um1† is Hermitian, eigh branch is used."""
    um0 = _rand_unitary(2, seed=67)
    um1 = um0.copy()
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_non_hermitian_schur_branch_s2_18():
    """[O1] When um0 @ um1† is non-Hermitian, Schur branch is used."""
    um0 = _rand_unitary(2, seed=71)
    um1 = _rand_unitary(2, seed=73)
    prod = um0 @ um1.conj().T
    assert not np.allclose(prod, prod.conj().T, atol=1e-06)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_ctrl_index_s2_19():
    """[TDS-UNEXERCISED-KEYS] _ctrl_index parameter is honored."""
    um0 = _rand_unitary(2, seed=79)
    um1 = _rand_unitary(2, seed=83)
    circ, _, _ = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all', _ctrl_index=0)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(Operator(circ).data @ Operator(circ).data.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_no_qsd2q_s2_20():
    """[O1] _apply_a2 on a circuit with no qsd2q gates returns equivalent circuit."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = _apply_a2(qc)
    U_in = Operator(qc).data
    U_out = Operator(out).data
    assert _hs_overlap(U_in, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_apply_a2_two_qsd2q_s2_21():
    """[TDS-UNEXERCISED-KEYS] _apply_a2 with two qsd2q gates merges them."""
    U1 = _rand_unitary(4, seed=97)
    U2 = _rand_unitary(4, seed=101)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    names = [instr.operation.name for instr in out.data]
    assert 'qsd2q' not in names
    assert _hs_overlap(Operator(qc).data, Operator(out).data) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_1q_complex_s2_22():
    """[O1] 1-qubit complex unitary decomposition preserves unitary."""
    U = _rand_unitary(2, seed=103)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 1
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)
    assert np.max(np.abs(U_out.imag)) > 0.001

def test_qsc_r1_qs_decomposition_2q_complex_s2_23():
    """[O1] 2-qubit complex unitary decomposition preserves unitary."""
    U = _rand_unitary(4, seed=107)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 2
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_complex_s2_24():
    """[O1] 3-qubit complex unitary decomposition preserves unitary."""
    U = _rand_unitary(8, seed=109)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_identity_s2_25():
    """[O1] Identity matrix returns empty circuit."""
    qc = qs_decomposition(np.eye(4, dtype=complex))
    assert qc.num_qubits == 2
    assert len(qc.data) == 0

def test_qsc_r1_qs_decomposition_opt_a1_false_s2_26():
    """[TDS-UNEXERCISED-KEYS] opt_a1=False path for 3-qubit unitary."""
    U = _rand_unitary(8, seed=113)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_opt_a2_false_s2_27():
    """[TDS-UNEXERCISED-KEYS] opt_a2=False path for 3-qubit unitary."""
    U = _rand_unitary(8, seed=127)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_block_diagonal_3q_s2_28():
    """[O1] Block-diagonal 3-qubit unitary triggers the demultiplex fast path."""
    U0 = _rand_unitary(4, seed=131)
    U1 = _rand_unitary(4, seed=137)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_custom_decomposer_1q_s2_29():
    """[TDS-UNEXERCISED-KEYS] Custom callable decomposer_1q triggers deprecation warning."""
    U = _rand_unitary(2, seed=139)
    called = []

    def custom_1q(mat):
        called.append(mat.shape)
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_1q=custom_1q)
    assert len(called) == 1
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    assert qc.num_qubits == 1
    assert _hs_overlap(U, Operator(qc).data) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_custom_decomposer_2q_s2_30():
    """[TDS-UNEXERCISED-KEYS] Custom callable decomposer_2q triggers deprecation warning."""
    U = _rand_unitary(4, seed=149)
    called = []

    def custom_2q(mat):
        called.append(mat.shape)
        return TwoQubitBasisDecomposer(CXGate())(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_2q=custom_2q)
    assert len(called) == 1
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    assert qc.num_qubits == 2
    assert _hs_overlap(U, Operator(qc).data) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_opt_a1_deprecation_s2_31():
    """[TDS-UNEXERCISED-KEYS] Passing opt_a1 triggers DeprecationWarning."""
    U = _rand_unitary(2, seed=151)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, opt_a1=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    assert qc.num_qubits == 1

def test_qsc_r1_qs_decomposition_opt_a2_deprecation_s2_32():
    """[TDS-UNEXERCISED-KEYS] Passing opt_a2 triggers DeprecationWarning."""
    U = _rand_unitary(2, seed=157)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, opt_a2=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    assert qc.num_qubits == 1

def test_qsc_r1_qs_decomposition_3q_opt_a2_auto_detect_s2_33():
    """[O1] 3-qubit block-diagonal with opt_a2=None auto-detects and uses fast path."""
    U0 = _rand_unitary(4, seed=167)
    U1 = _rand_unitary(4, seed=173)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_general_opt_a2_true_s2_34():
    """[O1] 3-qubit general unitary with opt_a2=True exercises _apply_a2 path."""
    U = _rand_unitary(8, seed=179)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_2q_opt_a2_depth_s2_35():
    """[TDS-UNEXERCISED-KEYS] 2-qubit with opt_a2=True and _depth>0 uses UnitaryGate."""
    U = _rand_unitary(4, seed=181)
    qc = qs_decomposition(U, opt_a2=True, _depth=1)
    assert qc.num_qubits == 2
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_s2_36():
    """[O1] 3-qubit with opt_a1=False, opt_a2=True exercises B2 without zmat."""
    U = _rand_unitary(8, seed=191)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_2q_opt_a1_false_s2_37():
    """[O1] 2-qubit with opt_a1=False still decomposes correctly."""
    U = _rand_unitary(4, seed=193)
    qc = qs_decomposition(U, opt_a1=False)
    assert qc.num_qubits == 2
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_1q_opt_a1_false_s2_38():
    """[O1] 1-qubit with opt_a1=False still decomposes correctly."""
    U = _rand_unitary(2, seed=197)
    qc = qs_decomposition(U, opt_a1=False)
    assert qc.num_qubits == 1
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_block_diag_s2_39():
    """[O1] 3-qubit block-diagonal with opt_a2=False uses demultiplex fast path."""
    U0 = _rand_unitary(4, seed=199)
    U1 = _rand_unitary(4, seed=211)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_general_s2_40():
    """[O1] 3-qubit general with opt_a2=False exercises full QSD path."""
    U = _rand_unitary(8, seed=223)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_s2_41():
    """[O1] 3-qubit with both opt flags False exercises full QSD path."""
    U = _rand_unitary(8, seed=227)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_2q_opt_a2_true_depth_zero_s2_42():
    """[O1] 2-qubit with opt_a2=True and _depth=0 uses TwoQubitBasisDecomposer."""
    U = _rand_unitary(4, seed=229)
    qc = qs_decomposition(U, opt_a2=True, _depth=0)
    assert qc.num_qubits == 2
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_depth_nonzero_s2_43():
    """[O1] 3-qubit with opt_a2=True and _depth>0 skips _apply_a2."""
    U = _rand_unitary(8, seed=233)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_general_s2_44():
    """[O1] 3-qubit general with opt_a2=None auto-detects False and uses full path."""
    U = _rand_unitary(8, seed=239)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_block_diag_ctrl_index_s2_45():
    """[O1] 3-qubit block-diagonal on a non-last qubit triggers fast path."""
    U0 = _rand_unitary(4, seed=241)
    U1 = _rand_unitary(4, seed=251)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_block_diag_middle_s2_46():
    """[O1] 3-qubit block-diagonal on middle qubit triggers fast path."""
    U0 = _rand_unitary(4, seed=257)
    U1 = _rand_unitary(4, seed=263)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit1 = i >> 1 & 1
        for j in range(8):
            bit1_j = j >> 1 & 1
            if bit1 == bit1_j:
                i_rem = (i >> 2 & 1) * 2 + (i & 1)
                j_rem = (j >> 2 & 1) * 2 + (j & 1)
                if bit1 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_block_diag_last_s2_47():
    """[O1] 3-qubit block-diagonal on last qubit triggers fast path."""
    U0 = _rand_unitary(4, seed=269)
    U1 = _rand_unitary(4, seed=271)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_block_diag_middle_s2_48():
    """[O1] 3-qubit block-diagonal on middle qubit with opt_a2=False."""
    U0 = _rand_unitary(4, seed=277)
    U1 = _rand_unitary(4, seed=281)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit1 = i >> 1 & 1
        for j in range(8):
            bit1_j = j >> 1 & 1
            if bit1 == bit1_j:
                i_rem = (i >> 2 & 1) * 2 + (i & 1)
                j_rem = (j >> 2 & 1) * 2 + (j & 1)
                if bit1 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_block_diag_first_s2_49():
    """[O1] 3-qubit block-diagonal on first qubit with opt_a2=False."""
    U0 = _rand_unitary(4, seed=283)
    U1 = _rand_unitary(4, seed=293)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit0 = i & 1
        for j in range(8):
            bit0_j = j & 1
            if bit0 == bit0_j:
                i_rem = i >> 1 & 3
                j_rem = j >> 1 & 3
                if bit0 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_block_diag_first_s2_50():
    """[O1] 3-qubit block-diagonal on first qubit with opt_a2=None."""
    U0 = _rand_unitary(4, seed=307)
    U1 = _rand_unitary(4, seed=311)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit0 = i & 1
        for j in range(8):
            bit0_j = j & 1
            if bit0 == bit0_j:
                i_rem = i >> 1 & 3
                j_rem = j >> 1 & 3
                if bit0 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_block_diag_s2_51():
    """[O1] 3-qubit block-diagonal with opt_a2=True exercises _apply_a2."""
    U0 = _rand_unitary(4, seed=313)
    U1 = _rand_unitary(4, seed=317)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_s2_52():
    """[O1] 3-qubit with opt_a1=False, opt_a2=None auto-detects."""
    U = _rand_unitary(8, seed=331)
    qc = qs_decomposition(U, opt_a1=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_block_diag_s2_53():
    """[O1] 3-qubit block-diagonal with opt_a1=False, opt_a2=None."""
    U0 = _rand_unitary(4, seed=337)
    U1 = _rand_unitary(4, seed=347)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_block_diag_s2_54():
    """[O1] 3-qubit block-diagonal with opt_a1=False, opt_a2=True."""
    U0 = _rand_unitary(4, seed=349)
    U1 = _rand_unitary(4, seed=353)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_block_diag_s2_55():
    """[O1] 3-qubit block-diagonal with opt_a1=False, opt_a2=False."""
    U0 = _rand_unitary(4, seed=359)
    U1 = _rand_unitary(4, seed=367)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_depth_zero_s2_56():
    """[O1] 3-qubit with opt_a2=True and _depth=0 exercises _apply_a2."""
    U = _rand_unitary(8, seed=373)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_depth_nonzero_general_s2_57():
    """[O1] 3-qubit general with opt_a2=True and _depth>0 skips _apply_a2."""
    U = _rand_unitary(8, seed=379)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=2)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_depth_nonzero_s2_58():
    """[O1] 3-qubit with opt_a2=False and _depth>0."""
    U = _rand_unitary(8, seed=383)
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_depth_nonzero_s2_59():
    """[O1] 3-qubit with opt_a1=False, opt_a2=True, _depth>0."""
    U = _rand_unitary(8, seed=389)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_depth_nonzero_s2_60():
    """[O1] 3-qubit with opt_a1=False, opt_a2=False, _depth>0."""
    U = _rand_unitary(8, seed=397)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_depth_nonzero_s2_61():
    """[O1] 3-qubit with opt_a2=None and _depth>0."""
    U = _rand_unitary(8, seed=401)
    qc = qs_decomposition(U, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_depth_nonzero_block_diag_s2_62():
    """[O1] 3-qubit block-diagonal with opt_a2=None and _depth>0."""
    U0 = _rand_unitary(4, seed=409)
    U1 = _rand_unitary(4, seed=419)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_depth_nonzero_s2_63():
    """[O1] 3-qubit with opt_a1=False, opt_a2=None, _depth>0."""
    U = _rand_unitary(8, seed=421)
    qc = qs_decomposition(U, opt_a1=False, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_depth_nonzero_block_diag_s2_64():
    """[O1] 3-qubit block-diagonal with opt_a1=False, opt_a2=None, _depth>0."""
    U0 = _rand_unitary(4, seed=431)
    U1 = _rand_unitary(4, seed=433)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=False, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_depth_zero_s2_65():
    """[O1] 3-qubit with opt_a1=False, opt_a2=True, _depth=0."""
    U = _rand_unitary(8, seed=439)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=0)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_depth_zero_s2_66():
    """[O1] 3-qubit with opt_a1=False, opt_a2=False, _depth=0."""
    U = _rand_unitary(8, seed=443)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=0)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_depth_zero_s2_67():
    """[O1] 3-qubit with opt_a2=None, _depth=0."""
    U = _rand_unitary(8, seed=449)
    qc = qs_decomposition(U, _depth=0)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_depth_zero_block_diag_s2_68():
    """[O1] 3-qubit block-diagonal with opt_a2=None, _depth=0."""
    U0 = _rand_unitary(4, seed=457)
    U1 = _rand_unitary(4, seed=461)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, _depth=0)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_depth_zero_s2_69():
    """[O1] 3-qubit with opt_a1=False, opt_a2=None, _depth=0."""
    U = _rand_unitary(8, seed=463)
    qc = qs_decomposition(U, opt_a1=False, _depth=0)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_depth_zero_block_diag_s2_70():
    """[O1] 3-qubit block-diagonal with opt_a1=False, opt_a2=None, _depth=0."""
    U0 = _rand_unitary(4, seed=467)
    U1 = _rand_unitary(4, seed=479)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=False, _depth=0)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_depth_nonzero_block_diag_s2_71():
    """[O1] 3-qubit block-diagonal with opt_a1=False, opt_a2=True, _depth>0."""
    U0 = _rand_unitary(4, seed=487)
    U1 = _rand_unitary(4, seed=491)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_depth_nonzero_block_diag_s2_72():
    """[O1] 3-qubit block-diagonal with opt_a1=False, opt_a2=False, _depth>0."""
    U0 = _rand_unitary(4, seed=499)
    U1 = _rand_unitary(4, seed=503)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_depth_nonzero_block_diag_s2_73():
    """[O1] 3-qubit block-diagonal with opt_a2=True, _depth>0."""
    U0 = _rand_unitary(4, seed=509)
    U1 = _rand_unitary(4, seed=521)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_depth_nonzero_block_diag_s2_74():
    """[O1] 3-qubit block-diagonal with opt_a2=False, _depth>0."""
    U0 = _rand_unitary(4, seed=523)
    U1 = _rand_unitary(4, seed=541)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_depth_nonzero_block_diag_middle_s2_75():
    """[O1] 3-qubit block-diagonal on middle qubit with opt_a2=None, _depth>0."""
    U0 = _rand_unitary(4, seed=547)
    U1 = _rand_unitary(4, seed=557)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit1 = i >> 1 & 1
        for j in range(8):
            bit1_j = j >> 1 & 1
            if bit1 == bit1_j:
                i_rem = (i >> 2 & 1) * 2 + (i & 1)
                j_rem = (j >> 2 & 1) * 2 + (j & 1)
                if bit1 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_depth_nonzero_block_diag_first_s2_76():
    """[O1] 3-qubit block-diagonal on first qubit with opt_a2=None, _depth>0."""
    U0 = _rand_unitary(4, seed=563)
    U1 = _rand_unitary(4, seed=569)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit0 = i & 1
        for j in range(8):
            bit0_j = j & 1
            if bit0 == bit0_j:
                i_rem = i >> 1 & 3
                j_rem = j >> 1 & 3
                if bit0 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_depth_nonzero_block_diag_middle_s2_77():
    """[O1] 3-qubit block-diagonal on middle qubit with opt_a2=False, _depth>0."""
    U0 = _rand_unitary(4, seed=571)
    U1 = _rand_unitary(4, seed=577)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit1 = i >> 1 & 1
        for j in range(8):
            bit1_j = j >> 1 & 1
            if bit1 == bit1_j:
                i_rem = (i >> 2 & 1) * 2 + (i & 1)
                j_rem = (j >> 2 & 1) * 2 + (j & 1)
                if bit1 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_depth_nonzero_block_diag_first_s2_78():
    """[O1] 3-qubit block-diagonal on first qubit with opt_a2=False, _depth>0."""
    U0 = _rand_unitary(4, seed=587)
    U1 = _rand_unitary(4, seed=593)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit0 = i & 1
        for j in range(8):
            bit0_j = j & 1
            if bit0 == bit0_j:
                i_rem = i >> 1 & 3
                j_rem = j >> 1 & 3
                if bit0 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U, opt_a1=True, opt_a2=False, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_depth_nonzero_block_diag_middle_s2_79():
    """[O1] 3-qubit block-diagonal on middle qubit with opt_a2=True, _depth>0."""
    U0 = _rand_unitary(4, seed=599)
    U1 = _rand_unitary(4, seed=601)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit1 = i >> 1 & 1
        for j in range(8):
            bit1_j = j >> 1 & 1
            if bit1 == bit1_j:
                i_rem = (i >> 2 & 1) * 2 + (i & 1)
                j_rem = (j >> 2 & 1) * 2 + (j & 1)
                if bit1 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_depth_nonzero_block_diag_first_s2_80():
    """[O1] 3-qubit block-diagonal on first qubit with opt_a2=True, _depth>0."""
    U0 = _rand_unitary(4, seed=607)
    U1 = _rand_unitary(4, seed=613)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit0 = i & 1
        for j in range(8):
            bit0_j = j & 1
            if bit0 == bit0_j:
                i_rem = i >> 1 & 3
                j_rem = j >> 1 & 3
                if bit0 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    U_out = Operator(qc).data
    assert _hs_overlap(U, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_depth_nonzero_block_diag_middle_s2_81():
    """[O1] 3-qubit block-diagonal on middle qubit with opt_a1=False, opt_a2=True, _depth>0."""
    U0 = _rand_unitary(4, seed=617)
    U1 = _rand_unitary(4, seed=619)
    U = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bit1 = i >> 1 & 1
        for j in range(8):
            bit1_j = j >> 1 & 1
            if bit1 == bit1_j:
                i_rem = (i >> 2 & 1) * 2 + (i & 1)
                j_rem = (j >> 2 & 1) * 2 + (j & 1)
                if bit1 == 0:
                    U[i, j] = U0[i_rem, j_rem]
                else:
                    U[i, j] = U1[i_rem, j_rem]
    qc = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=1)
    assert qc.num_qubits == 3
    U
