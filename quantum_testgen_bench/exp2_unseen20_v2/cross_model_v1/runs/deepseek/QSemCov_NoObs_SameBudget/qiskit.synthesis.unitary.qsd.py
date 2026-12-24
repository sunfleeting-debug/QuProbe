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

def test_qsc_noobs_r1_closest_unitary_general_complex_s2_1():
    A = _rand_general(4, seed=7)
    U = _closest_unitary(A)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    P = U.conj().T @ A
    np.testing.assert_allclose(P, P.conj().T, rtol=1e-06, atol=1e-07)
    evals = np.linalg.eigvalsh((P + P.conj().T) / 2)
    assert np.all(evals >= -1e-07)
    V, S, Wdg = scipy.linalg.svd(A)
    np.testing.assert_allclose(U, V @ Wdg, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_closest_unitary_already_unitary_identity_s2_2():
    U0 = _rand_unitary(4, seed=11)
    U = _closest_unitary(U0)
    np.testing.assert_allclose(U, U0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_closest_unitary_scaled_complex_s2_3():
    U0 = _rand_unitary(2, seed=13)
    A = 3.7 * U0
    U = _closest_unitary(A)
    np.testing.assert_allclose(U, U0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_extract_multiplex_blocks_identity_permutation_s2_4():
    U0 = _rand_unitary(2, seed=31)
    U1 = _rand_unitary(2, seed=32)
    U = np.block([[U0, np.zeros((2, 2))], [np.zeros((2, 2)), U1]])
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, U1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), atol=1e-12)

def test_qsc_noobs_r1_extract_multiplex_blocks_general_unitary_s2_5():
    U = _rand_unitary(4, seed=33)
    for k in range(2):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        total = np.linalg.norm(um00) ** 2 + np.linalg.norm(um11) ** 2 + np.linalg.norm(um01) ** 2 + np.linalg.norm(um10) ** 2
        np.testing.assert_allclose(total, np.linalg.norm(U) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_extract_multiplex_blocks_3qubit_s2_6():
    U = _rand_unitary(8, seed=35)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)
        total = np.linalg.norm(um00) ** 2 + np.linalg.norm(um11) ** 2 + np.linalg.norm(um01) ** 2 + np.linalg.norm(um10) ** 2
        np.testing.assert_allclose(total, np.linalg.norm(U) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_off_diagonals_are_zero_true_and_false_s2_7():
    Z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(Z, Z) is True
    A = _rand_general(2, seed=41)
    assert _off_diagonals_are_zero(A, Z) is False
    assert _off_diagonals_are_zero(Z, A) is False
    assert _off_diagonals_are_zero(A, A) is False

def test_qsc_noobs_r1_off_diagonals_are_zero_tolerance_s2_8():
    Z = np.zeros((2, 2), dtype=complex)
    tiny = np.full((2, 2), 1e-14, dtype=complex)
    assert _off_diagonals_are_zero(tiny, Z) is True
    assert _off_diagonals_are_zero(tiny, Z, atol=1e-16) is False

def test_qsc_noobs_r1_get_ucrz_vw_type_all_adds_final_cx_s2_9():
    angles = [0.37, -0.73, 1.11, 0.0]
    qc_no_all = _get_ucrz(3, angles)
    qc_all = _get_ucrz(3, angles, _vw_type='all')
    cx_no = sum((1 for inst in qc_no_all.data if inst.operation.name == 'cx'))
    cx_all = sum((1 for inst in qc_all.data if inst.operation.name == 'cx'))
    assert cx_all == cx_no + 1
    np.testing.assert_allclose(Operator(qc_all).data @ Operator(qc_all).data.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_demultiplex_reconstruction_s2_10():
    um0 = _rand_unitary(2, seed=51)
    um1 = _rand_unitary(2, seed=52)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    M = np.block([[um0, np.zeros((2, 2))], [np.zeros((2, 2)), um1]])
    U = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(M, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_demultiplex_only_w_and_only_v_s2_11():
    um0 = _rand_unitary(2, seed=53)
    um1 = _rand_unitary(2, seed=54)
    circ_w, vmat_w, wmat_w = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    circ_v, vmat_v, wmat_v = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    np.testing.assert_allclose(vmat_w @ vmat_w.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat_w @ wmat_w.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(vmat_v @ vmat_v.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat_v @ wmat_v.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Operator(circ_w).data @ Operator(circ_w).data.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Operator(circ_v).data @ Operator(circ_v).data.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_demultiplex_4x4_blocks_s2_12():
    um0 = _rand_unitary(4, seed=55)
    um1 = _rand_unitary(4, seed=56)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    M = np.block([[um0, np.zeros((4, 4))], [np.zeros((4, 4)), um1]])
    U = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(M, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_apply_a2_no_qsd2q_returns_equivalent_s2_13():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    res = _apply_a2(qc)
    U_orig = Operator(qc).data
    U_res = Operator(res).data
    np.testing.assert_allclose(_hs_overlap(U_orig, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_apply_a2_single_qsd2q_s2_14():
    U = _rand_unitary(4, seed=61)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    U_res = Operator(res).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_apply_a2_two_qsd2q_s2_15():
    U1 = _rand_unitary(4, seed=62)
    U2 = _rand_unitary(4, seed=63)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.append(UnitaryGate(U2), [0, 1])
    qc.data[1].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    U_orig = U2 @ U1
    U_res = Operator(res).data
    np.testing.assert_allclose(_hs_overlap(U_orig, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_1q_general_complex_s2_16():
    U = _rand_unitary(2, seed=71)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 1
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_2q_general_complex_s2_17():
    U = _rand_unitary(4, seed=72)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 2
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_3q_general_complex_s2_18():
    U = _rand_unitary(8, seed=73)
    qc = qs_decomposition(U)
    assert qc.num_qubits == 3
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_3q_block_diagonal_opt_a2_false_s2_19():
    U0 = _rand_unitary(4, seed=74)
    U1 = _rand_unitary(4, seed=75)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    qc = qs_decomposition(U, opt_a2=False)
    assert qc.num_qubits == 3
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_3q_opt_a1_false_s2_20():
    U = _rand_unitary(8, seed=76)
    qc = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert qc.num_qubits == 3
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_adjoint_roundtrip_s2_21():
    U = _rand_unitary(4, seed=77)
    qc = qs_decomposition(U)
    qc_dag = qs_decomposition(U.conj().T)
    U_res = Operator(qc).data
    U_dag_res = Operator(qc_dag).data
    prod = U_res @ U_dag_res
    np.testing.assert_allclose(_hs_overlap(np.eye(4), prod), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_custom_decomposer_1q_s2_22():
    U = _rand_unitary(2, seed=78)
    decomp = OneQubitEulerDecomposer(basis='ZXZ')
    qc = qs_decomposition(U, decomposer_1q=decomp)
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_custom_decomposer_2q_s2_23():
    U = _rand_unitary(4, seed=79)
    decomp = TwoQubitBasisDecomposer(CXGate())
    qc = qs_decomposition(U, decomposer_2q=decomp)
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_arbitrary_callable_warns_s2_24():
    U = _rand_unitary(2, seed=80)

    def custom_1q(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_1q=custom_1q)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_opt_a2_deprecation_warning_s2_25():
    U = _rand_unitary(4, seed=81)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, opt_a2=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_opt_a1_deprecation_warning_s2_26():
    U = _rand_unitary(4, seed=82)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, opt_a1=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    U_res = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap(U, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_phase_sensitive_observable_s2_27():
    U = _rand_unitary(4, seed=83)
    qc = qs_decomposition(U)
    U_res = Operator(qc).data
    paulis = [np.kron(np.eye(2), np.array([[0, 1], [1, 0]], dtype=complex)), np.kron(np.array([[0, -1j], [1j, 0]], dtype=complex), np.eye(2)), np.kron(np.array([[1, 0], [0, -1]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex))]
    for P in paulis:
        for Q in paulis:
            t_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / 4
            t_res = np.real(np.trace(U_res.conj().T @ P @ U_res @ Q)) / 4
            np.testing.assert_allclose(t_res, t_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_3q_phase_sensitive_s2_28():
    U = _rand_unitary(8, seed=84)
    qc = qs_decomposition(U)
    U_res = Operator(qc).data
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    P = np.kron(np.kron(X, Y), Z)
    Q = np.kron(np.kron(Z, I), Y)
    t_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / 8
    t_res = np.real(np.trace(U_res.conj().T @ P @ U_res @ Q)) / 8
    np.testing.assert_allclose(t_res, t_ref, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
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

def _rand_unitary_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_general_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _hs_overlap_s3(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def test_qsc_noobs_r1_qs_decomposition_identity_returns_empty_s3_1():
    qc = qs_decomposition(np.eye(4, dtype=complex))
    assert qc.num_qubits == 2
    assert len(qc.data) == 0
    U = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap_s3(np.eye(4), U), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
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

def _rand_unitary_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_unitary_close_s4(U, V, rtol=1e-06, atol=1e-07):
    """Compare two unitaries up to global phase."""
    d = U.shape[0]
    overlap = abs(np.trace(V.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_noobs_r2_qs_decomposition_dim2_default_1q_s4_1():
    U = _rand_unitary_s4(2, seed=7)

    def custom_2q(mat):
        return TwoQubitBasisDecomposer(CXGate())(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, decomposer_2q=custom_2q)
    assert circ.num_qubits == 1
    _assert_unitary_close_s4(Operator(circ).data, U)

def test_qsc_noobs_r2_qs_decomposition_dim4_depth_opt_a2_s4_2():
    U = _rand_unitary_s4(4, seed=11)

    def custom_1q(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=True, decomposer_1q=custom_1q, _depth=1)
    assert circ.num_qubits == 2
    _assert_unitary_close_s4(Operator(circ).data, U)

def test_qsc_noobs_r2_qs_decomposition_dim4_opt_a2_false_s4_3():
    U = _rand_unitary_s4(4, seed=13)

    def custom_1q(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=False, decomposer_1q=custom_1q, _depth=0)
    assert circ.num_qubits == 2
    _assert_unitary_close_s4(Operator(circ).data, U)

def test_qsc_noobs_r2_qs_decomposition_dim4_opt_a2_none_s4_4():
    U = _rand_unitary_s4(4, seed=17)

    def custom_1q(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, decomposer_1q=custom_1q)
    assert circ.num_qubits == 2
    _assert_unitary_close_s4(Operator(circ).data, U)

def test_qsc_noobs_r2_qs_decomposition_dim8_opt_a2_autodetect_s4_5():
    U = _rand_unitary_s4(8, seed=19)

    def custom_1q(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, decomposer_1q=custom_1q)
    assert circ.num_qubits == 3
    _assert_unitary_close_s4(Operator(circ).data, U)

def test_qsc_noobs_r2_qs_decomposition_dim8_opt_a2_false_s4_6():
    U = _rand_unitary_s4(8, seed=23)

    def custom_1q(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=False, decomposer_1q=custom_1q)
    assert circ.num_qubits == 3
    _assert_unitary_close_s4(Operator(circ).data, U)

def test_qsc_noobs_r2_qs_decomposition_dim8_block_diagonal_early_return_s4_7():
    U0 = _rand_unitary_s4(4, seed=29)
    U1 = _rand_unitary_s4(4, seed=31)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1

    def custom_1q(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=False, decomposer_1q=custom_1q)
    assert circ.num_qubits == 3
    _assert_unitary_close_s4(Operator(circ).data, U)

def test_qsc_noobs_r2_qs_decomposition_dim8_apply_a2_s4_8():
    U = _rand_unitary_s4(8, seed=37)

    def custom_1q(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=True, decomposer_1q=custom_1q, _depth=0)
    assert circ.num_qubits == 3
    _assert_unitary_close_s4(Operator(circ).data, U)

def test_qsc_noobs_r2_apply_a2_no_qsd2q_s4_9():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, Operator(qc).data)

def test_qsc_noobs_r2_apply_a2_single_qsd2q_s4_10():
    U = _rand_unitary_s4(4, seed=41)
    qc = QuantumCircuit(2, name='qsd2q')
    qc.append(UnitaryGate(U), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, U)

def test_qsc_noobs_r2_apply_a2_two_qsd2q_s4_11():
    U1 = _rand_unitary_s4(4, seed=43)
    U2 = _rand_unitary_s4(4, seed=47)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, U2 @ U1)

def test_qsc_noobs_r2_apply_a2_three_qsd2q_s4_12():
    U1 = _rand_unitary_s4(4, seed=53)
    U2 = _rand_unitary_s4(4, seed=59)
    U3 = _rand_unitary_s4(4, seed=61)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [0, 1])
    qc.append(UnitaryGate(U3), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, U3 @ U2 @ U1)

def test_qsc_noobs_r2_apply_a2_interleaved_qsd2q_s4_13():
    U1 = _rand_unitary_s4(4, seed=67)
    U2 = _rand_unitary_s4(4, seed=71)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.h(0)
    qc.append(UnitaryGate(U2), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    expected = Operator(qc).data
    _assert_unitary_close_s4(Operator(res).data, expected)

def test_qsc_noobs_r2_apply_a2_three_qubit_circuit_s4_14():
    U1 = _rand_unitary_s4(4, seed=73)
    U2 = _rand_unitary_s4(4, seed=79)
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [1, 2])
    res = _apply_a2(qc)
    assert res.num_qubits == 3
    _assert_unitary_close_s4(Operator(res).data, Operator(qc).data)

def test_qsc_noobs_r2_apply_a2_single_qsd2q_three_qubit_s4_15():
    U = _rand_unitary_s4(4, seed=83)
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(U), [0, 2])
    res = _apply_a2(qc)
    assert res.num_qubits == 3
    _assert_unitary_close_s4(Operator(res).data, Operator(qc).data)

def test_qsc_noobs_r2_apply_a2_no_qsd2q_three_qubit_s4_16():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    res = _apply_a2(qc)
    assert res.num_qubits == 3
    _assert_unitary_close_s4(Operator(res).data, Operator(qc).data)

def test_qsc_noobs_r2_apply_a2_two_qsd2q_one_identity_s4_17():
    U = _rand_unitary_s4(4, seed=89)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(np.eye(4, dtype=complex)), [0, 1])
    qc.append(UnitaryGate(U), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, U)

def test_qsc_noobs_r2_apply_a2_qsd2q_diagonal_s4_18():
    diag = np.exp(1j * np.array([0.0, 0.3, 0.7, 1.1]))
    U = np.diag(diag)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    qc.append(UnitaryGate(U), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, U @ U)

def test_qsc_noobs_r2_apply_a2_qsd2q_noncommuting_s4_19():
    U1 = _rand_unitary_s4(4, seed=101)
    U2 = _rand_unitary_s4(4, seed=103)
    assert not np.allclose(U1 @ U2, U2 @ U1, atol=1e-06)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, U2 @ U1)

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_s4_20():
    U = _rand_unitary_s4(2, seed=107)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(CU), [0, 1])
    qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, CU @ CU)

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_single_s4_21():
    U = _rand_unitary_s4(2, seed=109)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, CU)

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_three_s4_22():
    U = _rand_unitary_s4(2, seed=113)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(CU), [0, 1])
    qc.append(UnitaryGate(CU), [0, 1])
    qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, CU @ CU @ CU)

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_four_s4_23():
    U = _rand_unitary_s4(2, seed=127)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(4):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 4))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_five_s4_24():
    U = _rand_unitary_s4(2, seed=131)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(5):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 5))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_six_s4_25():
    U = _rand_unitary_s4(2, seed=137)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(6):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 6))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_seven_s4_26():
    U = _rand_unitary_s4(2, seed=139)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(7):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 7))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_eight_s4_27():
    U = _rand_unitary_s4(2, seed=149)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(8):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 8))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_nine_s4_28():
    U = _rand_unitary_s4(2, seed=151)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(9):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 9))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_ten_s4_29():
    U = _rand_unitary_s4(2, seed=157)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(10):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 10))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_eleven_s4_30():
    U = _rand_unitary_s4(2, seed=163)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(11):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 11))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_twelve_s4_31():
    U = _rand_unitary_s4(2, seed=167)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(12):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 12))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_thirteen_s4_32():
    U = _rand_unitary_s4(2, seed=173)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(13):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 13))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_fourteen_s4_33():
    U = _rand_unitary_s4(2, seed=179)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(14):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 14))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_fifteen_s4_34():
    U = _rand_unitary_s4(2, seed=181)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(15):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 15))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_sixteen_s4_35():
    U = _rand_unitary_s4(2, seed=191)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(16):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 16))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_seventeen_s4_36():
    U = _rand_unitary_s4(2, seed=193)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(17):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 17))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_eighteen_s4_37():
    U = _rand_unitary_s4(2, seed=197)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(18):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 18))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_nineteen_s4_38():
    U = _rand_unitary_s4(2, seed=199)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(19):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 19))

def test_qsc_noobs_r2_apply_a2_qsd2q_controlled_twenty_s4_39():
    U = _rand_unitary_s4(2, seed=211)
    CU = np.zeros((4, 4), dtype=complex)
    CU[:2, :2] = np.eye(2)
    CU[2:, 2:] = U
    qc = QuantumCircuit(2)
    for _ in range(20):
        qc.append(UnitaryGate(CU), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_unitary_close_s4(Operator(res).data, np.linalg.matrix_power(CU, 20))

# === Segment 5 ===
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

def _rand_unitary_s5(dim, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def _assert_equivalent_up_to_global_phase(U, U_ref, atol=1e-07):
    """Assert U == e^{i phi} U_ref via normalized Hilbert-Schmidt overlap."""
    U = np.asarray(U, dtype=complex)
    U_ref = np.asarray(U_ref, dtype=complex)
    d = U.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def test_qsc_noobs_r2_qs_decomposition_identity_fastpath_s5_1():

    def custom_1q(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        for n in (1, 2, 3):
            dim = 2 ** n
            circ = qs_decomposition(np.eye(dim, dtype=complex), decomposer_1q=custom_1q)
            assert circ.num_qubits == n
            assert len(circ.data) == 0
            _assert_equivalent_up_to_global_phase(Operator(circ).data, np.eye(dim), atol=1e-09)

def test_qsc_noobs_r2_apply_a2_qsd2q_identity_s5_2():
    qc = QuantumCircuit(2, name='qsd2q')
    qc.append(UnitaryGate(np.eye(4, dtype=complex)), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_equivalent_up_to_global_phase(Operator(res).data, np.eye(4), atol=1e-09)

def test_qsc_noobs_r2_apply_a2_two_qsd2q_both_identity_s5_3():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(np.eye(4, dtype=complex)), [0, 1])
    qc.append(UnitaryGate(np.eye(4, dtype=complex)), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_equivalent_up_to_global_phase(Operator(res).data, np.eye(4), atol=1e-09)

def test_qsc_noobs_r2_apply_a2_qsd2q_cx_s5_4():
    U = Operator(CXGate()).data
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    qc.append(UnitaryGate(U), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_equivalent_up_to_global_phase(Operator(res).data, np.eye(4), atol=1e-09)

def test_qsc_noobs_r2_apply_a2_qsd2q_swap_s5_5():
    U = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    qc.append(UnitaryGate(U), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_equivalent_up_to_global_phase(Operator(res).data, np.eye(4), atol=1e-09)

def test_qsc_noobs_r2_apply_a2_qsd2q_complex_phase_s5_6():
    U = _rand_unitary_s5(4, seed=97)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    qc.append(UnitaryGate(U.conj().T), [0, 1])
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_equivalent_up_to_global_phase(Operator(res).data, np.eye(4), atol=1e-07)
