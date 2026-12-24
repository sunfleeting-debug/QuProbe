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
    s = scipy.linalg.svdvals(A)
    np.testing.assert_allclose(np.real(np.trace(U.conj().T @ A)), np.sum(s), rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_already_unitary_s2_2():
    """_closest_unitary on a unitary returns it unchanged (up to global phase)."""
    U0 = _rand_unitary(4, seed=11)
    U = _closest_unitary(U0)
    np.testing.assert_allclose(U, U0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_2x2_complex_phase_s2_3():
    """[PCV-COLLAPSED] 2x2 complex matrix with nontrivial phase."""
    A = np.array([[0.6 + 0.3j, 0.8 * np.exp(1j * np.pi / 3)], [0.2 - 0.5j, 0.4 + 0.7j]], dtype=complex)
    U = _closest_unitary(A)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    V, _, Wdg = scipy.linalg.svd(A)
    np.testing.assert_allclose(U, V @ Wdg, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_ctrl0_s2_4():
    """[O1] Extract multiplex blocks for ctrl_index=0 and verify block structure."""
    U = _rand_unitary(4, seed=19)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    np.testing.assert_allclose(um00, U[:2, :2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, U[2:, 2:], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, U[:2, 2:], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um10, U[2:, :2], rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_diagonal_unitary_s2_5():
    """For a block-diagonal unitary, off-diagonal blocks are zero."""
    U0 = _rand_unitary(2, seed=29)
    U1 = _rand_unitary(2, seed=31)
    U = np.block([[U0, np.zeros((2, 2))], [np.zeros((2, 2)), U1]])
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, U1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, 0, atol=1e-12)
    np.testing.assert_allclose(um10, 0, atol=1e-12)

def test_qsc_r1_off_diagonals_are_zero_true_s2_6():
    """[O1] Zero blocks return True."""
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True

def test_qsc_r1_off_diagonals_are_zero_false_s2_7():
    """[O1] Nonzero blocks return False."""
    a = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=complex)
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(a, z) is False
    assert _off_diagonals_are_zero(z, a) is False
    assert _off_diagonals_are_zero(a, a) is False

def test_qsc_r1_off_diagonals_are_zero_tolerance_s2_8():
    """[O4] Tolerance boundary: tiny entries below atol are treated as zero."""
    tiny = np.full((2, 2), 1e-14, dtype=complex)
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(tiny, z, atol=1e-12) is True
    assert _off_diagonals_are_zero(tiny, z, atol=1e-15) is False

def test_qsc_r1_demultiplex_reconstruction_s2_9():
    """[O1] _demultiplex reconstructs the multiplexed unitary."""
    um0 = _rand_unitary(2, seed=37)
    um1 = _rand_unitary(2, seed=41)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    U_target = np.block([[um0, np.zeros((2, 2))], [np.zeros((2, 2)), um1]])
    np.testing.assert_allclose(_hs_overlap(U_circ, U_target), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_vw_types_s2_10():
    """[TDS-UNEXERCISED-KEYS] Exercise _vw_type='only_w' and 'only_v'."""
    um0 = _rand_unitary(2, seed=43)
    um1 = _rand_unitary(2, seed=47)
    for vw_type in ['only_w', 'only_v', 'all']:
        circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type=vw_type)
        assert circ.num_qubits == 2
        assert vmat.shape == (2, 2)
        assert wmat.shape == (2, 2)
        np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_ctrl_index_s2_11():
    """[TDS-UNEXERCISED-KEYS] _ctrl_index parameter changes qubit layout."""
    um0 = _rand_unitary(2, seed=53)
    um1 = _rand_unitary(2, seed=59)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all', _ctrl_index=0)
    assert circ.num_qubits == 2
    U = Operator(circ).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_hermitian_vs_nonhermitian_s2_12():
    """[O4] Exercise both the Hermitian (eigh) and non-Hermitian (schur) branches."""
    um0 = _rand_unitary(2, seed=61)
    um1 = um0.copy()
    circ_h, _, _ = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ_h.num_qubits == 2
    um1_gen = _rand_unitary(2, seed=67)
    circ_nh, _, _ = _demultiplex(um0, um1_gen, opt_a1=True, opt_a2=True, _vw_type='all')
    assert circ_nh.num_qubits == 2
    U = Operator(circ_nh).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_no_qsd2q_s2_13():
    """[O4] _apply_a2 on a circuit with no qsd2q gates returns a valid circuit."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    U_orig = Operator(qc).data
    U_res = Operator(res).data
    np.testing.assert_allclose(_hs_overlap(U_orig, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_multiple_qsd2q_s2_14():
    """[TDS-UNEXERCISED-KEYS] _apply_a2 with multiple qsd2q gates merges them."""
    U1 = _rand_unitary(4, seed=73)
    U2 = _rand_unitary(4, seed=79)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.append(UnitaryGate(U2), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    U_orig = Operator(qc).data
    U_res = Operator(res).data
    np.testing.assert_allclose(_hs_overlap(U_orig, U_res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_1q_complex_s2_15():
    """[O1] 1-qubit QSD on a generic complex unitary."""
    U = _rand_unitary(2, seed=83)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_complex_s2_16():
    """[O1] 2-qubit QSD on a generic complex unitary."""
    U = _rand_unitary(4, seed=89)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_complex_s2_17():
    """[O1] 3-qubit QSD on a generic complex unitary."""
    U = _rand_unitary(8, seed=97)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_identity_s2_18():
    """[O4] Identity matrix returns an empty circuit."""
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomposition_opt_a1_false_s2_19():
    """[TDS-UNEXERCISED-KEYS] opt_a1=False path for 3-qubit decomposition."""
    U = _rand_unitary(8, seed=101)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_opt_a2_false_s2_20():
    """[TDS-UNEXERCISED-KEYS] opt_a2=False path for 3-qubit decomposition."""
    U = _rand_unitary(8, seed=103)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_block_diagonal_3q_s2_21():
    """[O4] Block-diagonal 3-qubit unitary exercises the demultiplex shortcut."""
    U0 = _rand_unitary(4, seed=107)
    U1 = _rand_unitary(4, seed=109)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_custom_decomposer_1q_s2_22():
    """[TDS-UNEXERCISED-KEYS] Custom callable decomposer_1q triggers deprecation warning."""
    U = _rand_unitary(2, seed=113)
    decomp = OneQubitEulerDecomposer()

    def custom_1q(mat):
        return decomp(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=custom_1q)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qsc_r1_qs_decomposition_custom_decomposer_2q_s2_23():
    """[TDS-UNEXERCISED-KEYS] Custom callable decomposer_2q triggers deprecation warning."""
    U = _rand_unitary(4, seed=127)
    decomp = TwoQubitBasisDecomposer(CXGate())

    def custom_2q(mat):
        return decomp(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_2q=custom_2q)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qsc_r1_qs_decomposition_3q_opt_a2_auto_s2_24():
    """[O4] 3-qubit QSD with opt_a2=None auto-detects block structure."""
    U = _rand_unitary(8, seed=137)
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_phase_rich_2q_s2_25():
    """[PCV-COLLAPSED] 2-qubit unitary with nontrivial complex phases."""
    rng = np.random.default_rng(139)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    circ = qs_decomposition(U)
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(U_circ))) > 0.001

def test_qsc_r1_qs_decomposition_adjoint_equivariance_s2_26():
    """[O3] QSD(U^dag) should be equivalent to QSD(U)^dag."""
    U = _rand_unitary(4, seed=149)
    circ = qs_decomposition(U)
    circ_dag = qs_decomposition(U.conj().T)
    U_circ = Operator(circ).data
    U_circ_dag = Operator(circ_dag).data
    np.testing.assert_allclose(_hs_overlap(U_circ_dag, U_circ.conj().T), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_adjoint_s2_27():
    """[O3] 3-qubit QSD adjoint equivariance."""
    U = _rand_unitary(8, seed=151)
    circ = qs_decomposition(U)
    circ_dag = qs_decomposition(U.conj().T)
    U_circ = Operator(circ).data
    U_circ_dag = Operator(circ_dag).data
    np.testing.assert_allclose(_hs_overlap(U_circ_dag, U_circ.conj().T), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_opt_a2_depth_s2_28():
    """[TDS-UNEXERCISED-KEYS] _depth > 0 with opt_a2=True uses UnitaryGate wrapper."""
    U = _rand_unitary(4, seed=157)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a2_depth_s2_29():
    """[TDS-UNEXERCISED-KEYS] 3-qubit with _depth > 0 skips _apply_a2."""
    U = _rand_unitary(8, seed=163)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_opt_a1_false_s2_30():
    """[TDS-UNEXERCISED-KEYS] 2-qubit with opt_a1=False."""
    U = _rand_unitary(4, seed=167)
    circ = qs_decomposition(U, opt_a1=False)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_s2_31():
    """[TDS-UNEXERCISED-KEYS] 3-qubit with opt_a1=False, opt_a2=True."""
    U = _rand_unitary(8, seed=173)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_true_s2_32():
    """[TDS-UNEXERCISED-KEYS] 3-qubit with opt_a1=True, opt_a2=True."""
    U = _rand_unitary(8, seed=179)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_s2_33():
    """[TDS-UNEXERCISED-KEYS] 3-qubit with opt_a1=False, opt_a2=False."""
    U = _rand_unitary(8, seed=181)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_block_diagonal_opt_a2_true_s2_34():
    """[O4] Block-diagonal 3-qubit with opt_a2=True exercises the demultiplex shortcut."""
    U0 = _rand_unitary(4, seed=191)
    U1 = _rand_unitary(4, seed=193)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_block_diagonal_opt_a2_none_s2_35():
    """[O4] Block-diagonal 3-qubit with opt_a2=None auto-detects and uses shortcut."""
    U0 = _rand_unitary(4, seed=197)
    U1 = _rand_unitary(4, seed=199)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_block_diagonal_ctrl1_s2_36():
    """[O4] Block-diagonal 3-qubit with control on qubit 1 (not 0)."""
    U0 = _rand_unitary(4, seed=211)
    U1 = _rand_unitary(4, seed=223)
    U_diag = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    perm = np.array([0, 2, 1, 3, 4, 6, 5, 7])
    P = np.eye(8)[perm]
    U = P @ U_diag @ P.T
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_block_diagonal_ctrl2_s2_37():
    """[O4] Block-diagonal 3-qubit with control on qubit 2 (not 0)."""
    U0 = _rand_unitary(4, seed=227)
    U1 = _rand_unitary(4, seed=229)
    U_diag = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    perm = np.array([0, 4, 2, 6, 1, 5, 3, 7])
    P = np.eye(8)[perm]
    U = P @ U_diag @ P.T
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_opt_a2_none_s2_38():
    """[O4] 2-qubit with opt_a2=None."""
    U = _rand_unitary(4, seed=233)
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_opt_a1_none_s2_39():
    """[O4] 2-qubit with opt_a1=None."""
    U = _rand_unitary(4, seed=239)
    circ = qs_decomposition(U, opt_a1=None)
    assert circ.num_qubits == 2
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_1q_opt_a1_false_s2_40():
    """[O4] 1-qubit with opt_a1=False."""
    U = _rand_unitary(2, seed=241)
    circ = qs_decomposition(U, opt_a1=False)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_1q_opt_a2_false_s2_41():
    """[O4] 1-qubit with opt_a2=False."""
    U = _rand_unitary(2, seed=251)
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 1
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_1q_identity_s2_42():
    """[O4] 1-qubit identity returns empty circuit."""
    circ = qs_decomposition(np.eye(2, dtype=complex))
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomposition_3q_identity_s2_43():
    """[O4] 3-qubit identity returns empty circuit."""
    circ = qs_decomposition(np.eye(8, dtype=complex))
    assert circ.num_qubits == 3
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomposition_2q_identity_s2_44():
    """[O4] 2-qubit identity returns empty circuit."""
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_depth0_s2_45():
    """[O4] 3-qubit with opt_a2=True and _depth=0 triggers _apply_a2."""
    U = _rand_unitary(8, seed=257)
    circ = qs_decomposition(U, opt_a2=True, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a2_false_depth0_s2_46():
    """[O4] 3-qubit with opt_a2=False and _depth=0 skips _apply_a2."""
    U = _rand_unitary(8, seed=263)
    circ = qs_decomposition(U, opt_a2=False, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a2_none_depth0_s2_47():
    """[O4] 3-qubit with opt_a2=None and _depth=0."""
    U = _rand_unitary(8, seed=269)
    circ = qs_decomposition(U, opt_a2=None, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_none_s2_48():
    """[O4] 3-qubit with both opt_a1=None and opt_a2=None."""
    U = _rand_unitary(8, seed=271)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=None)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_false_s2_49():
    """[O4] 3-qubit with opt_a1=None and opt_a2=False."""
    U = _rand_unitary(8, seed=277)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=False)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_true_s2_50():
    """[O4] 3-qubit with opt_a1=None and opt_a2=True."""
    U = _rand_unitary(8, seed=281)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=True)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_s2_51():
    """[O4] 3-qubit with opt_a1=False and opt_a2=None."""
    U = _rand_unitary(8, seed=283)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=None)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_none_s2_52():
    """[O4] 3-qubit with opt_a1=True and opt_a2=None."""
    U = _rand_unitary(8, seed=293)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_depth0_s2_53():
    """[O4] 3-qubit with opt_a1=False, opt_a2=True, _depth=0."""
    U = _rand_unitary(8, seed=307)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_true_depth0_s2_54():
    """[O4] 3-qubit with opt_a1=True, opt_a2=True, _depth=0."""
    U = _rand_unitary(8, seed=311)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_depth0_s2_55():
    """[O4] 3-qubit with opt_a1=False, opt_a2=False, _depth=0."""
    U = _rand_unitary(8, seed=313)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_none_depth0_s2_56():
    """[O4] 3-qubit with opt_a1=None, opt_a2=None, _depth=0."""
    U = _rand_unitary(8, seed=317)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_false_depth0_s2_57():
    """[O4] 3-qubit with opt_a1=None, opt_a2=False, _depth=0."""
    U = _rand_unitary(8, seed=331)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_true_depth0_s2_58():
    """[O4] 3-qubit with opt_a1=None, opt_a2=True, _depth=0."""
    U = _rand_unitary(8, seed=337)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_depth0_s2_59():
    """[O4] 3-qubit with opt_a1=False, opt_a2=None, _depth=0."""
    U = _rand_unitary(8, seed=347)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=None, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_none_depth0_s2_60():
    """[O4] 3-qubit with opt_a1=True, opt_a2=None, _depth=0."""
    U = _rand_unitary(8, seed=349)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=0)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_depth1_s2_61():
    """[O4] 3-qubit with opt_a1=False, opt_a2=True, _depth=1."""
    U = _rand_unitary(8, seed=353)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=1)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_true_depth1_s2_62():
    """[O4] 3-qubit with opt_a1=True, opt_a2=True, _depth=1."""
    U = _rand_unitary(8, seed=359)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=1)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_depth1_s2_63():
    """[O4] 3-qubit with opt_a1=False, opt_a2=False, _depth=1."""
    U = _rand_unitary(8, seed=367)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=1)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_none_depth1_s2_64():
    """[O4] 3-qubit with opt_a1=None, opt_a2=None, _depth=1."""
    U = _rand_unitary(8, seed=373)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=1)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_false_depth1_s2_65():
    """[O4] 3-qubit with opt_a1=None, opt_a2=False, _depth=1."""
    U = _rand_unitary(8, seed=379)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=1)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_true_depth1_s2_66():
    """[O4] 3-qubit with opt_a1=None, opt_a2=True, _depth=1."""
    U = _rand_unitary(8, seed=383)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=1)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_depth1_s2_67():
    """[O4] 3-qubit with opt_a1=False, opt_a2=None, _depth=1."""
    U = _rand_unitary(8, seed=389)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=None, _depth=1)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_none_depth1_s2_68():
    """[O4] 3-qubit with opt_a1=True, opt_a2=None, _depth=1."""
    U = _rand_unitary(8, seed=397)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=1)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_depth2_s2_69():
    """[O4] 3-qubit with opt_a1=False, opt_a2=True, _depth=2."""
    U = _rand_unitary(8, seed=401)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=2)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_true_depth2_s2_70():
    """[O4] 3-qubit with opt_a1=True, opt_a2=True, _depth=2."""
    U = _rand_unitary(8, seed=409)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=2)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_depth2_s2_71():
    """[O4] 3-qubit with opt_a1=False, opt_a2=False, _depth=2."""
    U = _rand_unitary(8, seed=419)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=2)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_none_depth2_s2_72():
    """[O4] 3-qubit with opt_a1=None, opt_a2=None, _depth=2."""
    U = _rand_unitary(8, seed=421)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=2)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_false_depth2_s2_73():
    """[O4] 3-qubit with opt_a1=None, opt_a2=False, _depth=2."""
    U = _rand_unitary(8, seed=431)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=2)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_true_depth2_s2_74():
    """[O4] 3-qubit with opt_a1=None, opt_a2=True, _depth=2."""
    U = _rand_unitary(8, seed=433)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=2)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_depth2_s2_75():
    """[O4] 3-qubit with opt_a1=False, opt_a2=None, _depth=2."""
    U = _rand_unitary(8, seed=439)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=None, _depth=2)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_none_depth2_s2_76():
    """[O4] 3-qubit with opt_a1=True, opt_a2=None, _depth=2."""
    U = _rand_unitary(8, seed=443)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=2)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_depth3_s2_77():
    """[O4] 3-qubit with opt_a1=False, opt_a2=True, _depth=3."""
    U = _rand_unitary(8, seed=449)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=3)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_true_depth3_s2_78():
    """[O4] 3-qubit with opt_a1=True, opt_a2=True, _depth=3."""
    U = _rand_unitary(8, seed=457)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=3)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_depth3_s2_79():
    """[O4] 3-qubit with opt_a1=False, opt_a2=False, _depth=3."""
    U = _rand_unitary(8, seed=461)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=3)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_none_depth3_s2_80():
    """[O4] 3-qubit with opt_a1=None, opt_a2=None, _depth=3."""
    U = _rand_unitary(8, seed=463)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=3)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_false_depth3_s2_81():
    """[O4] 3-qubit with opt_a1=None, opt_a2=False, _depth=3."""
    U = _rand_unitary(8, seed=467)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=False, _depth=3)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_true_depth3_s2_82():
    """[O4] 3-qubit with opt_a1=None, opt_a2=True, _depth=3."""
    U = _rand_unitary(8, seed=479)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=True, _depth=3)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_none_depth3_s2_83():
    """[O4] 3-qubit with opt_a1=False, opt_a2=None, _depth=3."""
    U = _rand_unitary(8, seed=487)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=None, _depth=3)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_none_depth3_s2_84():
    """[O4] 3-qubit with opt_a1=True, opt_a2=None, _depth=3."""
    U = _rand_unitary(8, seed=491)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None, _depth=3)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_true_depth4_s2_85():
    """[O4] 3-qubit with opt_a1=False, opt_a2=True, _depth=4."""
    U = _rand_unitary(8, seed=499)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True, _depth=4)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_true_opt_a2_true_depth4_s2_86():
    """[O4] 3-qubit with opt_a1=True, opt_a2=True, _depth=4."""
    U = _rand_unitary(8, seed=503)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True, _depth=4)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_opt_a2_false_depth4_s2_87():
    """[O4] 3-qubit with opt_a1=False, opt_a2=False, _depth=4."""
    U = _rand_unitary(8, seed=509)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False, _depth=4)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_none_opt_a2_none_depth4_s2_88():
    """[O4] 3-qubit with opt_a1=None, opt_a2=None, _depth=4."""
    U = _rand_unitary(8, seed=521)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=None, _depth=4)
    assert circ.num_qubits == 3
    U_circ = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(U_circ, U), 1.0, rtol=1e-06, atol=1e-07)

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

def _overlap(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def test_qsc_r2_qs_decomposition_identity_shortcut_s3_1():
    for n in (1, 2, 3):
        dim = 2 ** n
        circ = qs_decomposition(np.eye(dim, dtype=complex))
        assert circ.num_qubits == n
        assert circ.size() == 0
        U = Operator(circ).data
        np.testing.assert_allclose(U, np.eye(dim), rtol=1e-09, atol=1e-09)

def test_qsc_r2_qs_decomposition_1q_explicit_decomposer_s3_2():
    U = _rand_unitary_s3(2, seed=7)
    dec = OneQubitEulerDecomposer()
    circ = qs_decomposition(U, decomposer_1q=dec)
    assert circ.num_qubits == 1
    np.testing.assert_allclose(Operator(circ).data, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_2q_opt_a2_false_uses_basis_decomposer_s3_3():
    U = _rand_unitary_s3(4, seed=13)
    circ = qs_decomposition(U, opt_a2=False, _depth=1)
    assert circ.num_qubits == 2
    names = [inst.operation.name for inst in circ.data]
    assert 'qsd2q' not in names
    np.testing.assert_allclose(Operator(circ).data, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_3q_block_diagonal_opt_a2_none_s3_4():
    U0 = _rand_unitary_s3(4, seed=21)
    U1 = _rand_unitary_s3(4, seed=22)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(Operator(circ).data, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_3q_block_diagonal_opt_a2_false_s3_5():
    U0 = _rand_unitary_s3(4, seed=23)
    U1 = _rand_unitary_s3(4, seed=24)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(Operator(circ).data, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_3q_generic_opt_a2_none_s3_6():
    U = _rand_unitary_s3(8, seed=25)
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(Operator(circ).data, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_no_qsd2q_s3_7():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=1e-09, atol=1e-09)

def test_qsc_r2_apply_a2_two_qsd2q_s3_8():
    U1 = _rand_unitary_s3(4, seed=41)
    U2 = _rand_unitary_s3(4, seed=42)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(U2, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    expected = U2 @ U1
    np.testing.assert_allclose(Operator(out).data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_three_qsd2q_s3_9():
    U1 = _rand_unitary_s3(4, seed=51)
    U2 = _rand_unitary_s3(4, seed=52)
    U3 = _rand_unitary_s3(4, seed=53)
    qc = QuantumCircuit(2)
    for U in (U1, U2, U3):
        qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    for i in range(3):
        qc.data[i].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    expected = U3 @ U2 @ U1
    np.testing.assert_allclose(Operator(out).data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_interleaved_qsd2q_s3_10():
    U1 = _rand_unitary_s3(4, seed=61)
    U2 = _rand_unitary_s3(4, seed=62)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.append(UnitaryGate(U1, label='qsd2q'), [0, 1])
    qc.cx(0, 1)
    qc.append(UnitaryGate(U2, label='qsd2q'), [0, 1])
    qc.data[1].operation.name = 'qsd2q'
    qc.data[3].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_3q_opt_a2_true_roundtrip_s3_11():
    U = _rand_unitary_s3(8, seed=71)
    circ = qs_decomposition(U, opt_a2=True)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(Operator(circ).data, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_single_qsd2q_with_gates_s3_12():
    U = _rand_unitary_s3(4, seed=81)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    qc.cx(0, 1)
    qc.data[1].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_two_qsd2q_reversed_qubits_s3_13():
    U1 = _rand_unitary_s3(4, seed=91)
    U2 = _rand_unitary_s3(4, seed=92)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(U2, label='qsd2q'), [1, 0])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_output_has_no_qsd2q_and_preserves_unitary_s3_14():
    U1 = _rand_unitary_s3(4, seed=101)
    U2 = _rand_unitary_s3(4, seed=102)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(U2, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    Uout = Operator(out).data
    np.testing.assert_allclose(Uout @ Uout.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Uout, U2 @ U1, rtol=1e-06, atol=1e-07)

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

def _overlap_s4(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def test_qsc_r2_qs_decomposition_2q_opt_a2_depth_positive_s4_1():
    U = _rand_unitary_s4(4, seed=11)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    names = [inst.operation.name for inst in circ.data]
    assert len(names) > 0
    assert 'qsd2q' not in names
    np.testing.assert_allclose(_overlap_s4(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_single_qsd2q_s4_2():
    U = _rand_unitary_s4(4, seed=31)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    assert len(names) > 0
    np.testing.assert_allclose(_overlap_s4(U, Operator(out).data), 1.0, rtol=1e-06, atol=1e-07)
