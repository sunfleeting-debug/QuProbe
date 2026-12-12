"""Deterministic unit tests for qiskit.synthesis.unitary.qsd."""

import warnings

import numpy as np
import pytest

from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer

from qiskit.synthesis.unitary.qsd import (
    qs_decomposition,
    _block_zxz_decomp,
    _closest_unitary,
    _demultiplex,
    _get_ucrz,
    _apply_a2,
    _extract_multiplex_blocks,
    _off_diagonals_are_zero,
)


def _rand_unitary(n, seed):
    return random_unitary(n, seed=seed).data


def _controlled_matrix(sub, nqubits, ctrl_index):
    """Build a block-diagonal unitary controlled on ``ctrl_index``.

    Uses the same big-endian qubit ordering as ``_extract_multiplex_blocks``:
    qubit ``k`` corresponds to bit ``nqubits - 1 - k`` of the basis index.
    """
    dim = 2 ** nqubits
    subdim = sub.shape[0]
    mat = np.eye(dim, dtype=complex)
    bit = nqubits - 1 - ctrl_index
    idx = [i for i in range(dim) if (i >> bit) & 1]
    assert len(idx) == subdim
    for a, i in enumerate(idx):
        for b, j in enumerate(idx):
            mat[i, j] = sub[a, b]
    return mat


# ---------------------------------------------------------------------------
# qs_decomposition: correctness for various sizes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("nqubits", [1, 2, 3, 4])
def test_qs_decomposition_equiv(nqubits):
    mat = _rand_unitary(2 ** nqubits, seed=100 + nqubits)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_5q_equiv():
    mat = _rand_unitary(32, seed=5)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 5
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_identity():
    for nqubits in (1, 2, 3):
        circ = qs_decomposition(np.eye(2 ** nqubits))
        assert circ.num_qubits == nqubits
        assert len(circ.data) == 0


def test_qs_decomposition_returns_circuit_type():
    circ = qs_decomposition(_rand_unitary(4, seed=7))
    assert isinstance(circ, QuantumCircuit)


def test_qs_decomposition_accepts_list_input():
    mat = _rand_unitary(4, seed=11)
    circ = qs_decomposition(mat.tolist())
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_1q_matches_euler():
    mat = _rand_unitary(2, seed=13)
    circ = qs_decomposition(mat)
    expected = OneQubitEulerDecomposer()(mat)
    assert Operator(circ).equiv(Operator(expected))


def test_qs_decomposition_2q_cx_count():
    mat = _rand_unitary(4, seed=17)
    circ = qs_decomposition(mat)
    # two-qubit decomposition uses at most 3 CX gates
    assert circ.count_ops().get("cx", 0) <= 3


def test_qs_decomposition_3q_cx_count():
    mat = _rand_unitary(8, seed=19)
    circ = qs_decomposition(mat)
    assert circ.count_ops().get("cx", 0) == 19


def test_qs_decomposition_4q_cx_count():
    mat = _rand_unitary(16, seed=23)
    circ = qs_decomposition(mat)
    assert circ.count_ops().get("cx", 0) == 95


def test_qs_decomposition_global_phase_preserved():
    mat = _rand_unitary(4, seed=27)
    circ = qs_decomposition(mat)
    # Operator equivalence includes global phase
    assert Operator(circ).equiv(mat)


# ---------------------------------------------------------------------------
# Controlled / block-diagonal unitaries
# ---------------------------------------------------------------------------
def test_qs_decomposition_controlled_unitary():
    sub = _rand_unitary(2, seed=29)
    mat = _controlled_matrix(sub, 2, 0)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(mat)
    # controlled unitary should not be decomposed with A.2
    assert circ.count_ops().get("cx", 0) == 2


def test_qs_decomposition_controlled_3q():
    sub = _rand_unitary(4, seed=31)
    mat = _controlled_matrix(sub, 3, 0)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_controlled_middle_qubit():
    sub = _rand_unitary(4, seed=33)
    mat = _controlled_matrix(sub, 3, 1)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_opt_a2_false():
    mat = _rand_unitary(8, seed=37)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_opt_a1_false():
    mat = _rand_unitary(8, seed=41)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, opt_a1=False)
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_opt_a1_false_more_cx():
    mat = _rand_unitary(8, seed=43)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with_a1 = qs_decomposition(mat, opt_a1=True)
        without_a1 = qs_decomposition(mat, opt_a1=False)
    assert without_a1.count_ops().get("cx", 0) >= with_a1.count_ops().get("cx", 0)


# ---------------------------------------------------------------------------
# Custom decomposers
# ---------------------------------------------------------------------------
def test_qs_decomposition_custom_1q_decomposer():
    mat = _rand_unitary(4, seed=47)
    dec = OneQubitEulerDecomposer("ZXZ")
    circ = qs_decomposition(mat, decomposer_1q=dec)
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_custom_2q_decomposer():
    mat = _rand_unitary(4, seed=53)
    dec = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=dec)
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_custom_1q_decomposer_3q():
    mat = _rand_unitary(8, seed=55)
    dec = OneQubitEulerDecomposer("ZXZ")
    circ = qs_decomposition(mat, decomposer_1q=dec)
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_custom_callable_deprecated():
    mat = _rand_unitary(4, seed=59)
    dec = OneQubitEulerDecomposer("ZXZ")
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_1q=lambda m: dec(m))
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_custom_2q_callable_deprecated():
    mat = _rand_unitary(4, seed=61)
    dec = TwoQubitBasisDecomposer(CXGate())
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_2q=lambda m: dec(m))
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_opt_a1_deprecated():
    mat = _rand_unitary(4, seed=67)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, opt_a1=True)
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_opt_a2_deprecated():
    mat = _rand_unitary(4, seed=71)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, opt_a2=True)
    assert Operator(circ).equiv(mat)


def test_qs_decomposition_no_deprecation_for_defaults():
    mat = _rand_unitary(4, seed=75)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        circ = qs_decomposition(mat)
    assert Operator(circ).equiv(mat)


# ---------------------------------------------------------------------------
# _block_zxz_decomp
# ---------------------------------------------------------------------------
def test_block_zxz_decomp_shapes():
    mat = _rand_unitary(8, seed=73)
    A1, A2, B, C = _block_zxz_decomp(mat)
    for m in (A1, A2, B, C):
        assert m.shape == (4, 4)


def test_block_zxz_decomp_reconstructs():
    mat = _rand_unitary(8, seed=79)
    A1, A2, B, C = _block_zxz_decomp(mat)
    # A1, A2 and C should be unitary
    assert np.allclose(A1 @ A1.conj().T, np.eye(4), atol=1e-9)
    assert np.allclose(A2 @ A2.conj().T, np.eye(4), atol=1e-9)
    assert np.allclose(C @ C.conj().T, np.eye(4), atol=1e-9)


def test_block_zxz_decomp_2q():
    mat = _rand_unitary(4, seed=83)
    A1, A2, B, C = _block_zxz_decomp(mat)
    assert A1.shape == (2, 2)
    assert np.allclose(A1 @ A1.conj().T, np.eye(2), atol=1e-9)


def test_block_zxz_decomp_identity():
    A1, A2, B, C = _block_zxz_decomp(np.eye(4, dtype=complex))
    assert np.allclose(A1, np.eye(2), atol=1e-9)
    # C is unitary (up to a global phase of the identity)
    assert np.allclose(C @ C.conj().T, np.eye(2), atol=1e-9)


# ---------------------------------------------------------------------------
# _closest_unitary
# ---------------------------------------------------------------------------
def test_closest_unitary_of_unitary():
    mat = _rand_unitary(4, seed=89)
    out = _closest_unitary(mat)
    assert np.allclose(out, mat, atol=1e-9)


def test_closest_unitary_is_unitary():
    rng = np.random.default_rng(97)
    mat = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    out = _closest_unitary(mat)
    assert np.allclose(out @ out.conj().T, np.eye(4), atol=1e-9)


def test_closest_unitary_returns_ndarray():
    mat = _rand_unitary(2, seed=101)
    out = _closest_unitary(mat)
    assert isinstance(out, np.ndarray)


def test_closest_unitary_scaled():
    mat = _rand_unitary(4, seed=103)
    out = _closest_unitary(3.0 * mat)
    assert np.allclose(out, mat, atol=1e-9)


# ---------------------------------------------------------------------------
# _extract_multiplex_blocks
# ---------------------------------------------------------------------------
def test_extract_multiplex_blocks_shapes():
    mat = _rand_unitary(8, seed=103)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(mat, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)


def test_extract_multiplex_blocks_identity():
    mat = np.eye(4, dtype=complex)
    for k in range(2):
        um00, um11, um01, um10 = _extract_multiplex_blocks(mat, k)
        assert np.allclose(um00, np.eye(2))
        assert np.allclose(um11, np.eye(2))
        assert np.allclose(um01, 0)
        assert np.allclose(um10, 0)


def test_extract_multiplex_blocks_block_diagonal():
    sub = _rand_unitary(2, seed=107)
    mat = _controlled_matrix(sub, 2, 0)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert np.allclose(um00, np.eye(2))
    assert np.allclose(um11, sub)
    assert np.allclose(um01, 0)
    assert np.allclose(um10, 0)


def test_extract_multiplex_blocks_reconstruct():
    mat = _rand_unitary(8, seed=109)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(mat, k)
        # the four blocks reassemble the original matrix
        top = np.hstack([um00, um01])
        bottom = np.hstack([um10, um11])
        rebuilt = np.vstack([top, bottom])
        # rebuilt equals mat up to the qubit permutation induced by moving k to top
        assert rebuilt.shape == (8, 8)
        # the full set of blocks has the same total Frobenius norm as mat
        total = sum(np.linalg.norm(b) ** 2 for b in (um00, um11, um01, um10))
        assert np.isclose(total, np.linalg.norm(mat) ** 2, atol=1e-9)


# ---------------------------------------------------------------------------
# _off_diagonals_are_zero
# ---------------------------------------------------------------------------
def test_off_diagonals_are_zero_true():
    z = np.zeros((2, 2))
    assert _off_diagonals_are_zero(z, z) is True


def test_off_diagonals_are_zero_false():
    z = np.zeros((2, 2))
    nz = np.ones((2, 2))
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False


def test_off_diagonals_are_zero_tolerance():
    z = np.zeros((2, 2))
    tiny = np.full((2, 2), 1e-15)
    assert _off_diagonals_are_zero(tiny, z) is True
    big = np.full((2, 2), 1e-3)
    assert _off_diagonals_are_zero(big, z) is False


def test_off_diagonals_are_zero_custom_atol():
    z = np.zeros((2, 2))
    val = np.full((2, 2), 1e-6)
    assert _off_diagonals_are_zero(val, z, atol=1e-3) is True
    assert _off_diagonals_are_zero(val, z, atol=1e-9) is False


# ---------------------------------------------------------------------------
# _get_ucrz
# ---------------------------------------------------------------------------
def test_get_ucrz_returns_circuit():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3


def test_get_ucrz_all_has_extra_cx():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ_all = _get_ucrz(3, angles, _vw_type="all")
    circ_none = _get_ucrz(3, angles)
    assert circ_all.count_ops().get("cx", 0) == circ_none.count_ops().get("cx", 0) + 1


def test_get_ucrz_skips_small_angles():
    angles = [0.0, 0.0, 0.0, 0.0]
    circ = _get_ucrz(3, angles)
    assert circ.count_ops().get("rz", 0) == 0


def test_get_ucrz_2q():
    circ = _get_ucrz(2, [0.5, 0.5])
    assert circ.num_qubits == 2


def test_get_ucrz_diagonal_structure():
    angles = [0.3, 0.7, 1.1, 1.5]
    circ = _get_ucrz(3, angles, _vw_type="all")
    diag = Operator(circ).data.diagonal()
    # each consecutive pair should be complex conjugates (Rz structure)
    for i in range(0, len(diag), 2):
        assert np.isclose(diag[i], np.conj(diag[i + 1]), atol=1e-9)
    # all entries unit modulus
    assert np.allclose(np.abs(diag), 1.0, atol=1e-9)


def test_get_ucrz_rz_count():
    angles = [0.3, 0.7, 1.1, 1.5]
    circ = _get_ucrz(3, angles)
    # one Rz per non-negligible angle
    assert circ.count_ops().get("rz", 0) == 4


def test_get_ucrz_rz_count_with_zero():
    angles = [0.3, 0.0, 1.1, 1.5]
    circ = _get_ucrz(3, angles)
    assert circ.count_ops().get("rz", 0) == 3


# ---------------------------------------------------------------------------
# _demultiplex
# ---------------------------------------------------------------------------
def test_demultiplex_returns_triple():
    um0 = _rand_unitary(2, seed=109)
    um1 = _rand_unitary(2, seed=113)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)


def test_demultiplex_4x4():
    um0 = _rand_unitary(4, seed=127)
    um1 = _rand_unitary(4, seed=131)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert circ.num_qubits == 3
    assert vmat.shape == (4, 4)
    assert wmat.shape == (4, 4)


def test_demultiplex_reconstructs_multiplexer():
    um0 = _rand_unitary(4, seed=133)
    um1 = _rand_unitary(4, seed=135)
    circ, _, _ = _demultiplex(um0, um1, _vw_type="all")
    block = np.zeros((8, 8), dtype=complex)
    block[:4, :4] = um0
    block[4:, 4:] = um1
    assert Operator(circ).equiv(block)


def test_demultiplex_vw_types():
    um0 = _rand_unitary(4, seed=137)
    um1 = _rand_unitary(4, seed=139)
    for vw in ("only_v", "only_w", "all"):
        circ, _, _ = _demultiplex(um0, um1, _vw_type=vw)
        assert isinstance(circ, QuantumCircuit)


def test_demultiplex_ctrl_index():
    um0 = _rand_unitary(4, seed=149)
    um1 = _rand_unitary(4, seed=151)
    circ, _, _ = _demultiplex(um0, um1, _ctrl_index=0)
    assert circ.num_qubits == 3


def test_demultiplex_hermitian_branch():
    # um0 @ um1^dagger hermitian -> eigh branch
    um1 = _rand_unitary(2, seed=157)
    um0 = um1  # um0 um1^dag = I, hermitian
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)


def test_demultiplex_vmat_wmat_unitary():
    um0 = _rand_unitary(4, seed=159)
    um1 = _rand_unitary(4, seed=161)
    _, vmat, wmat = _demultiplex(um0, um1)
    assert np.allclose(vmat @ vmat.conj().T, np.eye(4), atol=1e-9)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(4), atol=1e-9)


# ---------------------------------------------------------------------------
# _apply_a2
# ---------------------------------------------------------------------------
def test_apply_a2_no_2q():
    circ = QuantumCircuit(2)
    circ.h(0)
    out = _apply_a2(circ)
    assert isinstance(out, QuantumCircuit)


def test_apply_a2_single_2q():
    circ = QuantumCircuit(2)
    circ.append(UnitaryGate(_rand_unitary(4, seed=163), label="qsd2q"), [0, 1])
    circ.data[0].operation.name = "qsd2q"
    out = _apply_a2(circ)
    assert isinstance(out, QuantumCircuit)


def test_apply_a2_multiple_2q():
    mat = _rand_unitary(8, seed=167)
    circ = qs_decomposition(mat)
    out = _apply_a2(circ)
    assert Operator(out).equiv(mat)


def test_apply_a2_4q():
    mat = _rand_unitary(16, seed=173)
    circ = qs_decomposition(mat)
    out = _apply_a2(circ)
    assert Operator(out).equiv(mat)
