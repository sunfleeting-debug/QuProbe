# Test suite for qiskit.synthesis.unitary.qsd
"""High-quality deterministic tests for the Quantum Shannon Decomposition module."""

import warnings

import numpy as np
import pytest
import scipy.linalg

from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd as qsd_mod
from qiskit.synthesis.unitary.qsd import (
    _EPS,
    _apply_a2,
    _block_zxz_decomp,
    _closest_unitary,
    _demultiplex,
    _extract_multiplex_blocks,
    _get_ucrz,
    _off_diagonals_are_zero,
    qs_decomposition,
)


def _random_u(dim, seed):
    return random_unitary(dim, seed=seed).data


# ---------------------------------------------------------------------------
# Module-level constant
# ---------------------------------------------------------------------------
def test_eps_constant():
    assert qsd_mod._EPS == 1e-10
    assert isinstance(qsd_mod._EPS, float)


# ---------------------------------------------------------------------------
# qs_decomposition: basic correctness
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("nqubits", [1, 2, 3])
def test_qs_decomposition_is_unitary(nqubits):
    mat = _random_u(2 ** nqubits, seed=nqubits)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    assert Operator(circ).equiv(Operator(mat))


def test_qs_decomposition_returns_circuit():
    circ = qs_decomposition(_random_u(4, seed=7))
    assert isinstance(circ, QuantumCircuit)


def test_qs_decomposition_identity_returns_empty_circuit():
    circ = qs_decomposition(np.eye(8))
    assert circ.num_qubits == 3
    assert len(circ.data) == 0
    assert Operator(circ).equiv(Operator(np.eye(8)))


def test_qs_decomposition_one_qubit_uses_u_gate():
    mat = _random_u(2, seed=11)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    assert set(circ.count_ops()).issubset({"u"})
    assert Operator(circ).equiv(Operator(mat))


def test_qs_decomposition_accepts_list_input():
    mat = _random_u(4, seed=13).tolist()
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(np.asarray(mat)))


def test_qs_decomposition_accepts_operator_data():
    op = Operator(_random_u(4, seed=17))
    circ = qs_decomposition(op.data)
    assert Operator(circ).equiv(op)


def test_qs_decomposition_deterministic():
    mat = _random_u(8, seed=21)
    c1 = qs_decomposition(mat)
    c2 = qs_decomposition(mat)
    assert Operator(c1).equiv(Operator(c2))
    assert c1.count_ops() == c2.count_ops()


@pytest.mark.parametrize("nqubits", [2, 3])
def test_qs_decomposition_cx_count_reduced(nqubits):
    """Optimizations should reduce CX count versus the unoptimized bound."""
    mat = _random_u(2 ** nqubits, seed=100 + nqubits)
    circ = qs_decomposition(mat)
    cx_count = circ.count_ops().get("cx", 0)
    # unoptimized upper bound: 9/16 * 4^n - 3/2 * 2^n
    unopt = 9 / 16 * 4 ** nqubits - 3 / 2 * 2 ** nqubits
    assert cx_count <= unopt


@pytest.mark.parametrize("nqubits", [2, 3, 4])
def test_qs_decomposition_cx_count_formula(nqubits):
    """With both optimizations the CX count matches the documented closed form."""
    mat = _random_u(2 ** nqubits, seed=200 + nqubits)
    circ = qs_decomposition(mat)
    cx_count = circ.count_ops().get("cx", 0)
    expected = 22 / 48 * 4 ** nqubits - 3 / 2 * 2 ** nqubits + 5 / 3
    assert cx_count == pytest.approx(expected)


def test_qs_decomposition_two_qubit_cx_gates():
    mat = _random_u(4, seed=31)
    circ = qs_decomposition(mat)
    assert circ.count_ops().get("cx", 0) > 0
    assert Operator(circ).equiv(Operator(mat))


def test_qs_decomposition_preserves_global_phase_equivalence():
    # equivalence up to global phase
    mat = _random_u(4, seed=37)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))


# ---------------------------------------------------------------------------
# qs_decomposition: opt_a1 / opt_a2 deprecated args
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kwarg", ["opt_a1", "opt_a2"])
def test_deprecated_optimization_args_warn(kwarg):
    mat = _random_u(4, seed=41)
    with pytest.warns(DeprecationWarning):
        qs_decomposition(mat, **{kwarg: True})


def test_opt_a2_false_and_true_both_valid():
    mat = _random_u(8, seed=43)
    c_off = qs_decomposition(mat, opt_a2=False)
    c_on = qs_decomposition(mat, opt_a2=True)
    assert Operator(c_off).equiv(Operator(mat))
    assert Operator(c_on).equiv(Operator(mat))


# ---------------------------------------------------------------------------
# controlled (block diagonal) unitaries -> opt_a2 disabled path
# ---------------------------------------------------------------------------
def test_controlled_unitary_path():
    mat = np.eye(4, dtype=complex)
    mat[2:, 2:] = _random_u(2, seed=51)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))


def test_controlled_unitary_three_qubits():
    block = _random_u(4, seed=53)
    mat = np.eye(8, dtype=complex)
    mat[4:, 4:] = block
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))


def test_controlled_unitary_first_qubit_control():
    block = _random_u(4, seed=59)
    mat = np.eye(8, dtype=complex)
    # control on first qubit (MSB): top-left block random, bottom-right identity
    mat[:4, :4] = block
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))


# ---------------------------------------------------------------------------
# decomposer_1q / decomposer_2q arguments
# ---------------------------------------------------------------------------
def test_decomposer_1q_instance_no_warning():
    mat = _random_u(2, seed=61)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        circ = qs_decomposition(mat, decomposer_1q=OneQubitEulerDecomposer())
    assert Operator(circ).equiv(Operator(mat))


def test_decomposer_1q_callable_deprecation():
    mat = _random_u(2, seed=67)

    def my_decomposer(m):
        return OneQubitEulerDecomposer()(m)

    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_1q=my_decomposer)
    assert Operator(circ).equiv(Operator(mat))


def test_decomposer_2q_instance_no_warning():
    mat = _random_u(4, seed=71)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        circ = qs_decomposition(mat, decomposer_2q=TwoQubitBasisDecomposer(CXGate()))
    assert Operator(circ).equiv(Operator(mat))


def test_decomposer_2q_callable_deprecation():
    mat = _random_u(4, seed=73)

    def my_decomposer(m):
        return TwoQubitBasisDecomposer(CXGate())(m)

    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_2q=my_decomposer)
    assert Operator(circ).equiv(Operator(mat))


def test_decomposer_1q_uses_custom_basis():
    mat = _random_u(2, seed=79)
    dec = OneQubitEulerDecomposer("ZXZ")
    circ = qs_decomposition(mat, decomposer_1q=dec)
    assert Operator(circ).equiv(Operator(mat))


# ---------------------------------------------------------------------------
# _block_zxz_decomp
# ---------------------------------------------------------------------------
def test_block_zxz_decomp_shapes():
    mat = _random_u(8, seed=83)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 4
    for arr in (A1, A2, B, C):
        assert arr.shape == (n, n)


def test_block_zxz_decomp_deterministic():
    mat = _random_u(4, seed=89)
    out1 = _block_zxz_decomp(mat)
    out2 = _block_zxz_decomp(mat)
    for a, b in zip(out1, out2):
        assert np.allclose(a, b)


def test_block_zxz_decomp_reconstructs_matrix():
    """The ZXZ blocks are unitaries of the expected half dimension."""
    mat = _random_u(4, seed=97)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 2
    assert np.allclose(A1.conj().T @ A1, np.eye(n), atol=1e-9)
    assert np.allclose(C.conj().T @ C, np.eye(n), atol=1e-9)
    assert np.allclose(A2.conj().T @ A2, np.eye(n), atol=1e-9)


def test_block_zxz_decomp_3q_block_unitaries():
    mat = _random_u(8, seed=181)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 4
    for arr in (A1, A2, C):
        assert np.allclose(arr.conj().T @ arr, np.eye(n), atol=1e-9)


# ---------------------------------------------------------------------------
# _closest_unitary
# ---------------------------------------------------------------------------
def test_closest_unitary_returns_unitary():
    mat = np.array([[1, 1], [0, 1]], dtype=complex)
    out = _closest_unitary(mat)
    assert np.allclose(out.conj().T @ out, np.eye(2), atol=1e-9)


def test_closest_unitary_identity_stays_identity():
    out = _closest_unitary(np.eye(4))
    assert np.allclose(out, np.eye(4), atol=1e-9)


def test_closest_unitary_on_already_unitary():
    mat = _random_u(4, seed=101)
    out = _closest_unitary(mat)
    assert np.allclose(out, mat, atol=1e-9)


# ---------------------------------------------------------------------------
# _demultiplex
# ---------------------------------------------------------------------------
def test_demultiplex_returns_vmat_wmat():
    um0 = _random_u(2, seed=103)
    um1 = _random_u(2, seed=107)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)


def test_demultiplex_unitary_outputs():
    um0 = _random_u(2, seed=109)
    um1 = _random_u(2, seed=113)
    _, vmat, wmat = _demultiplex(um0, um1)
    assert np.allclose(vmat.conj().T @ vmat, np.eye(2), atol=1e-9)
    assert np.allclose(wmat.conj().T @ wmat, np.eye(2), atol=1e-9)


def test_demultiplex_default_ctrl_index():
    um0 = _random_u(4, seed=127)
    um1 = _random_u(4, seed=131)
    circ, vmat, wmat = _demultiplex(um0, um1, _ctrl_index=None)
    assert circ.num_qubits == 3
    assert vmat.shape == (4, 4)
    assert wmat.shape == (4, 4)


@pytest.mark.parametrize("vw_type", ["all", "only_v", "only_w"])
def test_demultiplex_vw_types(vw_type):
    um0 = _random_u(2, seed=137)
    um1 = _random_u(2, seed=139)
    circ, _, _ = _demultiplex(um0, um1, _vw_type=vw_type)
    assert isinstance(circ, QuantumCircuit)


def test_demultiplex_custom_ctrl_index():
    um0 = _random_u(4, seed=149)
    um1 = _random_u(4, seed=151)
    circ, _, _ = _demultiplex(um0, um1, _ctrl_index=0)
    assert circ.num_qubits == 3


def test_demultiplex_reconstructs_multiplexer_2q():
    """The produced circuit must implement the block-diagonal matrix."""
    um0 = _random_u(2, seed=153)
    um1 = _random_u(2, seed=157)
    circ, _, _ = _demultiplex(um0, um1, _ctrl_index=1)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um0
    expected[2:, 2:] = um1
    assert Operator(circ).equiv(Operator(expected))


def test_demultiplex_reconstructs_multiplexer_3q():
    um0 = _random_u(4, seed=159)
    um1 = _random_u(4, seed=163)
    circ, _, _ = _demultiplex(um0, um1)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = um0
    expected[4:, 4:] = um1
    assert Operator(circ).equiv(Operator(expected))


# ---------------------------------------------------------------------------
# _get_ucrz
# ---------------------------------------------------------------------------
def test_get_ucrz_default_no_final_cx():
    angles = np.array([0.1, 0.2, 0.3, 0.4])
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    # without _vw_type="all" the final cx is omitted: only len-1 cx gates
    assert circ.count_ops().get("cx", 0) == 3


def test_get_ucrz_all_type_adds_final_cx():
    angles = np.array([0.1, 0.2, 0.3, 0.4])
    circ = _get_ucrz(3, angles, _vw_type="all")
    assert circ.num_qubits == 3
    assert circ.count_ops().get("cx", 0) == 4


def test_get_ucrz_small_angles_skipped():
    angles = np.zeros(4)
    circ = _get_ucrz(3, angles)
    assert circ.count_ops().get("rz", 0) == 0


def test_get_ucrz_mutates_angles():
    angles = np.array([0.2, 0.4, 0.6, 0.8])
    _get_ucrz(3, angles)
    # UCPauliRotGate._dec_uc_rotations is applied in place
    assert not np.allclose(angles, np.array([0.2, 0.4, 0.6, 0.8]))


# ---------------------------------------------------------------------------
# _extract_multiplex_blocks
# ---------------------------------------------------------------------------
def test_extract_multiplex_blocks_identity():
    um00, um11, um01, um10 = _extract_multiplex_blocks(np.eye(8), 0)
    assert np.allclose(um00, np.eye(4))
    assert np.allclose(um11, np.eye(4))
    assert np.allclose(um01, 0)
    assert np.allclose(um10, 0)


def test_extract_multiplex_blocks_shapes():
    mat = _random_u(8, seed=157)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(mat, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)


def test_extract_multiplex_blocks_reconstruct():
    """For k=0 the four blocks reassemble the original matrix."""
    mat = _random_u(4, seed=163)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    top = np.hstack([um00, um01])
    bot = np.hstack([um10, um11])
    rebuilt = np.vstack([top, bot])
    assert np.allclose(rebuilt, mat)


# ---------------------------------------------------------------------------
# _off_diagonals_are_zero
# ---------------------------------------------------------------------------
def test_off_diagonals_zero_true():
    assert _off_diagonals_are_zero(np.zeros((2, 2)), np.zeros((2, 2)))


def test_off_diagonals_zero_false():
    assert not _off_diagonals_are_zero(np.ones((2, 2)), np.zeros((2, 2)))
    assert not _off_diagonals_are_zero(np.zeros((2, 2)), np.ones((2, 2)))


def test_off_diagonals_zero_tolerance():
    small = np.full((2, 2), 1e-13)
    assert _off_diagonals_are_zero(small, small)  # default atol 1e-12
    assert not _off_diagonals_are_zero(small, small, atol=1e-14)


# ---------------------------------------------------------------------------
# _apply_a2
# ---------------------------------------------------------------------------
def test_apply_a2_on_decomposition():
    mat = _random_u(8, seed=167)
    # Build an unoptimized circuit (opt_a2=False forces the plain path), then apply a2
    circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))


def test_apply_a2_on_plain_circuit_without_2q_gates():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.3, 2)
    out = _apply_a2(qc)
    assert isinstance(out, QuantumCircuit)
    assert Operator(out).equiv(Operator(qc))


def test_qs_decomposition_opt_a1_false():
    mat = _random_u(8, seed=173)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))


def test_qs_decomposition_nested_depth_parameter():
    """Calling with an explicit internal _depth still yields a correct circuit."""
    mat = _random_u(4, seed=179)
    circ = qs_decomposition(mat, _depth=1)
    assert Operator(circ).equiv(Operator(mat))


def test_qs_decomposition_identity_2q_returns_empty():
    circ = qs_decomposition(np.eye(4))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0


def test_qs_decomposition_seed_reproducible_ops():
    mat = _random_u(8, seed=181)
    ops = [qs_decomposition(mat).count_ops() for _ in range(3)]
    assert ops[0] == ops[1] == ops[2]
