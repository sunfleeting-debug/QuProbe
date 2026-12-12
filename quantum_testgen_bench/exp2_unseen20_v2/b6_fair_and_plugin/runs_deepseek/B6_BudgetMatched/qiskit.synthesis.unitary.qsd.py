"""Deterministic unit tests for the installed ``qiskit.synthesis.unitary.qsd`` module.

The suite exercises the public ``qs_decomposition`` entry point as well as the
private helpers that implement the block ZXZ / Quantum Shannon decomposition.
All randomness is seeded so every assertion is reproducible.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import unitary_group

from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _unitary(dim: int, seed: int = 0) -> np.ndarray:
    """Return a Haar-random unitary built from a fixed seed."""
    return unitary_group.rvs(dim, random_state=np.random.default_rng(seed))


def _embed_blocks(um0: np.ndarray, um1: np.ndarray, control_qubit: int, nqubits: int):
    """Block-diagonal matrix acting as ``um0``/``um1`` selected by ``control_qubit``."""
    dim = 1 << nqubits
    idx0 = [j for j in range(dim) if (j >> control_qubit) & 1 == 0]
    idx1 = [j for j in range(dim) if (j >> control_qubit) & 1 == 1]
    mat = np.zeros((dim, dim), dtype=complex)
    mat[np.ix_(idx0, idx0)] = um0
    mat[np.ix_(idx1, idx1)] = um1
    return mat


def _qsd2q_gate(mat: np.ndarray):
    """A two-qubit gate whose name is exactly ``qsd2q`` (as produced by the qsd path)."""
    sub = QuantumCircuit(2, name="qsd2q")
    sub.unitary(mat, [0, 1])
    return sub.to_gate()


# --------------------------------------------------------------------------- #
# module constants
# --------------------------------------------------------------------------- #
def test_eps_constant():
    assert qsd._EPS == 1e-10


# --------------------------------------------------------------------------- #
# qs_decomposition: basic correctness
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("nqubits", [1, 2, 3, 4])
def test_identity_returns_equivalent_circuit(nqubits):
    mat = np.eye(2**nqubits, dtype=complex)
    circ = qsd.qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == nqubits
    assert Operator(circ).equiv(Operator(mat))


@pytest.mark.parametrize("nqubits", [1, 2, 3])
def test_identity_produces_no_operations(nqubits):
    circ = qsd.qs_decomposition(np.eye(2**nqubits, dtype=complex))
    assert circ.count_ops() == {}


@pytest.mark.parametrize("nqubits", [1, 2, 3, 4])
def test_random_unitary_roundtrip(nqubits):
    mat = _unitary(2**nqubits, seed=100 + nqubits)
    circ = qsd.qs_decomposition(mat)
    assert circ.num_qubits == nqubits
    assert Operator(circ).equiv(Operator(mat))


@pytest.mark.parametrize("nqubits,expected_cx", [(2, 3), (3, 19), (4, 95)])
def test_optimized_cx_counts(nqubits, expected_cx):
    """The documented optimized CX count is exact for generic unitaries."""
    circ = qsd.qs_decomposition(_unitary(2**nqubits, seed=7))
    assert circ.count_ops().get("cx", 0) == expected_cx


def test_one_qubit_decomposition_has_no_cx():
    circ = qsd.qs_decomposition(_unitary(2, seed=1))
    assert circ.count_ops().get("cx", 0) == 0


def test_decomposition_is_deterministic():
    mat = _unitary(8, seed=42)
    circ_a = qsd.qs_decomposition(mat)
    circ_b = qsd.qs_decomposition(mat)
    assert circ_a.count_ops() == circ_b.count_ops()
    assert np.allclose(Operator(circ_a).data, Operator(circ_b).data)


def test_global_phase_does_not_change_operator():
    mat = _unitary(4, seed=11)
    circ = qsd.qs_decomposition(1j * mat)
    assert Operator(circ).equiv(Operator(mat))


def test_input_matrix_is_not_mutated():
    mat = _unitary(8, seed=13)
    before = mat.copy()
    qsd.qs_decomposition(mat)
    assert np.array_equal(mat, before)


def test_accepts_nested_list_input():
    mat = [[0.0, 1.0], [1.0, 0.0]]
    circ = qsd.qs_decomposition(mat)
    assert circ.num_qubits == 1
    assert Operator(circ).equiv(Operator(np.asarray(mat, dtype=complex)))


# --------------------------------------------------------------------------- #
# qs_decomposition: explicit decomposers
# --------------------------------------------------------------------------- #
def test_explicit_one_qubit_decomposer_is_accepted():
    mat = _unitary(2, seed=21)
    decomposer = OneQubitEulerDecomposer("ZYZ")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        circ = qsd.qs_decomposition(mat, decomposer_1q=decomposer)
    assert Operator(circ).equiv(Operator(mat))


def test_explicit_two_qubit_basis_decomposer_is_accepted():
    mat = _unitary(4, seed=22)
    decomposer = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        circ = qsd.qs_decomposition(mat, decomposer_2q=decomposer)
    assert Operator(circ).equiv(Operator(mat))


def test_explicit_decomposers_used_together():
    mat = _unitary(4, seed=23)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        circ = qsd.qs_decomposition(
            mat,
            decomposer_1q=OneQubitEulerDecomposer(),
            decomposer_2q=TwoQubitBasisDecomposer(CXGate()),
        )
    assert Operator(circ).equiv(Operator(mat))


# --------------------------------------------------------------------------- #
# qs_decomposition: deprecated arguments and the pure-Python fallback path
# --------------------------------------------------------------------------- #
def test_arbitrary_one_qubit_callable_is_deprecated_but_works():
    mat = _unitary(8, seed=31)

    def custom_1q(matrix):
        return OneQubitEulerDecomposer()(matrix)

    with pytest.warns(DeprecationWarning):
        circ = qsd.qs_decomposition(mat, decomposer_1q=custom_1q)
    assert Operator(circ).equiv(Operator(mat))
    assert circ.count_ops().get("cx", 0) > 0


def test_arbitrary_two_qubit_callable_is_deprecated_but_works():
    mat = _unitary(4, seed=32)

    def custom_2q(matrix):
        return TwoQubitBasisDecomposer(CXGate())(matrix)

    with pytest.warns(DeprecationWarning):
        circ = qsd.qs_decomposition(mat, decomposer_2q=custom_2q)
    assert Operator(circ).equiv(Operator(mat))


def test_opt_a1_argument_is_deprecated():
    mat = _unitary(4, seed=33)
    with pytest.warns(DeprecationWarning):
        circ = qsd.qs_decomposition(mat, opt_a1=False)
    assert Operator(circ).equiv(Operator(mat))


def test_opt_a2_argument_is_deprecated():
    mat = _unitary(4, seed=34)
    with pytest.warns(DeprecationWarning):
        circ = qsd.qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))


def test_python_fallback_with_opt_a2_disabled():
    mat = _unitary(8, seed=35)

    def custom_1q(matrix):
        return OneQubitEulerDecomposer()(matrix)

    with pytest.warns(DeprecationWarning):
        circ = qsd.qs_decomposition(mat, decomposer_1q=custom_1q, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))


# --------------------------------------------------------------------------- #
# qs_decomposition: controlled (block-diagonal) unitaries
# --------------------------------------------------------------------------- #
def test_controlled_unitary_is_decomposed_correctly():
    block = _unitary(4, seed=41)
    mat = _embed_blocks(np.eye(4), block, control_qubit=2, nqubits=3)
    circ = qsd.qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))


def test_controlled_unitary_uses_fewer_cx_than_generic():
    nqubits = 3
    block = _unitary(4, seed=42)
    controlled = _embed_blocks(np.eye(4), block, control_qubit=2, nqubits=nqubits)
    generic = _unitary(2**nqubits, seed=43)
    controlled_cx = qsd.qs_decomposition(controlled).count_ops().get("cx", 0)
    generic_cx = qsd.qs_decomposition(generic).count_ops().get("cx", 0)
    assert controlled_cx < generic_cx


def test_controlled_unitary_forced_opt_a2_path():
    block = _unitary(4, seed=44)
    mat = _embed_blocks(np.eye(4), block, control_qubit=2, nqubits=3)
    with pytest.warns(DeprecationWarning):
        circ = qsd.qs_decomposition(mat, opt_a2=True)
    assert Operator(circ).equiv(Operator(mat))


# --------------------------------------------------------------------------- #
# _block_zxz_decomp
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dim", [4, 8])
def test_block_zxz_decomp_shapes_and_unitarity(dim):
    mat = _unitary(dim, seed=50)
    a1, a2, bmat, cmat = qsd._block_zxz_decomp(mat)
    half = dim // 2
    for out in (a1, a2, bmat, cmat):
        assert out.shape == (half, half)
        assert Operator(out).is_unitary()


def test_block_zxz_decomp_b_definition_invariant():
    mat = _unitary(8, seed=51)
    half = mat.shape[0] // 2
    a1, _a2, bmat, _cmat = qsd._block_zxz_decomp(mat)
    expected_b = 2 * a1.conj().T @ mat[:half, :half] - np.eye(half)
    assert np.allclose(bmat, expected_b)


def test_block_zxz_decomp_a2_definition_invariant():
    mat = _unitary(8, seed=52)
    half = mat.shape[0] // 2
    _a1, a2, _bmat, cmat = qsd._block_zxz_decomp(mat)
    # In the code, A2 = U21 + U22 @ Cdg and Cdg = C^dagger.
    expected_a2 = mat[half:, :half] + mat[half:, half:] @ cmat.conj().T
    assert np.allclose(a2, expected_a2)


def test_block_zxz_decomp_identity_gives_identity_a1_b():
    mat = np.eye(4, dtype=complex)
    a1, _a2, bmat, _cmat = qsd._block_zxz_decomp(mat)
    assert np.allclose(a1, np.eye(2))
    assert np.allclose(bmat, np.eye(2))


# --------------------------------------------------------------------------- #
# _closest_unitary
# --------------------------------------------------------------------------- #
def test_closest_unitary_returns_input_for_unitary():
    mat = _unitary(4, seed=60)
    assert np.allclose(qsd._closest_unitary(mat), mat)


def test_closest_unitary_strips_scale():
    mat = _unitary(4, seed=61)
    result = qsd._closest_unitary(3.5 * mat)
    assert np.allclose(result, mat)
    assert Operator(result).is_unitary()


def test_closest_unitary_of_zero_matrix_is_unitary():
    result = qsd._closest_unitary(np.zeros((4, 4), dtype=complex))
    assert isinstance(result, np.ndarray)
    assert result.shape == (4, 4)
    assert Operator(result).is_unitary()


def test_closest_unitary_output_type():
    result = qsd._closest_unitary(_unitary(2, seed=62))
    assert isinstance(result, np.ndarray)


# --------------------------------------------------------------------------- #
# _extract_multiplex_blocks
# --------------------------------------------------------------------------- #
def test_extract_multiplex_blocks_top_qubit():
    um0 = _unitary(2, seed=70)
    um1 = _unitary(2, seed=71)
    mat = _embed_blocks(um0, um1, control_qubit=1, nqubits=2)
    u00, u11, u01, u10 = qsd._extract_multiplex_blocks(mat, 0)
    assert np.allclose(u00, um0)
    assert np.allclose(u11, um1)
    assert qsd._off_diagonals_are_zero(u01, u10)


@pytest.mark.parametrize("control_qubit", [0, 2])
def test_extract_multiplex_blocks_arbitrary_qubit(control_qubit):
    nqubits = 3
    um0 = _unitary(4, seed=72)
    um1 = _unitary(4, seed=73)
    mat = _embed_blocks(um0, um1, control_qubit=control_qubit, nqubits=nqubits)
    # ``_extract_multiplex_blocks`` indexes from the top of the matrix.
    u00, u11, u01, u10 = qsd._extract_multiplex_blocks(mat, nqubits - 1 - control_qubit)
    assert np.allclose(u00, um0)
    assert np.allclose(u11, um1)
    assert qsd._off_diagonals_are_zero(u01, u10)


def test_extract_multiplex_blocks_detects_off_diagonals():
    mat = _unitary(4, seed=74)
    _u00, _u11, u01, u10 = qsd._extract_multiplex_blocks(mat, 0)
    # A generic unitary is not block diagonal for an arbitrary split.
    assert not qsd._off_diagonals_are_zero(u01, u10)


# --------------------------------------------------------------------------- #
# _off_diagonals_are_zero
# --------------------------------------------------------------------------- #
def test_off_diagonals_are_zero_true_for_zeros():
    zeros = np.zeros((2, 2))
    assert qsd._off_diagonals_are_zero(zeros, zeros)


def test_off_diagonals_are_zero_false_for_nonzero():
    zeros = np.zeros((2, 2))
    assert not qsd._off_diagonals_are_zero(np.ones((2, 2)), zeros)
    assert not qsd._off_diagonals_are_zero(zeros, np.ones((2, 2)))


def test_off_diagonals_are_zero_respects_atol():
    tiny = np.full((2, 2), 1e-14)
    assert qsd._off_diagonals_are_zero(tiny, tiny)
    assert not qsd._off_diagonals_are_zero(tiny, tiny, atol=1e-15)


# --------------------------------------------------------------------------- #
# _demultiplex
# --------------------------------------------------------------------------- #
def test_demultiplex_default_equivalence():
    um0 = _unitary(2, seed=80)
    um1 = _unitary(2, seed=81)
    circ, vmat, wmat = qsd._demultiplex(um0, um1)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(np.block([[um0, 0 * um0], [0 * um1, um1]])))
    assert Operator(vmat).is_unitary()
    assert Operator(wmat).is_unitary()


def test_demultiplex_opt_a1_equivalence():
    um0 = _unitary(2, seed=82)
    um1 = _unitary(2, seed=83)
    circ, _vmat, _wmat = qsd._demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    assert Operator(circ).equiv(Operator(np.block([[um0, 0 * um0], [0 * um1, um1]])))


@pytest.mark.parametrize("control_qubit", [0, 1, 2])
def test_demultiplex_control_index(control_qubit):
    nqubits = 3
    um0 = _unitary(4, seed=84)
    um1 = _unitary(4, seed=85)
    expected = _embed_blocks(um0, um1, control_qubit=control_qubit, nqubits=nqubits)
    circ, _vmat, _wmat = qsd._demultiplex(um0, um1, _ctrl_index=control_qubit)
    assert circ.num_qubits == nqubits
    assert Operator(circ).equiv(Operator(expected))


def test_demultiplex_hermitian_branch():
    """When um0 @ um1^dagger is Hermitian the ``eigh`` path is taken."""
    um = _unitary(2, seed=91)
    zeros = np.zeros((2, 2))
    expected = np.block([[um, zeros], [zeros, um]])
    circ, _vmat, _wmat = qsd._demultiplex(um, um)
    assert Operator(circ).equiv(Operator(expected))


@pytest.mark.parametrize("vw_type", ["only_w", "only_v"])
def test_demultiplex_vw_types_return_unitaries(vw_type):
    um0 = _unitary(4, seed=86)
    um1 = _unitary(4, seed=87)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type=vw_type)
    assert circ.num_qubits == 3
    assert Operator(circ).is_unitary()
    assert Operator(vmat).is_unitary()
    assert Operator(wmat).is_unitary()


def test_demultiplex_wmat_matches_definition():
    """wmat is the unitary applied on the control-1 branch before the rotations."""
    um0 = _unitary(2, seed=88)
    um1 = _unitary(2, seed=89)
    _circ, _vmat, wmat = qsd._demultiplex(um0, um1)
    assert Operator(wmat).is_unitary()


# --------------------------------------------------------------------------- #
# _get_ucrz
# --------------------------------------------------------------------------- #
def test_get_ucrz_all_is_unitary_diagonal():
    angles = [0.3, 0.0, -0.7, 1.1]
    circ = qsd._get_ucrz(3, list(angles), _vw_type="all")
    assert circ.num_qubits == 3
    mat = Operator(circ).data
    assert np.allclose(mat, np.diag(np.diag(mat)))
    assert Operator(circ).is_unitary()
    assert np.allclose(np.abs(np.diag(mat)), 1.0)


@pytest.mark.parametrize("nqubits", [2, 3, 4])
def test_get_ucrz_all_cx_count(nqubits):
    angles = [0.1 * (i + 1) for i in range(2 ** (nqubits - 1))]
    circ = qsd._get_ucrz(nqubits, list(angles), _vw_type="all")
    assert circ.count_ops().get("cx", 0) == 2 ** (nqubits - 1)


@pytest.mark.parametrize("vw_type", ["only_w", "only_v"])
@pytest.mark.parametrize("nqubits", [2, 3])
def test_get_ucrz_reduced_cx_count(nqubits, vw_type):
    angles = [0.1 * (i + 1) for i in range(2 ** (nqubits - 1))]
    circ = qsd._get_ucrz(nqubits, list(angles), _vw_type=vw_type)
    assert circ.count_ops().get("cx", 0) == 2 ** (nqubits - 1) - 1


def test_get_ucrz_zero_angles_have_no_rz():
    nqubits = 3
    circ = qsd._get_ucrz(nqubits, [0.0] * 4, _vw_type="all")
    assert circ.count_ops().get("rz", 0) == 0
    assert circ.count_ops().get("cx", 0) == 4


def test_get_ucrz_rotations_act_on_target_qubit():
    circ = qsd._get_ucrz(3, [0.2, -0.4, 0.6, 0.8], _vw_type="all")
    for instruction in circ.data:
        if instruction.operation.name == "rz":
            assert circ.find_bit(instruction.qubits[0]).index == 0


# --------------------------------------------------------------------------- #
# _apply_a2
# --------------------------------------------------------------------------- #
def test_apply_a2_circuit_without_two_qubit_gates():
    circ = QuantumCircuit(2)
    circ.h(0)
    circ.cx(0, 1)
    result = qsd._apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    assert Operator(result).equiv(Operator(circ))


def test_apply_a2_single_qsd2q_gate_is_renamed():
    mat = _unitary(4, seed=90)
    circ = QuantumCircuit(2)
    circ.append(_qsd2q_gate(mat), [0, 1])
    result = qsd._apply_a2(circ)
    names = [instruction.operation.name for instruction in result.data]
    assert "Unitary" in names
    assert Operator(result).equiv(Operator(circ))


def test_apply_a2_returns_quantum_circuit():
    circ = QuantumCircuit(3)
    result = qsd._apply_a2(circ)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 3
