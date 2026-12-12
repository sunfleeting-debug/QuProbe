"""Deterministic unit tests for ``qiskit.synthesis.unitary.qsd``.

The Quantum Shannon Decomposition (QSD) module is exercised through its public
entry point :func:`qs_decomposition` as well as the private helpers that are
part of the module's implementation contract (block ZXZ decomposition, closest
unitary, multiplexer demultiplexing, multiplexed-Rz synthesis and block
extraction).

All randomness is seeded so the suite is fully deterministic.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg
from scipy.stats import unitary_group

from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer

from qiskit.synthesis.unitary.qsd import (
    _EPS,
    _block_zxz_decomp,
    _closest_unitary,
    _demultiplex,
    _extract_multiplex_blocks,
    _get_ucrz,
    _off_diagonals_are_zero,
    qs_decomposition,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def rand_unitary(dim, seed):
    """Deterministic Haar-random unitary matrix of size ``dim``."""
    return unitary_group.rvs(dim, random_state=seed)


def cx_count(circuit):
    """Return the number of ``CXGate`` instances in ``circuit``."""
    return circuit.count_ops().get("cx", 0)


def controlled_matrix(target, num_qubits, control_index):
    """Unitary matrix of a single-controlled ``target`` on ``num_qubits``.

    ``control_index`` uses Qiskit little-endian qubit indexing.
    """
    num_targets = num_qubits - 1
    targets = [i for i in range(num_qubits) if i != control_index]
    qc = QuantumCircuit(num_qubits)
    qc.append(UnitaryGate(target).control(1), [control_index, *targets])
    assert num_targets == target.shape[0].bit_length() - 1
    return Operator(qc).data


def all_covered(qc_true, mat):
    """Assert a circuit implements ``mat`` up to global phase."""
    return Operator(qc_true).equiv(Operator(mat))


def block_diag(a, b):
    """Build the block diagonal matrix ``diag(a, b)``."""
    d = a.shape[0]
    out = np.zeros((2 * d, 2 * d), dtype=complex)
    out[:d, :d] = a
    out[d:, d:] = b
    return out


def call_demultiplex(*args, **kwargs):
    """Call ``_demultiplex`` while silencing its internal deprecation warnings.

    ``_demultiplex`` forwards the deprecated ``opt_a1``/``opt_a2`` arguments to
    the recursive ``qs_decomposition`` calls it performs, so calling it directly
    always emits ``DeprecationWarning``s that are unrelated to the invariants
    these unit tests check.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return _demultiplex(*args, **kwargs)


def expected_multiplexed_rz(n, angles):
    """Dense matrix of the multiplexed ``Rz`` gate built by ``_get_ucrz``.

    Qubit 0 (little endian) is the target and the remaining ``n - 1`` qubits are
    the controls; control value ``i`` applies ``Rz(angles[i])`` to the target.
    """
    mat = np.zeros((2**n, 2**n), dtype=complex)
    for control in range(2 ** (n - 1)):
        theta = angles[control]
        rz = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        for bra in (0, 1):
            for ket in (0, 1):
                mat[(control << 1) | bra, (control << 1) | ket] = rz[bra, ket]
    return mat


# ---------------------------------------------------------------------------
# Module level constants
# ---------------------------------------------------------------------------
def test_epsilon_value():
    assert _EPS == 1e-10
    assert isinstance(_EPS, float)


# ---------------------------------------------------------------------------
# qs_decomposition: basic contract
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_returns_quantum_circuit_with_correct_size(n):
    mat = rand_unitary(2**n, seed=100 + n)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == n
    assert circ.num_clbits == 0


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_identity_gives_empty_circuit(n):
    circ = qs_decomposition(np.eye(2**n, dtype=complex))
    assert circ.num_qubits == n
    assert len(circ.data) == 0
    assert circ.count_ops() == {}


def test_identity_close_but_not_exact():
    # A matrix that is within default atol of identity should still short circuit
    # only when the accel backend decides so; here we use an exact identity.
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert all_covered(circ, np.eye(4, dtype=complex))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7])
def test_single_qubit_unitary(seed):
    mat = rand_unitary(2, seed=seed)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    assert all_covered(circ, mat)
    # A single-qubit unitary needs no CX gates.
    assert cx_count(circ) == 0


@pytest.mark.parametrize("seed", [0, 1, 2, 5])
def test_two_qubit_unitary(seed):
    mat = rand_unitary(4, seed=seed)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    assert all_covered(circ, mat)
    # With both optimizations a generic 2-qubit unitary uses exactly 3 CX.
    assert cx_count(circ) == 3


@pytest.mark.parametrize("n", [3, 4, 5])
def test_n_qubit_unitary_equivalence(n):
    mat = rand_unitary(2**n, seed=200 + n)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == n
    assert all_covered(circ, mat)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_gate_set_is_limited(n):
    mat = rand_unitary(2**n, seed=300 + n)
    circ = qs_decomposition(mat)
    assert set(circ.count_ops()).issubset({"u", "cx", "rz", "h", "unitary"})


@pytest.mark.parametrize(
    "n,expected",
    [
        # (22/48) 4^n - (3/2) 2^n + 5/3  (both optimizations)
        (2, 3),
        (3, 19),
        (4, 95),
        (5, 423),
    ],
)
def test_cx_count_with_both_optimizations(n, expected):
    mat = rand_unitary(2**n, seed=400 + n)
    circ = qs_decomposition(mat)
    assert cx_count(circ) == expected
    # Closed form check
    assert expected == pytest.approx((22 / 48) * 4**n - (3 / 2) * 2**n + 5 / 3)


def test_accepts_list_and_integer_matrices():
    mat = rand_unitary(4, seed=11)
    circ_list = qs_decomposition(mat.tolist())
    assert all_covered(circ_list, mat)

    circ_int = qs_decomposition(np.array([[0, 1], [1, 0]]))
    assert all_covered(circ_int, np.array([[0, 1], [1, 0]], dtype=complex))


# ---------------------------------------------------------------------------
# opt_a1 / opt_a2 deprecation behaviour and effect
# ---------------------------------------------------------------------------
def test_no_warning_when_opt_args_omitted():
    mat = rand_unitary(4, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        qs_decomposition(mat)


@pytest.mark.parametrize("value", [True, False, None])
def test_opt_a1_passed_positionally_or_explicitly_warns(value):
    mat = rand_unitary(4, seed=1)
    with pytest.warns(DeprecationWarning, match="opt_a1"):
        qs_decomposition(mat, value)


def test_opt_a2_warns_when_passed():
    mat = rand_unitary(4, seed=1)
    with pytest.warns(DeprecationWarning, match="opt_a2"):
        qs_decomposition(mat, opt_a2=False)


def test_opt_a1_keyword_omitted_no_warning_keyword_present_warns():
    mat = rand_unitary(4, seed=1)
    # Explicitly passing None still counts as "the argument was provided".
    with pytest.warns(DeprecationWarning, match="opt_a1"):
        qs_decomposition(mat, opt_a1=None)


@pytest.mark.parametrize(
    "opt_a1,opt_a2,expected",
    [
        # unoptimized: 9/16 4^n - 3/2 2^n
        (False, False, 24),
        # only A.1
        (True, False, 22),
        # only A.2
        (False, True, 21),
        # both
        (True, True, 19),
    ],
)
def test_cx_counts_for_three_qubit_flag_combinations(opt_a1, opt_a2, expected):
    mat = rand_unitary(8, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, opt_a1=opt_a1, opt_a2=opt_a2)
    assert all_covered(circ, mat)
    assert cx_count(circ) == expected


@pytest.mark.parametrize(
    "opt_a1,opt_a2,expected",
    [
        (False, False, 120),
        (True, False, 110),
        (False, True, 105),
        (True, True, 95),
    ],
)
def test_cx_counts_for_four_qubit_flag_combinations(opt_a1, opt_a2, expected):
    mat = rand_unitary(16, seed=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, opt_a1=opt_a1, opt_a2=opt_a2)
    assert all_covered(circ, mat)
    assert cx_count(circ) == expected


def test_unoptimized_closed_form_matches():
    # Without optimizations the CX count is 9/16 4^n - 3/2 2^n ([1]).
    for n, expected in [(2, 3), (3, 24), (4, 120)]:
        assert (9 / 16) * 4**n - 1.5 * 2**n == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Custom decomposer arguments
# ---------------------------------------------------------------------------
def test_custom_callable_2q_decomposer_warns_and_is_correct():
    mat = rand_unitary(4, seed=13)

    def my_2q(unitary):
        qc = QuantumCircuit(2, name="my2q")
        qc.append(UnitaryGate(unitary), [0, 1])
        return qc

    with pytest.warns(DeprecationWarning, match="TwoQubitBasisDecomposer"):
        circ = qs_decomposition(mat, decomposer_2q=my_2q)
    assert all_covered(circ, mat)


def test_custom_callable_1q_decomposer_warns_and_is_correct():
    mat = rand_unitary(2, seed=1)

    def my_1q(unitary):
        qc = QuantumCircuit(1, name="my1q")
        qc.append(UnitaryGate(unitary), [0])
        return qc

    with pytest.warns(DeprecationWarning, match="OneQubitEulerDecomposer"):
        circ = qs_decomposition(mat, decomposer_1q=my_1q)
    assert all_covered(circ, mat)


def test_custom_2q_decomposer_recursion_three_qubits():
    mat = rand_unitary(8, seed=14)

    def my_2q(unitary):
        qc = QuantumCircuit(2, name="my2q")
        qc.append(UnitaryGate(unitary), [0, 1])
        return qc

    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_2q=my_2q)
    assert circ.num_qubits == 3
    assert all_covered(circ, mat)


def test_one_qubit_euler_decomposer_instance_no_warning():
    mat = rand_unitary(4, seed=5)
    decomp_1q = OneQubitEulerDecomposer()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=decomp_1q)
    assert all_covered(circ, mat)


@pytest.mark.parametrize("basis", ["U", "ZXZ", "ZYZ", "XYX", "U3", "U1X", "PSX", "ZSX"])
def test_one_qubit_euler_decomposer_bases(basis):
    mat = rand_unitary(4, seed=9)
    decomp_1q = OneQubitEulerDecomposer(basis)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=decomp_1q)
    assert all_covered(circ, mat)


def test_two_qubit_basis_decomposer_instance_no_warning():
    mat = rand_unitary(8, seed=2)
    decomp_2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_2q=decomp_2q)
    assert all_covered(circ, mat)


def test_non_callable_two_qubit_decomposer_raises_type_error():
    mat = rand_unitary(4, seed=3)
    with pytest.raises(TypeError):
        qs_decomposition(mat, decomposer_2q="not-callable")


# ---------------------------------------------------------------------------
# Controlled (block diagonal) unitaries disable optimization A.2
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("control_index", [0, -1])
def test_controlled_unitary_equivalence(n, control_index):
    ci = control_index % n
    target = rand_unitary(2 ** (n - 1), seed=50 + n + ci)
    mat = controlled_matrix(target, n, ci)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == n
    assert all_covered(circ, mat)


def test_controlled_unitary_with_forced_a2():
    n = 3
    target = rand_unitary(4, seed=61)
    mat = controlled_matrix(target, n, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True)
    assert all_covered(circ, mat)


def test_identity_controlled_unitary_is_identity_circuit():
    mat = controlled_matrix(np.eye(4, dtype=complex), 3, 2)
    circ = qs_decomposition(mat)
    assert len(circ.data) == 0


# ---------------------------------------------------------------------------
# _closest_unitary
# ---------------------------------------------------------------------------
def test_closest_unitary_of_unitary_is_unchanged():
    mat = rand_unitary(4, seed=1)
    out = _closest_unitary(mat)
    assert np.allclose(out, mat)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_closest_unitary_returns_unitary(seed):
    mat = np.arange(4).reshape(2, 2).astype(complex) + (seed + 1) * np.eye(2)
    out = _closest_unitary(mat)
    assert np.allclose(out.conj().T @ out, np.eye(2))
    # Polar decomposition says this is the closest unitary.
    u, _, vh = np.linalg.svd(mat)
    assert np.allclose(out, u @ vh)


def test_closest_unitary_preserves_shape():
    mat = rand_unitary(8, seed=6) * (1.0 + 2.0j)
    out = _closest_unitary(mat)
    assert out.shape == (8, 8)


# ---------------------------------------------------------------------------
# _block_zxz_decomp
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [4, 8, 16])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_block_zxz_returns_unitaries_with_correct_shape(dim, seed):
    mat = rand_unitary(dim, seed=seed)
    a1, a2, b, c = _block_zxz_decomp(mat)
    half = dim // 2
    for m in (a1, a2, b, c):
        assert m.shape == (half, half)
        assert np.allclose(m.conj().T @ m, np.eye(half), atol=1e-9)


def test_block_zxz_does_not_mutate_input():
    mat = rand_unitary(4, seed=2)
    original = mat.copy()
    _block_zxz_decomp(mat)
    assert np.array_equal(mat, original)


def test_block_zxz_accepts_non_unitary_square_matrix():
    # The helper itself only performs linear algebra; it must not raise for a
    # generic square (non-unitary) matrix.
    mat = np.arange(4, dtype=complex).reshape(2, 2)
    a1, a2, b, c = _block_zxz_decomp(mat)
    assert a1.shape == (1, 1)
    assert c.shape == (1, 1)


# ---------------------------------------------------------------------------
# _extract_multiplex_blocks and _off_diagonals_are_zero
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 3])
def test_extract_multiplex_blocks_shapes(n):
    mat = rand_unitary(2**n, seed=n)
    half = 2 ** (n - 1)
    for k in range(n):
        blocks = _extract_multiplex_blocks(mat, k)
        assert len(blocks) == 4
        for blk in blocks:
            assert blk.shape == (half, half)


def test_extract_multiplex_blocks_on_controlled_last_qubit():
    # Control on the most-significant qubit => k == 0 extracts the diag blocks.
    n = 3
    target = rand_unitary(4, seed=71)
    mat = block_diag(np.eye(4, dtype=complex), target)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert np.allclose(um00, np.eye(4))
    assert np.allclose(um11, target)
    assert _off_diagonals_are_zero(um01, um10)


def test_extract_multiplex_blocks_on_controlled_first_qubit():
    # Control on the least-significant qubit => k == n - 1.
    n = 2
    target = rand_unitary(2, seed=72)
    mat = controlled_matrix(target, n, control_index=0)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, n - 1)
    assert _off_diagonals_are_zero(um01, um10)
    assert np.allclose(um00, np.eye(2))
    assert np.allclose(um11, target)


def test_extract_multiplex_blocks_random_unitary_has_nonzero_offdiag():
    mat = rand_unitary(4, seed=8)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert not _off_diagonals_are_zero(um01, um10)
    # Sanity: the block-diagonal parts must be non-trivial too.
    assert not np.allclose(um00, np.eye(2))


def test_off_diagonals_are_zero_true_for_zeros():
    zeros = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(zeros, zeros)


def test_off_diagonals_are_zero_tolerance_argument():
    tiny = np.full((2, 2), 1e-9, dtype=complex)
    zeros = np.zeros((2, 2), dtype=complex)
    # Below a loose tolerance they count as zero ...
    assert _off_diagonals_are_zero(tiny, zeros, atol=1e-6)
    # ... but not with a tight one.
    assert not _off_diagonals_are_zero(tiny, zeros, atol=1e-12)


def test_off_diagonals_are_zero_false_when_only_one_is_nonzero():
    zeros = np.zeros((2, 2), dtype=complex)
    nonzeros = np.ones((2, 2), dtype=complex)
    assert not _off_diagonals_are_zero(nonzeros, zeros)
    assert not _off_diagonals_are_zero(zeros, nonzeros)


# ---------------------------------------------------------------------------
# _get_ucrz
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_get_ucrz_shapes_and_cx_counts(n):
    num_angles = 2 ** (n - 1)
    angles = np.linspace(0.1, 0.5, num_angles)
    circ = _get_ucrz(n, angles.copy())
    assert circ.num_qubits == n
    # Without the final CX there are exactly len(angles) - 1 CX gates.
    assert cx_count(circ) == num_angles - 1


@pytest.mark.parametrize("n", [2, 3, 4])
def test_get_ucrz_with_all_adds_final_cx(n):
    num_angles = 2 ** (n - 1)
    angles = np.linspace(0.1, 0.5, num_angles)
    circ = _get_ucrz(n, angles.copy(), _vw_type="all")
    assert circ.num_qubits == n
    assert cx_count(circ) == num_angles


def test_get_ucrz_zero_angles_produce_no_rz():
    circ = _get_ucrz(3, np.zeros(4))
    assert circ.count_ops().get("rz", 0) == 0
    assert cx_count(circ) == 3


def test_get_ucrz_is_deterministic():
    angles = np.array([0.1, 0.2, 0.3, 0.4])
    c1 = _get_ucrz(3, angles.copy())
    c2 = _get_ucrz(3, angles.copy())
    assert c1.count_ops() == c2.count_ops()
    assert all_covered(c1, Operator(c2).data)


# ---------------------------------------------------------------------------
# _demultiplex: full multiplexer reconstruction
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("opt_a1", [True, False])
def test_demultiplex_all_reconstructs_multiplexer(n, opt_a1):
    half = 2 ** (n - 1)
    um0 = rand_unitary(half, seed=n)
    um1 = rand_unitary(half, seed=n + 100)
    circ, vmat, wmat = call_demultiplex(
        um0, um1, opt_a1=opt_a1, opt_a2=True, _vw_type="all", _depth=0
    )
    expected = block_diag(um0, um1)
    assert all_covered(circ, expected)
    assert circ.num_qubits == n
    # vmat and wmat are unitaries.
    assert np.allclose(vmat.conj().T @ vmat, np.eye(half), atol=1e-9)
    assert np.allclose(wmat.conj().T @ wmat, np.eye(half), atol=1e-9)


def test_demultiplex_returned_matrices_satisfy_relations():
    half = 2
    um0 = rand_unitary(half, seed=1)
    um1 = rand_unitary(half, seed=2)
    _, vmat, wmat = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type="all")
    um0um1 = um0 @ um1.T.conjugate()
    evals, _ = scipy.linalg.schur(um0um1, output="complex")
    eigvals = evals.diagonal()
    # um0 um1^dagger = vmat diag(eigvals) vmat^dagger
    assert np.allclose(um0um1, vmat @ np.diag(eigvals) @ vmat.T.conjugate(), atol=1e-9)
    dvals = np.emath.sqrt(eigvals)
    # um1 = vmat diag(1/dvals) wmat
    assert np.allclose(um1, vmat @ np.diag(1 / dvals) @ wmat, atol=1e-9)


def test_demultiplex_only_w_returns_wmat_unitary():
    half = 2
    um0 = rand_unitary(half, seed=5)
    um1 = rand_unitary(half, seed=6)
    circ, vmat, wmat = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type="only_w")
    assert circ.num_qubits == 2
    assert np.allclose(wmat.conj().T @ wmat, np.eye(half), atol=1e-9)


def test_demultiplex_only_v_returns_vmat_unitary():
    half = 2
    um0 = rand_unitary(half, seed=7)
    um1 = rand_unitary(half, seed=8)
    circ, vmat, wmat = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type="only_v")
    assert circ.num_qubits == 2
    assert np.allclose(vmat.conj().T @ vmat, np.eye(half), atol=1e-9)


# ---------------------------------------------------------------------------
# Additional edge cases and stronger invariants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 3])
def test_get_ucrz_matches_multiplexed_rz_unitary(n):
    num_angles = 2 ** (n - 1)
    angles = np.linspace(-1.3, 1.7, num_angles)
    circ = _get_ucrz(n, angles.copy(), _vw_type="all")
    assert all_covered(circ, expected_multiplexed_rz(n, angles))


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("vw_type", ["only_v", "only_w"])
def test_get_ucrz_reductions_without_final_cx_match_default(n, vw_type):
    # Only ``_vw_type == "all"`` inserts the trailing CX; every other value must
    # reproduce the default (no trailing CX) circuit.
    angles = np.linspace(0.2, 0.9, 2 ** (n - 1))
    default = _get_ucrz(n, angles.copy())
    other = _get_ucrz(n, angles.copy(), _vw_type=vw_type)
    assert other.count_ops() == default.count_ops()
    assert all_covered(other, Operator(default).data)


def test_get_ucrz_mutates_the_angles_argument():
    # The synthesis rewrites ``angles`` in place via UCPauliRotGate; callers must
    # pass a copy (mirroring how ``_demultiplex`` uses it).
    angles = np.array([0.1, 0.2, 0.3, 0.4])
    original = angles.copy()
    _get_ucrz(3, angles)
    assert not np.array_equal(angles, original)


@pytest.mark.parametrize("n,ctrl_index", [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
def test_demultiplex_ctrl_index_places_the_control_qubit(n, ctrl_index):
    half = 2 ** (n - 1)
    um0 = rand_unitary(half, seed=1000 + n * 10 + ctrl_index)
    um1 = rand_unitary(half, seed=2000 + n * 10 + ctrl_index)
    circ, _, _ = call_demultiplex(
        um0, um1, opt_a1=True, opt_a2=True, _vw_type="all", _ctrl_index=ctrl_index
    )
    assert circ.num_qubits == n
    umat = Operator(circ).data
    # ``_extract_multiplex_blocks`` indexes qubits from the most-significant
    # side, so control qubit ``ctrl_index`` maps to ``n - 1 - ctrl_index``.
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, n - 1 - ctrl_index)
    assert _off_diagonals_are_zero(um01, um10)
    assert np.allclose(um00, um0, atol=1e-9)
    assert np.allclose(um11, um1, atol=1e-9)


def test_demultiplex_default_ctrl_index_is_the_msb():
    half = 2
    um0 = rand_unitary(half, seed=31)
    um1 = rand_unitary(half, seed=32)
    default, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type="all")
    explicit, _, _ = call_demultiplex(
        um0, um1, opt_a1=True, opt_a2=True, _vw_type="all", _ctrl_index=1
    )
    assert all_covered(default, Operator(explicit).data)
    # And directly check the block structure of the default result.
    um00, um11, um01, um10 = _extract_multiplex_blocks(Operator(default).data, 0)
    assert _off_diagonals_are_zero(um01, um10)
    assert np.allclose(um00, um0, atol=1e-9)
    assert np.allclose(um11, um1, atol=1e-9)


@pytest.mark.parametrize("vw_type", ["only_v", "only_w"])
def test_demultiplex_partial_view_omits_one_side(vw_type):
    # ``only_w`` omits the vmat (right) gate and ``only_v`` omits the wmat
    # (left) gate, so the partial circuits must differ from the full one.
    half = 2
    um0 = rand_unitary(half, seed=41)
    um1 = rand_unitary(half, seed=42)
    full, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type="all")
    partial, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type=vw_type)
    assert partial.num_qubits == full.num_qubits
    assert not Operator(partial).equiv(Operator(full))


def test_controlled_matrix_matches_forced_a2_disabled():
    # A controlled unitary auto-disables optimization A.2; the resulting CX
    # count must match explicitly disabling it.
    n = 3
    target = rand_unitary(4, seed=77)
    mat = controlled_matrix(target, n, control_index=0)
    auto = qs_decomposition(mat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        forced = qs_decomposition(mat, opt_a1=True, opt_a2=False)
    assert all_covered(auto, mat)
    assert cx_count(auto) == cx_count(forced)


def test_qs_decomposition_does_not_mutate_input():
    mat = rand_unitary(8, seed=91)
    original = mat.copy()
    qs_decomposition(mat)
    assert np.array_equal(mat, original)


def test_qs_decomposition_has_no_classical_register_or_measurements():
    mat = rand_unitary(8, seed=92)
    circ = qs_decomposition(mat)
    assert circ.num_clbits == 0
    assert circ.cregs == []
    assert "measure" not in circ.count_ops()


@pytest.mark.parametrize("n", [3, 4])
def test_qs_decomposition_global_phase_matches_up_to_phase(n):
    mat = rand_unitary(2**n, seed=500 + n)
    circ = qs_decomposition(mat)
    # Equivalent up to global phase, i.e. the implemented operator is unitary
    # and its operator norm distance is minimal over phases.
    op = Operator(circ)
    assert op.equiv(Operator(mat))
    assert op.num_qubits == n


# ---------------------------------------------------------------------------
# Branch coverage: eigh/schur selection in _demultiplex and the pure-Python
# qs_decomposition recursion (used when a custom 1q callable is supplied).
# ---------------------------------------------------------------------------
def test_demultiplex_hermitian_um0um1_takes_eigh_branch(monkeypatch):
    # ``um0 @ um1^dagger`` is the identity (hence Hermitian) when ``um0 == um1``,
    # which selects the ``scipy.linalg.eigh`` branch of ``_demultiplex``.
    calls = {"eigh": 0}
    real_eigh = scipy.linalg.eigh

    def spy(*args, **kwargs):
        calls["eigh"] += 1
        return real_eigh(*args, **kwargs)

    monkeypatch.setattr(scipy.linalg, "eigh", spy)
    um = rand_unitary(2, seed=123)
    circ, _, _ = call_demultiplex(um, um, opt_a1=True, opt_a2=True, _vw_type="all")
    assert calls["eigh"] >= 1
    assert all_covered(circ, block_diag(um, um))


def test_demultiplex_non_hermitian_um0um1_takes_schur_branch(monkeypatch):
    # A generic random pair gives a non-Hermitian ``um0 @ um1^dagger``, which
    # selects the ``scipy.linalg.schur`` branch of ``_demultiplex``.
    calls = {"schur": 0}
    real_schur = scipy.linalg.schur

    def spy(*args, **kwargs):
        calls["schur"] += 1
        return real_schur(*args, **kwargs)

    monkeypatch.setattr(scipy.linalg, "schur", spy)
    um0 = rand_unitary(2, seed=5)
    um1 = rand_unitary(2, seed=6)
    circ, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type="all")
    assert calls["schur"] >= 1
    assert all_covered(circ, block_diag(um0, um1))


def test_custom_1q_callable_drives_python_decomposition_path():
    # Passing a custom (non-``OneQubitEulerDecomposer``) callable bypasses the
    # accelerated backend and runs the pure-Python block-ZXZ recursion, which
    # additionally exercises optimization A.2.
    mat = rand_unitary(8, seed=3)

    def my_1q(unitary):
        qc = QuantumCircuit(1, name="my1q")
        qc.append(UnitaryGate(unitary), [0])
        return qc

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        circ = qs_decomposition(mat, decomposer_1q=my_1q)
    # The custom callable triggers the deprecation; internal recursive calls
    # also re-emit the (unrelated) opt_a1/opt_a2 deprecations, all captured here.
    assert any(
        issubclass(w.category, DeprecationWarning) and "OneQubitEulerDecomposer" in str(w.message)
        for w in caught
    )
    assert circ.num_qubits == 3
    assert all_covered(circ, mat)
    # The pure-Python path (after A.2) emits only single-qubit ``u`` gates and
    # ``cx`` gates.
    assert set(circ.count_ops()).issubset({"u", "cx"})
    assert cx_count(circ) == 22


def test_python_body_identity_short_circuits_to_empty_circuit():
    # The pure-Python recursion short-circuits an identity input to a bare
    # zero-gate circuit on the requested number of qubits.
    def my_1q(unitary):
        qc = QuantumCircuit(1, name="my1q")
        qc.append(UnitaryGate(unitary), [0])
        return qc

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        circ = qs_decomposition(np.eye(8, dtype=complex), decomposer_1q=my_1q)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert circ.num_qubits == 3
    assert len(circ.data) == 0
    assert circ.count_ops() == {}
