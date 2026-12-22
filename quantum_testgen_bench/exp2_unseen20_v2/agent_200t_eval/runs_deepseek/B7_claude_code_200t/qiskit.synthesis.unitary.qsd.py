"""Deterministic pytest suite for qiskit.synthesis.unitary.qsd."""

import warnings

import numpy as np
import pytest
import scipy.linalg

from qiskit import QuantumCircuit
from qiskit.circuit.library import CZGate, UnitaryGate, iSwapGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd
from qiskit.synthesis.unitary.qsd import (
    _apply_a2,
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
    return random_unitary(dim, seed=seed).data


def assert_equiv(circuit, matrix, atol=1e-8):
    assert circuit.num_qubits == int(np.log2(matrix.shape[0]))
    assert np.allclose(Operator(circuit).data, matrix, atol=atol)


def named_1q_decomposer(mat):
    """Custom callable 1Q decomposer (deprecated path, triggers Python fallback)."""
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(mat), [0])
    return qc


def named_2q_decomposer(mat):
    """Custom callable 2Q decomposer (deprecated path, triggers Python fallback)."""
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(mat), [0, 1])
    return qc


def make_qsd2q_instruction(mat):
    """Build a 3-qubit-instruction whose operation is a 2Q circuit named 'qsd2q'."""
    inner = QuantumCircuit(2, name="qsd2q")
    inner.append(UnitaryGate(mat), [0, 1])
    return inner.to_instruction()


def controlled_matrix(inner_seed, total_qubits=3, ctrl_qubit=0):
    """Unitary matrix of a single-controlled (total_qubits-1)-qubit random unitary."""
    inner_dim = 2 ** (total_qubits - 1)
    inner = random_unitary(inner_dim, seed=inner_seed)
    gate = UnitaryGate(inner).control(1)
    others = [q for q in range(total_qubits) if q != ctrl_qubit]
    qc = QuantumCircuit(total_qubits)
    qc.append(gate, [ctrl_qubit] + others)
    return Operator(qc).data


# ---------------------------------------------------------------------------
# qs_decomposition: identity / trivial inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nqubits", [1, 2, 3, 4])
def test_identity_returns_empty_circuit(nqubits):
    dim = 2 ** nqubits
    circ = qs_decomposition(np.eye(dim, dtype=complex))
    assert circ.num_qubits == nqubits
    assert len(circ.data) == 0
    assert circ.count_ops() == {}


def test_exact_identity_short_circuits_on_rust_path():
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0


def test_near_identity_within_allclose_returns_empty_on_python_path():
    # The Python fallback path uses np.allclose(I, mat) before doing any decomposition.
    mat = np.eye(2, dtype=complex) + 1e-12 * (np.ones((2, 2)) - np.eye(2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=named_1q_decomposer)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0


def test_near_identity_two_qubit_python_path_returns_empty():
    mat = np.eye(4, dtype=complex) + 1e-12 * (np.ones((4, 4)) - np.eye(4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=named_1q_decomposer)
    assert circ.num_qubits == 2
    assert len(circ.data) == 0


def test_list_input_is_accepted():
    mat = rand_unitary(8, seed=101)
    circ = qs_decomposition(mat.tolist())
    assert_equiv(circ, mat)


def test_eps_constant_value():
    assert qsd._EPS == pytest.approx(1e-10)


# ---------------------------------------------------------------------------
# qs_decomposition: 1-qubit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "seed,gate_name",
    [
        (1, None),  # default ('u' basis)
    ],
)
def test_one_qubit_default_decomposition(seed, gate_name):
    mat = rand_unitary(2, seed=seed)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    assert "u" in circ.count_ops()
    assert_equiv(circ, mat)


@pytest.mark.parametrize(
    "basis,expected_op",
    [("U3", "u3"), ("ZYZ", "rz"), ("XYX", "rx"), ("ZXZ", "rz")],
)
def test_one_qubit_euler_basis_decomposers(basis, expected_op):
    mat = rand_unitary(2, seed=11)
    decomp = OneQubitEulerDecomposer(basis=basis)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        circ = qs_decomposition(mat, decomposer_1q=decomp)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert expected_op in circ.count_ops()
    assert_equiv(circ, mat)


def test_one_qubit_custom_decomposer_deprecation_warning():
    mat = rand_unitary(2, seed=12)
    with pytest.warns(DeprecationWarning, match="decomposer_1q"):
        circ = qs_decomposition(mat, decomposer_1q=named_1q_decomposer)
    assert circ.num_qubits == 1
    assert_equiv(circ, mat)


def test_one_qubit_non_callable_decomposer_raises():
    mat = rand_unitary(2, seed=13)
    # non-callables pass validation and fail when called on the 1-qubit path
    with pytest.raises(TypeError, match="not callable"):
        qs_decomposition(mat, decomposer_1q=42)


def test_one_qubit_custom_decomposer_called_once():
    mat = rand_unitary(2, seed=14)
    calls = []

    def spy(m):
        calls.append(np.array(m, copy=True))
        return named_1q_decomposer(m)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=spy)
    assert len(calls) == 1
    assert np.allclose(calls[0], mat)
    assert_equiv(circ, mat)


# ---------------------------------------------------------------------------
# qs_decomposition: 2-qubit
# ---------------------------------------------------------------------------

def test_two_qubit_default_decomposition():
    mat = rand_unitary(4, seed=21)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    assert circ.count_ops().get("cx", 0) == 3
    assert_equiv(circ, mat)


@pytest.mark.parametrize("basis_gate,expected_name", [(CZGate(), "cz"), (iSwapGate(), "iswap")])
def test_two_qubit_basis_decomposer_instance(basis_gate, expected_name):
    mat = rand_unitary(4, seed=22)
    decomp = TwoQubitBasisDecomposer(basis_gate)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        circ = qs_decomposition(mat, decomposer_2q=decomp)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert circ.count_ops().get(expected_name, 0) == 3
    assert_equiv(circ, mat)


def test_two_qubit_custom_decomposer_deprecation_and_use():
    mat = rand_unitary(4, seed=23)
    calls = []

    def spy(m):
        calls.append(np.array(m, copy=True))
        return named_2q_decomposer(m)

    with pytest.warns(DeprecationWarning, match="decomposer_2q"):
        circ = qs_decomposition(mat, decomposer_2q=spy)
    assert len(calls) == 1
    assert np.allclose(calls[0], mat)
    assert_equiv(circ, mat)


def test_two_qubit_depth_positive_with_opt_a2_packs_unitary():
    # On the Python path, with _depth > 0 and opt_a2=True the 2Q matrix is wrapped in a
    # single UnitaryGate attached as a "qsd2q" 2-qubit circuit.
    mat = rand_unitary(4, seed=24)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(
            mat, opt_a2=True, _depth=1, decomposer_1q=named_1q_decomposer
        )
    assert circ.num_qubits == 2
    assert len(circ.data) == 1
    op = circ.data[0].operation
    assert isinstance(op, UnitaryGate)
    assert op.name == "unitary"
    assert_equiv(circ, mat)


def test_two_qubit_default_path_ignores_depth_and_uses_three_cx():
    mat = rand_unitary(4, seed=27)
    circ = qs_decomposition(mat, _depth=2)
    assert circ.num_qubits == 2
    assert circ.count_ops().get("cx", 0) == 3
    assert_equiv(circ, mat)


def test_two_qubit_depth_positive_default_uses_named_2q_decomposer_when_python_path():
    mat = rand_unitary(4, seed=25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True, _depth=1, decomposer_1q=named_1q_decomposer)
    assert circ.num_qubits == 2
    assert len(circ.data) == 1
    assert circ.data[0].operation.name == "unitary"
    assert_equiv(circ, mat)


def test_two_qubit_non_unitary_snaps_to_closest_unitary():
    mat = rand_unitary(4, seed=26) * 1.01
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_2q=named_2q_decomposer)
    expected = _closest_unitary(mat)
    assert np.allclose(Operator(circ).data, expected, atol=1e-8)
    assert np.allclose(expected @ expected.conj().T, np.eye(4), atol=1e-8)


# ---------------------------------------------------------------------------
# qs_decomposition: 3 and 4 qubit, optimizations and CX counts
# ---------------------------------------------------------------------------

def test_three_qubit_default_cx_count_and_equivalence():
    mat = rand_unitary(8, seed=31)
    circ = qs_decomposition(mat)
    # both optimizations automatically applied: (22/48)*4^n - (3/2)*2^n + 5/3
    expected_cx = int(round((22 / 48) * 4 ** 3 - (3 / 2) * 2 ** 3 + 5 / 3))
    assert expected_cx == 19
    assert circ.count_ops().get("cx", 0) == expected_cx
    assert_equiv(circ, mat)


def test_four_qubit_default_cx_count_and_equivalence():
    mat = rand_unitary(16, seed=32)
    circ = qs_decomposition(mat)
    expected_cx = int(round((22 / 48) * 4 ** 4 - (3 / 2) * 2 ** 4 + 5 / 3))
    assert expected_cx == 95
    assert circ.count_ops().get("cx", 0) == expected_cx
    assert_equiv(circ, mat, atol=1e-7)


def test_three_qubit_opt_flags_cx_counts():
    mat = rand_unitary(8, seed=33)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        none_circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
        a1_circ = qs_decomposition(mat, opt_a1=True, opt_a2=False)
        a2_circ = qs_decomposition(mat, opt_a1=False, opt_a2=True)
        both_circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)

    n = 3
    base_cx = int(round(9 / 16 * 4 ** n - 3 / 2 * 2 ** n))  # 24
    assert none_circ.count_ops()["cx"] == base_cx == 24
    assert a1_circ.count_ops()["cx"] == base_cx - (2 / 3) * (4 ** (n - 2) - 1)  # 22
    assert a2_circ.count_ops()["cx"] == base_cx - (4 ** (n - 2) - 1)  # 21
    assert both_circ.count_ops()["cx"] == 19

    # all variants remain functionally equivalent to the input
    for circ in (none_circ, a1_circ, a2_circ, both_circ):
        assert_equiv(circ, mat)


@pytest.mark.parametrize("opt_a1", [True, False, None])
def test_deprecated_opt_a1_warns(opt_a1):
    mat = rand_unitary(8, seed=34)
    with pytest.warns(DeprecationWarning, match="opt_a1"):
        qs_decomposition(mat, opt_a1=opt_a1)


@pytest.mark.parametrize("opt_a2", [True, False, None])
def test_deprecated_opt_a2_warns(opt_a2):
    mat = rand_unitary(8, seed=35)
    with pytest.warns(DeprecationWarning, match="opt_a2"):
        qs_decomposition(mat, opt_a2=opt_a2)


def test_positional_opt_arguments_warn():
    mat = rand_unitary(8, seed=36)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        qs_decomposition(mat, None, None)
    messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any("opt_a1" in m for m in messages)
    assert any("opt_a2" in m for m in messages)


def test_default_call_emits_no_deprecation_warning():
    mat = rand_unitary(8, seed=37)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        qs_decomposition(mat)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_mismatched_decomposer_type_warns_deprecation():
    # A OneQubitEulerDecomposer passed as decomposer_2q is callable but wrong type
    mat = rand_unitary(8, seed=38)
    decomp_1q = OneQubitEulerDecomposer()
    with pytest.warns(DeprecationWarning, match="decomposer_2q"):
        qs_decomposition(mat, decomposer_2q=decomp_1q)


def test_two_qubit_decomposer_instance_used_for_three_qubit():
    mat = rand_unitary(8, seed=39)
    decomp_2q = TwoQubitBasisDecomposer(CZGate())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        circ = qs_decomposition(mat, decomposer_2q=decomp_2q)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert "cz" in circ.count_ops()
    assert_equiv(circ, mat)


def test_python_fallback_path_four_qubit():
    mat = rand_unitary(16, seed=40)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(
            mat, decomposer_1q=named_1q_decomposer, decomposer_2q=named_2q_decomposer
        )
    assert circ.num_qubits == 4
    assert_equiv(circ, mat, atol=1e-7)


def test_python_fallback_path_identity_and_one_qubit():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ident = qs_decomposition(np.eye(4, dtype=complex), decomposer_1q=named_1q_decomposer)
        oneq_mat = rand_unitary(2, seed=41)
        oneq = qs_decomposition(oneq_mat, decomposer_1q=named_1q_decomposer)
    assert ident.num_qubits == 2
    assert len(ident.data) == 0
    assert oneq.num_qubits == 1
    assert_equiv(oneq, oneq_mat)


# ---------------------------------------------------------------------------
# qs_decomposition: controlled / block-diagonal detection and A.2
# ---------------------------------------------------------------------------

def test_controlled_unitary_automatic_opt_a2_disabled():
    mat = controlled_matrix(inner_seed=51, total_qubits=3, ctrl_qubit=2)
    circ = qs_decomposition(mat)
    # Controlled input: A.2 is not applied automatically -> fewer CX than generic 4q? (3q)
    # generic 3q with a2 would be 19, controlled without a2 is 10
    assert circ.count_ops().get("cx", 0) == 10
    assert_equiv(circ, mat)


@pytest.mark.parametrize("ctrl_qubit", [0, 1, 2])
def test_controlled_unitary_any_control_qubit(ctrl_qubit):
    mat = controlled_matrix(inner_seed=60 + ctrl_qubit, total_qubits=3, ctrl_qubit=ctrl_qubit)
    circ = qs_decomposition(mat)
    assert_equiv(circ, mat)
    assert circ.count_ops().get("cx", 0) == 10


def test_controlled_four_qubit_unitary():
    mat = controlled_matrix(inner_seed=71, total_qubits=4, ctrl_qubit=0)
    circ = qs_decomposition(mat)
    assert circ.count_ops().get("cx", 0) == 52
    assert_equiv(circ, mat)


def test_forced_opt_a2_on_controlled_still_equivalent():
    mat = controlled_matrix(inner_seed=72, total_qubits=3, ctrl_qubit=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True)
    assert_equiv(circ, mat)


def test_block_diagonal_two_two_qubit_blocks():
    block0 = rand_unitary(2, seed=81)
    block1 = rand_unitary(2, seed=82)
    mat = scipy.linalg.block_diag(block0, block1).astype(complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    assert_equiv(circ, mat)


def test_block_diagonal_two_three_qubit_blocks():
    # 8x8 block diagonal = 3-qubit circuit controlled on the highest block
    block0 = rand_unitary(4, seed=84)
    block1 = rand_unitary(4, seed=85)
    mat = scipy.linalg.block_diag(block0, block1).astype(complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    assert_equiv(circ, mat)


def test_default_decomposition_contains_no_qsd2q_leftover():
    mat = rand_unitary(16, seed=83)
    circ = qs_decomposition(mat)
    ops = {instr.operation.name for instr in circ.data}
    assert "qsd2q" not in ops


# ---------------------------------------------------------------------------
# _block_zxz_decomp
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [4, 8])
def test_block_zxz_decomp_shapes_and_unitarity(dim):
    n = dim // 2
    mat = rand_unitary(dim, seed=90 + dim)
    A1, A2, B, C = _block_zxz_decomp(mat)
    for m in (A1, A2, C):
        assert m.shape == (n, n)
        assert np.allclose(m @ m.conj().T, np.eye(n), atol=1e-10)
        assert np.allclose(m.conj().T @ m, np.eye(n), atol=1e-10)
    assert B.shape == (n, n)
    assert np.allclose(B @ B.conj().T, np.eye(n), atol=1e-10)
    assert np.allclose(B.conj().T @ B, np.eye(n), atol=1e-10)


def test_block_zxz_decomp_direct_formulas():
    mat = rand_unitary(8, seed=95)
    A1, A2, B, C = _block_zxz_decomp(mat)
    X = mat[:4, :4]
    Y = mat[:4, 4:]
    U21 = mat[4:, :4]
    U22 = mat[4:, 4:]

    VX, SX, WXdg = scipy.linalg.svd(X)
    UX = VX @ WXdg
    VY, SY, WYdg = scipy.linalg.svd(Y)
    UY = VY @ WYdg
    UYdg = UY.conj().T

    SX_mat = VX @ np.diag(SX) @ VX.conj().T
    SY_mat = VY @ np.diag(SY) @ VY.conj().T

    assert np.allclose(A1, (SX_mat + 1j * SY_mat) @ UX, atol=1e-10)
    assert np.allclose(A2, U21 + U22 @ (1j * (UYdg @ UX)), atol=1e-10)
    assert np.allclose(C, -1j * UX.conj().T @ UY, atol=1e-10)
    assert np.allclose(B, 2 * (A1.conj().T @ X) - np.eye(4), atol=1e-10)
    # X can be recovered from A1 and B
    assert np.allclose(X, 0.5 * A1 @ (B + np.eye(4)), atol=1e-10)


# ---------------------------------------------------------------------------
# _closest_unitary
# ---------------------------------------------------------------------------

def test_closest_unitary_leaves_unitary_unchanged():
    mat = rand_unitary(4, seed=100)
    out = _closest_unitary(mat)
    assert np.allclose(out, mat, atol=1e-10)


def test_closest_unitary_polar_projection():
    # rank-deficient matrix projects to the identity
    mat = np.array([[1, 0], [0, 0]], dtype=complex)
    out = _closest_unitary(mat)
    assert np.allclose(out, np.eye(2), atol=1e-10)
    assert np.allclose(out @ out.conj().T, np.eye(2), atol=1e-10)


def test_closest_unitary_scaled_unitary():
    base = rand_unitary(2, seed=101)
    out = _closest_unitary(5.0 * base)
    assert np.allclose(out, base, atol=1e-10)
    assert np.allclose(out @ out.conj().T, np.eye(2), atol=1e-10)


# ---------------------------------------------------------------------------
# _demultiplex
# ---------------------------------------------------------------------------

def block_diagonal(m0, m1):
    z = np.zeros_like(m0)
    return np.block([[m0, z], [z, m1]])


@pytest.mark.parametrize("seed0,seed1", [(1, 2), (3, 4), (5, 6)])
def test_demultiplex_all_equivalent_to_block_diagonal(seed0, seed1):
    um0 = rand_unitary(4, seed=seed0)
    um1 = rand_unitary(4, seed=seed1)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert circ.num_qubits == 3
    assert np.allclose(vmat @ vmat.conj().T, np.eye(4), atol=1e-8)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(4), atol=1e-8)
    assert np.allclose(Operator(circ).data, block_diagonal(um0, um1), atol=1e-8)


def test_demultiplex_hermitian_branch_um0_equals_um1():
    um = rand_unitary(4, seed=10)
    um0um1 = um @ um.conj().T
    assert qsd.is_hermitian_matrix(um0um1)
    circ, vmat, wmat = _demultiplex(um, um, _vw_type="all")
    assert np.allclose(Operator(circ).data, block_diagonal(um, um), atol=1e-8)
    assert np.allclose(vmat @ vmat.conj().T, np.eye(4), atol=1e-8)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(4), atol=1e-8)


def test_demultiplex_only_v_and_only_w_instruction_layout():
    um0 = rand_unitary(4, seed=11)
    um1 = rand_unitary(4, seed=12)
    circ_w, v_w, w_w = _demultiplex(um0, um1, _vw_type="only_w")
    circ_v, v_v, w_v = _demultiplex(um0, um1, _vw_type="only_v")
    # only_w: left decomposed gate + ucrz
    assert len(circ_w.data) == 2
    assert circ_w.data[0].operation.name.startswith("circuit-")
    # only_v: ucrz + decomposed gate
    assert len(circ_v.data) == 2
    assert circ_v.data[1].operation.name.startswith("circuit-")
    # vmat/wmat computed identically regardless of _vw_type
    assert np.allclose(v_w, v_v)
    assert np.allclose(w_w, w_v)


def test_demultiplex_only_v_reverses_ucrz():
    um0 = rand_unitary(4, seed=13)
    um1 = rand_unitary(4, seed=14)
    circ_w, _, _ = _demultiplex(um0, um1, opt_a1=True, _vw_type="only_w")
    circ_v, _, _ = _demultiplex(um0, um1, opt_a1=True, _vw_type="only_v")
    # the 'only_v' path reverses the UCRZ operations
    assert "reverse" in circ_v.data[0].operation.name
    assert "reverse" not in circ_w.data[0].operation.name


def test_demultiplex_vw_type_all_has_three_instructions():
    um0 = rand_unitary(4, seed=15)
    um1 = rand_unitary(4, seed=16)
    circ, _, _ = _demultiplex(um0, um1, _vw_type="all")
    assert len(circ.data) == 3


@pytest.mark.parametrize("ctrl_index", [0, 1, 2])
def test_demultiplex_ctrl_index_places_control_accordingly(ctrl_index):
    um0 = rand_unitary(4, seed=17)
    um1 = rand_unitary(4, seed=18)
    circ, _, _ = _demultiplex(um0, um1, _ctrl_index=ctrl_index)
    unitary = Operator(circ).data
    # layout reversal: control lands at index nqubits - 1 - _ctrl_index
    expected_k = 2 - ctrl_index
    blocks = _extract_multiplex_blocks(unitary, expected_k)
    a, b, off1, off2 = blocks
    assert _off_diagonals_are_zero(off1, off2)
    assert np.allclose(a, um0, atol=1e-8)
    assert np.allclose(b, um1, atol=1e-8)


def test_demultiplex_identity_blocks():
    iden = np.eye(4, dtype=complex)
    circ, vmat, wmat = _demultiplex(iden, iden, _vw_type="all")
    assert np.allclose(Operator(circ).data, np.eye(8), atol=1e-8)
    assert np.allclose(vmat @ vmat.conj().T, np.eye(4), atol=1e-8)


# ---------------------------------------------------------------------------
# _get_ucrz
# ---------------------------------------------------------------------------

def test_get_ucrz_is_diagonal_with_expected_phases():
    nqubits = 3
    angles = [0.5, 1.2, -0.7, 2.1]
    circ = _get_ucrz(nqubits, list(angles), _vw_type="all")
    unitary = Operator(circ).data
    assert unitary.shape == (8, 8)
    assert np.allclose(unitary, np.diag(np.diag(unitary)), atol=1e-12)
    # control index i applies Rz(angles[i]) on target (qubit 0)
    for i, angle in enumerate(angles):
        exp0 = np.exp(-1j * angle / 2)
        exp1 = np.exp(1j * angle / 2)
        assert np.isclose(unitary[(i << 1), (i << 1)], exp0, atol=1e-12)
        assert np.isclose(unitary[(i << 1) | 1, (i << 1) | 1], exp1, atol=1e-12)


@pytest.mark.parametrize(
    "vw_type,expected_cx",
    [("all", 4), (None, 3), ("only_w", 3), ("only_v", 3)],
)
def test_get_ucrz_cx_counts_by_vw_type(vw_type, expected_cx):
    # angles whose (transformed) rotation angles are all nonzero
    angles = [0.5, 1.2, -0.7, 2.1]
    circ = _get_ucrz(3, list(angles), _vw_type=vw_type)
    assert circ.count_ops().get("cx", 0) == expected_cx
    assert circ.count_ops().get("rz", 0) == 4


def test_get_ucrz_skips_tiny_angles():
    # equal tiny angles transform to a single tiny rotation + zeros: all are skipped
    tiny = 1e-12
    angles = [tiny, tiny, tiny, tiny]
    circ = _get_ucrz(3, list(angles), _vw_type="all")
    assert "rz" not in circ.count_ops()
    assert circ.count_ops().get("cx", 0) == 4

    # equal non-tiny angles transform to one nonzero rotation depending on the parity
    angles = [0.5, 0.5, 0.5, 0.5]
    circ = _get_ucrz(3, list(angles), _vw_type="all")
    assert circ.count_ops().get("rz", 0) == 1
    assert circ.count_ops().get("cx", 0) == 4


def test_get_ucrz_skips_all_zero_angles():
    for vw_type, expected_cx in [("all", 4), ("only_w", 3), ("only_v", 3)]:
        circ = _get_ucrz(3, [0.0, 0.0, 0.0, 0.0], _vw_type=vw_type)
        assert "rz" not in circ.count_ops()
        assert circ.count_ops().get("cx", 0) == expected_cx


def test_get_ucrz_qubit_wiring():
    circ = _get_ucrz(3, [0.1, 0.2, 0.3, 0.4], _vw_type="all")
    assert circ.num_qubits == 3
    for instr in circ.data:
        if instr.operation.name == "cx":
            # target is always qubit 0
            assert circ.find_bit(instr.qubits[1]).index == 0
            assert circ.find_bit(instr.qubits[0]).index in (1, 2)
        if instr.operation.name == "rz":
            assert circ.find_bit(instr.qubits[0]).index == 0


# ---------------------------------------------------------------------------
# _extract_multiplex_blocks / _off_diagonals_are_zero
# ---------------------------------------------------------------------------

def test_extract_multiplex_blocks_diagonal_matrix():
    phases = np.exp(0.3j * np.arange(4))
    mat = np.diag(phases).astype(complex)
    for k in range(2):
        um00, um11, um01, um10 = _extract_multiplex_blocks(mat, k)
        assert _off_diagonals_are_zero(um01, um10)
        for blk in (um00, um11, um01, um10):
            assert blk.shape == (2, 2)


def test_extract_multiplex_blocks_exact_layout():
    for dim in (4, 8):
        nqubits = dim.bit_length() - 1
        halfdim = dim // 2
        mat = rand_unitary(dim, seed=200 + dim)
        for k in range(nqubits):
            um00, um11, um01, um10 = _extract_multiplex_blocks(mat, k)
            tensor = mat.reshape((2,) * (2 * nqubits))
            if k != 0:
                tensor = np.moveaxis(tensor, k, 0)
                tensor = np.moveaxis(tensor, k + nqubits, nqubits)
            ud4 = tensor.reshape(2, halfdim, 2, halfdim)
            assert np.allclose(um00, ud4[0, :, 0, :])
            assert np.allclose(um11, ud4[1, :, 1, :])
            assert np.allclose(um01, ud4[0, :, 1, :])
            assert np.allclose(um10, ud4[1, :, 0, :])
            # blocks reassemble the permuted matrix
            reassembled = np.block([[um00, um01], [um10, um11]])
            assert np.allclose(reassembled, ud4.reshape(dim, dim))


def test_extract_multiplex_blocks_controlled_gate_with_nonlast_control():
    inner = rand_unitary(4, seed=210)
    ctrl_gate = UnitaryGate(inner).control(1)
    qc = QuantumCircuit(3)
    qc.append(ctrl_gate, [0, 1, 2])
    mat = Operator(qc).data
    # control qubit 0 appears at block-index 2 due to reversed bit ordering
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 2)
    assert _off_diagonals_are_zero(um01, um10)
    assert np.allclose(um00, np.eye(4), atol=1e-10)
    assert np.allclose(um11, inner, atol=1e-10)


def test_extract_multiplex_blocks_identity():
    mat = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert np.allclose(um00, np.eye(2))
    assert np.allclose(um11, np.eye(2))
    assert np.allclose(um01, 0)
    assert np.allclose(um10, 0)


def test_off_diagonals_are_zero_tolerance():
    zeros = np.zeros((2, 2))
    tiny = np.ones((2, 2)) * 1e-13
    small = np.ones((2, 2)) * 1e-6
    assert _off_diagonals_are_zero(zeros, zeros)
    assert _off_diagonals_are_zero(zeros, tiny)
    assert not _off_diagonals_are_zero(zeros, small)
    assert not _off_diagonals_are_zero(small, zeros)
    assert not _off_diagonals_are_zero(zeros, np.ones((2, 2)))
    # custom atol is respected
    assert _off_diagonals_are_zero(zeros, small, atol=1e-5)


def test_off_diagonals_are_zero_random_unitary_is_false():
    mat = rand_unitary(4, seed=220)
    _, _, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert not _off_diagonals_are_zero(um01, um10)


# ---------------------------------------------------------------------------
# _apply_a2
# ---------------------------------------------------------------------------

def test_apply_a2_without_qsd2q_returns_high_level_synthesis_result():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    assert "qsd2q" not in [d.operation.name for d in out.data]
    # HighLevelSynthesis decomposes "h" into the "u" basis, keeping equivalence
    assert np.allclose(Operator(out).data, Operator(qc).data, atol=1e-10)


def test_apply_a2_single_qsd2q_is_renamed_to_unitary():
    mat = rand_unitary(4, seed=230)
    qc = QuantumCircuit(3)
    qc.append(make_qsd2q_instruction(mat), [0, 1])
    out = _apply_a2(qc)
    assert len(out.data) == 1
    assert out.data[0].operation.name == "Unitary"
    assert out.num_qubits == 3
    assert np.allclose(Operator(out).data, Operator(qc).data, atol=1e-8)


def test_apply_a2_two_qsd2q_preserves_unitary():
    mat1 = rand_unitary(4, seed=231)
    mat2 = rand_unitary(4, seed=232)
    qc = QuantumCircuit(4)
    qc.append(make_qsd2q_instruction(mat1), [0, 1])
    qc.cx(2, 3)
    qc.append(make_qsd2q_instruction(mat2), [0, 1])
    expected = Operator(qc).data
    out = _apply_a2(qc)
    ops = [d.operation.name for d in out.data]
    assert "qsd2q" not in ops
    assert len(out.data) > 2
    assert np.allclose(Operator(out).data, expected, atol=1e-8)


def test_apply_a2_three_qsd2q_preserves_unitary():
    mats = [rand_unitary(4, seed=240 + i) for i in range(3)]
    qc = QuantumCircuit(4)
    for mat in mats:
        qc.append(make_qsd2q_instruction(mat), [0, 1])
    qc.cx(2, 3)
    expected = Operator(qc).data
    out = _apply_a2(qc)
    assert "qsd2q" not in [d.operation.name for d in out.data]
    assert np.allclose(Operator(out).data, expected, atol=1e-8)


def test_apply_a2_adjacent_qsd2q_gates():
    mat1 = rand_unitary(4, seed=250)
    mat2 = rand_unitary(4, seed=251)
    qc = QuantumCircuit(2)
    qc.append(make_qsd2q_instruction(mat1), [0, 1])
    qc.append(make_qsd2q_instruction(mat2), [0, 1])
    expected = Operator(qc).data
    out = _apply_a2(qc)
    assert np.allclose(Operator(out).data, expected, atol=1e-8)
