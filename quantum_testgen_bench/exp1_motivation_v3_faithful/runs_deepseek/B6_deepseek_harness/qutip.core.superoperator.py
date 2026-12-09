"""Deterministic pytest suite for ``qutip.core.superoperator``.

The tests import only from the installed ``qutip`` package and exercise
functions, branches, edge cases, error conditions and numerical invariants.
"""

import numpy as np
import pytest

import qutip
from qutip import Qobj, QobjEvo, basis, destroy, qeye, sigmax, sigmay, sigmaz, tensor
from qutip.core import data as _data
from qutip.core import superoperator as so


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def op():
    """A generic, non-Hermitian 2x2 operator."""
    return Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))


@pytest.fixture
def rho():
    """A generic 2x2 density-like operator."""
    return Qobj(np.array([[0.4, 0.1 - 0.2j], [0.1 + 0.2j, 0.6]], dtype=complex))


def assert_qobj_close(lhs, rhs, atol=1e-12):
    assert isinstance(lhs, Qobj)
    assert lhs.dims == rhs.dims
    assert np.allclose(lhs.full(), rhs.full(), atol=atol)


def otv(obj):
    return so.operator_to_vector(obj)


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

def test_all_exports():
    assert so.__all__ == [
        "liouvillian", "lindblad_dissipator", "operator_to_vector",
        "vector_to_operator", "stack_columns", "unstack_columns",
        "stacked_index", "unstacked_index", "spost", "spre", "sprepost",
        "reshuffle", "scommutator", "santicommutator",
    ]


@pytest.mark.parametrize("name", so.__all__)
def test_exports_exist_and_callable(name):
    assert callable(getattr(so, name))


# ---------------------------------------------------------------------------
# stack_columns / unstack_columns
# ---------------------------------------------------------------------------

def test_stack_columns_ndarray_column_major():
    matrix = np.arange(6, dtype=float).reshape(2, 3)
    out = so.stack_columns(matrix)
    assert out.shape == (6, 1)
    assert np.array_equal(out.ravel(), matrix.ravel("F"))


def test_stack_columns_square_roundtrip_ndarray():
    matrix = np.arange(9, dtype=float).reshape(3, 3)
    stacked = so.stack_columns(matrix)
    assert stacked.shape == (9, 1)
    restored = so.unstack_columns(stacked)
    assert restored.shape == (3, 3)
    assert np.array_equal(restored, matrix)


def test_unstack_columns_explicit_rectangular_shape():
    matrix = np.arange(6, dtype=float).reshape(2, 3)
    stacked = so.stack_columns(matrix)
    restored = so.unstack_columns(stacked, (2, 3))
    assert restored.shape == (2, 3)
    assert np.array_equal(restored, matrix)


def test_unstack_columns_default_shape_requires_square():
    with pytest.raises(ValueError, match="cannot be made square"):
        so.unstack_columns(np.arange(6, dtype=float)[:, None])


def test_unstack_columns_default_square_shape():
    vec = np.arange(16, dtype=float)[:, None]
    restored = so.unstack_columns(vec)
    assert restored.shape == (4, 4)
    assert np.array_equal(restored.ravel("F"), vec.ravel())


def test_stack_columns_data_layer():
    dense = _data.Dense(np.arange(6, dtype=float).reshape(2, 3))
    out = so.stack_columns(dense)
    assert isinstance(out, _data.Data)
    assert out.shape == (6, 1)


def test_unstack_columns_data_layer_roundtrip():
    matrix = np.arange(6, dtype=float).reshape(2, 3)
    dense = _data.Dense(matrix)
    stacked = so.stack_columns(dense)
    restored = so.unstack_columns(stacked, (2, 3))
    assert isinstance(restored, _data.Data)
    assert restored.shape == (2, 3)
    assert np.allclose(restored.to_array(), matrix)


def test_unstack_columns_data_layer_default_square():
    matrix = np.arange(9, dtype=float).reshape(3, 3)
    dense = _data.Dense(matrix)
    restored = so.unstack_columns(so.stack_columns(dense))
    assert restored.shape == (3, 3)
    assert np.allclose(restored.to_array(), matrix)


@pytest.mark.parametrize("bad", [None, 1, "abc", [1, 2, 3], (1, 2)])
def test_stack_columns_rejects_non_data_types(bad):
    with pytest.raises(TypeError, match="not data-layer type"):
        so.stack_columns(bad)


@pytest.mark.parametrize("bad", [None, 1, "abc", [1, 2, 3]])
def test_unstack_columns_rejects_non_data_types(bad):
    with pytest.raises(TypeError, match="not data-layer type"):
        so.unstack_columns(bad)


def test_unstack_columns_rejects_multicolumn_ndarray():
    with pytest.raises(TypeError, match="not a single column"):
        so.unstack_columns(np.zeros((4, 2)))


def test_unstack_columns_rejects_3d_ndarray():
    with pytest.raises(TypeError, match="not a single column"):
        so.unstack_columns(np.zeros((2, 2, 2)))


def test_unstack_columns_rejects_multicolumn_data():
    dense = _data.Dense(np.zeros((4, 2)))
    with pytest.raises(TypeError, match="not a single column"):
        so.unstack_columns(dense)


# ---------------------------------------------------------------------------
# stacked_index / unstacked_index
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [1, 2, 3, 5, 10])
def test_index_conversions_are_inverses(size):
    for row in range(size):
        for col in range(size):
            flat = so.stacked_index(size, row, col)
            assert flat == row + size * col
            assert so.unstacked_index(size, flat) == (row, col)


def test_stacked_index_specific_values():
    assert so.stacked_index(2, 1, 0) == 1
    assert so.stacked_index(2, 0, 1) == 2
    assert so.stacked_index(3, 1, 1) == 4


def test_unstacked_index_specific_values():
    assert so.unstacked_index(2, 3) == (1, 1)
    assert so.unstacked_index(3, 5) == (2, 1)
    assert so.unstacked_index(4, 0) == (0, 0)


# ---------------------------------------------------------------------------
# operator_to_vector / vector_to_operator
# ---------------------------------------------------------------------------

def test_operator_to_vector_type_and_dims(op):
    vec = so.operator_to_vector(op)
    assert vec.type == "operator-ket"
    assert vec.shape == (4, 1)
    assert vec.dims == [[[2], [2]], [1]]
    assert np.allclose(vec.full().ravel(), op.full().ravel("F"))


def test_vector_to_operator_roundtrip(op):
    restored = so.vector_to_operator(so.operator_to_vector(op))
    assert restored.type == "oper"
    assert_qobj_close(restored, op)


def test_operator_to_vector_roundtrip_composite():
    op = tensor(sigmaz(), sigmax())
    restored = so.vector_to_operator(so.operator_to_vector(op))
    assert_qobj_close(restored, op)


def test_operator_to_vector_rectangular_operator():
    rect = Qobj(np.arange(6, dtype=complex).reshape(2, 3))
    vec = so.operator_to_vector(rect)
    assert vec.type == "operator-ket"
    restored = so.vector_to_operator(vec)
    assert restored.shape == (2, 3)
    assert np.allclose(restored.full(), rect.full())


def test_operator_to_vector_rejects_super():
    with pytest.raises(TypeError, match="already in super representation"):
        so.operator_to_vector(so.spre(sigmaz()))


def test_operator_to_vector_rejects_operator_ket():
    vec = so.operator_to_vector(sigmaz())
    with pytest.raises(TypeError, match="already in super representation"):
        so.operator_to_vector(vec)


def test_operator_to_vector_rejects_operator_bra():
    bra = so.operator_to_vector(sigmaz()).dag()
    assert bra.type == "operator-bra"
    with pytest.raises(TypeError, match="already in super representation"):
        so.operator_to_vector(bra)


def test_operator_to_vector_accepts_qobjevo():
    out = so.operator_to_vector(QobjEvo(sigmaz()))
    assert isinstance(out, QobjEvo)


def test_vector_to_operator_rejects_operator():
    with pytest.raises(TypeError, match="only defined for operator-kets"):
        so.vector_to_operator(sigmaz())


def test_vector_to_operator_rejects_ket():
    with pytest.raises(TypeError, match="only defined for operator-kets"):
        so.vector_to_operator(basis(2, 0))


def test_vector_to_operator_accepts_qobjevo():
    out = so.vector_to_operator(so.operator_to_vector(QobjEvo(sigmaz())))
    assert isinstance(out, QobjEvo)


# ---------------------------------------------------------------------------
# spre / spost / sprepost
# ---------------------------------------------------------------------------

def test_spre_shape_type_dims():
    A = sigmaz()
    out = so.spre(A)
    assert out.type == "super"
    assert out.superrep == "super"
    assert out.shape == (4, 4)
    assert out.dims == [[[2], [2]], [[2], [2]]]


def test_spost_shape_type_dims():
    A = sigmaz()
    out = so.spost(A)
    assert out.type == "super"
    assert out.superrep == "super"
    assert out.shape == (4, 4)
    assert out.dims == [[[2], [2]], [[2], [2]]]


def test_sprepost_dims_and_type():
    A, B = sigmaz(), sigmax()
    out = so.sprepost(A, B)
    assert out.type == "super"
    assert out.shape == (4, 4)
    assert out.dims == [[[2], [2]], [[2], [2]]]


def test_spre_acts_as_left_multiplication(rho):
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    assert_qobj_close(so.spre(A) * otv(rho), otv(A * rho))


def test_spost_acts_as_right_multiplication(rho):
    B = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    assert_qobj_close(so.spost(B) * otv(rho), otv(rho * B))


def test_sprepost_acts_as_both_sides(rho):
    A = Qobj(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    B = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex))
    assert_qobj_close(so.sprepost(A, B) * otv(rho), otv(A * rho * B))


def test_sprepost_matches_spre_times_spost(rho):
    A, B = sigmaz(), sigmax()
    assert_qobj_close(so.sprepost(A, B), so.spre(A) * so.spost(B))


def test_spre_spost_rectangular_dimensions():
    A = Qobj(np.arange(6, dtype=complex).reshape(2, 3))
    B = Qobj(np.arange(6, dtype=complex).reshape(3, 2))
    out = so.sprepost(A, B)
    assert out.shape == (4, 9)
    assert out.dims == [[[2], [2]], [[3], [3]]]
    assert out.type == "super"


def test_spre_spost_hermiticity_flags():
    assert so.spre(sigmaz()).isherm
    assert so.spost(sigmaz()).isherm
    assert so.sprepost(sigmaz(), sigmax()).isherm
    assert not so.sprepost(sigmaz(), destroy(2)).isherm


def test_spre_rejects_non_square_operator():
    A = Qobj(np.arange(6, dtype=complex).reshape(2, 3))
    with pytest.raises(ValueError):
        so.spre(A)
    with pytest.raises(ValueError):
        so.spost(A)


@pytest.mark.parametrize("func", [so.spre, so.spost, so.scommutator,
                                  so.santicommutator, so.operator_to_vector,
                                  so.vector_to_operator])
def test_map_over_compound_rejects_non_qobj(func):
    with pytest.raises(TypeError, match="expected a quantum object"):
        func(1.5)


def test_spre_accepts_qobjevo():
    assert isinstance(so.spre(QobjEvo(sigmaz())), QobjEvo)


def test_spost_accepts_qobjevo():
    assert isinstance(so.spost(QobjEvo(sigmaz())), QobjEvo)


def test_sprepost_accepts_qobjevo_left():
    out = so.sprepost(QobjEvo(sigmaz()), sigmax())
    assert isinstance(out, QobjEvo)


def test_sprepost_accepts_qobjevo_right():
    out = so.sprepost(sigmaz(), QobjEvo(sigmax()))
    assert isinstance(out, QobjEvo)


# ---------------------------------------------------------------------------
# scommutator / santicommutator
# ---------------------------------------------------------------------------

def test_scommutator_definition(rho):
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    assert_qobj_close(so.scommutator(A), so.spre(A) - so.spost(A))
    assert_qobj_close(so.scommutator(A) * otv(rho), otv(A * rho - rho * A))


def test_santicommutator_definition(rho):
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    assert_qobj_close(so.santicommutator(A), so.spre(A) + so.spost(A))
    assert_qobj_close(
        so.santicommutator(A) * otv(rho), otv(A * rho + rho * A)
    )


def test_commutator_types_and_hermiticity():
    A = sigmaz()
    assert so.scommutator(A).type == "super"
    assert so.santicommutator(A).type == "super"
    assert so.scommutator(A).isherm
    assert so.santicommutator(A).isherm


def test_commutator_accepts_qobjevo():
    assert isinstance(so.scommutator(QobjEvo(sigmaz())), QobjEvo)
    assert isinstance(so.santicommutator(QobjEvo(sigmaz())), QobjEvo)


# ---------------------------------------------------------------------------
# lindblad_dissipator
# ---------------------------------------------------------------------------

def test_lindblad_dissipator_default_b_is_a(rho):
    a = destroy(2)
    expected = a * rho * a.dag() - 0.5 * (a.dag() * a * rho + rho * a.dag() * a)
    assert_qobj_close(so.lindblad_dissipator(a) * otv(rho), otv(expected))


def test_lindblad_dissipator_general_a_b(rho):
    a = destroy(2)
    b = Qobj(np.array([[0.0, 1.0], [1.0, 1.0]], dtype=complex))
    expected = (
        a * rho * b.dag() - 0.5 * (a.dag() * b * rho + rho * a.dag() * b)
    )
    assert_qobj_close(
        so.lindblad_dissipator(a, b) * otv(rho), otv(expected)
    )


def test_lindblad_dissipator_chi_scales_jump_term(rho):
    a = destroy(2)
    chi = 0.7
    base = a * rho * a.dag()
    expected = (
        np.exp(1j * chi) * base
        - 0.5 * (a.dag() * a * rho + rho * a.dag() * a)
    )
    assert_qobj_close(
        so.lindblad_dissipator(a, chi=chi) * otv(rho), otv(expected)
    )


def test_lindblad_dissipator_without_chi_matches_chi_zero(rho):
    a = destroy(2)
    assert_qobj_close(
        so.lindblad_dissipator(a) * otv(rho),
        so.lindblad_dissipator(a, chi=0) * otv(rho),
    )


def test_lindblad_dissipator_data_only_matches_qobj():
    a = destroy(3)
    qobj = so.lindblad_dissipator(a)
    data = so.lindblad_dissipator(a, data_only=True)
    assert isinstance(data, _data.Data)
    assert np.allclose(data.to_array(), qobj.full())


def test_lindblad_dissipator_type_and_dims():
    out = so.lindblad_dissipator(destroy(3))
    assert out.type == "super"
    assert out.superrep == "super"
    assert out.dims == [[[3], [3]], [[3], [3]]]


def test_lindblad_dissipator_rejects_data_only_for_qobjevo():
    with pytest.raises(ValueError, match="collapse of a QobjEvo"):
        so.lindblad_dissipator(QobjEvo(destroy(2)), data_only=True)


def test_lindblad_dissipator_rejects_data_only_for_qobjevo_b():
    with pytest.raises(ValueError, match="collapse of a QobjEvo"):
        so.lindblad_dissipator(destroy(2), QobjEvo(destroy(2)), data_only=True)


def test_lindblad_dissipator_returns_qobjevo():
    out = so.lindblad_dissipator(QobjEvo(destroy(2)))
    assert isinstance(out, QobjEvo)


# ---------------------------------------------------------------------------
# liouvillian
# ---------------------------------------------------------------------------

def test_liouvillian_matches_manual_construction(rho):
    H = sigmaz()
    c_ops = [destroy(2)]
    L = so.liouvillian(H, c_ops)
    expected = -1j * (H * rho - rho * H)
    for c in c_ops:
        expected += c * rho * c.dag() - 0.5 * (
            c.dag() * c * rho + rho * c.dag() * c
        )
    assert_qobj_close(L * otv(rho), otv(expected))


def test_liouvillian_type_dims_and_superrep():
    L = so.liouvillian(sigmaz(), [destroy(2)])
    assert L.type == "super"
    assert L.superrep == "super"
    assert L.dims == [[[2], [2]], [[2], [2]]]


def test_liouvillian_without_c_ops_is_hamiltonian_part(rho):
    H = sigmay()
    L = so.liouvillian(H)
    assert_qobj_close(L * otv(rho), otv(-1j * (H * rho - rho * H)))


def test_liouvillian_without_hamiltonian_is_sum_dissipators(rho):
    c_ops = [destroy(2), sigmaz()]
    L = so.liouvillian(None, c_ops)
    expected = sum(
        (
            c * rho * c.dag()
            - 0.5 * (c.dag() * c * rho + rho * c.dag() * c)
            for c in c_ops
        ),
        0,
    )
    assert_qobj_close(L * otv(rho), otv(expected))


def test_liouvillian_accepts_single_qobj_as_c_ops(rho):
    H, c = sigmaz(), destroy(2)
    assert_qobj_close(
        so.liouvillian(H, c) * otv(rho),
        so.liouvillian(H, [c]) * otv(rho),
    )


def test_liouvillian_accepts_tuple_as_c_ops(rho):
    H, c = sigmaz(), destroy(2)
    assert_qobj_close(
        so.liouvillian(H, (c,)) * otv(rho),
        so.liouvillian(H, [c]) * otv(rho),
    )


def test_liouvillian_data_only_matches_qobj():
    H, c_ops = sigmaz(), [destroy(2)]
    L = so.liouvillian(H, c_ops)
    data = so.liouvillian(H, c_ops, data_only=True)
    assert isinstance(data, _data.Data)
    assert np.allclose(data.to_array(), L.full())


def test_liouvillian_data_only_without_hamiltonian():
    data = so.liouvillian(None, [destroy(2)], data_only=True)
    qobj = so.liouvillian(None, [destroy(2)])
    assert isinstance(data, _data.Data)
    assert np.allclose(data.to_array(), qobj.full())


def test_liouvillian_chi_matches_manual(rho):
    H, a = sigmaz(), destroy(2)
    chi = 0.35
    L = so.liouvillian(H, [a], chi=[chi])
    expected = -1j * (H * rho - rho * H)
    expected += np.exp(1j * chi) * a * rho * a.dag()
    expected -= 0.5 * (a.dag() * a * rho + rho * a.dag() * a)
    assert_qobj_close(L * otv(rho), otv(expected))


def test_liouvillian_chi_changes_result():
    H, a = sigmaz(), destroy(2)
    L0 = so.liouvillian(H, [a])
    L1 = so.liouvillian(H, [a], chi=[0.5])
    assert not np.allclose(L0.full(), L1.full())


def test_liouvillian_chi_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length as c_ops"):
        so.liouvillian(sigmaz(), [destroy(2)], chi=[0.1, 0.2])


def test_liouvillian_no_hamiltonian_no_c_ops_raises():
    with pytest.raises(ValueError, match="need an Hamiltonian"):
        so.liouvillian()


def test_liouvillian_invalid_hamiltonian_type_raises():
    with pytest.raises(TypeError, match="Invalid type for Hamiltonian"):
        so.liouvillian(basis(2, 0))


def test_liouvillian_rejects_data_only_for_qobjevo_hamiltonian():
    with pytest.raises(ValueError, match="with QobjEvo"):
        so.liouvillian(QobjEvo(sigmaz()), [destroy(2)], data_only=True)


def test_liouvillian_rejects_data_only_for_qobjevo_c_ops():
    with pytest.raises(ValueError, match="with QobjEvo"):
        so.liouvillian(sigmaz(), [QobjEvo(destroy(2))], data_only=True)


def test_liouvillian_qobjevo_returns_qobjevo():
    out = so.liouvillian(QobjEvo(sigmaz()), [QobjEvo(destroy(2))])
    assert isinstance(out, QobjEvo)


def test_liouvillian_mixed_qobj_qobjevo_returns_qobjevo():
    out = so.liouvillian(sigmaz(), [QobjEvo(destroy(2))])
    assert isinstance(out, QobjEvo)


def test_liouvillian_qobjevo_chi_returns_qobjevo():
    out = so.liouvillian(QobjEvo(sigmaz()), [QobjEvo(destroy(2))], chi=[0.2])
    assert isinstance(out, QobjEvo)


def test_liouvillian_multi_qubit_dims():
    H = tensor(sigmaz(), sigmax())
    c = tensor(destroy(2), qeye(2))
    L = so.liouvillian(H, [c])
    assert L.dims == [[[2, 2], [2, 2]], [[2, 2], [2, 2]]]
    assert L.shape == (16, 16)


# ---------------------------------------------------------------------------
# reshuffle
# ---------------------------------------------------------------------------

def test_reshuffle_rejects_non_super_types():
    with pytest.raises(TypeError, match="only supported on type='super'"):
        so.reshuffle(sigmaz())
    with pytest.raises(TypeError, match="only supported on type='super'"):
        so.reshuffle(basis(2, 0))


def test_reshuffle_single_space_returns_same_object():
    S = so.spre(sigmaz())
    out = so.reshuffle(S)
    assert out is S


def test_reshuffle_composite_roundtrip_full_matrix():
    S = so.spre(tensor(sigmaz(), sigmay()))
    moved = so.reshuffle(S)
    assert moved.dims == [[[2], [2], [2], [2]], [[2], [2], [2], [2]]]
    back = so.reshuffle(moved)
    assert back.dims == S.dims
    assert np.allclose(back.full(), S.full())


def test_reshuffle_composite_changes_layout():
    S = so.spre(tensor(sigmaz(), sigmay()))
    moved = so.reshuffle(S)
    # The reshuffle is a genuine relayouting permutation.
    assert moved.dims != S.dims
    assert not np.allclose(moved.full(), S.full())
    assert np.allclose(
        np.sort(np.abs(moved.full()).ravel()),
        np.sort(np.abs(S.full()).ravel()),
    )


def test_reshuffle_operator_ket_composite():
    oket = so.operator_to_vector(tensor(sigmaz(), sigmax()))
    out = so.reshuffle(oket)
    assert out.type == "operator-ket"
    assert out.dims == [[[2], [2], [2], [2]], [1]]
    back = so.reshuffle(out)
    assert np.allclose(back.full(), oket.full())


def test_reshuffle_three_spaces_roundtrip():
    S = so.spre(tensor(sigmaz(), sigmay(), sigmax()))
    moved = so.reshuffle(S)
    assert moved.dims == [[[2], [2], [2], [2], [2], [2]],
                          [[2], [2], [2], [2], [2], [2]]]
    back = so.reshuffle(moved)
    assert np.allclose(back.full(), S.full())


def test_reshuffle_super_of_super_single_space_is_identity():
    # A super whose dims[0] is a single SuperSpace over a simple space.
    S = so.spre(destroy(3))
    assert so.reshuffle(S) is S


# ---------------------------------------------------------------------------
# Refinement pass: numerical invariants and QobjEvo equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("build_so", [
    so.spre,
    so.spost,
    so.scommutator,
    so.santicommutator,
    so.operator_to_vector,
])
def test_qobjevo_superoperator_numeric_equivalence(build_so):
    A = sigmaz()
    evo = QobjEvo(A)
    assert isinstance(build_so(evo), QobjEvo)
    assert np.allclose(build_so(evo)(0.0).full(), build_so(A).full())


def test_vector_to_operator_qobjevo_numeric_equivalence():
    A = sigmaz()
    via_evo = so.vector_to_operator(so.operator_to_vector(QobjEvo(A)))
    assert isinstance(via_evo, QobjEvo)
    assert np.allclose(via_evo(0.0).full(), A.full())


def test_sprepost_qobjevo_numeric_equivalence():
    A, B = sigmaz(), sigmax()
    evo = so.sprepost(QobjEvo(A), QobjEvo(B))
    assert isinstance(evo, QobjEvo)
    assert np.allclose(evo(0.0).full(), so.sprepost(A, B).full())


def test_liouvillian_qobjevo_numeric_equivalence():
    H, a = sigmaz(), destroy(2)
    evo = so.liouvillian(QobjEvo(H), [QobjEvo(a)])
    assert isinstance(evo, QobjEvo)
    assert np.allclose(
        evo(0.0).full(), so.liouvillian(H, [a]).full()
    )


def test_lindblad_dissipator_qobjevo_numeric_equivalence():
    a = destroy(2)
    evo = so.lindblad_dissipator(QobjEvo(a))
    assert isinstance(evo, QobjEvo)
    assert np.allclose(evo(0.0).full(), so.lindblad_dissipator(a).full())


def test_liouvillian_preserves_trace():
    H, a = sigmaz(), destroy(2)
    rho = qutip.rand_dm(2, seed=7)
    evolved = so.vector_to_operator(
        so.liouvillian(H, [a]) * so.operator_to_vector(rho)
    )
    assert abs(np.trace(evolved.full())) < 1e-12


def test_liouvillian_maps_hermitian_to_hermitian():
    H, a = sigmaz(), destroy(2)
    rho = Qobj(np.array([[0.5, 0.2], [0.2, 0.5]], dtype=complex))
    evolved = so.vector_to_operator(
        so.liouvillian(H, [a]) * so.operator_to_vector(rho)
    )
    assert np.allclose(evolved.full(), evolved.full().conj().T)


def test_liouvillian_multiqubit_trace_preservation():
    H = tensor(sigmaz(), sigmax())
    c = tensor(destroy(2), qeye(2))
    rho = qutip.rand_dm([2, 2], seed=3)
    evolved = so.vector_to_operator(
        so.liouvillian(H, [c]) * so.operator_to_vector(rho)
    )
    assert abs(np.trace(evolved.full())) < 1e-12


def test_spre_dimensions_for_composite_operator():
    A = tensor(sigmaz(), sigmay())
    out = so.spre(A)
    assert out.dims == [[[2, 2], [2, 2]], [[2, 2], [2, 2]]]
    assert out.shape == (16, 16)


def test_spost_dimensions_for_composite_operator():
    A = tensor(sigmaz(), sigmay())
    out = so.spost(A)
    assert out.dims == [[[2, 2], [2, 2]], [[2, 2], [2, 2]]]
    assert out.shape == (16, 16)


def test_sprepost_dimensions_for_composite_operators():
    A = tensor(sigmaz(), qeye(2))
    B = tensor(qeye(2), sigmax())
    out = so.sprepost(A, B)
    assert out.dims == [[[2, 2], [2, 2]], [[2, 2], [2, 2]]]
    assert out.shape == (16, 16)


# ---------------------------------------------------------------------------
# Refinement pass: data-layer coverage
# ---------------------------------------------------------------------------

def test_stack_unstack_columns_csr_roundtrip():
    import scipy.sparse

    matrix = np.arange(9, dtype=float).reshape(3, 3)
    csr = _data.CSR(scipy.sparse.csr_matrix(matrix))
    stacked = so.stack_columns(csr)
    assert isinstance(stacked, _data.Data)
    assert stacked.shape == (9, 1)
    restored = so.unstack_columns(stacked)
    assert restored.shape == (3, 3)
    assert np.allclose(restored.to_array(), matrix)


def test_stack_columns_csr_matches_dense_result():
    import scipy.sparse

    matrix = np.arange(6, dtype=float).reshape(2, 3)
    assert np.allclose(
        so.stack_columns(_data.CSR(scipy.sparse.csr_matrix(matrix))).to_array(),
        so.stack_columns(_data.Dense(matrix)).to_array(),
    )


# ---------------------------------------------------------------------------
# Refinement pass: liouvillian container / degenerate inputs
# ---------------------------------------------------------------------------

def test_liouvillian_accepts_numpy_array_of_c_ops():
    c_ops = np.array([destroy(2)], dtype=object)
    out = so.liouvillian(sigmaz(), c_ops)
    assert out.type == "super"
    assert np.allclose(
        out.full(), so.liouvillian(sigmaz(), [destroy(2)]).full()
    )


def test_liouvillian_empty_chi_is_accepted():
    out = so.liouvillian(sigmaz(), [destroy(2)], chi=[])
    assert out.type == "super"


def test_liouvillian_empty_c_ops_is_pure_hamiltonian(rho):
    out = so.liouvillian(sigmaz(), [])
    expected = so.liouvillian(sigmaz())
    assert np.allclose(out.full(), expected.full())


def test_liouvillian_single_qobjevo_c_ops():
    out = so.liouvillian(sigmaz(), QobjEvo(destroy(2)))
    assert isinstance(out, QobjEvo)


def test_liouvillian_empty_numpy_array_of_c_ops_raises():
    # numpy arrays do not support truth-value testing when empty.
    with pytest.raises(ValueError):
        so.liouvillian(sigmaz(), np.array([], dtype=object))


# ---------------------------------------------------------------------------
# Refinement pass: private reshuffling helpers / branches
# ---------------------------------------------------------------------------

def _super_space(r, c):
    from qutip.core.dimensions import Dimensions, Space, SuperSpace

    return SuperSpace(Dimensions(Space(r), Space(c)))


def test_to_super_of_tensor_rejects_non_super():
    with pytest.raises(TypeError, match="only supported on type='super'"):
        so._to_super_of_tensor(sigmaz())


def test_to_tensor_of_super_rejects_non_super():
    with pytest.raises(TypeError, match="only supported on type='super'"):
        so._to_tensor_of_super(sigmaz())


def test_to_tensor_of_super_single_simple_space_is_identity():
    S = so.spre(destroy(3))
    assert so._to_tensor_of_super(S) is S


def test_to_super_of_tensor_non_square_block_raises():
    from qutip.core.dimensions import Compound

    bad = Compound(_super_space(2, 3), _super_space(2, 2))
    q = Qobj(np.zeros((bad.size, bad.size)), dims=[bad, bad])
    with pytest.raises(NotImplementedError, match="square operators"):
        so._to_super_of_tensor(q)


def test_to_tensor_of_super_non_square_block_raises():
    from qutip.core.dimensions import Compound

    bad = Compound(_super_space(2, 3), _super_space(2, 2))
    q = Qobj(np.zeros((bad.size, bad.size)), dims=[bad, bad])
    with pytest.raises(TypeError, match="square operators"):
        so._to_tensor_of_super(q)


def test_reshuffle_roundtrip_operator_ket_three_spaces():
    oket = so.operator_to_vector(tensor(sigmaz(), sigmay(), sigmax()))
    out = so.reshuffle(oket)
    assert out.dims == [[[2], [2], [2], [2], [2], [2]], [1]]
    back = so.reshuffle(out)
    assert np.allclose(back.full(), oket.full())


def test_reshuffle_preserves_operator_ket_single_space():
    oket = so.operator_to_vector(destroy(3))
    assert so.reshuffle(oket) is oket


# ---------------------------------------------------------------------------
# Refinement pass: remaining rejected input branches
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_type", ["ket", "bra", "operator-ket", "super"])
@pytest.mark.parametrize("func", [so.spre, so.spost])
def test_spre_spost_reject_non_operator_types(func, bad_type):
    objects = {
        "ket": basis(2, 0),
        "bra": basis(2, 0).dag(),
        "operator-ket": so.operator_to_vector(sigmaz()),
        "super": so.spre(sigmaz()),
    }
    with pytest.raises(TypeError, match="Input is not a quantum operator"):
        func(objects[bad_type])


def test_vector_to_operator_rejects_non_super_representation():
    from qutip.core.dimensions import Dimensions, Field, Space, SuperSpace

    choi = SuperSpace(Dimensions(Space(2), Space(2)), rep="choi")
    q = Qobj(np.zeros((4, 1)), dims=[choi, Field()])
    assert q.type == "operator-ket"
    assert q.superrep != "super"
    with pytest.raises(TypeError, match="super format"):
        so.vector_to_operator(q)


def test_liouvillian_rectangular_hamiltonian_raises():
    rect = Qobj(np.arange(6, dtype=complex).reshape(2, 3))
    assert rect.isoper
    with pytest.raises(ValueError):
        so.liouvillian(rect, [destroy(3)])


def test_lindblad_dissipator_data_only_with_chi():
    a = destroy(2)
    data = so.lindblad_dissipator(a, chi=0.3, data_only=True)
    assert isinstance(data, _data.Data)
    assert np.allclose(
        data.to_array(), so.lindblad_dissipator(a, chi=0.3).full()
    )


def test_liouvillian_no_c_ops_data_only_hamiltonian_part():
    H = sigmay()
    data = so.liouvillian(H, [], data_only=True)
    assert isinstance(data, _data.Data)
    assert np.allclose(data.to_array(), so.liouvillian(H).full())


def test_liouvillian_data_only_with_default_c_ops_raises():
    # ``data_only`` probes ``c_ops`` for ``QobjEvo`` before defaulting it,
    # so leaving ``c_ops`` as ``None`` is not iterable.
    with pytest.raises(TypeError):
        so.liouvillian(sigmay(), data_only=True)


def test_liouvillian_data_only_without_hamiltonian_default_c_ops_raises():
    with pytest.raises(TypeError):
        so.liouvillian(None, None, data_only=True)
