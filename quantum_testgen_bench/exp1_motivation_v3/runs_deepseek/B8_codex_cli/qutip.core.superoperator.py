"""Deterministic pytest suite for ``qutip.core.superoperator`` (qutip 5.3.1).

Every symbol under test is imported from the *real installed* package; the
read-only source copy in the workspace is used only as documentation.  Tests
are written to be fast, deterministic (fixed seeds, no global RNG reliance) and
self-contained.
"""
import numpy as np
import pytest
import scipy.sparse as sp

import qutip
from qutip import Qobj, QobjEvo, qeye, sigmax, sigmay, sigmaz, basis, destroy, tensor
from qutip.core import data as _data
from qutip.core.dimensions import Compound, Field, SuperSpace
from qutip.core.superoperator import (
    liouvillian,
    lindblad_dissipator,
    operator_to_vector,
    vector_to_operator,
    stack_columns,
    unstack_columns,
    stacked_index,
    unstacked_index,
    spost,
    spre,
    sprepost,
    reshuffle,
    scommutator,
    santicommutator,
    _to_super_of_tensor,
    _to_tensor_of_super,
)

np.random.seed(12345)

_ALL_SYMBOLS = [
    "liouvillian", "lindblad_dissipator", "operator_to_vector",
    "vector_to_operator", "stack_columns", "unstack_columns", "stacked_index",
    "unstacked_index", "spost", "spre", "sprepost", "reshuffle",
    "scommutator", "santicommutator",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _random_oper(dims=3, seed=0):
    """A deterministic, non-Hermitian, square operator."""
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(dims, dims)) + 1j * rng.normal(size=(dims, dims))
    return Qobj(m, dims=[[dims], [dims]])


def _random_dm(dims=2, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(dims, dims)) + 1j * rng.normal(size=(dims, dims))
    m = m @ m.conj().T
    m /= np.trace(m)
    return Qobj(m, dims=[[dims], [dims]], isherm=True)


def _assert_close(a, b, tol=1e-10):
    assert (a - b).norm() < tol


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------
class TestModuleSurface:
    def test_all_symbols_importable(self):
        import qutip.core.superoperator as so
        for name in _ALL_SYMBOLS:
            assert hasattr(so, name)
            assert getattr(so, name) is not None

    def test_wrapped_functions_keep_identity(self):
        # functools.wraps must preserve names/docstrings of decorated helpers.
        assert spre.__name__ == "spre"
        assert spost.__name__ == "spost"
        assert scommutator.__name__ == "scommutator"
        assert santicommutator.__name__ == "santicommutator"
        assert operator_to_vector.__name__ == "operator_to_vector"
        assert vector_to_operator.__name__ == "vector_to_operator"
        assert spre.__doc__ and "pre-multiplication" in spre.__doc__


# ---------------------------------------------------------------------------
# stacked_index / unstacked_index
# ---------------------------------------------------------------------------
class TestIndexHelpers:
    def test_stacked_index_basic(self):
        assert stacked_index(3, 0, 0) == 0
        assert stacked_index(3, 1, 0) == 1
        assert stacked_index(3, 2, 0) == 2
        assert stacked_index(3, 0, 1) == 3
        assert stacked_index(3, 1, 2) == 7

    def test_unstacked_index_basic(self):
        assert unstacked_index(3, 0) == (0, 0)
        assert unstacked_index(3, 1) == (1, 0)
        assert unstacked_index(3, 3) == (0, 1)
        assert unstacked_index(3, 7) == (1, 2)

    def test_roundtrip(self):
        size = 4
        for row in range(size):
            for col in range(size):
                idx = stacked_index(size, row, col)
                assert unstacked_index(size, idx) == (row, col)

    def test_size_one(self):
        assert stacked_index(1, 0, 0) == 0
        assert unstacked_index(1, 0) == (0, 0)

    def test_single_column_indices(self):
        # column-stacked order == Fortran order == transpose of row-major index
        size = 5
        for row in range(size):
            for col in range(size):
                assert stacked_index(size, row, col) == col * size + row


# ---------------------------------------------------------------------------
# stack_columns / unstack_columns
# ---------------------------------------------------------------------------
class TestStackColumns:
    def test_ndarray_roundtrip(self):
        m = np.arange(9).reshape(3, 3)
        v = stack_columns(m)
        assert v.shape == (9, 1)
        assert np.array_equal(v, m.ravel("F")[:, None])
        assert np.array_equal(unstack_columns(v, (3, 3)), m)

    def test_ndarray_square_inferred(self):
        m = np.arange(16).reshape(4, 4)
        assert np.array_equal(unstack_columns(stack_columns(m)), m)

    def test_stack_columns_is_column_major(self):
        m = np.array([[1, 2], [3, 4]])
        assert np.array_equal(stack_columns(m).ravel(), [1, 3, 2, 4])

    def test_data_layer_roundtrip(self):
        arr = np.arange(4).reshape(2, 2)
        v = stack_columns(_data.Dense(arr))
        assert isinstance(v, _data.Data)
        assert v.shape == (4, 1)
        back = unstack_columns(v, (2, 2))
        assert isinstance(back, _data.Data)
        assert np.array_equal(back.to_array(), arr)

    def test_data_layer_roundtrip_inferred(self):
        arr = np.arange(9).reshape(3, 3)
        back = unstack_columns(stack_columns(_data.Dense(arr)))
        assert np.array_equal(back.to_array(), arr)

    def test_csr_data_roundtrip(self):
        m = _data.CSR(sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex)))
        v = stack_columns(m)
        assert isinstance(v, _data.Data)
        assert v.shape == (4, 1)
        assert np.array_equal(unstack_columns(v, (2, 2)).to_array(), [[0, 1], [1, 0]])

    def test_stack_columns_bad_type(self):
        with pytest.raises(TypeError):
            stack_columns([[1, 2], [3, 4]])

    def test_unstack_columns_bad_type(self):
        with pytest.raises(TypeError):
            unstack_columns([[1, 2], [3, 4]])

    def test_unstack_columns_not_a_column(self):
        with pytest.raises(TypeError):
            unstack_columns(np.arange(6).reshape(2, 3))

    def test_unstack_columns_3d(self):
        with pytest.raises(TypeError):
            unstack_columns(np.zeros((2, 2, 2)))

    def test_unstack_columns_data_not_column(self):
        with pytest.raises(TypeError):
            unstack_columns(_data.Dense(np.arange(6).reshape(2, 3)))

    def test_unstack_columns_non_square_no_shape(self):
        with pytest.raises(ValueError):
            unstack_columns(np.arange(6)[:, None])

    def test_unstack_columns_non_square_with_shape(self):
        back = unstack_columns(np.arange(6)[:, None], (2, 3))
        assert back.shape == (2, 3)
        assert np.array_equal(back, np.arange(6).reshape(2, 3, order="F"))

    def test_unstack_columns_data_non_square_with_shape(self):
        back = unstack_columns(_data.Dense(np.arange(6)[:, None]), (2, 3))
        assert back.shape == (2, 3)
        assert np.array_equal(back.to_array(), np.arange(6).reshape(2, 3, order="F"))

    def test_unstack_columns_square_one(self):
        assert unstack_columns(np.array([[5.0]])).shape == (1, 1)


# ---------------------------------------------------------------------------
# spre / spost / sprepost
# ---------------------------------------------------------------------------
class TestSpreSpost:
    def test_spre_shape_type_rep(self):
        S = spre(sigmaz())
        assert S.type == "super"
        assert S.superrep == "super"
        assert S.shape == (4, 4)
        assert S.dims == [[[2], [2]], [[2], [2]]]

    def test_spre_action(self):
        A = _random_oper(3, 1)
        rho = _random_oper(3, 2)
        _assert_close(spre(A) * operator_to_vector(rho),
                      operator_to_vector(A * rho))

    def test_spost_action(self):
        A = _random_oper(3, 3)
        rho = _random_oper(3, 4)
        _assert_close(spost(A) * operator_to_vector(rho),
                      operator_to_vector(rho * A))

    def test_sprepost_action(self):
        A = _random_oper(3, 5)
        B = _random_oper(3, 6)
        rho = _random_oper(3, 7)
        _assert_close(sprepost(A, B) * operator_to_vector(rho),
                      operator_to_vector(A * rho * B))

    def test_sprepost_equals_spre_times_spost(self):
        A = _random_oper(3, 21)
        B = _random_oper(3, 22)
        _assert_close(sprepost(A, B), spre(A) * spost(B))

    def test_spre_link_identity(self):
        # spre(I) == sprepost(I, I)
        _assert_close(spre(qeye(2)), sprepost(qeye(2), qeye(2)))

    def test_sprepost_inalienable_arguments(self):
        # sprepost must NOT be an ordinary product of the two operators.
        A = sigmaz()
        B = sigmax()
        assert (sprepost(A, B) - sprepost(B, A)).norm() > 1e-6

    def test_isherm_propagation(self):
        assert spre(sigmaz()).isherm
        assert spost(sigmaz()).isherm
        assert sprepost(sigmaz(), sigmax()).isherm
        # non-hermitian input -> non-hermitian super
        assert not spre(_random_oper(2, 31)).isherm

    def test_spre_non_oper_raises(self):
        with pytest.raises(TypeError):
            spre(basis(2, 0))

    def test_spost_non_oper_raises(self):
        with pytest.raises(TypeError):
            spost(basis(2, 0))

    def test_spre_on_super_raises(self):
        with pytest.raises(TypeError):
            spre(spre(sigmaz()))

    def test_compound_dims_sprepost(self):
        A = tensor(sigmaz(), qeye(2))
        B = tensor(qeye(2), sigmax())
        S = sprepost(A, B)
        assert S.dims == [[[2, 2], [2, 2]], [[2, 2], [2, 2]]]
        rho = Qobj(_random_dm(4, 3).full(), dims=[[2, 2], [2, 2]])
        _assert_close(S * operator_to_vector(rho),
                      operator_to_vector(A * rho * B))


# ---------------------------------------------------------------------------
# scommutator / santicommutator
# ---------------------------------------------------------------------------
class TestCommutators:
    def test_scommutator_definition(self):
        A = _random_oper(3, 8)
        _assert_close(scommutator(A), spre(A) - spost(A))

    def test_santicommutator_definition(self):
        A = _random_oper(3, 9)
        _assert_close(santicommutator(A), spre(A) + spost(A))

    def test_scommutator_action(self):
        A = _random_oper(3, 10)
        rho = _random_oper(3, 11)
        _assert_close(scommutator(A) * operator_to_vector(rho),
                      operator_to_vector(A * rho - rho * A))

    def test_santicommutator_action(self):
        A = _random_oper(3, 12)
        rho = _random_oper(3, 13)
        _assert_close(santicommutator(A) * operator_to_vector(rho),
                      operator_to_vector(A * rho + rho * A))

    def test_commutator_of_identity_is_zero(self):
        assert scommutator(qeye(3)).norm() < 1e-12

    def test_anticommutator_of_identity(self):
        _assert_close(santicommutator(qeye(3)), 2 * spre(qeye(3)))

    def test_commutator_antisymmetric(self):
        A = sigmaz()
        _assert_close(scommutator(A), -scommutator(-A))

    def test_anticommutator_odd(self):
        A = sigmay()
        _assert_close(santicommutator(-A), -santicommutator(A))

    def test_linearity(self):
        A = _random_oper(3, 32)
        B = _random_oper(3, 33)
        _assert_close(scommutator(A + B), scommutator(A) + scommutator(B))

    def test_non_oper_raises(self):
        with pytest.raises(TypeError):
            scommutator(basis(2, 0))
        with pytest.raises(TypeError):
            santicommutator(basis(2, 0))


# ---------------------------------------------------------------------------
# operator_to_vector / vector_to_operator
# ---------------------------------------------------------------------------
class TestVectorConversions:
    def test_roundtrip(self):
        rho = _random_oper(3, 14)
        v = operator_to_vector(rho)
        assert v.type == "operator-ket"
        assert v.shape == (9, 1)
        assert v.superrep == "super"
        _assert_close(vector_to_operator(v), rho)

    def test_vector_equals_stacked_columns(self):
        rho = _random_oper(3, 23)
        v = operator_to_vector(rho)
        assert np.allclose(v.full().ravel(),
                           stack_columns(rho.full()).ravel())

    def test_operator_to_vector_super_raises(self):
        with pytest.raises(TypeError):
            operator_to_vector(spre(sigmaz()))

    def test_operator_to_vector_already_ket_raises(self):
        with pytest.raises(TypeError):
            operator_to_vector(operator_to_vector(sigmaz()))

    def test_operator_to_vector_operator_bra_raises(self):
        bra = operator_to_vector(sigmaz()).dag()
        assert bra.type == "operator-bra"
        with pytest.raises(TypeError):
            operator_to_vector(bra)

    def test_vector_to_operator_not_operator_ket(self):
        with pytest.raises(TypeError):
            vector_to_operator(sigmaz())

    def test_vector_to_operator_ket_raises(self):
        with pytest.raises(TypeError):
            vector_to_operator(basis(2, 0))

    def test_vector_to_operator_bad_superrep(self):
        v = operator_to_vector(sigmaz())
        v_bad = Qobj(v.data, dims=v.dims, superrep="choi")
        with pytest.raises(TypeError):
            vector_to_operator(v_bad)

    def test_dims_preserved(self):
        rho = Qobj(_random_dm(4, 7).full(), dims=[[2, 2], [2, 2]])
        v = operator_to_vector(rho)
        assert v.dims == [[[2, 2], [2, 2]], [1]]
        _assert_close(vector_to_operator(v), rho)

    def test_hermitian_density_matrix_roundtrip(self):
        rho = _random_dm(3, 11)
        _assert_close(vector_to_operator(operator_to_vector(rho)), rho)


# ---------------------------------------------------------------------------
# lindblad_dissipator
# ---------------------------------------------------------------------------
class TestLindbladDissipator:
    def test_single_op_action(self):
        c = destroy(3)
        rho = _random_oper(3, 15)
        res = lindblad_dissipator(c) * operator_to_vector(rho)
        expected = c * rho * c.dag() - 0.5 * (c.dag() * c * rho + rho * c.dag() * c)
        _assert_close(res, operator_to_vector(expected))

    def test_two_op_action(self):
        a = destroy(3)
        b = Qobj(np.diag([1.0, 2.0, 3.0]))
        rho = _random_oper(3, 16)
        res = lindblad_dissipator(a, b) * operator_to_vector(rho)
        expected = a * rho * b.dag() - 0.5 * (a.dag() * b * rho + rho * a.dag() * b)
        _assert_close(res, operator_to_vector(expected))

    def test_b_defaults_to_a(self):
        c = destroy(3)
        _assert_close(lindblad_dissipator(c), lindblad_dissipator(c, c))

    def test_trace_preserving(self):
        c = sigmaz()
        rho = _random_dm(2, 12)
        out = vector_to_operator(lindblad_dissipator(c) * operator_to_vector(rho))
        assert abs(out.tr()) < 1e-10

    def test_chi_scaling(self):
        c = destroy(3)
        rho = _random_oper(3, 17)
        D1 = lindblad_dissipator(c, chi=1.3) * operator_to_vector(rho)
        expected1 = (np.exp(1j * 1.3) * (c * rho * c.dag())
                     - 0.5 * (c.dag() * c * rho + rho * c.dag() * c))
        _assert_close(D1, operator_to_vector(expected1))

    def test_chi_zero_matches_no_chi(self):
        c = destroy(3)
        _assert_close(lindblad_dissipator(c, chi=0.0), lindblad_dissipator(c))

    def test_data_only(self):
        d = lindblad_dissipator(destroy(3), data_only=True)
        assert isinstance(d, _data.Data)

    def test_data_only_matches_qobj(self):
        c = destroy(3)
        d = lindblad_dissipator(c, data_only=True)
        assert np.allclose(d.to_array(), lindblad_dissipator(c).full())

    def test_returns_super(self):
        D = lindblad_dissipator(destroy(2))
        assert D.type == "super"
        assert D.dims == [[[2], [2]], [[2], [2]]]


# ---------------------------------------------------------------------------
# liouvillian
# ---------------------------------------------------------------------------
class TestLiouvillian:
    def test_hamiltonian_only(self):
        H = sigmaz()
        rho = _random_oper(2, 18)
        res = liouvillian(H) * operator_to_vector(rho)
        _assert_close(res, operator_to_vector(-1j * (H * rho - rho * H)))

    def test_hamiltonian_and_cops(self):
        H = sigmaz()
        c = sigmax()
        rho = _random_oper(2, 19)
        res = liouvillian(H, [c]) * operator_to_vector(rho)
        expected = -1j * (H * rho - rho * H)
        expected += c * rho * c.dag() - 0.5 * (c.dag() * c * rho + rho * c.dag() * c)
        _assert_close(res, operator_to_vector(expected))

    def test_cops_only(self):
        c = sigmax()
        rho = _random_oper(2, 20)
        res = liouvillian(None, [c]) * operator_to_vector(rho)
        expected = c * rho * c.dag() - 0.5 * (c.dag() * c * rho + rho * c.dag() * c)
        _assert_close(res, operator_to_vector(expected))

    def test_no_h_no_cops_raises(self):
        with pytest.raises(ValueError):
            liouvillian()

    def test_invalid_hamiltonian_type(self):
        with pytest.raises(TypeError):
            liouvillian(basis(2, 0))

    def test_chi_length_mismatch(self):
        with pytest.raises(ValueError):
            liouvillian(sigmaz(), [sigmax(), sigmay()], chi=[0.0])

    def test_chi_correctness_cops_only(self):
        c = sigmax()
        rho = _random_dm(2, 5)
        res = liouvillian(None, [c], chi=[0.7]) * operator_to_vector(rho)
        expected = (np.exp(1j * 0.7) * (c * rho * c.dag())
                    - 0.5 * (c.dag() * c * rho + rho * c.dag() * c))
        _assert_close(res, operator_to_vector(expected))

    def test_data_only_returns_data(self):
        d = liouvillian(sigmaz(), [sigmax()], data_only=True)
        assert isinstance(d, _data.Data)

    def test_data_only_matches_qobj(self):
        d = liouvillian(sigmaz(), [sigmax()], data_only=True)
        assert np.allclose(d.to_array(), liouvillian(sigmaz(), [sigmax()]).full())

    def test_single_c_op_not_list(self):
        H, c = sigmaz(), sigmax()
        _assert_close(liouvillian(H, [c]), liouvillian(H, c))

    def test_matches_sprepost_formula(self):
        H, c = sigmaz(), sigmay()
        manual = -1j * (spre(H) - spost(H.dag())) + lindblad_dissipator(c)
        _assert_close(liouvillian(H, [c]), manual)

    def test_cops_numpy_array(self):
        L = liouvillian(sigmaz(), np.array([sigmax()], dtype=object))
        assert isinstance(L, Qobj)
        assert L.type == "super"

    def test_returns_super_with_correct_dims(self):
        L = liouvillian(sigmaz(), [sigmax()])
        assert L.type == "super"
        assert L.dims == [[[2], [2]], [[2], [2]]]

    def test_trace_preserving(self):
        H, c = sigmaz(), destroy(2)
        rho = _random_dm(2, 6)
        out = vector_to_operator(liouvillian(H, [c]) * operator_to_vector(rho))
        assert abs(out.tr()) < 1e-10

    def test_hamiltonian_none_with_empty_cops_raises(self):
        with pytest.raises(ValueError):
            liouvillian(None, [])


# ---------------------------------------------------------------------------
# reshuffle
# ---------------------------------------------------------------------------
class TestReshuffle:
    def test_operator_raises(self):
        with pytest.raises(TypeError):
            reshuffle(sigmaz())

    def test_ket_raises(self):
        with pytest.raises(TypeError):
            reshuffle(basis(2, 0))

    def test_bra_raises(self):
        with pytest.raises(TypeError):
            reshuffle(basis(2, 0).dag())

    def test_single_space_super_unchanged(self):
        S = spre(sigmaz())
        out = reshuffle(S)
        assert out.type == "super"
        _assert_close(out, S)

    def test_single_space_operator_ket_unchanged(self):
        v = operator_to_vector(sigmaz())
        out = reshuffle(v)
        assert out.type == "operator-ket"
        assert out.dims == v.dims
        _assert_close(out, v)

    def test_super_of_compound_roundtrip(self):
        S = spre(tensor(sigmaz(), sigmax()))
        assert isinstance(S._dims[0], SuperSpace)
        r = reshuffle(S)
        assert isinstance(r._dims[0], Compound)
        _assert_close(reshuffle(r), S)

    def test_tensor_of_super_roundtrip(self):
        T = tensor(spre(sigmaz()), spre(sigmax()))
        assert isinstance(T._dims[0], Compound)
        r = reshuffle(T)
        assert isinstance(r._dims[0], SuperSpace)
        _assert_close(reshuffle(r), T)

    def test_compound_operator_ket_roundtrip(self):
        v = operator_to_vector(tensor(sigmaz(), sigmax()))
        r = reshuffle(v)
        assert r.type == "operator-ket"
        assert r.dims == [[[2], [2], [2], [2]], [1]]
        _assert_close(reshuffle(r), v)

    def test_reshuffle_is_involution_on_matrices(self):
        # For these square, single-subsystem cases reshuffle is its own inverse.
        S = spre(tensor(sigmaz(), qeye(2)))
        _assert_close(reshuffle(reshuffle(S)), S)

    def test_to_super_of_tensor_direct_non_super(self):
        with pytest.raises(TypeError):
            _to_super_of_tensor(sigmaz())

    def test_to_super_of_tensor_direct_superspace_copy(self):
        S = spre(sigmaz())
        out = _to_super_of_tensor(S)
        assert out is not S
        _assert_close(out, S)

    def test_to_tensor_of_super_direct_non_super(self):
        with pytest.raises(TypeError):
            _to_tensor_of_super(sigmaz())

    def test_to_tensor_of_super_direct_single_space(self):
        S = spre(sigmaz())
        assert _to_tensor_of_super(S) is S


# ---------------------------------------------------------------------------
# QobjEvo / compound wrapping of the decorated API
# ---------------------------------------------------------------------------
class TestQobjEvoPaths:
    def test_spre_with_qobjevo(self):
        e = QobjEvo([sigmaz(), sigmax()])
        out = spre(e)
        assert isinstance(out, QobjEvo)

    def test_spost_with_qobjevo(self):
        e = QobjEvo([sigmaz()])
        assert isinstance(spost(e), QobjEvo)

    def test_scommutator_with_qobjevo(self):
        e = QobjEvo([sigmaz()])
        assert isinstance(scommutator(e), QobjEvo)

    def test_santicommutator_with_qobjevo(self):
        e = QobjEvo([sigmaz()])
        assert isinstance(santicommutator(e), QobjEvo)

    def test_operator_to_vector_with_qobjevo(self):
        e = QobjEvo([sigmaz()])
        v = operator_to_vector(e)
        assert isinstance(v, QobjEvo)
        assert v.type == "operator-ket"

    def test_vector_roundtrip_with_qobjevo(self):
        e = QobjEvo([sigmaz()])
        v = operator_to_vector(e)
        back = vector_to_operator(v)
        assert isinstance(back, QobjEvo)

    def test_sprepost_with_qobjevo(self):
        e = QobjEvo([sigmaz()])
        out = sprepost(e, sigmax())
        assert isinstance(out, QobjEvo)

    def test_liouvillian_with_qobjevo(self):
        e = QobjEvo([sigmaz()])
        assert isinstance(liouvillian(e, [sigmax()]), QobjEvo)

    def test_liouvillian_qobjevo_data_only_raises(self):
        e = QobjEvo([sigmaz()])
        with pytest.raises(ValueError):
            liouvillian(e, [sigmax()], data_only=True)

    def test_lindblad_dissipator_qobjevo_data_only_raises(self):
        e = QobjEvo([destroy(2)])
        with pytest.raises(ValueError):
            lindblad_dissipator(e, data_only=True)

    def test_wrapper_rejects_non_qobj(self):
        with pytest.raises(TypeError):
            spre(3)
        with pytest.raises(TypeError):
            spost(np.eye(2))
        with pytest.raises(TypeError):
            scommutator("not a qobj")
        with pytest.raises(TypeError):
            operator_to_vector(1.0)
        with pytest.raises(TypeError):
            vector_to_operator(None)

    def test_qobjevo_liouvillian_action_matches_constant(self):
        # A constant QobjEvo should reproduce the pure-Qobj Liouvillian action.
        rho = _random_dm(2, 9)
        const = liouvillian(sigmaz(), [destroy(2)])
        evo = liouvillian(QobjEvo([sigmaz()]), [destroy(2)])
        a = vector_to_operator(const * operator_to_vector(rho))
        # The QobjEvo result is constant: evaluate it to a Qobj and compare.
        b = vector_to_operator((evo * operator_to_vector(rho))(0.0))
        _assert_close(a, b, tol=1e-8)


# ---------------------------------------------------------------------------
# additional edge cases / invariants
# ---------------------------------------------------------------------------
class TestAdditionalEdgeCases:
    def test_stack_columns_non_square_ndarray(self):
        m = np.arange(6).reshape(2, 3)
        v = stack_columns(m)
        assert v.shape == (6, 1)
        assert np.array_equal(unstack_columns(v, (2, 3)), m)

    def test_stack_columns_non_square_data(self):
        arr = np.arange(6).reshape(2, 3)
        v = stack_columns(_data.Dense(arr))
        assert v.shape == (6, 1)
        assert np.array_equal(unstack_columns(v, (3, 2)).to_array(),
                              arr.reshape(3, 2, order="F"))

    def test_stacked_index_large_roundtrip(self):
        size = 9
        for idx in range(size * size):
            r, c = unstacked_index(size, idx)
            assert stacked_index(size, r, c) == idx

    def test_liouvillian_multiple_cops_chi(self):
        H = sigmaz()
        c1, c2 = sigmax(), sigmay()
        rho = _random_dm(2, 21)
        L = liouvillian(H, [c1, c2], chi=[0.3, -0.4])
        res = L * operator_to_vector(rho)
        expected = -1j * (H * rho - rho * H)
        for c, chi in ((c1, 0.3), (c2, -0.4)):
            expected += (np.exp(1j * chi) * (c * rho * c.dag())
                         - 0.5 * (c.dag() * c * rho + rho * c.dag() * c))
        _assert_close(res, operator_to_vector(expected))

    def test_liouvillian_chi_none_equals_zeros(self):
        H = sigmaz()
        _assert_close(liouvillian(H, [sigmax()]),
                      liouvillian(H, [sigmax()], chi=[0.0]))

    def test_liouvillian_returns_super_rep(self):
        L = liouvillian(sigmaz(), [sigmax()])
        assert L.superrep == "super"

    def test_sprepost_two_evos(self):
        e1 = QobjEvo([sigmaz()])
        e2 = QobjEvo([sigmax()])
        out = sprepost(e1, e2)
        assert isinstance(out, QobjEvo)

    def test_sprepost_evo_second_arg_only(self):
        out = sprepost(sigmaz(), QobjEvo([sigmax()]))
        assert isinstance(out, QobjEvo)

    def test_operator_to_vector_returns_super_space(self):
        rho = _random_oper(2, 30)
        v = operator_to_vector(rho)
        assert isinstance(v._dims[0], SuperSpace)
        assert isinstance(v._dims[1], Field)

    def test_lindblad_dissipator_chi_float_expected(self):
        # chi must be scalar for the dissipator; a plain float works.
        c = destroy(2)
        D = lindblad_dissipator(c, chi=0.9)
        assert D.type == "super"

    def test_scommutator_returns_super(self):
        assert scommutator(sigmaz()).type == "super"
        assert santicommutator(sigmaz()).type == "super"

    def test_spre_rectangular_not_allowed_via_sprepost_note(self):
        # spre is only defined for square operators (kets raise).
        with pytest.raises(TypeError):
            spre(basis(3, 1))

    def test_reshuffle_liouvillian_single_space_is_stable(self):
        L = liouvillian(sigmaz(), [sigmax()])
        _assert_close(reshuffle(L), L)

    def test_reshuffle_tensor_of_four_spaces_roundtrip(self):
        T = tensor(spre(sigmaz()), spre(sigmax()), spre(sigmay()), spre(qeye(2)))
        _assert_close(reshuffle(reshuffle(T)), T)

    def test_dissipator_and_liouvillian_agree_on_single_cop_no_H(self):
        c = destroy(3)
        _assert_close(lindblad_dissipator(c), liouvillian(None, [c]))
