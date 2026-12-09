import numpy as np
import pytest

from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, tensor, destroy
from qutip.core.superoperator import (
    liouvillian, lindblad_dissipator, operator_to_vector, vector_to_operator,
    stack_columns, unstack_columns, stacked_index, unstacked_index,
    spost, spre, sprepost, reshuffle, scommutator, santicommutator,
)
from qutip.core import data as _data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_qobj(n=3, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return Qobj(m)


# ---------------------------------------------------------------------------
# stack_columns / unstack_columns
# ---------------------------------------------------------------------------

def test_stack_columns_numpy():
    m = np.arange(6).reshape(2, 3)
    out = stack_columns(m)
    assert isinstance(out, np.ndarray)
    assert out.shape == (6, 1)
    np.testing.assert_array_equal(out.ravel(), m.ravel('F'))


def test_stack_columns_data_layer():
    m = _data.Dense(np.arange(6).reshape(2, 3).astype(complex))
    out = stack_columns(m)
    assert isinstance(out, _data.Data)
    assert out.shape == (6, 1)


def test_stack_columns_invalid_type():
    with pytest.raises(TypeError):
        stack_columns([[1, 2], [3, 4]])


def test_unstack_columns_numpy_square():
    v = np.arange(4).reshape(4, 1)
    out = unstack_columns(v)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out.ravel('F'), v.ravel())


def test_unstack_columns_numpy_explicit_shape():
    v = np.arange(6).reshape(6, 1)
    out = unstack_columns(v, (2, 3))
    assert out.shape == (2, 3)


def test_unstack_columns_data_layer():
    v = _data.Dense(np.arange(4).reshape(4, 1).astype(complex))
    out = unstack_columns(v)
    assert isinstance(out, _data.Data)
    assert out.shape == (2, 2)


def test_unstack_columns_invalid_type():
    with pytest.raises(TypeError):
        unstack_columns([[1], [2], [3], [4]])


def test_unstack_columns_not_single_column():
    v = np.arange(4).reshape(2, 2)
    with pytest.raises(TypeError):
        unstack_columns(v)


def test_unstack_columns_not_square_no_shape():
    v = np.arange(6).reshape(6, 1)
    with pytest.raises(ValueError):
        unstack_columns(v)


# ---------------------------------------------------------------------------
# stacked_index / unstacked_index
# ---------------------------------------------------------------------------

def test_stacked_index_roundtrip():
    size = 5
    for row in range(size):
        for col in range(size):
            idx = stacked_index(size, row, col)
            r, c = unstacked_index(size, idx)
            assert (r, c) == (row, col)


def test_stacked_index_values():
    assert stacked_index(3, 0, 0) == 0
    assert stacked_index(3, 1, 0) == 1
    assert stacked_index(3, 0, 1) == 3


# ---------------------------------------------------------------------------
# operator_to_vector / vector_to_operator
# ---------------------------------------------------------------------------

def test_operator_to_vector_basic():
    op = _random_qobj(3, seed=1)
    vec = operator_to_vector(op)
    assert vec.isoperket
    assert vec.shape == (9, 1)
    # column-stacked
    np.testing.assert_allclose(
        vec.full().ravel(), op.full().ravel('F')
    )


def test_operator_to_vector_rejects_super():
    op = _random_qobj(2, seed=2)
    sup = spre(op)
    with pytest.raises(TypeError):
        operator_to_vector(sup)


def test_vector_to_operator_roundtrip():
    op = _random_qobj(3, seed=3)
    vec = operator_to_vector(op)
    back = vector_to_operator(vec)
    assert back.isoper
    np.testing.assert_allclose(back.full(), op.full())


def test_vector_to_operator_rejects_non_operket():
    op = _random_qobj(2, seed=4)
    with pytest.raises(TypeError):
        vector_to_operator(op)


def test_operator_to_vector_invalid_type():
    with pytest.raises(TypeError):
        operator_to_vector("not a qobj")


# ---------------------------------------------------------------------------
# spre / spost / sprepost
# ---------------------------------------------------------------------------

def test_spre_matches_kron():
    A = _random_qobj(3, seed=5)
    S = spre(A)
    assert S.issuper
    expected = np.kron(np.eye(3), A.full())
    np.testing.assert_allclose(S.full(), expected)


def test_spost_matches_kron_transpose():
    A = _random_qobj(3, seed=6)
    S = spost(A)
    assert S.issuper
    expected = np.kron(A.full().T, np.eye(3))
    np.testing.assert_allclose(S.full(), expected)


def test_sprepost_matches_kron():
    A = _random_qobj(3, seed=7)
    B = _random_qobj(3, seed=8)
    S = sprepost(A, B)
    expected = np.kron(B.full().T, A.full())
    np.testing.assert_allclose(S.full(), expected)


def test_sprepost_equals_spre_spost():
    A = _random_qobj(3, seed=9)
    B = _random_qobj(3, seed=10)
    S1 = sprepost(A, B)
    S2 = spre(A) * spost(B)
    np.testing.assert_allclose(S1.full(), S2.full())


def test_spre_invalid_type():
    with pytest.raises(TypeError):
        spre("not a qobj")


def test_spost_invalid_type():
    with pytest.raises(TypeError):
        spost("not a qobj")


def test_spre_isherm_flag():
    A = sigmaz()
    assert spre(A).isherm
    B = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    assert not spre(B).isherm


# ---------------------------------------------------------------------------
# scommutator / santicommutator
# ---------------------------------------------------------------------------

def test_scommutator_equals_spre_minus_spost():
    A = _random_qobj(3, seed=11)
    S = scommutator(A)
    expected = spre(A) - spost(A)
    np.testing.assert_allclose(S.full(), expected.full())


def test_santicommutator_equals_spre_plus_spost():
    A = _random_qobj(3, seed=12)
    S = santicommutator(A)
    expected = spre(A) + spost(A)
    np.testing.assert_allclose(S.full(), expected.full())


def test_scommutator_action():
    # scommutator(A) applied to vectorized B should give vectorized [A, B]
    A = _random_qobj(3, seed=13)
    B = _random_qobj(3, seed=14)
    S = scommutator(A)
    vecB = operator_to_vector(B)
    out = S * vecB
    expected = operator_to_vector(A * B - B * A)
    np.testing.assert_allclose(out.full(), expected.full())


# ---------------------------------------------------------------------------
# lindblad_dissipator
# ---------------------------------------------------------------------------

def test_lindblad_dissipator_default_b():
    a = _random_qobj(3, seed=15)
    D1 = lindblad_dissipator(a)
    D2 = lindblad_dissipator(a, a)
    np.testing.assert_allclose(D1.full(), D2.full())


def test_lindblad_dissipator_formula():
    a = _random_qobj(3, seed=16)
    b = _random_qobj(3, seed=17)
    D = lindblad_dissipator(a, b)
    ad_b = a.dag() * b
    expected = spre(a) * spost(b.dag()) - 0.5 * santicommutator(ad_b)
    np.testing.assert_allclose(D.full(), expected.full())


def test_lindblad_dissipator_chi():
    a = _random_qobj(3, seed=18)
    chi = 0.7
    D = lindblad_dissipator(a, chi=chi)
    ad_a = a.dag() * a
    expected = (
        spre(a) * spost(a.dag()) * np.exp(1j * chi)
        - 0.5 * santicommutator(ad_a)
    )
    np.testing.assert_allclose(D.full(), expected.full())


def test_lindblad_dissipator_data_only():
    a = _random_qobj(3, seed=19)
    D = lindblad_dissipator(a, data_only=True)
    assert isinstance(D, _data.Data)
    D2 = lindblad_dissipator(a)
    np.testing.assert_allclose(D.to_array(), D2.full())


# ---------------------------------------------------------------------------
# liouvillian
# ---------------------------------------------------------------------------

def test_liouvillian_requires_h_or_cops():
    with pytest.raises(ValueError):
        liouvillian()


def test_liouvillian_hamiltonian_only():
    H = _random_qobj(3, seed=20)
    L = liouvillian(H)
    expected = -1j * (spre(H) - spost(H.dag()))
    np.testing.assert_allclose(L.full(), expected.full())


def test_liouvillian_with_cops():
    H = _random_qobj(3, seed=21)
    c = _random_qobj(3, seed=22)
    L = liouvillian(H, [c])
    expected = -1j * (spre(H) - spost(H.dag())) + lindblad_dissipator(c)
    np.testing.assert_allclose(L.full(), expected.full())


def test_liouvillian_cops_only():
    c = _random_qobj(3, seed=23)
    L = liouvillian(None, [c])
    expected = lindblad_dissipator(c)
    np.testing.assert_allclose(L.full(), expected.full())


def test_liouvillian_single_cop_not_list():
    H = _random_qobj(3, seed=24)
    c = _random_qobj(3, seed=25)
    L1 = liouvillian(H, c)
    L2 = liouvillian(H, [c])
    np.testing.assert_allclose(L1.full(), L2.full())


def test_liouvillian_chi_length_mismatch():
    H = _random_qobj(3, seed=26)
    c = _random_qobj(3, seed=27)
    with pytest.raises(ValueError):
        liouvillian(H, [c], chi=[0.1, 0.2])


def test_liouvillian_chi():
    H = _random_qobj(3, seed=28)
    c = _random_qobj(3, seed=29)
    chi = 0.5
    L = liouvillian(H, [c], chi=[chi])
    expected = (
        -1j * (spre(H) - spost(H.dag()))
        + lindblad_dissipator(c, chi=chi)
    )
    np.testing.assert_allclose(L.full(), expected.full())


def test_liouvillian_data_only():
    H = _random_qobj(3, seed=30)
    c = _random_qobj(3, seed=31)
    L = liouvillian(H, [c], data_only=True)
    assert isinstance(L, _data.Data)
    L2 = liouvillian(H, [c])
    np.testing.assert_allclose(L.to_array(), L2.full())


def test_liouvillian_hermitian_preserves_trace():
    # Liouvillian should preserve trace: Tr(L(rho)) = 0
    H = sigmaz()
    c = destroy(2)
    L = liouvillian(H, [c])
    rho = Qobj(np.array([[0.5, 0.1], [0.1, 0.5]], dtype=complex))
    vec = operator_to_vector(rho)
    out = vector_to_operator(L * vec)
    assert abs(out.tr()) < 1e-10


# ---------------------------------------------------------------------------
# reshuffle
# ---------------------------------------------------------------------------

def test_reshuffle_invalid_type():
    op = _random_qobj(2, seed=32)
    with pytest.raises(TypeError):
        reshuffle(op)


def test_reshuffle_single_space_super_is_identity():
    A = _random_qobj(2, seed=33)
    S = spre(A)
    out = reshuffle(S)
    np.testing.assert_allclose(out.full(), S.full())


def test_reshuffle_operator_ket_single_space():
    A = _random_qobj(2, seed=34)
    vec = operator_to_vector(A)
    out = reshuffle(vec)
    # single space: should be unchanged
    np.testing.assert_allclose(out.full(), vec.full())


def test_reshuffle_tensor_super():
    # Build a superoperator on a tensor space and reshuffle
    A = tensor(sigmax(), sigmay())
    S = spre(A)
    out = reshuffle(S)
    # reshuffle should be an involution on the same dims structure
    back = reshuffle(out)
    np.testing.assert_allclose(back.full(), S.full())


def test_reshuffle_roundtrip_tensor():
    A = tensor(sigmax(), sigmay())
    S = spre(A)
    out = reshuffle(S)
    back = reshuffle(out)
    np.testing.assert_allclose(back.full(), S.full())