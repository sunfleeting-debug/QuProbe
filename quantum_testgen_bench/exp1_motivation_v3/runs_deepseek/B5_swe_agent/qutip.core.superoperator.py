"""Deterministic pytest suite for qutip.core.superoperator."""

import numpy as np
import pytest

import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, tensor
from qutip.core import data as _data
from qutip.core import superoperator as so
from qutip.core.cy.qobjevo import QobjEvo


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _rho():
    return Qobj(np.array([[0.5, 0.1], [0.1, 0.5]]))


def _vec(op):
    return so.operator_to_vector(op)


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

def test_all_exports():
    expected = {
        'liouvillian', 'lindblad_dissipator', 'operator_to_vector',
        'vector_to_operator', 'stack_columns', 'unstack_columns',
        'stacked_index', 'unstacked_index', 'spost', 'spre', 'sprepost',
        'reshuffle', 'scommutator', 'santicommutator',
    }
    assert set(so.__all__) == expected
    for name in expected:
        assert hasattr(so, name)


# ---------------------------------------------------------------------------
# stack_columns / unstack_columns
# ---------------------------------------------------------------------------

def test_stack_columns_numpy():
    m = np.arange(6).reshape(2, 3)
    out = so.stack_columns(m)
    assert out.shape == (6, 1)
    np.testing.assert_array_equal(out.ravel(), m.ravel('F'))


def test_stack_columns_data():
    m = np.arange(4).reshape(2, 2).astype(complex)
    d = _data.create(m)
    out = so.stack_columns(d)
    assert isinstance(out, _data.Data)
    assert out.shape == (4, 1)
    np.testing.assert_allclose(out.to_array().ravel(), m.ravel('F'))


def test_stack_columns_bad_type():
    with pytest.raises(TypeError):
        so.stack_columns([1, 2, 3])
    with pytest.raises(TypeError):
        so.stack_columns("abc")


def test_unstack_columns_numpy_roundtrip():
    m = np.arange(6).reshape(2, 3)
    v = so.stack_columns(m)
    back = so.unstack_columns(v, (2, 3))
    np.testing.assert_array_equal(back, m)


def test_unstack_columns_square_inference():
    m = np.arange(9).reshape(3, 3)
    v = so.stack_columns(m)
    back = so.unstack_columns(v)
    np.testing.assert_array_equal(back, m)


def test_unstack_columns_data_roundtrip():
    m = np.arange(4).reshape(2, 2).astype(complex)
    d = _data.create(m)
    v = so.stack_columns(d)
    back = so.unstack_columns(v)
    assert isinstance(back, _data.Data)
    np.testing.assert_allclose(back.to_array(), m)


def test_unstack_columns_bad_type():
    with pytest.raises(TypeError):
        so.unstack_columns([1, 2, 3])


def test_unstack_columns_not_single_column():
    with pytest.raises(TypeError):
        so.unstack_columns(np.ones((2, 2)))
    with pytest.raises(TypeError):
        so.unstack_columns(np.ones((2, 2, 2)))
    with pytest.raises(TypeError):
        so.unstack_columns(_data.create(np.ones((2, 2))))


def test_unstack_columns_not_square_no_shape():
    with pytest.raises(ValueError):
        so.unstack_columns(np.ones((3, 1)))


def test_unstack_columns_explicit_shape():
    out = so.unstack_columns(np.arange(6)[:, None], (2, 3))
    assert out.shape == (2, 3)


# ---------------------------------------------------------------------------
# index helpers
# ---------------------------------------------------------------------------

def test_unstacked_index():
    assert so.unstacked_index(3, 7) == (1, 2)
    assert so.unstacked_index(4, 0) == (0, 0)
    assert so.unstacked_index(4, 5) == (1, 1)


def test_stacked_index():
    assert so.stacked_index(3, 1, 2) == 7
    assert so.stacked_index(4, 0, 0) == 0


def test_index_roundtrip():
    size = 5
    for row in range(size):
        for col in range(size):
            idx = so.stacked_index(size, row, col)
            assert so.unstacked_index(size, idx) == (row, col)


# ---------------------------------------------------------------------------
# operator_to_vector / vector_to_operator
# ---------------------------------------------------------------------------

def test_operator_to_vector_basic():
    op = sigmax()
    v = so.operator_to_vector(op)
    assert v.type == 'operator-ket'
    assert v.shape == (4, 1)
    assert v.superrep == 'super'
    np.testing.assert_allclose(v.full().ravel(), op.full().ravel('F'))


def test_operator_to_vector_roundtrip():
    op = sigmax()
    back = so.vector_to_operator(so.operator_to_vector(op))
    assert back.type == 'oper'
    assert (back - op).norm() < 1e-12


def test_operator_to_vector_errors():
    with pytest.raises(TypeError):
        so.operator_to_vector(so.spre(sigmax()))
    with pytest.raises(TypeError):
        so.operator_to_vector(so.operator_to_vector(sigmax()))


def test_vector_to_operator_errors():
    with pytest.raises(TypeError):
        so.vector_to_operator(sigmax())


def test_operator_to_vector_qobjevo():
    op = QobjEvo(sigmax())
    v = so.operator_to_vector(op)
    assert isinstance(v, QobjEvo)
    back = so.vector_to_operator(v)
    assert isinstance(back, QobjEvo)
    assert (back.to_list()[0] - sigmax()).norm() < 1e-12


def test_map_over_compound_bad_type():
    with pytest.raises(TypeError):
        so.operator_to_vector(np.eye(2))
    with pytest.raises(TypeError):
        so.spre(np.eye(2))


# ---------------------------------------------------------------------------
# spre / spost / sprepost
# ---------------------------------------------------------------------------

def test_spre_semantics():
    A = sigmax()
    rho = _rho()
    lhs = so.spre(A) * _vec(rho)
    rhs = _vec(A * rho)
    assert (lhs - rhs).norm() < 1e-12


def test_spost_semantics():
    A = sigmax()
    rho = _rho()
    lhs = so.spost(A) * _vec(rho)
    rhs = _vec(rho * A)
    assert (lhs - rhs).norm() < 1e-12


def test_sprepost_semantics():
    A, B = sigmax(), sigmay()
    rho = _rho()
    lhs = so.sprepost(A, B) * _vec(rho)
    rhs = _vec(A * rho * B)
    assert (lhs - rhs).norm() < 1e-12


def test_spre_spost_shapes_and_dims():
    A = sigmax()
    for S in (so.spre(A), so.spost(A)):
        assert S.shape == (4, 4)
        assert S.superrep == 'super'
        assert S.dims == [[[2], [2]], [[2], [2]]]


def test_spre_spost_errors():
    bad = so.operator_to_vector(sigmax())  # operator-ket, not oper
    with pytest.raises(TypeError):
        so.spre(bad)
    with pytest.raises(TypeError):
        so.spost(bad)
    with pytest.raises(TypeError):
        so.spre(so.spre(sigmax()))


def test_sprepost_rectangular_dims():
    A = Qobj(np.ones((2, 3)))
    B = Qobj(np.ones((3, 2)))
    S = so.sprepost(A, B)
    assert S.shape == (4, 9)
    assert S.dims == [[[2], [2]], [[3], [3]]]


def test_sprepost_qobjevo():
    A = QobjEvo(sigmax())
    B = sigmay()
    S = so.sprepost(A, B)
    assert isinstance(S, QobjEvo)
    rho = _rho()
    lhs = (S * _vec(rho))(0)
    rhs = _vec(sigmax() * rho * B)
    assert (lhs - rhs).norm() < 1e-12


def test_spre_qobjevo():
    A = QobjEvo(sigmax())
    S = so.spre(A)
    assert isinstance(S, QobjEvo)
    rho = _rho()
    assert (((S * _vec(rho))(0)) - _vec(sigmax() * rho)).norm() < 1e-12


# ---------------------------------------------------------------------------
# scommutator / santicommutator
# ---------------------------------------------------------------------------

def test_scommutator_semantics():
    A = sigmax()
    rho = _rho()
    lhs = so.scommutator(A) * _vec(rho)
    rhs = _vec(A * rho - rho * A)
    assert (lhs - rhs).norm() < 1e-12


def test_santicommutator_semantics():
    A = sigmax()
    rho = _rho()
    lhs = so.santicommutator(A) * _vec(rho)
    rhs = _vec(A * rho + rho * A)
    assert (lhs - rhs).norm() < 1e-12


def test_commutator_anticommutator_relation():
    A = sigmax()
    assert (so.scommutator(A) + so.santicommutator(A)
            - 2 * so.spre(A)).norm() < 1e-12
    assert (so.santicommutator(A) - so.scommutator(A)
            - 2 * so.spost(A)).norm() < 1e-12


# ---------------------------------------------------------------------------
# lindblad_dissipator
# ---------------------------------------------------------------------------

def test_lindblad_dissipator_single():
    a = destroy(2)
    rho = _rho()
    D = so.lindblad_dissipator(a)
    lhs = D * _vec(rho)
    rhs = _vec(a * rho * a.dag()
               - 0.5 * a.dag() * a * rho
               - 0.5 * rho * a.dag() * a)
    assert (lhs - rhs).norm() < 1e-12


def test_lindblad_dissipator_pair():
    a, b = destroy(2), sigmaz()
    rho = _rho()
    D = so.lindblad_dissipator(a, b)
    lhs = D * _vec(rho)
    rhs = _vec(a * rho * b.dag()
               - 0.5 * a.dag() * b * rho
               - 0.5 * rho * a.dag() * b)
    assert (lhs - rhs).norm() < 1e-12


def test_lindblad_dissipator_data_only():
    a = destroy(2)
    d = so.lindblad_dissipator(a, data_only=True)
    assert isinstance(d, _data.Data)
    assert d.shape == (4, 4)


def test_lindblad_dissipator_chi():
    a = destroy(2)
    rho = _rho()
    chi = 0.3
    D = so.lindblad_dissipator(a, chi=chi)
    lhs = D * _vec(rho)
    rhs = _vec(np.exp(1j * chi) * a * rho * a.dag()
               - 0.5 * a.dag() * a * rho
               - 0.5 * rho * a.dag() * a)
    assert (lhs - rhs).norm() < 1e-12


def test_lindblad_dissipator_qobjevo_data_only_error():
    a = QobjEvo(destroy(2))
    with pytest.raises(ValueError):
        so.lindblad_dissipator(a, data_only=True)


def test_lindblad_dissipator_qobjevo():
    a = QobjEvo(destroy(2))
    D = so.lindblad_dissipator(a)
    assert isinstance(D, QobjEvo)


# ---------------------------------------------------------------------------
# liouvillian
# ---------------------------------------------------------------------------

def test_liouvillian_basic():
    H = sigmaz()
    c = [destroy(2)]
    L = so.liouvillian(H, c)
    assert L.shape == (4, 4)
    assert L.superrep == 'super'
    assert L.dims == [[[2], [2]], [[2], [2]]]


def test_liouvillian_matches_manual():
    H = sigmaz()
    a = destroy(2)
    L = so.liouvillian(H, [a])
    manual = (-1j * (so.spre(H) - so.spost(H.dag()))
              + so.lindblad_dissipator(a))
    assert (L - manual).norm() < 1e-12


def test_liouvillian_no_hamiltonian():
    a = destroy(2)
    L = so.liouvillian(None, [a])
    assert (L - so.lindblad_dissipator(a)).norm() < 1e-12


def test_liouvillian_no_cops():
    H = sigmaz()
    L = so.liouvillian(H)
    manual = -1j * (so.spre(H) - so.spost(H.dag()))
    assert (L - manual).norm() < 1e-12


def test_liouvillian_single_cop_not_list():
    H = sigmaz()
    a = destroy(2)
    L1 = so.liouvillian(H, a)
    L2 = so.liouvillian(H, [a])
    assert (L1 - L2).norm() < 1e-12


def test_liouvillian_data_only():
    H = sigmaz()
    d = so.liouvillian(H, [destroy(2)], data_only=True)
    assert isinstance(d, _data.Data)
    assert d.shape == (4, 4)


def test_liouvillian_empty_raises():
    with pytest.raises(ValueError):
        so.liouvillian()


def test_liouvillian_chi_length_mismatch():
    with pytest.raises(ValueError):
        so.liouvillian(sigmaz(), [destroy(2)], chi=[0.1, 0.2])


def test_liouvillian_chi():
    H = sigmaz()
    a = destroy(2)
    chi = 0.4
    L = so.liouvillian(H, [a], chi=[chi])
    manual = (-1j * (so.spre(H) - so.spost(H.dag()))
              + so.lindblad_dissipator(a, chi=chi))
    assert (L - manual).norm() < 1e-12


def test_liouvillian_invalid_hamiltonian():
    bad = so.operator_to_vector(sigmaz())
    with pytest.raises(TypeError):
        so.liouvillian(bad, [destroy(2)])


def test_liouvillian_qobjevo():
    H = QobjEvo(sigmaz())
    L = so.liouvillian(H, [destroy(2)])
    assert isinstance(L, QobjEvo)


def test_liouvillian_qobjevo_data_only_error():
    H = QobjEvo(sigmaz())
    with pytest.raises(ValueError):
        so.liouvillian(H, [destroy(2)], data_only=True)


def test_liouvillian_qobjevo_cop_data_only_error():
    H = sigmaz()
    with pytest.raises(ValueError):
        so.liouvillian(H, [QobjEvo(destroy(2))], data_only=True)


def test_liouvillian_tensor():
    H = tensor(sigmaz(), sigmax())
    c = [tensor(destroy(2), qeye(2))]
    L = so.liouvillian(H, c)
    assert L.shape == (16, 16)


# ---------------------------------------------------------------------------
# reshuffle
# ---------------------------------------------------------------------------

def test_reshuffle_single_super():
    L = so.liouvillian(sigmaz(), [destroy(2)])
    r = so.reshuffle(L)
    assert r.shape == L.shape
    assert r.dims == [[[2], [2]], [[2], [2]]]


def test_reshuffle_operator_ket():
    v = so.operator_to_vector(sigmaz())
    r = so.reshuffle(v)
    assert r.shape == v.shape


def test_reshuffle_tensor_super():
    L = so.liouvillian(tensor(sigmaz(), sigmax()),
                       [tensor(destroy(2), qeye(2))])
    r = so.reshuffle(L)
    assert r.shape == L.shape
    assert r.dims == [[[2], [2], [2], [2]], [[2], [2], [2], [2]]]


def test_reshuffle_roundtrip():
    L = so.liouvillian(tensor(sigmaz(), sigmax()),
                       [tensor(destroy(2), qeye(2))])
    r = so.reshuffle(L)
    back = so.reshuffle(r)
    assert (back - L).norm() < 1e-12


def test_reshuffle_bad_type():
    with pytest.raises(TypeError):
        so.reshuffle(sigmaz())
    with pytest.raises(TypeError):
        so.reshuffle(so.operator_to_vector(sigmaz()).dag())


def test_reshuffle_preserves_action():
    L = so.liouvillian(tensor(sigmaz(), sigmax()),
                       [tensor(destroy(2), qeye(2))])
    r = so.reshuffle(L)
    assert r.shape == L.shape
