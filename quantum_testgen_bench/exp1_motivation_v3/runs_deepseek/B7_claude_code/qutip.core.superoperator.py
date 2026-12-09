import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, tensor, basis
from qutip.core import data as _data
from qutip.core import superoperator as so


@pytest.fixture
def sx():
    return sigmax()


@pytest.fixture
def sz():
    return sigmaz()


def rand_herm(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    a = a + a.conj().T
    return Qobj(a)


class TestStackColumns:
    def test_numpy_roundtrip(self):
        m = np.arange(6).reshape(2, 3)
        v = so.stack_columns(m)
        assert v.shape == (6, 1)
        np.testing.assert_array_equal(v.ravel(), m.ravel(order="F"))
        back = so.unstack_columns(v, (2, 3))
        np.testing.assert_array_equal(back, m)

    def test_data_roundtrip(self):
        m = _data.create(np.arange(4).reshape(2, 2).astype(complex))
        v = so.stack_columns(m)
        assert v.shape == (4, 1)
        back = so.unstack_columns(v, (2, 2))
        np.testing.assert_allclose(back.to_array(), np.arange(4).reshape(2, 2))

    def test_unstack_square_inference(self):
        m = np.arange(9).reshape(3, 3)
        v = so.stack_columns(m)
        back = so.unstack_columns(v)
        np.testing.assert_array_equal(back, m)

    def test_unstack_not_square_no_shape(self):
        v = np.arange(3)[:, None]
        with pytest.raises(ValueError):
            so.unstack_columns(v)

    def test_stack_wrong_type(self):
        with pytest.raises(TypeError):
            so.stack_columns([[1, 2], [3, 4]])

    def test_unstack_wrong_type(self):
        with pytest.raises(TypeError):
            so.unstack_columns([[1, 2], [3, 4]])

    def test_unstack_not_single_column_ndarray(self):
        with pytest.raises(TypeError):
            so.unstack_columns(np.arange(4).reshape(2, 2))

    def test_unstack_not_single_column_ndarray_3d(self):
        with pytest.raises(TypeError):
            so.unstack_columns(np.zeros((2, 1, 1)))

    def test_unstack_not_single_column_data(self):
        d = _data.create(np.arange(4).reshape(2, 2).astype(complex))
        with pytest.raises(TypeError):
            so.unstack_columns(d)

    def test_stack_returns_2d(self):
        m = np.arange(4).reshape(2, 2)
        v = so.stack_columns(m)
        assert v.ndim == 2


class TestIndexHelpers:
    def test_stacked_index(self):
        assert so.stacked_index(3, 1, 2) == 1 + 3 * 2

    def test_unstacked_index(self):
        assert so.unstacked_index(3, 7) == (1, 2)

    @pytest.mark.parametrize("size", [1, 2, 3, 5])
    def test_index_roundtrip(self, size):
        for row in range(size):
            for col in range(size):
                idx = so.stacked_index(size, row, col)
                assert so.unstacked_index(size, idx) == (row, col)


class TestVectorConversion:
    def test_operator_to_vector(self, sx):
        v = so.operator_to_vector(sx)
        assert v.type == "operator-ket"
        np.testing.assert_array_equal(v.full().ravel(),
                                      sx.full().ravel(order="F"))

    def test_roundtrip(self, sx):
        v = so.operator_to_vector(sx)
        op = so.vector_to_operator(v)
        assert op == sx
        assert op.type == "oper"

    def test_operator_to_vector_rejects_super(self, sx):
        with pytest.raises(TypeError):
            so.operator_to_vector(so.spre(sx))

    def test_vector_to_operator_rejects_non_operket(self, sx):
        with pytest.raises(TypeError):
            so.vector_to_operator(sx)

    def test_operator_to_vector_non_qobj(self):
        with pytest.raises(TypeError):
            so.operator_to_vector(np.eye(2))

    def test_vector_to_operator_non_qobj(self):
        with pytest.raises(TypeError):
            so.vector_to_operator(np.eye(2))

    def test_operator_to_vector_non_square(self):
        op = Qobj(np.ones((2, 3)), dims=[[2], [3]])
        v = so.operator_to_vector(op)
        assert v.shape == (6, 1)
        assert v.dims == [[[2], [3]], [1]]

    def test_vector_to_operator_roundtrip_non_square(self):
        op = Qobj(np.arange(6).reshape(2, 3), dims=[[2], [3]])
        v = so.operator_to_vector(op)
        assert so.vector_to_operator(v) == op


class TestSuperOperators:
    def test_spre(self, sx):
        s = so.spre(sx)
        assert s.type == "super"
        np.testing.assert_allclose(s.full(), np.kron(np.eye(2), sx.full()))

    def test_spost(self, sx):
        s = so.spost(sx)
        np.testing.assert_allclose(s.full(), np.kron(sx.full().T, np.eye(2)))

    def test_spre_requires_oper(self):
        with pytest.raises(TypeError):
            so.spre(so.spre(sigmax()))

    def test_spost_requires_oper(self):
        with pytest.raises(TypeError):
            so.spost(so.spre(sigmax()))

    def test_sprepost(self, sx, sz):
        s = so.sprepost(sx, sz)
        expected = np.kron(sz.full().T, sx.full())
        np.testing.assert_allclose(s.full(), expected)

    def test_sprepost_action(self, sx, sz):
        rho = rand_herm(2, 3)
        s = so.sprepost(sx, sz)
        vec = so.stack_columns(rho.data)
        out = so.unstack_columns(s.data @ vec, (2, 2))
        np.testing.assert_allclose(out.to_array(),
                                   sx.full() @ rho.full() @ sz.full())

    def test_scommutator(self, sx):
        s = so.scommutator(sx)
        np.testing.assert_allclose(s.full(),
                                   so.spre(sx).full() - so.spost(sx).full())

    def test_santicommutator(self, sx):
        s = so.santicommutator(sx)
        np.testing.assert_allclose(s.full(),
                                   so.spre(sx).full() + so.spost(sx).full())

    def test_commutator_action(self, sx):
        rho = rand_herm(2, 4)
        s = so.scommutator(sx)
        out = so.unstack_columns(s.data @ so.stack_columns(rho.data), (2, 2))
        np.testing.assert_allclose(
            out.to_array(),
            sx.full() @ rho.full() - rho.full() @ sx.full())

    def test_anticommutator_action(self, sx):
        rho = rand_herm(2, 6)
        s = so.santicommutator(sx)
        out = so.unstack_columns(s.data @ so.stack_columns(rho.data), (2, 2))
        np.testing.assert_allclose(
            out.to_array(),
            sx.full() @ rho.full() + rho.full() @ sx.full())

    def test_non_qobj_typeerror(self):
        with pytest.raises(TypeError):
            so.scommutator(np.eye(2))

    def test_spre_ndarray_typeerror(self):
        with pytest.raises(TypeError):
            so.spost(np.eye(2))

    def test_spre_dims(self, sx):
        assert so.spre(sx).dims == [sx.dims, sx.dims]

    def test_sprepreserve_isherm(self):
        s = so.spre(sigmax())
        assert s.isherm

    def test_sprepost_isherm(self):
        s = so.sprepost(sigmax(), sigmaz())
        assert s.isherm

    def test_sprepost_compound_dims(self):
        A = tensor(sigmax(), qeye(2))
        B = tensor(sigmaz(), qeye(2))
        sp = so.sprepost(A, B)
        assert sp.dims == [A.dims, B.dims]

    def test_sprepost_rectangular(self):
        A = Qobj(np.ones((3, 2)), dims=[[3], [2]])
        B = Qobj(np.ones((2, 3)), dims=[[2], [3]])
        sp = so.sprepost(A, B)
        assert sp.shape == (9, 4)
        assert sp.dims == [[[3], [3]], [[2], [2]]]


class TestLindbladDissipator:
    def test_default_b_is_a(self):
        a = destroy(3)
        d1 = so.lindblad_dissipator(a)
        d2 = so.lindblad_dissipator(a, a)
        assert d1 == d2

    def test_action_on_density_matrix(self):
        a = destroy(3)
        rho = rand_herm(3, 5)
        D = so.lindblad_dissipator(a)
        vec = so.stack_columns(rho.data)
        out = so.unstack_columns(D.data @ vec, (3, 3))
        expected = (a * rho * a.dag()
                    - 0.5 * (a.dag() * a * rho + rho * a.dag() * a))
        np.testing.assert_allclose(out.to_array(), expected.full())

    def test_data_only(self):
        a = destroy(3)
        d = so.lindblad_dissipator(a, data_only=True)
        assert isinstance(d, _data.Data)
        np.testing.assert_allclose(d.to_array(),
                                   so.lindblad_dissipator(a).full())

    def test_chi(self):
        a = destroy(3)
        d0 = so.lindblad_dissipator(a)
        dc = so.lindblad_dissipator(a, chi=np.pi / 2)
        diff = dc.full() - d0.full()
        term = so.spre(a).full() @ so.spost(a.dag()).full()
        np.testing.assert_allclose(diff,
                                   (np.exp(1j * np.pi / 2) - 1) * term)

    def test_shape(self):
        a = destroy(3)
        d = so.lindblad_dissipator(a, 0.5 * a)
        assert d.shape == (9, 9)


class TestLiouvillian:
    def test_no_input_error(self):
        with pytest.raises(ValueError):
            so.liouvillian()

    def test_lindblad_only(self):
        a = destroy(3)
        L = so.liouvillian(None, [a])
        expected = so.lindblad_dissipator(a)
        assert L == expected

    def test_hamiltonian_only(self):
        H = rand_herm(2, 1)
        L = so.liouvillian(H)
        expected = -1j * (so.spre(H) - so.spost(H.dag()))
        np.testing.assert_allclose(L.full(), expected.full())

    def test_hamiltonian_and_ops(self):
        H = sigmaz()
        a = sigmax()
        L = so.liouvillian(H, [a])
        expected = (-1j * (so.spre(H) - so.spost(H.dag()))
                    + so.lindblad_dissipator(a))
        np.testing.assert_allclose(L.full(), expected.full())

    def test_invalid_hamiltonian_type(self):
        with pytest.raises(TypeError):
            so.liouvillian(so.spre(sigmaz()))

    def test_chi_length_mismatch(self):
        with pytest.raises(ValueError):
            so.liouvillian(sigmaz(), [sigmax()], chi=[0.1, 0.2])

    def test_data_only(self):
        H = sigmaz()
        a = sigmax()
        d = so.liouvillian(H, [a], data_only=True)
        assert isinstance(d, _data.Data)
        np.testing.assert_allclose(d.to_array(),
                                   so.liouvillian(H, [a]).full())

    def test_single_c_op_not_list(self):
        a = destroy(3)
        L = so.liouvillian(None, a)
        assert L == so.lindblad_dissipator(a)

    def test_chi_affects_result(self):
        a = destroy(3)
        L0 = so.liouvillian(None, [a])
        L1 = so.liouvillian(None, [a], chi=[0.3])
        assert not np.allclose(L0.full(), L1.full())

    def test_result_dims(self):
        H = tensor(sigmaz(), qeye(2))
        L = so.liouvillian(H)
        assert L.type == "super"
        assert L.dims == [H.dims, H.dims]

    def test_chi_list_of_zeros_matches_default(self):
        a = destroy(3)
        L0 = so.liouvillian(None, [a])
        L1 = so.liouvillian(None, [a], chi=[0])
        np.testing.assert_allclose(L0.full(), L1.full())

    def test_c_ops_tuple(self):
        a = destroy(3)
        L = so.liouvillian(None, (a,))
        assert L == so.lindblad_dissipator(a)

    def test_empty_chi_list(self):
        a = destroy(3)
        L = so.liouvillian(None, [a], chi=[])
        np.testing.assert_allclose(L.full(),
                                   so.lindblad_dissipator(a).full())

    def test_no_hamiltonian_no_cops_data_only(self):
        with pytest.raises(Exception):
            so.liouvillian(None, None, data_only=True)

    def test_hamiltonian_only_data_only_raises(self):
        # data_only path with c_ops=None hits iteration guard
        with pytest.raises(TypeError):
            so.liouvillian(sigmaz(), None, data_only=True)


class TestQobjEvo:
    def test_spre_evo(self, sx):
        evo = qutip.QobjEvo(sx)
        s = so.spre(evo)
        assert isinstance(s, qutip.QobjEvo)

    def test_spost_evo(self, sx):
        evo = qutip.QobjEvo(sx)
        assert isinstance(so.spost(evo), qutip.QobjEvo)

    def test_scommutator_evo(self, sx):
        evo = qutip.QobjEvo(sx)
        assert isinstance(so.scommutator(evo), qutip.QobjEvo)

    def test_santicommutator_evo(self, sx):
        evo = qutip.QobjEvo(sx)
        assert isinstance(so.santicommutator(evo), qutip.QobjEvo)

    def test_sprepost_evo(self, sx, sz):
        evo = qutip.QobjEvo(sx)
        assert isinstance(so.sprepost(evo, sz), qutip.QobjEvo)

    def test_operator_to_vector_evo(self, sx):
        evo = qutip.QobjEvo(sx)
        v = so.operator_to_vector(evo)
        assert isinstance(v, qutip.QobjEvo)

    def test_vector_to_operator_evo(self, sx):
        evo = qutip.QobjEvo(sx)
        v = so.operator_to_vector(evo)
        op = so.vector_to_operator(v)
        assert isinstance(op, qutip.QobjEvo)

    def test_liouvillian_evo_data_only_error(self):
        evo = qutip.QobjEvo(sigmaz())
        with pytest.raises(ValueError):
            so.liouvillian(evo, data_only=True)

    def test_liouvillian_evo_c_ops_data_only_error(self):
        evo = qutip.QobjEvo(sigmax())
        with pytest.raises(ValueError):
            so.liouvillian(sigmaz(), [evo], data_only=True)

    def test_lindblad_evo_data_only_error(self):
        evo = qutip.QobjEvo(destroy(3))
        with pytest.raises(ValueError):
            so.lindblad_dissipator(evo, data_only=True)

    def test_lindblad_evo_b_data_only_error(self):
        evo = qutip.QobjEvo(destroy(3))
        with pytest.raises(ValueError):
            so.lindblad_dissipator(destroy(3), evo, data_only=True)

    def test_liouvillian_evo(self):
        evo = qutip.QobjEvo(sigmaz())
        L = so.liouvillian(evo)
        assert isinstance(L, qutip.QobjEvo)

    def test_liouvillian_none_h_evo_cops(self):
        evo = qutip.QobjEvo(sigmaz())
        L = so.liouvillian(None, [evo])
        assert isinstance(L, qutip.QobjEvo)

    def test_liouvillian_mixed(self):
        evo = qutip.QobjEvo(sigmaz())
        L = so.liouvillian(sigmaz(), [evo])
        assert isinstance(L, qutip.QobjEvo)
