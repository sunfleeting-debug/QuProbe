# === Segment 0 ===
import numpy as np
import pytest
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo
from qutip.core import data as _data
from qutip.core.dimensions import Dimensions, SuperSpace, Space, Compound
from qutip.core import superoperator as so

def _sigmax():
    return Qobj([[0, 1], [1, 0]])

def _sigmaz():
    return Qobj([[1, 0], [0, -1]])

def _rand_dm():
    return Qobj([[0.5, 0.1], [0.1, 0.5]])

def _qobjevo(op):
    return QobjEvo([op])

def test_stack_columns_ndarray_order_f_s0_1():
    m = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = so.stack_columns(m)
    assert isinstance(out, np.ndarray)
    assert out.shape == (4, 1)
    assert np.array_equal(out.ravel(), np.array([1.0, 3.0, 2.0, 4.0]))

def test_stack_columns_data_layer_s0_2():
    m = _data.Dense([[1.0, 2.0], [3.0, 4.0]])
    out = so.stack_columns(m)
    assert isinstance(out, _data.Data)
    assert out.shape == (4, 1)

def test_stack_columns_type_error_s0_3():
    with pytest.raises(TypeError):
        so.stack_columns([[1, 2], [3, 4]])
    with pytest.raises(TypeError):
        so.stack_columns('not data')

def test_unstack_columns_ndarray_roundtrip_s0_4():
    m = np.arange(9.0).reshape(3, 3)
    stacked = so.stack_columns(m)
    out = so.unstack_columns(stacked, (3, 3))
    assert isinstance(out, np.ndarray)
    assert np.array_equal(out, m)

def test_unstack_columns_ndarray_default_shape_s0_5():
    m = np.arange(9.0).reshape(3, 3)
    stacked = so.stack_columns(m)
    out = so.unstack_columns(stacked)
    assert np.array_equal(out, m)

def test_unstack_columns_data_layer_s0_6():
    m = _data.Dense(np.arange(9.0).reshape(3, 3))
    stacked = so.stack_columns(m)
    out = so.unstack_columns(stacked, (3, 3))
    assert isinstance(out, _data.Data)
    assert out.shape == (3, 3)

def test_unstack_columns_type_error_non_data_s0_7():
    with pytest.raises(TypeError):
        so.unstack_columns([1, 2, 3])

def test_unstack_columns_type_error_multicolumn_ndarray_s0_8():
    with pytest.raises(TypeError):
        so.unstack_columns(np.zeros((4, 2)))

def test_unstack_columns_type_error_ndim_gt_2_s0_9():
    with pytest.raises(TypeError):
        so.unstack_columns(np.zeros((2, 2, 2)))

def test_unstack_columns_type_error_multicolumn_data_s0_10():
    m = _data.Dense(np.zeros((4, 2)))
    with pytest.raises(TypeError):
        so.unstack_columns(m)

def test_unstack_columns_value_error_non_square_s0_11():
    v = np.zeros((5, 1))
    with pytest.raises(ValueError):
        so.unstack_columns(v)

def test_unstack_columns_data_non_square_value_error_s0_12():
    v = _data.Dense(np.zeros((5, 1)))
    with pytest.raises(ValueError):
        so.unstack_columns(v)

def test_unstacked_index_roundtrip_s0_13():
    assert so.unstacked_index(3, 0) == (0, 0)
    assert so.unstacked_index(3, 1) == (1, 0)
    assert so.unstacked_index(3, 3) == (0, 1)
    assert so.unstacked_index(3, 8) == (2, 2)

def test_stacked_index_roundtrip_s0_14():
    assert so.stacked_index(3, 0, 0) == 0
    assert so.stacked_index(3, 1, 0) == 1
    assert so.stacked_index(3, 0, 1) == 3
    assert so.stacked_index(3, 2, 2) == 8

def test_index_helpers_inverse_s0_15():
    size = 4
    for i in range(size * size):
        r, c = so.unstacked_index(size, i)
        assert so.stacked_index(size, r, c) == i

def test_operator_to_vector_basic_s0_16():
    op = _sigmax()
    v = so.operator_to_vector(op)
    assert v.isoperket
    assert v.superrep == 'super'
    assert v.shape == (4, 1)

def test_operator_to_vector_rejects_super_s0_17():
    sup = so.spre(_sigmax())
    with pytest.raises(TypeError):
        so.operator_to_vector(sup)

def test_operator_to_vector_rejects_operket_s0_18():
    v = so.operator_to_vector(_sigmax())
    with pytest.raises(TypeError):
        so.operator_to_vector(v)

def test_operator_to_vector_rejects_operbra_s0_19():
    v = so.operator_to_vector(_sigmax()).dag()
    with pytest.raises(TypeError):
        so.operator_to_vector(v)

def test_operator_to_vector_type_error_non_qobj_s0_20():
    with pytest.raises(TypeError):
        so.operator_to_vector(np.eye(2))

def test_operator_to_vector_qobjevo_s0_21():
    op = _qobjevo(_sigmax())
    v = so.operator_to_vector(op)
    assert isinstance(v, QobjEvo)

def test_vector_to_operator_roundtrip_s0_22():
    op = _sigmax()
    v = so.operator_to_vector(op)
    back = so.vector_to_operator(v)
    assert back.isoper
    assert np.allclose(back.full(), op.full())

def test_vector_to_operator_rejects_non_operket_s0_23():
    with pytest.raises(TypeError):
        so.vector_to_operator(_sigmax())

def test_vector_to_operator_rejects_wrong_superrep_s0_24():
    op = _sigmax()
    v = so.operator_to_vector(op)
    v.superrep = 'choi'
    with pytest.raises(TypeError):
        so.vector_to_operator(v)

def test_vector_to_operator_type_error_non_qobj_s0_25():
    with pytest.raises(TypeError):
        so.vector_to_operator(np.eye(2))

def test_spost_basic_s0_26():
    A = _sigmax()
    out = so.spost(A)
    assert out.type == 'super'
    assert out.superrep == 'super'

def test_spost_type_error_s0_27():
    with pytest.raises(TypeError):
        so.spost(so.spre(_sigmax()))

def test_spre_basic_s0_28():
    A = _sigmax()
    out = so.spre(A)
    assert out.type == 'super'
    assert out.superrep == 'super'

def test_spre_type_error_s0_29():
    with pytest.raises(TypeError):
        so.spre(so.spre(_sigmax()))

def test_spre_spost_consistency_s0_30():
    A = _sigmax()
    X = _rand_dm()
    lhs = so.spre(A) * so.operator_to_vector(X)
    rhs = so.operator_to_vector(A * X)
    assert np.allclose(lhs.full(), rhs.full())
    lhs = so.spost(A) * so.operator_to_vector(X)
    rhs = so.operator_to_vector(X * A)
    assert np.allclose(lhs.full(), rhs.full())

def test_sprepost_qobj_s0_31():
    A = _sigmax()
    B = _sigmaz()
    out = so.sprepost(A, B)
    assert out.type == 'super'
    assert out.superrep == 'super'

def test_sprepost_equals_spre_spost_s0_32():
    A = _sigmax()
    B = _sigmaz()
    out = so.sprepost(A, B)
    ref = so.spre(A) * so.spost(B)
    assert np.allclose(out.full(), ref.full())

def test_sprepost_qobjevo_branch_s0_33():
    A = _qobjevo(_sigmax())
    B = _sigmaz()
    out = so.sprepost(A, B)
    assert isinstance(out, QobjEvo)

def test_sprepost_qobjevo_both_s0_34():
    A = _qobjevo(_sigmax())
    B = _qobjevo(_sigmaz())
    out = so.sprepost(A, B)
    assert isinstance(out, QobjEvo)

def test_scommutator_definition_s0_35():
    A = _sigmax()
    out = so.scommutator(A)
    ref = so.spre(A) - so.spost(A)
    assert np.allclose(out.full(), ref.full())

def test_santicommutator_definition_s0_36():
    A = _sigmax()
    out = so.santicommutator(A)
    ref = so.spre(A) + so.spost(A)
    assert np.allclose(out.full(), ref.full())

def test_scommutator_qobjevo_s0_37():
    A = _qobjevo(_sigmax())
    out = so.scommutator(A)
    assert isinstance(out, QobjEvo)

def test_santicommutator_qobjevo_s0_38():
    A = _qobjevo(_sigmax())
    out = so.santicommutator(A)
    assert isinstance(out, QobjEvo)

def test_scommutator_type_error_s0_39():
    with pytest.raises(TypeError):
        so.scommutator(np.eye(2))

def test_lindblad_dissipator_b_none_s0_40():
    a = _sigmax()
    out = so.lindblad_dissipator(a)
    ref = so.lindblad_dissipator(a, a)
    assert np.allclose(out.full(), ref.full())

def test_lindblad_dissipator_data_only_s0_41():
    a = _sigmax()
    out = so.lindblad_dissipator(a, data_only=True)
    assert isinstance(out, _data.Data)

def test_lindblad_dissipator_data_only_qobjevo_error_s0_42():
    a = _qobjevo(_sigmax())
    with pytest.raises(ValueError):
        so.lindblad_dissipator(a, data_only=True)

def test_lindblad_dissipator_data_only_qobjevo_b_error_s0_43():
    a = _sigmax()
    b = _qobjevo(_sigmaz())
    with pytest.raises(ValueError):
        so.lindblad_dissipator(a, b, data_only=True)

def test_lindblad_dissipator_chi_falsy_branch_s0_44():
    a = _sigmax()
    out_none = so.lindblad_dissipator(a, chi=None)
    out_zero = so.lindblad_dissipator(a, chi=0.0)
    assert np.allclose(out_none.full(), out_zero.full())

def test_lindblad_dissipator_chi_nonzero_s0_45():
    a = _sigmax()
    chi = 0.3
    out = so.lindblad_dissipator(a, chi=chi)
    ref = so.spre(a) * so.spost(a.dag()) * np.exp(1j * chi) - 0.5 * so.santicommutator(a.dag() * a)
    assert np.allclose(out.full(), ref.full())

def test_lindblad_dissipator_qobjevo_compress_s0_46():
    a = _qobjevo(_sigmax())
    out = so.lindblad_dissipator(a)
    assert isinstance(out, QobjEvo)

def test_lindblad_dissipator_definition_s0_47():
    a = _sigmax()
    out = so.lindblad_dissipator(a)
    ref = so.spre(a) * so.spost(a.dag()) - 0.5 * so.santicommutator(a.dag() * a)
    assert np.allclose(out.full(), ref.full())

def test_liouvillian_basic_s0_48():
    H = _sigmax()
    L = so.liouvillian(H)
    assert L.type == 'super'
    assert L.superrep == 'super'

def test_liouvillian_data_only_s0_49():
    H = _sigmax()
    L = so.liouvillian(H, [], data_only=True)
    assert isinstance(L, _data.Data)

def test_liouvillian_data_only_qobjevo_H_error_s0_50():
    H = _qobjevo(_sigmax())
    with pytest.raises(ValueError):
        so.liouvillian(H, [], data_only=True)

def test_liouvillian_data_only_qobjevo_cops_error_s0_51():
    H = _sigmax()
    c_ops = [_qobjevo(_sigmaz())]
    with pytest.raises(ValueError):
        so.liouvillian(H, c_ops, data_only=True)

def test_liouvillian_none_H_none_cops_error_s0_52():
    with pytest.raises(ValueError):
        so.liouvillian()

def test_liouvillian_none_H_empty_cops_error_s0_53():
    with pytest.raises(ValueError):
        so.liouvillian(None, [])

def test_liouvillian_none_H_with_cops_s0_54():
    c_ops = [_sigmax()]
    L = so.liouvillian(None, c_ops)
    ref = so.lindblad_dissipator(_sigmax())
    assert np.allclose(L.full(), ref.full())

def test_liouvillian_single_qobj_cops_normalized_s0_55():
    H = _sigmax()
    L1 = so.liouvillian(H, _sigmaz())
    L2 = so.liouvillian(H, [_sigmaz()])
    assert np.allclose(L1.full(), L2.full())

def test_liouvillian_single_qobjevo_cops_normalized_s0_56():
    H = _sigmax()
    L1 = so.liouvillian(H, _qobjevo(_sigmaz()))
    L2 = so.liouvillian(H, [_qobjevo(_sigmaz())])
    assert isinstance(L1, QobjEvo)
    assert isinstance(L2, QobjEvo)

def test_liouvillian_chi_length_mismatch_s0_57():
    H = _sigmax()
    c_ops = [_sigmaz(), _sigmax()]
    with pytest.raises(ValueError):
        so.liouvillian(H, c_ops, chi=[0.1])

def test_liouvillian_chi_matching_length_s0_58():
    H = _sigmax()
    c_ops = [_sigmaz()]
    L = so.liouvillian(H, c_ops, chi=[0.2])
    ref = -1j * (so.spre(H) - so.spost(H.dag())) + so.lindblad_dissipator(_sigmaz(), chi=0.2)
    assert np.allclose(L.full(), ref.full())

def test_liouvillian_invalid_H_type_s0_59():
    H = so.spre(_sigmax())
    with pytest.raises(TypeError):
        so.liouvillian(H)

def test_liouvillian_qobjevo_path_s0_60():
    H = _qobjevo(_sigmax())
    L = so.liouvillian(H)
    assert isinstance(L, QobjEvo)

def test_liouvillian_qobjevo_cops_path_s0_61():
    H = _sigmax()
    c_ops = [_qobjevo(_sigmaz())]
    L = so.liouvillian(H, c_ops)
    assert isinstance(L, QobjEvo)

def test_liouvillian_definition_matches_manual_s0_62():
    H = _sigmax()
    c = _sigmaz()
    L = so.liouvillian(H, [c])
    ref = -1j * (so.spre(H) - so.spost(H.dag())) + so.lindblad_dissipator(c)
    assert np.allclose(L.full(), ref.full())

def test_liouvillian_data_only_matches_qobj_s0_63():
    H = _sigmax()
    c_ops = [_sigmaz()]
    L = so.liouvillian(H, c_ops)
    Ld = so.liouvillian(H, c_ops, data_only=True)
    assert np.allclose(Qobj(Ld).full(), L.full())

def test_reshuffle_type_error_s0_64():
    with pytest.raises(TypeError):
        so.reshuffle(_sigmax())

def test_reshuffle_operator_ket_s0_65():
    v = so.operator_to_vector(_sigmax())
    out = so.reshuffle(v)
    assert isinstance(out, Qobj)

def test_reshuffle_super_simple_s0_66():
    sup = so.spre(_sigmax())
    out = so.reshuffle(sup)
    assert isinstance(out, Qobj)

def test_reshuffle_roundtrip_simple_s0_67():
    sup = so.spre(_sigmax())
    out = so.reshuffle(sup)
    back = so.reshuffle(out)
    assert np.allclose(back.full(), sup.full())

def test_reshuffle_operator_ket_roundtrip_s0_68():
    v = so.operator_to_vector(_sigmax())
    out = so.reshuffle(v)
    back = so.reshuffle(out)
    assert np.allclose(back.full(), v.full())

def test_reshuffle_tensor_super_s0_69():
    A = Qobj(np.eye(2), dims=[[2], [2]])
    B = Qobj(np.eye(3), dims=[[3], [3]])
    sup = so.spre(A) & so.spre(B)
    out = so.reshuffle(sup)
    assert isinstance(out, Qobj)

def test_reshuffle_tensor_operket_s0_70():
    A = Qobj(np.eye(2), dims=[[2], [2]])
    B = Qobj(np.eye(3), dims=[[3], [3]])
    op = A & B
    v = so.operator_to_vector(op)
    out = so.reshuffle(v)
    assert isinstance(out, Qobj)

def test_map_over_compound_type_error_s0_71():

    @so._map_over_compound_operators
    def f(q):
        return q
    with pytest.raises(TypeError):
        f(123)

def test_map_over_compound_qobjevo_dispatch_s0_72():

    @so._map_over_compound_operators
    def f(q):
        return q
    qe = _qobjevo(_sigmax())
    out = f(qe)
    assert isinstance(out, QobjEvo)

def test_map_over_compound_qobj_dispatch_s0_73():

    @so._map_over_compound_operators
    def f(q):
        return q
    q = _sigmax()
    out = f(q)
    assert isinstance(out, Qobj)
    assert out is q
