# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, tensor, destroy
from qutip.core import superoperator as so
from qutip.core import data as _data

def _random_oper(dims=2, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dims, dims)) + 1j * rng.standard_normal((dims, dims))
    return Qobj(m, dims=[[dims], [dims]])

def test_stack_columns_numpy_roundtrip_s0_1_s0_1():
    m = np.arange(9).reshape(3, 3)
    stacked = so.stack_columns(m)
    assert stacked.shape == (9, 1)
    assert np.array_equal(stacked.ravel(), m.ravel(order='F'))
    unstacked = so.unstack_columns(stacked, (3, 3))
    assert np.array_equal(unstacked, m)

def test_stack_columns_data_layer_roundtrip_s0_2_s0_2():
    m = np.arange(9).reshape(3, 3).astype(complex)
    data = _data.Dense(m)
    stacked = so.stack_columns(data)
    assert stacked.shape == (9, 1)
    unstacked = so.unstack_columns(stacked, (3, 3))
    assert np.allclose(unstacked.to_array(), m)

def test_stack_columns_rejects_bad_type_s0_3_s0_3():
    with pytest.raises(TypeError):
        so.stack_columns([[1, 2], [3, 4]])

def test_unstack_columns_rejects_bad_type_s0_4_s0_4():
    with pytest.raises(TypeError):
        so.unstack_columns([[1, 2], [3, 4]])

def test_unstack_columns_rejects_non_column_s0_5_s0_5():
    m = np.arange(9).reshape(3, 3)
    with pytest.raises(TypeError):
        so.unstack_columns(m)

def test_unstack_columns_infers_square_shape_s0_6_s0_6():
    v = np.arange(9).reshape(9, 1)
    out = so.unstack_columns(v)
    assert out.shape == (3, 3)

def test_unstack_columns_non_square_raises_s0_7_s0_7():
    v = np.arange(8).reshape(8, 1)
    with pytest.raises(ValueError):
        so.unstack_columns(v)

def test_stacked_unstacked_index_roundtrip_s0_8_s0_8():
    size = 4
    for row in range(size):
        for col in range(size):
            idx = so.stacked_index(size, row, col)
            assert so.unstacked_index(size, idx) == (row, col)

def test_operator_to_vector_basic_s0_9_s0_9():
    op = sigmax()
    vec = so.operator_to_vector(op)
    assert vec.isoperket
    assert vec.shape == (4, 1)
    assert np.allclose(vec.full().ravel(), op.full().ravel(order='F'))

def test_operator_to_vector_rejects_super_s0_10_s0_10():
    op = so.spre(sigmax())
    with pytest.raises(TypeError):
        so.operator_to_vector(op)

def test_vector_to_operator_roundtrip_s0_11_s0_11():
    op = _random_oper(3, seed=1)
    vec = so.operator_to_vector(op)
    back = so.vector_to_operator(vec)
    assert np.allclose(back.full(), op.full())

def test_vector_to_operator_rejects_non_operket_s0_12_s0_12():
    with pytest.raises(TypeError):
        so.vector_to_operator(sigmax())

def test_spre_matches_kron_identity_s0_13_s0_13():
    A = _random_oper(3, seed=2)
    S = so.spre(A)
    assert S.issuper
    expected = np.kron(np.eye(3), A.full())
    assert np.allclose(S.full(), expected)

def test_spost_matches_kron_transpose_s0_14_s0_14():
    A = _random_oper(3, seed=3)
    S = so.spost(A)
    assert S.issuper
    expected = np.kron(A.full().T, np.eye(3))
    assert np.allclose(S.full(), expected)

def test_spre_rejects_non_operator_s0_15_s0_15():
    ket = Qobj(np.array([[1], [0]]), dims=[[2], [1]])
    with pytest.raises(TypeError):
        so.spre(ket)

def test_spost_rejects_non_operator_s0_16_s0_16():
    ket = Qobj(np.array([[1], [0]]), dims=[[2], [1]])
    with pytest.raises(TypeError):
        so.spost(ket)

def test_sprepost_matches_kron_transpose_s0_17_s0_17():
    A = _random_oper(2, seed=4)
    B = _random_oper(2, seed=5)
    S = so.sprepost(A, B)
    expected = np.kron(B.full().T, A.full())
    assert np.allclose(S.full(), expected)

def test_sprepost_application_matches_operator_s0_18_s0_18():
    A = _random_oper(3, seed=6)
    B = _random_oper(3, seed=7)
    X = _random_oper(3, seed=8)
    S = so.sprepost(A, B)
    vec = so.operator_to_vector(X)
    result = so.vector_to_operator(S * vec)
    assert np.allclose(result.full(), A.full() @ X.full() @ B.full())

def test_scommutator_matches_spre_minus_spost_s0_19_s0_19():
    A = _random_oper(3, seed=9)
    C = so.scommutator(A)
    expected = so.spre(A).full() - so.spost(A).full()
    assert np.allclose(C.full(), expected)

def test_santicommutator_matches_spre_plus_spost_s0_20_s0_20():
    A = _random_oper(3, seed=10)
    C = so.santicommutator(A)
    expected = so.spre(A).full() + so.spost(A).full()
    assert np.allclose(C.full(), expected)

def test_scommutator_application_s0_21_s0_21():
    A = _random_oper(2, seed=11)
    X = _random_oper(2, seed=12)
    C = so.scommutator(A)
    vec = so.operator_to_vector(X)
    result = so.vector_to_operator(C * vec)
    assert np.allclose(result.full(), A.full() @ X.full() - X.full() @ A.full())

def test_lindblad_dissipator_default_b_equals_a_s0_22_s0_22():
    a = destroy(3)
    D1 = so.lindblad_dissipator(a)
    D2 = so.lindblad_dissipator(a, a)
    assert np.allclose(D1.full(), D2.full())

def test_lindblad_dissipator_application_s0_23_s0_23():
    a = destroy(3)
    rho = Qobj(np.diag([0.2, 0.3, 0.5]), dims=[[3], [3]])
    D = so.lindblad_dissipator(a)
    vec = so.operator_to_vector(rho)
    result = so.vector_to_operator(D * vec)
    ad_a = a.dag() * a
    expected = a.full() @ rho.full() @ a.dag().full() - 0.5 * (ad_a.full() @ rho.full() + rho.full() @ ad_a.full())
    assert np.allclose(result.full(), expected)

def test_lindblad_dissipator_data_only_s0_24_s0_24():
    a = destroy(3)
    D = so.lindblad_dissipator(a, data_only=True)
    assert isinstance(D, _data.Data)

def test_lindblad_dissipator_chi_phase_s0_25_s0_25():
    a = destroy(3)
    D0 = so.lindblad_dissipator(a, chi=0.0)
    D1 = so.lindblad_dissipator(a, chi=np.pi / 2)
    assert not np.allclose(D0.full(), D1.full())

def test_liouvillian_hamiltonian_only_s0_26_s0_26():
    H = sigmaz()
    L = so.liouvillian(H)
    assert L.issuper
    expected = -1j * (so.spre(H).full() - so.spost(H).full())
    assert np.allclose(L.full(), expected)

def test_liouvillian_with_collapse_ops_s0_27_s0_27():
    H = sigmaz()
    c = sigmax()
    L = so.liouvillian(H, [c])
    expected = -1j * (so.spre(H).full() - so.spost(H).full()) + so.lindblad_dissipator(c).full()
    assert np.allclose(L.full(), expected)

def test_liouvillian_c_ops_only_s0_28_s0_28():
    c = sigmax()
    L = so.liouvillian(None, [c])
    expected = so.lindblad_dissipator(c).full()
    assert np.allclose(L.full(), expected)

def test_liouvillian_single_c_op_not_list_s0_29_s0_29():
    H = sigmaz()
    c = sigmax()
    L1 = so.liouvillian(H, c)
    L2 = so.liouvillian(H, [c])
    assert np.allclose(L1.full(), L2.full())

def test_liouvillian_no_input_raises_s0_30_s0_30():
    with pytest.raises(ValueError):
        so.liouvillian()

def test_liouvillian_invalid_hamiltonian_type_s0_31_s0_31():
    ket = Qobj(np.array([[1], [0]]), dims=[[2], [1]])
    with pytest.raises(TypeError):
        so.liouvillian(ket)

def test_liouvillian_chi_length_mismatch_s0_32_s0_32():
    H = sigmaz()
    c = sigmax()
    with pytest.raises(ValueError):
        so.liouvillian(H, [c], chi=[0.0, 0.0])

def test_liouvillian_data_only_s0_33_s0_33():
    H = sigmaz()
    L = so.liouvillian(H, c_ops=[], data_only=True)
    assert isinstance(L, _data.Data)

def test_liouvillian_chi_phase_effect_s0_34_s0_34():
    H = sigmaz()
    c = sigmax()
    L0 = so.liouvillian(H, [c], chi=[0.0])
    L1 = so.liouvillian(H, [c], chi=[np.pi / 2])
    assert not np.allclose(L0.full(), L1.full())

def test_reshuffle_identity_on_single_space_super_s0_35_s0_35():
    S = so.spre(sigmax())
    out = so.reshuffle(S)
    assert out.type == 'super'
    assert np.allclose(out.full(), S.full())

def test_reshuffle_rejects_non_super_s0_36_s0_36():
    with pytest.raises(TypeError):
        so.reshuffle(sigmax())

def test_reshuffle_tensor_super_roundtrip_s0_37_s0_37():
    A = tensor(sigmax(), sigmay())
    S = so.spre(A)
    reshuffled = so.reshuffle(S)
    assert reshuffled.type == 'super'
    back = so.reshuffle(reshuffled)
    assert np.allclose(back.full(), S.full())

def test_reshuffle_operator_ket_s0_38_s0_38():
    A = tensor(sigmax(), sigmay())
    vec = so.operator_to_vector(A)
    out = so.reshuffle(vec)
    assert out.type in ('super', 'operator-ket')
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.qobj import Qobj
from qutip.core.dimensions import Compound, Dimensions, Field, SuperSpace, Space
from qutip.core.superoperator import liouvillian, lindblad_dissipator, operator_to_vector, vector_to_operator, stack_columns, unstack_columns, stacked_index, unstacked_index, spost, spre, sprepost, reshuffle, scommutator, santicommutator

def _sigmaz():
    return Qobj([[1, 0], [0, -1]])

def _sigmax():
    return Qobj([[0, 1], [1, 0]])

def _destroy():
    return Qobj([[0, 1], [0, 0]])

def test_liouvillian_no_h_and_no_c_ops_raises_s1_1_s0_39():
    with pytest.raises(ValueError):
        liouvillian()

def test_liouvillian_chi_length_mismatch_raises_s1_2_s0_40():
    H = _sigmaz()
    c_ops = [_destroy(), _destroy()]
    with pytest.raises(ValueError):
        liouvillian(H, c_ops, chi=[0.0])

def test_liouvillian_invalid_hamiltonian_type_raises_s1_3_s0_41():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        liouvillian(op_ket)

def test_liouvillian_c_ops_single_qobj_is_wrapped_s1_4_s0_42():
    H = _sigmaz()
    c = _destroy()
    L1 = liouvillian(H, [c])
    L2 = liouvillian(H, c)
    assert L1 == L2

def test_liouvillian_data_only_returns_data_s1_5_s0_43():
    H = _sigmaz()
    c = _destroy()
    out = liouvillian(H, [c], data_only=True)
    assert isinstance(out, _data.Data)
    L = liouvillian(H, [c])
    assert np.allclose(out.to_array(), L.full())

def test_liouvillian_only_c_ops_no_h_s1_6_s0_44():
    c = _destroy()
    L = liouvillian(None, [c])
    D = lindblad_dissipator(c)
    assert L == D

def test_liouvillian_only_c_ops_data_only_s1_7_s0_45():
    c = _destroy()
    out = liouvillian(None, [c], data_only=True)
    assert isinstance(out, _data.Data)

def test_liouvillian_chi_affects_result_s1_8_s0_46():
    H = _sigmaz()
    c = _destroy()
    L0 = liouvillian(H, [c], chi=[0.0])
    L1 = liouvillian(H, [c], chi=[np.pi / 2])
    assert not np.allclose(L0.full(), L1.full())

def test_lindblad_dissipator_b_defaults_to_a_s1_9_s0_47():
    a = _destroy()
    D1 = lindblad_dissipator(a)
    D2 = lindblad_dissipator(a, a)
    assert D1 == D2

def test_lindblad_dissipator_data_only_s1_10_s0_48():
    a = _destroy()
    out = lindblad_dissipator(a, data_only=True)
    assert isinstance(out, _data.Data)
    D = lindblad_dissipator(a)
    assert np.allclose(out.to_array(), D.full())

def test_lindblad_dissipator_chi_changes_result_s1_11_s0_49():
    a = _destroy()
    D0 = lindblad_dissipator(a, chi=0.0)
    D1 = lindblad_dissipator(a, chi=np.pi / 3)
    assert not np.allclose(D0.full(), D1.full())

def test_lindblad_dissipator_hermitian_input_s1_12_s0_50():
    a = _sigmax()
    D = lindblad_dissipator(a)
    assert D.isherm

def test_operator_to_vector_rejects_super_s1_13_s0_51():
    L = liouvillian(_sigmaz())
    with pytest.raises(TypeError):
        operator_to_vector(L)

def test_operator_to_vector_rejects_operator_ket_s1_14_s0_52():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        operator_to_vector(op_ket)

def test_operator_to_vector_rejects_operator_bra_s1_15_s0_53():
    op_ket = operator_to_vector(_sigmaz())
    op_bra = op_ket.dag()
    with pytest.raises(TypeError):
        operator_to_vector(op_bra)

def test_vector_to_operator_rejects_non_operator_ket_s1_16_s0_54():
    with pytest.raises(TypeError):
        vector_to_operator(_sigmaz())

def test_vector_to_operator_roundtrip_s1_17_s0_55():
    op = _sigmax()
    vec = operator_to_vector(op)
    back = vector_to_operator(vec)
    assert back == op

def test_stack_columns_rejects_bad_type_s1_18_s0_56():
    with pytest.raises(TypeError):
        stack_columns('not a matrix')

def test_stack_columns_numpy_s1_19_s0_57():
    arr = np.arange(4).reshape(2, 2)
    out = stack_columns(arr)
    assert out.shape == (4, 1)
    assert np.array_equal(out.ravel(), arr.ravel('F'))

def test_unstack_columns_rejects_bad_type_s1_20_s0_58():
    with pytest.raises(TypeError):
        unstack_columns('not a vector')

def test_unstack_columns_rejects_multi_column_data_s1_21_s0_59():
    arr = np.arange(4).reshape(2, 2)
    with pytest.raises(TypeError):
        unstack_columns(arr)

def test_unstack_columns_rejects_3d_array_s1_22_s0_60():
    arr = np.zeros((2, 1, 1))
    with pytest.raises(TypeError):
        unstack_columns(arr)

def test_unstack_columns_non_square_no_shape_raises_s1_23_s0_61():
    arr = np.arange(3)[:, None]
    with pytest.raises(ValueError):
        unstack_columns(arr)

def test_unstack_columns_with_explicit_shape_s1_24_s0_62():
    arr = np.arange(6)[:, None]
    out = unstack_columns(arr, shape=(2, 3))
    assert out.shape == (2, 3)

def test_stack_unstack_roundtrip_numpy_s1_25_s0_63():
    arr = np.arange(9).reshape(3, 3)
    stacked = stack_columns(arr)
    unstacked = unstack_columns(stacked, shape=(3, 3))
    assert np.array_equal(unstacked, arr)

def test_stacked_index_roundtrip_s1_26_s0_64():
    size = 5
    for row in range(size):
        for col in range(size):
            idx = stacked_index(size, row, col)
            r, c = unstacked_index(size, idx)
            assert (r, c) == (row, col)

def test_stacked_index_column_major_s1_27_s0_65():
    assert stacked_index(3, 0, 0) == 0
    assert stacked_index(3, 1, 0) == 1
    assert stacked_index(3, 0, 1) == 3
    assert stacked_index(3, 2, 2) == 8

def test_spost_rejects_non_operator_s1_28_s0_66():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        spost(op_ket)

def test_spre_rejects_non_operator_s1_29_s0_67():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        spre(op_ket)

def test_spre_spost_hermitian_flag_s1_30_s0_68():
    A = _sigmaz()
    assert spre(A).isherm
    assert spost(A).isherm

def test_sprepost_hermitian_flag_s1_31_s0_69():
    A = _sigmaz()
    B = _sigmax()
    assert sprepost(A, B).isherm

def test_sprepost_non_hermitian_s1_32_s0_70():
    A = _destroy()
    B = _destroy().dag()
    assert not sprepost(A, B).isherm

def test_sprepost_consistency_with_spre_spost_s1_33_s0_71():
    A = _sigmax()
    B = _sigmaz()
    sp = sprepost(A, B)
    expected = spre(A) * spost(B)
    assert np.allclose(sp.full(), expected.full())

def test_scommutator_equals_spre_minus_spost_s1_34_s0_72():
    A = _sigmax()
    assert scommutator(A) == spre(A) - spost(A)

def test_santicommutator_equals_spre_plus_spost_s1_35_s0_73():
    A = _sigmax()
    assert santicommutator(A) == spre(A) + spost(A)

def test_scommutator_rejects_non_operator_s1_36_s0_74():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        scommutator(op_ket)

def test_santicommutator_rejects_non_operator_s1_37_s0_75():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        santicommutator(op_ket)

def test_reshuffle_rejects_non_super_type_s1_38_s0_76():
    with pytest.raises(TypeError):
        reshuffle(_sigmaz())

def test_reshuffle_single_space_super_is_identity_s1_39_s0_77():
    L = liouvillian(_sigmaz())
    out = reshuffle(L)
    assert out == L

def test_reshuffle_operator_ket_single_space_s1_40_s0_78():
    op_ket = operator_to_vector(_sigmaz())
    out = reshuffle(op_ket)
    assert isinstance(out, Qobj)

def test_reshuffle_tensor_of_super_roundtrip_s1_41_s0_79():
    A = Qobj(np.eye(2), dims=[[2], [2]])
    B = Qobj(np.eye(3), dims=[[3], [3]])
    L = spre(A) & spre(B)
    out = reshuffle(L)
    assert isinstance(out, Qobj)

def test_map_over_compound_operators_rejects_bad_type_s1_42_s0_80():
    with pytest.raises(TypeError):
        spre('not a qobj')

def test_operator_to_vector_rejects_bad_type_s1_43_s0_81():
    with pytest.raises(TypeError):
        operator_to_vector(42)

def test_vector_to_operator_rejects_bad_type_s1_44_s0_82():
    with pytest.raises(TypeError):
        vector_to_operator(42)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, operator_to_vector, vector_to_operator

def test_vector_to_operator_nonsquare_roundtrip_s1_1():
    arr = np.arange(6, dtype=complex).reshape(2, 3)
    op = Qobj(arr, dims=[[2], [3]])
    op_ket = operator_to_vector(op)
    recovered = vector_to_operator(op_ket)
    assert np.array_equal(recovered.full(), arr)
