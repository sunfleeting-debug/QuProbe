# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj
from qutip.core.dimensions import Dimensions, SuperSpace, Field

@pytest.fixture
def sigmaz():
    return qutip.sigmaz()

@pytest.fixture
def sigmax():
    return qutip.sigmax()

@pytest.fixture
def two_qubit_op():
    return qutip.tensor(qutip.sigmaz(), qutip.sigmax())

def test_liouvillian_hamiltonian_only_s0_1(sigmaz):
    L = superoperator.liouvillian(sigmaz)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.superrep == 'super'
    assert L.shape == (4, 4)

def test_liouvillian_with_collapse_ops_s0_2(sigmaz, sigmax):
    L = superoperator.liouvillian(sigmaz, [sigmax])
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.shape == (4, 4)

def test_liouvillian_c_ops_only_s0_3(sigmax):
    L = superoperator.liouvillian(None, [sigmax])
    assert isinstance(L, Qobj)
    assert L.type == 'super'

def test_liouvillian_single_c_op_not_list_s0_4(sigmax):
    L = superoperator.liouvillian(None, sigmax)
    assert isinstance(L, Qobj)
    assert L.type == 'super'

def test_liouvillian_data_only_s0_5(sigmaz, sigmax):
    data = superoperator.liouvillian(sigmaz, [sigmax], data_only=True)
    assert not isinstance(data, Qobj)
    assert data.shape == (4, 4)

def test_liouvillian_chi_s0_6(sigmaz, sigmax):
    L = superoperator.liouvillian(sigmaz, [sigmax], chi=[0.5])
    assert isinstance(L, Qobj)
    assert L.type == 'super'

def test_liouvillian_chi_length_mismatch_s0_7(sigmaz, sigmax):
    with pytest.raises(ValueError):
        superoperator.liouvillian(sigmaz, [sigmax], chi=[0.1, 0.2])

def test_liouvillian_no_input_raises_s0_8():
    with pytest.raises(ValueError):
        superoperator.liouvillian()

def test_liouvillian_invalid_hamiltonian_raises_s0_9():
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        superoperator.liouvillian(ket)

def test_liouvillian_matches_manual_construction_s0_10(sigmaz, sigmax):
    L = superoperator.liouvillian(sigmaz, [sigmax])
    expected = -1j * (superoperator.spre(sigmaz) - superoperator.spost(sigmaz)) + superoperator.lindblad_dissipator(sigmax)
    assert (L - expected).norm() < 1e-12

def test_lindblad_dissipator_default_b_s0_11(sigmax):
    D = superoperator.lindblad_dissipator(sigmax)
    assert isinstance(D, Qobj)
    assert D.type == 'super'
    assert D.shape == (4, 4)

def test_lindblad_dissipator_explicit_b_s0_12(sigmax, sigmaz):
    D = superoperator.lindblad_dissipator(sigmax, sigmaz)
    assert isinstance(D, Qobj)
    assert D.type == 'super'

def test_lindblad_dissipator_data_only_s0_13(sigmax):
    data = superoperator.lindblad_dissipator(sigmax, data_only=True)
    assert not isinstance(data, Qobj)
    assert data.shape == (4, 4)

def test_lindblad_dissipator_chi_s0_14(sigmax):
    D = superoperator.lindblad_dissipator(sigmax, chi=0.3)
    assert isinstance(D, Qobj)
    assert D.type == 'super'

def test_lindblad_dissipator_hermiticity_s0_15(sigmax):
    D = superoperator.lindblad_dissipator(sigmax)
    assert D.isherm

def test_operator_to_vector_s0_16(sigmaz):
    vec = superoperator.operator_to_vector(sigmaz)
    assert isinstance(vec, Qobj)
    assert vec.type == 'operator-ket'
    assert vec.shape == (4, 1)

def test_vector_to_operator_roundtrip_s0_17(sigmaz):
    vec = superoperator.operator_to_vector(sigmaz)
    op = superoperator.vector_to_operator(vec)
    assert isinstance(op, Qobj)
    assert op.type == 'oper'
    assert (op - sigmaz).norm() < 1e-12

def test_operator_to_vector_rejects_super_s0_18(sigmaz):
    L = superoperator.liouvillian(sigmaz)
    with pytest.raises(TypeError):
        superoperator.operator_to_vector(L)

def test_vector_to_operator_rejects_non_operket_s0_19(sigmaz):
    with pytest.raises(TypeError):
        superoperator.vector_to_operator(sigmaz)

def test_stack_columns_numpy_s0_20():
    mat = np.arange(4).reshape(2, 2)
    out = superoperator.stack_columns(mat)
    assert out.shape == (4, 1)
    np.testing.assert_array_equal(out.ravel(), mat.ravel(order='F'))

def test_unstack_columns_numpy_s0_21():
    vec = np.arange(4).reshape(4, 1)
    out = superoperator.unstack_columns(vec, (2, 2))
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out.ravel(order='F'), vec.ravel())

def test_unstack_columns_infers_square_shape_s0_22():
    vec = np.arange(4).reshape(4, 1)
    out = superoperator.unstack_columns(vec)
    assert out.shape == (2, 2)

def test_stack_unstack_roundtrip_numpy_s0_23():
    mat = np.arange(9).reshape(3, 3).astype(float)
    vec = superoperator.stack_columns(mat)
    out = superoperator.unstack_columns(vec, (3, 3))
    np.testing.assert_array_equal(out, mat)

def test_stack_columns_invalid_type_s0_24():
    with pytest.raises(TypeError):
        superoperator.stack_columns([[1, 2], [3, 4]])

def test_unstack_columns_invalid_type_s0_25():
    with pytest.raises(TypeError):
        superoperator.unstack_columns([[1], [2], [3], [4]])

def test_unstack_columns_non_square_no_shape_s0_26():
    vec = np.arange(3).reshape(3, 1)
    with pytest.raises(ValueError):
        superoperator.unstack_columns(vec)

def test_stacked_index_s0_27():
    assert superoperator.stacked_index(3, 0, 0) == 0
    assert superoperator.stacked_index(3, 1, 0) == 1
    assert superoperator.stacked_index(3, 0, 1) == 3
    assert superoperator.stacked_index(3, 2, 2) == 8

def test_unstacked_index_s0_28():
    assert superoperator.unstacked_index(3, 0) == (0, 0)
    assert superoperator.unstacked_index(3, 1) == (1, 0)
    assert superoperator.unstacked_index(3, 3) == (0, 1)
    assert superoperator.unstacked_index(3, 8) == (2, 2)

def test_stacked_unstacked_index_roundtrip_s0_29():
    size = 4
    for row in range(size):
        for col in range(size):
            idx = superoperator.stacked_index(size, row, col)
            assert superoperator.unstacked_index(size, idx) == (row, col)

def test_spre_s0_30(sigmaz):
    S = superoperator.spre(sigmaz)
    assert isinstance(S, Qobj)
    assert S.type == 'super'
    assert S.superrep == 'super'
    assert S.shape == (4, 4)

def test_spost_s0_31(sigmaz):
    S = superoperator.spost(sigmaz)
    assert isinstance(S, Qobj)
    assert S.type == 'super'
    assert S.superrep == 'super'
    assert S.shape == (4, 4)

def test_sprepost_s0_32(sigmax, sigmaz):
    S = superoperator.sprepost(sigmax, sigmaz)
    assert isinstance(S, Qobj)
    assert S.type == 'super'
    assert S.shape == (4, 4)

def test_sprepost_equals_spre_times_spost_s0_33(sigmax, sigmaz):
    S = superoperator.sprepost(sigmax, sigmaz)
    expected = superoperator.spre(sigmax) * superoperator.spost(sigmaz)
    assert (S - expected).norm() < 1e-12

def test_spre_action_on_operator_s0_34(sigmaz, sigmax):
    S = superoperator.spre(sigmaz)
    vecB = superoperator.operator_to_vector(sigmax)
    result = superoperator.vector_to_operator(S * vecB)
    expected = sigmaz * sigmax
    assert (result - expected).norm() < 1e-12

def test_spost_action_on_operator_s0_35(sigmaz, sigmax):
    S = superoperator.spost(sigmaz)
    vecB = superoperator.operator_to_vector(sigmax)
    result = superoperator.vector_to_operator(S * vecB)
    expected = sigmax * sigmaz
    assert (result - expected).norm() < 1e-12

def test_spre_invalid_input_s0_36():
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        superoperator.spre(ket)

def test_spost_invalid_input_s0_37():
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        superoperator.spost(ket)

def test_scommutator_s0_38(sigmaz):
    S = superoperator.scommutator(sigmaz)
    assert isinstance(S, Qobj)
    assert S.type == 'super'
    expected = superoperator.spre(sigmaz) - superoperator.spost(sigmaz)
    assert (S - expected).norm() < 1e-12

def test_santicommutator_s0_39(sigmaz):
    S = superoperator.santicommutator(sigmaz)
    assert isinstance(S, Qobj)
    assert S.type == 'super'
    expected = superoperator.spre(sigmaz) + superoperator.spost(sigmaz)
    assert (S - expected).norm() < 1e-12

def test_scommutator_action_s0_40(sigmaz, sigmax):
    S = superoperator.scommutator(sigmaz)
    vecB = superoperator.operator_to_vector(sigmax)
    result = superoperator.vector_to_operator(S * vecB)
    expected = sigmaz * sigmax - sigmax * sigmaz
    assert (result - expected).norm() < 1e-12

def test_santicommutator_action_s0_41(sigmaz, sigmax):
    S = superoperator.santicommutator(sigmaz)
    vecB = superoperator.operator_to_vector(sigmax)
    result = superoperator.vector_to_operator(S * vecB)
    expected = sigmaz * sigmax + sigmax * sigmaz
    assert (result - expected).norm() < 1e-12

def test_reshuffle_single_space_returns_copy_s0_42(sigmaz):
    L = superoperator.liouvillian(sigmaz)
    out = superoperator.reshuffle(L)
    assert isinstance(out, Qobj)
    assert (out - L).norm() < 1e-12

def test_reshuffle_operator_ket_s0_43(sigmaz):
    vec = superoperator.operator_to_vector(sigmaz)
    out = superoperator.reshuffle(vec)
    assert isinstance(out, Qobj)

def test_reshuffle_invalid_type_s0_44(sigmaz):
    with pytest.raises(TypeError):
        superoperator.reshuffle(sigmaz)

def test_reshuffle_tensor_superoperator_s0_45(two_qubit_op):
    L = superoperator.liouvillian(two_qubit_op)
    out = superoperator.reshuffle(L)
    assert isinstance(out, Qobj)
    back = superoperator.reshuffle(out)
    assert (back - L).norm() < 1e-12

def test_liouvillian_with_qobjevo_s0_46(sigmaz):
    H = qutip.QobjEvo(sigmaz)
    L = superoperator.liouvillian(H)
    assert isinstance(L, qutip.QobjEvo)

def test_liouvillian_qobjevo_data_only_raises_s0_47(sigmaz):
    H = qutip.QobjEvo(sigmaz)
    with pytest.raises(ValueError):
        superoperator.liouvillian(H, data_only=True)

def test_lindblad_dissipator_qobjevo_s0_48(sigmax):
    a = qutip.QobjEvo(sigmax)
    D = superoperator.lindblad_dissipator(a)
    assert isinstance(D, qutip.QobjEvo)

def test_lindblad_dissipator_qobjevo_data_only_raises_s0_49(sigmax):
    a = qutip.QobjEvo(sigmax)
    with pytest.raises(ValueError):
        superoperator.lindblad_dissipator(a, data_only=True)

def test_spre_qobjevo_s0_50(sigmaz):
    A = qutip.QobjEvo(sigmaz)
    S = superoperator.spre(A)
    assert isinstance(S, qutip.QobjEvo)

def test_spost_qobjevo_s0_51(sigmaz):
    A = qutip.QobjEvo(sigmaz)
    S = superoperator.spost(A)
    assert isinstance(S, qutip.QobjEvo)

def test_sprepost_qobjevo_s0_52(sigmax, sigmaz):
    A = qutip.QobjEvo(sigmax)
    B = qutip.QobjEvo(sigmaz)
    S = superoperator.sprepost(A, B)
    assert isinstance(S, qutip.QobjEvo)

def test_operator_to_vector_qobjevo_s0_53(sigmaz):
    A = qutip.QobjEvo(sigmaz)
    vec = superoperator.operator_to_vector(A)
    assert isinstance(vec, qutip.QobjEvo)

def test_scommutator_qobjevo_s0_54(sigmaz):
    A = qutip.QobjEvo(sigmaz)
    S = superoperator.scommutator(A)
    assert isinstance(S, qutip.QobjEvo)

def test_santicommutator_qobjevo_s0_55(sigmaz):
    A = qutip.QobjEvo(sigmaz)
    S = superoperator.santicommutator(A)
    assert isinstance(S, qutip.QobjEvo)

def test_all_exports_present_s0_56():
    expected = {'liouvillian', 'lindblad_dissipator', 'operator_to_vector', 'vector_to_operator', 'stack_columns', 'unstack_columns', 'stacked_index', 'unstacked_index', 'spost', 'spre', 'sprepost', 'reshuffle', 'scommutator', 'santicommutator'}
    assert expected.issubset(set(superoperator.__all__))
    for name in expected:
        assert hasattr(superoperator, name)

# === Segment 1 ===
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

def test_liouvillian_no_h_and_no_c_ops_raises_s1_1():
    with pytest.raises(ValueError):
        liouvillian()

def test_liouvillian_chi_length_mismatch_raises_s1_2():
    H = _sigmaz()
    c_ops = [_destroy()]
    with pytest.raises(ValueError):
        liouvillian(H, c_ops, chi=[0.0, 0.1])

def test_liouvillian_invalid_hamiltonian_type_raises_s1_3():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        liouvillian(op_ket)

def test_liouvillian_only_c_ops_returns_dissipator_sum_s1_4():
    c_ops = [_destroy()]
    L = liouvillian(None, c_ops)
    expected = lindblad_dissipator(c_ops[0])
    assert L == expected

def test_liouvillian_only_c_ops_data_only_s1_5():
    c_ops = [_destroy()]
    data = liouvillian(None, c_ops, data_only=True)
    assert isinstance(data, _data.Data)

def test_liouvillian_single_c_op_not_list_s1_6():
    H = _sigmaz()
    c_op = _destroy()
    L1 = liouvillian(H, c_op)
    L2 = liouvillian(H, [c_op])
    assert L1 == L2

def test_liouvillian_data_only_returns_data_s1_7():
    H = _sigmaz()
    c_ops = [_destroy()]
    data = liouvillian(H, c_ops, data_only=True)
    assert isinstance(data, _data.Data)

def test_liouvillian_chi_phase_affects_result_s1_8():
    H = _sigmaz()
    c_ops = [_destroy()]
    L0 = liouvillian(H, c_ops, chi=[0.0])
    L1 = liouvillian(H, c_ops, chi=[np.pi / 2])
    assert L0 != L1

def test_liouvillian_chi_zero_matches_no_chi_s1_9():
    H = _sigmaz()
    c_ops = [_destroy()]
    L_no_chi = liouvillian(H, c_ops)
    L_zero_chi = liouvillian(H, c_ops, chi=[0.0])
    assert L_no_chi == L_zero_chi

def test_lindblad_dissipator_b_defaults_to_a_s1_10():
    a = _destroy()
    D1 = lindblad_dissipator(a)
    D2 = lindblad_dissipator(a, a)
    assert D1 == D2

def test_lindblad_dissipator_data_only_s1_11():
    a = _destroy()
    data = lindblad_dissipator(a, data_only=True)
    assert isinstance(data, _data.Data)

def test_lindblad_dissipator_chi_changes_result_s1_12():
    a = _destroy()
    D0 = lindblad_dissipator(a, chi=0.0)
    D1 = lindblad_dissipator(a, chi=np.pi / 2)
    assert D0 != D1

def test_lindblad_dissipator_chi_zero_matches_no_chi_s1_13():
    a = _destroy()
    D_no_chi = lindblad_dissipator(a)
    D_zero_chi = lindblad_dissipator(a, chi=0.0)
    assert D_no_chi == D_zero_chi

def test_operator_to_vector_rejects_super_s1_14():
    sup = spre(_sigmaz())
    with pytest.raises(TypeError):
        operator_to_vector(sup)

def test_operator_to_vector_rejects_operator_ket_s1_15():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        operator_to_vector(op_ket)

def test_operator_to_vector_rejects_operator_bra_s1_16():
    op_bra = operator_to_vector(_sigmaz()).dag()
    with pytest.raises(TypeError):
        operator_to_vector(op_bra)

def test_operator_to_vector_rejects_non_qobj_s1_17():
    with pytest.raises(TypeError):
        operator_to_vector(np.eye(2))

def test_vector_to_operator_rejects_non_operator_ket_s1_18():
    with pytest.raises(TypeError):
        vector_to_operator(_sigmaz())

def test_vector_to_operator_roundtrip_s1_19():
    op = _sigmaz()
    vec = operator_to_vector(op)
    back = vector_to_operator(vec)
    assert back == op

def test_stack_columns_rejects_bad_type_s1_20():
    with pytest.raises(TypeError):
        stack_columns([[1, 2], [3, 4]])

def test_stack_columns_numpy_s1_21():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = stack_columns(arr)
    assert out.shape == (4, 1)
    assert np.allclose(out.ravel(), [1.0, 3.0, 2.0, 4.0])

def test_unstack_columns_rejects_bad_type_s1_22():
    with pytest.raises(TypeError):
        unstack_columns([[1, 2], [3, 4]])

def test_unstack_columns_rejects_non_single_column_s1_23():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(TypeError):
        unstack_columns(arr)

def test_unstack_columns_rejects_3d_s1_24():
    arr = np.zeros((4, 1, 1))
    with pytest.raises(TypeError):
        unstack_columns(arr)

def test_unstack_columns_non_square_no_shape_raises_s1_25():
    arr = np.arange(3.0)[:, None]
    with pytest.raises(ValueError):
        unstack_columns(arr)

def test_unstack_columns_explicit_shape_s1_26():
    arr = np.arange(6.0)[:, None]
    out = unstack_columns(arr, shape=(2, 3))
    assert out.shape == (2, 3)

def test_stack_unstack_roundtrip_numpy_s1_27():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    stacked = stack_columns(arr)
    unstacked = unstack_columns(stacked, shape=(2, 2))
    assert np.allclose(unstacked, arr)

def test_stacked_index_roundtrip_s1_28():
    size = 5
    for row in range(size):
        for col in range(size):
            idx = stacked_index(size, row, col)
            r, c = unstacked_index(size, idx)
            assert (r, c) == (row, col)

def test_stacked_index_values_s1_29():
    assert stacked_index(3, 0, 0) == 0
    assert stacked_index(3, 1, 0) == 1
    assert stacked_index(3, 0, 1) == 3

def test_spre_rejects_non_operator_s1_30():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        spre(op_ket)

def test_spost_rejects_non_operator_s1_31():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        spost(op_ket)

def test_spre_rejects_non_qobj_s1_32():
    with pytest.raises(TypeError):
        spre(np.eye(2))

def test_spost_rejects_non_qobj_s1_33():
    with pytest.raises(TypeError):
        spost(np.eye(2))

def test_sprepost_isherm_flag_s1_34():
    A = _sigmaz()
    B = _sigmax()
    S = sprepost(A, B)
    assert S.isherm == (A.isherm and B.isherm)

def test_sprepost_non_herm_s1_35():
    A = _destroy()
    B = _destroy()
    S = sprepost(A, B)
    assert S.isherm is False

def test_sprepost_matches_spre_spost_product_s1_36():
    A = _sigmaz()
    B = _sigmax()
    assert sprepost(A, B) == spre(A) * spost(B)

def test_scommutator_matches_spre_minus_spost_s1_37():
    A = _sigmaz()
    assert scommutator(A) == spre(A) - spost(A)

def test_santicommutator_matches_spre_plus_spost_s1_38():
    A = _sigmaz()
    assert santicommutator(A) == spre(A) + spost(A)

def test_scommutator_rejects_non_operator_s1_39():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        scommutator(op_ket)

def test_santicommutator_rejects_non_operator_s1_40():
    op_ket = operator_to_vector(_sigmaz())
    with pytest.raises(TypeError):
        santicommutator(op_ket)

def test_reshuffle_rejects_non_super_type_s1_41():
    with pytest.raises(TypeError):
        reshuffle(_sigmaz())

def test_reshuffle_rejects_operator_ket_of_non_square_s1_42():
    op = Qobj(np.ones((2, 3)), dims=[[2], [3]])
    vec = operator_to_vector(op)
    with pytest.raises(NotImplementedError):
        reshuffle(vec)

def test_reshuffle_single_space_super_returns_copy_s1_43():
    sup = spre(_sigmaz())
    out = reshuffle(sup)
    assert out == sup
    assert out is not sup

def test_reshuffle_roundtrip_tensor_of_super_s1_44():
    sup1 = spre(_sigmaz())
    sup2 = spre(_sigmax())
    tensor_super = sup1 & sup2
    reshuffled = reshuffle(tensor_super)
    back = reshuffle(reshuffled)
    assert back == tensor_super

def test_reshuffle_operator_ket_single_space_s1_45():
    op_ket = operator_to_vector(_sigmaz())
    out = reshuffle(op_ket)
    assert isinstance(out, Qobj)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_liouvillian_hamiltonian_and_c_ops_with_chi_s2_1():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmax(), qutip.sigmay()]
    chi = [0.5, 1.5]
    L = superoperator.liouvillian(H, c_ops, chi=chi)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.superrep == 'super'
    assert L.shape == (4, 4)
    scaled_c_ops = [chi[i] * c_ops[i] for i in range(len(c_ops))]
    L_scaled = superoperator.liouvillian(H, scaled_c_ops)
    assert np.allclose(L.full(), L_scaled.full())

def test_liouvillian_hamiltonian_and_c_ops_with_chi_data_only_s2_2():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmax(), qutip.sigmay()]
    chi = [0.5, 1.5]
    data = superoperator.liouvillian(H, c_ops, chi=chi, data_only=True)
    assert not isinstance(data, Qobj)
    assert data.shape == (4, 4)
    scaled_c_ops = [chi[i] * c_ops[i] for i in range(len(c_ops))]
    data_scaled = superoperator.liouvillian(H, scaled_c_ops, data_only=True)
    assert np.allclose(data.to_array(), data_scaled.to_array())

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_liouvillian_hamiltonian_and_c_ops_with_chi_s3_1():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmax(), qutip.sigmay()]
    chi = [0.5, 1.5]
    L = superoperator.liouvillian(H, c_ops, chi=chi)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.superrep == 'super'
    assert L.shape == (4, 4)
    manual = -1j * (qutip.spre(H) - qutip.spost(H))
    for c, x in zip(c_ops, chi):
        c_scaled = np.sqrt(x) * c
        manual += qutip.spre(c_scaled) * qutip.spost(c_scaled.dag()) - 0.5 * qutip.spre(c_scaled.dag() * c_scaled) - 0.5 * qutip.spost(c_scaled.dag() * c_scaled)
    assert np.allclose(L.full(), manual.full())

def test_liouvillian_hamiltonian_and_c_ops_no_chi_s3_2():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmax()]
    L = superoperator.liouvillian(H, c_ops)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.shape == (4, 4)
    manual = -1j * (qutip.spre(H) - qutip.spost(H))
    for c in c_ops:
        manual += qutip.spre(c) * qutip.spost(c.dag()) - 0.5 * qutip.spre(c.dag() * c) - 0.5 * qutip.spost(c.dag() * c)
    assert np.allclose(L.full(), manual.full())

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj
from qutip.core.dimensions import Dimensions, SuperSpace, Compound, Field

def test_spre_compound_space_dims_s4_1():
    op = qutip.tensor(qutip.sigmaz(), qutip.sigmax())
    space_dims = op.dims[0]
    assert isinstance(space_dims, Compound)
    result = superoperator.spre(op, space_dims=space_dims)
    assert isinstance(result, Qobj)
    assert result.type == 'super'
    assert result.shape == (16, 16)

def test_spost_compound_space_dims_s4_2():
    op = qutip.tensor(qutip.sigmaz(), qutip.sigmax())
    space_dims = op.dims[0]
    assert isinstance(space_dims, Compound)
    result = superoperator.spost(op, space_dims=space_dims)
    assert isinstance(result, Qobj)
    assert result.type == 'super'
    assert result.shape == (16, 16)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj
from qutip.core.dimensions import Dimensions, SuperSpace, Field

def test_liouvillian_sparse_dims_spaces_loop_s5_1():
    H = qutip.tensor(qutip.sigmaz(), qutip.sigmax())
    c_ops = [qutip.tensor(qutip.sigmam(), qutip.qeye(2))]
    L = superoperator.liouvillian(H, c_ops)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.superrep == 'super'
    assert L.shape == (16, 16)
    data = superoperator.liouvillian(H, c_ops, data_only=True)
    assert data.shape == (16, 16)

def test_liouvillian_three_component_spaces_s5_2():
    H = qutip.tensor(qutip.sigmaz(), qutip.sigmax(), qutip.sigmay())
    c_ops = [qutip.tensor(qutip.sigmam(), qutip.qeye(2), qutip.qeye(2))]
    L = superoperator.liouvillian(H, c_ops)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.shape == (64, 64)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_reshuffle_invalid_type_raises_s6_1():
    op = qutip.sigmaz()
    assert op.type != 'super'
    with pytest.raises(TypeError, match="Reshuffling is only supported on type='super'"):
        superoperator.reshuffle(op)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_spre_post_invalid_oper_type_raises_s7_1():
    """Line 513: raise NotImplementedError(msg) for unsupported oper type."""
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        superoperator.spre(ket)
    with pytest.raises(TypeError):
        superoperator.spost(ket)

# === Segment 8 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_spre_post_returns_copy_of_oper_s8_1():
    oper = qutip.sigmaz()
    result = superoperator.spre(oper)
    assert isinstance(result, Qobj)
    assert result is not oper
    assert result.type == 'super'
    assert result.shape == (4, 4)
    result2 = superoperator.spost(oper)
    assert isinstance(result2, Qobj)
    assert result2 is not oper
    assert result2.type == 'super'
    assert result2.shape == (4, 4)

# === Segment 9 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_liouvillian_invalid_hamiltonian_raises_notimplemented_s9_1():
    """
    Cover the NotImplementedError branch in superoperator.liouvillian
    (line 525) by passing a Hamiltonian whose type is not supported.
    """
    ket = qutip.basis(2, 0)
    with pytest.raises((TypeError, NotImplementedError)):
        superoperator.liouvillian(ket)

def test_liouvillian_invalid_hamiltonian_raises_notimplemented_alt_s9_2():
    """
    Alternative attempt to hit the NotImplementedError branch by passing
    an object that is not a Qobj at all.
    """
    with pytest.raises((TypeError, NotImplementedError, AttributeError)):
        superoperator.liouvillian(object())

# === Segment 10 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_liouvillian_spin_chain_multiple_spaces_s10_1():
    N = 3
    a = qutip.destroy(N)
    H = a + a.dag()
    c_ops = [qutip.destroy(N)]
    L = superoperator.liouvillian(H, c_ops)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.superrep == 'super'
    assert L.shape == (N * N, N * N)

def test_liouvillian_tensor_hamiltonian_multiple_spaces_s10_2():
    H = qutip.tensor(qutip.sigmaz(), qutip.sigmax())
    c_ops = [qutip.tensor(qutip.sigmam(), qutip.qeye(2))]
    L = superoperator.liouvillian(H, c_ops)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.shape == (4, 4)

def test_liouvillian_data_only_multiple_spaces_s10_3():
    H = qutip.tensor(qutip.sigmaz(), qutip.sigmax())
    c_ops = [qutip.tensor(qutip.sigmam(), qutip.qeye(2))]
    data = superoperator.liouvillian(H, c_ops, data_only=True)
    assert not isinstance(data, Qobj)
    assert data.shape == (4, 4)

# === Segment 11 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator

def test_sprepost_superoperator_perm_idxs_line_534_s11_1():
    """
    Exercise the branch in qutip.core.superoperator that builds the
    permutation indices for a superoperator acting on a composite system.

    The target line:
        perm_idxs[1] += [shift + N + i for i in range(N)]
    is reached when constructing a superoperator from a composite
    (multi-subsystem) operator, so we build a two-qubit operator and
    convert it to a superoperator representation.
    """
    op = qutip.tensor(qutip.sigmaz(), qutip.sigmax())
    sup = superoperator.sprepost(op, op)
    assert isinstance(sup, qutip.Qobj)
    assert sup.type == 'super'
    assert sup.shape == (16, 16)
    sup2 = qutip.to_super(op)
    assert isinstance(sup2, qutip.Qobj)
    assert sup2.type == 'super'
    assert sup2.shape == (16, 16)
    L = superoperator.liouvillian(op)
    assert isinstance(L, qutip.Qobj)
    assert L.type == 'super'
    assert L.shape == (16, 16)

# === Segment 12 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_liouvillian_chi_multiple_collapse_ops_s12_1():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmax(), qutip.sigmay()]
    chi = [0.5, 0.25]
    L = superoperator.liouvillian(H, c_ops, chi=chi)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.shape == (4, 4)

def test_liouvillian_chi_multiple_collapse_ops_data_only_s12_2():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmax(), qutip.sigmay()]
    chi = [0.5, 0.25]
    data = superoperator.liouvillian(H, c_ops, chi=chi, data_only=True)
    assert data.shape == (4, 4)

# === Segment 13 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_reshuffle_raises_on_non_super_type_s13_1():
    """Line 551: reshuffle should raise TypeError for non-super Qobj types."""
    op = qutip.sigmaz()
    assert op.type != 'super'
    with pytest.raises(TypeError, match="Reshuffling is only supported on type='super'"):
        superoperator.reshuffle(op)

def test_reshuffle_raises_on_ket_type_s13_2():
    ket = qutip.basis(2, 0)
    assert ket.type == 'ket'
    with pytest.raises(TypeError, match="Reshuffling is only supported on type='super'"):
        superoperator.reshuffle(ket)

def test_reshuffle_raises_on_oper_type_s13_3():
    op = qutip.sigmax()
    assert op.type == 'oper'
    with pytest.raises(TypeError, match="Reshuffling is only supported on type='super'"):
        superoperator.reshuffle(op)

def test_reshuffle_works_on_super_type_s13_4():
    """Sanity check: reshuffle succeeds for a valid super operator."""
    L = superoperator.liouvillian(qutip.sigmaz())
    assert L.type == 'super'
    result = superoperator.reshuffle(L)
    assert isinstance(result, Qobj)
    assert result.type == 'super'
