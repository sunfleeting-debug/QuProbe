# === Segment 0 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli, PauliList, SparsePauliOp
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import sparsify_label

def test_init_from_string_s0_1_s0_1_s0_1():
    op = SparsePauliOp('XYZ')
    assert op.num_qubits == 3
    assert op.size == 1
    assert op.paulis == PauliList(['XYZ'])
    np.testing.assert_allclose(op.coeffs, [1.0])

def test_init_from_list_of_strings_s0_2_s0_2_s0_2():
    op = SparsePauliOp(['XI', 'IZ'])
    assert op.num_qubits == 2
    assert op.size == 2
    np.testing.assert_allclose(op.coeffs, [1.0, 1.0])

def test_init_with_coeffs_s0_3_s0_3_s0_3():
    op = SparsePauliOp(['XI', 'IZ'], coeffs=[1.5, -2j])
    np.testing.assert_allclose(op.coeffs, [1.5, -2j])

def test_init_from_pauli_s0_4_s0_4_s0_4():
    op = SparsePauliOp(Pauli('XZ'))
    assert op.num_qubits == 2
    assert op.size == 1
    assert op.paulis == PauliList(['XZ'])

def test_init_from_pauli_list_s0_5_s0_5_s0_5():
    pl = PauliList(['XX', 'ZZ'])
    op = SparsePauliOp(pl, [1, 2])
    assert op.size == 2
    np.testing.assert_allclose(op.coeffs, [1, 2])

def test_init_from_sparse_pauli_op_s0_6_s0_6_s0_6():
    op1 = SparsePauliOp(['XI', 'IZ'], [1, 2])
    op2 = SparsePauliOp(op1)
    assert op1 == op2
    np.testing.assert_allclose(op2.coeffs, [1, 2])

def test_init_from_sparse_pauli_op_with_new_coeffs_s0_7_s0_7_s0_7():
    op1 = SparsePauliOp(['XI', 'IZ'], [1, 2])
    op2 = SparsePauliOp(op1, [3, 4])
    np.testing.assert_allclose(op2.coeffs, [3, 4])

def test_init_ignore_pauli_phase_requires_pauli_list_s0_8_s0_8_s0_8():
    with pytest.raises(QiskitError):
        SparsePauliOp('XI', ignore_pauli_phase=True)

def test_init_ignore_pauli_phase_with_pauli_list_s0_9_s0_9_s0_9():
    pl = PauliList(['XI', 'IZ'])
    op = SparsePauliOp(pl, [1, 2], ignore_pauli_phase=True)
    assert op.size == 2

def test_init_coeffs_wrong_shape_raises_s0_10_s0_10_s0_10():
    with pytest.raises((QiskitError, ValueError)):
        SparsePauliOp(['XI', 'IZ'], [1, 2, 3])

def test_init_scalar_coeff_s0_11_s0_11_s0_11():
    op = SparsePauliOp('XI', 2.0)
    np.testing.assert_allclose(op.coeffs, [2.0])

def test_init_phase_absorbed_into_coeffs_s0_12_s0_12_s0_12():
    pl = PauliList(['XI'])
    pl.phase = np.array([1])
    op = SparsePauliOp(pl, [1.0])
    np.testing.assert_allclose(op.coeffs, [-1j])
    assert np.all(op.paulis.phase == 0)

def test_size_and_len_s0_13_s0_13_s0_13():
    op = SparsePauliOp(['XI', 'IZ', 'ZZ'])
    assert op.size == 3
    assert len(op) == 3

def test_paulis_property_s0_14_s0_14_s0_14():
    op = SparsePauliOp(['XI', 'IZ'])
    assert isinstance(op.paulis, PauliList)
    assert op.paulis == PauliList(['XI', 'IZ'])

def test_coeffs_property_s0_15_s0_15_s0_15():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    assert isinstance(op.coeffs, np.ndarray)
    np.testing.assert_allclose(op.coeffs, [1, 2])

def test_coeffs_setter_s0_16_s0_16_s0_16():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    op.coeffs = [3, 4]
    np.testing.assert_allclose(op.coeffs, [3, 4])

def test_paulis_setter_s0_17_s0_17_s0_17():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    op.paulis = PauliList(['XX', 'ZZ'])
    assert op.paulis == PauliList(['XX', 'ZZ'])

def test_paulis_setter_wrong_num_qubits_s0_18_s0_18_s0_18():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    with pytest.raises(ValueError):
        op.paulis = PauliList(['XXX', 'ZZZ'])

def test_paulis_setter_wrong_size_s0_19_s0_19_s0_19():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    with pytest.raises(ValueError):
        op.paulis = PauliList(['XX'])

def test_repr_s0_20_s0_20_s0_20():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    r = repr(op)
    assert r.startswith('SparsePauliOp(')
    assert 'coeffs=' in r

def test_eq_s0_21_s0_21_s0_21():
    op1 = SparsePauliOp(['XI', 'IZ'], [1, 2])
    op2 = SparsePauliOp(['XI', 'IZ'], [1, 2])
    assert op1 == op2

def test_eq_different_coeffs_s0_22_s0_22_s0_22():
    op1 = SparsePauliOp(['XI', 'IZ'], [1, 2])
    op2 = SparsePauliOp(['XI', 'IZ'], [1, 3])
    assert op1 != op2

def test_eq_different_paulis_s0_23_s0_23_s0_23():
    op1 = SparsePauliOp(['XI', 'IZ'], [1, 2])
    op2 = SparsePauliOp(['XX', 'ZZ'], [1, 2])
    assert op1 != op2

def test_eq_non_sparse_pauli_op_s0_24_s0_24_s0_24():
    op = SparsePauliOp(['XI'], [1])
    assert op != 'not an operator'

def test_equiv_s0_25_s0_25_s0_25():
    op1 = SparsePauliOp(['XI', 'IZ'], [1, 2])
    op2 = SparsePauliOp(['XI', 'IZ', 'XI'], [1, 2, 0])
    assert op1.equiv(op2)

def test_equiv_false_s0_26_s0_26_s0_26():
    op1 = SparsePauliOp(['XI'], [1])
    op2 = SparsePauliOp(['XI'], [2])
    assert not op1.equiv(op2)

def test_getitem_int_s0_27_s0_27_s0_27():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    sub = op[0]
    assert sub.size == 1
    assert sub.paulis == PauliList(['XI'])
    np.testing.assert_allclose(sub.coeffs, [1])

def test_getitem_slice_s0_28_s0_28_s0_28():
    op = SparsePauliOp(['XI', 'IZ', 'ZZ'], [1, 2, 3])
    sub = op[0:2]
    assert sub.size == 2
    assert sub.paulis == PauliList(['XI', 'IZ'])

def test_getitem_list_s0_29_s0_29_s0_29():
    op = SparsePauliOp(['XI', 'IZ', 'ZZ'], [1, 2, 3])
    sub = op[[0, 2]]
    assert sub.size == 2
    assert sub.paulis == PauliList(['XI', 'ZZ'])

def test_array_s0_30_s0_30_s0_30():
    op = SparsePauliOp(['XI'], [1])
    arr = np.array(op)
    np.testing.assert_allclose(arr, op.to_matrix())

def test_array_dtype_s0_31_s0_31_s0_31():
    op = SparsePauliOp(['XI'], [1])
    arr = np.array(op, dtype=complex)
    assert arr.dtype == complex

def test_array_copy_false_raises_s0_32_s0_32_s0_32():
    op = SparsePauliOp(['XI'], [1])
    with pytest.raises(ValueError):
        np.array(op, copy=False)

def test_settings_s0_33_s0_33_s0_33():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    settings = op.settings
    assert 'data' in settings
    assert 'coeffs' in settings
    assert settings['data'] == op.paulis
    np.testing.assert_allclose(settings['coeffs'], op.coeffs)

def test_conjugate_s0_34_s0_34_s0_34():
    op = SparsePauliOp(['XI', 'IZ'], [1 + 1j, 2 - 3j])
    conj = op.conjugate()
    np.testing.assert_allclose(conj.coeffs, [1 - 1j, 2 + 3j])

def test_transpose_s0_35_s0_35_s0_35():
    op = SparsePauliOp(['YI'], [1.0])
    trans = op.transpose()
    np.testing.assert_allclose(trans.coeffs, [-1.0])

def test_adjoint_matches_matrix_adjoint_s0_36_s0_36_s0_36():
    op = SparsePauliOp(['XI', 'YZ'], [1 + 2j, 3 - 1j])
    np.testing.assert_allclose(op.adjoint().to_matrix(), op.to_matrix().conj().T)

def test_tensor_s0_37_s0_37_s0_37():
    op1 = SparsePauliOp('X', 1)
    op2 = SparsePauliOp('Z', 1)
    tensored = op1.tensor(op2)
    assert tensored.num_qubits == 2
    np.testing.assert_allclose(tensored.to_matrix(), np.kron(op1.to_matrix(), op2.to_matrix()))

def test_expand_s0_38_s0_38_s0_38():
    op1 = SparsePauliOp('X', 1)
    op2 = SparsePauliOp('Z', 1)
    expanded = op1.expand(op2)
    np.testing.assert_allclose(expanded.to_matrix(), np.kron(op2.to_matrix(), op1.to_matrix()))

def test_add_s0_39_s0_39_s0_39():
    op1 = SparsePauliOp('X', 1)
    op2 = SparsePauliOp('Z', 2)
    added = op1 + op2
    assert added.size == 2
    np.testing.assert_allclose(added.to_matrix(), op1.to_matrix() + op2.to_matrix())

def test_sub_s0_40_s0_40_s0_40():
    op1 = SparsePauliOp('X', 1)
    op2 = SparsePauliOp('Z', 2)
    subbed = op1 - op2
    np.testing.assert_allclose(subbed.to_matrix(), op1.to_matrix() - op2.to_matrix())

def test_multiply_scalar_s0_41_s0_41_s0_41():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    scaled = op * 3
    np.testing.assert_allclose(scaled.coeffs, [3, 6])

def test_multiply_zero_s0_42_s0_42_s0_42():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    zero = op * 0
    assert zero.size == 1
    np.testing.assert_allclose(zero.coeffs, [0])

def test_multiply_invalid_type_s0_43_s0_43_s0_43():
    op = SparsePauliOp(['XI'], [1])
    with pytest.raises(QiskitError):
        op._multiply('not a number')

def test_rmul_scalar_s0_44_s0_44_s0_44():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    scaled = 3 * op
    np.testing.assert_allclose(scaled.coeffs, [3, 6])

def test_neg_s0_45_s0_45_s0_45():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    neg = -op
    np.testing.assert_allclose(neg.coeffs, [-1, -2])

def test_simplify_combines_duplicates_s0_46_s0_46_s0_46():
    op = SparsePauliOp(['XI', 'XI'], [1, 2])
    simplified = op.simplify()
    assert simplified.size == 1
    np.testing.assert_allclose(simplified.coeffs, [3])

def test_simplify_removes_zeros_s0_47_s0_47_s0_47():
    op = SparsePauliOp(['XI', 'IZ'], [1, 0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis == PauliList(['XI'])

def test_simplify_all_zero_s0_48_s0_48_s0_48():
    op = SparsePauliOp(['XI', 'IZ'], [0, 0])
    simplified = op.simplify()
    assert simplified.size == 1
    np.testing.assert_allclose(simplified.coeffs, [0])

def test_simplify_cancels_s0_49_s0_49_s0_49():
    op = SparsePauliOp(['XI', 'XI'], [1, -1])
    simplified = op.simplify()
    assert simplified.size == 1
    np.testing.assert_allclose(simplified.coeffs, [0])

def test_chop_removes_small_s0_50_s0_50_s0_50():
    op = SparsePauliOp(['XI', 'IZ'], [1.0, 1e-16])
    chopped = op.chop(tol=1e-14)
    assert chopped.size == 1
    assert chopped.paulis == PauliList(['XI'])

def test_chop_all_small_s0_51_s0_51_s0_51():
    op = SparsePauliOp(['XI', 'IZ'], [1e-16, 1e-16])
    chopped = op.chop(tol=1e-14)
    assert chopped.size == 1
    np.testing.assert_allclose(chopped.coeffs, [0])

def test_chop_keeps_large_s0_52_s0_52_s0_52():
    op = SparsePauliOp(['XI', 'IZ'], [1.0, 2.0])
    chopped = op.chop(tol=1e-14)
    assert chopped.size == 2

def test_argsort_s0_53_s0_53_s0_53():
    op = SparsePauliOp(['ZZ', 'XI', 'IZ'], [3, 1, 2])
    indices = op.argsort()
    assert len(indices) == 3
    assert set(indices) == {0, 1, 2}

def test_sort_s0_54_s0_54_s0_54():
    op = SparsePauliOp(['ZZ', 'XI', 'IZ'], [3, 1, 2])
    sorted_op = op.sort()
    assert sorted_op.size == 3
    assert sorted_op.equiv(op)

def test_sort_weight_s0_55_s0_55_s0_55():
    op = SparsePauliOp(['ZZ', 'XI', 'IZ'], [3, 1, 2])
    sorted_op = op.sort(weight=True)
    assert sorted_op.size == 3

def test_sum_s0_56_s0_56_s0_56():
    op1 = SparsePauliOp('X', 1)
    op2 = SparsePauliOp('Z', 2)
    summed = SparsePauliOp.sum([op1, op2])
    assert summed.size == 2
    np.testing.assert_allclose(summed.to_matrix(), op1.to_matrix() + op2.to_matrix())

def test_sum_empty_raises_s0_57_s0_57_s0_57():
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([])

def test_sum_invalid_type_raises_s0_58_s0_58_s0_58():
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([SparsePauliOp('X'), 'not an op'])

def test_from_operator_s0_59_s0_59_s0_59():
    op = Operator(np.array([[1, 0], [0, -1]], dtype=complex))
    spo = SparsePauliOp.from_operator(op)
    np.testing.assert_allclose(spo.to_matrix(), op.data, atol=1e-08)

def test_from_operator_identity_s0_60_s0_60_s0_60():
    op = Operator(np.eye(2, dtype=complex))
    spo = SparsePauliOp.from_operator(op)
    np.testing.assert_allclose(spo.to_matrix(), np.eye(2), atol=1e-08)

def test_from_list_s0_61_s0_61_s0_61():
    spo = SparsePauliOp.from_list([('XI', 1), ('IZ', 2)])
    assert spo.num_qubits == 2
    assert spo.size == 2
    np.testing.assert_allclose(spo.coeffs, [1, 2])

def test_from_list_empty_with_num_qubits_s0_62_s0_62_s0_62():
    spo = SparsePauliOp.from_list([], num_qubits=2)
    assert spo.num_qubits == 2
    assert spo.size == 1
    np.testing.assert_allclose(spo.coeffs, [0])

def test_from_list_empty_no_num_qubits_raises_s0_63_s0_63_s0_63():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([])

def test_from_list_num_qubits_mismatch_raises_s0_64_s0_64_s0_64():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([('XI', 1)], num_qubits=3)

def test_from_sparse_list_empty_s0_65_s0_65_s0_65():
    spo = SparsePauliOp.from_sparse_list([], num_qubits=2)
    assert spo.num_qubits == 2
    assert spo.size == 1
    np.testing.assert_allclose(spo.coeffs, [0])

def test_from_sparse_list_duplicate_indices_raises_s0_66_s0_66_s0_66():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('XX', [0, 0], 1.0)], num_qubits=2)

def test_from_sparse_list_index_out_of_range_raises_s0_67_s0_67_s0_67():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('X', [5], 1.0)], num_qubits=2)

def test_from_sparse_list_no_checks_s0_68_s0_68_s0_68():
    spo = SparsePauliOp.from_sparse_list([('XX', [0, 0], 1.0)], num_qubits=2, do_checks=False)
    assert spo.size == 1

def test_to_list_s0_69_s0_69_s0_69():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    result = op.to_list()
    assert len(result) == 2
    assert result[0][0] == 'XI'
    np.testing.assert_allclose(result[0][1], 1)
    assert result[1][0] == 'IZ'
    np.testing.assert_allclose(result[1][1], 2)

def test_to_list_array_s0_70_s0_70_s0_70():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    result = op.to_list(array=True)
    assert isinstance(result, np.ndarray)
    assert len(result) == 2

def test_to_matrix_sparse_s0_71_s0_71_s0_71():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    mat = op.to_matrix(sparse=True)
    assert isinstance(mat, csr_matrix)
    np.testing.assert_allclose(mat.toarray(), op.to_matrix())

def test_to_operator_s0_72_s0_72_s0_72():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    operator = op.to_operator()
    assert isinstance(operator, Operator)
    np.testing.assert_allclose(operator.data, op.to_matrix())

def test_label_iter_s0_73_s0_73_s0_73():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    items = list(op.label_iter())
    assert len(items) == 2
    assert items[0][0] == 'XI'
    np.testing.assert_allclose(items[0][1], 1)

def test_matrix_iter_s0_74_s0_74_s0_74():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    mats = list(op.matrix_iter())
    assert len(mats) == 2
    np.testing.assert_allclose(mats[0], op[0].to_matrix())

def test_matrix_iter_sparse_s0_75_s0_75_s0_75():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    mats = list(op.matrix_iter(sparse=True))
    assert len(mats) == 2
    assert isinstance(mats[0], csr_matrix)

def test_is_unitary_true_s0_76_s0_76_s0_76():
    op = SparsePauliOp('X', 1)
    assert op.is_unitary()

def test_is_unitary_false_s0_77_s0_77_s0_77():
    op = SparsePauliOp('X', 2)
    assert not op.is_unitary()

def test_is_unitary_sum_of_paulis_s0_78_s0_78_s0_78():
    op = SparsePauliOp(['X', 'Z'], [1 / np.sqrt(2), 1 / np.sqrt(2)])
    assert op.is_unitary()

def test_noncommutation_graph_s0_79_s0_79_s0_79():
    op = SparsePauliOp(['XI', 'IZ', 'ZZ'])
    graph = op.noncommutation_graph(qubit_wise=False)
    assert graph.num_nodes() == 3

def test_noncommutation_graph_qubit_wise_s0_80_s0_80_s0_80():
    op = SparsePauliOp(['XI', 'IZ', 'ZZ'])
    graph = op.noncommutation_graph(qubit_wise=True)
    assert graph.num_nodes() == 3

def test_group_commuting_s0_81_s0_81_s0_81():
    op = SparsePauliOp(['XI', 'IZ', 'ZZ'])
    groups = op.group_commuting()
    assert len(groups) >= 1
    total = sum((g.size for g in groups))
    assert total == op.size

def test_group_commuting_qubit_wise_s0_82_s0_82_s0_82():
    op = SparsePauliOp(['XI', 'IZ', 'ZZ'])
    groups = op.group_commuting(qubit_wise=True)
    assert len(groups) >= 1
    total = sum((g.size for g in groups))
    assert total == op.size

def test_parameters_empty_s0_83_s0_83_s0_83():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    assert len(op.parameters) == 0

def test_parameters_with_parameter_s0_84_s0_84_s0_84():
    theta = Parameter('theta')
    op = SparsePauliOp(['XI', 'IZ'], [theta, 2])
    assert theta in op.parameters
    assert len(op.parameters) == 1

def test_assign_parameters_dict_s0_85_s0_85_s0_85():
    theta = Parameter('theta')
    op = SparsePauliOp(['XI', 'IZ'], [theta, 2])
    bound = op.assign_parameters({theta: 3.0})
    np.testing.assert_allclose(bound.coeffs, [3.0, 2.0])
    assert len(bound.parameters) == 0

def test_assign_parameters_sequence_s0_86_s0_86_s0_86():
    theta = Parameter('theta')
    op = SparsePauliOp(['XI', 'IZ'], [theta, 2])
    bound = op.assign_parameters([3.0])
    np.testing.assert_allclose(bound.coeffs, [3.0, 2.0])

def test_assign_parameters_inplace_s0_87_s0_87_s0_87():
    theta = Parameter('theta')
    op = SparsePauliOp(['XI', 'IZ'], [theta, 2])
    result = op.assign_parameters({theta: 3.0}, inplace=True)
    assert result is None
    np.testing.assert_allclose(op.coeffs, [3.0, 2.0])

def test_assign_parameters_sequence_wrong_length_s0_88_s0_88_s0_88():
    theta = Parameter('theta')
    op = SparsePauliOp(['XI', 'IZ'], [theta, 2])
    with pytest.raises(ValueError):
        op.assign_parameters([1.0, 2.0])

def test_apply_layout_none_s0_89_s0_89_s0_89():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    result = op.apply_layout(None)
    assert result == op

def test_apply_layout_identity_s0_90_s0_90_s0_90():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    result = op.apply_layout([0, 1])
    assert result == op

def test_apply_layout_swap_s0_91_s0_91_s0_91():
    op = SparsePauliOp(['XI'], [1])
    result = op.apply_layout([1, 0])
    assert result.paulis == PauliList(['IX'])

def test_apply_layout_num_qubits_s0_92_s0_92_s0_92():
    op = SparsePauliOp(['XI'], [1])
    result = op.apply_layout([0, 1], num_qubits=3)
    assert result.num_qubits == 3

def test_apply_layout_num_qubits_too_small_s0_93_s0_93_s0_93():
    op = SparsePauliOp(['XI', 'IZ'], [1, 2])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 1], num_qubits=1)

def test_apply_layout_invalid_indices_s0_94_s0_94_s0_94():
    op = SparsePauliOp(['XI'], [1])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 5])

def test_apply_layout_duplicate_indices_s0_95_s0_95_s0_95():
    op = SparsePauliOp(['XI'], [1])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 0])

def test_sparsify_label_identity_s0_96_s0_96_s0_96():
    assert sparsify_label('III') == ('', [])
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli, PauliList, SparsePauliOp

def test_init_ignore_pauli_phase_requires_pauli_list_s1_1_s0_97_s0_97():
    with pytest.raises(QiskitError):
        SparsePauliOp(['X', 'Z'], ignore_pauli_phase=True)

def test_init_ignore_pauli_phase_with_pauli_list_keeps_phase_s1_2_s0_98_s0_98():
    pl = PauliList(['-X', 'iZ'])
    op = SparsePauliOp(pl, [1.0, 2.0], ignore_pauli_phase=True)
    assert op.paulis.phase.tolist() == pl.phase.tolist()
    assert np.allclose(op.coeffs, [1.0, 2.0])

def test_init_from_sparse_pauli_op_with_explicit_coeffs_s1_3_s0_99_s0_99():
    base = SparsePauliOp(['X', 'Z'], [1.0, 2.0])
    op = SparsePauliOp(base, [3.0, 4.0])
    assert op.paulis == base.paulis
    assert np.allclose(op.coeffs, [3.0, 4.0])

def test_init_from_sparse_pauli_op_default_coeffs_s1_4_s0_100_s0_100():
    base = SparsePauliOp(['X', 'Z'], [1.0, 2.0])
    op = SparsePauliOp(base)
    assert np.allclose(op.coeffs, [1.0, 2.0])

def test_init_scalar_coeff_s1_5_s0_101_s0_101():
    op = SparsePauliOp(['X', 'Z'], 2.0)
    assert np.allclose(op.coeffs, [2.0, 2.0])

def test_init_coeff_shape_mismatch_raises_s1_6_s0_102_s0_102():
    with pytest.raises((QiskitError, ValueError)):
        SparsePauliOp(['X', 'Z'], [1.0, 2.0, 3.0])

def test_init_phase_conversion_s1_7_s0_103_s0_103():
    op = SparsePauliOp(['-X', 'iZ'], [1.0, 1.0])
    assert np.allclose(op.coeffs, [-1.0, 1j])
    assert op.paulis.phase.tolist() == [0, 0]

def test_array_copy_false_raises_s1_8_s0_104_s0_104():
    op = SparsePauliOp(['X'])
    with pytest.raises(ValueError):
        np.array(op, copy=False)

def test_array_dtype_conversion_s1_9_s0_105_s0_105():
    op = SparsePauliOp(['X'], [1.0])
    arr = np.array(op, dtype=complex)
    assert arr.dtype == complex
    assert np.allclose(arr, op.to_matrix())

def test_eq_different_dtype_not_equal_s1_10_s0_106_s0_106():
    op1 = SparsePauliOp(['X'], np.array([1.0], dtype=complex))
    op2 = SparsePauliOp(['X'], np.array([1.0], dtype=object))
    assert op1 != op2

def test_eq_object_dtype_s1_11_s0_107_s0_107():
    p = Parameter('a')
    op1 = SparsePauliOp(['X'], [p])
    op2 = SparsePauliOp(['X'], [p])
    assert op1 == op2

def test_equiv_different_num_qubits_s1_12_s0_108_s0_108():
    op1 = SparsePauliOp(['X'])
    op2 = SparsePauliOp(['XI'])
    assert not op1.equiv(op2)

def test_paulis_setter_wrong_num_qubits_s1_13_s0_109_s0_109():
    op = SparsePauliOp(['XI'])
    with pytest.raises(ValueError):
        op.paulis = PauliList(['X'])

def test_paulis_setter_wrong_length_s1_14_s0_110_s0_110():
    op = SparsePauliOp(['XI', 'ZI'])
    with pytest.raises(ValueError):
        op.paulis = PauliList(['XI'])

def test_paulis_setter_phase_absorbed_s1_15_s0_111_s0_111():
    op = SparsePauliOp(['XI'], [1.0])
    op.paulis = PauliList(['-XI'])
    assert np.allclose(op.coeffs, [-1.0])
    assert op.paulis.phase.tolist() == [0]

def test_getitem_int_returns_single_s1_16_s0_112_s0_112():
    op = SparsePauliOp(['XI', 'ZI'], [1.0, 2.0])
    sub = op[0]
    assert sub.size == 1
    assert np.allclose(sub.coeffs, [1.0])

def test_conjugate_and_transpose_and_adjoint_s1_17_s0_113_s0_113():
    op = SparsePauliOp(['XI', 'YI'], [1.0, 2j])
    conj = op.conjugate()
    trans = op.transpose()
    adj = op.adjoint()
    assert np.allclose(conj.to_matrix(), op.to_matrix().conj())
    assert np.allclose(trans.to_matrix(), op.to_matrix().T)
    assert np.allclose(adj.to_matrix(), op.to_matrix().conj().T)

def test_tensor_and_expand_s1_18_s0_114_s0_114():
    op1 = SparsePauliOp(['X'], [1.0])
    op2 = SparsePauliOp(['Z'], [2.0])
    t = op1.tensor(op2)
    e = op1.expand(op2)
    assert np.allclose(t.to_matrix(), np.kron(op1.to_matrix(), op2.to_matrix()))
    assert np.allclose(e.to_matrix(), np.kron(op2.to_matrix(), op1.to_matrix()))

def test_multiply_by_zero_s1_19_s0_115_s0_115():
    op = SparsePauliOp(['XI', 'ZI'], [1.0, 2.0])
    res = op * 0
    assert res.size == 1
    assert np.allclose(res.coeffs, [0.0])
    assert res.paulis[0] == Pauli('II')

def test_multiply_invalid_type_raises_s1_20_s0_116_s0_116():
    op = SparsePauliOp(['X'], [1.0])
    with pytest.raises(QiskitError):
        op._multiply('not a number')

def test_is_unitary_true_and_false_s1_21_s0_117_s0_117():
    assert SparsePauliOp(['X'], [1.0]).is_unitary()
    assert not SparsePauliOp(['X'], [2.0]).is_unitary()
    assert not SparsePauliOp(['X', 'Z'], [1.0, 1.0]).is_unitary()

def test_simplify_combines_duplicates_s1_22_s0_118_s0_118():
    op = SparsePauliOp(['X', 'X', 'Z'], [1.0, 2.0, 3.0])
    simp = op.simplify()
    assert simp.size == 2
    assert np.allclose(sorted(simp.coeffs.real), [3.0, 3.0])

def test_simplify_all_zero_s1_23_s0_119_s0_119():
    op = SparsePauliOp(['X', 'Z'], [0.0, 0.0])
    simp = op.simplify()
    assert simp.size == 1
    assert np.allclose(simp.coeffs, [0.0])
    assert simp.paulis[0] == Pauli('I')

def test_simplify_with_parameters_s1_24_s0_120_s0_120():
    p = Parameter('p')
    op = SparsePauliOp(['X', 'X'], [p, p])
    simp = op.simplify()
    assert simp.size == 1
    assert simp.coeffs[0] == 2 * p

def test_chop_removes_small_parts_s1_25_s0_121_s0_121():
    op = SparsePauliOp(['X', 'Z'], [1e-16 + 1j, 1.0 + 1e-16j])
    chopped = op.chop(tol=1e-14)
    assert chopped.size == 2
    assert np.allclose(chopped.coeffs, [1j, 1.0])

def test_chop_all_removed_s1_26_s0_122_s0_122():
    op = SparsePauliOp(['X', 'Z'], [1e-16, 1e-16j])
    chopped = op.chop(tol=1e-14)
    assert chopped.size == 1
    assert np.allclose(chopped.coeffs, [0.0])

def test_sum_empty_raises_s1_27_s0_123_s0_123():
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([])

def test_sum_non_sparse_raises_s1_28_s0_124_s0_124():
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([SparsePauliOp(['X']), 'not an op'])

def test_sum_mismatched_qubits_raises_s1_29_s0_125_s0_125():
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([SparsePauliOp(['X']), SparsePauliOp(['XI'])])

def test_sum_valid_s1_30_s0_126_s0_126():
    op1 = SparsePauliOp(['X'], [1.0])
    op2 = SparsePauliOp(['Z'], [2.0])
    total = SparsePauliOp.sum([op1, op2])
    assert total.size == 2
    assert np.allclose(total.coeffs, [1.0, 2.0])

def test_from_operator_roundtrip_s1_31_s0_127_s0_127():
    op = SparsePauliOp(['XI', 'ZI'], [1.0, 2.0])
    recovered = SparsePauliOp.from_operator(Operator(op.to_matrix()))
    assert recovered.equiv(op)

def test_from_operator_non_operator_input_s1_32_s0_128_s0_128():
    mat = np.eye(2)
    recovered = SparsePauliOp.from_operator(mat)
    assert recovered.equiv(SparsePauliOp(['I'], [1.0]))

def test_from_list_empty_without_num_qubits_raises_s1_33_s0_129_s0_129():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([])

def test_from_list_empty_with_num_qubits_s1_34_s0_130_s0_130():
    op = SparsePauliOp.from_list([], num_qubits=3)
    assert op.num_qubits == 3
    assert op.size == 1
    assert np.allclose(op.coeffs, [0.0])

def test_from_list_num_qubits_mismatch_raises_s1_35_s0_131_s0_131():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([('XI', 1.0)], num_qubits=3)

def test_from_list_with_parameter_dtype_s1_36_s0_132_s0_132():
    p = Parameter('p')
    op = SparsePauliOp.from_list([('X', p)])
    assert op.coeffs.dtype == object
    assert op.coeffs[0] == p

def test_from_sparse_list_empty_s1_37_s0_133_s0_133():
    op = SparsePauliOp.from_sparse_list([], num_qubits=2)
    assert op.num_qubits == 2
    assert op.size == 1
    assert np.allclose(op.coeffs, [0.0])

def test_from_sparse_list_duplicate_indices_raises_s1_38_s0_134_s0_134():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('XX', [0, 0], 1.0)], num_qubits=2)

def test_from_sparse_list_index_out_of_range_raises_s1_39_s0_135_s0_135():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('X', [5], 1.0)], num_qubits=2)

def test_from_sparse_list_do_checks_false_allows_duplicates_s1_40_s0_136_s0_136():
    op = SparsePauliOp.from_sparse_list([('XX', [0, 0], 1.0)], num_qubits=2, do_checks=False)
    assert op.size == 1

def test_to_list_array_flag_s1_41_s0_137_s0_137():
    op = SparsePauliOp(['XI', 'ZI'], [1.0, 2.0])
    as_list = op.to_list()
    as_array = op.to_list(array=True)
    assert isinstance(as_list, list)
    assert isinstance(as_array, np.ndarray)
    assert as_array.dtype.names == ('labels', 'coeffs')

def test_to_sparse_list_roundtrip_s1_42_s0_138_s0_138():
    op = SparsePauliOp(['XIIZ', 'IYII'], [1.0, 2.0])
    sparse = op.to_sparse_list()
    recovered = SparsePauliOp.from_sparse_list(sparse, num_qubits=4)
    assert recovered.equiv(op)

def test_to_matrix_sparse_s1_43_s0_139_s0_139():
    op = SparsePauliOp(['XI', 'ZI'], [1.0, 2.0])
    dense = op.to_matrix()
    sparse = op.to_matrix(sparse=True)
    assert np.allclose(sparse.toarray(), dense)

def test_to_matrix_with_parameters_s1_44_s0_140_s0_140():
    p = Parameter('p')
    op = SparsePauliOp(['X'], [p])
    mat = op.to_matrix()
    assert mat.shape == (2, 2)

def test_label_iter_s1_45_s0_141_s0_141():
    op = SparsePauliOp(['XI', 'ZI'], [1.0, 2.0])
    items = list(op.label_iter())
    assert items[0][0] == 'XI'
    assert np.allclose(items[0][1], 1.0)
    assert items[1][0] == 'ZI'

def test_matrix_iter_s1_46_s0_142_s0_142():
    op = SparsePauliOp(['X'], [2.0])
    mats = list(op.matrix_iter())
    assert len(mats) == 1
    assert np.allclose(mats[0], 2.0 * Pauli('X').to_matrix())

def test_noncommutation_graph_s1_47_s0_143_s0_143():
    op = SparsePauliOp(['X', 'Z', 'Y'])
    graph = op.noncommutation_graph(qubit_wise=True)
    assert graph.num_nodes() == 3

def test_group_commuting_s1_48_s0_144_s0_144():
    op = SparsePauliOp(['X', 'Z', 'Y'])
    groups = op.group_commuting(qubit_wise=True)
    assert len(groups) >= 1
    total_size = sum((g.size for g in groups))
    assert total_size == 3

def test_parameters_property_s1_49_s0_145_s0_145():
    p = Parameter('p')
    q = Parameter('q')
    op = SparsePauliOp(['X', 'Z'], [p, q])
    params = op.parameters
    assert p in params
    assert q in params

def test_assign_parameters_dict_s1_50_s0_146_s0_146():
    p = Parameter('p')
    op = SparsePauliOp(['X', 'Z'], [p, 2.0])
    bound = op.assign_parameters({p: 3.0})
    assert np.allclose(bound.coeffs, [3.0, 2.0])
    assert bound.coeffs.dtype == complex

def test_assign_parameters_sequence_s1_51_s0_147_s0_147():
    p = Parameter('p')
    op = SparsePauliOp(['X'], [p])
    bound = op.assign_parameters([5.0])
    assert np.allclose(bound.coeffs, [5.0])

def test_assign_parameters_sequence_mismatch_raises_s1_52_s0_148_s0_148():
    p = Parameter('p')
    op = SparsePauliOp(['X'], [p])
    with pytest.raises(ValueError):
        op.assign_parameters([1.0, 2.0])

def test_assign_parameters_inplace_s1_53_s0_149_s0_149():
    p = Parameter('p')
    op = SparsePauliOp(['X'], [p])
    result = op.assign_parameters({p: 2.0}, inplace=True)
    assert result is None
    assert np.allclose(op.coeffs, [2.0])

def test_apply_layout_none_returns_copy_s1_54_s0_150_s0_150():
    op = SparsePauliOp(['XI'], [1.0])
    res = op.apply_layout(None)
    assert res == op
    assert res is not op

def test_apply_layout_num_qubits_too_small_raises_s1_55_s0_151_s0_151():
    op = SparsePauliOp(['XI'], [1.0])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 1], num_qubits=1)

def test_apply_layout_out_of_range_raises_s1_56_s0_152_s0_152():
    op = SparsePauliOp(['XI'], [1.0])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 5], num_qubits=2)

def test_apply_layout_duplicate_indices_raises_s1_57_s0_153_s0_153():
    op = SparsePauliOp(['XI'], [1.0])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 0], num_qubits=2)

def test_len_and_size_s1_58_s0_154_s0_154():
    op = SparsePauliOp(['X', 'Z', 'Y'])
    assert len(op) == 3
    assert op.size == 3

def test_settings_property_s1_59_s0_155_s0_155():
    op = SparsePauliOp(['X'], [1.0])
    settings = op.settings
    assert 'data' in settings
    assert 'coeffs' in settings
    assert settings['data'] == op.paulis
import numpy as np
from qiskit.quantum_info import SparsePauliOp

def test_argsort_ignores_phase_in_pauli_sort_s1_1_s0_156():
    labels = ['X', 'X', 'Z']
    coeffs = [1.0, 2.0, 3.0]
    op = SparsePauliOp(labels, coeffs)
    op.paulis[0].phase = 1
    op.paulis[1].phase = 0
    result = op.argsort(weight=False)
    assert list(result) == [1, 0, 2], f'Got {list(result)}'

# === Segment 1 ===
import pytest
from qiskit.quantum_info import SparsePauliOp
from qiskit.exceptions import QiskitError

def test_apply_layout_index_equal_to_num_qubits_raises_s1_1():
    op = SparsePauliOp(['XI'], [1.0])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 2], num_qubits=2)
