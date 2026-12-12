# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import SparsePauliOp, sparsify_label
from qiskit.quantum_info.operators.symplectic.pauli import Pauli
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError

def test_init_basic_and_coeffs_s0_1():
    op = SparsePauliOp(['IX', 'XY', 'ZZ'], coeffs=[1.0, 2.0, -3.0])
    assert op.size == 3
    assert len(op) == 3
    assert op.num_qubits == 2
    np.testing.assert_allclose(op.coeffs, np.array([1.0, 2.0, -3.0]))
    assert op.paulis.to_labels() == ['IX', 'XY', 'ZZ']

def test_init_default_coeffs_ones_s0_2():
    op = SparsePauliOp(['X', 'Z'])
    np.testing.assert_allclose(op.coeffs, np.array([1.0, 1.0]))

def test_init_from_sparse_pauli_op_copies_coeffs_s0_3():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    op2 = SparsePauliOp(op)
    np.testing.assert_allclose(op2.coeffs, op.coeffs)
    assert op2.paulis == op.paulis

def test_init_ignore_pauli_phase_requires_pauli_list_s0_4():
    with pytest.raises(QiskitError):
        SparsePauliOp(['X'], ignore_pauli_phase=True)

def test_array_and_to_matrix_s0_5():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 1.0])
    mat = np.array(op)
    expected = np.array([[1, 1], [1, -1]], dtype=complex)
    np.testing.assert_allclose(mat, expected)
    np.testing.assert_allclose(op.to_matrix(), expected)

def test_array_copy_false_raises_s0_6():
    op = SparsePauliOp(['X'])
    with pytest.raises(ValueError):
        op.__array__(copy=False)

def test_repr_contains_labels_and_coeffs_s0_7():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    r = repr(op)
    assert 'SparsePauliOp(' in r
    assert 'coeffs=' in r

def test_eq_and_equiv_s0_8():
    a = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    b = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    c = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0 + 1e-12])
    assert a == b
    assert a.equiv(b)
    assert a.equiv(c)
    d = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 3.0])
    assert not a.equiv(d)

def test_settings_roundtrip_s0_9():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    s = op.settings
    assert 'data' in s and 'coeffs' in s
    op2 = SparsePauliOp(s['data'], s['coeffs'])
    assert op == op2

def test_paulis_setter_wrong_qubits_raises_s0_10():
    op = SparsePauliOp(['X', 'Z'])
    with pytest.raises(ValueError):
        op.paulis = PauliList(['XXX'])

def test_paulis_setter_wrong_size_raises_s0_11():
    op = SparsePauliOp(['X', 'Z'])
    with pytest.raises(ValueError):
        op.paulis = PauliList(['X'])

def test_coeffs_setter_s0_12():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    op.coeffs = [3.0, 4.0]
    np.testing.assert_allclose(op.coeffs, np.array([3.0, 4.0]))

def test_getitem_int_and_slice_s0_13():
    op = SparsePauliOp(['X', 'Y', 'Z'], coeffs=[1.0, 2.0, 3.0])
    sub = op[1]
    assert sub.size == 1
    np.testing.assert_allclose(sub.coeffs, np.array([2.0]))
    assert sub.paulis.to_labels() == ['Y']
    sub2 = op[0:2]
    assert sub2.size == 2
    np.testing.assert_allclose(sub2.coeffs, np.array([1.0, 2.0]))

def test_tensor_and_expand_s0_14():
    a = SparsePauliOp(['X'], coeffs=[1.0])
    b = SparsePauliOp(['Z'], coeffs=[2.0])
    t = a.tensor(b)
    np.testing.assert_allclose(t.to_matrix(), np.kron(a.to_matrix(), b.to_matrix()), atol=1e-12)
    e = a.expand(b)
    np.testing.assert_allclose(e.to_matrix(), np.kron(b.to_matrix(), a.to_matrix()), atol=1e-12)

def test_add_and_multiply_s0_15():
    a = SparsePauliOp(['X'], coeffs=[1.0])
    b = SparsePauliOp(['Z'], coeffs=[2.0])
    s = a + b
    np.testing.assert_allclose(s.to_matrix(), a.to_matrix() + b.to_matrix(), atol=1e-12)
    m = a * 3.0
    np.testing.assert_allclose(m.to_matrix(), 3.0 * a.to_matrix(), atol=1e-12)

def test_multiply_zero_s0_16():
    a = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    z = a * 0
    assert z.size == 1
    np.testing.assert_allclose(z.coeffs, np.array([0j]))
    assert z.paulis.to_labels() == ['I']

def test_multiply_invalid_raises_s0_17():
    a = SparsePauliOp(['X'])
    with pytest.raises(QiskitError):
        a._multiply('not a number')

def test_is_unitary_s0_18():
    a = SparsePauliOp(['X'], coeffs=[1.0])
    assert a.is_unitary()
    b = SparsePauliOp(['X'], coeffs=[2.0])
    assert not b.is_unitary()

def test_simplify_combines_duplicates_s0_19():
    a = SparsePauliOp(['X', 'X', 'Z'], coeffs=[1.0, 2.0, 3.0])
    s = a.simplify()
    assert s.size == 2
    labels = s.paulis.to_labels()
    assert 'X' in labels and 'Z' in labels
    idx = labels.index('X')
    np.testing.assert_allclose(s.coeffs[idx], 3.0)

def test_simplify_removes_zeros_s0_20():
    a = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 0.0])
    s = a.simplify()
    assert s.size == 1
    assert s.paulis.to_labels() == ['X']

def test_simplify_all_zero_s0_21():
    a = SparsePauliOp(['X', 'Z'], coeffs=[0.0, 0.0])
    s = a.simplify()
    assert s.size == 1
    np.testing.assert_allclose(s.coeffs, np.array([0j]))
    assert s.paulis.to_labels() == ['I']

def test_argsort_and_sort_s0_22():
    a = SparsePauliOp(['Z', 'X', 'Y'], coeffs=[3.0, 1.0, 2.0])
    idx = a.argsort()
    assert len(idx) == 3
    s = a.sort()
    assert s.size == 3
    np.testing.assert_allclose(s.coeffs, np.array([1.0, 2.0, 3.0]))

def test_chop_s0_23():
    a = SparsePauliOp(['X', 'Z'], coeffs=[1e-20, 1.0])
    c = a.chop(tol=1e-14)
    assert c.size == 1
    assert c.paulis.to_labels() == ['Z']
    np.testing.assert_allclose(c.coeffs, np.array([1.0]))

def test_chop_all_removed_s0_24():
    a = SparsePauliOp(['X', 'Z'], coeffs=[1e-20, 1e-20])
    c = a.chop(tol=1e-14)
    assert c.size == 1
    np.testing.assert_allclose(c.coeffs, np.array([0j]))

def test_sum_static_s0_25():
    a = SparsePauliOp(['X'], coeffs=[1.0])
    b = SparsePauliOp(['Z'], coeffs=[2.0])
    s = SparsePauliOp.sum([a, b])
    np.testing.assert_allclose(s.to_matrix(), a.to_matrix() + b.to_matrix(), atol=1e-12)

def test_sum_empty_raises_s0_26():
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([])

def test_sum_invalid_type_raises_s0_27():
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([SparsePauliOp(['X']), 'not an op'])

def test_from_operator_roundtrip_s0_28():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    mat = op.to_matrix()
    spo = SparsePauliOp.from_operator(Operator(mat))
    np.testing.assert_allclose(spo.to_matrix(), mat, atol=1e-12)

def test_from_list_basic_s0_29():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 2.0)])
    assert op.size == 2
    np.testing.assert_allclose(op.coeffs, np.array([1.0, 2.0]))

def test_from_list_empty_with_num_qubits_s0_30():
    op = SparsePauliOp.from_list([], num_qubits=2)
    assert op.size == 1
    assert op.paulis.to_labels() == ['II']
    np.testing.assert_allclose(op.coeffs, np.array([0j]))

def test_from_list_empty_no_num_qubits_raises_s0_31():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([])

def test_from_list_num_qubits_mismatch_raises_s0_32():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([('X', 1.0)], num_qubits=2)

def test_from_sparse_list_duplicate_indices_raises_s0_33():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('XX', [0, 0], 1.0)], num_qubits=2)

def test_from_sparse_list_index_out_of_range_raises_s0_34():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('X', [5], 1.0)], num_qubits=2)

def test_from_sparse_list_empty_s0_35():
    op = SparsePauliOp.from_sparse_list([], num_qubits=2)
    assert op.size == 1
    assert op.paulis.to_labels() == ['II']

def test_to_list_and_array_s0_36():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    lst = op.to_list()
    assert lst == [('X', 1.0), ('Z', 2.0)]
    arr = op.to_list(array=True)
    assert arr.dtype.names == ('labels', 'coeffs')
    assert arr['labels'].tolist() == ['X', 'Z']

def test_to_matrix_sparse_s0_37():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 1.0])
    dense = op.to_matrix()
    sparse = op.to_matrix(sparse=True)
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)

def test_to_operator_s0_38():
    op = SparsePauliOp(['X'], coeffs=[1.0])
    o = op.to_operator()
    np.testing.assert_allclose(o.data, op.to_matrix(), atol=1e-12)

def test_label_iter_s0_39():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    items = list(op.label_iter())
    assert items == [('X', 1.0), ('Z', 2.0)]
    assert op.label_iter()[0] == ('X', 1.0)

def test_matrix_iter_s0_40():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    mats = list(op.matrix_iter())
    assert len(mats) == 2
    np.testing.assert_allclose(mats[0], Pauli('X').to_matrix(), atol=1e-12)
    np.testing.assert_allclose(mats[1], 2.0 * Pauli('Z').to_matrix(), atol=1e-12)

def test_noncommutation_graph_s0_41():
    op = SparsePauliOp(['X', 'Z', 'Y'], coeffs=[1.0, 1.0, 1.0])
    g = op.noncommutation_graph(qubit_wise=True)
    assert g.num_nodes() == 3

def test_group_commuting_s0_42():
    op = SparsePauliOp(['X', 'Z', 'Y'], coeffs=[1.0, 1.0, 1.0])
    groups = op.group_commuting(qubit_wise=True)
    total = sum((g.size for g in groups))
    assert total == 3

def test_parameters_and_assign_parameters_s0_43():
    p = Parameter('p')
    op = SparsePauliOp(['X', 'Z'], coeffs=[p, 2.0])
    assert len(op.parameters) == 1
    bound = op.assign_parameters({p: 3.0})
    np.testing.assert_allclose(bound.coeffs, np.array([3.0, 2.0]))
    op.assign_parameters({p: 5.0}, inplace=True)
    np.testing.assert_allclose(op.coeffs, np.array([5.0, 2.0]))

def test_assign_parameters_sequence_mismatch_raises_s0_44():
    p = Parameter('p')
    op = SparsePauliOp(['X'], coeffs=[p])
    with pytest.raises(ValueError):
        op.assign_parameters([1.0, 2.0])

def test_apply_layout_none_s0_45():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    out = op.apply_layout(None)
    assert out == op

def test_apply_layout_permutation_s0_46():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    out = op.apply_layout([1, 0], num_qubits=2)
    assert out.paulis.to_labels() == ['ZX']

def test_apply_layout_too_small_raises_s0_47():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 1], num_qubits=1)

def test_apply_layout_duplicate_raises_s0_48():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 0], num_qubits=2)

def test_apply_layout_out_of_range_raises_s0_49():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 5], num_qubits=2)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import SparsePauliOp
from qiskit.quantum_info.operators.symplectic.pauli import Pauli
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError

def test_simplify_combines_duplicate_terms_s1_1():
    op = SparsePauliOp(['X', 'Z', 'X', 'Z'], coeffs=[1.0, 2.0, 3.0, -2.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('X')
    assert np.isclose(simplified.coeffs[0], 4.0)

def test_simplify_cancels_to_zero_s1_2():
    op = SparsePauliOp(['X', 'Z', 'X', 'Z'], coeffs=[1.0, 2.0, -1.0, -2.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('I')
    assert np.isclose(simplified.coeffs[0], 0.0)

def test_simplify_removes_small_coefficients_s1_3():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1e-20, 1.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('Z')
    assert np.isclose(simplified.coeffs[0], 1.0)

def test_simplify_atol_keeps_larger_terms_s1_4():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.001, 1.0])
    simplified = op.simplify(atol=0.01)
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('Z')

def test_simplify_preserves_distinct_terms_s1_5():
    op = SparsePauliOp(['X', 'Y', 'Z'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    assert simplified.size == 3
    labels = {str(p) for p in simplified.paulis}
    assert labels == {'X', 'Y', 'Z'}

def test_simplify_multi_qubit_combines_s1_6():
    op = SparsePauliOp(['IX', 'XI', 'IX'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    assert simplified.size == 2
    mapping = {str(p): c for p, c in zip(simplified.paulis, simplified.coeffs)}
    assert np.isclose(mapping['IX'], 4.0)
    assert np.isclose(mapping['XI'], 2.0)

def test_simplify_returns_sparse_pauli_op_s1_7():
    op = SparsePauliOp(['X', 'X'], coeffs=[1.0, 1.0])
    simplified = op.simplify()
    assert isinstance(simplified, SparsePauliOp)

def test_simplify_does_not_mutate_original_s1_8():
    op = SparsePauliOp(['X', 'X'], coeffs=[1.0, 1.0])
    _ = op.simplify()
    assert op.size == 2

def test_paulis_getter_returns_pauli_list_s1_9():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    paulis = op.paulis
    assert isinstance(paulis, PauliList)
    assert len(paulis) == 2
    assert paulis[0] == Pauli('X')
    assert paulis[1] == Pauli('Z')

def test_paulis_setter_updates_paulis_s1_10():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    op.paulis = PauliList(['Y', 'I'])
    assert op.paulis[0] == Pauli('Y')
    assert op.paulis[1] == Pauli('I')
    assert np.isclose(op.coeffs[0], 1.0)
    assert np.isclose(op.coeffs[1], 2.0)

def test_paulis_setter_with_list_s1_11():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    op.paulis = ['Y', 'I']
    assert op.paulis[0] == Pauli('Y')
    assert op.paulis[1] == Pauli('I')

def test_setitem_invalid_value_raises_s1_12():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    with pytest.raises((QiskitError, TypeError, ValueError)):
        op[0] = 'not-a-tuple'

def test_setitem_out_of_range_raises_s1_13():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    with pytest.raises((QiskitError, IndexError)):
        op[5] = ('Y', 1.0)

def test_simplify_equiv_to_original_s1_14():
    op = SparsePauliOp(['X', 'Z', 'X'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    assert simplified.equiv(op)

def test_simplify_matrix_equivalence_s1_15():
    op = SparsePauliOp(['X', 'Z', 'X'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    np.testing.assert_allclose(simplified.to_matrix(), op.to_matrix(), atol=1e-12)

def test_simplify_complex_coeffs_s1_16():
    op = SparsePauliOp(['X', 'X'], coeffs=[1.0 + 1j, 1.0 - 1j])
    simplified = op.simplify()
    assert simplified.size == 1
    assert np.isclose(simplified.coeffs[0], 2.0 + 0j)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import SparsePauliOp
from qiskit.quantum_info.operators.symplectic.pauli import Pauli
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError

def test_simplify_combines_duplicate_terms_s2_1():
    op = SparsePauliOp(['X', 'Z', 'X', 'Z'], coeffs=[1.0, 2.0, 3.0, -2.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('X')
    assert np.isclose(simplified.coeffs[0], 4.0)

def test_simplify_cancels_to_zero_s2_2():
    op = SparsePauliOp(['X', 'Z', 'X', 'Z'], coeffs=[1.0, 2.0, -1.0, -2.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('I')
    assert np.isclose(simplified.coeffs[0], 0.0)

def test_simplify_removes_small_coefficients_s2_3():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1e-20, 1.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('Z')
    assert np.isclose(simplified.coeffs[0], 1.0)

def test_simplify_atol_keeps_larger_terms_s2_4():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.001, 1.0])
    simplified = op.simplify(atol=0.01)
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('Z')

def test_simplify_preserves_distinct_terms_s2_5():
    op = SparsePauliOp(['X', 'Y', 'Z'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    assert simplified.size == 3
    labels = {str(p) for p in simplified.paulis}
    assert labels == {'X', 'Y', 'Z'}

def test_simplify_multi_qubit_combines_s2_6():
    op = SparsePauliOp(['IX', 'XI', 'IX'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    assert simplified.size == 2
    mapping = {str(p): c for p, c in zip(simplified.paulis, simplified.coeffs)}
    assert np.isclose(mapping['IX'], 4.0)
    assert np.isclose(mapping['XI'], 2.0)

def test_simplify_returns_sparse_pauli_op_s2_7():
    op = SparsePauliOp(['X', 'X'], coeffs=[1.0, 1.0])
    simplified = op.simplify()
    assert isinstance(simplified, SparsePauliOp)

def test_simplify_does_not_mutate_original_s2_8():
    op = SparsePauliOp(['X', 'X'], coeffs=[1.0, 1.0])
    _ = op.simplify()
    assert op.size == 2

def test_paulis_getter_returns_pauli_list_s2_9():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    paulis = op.paulis
    assert isinstance(paulis, PauliList)
    assert len(paulis) == 2
    assert paulis[0] == Pauli('X')
    assert paulis[1] == Pauli('Z')

def test_paulis_setter_updates_paulis_s2_10():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    op.paulis = PauliList(['Y', 'I'])
    assert op.paulis[0] == Pauli('Y')
    assert op.paulis[1] == Pauli('I')
    assert np.isclose(op.coeffs[0], 1.0)
    assert np.isclose(op.coeffs[1], 2.0)

def test_paulis_setter_with_list_s2_11():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    op.paulis = ['Y', 'I']
    assert op.paulis[0] == Pauli('Y')
    assert op.paulis[1] == Pauli('I')

def test_setitem_invalid_value_raises_s2_12():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    with pytest.raises((QiskitError, TypeError, ValueError)):
        op[0] = 'not-a-tuple'

def test_setitem_out_of_range_raises_s2_13():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 2.0])
    with pytest.raises((QiskitError, IndexError)):
        op[5] = SparsePauliOp(['Y'], coeffs=[1.0])

def test_simplify_equiv_to_original_s2_14():
    op = SparsePauliOp(['X', 'Z', 'X'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    assert simplified.equiv(op)

def test_simplify_matrix_equivalence_s2_15():
    op = SparsePauliOp(['X', 'Z', 'X'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    np.testing.assert_allclose(simplified.to_matrix(), op.to_matrix(), atol=1e-12)

def test_simplify_complex_coeffs_s2_16():
    op = SparsePauliOp(['X', 'X'], coeffs=[1.0 + 1j, 1.0 - 1j])
    simplified = op.simplify()
    assert simplified.size == 1
    assert np.isclose(simplified.coeffs[0], 2.0 + 0j)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import SparsePauliOp
from qiskit.quantum_info.operators.symplectic.pauli import Pauli
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError

def test_simplify_combines_duplicate_terms_s3_1():
    op = SparsePauliOp(['X', 'Z', 'X', 'Z'], coeffs=[1.0, 2.0, 3.0, -2.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('X')
    assert np.isclose(simplified.coeffs[0], 4.0)

def test_simplify_removes_zero_coefficients_s3_2():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 0.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('X')
    assert np.isclose(simplified.coeffs[0], 1.0)

def test_simplify_all_zero_returns_identity_zero_s3_3():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.0, 0.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('I')
    assert np.isclose(simplified.coeffs[0], 0.0)

def test_simplify_with_atol_rtol_s3_4():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 1e-10])
    simplified = op.simplify(atol=1e-08)
    assert simplified.size == 1
    assert simplified.paulis[0] == Pauli('X')

def test_simplify_preserves_matrix_s3_5():
    op = SparsePauliOp(['X', 'Z', 'X'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    np.testing.assert_allclose(simplified.to_matrix(), op.to_matrix(), atol=1e-12)

def test_simplify_identity_terms_combine_s3_6():
    op = SparsePauliOp(['I', 'I', 'X'], coeffs=[1.0, 2.0, 3.0])
    simplified = op.simplify()
    assert simplified.size == 2
    labels = {str(p): c for p, c in zip(simplified.paulis, simplified.coeffs)}
    assert np.isclose(labels['I'], 3.0)
    assert np.isclose(labels['X'], 3.0)

def test_transpose_flips_imaginary_part_s3_7():
    op = SparsePauliOp(['X', 'Y'], coeffs=[1.0, 1j])
    transposed = op.transpose()
    assert transposed.paulis == op.paulis
    np.testing.assert_allclose(transposed.coeffs, [1.0, -1j])

def test_transpose_matches_operator_transpose_s3_8():
    op = SparsePauliOp(['X', 'Y', 'Z'], coeffs=[1.0, 1j, 2.0 - 3j])
    np.testing.assert_allclose(op.transpose().to_matrix(), op.to_matrix().T, atol=1e-12)

def test_transpose_is_involution_s3_9():
    op = SparsePauliOp(['X', 'Y'], coeffs=[1.0, 1j])
    np.testing.assert_allclose(op.transpose().transpose().coeffs, op.coeffs)

def test_apply_layout_permutes_qubits_s3_10():
    op = SparsePauliOp(['IX', 'ZI'], coeffs=[1.0, 2.0])
    layout = [1, 0]
    result = op.apply_layout(layout)
    assert result.num_qubits == 2
    labels = {str(p): c for p, c in zip(result.paulis, result.coeffs)}
    assert np.isclose(labels['XI'], 1.0)
    assert np.isclose(labels['IZ'], 2.0)

def test_apply_layout_identity_s3_11():
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[1.0, 2.0])
    layout = [0, 1]
    result = op.apply_layout(layout)
    assert result.paulis == op.paulis
    np.testing.assert_allclose(result.coeffs, op.coeffs)

def test_apply_layout_preserves_matrix_under_permutation_s3_12():
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[1.0, 2.0])
    layout = [1, 0]
    result = op.apply_layout(layout)
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(result.to_matrix())), np.sort(np.linalg.eigvalsh(op.to_matrix())), atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import SparsePauliOp, sparsify_label
from qiskit.quantum_info.operators.symplectic.pauli import Pauli
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError

def test_fceg_r1_statevector_projector_via_pauli_expansion_s4_1():
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho_ref = np.outer(psi, psi.conj())
    op = SparsePauliOp.from_operator(Operator(rho_ref))
    mat = op.to_matrix()
    np.testing.assert_allclose(mat, rho_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat, mat, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(mat), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_mixed_density_matrix_roundtrip_s4_2():
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    op = SparsePauliOp.from_operator(Operator(rho))
    mat = op.to_matrix()
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat, mat.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(mat), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_adjoint_transpose_conjugate_identities_s4_3():
    rng = np.random.default_rng(11)
    d = 4
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    op = SparsePauliOp.from_operator(Operator(M))
    adj = op.adjoint()
    tr = op.transpose()
    cj = op.conjugate()
    np.testing.assert_allclose(adj.to_matrix(), M.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(tr.to_matrix(), M.T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(cj.to_matrix(), M.conj(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(adj.to_matrix(), cj.transpose().to_matrix(), rtol=1e-06, atol=1e-07)

def test_fceg_r1_tensor_expand_kron_consistency_s4_4():
    a = SparsePauliOp(['X', 'Z'], coeffs=[1.0 + 0.5j, -0.3j])
    b = SparsePauliOp(['Y', 'I'], coeffs=[0.7 - 0.2j, 1.1])
    t = a.tensor(b)
    e = a.expand(b)
    np.testing.assert_allclose(t.to_matrix(), np.kron(a.to_matrix(), b.to_matrix()), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(e.to_matrix(), np.kron(b.to_matrix(), a.to_matrix()), rtol=1e-06, atol=1e-07)

def test_fceg_r1_apply_layout_roundtrip_s4_5():
    op = SparsePauliOp(['XI', 'IZ', 'XY'], coeffs=[1.0, 0.5j, -0.25 + 0.1j])
    swapped = op.apply_layout([1, 0], num_qubits=2)
    back = swapped.apply_layout([1, 0], num_qubits=2)
    np.testing.assert_allclose(back.to_matrix(), op.to_matrix(), rtol=1e-06, atol=1e-07)
    P = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(swapped.to_matrix(), P @ op.to_matrix() @ P, rtol=1e-06, atol=1e-07)

def test_fceg_r1_simplify_combines_and_drops_s4_6():
    op = SparsePauliOp(['X', 'Z', 'X', 'Y'], coeffs=[1.0 + 0.5j, 2.0, 1.0 - 0.5j, 0.0])
    simp = op.simplify(atol=1e-10)
    labels = set(simp.paulis.to_labels())
    assert labels == {'X', 'Z'}
    coeff_map = dict(zip(simp.paulis.to_labels(), simp.coeffs))
    np.testing.assert_allclose(coeff_map['X'], 2.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(coeff_map['Z'], 2.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(simp.to_matrix(), op.to_matrix(), rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import SparsePauliOp, sparsify_label
from qiskit.quantum_info.operators.symplectic.pauli import Pauli
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError

def test_fceg_r2_to_matrix_dense_vs_sparse_cross_check_s5_1():
    """[O4] dense vs sparse to_matrix must agree exactly on complex coeffs."""
    rng = np.random.default_rng(42)
    labels = ['IX', 'XY', 'ZY', 'II']
    coeffs = rng.normal(size=4) + 1j * rng.normal(size=4)
    op = SparsePauliOp(labels, coeffs)
    dense = op.to_matrix(sparse=False)
    sparse = op.to_matrix(sparse=True)
    assert dense.shape == (4, 4)
    np.testing.assert_allclose(dense, sparse.toarray(), rtol=1e-09, atol=1e-10)
    ref = np.zeros((4, 4), dtype=complex)
    for lab, c in zip(labels, coeffs):
        ref += c * Operator(Pauli(lab)).data
    np.testing.assert_allclose(dense, ref, rtol=1e-09, atol=1e-10)

def test_fceg_r2_force_serial_matches_parallel_s5_2():
    """[O4] force_serial=True must match default parallel path."""
    rng = np.random.default_rng(7)
    labels = ['XZY', 'YIX', 'ZZZ', 'III', 'XYZ']
    coeffs = rng.normal(size=5) + 1j * rng.normal(size=5)
    op = SparsePauliOp(labels, coeffs)
    a = op.to_matrix(force_serial=True)
    b = op.to_matrix(force_serial=False)
    np.testing.assert_allclose(a, b, rtol=1e-09, atol=1e-10)

def test_fceg_r2_compose_adjoint_roundtrip_identity_s5_3():
    """[O3] compose with adjoint then simplify yields identity (unitary Pauli)."""
    op = SparsePauliOp(['X', 'Z'], [1.0 + 0j, 2.0 + 0j])
    prod = op.compose(op.adjoint()).simplify()
    assert prod.size == 1
    assert prod.paulis.to_labels() == ['I']
    np.testing.assert_allclose(prod.coeffs[0], 5.0, rtol=1e-09, atol=1e-10)

def test_fceg_r2_transpose_conjugate_adjoint_relations_s5_4():
    """[O3] adjoint == conjugate(transpose) and transpose(transpose)==id."""
    rng = np.random.default_rng(11)
    labels = ['XY', 'YZ', 'IX']
    coeffs = rng.normal(size=3) + 1j * rng.normal(size=3)
    op = SparsePauliOp(labels, coeffs)
    adj = op.adjoint()
    ct = op.conjugate().transpose()
    np.testing.assert_allclose(adj.coeffs, ct.coeffs, rtol=1e-09, atol=1e-10)
    assert adj.paulis == ct.paulis
    tt = op.transpose().transpose()
    np.testing.assert_allclose(tt.coeffs, op.coeffs, rtol=1e-09, atol=1e-10)

def test_fceg_r2_tensor_expand_asymmetric_qubit_order_s5_5():
    """[I5] tensor vs expand differ in qubit ordering for asymmetric ops."""
    a = SparsePauliOp(['X'], [1.0 + 0j])
    b = SparsePauliOp(['Z'], [2.0 + 0j])
    t = a.tensor(b)
    e = a.expand(b)
    assert t.paulis.to_labels() == ['XZ']
    assert e.paulis.to_labels() == ['ZX']
    np.testing.assert_allclose(t.coeffs, [2.0], rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(e.coeffs, [2.0], rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(t.to_matrix(), np.kron(a.to_matrix(), b.to_matrix()), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(e.to_matrix(), np.kron(b.to_matrix(), a.to_matrix()), rtol=1e-09, atol=1e-10)

def test_fceg_r2_simplify_threshold_boundary_s5_6():
    """[O4] simplify atol boundary: coeffs just below/above atol."""
    atol = 1e-06
    op = SparsePauliOp(['X', 'X', 'Z'], [1.0 + 0j, 5e-07 + 0j, 9e-07 + 0j])
    simp = op.simplify(atol=atol)
    labels = simp.paulis.to_labels()
    assert 'Z' not in labels
    assert 'X' in labels
    idx = labels.index('X')
    np.testing.assert_allclose(simp.coeffs[idx], 1.0 + 5e-07, rtol=1e-09, atol=1e-12)

def test_fceg_r2_chop_boundary_real_imag_s5_7():
    """[O4] chop zeroes real/imag parts below tol independently."""
    tol = 0.001
    op = SparsePauliOp(['X', 'Y', 'Z'], [0.0001 + 1j, 1.0 + 0.0001j, 0.0001 + 0.0001j])
    chopped = op.chop(tol=tol)
    labels = chopped.paulis.to_labels()
    assert 'Z' not in labels
    x_idx = labels.index('X')
    y_idx = labels.index('Y')
    np.testing.assert_allclose(chopped.coeffs[x_idx], 1j, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(chopped.coeffs[y_idx], 1.0 + 0j, rtol=1e-09, atol=1e-12)

def test_fceg_r2_from_sparse_list_duplicate_indices_raises_s5_8():
    """[O4] documented exception: duplicate indices in from_sparse_list."""
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('XX', [0, 0], 1.0)], num_qubits=2)
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('X', [5], 1.0)], num_qubits=2)

def test_fceg_r2_from_list_empty_and_num_qubits_contract_s5_9():
    """[O4] from_list empty requires num_qubits; mismatch raises."""
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([])
    op = SparsePauliOp.from_list([], num_qubits=3)
    assert op.num_qubits == 3
    assert op.paulis.to_labels() == ['III']
    np.testing.assert_allclose(op.coeffs, [0.0], rtol=1e-09, atol=1e-12)
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([('XX', 1.0)], num_qubits=3)
