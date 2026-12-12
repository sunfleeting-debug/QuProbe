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

def test_qsc_r1_adjoint_conjugates_complex_coeffs_s4_1():
    op = SparsePauliOp(['X', 'Y', 'Z'], coeffs=[1 + 2j, -0.5 + 0.25j, 3 - 4j])
    adj = op.adjoint()
    np.testing.assert_allclose(adj.coeffs, np.conj(op.coeffs), rtol=1e-12, atol=1e-12)
    assert adj.paulis == op.paulis
    np.testing.assert_allclose(adj.adjoint().coeffs, op.coeffs, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(adj.to_matrix(), op.to_matrix().conj().T, rtol=1e-10, atol=1e-12)
    assert not np.allclose(adj.coeffs, op.coeffs)

def test_qsc_r1_paulis_setter_phase_all_values_s4_2():
    op = SparsePauliOp(['I', 'I', 'I', 'I'], coeffs=[1 + 0j] * 4)
    new_paulis = PauliList(['I', 'I', 'I', 'I'])
    new_paulis.phase = np.array([0, 1, 2, 3], dtype=np.uint8)
    op.paulis = new_paulis
    expected = np.array([1 + 0j] * 4) * (-1j) ** np.array([0, 1, 2, 3])
    np.testing.assert_allclose(op.coeffs, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(op.coeffs[0], 1 + 0j, atol=1e-12)
    np.testing.assert_allclose(op.coeffs[1], -1j, atol=1e-12)
    np.testing.assert_allclose(op.coeffs[2], -1 + 0j, atol=1e-12)
    np.testing.assert_allclose(op.coeffs[3], 1j, atol=1e-12)

def test_qsc_r1_is_unitary_exact_semantics_s4_3():
    assert SparsePauliOp(['I']).is_unitary()
    assert SparsePauliOp(['X']).is_unitary()
    assert not SparsePauliOp(['X'], coeffs=[2.0]).is_unitary()
    assert SparsePauliOp(['X'], coeffs=[np.exp(1j * 0.37)]).is_unitary()
    assert not SparsePauliOp(['X', 'Z'], coeffs=[1.0, 1.0]).is_unitary()
    assert SparsePauliOp(['X', 'Z'], coeffs=[1 / np.sqrt(2), 1 / np.sqrt(2)]).is_unitary()
    op = SparsePauliOp(['X', 'Z'], coeffs=[1 / np.sqrt(2), 1 / np.sqrt(2)])
    mat = op.to_matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    op2 = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 1.0])
    mat2 = op2.to_matrix()
    assert not np.allclose(mat2 @ mat2.conj().T, np.eye(2), atol=1e-06)

def test_qsc_r1_is_unitary_tolerance_contract_s4_4():
    op = SparsePauliOp(['X'], coeffs=[1.0 + 0.001])
    assert not op.is_unitary()
    assert op.is_unitary(atol=0.01)

def test_qsc_r1_conjugate_reaches_transpose_and_conj_s4_5():
    op = SparsePauliOp(['X', 'Y', 'Z'], coeffs=[1 + 2j, -0.5 + 0.25j, 3 - 4j])
    conj = op.conjugate()
    count_y = op.paulis._count_y()
    minus = (-1.0) ** count_y
    expected = np.conj(op.coeffs * minus)
    np.testing.assert_allclose(conj.coeffs, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(conj.to_matrix(), op.to_matrix().conj(), rtol=1e-10, atol=1e-12)
    assert not np.allclose(conj.coeffs, op.coeffs)

def test_qsc_r1_conjugate_odd_y_sign_s4_6():
    op = SparsePauliOp(['Y'], coeffs=[1 + 1j])
    conj = op.conjugate()
    np.testing.assert_allclose(conj.coeffs, np.array([-1 + 1j]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(conj.to_matrix(), op.to_matrix().conj(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_transpose_exact_s4_7():
    op = SparsePauliOp(['X', 'Y', 'Z'], coeffs=[1 + 2j, -0.5 + 0.25j, 3 - 4j])
    tr = op.transpose()
    count_y = op.paulis._count_y()
    expected = op.coeffs * (-1.0) ** count_y
    np.testing.assert_allclose(tr.coeffs, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tr.to_matrix(), op.to_matrix().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensor_expand_complex_s4_8():
    a = SparsePauliOp(['X'], coeffs=[1 + 1j])
    b = SparsePauliOp(['Z'], coeffs=[2 - 0.5j])
    t = a.tensor(b)
    np.testing.assert_allclose(t.to_matrix(), np.kron(a.to_matrix(), b.to_matrix()), rtol=1e-10, atol=1e-12)
    e = a.expand(b)
    np.testing.assert_allclose(e.to_matrix(), np.kron(b.to_matrix(), a.to_matrix()), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(t.coeffs, np.array([(1 + 1j) * (2 - 0.5j)]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_simplify_complex_s4_9():
    op = SparsePauliOp(['X', 'X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j, 3 + 0.25j])
    simp = op.simplify()
    labels = simp.paulis.to_labels()
    coeff_map = dict(zip(labels, simp.coeffs))
    np.testing.assert_allclose(coeff_map['X'], 3 + 0.5j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(coeff_map['Z'], 3 + 0.25j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(simp.to_matrix(), op.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_simplify_all_zero_s4_10():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, -1 - 1j])
    simp = op.simplify()
    assert simp.size >= 1
    op2 = SparsePauliOp(['X', 'X'], coeffs=[1 + 1j, -1 - 1j])
    simp2 = op2.simplify()
    np.testing.assert_allclose(simp2.coeffs, np.array([0j]), atol=1e-12)
    assert simp2.paulis.to_labels() == ['I']

def test_qsc_r1_chop_complex_s4_11():
    op = SparsePauliOp(['X', 'Y', 'Z'], coeffs=[1e-16 + 1e-16j, 1 + 1e-16j, 1e-16 + 1j])
    chopped = op.chop(tol=1e-14)
    labels = chopped.paulis.to_labels()
    coeff_map = dict(zip(labels, chopped.coeffs))
    assert 'X' not in coeff_map
    np.testing.assert_allclose(coeff_map['Y'], 1 + 0j, atol=1e-12)
    np.testing.assert_allclose(coeff_map['Z'], 0 + 1j, atol=1e-12)

def test_qsc_r1_chop_all_removed_s4_12():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1e-16 + 1e-16j, 1e-16 - 1e-16j])
    chopped = op.chop(tol=1e-14)
    np.testing.assert_allclose(chopped.coeffs, np.array([0j]), atol=1e-12)
    assert chopped.paulis.to_labels() == ['I']

def test_qsc_r1_multiply_complex_scalar_s4_13():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    res = op._multiply(1j)
    np.testing.assert_allclose(res.coeffs, op.coeffs * 1j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.to_matrix(), 1j * op.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_multiply_zero_s4_14():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    res = op._multiply(0)
    np.testing.assert_allclose(res.coeffs, np.array([0j]), atol=1e-12)
    assert res.paulis.to_labels() == ['I']

def test_qsc_r1_multiply_invalid_s4_15():
    op = SparsePauliOp(['X'], coeffs=[1 + 1j])
    with pytest.raises(QiskitError):
        op._multiply('not a number')

def test_qsc_r1_add_complex_s4_16():
    a = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    b = SparsePauliOp(['Y', 'X'], coeffs=[0.5 + 0.25j, -1 + 0.75j])
    res = a._add(b)
    np.testing.assert_allclose(res.to_matrix(), a.to_matrix() + b.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_from_operator_roundtrip_complex_s4_17():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    op = Operator(A)
    spo = SparsePauliOp.from_operator(op)
    np.testing.assert_allclose(spo.to_matrix(), A, rtol=1e-08, atol=1e-10)

def test_qsc_r1_from_operator_roundtrip_2q_s4_18():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    op = Operator(A)
    spo = SparsePauliOp.from_operator(op)
    np.testing.assert_allclose(spo.to_matrix(), A, rtol=1e-08, atol=1e-10)

def test_qsc_r1_from_list_complex_s4_19():
    spo = SparsePauliOp.from_list([('X', 1 + 1j), ('Z', 2 - 0.5j)])
    np.testing.assert_allclose(spo.coeffs, np.array([1 + 1j, 2 - 0.5j]), rtol=1e-12, atol=1e-12)
    assert spo.paulis.to_labels() == ['X', 'Z']

def test_qsc_r1_from_list_empty_with_num_qubits_s4_20():
    spo = SparsePauliOp.from_list([], num_qubits=2)
    assert spo.num_qubits == 2
    np.testing.assert_allclose(spo.coeffs, np.array([0j]), atol=1e-12)

def test_qsc_r1_from_list_empty_no_num_qubits_raises_s4_21():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([])

def test_qsc_r1_from_sparse_list_duplicate_indices_raises_s4_22():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('XX', [0, 0], 1.0)], num_qubits=2)

def test_qsc_r1_from_sparse_list_index_out_of_range_raises_s4_23():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('X', [5], 1.0)], num_qubits=2)

def test_qsc_r1_to_list_roundtrip_s4_24():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    lst = spo.to_list()
    assert lst[0][0] == 'X'
    np.testing.assert_allclose(lst[0][1], 1 + 1j, rtol=1e-12, atol=1e-12)
    assert lst[1][0] == 'Z'
    np.testing.assert_allclose(lst[1][1], 2 - 0.5j, rtol=1e-12, atol=1e-12)
    arr = spo.to_list(array=True)
    assert arr['labels'][0] == 'X'
    np.testing.assert_allclose(arr['coeffs'], spo.coeffs, rtol=1e-12, atol=1e-12)

def test_qsc_r1_to_matrix_sparse_dense_agree_s4_25():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    dense = spo.to_matrix()
    sparse = spo.to_matrix(sparse=True)
    np.testing.assert_allclose(sparse.toarray(), dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_to_matrix_force_serial_s4_26():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    dense = spo.to_matrix()
    serial = spo.to_matrix(force_serial=True)
    np.testing.assert_allclose(serial, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_matrix_iter_s4_27():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    mats = list(spo.matrix_iter())
    assert len(mats) == 2
    np.testing.assert_allclose(mats[0], (1 + 1j) * Pauli('X').to_matrix(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mats[1], (2 - 0.5j) * Pauli('Z').to_matrix(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sum(mats), spo.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_label_iter_s4_28():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    items = list(spo.label_iter())
    assert items[0][0] == 'X'
    np.testing.assert_allclose(items[0][1], 1 + 1j, rtol=1e-12, atol=1e-12)
    assert items[1][0] == 'Z'
    np.testing.assert_allclose(items[1][1], 2 - 0.5j, rtol=1e-12, atol=1e-12)

def test_qsc_r1_group_commuting_s4_29():
    spo = SparsePauliOp(['X', 'Z', 'Y'], coeffs=[1 + 1j, 2 - 0.5j, 0.5 + 0.25j])
    groups = spo.group_commuting(qubit_wise=True)
    total = sum((g.size for g in groups))
    assert total == 3
    for g in groups:
        for i in range(g.size):
            for j in range(i + 1, g.size):
                assert g.paulis[i].commutes(g.paulis[j])

def test_qsc_r1_noncommutation_graph_s4_30():
    spo = SparsePauliOp(['X', 'Z', 'Y'], coeffs=[1 + 1j, 2 - 0.5j, 0.5 + 0.25j])
    graph = spo.noncommutation_graph(qubit_wise=True)
    assert graph.num_nodes() == 3

def test_qsc_r1_assign_parameters_inplace_s4_31():
    theta = Parameter('theta')
    spo = SparsePauliOp(['X'], coeffs=[theta + 1j])
    ret = spo.assign_parameters({theta: 2.0}, inplace=True)
    assert ret is None
    np.testing.assert_allclose(spo.coeffs[0], 2.0 + 1j, rtol=1e-12, atol=1e-12)

def test_qsc_r1_assign_parameters_sequence_mismatch_s4_32():
    theta = Parameter('theta')
    spo = SparsePauliOp(['X'], coeffs=[theta + 1j])
    with pytest.raises(ValueError):
        spo.assign_parameters([1.0, 2.0])

def test_qsc_r1_apply_layout_none_s4_33():
    spo = SparsePauliOp(['X'], coeffs=[1 + 1j])
    res = spo.apply_layout(None)
    np.testing.assert_allclose(res.coeffs, spo.coeffs, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_layout_duplicate_raises_s4_34():
    spo = SparsePauliOp(['X'], coeffs=[1 + 1j])
    with pytest.raises(QiskitError):
        spo.apply_layout([0, 0], num_qubits=2)

def test_qsc_r1_apply_layout_out_of_range_raises_s4_35():
    spo = SparsePauliOp(['X'], coeffs=[1 + 1j])
    with pytest.raises(QiskitError):
        spo.apply_layout([5], num_qubits=2)

def test_qsc_r1_sum_static_s4_36():
    a = SparsePauliOp(['X'], coeffs=[1 + 1j])
    b = SparsePauliOp(['Z'], coeffs=[2 - 0.5j])
    res = SparsePauliOp.sum([a, b])
    np.testing.assert_allclose(res.to_matrix(), a.to_matrix() + b.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_sum_empty_raises_s4_37():
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([])

def test_qsc_r1_sum_invalid_type_raises_s4_38():
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([SparsePauliOp(['X']), 'not an op'])

def test_qsc_r1_getitem_s4_39():
    spo = SparsePauliOp(['X', 'Z', 'Y'], coeffs=[1 + 1j, 2 - 0.5j, 0.5 + 0.25j])
    sub = spo[1]
    assert sub.paulis.to_labels() == ['Z']
    np.testing.assert_allclose(sub.coeffs, np.array([2 - 0.5j]), rtol=1e-12, atol=1e-12)
    sub2 = spo[0:2]
    assert sub2.paulis.to_labels() == ['X', 'Z']

def test_qsc_r1_eq_and_equiv_s4_40():
    a = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    b = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    assert a == b
    assert a.equiv(b)
    c = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j + 1e-12])
    assert a.equiv(c)
    d = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j + 0.001])
    assert not a.equiv(d)

def test_qsc_r1_argsort_sort_s4_41():
    spo = SparsePauliOp(['Z', 'X', 'Y'], coeffs=[3 + 0j, 1 + 0j, 2 + 0j])
    indices = spo.argsort()
    assert len(indices) == 3
    sorted_op = spo.sort()
    assert np.all(np.diff(sorted_op.coeffs.real) >= 0)

def test_qsc_r1_array_and_repr_s4_42():
    spo = SparsePauliOp(['X'], coeffs=[1 + 1j])
    arr = np.array(spo)
    np.testing.assert_allclose(arr, spo.to_matrix(), rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError):
        np.array(spo, copy=False)
    r = repr(spo)
    assert 'SparsePauliOp' in r

def test_qsc_r1_settings_size_len_s4_43():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    assert spo.size == 2
    assert len(spo) == 2
    s = spo.settings
    assert 'data' in s and 'coeffs' in s
    np.testing.assert_allclose(s['coeffs'], spo.coeffs, rtol=1e-12, atol=1e-12)

def test_qsc_r1_coeffs_setter_s4_44():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    spo.coeffs = np.array([3 + 0.5j, -1 + 2j])
    np.testing.assert_allclose(spo.coeffs, np.array([3 + 0.5j, -1 + 2j]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_paulis_setter_wrong_qubits_s4_45():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    with pytest.raises(ValueError):
        spo.paulis = PauliList(['XI', 'ZI'])

def test_qsc_r1_paulis_setter_wrong_size_s4_46():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    with pytest.raises(ValueError):
        spo.paulis = PauliList(['X'])

def test_qsc_r1_init_ignore_pauli_phase_invalid_s4_47():
    with pytest.raises(QiskitError):
        SparsePauliOp(['X'], coeffs=[1.0], ignore_pauli_phase=True)

def test_qsc_r1_to_operator_s4_48():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    op = spo.to_operator()
    np.testing.assert_allclose(op.data, spo.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_2q_asymmetric_complex_s4_49():
    spo = SparsePauliOp(['XI', 'IY'], coeffs=[1 + 1j, 2 - 0.5j])
    mat = spo.to_matrix()
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    swapped = swap @ mat @ swap
    assert not np.allclose(mat, swapped)
    expected = (1 + 1j) * np.kron(Pauli('X').to_matrix(), np.eye(2)) + (2 - 0.5j) * np.kron(np.eye(2), Pauli('Y').to_matrix())
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_noncommuting_pair_s4_50():
    a = SparsePauliOp(['X'], coeffs=[1 + 1j])
    b = SparsePauliOp(['Y'], coeffs=[2 - 0.5j])
    ab = a.compose(b).to_matrix()
    ba = b.compose(a).to_matrix()
    assert not np.allclose(ab, ba)
    comm = ab - ba
    assert np.linalg.norm(comm) > 1e-06

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import SparsePauliOp, sparsify_label
from qiskit.quantum_info.operators.symplectic.pauli import Pauli
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError

def test_qsc_r1_init_phase_lookup_complex_coeffs_s5_1():
    pl = PauliList(['Y', 'X'])
    pl.phase = np.array([1, 3], dtype=np.uint8)
    coeffs = np.array([2 + 3j, -1 + 0.5j], dtype=complex)
    op = SparsePauliOp(pl, coeffs)
    expected = np.array([-1j * (2 + 3j), 1j * (-1 + 0.5j)], dtype=complex)
    np.testing.assert_allclose(op.coeffs, expected, rtol=1e-12, atol=1e-12)
    assert abs(op.coeffs[0].imag) > 1e-06
    assert abs(op.coeffs[1].imag) > 1e-06
    np.testing.assert_allclose(op.coeffs[0], 3 - 2j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(op.coeffs[1], -0.5 - 1j, rtol=1e-12, atol=1e-12)

def test_qsc_r1_init_phase_lookup_all_exponents_s5_2():
    pl = PauliList(['I', 'X', 'Y', 'Z'])
    pl.phase = np.array([0, 1, 2, 3], dtype=np.uint8)
    coeffs = np.array([1 + 1j, 2 - 3j, -1 + 0.5j, 0.25 + 0.75j], dtype=complex)
    op = SparsePauliOp(pl, coeffs)
    lookup = np.array([1 + 0j, -1j, -1 + 0j, 1j], dtype=complex)
    expected = lookup[np.array([0, 1, 2, 3])] * coeffs
    np.testing.assert_allclose(op.coeffs, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(op.coeffs, np.array([1 + 1j, -3 - 2j, 1 - 0.5j, -0.75 + 0.25j], dtype=complex), rtol=1e-12, atol=1e-12)
    assert np.any(np.abs(op.coeffs.imag) > 1e-06)

def test_qsc_r1_paulis_setter_phase_multiplication_s5_3():
    op = SparsePauliOp(['X', 'Z'], coeffs=[1 + 0j, 2 + 0j])
    new_paulis = PauliList(['Y', 'X'])
    new_paulis.phase = np.array([1, 3], dtype=np.uint8)
    op.paulis = new_paulis
    expected = np.array([1 + 0j, 2 + 0j], dtype=complex) * (-1j) ** np.array([1, 3])
    np.testing.assert_allclose(op.coeffs, expected, rtol=1e-12, atol=1e-12)
    assert abs(op.coeffs[0].imag) > 1e-06
    assert abs(op.coeffs[1].imag) > 1e-06
    np.testing.assert_allclose(op.coeffs[0], -1j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(op.coeffs[1], 2j, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(op.paulis.phase, np.zeros(2, dtype=np.uint8))

def test_qsc_r1_compose_complex_coeffs_s5_4():
    a = SparsePauliOp(['X', 'Z'], coeffs=[1 + 1j, 2 - 0.5j])
    b = SparsePauliOp(['Y', 'X'], coeffs=[0.5 + 0.25j, -1 + 0.75j])
    res = a.compose(b)
    np.testing.assert_allclose(res.to_matrix(), b.to_matrix() @ a.to_matrix(), rtol=1e-10, atol=1e-12)
    assert np.any(np.abs(res.coeffs.imag) > 1e-06)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import SparsePauliOp, sparsify_label
from qiskit.quantum_info.operators.symplectic.pauli import Pauli
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError

def test_qsc_r2_simplify_object_dtype_parameter_s6_1():
    """simplify() with object dtype (ParameterExpression) exercises lines 498-504, 512."""
    p = Parameter('theta')
    op = SparsePauliOp(['X', 'X', 'Z'], [p, p, 1.0 + 0j])
    assert op.coeffs.dtype == object
    simplified = op.simplify()
    labels = simplified.paulis.to_labels()
    assert 'X' in labels
    assert 'Z' in labels
    idx_x = labels.index('X')
    assert simplified.coeffs[idx_x] == 2 * p

def test_qsc_r2_simplify_object_dtype_numeric_s6_2():
    """simplify() with object dtype containing plain numbers (line 499-500)."""
    op = SparsePauliOp(['X', 'X'], np.array([1.0, 2.0], dtype=object))
    assert op.coeffs.dtype == object
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis.to_labels() == ['X']
    np.testing.assert_allclose(complex(simplified.coeffs[0]), 3.0, rtol=1e-12)

def test_qsc_r2_simplify_object_dtype_zero_removal_s6_3():
    """simplify() with object dtype where a term cancels to zero (line 512)."""
    op = SparsePauliOp(['X', 'X', 'Z'], np.array([1.0, -1.0, 0.0], dtype=object))
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis.to_labels() == ['I']
    np.testing.assert_allclose(complex(simplified.coeffs[0]), 0.0, atol=1e-12)

def test_qsc_r2_simplify_object_dtype_parameter_zero_s6_4():
    """simplify() with object dtype where ParameterExpression is zero."""
    p = Parameter('theta')
    op = SparsePauliOp(['X', 'Z'], np.array([p, 0.0], dtype=object))
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis.to_labels() == ['X']
    assert simplified.coeffs[0] == p

def test_qsc_r2_to_sparse_list_identity_s6_5():
    """to_sparse_list on identity Pauli yields empty pauli string."""
    op = SparsePauliOp(['III'], [2.0 + 1j])
    sparse = op.to_sparse_list()
    assert len(sparse) == 1
    pauli, qubits, coeff = sparse[0]
    assert pauli == ''
    assert qubits == []
    np.testing.assert_allclose(coeff, 2.0 + 1j, rtol=1e-12)

def test_qsc_r2_to_sparse_list_roundtrip_from_sparse_list_s6_6():
    """Round-trip: from_sparse_list(to_sparse_list(op)) == op."""
    op = SparsePauliOp(['XIZ', 'IYI'], [1.0 + 0.5j, -2j])
    sparse = op.to_sparse_list()
    reconstructed = SparsePauliOp.from_sparse_list(sparse, num_qubits=3)
    np.testing.assert_allclose(reconstructed.to_matrix(), op.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_apply_layout_list_s6_7():
    """apply_layout with a list permutation (line 1246 path)."""
    op = SparsePauliOp(['XI', 'IX'], [1.0, 2.0])
    result = op.apply_layout([1, 0], num_qubits=2)
    labels = result.paulis.to_labels()
    assert 'IX' in labels
    assert 'XI' in labels
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    expected = swap @ op.to_matrix() @ swap
    np.testing.assert_allclose(result.to_matrix(), expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_apply_layout_zero_qubit_op_s6_8():
    """apply_layout on a 0-qubit operator (line 1253)."""
    op = SparsePauliOp(['I'], [1.0 + 0.5j])
    op0 = SparsePauliOp.from_list([('', 1.0 + 0.5j)], num_qubits=0)
    assert op0.num_qubits == 0
    result = op0.apply_layout(None, num_qubits=2)
    assert result.num_qubits == 2
    labels = result.paulis.to_labels()
    assert labels == ['II']
    np.testing.assert_allclose(result.coeffs, [1.0 + 0.5j], rtol=1e-12)

def test_qsc_r2_apply_layout_errors_s6_9():
    """apply_layout error contracts."""
    op = SparsePauliOp(['XI'], [1.0])
    with pytest.raises(QiskitError):
        op.apply_layout([0, 1], num_qubits=1)
    with pytest.raises(QiskitError):
        op.apply_layout([0, 0], num_qubits=2)
    with pytest.raises(QiskitError):
        op.apply_layout([0, 5], num_qubits=2)

def test_qsc_r2_tensor_expand_matrix_s6_10():
    """tensor/expand must match Kronecker products."""
    a = SparsePauliOp(['X', 'Z'], [1.0 + 0.5j, -2j])
    b = SparsePauliOp(['Y'], [0.5 - 0.25j])
    t = a.tensor(b)
    e = a.expand(b)
    np.testing.assert_allclose(t.to_matrix(), np.kron(a.to_matrix(), b.to_matrix()), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e.to_matrix(), np.kron(b.to_matrix(), a.to_matrix()), rtol=1e-12, atol=1e-12)

def test_qsc_r2_adjoint_transpose_conjugate_identities_s6_11():
    """adjoint/transpose/conjugate must satisfy algebraic identities."""
    rng = np.random.default_rng(7)
    op = SparsePauliOp(['XI', 'YZ', 'IX'], rng.normal(size=3) + 1j * rng.normal(size=3))
    m = op.to_matrix()
    np.testing.assert_allclose(op.adjoint().to_matrix(), m.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(op.transpose().to_matrix(), m.T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(op.conjugate().to_matrix(), m.conj(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_simplify_combines_duplicates_s6_12():
    """simplify must combine duplicate Paulis with complex coeffs."""
    op = SparsePauliOp(['X', 'X', 'Z', 'Z', 'X'], [1.0 + 1j, 2.0 - 1j, 0.5j, -0.5j, 3.0])
    simplified = op.simplify()
    labels = simplified.paulis.to_labels()
    assert 'X' in labels
    assert 'Z' not in labels
    idx = labels.index('X')
    np.testing.assert_allclose(simplified.coeffs[idx], 6.0 + 0j, rtol=1e-12)

def test_qsc_r2_simplify_all_zero_s6_13():
    """simplify of all-zero operator returns single I with 0."""
    op = SparsePauliOp(['X', 'Z'], [0.0, 0.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis.to_labels() == ['I']
    np.testing.assert_allclose(simplified.coeffs, [0.0], atol=1e-12)

def test_qsc_r2_is_unitary_complex_s6_14():
    """is_unitary on a complex-phase Pauli operator."""
    op = SparsePauliOp(['X'], [np.exp(1j * np.pi / 3)])
    assert op.is_unitary()
    op2 = SparsePauliOp(['X'], [2.0])
    assert not op2.is_unitary()

def test_qsc_r2_equiv_complex_s6_15():
    """equiv must handle complex coefficients correctly."""
    a = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0 - 1j])
    b = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0 - 1j])
    assert a.equiv(b)
    c = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0 + 1j])
    assert not a.equiv(c)

def test_qsc_r2_multiply_complex_scalar_s6_16():
    """_multiply with complex scalar must scale coeffs exactly."""
    op = SparsePauliOp(['X', 'Z'], [1.0, 2.0])
    result = op._multiply(1j)
    np.testing.assert_allclose(result.coeffs, [1j, 2j], rtol=1e-12)
    zero_result = op._multiply(0)
    assert zero_result.size == 1
    assert zero_result.paulis.to_labels() == ['I']
    np.testing.assert_allclose(zero_result.coeffs, [0.0], atol=1e-12)

def test_qsc_r2_add_matches_matrix_sum_s6_17():
    """_add must match matrix addition."""
    rng = np.random.default_rng(11)
    a = SparsePauliOp(['XI', 'YZ'], rng.normal(size=2) + 1j * rng.normal(size=2))
    b = SparsePauliOp(['IX', 'ZX'], rng.normal(size=2) + 1j * rng.normal(size=2))
    result = a._add(b)
    np.testing.assert_allclose(result.to_matrix(), a.to_matrix() + b.to_matrix(), rtol=1e-10, atol=1e-10)

def test_qsc_r2_to_matrix_sparse_dense_consistency_s6_18():
    """to_matrix(sparse=True) must match to_matrix(sparse=False)."""
    rng = np.random.default_rng(3)
    op = SparsePauliOp(['XIZ', 'IYI', 'ZZZ'], rng.normal(size=3) + 1j * rng.normal(size=3))
    dense = op.to_matrix(sparse=False)
    sparse = op.to_matrix(sparse=True)
    np.testing.assert_allclose(sparse.toarray(), dense, rtol=1e-12, atol=1e-12)

def test_qsc_r2_from_operator_roundtrip_s6_19():
    """from_operator(to_operator(op)) must recover op."""
    rng = np.random.default_rng(5)
    op = SparsePauliOp(['XI', 'YZ', 'IX'], rng.normal(size=3) + 1j * rng.normal(size=3))
    recovered = SparsePauliOp.from_operator(op.to_operator())
    np.testing.assert_allclose(recovered.to_matrix(), op.to_matrix(), rtol=1e-10, atol=1e-10)

def test_qsc_r2_chop_complex_s6_20():
    """chop must zero out small real/imag parts independently."""
    op = SparsePauliOp(['X', 'Z', 'Y'], [1e-15 + 1j, 1.0 + 1e-15j, 1e-15 + 1e-15j])
    chopped = op.chop(tol=1e-10)
    labels = chopped.paulis.to_labels()
    assert 'X' in labels
    assert 'Z' in labels
    assert 'Y' not in labels
    idx_x = labels.index('X')
    np.testing.assert_allclose(chopped.coeffs[idx_x], 1j, rtol=1e-12)
    idx_z = labels.index('Z')
    np.testing.assert_allclose(chopped.coeffs[idx_z], 1.0, rtol=1e-12)

def test_qsc_r2_sum_static_s6_21():
    """SparsePauliOp.sum must combine multiple operators."""
    a = SparsePauliOp(['X'], [1.0 + 1j])
    b = SparsePauliOp(['Z'], [2.0 - 1j])
    result = SparsePauliOp.sum([a, b])
    np.testing.assert_allclose(result.to_matrix(), a.to_matrix() + b.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_sum_errors_s6_22():
    """SparsePauliOp.sum error contracts."""
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([])
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([SparsePauliOp(['X'], [1.0]), 'not_an_op'])

def test_qsc_r2_from_list_errors_s6_23():
    """from_list error contracts."""
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([])
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([('XX', 1.0)], num_qubits=3)

def test_qsc_r2_from_sparse_list_errors_s6_24():
    """from_sparse_list error contracts."""
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('X', [0, 0], 1.0)], num_qubits=2)
    with pytest.raises(QiskitError):
        SparsePauliOp.from_sparse_list([('X', [5], 1.0)], num_qubits=2)

def test_qsc_r2_assign_parameters_complex_s6_25():
    """assign_parameters must bind complex values correctly."""
    p = Parameter('theta')
    op = SparsePauliOp(['X', 'Z'], [p, 2.0 * p])
    bound = op.assign_parameters({p: 1.0 + 1j})
    np.testing.assert_allclose(bound.coeffs, [1.0 + 1j, 2.0 + 2j], rtol=1e-12)
    assert bound.coeffs.dtype == complex

def test_qsc_r2_assign_parameters_inplace_s6_26():
    """assign_parameters with inplace=True returns None and mutates."""
    p = Parameter('theta')
    op = SparsePauliOp(['X'], [p])
    result = op.assign_parameters({p: 3.0 + 1j}, inplace=True)
    assert result is None
    np.testing.assert_allclose(op.coeffs, [3.0 + 1j], rtol=1e-12)

def test_qsc_r2_assign_parameters_mismatch_s6_27():
    """assign_parameters with wrong number of values raises."""
    p1 = Parameter('a')
    p2 = Parameter('b')
    op = SparsePauliOp(['X', 'Z'], [p1, p2])
    with pytest.raises(ValueError):
        op.assign_parameters([1.0])

def test_qsc_r2_parameters_property_s6_28():
    """parameters property must return free parameters."""
    p1 = Parameter('a')
    p2 = Parameter('b')
    op = SparsePauliOp(['X', 'Z'], [p1, 2.0 * p2])
    params = op.parameters
    assert len(params) == 2
    assert p1 in params
    assert p2 in params

def test_qsc_r2_paulis_setter_errors_s6_29():
    """paulis setter error contracts."""
    op = SparsePauliOp(['X', 'Z'], [1.0, 2.0])
    with pytest.raises(ValueError):
        op.paulis = PauliList(['XX'])
    with pytest.raises(ValueError):
        op.paulis = PauliList(['X'])

def test_qsc_r2_coeffs_setter_s6_30():
    """coeffs setter must update in place."""
    op = SparsePauliOp(['X', 'Z'], [1.0, 2.0])
    op.coeffs = np.array([3.0 + 1j, 4.0 - 1j])
    np.testing.assert_allclose(op.coeffs, [3.0 + 1j, 4.0 - 1j], rtol=1e-12)

def test_qsc_r2_label_iter_s6_31():
    """label_iter must yield (label, coeff) pairs."""
    op = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0])
    items = list(op.label_iter())
    assert len(items) == 2
    assert items[0][0] == 'X'
    np.testing.assert_allclose(items[0][1], 1.0 + 1j, rtol=1e-12)
    assert items[1][0] == 'Z'
    np.testing.assert_allclose(items[1][1], 2.0, rtol=1e-12)

def test_qsc_r2_matrix_iter_s6_32():
    """matrix_iter must yield coeff * pauli_matrix."""
    op = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0])
    items = list(op.matrix_iter())
    assert len(items) == 2
    np.testing.assert_allclose(items[0], (1.0 + 1j) * Pauli('X').to_matrix(), rtol=1e-12)
    np.testing.assert_allclose(items[1], 2.0 * Pauli('Z').to_matrix(), rtol=1e-12)

def test_qsc_r2_to_list_s6_33():
    """to_list must return list of (label, coeff) tuples."""
    op = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0])
    result = op.to_list()
    assert len(result) == 2
    assert result[0][0] == 'X'
    np.testing.assert_allclose(result[0][1], 1.0 + 1j, rtol=1e-12)
    arr = op.to_list(array=True)
    assert arr.dtype.names == ('labels', 'coeffs')
    assert arr['labels'][0] == 'X'

def test_qsc_r2_group_commuting_s6_34():
    """group_commuting must partition into commuting groups."""
    op = SparsePauliOp(['X', 'Z', 'Y'], [1.0, 2.0, 3.0])
    groups = op.group_commuting(qubit_wise=True)
    total = sum((g.size for g in groups))
    assert total == 3

def test_qsc_r2_noncommutation_graph_s6_35():
    """noncommutation_graph must return a graph with correct node count."""
    op = SparsePauliOp(['X', 'Z', 'Y'], [1.0, 2.0, 3.0])
    graph = op.noncommutation_graph(qubit_wise=True)
    assert graph.num_nodes() == 3

def test_qsc_r2_argsort_sort_s6_36():
    """argsort and sort must be consistent."""
    op = SparsePauliOp(['Z', 'X', 'Y'], [3.0, 1.0, 2.0])
    indices = op.argsort()
    sorted_op = op.sort()
    np.testing.assert_allclose(sorted_op.coeffs, op.coeffs[indices], rtol=1e-12)

def test_qsc_r2_settings_s6_37():
    """settings property must return data and coeffs."""
    op = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0])
    settings = op.settings
    assert 'data' in settings
    assert 'coeffs' in settings
    np.testing.assert_allclose(settings['coeffs'], op.coeffs, rtol=1e-12)

def test_qsc_r2_repr_eq_s6_38():
    """__repr__ and __eq__ must work."""
    op = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0])
    r = repr(op)
    assert 'SparsePauliOp' in r
    op2 = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0])
    assert op == op2
    op3 = SparsePauliOp(['X', 'Z'], [1.0 + 1j, 2.0 + 0.001])
    assert op != op3

def test_qsc_r2_array_s6_39():
    """__array__ must return the matrix."""
    op = SparsePauliOp(['X'], [1.0 + 1j])
    arr = np.array(op)
    np.testing.assert_allclose(arr, op.to_matrix(), rtol=1e-12)
    with pytest.raises(ValueError):
        np.array(op, copy=False)

def test_qsc_r2_len_size_s6_40():
    """__len__ and size must match."""
    op = SparsePauliOp(['X', 'Z', 'Y'], [1.0, 2.0, 3.0])
    assert len(op) == 3
    assert op.size == 3

def test_qsc_r2_ignore_pauli_phase_error_s6_41():
    """ignore_pauli_phase=True with non-PauliList raises."""
    with pytest.raises(QiskitError):
        SparsePauliOp(['X'], [1.0], ignore_pauli_phase=True)

def test_qsc_r2_multiply_error_s6_42():
    """_multiply with non-number raises."""
    op = SparsePauliOp(['X'], [1.0])
    with pytest.raises(QiskitError):
        op._multiply('not_a_number')

def test_qsc_r2_simplify_atol_rtol_s6_43():
    """simplify with custom atol/rtol must remove small coeffs."""
    op = SparsePauliOp(['X', 'Z'], [1e-10, 1.0])
    simplified = op.simplify(atol=1e-08)
    assert simplified.size == 1
    assert simplified.paulis.to_labels() == ['Z']

def test_qsc_r2_apply_layout_identity_s6_44():
    """apply_layout with identity permutation preserves operator."""
    op = SparsePauliOp(['XI', 'IX'], [1.0 + 0.5j, 2.0 - 0.5j])
    result = op.apply_layout([0, 1], num_qubits=2)
    np.testing.assert_allclose(result.to_matrix(), op.to_matrix(), rtol=1e-12, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.symplectic.sparse_pauli_op import SparsePauliOp, sparsify_label
from qiskit.quantum_info.operators.symplectic.pauli import Pauli
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError

def test_qsc_r2_apply_layout_none_with_num_qubits_s7_1():
    """apply_layout(None, num_qubits) pads to larger size (line 1246)."""
    op = SparsePauliOp(['X'], [1.0])
    result = op.apply_layout(None, num_qubits=3)
    assert result.num_qubits == 3
    labels = result.paulis.to_labels()
    assert labels == ['IIX']
    expected = SparsePauliOp(['IIX'], [1.0])
    np.testing.assert_allclose(result.to_matrix(), expected.to_matrix(), rtol=1e-12, atol=1e-12)
