# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import Parameter

def test_simplify_combines_duplicates_and_removes_zeros_s0_1():
    op = SparsePauliOp(['XX', 'XX', 'ZZ', 'YY'], [1.0, 2.0, 0.0, 3.0])
    simplified = op.simplify()
    assert simplified.size == 2
    assert simplified.paulis == SparsePauliOp(['XX', 'YY']).paulis
    assert np.allclose(simplified.coeffs, [3.0, 3.0])

def test_simplify_all_zero_returns_identity_with_zero_coeff_s0_2():
    op = SparsePauliOp(['XX', 'ZZ'], [0.0, 0.0])
    simplified = op.simplify()
    assert simplified.size == 1
    assert simplified.paulis == SparsePauliOp(['II']).paulis
    assert np.allclose(simplified.coeffs, [0.0])

def test_simplify_with_explicit_atol_rtol_s0_3():
    op = SparsePauliOp(['XX', 'ZZ'], [1e-10, 1.0])
    simplified = op.simplify(atol=1e-08, rtol=1e-05)
    assert simplified.size == 1
    assert simplified.paulis == SparsePauliOp(['ZZ']).paulis
    assert np.allclose(simplified.coeffs, [1.0])

def test_simplify_object_dtype_with_parameters_s0_4():
    a = Parameter('a')
    b = Parameter('b')
    op = SparsePauliOp(['XX', 'XX', 'ZZ'], np.array([a, b, 0.0], dtype=object))
    simplified = op.simplify()
    assert simplified.coeffs.dtype == object
    assert simplified.size == 1
    assert simplified.paulis == SparsePauliOp(['XX']).paulis
    assert simplified.coeffs[0] == a + b

def test_simplify_object_dtype_all_zero_s0_5():
    a = Parameter('a')
    op = SparsePauliOp(['XX', 'ZZ'], np.array([0.0, 0.0], dtype=object))
    simplified = op.simplify()
    assert simplified.coeffs.dtype == object
    assert simplified.size == 1
    assert simplified.paulis == SparsePauliOp(['II']).paulis
    assert simplified.coeffs[0] == 0

def test_simplify_object_dtype_non_sympifiable_s0_6():
    op = SparsePauliOp(['XX', 'ZZ'], np.array([1.0 + 0j, 0.0 + 0j], dtype=object))
    simplified = op.simplify()
    assert simplified.coeffs.dtype == object
    assert simplified.size == 1
    assert simplified.paulis == SparsePauliOp(['XX']).paulis
    assert simplified.coeffs[0] == 1.0 + 0j

def test_simplify_object_dtype_non_number_sympify_s0_7():
    a = Parameter('a')
    op = SparsePauliOp(['XX', 'ZZ'], np.array([a, 0.0], dtype=object))
    simplified = op.simplify()
    assert simplified.coeffs.dtype == object
    assert simplified.size == 1
    assert simplified.paulis == SparsePauliOp(['XX']).paulis
    assert simplified.coeffs[0] == a

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import SparsePauliOp

def test_from_list_empty_without_num_qubits_raises_s1_1():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([])

def test_from_list_empty_with_num_qubits_s1_2():
    op = SparsePauliOp.from_list([], num_qubits=3)
    assert op.num_qubits == 3
    assert op.paulis.size == 1
    assert str(op.paulis[0]) == 'III'
    assert np.allclose(op.coeffs, [0])

def test_from_list_num_qubits_mismatch_raises_s1_3():
    with pytest.raises(QiskitError):
        SparsePauliOp.from_list([('XII', 1)], num_qubits=2)

def test_from_list_num_qubits_match_s1_4():
    op = SparsePauliOp.from_list([('XII', 1), ('IYI', 2)], num_qubits=3)
    assert op.num_qubits == 3
    assert op.paulis.size == 2
    assert np.allclose(op.coeffs, [1, 2])

def test_from_list_infers_num_qubits_s1_5():
    op = SparsePauliOp.from_list([('XIIZI', 1), ('IYIIY', 2)])
    assert op.num_qubits == 5
    assert op.paulis.size == 2
    assert np.allclose(op.coeffs, [1, 2])

def test_from_list_default_dtype_complex_s1_6():
    op = SparsePauliOp.from_list([('X', 1), ('Z', 2)])
    assert op.coeffs.dtype == complex
    assert np.allclose(op.coeffs, [1, 2])

def test_from_list_explicit_dtype_s1_7():
    op = SparsePauliOp.from_list([('X', 1), ('Z', 2)], dtype=float)
    assert op.coeffs.dtype == complex
    assert np.allclose(op.coeffs, [1, 2])

def test_from_list_parameter_expression_dtype_object_s1_8():
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('X', theta), ('Z', 2)])
    assert op.coeffs.dtype == object
    assert isinstance(op.coeffs[0], ParameterExpression)
    assert op.coeffs[0] == theta
    assert op.coeffs[1] == 2

def test_from_list_accepts_generator_s1_9():
    gen = ((label, coeff) for label, coeff in [('X', 1), ('Z', 2)])
    op = SparsePauliOp.from_list(gen)
    assert op.num_qubits == 1
    assert op.paulis.size == 2
    assert np.allclose(op.coeffs, [1, 2])

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import SparsePauliOp

def test_from_sparse_list_basic_s2_1():
    op = SparsePauliOp.from_sparse_list([('ZX', [1, 4], 1), ('YY', [0, 3], 2)], num_qubits=5)
    expected = SparsePauliOp.from_list([('XIIZI', 1), ('IYIIY', 2)])
    assert op == expected
    assert op.paulis.to_labels() == ['XIIZI', 'IYIIY']
    assert np.allclose(op.coeffs, [1, 2])

def test_from_sparse_list_empty_s2_2():
    op = SparsePauliOp.from_sparse_list([], num_qubits=3)
    assert op.paulis.to_labels() == ['III']
    assert np.allclose(op.coeffs, [0])

def test_from_sparse_list_parameter_expression_dtype_s2_3():
    theta = Parameter('theta')
    op = SparsePauliOp.from_sparse_list([('X', [0], theta), ('Z', [1], 2.0)], num_qubits=2)
    assert op.coeffs.dtype == object
    assert op.paulis.to_labels() == ['IX', 'ZI']
    assert op.coeffs[0] == theta
    assert op.coeffs[1] == 2.0

def test_from_sparse_list_explicit_dtype_s2_4():
    op = SparsePauliOp.from_sparse_list([('X', [0], 1.0)], num_qubits=2, dtype=complex)
    assert op.coeffs.dtype == complex
    assert op.paulis.to_labels() == ['IX']

def test_from_sparse_list_duplicate_indices_raises_s2_5():
    with pytest.raises(QiskitError, match='duplicated'):
        SparsePauliOp.from_sparse_list([('XX', [0, 0], 1)], num_qubits=2)

def test_from_sparse_list_duplicate_indices_no_checks_s2_6():
    op = SparsePauliOp.from_sparse_list([('XX', [0, 0], 1)], num_qubits=2, do_checks=False)
    assert op.paulis.to_labels() == ['IX']
    assert np.allclose(op.coeffs, [1])

def test_from_sparse_list_index_out_of_range_raises_s2_7():
    with pytest.raises(QiskitError, match='smaller than a required index'):
        SparsePauliOp.from_sparse_list([('X', [5], 1)], num_qubits=2)

def test_from_sparse_list_generator_input_s2_8():
    gen = (item for item in [('X', [0], 1), ('Z', [1], 2)])
    op = SparsePauliOp.from_sparse_list(gen, num_qubits=2)
    assert op.paulis.to_labels() == ['IX', 'ZI']
    assert np.allclose(op.coeffs, [1, 2])

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterExpression, ParameterVector
from qiskit.quantum_info import SparsePauliOp

def test_assign_parameters_sequence_inplace_s3_1():
    """Cover inplace=True branch and Sequence binding path."""
    a, b = (Parameter('a'), Parameter('b'))
    op = SparsePauliOp(['II', 'XZ'], np.array([a, b], dtype=object))
    original_coeffs = op.coeffs
    result = op.assign_parameters([1.0, 2.0], inplace=True)
    assert result is None
    assert op.coeffs.dtype == complex
    np.testing.assert_allclose(np.sort(op.coeffs.real), np.array([1.0, 2.0], dtype=complex).real)
    assert op.coeffs is original_coeffs or op.coeffs is not None

def test_assign_parameters_sequence_mismatch_raises_s3_2():
    """Cover the ValueError branch for mismatched sequence length."""
    a, b = (Parameter('a'), Parameter('b'))
    op = SparsePauliOp(['II', 'XZ'], np.array([a, b], dtype=object))
    with pytest.raises(ValueError, match='Mismatching number of values'):
        op.assign_parameters([1.0])

def test_assign_parameters_dict_partial_binding_s3_3():
    """Cover dict binding with partial binding leaving ParameterExpression."""
    a, b = (Parameter('a'), Parameter('b'))
    op = SparsePauliOp(['II', 'XZ'], np.array([a, b], dtype=object))
    bound = op.assign_parameters({a: 3.0})
    assert bound is not op
    assert bound.coeffs.dtype == object
    assert isinstance(bound.coeffs[0], complex)
    assert bound.coeffs[0] == 3.0
    assert isinstance(bound.coeffs[1], ParameterExpression)
    assert isinstance(op.coeffs[0], ParameterExpression)

def test_assign_parameters_dict_full_binding_converts_dtype_s3_4():
    """Cover the dtype conversion branch (object -> complex) after full binding."""
    a, b = (Parameter('a'), Parameter('b'))
    op = SparsePauliOp(['II', 'XZ'], np.array([a, b], dtype=object))
    assert op.coeffs.dtype == object
    bound = op.assign_parameters({a: 1.5, b: -2.5})
    assert bound.coeffs.dtype == complex
    np.testing.assert_allclose(np.sort(bound.coeffs.real), np.array([-2.5, 1.5], dtype=complex).real)
    assert op.coeffs.dtype == object

def test_assign_parameters_expression_with_multiple_parameters_s3_5():
    """Cover the loop over multiple parameters in a single ParameterExpression."""
    a, b = (Parameter('a'), Parameter('b'))
    expr = a + 2 * b
    op = SparsePauliOp(['II'], np.array([expr], dtype=object))
    bound = op.assign_parameters({a: 1.0, b: 3.0})
    assert bound.coeffs.dtype == complex
    np.testing.assert_allclose(bound.coeffs, np.array([7.0], dtype=complex))

def test_assign_parameters_expression_partial_multiple_parameters_s3_6():
    """Cover partial binding of a multi-parameter expression."""
    a, b = (Parameter('a'), Parameter('b'))
    expr = a + 2 * b
    op = SparsePauliOp(['II'], np.array([expr], dtype=object))
    bound = op.assign_parameters({a: 1.0})
    assert bound.coeffs.dtype == object
    assert isinstance(bound.coeffs[0], ParameterExpression)
    assert bound.coeffs[0].parameters == {b}

def test_assign_parameters_sequence_with_parameter_vector_s3_7():
    """Cover Sequence binding with ParameterVector ordering."""
    vec = ParameterVector('v', 2)
    op = SparsePauliOp(['II', 'XZ'], np.array([vec[0], vec[1]], dtype=object))
    bound = op.assign_parameters([0.5, 1.5])
    assert bound.coeffs.dtype == complex
    np.testing.assert_allclose(np.sort(bound.coeffs.real), np.array([0.5, 1.5], dtype=complex).real)

def test_assign_parameters_no_parameters_unchanged_s3_8():
    """Cover the case where coeffs are already complex (no ParameterExpression)."""
    op = SparsePauliOp(['II', 'XZ'], np.array([1.0, 2.0], dtype=complex))
    bound = op.assign_parameters({})
    assert bound is not op
    assert bound.coeffs.dtype == complex
    np.testing.assert_allclose(bound.coeffs, np.array([1.0, 2.0], dtype=complex))

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, SparsePauliOp

def test_from_operator_default_tolerances_s4_1():
    """Exercise the atol/rtol None branches and the full decomposition path."""
    op = Operator(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex))
    spo = SparsePauliOp.from_operator(op)
    assert isinstance(spo, SparsePauliOp)
    assert spo.num_qubits == 1
    assert spo == SparsePauliOp(['X'], [1.0])

def test_from_operator_explicit_tolerances_s4_2():
    """Exercise the non-None atol/rtol branches."""
    op = Operator(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex))
    spo = SparsePauliOp.from_operator(op, atol=1e-10, rtol=1e-10)
    assert isinstance(spo, SparsePauliOp)
    assert spo == SparsePauliOp(['Z'], [1.0])

def test_from_operator_non_operator_input_s4_3():
    """Exercise the `not isinstance(obj, Operator)` branch by passing a raw array."""
    data = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    spo = SparsePauliOp.from_operator(data)
    assert isinstance(spo, SparsePauliOp)
    assert spo == SparsePauliOp(['X'], [1.0])

def test_from_operator_non_qubit_operator_raises_s4_4(monkeypatch):
    """Exercise the `num_qubits is None` branch and the QiskitError raise."""
    op = Operator(np.eye(3, dtype=complex))
    monkeypatch.setattr(type(op), 'num_qubits', property(lambda self: None))
    with pytest.raises(QiskitError, match='not an N-qubit operator'):
        SparsePauliOp.from_operator(op)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import SparsePauliOp

def test_sum_empty_list_raises_s5_1():
    with pytest.raises(QiskitError, match='Input list is empty'):
        SparsePauliOp.sum([])

def test_sum_non_sparse_pauli_op_raises_s5_2():
    op = SparsePauliOp(['II', 'XZ'], [1.0, 2.0])
    with pytest.raises(QiskitError, match='not SparsePauliOp'):
        SparsePauliOp.sum([op, 'not an op'])

def test_sum_mismatched_qubits_raises_s5_3():
    op1 = SparsePauliOp(['II', 'XZ'], [1.0, 2.0])
    op2 = SparsePauliOp(['III', 'XYZ'], [1.0, 2.0])
    with pytest.raises(QiskitError):
        SparsePauliOp.sum([op1, op2])

def test_sum_single_op_s5_4():
    op = SparsePauliOp(['II', 'XZ'], [1.0, 2.0])
    result = SparsePauliOp.sum([op])
    assert isinstance(result, SparsePauliOp)
    assert result == op

def test_sum_multiple_ops_s5_5():
    op1 = SparsePauliOp(['II', 'XZ'], [1.0, 2.0])
    op2 = SparsePauliOp(['ZZ', 'YY'], [3.0, 4.0])
    result = SparsePauliOp.sum([op1, op2])
    expected = SparsePauliOp(['II', 'XZ', 'ZZ', 'YY'], [1.0, 2.0, 3.0, 4.0])
    assert isinstance(result, SparsePauliOp)
    assert result == expected
    assert result.num_qubits == 2
    assert result.size == 4

def test_sum_three_ops_s5_6():
    op1 = SparsePauliOp(['II'], [1.0])
    op2 = SparsePauliOp(['XZ'], [2.0])
    op3 = SparsePauliOp(['YY'], [3.0])
    result = SparsePauliOp.sum([op1, op2, op3])
    expected = SparsePauliOp(['II', 'XZ', 'YY'], [1.0, 2.0, 3.0])
    assert result == expected

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

def test_chop_removes_all_terms_s6_1():
    """Exercise the branch where no Pauli terms remain after chopping."""
    op = SparsePauliOp(['X', 'Z'], coeffs=np.array([1e-20 + 1e-20j, -1e-20 - 1e-20j]))
    chopped = op.chop(tol=1e-14)
    assert chopped.size == 1
    assert chopped.num_qubits == 1
    assert np.allclose(chopped.coeffs, np.array([0j]))
    assert chopped.paulis.to_labels() == ['I']

def test_chop_keeps_some_terms_and_zeros_parts_s6_2():
    """Exercise the branch where some terms remain and real/imag parts are chopped."""
    coeffs = np.array([1.0 + 1e-20j, 1e-20 + 2j, 1e-20 + 1e-20j])
    op = SparsePauliOp(['X', 'Z', 'Y'], coeffs=coeffs)
    chopped = op.chop(tol=1e-14)
    assert chopped.size == 2
    assert chopped.num_qubits == 1
    assert chopped.paulis.to_labels() == ['X', 'Z']
    assert np.allclose(chopped.coeffs, np.array([1.0 + 0j, 0.0 + 2j]))

def test_chop_keeps_all_terms_s6_3():
    """Exercise the branch where all terms remain after chopping."""
    coeffs = np.array([1.0 + 2j, -3.0 + 4j])
    op = SparsePauliOp(['X', 'Z'], coeffs=coeffs)
    chopped = op.chop(tol=1e-14)
    assert chopped.size == 2
    assert chopped.num_qubits == 1
    assert chopped.paulis.to_labels() == ['X', 'Z']
    assert np.allclose(chopped.coeffs, coeffs)

def test_chop_multiqubit_removes_all_terms_s6_4():
    """Exercise the all-removed branch with multiple qubits."""
    op = SparsePauliOp(['XX', 'ZZ'], coeffs=np.array([1e-20, 1e-20j]))
    chopped = op.chop(tol=1e-14)
    assert chopped.size == 1
    assert chopped.num_qubits == 2
    assert np.allclose(chopped.coeffs, np.array([0j]))
    assert chopped.paulis.to_labels() == ['II']

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.quantum_info import PauliList, SparsePauliOp

def test_paulis_setter_accepts_non_paulilist_and_clears_phase_s7_1():
    """Cover lines 261-262 (conversion) and 271-273 (phase absorption)."""
    op = SparsePauliOp(['II', 'ZZ'], coeffs=[1.0, 2.0])
    original_coeffs = op.coeffs.copy()
    new_paulis = ['XX', 'YY']
    op.paulis = new_paulis
    assert isinstance(op.paulis, PauliList)
    assert op.paulis == PauliList(new_paulis)
    np.testing.assert_allclose(op.coeffs, original_coeffs)

def test_paulis_setter_absorbs_phase_into_coeffs_s7_2():
    """Cover lines 271-273: phase is folded into coeffs and reset to zero."""
    op = SparsePauliOp(['II', 'ZZ'], coeffs=[1.0, 2.0])
    z = np.array([[False, False], [True, True]])
    x = np.array([[True, True], [True, True]])
    phase = np.array([1, 3])
    phased = PauliList.from_symplectic(z, x, phase)
    assert np.any(phased.phase != 0)
    op.paulis = phased
    assert np.all(op.paulis.phase == 0)
    expected = np.array([1.0, 2.0]) * (-1j) ** phase
    np.testing.assert_allclose(op.coeffs, expected)

def test_paulis_setter_wrong_num_qubits_raises_s7_3():
    """Cover lines 263-266: wrong number of qubits raises ValueError."""
    op = SparsePauliOp(['II', 'ZZ'], coeffs=[1.0, 2.0])
    with pytest.raises(ValueError, match='incorrect number of qubits'):
        op.paulis = ['XXX', 'YYY']
    assert op.paulis == PauliList(['II', 'ZZ'])
    np.testing.assert_allclose(op.coeffs, [1.0, 2.0])

def test_paulis_setter_wrong_num_operators_raises_s7_4():
    """Cover lines 267-270: wrong number of operators raises ValueError."""
    op = SparsePauliOp(['II', 'ZZ'], coeffs=[1.0, 2.0])
    with pytest.raises(ValueError, match='incorrect number of operators'):
        op.paulis = ['XX']
    assert op.paulis == PauliList(['II', 'ZZ'])
    np.testing.assert_allclose(op.coeffs, [1.0, 2.0])
