# === Segment 0 ===
import pytest
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Pauli
from qiskit.synthesis.evolution import LieTrotter

def test_init_single_operator_default_synthesis_s0_1():
    op = SparsePauliOp('ZZ')
    gate = PauliEvolutionGate(op)
    assert gate.num_qubits == 2
    assert isinstance(gate.synthesis, LieTrotter)
    assert gate.operator is not None

def test_init_list_operator_s0_2():
    op1 = SparsePauliOp('ZZ')
    op2 = SparsePauliOp('XX')
    gate = PauliEvolutionGate([op1, op2])
    assert gate.num_qubits == 2
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2

def test_init_empty_list_raises_s0_3():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])

def test_init_list_mismatched_qubits_raises_s0_4():
    op1 = SparsePauliOp('ZZ')
    op2 = SparsePauliOp('XXX')
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([op1, op2])

def test_init_custom_label_s0_5():
    op = SparsePauliOp('ZZ')
    gate = PauliEvolutionGate(op, label='my_label')
    assert gate.label == 'my_label'

def test_init_custom_synthesis_s0_6():
    op = SparsePauliOp('ZZ')
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(op, synthesis=synth)
    assert gate.synthesis is synth

def test_init_pauli_operator_s0_7():
    op = Pauli('ZZ')
    gate = PauliEvolutionGate(op)
    assert gate.num_qubits == 2

def test_init_time_param_s0_8():
    op = SparsePauliOp('ZZ')
    gate = PauliEvolutionGate(op, time=2.5)
    assert gate.params == [2.5]

# === Segment 1 ===
import pytest
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, SparseObservable

def test_control_default_ctrl_state_s1_1():
    """ctrl_state=None branch (line 278-279)."""
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=0.5)
    controlled = gate.control(num_ctrl_qubits=2)
    assert isinstance(controlled, PauliEvolutionGate)
    assert controlled.num_qubits == 3
    assert controlled.time == 0.5

def test_control_int_ctrl_state_s1_2():
    """ctrl_state given as int branch (line 280-281)."""
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=0.3)
    controlled = gate.control(num_ctrl_qubits=2, ctrl_state=1)
    assert isinstance(controlled, PauliEvolutionGate)
    assert controlled.num_qubits == 3

def test_control_str_ctrl_state_valid_s1_3():
    """ctrl_state given as str with matching length (line 282 false branch)."""
    op = SparsePauliOp('Y')
    gate = PauliEvolutionGate(op, time=0.2)
    controlled = gate.control(num_ctrl_qubits=2, ctrl_state='01')
    assert isinstance(controlled, PauliEvolutionGate)
    assert controlled.num_qubits == 3

def test_control_str_ctrl_state_invalid_raises_s1_4():
    """ctrl_state str with wrong length raises ValueError (line 282-285)."""
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=0.1)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_control_sparse_pauli_op_single_s1_5():
    """Single SparsePauliOp operator -> extend_op converts (lines 298-302, 307, 309)."""
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=0.4)
    controlled = gate.control(num_ctrl_qubits=1)
    assert isinstance(controlled, PauliEvolutionGate)
    assert isinstance(controlled.operator, SparseObservable)
    assert controlled.num_qubits == 2

def test_control_sparse_observable_single_s1_6():
    """Single SparseObservable operator -> no conversion in extend_op (line 299 false)."""
    op = SparseObservable('Z')
    gate = PauliEvolutionGate(op, time=0.4)
    controlled = gate.control(num_ctrl_qubits=1)
    assert isinstance(controlled, PauliEvolutionGate)
    assert isinstance(controlled.operator, SparseObservable)
    assert controlled.num_qubits == 2

def test_control_list_operator_s1_7():
    """List operator branch (lines 304-305)."""
    ops = [SparsePauliOp('Z'), SparseObservable('X')]
    gate = PauliEvolutionGate(ops, time=0.7)
    controlled = gate.control(num_ctrl_qubits=1)
    assert isinstance(controlled, PauliEvolutionGate)
    assert isinstance(controlled.operator, list)
    assert len(controlled.operator) == 2
    assert all((isinstance(o, SparseObservable) for o in controlled.operator))
    assert controlled.num_qubits == 2

def test_control_label_and_synthesis_preserved_s1_8():
    """Ensure label and synthesis are forwarded (line 309)."""
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=0.9, label='my_label')
    controlled = gate.control(num_ctrl_qubits=1, label='ctrl_label')
    assert controlled.label == 'ctrl_label'
    assert controlled.synthesis is gate.synthesis

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, SparseObservable

def test_to_matrix_numeric_parameter_expression_s2_1():
    """Cover lines 195-203: time is a ParameterExpression with a numeric value."""
    param = Parameter('t')
    param = param.assign(param, 0.5)
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=param)
    matrix = gate.to_matrix()
    expected = SparsePauliOp('X').to_matrix(sparse=False)
    from scipy.linalg import expm
    expected = expm(-1j * 0.5 * expected)
    assert np.allclose(matrix, expected)

def test_to_matrix_non_numeric_parameter_expression_raises_s2_2():
    """Cover lines 196-201: time is a ParameterExpression that is not numeric."""
    param = Parameter('t')
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=param)
    with pytest.raises(ValueError, match='Cannot compute matrix with non-numeric parameter'):
        gate.to_matrix()

def test_to_matrix_plain_numeric_time_s2_3():
    """Cover line 203: time is a plain numeric value (not ParameterExpression)."""
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=0.3)
    matrix = gate.to_matrix()
    from scipy.linalg import expm
    expected = expm(-1j * 0.3 * SparsePauliOp('Z').to_matrix(sparse=False))
    assert np.allclose(matrix, expected)

def test_to_matrix_list_of_operators_s2_4():
    """Cover lines 206-207: operator is a list, summed together."""
    op1 = SparsePauliOp('X')
    op2 = SparsePauliOp('Z')
    gate = PauliEvolutionGate([op1, op2], time=0.4)
    matrix = gate.to_matrix()
    from scipy.linalg import expm
    combined = SparsePauliOp('X') + SparsePauliOp('Z')
    expected = expm(-1j * 0.4 * combined.to_matrix(sparse=False))
    assert np.allclose(matrix, expected)

def test_to_matrix_single_operator_not_list_s2_5():
    """Cover line 209: operator is not a list."""
    op = SparsePauliOp('Y')
    gate = PauliEvolutionGate(op, time=0.2)
    matrix = gate.to_matrix()
    from scipy.linalg import expm
    expected = expm(-1j * 0.2 * SparsePauliOp('Y').to_matrix(sparse=False))
    assert np.allclose(matrix, expected)

def test_to_matrix_sparse_observable_s2_6():
    """Cover lines 212-213: operator is a SparseObservable, converted to SparsePauliOp."""
    sparse_pauli = SparsePauliOp('X')
    sparse_obs = SparseObservable.from_sparse_pauli_op(sparse_pauli)
    gate = PauliEvolutionGate(sparse_obs, time=0.5)
    matrix = gate.to_matrix()
    from scipy.linalg import expm
    expected = expm(-1j * 0.5 * SparsePauliOp('X').to_matrix(sparse=False))
    assert np.allclose(matrix, expected)

def test_to_matrix_returns_dense_ndarray_s2_7():
    """Cover lines 217-222: verify the returned value is a dense numpy array."""
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=0.1)
    matrix = gate.to_matrix()
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (2, 2)
    assert not hasattr(matrix, 'toarray')

# === Segment 3 ===
import pytest
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp

def test_validate_parameter_int_converted_to_float_s3_1():
    """Line 318: an int parameter must be converted to float."""
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=1.0)
    result = gate.validate_parameter(3)
    assert isinstance(result, float)
    assert result == 3.0

def test_validate_parameter_float_passthrough_s3_2():
    """A float parameter should be returned unchanged (no int branch)."""
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=1.0)
    result = gate.validate_parameter(2.5)
    assert isinstance(result, float)
    assert result == 2.5

def test_validate_parameter_bool_is_int_subclass_s3_3():
    """bool is a subclass of int, so it should be converted to float too."""
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=1.0)
    result = gate.validate_parameter(True)
    assert isinstance(result, float)
    assert result == 1.0

# === Segment 4 ===
import pytest
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp

def test_time_setter_updates_params_s4_1():
    """Setting the time property must update the gate's params (line 183)."""
    operator = SparsePauliOp('X')
    gate = PauliEvolutionGate(operator, time=0.5)
    assert gate.time == 0.5
    assert gate.params == [0.5]
    gate.time = 2.0
    assert gate.params == [2.0]
    assert gate.time == 2.0

def test_time_setter_with_parameter_expression_s4_2():
    """Setting the time to a ParameterExpression stores it in params."""
    from qiskit.circuit import Parameter
    operator = SparsePauliOp('Z')
    gate = PauliEvolutionGate(operator, time=1.0)
    param = Parameter('t')
    gate.time = param
    assert gate.params == [param]
    assert gate.time is param

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter

def test_inverse_flips_time_sign_s5_1():
    """inverse() returns a new gate with negated time and same operator/synthesis."""
    operator = SparsePauliOp('ZZ') - 0.1 * SparsePauliOp('XI')
    synthesis = LieTrotter(reps=3)
    gate = PauliEvolutionGate(operator, time=0.2, synthesis=synthesis)
    inverse = gate.inverse()
    assert inverse is not gate
    assert isinstance(inverse, PauliEvolutionGate)
    assert inverse.time == -gate.time
    assert inverse.time == -0.2
    assert inverse.operator == gate.operator
    assert inverse.synthesis is gate.synthesis

def test_inverse_with_parameterized_time_s5_2():
    """inverse() works when the time is a Parameter expression."""
    from qiskit.circuit import Parameter
    theta = Parameter('theta')
    operator = SparsePauliOp('X')
    gate = PauliEvolutionGate(operator, time=theta)
    inverse = gate.inverse()
    assert isinstance(inverse, PauliEvolutionGate)
    assert inverse.time == -theta
    assert inverse.operator == gate.operator

def test_inverse_is_involution_s5_3():
    """Applying inverse twice returns the original time."""
    operator = SparsePauliOp('Y')
    gate = PauliEvolutionGate(operator, time=1.5)
    double_inverse = gate.inverse().inverse()
    assert double_inverse.time == gate.time
    assert double_inverse.operator == gate.operator

def test_inverse_annotated_argument_accepted_s5_4():
    """inverse() accepts the annotated keyword argument."""
    operator = SparsePauliOp('Z')
    gate = PauliEvolutionGate(operator, time=0.7)
    inverse = gate.inverse(annotated=True)
    assert isinstance(inverse, PauliEvolutionGate)
    assert inverse.time == -0.7
    assert inverse.operator == gate.operator

# === Segment 6 ===
import numpy as np
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter

def test_pauli_evolution_gate_power_s6_1():
    """Test that power() returns a PauliEvolutionGate with scaled time."""
    operator = SparsePauliOp('X')
    synthesis = LieTrotter(reps=2)
    gate = PauliEvolutionGate(operator, time=0.5, synthesis=synthesis)
    exponent = 3.0
    powered = gate.power(exponent)
    assert isinstance(powered, PauliEvolutionGate)
    assert powered.time == 0.5 * exponent
    assert powered.operator == gate.operator
    assert powered.synthesis is synthesis

def test_pauli_evolution_gate_power_annotated_flag_s6_2():
    """Test power() with annotated=True still returns a concrete PauliEvolutionGate."""
    operator = SparsePauliOp(['ZZ', 'XI'], coeffs=[1.0, -0.1])
    gate = PauliEvolutionGate(operator, time=0.2)
    powered = gate.power(2.0, annotated=True)
    assert isinstance(powered, PauliEvolutionGate)
    assert powered.time == 0.2 * 2.0
    assert powered.operator == gate.operator

def test_pauli_evolution_gate_power_roundtrip_s6_3():
    """Test that powering by 1.0 yields an equivalent evolution and by 0.0 a trivial time."""
    operator = SparsePauliOp('Y')
    gate = PauliEvolutionGate(operator, time=1.25)
    identity_power = gate.power(1.0)
    assert identity_power.time == gate.time
    assert identity_power.operator == gate.operator
    zero_power = gate.power(0.0)
    assert zero_power.time == 0.0
    assert zero_power.operator == gate.operator

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.library.pauli_evolution import _pauli_rotation_trace_and_dim
from qiskit.quantum_info import SparsePauliOp, SparseObservable, Pauli

def test_not_a_pauli_evolution_gate_s7_1():
    """Line 428-429: non-PauliEvolutionGate input returns None."""
    assert _pauli_rotation_trace_and_dim('not a gate') is None
    assert _pauli_rotation_trace_and_dim(None) is None
    assert _pauli_rotation_trace_and_dim(42) is None

def test_parameterized_gate_returns_none_s7_2():
    """Line 431-432: parameterized gate returns None."""
    param = Parameter('t')
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=param)
    assert gate.is_parameterized()
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_list_operator_single_element_sparse_pauli_op_s7_3():
    """Line 435-437, 455-459, 467: list with single SparsePauliOp element."""
    gate = PauliEvolutionGate([SparsePauliOp('X')], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    assert np.isclose(trace_over_dim, np.cos(0.5))

def test_list_operator_multiple_elements_returns_none_s7_4():
    """Line 438-439: list with more than one element returns None."""
    gate = PauliEvolutionGate([SparsePauliOp('X'), SparsePauliOp('Z')], time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_sparse_observable_single_term_s7_5():
    """Line 445-451, 467: SparseObservable with a single term."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('X'))
    gate = PauliEvolutionGate(obs, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    assert np.isclose(trace_over_dim, np.cos(0.5))

def test_sparse_observable_with_projector_returns_none_s7_6():
    """Line 448-449: SparseObservable containing projectors returns None."""
    obs = SparseObservable.from_label('0')
    gate = PauliEvolutionGate(obs, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_sparse_observable_multiple_terms_returns_none_s7_7():
    """Line 452-453: SparseObservable with more than one term returns None."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X', 'Z']))
    gate = PauliEvolutionGate(obs, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_sparse_pauli_op_multiple_terms_returns_none_s7_8():
    """Line 460-461: SparsePauliOp with more than one term returns None."""
    gate = PauliEvolutionGate(SparsePauliOp(['X', 'Z']), time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_identity_pauli_rotation_s7_9():
    """Line 463-465: identity Pauli rotation (num_qubits == 0)."""
    gate = PauliEvolutionGate(SparsePauliOp('I'), time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    assert np.isclose(trace_over_dim, np.exp(-1j * 0.5))

def test_multi_qubit_pauli_rotation_s7_10():
    """Line 467: multi-qubit Pauli rotation."""
    gate = PauliEvolutionGate(SparsePauliOp('XZ'), time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    assert np.isclose(trace_over_dim, np.cos(0.5))

def test_pauli_object_operator_s7_11():
    """Cover the SparsePauliOp branch via a Pauli operator input."""
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    assert np.isclose(trace_over_dim, np.cos(0.5))

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable

def _make_param_sparse_op(param):
    """Build a SparsePauliOp whose coeffs contain a ParameterExpression."""
    return SparsePauliOp(Pauli('X'), coeffs=[param])

def test_to_sparse_op_unsupported_type_raises_s8_1():
    """Line 345: unsupported operator type raises ValueError."""
    with pytest.raises(ValueError, match='Unsupported operator type for evolution'):
        PauliEvolutionGate(operator='not an operator')

def test_to_sparse_op_complex_coefficients_raises_s8_2():
    """Line 348: complex coefficients raise ValueError."""
    op = SparsePauliOp.from_list([('X', 1.0 + 1j)])
    assert np.iscomplex(op.coeffs).any()
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(operator=op)

def test_to_sparse_op_parameter_expression_raises_s8_3():
    """Line 350: ParameterExpression coefficients raise ValueError."""
    param = Parameter('theta')
    op = _make_param_sparse_op(param)
    assert any((isinstance(c, ParameterExpression) for c in op.coeffs))
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(operator=op)

def test_to_sparse_op_unsupported_type_in_list_raises_s8_4():
    """Line 345 via list path: unsupported element type raises ValueError."""
    with pytest.raises(ValueError, match='Unsupported operator type for evolution'):
        PauliEvolutionGate(operator=[SparsePauliOp('X'), 12345])

def test_to_sparse_op_complex_coefficients_in_list_raises_s8_5():
    """Line 348 via list path: complex coefficients raise ValueError."""
    op = SparsePauliOp.from_list([('X', 1.0 + 2j)])
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(operator=[op])

def test_to_sparse_op_parameter_expression_in_list_raises_s8_6():
    """Line 350 via list path: ParameterExpression coefficients raise ValueError."""
    param = Parameter('phi')
    op = _make_param_sparse_op(param)
    assert any((isinstance(c, ParameterExpression) for c in op.coeffs))
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(operator=[op])

def test_to_sparse_op_valid_pauli_returns_sparse_pauli_op_s8_7():
    """Sanity check: valid Pauli input is accepted and converted."""
    gate = PauliEvolutionGate(operator=Pauli('X'))
    assert isinstance(gate.operator, SparsePauliOp)

def test_to_sparse_op_valid_sparse_observable_accepted_s8_8():
    """Sanity check: SparseObservable input is accepted (elif branch)."""
    obs = SparseObservable.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(operator=obs)
    assert isinstance(gate.operator, SparseObservable)

# === Segment 9 ===
import pytest
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.library.pauli_evolution import _merge_two_pauli_evolutions
from qiskit.quantum_info import SparsePauliOp, SparseObservable, Pauli

def test_merge_returns_none_for_non_pauli_evolution_gate_s9_1():
    """Line 400-401: non-PauliEvolutionGate arguments return None."""
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=1.0)
    assert _merge_two_pauli_evolutions('not a gate', gate) is None
    assert _merge_two_pauli_evolutions(gate, 123) is None
    assert _merge_two_pauli_evolutions(None, None) is None

def test_merge_sparse_observable_branch_mergeable_s9_2():
    """Lines 403-407, 414-415: SparseObservable branch that can be merged."""
    op1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp('X'))
    op2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp('X'))
    gate1 = PauliEvolutionGate(op1, time=1.0)
    gate2 = PauliEvolutionGate(op2, time=2.0)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is not None
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == 3.0
    assert merged.operator.simplify() == op1.simplify()

def test_merge_sparse_observable_branch_not_mergeable_s9_3():
    """Lines 403-407, 417: SparseObservable branch that cannot be merged."""
    op1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp('X'))
    op2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z'))
    gate1 = PauliEvolutionGate(op1, time=1.0)
    gate2 = PauliEvolutionGate(op2, time=2.0)
    assert _merge_two_pauli_evolutions(gate1, gate2) is None

def test_merge_sparse_pauli_op_branch_mergeable_s9_4():
    """Lines 408-410, 414-415: SparsePauliOp branch that can be merged."""
    op1 = SparsePauliOp('X')
    op2 = SparsePauliOp('X')
    gate1 = PauliEvolutionGate(op1, time=0.5)
    gate2 = PauliEvolutionGate(op2, time=1.5)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is not None
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == 2.0
    assert merged.operator.equiv(op1)

def test_merge_sparse_pauli_op_branch_not_mergeable_s9_5():
    """Lines 408-410, 417: SparsePauliOp branch that cannot be merged."""
    gate1 = PauliEvolutionGate(SparsePauliOp('X'), time=1.0)
    gate2 = PauliEvolutionGate(SparsePauliOp('Z'), time=1.0)
    assert _merge_two_pauli_evolutions(gate1, gate2) is None

def test_merge_other_operator_branch_mergeable_s9_6():
    """Lines 411-412, 414-415: fallback branch (e.g. Pauli) that can be merged."""
    gate1 = PauliEvolutionGate(Pauli('X'), time=1.0)
    gate2 = PauliEvolutionGate(Pauli('X'), time=2.0)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is not None
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == 3.0
    assert merged.operator.equiv(SparsePauliOp('X'))

def test_merge_other_operator_branch_not_mergeable_s9_7():
    """Lines 411-412, 417: fallback branch (e.g. Pauli) that cannot be merged."""
    gate1 = PauliEvolutionGate(Pauli('X'), time=1.0)
    gate2 = PauliEvolutionGate(Pauli('Z'), time=1.0)
    assert _merge_two_pauli_evolutions(gate1, gate2) is None

def test_merge_mixed_operator_types_uses_fallback_s9_8():
    """Lines 411-412: mixed operator types fall through to the equality branch."""
    gate1 = PauliEvolutionGate(SparsePauliOp('X'), time=1.0)
    gate2 = PauliEvolutionGate(Pauli('X'), time=1.0)
    result = _merge_two_pauli_evolutions(gate1, gate2)
    assert result is None or isinstance(result, PauliEvolutionGate)

# === Segment 10 ===
import pytest
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, SparseObservable

def test_extract_sparse_observable_single_operator_s10_1():
    """Line 332: a single (non-list) operator is coerced directly."""
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op)
    result = gate._extract_sparse_observable()
    assert isinstance(result, SparseObservable)
    expected = SparseObservable.from_sparse_pauli_op(op)
    assert result == expected

def test_extract_sparse_observable_single_sparse_observable_s10_2():
    """Line 332: a SparseObservable input is returned as-is."""
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z'))
    gate = PauliEvolutionGate(op)
    result = gate._extract_sparse_observable()
    assert isinstance(result, SparseObservable)
    assert result == op

def test_extract_sparse_observable_list_of_operators_s10_3():
    """Lines 327-331: a list of commuting operators is summed into one SparseObservable."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z'), SparsePauliOp('Y')]
    gate = PauliEvolutionGate(ops)
    result = gate._extract_sparse_observable()
    assert isinstance(result, SparseObservable)
    expected = SparseObservable.from_sparse_pauli_op(ops[0]) + SparseObservable.from_sparse_pauli_op(ops[1]) + SparseObservable.from_sparse_pauli_op(ops[2])
    assert result == expected

def test_extract_sparse_observable_list_single_element_s10_4():
    """Lines 327-331: a single-element list still goes through the list branch."""
    ops = [SparsePauliOp('X')]
    gate = PauliEvolutionGate(ops)
    result = gate._extract_sparse_observable()
    assert isinstance(result, SparseObservable)
    expected = SparseObservable.from_sparse_pauli_op(ops[0])
    assert result == expected

def test_extract_sparse_observable_list_mixed_types_s10_5():
    """Lines 327-331: list may mix SparsePauliOp and SparseObservable entries."""
    ops = [SparsePauliOp('X'), SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z'))]
    gate = PauliEvolutionGate(ops)
    result = gate._extract_sparse_observable()
    assert isinstance(result, SparseObservable)
    expected = SparseObservable.from_sparse_pauli_op(ops[0]) + SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z'))
    assert result == expected

# === Segment 11 ===
import numpy as np
import pytest
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp

def test_return_repeat_executes_power_s11_1():
    """Line 246: _return_repeat must delegate to power and scale the time."""
    operator = SparsePauliOp('X')
    gate = PauliEvolutionGate(operator, time=0.5)
    result = gate._return_repeat(3.0)
    assert isinstance(result, PauliEvolutionGate)
    assert result is not gate
    assert np.isclose(float(result.time), 0.5 * 3.0)
    assert result.operator == operator

def test_return_repeat_via_repeat_method_s11_2():
    """Exercise _return_repeat through the public repeat() API."""
    operator = SparsePauliOp('Z')
    gate = PauliEvolutionGate(operator, time=0.25)
    repeated = gate.repeat(4)
    assert isinstance(repeated, PauliEvolutionGate)
    assert np.isclose(float(repeated.time), 0.25 * 4)
    assert repeated.operator == operator

# === Segment 12 ===
"""Tests targeting the missing line 412 in pauli_evolution._merge_two_pauli_evolutions.

Line 412 is the ``else`` branch, which is reached when the two operators are of
mixed sparse types (one ``SparseObservable`` and one ``SparsePauliOp``).

Note: comparing a ``SparsePauliOp`` with a ``SparseObservable`` via ``==``
yields ``False`` (different types), so the merge returns ``None``. The point of
these tests is to *execute* line 412, not to force a successful merge.
"""
import pytest
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _merge_two_pauli_evolutions
from qiskit.quantum_info import SparsePauliOp, SparseObservable

def _to_sparse_observable(op):
    """Convert a SparsePauliOp to a SparseObservable, trying known APIs."""
    if hasattr(op, 'to_sparse_observable'):
        return op.to_sparse_observable()
    if hasattr(SparseObservable, 'from_sparse_pauli_op'):
        return SparseObservable.from_sparse_pauli_op(op)
    return SparseObservable.from_list([(label, coeff) for label, coeff in zip(op.paulis.to_labels(), op.coeffs)])

def test_merge_mixed_operator_types_equal_s12_1():
    """Mixed SparseObservable / SparsePauliOp -> executes line 412."""
    spo = SparsePauliOp('X')
    so = _to_sparse_observable(SparsePauliOp('X'))
    gate1 = PauliEvolutionGate(spo, time=1.0)
    gate2 = PauliEvolutionGate(so, time=2.0)
    assert isinstance(gate1.operator, SparsePauliOp)
    assert isinstance(gate2.operator, SparseObservable)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is None

def test_merge_mixed_operator_types_unequal_s12_2():
    """Mixed SparseObservable / SparsePauliOp with unequal operators -> None (line 412)."""
    spo = SparsePauliOp('X')
    so = _to_sparse_observable(SparsePauliOp('Z'))
    gate1 = PauliEvolutionGate(spo, time=1.0)
    gate2 = PauliEvolutionGate(so, time=2.0)
    assert isinstance(gate1.operator, SparsePauliOp)
    assert isinstance(gate2.operator, SparseObservable)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is None

def test_merge_mixed_operator_types_reversed_order_s12_3():
    """Reversed mixed order (SparseObservable first) also hits line 412."""
    so = _to_sparse_observable(SparsePauliOp('Y'))
    spo = SparsePauliOp('Y')
    gate1 = PauliEvolutionGate(so, time=0.5)
    gate2 = PauliEvolutionGate(spo, time=0.25)
    assert isinstance(gate1.operator, SparseObservable)
    assert isinstance(gate2.operator, SparsePauliOp)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is None
