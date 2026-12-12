from __future__ import annotations

# === Segment 0 ===
"""Initial unit tests for qiskit.circuit.library.arithmetic.quadratic_form."""
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, ParameterExpression
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_required_result_qubits_empty_s0_1_s0_1():
    """Empty quadratic form still needs at least one result qubit."""
    num = QuadraticFormGate.required_result_qubits([], [], 0)
    assert isinstance(num, int)
    assert num >= 1

def test_required_result_qubits_linear_only_s0_2_s0_2():
    """Linear-only form: max value 3 -> needs enough qubits to represent it."""
    num = QuadraticFormGate.required_result_qubits([], [1, 1], 0)
    assert num >= 2

def test_required_result_qubits_quadratic_only_s0_3_s0_3():
    num = QuadraticFormGate.required_result_qubits([[0, 1], [1, 0]], [], 0)
    assert num >= 1

def test_required_result_qubits_with_offset_s0_4_s0_4():
    num_no_offset = QuadraticFormGate.required_result_qubits([], [1], 0)
    num_with_offset = QuadraticFormGate.required_result_qubits([], [1], 5)
    assert num_with_offset >= num_no_offset

def test_required_result_qubits_negative_values_s0_5_s0_5():
    num = QuadraticFormGate.required_result_qubits([], [-1, -1], 0)
    assert num >= 2

def test_required_result_qubits_returns_int_s0_6_s0_6():
    num = QuadraticFormGate.required_result_qubits([[1]], [1], 1)
    assert isinstance(num, int)

def test_gate_default_construction_s0_7_s0_7():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits >= 1
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
    assert gate.label == 'Q(x)'

def test_gate_linear_only_s0_8_s0_8():
    gate = QuadraticFormGate(linear=[1, 1])
    assert gate.num_input_qubits == 2
    assert gate.linear == [1, 1]
    assert gate.quadratic == []
    assert gate.offset == 0

def test_gate_quadratic_only_s0_9_s0_9():
    quadratic = [[0, 1], [1, 0]]
    gate = QuadraticFormGate(quadratic=quadratic)
    assert gate.num_input_qubits == 2
    assert gate.quadratic == quadratic
    assert gate.linear == []

def test_gate_full_construction_s0_10_s0_10():
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    offset = 2
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset

def test_gate_explicit_num_result_qubits_s0_11_s0_11():
    gate = QuadraticFormGate(num_result_qubits=4, linear=[1])
    assert gate.num_result_qubits == 4
    assert gate.num_qubits == gate.num_input_qubits + 4

def test_gate_custom_label_s0_12_s0_12():
    gate = QuadraticFormGate(label='my_form')
    assert gate.label == 'my_form'

def test_gate_mismatched_sizes_raises_s0_13_s0_13():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_gate_definition_is_circuit_s0_14_s0_14():
    gate = QuadraticFormGate(linear=[1, 1], offset=1)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits

def test_gate_definition_has_operations_s0_15_s0_15():
    gate = QuadraticFormGate(linear=[1, 1], offset=1)
    assert len(gate.definition.data) > 0

def test_gate_validate_parameter_scalar_s0_16_s0_16():
    gate = QuadraticFormGate()
    assert gate.validate_parameter(1) == 1
    assert gate.validate_parameter(1.5) == 1.5
    assert gate.validate_parameter(np.int64(2)) == 2

def test_gate_validate_parameter_sequence_s0_17_s0_17():
    gate = QuadraticFormGate()
    result = gate.validate_parameter([1, 2, 3])
    assert list(result) == [1, 2, 3]

def test_gate_validate_parameter_nested_sequence_s0_18_s0_18():
    gate = QuadraticFormGate()
    result = gate.validate_parameter([[1, 2], [3, 4]])
    assert [list(r) for r in result] == [[1, 2], [3, 4]]

def test_quadratic_form_default_construction_s0_19_s0_19():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm()
    assert isinstance(qf, QuantumCircuit)
    assert qf.name == 'Q(x)'

def test_quadratic_form_linear_only_s0_20_s0_20():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(linear=[1, 1])
    assert qf.num_qubits >= 3

def test_quadratic_form_quadratic_only_s0_21_s0_21():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(quadratic=[[0, 1], [1, 0]])
    assert qf.num_qubits >= 3

def test_quadratic_form_full_construction_s0_22_s0_22():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    assert qf.num_qubits >= 3

def test_quadratic_form_explicit_num_result_qubits_s0_23_s0_23():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=4, linear=[1])
    assert qf.num_qubits == 5

def test_quadratic_form_mismatched_sizes_raises_s0_24_s0_24():
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_quadratic_form_little_endian_flag_s0_25_s0_25():
    with pytest.warns(DeprecationWarning):
        qf_le = QuadraticForm(linear=[1, 1], little_endian=True)
    with pytest.warns(DeprecationWarning):
        qf_be = QuadraticForm(linear=[1, 1], little_endian=False)
    assert qf_le.num_qubits == qf_be.num_qubits

def test_quadratic_form_parameterized_requires_num_result_qubits_s0_26_s0_26():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='number of result qubits'):
            QuadraticForm(linear=[theta])

def test_quadratic_form_parameterized_with_num_result_qubits_s0_27_s0_27():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, linear=[theta])
    assert qf.num_qubits == 1 + 3

def test_quadratic_form_required_result_qubits_static_s0_28_s0_28():
    num = QuadraticForm.required_result_qubits([], [1, 1], 0)
    assert isinstance(num, int)
    assert num >= 2

def test_quadratic_form_has_operations_s0_29_s0_29():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(linear=[1, 1], offset=1)
    assert len(qf.data) > 0

def test_quadratic_form_register_names_s0_30_s0_30():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(linear=[1, 1])
    assert len(qf.qregs) == 2
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_required_result_qubits_all_zero_s1_1_s0_31():
    """All-zero inputs should still yield at least 1 result qubit."""
    n = QuadraticFormGate.required_result_qubits([], [], 0)
    assert n >= 1
    assert isinstance(n, int)

def test_required_result_qubits_negative_offset_only_s1_2_s0_32():
    """A negative offset requires enough qubits to represent the negative value."""
    n = QuadraticFormGate.required_result_qubits([], [], -5)
    assert n >= 4

def test_required_result_qubits_positive_offset_only_s1_3_s0_33():
    n = QuadraticFormGate.required_result_qubits([], [], 7)
    assert n >= 4

def test_required_result_qubits_mixed_signs_s1_4_s0_34():
    quadratic = [[1, -2], [3, 4]]
    linear = [-1, 5]
    offset = -3
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert isinstance(n, int)
    assert n >= 1

def test_required_result_qubits_large_values_s1_5_s0_35():
    quadratic = [[100, 0], [0, 100]]
    linear = [50, 50]
    offset = 0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n >= 9

def test_gate_mismatched_sizes_raises_s1_6_s0_36():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_gate_defaults_empty_s1_7_s0_37():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits >= 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_gate_num_qubits_consistency_s1_8_s0_38():
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits

def test_gate_custom_label_s1_9_s0_39():
    gate = QuadraticFormGate(linear=[1], label='my_label')
    assert gate.label == 'my_label'

def test_gate_validate_parameter_scalar_s1_10_s0_40():
    gate = QuadraticFormGate(linear=[1])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(2)) == 2

def test_gate_validate_parameter_sequence_s1_11_s0_41():
    gate = QuadraticFormGate(linear=[1])
    seq = [1, 2, 3]
    assert gate.validate_parameter(seq) is seq

def test_gate_validate_parameter_nested_sequence_s1_12_s0_42():
    gate = QuadraticFormGate(linear=[1])
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested

def test_gate_validate_parameter_invalid_nested_s1_13_s0_43():
    gate = QuadraticFormGate(linear=[1])
    with pytest.raises(CircuitError):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])

def test_gate_validate_parameter_invalid_type_s1_14_s0_44():
    gate = QuadraticFormGate(linear=[1])
    with pytest.raises(CircuitError):
        gate.validate_parameter('not a valid parameter')

def _op_names(circuit):
    return [inst.operation.name for inst in circuit.data]

def test_gate_define_empty_s1_15_s0_45():
    gate = QuadraticFormGate()
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits

def test_gate_define_with_offset_only_s1_16_s0_46():
    gate = QuadraticFormGate(offset=2.5)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert any((name in ('p', 'phase') for name in _op_names(definition)))

def test_gate_define_with_linear_only_s1_17_s0_47():
    gate = QuadraticFormGate(linear=[1, 2])
    definition = gate.definition
    assert any((name in ('cp', 'cphase') for name in _op_names(definition)))

def test_gate_define_with_quadratic_only_s1_18_s0_48():
    gate = QuadraticFormGate(quadratic=[[0, 1], [1, 0]])
    definition = gate.definition
    assert any((name in ('mcp', 'mcphase') for name in _op_names(definition)))

def test_gate_define_quadratic_diagonal_only_s1_19_s0_49():
    """Diagonal quadratic terms should be treated like linear terms (cp gates)."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]])
    definition = gate.definition
    names = _op_names(definition)
    assert any((name in ('cp', 'cphase') for name in names))
    assert not any((name in ('mcp', 'mcphase') for name in names))

def test_gate_define_quadratic_offdiagonal_cancels_s1_20_s0_50():
    """If q[j][k] + q[k][j] == 0, no mcp gate should be emitted."""
    gate = QuadraticFormGate(quadratic=[[0, 1], [-1, 0]])
    definition = gate.definition
    names = _op_names(definition)
    assert not any((name in ('mcp', 'mcphase') for name in names))

def test_gate_define_contains_qft_s1_21_s0_51():
    gate = QuadraticFormGate(linear=[1])
    definition = gate.definition
    names = _op_names(definition)
    assert 'qft' in names or any(('qft' in n.lower() for n in names))

def test_quadratic_form_mismatched_sizes_raises_s1_22_s0_52():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_quadratic_form_parameterized_without_num_result_qubits_raises_s1_23_s0_53():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[theta, 0], [0, 1]], linear=[1, 1])

def test_quadratic_form_parameterized_linear_without_num_result_raises_s1_24_s0_54():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=[theta, 1])

def test_quadratic_form_parameterized_offset_without_num_result_raises_s1_25_s0_55():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=theta)

def test_quadratic_form_parameterized_with_num_result_qubits_ok_s1_26_s0_56():
    theta = Parameter('theta')
    qf = QuadraticForm(num_result_qubits=4, linear=[theta, 1])
    assert isinstance(qf, QuantumCircuit)
    assert qf.num_qubits == 2 + 4

def test_quadratic_form_defaults_s1_27_s0_57():
    qf = QuadraticForm()
    assert isinstance(qf, QuantumCircuit)
    assert qf.num_qubits >= 2

def test_quadratic_form_little_endian_false_s1_28_s0_58():
    qf = QuadraticForm(linear=[1, 2], little_endian=False)
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_little_endian_true_s1_29_s0_59():
    qf = QuadraticForm(linear=[1, 2], little_endian=True)
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_required_result_qubits_static_s1_30_s0_60():
    n = QuadraticForm.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)
    assert isinstance(n, int)
    assert n >= 1

def test_quadratic_form_required_result_qubits_matches_gate_s1_31_s0_61():
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    n_form = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    n_gate = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n_form == n_gate

def test_quadratic_form_with_offset_only_s1_32_s0_62():
    qf = QuadraticForm(offset=3)
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_with_quadratic_only_s1_33_s0_63():
    qf = QuadraticForm(quadratic=[[0, 1], [1, 0]])
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_name_s1_34_s0_64():
    qf = QuadraticForm(linear=[1])
    assert qf.name == 'Q(x)'

def test_quadratic_form_num_qubits_matches_registers_s1_35_s0_65():
    qf = QuadraticForm(num_result_qubits=3, linear=[1, 2])
    assert qf.num_qubits == 2 + 3

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_validate_parameter_nested_sequence_with_invalid_element_raises_s1_1():
    gate = QuadraticFormGate(quadratic=[[0, 1], [1, 0]])
    with pytest.raises(CircuitError):
        gate.validate_parameter([[0, 1], [1, 'bad']])

def test_validate_parameter_nested_sequence_all_invalid_raises_s1_2():
    gate = QuadraticFormGate(quadratic=[[0, 1], [1, 0]])
    with pytest.raises(CircuitError):
        gate.validate_parameter([[0, 1], ['a', 'b']])

def test_validate_parameter_nested_sequence_mixed_valid_invalid_raises_s1_3():
    gate = QuadraticFormGate(quadratic=[[0, 1], [1, 0]])
    with pytest.raises(CircuitError):
        gate.validate_parameter([[0, 1], [1, object()]])
