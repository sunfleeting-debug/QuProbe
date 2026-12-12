# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_form_mismatch_raises_s0_1():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_quadratic_form_parameterized_no_num_result_qubits_raises_s0_2():
    a = Parameter('a')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[a, 0], [0, 0]], linear=[0, 0])

def test_quadratic_form_parameterized_linear_no_num_result_qubits_raises_s0_3():
    b = Parameter('b')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=[b, 0])

def test_quadratic_form_parameterized_offset_no_num_result_qubits_raises_s0_4():
    c = Parameter('c')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=[1, 0], offset=c)

def test_quadratic_form_full_construction_s0_5():
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    assert isinstance(qf, QuantumCircuit)
    assert qf.name == 'Q(x)'
    expected_result = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert qf.num_qubits == 2 + expected_result

def test_quadratic_form_little_endian_false_s0_6():
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset, little_endian=False)
    assert isinstance(qf, QuantumCircuit)
    assert qf.name == 'Q(x)'

def test_quadratic_form_only_quadratic_s0_7():
    quadratic = [[1, 2], [3, 4]]
    qf = QuadraticForm(quadratic=quadratic)
    assert isinstance(qf, QuantumCircuit)
    assert qf.name == 'Q(x)'

def test_quadratic_form_only_linear_s0_8():
    linear = [5, 6]
    qf = QuadraticForm(linear=linear)
    assert isinstance(qf, QuantumCircuit)
    assert qf.name == 'Q(x)'

def test_quadratic_form_empty_s0_9():
    qf = QuadraticForm()
    assert isinstance(qf, QuantumCircuit)
    assert qf.name == 'Q(x)'

def test_quadratic_form_zero_values_s0_10():
    quadratic = [[0, 0], [0, 0]]
    linear = [0, 0]
    offset = 0
    qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    assert isinstance(qf, QuantumCircuit)
    assert qf.name == 'Q(x)'

def test_quadratic_form_parameterized_with_num_result_qubits_s0_11():
    a = Parameter('a')
    b = Parameter('b')
    c = Parameter('c')
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[a, 0], [0, 0]], linear=[b, 0], offset=c)
    assert isinstance(qf, QuantumCircuit)
    assert qf.name == 'Q(x)'
    assert qf.num_qubits == 2 + 3

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_mismatching_sizes_raises_s1_1():
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear.'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_none_defaults_and_required_result_qubits_s1_2():
    gate = QuadraticFormGate()
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == gate.required_result_qubits([], [], 0)
    assert gate.num_qubits == int(gate.num_input_qubits + gate.num_result_qubits)

def test_explicit_num_result_qubits_and_attributes_s1_3():
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 2]
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=quadratic, linear=linear, offset=3, label='my_label')
    assert gate.num_result_qubits == 5
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == 3
    assert gate.num_input_qubits == 2
    assert gate.num_qubits == 7
    assert gate.label == 'my_label'

def test_quadratic_only_s1_4():
    quadratic = [[1, 0], [0, 1]]
    gate = QuadraticFormGate(quadratic=quadratic)
    assert gate.quadratic == quadratic
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 2

def test_linear_only_s1_5():
    linear = [1, 2, 3]
    gate = QuadraticFormGate(linear=linear)
    assert gate.quadratic == []
    assert gate.linear == linear
    assert gate.offset == 0
    assert gate.num_input_qubits == 3

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_validate_parameter_scalar_value_type_s2_1():
    """Line 307-308: scalar _ValueType is returned unchanged."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    assert gate.validate_parameter(5) == 5
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(7)) == 7
    assert gate.validate_parameter(np.float64(1.25)) == 1.25

def test_validate_parameter_flat_sequence_of_value_types_s2_2():
    """Line 310-312: flat sequence where all elements are _ValueType."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    seq = [1, 2.0, np.int32(3)]
    result = gate.validate_parameter(seq)
    assert result is seq
    arr = np.array([1, 2, 3])
    result_arr = gate.validate_parameter(arr)
    assert result_arr is arr

def test_validate_parameter_nested_sequence_of_value_types_s2_3():
    """Line 313-319: nested sequence where inner elements are all _ValueType."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    nested = [[1, 2], [3.0, np.int64(4)]]
    result = gate.validate_parameter(nested)
    assert result is nested
    nested_arr = np.array([[1, 2], [3, 4]])
    result_arr = gate.validate_parameter(nested_arr)
    assert result_arr is nested_arr

def test_validate_parameter_nested_sequence_invalid_raises_s2_4():
    """Line 314-317: nested sequence with non-_ValueType inner element raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    invalid = [[1, 2], [3, 'bad']]
    with pytest.raises(CircuitError):
        gate.validate_parameter(invalid)

def test_validate_parameter_falls_back_to_super_s2_5():
    """Line 321: non-sequence, non-_ValueType falls back to super().validate_parameter."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_define_empty_quadratic_and_linear_s3_1():
    """Cover branches where quadratic and linear are empty (set to None)."""
    gate = QuadraticFormGate(num_result_qubits=3)
    definition = gate.definition
    assert definition is not None
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 1 + 3
    ops = definition.count_ops()
    assert any(('qft' in k.lower() for k in ops))

def test_define_with_offset_only_s3_2():
    """Cover the offset != 0 branch (lines 344-346)."""
    gate = QuadraticFormGate(num_result_qubits=4, offset=3)
    definition = gate.definition
    assert definition is not None
    ops = definition.count_ops()
    assert 'p' in ops
    assert ops['p'] == 4

def test_define_with_linear_and_diagonal_s3_3():
    """Cover the linear/diagonal branch (lines 350-355)."""
    linear = [1, 2]
    quadratic = [[3, 0], [0, 4]]
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear)
    definition = gate.definition
    assert definition is not None
    ops = definition.count_ops()
    assert 'cp' in ops
    assert ops['cp'] == 8

def test_define_with_quadratic_offdiagonal_s3_4():
    """Cover the quadratic off-diagonal branch (lines 358-364)."""
    quadratic = [[0, 1], [1, 0]]
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic)
    definition = gate.definition
    assert definition is not None
    ops = definition.count_ops()
    assert 'mcphase' in ops
    assert ops['mcphase'] == 4

def test_define_full_combination_s3_5():
    """Cover all branches together: offset, linear, diagonal, off-diagonal."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert isinstance(definition, QuantumCircuit)
    ops = definition.count_ops()
    assert 'p' in ops
    assert 'cp' in ops
    assert 'mcphase' in ops
    assert definition.num_qubits == gate.num_qubits

def test_define_quadratic_zero_offdiagonal_skipped_s3_6():
    """Cover the branch where quadratic off-diagonal value == 0 (line 362 false)."""
    quadratic = [[1, 0], [0, 1]]
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic)
    definition = gate.definition
    assert definition is not None
    ops = definition.count_ops()
    assert 'mcphase' not in ops
    assert 'cp' in ops

def test_define_linear_zero_skipped_s3_7():
    """Cover the branch where linear/diagonal value == 0 (line 353 false)."""
    quadratic = [[0, 0], [0, 0]]
    linear = [0, 0]
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear)
    definition = gate.definition
    assert definition is not None
    ops = definition.count_ops()
    assert 'cp' not in ops
    assert 'mcphase' not in ops

def test_define_definition_is_circuit_and_reusable_s3_8():
    """Ensure definition assignment (line 370) works and is stable."""
    gate = QuadraticFormGate(num_result_qubits=3, linear=[1, 1], offset=1)
    first = gate.definition
    second = gate.definition
    assert first is not None
    assert second is not None
    assert first.num_qubits == second.num_qubits
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    assert qc.size() == 1
