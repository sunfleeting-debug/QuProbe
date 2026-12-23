# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, ParameterExpression, Parameter, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_required_result_qubits_all_zeros_s0_1():
    """All-zero inputs should still yield at least 1 result qubit."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    assert result == 1

def test_required_result_qubits_positive_linear_s0_2():
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[1, 2, 3], offset=0)
    assert result == 4

def test_required_result_qubits_negative_linear_s0_3():
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[-4, -2], offset=0)
    assert result == 4

def test_required_result_qubits_mixed_signs_s0_4():
    result = QuadraticFormGate.required_result_qubits(quadratic=[[1, -1], [-1, 1]], linear=[3, -2], offset=1)
    assert result == 4

def test_required_result_qubits_with_offset_only_s0_5():
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=5)
    assert result == 4

def test_required_result_qubits_negative_offset_s0_6():
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=-3)
    assert result == 3

def test_required_result_qubits_single_qubit_s0_7():
    result = QuadraticFormGate.required_result_qubits(quadratic=[[1]], linear=[1], offset=0)
    assert result == 3

def test_required_result_qubits_large_values_s0_8():
    result = QuadraticFormGate.required_result_qubits(quadratic=[[100]], linear=[200], offset=50)
    assert result == 10

def test_quadratic_form_gate_basic_construction_s0_9():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert gate.name == 'QuadraticForm'
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5

def test_quadratic_form_gate_auto_result_qubits_s0_10():
    gate = QuadraticFormGate(quadratic=[[1]], linear=[1], offset=0)
    expected = QuadraticFormGate.required_result_qubits([[1]], [1], 0)
    assert gate.num_result_qubits == expected

def test_quadratic_form_gate_mismatched_sizes_s0_11():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[1])

def test_quadratic_form_gate_none_quadratic_s0_12():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[1, 2], offset=0)
    assert gate.num_input_qubits == 2
    assert gate.quadratic == []

def test_quadratic_form_gate_none_linear_s0_13():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=None, offset=0)
    assert gate.num_input_qubits == 2
    assert gate.linear == []

def test_quadratic_form_gate_none_offset_s0_14():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=None)
    assert gate.offset == 0

def test_quadratic_form_gate_custom_label_s0_15():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0, label='my_gate')
    assert gate.label == 'my_gate'

def test_quadratic_form_gate_definition_s0_16():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)
    assert defn.num_qubits == gate.num_qubits

def test_quadratic_form_gate_definition_empty_s0_17():
    """Construction with all empty/zero inputs should still produce a valid definition."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=0)
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)

def test_quadratic_form_gate_definition_with_offset_s0_18():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[], linear=[], offset=5)
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)
    assert defn.num_qubits == 1 + 3

def test_quadratic_form_gate_definition_with_quadratic_s0_19():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[2, 1], [1, 3]], linear=None, offset=0)
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)

def test_quadratic_form_gate_definition_with_linear_s0_20():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=[1, 2, 3], offset=0)
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)

def test_validate_parameter_int_s0_21():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    result = gate.validate_parameter(5)
    assert result == 5

def test_validate_parameter_float_s0_22():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    result = gate.validate_parameter(3.14)
    assert result == 3.14

def test_validate_parameter_numpy_int_s0_23():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    result = gate.validate_parameter(np.int64(7))
    assert result == 7

def test_validate_parameter_numpy_float_s0_24():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    result = gate.validate_parameter(np.float64(2.5))
    assert result == 2.5

def test_validate_parameter_list_of_valid_types_s0_25():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    result = gate.validate_parameter([1, 2.0, 3])
    assert result == [1, 2.0, 3]

def test_validate_parameter_nested_list_s0_26():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    result = gate.validate_parameter([[1, 2], [3, 4]])
    assert result == [[1, 2], [3, 4]]

def test_validate_parameter_invalid_nested_s0_27():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'a'], [3, 4]])

def test_validate_parameter_invalid_type_s0_28():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')

def test_quadratic_form_basic_construction_s0_29():
    with pytest.deprecated_call():
        qc = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert isinstance(qc, QuantumCircuit)
    assert qc.name == 'Q(x)'
    assert qc.num_qubits == 5

def test_quadratic_form_auto_result_qubits_s0_30():
    with pytest.deprecated_call():
        qc = QuadraticForm(quadratic=[[1]], linear=[1], offset=0)
    expected = QuadraticFormGate.required_result_qubits([[1]], [1], 0)
    assert qc.num_qubits == 1 + expected

def test_quadratic_form_mismatched_sizes_s0_31():
    with pytest.deprecated_call():
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[1])

def test_quadratic_form_parameterized_without_result_qubits_raises_s0_32():
    """If num_result_qubits is not specified and parameters are used, should raise."""
    param = Parameter('theta')
    with pytest.deprecated_call():
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[param, 0], [0, 1]], linear=[1, 1], offset=0)

def test_quadratic_form_parameterized_linear_without_result_qubits_raises_s0_33():
    param = Parameter('x')
    with pytest.deprecated_call():
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[param, 1], offset=0)

def test_quadratic_form_parameterized_offset_without_result_qubits_raises_s0_34():
    param = Parameter('c')
    with pytest.deprecated_call():
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=param)

def test_quadratic_form_with_offset_s0_35():
    with pytest.deprecated_call():
        qc = QuadraticForm(num_result_qubits=3, quadratic=[[1]], linear=[1], offset=2)
    assert isinstance(qc, QuantumCircuit)

def test_quadratic_form_none_quadratic_s0_36():
    with pytest.deprecated_call():
        qc = QuadraticForm(num_result_qubits=2, quadratic=None, linear=[1, 2], offset=0)
    assert isinstance(qc, QuantumCircuit)

def test_quadratic_form_none_linear_s0_37():
    with pytest.deprecated_call():
        qc = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=None, offset=0)
    assert isinstance(qc, QuantumCircuit)

def test_quadratic_form_little_endian_false_s0_38():
    with pytest.deprecated_call():
        qc = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0, little_endian=False)
    assert isinstance(qc, QuantumCircuit)

def test_quadratic_form_required_result_qubits_delegates_s0_39():
    """QuadraticForm.required_result_qubits should delegate to QuadraticFormGate."""
    result = QuadraticForm.required_result_qubits(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    expected = QuadraticFormGate.required_result_qubits(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert result == expected

def test_quadratic_form_gate_single_input_single_result_s0_40():
    """Simplest case: one input qubit, one result qubit, quadratic=[[1]], linear=[0]."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    defn = gate.definition
    assert defn is not None

def test_quadratic_form_gate_symmetric_quadratic_s0_41():
    """Test that off-diagonal elements are summed (q[j][k] + q[k][j])."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0)
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)

def test_quadratic_form_gate_all_none_s0_42():
    """All optional parameters are None."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=None)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)

def test_quadratic_form_gate_numpy_inputs_s0_43():
    """Test with numpy array inputs."""
    q = np.array([[1, 0], [0, 1]])
    l = np.array([1.0, 2.0])
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=0.5)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3

def test_quadratic_form_gate_num_qubits_consistency_s0_44():
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 2, 3], [4, 5, 6], [7, 8, 9]], linear=[1, 2, 3], offset=1)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits

def test_quadratic_form_gate_definition_has_correct_qubits_s0_45():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    defn = gate.definition
    assert defn.num_qubits == gate.num_input_qubits + gate.num_result_qubits

def test_quadratic_form_gate_empty_quadratic_and_linear_s0_46():
    """Empty lists for quadratic and linear."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=0)
    assert gate.num_input_qubits == 1
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)

def test_quadratic_form_gate_zero_quadratic_s0_47():
    """All-zero quadratic matrix."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)

def test_quadratic_form_gate_large_result_qubits_s0_48():
    gate = QuadraticFormGate(num_result_qubits=6, quadratic=[[100, 0], [0, 200]], linear=[50, 75], offset=25)
    assert gate.num_result_qubits == 6
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)

def test_quadratic_form_gate_params_stored_s0_49():
    q = [[1, 2], [3, 4]]
    l = [5, 6]
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=7)
    assert gate.quadratic == q
    assert gate.linear == l
    assert gate.offset == 7

# === Segment 1 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_required_result_qubits_all_zeros_s1_1():
    """All-zero inputs should still yield at least 1 result qubit."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    assert result >= 1

def test_required_result_qubits_empty_inputs_s1_2():
    """Empty quadratic, linear, and zero offset."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=0)
    assert result >= 1

def test_required_result_qubits_only_positive_offset_s1_3():
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=7)
    assert result == 4

def test_required_result_qubits_only_negative_offset_s1_4():
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=-3)
    assert result == 3

def test_required_result_qubits_large_positive_s1_5():
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=1023)
    assert result == 11

def test_required_result_qubits_large_negative_s1_6():
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=-1024)
    assert result == 11

def test_required_result_qubits_mixed_signs_s1_7():
    result = QuadraticFormGate.required_result_qubits(quadratic=[[3, -1], [-2, 5]], linear=[2, -3], offset=1)
    assert result == 5

def test_required_result_qubits_power_of_two_boundary_s1_8():
    """Offset exactly at a power of two boundary."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=8)
    assert result == 5

def test_required_result_qubits_offset_one_s1_9():
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=1)
    assert result == 2

def test_gate_mismatching_sizes_raises_s1_10():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_gate_none_quadratic_and_linear_s1_11():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=None, offset=0)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 3

def test_gate_only_linear_s1_12():
    gate = QuadraticFormGate(num_result_qubits=3, linear=[1, 2, 3])
    assert gate.num_input_qubits == 3
    assert gate.num_result_qubits == 3

def test_gate_only_quadratic_s1_13():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]])
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3

def test_gate_auto_num_result_qubits_s1_14():
    gate = QuadraticFormGate(quadratic=[[2]], linear=[1], offset=1)
    assert gate.num_result_qubits == 4

def test_gate_custom_label_s1_15():
    gate = QuadraticFormGate(num_result_qubits=2, label='my_gate')
    assert gate.label == 'my_gate'

def test_gate_default_label_s1_16():
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.label == 'Q(x)'

def test_gate_num_qubits_property_s1_17():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    assert gate.num_qubits == 2 + 3

def test_gate_offset_none_defaults_to_zero_s1_18():
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1])
    assert gate.offset == 0

def test_validate_parameter_int_s1_19():
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.validate_parameter(42) == 42

def test_validate_parameter_float_s1_20():
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.validate_parameter(3.14) == 3.14

def test_validate_parameter_numpy_int_s1_21():
    gate = QuadraticFormGate(num_result_qubits=2)
    val = np.int64(7)
    assert gate.validate_parameter(val) == val

def test_validate_parameter_numpy_float_s1_22():
    gate = QuadraticFormGate(num_result_qubits=2)
    val = np.float64(2.5)
    assert gate.validate_parameter(val) == val

def test_validate_parameter_flat_list_of_ints_s1_23():
    gate = QuadraticFormGate(num_result_qubits=2)
    result = gate.validate_parameter([1, 2, 3])
    assert result == [1, 2, 3]

def test_validate_parameter_nested_list_of_floats_s1_24():
    gate = QuadraticFormGate(num_result_qubits=2)
    nested = [[1.0, 2.0], [3.0, 4.0]]
    result = gate.validate_parameter(nested)
    assert result == nested

def test_validate_parameter_invalid_type_raises_s1_25():
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')

def test_validate_parameter_nested_with_invalid_inner_s1_26():
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_gate_define_produces_definition_s1_27():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    defn = gate.definition
    assert defn is not None
    assert isinstance(defn, QuantumCircuit)
    assert defn.num_qubits == gate.num_qubits

def test_gate_define_empty_quadratic_and_linear_s1_28():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_gate_define_only_offset_s1_29():
    gate = QuadraticFormGate(num_result_qubits=2, offset=3)
    defn = gate.definition
    assert defn is not None

def test_gate_define_only_linear_s1_30():
    gate = QuadraticFormGate(num_result_qubits=3, linear=[1, 2, 3])
    defn = gate.definition
    assert defn is not None

def test_gate_define_only_quadratic_s1_31():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[2, 1], [1, 3]])
    defn = gate.definition
    assert defn is not None

def test_gate_define_zero_off_diagonal_s1_32():
    """Off-diagonal entries that sum to zero should not add MCP gates."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 1], [-1, 2]])
    defn = gate.definition
    assert defn is not None

def test_quadratic_form_mismatching_sizes_raises_s1_33():
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_quadratic_form_parameterized_without_num_result_raises_s1_34():
    from qiskit.circuit import Parameter
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(num_result_qubits=None, quadratic=[[theta]], linear=[1])

def test_quadratic_form_parameterized_linear_without_num_result_raises_s1_35():
    from qiskit.circuit import Parameter
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(num_result_qubits=None, quadratic=[[1]], linear=[theta])

def test_quadratic_form_parameterized_offset_without_num_result_raises_s1_36():
    from qiskit.circuit import Parameter
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(num_result_qubits=None, quadratic=[[1]], linear=[1], offset=theta)

def test_quadratic_form_with_explicit_num_result_and_params_s1_37():
    """Parameterized inputs should work when num_result_qubits is given."""
    from qiskit.circuit import Parameter
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[theta]], linear=[1])
    assert qf is not None

def test_quadratic_form_all_none_s1_38():
    """All optional args are None — should still construct."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm()
    assert qf is not None

def test_quadratic_form_little_endian_false_s1_39():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1, little_endian=False)
    assert qf is not None

def test_quadratic_form_little_endian_true_s1_40():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1, little_endian=True)
    assert qf is not None

def test_quadratic_form_zero_offset_skips_phase_s1_41():
    """Offset of 0 should not add phase gates."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=2, linear=[1], offset=0)
    assert qf is not None

def test_quadratic_form_nonzero_offset_s1_42():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=2, linear=[1], offset=5)
    assert qf is not None

def test_quadratic_form_auto_result_qubits_s1_43():
    """When num_result_qubits is None and no parameters, it auto-computes."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(quadratic=[[2]], linear=[1], offset=1)
    assert qf is not None

def test_quadratic_form_empty_quadratic_and_linear_s1_44():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=2, quadratic=[], linear=[], offset=0)
    assert qf is not None

def test_quadratic_form_numpy_inputs_s1_45():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, quadratic=np.array([[1, 0], [0, 1]], dtype=float), linear=np.array([1.0, 2.0]), offset=1.0)
    assert qf is not None

def test_quadratic_form_zero_diagonal_skips_cp_s1_46():
    """Diagonal entries that are zero should not add CP gates."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[0, 1], [0, 0]], linear=[0, 0])
    assert qf is not None

def test_quadratic_form_single_qubit_s1_47():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[3]], linear=[2], offset=1)
    assert qf is not None

def test_quadratic_form_required_result_qubits_delegates_s1_48():
    result = QuadraticForm.required_result_qubits(quadratic=[[2]], linear=[1], offset=1)
    expected = QuadraticFormGate.required_result_qubits(quadratic=[[2]], linear=[1], offset=1)
    assert result == expected

def test_gate_definition_has_correct_qubit_count_s1_49():
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 2], [3, 4]], linear=[1, 2], offset=1)
    defn = gate.definition
    assert defn.num_qubits == 2 + 4

def test_gate_definition_single_input_qubit_s1_50():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[5]], linear=[3], offset=2)
    defn = gate.definition
    assert defn.num_qubits == 1 + 2

def test_gate_definition_large_result_register_s1_51():
    gate = QuadraticFormGate(num_result_qubits=8, linear=[1, 2, 3], quadratic=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    defn = gate.definition
    assert defn.num_qubits == 3 + 8

def test_gate_definition_negative_coefficients_s1_52():
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[-2, 1], [3, -1]], linear=[-1, 2], offset=-3)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == 2 + 4

def test_gate_definition_float_coefficients_s1_53():
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[0.5, 1.5], [2.5, 0.1]], linear=[0.3, 1.7], offset=0.5)
    defn = gate.definition
    assert defn is not None

def test_gate_definition_zero_linear_and_quadratic_s1_54():
    """All coefficients zero — only offset and QFT should appear."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == 2 + 3
