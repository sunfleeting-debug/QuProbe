# === Segment 0 ===
import pytest
import numpy as np
from qiskit.circuit import QuantumCircuit, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_form_mismatching_sizes_s0_1():
    """
    Test that a ValueError is raised when quadratic and linear have mismatching sizes.
    Covers lines 97-99.
    """
    quadratic = [[1, 0], [0, 1]]
    linear = [1]
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear.'):
        QuadraticForm(quadratic=quadratic, linear=linear)

def test_quadratic_form_parameterized_no_num_result_qubits_s0_2():
    """
    Test that a ValueError is raised when num_result_qubits is not specified
    but the quadratic form is parameterized.
    Covers lines 114-125.
    """
    p = Parameter('p')
    quadratic = [[p, 0], [0, 1]]
    linear = [1, 1]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'):
        QuadraticForm(quadratic=quadratic, linear=linear)
    linear = [p, 1]
    quadratic = [[1, 0], [0, 1]]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'):
        QuadraticForm(quadratic=quadratic, linear=linear)
    offset = p
    linear = [1, 1]
    quadratic = [[1, 0], [0, 1]]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'):
        QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)

def test_quadratic_form_basic_execution_s0_3():
    """
    Test basic execution of QuadraticForm to cover the main logic.
    Covers lines 102-174.
    """
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    num_result_qubits = 5
    little_endian = True
    qc = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)
    assert qc.num_qubits == 2 + num_result_qubits
    assert qc.name == 'Q(x)'
    qc_le_false = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=False)
    assert qc_le_false.num_qubits == 2 + num_result_qubits
    qc_offset_zero = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=0)
    assert qc_offset_zero.num_qubits == 2 + num_result_qubits
    qc_no_quad = QuadraticForm(num_result_qubits=num_result_qubits, linear=linear, offset=offset)
    assert qc_no_quad.num_qubits == 2 + num_result_qubits
    qc_no_lin = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, offset=offset)
    assert qc_no_lin.num_qubits == 2 + num_result_qubits
    qc_no_offset = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear)
    assert qc_no_offset.num_qubits == 2 + num_result_qubits
    qc_auto_res = QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    assert qc_auto_res.num_qubits > 2
    qc_zeros = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    assert qc_zeros.num_qubits == 2 + num_result_qubits
    quad_np = np.array([[1, 2], [3, 4]])
    lin_np = np.array([5, 6])
    qc_np = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quad_np, linear=lin_np, offset=7)
    assert qc_np.num_qubits == 2 + num_result_qubits

# === Segment 1 ===
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_quadratic_and_linear_mismatched_sizes_s1_1():
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear.'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[[1], [2], [3]])

def test_quadratic_and_linear_matching_sizes_s1_2():
    gate = QuadraticFormGate(num_result_qubits=10, quadratic=[[1, 0], [0, 1]], linear=[[1], [2]])
    assert gate.quadratic == [[1, 0], [0, 1]]
    assert gate.linear == [[1], [2]]
    assert gate.num_input_qubits == 2

def test_quadratic_is_none_s1_3():
    gate = QuadraticFormGate(num_result_qubits=10, linear=[[1], [2], [3]])
    assert gate.quadratic == []
    assert gate.linear == [[1], [2], [3]]
    assert gate.num_input_qubits == 3

def test_linear_is_none_s1_4():
    gate = QuadraticFormGate(num_result_qubits=10, quadratic=[[1, 0], [0, 1]])
    assert gate.quadratic == [[1, 0], [0, 1]]
    assert gate.linear == []
    assert gate.num_input_qubits == 2

def test_offset_is_none_s1_5():
    gate = QuadraticFormGate(num_result_qubits=10, quadratic=[[1, 0], [0, 1]], linear=[[1], [2]])
    assert gate.offset == 0

def test_num_result_qubits_is_none_s1_6():
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=1.5)
    assert isinstance(gate.num_result_qubits, int)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits

def test_all_parameters_provided_s1_7():
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=2.5, label='TestQ(x)')
    assert gate.num_result_qubits == 5
    assert gate.quadratic == [[1, 0], [0, 1]]
    assert gate.linear == [1, 2]
    assert gate.offset == 2.5
    assert gate.label == 'TestQ(x)'
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits

def test_default_parameters_s1_8():
    gate = QuadraticFormGate()
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1
    assert isinstance(gate.num_result_qubits, int)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
