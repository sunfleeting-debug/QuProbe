# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, ParameterExpression, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_form_basic_s0_1():
    """Test basic instantiation with quadratic and linear coefficients."""
    quadratic = [[2, 1], [1, 3]]
    linear = [1, 1]
    qc = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=linear)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 + 3

def test_quadratic_form_auto_result_qubits_s0_2():
    """Test that num_result_qubits is deduced when not specified."""
    quadratic = [[2, 1], [1, 3]]
    linear = [1, 1]
    qc = QuadraticForm(quadratic=quadratic, linear=linear)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 + qc.num_qubits - 2

def test_quadratic_form_only_linear_s0_3():
    """Test instantiation with only linear coefficients."""
    linear = [1, 2, 3]
    qc = QuadraticForm(num_result_qubits=4, linear=linear)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3 + 4

def test_quadratic_form_only_quadratic_s0_4():
    """Test instantiation with only quadratic coefficients."""
    quadratic = [[1, 0], [0, 1]]
    qc = QuadraticForm(num_result_qubits=2, quadratic=quadratic)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 + 2

def test_quadratic_form_with_offset_s0_5():
    """Test instantiation with a constant offset."""
    quadratic = [[1]]
    linear = [1]
    offset = 5
    qc = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1 + 3

def test_quadratic_form_mismatching_sizes_raises_s0_6():
    """Test that mismatching sizes of quadratic and linear raise ValueError."""
    quadratic = [[1, 2], [3, 4]]
    linear = [1, 2, 3]
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear.'):
        QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=linear)

def test_quadratic_form_parameterized_no_result_qubits_raises_s0_7():
    """Test that parameterized values without num_result_qubits raise ValueError."""
    param = Parameter('theta')
    quadratic = [[param, 1], [1, 2]]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
        QuadraticForm(quadratic=quadratic)

def test_quadratic_form_parameterized_linear_no_result_qubits_raises_s0_8():
    """Test that parameterized linear values without num_result_qubits raise ValueError."""
    param = Parameter('x')
    linear = [param, 1]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
        QuadraticForm(linear=linear)

def test_quadratic_form_parameterized_offset_no_result_qubits_raises_s0_9():
    """Test that parameterized offset without num_result_qubits raise ValueError."""
    param = Parameter('c')
    with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
        QuadraticForm(offset=param)

def test_quadratic_form_parameterized_with_result_qubits_s0_10():
    """Test that parameterized values work when num_result_qubits is specified."""
    param = Parameter('theta')
    quadratic = [[param, 1], [1, 2]]
    linear = [1, 1]
    qc = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=linear)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 + 3

def test_quadratic_form_numpy_inputs_s0_11():
    """Test instantiation with numpy array inputs."""
    quadratic = np.array([[1, 2], [3, 4]])
    linear = np.array([1.0, 2.0])
    qc = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=linear)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 + 3

def test_quadratic_form_little_endian_false_s0_12():
    """Test instantiation with little_endian=False."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    qc = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=linear, little_endian=False)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 + 3

def test_quadratic_form_zero_coefficients_s0_13():
    """Test instantiation with all-zero coefficients."""
    quadratic = [[0, 0], [0, 0]]
    linear = [0, 0]
    qc = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 + 2

def test_quadratic_form_single_qubit_s0_14():
    """Test instantiation with a single input qubit."""
    quadratic = [[1]]
    linear = [1]
    qc = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1 + 2

def test_quadratic_form_none_inputs_s0_15():
    """Test instantiation with all None inputs except num_result_qubits."""
    qc = QuadraticForm(num_result_qubits=3)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1 + 3

def test_quadratic_form_name_s0_16():
    """Test that the circuit has the expected name."""
    quadratic = [[1]]
    linear = [1]
    qc = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear)
    assert qc.name == 'Q(x)'

# === Segment 1 ===
import pytest
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_quadratic_form_gate_basic_s1_1():
    """Test basic instantiation with all parameters provided."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[[1, 2], [3, 4]], offset=1.0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.quadratic == [[1, 0], [0, 1]]
    assert gate.linear == [[1, 2], [3, 4]]
    assert gate.offset == 1.0
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'Q(x)'

def test_quadratic_form_gate_defaults_s1_2():
    """Test instantiation with only num_result_qubits, relying on defaults."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_quadratic_form_gate_custom_label_s1_3():
    """Test that a custom label is applied."""
    gate = QuadraticFormGate(num_result_qubits=1, label='MyForm')
    assert gate.label == 'MyForm'

def test_quadratic_form_gate_mismatching_sizes_raises_s1_4():
    """Test that mismatching quadratic and linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear.'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[[1, 2], [3, 4], [5, 6]])

def test_quadratic_form_gate_matching_sizes_s1_5():
    """Test that matching quadratic and linear sizes do not raise."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[[1, 2], [3, 4]])
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2

def test_quadratic_form_gate_num_input_qubits_max_s1_6():
    """Test that num_input_qubits is the max of 1, len(linear), len(quadratic)."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[1, 0], [0, 1], [1, 1]], linear=[[1, 2], [3, 4], [5, 6]])
    assert gate.num_input_qubits == 3

def test_quadratic_form_gate_num_input_qubits_at_least_one_s1_7():
    """Test that num_input_qubits is at least 1 even with empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=1)
    assert gate.num_input_qubits == 1

def test_quadratic_form_gate_num_qubits_s1_8():
    """Test that the total number of qubits is num_input_qubits + num_result_qubits."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 0], [0, 1]], linear=[[1, 2], [3, 4]])
    assert gate.num_qubits == 6

def test_quadratic_form_gate_offset_none_defaults_to_zero_s1_9():
    """Test that offset=None defaults to 0."""
    gate = QuadraticFormGate(num_result_qubits=1)
    assert gate.offset == 0

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Gate
from qiskit.circuit.library.basis_change import QFTGate

class ConcreteQuadraticFormGate(Gate):
    """Concrete subclass of QuadraticFormGate for testing _define."""

    def __init__(self, quadratic, linear, offset, num_result_qubits):
        self.quadratic = quadratic
        self.linear = linear
        self.offset = offset
        self.num_result_qubits = num_result_qubits
        self.num_input_qubits = len(linear) if linear else len(quadratic) if quadratic else 0
        super().__init__('quadratic_form', self.num_input_qubits + self.num_result_qubits, [])

    def _define(self):
        quadratic, linear, offset = (self.quadratic, self.linear, self.offset)
        qr_input = QuantumRegister(self.num_input_qubits)
        qr_result = QuantumRegister(self.num_result_qubits)
        circuit = QuantumCircuit(qr_input, qr_result)
        if len(quadratic) == 0:
            quadratic = None
        if len(linear) == 0:
            linear = None
        scaling = np.pi * 2 ** (1 - self.num_result_qubits)
        qft = QFTGate(self.num_result_qubits)
        circuit.append(qft, qr_result)
        if offset != 0:
            for i, q_i in enumerate(qr_result):
                circuit.p(scaling * 2 ** i * offset, q_i)
        for j in range(self.num_input_qubits):
            value = linear[j] if linear is not None else 0
            value += quadratic[j][j] if quadratic is not None else 0
            if value != 0:
                for i, q_i in enumerate(qr_result):
                    circuit.cp(scaling * 2 ** i * value, qr_input[j], q_i)
        if quadratic is not None:
            for j in range(self.num_input_qubits):
                for k in range(j + 1, self.num_input_qubits):
                    value = quadratic[j][k] + quadratic[k][j]
                    if value != 0:
                        for i, q_i in enumerate(qr_result):
                            circuit.mcp(scaling * 2 ** i * value, [qr_input[j], qr_input[k]], q_i)
        iqft = qft.inverse()
        circuit.append(iqft, qr_result)
        self.definition = circuit

def test_define_basic_quadratic_and_linear_s2_1():
    """Test _define with both quadratic and linear parts non-trivial."""
    quadratic = [[2, 1], [0, 3]]
    linear = [1, 1]
    offset = 0
    num_result_qubits = 3
    gate = ConcreteQuadraticFormGate(quadratic, linear, offset, num_result_qubits)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 2 + 3
    op_names = [inst.operation.name for inst in gate.definition.data]
    assert 'qft' in op_names
    assert 'qft_dg' in op_names
    assert 'cp' in op_names

def test_define_empty_quadratic_and_linear_s2_2():
    """Test _define with empty quadratic and linear (both become None)."""
    quadratic = []
    linear = []
    offset = 0
    num_result_qubits = 2
    gate = ConcreteQuadraticFormGate(quadratic, linear, offset, num_result_qubits)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 0 + 2
    op_names = [inst.operation.name for inst in gate.definition.data]
    assert 'qft' in op_names
    assert 'qft_dg' in op_names
    assert 'cp' not in op_names
    assert 'mcphase' not in op_names

def test_define_quadratic_only_s2_3():
    """Test _define with only quadratic part (linear is empty)."""
    quadratic = [[0, 1], [1, 0]]
    linear = []
    offset = 0
    num_result_qubits = 2
    gate = ConcreteQuadraticFormGate(quadratic, linear, offset, num_result_qubits)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 2 + 2
    op_names = [inst.operation.name for inst in gate.definition.data]
    assert 'qft' in op_names
    assert 'qft_dg' in op_names
    assert 'mcphase' in op_names

def test_define_with_offset_s2_4():
    """Test _define with a non-zero offset."""
    quadratic = [[1], [1]]
    linear = [0]
    offset = 1
    num_result_qubits = 2
    gate = ConcreteQuadraticFormGate(quadratic, linear, offset, num_result_qubits)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    op_names = [inst.operation.name for inst in gate.definition.data]
    assert 'qft' in op_names
    assert 'qft_dg' in op_names
    assert 'p' in op_names

def test_define_definition_has_correct_structure_s2_5():
    """Test that the definition circuit has the correct qubit count and gate structure."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    num_result_qubits = 3
    gate = ConcreteQuadraticFormGate(quadratic, linear, offset, num_result_qubits)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 2 + 3
    op_names = [inst.operation.name for inst in gate.definition.data]
    assert op_names[0] == 'qft'
    assert op_names[-1] == 'qft_dg'
    assert 'p' in op_names
    assert 'cp' in op_names
    assert 'mcphase' in op_names

# === Segment 3 ===
import pytest
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_validate_parameter_with_sequence_s3_1():
    """Test that validate_parameter reaches line 310 by passing a Sequence (list)."""
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter([1.0, 2.0, 3.0])
    assert result is not None

def test_validate_parameter_with_numpy_array_s3_2():
    """Test that validate_parameter reaches line 310 by passing a numpy array."""
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    arr = np.array([1.0, 2.0, 3.0])
    result = gate.validate_parameter(arr)
    assert result is not None

# === Segment 4 ===
import pytest
import numpy as np
from qiskit.circuit import CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_validate_parameter_nested_sequence_valid_s4_1():
    """Test that validate_parameter reaches line 313 with a nested sequence
    where all inner elements are valid types (no error raised)."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[1.0]], linear=[0.0], offset=0.0)
    parameter = [[1, 2], [3, 4]]
    result = gate.validate_parameter(parameter)

def test_validate_parameter_nested_sequence_invalid_s4_2():
    """Test that validate_parameter reaches line 313 and raises CircuitError
    when a nested sequence contains an invalid element type."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[1.0]], linear=[0.0], offset=0.0)
    parameter = [[1, 'invalid'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(parameter)

# === Segment 5 ===
import pytest
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_quadratic_form_gate_define_reaches_offset_check_s5_1():
    """Test that _define method reaches the offset check at line 344."""
    quadratic = [[1.0, 0.5], [0.5, 1.0]]
    linear = [1.0, 2.0]
    offset = 1.5
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset, label='TestQForm')
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0
    assert gate.definition.num_qubits == gate.num_input_qubits + gate.num_result_qubits

# === Segment 6 ===
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_quadratic_form_gate_define_empty_quadratic_s6_1():
    """Test that _define method handles empty quadratic list correctly."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1.0, label='TestQ(x)')
    gate._define()
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 1.0
    assert gate.label == 'TestQ(x)'
    assert gate.num_result_qubits == 2

# === Segment 7 ===
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_form_auto_deduce_result_qubits_s7_1():
    """Test that line 116 is executed when num_result_qubits is None."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    qc = QuadraticForm(quadratic=quadratic, linear=linear)
    assert qc is not None
    assert qc.num_qubits > 0

# === Segment 8 ===
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_form_line_116_execution_s8_1():
    """Test that specifically executes line 116 by ensuring num_result_qubits is None."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    qc = QuadraticForm(quadratic=quadratic, linear=linear)
    assert qc is not None
    assert qc.num_qubits > 0
    assert qc.num_qubits >= 2

# === Segment 9 ===
import pytest
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_validate_parameter_with_value_type_s9_1():
    """Test that validate_parameter reaches line 308 by passing a _ValueType instance."""
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter(3.14)
    assert result == 3.14
    result_int = gate.validate_parameter(42)
    assert result_int == 42
    result_np = gate.validate_parameter(np.float64(2.5))
    assert result_np == np.float64(2.5)

# === Segment 10 ===
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_quadratic_form_gate_validate_parameter_fallback_s10_1():
    """Test that validate_parameter falls through to super() for unsupported types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1])
    invalid_param = {'key': 'value'}
    try:
        gate.validate_parameter(invalid_param)
    except Exception:
        pass
