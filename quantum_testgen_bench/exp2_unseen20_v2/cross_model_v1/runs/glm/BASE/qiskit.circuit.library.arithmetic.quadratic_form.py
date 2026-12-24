# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _prepare_uniform_inputs(num_input_qubits):
    circuit = QuantumCircuit(num_input_qubits)
    circuit.h(circuit.qubits)
    return circuit

def _probability_matrix(circuit, num_input_qubits):
    probabilities = np.abs(Statevector(circuit).data) ** 2
    return probabilities.reshape(2 ** num_input_qubits, -1)

def _reverse_bits(value, num_bits):
    return int(f'{value:0{num_bits}b}'[::-1], 2)

def test_required_result_qubits_matches_explicit_bound_formula_s0_1():
    quadratic = [[0.25, 1.5], [1.5, 2.75]]
    linear = [-3.5, 4.0]
    offset = -1.25
    negative_bound = -3.5 - 1.25
    positive_bound = 0.25 + 1.5 + 1.5 + 2.75 + 4.0
    expected = 1 + max(math.ceil(math.log2(max(-negative_bound, 1))), math.ceil(math.log2(positive_bound + 1)))
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected == 5

def test_gate_validates_supported_parameter_values_s0_2():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    theta = Parameter('theta')
    for value in (1, 2.5, np.int64(3), np.float64(4.5), theta):
        assert gate.validate_parameter(value) is value
    vector = [1.0, 2.0]
    matrix = [[1.0, 2.0], [3.0, 4.0]]
    assert gate.validate_parameter(vector) is vector
    assert gate.validate_parameter(matrix) is matrix

def test_gate_rejects_invalid_parameter_values_s0_3():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter([[1.0, object()]])
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

def test_gate_supports_parameterized_coefficients_with_explicit_width_s0_4():
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, 0], [0, 1]], linear=[2, 0], offset=theta)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert theta in gate.definition.parameters
    assert len(gate.definition.parameters) == 1

def test_deprecated_form_supports_parameterized_coefficients_with_explicit_width_s0_5():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        form = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0], [0, 1]], linear=[2, 0], offset=theta)
    assert form.num_qubits == 5
    assert form.qregs[0].size == 2
    assert form.qregs[1].size == 3
    assert theta in form.parameters

def test_form_rejects_mismatched_linear_and_quadratic_sizes_s0_6():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

# === Segment 1 ===
import math
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _prepare_uniform_inputs_s1(num_input_qubits):
    circuit = QuantumCircuit(num_input_qubits)
    circuit.h(circuit.qubits)
    return circuit

def _probability_matrix_s1(circuit, num_input_qubits):
    probabilities = np.abs(Statevector(circuit).data) ** 2
    return probabilities.reshape(2 ** num_input_qubits, -1)

def _reverse_bits_s1(value, num_bits):
    return int(f'{value:0{num_bits}b}'[::-1], 2)

def test_required_result_qubits_accepts_numpy_sequences_s1_1():
    quadratic = np.array([[1.0, 2.0], [3.0, 4.0]])
    linear = np.array([-5.0, 6.0])
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, -2.0) == 6
    assert QuadraticForm.required_result_qubits(quadratic, linear, -2.0) == 6

def test_gate_public_attributes_and_definition_structure_s1_2():
    quadratic = [[1, 1], [0, 2]]
    linear = [1, 0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=0, label='my-form')
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'my-form'
    assert gate.num_qubits == 5
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.quadratic is quadratic
    assert gate.linear is linear
    assert gate.offset == 0
    operation_counts = {}
    for instruction in gate.definition.data:
        name = instruction.operation.name
        operation_counts[name] = operation_counts.get(name, 0) + 1
    assert operation_counts.get('cp', 0) == 6
    assert operation_counts.get('mcphase', 0) == 3
    assert operation_counts.get('p', 0) == 0
    assert sum(('qft' in name.lower() for name in operation_counts)) == 2
    assert gate.definition.num_qubits == 5
    assert len(gate.definition.clbits) == 0

def test_gate_definition_linear_only_and_offset_branches_s1_3():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[1], offset=2)
    operation_counts = {}
    for instruction in gate.definition.data:
        name = instruction.operation.name
        operation_counts[name] = operation_counts.get(name, 0) + 1
    assert operation_counts.get('cp', 0) == 2
    assert operation_counts.get('mcphase', 0) == 0
    assert operation_counts.get('p', 0) == 2
    assert gate.num_input_qubits == 1
    assert gate.num_qubits == 3

# === Segment 2 ===
import math
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, ParameterExpression, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_quadratic_form_defaults_to_one_input_and_at_least_one_result_qubit_s2_1():
    """Exercise all default-argument paths in QuadraticForm.__init__."""
    circuit = QuadraticForm()
    assert circuit.num_qubits == len(circuit.qubits)
    assert len(circuit.qregs) == 2
    assert circuit.qregs[0].size == 1
    assert circuit.qregs[1].size >= 1
    assert circuit.num_qubits == circuit.qregs[0].size + circuit.qregs[1].size

@pytest.mark.parametrize('kwargs', [{'quadratic': [[Parameter('a')]]}, {'linear': [Parameter('b')]}, {'offset': Parameter('c')}])
def test_quadratic_form_rejects_parameterized_width_deduction_s2_2(kwargs):
    """A result width cannot be inferred from an unbound parameter."""
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(**kwargs)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_quadratic_form_defaults_to_one_input_and_one_result_qubit_s3_1():
    """Exercise the default-argument paths in QuadraticForm.__init__."""
    circuit = QuadraticForm()
    assert len(circuit.qregs) == 2
    assert circuit.qregs[0].size == 1
    assert circuit.qregs[1].size == 1
    assert circuit.num_qubits == 2

def test_quadratic_form_deduces_result_qubits_from_numeric_coefficients_s3_2():
    """The result width is inferred when all coefficients are numeric."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [2.0, 3.0]
    offset = 4.0
    expected = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    circuit = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    assert expected == 5
    assert len(circuit.qregs) == 2
    assert circuit.qregs[0].size == 2
    assert circuit.qregs[1].size == 5
    assert circuit.num_qubits == 7

@pytest.mark.parametrize('kwargs', [{'quadratic': [[Parameter('a')]]}, {'linear': [Parameter('b')]}, {'offset': Parameter('c')}])
def test_quadratic_form_rejects_parameterized_width_deduction_s3_3(kwargs):
    """A result width cannot be inferred from an unbound parameter."""
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(**kwargs)

def test_quadratic_form_gate_defaults_and_deduces_width_s3_4():
    """Exercise default and inferred-width paths in QuadraticFormGate.__init__."""
    default_gate = QuadraticFormGate()
    assert default_gate.num_input_qubits == 1
    assert default_gate.num_result_qubits == 1
    assert default_gate.num_qubits == 2
    assert default_gate.quadratic == []
    assert default_gate.linear == []
    assert default_gate.offset == 0
    assert default_gate.name == 'QuadraticForm'
    assert default_gate.label == 'Q(x)'
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [2.0, 3.0]
    offset = 4.0
    expected = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert expected == 5
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 5
    assert gate.num_qubits == 7
    assert gate.quadratic is quadratic
    assert gate.linear is linear
    assert gate.offset == offset

@pytest.mark.parametrize(('quadratic', 'linear'), [(None, None), ([], None), (None, []), ([], [])])
def test_quadratic_form_gate_definition_handles_empty_coefficients_s3_5(quadratic, linear):
    """Exercise the empty quadratic and linear branches in _define."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits
    assert len(definition.qregs) == 2
    assert definition.qregs[0].size == gate.num_input_qubits
    assert definition.qregs[1].size == gate.num_result_qubits
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, circuit.qubits)
    amplitudes = Statevector(circuit).data
    np.testing.assert_allclose(amplitudes, np.array([1.0, 0.0, 0.0, 0.0], dtype=complex), atol=1e-08)
    np.testing.assert_allclose(np.sum(np.abs(amplitudes) ** 2), 1.0, atol=1e-12)
