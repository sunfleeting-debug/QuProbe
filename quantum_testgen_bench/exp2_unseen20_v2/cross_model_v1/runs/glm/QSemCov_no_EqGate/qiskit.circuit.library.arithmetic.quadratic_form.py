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

# === Segment 4 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _result_amplitudes(state, num_input_qubits, num_result_qubits):
    """Extract result-register amplitudes while preserving Qiskit qubit ordering."""
    tensor = np.asarray(state.data).reshape(2 ** num_result_qubits, 2 ** num_input_qubits)
    return tensor

def test_qsc_r1_constructors_reject_mismatched_coefficients_s4_1():
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticFormGate(quadratic=[[1.0, 0.0]], linear=[1.0, 2.0])
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(quadratic=[[1.0, 0.0]], linear=[1.0, 2.0])

def test_qsc_r1_gate_metadata_and_inferred_sizes_s4_2():
    gate = QuadraticFormGate(linear=[1, 2], label='custom-form')
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'custom-form'
    assert gate.num_qubits == 5
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.quadratic == []
    assert gate.linear == [1, 2]
    assert gate.offset == 0
    empty_gate = QuadraticFormGate()
    assert empty_gate.num_input_qubits == 1
    assert empty_gate.num_result_qubits == 1
    assert empty_gate.num_qubits == 2

def test_qsc_r1_validate_parameter_accepts_documented_numeric_forms_s4_3():
    gate = QuadraticFormGate()
    theta = Parameter('theta')
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(5.5)) == 5.5
    assert gate.validate_parameter(theta) is theta
    assert gate.validate_parameter([1, 2.5, np.int32(3)]) == [1, 2.5, np.int32(3)]
    assert gate.validate_parameter([[1, 2.5], [np.int64(3), 4]]) == [[1, 2.5], [np.int64(3), 4]]
    np.testing.assert_array_equal(gate.validate_parameter(np.array([[1.0, 2.0]])), np.array([[1.0, 2.0]]))

def test_qsc_r1_validate_parameter_rejects_invalid_nested_values_s4_4():
    gate = QuadraticFormGate()
    invalid = [[1, object()]]
    with pytest.raises(CircuitError, match='Invalid parameter type .* for QuadraticFormGate'):
        gate.validate_parameter(invalid)
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

# === Segment 5 ===
import math
import numpy as np
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _result_amplitudes_s5(state, num_input_qubits, num_result_qubits):
    """Extract result-register amplitudes while preserving Qiskit qubit ordering."""
    tensor = np.asarray(state.data).reshape(2 ** num_input_qubits, 2 ** num_result_qubits)
    return tensor.T

def test_qsc_r1_required_result_qubits_are_exact_s5_1():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([[1], [2]], [], 0) == 3
    assert QuadraticFormGate.required_result_qubits([], [1, 2], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[1.0, 0.0], [0.0, 1.0]], [-1.0, 0.0], 0.5) == 3
    assert QuadraticForm.required_result_qubits([], [], 0) == 1
    assert QuadraticForm.required_result_qubits([[1], [2]], [], 0) == 3

# === Segment 6 ===
import math
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _quadratic_value(x, quadratic, linear, offset):
    """Evaluate the binary quadratic form with qubit 0 as the least-significant bit."""
    value = float(offset)
    num_input_qubits = max(1, len(linear), len(quadratic))
    for j in range(num_input_qubits):
        bit_j = x >> j & 1
        if j < len(linear):
            value += float(linear[j]) * bit_j
        if j < len(quadratic):
            value += float(quadratic[j][j]) * bit_j
    for j in range(num_input_qubits):
        for k in range(j + 1, num_input_qubits):
            value += (float(quadratic[j][k]) + float(quadratic[k][j])) * (x >> j & 1) * (x >> k & 1)
    return value

def _actual_state(qf):
    """Return the statevector in Qiskit's integer basis, with qubit 0 least significant."""
    return np.asarray(Statevector(qf).data, dtype=complex)

def _assert_quadratic_form_oracle(qf, quadratic, linear, offset, num_result_qubits):
    """Compare the circuit against a first-principles Fourier-phase oracle."""
    num_input_qubits = max(1, len(linear), len(quadratic))
    dimension = 2 ** (num_input_qubits + num_result_qubits)
    actual = _actual_state(qf)
    expected = np.zeros(dimension, dtype=complex)
    for x in range(2 ** num_input_qubits):
        value = _quadratic_value(x, quadratic, linear, offset)
        result = int(value) % 2 ** num_result_qubits
        expected[x + (result << num_input_qubits)] = np.exp(2j * math.pi * value * value / 2 ** num_result_qubits) / math.sqrt(2 ** num_result_qubits)
    np.testing.assert_allclose(np.abs(actual) ** 2, np.abs(expected) ** 2, rtol=1e-06, atol=1e-07)
    reference_indices = np.flatnonzero(np.abs(expected) > 0.5)
    assert reference_indices.size == 2 ** num_input_qubits
    global_phase = actual[reference_indices[0]] / expected[reference_indices[0]]
    np.testing.assert_allclose(abs(global_phase), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual, global_phase * expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_parameterized_constructor_requires_explicit_result_qubits_s6_1():
    parameter = Parameter('theta')
    cases = [{'linear': [parameter]}, {'quadratic': [[parameter]]}, {'offset': parameter}]
    for kwargs in cases:
        with pytest.warns(DeprecationWarning, match='QuadraticFormGate'):
            with pytest.raises(ValueError, match='If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized'):
                QuadraticForm(**kwargs)

def test_qsc_r2_mismatched_coefficients_are_rejected_by_both_apis_s6_2():
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0]
    with pytest.warns(DeprecationWarning, match='QuadraticFormGate'):
        with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
            QuadraticForm(quadratic=quadratic, linear=linear)
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticFormGate(quadratic=quadratic, linear=linear)

# === Segment 7 ===
import math
import numpy as np
import pytest
from qiskit.circuit import CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _quadratic_value_s7(x, quadratic, linear, offset):
    """Evaluate the binary quadratic form with qubit 0 as the least-significant bit."""
    value = float(offset)
    num_input_qubits = max(1, len(linear), len(quadratic))
    for j in range(num_input_qubits):
        bit_j = x >> j & 1
        if j < len(linear):
            value += float(linear[j]) * bit_j
        if j < len(quadratic):
            value += float(quadratic[j][j]) * bit_j
    for j in range(num_input_qubits):
        for k in range(j + 1, num_input_qubits):
            value += (float(quadratic[j][k]) + float(quadratic[k][j])) * (x >> j & 1) * (x >> k & 1)
    return value

def _actual_state_s7(qf):
    """Return the statevector in Qiskit's integer basis, with qubit 0 least significant."""
    return np.asarray(Statevector(qf).data, dtype=complex)

def _assert_quadratic_form_oracle_s7(qf, quadratic, linear, offset, num_result_qubits):
    """Compare the circuit against a first-principles Fourier-phase oracle."""
    num_input_qubits = max(1, len(linear), len(quadratic))
    dimension = 2 ** (num_input_qubits + num_result_qubits)
    actual = _actual_state_s7(qf)
    expected = np.zeros(dimension, dtype=complex)
    for x in range(2 ** num_input_qubits):
        value = _quadratic_value_s7(x, quadratic, linear, offset)
        result = int(value) % 2 ** num_result_qubits
        expected[x + (result << num_input_qubits)] = np.exp(2j * math.pi * value * value / 2 ** num_result_qubits) / math.sqrt(2 ** num_result_qubits) / math.sqrt(2 ** num_input_qubits)
    np.testing.assert_allclose(np.abs(actual) ** 2, np.abs(expected) ** 2, rtol=1e-06, atol=1e-07)
    reference_indices = np.flatnonzero(np.abs(expected) > 0.5 / math.sqrt(dimension))
    assert reference_indices.size == 2 ** num_input_qubits
    global_phase = actual[reference_indices[0]] / expected[reference_indices[0]]
    np.testing.assert_allclose(abs(global_phase), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual, global_phase * expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_nested_parameter_type_contract_is_exact_s7_1():
    gate = QuadraticFormGate(num_result_qubits=2)
    invalid = [[1, object()]]
    with pytest.raises(CircuitError) as exc_info:
        gate.validate_parameter(invalid)
    assert str(exc_info.value) == '"Invalid parameter type <class \'list\'> for QuadraticFormGate"'
