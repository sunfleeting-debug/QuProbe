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
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.circuit.library.basis_change import QFTGate
from qiskit.quantum_info import Operator

def _projector(state):
    """Return the gauge-invariant projector of a pure state."""
    return np.outer(state, state.conj())

def _assert_states_equal(actual, expected):
    """Compare pure states without depending on an arbitrary global phase."""
    np.testing.assert_allclose(_projector(actual), _projector(expected), rtol=1e-06, atol=1e-07)
    overlap = abs(np.vdot(expected, actual))
    assert overlap == pytest.approx(1.0, rel=1e-06, abs=1e-07)

def _reference_result_matrix(quadratic, linear, offset, num_input_qubits, num_result_qubits):
    """Construct the result-register matrix from the encoded phase polynomial."""
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    dimension = 2 ** num_result_qubits
    qft = QFTGate(num_result_qubits)
    qft_matrix = Operator(qft).data
    iqft_matrix = Operator(qft.inverse()).data
    result_matrix = np.zeros((dimension, dimension), dtype=complex)
    for x in range(2 ** num_input_qubits):
        bits = [x >> j & 1 for j in range(num_input_qubits)]
        value = offset
        if linear is not None:
            value += sum((linear[j] * bits[j] for j in range(num_input_qubits)))
        if quadratic is not None:
            value += sum((quadratic[j][k] * bits[j] * bits[k] for j in range(num_input_qubits) for k in range(num_input_qubits)))
        phase = np.empty(dimension, dtype=complex)
        for y in range(dimension):
            phase[y] = np.exp(1j * scaling * y * value)
        result_matrix[:, x] = iqft_matrix @ (phase * qft_matrix[:, x])
    return result_matrix

def test_qsc_r1_required_result_qubits_exact_signed_bounds_s4_1():
    """Result-register sizes follow the implementation's signed-value bounds."""
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([[2]], [1], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[-2]], [1], 0) == 2
    assert QuadraticFormGate.required_result_qubits([[2, -1], [-1, 3]], [1, -2], -4) == 4
    assert QuadraticFormGate.required_result_qubits([[0.5]], [0.25], 0.75) == 3
    assert QuadraticForm.required_result_qubits([], [], 0) == 1

def test_qsc_r1_gate_exposes_parameters_dimensions_and_label_s4_2():
    """The gate stores all construction parameters and derived dimensions."""
    quadratic = [[2, 1], [1, 3]]
    linear = [1, 2]
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=7, label='integer-form')
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 4
    assert gate.num_qubits == 6
    assert gate.label == 'integer-form'
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == 7

def test_qsc_r1_gate_derives_dimensions_without_explicit_result_count_s4_3():
    """Omitting the result count derives it from the coefficient bounds."""
    gate = QuadraticFormGate(quadratic=[[2]], linear=[1])
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 4

def test_qsc_r1_validate_parameter_accepts_documented_numeric_types_s4_4():
    """Scalars, NumPy scalars, arrays, sequences, and parameters are accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    parameter = Parameter('theta')
    assert gate.validate_parameter(1) == 1
    assert gate.validate_parameter(1.25) == 1.25
    assert gate.validate_parameter(np.int64(3)) == 3
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    assert gate.validate_parameter(parameter) is parameter
    sequence = [1, 2.5, np.int64(3)]
    assert gate.validate_parameter(sequence) is sequence
    array = np.array([[1, 2], [3, 4]], dtype=float)
    assert gate.validate_parameter(array) is array

def test_qsc_r1_validate_parameter_rejects_invalid_nested_values_s4_5():
    """Nested parameters containing unsupported objects raise CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, object()]])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 2], [3, object()]])

def test_qsc_r1_mismatched_dimensions_raise_value_error_s4_6():
    """Quadratic and linear coefficient dimensions must agree."""
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1])
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_gate_inverse_is_the_exact_adjoint_s4_7():
    """The inherited inverse operation recovers the original unitary."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0.25, 0.5], [0.5, 0.75]], linear=[0.125, 0.375], offset=0.625)
    unitary = Operator(gate).data
    inverse_gate = gate.inverse()
    inverse_unitary = Operator(inverse_gate).data
    np.testing.assert_allclose(inverse_unitary, unitary.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(inverse_unitary @ unitary, np.eye(unitary.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_legacy_little_endian_variants_are_unitary_s4_8():
    """Both documented legacy register conventions produce exact unitaries."""
    quadratic = [[2, 1], [1, 3]]
    linear = [1, 2]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        little_endian = QuadraticForm(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=3, little_endian=True)
        big_endian = QuadraticForm(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=3, little_endian=False)
    for circuit in (little_endian, big_endian):
        matrix = Operator(circuit).data
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_empty_coefficients_construct_one_input_and_one_result_qubit_s4_9():
    """Empty coefficient lists use the documented minimum dimensions."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[], linear=[], offset=0)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    matrix = Operator(gate).data
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_qsc_r2_parameterized_quadratic_requires_result_qubits_s5_1():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[theta]])

def test_qsc_r2_parameterized_linear_requires_result_qubits_s5_2():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=[theta])

def test_qsc_r2_parameterized_offset_requires_result_qubits_s5_3():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[1.0, 0.25], [0.25, 2.0]], linear=[0.5, -1.25], offset=theta)

def test_qsc_r2_parameterized_quadratic_entry_requires_result_qubits_s5_4():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[1.0, theta], [theta, 2.0]])
