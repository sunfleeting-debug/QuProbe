# === Segment 0 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _legacy_form(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        return QuadraticForm(**kwargs)

def _apply_to_amplitudes(operation, amplitudes):
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.initialize(amplitudes, circuit.qubits)
    circuit.append(operation, circuit.qubits)
    return Statevector.from_instruction(circuit).data

def _expected_added_amplitudes(amplitudes, num_inputs, num_results, values):
    """Result qubits occupy the high-order bits in Qiskit's basis indexing."""
    modulus = 1 << num_results
    expected = np.zeros_like(amplitudes)
    for index, amplitude in enumerate(amplitudes):
        x = index % (1 << num_inputs)
        y = index >> num_inputs
        new_y = (y + values[x]) % modulus
        expected[x + (new_y << num_inputs)] = amplitude
    return expected

def test_gate_adds_quadratic_form_to_arbitrary_complex_result_state_s0_1():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[2]], linear=[-1], offset=1)
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=8) + 1j * rng.normal(size=8)
    amplitudes /= np.linalg.norm(amplitudes)
    actual = _apply_to_amplitudes(gate, amplitudes)
    expected = _expected_added_amplitudes(amplitudes, 1, 2, [1, 2])
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(actual), 1, atol=1e-12)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 3

def test_gate_off_diagonal_terms_and_modular_wraparound_s0_2():
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[1, 2], [-3, 0]], linear=[-1, 0], offset=0)
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=8) + 1j * rng.normal(size=8)
    amplitudes /= np.linalg.norm(amplitudes)
    actual = _apply_to_amplitudes(gate, amplitudes)
    expected = _expected_added_amplitudes(amplitudes, 2, 1, [0, 0, 0, -1])
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(actual), 1, atol=1e-12)

def test_zero_gate_is_identity_on_entangled_complex_input_s0_3():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=None)
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=8) + 1j * rng.normal(size=8)
    amplitudes /= np.linalg.norm(amplitudes)
    np.testing.assert_allclose(_apply_to_amplitudes(gate, amplitudes), amplitudes, atol=1e-12)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2

@pytest.mark.parametrize(('quadratic', 'linear', 'offset', 'expected'), [([], [], 0, 1), ([[0]], [0], 0, 1), ([[-2]], [0], 0, 2), ([[0]], [3], 1, 4), ([[1, -2], [-3, 0]], [2, -1], -1, 4)])
def test_required_result_qubits_bounds_s0_4(quadratic, linear, offset, expected):
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == expected
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_result_qubits == expected
    assert gate.num_input_qubits == max(1, len(quadratic), len(linear))

@pytest.mark.parametrize('form_class', [QuadraticFormGate, QuadraticForm])
def test_mismatched_quadratic_and_linear_sizes_rejected_s0_5(form_class):
    kwargs = {'quadratic': [[1, 0], [0, 1]], 'linear': [1]}
    with pytest.raises(ValueError, match='Mismatching sizes'):
        if form_class is QuadraticForm:
            _legacy_form(**kwargs)
        else:
            form_class(**kwargs)

def test_legacy_form_computes_signed_values_in_both_result_endiannesses_s0_6():
    for little_endian, encoded_values in [(True, [1, 3]), (False, [2, 3])]:
        form = _legacy_form(num_result_qubits=2, quadratic=[[-1]], linear=[-1], offset=1, little_endian=little_endian)
        for x, encoded in enumerate(encoded_values):
            circuit = QuantumCircuit(3)
            if x:
                circuit.x(0)
            circuit.compose(form, inplace=True)
            actual = Statevector.from_instruction(circuit).data
            expected = np.zeros(8, dtype=complex)
            expected[x + 2 * encoded] = 1
            np.testing.assert_allclose(actual, expected, atol=1e-12)

def test_legacy_form_off_diagonal_and_zero_coefficients_s0_7():
    form = _legacy_form(num_result_qubits=1, quadratic=[[1, 2], [-3, 0]], linear=[-1, 0], offset=0)
    for x in range(4):
        circuit = QuantumCircuit(3)
        for bit in range(2):
            if x >> bit & 1:
                circuit.x(bit)
        circuit.compose(form, inplace=True)
        expected = np.zeros(8, dtype=complex)
        expected[x + (4 if x == 3 else 0)] = 1
        np.testing.assert_allclose(Statevector.from_instruction(circuit).data, expected, atol=1e-12)

@pytest.mark.parametrize('kwargs', [{'quadratic': [[Parameter('a')]]}, {'linear': [Parameter('a')]}, {'offset': Parameter('a')}])
def test_legacy_parameterized_form_requires_explicit_result_width_s0_8(kwargs):
    with pytest.raises(ValueError, match='number of result qubits'):
        _legacy_form(**kwargs)

def test_legacy_parameterized_linear_term_can_be_bound_and_executed_s0_9():
    coefficient = Parameter('a')
    form = _legacy_form(num_result_qubits=2, linear=[coefficient], offset=1)
    bound = form.assign_parameters({coefficient: 2})
    circuit = QuantumCircuit(3)
    circuit.x(0)
    circuit.compose(bound, inplace=True)
    expected = np.zeros(8, dtype=complex)
    expected[1 + 2 * 3] = 1
    np.testing.assert_allclose(Statevector.from_instruction(circuit).data, expected, atol=1e-12)

def test_gate_parameter_validation_accepts_numeric_and_symbolic_coefficients_s0_10():
    gate = QuadraticFormGate(num_result_qubits=1)
    parameter = Parameter('theta')
    assert gate.validate_parameter(np.int64(2)) == 2
    assert gate.validate_parameter(parameter) == parameter
    assert gate.validate_parameter([1, parameter]) == [1, parameter]
    assert gate.validate_parameter([[1, 2], [parameter, 0]]) == [[1, 2], [parameter, 0]]

@pytest.mark.parametrize('invalid', [[[1, object()]], [[1], ['invalid']]])
def test_gate_parameter_validation_rejects_invalid_nested_coefficients_s0_11(invalid):
    gate = QuadraticFormGate(num_result_qubits=1)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(invalid)

# === Segment 1 ===
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_gate_definition_includes_each_nonzero_kind_of_term_s1_1():
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[1, 2], [3, -1]], linear=[1, 2], offset=-1)
    counts = gate.definition.count_ops()
    assert counts.get('qft', 0) == 1
    assert counts.get('qft_dg', 0) == 1
    assert counts.get('p', 0) == 1
    assert counts.get('cp', 0) == 2
    assert counts.get('mcphase', 0) == 1

# === Segment 2 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _legacy_form_s2(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        return QuadraticForm(**kwargs)

@pytest.mark.parametrize('kwargs', [{'quadratic': [[Parameter('q')]]}, {'linear': [Parameter('l')]}, {'offset': Parameter('c')}])
def test_quadratic_form_requires_explicit_result_width_for_parameters_s2_1(kwargs):
    with pytest.raises(ValueError, match='may not be parameterized'):
        _legacy_form_s2(**kwargs)

def test_quadratic_form_rejects_mismatched_quadratic_and_linear_sizes_s2_2():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _legacy_form_s2(quadratic=[[1], [0]], linear=[0])

def test_quadratic_form_gate_validate_parameter_delegates_invalid_scalar_s2_3():
    gate = QuadraticFormGate(num_result_qubits=1)
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

# === Segment 3 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

def _quadratic_form_value(x, quadratic, linear, offset):
    x = np.asarray(x, dtype=int)
    value = offset + np.dot(linear, x)
    if quadratic is not None:
        value += x @ np.asarray(quadratic) @ x
    return value

def _check_basis_action(gate, quadratic, linear, offset):
    """Check the exact modular-addition action in Qiskit's little-endian basis."""
    n_input = gate.num_input_qubits
    n_result = gate.num_result_qubits
    modulus = 1 << n_result
    for x_int in range(1 << n_input):
        x = [x_int >> bit & 1 for bit in range(n_input)]
        output_value = int(_quadratic_form_value(x, quadratic, linear, offset)) % modulus
        input_index = x_int
        expected_index = x_int | output_value << n_input
        actual = Statevector.from_int(input_index, 1 << gate.num_qubits).evolve(gate)
        expected = np.zeros(1 << gate.num_qubits, dtype=complex)
        expected[expected_index] = 1
        np.testing.assert_allclose(actual.data, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r1_required_result_qubits_respects_signed_bounds_s3_1():
    quadratic = [[1, 2], [-1, 0]]
    linear = [-2, 3]
    offset = -1
    negative_bound = -1 - 2 - 1
    positive_bound = 1 + 2 + 3
    expected = 1 + max(int(np.ceil(np.log2(max(-negative_bound, 1)))), int(np.ceil(np.log2(positive_bound + 1))))
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == expected

def test_qsc_r1_gate_basis_action_includes_diagonal_cross_terms_and_offset_s3_2():
    quadratic = [[1, 2], [3, -1]]
    linear = [1, -2]
    offset = 1
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 4
    _check_basis_action(gate, quadratic, linear, offset)

def test_qsc_r1_gate_basis_action_with_zero_coefficients_and_minimal_inputs_s3_3():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=0)
    assert gate.num_input_qubits == 1
    assert gate.num_qubits == 3
    _check_basis_action(gate, None, [0], 0)

def test_qsc_r1_gate_definition_is_unitary_and_inverse_round_trips_s3_4():
    quadratic = [[0.5, 0.25], [-0.125, 0.75]]
    linear = [0.375, -0.625]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    matrix = Operator(gate).data
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=1e-07)
    inverse = Operator(gate.inverse()).data
    np.testing.assert_allclose(inverse @ matrix, np.eye(matrix.shape[0]), rtol=1e-07, atol=1e-07)
    assert not np.allclose(matrix, matrix.conj().T)

def test_qsc_r1_parameter_validation_accepts_numeric_scalar_and_flat_sequence_s3_5():
    gate = QuadraticFormGate(num_result_qubits=2)
    value = np.int64(2)
    assert gate.validate_parameter(value) is value
    flat = [1, 2.5, np.float64(-3)]
    assert gate.validate_parameter(flat) is flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested

def test_qsc_r1_parameter_validation_rejects_invalid_nested_parameter_s3_6():
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, object()]])

def test_qsc_r1_gate_rejects_mismatched_quadratic_and_linear_sizes_s3_7():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_parameterized_legacy_circuit_requires_explicit_result_width_s3_8():
    parameter = Parameter('a')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(linear=[parameter])
        circuit = QuadraticForm(num_result_qubits=3, linear=[parameter], offset=parameter / 3)
    bound = circuit.assign_parameters({parameter: 0.375})
    matrix = Operator(bound).data
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), rtol=1e-07, atol=1e-07)
    assert not np.allclose(matrix, np.eye(matrix.shape[0]))

# === Segment 4 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
from qiskit.quantum_info import Statevector

def test_qsc_r2_quadratic_form_rejects_parameterized_form_without_result_width_s4_1():
    parameter = Parameter('a')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized'):
            QuadraticForm(quadratic=[[parameter]], linear=[0], offset=0)

def test_qsc_r2_quadratic_form_infers_result_width_from_numeric_bounds_s4_2():
    quadratic = [[1]]
    linear = [1]
    offset = 0
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == 3
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        form = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    assert form.num_qubits == 4
    assert len(form.qregs) == 2
    assert form.qregs[0].size == 1
    assert form.qregs[1].size == 3

def test_qsc_r2_quadratic_form_without_linear_vector_implements_diagonal_quadratic_term_s4_3():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        form = QuadraticForm(num_result_qubits=3, quadratic=[[1]], offset=0)
    assert form.num_qubits == 4
    assert form.qregs[0].size == 1
    assert form.qregs[1].size == 3
    preparation = QuantumCircuit(form.num_qubits)
    preparation.x(0)
    preparation.compose(form, inplace=True)
    state = Statevector.from_instruction(preparation)
    probabilities = np.abs(state.data) ** 2
    expected_index = 1 + (1 << 1)
    expected_probabilities = np.zeros(2 ** form.num_qubits)
    expected_probabilities[expected_index] = 1.0
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
