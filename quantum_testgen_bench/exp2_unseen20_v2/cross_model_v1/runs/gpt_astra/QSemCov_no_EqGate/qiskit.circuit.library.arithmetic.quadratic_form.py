# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector
pytestmark = pytest.mark.filterwarnings('ignore::DeprecationWarning')

def _assert_clean_result_action(operation, num_input, num_result, expected):
    """Check the complete clean-result subspace, including relative phases."""
    assert operation.num_qubits == num_input + num_result
    assert operation.num_qubits <= 3
    input_dimension = 1 << num_input
    dimension = 1 << operation.num_qubits
    matrix = Operator(operation).data
    np.testing.assert_allclose(matrix[:, :input_dimension], expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(dimension), atol=2e-12, rtol=0)
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=input_dimension) + 1j * rng.normal(size=input_dimension)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(dimension, dtype=complex)
    initial[:input_dimension] = amplitudes
    evolved = Statevector(initial).evolve(operation)
    np.testing.assert_allclose(evolved.data, expected @ amplitudes, atol=2e-12, rtol=0)
    assert np.sum(evolved.probabilities()) == pytest.approx(1.0, abs=2e-12, rel=0)

def _assert_integer_encoding(operation, num_input, num_result, values, little_endian=True):
    """Values are ordered by the little-endian integer of the input register."""
    input_dimension = 1 << num_input
    assert len(values) == input_dimension
    expected = np.zeros((1 << num_input + num_result, input_dimension), dtype=complex)
    for input_value, value in enumerate(values):
        assert int(value) == value
        encoded = int(value) % (1 << num_result)
        if not little_endian:
            encoded = int(f'{encoded:0{num_result}b}'[::-1], 2)
        expected[input_value + (encoded << num_input), input_value] = 1
    _assert_clean_result_action(operation, num_input, num_result, expected)

@pytest.mark.parametrize('form_class', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('kwargs,num_input,num_result,values', [({}, 1, 1, [0, 0]), ({'quadratic': [], 'linear': []}, 1, 1, [0, 0]), ({'quadratic': [[0, 0], [0, 0]], 'linear': [0, 0]}, 2, 1, [0, 0, 0, 0]), ({'quadratic': [[1]]}, 1, 2, [0, 1]), ({'linear': [1]}, 1, 2, [0, 1]), ({'offset': 1}, 1, 2, [1, 1]), ({'offset': -1}, 1, 1, [-1, -1]), ({'quadratic': [[-1]], 'linear': [0], 'offset': 0}, 1, 1, [0, -1])], ids=['defaults', 'empty-coefficients', 'two-input-zero-form', 'quadratic-only', 'linear-only', 'positive-offset-only', 'negative-offset-only', 'negative-diagonal'])
def test_quadratic_form_infers_register_sizes_and_encodes_values_s0_1(form_class, kwargs, num_input, num_result, values):
    form = form_class(**kwargs)
    _assert_integer_encoding(form, num_input, num_result, values)
    if form_class is QuadraticFormGate:
        assert form.num_input_qubits == num_input
        assert form.num_result_qubits == num_result
        assert form.name == 'QuadraticForm'
        assert form.label == 'Q(x)'
        assert form.params == []
        np.testing.assert_array_equal(form.quadratic, kwargs.get('quadratic', []))
        np.testing.assert_array_equal(form.linear, kwargs.get('linear', []))
        assert form.offset == kwargs.get('offset', 0)

@pytest.mark.parametrize('form_class', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('num_input,num_result,quadratic,linear,offset,values', [(1, 2, None, None, None, [0, 0]), (1, 2, [[3]], [-2], -1, [-1, 0]), (1, 2, [[-2]], [-1], 2, [2, -1]), (2, 1, [[1, 2], [-1, 0]], [-2, 1], 1, [1, 0, 2, 2]), (2, 1, [[1, 4], [-4, -1]], [-1, 1], 0, [0, 0, 0, 0]), (2, 1, None, [-1, 2], -2, [-2, -3, 0, -1]), (2, 1, [[-1, 0], [3, 2]], None, -1, [-1, -2, 1, 3]), (2, 1, [[0, 0], [0, 0]], None, None, [0, 0, 0, 0]), (2, 1, None, [0, 0], 1, [1, 1, 1, 1])], ids=['explicit-width-default-coefficients', 'negative-offset-and-diagonal-linear-sum', 'signed-overflow', 'nonsymmetric-cross-term', 'diagonal-and-cross-term-cancellation', 'linear-only-modular-overflow', 'quadratic-only-lower-triangle', 'zero-quadratic-no-linear', 'zero-linear-nonzero-offset'])
def test_quadratic_form_explicit_width_implements_modular_polynomial_s0_2(form_class, num_input, num_result, quadratic, linear, offset, values):
    form = form_class(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    _assert_integer_encoding(form, num_input, num_result, values)

@pytest.mark.parametrize('form_class', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('representation', ['tuple', 'numpy'])
def test_quadratic_form_accepts_numeric_sequences_without_mutation_s0_3(form_class, representation):
    quadratic_values = [[2, -1], [4, 0]]
    linear_values = [-1, 2]
    if representation == 'numpy':
        quadratic = np.array(quadratic_values, dtype=float)
        linear = np.array(linear_values, dtype=float)
    else:
        quadratic = tuple((tuple(row) for row in quadratic_values))
        linear = tuple(linear_values)
    kwargs = {'num_result_qubits': 1, 'quadratic': quadratic, 'linear': linear, 'offset': -3}
    if form_class is QuadraticFormGate:
        kwargs['label'] = 'energy'
    form = form_class(**kwargs)
    _assert_integer_encoding(form, 2, 1, [-3, -2, -1, 3])
    np.testing.assert_array_equal(quadratic, quadratic_values)
    np.testing.assert_array_equal(linear, linear_values)
    if form_class is QuadraticFormGate:
        assert form.label == 'energy'
        assert form.name == 'QuadraticForm'
        assert form.num_input_qubits == 2
        assert form.num_result_qubits == 1
        assert form.offset == -3
        assert form.params == []
        np.testing.assert_array_equal(form.quadratic, quadratic_values)
        np.testing.assert_array_equal(form.linear, linear_values)

@pytest.mark.parametrize('little_endian', [True, False])
def test_quadratic_form_result_endianness_preserves_coherent_input_s0_4(little_endian):
    form = QuadraticForm(num_result_qubits=2, quadratic=[[2]], linear=[-1], offset=1, little_endian=little_endian)
    _assert_integer_encoding(form, 1, 2, [1, 2], little_endian=little_endian)

@pytest.mark.parametrize('form_class', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('num_result_qubits', [None, 1])
@pytest.mark.parametrize('quadratic,linear', [([[1]], [0, 1]), ([[1, 0], [0, 1]], [0]), ([], [1]), ([[0]], []), (np.array([[1]]), np.array([0, 1]))])
def test_quadratic_form_rejects_mismatching_coefficient_sizes_s0_5(form_class, num_result_qubits, quadratic, linear):
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear\\.'):
        form_class(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear)

@pytest.mark.parametrize('component', ['diagonal', 'offdiagonal', 'linear', 'offset'])
def test_quadratic_form_requires_explicit_width_for_symbolic_coefficients_s0_6(component):
    theta = Parameter('theta')
    kwargs = {'diagonal': {'quadratic': [[theta + 1]]}, 'offdiagonal': {'quadratic': [[0, theta], [0, 0]]}, 'linear': {'linear': [2 * theta]}, 'offset': {'offset': -theta / 2}}[component]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, **kwargs)

@pytest.mark.parametrize('binding_values', [(1, 1, 0, 0), (0, -1, 2, -1), (-1, 2, -1, 1), (0, 0, 0, 0)])
def test_quadratic_form_symbolic_binding_encodes_all_polynomial_terms_s0_7(binding_values):
    alpha = Parameter('alpha')
    beta = Parameter('beta')
    gamma = Parameter('gamma')
    delta = Parameter('delta')
    parameters = (alpha, beta, gamma, delta)
    form = QuadraticForm(num_result_qubits=1, quadratic=[[alpha, beta], [2 * beta, -alpha]], linear=[gamma, -gamma], offset=delta)
    assert set(form.parameters) == set(parameters)
    bound = form.assign_parameters(dict(zip(parameters, binding_values)))
    assert set(bound.parameters) == set()
    assert set(form.parameters) == set(parameters)
    a, b, c, d = binding_values
    values = [d, a + c + d, -a - c + d, 3 * b + d]
    _assert_integer_encoding(bound, 2, 1, values)

@pytest.mark.parametrize('form_class', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('num_input,num_result,quadratic,linear,offset,values', [(1, 2, [[0.25]], [-0.5], 0.375, [0.375, 0.125]), (2, 1, [[0.5, 0.25], [-0.75, 0.0]], [-0.25, 0.5], -0.125, [-0.125, 0.125, 0.375, 0.125])], ids=['fractional-single-input', 'fractional-cross-term'])
def test_quadratic_form_fractional_coefficients_match_fourier_amplitudes_s0_8(form_class, num_input, num_result, quadratic, linear, offset, values):
    form = form_class(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    input_dimension = 1 << num_input
    result_dimension = 1 << num_result
    expected = np.zeros((input_dimension * result_dimension, input_dimension), dtype=complex)
    frequencies = np.arange(result_dimension)
    output_values = np.arange(result_dimension)
    for input_value, polynomial_value in enumerate(values):
        amplitudes = np.exp(2j * np.pi * np.outer(frequencies, polynomial_value - output_values) / result_dimension).mean(axis=0)
        expected[input_value::input_dimension, input_value] = amplitudes
    _assert_clean_result_action(form, num_input, num_result, expected)

@pytest.mark.parametrize('form_class', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('as_numpy', [False, True])
@pytest.mark.parametrize('quadratic,linear,offset,expected_width', [([], [], 0, 1), ([], [], 1, 2), ([], [], -1, 1), ([], [], 2, 3), ([], [], -2, 2), ([], [], 3, 3), ([], [], -3, 3), ([], [], 4, 4), ([], [], -4, 3), ([], [], 7, 4), ([], [], -8, 4), ([], [], 8, 5), ([], [], -9, 5), ([[0, 0], [0, 0]], [0, 0], 0, 1), ([[1, 2], [3, 4]], [2, 5], 3, 6), ([[-1, -2], [-3, -4]], [-2, -5], -3, 6), ([[3, -4], [-2, 0]], [-1, 2], -1, 4), ([[0, 5], [-5, 0]], [0, 0], 0, 4), ([[0.25]], [0.5], 0.25, 2), ([[-0.25]], [-0.5], -0.25, 1), ([], [], 0.25, 2), ([], [], -0.25, 1)])
def test_required_result_qubits_matches_signed_coefficient_bounds_s0_9(form_class, as_numpy, quadratic, linear, offset, expected_width):
    if as_numpy:
        quadratic = np.asarray(quadratic, dtype=float)
        linear = np.asarray(linear, dtype=float)
        offset = np.float64(offset)
    width = form_class.required_result_qubits(quadratic, linear, offset)
    assert width == expected_width
    coefficients = np.asarray(quadratic).reshape(-1).tolist() + np.asarray(linear).reshape(-1).tolist() + [offset]
    lower_bound = sum((value for value in coefficients if value < 0))
    upper_bound = sum((value for value in coefficients if value > 0))
    assert -(1 << width - 1) <= lower_bound
    assert upper_bound <= (1 << width - 1) - 1
    if width > 1:
        smaller_minimum = -(1 << width - 2)
        smaller_maximum = (1 << width - 2) - 1
        assert lower_bound < smaller_minimum or upper_bound > smaller_maximum

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector
pytestmark = pytest.mark.filterwarnings('ignore::DeprecationWarning')

def _assert_clean_result_action_s1(operation, num_input, num_result, values, little_endian=True):
    """Check every clean-result basis input and a complex superposition."""
    assert operation.num_qubits == num_input + num_result
    assert operation.num_qubits <= 3
    input_dimension = 1 << num_input
    dimension = 1 << operation.num_qubits
    assert len(values) == input_dimension
    expected = np.zeros((dimension, input_dimension), dtype=complex)
    for x, value in enumerate(values):
        assert value == int(value)
        encoded = int(value) % (1 << num_result)
        if not little_endian:
            encoded = int(f'{encoded:0{num_result}b}'[::-1], 2)
        expected[x | encoded << num_input, x] = 1
    matrix = Operator(operation).data
    np.testing.assert_allclose(matrix[:, :input_dimension], expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(dimension), atol=2e-12, rtol=0)
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=input_dimension) + 1j * rng.normal(size=input_dimension)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(dimension, dtype=complex)
    initial[:input_dimension] = amplitudes
    evolved = Statevector(initial).evolve(operation).data
    np.testing.assert_allclose(evolved, expected @ amplitudes, atol=2e-12, rtol=0)
    np.testing.assert_allclose(np.vdot(evolved, evolved), 1.0, atol=2e-12, rtol=0)

@pytest.mark.parametrize('parameter', [0, -7, 1.25, -0.5])
def test_validate_parameter_returns_real_scalar_unchanged_s1_1(parameter):
    gate = QuadraticFormGate(num_result_qubits=1)
    validated = gate.validate_parameter(parameter)
    assert validated is parameter
    assert validated == parameter

@pytest.mark.parametrize('parameter', [np.int64(-3), np.float32(0.25)])
def test_validate_parameter_accepts_numpy_real_scalars_s1_2(parameter):
    gate = QuadraticFormGate(num_result_qubits=1)
    validated = gate.validate_parameter(parameter)
    assert isinstance(validated, (int, float, np.integer, np.floating))
    assert validated == parameter
    assert float(validated) == float(parameter)

@pytest.mark.parametrize('parameter', [pytest.param([-2, 0.0, 1.5], id='flat-list'), pytest.param((-2, 0.0, 1.5), id='flat-tuple'), pytest.param(np.array([-2.0, 0.0, 1.5]), id='flat-array'), pytest.param(range(-1, 2), id='range-sequence'), pytest.param([[-2, 0.0], [1.5, 3]], id='nested-list'), pytest.param(((-2, 0.0), (1.5, 3)), id='nested-tuple'), pytest.param(np.array([[-2.0, 0.0], [1.5, 3.0]]), id='nested-array'), pytest.param([], id='empty-list'), pytest.param((), id='empty-tuple'), pytest.param(np.array([], dtype=float), id='empty-array'), pytest.param([[], []], id='empty-list-rows'), pytest.param(((), ()), id='empty-tuple-rows'), pytest.param(np.empty((2, 0)), id='empty-array-rows')])
def test_validate_parameter_preserves_numeric_containers_s1_3(parameter):
    gate = QuadraticFormGate(num_result_qubits=1)
    original_values = np.asarray(parameter).copy()
    validated = gate.validate_parameter(parameter)
    assert validated is parameter
    np.testing.assert_array_equal(np.asarray(validated), original_values)
    np.testing.assert_array_equal(np.asarray(parameter), original_values)

@pytest.mark.parametrize('parameter', [pytest.param([['bad']], id='invalid-first-row'), pytest.param([[1.0, 2.0], [0.0, object()]], id='invalid-later-row'), pytest.param(((1.0, 2.0), (0.0, 'bad')), id='invalid-tuple-row'), pytest.param(np.array([[1.0, 2.0], [0.0, 'bad']], dtype=object), id='invalid-array-row'), pytest.param([[[1.0]]], id='excess-nesting')])
def test_validate_parameter_rejects_non_numeric_nested_entries_s1_4(parameter):
    gate = QuadraticFormGate(num_result_qubits=1)
    with pytest.raises(CircuitError) as exc_info:
        gate.validate_parameter(parameter)
    assert exc_info.value.args[0] == f'Invalid parameter type {type(parameter)} for QuadraticFormGate'

@pytest.mark.parametrize('parameter', [pytest.param(None, id='none'), pytest.param(object(), id='object'), pytest.param({'coefficient': 1}, id='mapping'), pytest.param({1, 2}, id='set')])
def test_validate_parameter_delegates_unsupported_types_to_gate_s1_5(parameter):
    gate = QuadraticFormGate(num_result_qubits=1)
    with pytest.raises(CircuitError) as exc_info:
        gate.validate_parameter(parameter)
    message = str(exc_info.value)
    assert str(type(parameter)) in message
    assert 'QuadraticForm' in message

def test_validated_gate_coefficients_encode_quadratic_interaction_s1_6():
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=((0, 1), (0, 0)), linear=(-1, 0), offset=1)
    assert gate.validate_parameter(gate.quadratic) is gate.quadratic
    assert gate.validate_parameter(gate.linear) is gate.linear
    assert gate.validate_parameter(gate.offset) == 1
    _assert_clean_result_action_s1(gate, num_input=2, num_result=1, values=[1, 0, 1, 1])

@pytest.mark.parametrize('location', ['quadratic', 'linear', 'offset'])
@pytest.mark.parametrize('expression_kind', ['parameter', 'expression', 'bound-expression'])
def test_quadratic_form_symbolic_coefficients_require_explicit_width_s1_7(location, expression_kind):
    theta = Parameter('theta')
    if expression_kind == 'parameter':
        expression = theta
    elif expression_kind == 'expression':
        expression = 2 * theta + 1
    else:
        expression = (2 * theta + 1).bind({theta: 1.0})
    expected_parameters = set() if expression_kind == 'bound-expression' else {theta}
    assert set(expression.parameters) == expected_parameters
    coefficients = {'quadratic': [[0, 0], [0, 0]], 'linear': [0, 0], 'offset': 0}
    if location == 'quadratic':
        coefficients['quadratic'][1][1] = expression
    elif location == 'linear':
        coefficients['linear'][1] = expression
    else:
        coefficients['offset'] = expression
    with pytest.raises(ValueError) as exc_info:
        QuadraticForm(**coefficients)
    assert exc_info.value.args[0] == 'If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'

@pytest.mark.parametrize('location', ['quadratic', 'linear', 'offset'])
@pytest.mark.parametrize('little_endian', [True, False])
def test_quadratic_form_explicit_width_allows_binding_each_coefficient_kind_s1_8(location, little_endian):
    theta = Parameter('theta')
    expression = 2 * theta + 1
    coefficients = {'quadratic': [[0]], 'linear': [0], 'offset': 0}
    if location == 'quadratic':
        coefficients['quadratic'][0][0] = expression
    elif location == 'linear':
        coefficients['linear'][0] = expression
    else:
        coefficients['offset'] = expression
    circuit = QuadraticForm(num_result_qubits=2, little_endian=little_endian, **coefficients)
    assert circuit.num_qubits == 3
    assert set(circuit.parameters) == {theta}
    for theta_value in (-1, 0.5):
        bound = circuit.assign_parameters({theta: theta_value})
        assert set(bound.parameters) == set()
        assert set(circuit.parameters) == {theta}
        coefficient_value = 2 * theta_value + 1
        values = [coefficient_value, coefficient_value] if location == 'offset' else [0, coefficient_value]
        _assert_clean_result_action_s1(bound, num_input=1, num_result=2, values=values, little_endian=little_endian)

def test_quadratic_form_numeric_coefficients_allow_automatic_width_s1_9():
    circuit = QuadraticForm(quadratic=[[0]], linear=[1], offset=0)
    assert circuit.num_qubits == 3
    assert set(circuit.parameters) == set()
    _assert_clean_result_action_s1(circuit, num_input=1, num_result=2, values=[0, 1])

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector
pytestmark = pytest.mark.filterwarnings('ignore::DeprecationWarning')
_RTOL = 1e-06
_ATOL = 1e-07
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)

def _input_count(quadratic, linear):
    return max(1, 0 if quadratic is None else len(quadratic), 0 if linear is None else len(linear))

def _phase_rich_state(dimension):
    indices = np.arange(dimension, dtype=float)
    state = (indices + 1) * np.exp(1j * (0.37 * indices + 0.19 * indices ** 2))
    return state / np.linalg.norm(state)

def _local_pauli(pauli, qubit, num_qubits):
    result = np.ones((1, 1), dtype=complex)
    for position in reversed(range(num_qubits)):
        result = np.kron(result, pauli if position == qubit else np.eye(2))
    return result

def _quadratic_value(bits, quadratic, linear, offset):
    value = 0.0 if offset is None else float(offset)
    if quadratic is not None and len(quadratic):
        value += float(bits @ np.asarray(quadratic, dtype=float) @ bits)
    if linear is not None and len(linear):
        value += float(np.asarray(linear, dtype=float) @ bits)
    return value

def _addition_reference(num_result_qubits, quadratic, linear, offset):
    """Textbook F† diag(exp(2π i f(x) k / N)) F, independently of Qiskit QFT."""
    num_input_qubits = _input_count(quadratic, linear)
    input_dimension = 1 << num_input_qubits
    result_dimension = 1 << num_result_qubits
    frequencies = np.arange(result_dimension)
    fourier = np.exp(2j * np.pi * np.outer(frequencies, frequencies) / result_dimension) / np.sqrt(result_dimension)
    reference = np.zeros((input_dimension * result_dimension,) * 2, dtype=complex)
    for x in range(input_dimension):
        bits = np.array([x >> qubit & 1 for qubit in range(num_input_qubits)], dtype=float)
        value = _quadratic_value(bits, quadratic, linear, offset)
        phases = np.exp(2j * np.pi * value * frequencies / result_dimension)
        block = fourier.conj().T @ (phases[:, None] * fourier)
        indices = x + input_dimension * frequencies
        reference[np.ix_(indices, indices)] = block
    return reference

def _reverse_result_bits(state, num_input_qubits, num_result_qubits):
    input_dimension = 1 << num_input_qubits
    result = np.zeros_like(state)
    for y in range(1 << num_result_qubits):
        reversed_y = int(f'{y:0{num_result_qubits}b}'[::-1], 2)
        result[reversed_y * input_dimension:(reversed_y + 1) * input_dimension] = state[y * input_dimension:(y + 1) * input_dimension]
    return result

def _assert_same_unitary(actual, reference):
    """Compare circuits without fixing their physically irrelevant global phase."""
    dimension = reference.shape[0]
    num_qubits = dimension.bit_length() - 1
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dimension), rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=_RTOL, atol=_ATOL)
    probes = [_local_pauli(pauli, qubit, num_qubits) for qubit in range(num_qubits) for pauli in (_X, _Y, _Z)]
    for qubit in range(num_qubits):
        observable = _local_pauli(_Y, qubit, num_qubits)
        actual_heisenberg = actual.conj().T @ observable @ actual
        reference_heisenberg = reference.conj().T @ observable @ reference
        np.testing.assert_allclose([np.trace(actual_heisenberg @ probe).real / dimension for probe in probes], [np.trace(reference_heisenberg @ probe).real / dimension for probe in probes], rtol=_RTOL, atol=_ATOL)

def _assert_same_state(actual, reference):
    np.testing.assert_allclose(np.vdot(actual, actual), 1.0, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(reference, reference.conj()), rtol=_RTOL, atol=_ATOL)
    num_qubits = len(reference).bit_length() - 1
    for qubit in range(num_qubits):
        observable = _local_pauli(_Y, qubit, num_qubits)
        np.testing.assert_allclose(np.vdot(actual, observable @ actual), np.vdot(reference, observable @ reference), rtol=_RTOL, atol=_ATOL)
_FORM_CASES = [pytest.param(2, [[0.625]], [-0.375], 0.375, id='fractional-two-result-qubits'), pytest.param(1, np.array([[0.125, 0.375], [-0.125, -0.375]]), np.array([0.25, 0.0625]), 0.1875, id='asymmetric-quadratic-two-input-qubits'), pytest.param(2, None, [0.4375], -0.3125, id='linear-only'), pytest.param(2, [[-0.375]], None, 0, id='quadratic-only'), pytest.param(2, [], [], 0.625, id='offset-only-empty-coefficients'), pytest.param(1, [[0.25, 0.375], [-0.375, -0.5]], [-0.25, 0.5], -0.375, id='diagonal-and-off-diagonal-cancellations'), pytest.param(2, None, None, None, id='zero-form')]

@pytest.mark.parametrize('width,quadratic,linear,offset', _FORM_CASES)
def test_qsc_r1_gate_matches_fourier_oracle_on_entire_register_s2_1(width, quadratic, linear, offset):
    gate = QuadraticFormGate(num_result_qubits=width, quadratic=quadratic, linear=linear, offset=offset)
    reference = _addition_reference(width, quadratic, linear, offset)
    actual = Operator(gate).data
    assert gate.num_input_qubits == _input_count(quadratic, linear)
    assert gate.num_result_qubits == width
    assert gate.num_qubits == gate.num_input_qubits + width
    _assert_same_unitary(actual, reference)
    initial = _phase_rich_state(reference.shape[0])
    _assert_same_state(Statevector(initial).evolve(gate).data, reference @ initial)

@pytest.mark.parametrize('little_endian', [True, False])
@pytest.mark.parametrize('width,quadratic,linear,offset', _FORM_CASES)
def test_qsc_r1_legacy_zero_result_register_has_phase_sensitive_semantics_s2_2(width, quadratic, linear, offset, little_endian):
    circuit = QuadraticForm(num_result_qubits=width, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)
    num_input_qubits = _input_count(quadratic, linear)
    input_dimension = 1 << num_input_qubits
    reference = _addition_reference(width, quadratic, linear, offset)
    initial = np.zeros(reference.shape[0], dtype=complex)
    initial[:input_dimension] = _phase_rich_state(input_dimension)
    expected = reference @ initial
    if not little_endian:
        expected = _reverse_result_bits(expected, num_input_qubits, width)
    assert circuit.num_qubits == num_input_qubits + width
    _assert_same_state(Statevector(initial).evolve(circuit).data, expected)

@pytest.mark.parametrize('width,quadratic,linear,offset,values', [pytest.param(2, [[1]], [2], -1, [-1, 2], id='signed-modulo-four'), pytest.param(1, [[1, 2], [-1, -1]], [-1, 2], -1, [-1, -1, 0, 1], id='asymmetric-cross-term-modulo-two')])
def test_qsc_r1_integer_gate_adds_modularly_to_every_result_basis_state_s2_3(width, quadratic, linear, offset, values):
    gate = QuadraticFormGate(width, quadratic, linear, offset)
    input_dimension = len(values)
    result_dimension = 1 << width
    dimension = input_dimension * result_dimension
    permutation = np.zeros((dimension, dimension), dtype=complex)
    for x, value in enumerate(values):
        for initial_result in range(result_dimension):
            final_result = (initial_result + value) % result_dimension
            permutation[x + input_dimension * final_result, x + input_dimension * initial_result] = 1
    actual = Operator(gate).data
    _assert_same_unitary(actual, permutation)
    np.testing.assert_allclose(np.abs(actual) ** 2, permutation.real, rtol=_RTOL, atol=_ATOL)
    initial = _phase_rich_state(dimension)
    _assert_same_state(Statevector(initial).evolve(gate).data, permutation @ initial)

@pytest.mark.parametrize('little_endian', [True, False])
def test_qsc_r1_legacy_integer_result_bit_order_is_explicit_s2_4(little_endian):
    circuit = QuadraticForm(2, [[1]], [2], -1, little_endian=little_endian)
    encoded_results = [3, 2] if little_endian else [3, 1]
    for x, encoded_result in enumerate(encoded_results):
        initial = np.zeros(8, dtype=complex)
        initial[x] = 1
        expected = np.zeros(8, dtype=complex)
        expected[x + 2 * encoded_result] = 1
        _assert_same_state(Statevector(initial).evolve(circuit).data, expected)

def test_qsc_r1_define_populates_correct_definition_and_is_repeatable_s2_5():
    quadratic = [[0.125, 0.375], [-0.125, -0.375]]
    linear = [0.25, 0.0625]
    offset = 0.1875
    gate = QuadraticFormGate(1, quadratic, linear, offset, label='fractional-quadratic')
    reference = _addition_reference(1, quadratic, linear, offset)
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'fractional-quadratic'
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 1
    for _ in range(2):
        assert gate._define() is None
        assert [register.size for register in gate.definition.qregs] == [2, 1]
        _assert_same_unitary(Operator(gate.definition).data, reference)
        initial = _phase_rich_state(8)
        _assert_same_state(Statevector(initial).evolve(gate.definition).data, reference @ initial)

def test_qsc_r1_fractional_gate_inverse_is_a_genuine_complex_adjoint_s2_6():
    gate = QuadraticFormGate(2, [[0.625]], [-0.375], 0.375)
    reference = _addition_reference(2, [[0.625]], [-0.375], 0.375)
    assert np.linalg.norm(reference - reference.conj()) > 0.5
    assert np.linalg.norm(reference - reference.T) > 0.5
    assert np.linalg.norm(reference @ reference - np.eye(8)) > 1.0
    inverse = gate.inverse()
    _assert_same_unitary(Operator(inverse).data, reference.conj().T)
    initial = _phase_rich_state(8)
    _assert_same_state(Statevector(initial).evolve(inverse).data, reference.conj().T @ initial)
    recovered = Statevector(initial).evolve(gate).evolve(inverse).data
    _assert_same_state(recovered, initial)

@pytest.mark.parametrize('quadratic,linear,offset,expected', [([], [], 0, 1), ([], [], -0.25, 1), ([], [], 0.25, 2), ([], [], -1, 1), ([], [], 1, 2), ([], [], -2, 2), ([], [], 2, 3), ([], [], -3, 3), ([], [], 3, 3), ([], [], -4, 3), ([], [], 4, 4), ([], [], -5, 4), ([], [], 7, 4), ([], [], 8, 5), ([[3]], [-3], 0, 3), ([[0.25]], [-0.75], -0.5, 2), (np.array([[2.0, -3.0], [1.0, -1.0]]), np.array([4.0, -2.0]), -1, 4), ([[-2, 0], [0, 0]], [-3, 0], -4, 5)])
def test_qsc_r1_required_result_qubits_exact_signed_and_fractional_bounds_s2_7(quadratic, linear, offset, expected):
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == expected

@pytest.mark.parametrize('constructor', [QuadraticForm, QuadraticFormGate], ids=['legacy', 'gate'])
@pytest.mark.parametrize('quadratic,linear,offset,width', [(None, None, None, 1), ([], [], 0, 1), ([[-1]], None, 0, 1), (None, [-1], None, 1), (None, [1], None, 2), ([[1]], [-1], 0, 2), (None, None, -2, 2), ([[0, 0], [0, 0]], [0, 0], -1, 1)])
def test_qsc_r1_inferred_width_and_defaults_have_correct_quantum_action_s2_8(constructor, quadratic, linear, offset, width):
    implementation = constructor(quadratic=quadratic, linear=linear, offset=offset)
    num_input_qubits = _input_count(quadratic, linear)
    assert implementation.num_qubits == num_input_qubits + width
    if constructor is QuadraticFormGate:
        assert implementation.num_result_qubits == width
        assert implementation.num_input_qubits == num_input_qubits
    else:
        assert [register.size for register in implementation.qregs] == [num_input_qubits, width]
    reference = _addition_reference(width, quadratic, linear, offset)
    initial = np.zeros(reference.shape[0], dtype=complex)
    initial[:1 << num_input_qubits] = _phase_rich_state(1 << num_input_qubits)
    _assert_same_state(Statevector(initial).evolve(implementation).data, reference @ initial)

@pytest.mark.parametrize('constructor', [QuadraticForm, QuadraticFormGate], ids=['legacy', 'gate'])
@pytest.mark.parametrize('quadratic,linear', [([[1, 0], [0, -1]], [0.25]), ([[1]], []), ([], [0.25])])
def test_qsc_r1_mismatched_coefficient_dimensions_raise_s2_9(constructor, quadratic, linear):
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        constructor(1, quadratic=quadratic, linear=linear, offset=0.125)

@pytest.mark.parametrize('position', ['quadratic', 'linear', 'offset'])
def test_qsc_r1_legacy_parameterized_width_inference_is_rejected_s2_10(position):
    theta = Parameter('theta')
    arguments = {'quadratic': [[0.125]], 'linear': [0.25], 'offset': -0.125}
    arguments[position] = {'quadratic': [[2 * theta - 0.125]], 'linear': [theta], 'offset': theta + 0.25}[position]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(**arguments)

@pytest.mark.parametrize('little_endian', [True, False])
def test_qsc_r1_legacy_symbolic_coefficients_bind_to_fractional_phase_oracle_s2_11(little_endian):
    theta = Parameter('quadratic')
    phi = Parameter('linear')
    gamma = Parameter('offset')
    symbolic = QuadraticForm(2, quadratic=[[2 * theta - 0.125]], linear=[-phi], offset=gamma + 0.0625, little_endian=little_endian)
    assert set(symbolic.parameters) == {theta, phi, gamma}
    bound = symbolic.assign_parameters({theta: 0.3125, phi: 0.1875, gamma: -0.25})
    assert len(bound.parameters) == 0
    assert set(symbolic.parameters) == {theta, phi, gamma}
    numeric = QuadraticForm(2, quadratic=[[0.5]], linear=[-0.1875], offset=-0.1875, little_endian=little_endian)
    _assert_same_unitary(Operator(bound).data, Operator(numeric).data)
    initial = np.zeros(8, dtype=complex)
    initial[:2] = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    expected = _addition_reference(2, [[0.5]], [-0.1875], -0.1875) @ initial
    if not little_endian:
        expected = _reverse_result_bits(expected, 1, 2)
    _assert_same_state(Statevector(initial).evolve(bound).data, expected)

@pytest.mark.parametrize('value', [0, -3, 0.375, np.int64(-2), np.float32(0.625), np.float64(-0.125), [], (), [1, -0.25, np.int64(3)], (np.float64(0.5), 2), np.array([0.125, -0.5]), [[1, -0.25], [0.625, 0]], ((1, 0.5), (-0.25, 2)), np.array([[0.125, -0.375], [0.625, 0.25]])])
def test_qsc_r1_validate_parameter_preserves_numeric_values_and_containers_s2_12(value):
    gate = QuadraticFormGate(1)
    snapshot = np.asarray(value).copy()
    validated = gate.validate_parameter(value)
    assert validated is value
    np.testing.assert_array_equal(np.asarray(validated), snapshot)

def test_qsc_r1_validate_parameter_preserves_symbolic_scalars_and_nested_arrays_s2_13():
    gate = QuadraticFormGate(1)
    theta = Parameter('theta')
    expression = 2 * theta - 0.125
    for value, expected in [(theta, 0.4375), (expression, 0.75)]:
        validated = gate.validate_parameter(value)
        assert validated is value
        assert float(validated.bind({theta: 0.4375})) == expected
    vector = np.array([theta, expression, np.float64(0.25)], dtype=object)
    validated_vector = gate.validate_parameter(vector)
    assert validated_vector is vector
    assert validated_vector[0] is theta
    assert float(validated_vector[1].bind({theta: 0.4375})) == 0.75
    assert validated_vector[2] == 0.25
    nested = [[theta, 0.125], [-0.5, expression]]
    validated_nested = gate.validate_parameter(nested)
    assert validated_nested is nested
    assert validated_nested[0][0] is theta
    assert validated_nested[0][1] == 0.125
    assert validated_nested[1][0] == -0.5
    assert float(validated_nested[1][1].bind({theta: 0.4375})) == 0.75

@pytest.mark.parametrize('value', [[['bad']], ['bad'], [[1, 2], [3, 'bad']], [[1, 2], [3, 0.5j]], np.array([['bad']]), np.array([[1 + 0j, 0.25j]])])
def test_qsc_r1_validate_parameter_rejects_invalid_sequence_elements_s2_14(value):
    gate = QuadraticFormGate(1)
    with pytest.raises(CircuitError, match='Invalid parameter type .*QuadraticFormGate'):
        gate.validate_parameter(value)

@pytest.mark.parametrize('value', [0.25 + 0.5j, {'coefficient': 1}, object()], ids=['complex-scalar', 'mapping', 'unsupported-object'])
def test_qsc_r1_validate_parameter_delegates_unsupported_scalar_rejection_s2_15(value):
    gate = QuadraticFormGate(1)
    with pytest.raises(CircuitError, match='Invalid param'):
        gate.validate_parameter(value)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector
pytestmark = pytest.mark.filterwarnings('ignore::DeprecationWarning')

@pytest.mark.parametrize('location', ['quadratic_first', 'quadratic_late', 'linear', 'offset', 'offset_only'])
def test_qsc_r2_automatic_width_rejects_each_symbolic_coefficient_location_s3_1(location):
    theta = Parameter('theta')
    kwargs = {'num_result_qubits': None}
    if location == 'quadratic_first':
        kwargs['quadratic'] = [[theta, 0], [0, 0]]
    elif location == 'quadratic_late':
        kwargs['quadratic'] = np.array([[0, 0], [2 * theta + 1, 0]], dtype=object)
    elif location == 'linear':
        kwargs['quadratic'] = np.zeros((2, 2))
        kwargs['linear'] = np.array([0, theta - 0.5], dtype=object)
    elif location == 'offset':
        kwargs.update(quadratic=[[0]], linear=[0], offset=theta + 1)
    else:
        kwargs['offset'] = theta + 1
    with pytest.raises(ValueError) as exc_info:
        QuadraticForm(**kwargs)
    assert str(exc_info.value) == 'If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'

@pytest.mark.parametrize('quadratic,linear,offset,width', [(None, None, None, 1), ([], [], 0, 1), ([[0]], np.array([0]), np.float64(-1), 1), (np.array([[-2]], dtype=np.int64), [0], None, 2), ([[0]], np.array([1], dtype=np.int64), 0, 2), (None, None, -2, 2), (np.array([[0, 0], [-1, 0]], dtype=float), [0, 0], 0, 1), (None, [-1, 0], 0, 1)])
def test_qsc_r2_numeric_automatic_width_and_coherent_evaluation_s3_2(quadratic, linear, offset, width):
    n = max(1, 0 if quadratic is None else len(quadratic), 0 if linear is None else len(linear))
    constant = 0 if offset is None else offset
    circuit = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert [len(register) for register in circuit.qregs] == [n, width]
    assert gate.num_input_qubits == n
    assert gate.num_result_qubits == width
    assert circuit.num_qubits == gate.num_qubits == n + width
    assert QuadraticForm.required_result_qubits([] if quadratic is None else quadratic, [] if linear is None else linear, constant) == width
    matrix = np.zeros((n, n)) if quadratic is None or len(quadratic) == 0 else np.asarray(quadratic, dtype=float)
    vector = np.zeros(n) if linear is None or len(linear) == 0 else np.asarray(linear, dtype=float)
    input_dimension = 1 << n
    dimension = 1 << n + width
    reference = np.zeros((dimension, input_dimension), dtype=complex)
    for x in range(input_dimension):
        bits = np.array([x >> j & 1 for j in range(n)])
        value = bits @ matrix @ bits + vector @ bits + constant
        encoded = int(value) % (1 << width)
        reference[x + (encoded << n), x] = 1
    indices = np.arange(input_dimension)
    amplitudes = (indices + 1) * np.exp(1j * (0.37 * indices + 0.19 * indices ** 2))
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(dimension, dtype=complex)
    initial[:input_dimension] = amplitudes
    expected = reference @ amplitudes
    y = np.array([[0, -1j], [1j, 0]])
    for implementation in (circuit, gate):
        isometry = Operator(implementation).data[:, :input_dimension]
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ isometry)) / input_dimension, 1.0, rtol=1e-06, atol=1e-07)
        actual = Statevector(initial).evolve(implementation).data
        np.testing.assert_allclose(np.vdot(actual, actual), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
        for qubit in range(n + width):
            observable = np.kron(np.eye(1 << n + width - qubit - 1), np.kron(y, np.eye(1 << qubit)))
            np.testing.assert_allclose(np.vdot(actual, observable @ actual), np.vdot(expected, observable @ expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('little_endian', [True, False])
def test_qsc_r2_explicit_width_symbolic_binding_and_fractional_fourier_oracle_s3_3(little_endian):
    theta = Parameter('theta')
    beta = Parameter('beta')
    symbolic = QuadraticForm(num_result_qubits=2, quadratic=[[2 * theta - 1]], linear=[beta + 2], offset=theta - beta, little_endian=little_endian)
    assert set(symbolic.parameters) == {theta, beta}
    bound = symbolic.assign_parameters({theta: -0.25, beta: 0.5})
    assert len(bound.parameters) == 0
    assert set(symbolic.parameters) == {theta, beta}
    assert bound.num_qubits == 3
    numeric = QuadraticForm(num_result_qubits=2, quadratic=[[-1.5]], linear=[2.5], offset=-0.75, little_endian=little_endian)
    reference = np.zeros((8, 2), dtype=complex)
    frequencies = np.arange(4)
    for x in range(2):
        value = x - 0.75
        for result in range(4):
            physical_result = result if little_endian else int(f'{result:02b}'[::-1], 2)
            reference[x + 2 * physical_result, x] = np.mean(np.exp(2j * np.pi * frequencies * (value - result) / 4))
    amplitudes = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    initial = np.zeros(8, dtype=complex)
    initial[:2] = amplitudes
    expected = reference @ amplitudes
    y = np.array([[0, -1j], [1j, 0]])
    for implementation in (bound, numeric):
        isometry = Operator(implementation).data[:, :2]
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ isometry)) / 2, 1.0, rtol=1e-06, atol=1e-07)
        actual = Statevector(initial).evolve(implementation).data
        np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
        for qubit in range(3):
            observable = np.kron(np.eye(1 << 2 - qubit), np.kron(y, np.eye(1 << qubit)))
            np.testing.assert_allclose(np.vdot(actual, observable @ actual), np.vdot(expected, observable @ expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('quadratic,linear,offset,width', [([[2]], [-1], -1, 2), ([[-1]], [2], 2, 2), ([[1, 2], [-1, 0]], [0, -2], -1, 1), ([[0.375]], [-1.125], 0.25, 2)])
def test_qsc_r2_gate_full_unitary_matches_independent_fourier_oracle_s3_4(quadratic, linear, offset, width):
    n = len(linear)
    input_dimension = 1 << n
    result_dimension = 1 << width
    dimension = input_dimension * result_dimension
    gate = QuadraticFormGate(num_result_qubits=width, quadratic=quadratic, linear=linear, offset=offset)
    matrix = np.asarray(quadratic, dtype=float)
    vector = np.asarray(linear, dtype=float)
    frequencies = np.arange(result_dimension)
    reference = np.zeros((dimension, dimension), dtype=complex)
    for x in range(input_dimension):
        bits = np.array([x >> j & 1 for j in range(n)])
        value = bits @ matrix @ bits + vector @ bits + offset
        for source in range(result_dimension):
            for target in range(result_dimension):
                reference[x + input_dimension * target, x + input_dimension * source] = np.mean(np.exp(2j * np.pi * frequencies * (source + value - target) / result_dimension))
    actual = Operator(gate).data
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dimension), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    x_pauli = np.array([[0, 1], [1, 0]], dtype=complex)
    y_pauli = np.array([[0, -1j], [1j, 0]])
    probes = [np.kron(np.eye(dimension // 2), y_pauli), np.kron(y_pauli, np.eye(dimension // 2)), np.kron(np.eye(dimension // 4), np.kron(x_pauli, y_pauli)), np.kron(np.eye(dimension // 4), np.kron(y_pauli, y_pauli))]
    for observable in probes:
        for probe in probes:
            np.testing.assert_allclose(np.trace(actual.conj().T @ observable @ actual @ probe).real / dimension, np.trace(reference.conj().T @ observable @ reference @ probe).real / dimension, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('parameter', [0, -3, 0.375, np.int64(-2), np.float64(1.25), [1, -2.5], [[1, 0.5], [-2, 3]], np.array([[1.25, -2], [0.5, 3.75]])])
def test_qsc_r2_gate_validate_parameter_preserves_numeric_values_s3_5(parameter):
    gate = QuadraticFormGate(num_result_qubits=1)
    accepted = gate.validate_parameter(parameter)
    np.testing.assert_array_equal(accepted, parameter)

# === Segment 4 ===
import re
import numpy as np
import pytest
from qiskit.circuit import CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
pytestmark = pytest.mark.filterwarnings('ignore::DeprecationWarning')

@pytest.mark.parametrize('parameter', [[['bad']], np.array([['bad']])])
def test_qsc_r2_gate_validate_parameter_rejects_nested_nonnumeric_values_s4_1(parameter):
    gate = QuadraticFormGate(num_result_qubits=1)
    expected_message = f'Invalid parameter type {type(parameter)} for QuadraticFormGate'
    with pytest.raises(CircuitError, match=re.escape(expected_message)):
        gate.validate_parameter(parameter)
