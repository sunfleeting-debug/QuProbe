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
