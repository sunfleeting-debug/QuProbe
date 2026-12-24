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
from qiskit.circuit import CircuitError, Parameter, ParameterExpression
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector
pytestmark = pytest.mark.filterwarnings('ignore::DeprecationWarning')
_QSC_FORMS = [pytest.param(1, None, None, None, id='defaults'), pytest.param(2, [], [], 0.375, id='fractional-offset-only'), pytest.param(2, [[0.625]], None, -0.375, id='quadratic-only'), pytest.param(2, None, [-1.25], 0.625, id='linear-only'), pytest.param(2, [[0.375]], [-0.875], 0.25, id='fractional-all-terms'), pytest.param(1, [[0.25, -0.375], [0.875, -0.5]], [0.625, -0.125], -0.375, id='asymmetric-quadratic-cross-terms'), pytest.param(1, [[0.25, 0.625], [-0.625, -0.5]], [-0.25, 0.5], 0, id='diagonal-and-cross-term-cancellation'), pytest.param(1, [[0, 0.25], [0.75, 0]], None, 0, id='cross-terms-only'), pytest.param(1, None, [0.375, -0.625], 0.125, id='asymmetric-two-input-linear'), pytest.param(2, [[-1]], [4], -2, id='signed-integer-modular-addition')]

def _qsc_r1_reference(num_result_qubits, quadratic, linear, offset):
    """Independent little-endian Fourier reference, without Qiskit gates."""
    num_inputs = max(1, 0 if quadratic is None else len(quadratic), 0 if linear is None else len(linear))
    num_input_states = 1 << num_inputs
    num_result_states = 1 << num_result_qubits
    frequencies = np.arange(num_result_states)
    fourier = np.exp(2j * np.pi * np.outer(frequencies, frequencies) / num_result_states) / np.sqrt(num_result_states)
    reference = np.zeros((num_input_states * num_result_states,) * 2, dtype=complex)
    for x in range(num_input_states):
        bits = np.array([x >> j & 1 for j in range(num_inputs)], dtype=float)
        value = 0.0 if offset is None else float(offset)
        if quadratic is not None and len(quadratic):
            value += bits @ np.asarray(quadratic, dtype=float) @ bits
        if linear is not None and len(linear):
            value += np.asarray(linear, dtype=float) @ bits
        phases = np.exp(2j * np.pi * frequencies * value / num_result_states)
        block = fourier.conj().T @ (phases[:, None] * fourier)
        indices = x + num_input_states * frequencies
        reference[np.ix_(indices, indices)] = block
    return (num_inputs, reference)

def _qsc_r1_observables(dimension):
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    return (np.kron(np.eye(dimension // 2), y), np.kron(y, np.eye(dimension // 2)), np.kron(y, np.kron(np.eye(dimension // 4), y)))

def _qsc_r1_assert_unitary_equivalent(actual, reference):
    """Compare up to global phase, including odd/even-Y Heisenberg action."""
    assert actual.shape == reference.shape
    dimension = reference.shape[0]
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dimension), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    for observable in _qsc_r1_observables(dimension):
        np.testing.assert_allclose(actual.conj().T @ observable @ actual, reference.conj().T @ observable @ reference, rtol=1e-06, atol=1e-07)

def _qsc_r1_assert_state_equivalent(actual, reference):
    assert actual.shape == reference.shape
    np.testing.assert_allclose(np.vdot(actual, actual), 1.0, atol=1e-07)
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(reference, reference.conj()), rtol=1e-06, atol=1e-07)
    for observable in _qsc_r1_observables(len(reference)):
        np.testing.assert_allclose(np.vdot(actual, observable @ actual), np.vdot(reference, observable @ reference), rtol=1e-06, atol=1e-07)

def _qsc_r1_zero_result_input(num_inputs, num_result_qubits):
    count = 1 << num_inputs
    indices = np.arange(count)
    amplitudes = (indices + 1) * np.exp(0.37j * indices ** 2)
    amplitudes /= np.linalg.norm(amplitudes)
    state = np.zeros(1 << num_inputs + num_result_qubits, dtype=complex)
    state[:count] = amplitudes
    return state

@pytest.mark.parametrize('as_numpy', [False, True], ids=['lists', 'numpy'])
@pytest.mark.parametrize('num_result_qubits,quadratic,linear,offset', _QSC_FORMS)
def test_qsc_r1_gate_definition_has_exact_fourier_semantics_s2_1(num_result_qubits, quadratic, linear, offset, as_numpy):
    if as_numpy:
        if quadratic is not None:
            quadratic = np.asarray(quadratic, dtype=float)
        if linear is not None:
            linear = np.asarray(linear, dtype=float)
    quadratic_before = None if quadratic is None else np.array(quadratic, copy=True)
    linear_before = None if linear is None else np.array(linear, copy=True)
    num_inputs, reference = _qsc_r1_reference(num_result_qubits, quadratic, linear, offset)
    gate = QuadraticFormGate(num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, label='fractional quadratic oracle')
    assert gate.num_input_qubits == num_inputs
    assert gate.num_result_qubits == num_result_qubits
    assert gate.num_qubits == num_inputs + num_result_qubits
    assert gate.num_clbits == 0
    assert gate.label == 'fractional quadratic oracle'
    assert gate._define() is None
    assert gate.definition.num_qubits == gate.num_qubits
    _qsc_r1_assert_unitary_equivalent(Operator(gate.definition).data, reference)
    _qsc_r1_assert_unitary_equivalent(Operator(gate).data, reference)
    if quadratic_before is not None:
        np.testing.assert_array_equal(quadratic, quadratic_before)
    if linear_before is not None:
        np.testing.assert_array_equal(linear, linear_before)

@pytest.mark.parametrize('little_endian', [True, False])
@pytest.mark.parametrize('num_result_qubits,quadratic,linear,offset', _QSC_FORMS)
def test_qsc_r1_legacy_circuit_on_coherent_inputs_and_both_endiannesses_s2_2(num_result_qubits, quadratic, linear, offset, little_endian):
    num_inputs, reference = _qsc_r1_reference(num_result_qubits, quadratic, linear, offset)
    initial = _qsc_r1_zero_result_input(num_inputs, num_result_qubits)
    little_endian_expected = reference @ initial
    gate = QuadraticFormGate(num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    _qsc_r1_assert_state_equivalent(Statevector(initial).evolve(gate).data, little_endian_expected)
    expected = little_endian_expected
    if not little_endian:
        expected = np.zeros_like(expected)
        stride = 1 << num_inputs
        for result in range(1 << num_result_qubits):
            reversed_result = int(format(result, f'0{num_result_qubits}b')[::-1], 2)
            expected[stride * reversed_result:stride * (reversed_result + 1)] = little_endian_expected[stride * result:stride * (result + 1)]
    circuit = QuadraticForm(num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)
    assert circuit.num_qubits == num_inputs + num_result_qubits
    assert [len(register) for register in circuit.qregs] == [num_inputs, num_result_qubits]
    _qsc_r1_assert_state_equivalent(Statevector(initial).evolve(circuit).data, expected)

def test_qsc_r1_gate_inverse_is_a_nontrivial_complex_adjoint_and_round_trips_s2_3():
    quadratic = [[0.25]]
    linear = [-0.875]
    offset = 0.375
    gate = QuadraticFormGate(2, quadratic=quadratic, linear=linear, offset=offset)
    _, reference = _qsc_r1_reference(2, quadratic, linear, offset)
    assert np.linalg.norm(reference.imag) > 0.1
    assert np.linalg.norm(reference - reference.T) > 0.1
    assert np.linalg.norm(reference - reference.conj().T) > 0.5
    inverse = gate.inverse()
    _qsc_r1_assert_unitary_equivalent(Operator(gate).data, reference)
    _qsc_r1_assert_unitary_equivalent(Operator(inverse).data, reference.conj().T)
    rng = np.random.default_rng(42)
    initial = rng.normal(size=8) + 1j * rng.normal(size=8)
    initial /= np.linalg.norm(initial)
    evolved = Statevector(initial).evolve(gate)
    _qsc_r1_assert_state_equivalent(evolved.data, reference @ initial)
    _qsc_r1_assert_state_equivalent(evolved.evolve(inverse).data, initial)
    _qsc_r1_assert_state_equivalent(Statevector(initial).evolve(inverse).data, reference.conj().T @ initial)

def test_qsc_r1_integer_gate_adds_modulo_four_for_every_result_basis_state_s2_4():
    gate = QuadraticFormGate(2, quadratic=[[-1]], linear=[4], offset=-2)
    actual = Operator(gate).data
    expected = np.zeros((8, 8), dtype=complex)
    for x in range(2):
        value = -x * x + 4 * x - 2
        for result in range(4):
            source = x + 2 * result
            destination = x + 2 * ((result + value) % 4)
            expected[destination, source] = 1
    np.testing.assert_allclose(np.abs(actual) ** 2, np.abs(expected) ** 2, rtol=1e-06, atol=1e-07)
    _qsc_r1_assert_unitary_equivalent(actual, expected)

def test_qsc_r1_tuple_coefficients_and_repeated_definition_are_stable_s2_5():
    quadratic = ((0.125, -0.75), (0.375, -0.25))
    linear = (0.625, -0.125)
    gate = QuadraticFormGate(1, quadratic=quadratic, linear=linear, offset=0.375)
    _, reference = _qsc_r1_reference(1, quadratic, linear, 0.375)
    gate._define()
    first_definition = gate.definition
    first_length = len(first_definition.data)
    _qsc_r1_assert_unitary_equivalent(Operator(first_definition).data, reference)
    gate._define()
    assert len(gate.definition.data) == first_length
    _qsc_r1_assert_unitary_equivalent(Operator(gate.definition).data, reference)

@pytest.mark.parametrize('quadratic,linear,offset,expected', [([], [], 0, 1), ([], [], 1, 2), ([], [], -1, 1), ([], [], 2, 3), ([], [], -2, 2), ([], [], 3, 3), ([], [], -3, 3), ([], [], 4, 4), ([], [], -4, 3), ([], [], 8, 5), ([], [], -8, 4), ([], [], -9, 5), ([], [], 0.125, 2), ([], [], -0.125, 1), ([[0, -2], [2, 0]], [0, 0], 0, 3), ([[1, -2], [3, -4]], [5, -6], -0.5, 5), ([[0.25, -0.75], [1.5, -2.25]], [0.5, -0.125], 0.375, 3)])
def test_qsc_r1_required_result_qubits_signed_bounds_and_power_boundaries_s2_6(quadratic, linear, offset, expected):
    for implementation in (QuadraticFormGate, QuadraticForm):
        assert implementation.required_result_qubits(quadratic, linear, offset) == expected
        assert implementation.required_result_qubits(np.asarray(quadratic, dtype=float), np.asarray(linear, dtype=float), np.float64(offset)) == expected

@pytest.mark.parametrize('implementation', [QuadraticFormGate, QuadraticForm])
@pytest.mark.parametrize('quadratic,linear,offset,num_inputs,num_results', [(None, None, None, 1, 1), (None, None, -1, 1, 1), (None, [1], None, 1, 2), ([[-2]], None, None, 1, 2), ([[0, 0], [0, 0]], [0, 0], None, 2, 1), (None, None, 0.125, 1, 2)])
def test_qsc_r1_constructor_infers_width_and_preserves_arithmetic_s2_7(implementation, quadratic, linear, offset, num_inputs, num_results):
    form = implementation(quadratic=quadratic, linear=linear, offset=offset)
    assert form.num_qubits == num_inputs + num_results
    if implementation is QuadraticFormGate:
        assert form.num_input_qubits == num_inputs
        assert form.num_result_qubits == num_results
        assert form.label == 'Q(x)'
    else:
        assert [len(register) for register in form.qregs] == [num_inputs, num_results]
    _, reference = _qsc_r1_reference(num_results, quadratic, linear, offset)
    initial = _qsc_r1_zero_result_input(num_inputs, num_results)
    _qsc_r1_assert_state_equivalent(Statevector(initial).evolve(form).data, reference @ initial)

@pytest.mark.parametrize('values', [(0.375, -0.25, 0.625), (0.0, 0.5, -0.375)])
def test_qsc_r1_legacy_symbolic_diagonal_cross_linear_and_offset_binding_s2_8(values):
    a, b, c = (Parameter('a'), Parameter('b'), Parameter('c'))
    circuit = QuadraticForm(1, quadratic=[[a, b / 2], [2 * b, -a / 3]], linear=[b - a, c / 2], offset=c - a / 2)
    assert set(circuit.parameters) == {a, b, c}
    av, bv, cv = values
    bound = circuit.assign_parameters({a: av, b: bv, c: cv})
    assert set(bound.parameters) == set()
    assert set(circuit.parameters) == {a, b, c}
    _, reference = _qsc_r1_reference(1, [[av, bv / 2], [2 * bv, -av / 3]], [bv - av, cv / 2], cv - av / 2)
    _qsc_r1_assert_unitary_equivalent(Operator(bound).data, reference)
    initial = _qsc_r1_zero_result_input(2, 1)
    _qsc_r1_assert_state_equivalent(Statevector(initial).evolve(bound).data, reference @ initial)

@pytest.mark.parametrize('location', ['quadratic', 'linear', 'offset'])
def test_qsc_r1_legacy_symbolic_coefficients_require_explicit_result_width_s2_9(location):
    parameter = Parameter('coefficient')
    values = {'quadratic': [[parameter]], 'linear': [parameter], 'offset': parameter}
    with pytest.raises(ValueError, match='If the number of result qubits is not specified.*may not be parameterized'):
        QuadraticForm(**{location: values[location]})

@pytest.mark.parametrize('implementation', [QuadraticFormGate, QuadraticForm])
@pytest.mark.parametrize('quadratic,linear', [([[1, 0], [0, 1]], [1]), ([], [1]), ([[1]], [])])
def test_qsc_r1_mismatching_quadratic_and_linear_sizes_raise_s2_10(implementation, quadratic, linear):
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear\\.'):
        implementation(1, quadratic=quadratic, linear=linear)

@pytest.mark.parametrize('value', [0, -3, 0.375, np.int32(-7), np.int64(9), np.float32(0.625), np.float64(-0.875), [], (), [0.125, -0.75, np.int64(2)], (0.375, -2, np.float32(0.625)), np.array([0.125, -0.75, 2.5]), [[0.125, -0.75], [2, 0.625]], ((0.125, -0.75), (2, 0.625)), np.array([[0.125, -0.75], [2, 0.625]])])
def test_qsc_r1_validate_parameter_preserves_numeric_values_and_containers_s2_11(value):
    gate = QuadraticFormGate(1)
    actual = gate.validate_parameter(value)
    assert actual is value
    np.testing.assert_array_equal(np.asarray(actual, dtype=float), np.asarray(value, dtype=float))

def test_qsc_r1_validate_parameter_preserves_bindable_symbolic_entries_s2_12():
    gate = QuadraticFormGate(1)
    parameter = Parameter('scale')
    expression = 2 * parameter - 0.375
    cases = [(parameter, np.array(0.625)), (expression, np.array(0.875)), ([parameter, -0.25, expression], np.array([0.625, -0.25, 0.875])), (((parameter, expression), (-0.5, np.float64(0.125))), np.array([[0.625, 0.875], [-0.5, 0.125]])), (np.array([[parameter, expression], [0.25, -1]], dtype=object), np.array([[0.625, 0.875], [0.25, -1]]))]
    for value, expected in cases:
        actual = gate.validate_parameter(value)
        assert actual is value
        entries = np.asarray(actual, dtype=object)
        evaluated = np.empty(entries.shape, dtype=float)
        for index, entry in np.ndenumerate(entries):
            if isinstance(entry, ParameterExpression):
                evaluated[index] = float(entry.bind({parameter: 0.625}))
            else:
                evaluated[index] = float(entry)
        np.testing.assert_array_equal(evaluated, expected)

@pytest.mark.parametrize('value', [0.5 + 0.25j, np.complex128(0.5 + 0.25j), None, {'coefficient': 0.5}, object()], ids=['complex', 'numpy-complex', 'none', 'dictionary', 'object'])
def test_qsc_r1_validate_parameter_superclass_rejects_unsupported_scalars_s2_13(value):
    gate = QuadraticFormGate(1)
    with pytest.raises(CircuitError, match='Invalid param'):
        gate.validate_parameter(value)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
pytestmark = pytest.mark.filterwarnings('ignore::DeprecationWarning')

@pytest.mark.parametrize('value', [[['bad']], [[0.125, 0.5j]], ((0.125, 'bad'),), np.array([['bad']]), np.array([[0.125, 0.5j]], dtype=complex)])
def test_qsc_r1_validate_parameter_rejects_invalid_nested_entries_s3_1(value):
    gate = QuadraticFormGate(1)
    with pytest.raises(CircuitError) as error:
        gate.validate_parameter(value)
    expected = f'Invalid parameter type {type(value)} for QuadraticFormGate'
    assert expected in str(error.value)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Pauli, Statevector
pytestmark = pytest.mark.filterwarnings('ignore::DeprecationWarning')

@pytest.mark.parametrize('location', ['quadratic_00', 'quadratic_10', 'quadratic_11', 'linear_0', 'linear_1', 'offset'])
@pytest.mark.parametrize('use_expression', [False, True])
def test_qsc_r2_automatic_width_rejects_each_symbolic_coefficient_s4_1(location, use_expression):
    theta = Parameter('theta')
    value = 2 * theta - 1 if use_expression else theta
    if location.startswith('quadratic_'):
        quadratic = [[0, 0], [0, 0]]
        row, column = map(int, location.rsplit('_', 1)[1])
        quadratic[row][column] = value
        kwargs = {'quadratic': quadratic}
    elif location.startswith('linear_'):
        linear = [0, 0]
        linear[int(location[-1])] = value
        kwargs = {'linear': linear}
    else:
        kwargs = {'offset': value}
    with pytest.raises(ValueError) as exc_info:
        QuadraticForm(num_result_qubits=None, **kwargs)
    assert str(exc_info.value) == 'If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'

@pytest.mark.parametrize('kwargs, expected_width, polynomial_values', [({}, 1, (0, 0)), ({'offset': -1}, 1, (-1, -1)), ({'offset': -2}, 2, (-2, -2)), ({'offset': 1}, 2, (1, 1)), ({'linear': [np.int64(1)]}, 2, (0, 1)), ({'quadratic': [[1]], 'linear': [-1]}, 2, (0, 0)), ({'quadratic': np.array([[-2]]), 'linear': np.array([1])}, 2, (0, -1)), ({'quadratic': [[0, 0], [0, 0]], 'linear': [-1, 0]}, 1, (0, -1, 0, -1))])
def test_qsc_r2_numeric_automatic_width_and_coherent_arithmetic_s4_2(kwargs, expected_width, polynomial_values):
    legacy = QuadraticForm(**kwargs)
    gate = QuadraticFormGate(**kwargs)
    input_dimension = len(polynomial_values)
    num_inputs = input_dimension.bit_length() - 1
    dimension = input_dimension * (1 << expected_width)
    assert legacy.num_qubits == num_inputs + expected_width
    assert [len(register) for register in legacy.qregs] == [num_inputs, expected_width]
    assert gate.num_input_qubits == num_inputs
    assert gate.num_result_qubits == expected_width
    assert gate.num_qubits == legacy.num_qubits
    for implementation in (QuadraticForm, QuadraticFormGate):
        assert implementation.required_result_qubits(kwargs.get('quadratic', []), kwargs.get('linear', []), kwargs.get('offset', 0)) == expected_width
    phases = np.array([0.17, 0.61, 1.13, 1.79])[:input_dimension]
    amplitudes = np.arange(1, input_dimension + 1) * np.exp(1j * phases)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(dimension, dtype=complex)
    initial[:input_dimension] = amplitudes
    expected = np.zeros_like(initial)
    for x, value in enumerate(polynomial_values):
        expected[x + input_dimension * (value % (1 << expected_width))] = amplitudes[x]
    y_input = Pauli('I' * (legacy.num_qubits - 1) + 'Y').to_matrix()
    expected_projector = np.outer(expected, expected.conj())
    expected_y = np.vdot(expected, y_input @ expected)
    for implementation in (legacy, gate):
        actual = Statevector(initial).evolve(implementation).data
        np.testing.assert_allclose(np.outer(actual, actual.conj()), expected_projector, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.vdot(actual, y_input @ actual), expected_y, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.vdot(actual, actual), 1.0, atol=1e-07)
        input_probabilities = np.sum(np.abs(actual.reshape(1 << expected_width, input_dimension)) ** 2, axis=0)
        np.testing.assert_allclose(input_probabilities, np.abs(amplitudes) ** 2, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('offset, expected_width', [(-8, 4), (-4, 3), (-3, 3), (-2, 2), (-1, 1), (0, 1), (1, 2), (2, 3), (3, 3), (4, 4), (7, 4), (8, 5)])
def test_qsc_r2_required_width_signed_power_of_two_boundaries_s4_3(offset, expected_width):
    assert QuadraticForm.required_result_qubits([], [], offset) == expected_width
    assert QuadraticFormGate.required_result_qubits([], [], offset) == expected_width

@pytest.mark.parametrize('little_endian', [True, False])
@pytest.mark.parametrize('bindings, polynomial_values', [((-1, 2, -1), (-2, 1)), ((1, -1, 2), (1, 0))])
def test_qsc_r2_explicit_width_accepts_symbolic_forms_and_preserves_relative_phase_s4_4(little_endian, bindings, polynomial_values):
    a, b, c = (Parameter('a'), Parameter('b'), Parameter('c'))
    symbolic = QuadraticForm(num_result_qubits=2, quadratic=[[a]], linear=[2 * b], offset=c - 1, little_endian=little_endian)
    assert set(symbolic.parameters) == {a, b, c}
    a_value, b_value, c_value = bindings
    bound = symbolic.assign_parameters({a: a_value, b: b_value, c: c_value})
    assert len(bound.parameters) == 0
    assert set(symbolic.parameters) == {a, b, c}
    numeric_gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[a_value]], linear=[2 * b_value], offset=c_value - 1)
    amplitudes = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    initial = np.zeros(8, dtype=complex)
    initial[:2] = amplitudes
    for implementation, output_little_endian in ((bound, little_endian), (numeric_gate, True)):
        expected = np.zeros(8, dtype=complex)
        indices = []
        for x, value in enumerate(polynomial_values):
            result = value % 4
            if not output_little_endian:
                result = (result & 1) << 1 | result >> 1
            index = x + 2 * result
            indices.append(index)
            expected[index] = amplitudes[x]
        actual = Statevector(initial).evolve(implementation).data
        np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
        differing_bits = indices[0] ^ indices[1]
        label = ''.join(('X' if differing_bits & 1 << bit else 'I' for bit in (2, 1))) + 'Y'
        observable = Pauli(label).to_matrix()
        np.testing.assert_allclose(np.vdot(actual, observable @ actual), 2 * 0.6 * 0.8 * np.sin(np.pi / 3), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('result_width, quadratic, linear, offset', [(2, [[1]], [-2], -1), (2, [[0.25]], [-1.5], 0.375), (1, [[-1, 2], [-1, 1]], [1, 0], -1), (1, [[0, 2], [-2, 1]], [1, -1], 1)])
def test_qsc_r2_gate_fourier_oracle_and_legacy_zero_result_cross_consistency_s4_5(result_width, quadratic, linear, offset):
    num_inputs = len(linear)
    input_dimension = 1 << num_inputs
    result_dimension = 1 << result_width
    dimension = input_dimension * result_dimension
    assert dimension <= 8
    q = np.asarray(quadratic, dtype=float)
    linear_array = np.asarray(linear, dtype=float)
    reference = np.zeros((dimension, dimension), dtype=complex)
    frequencies = np.arange(result_dimension)
    for x in range(input_dimension):
        bits = np.array([x >> bit & 1 for bit in range(num_inputs)])
        value = float(bits @ q @ bits + linear_array @ bits + offset)
        for source in range(result_dimension):
            for target in range(result_dimension):
                reference[x + input_dimension * target, x + input_dimension * source] = np.mean(np.exp(2j * np.pi * frequencies * (value + source - target) / result_dimension))
    gate = QuadraticFormGate(result_width, quadratic, linear, offset)
    actual_operator = Operator(gate).data
    np.testing.assert_allclose(actual_operator.conj().T @ actual_operator, np.eye(dimension), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual_operator)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    probes = [Pauli(label).to_matrix() for label in ('IIY', 'IXY', 'YIZ', 'ZIX', 'YYI')]
    actual_transfer = np.array([[np.trace(actual_operator.conj().T @ p @ actual_operator @ r).real / dimension for r in probes] for p in probes])
    expected_transfer = np.array([[np.trace(reference.conj().T @ p @ reference @ r).real / dimension for r in probes] for p in probes])
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=input_dimension) + 1j * rng.normal(size=input_dimension)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(dimension, dtype=complex)
    initial[:input_dimension] = amplitudes
    expected_little_endian = reference @ initial
    y_input = Pauli('I' * (num_inputs + result_width - 1) + 'Y').to_matrix()
    for little_endian in (True, False):
        legacy = QuadraticForm(result_width, quadratic, linear, offset, little_endian=little_endian)
        expected = expected_little_endian.copy()
        if not little_endian:
            reversed_indices = [int(format(value, f'0{result_width}b')[::-1], 2) for value in range(result_dimension)]
            expected = expected.reshape(result_dimension, input_dimension)[reversed_indices].ravel()
        actual = Statevector(initial).evolve(legacy).data
        np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.vdot(actual, y_input @ actual), np.vdot(expected, y_input @ expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('constructor', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('quadratic, linear', [([[1]], [0, 1]), ([[1, 0], [0, 1]], [0])])
def test_qsc_r2_mismatched_coefficient_sizes_have_exact_error_s4_6(constructor, quadratic, linear):
    with pytest.raises(ValueError) as exc_info:
        constructor(num_result_qubits=1, quadratic=quadratic, linear=linear)
    assert str(exc_info.value) == 'Mismatching sizes of quadratic and linear.'

def test_qsc_r2_gate_parameter_validation_preserves_values_and_rejects_bad_nested_type_s4_7():
    gate = QuadraticFormGate(num_result_qubits=1)
    assert gate.validate_parameter(0) == 0
    assert gate.validate_parameter(np.float64(-0.375)) == -0.375
    matrix = np.array([[0.25, -2.0], [3.0, 0.0]])
    np.testing.assert_array_equal(gate.validate_parameter(matrix), matrix)
    theta = Parameter('validation_theta')
    validated = gate.validate_parameter([theta, 2 * theta + 1])
    assert len(validated) == 2
    assert validated[0] == theta
    assert float(validated[1].bind({theta: 0.25})) == 1.5
    with pytest.raises(CircuitError, match="Invalid parameter type <class 'list'> for QuadraticFormGate"):
        gate.validate_parameter([['bad']])
