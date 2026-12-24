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

@pytest.mark.parametrize('implementation', ['gate', 'little-endian', 'big-endian'])
@pytest.mark.parametrize('kwargs,num_inputs,num_results', [pytest.param({}, 1, 1, id='default-inferred'), pytest.param({'num_result_qubits': 2}, 1, 2, id='empty-explicit'), pytest.param({'linear': [1]}, 1, 2, id='positive-linear-inferred'), pytest.param({'quadratic': [[-1]]}, 1, 1, id='negative-quadratic-inferred'), pytest.param({'offset': -2}, 1, 2, id='negative-offset-inferred'), pytest.param({'offset': 1}, 1, 2, id='positive-offset-inferred'), pytest.param({'quadratic': [[0, 0], [0, 0]], 'linear': [0, 0]}, 2, 1, id='two-input-zero-inferred'), pytest.param({'num_result_qubits': 2, 'quadratic': np.array([[0.375]]), 'linear': np.array([-0.625]), 'offset': 0.1875}, 1, 2, id='fractional-numpy-coefficients'), pytest.param({'num_result_qubits': 1, 'quadratic': [[0.125, 0.375], [-0.875, -0.25]], 'linear': [0.5, -0.125], 'offset': 0.1875}, 2, 1, id='asymmetric-fractional-interaction'), pytest.param({'num_result_qubits': 1, 'quadratic': [[0.25, 0.5], [-0.5, -0.375]], 'linear': [-0.25, 0.375], 'offset': 0.4375}, 2, 1, id='diagonal-and-offdiagonal-cancellation'), pytest.param({'num_result_qubits': 1, 'quadratic': [[2, 3], [-2, -3]], 'linear': [-1, 3], 'offset': -3}, 2, 1, id='signed-integer-overflow'), pytest.param({'num_result_qubits': 1, 'linear': [0.125, -0.375], 'offset': 0.1875}, 2, 1, id='linear-only'), pytest.param({'num_result_qubits': 1, 'quadratic': [[0.125, 0.25], [-0.75, -0.375]]}, 2, 1, id='quadratic-only'), pytest.param({'num_result_qubits': 2, 'offset': -0.375}, 1, 2, id='fractional-offset-only'), pytest.param({'num_result_qubits': 1, 'quadratic': [], 'linear': [], 'offset': 0}, 1, 1, id='explicit-empty-sequences')])
def test_qsc_noobs_r1_coherent_zero_result_arithmetic_s2_1(implementation, kwargs, num_inputs, num_results):
    if implementation == 'gate':
        operation = QuadraticFormGate(**kwargs)
        assert operation.num_input_qubits == num_inputs
        assert operation.num_result_qubits == num_results
        assert operation.label == 'Q(x)'
    else:
        operation = QuadraticForm(**kwargs, little_endian=implementation == 'little-endian')
        assert [len(register) for register in operation.qregs] == [num_inputs, num_results]
    assert operation.num_qubits == num_inputs + num_results
    input_size = 2 ** num_inputs
    result_size = 2 ** num_results
    dimension = input_size * result_size
    quadratic = kwargs.get('quadratic')
    linear = kwargs.get('linear')
    offset = kwargs.get('offset')
    quadratic = np.zeros((num_inputs, num_inputs)) if quadratic is None or len(quadratic) == 0 else np.asarray(quadratic, dtype=float)
    linear = np.zeros(num_inputs) if linear is None or len(linear) == 0 else np.asarray(linear, dtype=float)
    offset = 0.0 if offset is None else float(offset)
    phases = np.array([0.13, 0.73, -0.41, 1.17])[:input_size]
    amplitudes = np.arange(1, input_size + 1) * np.exp(1j * phases)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(dimension, dtype=complex)
    initial[:input_size] = amplitudes
    expected = np.zeros(dimension, dtype=complex)
    frequencies = np.arange(result_size)
    for x in range(input_size):
        bits = np.array([x >> bit & 1 for bit in range(num_inputs)])
        value = bits @ quadratic @ bits + linear @ bits + offset
        for result in range(result_size):
            amplitude = np.mean(np.exp(2j * np.pi * frequencies * (value - result) / result_size))
            physical_result = result
            if implementation == 'big-endian':
                physical_result = int(f'{result:0{num_results}b}'[::-1], 2)
            expected[x + input_size * physical_result] = amplitudes[x] * amplitude
    actual = Statevector(initial).evolve(operation).data
    expected_projector = np.outer(expected, expected.conj())
    actual_projector = np.outer(actual, actual.conj())
    assert np.max(np.abs(expected_projector.imag)) > 0.001
    np.testing.assert_allclose(actual_projector, expected_projector, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(actual, actual), 1.0, rtol=1e-06, atol=1e-07)
    paulis = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]])}
    total = num_inputs + num_results
    labels = ['I' * (total - 1) + 'Y', 'Y' + 'I' * (total - 1), 'X' + 'I' * (total - 2) + 'Y', 'Y' + 'I' * (total - 2) + 'Y']
    for label in labels:
        observable = np.ones((1, 1), dtype=complex)
        for letter in label:
            observable = np.kron(observable, paulis[letter])
        np.testing.assert_allclose(np.vdot(actual, observable @ actual), np.vdot(expected, observable @ expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('num_results,quadratic,linear,offset', [pytest.param(2, [[0.375]], [-1.125], 0.3125, id='fractional-two-result-qubits'), pytest.param(1, [[0.125, 0.375], [-0.875, -0.25]], [0.5, -0.125], 0.1875, id='fractional-asymmetric-two-input-qubits'), pytest.param(2, None, None, -0.625, id='negative-fractional-offset'), pytest.param(2, [[1]], [2], -1, id='integer-modular-addition')])
def test_qsc_noobs_r1_gate_full_operator_inverse_and_mixed_state_action_s2_2(num_results, quadratic, linear, offset):
    num_inputs = max(1, 0 if quadratic is None else len(quadratic), 0 if linear is None else len(linear))
    input_size = 2 ** num_inputs
    result_size = 2 ** num_results
    dimension = input_size * result_size
    gate = QuadraticFormGate(num_result_qubits=num_results, quadratic=quadratic, linear=linear, offset=offset, label='signed-phase-oracle')
    assert gate.label == 'signed-phase-oracle'
    assert gate.num_qubits == num_inputs + num_results
    gate._define()
    assert gate.definition.num_qubits == gate.num_qubits
    quadratic_array = np.zeros((num_inputs, num_inputs)) if quadratic is None else np.asarray(quadratic, dtype=float)
    linear_array = np.zeros(num_inputs) if linear is None else np.asarray(linear, dtype=float)
    reference = np.zeros((dimension, dimension), dtype=complex)
    frequencies = np.arange(result_size)
    for x in range(input_size):
        bits = np.array([x >> bit & 1 for bit in range(num_inputs)])
        value = bits @ quadratic_array @ bits + linear_array @ bits + offset
        for incoming_result in range(result_size):
            column = x + input_size * incoming_result
            if float(value).is_integer():
                outgoing_result = (incoming_result + int(value)) % result_size
                reference[x + input_size * outgoing_result, column] = 1.0
            else:
                for outgoing_result in range(result_size):
                    reference[x + input_size * outgoing_result, column] = np.mean(np.exp(2j * np.pi * frequencies * (value + incoming_result - outgoing_result) / result_size))
    assert np.linalg.norm(reference - reference.conj().T) > 0.1
    forward = Operator(gate).data
    inverse = Operator(gate.inverse()).data
    rng = np.random.default_rng(42)
    density_factors = []
    for size in (result_size, input_size):
        matrix = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
        density = matrix @ matrix.conj().T
        density_factors.append(density / np.trace(density))
    density = np.kron(density_factors[0], density_factors[1])
    assert np.linalg.norm(density.imag) > 0.001
    pauli_matrices = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1])}
    total = num_inputs + num_results
    labels = ['I' * (total - 1) + 'Y', 'I' * (total - 1) + 'X', 'Y' + 'I' * (total - 1), 'Z' + 'I' * (total - 1), 'X' + 'I' * (total - 2) + 'Y', 'Y' + 'I' * (total - 2) + 'Y']
    observables = []
    for label in labels:
        observable = np.ones((1, 1), dtype=complex)
        for letter in label:
            observable = np.kron(observable, pauli_matrices[letter])
        observables.append(observable)
    for actual, expected in ((forward, reference), (inverse, reference.conj().T)):
        np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dimension), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(actual @ density @ actual.conj().T, expected @ density @ expected.conj().T, rtol=1e-06, atol=1e-07)
        for p in observables:
            for q in observables:
                actual_transfer = np.trace(actual.conj().T @ p @ actual @ q).real / dimension
                expected_transfer = np.trace(expected.conj().T @ p @ expected @ q).real / dimension
                np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)
    evolved_density = forward @ density @ forward.conj().T
    np.testing.assert_allclose(inverse @ evolved_density @ inverse.conj().T, density, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('little_endian', [True, False])
@pytest.mark.parametrize('num_inputs,num_results', [(1, 2), (2, 1)])
def test_qsc_noobs_r1_legacy_parameter_binding_matches_fourier_oracle_s2_3(little_endian, num_inputs, num_results):
    a = Parameter('a')
    b = Parameter('b')
    c = Parameter('c')
    if num_inputs == 1:
        quadratic = [[a / 2 + 0.125]]
        linear = [-2 * b]
    else:
        quadratic = [[a / 2 + 0.125, 2 * b], [-0.375, -0.875]]
        linear = [0.1875, b]
    circuit = QuadraticForm(num_result_qubits=num_results, quadratic=quadratic, linear=linear, offset=c - 0.0625, little_endian=little_endian)
    assert set(circuit.parameters) == {a, b, c}
    input_size = 2 ** num_inputs
    result_size = 2 ** num_results
    dimension = input_size * result_size
    phases = np.array([0.13, 0.73, -0.41, 1.17])[:input_size]
    amplitudes = np.arange(1, input_size + 1) * np.exp(1j * phases)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(dimension, dtype=complex)
    initial[:input_size] = amplitudes
    frequencies = np.arange(result_size)
    y = np.array([[0, -1j], [1j, 0]])
    observables = [np.kron(np.eye(dimension // 2), y), np.kron(y, np.eye(dimension // 2)), np.kron(np.kron(y, np.eye(dimension // 4)), y)]
    for av, bv, cv in ((0.25, 0.375, 0.3125), (-0.5, -0.125, -0.1875)):
        bound = circuit.assign_parameters({a: av, b: bv, c: cv})
        assert len(bound.parameters) == 0
        assert set(circuit.parameters) == {a, b, c}
        if num_inputs == 1:
            numeric_quadratic = np.array([[av / 2 + 0.125]])
            numeric_linear = np.array([-2 * bv])
        else:
            numeric_quadratic = np.array([[av / 2 + 0.125, 2 * bv], [-0.375, -0.875]])
            numeric_linear = np.array([0.1875, bv])
        expected = np.zeros(dimension, dtype=complex)
        for x in range(input_size):
            bits = np.array([x >> bit & 1 for bit in range(num_inputs)])
            value = bits @ numeric_quadratic @ bits + numeric_linear @ bits + cv - 0.0625
            for result in range(result_size):
                physical_result = result if little_endian else int(f'{result:0{num_results}b}'[::-1], 2)
                expected[x + input_size * physical_result] = amplitudes[x] * np.mean(np.exp(2j * np.pi * frequencies * (value - result) / result_size))
        actual = Statevector(initial).evolve(bound).data
        np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
        for observable in observables:
            np.testing.assert_allclose(np.vdot(actual, observable @ actual), np.vdot(expected, observable @ expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('implementation', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('quadratic,linear,offset,expected', [pytest.param([], [], 0, 1, id='zero'), pytest.param([], [], 1, 2, id='positive-one'), pytest.param([], [], -1, 1, id='negative-one'), pytest.param([], [], -2, 2, id='negative-power-of-two'), pytest.param([], [], -3, 3, id='below-negative-boundary'), pytest.param([], [], -4, 3, id='larger-negative-power-of-two'), pytest.param([], [], 3, 3, id='positive-upper-boundary'), pytest.param([], [], 4, 4, id='above-positive-boundary'), pytest.param([], [], 0.125, 2, id='positive-fraction'), pytest.param([], [], -0.125, 1, id='negative-fraction'), pytest.param([[2, -1], [-3, 0]], [1, -2], -0.5, 4, id='negative-bound-dominates'), pytest.param([[1, 3], [-2, 0]], [-1, 2], 0.5, 4, id='positive-bound-dominates'), pytest.param([[0, 0], [0, 0]], [-8, 0], 0, 4, id='negative-linear-boundary'), pytest.param(np.array([[1, 0], [0, 1]]), np.array([3, 2]), np.float64(0), 4, id='numpy-positive-boundary'), pytest.param([[1]], [7], 0, 5, id='positive-boundary-crossed'), pytest.param([[0.25, -0.5], [0.125, 0]], [-0.25, 0.5], -0.125, 2, id='mixed-fractional-bounds')])
def test_qsc_noobs_r1_required_result_qubits_signed_bounds_s2_4(implementation, quadratic, linear, offset, expected):
    result = implementation.required_result_qubits(quadratic, linear, offset)
    assert result == expected
    coefficients = [float(offset)] + [float(value) for value in linear] + [float(value) for row in quadratic for value in row]
    lower_bound = sum((value for value in coefficients if value < 0))
    upper_bound = sum((value for value in coefficients if value > 0))
    assert -2 ** (result - 1) <= lower_bound
    assert upper_bound <= 2 ** (result - 1) - 1
    if result > 1:
        assert lower_bound < -2 ** (result - 2) or upper_bound > 2 ** (result - 2) - 1
    num_inputs = max(1, len(quadratic), len(linear))
    for x in range(2 ** num_inputs):
        bits = np.array([x >> bit & 1 for bit in range(num_inputs)])
        value = float(offset)
        if len(quadratic):
            value += bits @ np.asarray(quadratic) @ bits
        if len(linear):
            value += np.asarray(linear) @ bits
        assert -2 ** (result - 1) <= value <= 2 ** (result - 1) - 1

@pytest.mark.parametrize('implementation', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('quadratic,linear', [([[1]], [0.25, -0.5]), ([[1, 0], [0, -1]], [0.25]), ([], [0.25]), ([[1]], []), (np.eye(2), np.array([0.25]))])
def test_qsc_noobs_r1_mismatching_coefficient_lengths_raise_s2_5(implementation, quadratic, linear):
    with pytest.raises(ValueError, match='^Mismatching sizes of quadratic and linear\\.$'):
        implementation(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=0.125)

@pytest.mark.parametrize('location', ['quadratic', 'linear', 'offset'])
def test_qsc_noobs_r1_symbolic_legacy_form_requires_explicit_result_width_s2_6(location):
    theta = Parameter('theta')
    kwargs = {'quadratic': {'quadratic': [[theta + 0.25]]}, 'linear': {'linear': [2 * theta - 0.125]}, 'offset': {'offset': theta / 3}}[location]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized'):
        QuadraticForm(**kwargs)

@pytest.mark.parametrize('value', [0, -3, 0.375, np.int32(-7), np.int64(9), np.float32(0.625), np.float64(-0.875), [], (), [1, -0.5, 0.125], (np.int64(2), np.float64(-0.375)), np.array([], dtype=float), np.array([0.125, -0.375]), [[0.125, -0.5], [0.75, -1.25]], ((0.125, -0.5), (0.75, -1.25)), np.array([[0.125, -0.5], [0.75, -1.25]])])
def test_qsc_noobs_r1_validate_parameter_preserves_numeric_values_s2_7(value):
    gate = QuadraticFormGate(num_result_qubits=1, linear=[0.125], offset=-0.25)
    validated = gate.validate_parameter(value)
    np.testing.assert_array_equal(np.asarray(validated), np.asarray(value))

def test_qsc_noobs_r1_validate_parameter_preserves_symbolic_expressions_s2_8():
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=1, offset=0.375)
    for expression, expected in ((theta, 0.375), (2 * theta - 0.125, 0.625), (theta / 2 + 0.125, 0.3125)):
        validated = gate.validate_parameter(expression)
        assert isinstance(validated, ParameterExpression)
        assert set(validated.parameters) == {theta}
        np.testing.assert_allclose(float(validated.bind({theta: 0.375})), expected, rtol=1e-06, atol=1e-07)
    cases = [([theta, 2 * theta - 0.125, -0.5], [0.375, 0.625, -0.5]), ((theta / 2 + 0.125, np.float64(-0.5)), [0.3125, -0.5]), ([[theta, 2 * theta - 0.125], [theta / 2 + 0.125, -0.5]], [[0.375, 0.625], [0.3125, -0.5]]), (np.array([[theta, 2 * theta - 0.125], [theta / 2 + 0.125, -0.5]], dtype=object), [[0.375, 0.625], [0.3125, -0.5]])]
    for value, expected in cases:
        validated = np.asarray(gate.validate_parameter(value), dtype=object)
        assert validated.shape == np.asarray(expected).shape
        evaluated = np.empty(validated.shape, dtype=float)
        for index, element in np.ndenumerate(validated):
            if isinstance(element, ParameterExpression):
                assert set(element.parameters) == {theta}
                evaluated[index] = float(element.bind({theta: 0.375}))
            else:
                evaluated[index] = float(element)
        np.testing.assert_allclose(evaluated, expected, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('value', [pytest.param([['bad']], id='nested-string'), pytest.param(['bad'], id='flat-string'), pytest.param([[0.125, -0.375], [0.625, 'bad']], id='invalid-second-row'), pytest.param((('bad',),), id='nested-tuple'), pytest.param(np.array([['bad']]), id='numpy-string'), pytest.param(np.array([[0.125 + 0.5j, -0.375 - 0.25j]]), id='numpy-complex-matrix')])
def test_qsc_noobs_r1_validate_parameter_rejects_invalid_containers_s2_9(value):
    gate = QuadraticFormGate(num_result_qubits=1, linear=[0.375])
    with pytest.raises(CircuitError, match='Invalid parameter type .* for QuadraticFormGate'):
        gate.validate_parameter(value)

@pytest.mark.parametrize('value', [pytest.param(None, id='none'), pytest.param(0.25 + 0.5j, id='complex-scalar'), pytest.param({'offset': 0.25}, id='mapping')])
def test_qsc_noobs_r1_validate_parameter_rejects_invalid_scalar_types_s2_10(value):
    gate = QuadraticFormGate(num_result_qubits=1, offset=-0.375)
    with pytest.raises(CircuitError, match='Invalid param'):
        gate.validate_parameter(value)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Pauli, Statevector

@pytest.mark.filterwarnings('ignore::DeprecationWarning')
@pytest.mark.parametrize('location', ['quadratic', 'linear', 'offset', 'offset_only'])
@pytest.mark.parametrize('affine_expression', [False, True])
def test_qsc_noobs_r2_parameterized_coefficients_require_explicit_result_width_s3_1(location, affine_expression):
    theta = Parameter('theta')
    expression = 0.5 * theta + 0.25 if affine_expression else theta
    kwargs = {'quadratic': [[0, 0], [0, 0]], 'linear': [0, 0], 'offset': 0}
    if location == 'quadratic':
        kwargs['quadratic'][1][1] = expression
    elif location == 'linear':
        kwargs['linear'][1] = expression
    elif location == 'offset':
        kwargs['offset'] = expression
    else:
        kwargs = {'offset': expression}
    with pytest.raises(ValueError) as exc_info:
        QuadraticForm(**kwargs)
    assert str(exc_info.value) == 'If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'

@pytest.mark.filterwarnings('ignore::DeprecationWarning')
@pytest.mark.parametrize('quadratic,linear,offset,num_inputs,num_results', [pytest.param(None, None, None, 1, 1, id='all-defaults'), pytest.param([], [], 0, 1, 1, id='empty-coefficients'), pytest.param([[1]], [0], 0, 1, 2, id='positive-quadratic'), pytest.param([[-2]], [0], 0, 1, 2, id='negative-power-of-two'), pytest.param(None, [-1], 0, 1, 1, id='negative-linear'), pytest.param(None, [1], 0, 1, 2, id='positive-linear'), pytest.param(None, None, -1, 1, 1, id='negative-offset'), pytest.param(None, None, 1, 1, 2, id='positive-offset'), pytest.param(None, None, -2, 1, 2, id='offset-signed-boundary'), pytest.param(np.array([[0.5]]), np.array([0.5]), np.float64(0), 1, 2, id='fractional-numpy-coefficients'), pytest.param([[np.int64(-1)]], [np.float64(1)], np.int64(0), 1, 2, id='cancellation-with-conservative-width'), pytest.param([[0, 0], [0, 0]], [0, -1], 0, 2, 1, id='asymmetric-two-input-linear-form')])
def test_qsc_noobs_r2_numeric_width_inference_and_coherent_arithmetic_s3_2(quadratic, linear, offset, num_inputs, num_results):
    circuit = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert circuit.num_qubits == num_inputs + num_results
    assert [len(register) for register in circuit.qregs] == [num_inputs, num_results]
    assert gate.num_input_qubits == num_inputs
    assert gate.num_result_qubits == num_results
    assert gate.num_qubits == num_inputs + num_results
    q_values = [] if quadratic is None else quadratic
    l_values = [] if linear is None else linear
    constant = 0 if offset is None else offset
    assert QuadraticForm.required_result_qubits(q_values, l_values, constant) == num_results
    assert QuadraticFormGate.required_result_qubits(q_values, l_values, constant) == num_results
    input_dimension = 1 << num_inputs
    result_dimension = 1 << num_results
    dimension = input_dimension * result_dimension
    q_matrix = np.asarray(q_values, dtype=float) if len(q_values) else np.zeros((num_inputs, num_inputs))
    l_vector = np.asarray(l_values, dtype=float) if len(l_values) else np.zeros(num_inputs)
    reference_isometry = np.zeros((dimension, input_dimension), dtype=complex)
    for x in range(input_dimension):
        bits = np.array([x >> j & 1 for j in range(num_inputs)])
        value = float(bits @ q_matrix @ bits + l_vector @ bits + constant)
        assert value == round(value)
        encoded_result = int(value) % result_dimension
        reference_isometry[x + input_dimension * encoded_result, x] = 1
    phases = np.array([0.17, 0.63, 1.19, 1.87])[:input_dimension]
    input_amplitudes = np.arange(1, input_dimension + 1) * np.exp(1j * phases)
    input_amplitudes /= np.linalg.norm(input_amplitudes)
    expected_state = reference_isometry @ input_amplitudes
    expected_projector = np.outer(expected_state, expected_state.conj())
    input_y = Pauli('I' * (num_inputs + num_results - 1) + 'Y').to_matrix()
    for implementation in (circuit, gate):
        unitary = Operator(implementation).data
        actual_isometry = unitary[:, :input_dimension]
        np.testing.assert_allclose(np.abs(actual_isometry) ** 2, np.abs(reference_isometry) ** 2, rtol=1e-06, atol=1e-07)
        actual_state = actual_isometry @ input_amplitudes
        np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), expected_projector, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.vdot(actual_state, input_y @ actual_state), np.vdot(expected_state, input_y @ expected_state), rtol=1e-06, atol=1e-07)

@pytest.mark.filterwarnings('ignore::DeprecationWarning')
@pytest.mark.parametrize('little_endian', [True, False])
@pytest.mark.parametrize('values', [pytest.param((0.75, -1.25, 0.375), id='fractional-phase-rich'), pytest.param((2.0, -2.0, 0.0), id='exact-diagonal-linear-cancellation'), pytest.param((-1.0, 0.0, 0.0), id='negative-modular-result')])
def test_qsc_noobs_r2_explicit_width_parameter_binding_fourier_oracle_s3_3(little_endian, values):
    a = Parameter('a')
    b = Parameter('b')
    c = Parameter('c')
    symbolic = QuadraticForm(num_result_qubits=2, quadratic=[[a]], linear=[b], offset=c, little_endian=little_endian)
    assert set(symbolic.parameters) == {a, b, c}
    bound = symbolic.assign_parameters(dict(zip((a, b, c), values)))
    assert set(bound.parameters) == set()
    assert set(symbolic.parameters) == {a, b, c}
    numeric = QuadraticForm(num_result_qubits=2, quadratic=[[values[0]]], linear=[values[1]], offset=values[2], little_endian=little_endian)
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[values[0]]], linear=[values[1]], offset=values[2])
    input_amplitudes = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    initial_state = np.zeros(8, dtype=complex)
    initial_state[:2] = input_amplitudes
    frequencies = np.arange(4)
    result_labels = np.arange(4)
    expected_gate = np.zeros(8, dtype=complex)
    expected_circuit = np.zeros(8, dtype=complex)
    for x, input_amplitude in enumerate(input_amplitudes):
        value = values[0] * x * x + values[1] * x + values[2]
        result_amplitudes = np.mean(np.exp(2j * np.pi * (value - result_labels[:, None]) * frequencies[None, :] / 4), axis=1)
        for y, result_amplitude in enumerate(result_amplitudes):
            amplitude = input_amplitude * result_amplitude
            expected_gate[x + 2 * y] = amplitude
            physical_y = y if little_endian else (y & 1) << 1 | y >> 1
            expected_circuit[x + 2 * physical_y] = amplitude
    probes = [Pauli(label).to_matrix() for label in ('IIY', 'IYI', 'YII')]
    for implementation, reference in ((bound, expected_circuit), (numeric, expected_circuit), (gate, expected_gate)):
        actual = Statevector(initial_state).evolve(implementation).data
        np.testing.assert_allclose(np.vdot(actual, actual), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(reference, reference.conj()), rtol=1e-06, atol=1e-07)
        for probe in probes:
            np.testing.assert_allclose(np.vdot(actual, probe @ actual), np.vdot(reference, probe @ reference), rtol=1e-06, atol=1e-07)

@pytest.mark.filterwarnings('ignore::DeprecationWarning')
@pytest.mark.parametrize('quadratic,linear,offset', [pytest.param([[1, 1], [2, -1]], [0, 1], -1, id='nonlinear-asymmetric'), pytest.param([[2, 2], [-2, -1]], [-2, 1], 0, id='all-contributions-cancel'), pytest.param([[0, 3], [-3, 0]], [0, -1], 1, id='cross-terms-cancel')])
def test_qsc_noobs_r2_one_result_qubit_full_unitary_and_pauli_transfer_s3_4(quadratic, linear, offset):
    q_matrix = np.asarray(quadratic, dtype=int)
    l_vector = np.asarray(linear, dtype=int)
    reference = np.zeros((8, 8), dtype=complex)
    for x in range(4):
        bits = np.array([x & 1, x >> 1 & 1])
        value = int(bits @ q_matrix @ bits + l_vector @ bits + offset)
        for initial_result in range(2):
            final_result = (initial_result + value) % 2
            reference[x + 4 * final_result, x + 4 * initial_result] = 1
    probes = [Pauli(label).to_matrix() for label in ('IIY', 'IYI', 'YII', 'IZY', 'ZXY', 'YYY')]
    reference_transfer = np.array([[np.trace(reference.conj().T @ p @ reference @ q).real / 8 for q in probes] for p in probes])
    implementations = (QuadraticForm(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset), QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset))
    actual_unitaries = []
    for implementation in implementations:
        actual = Operator(implementation).data
        actual_unitaries.append(actual)
        np.testing.assert_allclose(actual.conj().T @ actual, np.eye(8), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 8, 1.0, rtol=1e-06, atol=1e-07)
        actual_transfer = np.array([[np.trace(actual.conj().T @ p @ actual @ q).real / 8 for q in probes] for p in probes])
        np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.trace(actual_unitaries[0].conj().T @ actual_unitaries[1])) / 8, 1.0, rtol=1e-06, atol=1e-07)

@pytest.mark.filterwarnings('ignore::DeprecationWarning')
@pytest.mark.parametrize('factory', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('quadratic,linear', [([[1]], [1, 0]), ([[1, 0], [0, 1]], [1])])
def test_qsc_noobs_r2_mismatched_coefficient_dimensions_fail_before_inference_s3_5(factory, quadratic, linear):
    with pytest.raises(ValueError) as exc_info:
        factory(quadratic=quadratic, linear=linear)
    assert str(exc_info.value) == 'Mismatching sizes of quadratic and linear.'

# === Segment 4 ===
import pytest
from qiskit.circuit import CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_qsc_noobs_r2_gate_rejects_nested_nonnumeric_parameter_s4_1():
    gate = QuadraticFormGate(num_result_qubits=1, linear=[1])
    with pytest.raises(CircuitError, match="Invalid parameter type <class 'list'> for QuadraticFormGate"):
        gate.validate_parameter([['bad']])
