# === Segment 0 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

@pytest.mark.parametrize('value', [0, -7, 4, 0.125, -2.5])
def test_validate_parameter_accepts_real_scalars_s0_1(value):
    gate = QuadraticFormGate(num_result_qubits=1)
    validated = gate.validate_parameter(value)
    assert validated == value
    assert type(validated) is type(value)

@pytest.mark.parametrize('value', [[], (), [1, -2, 0.5], (1.25, 0, -3), np.array([1.5, -2.0]), [[1, 2], [-3, 0.5]], ((1, 0), (0, -2)), np.array([[1.0, -2.0], [0.0, 3.0]]), [[], []]])
def test_validate_parameter_preserves_valid_sequences_s0_2(value):
    gate = QuadraticFormGate(num_result_qubits=1)
    validated = gate.validate_parameter(value)
    assert validated is value

@pytest.mark.parametrize('value', [[[object()]], [[1, 2], [3, object()]], np.array([[object()]], dtype=object), ((1, 2), (None, 3))])
def test_validate_parameter_rejects_invalid_nested_coefficients_s0_3(value):
    gate = QuadraticFormGate(num_result_qubits=1)
    with pytest.raises(CircuitError, match='Invalid parameter type.*QuadraticFormGate'):
        gate.validate_parameter(value)

@pytest.mark.parametrize('value', [object(), {'coefficient': 1}, {1, 2}])
def test_validate_parameter_delegates_unsupported_types_to_gate_s0_4(value):
    gate = QuadraticFormGate(num_result_qubits=1)
    with pytest.raises(CircuitError):
        gate.validate_parameter(value)

@pytest.mark.parametrize('quadratic,linear,offset', [([], [], 3), ([], [], -3), ([[3]], [0], 0), ([[-3]], [0], 0), ([[0]], [3], 0), ([[0]], [-3], 0)])
def test_required_result_qubits_accounts_for_signed_bounds_s0_5(quadratic, linear, offset):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit_width = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    gate_width = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert circuit_width == 3
    assert gate_width == 3

@pytest.mark.parametrize('num_result_qubits,quadratic,linear,offset', [(1, None, None, None), (2, None, None, -1), (2, None, [1], 1), (2, [[2]], None, 0), (2, [[1]], [-1], 0), (2, [[-1]], [2], -2), (1, [[0, 1], [2, 0]], [0, 1], -1), (1, [[1, 1], [-1, 0]], [-1, 0], 0), (1, [[1, 0], [0, -1]], None, 0), (1, None, [1, -1], 0), (1, [[0, 0], [0, 0]], [0, 0], 0)])
def test_quadratic_form_gate_computes_polynomial_on_complex_superpositions_s0_6(num_result_qubits, quadratic, linear, offset):
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    num_input_qubits = int(gate.num_input_qubits)
    assert gate.num_qubits == num_input_qubits + num_result_qubits
    assert gate.num_qubits <= 3
    rng = np.random.default_rng(42)
    input_dimension = 1 << num_input_qubits
    amplitudes = rng.normal(size=input_dimension) + 1j * rng.normal(size=input_dimension)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(1 << gate.num_qubits, dtype=complex)
    initial[:input_dimension] = amplitudes
    expected = np.zeros_like(initial)
    modulus = 1 << num_result_qubits
    for x in range(input_dimension):
        bits = [x >> j & 1 for j in range(num_input_qubits)]
        value = 0 if offset is None else offset
        if linear is not None:
            value += sum((coefficient * bit for coefficient, bit in zip(linear, bits)))
        if quadratic is not None:
            value += sum((quadratic[i][j] * bits[i] * bits[j] for i in range(num_input_qubits) for j in range(num_input_qubits)))
        result = int(value) % modulus
        expected[x + (result << num_input_qubits)] = amplitudes[x]
    definition = gate.definition
    assert definition.num_qubits == gate.num_qubits
    actual = Statevector(initial).evolve(definition)
    np.testing.assert_allclose(actual.data, expected, atol=1e-12, rtol=0)
    assert np.vdot(actual.data, actual.data).real == pytest.approx(1, abs=1e-12)
    restored = actual.evolve(definition.inverse())
    np.testing.assert_allclose(restored.data, initial, atol=1e-12, rtol=0)

@pytest.mark.parametrize('quadratic,linear', [([[1]], [1, 2]), ([[1, 0], [0, 1]], [1])])
def test_quadratic_form_gate_rejects_mismatched_coefficient_sizes_s0_7(quadratic, linear):
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear)

def test_quadratic_form_gate_infers_result_width_and_retains_coefficients_s0_8():
    quadratic = [[0]]
    linear = [0]
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=3, label='constant')
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 4
    assert gate.quadratic is quadratic
    assert gate.linear is linear
    assert gate.offset == 3
    assert gate.label == 'constant'
    assert gate.name == 'QuadraticForm'

# === Segment 1 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

@pytest.mark.parametrize('little_endian', [True, False])
@pytest.mark.parametrize('quadratic,linear,offset,num_result_qubits', [([[0.375]], [-1.125], 0.3125, 2), ([[1.0, 0.375], [-0.125, -0.5]], [0.25, -0.75], -0.1875, 1)])
def test_qsc_r1_legacy_inverse_qft_complex_interference_s1_1(little_endian, quadratic, linear, offset, num_result_qubits):
    n = len(linear)
    result_dim = 2 ** num_result_qubits
    input_dim = 2 ** n
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=input_dim) + 1j * rng.normal(size=input_dim)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(input_dim * result_dim, dtype=complex)
    initial[:input_dim] = amplitudes
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)
    expected = np.zeros_like(initial)
    frequencies = np.arange(result_dim)
    for x in range(input_dim):
        bits = np.array([x >> j & 1 for j in range(n)])
        value = bits @ np.asarray(quadratic) @ bits + np.dot(linear, bits) + offset
        for y in range(result_dim):
            physical_y = y
            if not little_endian:
                physical_y = int(f'{y:0{num_result_qubits}b}'[::-1], 2)
            expected[x + input_dim * physical_y] = amplitudes[x] * np.mean(np.exp(2j * np.pi * frequencies * (value - y) / result_dim))
    actual = Statevector(initial).evolve(circuit).data
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
    y = np.array([[0, -1j], [1j, 0]])
    observable = np.kron(np.eye(len(actual) // 2), y)
    expected_y = np.vdot(expected, observable @ expected).real
    assert abs(expected_y) > 0.0001
    np.testing.assert_allclose(np.vdot(actual, observable @ actual).real, expected_y, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('implementation', [QuadraticForm, QuadraticFormGate])
def test_qsc_r1_integer_signed_modular_encoding_s1_2(implementation):
    quadratic = [[-1, 2], [-1, 1]]
    linear = [1, -1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        operation = implementation(1, quadratic, linear, -1)
    values = [-1, -1, -1, 0]
    for x, value in enumerate(values):
        initial = np.zeros(8, dtype=complex)
        initial[x] = 1
        actual = Statevector(initial).evolve(operation).data
        expected_probabilities = np.zeros(8)
        expected_probabilities[x + 4 * (value % 2)] = 1
        np.testing.assert_allclose(np.abs(actual) ** 2, expected_probabilities, atol=1e-07, rtol=1e-06)

@pytest.mark.parametrize('implementation', [QuadraticForm, QuadraticFormGate])
def test_qsc_r1_mismatched_coefficient_sizes_rejected_s1_3(implementation):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            implementation(1, quadratic=[[1]], linear=[1, 2])

@pytest.mark.parametrize('location', ['quadratic', 'linear', 'offset'])
def test_qsc_r1_legacy_symbolic_parameters_require_explicit_width_s1_4(location):
    theta = Parameter('theta')
    kwargs = {'quadratic': [[0.375]], 'linear': [-0.25], 'offset': 0.125}
    kwargs[location] = {'quadratic': [[theta]], 'linear': [theta], 'offset': theta}[location]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(**kwargs)
        symbolic = QuadraticForm(2, **kwargs)
        numeric_kwargs = dict(kwargs)
        numeric_kwargs[location] = {'quadratic': [[0.4375]], 'linear': [0.4375], 'offset': 0.4375}[location]
        numeric = QuadraticForm(2, **numeric_kwargs)
    bound = symbolic.assign_parameters({theta: 0.4375})
    assert not bound.parameters
    actual = Operator(bound).data
    reference = Operator(numeric).data
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 8, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_validate_parameter_preserves_supported_values_and_rejects_bad_rows_s1_5():
    gate = QuadraticFormGate(1, linear=[1])
    theta = Parameter('theta')
    supported = [0, -0.375, np.int64(2), np.float64(0.625), theta, [1, -0.25, theta], [[1, theta], [np.float64(0.5), -2]], np.array([[0.25, -0.5], [0.75, 1.0]]), []]
    for value in supported:
        assert gate.validate_parameter(value) is value
    for value in ([[object()]], [[1, 2], [3, object()]]):
        with pytest.raises(CircuitError, match='Invalid parameter type'):
            gate.validate_parameter(value)
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

# === Segment 2 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

@pytest.mark.parametrize('quadratic,linear,offset,m', [([[0.375]], [-1.125], 0.3125, 2), ([[0.5, 0.75], [-0.25, -0.375]], [0.125, -0.625], 0.1875, 1), ([], [0.375], -0.25, 2), ([[0.625]], [], 0.125, 2), ([], [], 0.375, 2), ([], [], 0.0, 2)])
def test_qsc_r1_gate_full_fourier_oracle_s2_1(quadratic, linear, offset, m):
    if len(quadratic) != len(linear):
        with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
            QuadraticFormGate(m, quadratic, linear, offset)
        return
    gate = QuadraticFormGate(m, quadratic, linear, offset)
    n = max(1, len(quadratic), len(linear))
    input_dim, result_dim = (2 ** n, 2 ** m)
    dimension = input_dim * result_dim
    k = np.arange(result_dim)
    fourier = np.exp(2j * np.pi * np.outer(k, k) / result_dim) / np.sqrt(result_dim)
    expected = np.zeros((dimension, dimension), dtype=complex)
    for x in range(input_dim):
        bits = np.array([x >> j & 1 for j in range(n)])
        value = offset
        if len(quadratic):
            value += bits @ np.asarray(quadratic) @ bits
        if len(linear):
            value += np.dot(linear, bits)
        diagonal = np.diag(np.exp(2j * np.pi * value * k / result_dim))
        block = fourier.conj().T @ diagonal @ fourier
        indices = x + input_dim * k
        expected[np.ix_(indices, indices)] = block
    actual = Operator(gate).data
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    y = np.array([[0, -1j], [1j, 0]])
    x_pauli = np.array([[0, 1], [1, 0]])
    p = np.kron(np.eye(dimension // 2), y)
    q = np.kron(x_pauli, np.eye(dimension // 2))
    np.testing.assert_allclose(actual.conj().T @ p @ actual, expected.conj().T @ p @ expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(actual.conj().T @ p @ actual @ q).real / dimension, np.trace(expected.conj().T @ p @ expected @ q).real / dimension, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(43)
    psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    psi /= np.linalg.norm(psi)
    recovered = Statevector(psi).evolve(gate).evolve(gate.inverse()).data
    np.testing.assert_allclose(np.outer(recovered, recovered.conj()), np.outer(psi, psi.conj()), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(recovered, p @ recovered).real, np.vdot(psi, p @ psi).real, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('quadratic,linear,offset,expected', [([], [], 0, 1), ([], [], 1, 2), ([], [], -1, 1), ([[1]], [1], 1, 3), ([[-2]], [-1], -1, 3), ([[0, 2], [-3, 0]], [1, -1], -2, 4), ([], [0.25], 0.125, 2)])
def test_qsc_r1_required_result_qubits_s2_2(quadratic, linear, offset, expected):
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == expected
        if len(quadratic) != len(linear):
            with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
                QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
            with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
                QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
            return
        legacy = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n = max(1, len(quadratic), len(linear))
    assert gate.num_result_qubits == expected
    assert gate.num_qubits == legacy.num_qubits == n + expected

# === Segment 3 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
from qiskit.quantum_info import Statevector

@pytest.mark.parametrize('kwargs, expected_input_qubits, expected_result_qubits', [({}, 1, 1), ({'linear': [-1]}, 1, 1), ({'linear': [1]}, 1, 2), ({'quadratic': [[-1]]}, 1, 1), ({'quadratic': [[1]]}, 1, 2), ({'offset': -1}, 1, 1), ({'offset': 1}, 1, 2), ({'quadratic': [[0, -1], [0, 0]]}, 2, 1), ({'linear': [-1, 0]}, 2, 1), ({'quadratic': None, 'linear': None, 'offset': None}, 1, 1), ({'quadratic': [], 'linear': [], 'offset': None, 'num_result_qubits': 2}, 1, 2)])
@pytest.mark.parametrize('little_endian', [True, False])
def test_qsc_r2_defaults_and_inferred_width_encode_polynomial_s3_1(kwargs, expected_input_qubits, expected_result_qubits, little_endian):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(**kwargs, little_endian=little_endian)
    n = expected_input_qubits
    m = expected_result_qubits
    assert circuit.num_qubits == n + m
    assert [register.size for register in circuit.qregs] == [n, m]
    assert circuit.num_clbits == 0
    quadratic = kwargs.get('quadratic')
    linear = kwargs.get('linear')
    offset = kwargs.get('offset')
    offset = 0 if offset is None else offset
    amplitudes = np.arange(1, 2 ** n + 1, dtype=float) * np.exp(1j * np.array([0.0, 0.37, 0.73, 1.19])[:2 ** n])
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(2 ** (n + m), dtype=complex)
    initial[:2 ** n] = amplitudes
    expected = np.zeros_like(initial)
    for x in range(2 ** n):
        bits = [x >> j & 1 for j in range(n)]
        value = offset
        if linear is not None:
            value += sum((coefficient * bits[j] for j, coefficient in enumerate(linear)))
        if quadratic is not None:
            value += sum((coefficient * bits[j] * bits[k] for j, row in enumerate(quadratic) for k, coefficient in enumerate(row)))
        encoded = int(value) % 2 ** m
        if not little_endian:
            encoded = int(format(encoded, f'0{m}b')[::-1], 2)
        expected[x | encoded << n] = amplitudes[x]
        basis = np.zeros_like(initial)
        basis[x] = 1.0
        probabilities = Statevector(basis).evolve(circuit).probabilities()
        expected_probabilities = np.zeros_like(probabilities)
        expected_probabilities[x | encoded << n] = 1.0
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    actual = Statevector(initial).evolve(circuit).data
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(actual, actual), 1.0, atol=1e-12)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    observable = np.kron(np.eye(2 ** (n + m - 1)), y)
    np.testing.assert_allclose(np.vdot(actual, observable @ actual), np.vdot(expected, observable @ expected), rtol=1e-06, atol=1e-07)
    recovered = Statevector(actual).evolve(circuit.inverse()).data
    np.testing.assert_allclose(np.outer(recovered, recovered.conj()), np.outer(initial, initial.conj()), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('parameter_location', ['quadratic', 'linear', 'offset'])
def test_qsc_r2_inferred_width_rejects_each_parameterized_component_s3_2(parameter_location):
    theta = Parameter('theta')
    kwargs = {'quadratic': [[theta]] if parameter_location == 'quadratic' else [[0]], 'linear': [theta] if parameter_location == 'linear' else [0], 'offset': theta if parameter_location == 'offset' else 0}
    message = 'If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError) as exc_info:
            QuadraticForm(**kwargs)
    assert str(exc_info.value) == message

@pytest.mark.parametrize('parameter_location', ['quadratic', 'linear', 'offset'])
def test_qsc_r2_explicit_width_accepts_and_binds_parameterized_components_s3_3(parameter_location):
    theta = Parameter('theta')
    kwargs = {'quadratic': [[theta]] if parameter_location == 'quadratic' else None, 'linear': [theta] if parameter_location == 'linear' else None, 'offset': theta if parameter_location == 'offset' else None}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=2, **kwargs)
    assert circuit.num_qubits == 3
    assert circuit.parameters == {theta}
    bound = circuit.assign_parameters({theta: -1})
    assert len(bound.parameters) == 0
    amplitudes = np.array([0.6, 0.8 * np.exp(0.73j)])
    initial = np.zeros(8, dtype=complex)
    initial[:2] = amplitudes
    expected = np.zeros(8, dtype=complex)
    for x in range(2):
        value = -1 if parameter_location == 'offset' else -x
        expected[x | value % 4 << 1] = amplitudes[x]
    actual = Statevector(initial).evolve(bound).data
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
