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
from qiskit.quantum_info import Operator, Pauli, Statevector

@pytest.mark.parametrize('little_endian', [True, False])
def test_qsc_r1_legacy_inverse_qft_fractional_complex_superposition_s1_1(little_endian):
    quadratic = [[0.375]]
    linear = [-0.125]
    offset = 0.375
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(2, quadratic, linear, offset, little_endian=little_endian)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    initial = np.zeros(8, dtype=complex)
    initial[:2] = psi
    actual = Statevector(initial).evolve(circuit).data
    expected = np.zeros(8, dtype=complex)
    frequencies = np.arange(4)
    for x in range(2):
        value = offset + (quadratic[0][0] + linear[0]) * x
        for result in range(4):
            physical_result = result if little_endian else (result & 1) << 1 | result >> 1
            expected[x + 2 * physical_result] = psi[x] * np.mean(np.exp(2j * np.pi * frequencies * (value - result) / 4))
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-07, atol=1e-09)
    observable = Pauli('IIY').to_matrix()
    expected_y = np.vdot(expected, observable @ expected)
    assert abs(expected_y.real) > 0.1
    np.testing.assert_allclose(np.vdot(actual, observable @ actual), expected_y, atol=1e-09)
    assert np.linalg.norm(actual.imag) > 0.1

@pytest.mark.parametrize('quadratic,linear,offset,expected', [([], [], 0, 1), ([], [], -1, 1), ([], [], -2, 2), ([], [], 1, 2), ([], [], 3, 3), ([], [], 4, 4), ([[-2, 1], [3, -1]], [-2, 1], -1, 4), ([[0.25]], [-0.5], 0.25, 2)])
def test_qsc_r1_required_result_qubits_signed_bounds_s1_2(quadratic, linear, offset, expected):
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == expected

def test_qsc_r1_automatic_width_and_default_identity_semantics_s1_3():
    gate = QuadraticFormGate(linear=[1], label='signed increment')
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 3
    assert gate.label == 'signed increment'
    for x in (0, 1):
        initial = np.zeros(8, dtype=complex)
        initial[x] = 1
        actual = Statevector(initial).evolve(gate).probabilities()
        expected = np.zeros(8)
        expected[x + 2 * x] = 1
        np.testing.assert_allclose(actual, expected, atol=1e-09)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        legacy = QuadraticForm()
    default_gate = QuadraticFormGate()
    assert legacy.num_qubits == default_gate.num_qubits == 2
    for operation in (legacy, default_gate):
        unitary = Operator(operation).data
        np.testing.assert_allclose(abs(np.trace(unitary)) / 4, 1, atol=1e-09)

@pytest.mark.parametrize('constructor', [QuadraticForm, QuadraticFormGate])
def test_qsc_r1_mismatched_coefficient_lengths_raise_s1_4(constructor):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            constructor(1, quadratic=[[1, 0], [0, 1]], linear=[1])

@pytest.mark.parametrize('location', ['quadratic', 'linear', 'offset'])
def test_qsc_r1_legacy_symbolic_width_contract_and_binding_s1_5(location):
    theta = Parameter('theta')
    kwargs = {'quadratic': {'quadratic': [[theta]], 'linear': [0.125], 'offset': 0.25}, 'linear': {'quadratic': [[0.125]], 'linear': [theta], 'offset': 0.25}, 'offset': {'quadratic': [[0.125]], 'linear': [0.25], 'offset': theta}}[location]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(**kwargs)
        parameterized = QuadraticForm(2, **kwargs)
        bound = parameterized.assign_parameters({theta: 0.375})
        numeric_kwargs = {key: [[0.375]] if key == location == 'quadratic' else [0.375] if key == location == 'linear' else 0.375 if key == location == 'offset' else value for key, value in kwargs.items()}
        numeric = QuadraticForm(2, **numeric_kwargs)
    assert not bound.parameters
    actual = Operator(bound).data
    expected = Operator(numeric).data
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 8, 1, atol=1e-09)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
from qiskit.quantum_info import Operator, Pauli, Statevector

@pytest.mark.parametrize('quadratic,linear,offset,num_result', [([[0.375]], [-0.125], 0.375, 2), ([[0.25, 0.375], [-0.125, -0.5]], [0.125, 0.25], -0.375, 1), ([], [0.625], 0.0, 2), ([[0.625]], [], -0.25, 2), ([], [], 0.375, 2), ([[0.0, 0.25], [-0.25, 0.0]], [0.0, 0.0], 0.0, 1)])
def test_qsc_r1_gate_full_fourier_arithmetic_oracle_s2_1(quadratic, linear, offset, num_result):
    gate_quadratic = quadratic
    gate_linear = linear
    if len(quadratic) != len(linear):
        with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear\\.'):
            QuadraticFormGate(num_result, quadratic, linear, offset)
        gate_quadratic = quadratic if quadratic else None
        gate_linear = linear if linear else None
    gate = QuadraticFormGate(num_result, gate_quadratic, gate_linear, offset)
    num_input = max(1, len(quadratic), len(linear))
    input_dimension = 2 ** num_input
    result_dimension = 2 ** num_result
    dimension = input_dimension * result_dimension
    assert gate.num_qubits == num_input + num_result
    expected = np.zeros((dimension, dimension), dtype=complex)
    frequencies = np.arange(result_dimension)
    for x in range(input_dimension):
        bits = np.array([x >> j & 1 for j in range(num_input)])
        value = offset
        if quadratic:
            value += bits @ np.asarray(quadratic) @ bits
        if linear:
            value += np.asarray(linear) @ bits
        for source in range(result_dimension):
            for target in range(result_dimension):
                expected[x + input_dimension * target, x + input_dimension * source] = np.mean(np.exp(2j * np.pi * frequencies * (value + source - target) / result_dimension))
    actual = Operator(gate).data
    assert actual.shape == (dimension, dimension)
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    labels = ['I' * (gate.num_qubits - 1) + 'Y', 'X' + 'I' * (gate.num_qubits - 1)]
    for p_label in labels:
        for q_label in labels:
            p = Pauli(p_label).to_matrix()
            q = Pauli(q_label).to_matrix()
            np.testing.assert_allclose(np.real(np.trace(actual.conj().T @ p @ actual @ q)) / dimension, np.real(np.trace(expected.conj().T @ p @ expected @ q)) / dimension, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    psi /= np.linalg.norm(psi)
    evolved = Statevector(psi).evolve(gate)
    reference = expected @ psi
    recovered = evolved.evolve(gate.inverse()).data
    y_observables = [Pauli('I' * (gate.num_qubits - 1) + 'Y').to_matrix(), Pauli('Y' + 'I' * (gate.num_qubits - 1)).to_matrix()]
    for vector, reference_vector in ((evolved.data, reference), (recovered, psi)):
        np.testing.assert_allclose(np.outer(vector, vector.conj()), np.outer(reference_vector, reference_vector.conj()), rtol=1e-06, atol=1e-07)
        for observable in y_observables:
            np.testing.assert_allclose(np.real(np.vdot(vector, observable @ vector)), np.real(np.vdot(reference_vector, observable @ reference_vector)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_validate_parameter_supported_and_invalid_values_s2_2():
    gate = QuadraticFormGate(1)
    theta = Parameter('theta')
    valid = [0, -0.375, np.int64(2), np.float64(0.625), theta, [0.25, theta], (np.int64(1), -0.5), [[0.25, theta], [-0.5, 1]], np.array([[0.25, -0.5], [0.75, 1.0]]), []]
    for value in valid:
        result = gate.validate_parameter(value)
        if isinstance(value, (list, tuple, np.ndarray, Parameter)):
            assert result is value
        else:
            assert result == value
    for value in ([[object()]], object(), {'invalid': 1}):
        with pytest.raises(CircuitError, match='Invalid param(?:eter)? type'):
            gate.validate_parameter(value)

# === Segment 3 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

@pytest.mark.parametrize('quadratic,linear,offset', [([[0.25, 0.75], [-0.25, -0.5]], [0.125, -0.375], 0.2), ([[0.0, 0.75], [-0.75, 0.0]], [0.375, -0.125], -0.3), ([[0.0, -1.25], [0.25, 0.0]], [0.0, 0.0], 0.0)], ids=['fractional-asymmetric', 'off-diagonal-cancellation', 'negative-interaction'])
def test_qsc_r2_quadratic_interactions_match_independent_unitary_s3_1(quadratic, linear, offset):
    """Exercise both off-diagonal branches on at most three qubits."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset)
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset)
    assert circuit.num_qubits == gate.num_qubits == 3
    reference = np.zeros((8, 8), dtype=complex)
    matrix = np.asarray(quadratic, dtype=float)
    vector = np.asarray(linear, dtype=float)
    for x in range(4):
        bits = np.array([x >> j & 1 for j in range(2)])
        value = bits @ matrix @ bits + vector @ bits + offset
        phase = np.exp(1j * np.pi * value)
        same = (1.0 + phase) / 2.0
        flipped = (1.0 - phase) / 2.0
        indices = [x, x + 4]
        reference[np.ix_(indices, indices)] = [[same, flipped], [flipped, same]]
    rng = np.random.default_rng(42)
    initial = rng.normal(size=8) + 1j * rng.normal(size=8)
    initial /= np.linalg.norm(initial)
    expected = reference @ initial
    expected_projector = np.outer(expected, expected.conj())
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.diag([1.0, -1.0])
    observables = [np.kron(pauli_y, np.eye(4)), np.kron(identity, np.kron(identity, pauli_y)), np.kron(pauli_x, np.kron(pauli_y, pauli_z))]
    for implementation in (circuit, gate):
        actual_unitary = Operator(implementation).data
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual_unitary)) / 8, 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(actual_unitary.conj().T @ actual_unitary, np.eye(8), rtol=1e-06, atol=1e-07)
        actual = Statevector(initial).evolve(implementation).data
        np.testing.assert_allclose(np.outer(actual, actual.conj()), expected_projector, rtol=1e-06, atol=1e-07)
        for observable in observables:
            np.testing.assert_allclose(actual_unitary.conj().T @ observable @ actual_unitary, reference.conj().T @ observable @ reference, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.vdot(actual, observable @ actual), np.vdot(expected, observable @ expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('little_endian', [True, False])
@pytest.mark.parametrize('quadratic,linear,offset,expected_result_qubits', [(None, None, None, 1), ([[-1]], None, None, 1), (None, [-1], None, 1), (None, None, -1, 1), ([[1]], None, None, 2), (None, [1], None, 2), (None, None, 1, 2)], ids=['defaults', 'negative-quadratic', 'negative-linear', 'negative-offset', 'positive-quadratic', 'positive-linear', 'positive-offset'])
def test_qsc_r2_inferred_width_and_endianness_have_exact_arithmetic_action_s3_2(quadratic, linear, offset, expected_result_qubits, little_endian):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)
    assert len(circuit.qregs) == 2
    assert len(circuit.qregs[0]) == 1
    assert len(circuit.qregs[1]) == expected_result_qubits
    assert circuit.num_qubits == 1 + expected_result_qubits
    amplitudes = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dimension = 2 ** circuit.num_qubits
    initial = np.zeros(dimension, dtype=complex)
    initial[:2] = amplitudes
    expected = np.zeros(dimension, dtype=complex)
    modulus = 2 ** expected_result_qubits
    for x in (0, 1):
        value = (quadratic[0][0] * x * x if quadratic is not None else 0) + (linear[0] * x if linear is not None else 0) + (offset if offset is not None else 0)
        result = int(value) % modulus
        if not little_endian:
            result = int(format(result, f'0{expected_result_qubits}b')[::-1], 2)
        expected[x + 2 * result] = amplitudes[x]
    actual = Statevector(initial).evolve(circuit).data
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(actual) ** 2, np.abs(expected) ** 2, rtol=1e-06, atol=1e-07)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    input_y = np.kron(np.eye(modulus), pauli_y)
    np.testing.assert_allclose(np.vdot(actual, input_y @ actual), np.vdot(expected, input_y @ expected), rtol=1e-06, atol=1e-07)
    if little_endian:
        gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
        assert gate.num_result_qubits == expected_result_qubits
        gate_state = Statevector(initial).evolve(gate).data
        np.testing.assert_allclose(np.outer(gate_state, gate_state.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('parameter_location', ['quadratic', 'linear', 'offset'])
def test_qsc_r2_inferred_width_rejects_each_symbolic_coefficient_location_s3_3(parameter_location):
    theta = Parameter('theta')
    kwargs = {'quadratic': [[0]], 'linear': [0], 'offset': 0}
    if parameter_location == 'quadratic':
        kwargs['quadratic'] = [[theta + 0.25]]
    elif parameter_location == 'linear':
        kwargs['linear'] = [theta + 0.25]
    else:
        kwargs['offset'] = theta + 0.25
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized\\.'):
            QuadraticForm(**kwargs)

@pytest.mark.parametrize('parameter_location', ['quadratic', 'linear', 'offset'])
def test_qsc_r2_explicit_width_accepts_and_correctly_binds_symbolic_coefficients_s3_4(parameter_location):
    theta = Parameter('theta')
    quadratic = [[0.125, 0.75], [-0.25, -0.375]]
    linear = [-0.25, 0.125]
    offset = 0.2
    if parameter_location == 'quadratic':
        quadratic[0][1] = theta + 0.125
    elif parameter_location == 'linear':
        linear[1] = theta + 0.125
    else:
        offset = theta + 0.125
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset)
    assert set(circuit.parameters) == {theta}
    bound = circuit.assign_parameters({theta: 0.37}, inplace=False)
    assert len(bound.parameters) == 0
    assert set(circuit.parameters) == {theta}
    assert bound.num_qubits == 3
    numeric_quadratic = np.array([[0.125, 0.75], [-0.25, -0.375]], dtype=float)
    numeric_linear = np.array([-0.25, 0.125], dtype=float)
    numeric_offset = 0.2
    if parameter_location == 'quadratic':
        numeric_quadratic[0, 1] = 0.495
    elif parameter_location == 'linear':
        numeric_linear[1] = 0.495
    else:
        numeric_offset = 0.495
    rng = np.random.default_rng(73)
    initial = rng.normal(size=8) + 1j * rng.normal(size=8)
    initial /= np.linalg.norm(initial)
    expected = np.zeros(8, dtype=complex)
    for x in range(4):
        bits = np.array([x & 1, x >> 1 & 1])
        value = bits @ numeric_quadratic @ bits + numeric_linear @ bits + numeric_offset
        phase = np.exp(1j * np.pi * value)
        same = (1 + phase) / 2
        flipped = (1 - phase) / 2
        expected[x] = same * initial[x] + flipped * initial[x + 4]
        expected[x + 4] = flipped * initial[x] + same * initial[x + 4]
    actual = Statevector(initial).evolve(bound).data
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
    result_y = np.kron(np.array([[0, -1j], [1j, 0]], dtype=complex), np.eye(4))
    np.testing.assert_allclose(np.vdot(actual, result_y @ actual), np.vdot(expected, result_y @ expected), rtol=1e-06, atol=1e-07)
    recovered = Statevector(actual).evolve(bound.inverse()).data
    np.testing.assert_allclose(np.outer(recovered, recovered.conj()), np.outer(initial, initial.conj()), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('constructor', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('num_result_qubits', [None, 1])
def test_qsc_r2_mismatched_coefficient_sizes_raise_documented_error_s3_5(constructor, num_result_qubits):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='^Mismatching sizes of quadratic and linear\\.$'):
            constructor(num_result_qubits=num_result_qubits, quadratic=[[0, 0.5], [-0.25, 0]], linear=[0.25], offset=0)
