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
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

@pytest.mark.parametrize('quadratic,linear,offset,result_qubits', [(None, None, None, 2), (None, [0.73], -0.37, 2), ([[0.41]], None, 0.29, 2), ([[0.41]], [-0.41], 0.0, 2), ([[0.2, 0.7], [-0.3, -0.4]], [0.1, -0.2], 0.37, 1), ([[0.2, 0.7], [-0.7, -0.4]], [-0.2, 0.4], 0.0, 1)])
def test_qsc_noobs_r1_gate_full_unitary_fourier_oracle_s1_1(quadratic, linear, offset, result_qubits):
    gate = QuadraticFormGate(result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    n = int(gate.num_input_qubits)
    nx, nr = (2 ** n, 2 ** result_qubits)
    dimension = nx * nr
    reference = np.zeros((dimension, dimension), dtype=complex)
    frequencies = np.arange(nr)
    for x in range(nx):
        bits = np.array([x >> j & 1 for j in range(n)])
        value = 0.0 if offset is None else offset
        if quadratic is not None:
            value += bits @ np.asarray(quadratic) @ bits
        if linear is not None:
            value += np.asarray(linear) @ bits
        for source in range(nr):
            for target in range(nr):
                reference[x + nx * target, x + nx * source] = np.mean(np.exp(2j * np.pi * frequencies * (value + source - target) / nr))
    actual = Operator(gate).data
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dimension), atol=1e-07)
    x_pauli = np.array([[0, 1], [1, 0]], dtype=complex)
    y_pauli = np.array([[0, -1j], [1j, 0]], dtype=complex)
    p = np.kron(x_pauli, np.eye(dimension // 2))
    q = np.kron(np.eye(dimension // 2), y_pauli)
    np.testing.assert_allclose(actual.conj().T @ p @ actual, reference.conj().T @ p @ reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(actual.conj().T @ p @ actual @ q).real / dimension, np.trace(reference.conj().T @ p @ reference @ q).real / dimension, atol=1e-07)

@pytest.mark.parametrize('little_endian', [True, False])
@pytest.mark.parametrize('quadratic,linear,offset,result_qubits', [(None, None, None, 2), (None, [0.73], -0.37, 2), ([[0.41]], None, 0.29, 2), ([[1]], [-2], 1, 2), ([[0.2, 0.7], [-0.3, -0.4]], [0.1, -0.2], 0.37, 1), ([[0.2, 0.7], [-0.7, -0.4]], [-0.2, 0.4], 0.0, 1)])
def test_qsc_noobs_r1_legacy_complex_input_and_result_endianness_s1_2(little_endian, quadratic, linear, offset, result_qubits):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)
    n = circuit.num_qubits - result_qubits
    nx, nr = (2 ** n, 2 ** result_qubits)
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=nx) + 1j * rng.normal(size=nx)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(nx * nr, dtype=complex)
    initial[:nx] = amplitudes
    expected = np.zeros_like(initial)
    for x in range(nx):
        bits = np.array([x >> j & 1 for j in range(n)])
        value = 0.0 if offset is None else offset
        if quadratic is not None:
            value += bits @ np.asarray(quadratic) @ bits
        if linear is not None:
            value += np.asarray(linear) @ bits
        for result in range(nr):
            encoded = result
            if not little_endian:
                encoded = int(f'{result:0{result_qubits}b}'[::-1], 2)
            expected[x + nx * encoded] = amplitudes[x] * np.mean(np.exp(2j * np.pi * np.arange(nr) * (value - result) / nr))
    actual = Statevector(initial).evolve(circuit).data
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    observable = np.kron(np.eye(nr * nx // 2), y)
    np.testing.assert_allclose(np.vdot(actual, observable @ actual), np.vdot(expected, observable @ expected), atol=1e-07)

@pytest.mark.parametrize('quadratic,linear,offset,expected', [([], [], 0, 1), ([], [], 1, 2), ([], [], -1, 1), ([], [], -2, 2), ([[1, -2], [3, -4]], [5, -6], 7, 6), ([[0.25]], [-0.5], 0.125, 2), ([[-8]], [], 0, 4), ([[7]], [], 0, 4)])
def test_qsc_noobs_r1_required_result_qubits_bounds_s1_3(quadratic, linear, offset, expected):
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == expected

@pytest.mark.parametrize('factory', [QuadraticForm, QuadraticFormGate])
@pytest.mark.parametrize('kwargs,expected_result_qubits,expected_input_qubits', [({}, 1, 1), ({'offset': -2}, 2, 1), ({'linear': [1]}, 2, 1), ({'quadratic': [[0, 0], [0, 0]]}, 1, 2)])
def test_qsc_noobs_r1_inferred_register_sizes_and_zero_input_action_s1_4(factory, kwargs, expected_result_qubits, expected_input_qubits):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        form = factory(**kwargs)
    assert form.num_qubits == expected_result_qubits + expected_input_qubits
    if isinstance(form, QuadraticFormGate):
        assert form.num_result_qubits == expected_result_qubits
        assert form.num_input_qubits == expected_input_qubits
        circuit = QuantumCircuit(form.num_qubits)
        circuit.append(form, circuit.qubits)
    else:
        circuit = form
    expected = np.zeros(2 ** form.num_qubits, dtype=complex)
    result = kwargs.get('offset', 0) % 2 ** expected_result_qubits
    expected[int(result) << expected_input_qubits] = 1
    actual = Statevector.from_int(0, 2 ** form.num_qubits).evolve(circuit).data
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), atol=1e-07)

@pytest.mark.parametrize('factory', [QuadraticForm, QuadraticFormGate])
def test_qsc_noobs_r1_mismatched_coefficient_sizes_rejected_s1_5(factory):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            factory(1, quadratic=[[1, 2], [3, 4]], linear=[1])

@pytest.mark.parametrize('location', ['quadratic', 'linear', 'offset'])
def test_qsc_noobs_r1_legacy_symbolic_coefficients_require_explicit_width_s1_6(location):
    theta = Parameter('theta')
    kwargs = {'quadratic': {'quadratic': [[theta]]}, 'linear': {'linear': [theta]}, 'offset': {'offset': theta}}[location]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(**kwargs)

def test_qsc_noobs_r1_legacy_parameter_binding_has_fractional_phase_semantics_s1_7():
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        symbolic = QuadraticForm(2, quadratic=[[theta]], linear=[-0.2 * theta], offset=0.3 * theta)
    assert symbolic.parameters == {theta}
    bound = symbolic.assign_parameters({theta: 0.73})
    assert len(bound.parameters) == 0
    initial = np.zeros(8, dtype=complex)
    initial[0] = 0.6
    initial[1] = 0.8 * np.exp(1j * np.pi / 3)
    expected = np.zeros(8, dtype=complex)
    for x in range(2):
        value = 0.73 * (x - 0.2 * x + 0.3)
        for result in range(4):
            expected[x + 2 * result] = initial[x] * np.mean(np.exp(2j * np.pi * np.arange(4) * (value - result) / 4))
    actual = Statevector(initial).evolve(bound).data
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('value', [0, -3.75, np.int64(-2), np.float64(0.37), Parameter('a'), [], [1, -0.37], (1, np.float64(0.73)), np.array([1.2, -0.4]), [[1, 0.37], [-0.73, 2]], np.array([[1.2, -0.4], [0.73, 2.1]]), [[Parameter('b'), 0.37]]])
def test_qsc_noobs_r1_validate_parameter_preserves_supported_values_s1_8(value):
    gate = QuadraticFormGate(1)
    assert gate.validate_parameter(value) is value

@pytest.mark.parametrize('value', [[[object()]], np.array([[object()]], dtype=object), object()])
def test_qsc_noobs_r1_validate_parameter_rejects_unsupported_values_s1_9(value):
    gate = QuadraticFormGate(1)
    with pytest.raises(CircuitError, match='Invalid param'):
        gate.validate_parameter(value)

def test_qsc_noobs_r1_gate_inverse_recovers_phase_rich_state_s1_10():
    gate = QuadraticFormGate(2, quadratic=[[0.41]], linear=[0.32], offset=-0.37)
    circuit = QuantumCircuit(3)
    circuit.append(gate, circuit.qubits)
    rng = np.random.default_rng(42)
    initial = rng.normal(size=8) + 1j * rng.normal(size=8)
    initial /= np.linalg.norm(initial)
    evolved = Statevector(initial).evolve(circuit)
    assert abs(np.vdot(initial, evolved.data)) < 0.99
    restored = evolved.evolve(circuit.inverse()).data
    np.testing.assert_allclose(np.outer(restored, restored.conj()), np.outer(initial, initial.conj()), rtol=1e-06, atol=1e-07)
