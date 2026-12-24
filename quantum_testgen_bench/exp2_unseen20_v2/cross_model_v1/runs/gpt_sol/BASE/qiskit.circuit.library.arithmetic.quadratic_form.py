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
