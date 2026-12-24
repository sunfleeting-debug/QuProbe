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
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _quadratic_value(x, quadratic, linear, offset):
    """Evaluate the binary quadratic form represented by the gate."""
    value = offset
    for j, bit in enumerate(x):
        value += linear[j] * bit
        value += quadratic[j][j] * bit
    for j in range(len(x)):
        for k in range(j + 1, len(x)):
            value += (quadratic[j][k] + quadratic[k][j]) * x[j] * x[k]
    return value

def test_qsc_noobs_r1_required_result_qubits_matches_signed_bounds_s3_1():
    quadratic = [[-1.25, 0.4], [0.7, 1.1]]
    linear = [-0.35, 0.6]
    offset = -0.2
    negative_sum = sum((v for row in quadratic for v in row if v < 0))
    negative_sum += sum((v for v in linear if v < 0)) + min(offset, 0)
    positive_sum = sum((v for row in quadratic for v in row if v > 0))
    positive_sum += sum((v for v in linear if v > 0)) + max(offset, 0)
    expected = 1 + max(math.ceil(math.log2(max(-negative_sum, 1))), math.ceil(math.log2(positive_sum + 1)))
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == expected

def test_qsc_noobs_r1_gate_parameter_validation_and_rejection_contract_s3_2():
    gate = QuadraticFormGate(2, [[0.0]], [0.0], 0.0)
    integer = np.int64(3)
    assert gate.validate_parameter(integer) is integer
    valid_vector = [1, np.float64(2.5)]
    assert gate.validate_parameter(valid_vector) is valid_vector
    valid_matrix = [[1, 2.5], [np.float64(0.25), 0]]
    assert gate.validate_parameter(valid_matrix) is valid_matrix
    with pytest.raises(CircuitError, match="Invalid parameter type <class 'list'> for QuadraticFormGate"):
        gate.validate_parameter([[1, object()]])

def test_qsc_noobs_r1_mismatched_quadratic_and_linear_dimensions_are_rejected_s3_3():
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticFormGate(3, [[1.0], [0.0]], [1.0], 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
            QuadraticForm(3, [[1.0], [0.0]], [1.0], 0.0)

# === Segment 4 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_qsc_noobs_r2_parameterized_quadratic_requires_explicit_result_width_s4_1():
    parameter = Parameter('a')
    quadratic = [[parameter]]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized'):
            QuadraticForm(quadratic=quadratic, num_result_qubits=None)

def test_qsc_noobs_r2_infers_result_qubits_from_signed_quadratic_form_bounds_s4_2():
    quadratic = [[1.0, -2.0], [3.0, 4.0]]
    linear = [2.0, -1.0]
    offset = 0.5
    expected_min_qubits = int(np.ceil(np.log2(max(3.0, 1.0))))
    expected_max_qubits = int(np.ceil(np.log2(10.5 + 1.0)))
    expected_result_qubits = 1 + max(expected_min_qubits, expected_max_qubits)
    assert expected_result_qubits == 5
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=None)
    assert circuit.num_qubits == 2 + expected_result_qubits
    assert [len(register) for register in circuit.qregs] == [2, expected_result_qubits]
    assert circuit.size() == 1
    assert circuit.data[0].operation.name == 'Q(x)'

# === Segment 5 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
from qiskit.quantum_info import Operator

def test_qsc_noobs_r2_empty_linear_defaults_to_zero_for_quadratic_only_form_s5_1():
    quadratic = [[0.0, 1.25], [1.25, 0.0]]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        quadratic_only = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=None, offset=0.0)
        explicit_zero_linear = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=[0.0, 0.0], offset=0.0)
    assert quadratic_only.num_qubits == 5
    assert [len(register) for register in quadratic_only.qregs] == [2, 3]
    assert quadratic_only.data[0].operation.name == 'Q(x)'
    decomposed = quadratic_only.decompose(reps=3)
    reference = explicit_zero_linear.decompose(reps=3)
    assert decomposed.num_qubits == reference.num_qubits == 5
    unitary = Operator(decomposed).data
    unitary_ref = Operator(reference).data
    dim = unitary.shape[0]
    np.testing.assert_allclose(abs(np.trace(unitary_ref.conj().T @ unitary)) / dim, 1.0, rtol=1e-06, atol=1e-07)
    identity = np.eye(dim, dtype=complex)
    for qubit in range(5):
        z = np.array([[1, 0], [0, -1]], dtype=complex)
        factors = [z if index == qubit else np.eye(2, dtype=complex) for index in reversed(range(5))]
        pauli_z = factors[0]
        for factor in factors[1:]:
            pauli_z = np.kron(pauli_z, factor)
        actual_transfer = np.real(np.trace(unitary.conj().T @ pauli_z @ unitary @ pauli_z)) / dim
        reference_transfer = np.real(np.trace(unitary_ref.conj().T @ pauli_z @ unitary_ref @ pauli_z)) / dim
        np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(unitary.conj().T @ unitary, identity, rtol=1e-06, atol=1e-07)
