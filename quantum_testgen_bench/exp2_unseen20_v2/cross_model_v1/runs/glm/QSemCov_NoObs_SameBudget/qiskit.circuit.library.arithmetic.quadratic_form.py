# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _prepare_uniform_inputs(num_input_qubits):
    circuit = QuantumCircuit(num_input_qubits)
    circuit.h(circuit.qubits)
    return circuit

def _probability_matrix(circuit, num_input_qubits):
    probabilities = np.abs(Statevector(circuit).data) ** 2
    return probabilities.reshape(2 ** num_input_qubits, -1)

def _reverse_bits(value, num_bits):
    return int(f'{value:0{num_bits}b}'[::-1], 2)

def test_required_result_qubits_matches_explicit_bound_formula_s0_1():
    quadratic = [[0.25, 1.5], [1.5, 2.75]]
    linear = [-3.5, 4.0]
    offset = -1.25
    negative_bound = -3.5 - 1.25
    positive_bound = 0.25 + 1.5 + 1.5 + 2.75 + 4.0
    expected = 1 + max(math.ceil(math.log2(max(-negative_bound, 1))), math.ceil(math.log2(positive_bound + 1)))
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected == 5

def test_gate_validates_supported_parameter_values_s0_2():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    theta = Parameter('theta')
    for value in (1, 2.5, np.int64(3), np.float64(4.5), theta):
        assert gate.validate_parameter(value) is value
    vector = [1.0, 2.0]
    matrix = [[1.0, 2.0], [3.0, 4.0]]
    assert gate.validate_parameter(vector) is vector
    assert gate.validate_parameter(matrix) is matrix

def test_gate_rejects_invalid_parameter_values_s0_3():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter([[1.0, object()]])
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

def test_gate_supports_parameterized_coefficients_with_explicit_width_s0_4():
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, 0], [0, 1]], linear=[2, 0], offset=theta)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert theta in gate.definition.parameters
    assert len(gate.definition.parameters) == 1

def test_deprecated_form_supports_parameterized_coefficients_with_explicit_width_s0_5():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        form = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0], [0, 1]], linear=[2, 0], offset=theta)
    assert form.num_qubits == 5
    assert form.qregs[0].size == 2
    assert form.qregs[1].size == 3
    assert theta in form.parameters

def test_form_rejects_mismatched_linear_and_quadratic_sizes_s0_6():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

# === Segment 1 ===
import math
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _prepare_uniform_inputs_s1(num_input_qubits):
    circuit = QuantumCircuit(num_input_qubits)
    circuit.h(circuit.qubits)
    return circuit

def _probability_matrix_s1(circuit, num_input_qubits):
    probabilities = np.abs(Statevector(circuit).data) ** 2
    return probabilities.reshape(2 ** num_input_qubits, -1)

def _reverse_bits_s1(value, num_bits):
    return int(f'{value:0{num_bits}b}'[::-1], 2)

def test_required_result_qubits_accepts_numpy_sequences_s1_1():
    quadratic = np.array([[1.0, 2.0], [3.0, 4.0]])
    linear = np.array([-5.0, 6.0])
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, -2.0) == 6
    assert QuadraticForm.required_result_qubits(quadratic, linear, -2.0) == 6

def test_gate_public_attributes_and_definition_structure_s1_2():
    quadratic = [[1, 1], [0, 2]]
    linear = [1, 0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=0, label='my-form')
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'my-form'
    assert gate.num_qubits == 5
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.quadratic is quadratic
    assert gate.linear is linear
    assert gate.offset == 0
    operation_counts = {}
    for instruction in gate.definition.data:
        name = instruction.operation.name
        operation_counts[name] = operation_counts.get(name, 0) + 1
    assert operation_counts.get('cp', 0) == 6
    assert operation_counts.get('mcphase', 0) == 3
    assert operation_counts.get('p', 0) == 0
    assert sum(('qft' in name.lower() for name in operation_counts)) == 2
    assert gate.definition.num_qubits == 5
    assert len(gate.definition.clbits) == 0

def test_gate_definition_linear_only_and_offset_branches_s1_3():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[1], offset=2)
    operation_counts = {}
    for instruction in gate.definition.data:
        name = instruction.operation.name
        operation_counts[name] = operation_counts.get(name, 0) + 1
    assert operation_counts.get('cp', 0) == 2
    assert operation_counts.get('mcphase', 0) == 0
    assert operation_counts.get('p', 0) == 2
    assert gate.num_input_qubits == 1
    assert gate.num_qubits == 3

# === Segment 2 ===
import math
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, ParameterExpression, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_quadratic_form_defaults_to_one_input_and_at_least_one_result_qubit_s2_1():
    """Exercise all default-argument paths in QuadraticForm.__init__."""
    circuit = QuadraticForm()
    assert circuit.num_qubits == len(circuit.qubits)
    assert len(circuit.qregs) == 2
    assert circuit.qregs[0].size == 1
    assert circuit.qregs[1].size >= 1
    assert circuit.num_qubits == circuit.qregs[0].size + circuit.qregs[1].size

@pytest.mark.parametrize('kwargs', [{'quadratic': [[Parameter('a')]]}, {'linear': [Parameter('b')]}, {'offset': Parameter('c')}])
def test_quadratic_form_rejects_parameterized_width_deduction_s2_2(kwargs):
    """A result width cannot be inferred from an unbound parameter."""
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(**kwargs)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_quadratic_form_defaults_to_one_input_and_one_result_qubit_s3_1():
    """Exercise the default-argument paths in QuadraticForm.__init__."""
    circuit = QuadraticForm()
    assert len(circuit.qregs) == 2
    assert circuit.qregs[0].size == 1
    assert circuit.qregs[1].size == 1
    assert circuit.num_qubits == 2

def test_quadratic_form_deduces_result_qubits_from_numeric_coefficients_s3_2():
    """The result width is inferred when all coefficients are numeric."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [2.0, 3.0]
    offset = 4.0
    expected = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    circuit = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    assert expected == 5
    assert len(circuit.qregs) == 2
    assert circuit.qregs[0].size == 2
    assert circuit.qregs[1].size == 5
    assert circuit.num_qubits == 7

@pytest.mark.parametrize('kwargs', [{'quadratic': [[Parameter('a')]]}, {'linear': [Parameter('b')]}, {'offset': Parameter('c')}])
def test_quadratic_form_rejects_parameterized_width_deduction_s3_3(kwargs):
    """A result width cannot be inferred from an unbound parameter."""
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(**kwargs)

def test_quadratic_form_gate_defaults_and_deduces_width_s3_4():
    """Exercise default and inferred-width paths in QuadraticFormGate.__init__."""
    default_gate = QuadraticFormGate()
    assert default_gate.num_input_qubits == 1
    assert default_gate.num_result_qubits == 1
    assert default_gate.num_qubits == 2
    assert default_gate.quadratic == []
    assert default_gate.linear == []
    assert default_gate.offset == 0
    assert default_gate.name == 'QuadraticForm'
    assert default_gate.label == 'Q(x)'
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [2.0, 3.0]
    offset = 4.0
    expected = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert expected == 5
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 5
    assert gate.num_qubits == 7
    assert gate.quadratic is quadratic
    assert gate.linear is linear
    assert gate.offset == offset

@pytest.mark.parametrize(('quadratic', 'linear'), [(None, None), ([], None), (None, []), ([], [])])
def test_quadratic_form_gate_definition_handles_empty_coefficients_s3_5(quadratic, linear):
    """Exercise the empty quadratic and linear branches in _define."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits
    assert len(definition.qregs) == 2
    assert definition.qregs[0].size == gate.num_input_qubits
    assert definition.qregs[1].size == gate.num_result_qubits
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, circuit.qubits)
    amplitudes = Statevector(circuit).data
    np.testing.assert_allclose(amplitudes, np.array([1.0, 0.0, 0.0, 0.0], dtype=complex), atol=1e-08)
    np.testing.assert_allclose(np.sum(np.abs(amplitudes) ** 2), 1.0, atol=1e-12)

# === Segment 4 ===
import math
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.circuit.library.basis_change import QFT, QFTGate
from qiskit.quantum_info import Operator, Pauli, Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _all_pauli_labels(num_qubits):
    """Return every Pauli string, including strings with odd and even Y counts."""
    labels = ['']
    for _ in range(num_qubits):
        labels = [prefix + suffix for prefix in labels for suffix in 'IXYZ']
    return labels

def _pauli_transfer_matrix(unitary):
    """Compute the Pauli transfer matrix using a fixed Pauli basis."""
    labels = _all_pauli_labels(int(round(math.log2(unitary.shape[0]))))
    paulis = [Pauli(label).to_matrix() for label in labels]
    dimension = unitary.shape[0]
    transfer = np.empty((len(paulis), len(paulis)), dtype=complex)
    for row, pauli in enumerate(paulis):
        for column, other_pauli in enumerate(paulis):
            transfer[row, column] = np.trace(unitary.conj().T @ pauli @ unitary @ other_pauli) / dimension
    return np.real(transfer)

def _assert_circuits_equivalent(actual, reference):
    """Compare standalone circuits in global-phase-insensitive, observable form."""
    actual_matrix = Operator(actual).data
    reference_matrix = Operator(reference).data
    dimension = actual_matrix.shape[0]
    normalized_overlap = abs(np.trace(reference_matrix.conj().T @ actual_matrix)) / dimension
    np.testing.assert_allclose(normalized_overlap, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_pauli_transfer_matrix(actual_matrix), _pauli_transfer_matrix(reference_matrix), rtol=1e-06, atol=1e-07)

def _legacy_quadratic_form_reference(quadratic, linear, offset, num_result_qubits, little_endian):
    """Construct the documented legacy QFT-based circuit independently."""
    num_input_qubits = max(1, len(linear), len(quadratic))
    circuit = QuantumCircuit(num_input_qubits + num_result_qubits)
    input_qubits = list(range(num_input_qubits))
    result_qubits = list(range(num_input_qubits, num_input_qubits + num_result_qubits))
    circuit.h(result_qubits)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    phase_qubits = result_qubits[::-1] if little_endian else result_qubits
    if offset != 0:
        for index, qubit in enumerate(phase_qubits):
            circuit.p(scaling * 2 ** index * offset, qubit)
    for input_index in range(num_input_qubits):
        value = linear[input_index] if linear else 0
        if quadratic:
            value += quadratic[input_index][input_index]
        if value != 0:
            for index, qubit in enumerate(phase_qubits):
                circuit.cp(scaling * 2 ** index * value, input_qubits[input_index], qubit)
    if quadratic:
        for first in range(num_input_qubits):
            for second in range(first + 1, num_input_qubits):
                value = quadratic[first][second] + quadratic[second][first]
                if value != 0:
                    for index, qubit in enumerate(phase_qubits):
                        circuit.mcp(scaling * 2 ** index * value, [input_qubits[first], input_qubits[second]], qubit)
    inverse_qft = QFT(num_result_qubits, do_swaps=False).inverse().reverse_bits()
    circuit.compose(inverse_qft, qubits=result_qubits, inplace=True)
    return circuit

def _gate_quadratic_form_reference(quadratic, linear, offset, num_result_qubits):
    """Construct the gate's QFTGate-based definition independently."""
    num_input_qubits = max(1, len(linear), len(quadratic))
    circuit = QuantumCircuit(num_input_qubits + num_result_qubits)
    input_qubits = list(range(num_input_qubits))
    result_qubits = list(range(num_input_qubits, num_input_qubits + num_result_qubits))
    qft = QFTGate(num_result_qubits)
    circuit.append(qft, result_qubits)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    if offset != 0:
        for index, qubit in enumerate(result_qubits):
            circuit.p(scaling * 2 ** index * offset, qubit)
    for input_index in range(num_input_qubits):
        value = linear[input_index] if linear else 0
        if quadratic:
            value += quadratic[input_index][input_index]
        if value != 0:
            for index, qubit in enumerate(result_qubits):
                circuit.cp(scaling * 2 ** index * value, input_qubits[input_index], qubit)
    if quadratic:
        for first in range(num_input_qubits):
            for second in range(first + 1, num_input_qubits):
                value = quadratic[first][second] + quadratic[second][first]
                if value != 0:
                    for index, qubit in enumerate(result_qubits):
                        circuit.mcp(scaling * 2 ** index * value, [input_qubits[first], input_qubits[second]], qubit)
    circuit.append(qft.inverse(), result_qubits)
    return circuit

def test_qsc_noobs_r1_required_result_qubits_exact_bounds_s4_1():
    assert QuadraticFormGate.required_result_qubits([[0]], [0], 0) == 1
    assert QuadraticFormGate.required_result_qubits([[1]], [2], 3) == 4
    assert QuadraticForm.required_result_qubits([[1]], [2], 3) == 4
    assert QuadraticFormGate.required_result_qubits([[-2]], [-4], -5) == 5
    assert QuadraticFormGate.required_result_qubits([[1, 2], [3, 4]], [5, 6], 7) == 6
    assert QuadraticFormGate.required_result_qubits([], [], 10) == 5

def test_qsc_noobs_r1_gate_construction_and_mismatch_contract_s4_2():
    quadratic = [[0.37, 0.11], [0.29, 0.73]]
    linear = [0.17, -0.23]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=quadratic, linear=linear, offset=0.13, label='phase-rich form')
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 4
    assert gate.label == 'phase-rich form'
    np.testing.assert_allclose(gate.quadratic, quadratic, rtol=0, atol=0)
    np.testing.assert_allclose(gate.linear, linear, rtol=0, atol=0)
    assert gate.offset == 0.13
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticFormGate(1, quadratic=[[1]], linear=[1, 2])
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticForm(1, quadratic=[[1]], linear=[1, 2])

def test_qsc_noobs_r1_validate_parameter_accepts_all_numeric_shapes_s4_3():
    gate = QuadraticFormGate(1, quadratic=[[1]], linear=[1])
    scalar_values = [3, -2.5, np.int64(7), np.float64(0.375), Parameter('theta')]
    for value in scalar_values:
        validated = gate.validate_parameter(value)
        assert validated is value
    list_parameter = [1, 0.5, np.int32(3)]
    assert gate.validate_parameter(list_parameter) is list_parameter
    tuple_parameter = ((1.0, 2.0), (3.0, 4.0))
    assert gate.validate_parameter(tuple_parameter) is tuple_parameter
    array_parameter = np.array([[0.25, 0.5], [0.75, 1.0]])
    assert gate.validate_parameter(array_parameter) is array_parameter

def test_qsc_noobs_r1_one_result_qubit_exact_phase_semantics_s4_4():
    quadratic = np.array([[0.37, 0.11], [0.29, 0.19]])
    linear = np.array([0.73, -0.29])
    offset = 0.13
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset)
    for input_value in range(4):
        bits = [input_value >> index & 1 for index in range(2)]
        value = offset
        for index in range(2):
            value += bits[index] * (linear[index] + quadratic[index, index])
        value += bits[0] * bits[1] * (quadratic[0, 1] + quadratic[1, 0])
        phase = np.exp(1j * np.pi * value)
        expected = np.zeros(8, dtype=complex)
        expected[input_value] = (1.0 + phase) / 2.0
        expected[input_value + 4] = (1.0 - phase) / 2.0
        initial = Statevector.from_int(input_value, dims=8)
        actual = Statevector(initial.evolve(gate)).data
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.abs(actual) ** 2, np.abs(expected) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_matches_qftgate_reference_with_fractional_phases_s4_5():
    quadratic = [[0.73]]
    linear = [0.37]
    offset = 0.11
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=quadratic, linear=linear, offset=offset)
    reference = _gate_quadratic_form_reference(quadratic, linear, offset, num_result_qubits=2)
    _assert_circuits_equivalent(gate, reference)

def test_qsc_noobs_r1_legacy_little_endian_option_changes_exact_observable_action_s4_6():
    quadratic = [[0.73]]
    linear = [0.37]
    offset = 0.11
    little_endian_form = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear, offset=offset, little_endian=True)
    big_endian_form = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear, offset=offset, little_endian=False)
    big_endian_reference = _legacy_quadratic_form_reference(quadratic, linear, offset, num_result_qubits=2, little_endian=False)
    _assert_circuits_equivalent(big_endian_form, big_endian_reference)
    little_transfer = _pauli_transfer_matrix(Operator(little_endian_form).data)
    big_transfer = _pauli_transfer_matrix(Operator(big_endian_form).data)
    assert np.max(np.abs(little_transfer - big_transfer)) > 0.001

def test_qsc_noobs_r1_parameterized_legacy_form_requires_explicit_result_width_s4_7():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='quadratic form matrices/vectors/offset may not be parameterized'):
        QuadraticForm(quadratic=[[theta]], linear=[0.5])
    with pytest.raises(ValueError, match='quadratic form matrices/vectors/offset may not be parameterized'):
        QuadraticForm(linear=[theta])
    with pytest.raises(ValueError, match='quadratic form matrices/vectors/offset may not be parameterized'):
        QuadraticForm(offset=theta)
