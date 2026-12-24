# === Segment 0 ===
"""
Thorough pytest unit test suite for
qiskit.circuit.library.arithmetic.quadratic_form

Covers:
    - QuadraticForm.required_result_qubits (static)
    - QuadraticFormGate.required_result_qubits (static)
    - QuadraticFormGate.validate_parameter
    - QuadraticFormGate._define / numerical correctness via statevector simulation
    - QuadraticForm (deprecated circuit) numerical correctness
    - Edge cases: offsets only, linear only, quadratic only, negative values,
      little/big endian behavior, invalid parameter types, mismatched sizes.
"""
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _bits_to_int_little_endian(bits):
    """bits is a list like [b0, b1, ...] with b0 the least significant bit."""
    value = 0
    for i, b in enumerate(bits):
        value += b * 2 ** i
    return value

def _expected_q_value(x_bits, quadratic, linear, offset, num_result_qubits):
    """Compute Q(x) mod 2^num_result_qubits, mapped into signed twos-complement range."""
    n = len(x_bits)
    value = offset
    for i in range(n):
        if linear is not None:
            value += linear[i] * x_bits[i]
    for i in range(n):
        for j in range(n):
            if quadratic is not None:
                value += quadratic[i][j] * x_bits[i] * x_bits[j]
    modulus = 2 ** num_result_qubits
    value_mod = value % modulus
    half = modulus // 2
    if value_mod >= half:
        value_mod -= modulus
    return value_mod

def _simulate_gate_on_basis_state(gate, num_input_qubits, num_result_qubits, input_bits):
    """
    Build a circuit: prepare |input_bits> on input register (result register starts |0>),
    apply gate, return the statevector. Qubit ordering in Statevector:
    qubit 0 is least significant in Qiskit's little-endian convention.

    Register layout in the gate: qr_input (first num_input_qubits qubits),
    then qr_result (last num_result_qubits qubits), with qubit 0 = first input qubit.
    """
    from qiskit import QuantumCircuit
    total_qubits = num_input_qubits + num_result_qubits
    qc = QuantumCircuit(total_qubits)
    for idx, b in enumerate(input_bits):
        if b:
            qc.x(idx)
    qc.append(gate, range(total_qubits))
    return Statevector.from_instruction(qc)

def _extract_result_register_distribution(sv, num_input_qubits, num_result_qubits, input_bits):
    """
    Given statevector after gate application (starting from classical basis state on input
    register), return the probability distribution over the result register (marginal),
    verifying input register remains in the same classical basis state (since no gate acts
    back on input qubits after... actually controlled gates don't change control qubits).
    """
    probs = sv.probabilities_dict()
    total_qubits = num_input_qubits + num_result_qubits
    result_dist = {}
    for bitstring, p in probs.items():
        if p < 1e-10:
            continue
        bits = [int(c) for c in bitstring[::-1]]
        input_part = bits[:num_input_qubits]
        result_part = bits[num_input_qubits:num_input_qubits + num_result_qubits]
        assert input_part == list(input_bits), f'Input register changed: expected {input_bits}, got {input_part}'
        result_value = _bits_to_int_little_endian(result_part)
        result_dist[result_value] = result_dist.get(result_value, 0) + p
    return result_dist

def _signed_value_from_unsigned(u, num_result_qubits):
    modulus = 2 ** num_result_qubits
    half = modulus // 2
    if u >= half:
        return u - modulus
    return u

def _check_quadratic_form_gate_numerically(quadratic, linear, offset, num_result_qubits=None, atol=1e-06):
    """
    Build the QuadraticFormGate, apply it to every computational basis input state,
    and verify the result register collapses deterministically (probability 1) to the
    bitstring encoding Q(x) mod 2^num_result_qubits (in little-endian two's complement).
    """
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    num_input_qubits = gate.num_input_qubits
    num_res = gate.num_result_qubits
    for x in range(2 ** num_input_qubits):
        input_bits = [x >> i & 1 for i in range(num_input_qubits)]
        sv = _simulate_gate_on_basis_state(gate, num_input_qubits, num_res, input_bits)
        dist = _extract_result_register_distribution(sv, num_input_qubits, num_res, input_bits)
        expected_signed = _expected_q_value(input_bits, quadratic, linear, offset, num_res)
        expected_unsigned = expected_signed % 2 ** num_res
        assert len(dist) == 1, f'Expected deterministic result register state for x={input_bits}, got {dist}'
        got_unsigned = next(iter(dist.keys()))
        got_prob = dist[got_unsigned]
        assert got_prob == pytest.approx(1.0, abs=atol)
        assert got_unsigned == expected_unsigned, f'x={input_bits}: expected result {expected_unsigned} (signed {expected_signed}), got {got_unsigned} (signed {_signed_value_from_unsigned(got_unsigned, num_res)})'
    return gate

def test_required_result_qubits_all_zero_s0_1():
    n = QuadraticFormGate.required_result_qubits([], [], 0)
    assert n == 1

def test_required_result_qubits_positive_offset_s0_2():
    n = QuadraticFormGate.required_result_qubits([], [], 3)
    assert n == 3

def test_required_result_qubits_negative_offset_s0_3():
    n = QuadraticFormGate.required_result_qubits([], [], -3)
    assert n == 3

def test_required_result_qubits_linear_only_s0_4():
    n = QuadraticFormGate.required_result_qubits([], [1, 2], 0)
    assert n == 3

def test_required_result_qubits_quadratic_only_s0_5():
    quadratic = [[1, 0], [0, 1]]
    n = QuadraticFormGate.required_result_qubits(quadratic, [], 0)
    assert n == 3

def test_required_result_qubits_mixed_negative_and_positive_s0_6():
    quadratic = [[-2, 1], [1, 3]]
    linear = [-1, 2]
    offset = 1
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    num_qubits_for_min = math.ceil(math.log2(max(3, 1)))
    num_qubits_for_max = math.ceil(math.log2(8 + 1))
    expected = 1 + max(num_qubits_for_min, num_qubits_for_max)
    assert n == expected
    assert n == 5

def test_required_result_qubits_matches_circuit_wrapper_s0_7():
    quadratic = [[1, -1], [-1, 2]]
    linear = [1, -2]
    offset = 0.5
    n_gate = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    n_circuit = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert n_gate == n_circuit

def test_gate_default_construction_sizes_s0_8():
    quadratic = [[1, 0], [0, -1]]
    linear = [1, 1]
    offset = 0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    expected_result_qubits = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert gate.num_result_qubits == expected_result_qubits
    assert gate.num_qubits == 2 + expected_result_qubits
    assert gate.name == 'QuadraticForm'

def test_gate_explicit_num_result_qubits_overrides_default_s0_9():
    quadratic = [[1, 0], [0, 1]]
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=quadratic)
    assert gate.num_result_qubits == 5
    assert gate.num_input_qubits == 2
    assert gate.num_qubits == 7

def test_gate_empty_everything_defaults_to_single_input_qubit_s0_10():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2

def test_gate_mismatched_quadratic_linear_sizes_raises_s0_11():
    with pytest.raises(ValueError):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_gate_definition_is_built_lazily_and_has_expected_qubit_count_s0_12():
    quadratic = [[1, 0], [0, 1]]
    linear = [1, -1]
    offset = 1
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    defn = gate.definition
    assert defn.num_qubits == gate.num_qubits
    assert defn.num_clbits == 0

def test_validate_parameter_scalar_numeric_types_accepted_s0_13():
    gate = QuadraticFormGate()
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(4)) == np.int64(4)
    assert gate.validate_parameter(np.float32(1.5)) == np.float32(1.5)

def test_validate_parameter_parameter_expression_accepted_s0_14():
    gate = QuadraticFormGate()
    theta = Parameter('theta')
    result = gate.validate_parameter(theta)
    assert result is theta

def test_validate_parameter_flat_sequence_of_valid_values_s0_15():
    gate = QuadraticFormGate()
    seq = [1, 2.5, 3]
    result = gate.validate_parameter(seq)
    assert list(result) == seq

def test_validate_parameter_nested_sequence_of_valid_values_s0_16():
    gate = QuadraticFormGate()
    nested = [[1, 2], [3, 4]]
    result = gate.validate_parameter(nested)
    assert result == nested

def test_validate_parameter_nested_sequence_with_invalid_inner_element_raises_s0_17():
    gate = QuadraticFormGate()
    nested = [[1, 2], [3, 'bad']]
    with pytest.raises(CircuitError):
        gate.validate_parameter(nested)

def test_validate_parameter_invalid_scalar_type_falls_through_to_super_s0_18():
    gate = QuadraticFormGate()
    with pytest.raises(CircuitError):
        gate.validate_parameter('abc')

def test_gate_offset_only_positive_s0_19():
    _check_quadratic_form_gate_numerically(quadratic=None, linear=None, offset=2)

def test_gate_offset_only_negative_s0_20():
    _check_quadratic_form_gate_numerically(quadratic=None, linear=None, offset=-2)

def test_gate_linear_only_s0_21():
    linear = [1, 2]
    _check_quadratic_form_gate_numerically(quadratic=None, linear=linear, offset=0)

def test_gate_linear_with_negative_coefficients_s0_22():
    linear = [-1, 2]
    _check_quadratic_form_gate_numerically(quadratic=None, linear=linear, offset=0)

def test_gate_quadratic_diagonal_only_s0_23():
    quadratic = [[1, 0], [0, 1]]
    _check_quadratic_form_gate_numerically(quadratic=quadratic, linear=None, offset=0)

def test_gate_quadratic_with_cross_terms_s0_24():
    quadratic = [[0, 1], [1, 0]]
    _check_quadratic_form_gate_numerically(quadratic=quadratic, linear=None, offset=0)

def test_gate_full_quadratic_linear_offset_combo_s0_25():
    quadratic = [[1, -1], [-1, 2]]
    linear = [1, -2]
    offset = 1
    _check_quadratic_form_gate_numerically(quadratic=quadratic, linear=linear, offset=offset)

def test_gate_three_input_variables_s0_26():
    quadratic = [[1, 1, 0], [1, -1, 1], [0, 1, 2]]
    linear = [1, 0, -1]
    offset = -1
    _check_quadratic_form_gate_numerically(quadratic=quadratic, linear=linear, offset=offset)

def test_gate_explicit_small_num_result_qubits_wraps_modulo_s0_27():
    quadratic = [[3, 0], [0, 3]]
    num_result_qubits = 2
    _check_quadratic_form_gate_numerically(quadratic=quadratic, linear=None, offset=0, num_result_qubits=num_result_qubits)

def test_gate_all_zero_value_maps_to_zero_result_s0_28():
    gate = QuadraticFormGate(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    num_input_qubits = gate.num_input_qubits
    num_res = gate.num_result_qubits
    for x in range(2 ** num_input_qubits):
        input_bits = [x >> i & 1 for i in range(num_input_qubits)]
        sv = _simulate_gate_on_basis_state(gate, num_input_qubits, num_res, input_bits)
        dist = _extract_result_register_distribution(sv, num_input_qubits, num_res, input_bits)
        assert dist == pytest.approx({0: 1.0}, abs=1e-06)

def _build_quadratic_form_circuit(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        return QuadraticForm(**kwargs)

def test_circuit_matches_gate_numerically_little_endian_default_s0_29():
    quadratic = [[1, -1], [-1, 2]]
    linear = [1, -2]
    offset = 1
    circuit = _build_quadratic_form_circuit(quadratic=quadratic, linear=linear, offset=offset, little_endian=True)
    gate_from_circuit = circuit.to_gate()
    num_input_qubits = 2
    num_result_qubits = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    for x in range(2 ** num_input_qubits):
        input_bits = [x >> i & 1 for i in range(num_input_qubits)]
        sv = _simulate_gate_on_basis_state(gate_from_circuit, num_input_qubits, num_result_qubits, input_bits)
        dist = _extract_result_register_distribution(sv, num_input_qubits, num_result_qubits, input_bits)
        expected_signed = _expected_q_value(input_bits, quadratic, linear, offset, num_result_qubits)
        expected_unsigned = expected_signed % 2 ** num_result_qubits
        assert len(dist) == 1
        got_unsigned = next(iter(dist.keys()))
        assert dist[got_unsigned] == pytest.approx(1.0, abs=1e-06)
        assert got_unsigned == expected_unsigned

def test_circuit_offset_only_s0_30():
    circuit = _build_quadratic_form_circuit(quadratic=None, linear=None, offset=3)
    gate = circuit.to_gate()
    num_input_qubits = 1
    num_result_qubits = QuadraticFormGate.required_result_qubits([], [], 3)
    for x in range(2 ** num_input_qubits):
        input_bits = [x >> i & 1 for i in range(num_input_qubits)]
        sv = _simulate_gate_on_basis_state(gate, num_input_qubits, num_result_qubits, input_bits)
        dist = _extract_result_register_distribution(sv, num_input_qubits, num_result_qubits, input_bits)
        expected_signed = _expected_q_value(input_bits, None, None, 3, num_result_qubits)
        expected_unsigned = expected_signed % 2 ** num_result_qubits
        assert len(dist) == 1
        got_unsigned = next(iter(dist.keys()))
        assert got_unsigned == expected_unsigned

def test_circuit_raises_on_mismatched_quadratic_linear_s0_31():
    with pytest.raises(ValueError):
        _build_quadratic_form_circuit(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_circuit_raises_when_parameterized_without_explicit_result_qubits_s0_32():
    theta = Parameter('theta')
    with pytest.raises(ValueError):
        _build_quadratic_form_circuit(linear=[theta, 1], offset=0)

def test_circuit_parameterized_allowed_with_explicit_num_result_qubits_s0_33():
    theta = Parameter('theta')
    circuit = _build_quadratic_form_circuit(num_result_qubits=3, linear=[theta, 1], offset=0)
    assert circuit.num_qubits == 2 + 3
    bound = circuit.assign_parameters({theta: 1.0})
    gate = bound.to_gate()
    num_input_qubits = 2
    num_result_qubits = 3
    for x in range(2 ** num_input_qubits):
        input_bits = [x >> i & 1 for i in range(num_input_qubits)]
        sv = _simulate_gate_on_basis_state(gate, num_input_qubits, num_result_qubits, input_bits)
        dist = _extract_result_register_distribution(sv, num_input_qubits, num_result_qubits, input_bits)
        expected_signed = _expected_q_value(input_bits, None, [1.0, 1.0], 0, num_result_qubits)
        expected_unsigned = expected_signed % 2 ** num_result_qubits
        assert len(dist) == 1
        got_unsigned = next(iter(dist.keys()))
        assert got_unsigned == expected_unsigned

def test_circuit_emits_deprecation_warning_s0_34():
    with pytest.warns(DeprecationWarning):
        QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)

def test_circuit_has_expected_registers_and_name_s0_35():
    circuit = _build_quadratic_form_circuit(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert circuit.name == 'Q(x)'
    assert len(circuit.qregs) == 2
    num_result_qubits = QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)
    assert circuit.qregs[0].size == 2
    assert circuit.qregs[1].size == num_result_qubits

def test_gate_unitary_preserves_norm_on_superposition_input_s0_36():
    from qiskit import QuantumCircuit
    quadratic = [[1, 0], [0, -1]]
    linear = [1, 0]
    offset = 0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    num_input_qubits = gate.num_input_qubits
    num_res = gate.num_result_qubits
    total_qubits = num_input_qubits + num_res
    qc = QuantumCircuit(total_qubits)
    for i in range(num_input_qubits):
        qc.h(i)
    qc.append(gate, range(total_qubits))
    sv = Statevector.from_instruction(qc)
    norm = np.sum(np.abs(sv.data) ** 2)
    assert norm == pytest.approx(1.0, abs=1e-08)
    probs = sv.probabilities_dict()
    input_marginal = {}
    for bitstring, p in probs.items():
        bits = [int(c) for c in bitstring[::-1]]
        input_part = tuple(bits[:num_input_qubits])
        input_marginal[input_part] = input_marginal.get(input_part, 0) + p
    expected_each = 1.0 / 2 ** num_input_qubits
    for input_state, total_p in input_marginal.items():
        assert total_p == pytest.approx(expected_each, abs=1e-06)
    assert len(input_marginal) == 2 ** num_input_qubits

# === Segment 1 ===
import itertools
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter, QuantumCircuit
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

def _quadratic_value(quadratic, linear, offset, x, num_input_qubits):
    bits = [x >> j & 1 for j in range(num_input_qubits)]
    value = float(offset)
    if linear:
        value += sum((float(linear[j]) * bits[j] for j in range(num_input_qubits)))
    if quadratic:
        value += sum((float(quadratic[j][k]) * bits[j] * bits[k] for j in range(num_input_qubits) for k in range(num_input_qubits)))
    return value

def _quadratic_form_reference_unitary(quadratic, linear, offset, num_input, num_result):
    num_result_states = 1 << num_result
    dimension = 1 << num_input + num_result
    reference = np.zeros((dimension, dimension), dtype=complex)
    for x in range(1 << num_input):
        value = _quadratic_value(quadratic, linear, offset, x, num_input)
        for result_in in range(num_result_states):
            input_index = x + (result_in << num_input)
            for result_out in range(num_result_states):
                phases = np.exp(2j * np.pi * np.arange(num_result_states) * (result_in + value - result_out) / num_result_states)
                output_index = x + (result_out << num_input)
                reference[output_index, input_index] = np.sum(phases) / num_result_states
    return reference

def _basis_vector(index, dimension):
    vector = np.zeros(dimension, dtype=complex)
    vector[index] = 1.0
    return vector

def _projector(vector):
    return np.outer(vector, vector.conj())

def _reverse_low_bits(value, width):
    return sum(((value >> bit & 1) << width - bit - 1 for bit in range(width)))

def _pauli_tensor(labels):
    matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    result = np.array([[1.0]], dtype=complex)
    for label in labels:
        result = np.kron(result, matrices[label])
    return result

def test_qsc_r1_fractional_gate_matches_independent_fourier_oracle_and_pauli_transfer_s1_1():
    quadratic = [[0.25, 0.7], [-0.2, -0.4]]
    linear = [0.35, -0.15]
    offset = 0.3
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset)
    reference = _quadratic_form_reference_unitary(quadratic, linear, offset, num_input=2, num_result=1)
    actual_unitary = Operator(gate).data
    dimension = reference.shape[0]
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual_unitary)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    psi /= np.linalg.norm(psi)
    actual_state = Statevector(psi).evolve(gate).data
    expected_state = reference @ psi
    np.testing.assert_allclose(_projector(actual_state), _projector(expected_state), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(_projector(expected_state)))) > 0.01
    pauli_p = _pauli_tensor('YZX')
    transformed_reference = reference.conj().T @ pauli_p @ reference
    candidates = []
    for labels in itertools.product('IXYZ', repeat=3):
        pauli_q = _pauli_tensor(labels)
        coefficient = np.real(np.trace(transformed_reference @ pauli_q)) / dimension
        candidates.append((abs(coefficient), coefficient, pauli_q))
    magnitude, expected_transfer, pauli_q = max(candidates, key=lambda item: item[0])
    actual_transfer = np.real(np.trace(actual_unitary.conj().T @ pauli_p @ actual_unitary @ pauli_q)) / dimension
    assert magnitude > 0.05
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_r1_definition_contains_exact_fractional_phase_operations_s1_2():
    quadratic = [[0.25, 0.7], [-0.2, -0.4]]
    linear = [0.35, -0.15]
    offset = 0.3
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset, label='phase-rich')
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'phase-rich'
    assert gate._define() is None
    definition = gate.definition
    phase_records = {}
    for instruction in definition.data:
        operation = instruction.operation
        if operation.name not in {'p', 'cp', 'mcphase'}:
            continue
        qubit_indices = tuple((definition.find_bit(qubit).index for qubit in instruction.qubits))
        phase_records[operation.name, qubit_indices] = (float(operation.params[0]), operation)
    expected_angles = {('p', (2,)): 0.3 * np.pi, ('cp', (0, 2)): 0.6 * np.pi, ('cp', (1, 2)): -0.55 * np.pi, ('mcphase', (0, 1, 2)): 0.5 * np.pi}
    assert set(phase_records) == set(expected_angles)
    for key, expected_angle in expected_angles.items():
        actual_angle, operation = phase_records[key]
        np.testing.assert_allclose(actual_angle, expected_angle, rtol=1e-12, atol=1e-12)
        expected_matrix = np.eye(1 << operation.num_qubits, dtype=complex)
        expected_matrix[-1, -1] = np.exp(1j * expected_angle)
        actual_matrix = Operator(operation).data
        np.testing.assert_allclose(actual_matrix, expected_matrix, rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(actual_matrix[-1, -1].real, np.cos(expected_angle), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(actual_matrix[-1, -1].imag, np.sin(expected_angle), rtol=1e-07, atol=1e-08)
    assert abs(phase_records['p', (2,)][1].to_matrix()[-1, -1].imag) > 0.4

def test_qsc_r1_inverse_adjoint_and_round_trip_are_noncollapsed_s1_3():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.37]], linear=[0.23], offset=0.41)
    unitary = Operator(gate).data
    inverse = Operator(gate.inverse()).data
    np.testing.assert_allclose(inverse, unitary.conj().T, rtol=1e-07, atol=1e-08)
    assert np.linalg.norm(unitary - unitary.conj()) > 0.1
    assert np.linalg.norm(unitary - unitary.T) > 0.1
    assert np.linalg.norm(unitary - unitary.conj().T) > 0.1
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    evolved = unitary @ psi
    recovered = inverse @ evolved
    np.testing.assert_allclose(_projector(recovered), _projector(psi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(evolved, evolved), 1.0, rtol=1e-07, atol=1e-08)

def test_qsc_r1_legacy_little_and_big_endian_encodings_have_exact_bit_semantics_s1_4():
    circuits = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuits[True] = QuadraticForm(num_result_qubits=2, quadratic=[[0]], linear=[1], offset=0, little_endian=True)
        circuits[False] = QuadraticForm(num_result_qubits=2, quadratic=[[0]], linear=[1], offset=0, little_endian=False)
    dimension = 8
    input_x = 1
    initial = _basis_vector(input_x, dimension)
    little_state = Statevector(initial).evolve(circuits[True]).data
    little_result = 1
    little_expected = _basis_vector(input_x + (little_result << 1), dimension)
    np.testing.assert_allclose(_projector(little_state), _projector(little_expected), rtol=1e-06, atol=1e-07)
    big_state = Statevector(initial).evolve(circuits[False]).data
    big_result = _reverse_low_bits(little_result, 2)
    assert big_result == 2
    big_expected = _basis_vector(input_x + (big_result << 1), dimension)
    np.testing.assert_allclose(_projector(big_state), _projector(big_expected), rtol=1e-06, atol=1e-07)
    assert int(np.argmax(np.abs(little_state) ** 2)) != int(np.argmax(np.abs(big_state) ** 2))

def test_qsc_r1_parameterized_legacy_form_requires_explicit_result_width_and_binds_exactly_s1_5():
    theta = Parameter('theta')
    parameterized_cases = [{'quadratic': [[theta]], 'linear': [0], 'offset': 0}, {'quadratic': [[0]], 'linear': [theta], 'offset': 0}, {'quadratic': [[0]], 'linear': [0], 'offset': theta}]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for kwargs in parameterized_cases:
            with pytest.raises(ValueError, match='number of result qubits is not specified'):
                QuadraticForm(**kwargs)
        circuit = QuadraticForm(num_result_qubits=2, quadratic=[[0.2]], linear=[theta], offset=0.3, little_endian=True)
    assert circuit.parameters == {theta}
    bound = circuit.assign_parameters({theta: 0.35})
    assert len(bound.parameters) == 0
    initial = _basis_vector(1, 8)
    actual = Statevector(initial).evolve(bound).data
    reference = _quadratic_form_reference_unitary([[0.2]], [0.35], 0.3, num_input=1, num_result=2)
    expected = reference @ initial
    np.testing.assert_allclose(_projector(actual), _projector(expected), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(_projector(expected)))) > 0.01

def test_qsc_r1_validate_parameter_accepts_every_supported_structure_quantitatively_s1_6():
    gate = QuadraticFormGate(num_result_qubits=1)
    theta = Parameter('theta')
    expression = 2 * theta + 0.25
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(0.375) == 0.375
    numpy_integer = np.int64(-4)
    numpy_float = np.float64(0.625)
    assert gate.validate_parameter(numpy_integer) is numpy_integer
    assert gate.validate_parameter(numpy_float) is numpy_float
    assert gate.validate_parameter(expression) is expression
    vector = [1, np.float64(0.25), expression]
    assert gate.validate_parameter(vector) is vector
    array = np.array([0.125, -0.75], dtype=float)
    assert gate.validate_parameter(array) is array
    np.testing.assert_allclose(gate.validate_parameter(array), [0.125, -0.75], rtol=0, atol=0)
    matrix = np.array([[0.25, -0.5], [1.75, 0.125]], dtype=float)
    assert gate.validate_parameter(matrix) is matrix
    np.testing.assert_allclose(gate.validate_parameter(matrix), matrix, rtol=0, atol=0)
    nested_tuple = ((1, 0.5), (expression, np.float64(-0.25)))
    assert gate.validate_parameter(nested_tuple) is nested_tuple

def test_qsc_r1_validate_parameter_rejects_nested_bad_values_and_complex_scalars_s1_7():
    gate = QuadraticFormGate(num_result_qubits=1)
    with pytest.raises(CircuitError, match="Invalid parameter type <class 'list'> for QuadraticFormGate"):
        gate.validate_parameter([[1, 2], [3, 'bad']])
    with pytest.raises(CircuitError):
        gate.validate_parameter(0.25 + 0.5j)

def test_qsc_r1_constructor_mismatch_contracts_are_exact_for_both_apis_s1_8():
    with pytest.raises(ValueError, match='^Mismatching sizes of quadratic and linear\\.$'):
        QuadraticFormGate(num_result_qubits=1, quadratic=[[1, 0], [0, 1]], linear=[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='^Mismatching sizes of quadratic and linear\\.$'):
            QuadraticForm(num_result_qubits=1, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_defaults_and_single_coefficient_families_have_exact_actions_s1_9():
    default_gate = QuadraticFormGate()
    assert default_gate.num_input_qubits == 1
    assert default_gate.num_result_qubits == 1
    assert default_gate.quadratic == []
    assert default_gate.linear == []
    assert default_gate.offset == 0
    default_unitary = Operator(default_gate).data
    np.testing.assert_allclose(default_unitary, np.eye(4), rtol=1e-07, atol=1e-08)
    linear_only = QuadraticFormGate(num_result_qubits=1, quadratic=None, linear=[1, -2], offset=0)
    linear_initial = _basis_vector(3, 8)
    linear_actual = Statevector(linear_initial).evolve(linear_only).data
    linear_expected_index = 3 + ((1 - 2) % 2 << 2)
    linear_expected = _basis_vector(linear_expected_index, 8)
    np.testing.assert_allclose(_projector(linear_actual), _projector(linear_expected), rtol=1e-06, atol=1e-07)
    quadratic_only = QuadraticFormGate(num_result_qubits=1, quadratic=[[-1]], linear=None, offset=0)
    quadratic_initial = _basis_vector(1, 4)
    quadratic_actual = Statevector(quadratic_initial).evolve(quadratic_only).data
    quadratic_expected = _basis_vector(1 + (1 << 1), 4)
    np.testing.assert_allclose(_projector(quadratic_actual), _projector(quadratic_expected), rtol=1e-06, atol=1e-07)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        default_circuit = QuadraticForm()
    rng = np.random.default_rng(42)
    psi = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi /= np.linalg.norm(psi)
    actual_state = Statevector(psi).evolve(default_circuit).data
    np.testing.assert_allclose(_projector(actual_state), _projector(psi), rtol=1e-06, atol=1e-07)
    circuit_unitary = Operator(default_circuit).data
    np.testing.assert_allclose(abs(np.trace(circuit_unitary)) / 4, 1.0, rtol=1e-07, atol=1e-08)
    pauli = _pauli_tensor('YX')
    np.testing.assert_allclose(np.real(np.trace(circuit_unitary.conj().T @ pauli @ circuit_unitary @ pauli)) / 4, 1.0, rtol=1e-07, atol=1e-08)

# === Segment 2 ===
import math
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _quadratic_value_s2(quadratic, linear, offset, x, num_input_qubits):
    bits = [x >> j & 1 for j in range(num_input_qubits)]
    value = float(offset)
    if linear is not None and np.asarray(linear).size:
        value += sum((float(linear[j]) * bits[j] for j in range(num_input_qubits)))
    if quadratic is not None and np.asarray(quadratic).size:
        value += sum((float(quadratic[j][k]) * bits[j] * bits[k] for j in range(num_input_qubits) for k in range(num_input_qubits)))
    return value

def _basis_vector_s2(index, dimension):
    vector = np.zeros(dimension, dtype=complex)
    vector[index] = 1.0
    return vector

def _projector_s2(vector):
    return np.outer(vector, np.conj(vector))

def _single_qubit_y(num_qubits, qubit):
    identity = np.eye(2, dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    operator = np.array([[1.0]], dtype=complex)
    for tensor_position in reversed(range(num_qubits)):
        operator = np.kron(operator, y if tensor_position == qubit else identity)
    return operator

def test_qsc_r1_gate_integer_basis_action_includes_asymmetric_quadratic_terms_s2_1():
    quadratic = [[1, 2], [-1, 2]]
    linear = [0, -1]
    offset = -1
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 1
    dimension = 8
    expected_values = {0: -1, 1: 0, 2: 0, 3: 2}
    for x, expected_value in expected_values.items():
        assert _quadratic_value_s2(quadratic, linear, offset, x, num_input_qubits=2) == expected_value
        initial = _basis_vector_s2(x, dimension)
        actual = Statevector(initial).evolve(gate).data
        expected_index = x + (expected_value % 2 << 2)
        expected = _basis_vector_s2(expected_index, dimension)
        np.testing.assert_allclose(_projector_s2(actual), _projector_s2(expected), rtol=1e-06, atol=1e-07)
        for qubit in range(3):
            pauli_y = _single_qubit_y(3, qubit)
            actual_y = np.vdot(actual, pauli_y @ actual)
            expected_y = np.vdot(expected, pauli_y @ expected)
            np.testing.assert_allclose(actual_y, expected_y, rtol=1e-06, atol=1e-07)

def test_qsc_r1_required_result_qubits_has_exact_signed_bounds_and_boundaries_s2_2():
    quadratic = np.array([[-2.0, 0.5], [1.25, 3.0]])
    linear = np.array([-0.75, 2.0])
    offset = -0.5
    gate_width = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    legacy_width = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert gate_width == 4
    assert legacy_width == 4
    negative_bound = -3.25
    positive_bound = 6.75
    expected_width = 1 + max(math.ceil(math.log2(max(-negative_bound, 1))), math.ceil(math.log2(positive_bound + 1)))
    assert expected_width == gate_width
    values = [_quadratic_value_s2(quadratic, linear, offset, x, num_input_qubits=2) for x in range(4)]
    assert min(values) == -3.25
    assert max(values) == 4.5
    assert all((-(1 << gate_width - 1) <= value < 1 << gate_width - 1 for value in values))
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [7], 0) == 4
    assert QuadraticFormGate.required_result_qubits([], [7.1], 0) == 5
    assert QuadraticFormGate.required_result_qubits([], [-8], 0) == 4

# === Segment 3 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

@pytest.mark.parametrize(('quadratic', 'linear', 'offset'), [([[0, 0], [0, Parameter('quadratic_parameter')]], [0, 0], 0), ([[0, 0], [0, 0]], [0, Parameter('linear_parameter')], 0), ([[0, 0], [0, 0]], [0, 0], Parameter('offset_parameter'))], ids=('parameterized-quadratic', 'parameterized-linear', 'parameterized-offset'))
def test_qsc_r2_inferred_result_width_rejects_every_parameterized_operand_s3_1(quadratic, linear, offset):
    expected_message = 'If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError) as exc_info:
            QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=offset)
    assert str(exc_info.value) == expected_message

# === Segment 4 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_qsc_r2_explicit_result_width_allows_parameters_and_preserves_complex_coherence_s4_1():
    quadratic_parameter = Parameter('q')
    linear_parameter = Parameter('l')
    offset_parameter = Parameter('c')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = QuadraticForm(num_result_qubits=2, quadratic=[[quadratic_parameter]], linear=[linear_parameter], offset=offset_parameter)
    assert circuit.parameters == {quadratic_parameter, linear_parameter, offset_parameter}
    bound = circuit.assign_parameters({quadratic_parameter: 1, linear_parameter: 1, offset_parameter: 1})
    assert not bound.parameters
    assert bound.num_qubits == 3
    phase = np.exp(1j * np.pi / 3)
    initial = np.zeros(8, dtype=complex)
    initial[0] = 0.6
    initial[1] = 0.8 * phase
    actual = Statevector(initial).evolve(bound).data
    expected = np.zeros(8, dtype=complex)
    expected[2] = 0.6
    expected[7] = 0.8 * phase
    actual_projector = np.outer(actual, actual.conj())
    expected_projector = np.outer(expected, expected.conj())
    np.testing.assert_allclose(actual_projector, expected_projector, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(actual) ** 2, np.abs(expected) ** 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_projector[2, 7], 0.48 * np.exp(-1j * np.pi / 3), rtol=1e-06, atol=1e-07)
