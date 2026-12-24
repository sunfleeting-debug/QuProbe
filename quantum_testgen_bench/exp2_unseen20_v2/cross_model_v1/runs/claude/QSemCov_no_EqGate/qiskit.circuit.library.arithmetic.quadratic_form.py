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
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Pauli, Statevector
_RTOL = 1e-06
_ATOL = 1e-07

def _quadratic_value(x, num_input_qubits, quadratic, linear, offset):
    bits = [x >> index & 1 for index in range(num_input_qubits)]
    value = offset
    if linear is not None and len(linear) > 0:
        value += sum((linear[j] * bits[j] for j in range(num_input_qubits)))
    if quadratic is not None and len(quadratic) > 0:
        value += sum((quadratic[j][k] * bits[j] * bits[k] for j in range(num_input_qubits) for k in range(num_input_qubits)))
    return value

def _reference_quadratic_form_unitary(num_input_qubits, num_result_qubits, quadratic, linear, offset):
    input_dimension = 2 ** num_input_qubits
    result_dimension = 2 ** num_result_qubits
    dimension = input_dimension * result_dimension
    indices = np.arange(result_dimension)
    fourier = np.exp(2j * np.pi * np.outer(indices, indices) / result_dimension) / np.sqrt(result_dimension)
    reference = np.zeros((dimension, dimension), dtype=complex)
    for x in range(input_dimension):
        value = _quadratic_value(x, num_input_qubits, quadratic, linear, offset)
        phase = np.diag(np.exp(2j * np.pi * value * indices / result_dimension))
        result_block = fourier.conj().T @ phase @ fourier
        for result_out in range(result_dimension):
            row = x + input_dimension * result_out
            for result_in in range(result_dimension):
                column = x + input_dimension * result_in
                reference[row, column] = result_block[result_out, result_in]
    return reference

def _projector(vector):
    vector = np.asarray(vector, dtype=complex)
    return np.outer(vector, vector.conj())

def test_qsc_r1_fractional_gate_matches_complex_fourier_oracle_s1_1():
    quadratic = [[0.41]]
    linear = [0.73]
    offset = 0.37
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=quadratic, linear=linear, offset=offset, label='phase-rich')
    actual = Operator(gate).data
    reference = _reference_quadratic_form_unitary(1, 2, quadratic, linear, offset)
    np.testing.assert_allclose(actual, reference, rtol=_RTOL, atol=_ATOL)
    phases = np.exp(2j * np.pi * offset * np.indices((4,))[0] / 4)
    expected_00 = np.mean(phases)
    np.testing.assert_allclose(actual[0, 0].real, expected_00.real, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(actual[0, 0].imag, expected_00.imag, rtol=_RTOL, atol=_ATOL)
    assert abs(actual[0, 0].imag) > 0.5
    assert np.linalg.norm(actual - np.eye(8)) > 1.0
    assert np.linalg.norm(actual - actual.conj()) > 1.0
    assert np.linalg.norm(actual - actual.T) > 1.0
    assert np.linalg.norm(actual - actual.conj().T) > 1.0
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'phase-rich'
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 3

def test_qsc_r1_inverse_is_adjoint_and_round_trips_complex_state_s1_2():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.41]], linear=[0.73], offset=0.37)
    unitary = Operator(gate).data
    inverse_gate = gate.inverse()
    inverse_unitary = Operator(inverse_gate).data
    np.testing.assert_allclose(inverse_unitary, unitary.conj().T, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(inverse_unitary @ unitary, np.eye(8), rtol=_RTOL, atol=_ATOL)
    assert np.linalg.norm(inverse_unitary - unitary) > 1.0
    rng = np.random.default_rng(42)
    vector = rng.normal(size=8) + 1j * rng.normal(size=8)
    vector /= np.linalg.norm(vector)
    evolved = Statevector(vector).evolve(gate)
    recovered = evolved.evolve(inverse_gate)
    np.testing.assert_allclose(recovered.data, vector, rtol=_RTOL, atol=_ATOL)

def test_qsc_r1_asymmetric_quadratic_uses_both_off_diagonal_entries_s1_3():
    quadratic = [[0.25, 0.4], [-0.15, -0.35]]
    linear = [0.6, -0.2]
    offset = 0.37
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset)
    actual = Operator(gate).data
    reference = _reference_quadratic_form_unitary(2, 1, quadratic, linear, offset)
    np.testing.assert_allclose(actual, reference, rtol=_RTOL, atol=_ATOL)
    transposed_quadratic = np.asarray(quadratic).T.tolist()
    transposed_actual = Operator(QuadraticFormGate(num_result_qubits=1, quadratic=transposed_quadratic, linear=linear, offset=offset)).data
    np.testing.assert_allclose(transposed_actual, actual, rtol=_RTOL, atol=_ATOL)
    value_11 = _quadratic_value(3, 2, quadratic, linear, offset)
    np.testing.assert_allclose(value_11, 0.92, rtol=0, atol=1e-14)
    assert np.max(np.abs(actual.imag)) > 0.1

def test_qsc_r1_integer_gate_adds_signed_quadratic_value_modulo_register_size_s1_4():
    quadratic = [[1]]
    linear = [2]
    offset = -1
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=quadratic, linear=linear, offset=offset)
    actual = Operator(gate).data
    expected = np.zeros((8, 8), dtype=complex)
    for x in range(2):
        value = int(_quadratic_value(x, 1, quadratic, linear, offset))
        for result_in in range(4):
            result_out = (result_in + value) % 4
            expected[x + 2 * result_out, x + 2 * result_in] = 1.0
    np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(8), rtol=_RTOL, atol=_ATOL)
    amplitudes = np.array([0.11, 0.19 * np.exp(0.37j), 0.23 * np.exp(-0.51j), 0.29 * np.exp(0.83j), 0.31 * np.exp(-1.17j), 0.37 * np.exp(0.44j), 0.41 * np.exp(1.09j), 0.47 * np.exp(-0.72j)], dtype=complex)
    amplitudes /= np.linalg.norm(amplitudes)
    actual_state = Statevector(amplitudes).evolve(gate).data
    expected_state = expected @ amplitudes
    np.testing.assert_allclose(actual_state, expected_state, rtol=_RTOL, atol=_ATOL)

def test_qsc_r1_define_returns_none_and_sets_exact_nontrivial_definition_s1_5():
    quadratic = [[0.2]]
    linear = [0.55]
    offset = -0.31
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=quadratic, linear=linear, offset=offset)
    returned = gate._define()
    assert returned is None
    expected = _reference_quadratic_form_unitary(1, 2, quadratic, linear, offset)
    actual_definition = Operator(gate.definition).data
    np.testing.assert_allclose(actual_definition, expected, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(actual_definition.conj().T @ actual_definition, np.eye(8), rtol=_RTOL, atol=_ATOL)

def test_qsc_r1_empty_linear_and_quadratic_define_identity_gate_s1_6():
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=None, linear=None, offset=None)
    returned = gate._define()
    assert returned is None
    np.testing.assert_allclose(Operator(gate).data, np.eye(4), rtol=_RTOL, atol=_ATOL)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1

def test_qsc_r1_linear_only_and_quadratic_only_paths_match_oracle_s1_7():
    cases = [{'quadratic': None, 'linear': [1.25, -0.7], 'offset': 0.33}, {'quadratic': [[0.5, 0.2], [-0.45, -0.3]], 'linear': None, 'offset': -0.27}]
    for case in cases:
        gate = QuadraticFormGate(num_result_qubits=1, **case)
        actual = Operator(gate).data
        expected = _reference_quadratic_form_unitary(2, 1, case['quadratic'], case['linear'], case['offset'])
        np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=_ATOL)

def test_qsc_r1_required_result_qubits_checks_signed_fractional_bounds_s1_8():
    quadratic = [[-2.0, 0.75], [1.25, 3.5]]
    linear = [-1.5, 2.25]
    offset = -0.5
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == 5
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([[-8.0]], [7.0], 0.0) == 4
    inferred = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert inferred.num_input_qubits == 2
    assert inferred.num_result_qubits == 5
    assert inferred.num_qubits == 7
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == 5

def test_qsc_r1_validate_parameter_accepts_all_documented_numeric_shapes_s1_9():
    gate = QuadraticFormGate(num_result_qubits=1)
    theta = Parameter('theta')
    expression = theta + 0.25
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(np.int64(-2)) == np.int64(-2)
    assert gate.validate_parameter(0.375) == 0.375
    assert gate.validate_parameter(np.float64(-0.625)) == np.float64(-0.625)
    assert gate.validate_parameter(expression) == expression
    one_dimensional = np.array([0.25, -1.5], dtype=float)
    two_dimensional = np.array([[0.25, -1.5], [2.75, 0.125]], dtype=float)
    nested_parameters = [[theta, 0.5], [np.int64(2), expression]]
    assert gate.validate_parameter(one_dimensional) is one_dimensional
    assert gate.validate_parameter(two_dimensional) is two_dimensional
    assert gate.validate_parameter(nested_parameters) is nested_parameters
    np.testing.assert_allclose(gate.validate_parameter(two_dimensional), two_dimensional, rtol=0, atol=0)

def test_qsc_r1_validate_parameter_rejects_nested_bad_and_complex_values_s1_10():
    gate = QuadraticFormGate(num_result_qubits=1)
    with pytest.raises(CircuitError, match="Invalid parameter type <class 'list'> for QuadraticFormGate"):
        gate.validate_parameter([[1, 2], [3, 'bad']])
    with pytest.raises(CircuitError):
        gate.validate_parameter(0.25 + 0.5j)
    with pytest.raises(CircuitError):
        gate.validate_parameter({'coefficient': 1.0})

def test_qsc_r1_constructors_reject_mismatching_quadratic_and_linear_sizes_s1_11():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r1_legacy_parameterized_form_requires_explicit_result_width_s1_12():
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='number of result qubits is not specified'):
            QuadraticForm(quadratic=[[0.0]], linear=[theta], offset=0.25)

def test_qsc_r1_legacy_parameter_binding_matches_fractional_fourier_oracle_s1_13():
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=2, quadratic=[[0.0]], linear=[theta], offset=0.25)
    assert theta in circuit.parameters
    bound = circuit.assign_parameters({theta: 0.75})
    assert len(bound.parameters) == 0
    input_state = np.zeros(8, dtype=complex)
    input_state[0] = 0.6
    input_state[1] = 0.8 * np.exp(1j * np.pi / 3)
    actual = Statevector(input_state).evolve(bound).data
    reference_unitary = _reference_quadratic_form_unitary(1, 2, [[0.0]], [0.75], 0.25)
    expected = reference_unitary @ input_state
    np.testing.assert_allclose(_projector(actual), _projector(expected), rtol=_RTOL, atol=_ATOL)
    odd_y = Operator(Pauli('IIY')).data
    actual_y = np.vdot(actual, odd_y @ actual)
    expected_y = np.vdot(expected, odd_y @ expected)
    np.testing.assert_allclose(actual_y, expected_y, rtol=_RTOL, atol=_ATOL)

def test_qsc_r1_legacy_complex_superposition_preserves_relative_phases_s1_14():
    quadratic = [[1.0, 0.5], [0.5, 0.0]]
    linear = [0.0, 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=0.0)
    amplitudes = np.array([0.2, 0.3 * np.exp(0.37j), 0.4 * np.exp(0.91j), np.sqrt(0.71) * np.exp(-0.52j)], dtype=complex)
    input_state = np.zeros(8, dtype=complex)
    input_state[:4] = amplitudes
    expected = np.zeros(8, dtype=complex)
    for x, amplitude in enumerate(amplitudes):
        value = int(_quadratic_value(x, 2, quadratic, linear, 0.0))
        expected[x + 4 * (value % 2)] = amplitude
    actual = Statevector(input_state).evolve(circuit).data
    np.testing.assert_allclose(_projector(actual), _projector(expected), rtol=_RTOL, atol=_ATOL)
    odd_y = Operator(Pauli('IIY')).data
    actual_y = np.vdot(actual, odd_y @ actual)
    expected_y = np.vdot(expected, odd_y @ expected)
    assert abs(expected_y) > 0.5
    np.testing.assert_allclose(actual_y, expected_y, rtol=_RTOL, atol=_ATOL)

def test_qsc_r1_legacy_little_and_big_endian_result_encodings_s1_15():
    initial = np.zeros(8, dtype=complex)
    initial[0] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        little_endian = QuadraticForm(num_result_qubits=2, quadratic=None, linear=None, offset=1, little_endian=True)
        big_endian = QuadraticForm(num_result_qubits=2, quadratic=None, linear=None, offset=1, little_endian=False)
    little_actual = Statevector(initial).evolve(little_endian).data
    big_actual = Statevector(initial).evolve(big_endian).data
    little_expected = np.zeros(8, dtype=complex)
    little_expected[2] = 1.0
    big_expected = np.zeros(8, dtype=complex)
    big_expected[4] = 1.0
    np.testing.assert_allclose(_projector(little_actual), _projector(little_expected), rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(_projector(big_actual), _projector(big_expected), rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(np.abs(little_actual) ** 2, np.abs(little_expected) ** 2, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(np.abs(big_actual) ** 2, np.abs(big_expected) ** 2, rtol=_RTOL, atol=_ATOL)

# === Segment 2 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

@pytest.mark.parametrize('parameter_location', ['quadratic', 'linear', 'offset'])
def test_qsc_r2_automatic_width_rejects_each_parameterized_coefficient_location_s2_1(parameter_location):
    theta = Parameter('theta')
    quadratic = [[0]]
    linear = [0]
    offset = 0
    if parameter_location == 'quadratic':
        quadratic = [[theta]]
    elif parameter_location == 'linear':
        linear = [theta]
    else:
        offset = theta
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
            QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=offset)

def test_qsc_r2_circuit_gate_and_first_principles_quadratic_oracle_agree_s2_2():
    quadratic = np.array([[1, 2], [-1, 0]], dtype=int)
    linear = np.array([-1, 1], dtype=int)
    offset = 1
    num_result_qubits = 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic.tolist(), linear=linear.tolist(), offset=offset)
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic.tolist(), linear=linear.tolist(), offset=offset)
    input_amplitudes = np.array([0.2, 0.3 * np.exp(1j * 0.37), 0.4 * np.exp(-1j * 0.73), np.sqrt(0.71) * np.exp(1j * 1.11)], dtype=complex)
    np.testing.assert_allclose(np.vdot(input_amplitudes, input_amplitudes), 1.0, rtol=1e-12, atol=1e-12)
    initial = np.zeros(16, dtype=complex)
    initial[:4] = input_amplitudes
    circuit_result = Statevector(initial).evolve(circuit).data
    gate_result = Statevector(initial).evolve(gate).data
    expected = np.zeros(16, dtype=complex)
    values = []
    for x_integer in range(4):
        bits = np.array([x_integer >> qubit & 1 for qubit in range(2)], dtype=int)
        value = int(bits @ quadratic @ bits + linear @ bits + offset)
        values.append(value)
        result_integer = value % 2 ** num_result_qubits
        expected_index = x_integer + (result_integer << 2)
        expected[expected_index] = input_amplitudes[x_integer]
    assert values == [1, 1, 2, 3]
    assert values[1] != values[2]
    expected_projector = np.outer(expected, np.conj(expected))
    np.testing.assert_allclose(np.outer(circuit_result, np.conj(circuit_result)), expected_projector, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(gate_result, np.conj(gate_result)), expected_projector, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(circuit_result, np.conj(circuit_result)), np.outer(gate_result, np.conj(gate_result)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(circuit_result) ** 2, np.abs(expected) ** 2, rtol=1e-06, atol=1e-07)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    odd_y_observable = np.kron(np.eye(8, dtype=complex), pauli_y)
    expected_expectation = np.vdot(expected, odd_y_observable @ expected)
    circuit_expectation = np.vdot(circuit_result, odd_y_observable @ circuit_result)
    gate_expectation = np.vdot(gate_result, odd_y_observable @ gate_result)
    np.testing.assert_allclose(circuit_expectation, expected_expectation, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(gate_expectation, expected_expectation, rtol=1e-06, atol=1e-07)
    assert abs(expected_expectation.real) > 0.03
