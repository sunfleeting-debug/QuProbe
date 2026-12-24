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
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Pauli, Statevector

def test_qsc_noobs_r1_fractional_cross_term_has_correct_complex_phase_semantics_s1_1():
    cross_coefficient = 0.11 + 0.62
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[0.0, 0.11], [0.62, 0.0]], linear=None, offset=0)
    unitary = Operator(gate).data
    theta = np.pi * cross_coefficient
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    phase = np.diag([1.0, np.exp(1j * theta)])
    active_result_block = hadamard @ phase @ hadamard
    reference = np.zeros((8, 8), dtype=complex)
    for x in range(4):
        block = active_result_block if x == 3 else np.eye(2, dtype=complex)
        for y_in in range(2):
            for y_out in range(2):
                reference[x + (y_out << 2), x + (y_in << 2)] = block[y_out, y_in]
    overlap = abs(np.trace(reference.conj().T @ unitary)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(unitary))) > 0.1
    assert np.linalg.norm(unitary - unitary.conj().T) > 0.5
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    actual = unitary @ psi
    expected = reference @ psi
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_inverse_is_adjoint_and_recovers_phase_rich_state_s1_2():
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[0.0, 0.11], [0.62, 0.0]], linear=None, offset=0)
    unitary = Operator(gate).data
    inverse = Operator(gate.inverse()).data
    np.testing.assert_allclose(inverse, unitary.conj().T, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(inverse @ unitary, np.eye(8), rtol=1e-07, atol=1e-08)
    assert np.linalg.norm(inverse - unitary) > 0.5
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    recovered = inverse @ (unitary @ psi)
    np.testing.assert_allclose(np.outer(recovered, recovered.conj()), np.outer(psi, psi.conj()), rtol=1e-07, atol=1e-08)
    odd_y = Pauli('YII').to_matrix()
    np.testing.assert_allclose(np.vdot(recovered, odd_y @ recovered), np.vdot(psi, odd_y @ psi), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_required_result_qubits_covers_signed_coefficient_bounds_s1_3():
    quadratic = [[-2, 1], [2, 3]]
    linear = [-3, 2]
    offset = -1
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == 5
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [7], 0) == 4
    assert QuadraticFormGate.required_result_qubits([], [-8], 0) == 4
    fractional = QuadraticFormGate.required_result_qubits([[-2.5, 1.25], [0.75, 3.5]], [-1.5, 2.0], -0.5)
    assert fractional == 5

def test_qsc_noobs_r1_default_gate_definition_is_exact_identity_s1_4():
    gate = QuadraticFormGate(label='empty-form')
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.label == 'empty-form'
    result = gate._define()
    assert result is None
    np.testing.assert_allclose(Operator(gate.definition).data, np.eye(4, dtype=complex), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_validate_parameter_accepts_all_documented_real_forms_s1_5():
    gate = QuadraticFormGate(num_result_qubits=1)
    theta = Parameter('theta')
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(-0.375) == -0.375
    np_integer = np.int64(-7)
    np_float = np.float64(0.125)
    assert gate.validate_parameter(np_integer) is np_integer
    assert gate.validate_parameter(np_float) is np_float
    assert gate.validate_parameter(theta) is theta
    flat = [1, np.float64(0.25), theta]
    nested = ((1, theta), (np.int64(-2), np.float64(0.75)))
    array = np.array([1.25, -2.5], dtype=float)
    empty = []
    assert gate.validate_parameter(flat) is flat
    assert gate.validate_parameter(nested) is nested
    assert gate.validate_parameter(array) is array
    assert gate.validate_parameter(empty) is empty

def test_qsc_noobs_r1_validate_parameter_rejects_invalid_nested_values_s1_6():
    gate = QuadraticFormGate(num_result_qubits=1)
    with pytest.raises(CircuitError, match="Invalid parameter type <class 'list'> for QuadraticFormGate"):
        gate.validate_parameter([[1, 2], [3, 'bad']])

def test_qsc_noobs_r1_constructors_reject_mismatched_quadratic_and_linear_sizes_s1_7():
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
            QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_noobs_r1_deprecated_circuit_requires_explicit_width_for_parameters_s1_8():
    theta = Parameter('theta')
    parameterized_forms = [{'quadratic': [[theta]], 'linear': [0], 'offset': 0}, {'quadratic': [[0]], 'linear': [theta], 'offset': 0}, {'quadratic': [[0]], 'linear': [0], 'offset': theta}]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for form in parameterized_forms:
            with pytest.raises(ValueError, match='number of result qubits is not specified'):
                QuadraticForm(num_result_qubits=None, **form)

def test_qsc_noobs_r1_parameter_binding_matches_numeric_gate_on_complex_input_s1_9():
    quadratic_parameter = Parameter('a')
    linear_parameter = Parameter('b')
    offset_parameter = Parameter('c')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        parameterized = QuadraticForm(num_result_qubits=2, quadratic=[[quadratic_parameter]], linear=[linear_parameter], offset=offset_parameter)
    values = {quadratic_parameter: 0.75, linear_parameter: -1.25, offset_parameter: 0.5}
    bound = parameterized.assign_parameters(values)
    numeric_gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.75]], linear=[-1.25], offset=0.5)
    initial = np.zeros(8, dtype=complex)
    initial[0] = 0.6
    initial[1] = 0.8 * np.exp(1j * np.pi / 3)
    actual = Statevector(initial).evolve(bound).data
    expected = Statevector(initial).evolve(numeric_gate).data
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-07, atol=1e-08)
    odd_y = Pauli('IIY').to_matrix()
    actual_y = np.vdot(actual, odd_y @ actual)
    expected_y = np.vdot(expected, odd_y @ expected)
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-07, atol=1e-08)
    assert abs(expected_y) > 0.0001

# === Segment 2 ===
import itertools
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Pauli, Statevector

def test_qsc_noobs_r1_gate_matches_first_principles_modular_addition_s2_1():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[-2]], linear=[3], offset=1, label='asymmetric-cost')
    unitary = Operator(gate).data
    reference = np.zeros((8, 8), dtype=complex)
    for x in range(2):
        value = 1 + x
        for y in range(4):
            source = x + (y << 1)
            destination = x + ((y + value) % 4 << 1)
            reference[destination, source] = 1.0
    overlap = abs(np.trace(reference.conj().T @ unitary)) / unitary.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-07, atol=1e-08)
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    actual_state = unitary @ psi
    expected_state = reference @ psi
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=1e-07, atol=1e-08)
    odd_y = Pauli('IIY').to_matrix()
    np.testing.assert_allclose(np.vdot(actual_state, odd_y @ actual_state), np.vdot(expected_state, odd_y @ expected_state), rtol=1e-07, atol=1e-08)
    actual_transfer = []
    expected_transfer = []
    for label in map(''.join, itertools.product('IXYZ', repeat=3)):
        pauli = Pauli(label).to_matrix()
        actual_transfer.append(np.real(np.trace(unitary.conj().T @ odd_y @ unitary @ pauli)) / 8)
        expected_transfer.append(np.real(np.trace(reference.conj().T @ odd_y @ reference @ pauli)) / 8)
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.linalg.norm(expected_transfer), 1.0, atol=1e-08)
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'asymmetric-cost'
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2

def test_qsc_noobs_r1_deprecated_circuit_endianness_encodes_expected_bit_order_s2_2():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        little_endian = QuadraticForm(num_result_qubits=2, quadratic=None, linear=None, offset=1, little_endian=True)
        big_endian = QuadraticForm(num_result_qubits=2, quadratic=None, linear=None, offset=1, little_endian=False)
    initial = Statevector.from_int(0, 8)
    little_state = initial.evolve(little_endian).data
    big_state = initial.evolve(big_endian).data
    expected_little = np.zeros(8, dtype=complex)
    expected_little[2] = 1
    expected_big = np.zeros(8, dtype=complex)
    expected_big[4] = 1
    np.testing.assert_allclose(np.outer(little_state, little_state.conj()), np.outer(expected_little, expected_little.conj()), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.outer(big_state, big_state.conj()), np.outer(expected_big, expected_big.conj()), rtol=1e-07, atol=1e-08)

# === Segment 3 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Gate, Parameter
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_qsc_noobs_r2_legacy_rejects_each_parameterized_auto_width_source_s3_1():
    theta = Parameter('theta')
    cases = [([[theta]], [0], None), ([[0]], [theta], None), ([[0]], [0], theta)]
    expected_message = 'If the number of result qubits is not specified, the quadratic form matrices/vectors/offset may not be parameterized.'
    for quadratic, linear, offset in cases:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(ValueError) as exc_info:
                QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=offset)
        assert str(exc_info.value) == expected_message

def test_qsc_noobs_r2_gate_and_legacy_match_asymmetric_quadratic_truth_table_s3_2():
    quadratic = np.array([[0, 1], [2, 1]], dtype=int)
    linear = np.array([1, -1], dtype=int)
    offset = 1
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        legacy = QuadraticForm(num_result_qubits=1, quadratic=quadratic, linear=linear, offset=offset)
    amplitudes = np.array([0.31, 0.47 * np.exp(0.37j), 0.53 * np.exp(-0.61j), 0.63 * np.exp(1.11j)], dtype=complex)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(8, dtype=complex)
    initial[:4] = amplitudes
    outputs = []
    expected = np.zeros(8, dtype=complex)
    for x_integer in range(4):
        bits = np.array([x_integer >> qubit & 1 for qubit in range(2)], dtype=int)
        value = int(offset + linear @ bits + bits @ quadratic @ bits)
        result = value % 2
        outputs.append(result)
        expected[x_integer + 4 * result] = amplitudes[x_integer]
    assert outputs == [1, 0, 1, 1]
    gate_output = Statevector(initial).evolve(gate).data
    legacy_output = Statevector(initial).evolve(legacy).data
    expected_projector = np.outer(expected, expected.conj())
    gate_projector = np.outer(gate_output, gate_output.conj())
    legacy_projector = np.outer(legacy_output, legacy_output.conj())
    np.testing.assert_allclose(gate_projector, expected_projector, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(legacy_projector, expected_projector, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(gate_projector, legacy_projector, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(gate_output) ** 2, np.abs(expected) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_validate_parameter_fallback_uses_gate_contract_s3_3():
    gate = QuadraticFormGate(num_result_qubits=1)
    unsupported = object()
    with pytest.raises(CircuitError) as exc_info:
        gate.validate_parameter(unsupported)
    message = str(exc_info.value).lower()
    assert 'invalid' in message
    assert 'param' in message
    assert 'object' in message
    assert 'quadraticform' in message

def test_qsc_noobs_r2_validate_parameter_delegates_unknown_types_to_superclass_s3_4(monkeypatch):
    gate = QuadraticFormGate(num_result_qubits=1)
    unsupported = object()
    sentinel = object()
    calls = []

    def fake_gate_validate_parameter(self, parameter):
        calls.append((self, parameter))
        return sentinel
    monkeypatch.setattr(Gate, 'validate_parameter', fake_gate_validate_parameter)
    result = gate.validate_parameter(unsupported)
    assert result is sentinel
    assert calls == [(gate, unsupported)]
