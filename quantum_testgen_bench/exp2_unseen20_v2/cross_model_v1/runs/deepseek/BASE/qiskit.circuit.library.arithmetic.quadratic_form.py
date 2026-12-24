# === Segment 0 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _evaluate_quadratic(quadratic, linear, offset, x):
    """Classical value of the quadratic form for binary vector x."""
    n = len(x)
    value = offset
    for j in range(n):
        value += linear[j] * x[j]
        for k in range(n):
            value += quadratic[j][k] * x[j] * x[k]
    return value

def _statevector_of_gate(gate, num_input_qubits, num_result_qubits, x_bits):
    """Build a circuit preparing |x> on input qubits and applying the gate.

    Returns the statevector of the result register (little-endian ordering
    of the result qubits as they appear in the circuit).
    """
    qc = QuantumCircuit(num_input_qubits + num_result_qubits)
    for j, bit in enumerate(x_bits):
        if bit:
            qc.x(j)
    qc.append(gate, range(num_input_qubits + num_result_qubits))
    return Statevector.from_instruction(qc)

def _result_register_state(sv, num_input_qubits, num_result_qubits):
    """Extract the result-register statevector from a full statevector.

    The input register is assumed to be in a computational basis state, so
    the full statevector factorizes.  We return the amplitudes of the result
    register (indexed little-endian over result qubits).
    """
    dim_in = 2 ** num_input_qubits
    dim_res = 2 ** num_result_qubits
    data = sv.data.reshape(dim_res, dim_in)
    col_norms = np.linalg.norm(data, axis=0)
    col = int(np.argmax(col_norms))
    return data[:, col]

def _expected_phase_state(value, num_result_qubits):
    """Expected statevector of the result register after QFT -> phase -> IQFT.

    The circuit applies QFT, then phases exp(2*pi*i * value * 2^i / 2^n) on
    result qubit i, then IQFT.  This maps |0> to |value mod 2^n> (little-endian).
    """
    dim = 2 ** num_result_qubits
    idx = int(round(value)) % dim
    state = np.zeros(dim, dtype=complex)
    state[idx] = 1.0
    return state

def test_required_result_qubits_zero_s0_1():
    n = QuadraticFormGate.required_result_qubits([], [], 0)
    assert n == 1

def test_required_result_qubits_positive_linear_s0_2():
    n = QuadraticFormGate.required_result_qubits([], [1, 1], 0)
    assert n == 3

def test_required_result_qubits_negative_offset_s0_3():
    n = QuadraticFormGate.required_result_qubits([], [], -1)
    assert n == 1

def test_required_result_qubits_negative_large_s0_4():
    n = QuadraticFormGate.required_result_qubits([], [], -4)
    assert n == 3

def test_required_result_qubits_quadratic_s0_5():
    q = [[1, 1], [1, 1]]
    n = QuadraticFormGate.required_result_qubits(q, [], 0)
    assert n == 4

def test_required_result_qubits_mixed_signs_s0_6():
    q = [[1, -1], [-1, 1]]
    l = [1, -1]
    n = QuadraticFormGate.required_result_qubits(q, l, 0)
    assert n == 3

def test_required_result_qubits_static_on_quadratic_form_s0_7():
    q = [[1, 1], [1, 1]]
    assert QuadraticForm.required_result_qubits(q, [], 0) == 4
    assert QuadraticForm.required_result_qubits([], [1, 1], 0) == 3

def test_gate_construction_basic_s0_8():
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
    assert gate.label == 'Q(x)'

def test_gate_construction_defaults_s0_9():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.offset == 0

def test_gate_construction_mismatched_sizes_raises_s0_10():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_gate_construction_explicit_num_result_qubits_s0_11():
    gate = QuadraticFormGate(num_result_qubits=5, linear=[1, 1])
    assert gate.num_result_qubits == 5
    assert gate.num_qubits == 2 + 5

def test_gate_validate_parameter_scalar_s0_12():
    gate = QuadraticFormGate(linear=[1, 2])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(2.5)) == 2.5

def test_gate_validate_parameter_sequence_s0_13():
    gate = QuadraticFormGate(linear=[1, 2])
    seq = [1, 2, 3]
    assert gate.validate_parameter(seq) is seq
    arr = np.array([1.0, 2.0])
    assert gate.validate_parameter(arr) is arr

def test_gate_validate_parameter_nested_sequence_s0_14():
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]])
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested

def test_gate_validate_parameter_invalid_raises_s0_15():
    gate = QuadraticFormGate(linear=[1, 2])
    with pytest.raises(CircuitError):
        gate.validate_parameter([[1, 'bad'], [2, 3]])

def test_gate_definition_qubit_count_s0_16():
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    definition = gate.definition
    assert definition.num_qubits == gate.num_qubits

def test_gate_definition_contains_qft_and_iqft_s0_17():
    gate = QuadraticFormGate(linear=[1, 1], offset=0)
    definition = gate.definition
    names = [inst.operation.name for inst in definition.data]
    assert any(('qft' in n.lower() for n in names))
    assert sum((1 for n in names if 'qft' in n.lower())) >= 2

def test_gate_definition_no_phase_when_zero_s0_18():
    gate = QuadraticFormGate(linear=[0, 0], offset=0)
    definition = gate.definition
    names = [inst.operation.name for inst in definition.data]
    assert not any((n == 'p' for n in names))
    assert not any((n == 'cp' for n in names))
    assert not any((n == 'mcp' for n in names))

def test_gate_definition_has_phase_for_offset_s0_19():
    gate = QuadraticFormGate(linear=[0], offset=1)
    definition = gate.definition
    names = [inst.operation.name for inst in definition.data]
    assert any((n == 'p' for n in names))

def test_gate_definition_has_cp_for_linear_s0_20():
    gate = QuadraticFormGate(linear=[1, 0], offset=0)
    definition = gate.definition
    names = [inst.operation.name for inst in definition.data]
    assert any((n == 'cp' for n in names))

@pytest.mark.parametrize('x_bits', [[0, 0], [1, 0], [0, 1], [1, 1]])
def test_gate_linear_functional_s0_21(x_bits):
    linear = [1, 2]
    quadratic = [[0, 0], [0, 0]]
    offset = 0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    sv = _statevector_of_gate(gate, n_in, n_res, x_bits)
    res_state = _result_register_state(sv, n_in, n_res)
    expected_value = _evaluate_quadratic(quadratic, linear, offset, x_bits)
    expected_state = _expected_phase_state(expected_value, n_res)
    np.testing.assert_allclose(res_state, expected_state, atol=1e-06)

@pytest.mark.parametrize('x_bits', [[0, 0], [1, 0], [0, 1], [1, 1]])
def test_gate_quadratic_functional_s0_22(x_bits):
    quadratic = [[1, 1], [1, 0]]
    linear = [0, 0]
    offset = 0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    sv = _statevector_of_gate(gate, n_in, n_res, x_bits)
    res_state = _result_register_state(sv, n_in, n_res)
    expected_value = _evaluate_quadratic(quadratic, linear, offset, x_bits)
    expected_state = _expected_phase_state(expected_value, n_res)
    np.testing.assert_allclose(res_state, expected_state, atol=1e-06)

@pytest.mark.parametrize('x_bits', [[0, 0], [1, 0], [0, 1], [1, 1]])
def test_gate_offset_functional_s0_23(x_bits):
    quadratic = [[0, 0], [0, 0]]
    linear = [0, 0]
    offset = 3
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    sv = _statevector_of_gate(gate, n_in, n_res, x_bits)
    res_state = _result_register_state(sv, n_in, n_res)
    expected_value = _evaluate_quadratic(quadratic, linear, offset, x_bits)
    expected_state = _expected_phase_state(expected_value, n_res)
    np.testing.assert_allclose(res_state, expected_state, atol=1e-06)

@pytest.mark.parametrize('x_bits', [[0, 0], [1, 0], [0, 1], [1, 1]])
def test_gate_combined_functional_s0_24(x_bits):
    quadratic = [[1, 1], [1, 1]]
    linear = [1, 2]
    offset = 1
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    sv = _statevector_of_gate(gate, n_in, n_res, x_bits)
    res_state = _result_register_state(sv, n_in, n_res)
    expected_value = _evaluate_quadratic(quadratic, linear, offset, x_bits)
    expected_state = _expected_phase_state(expected_value, n_res)
    np.testing.assert_allclose(res_state, expected_state, atol=1e-06)

def test_gate_single_qubit_linear_s0_25():
    gate = QuadraticFormGate(linear=[1], offset=0)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    for x in [0, 1]:
        sv = _statevector_of_gate(gate, n_in, n_res, [x])
        res_state = _result_register_state(sv, n_in, n_res)
        expected = _expected_phase_state(x, n_res)
        np.testing.assert_allclose(res_state, expected, atol=1e-06)

def test_gate_zero_form_identity_on_result_s0_26():
    gate = QuadraticFormGate(linear=[0, 0], offset=0)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    for x_bits in [[0, 0], [1, 0], [0, 1], [1, 1]]:
        sv = _statevector_of_gate(gate, n_in, n_res, x_bits)
        res_state = _result_register_state(sv, n_in, n_res)
        expected = _expected_phase_state(0, n_res)
        np.testing.assert_allclose(res_state, expected, atol=1e-06)

def test_quadratic_form_construction_basic_s0_27():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert qf.num_qubits == 2 + QuadraticForm.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)

def test_quadratic_form_construction_defaults_s0_28():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm()
    assert qf.num_qubits == 2

def test_quadratic_form_mismatched_sizes_raises_s0_29():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_quadratic_form_parameterized_without_num_result_raises_s0_30():
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(linear=[theta])

def test_quadratic_form_parameterized_with_num_result_ok_s0_31():
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, linear=[theta])
    assert qf.num_qubits == 1 + 3
    assert len(qf.parameters) == 1

def test_quadratic_form_little_endian_flag_s0_32():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf_le = QuadraticForm(linear=[1, 2], offset=1, little_endian=True)
        qf_be = QuadraticForm(linear=[1, 2], offset=1, little_endian=False)
    assert qf_le.num_qubits == qf_be.num_qubits

def test_quadratic_form_functional_linear_s0_33():
    """Verify the deprecated QuadraticForm circuit produces the same result
    as the gate for a simple linear form."""
    linear = [1, 2]
    quadratic = [[0, 0], [0, 0]]
    offset = 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    n_in = 2
    n_res = qf.num_qubits - n_in
    for x_bits in [[0, 0], [1, 0], [0, 1], [1, 1]]:
        qc = QuantumCircuit(n_in + n_res)
        for j, bit in enumerate(x_bits):
            if bit:
                qc.x(j)
        qc.compose(qf, inplace=True)
        sv = Statevector.from_instruction(qc)
        res_state = _result_register_state(sv, n_in, n_res)
        expected_value = _evaluate_quadratic(quadratic, linear, offset, x_bits)
        expected_state = _expected_phase_state(expected_value, n_res)
        np.testing.assert_allclose(res_state, expected_state, atol=1e-06)

def test_quadratic_form_functional_quadratic_s0_34():
    quadratic = [[1, 1], [1, 0]]
    linear = [0, 0]
    offset = 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    n_in = 2
    n_res = qf.num_qubits - n_in
    for x_bits in [[0, 0], [1, 0], [0, 1], [1, 1]]:
        qc = QuantumCircuit(n_in + n_res)
        for j, bit in enumerate(x_bits):
            if bit:
                qc.x(j)
        qc.compose(qf, inplace=True)
        sv = Statevector.from_instruction(qc)
        res_state = _result_register_state(sv, n_in, n_res)
        expected_value = _evaluate_quadratic(quadratic, linear, offset, x_bits)
        expected_state = _expected_phase_state(expected_value, n_res)
        np.testing.assert_allclose(res_state, expected_state, atol=1e-06)

def test_quadratic_form_functional_offset_s0_35():
    quadratic = [[0, 0], [0, 0]]
    linear = [0, 0]
    offset = 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    n_in = 2
    n_res = qf.num_qubits - n_in
    for x_bits in [[0, 0], [1, 0], [0, 1], [1, 1]]:
        qc = QuantumCircuit(n_in + n_res)
        for j, bit in enumerate(x_bits):
            if bit:
                qc.x(j)
        qc.compose(qf, inplace=True)
        sv = Statevector.from_instruction(qc)
        res_state = _result_register_state(sv, n_in, n_res)
        expected_value = _evaluate_quadratic(quadratic, linear, offset, x_bits)
        expected_state = _expected_phase_state(expected_value, n_res)
        np.testing.assert_allclose(res_state, expected_state, atol=1e-06)

def test_gate_empty_quadratic_and_linear_s0_36():
    gate = QuadraticFormGate(quadratic=[], linear=[], offset=0)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2

def test_gate_negative_coefficients_s0_37():
    quadratic = [[0, -1], [-1, 0]]
    linear = [-1, 0]
    offset = 0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    for x_bits in [[0, 0], [1, 0], [0, 1], [1, 1]]:
        sv = _statevector_of_gate(gate, n_in, n_res, x_bits)
        res_state = _result_register_state(sv, n_in, n_res)
        expected_value = _evaluate_quadratic(quadratic, linear, offset, x_bits)
        expected_state = _expected_phase_state(expected_value, n_res)
        np.testing.assert_allclose(res_state, expected_state, atol=1e-06)

def test_gate_diagonal_quadratic_contributes_to_linear_s0_38():
    """Diagonal quadratic entries are added to the linear coefficient."""
    q_diag = [[1, 0], [0, 2]]
    l_zero = [0, 0]
    l_equiv = [1, 2]
    gate_diag = QuadraticFormGate(quadratic=q_diag, linear=l_zero, offset=0)
    gate_lin = QuadraticFormGate(quadratic=[[0, 0], [0, 0]], linear=l_equiv, offset=0)
    assert gate_diag.num_result_qubits == gate_lin.num_result_qubits
    for x_bits in [[0, 0], [1, 0], [0, 1], [1, 1]]:
        sv_d = _statevector_of_gate(gate_diag, 2, gate_diag.num_result_qubits, x_bits)
        sv_l = _statevector_of_gate(gate_lin, 2, gate_lin.num_result_qubits, x_bits)
        res_d = _result_register_state(sv_d, 2, gate_diag.num_result_qubits)
        res_l = _result_register_state(sv_l, 2, gate_lin.num_result_qubits)
        np.testing.assert_allclose(res_d, res_l, atol=1e-06)

def test_gate_three_input_qubits_s0_39():
    quadratic = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    linear = [1, 0, 1]
    offset = 0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    assert n_in == 3
    rng = np.random.default_rng(42)
    for _ in range(4):
        x_bits = rng.integers(0, 2, size=3).tolist()
        sv = _statevector_of_gate(gate, n_in, n_res, x_bits)
        res_state = _result_register_state(sv, n_in, n_res)
        expected_value = _evaluate_quadratic(quadratic, linear, offset, x_bits)
        expected_state = _expected_phase_state(expected_value, n_res)
        np.testing.assert_allclose(res_state, expected_state, atol=1e-06)

def test_gate_definition_is_cached_s0_40():
    gate = QuadraticFormGate(linear=[1, 1])
    d1 = gate.definition
    d2 = gate.definition
    assert d1 is d2

def test_gate_parameter_expression_in_definition_s0_41():
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, linear=[theta])
    assert len(gate.definition.parameters) == 1
    assert theta in gate.definition.parameters

# === Segment 1 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _evaluate_quadratic_s1(quadratic, linear, offset, x):
    """Classical value of the quadratic form for binary vector x."""
    n = len(x)
    value = offset
    for j in range(n):
        value += linear[j] * x[j]
        for k in range(n):
            value += quadratic[j][k] * x[j] * x[k]
    return value

def _statevector_of_gate_s1(gate, num_input_qubits, num_result_qubits, x_bits):
    """Build a circuit preparing |x> on input qubits and applying the gate.

    Returns the statevector of the result register (little-endian ordering
    of the result qubits as they appear in the circuit).
    """
    qc = QuantumCircuit(num_input_qubits + num_result_qubits)
    for j, bit in enumerate(x_bits):
        if bit:
            qc.x(j)
    qc.append(gate, range(num_input_qubits + num_result_qubits))
    return Statevector.from_instruction(qc)

def _result_register_state_s1(sv, num_input_qubits, num_result_qubits):
    """Extract the result-register statevector from a full statevector.

    The input register is assumed to be in a computational basis state, so
    the full statevector factorizes.  We return the amplitudes of the result
    register (indexed little-endian over result qubits).
    """
    dim_in = 2 ** num_input_qubits
    dim_res = 2 ** num_result_qubits
    data = sv.data.reshape(dim_res, dim_in)
    col_norms = np.linalg.norm(data, axis=0)
    col = int(np.argmax(col_norms))
    return data[:, col]

def _expected_phase_state_s1(value, num_result_qubits):
    """Expected statevector of the result register after QFT -> phase -> IQFT.

    The circuit applies QFT, then phases exp(2*pi*i * value * 2^i / 2^n) on
    result qubit i, then IQFT.  This maps |0> to |value mod 2^n> (little-endian).
    """
    dim = 2 ** num_result_qubits
    idx = int(round(value)) % dim
    state = np.zeros(dim, dtype=complex)
    state[idx] = 1.0
    return state

def _flatten_definition_names(definition):
    """Collect operation names from a circuit definition, recursing into
    nested instruction definitions so that composite gates (e.g. a QFT
    sub-circuit) are detected regardless of how they are wrapped."""
    names = []
    for inst in definition.data:
        op = inst.operation
        names.append(op.name)
        sub = getattr(op, 'definition', None)
        if sub is not None:
            names.extend(_flatten_definition_names(sub))
    return names

def test_quadratic_form_has_qft_structure_s1_1():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(linear=[1, 1], offset=0)
    names = _flatten_definition_names(qf)
    assert any(('qft' in n.lower() for n in names))

# === Segment 2 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _evaluate_quadratic_s2(quadratic, linear, offset, x):
    """Classical value of the quadratic form for binary vector x."""
    n = len(x)
    value = offset
    for j in range(n):
        value += linear[j] * x[j]
        for k in range(n):
            value += quadratic[j][k] * x[j] * x[k]
    return value

def _statevector_of_gate_s2(gate, num_input_qubits, num_result_qubits, x_bits):
    """Build a circuit preparing |x> on input qubits and applying the gate.

    Returns the statevector of the result register (little-endian ordering
    of the result qubits as they appear in the circuit).
    """
    qc = QuantumCircuit(num_input_qubits + num_result_qubits)
    for j, bit in enumerate(x_bits):
        if bit:
            qc.x(j)
    qc.append(gate, range(num_input_qubits + num_result_qubits))
    return Statevector.from_instruction(qc)

def _result_register_state_s2(sv, num_input_qubits, num_result_qubits):
    """Extract the result-register statevector from a full statevector.

    The input register is assumed to be in a computational basis state, so
    the full statevector factorizes.  We return the amplitudes of the result
    register (indexed little-endian over result qubits).
    """
    dim_in = 2 ** num_input_qubits
    dim_res = 2 ** num_result_qubits
    data = sv.data.reshape(dim_res, dim_in)
    col_norms = np.linalg.norm(data, axis=0)
    col = int(np.argmax(col_norms))
    return data[:, col]

def _expected_phase_state_s2(value, num_result_qubits):
    """Expected statevector of the result register after QFT -> phase -> IQFT.

    The circuit applies QFT, then phases exp(2*pi*i * value * 2^i / 2^n) on
    result qubit i, then IQFT.  This maps |0> to |value mod 2^n> (little-endian).
    """
    dim = 2 ** num_result_qubits
    idx = int(round(value)) % dim
    state = np.zeros(dim, dtype=complex)
    state[idx] = 1.0
    return state

def _flatten_definition_names_s2(definition):
    """Collect operation names from a circuit definition, recursing into
    nested instruction definitions so that composite gates (e.g. a QFT
    sub-circuit) are detected regardless of how they are wrapped."""
    names = []
    for inst in definition.data:
        op = inst.operation
        names.append(op.name)
        sub = getattr(op, 'definition', None)
        if sub is not None:
            names.extend(_flatten_definition_names_s2(sub))
    return names

def test_gate_definition_has_mcp_for_quadratic_s2_1():
    gate = QuadraticFormGate(quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0)
    definition = gate.definition
    names = _flatten_definition_names_s2(definition)
    assert any((n in ('mcp', 'cp') for n in names))
