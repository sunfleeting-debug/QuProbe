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

# === Segment 3 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _reference_quadratic_form_matrix(quadratic, linear, offset, num_result_qubits, num_input_qubits, little_endian=True):
    """First-principles reference unitary for the quadratic form circuit.

    The circuit maps |x>|0> -> |x>|f(x) mod 2^n> where
        f(x) = offset + sum_j linear_j x_j + sum_{j,k} quadratic[j][k] x_j x_k
    (with the diagonal counted once and off-diagonal symmetrized as
    quadratic[j][k] + quadratic[k][j]).
    """
    n_in = num_input_qubits
    n_res = num_result_qubits
    dim_in = 2 ** n_in
    dim_res = 2 ** n_res
    dim = dim_in * dim_res
    U = np.zeros((dim, dim), dtype=complex)
    quad = np.asarray(quadratic, dtype=float) if quadratic is not None and len(quadratic) else None
    lin = np.asarray(linear, dtype=float) if linear is not None and len(linear) else None
    for x in range(dim_in):
        bits = [x >> j & 1 for j in range(n_in)]
        val = float(offset)
        if lin is not None:
            for j in range(n_in):
                val += lin[j] * bits[j]
        if quad is not None:
            for j in range(n_in):
                val += quad[j][j] * bits[j]
                for k in range(j + 1, n_in):
                    val += (quad[j][k] + quad[k][j]) * bits[j] * bits[k]
        res_val = int(round(val)) % dim_res
        col = x * dim_res + 0
        row = x * dim_res + res_val
        U[row, col] = 1.0
    return U

def _quadratic_form_unitary(gate_or_circuit):
    """Return the unitary of a QuadraticFormGate or QuadraticForm circuit."""
    if isinstance(gate_or_circuit, QuadraticFormGate):
        qc = QuantumCircuit(gate_or_circuit.num_qubits)
        qc.append(gate_or_circuit, range(gate_or_circuit.num_qubits))
        return Operator(qc).data
    return Operator(gate_or_circuit).data

def test_qsc_r1_validate_parameter_accepts_scalar_types_s3_1():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(2.25)) == 2.25
    p = Parameter('theta')
    assert gate.validate_parameter(p) is p

def test_qsc_r1_validate_parameter_accepts_flat_and_nested_sequences_s3_2():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0)
    flat = [1, 2, 3]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) == nested
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = gate.validate_parameter(arr)
    np.testing.assert_allclose(out, arr)

def test_qsc_r1_validate_parameter_rejects_bad_nested_sequence_s3_3():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0)
    bad = [[1, 'bad'], [2, 3]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r1_validate_parameter_rejects_unsupported_object_s3_4():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

def test_qsc_r1_required_result_qubits_exact_values_s3_5():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 1) == 2
    assert QuadraticFormGate.required_result_qubits([], [], 3) == 3
    assert QuadraticFormGate.required_result_qubits([], [], 4) == 4
    assert QuadraticFormGate.required_result_qubits([], [], -1) == 1
    assert QuadraticFormGate.required_result_qubits([], [], -2) == 2
    assert QuadraticFormGate.required_result_qubits([], [], -4) == 3

def test_qsc_r1_required_result_qubits_quadratic_and_linear_s3_6():
    assert QuadraticFormGate.required_result_qubits([], [1, 1], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[1, 1], [1, 1]], [], 0) == 4
    assert QuadraticFormGate.required_result_qubits([[1, -1], [-1, 1]], [], 0) == 3
    assert QuadraticForm.required_result_qubits([[1, 1], [1, 1]], [], 0) == 4

def test_qsc_r1_gate_define_is_unitary_s3_7():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 1], [1, 1]], linear=[1, 1], offset=1)
    U = _quadratic_form_unitary(gate)
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_circuit_little_endian_false_s3_8():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf_le = QuadraticForm(num_result_qubits=2, quadratic=None, linear=[1, 0], offset=0, little_endian=True)
        qf_be = QuadraticForm(num_result_qubits=2, quadratic=None, linear=[1, 0], offset=0, little_endian=False)
    U_le = Operator(qf_le).data
    U_be = Operator(qf_be).data
    d = U_le.shape[0]
    np.testing.assert_allclose(U_le @ U_le.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_be @ U_be.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    assert not np.allclose(U_le, U_be, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_mismatched_quadratic_linear_raises_s3_9():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_circuit_mismatched_quadratic_linear_raises_s3_10():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_circuit_parameterized_without_num_result_raises_s3_11():
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=None, linear=[theta], offset=0)

def test_qsc_r1_circuit_parameterized_offset_without_num_result_raises_s3_12():
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=None, linear=None, offset=theta)

def test_qsc_r1_gate_attributes_and_num_qubits_s3_13():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0, label='myQ')
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 4
    assert gate.label == 'myQ'
    assert gate.name == 'QuadraticForm'

def test_qsc_r1_gate_default_num_result_qubits_s3_14():
    gate = QuadraticFormGate(quadratic=None, linear=[1, 1], offset=0)
    assert gate.num_result_qubits == 3
    assert gate.num_input_qubits == 2
    assert gate.num_qubits == 5

def test_qsc_r1_gate_empty_inputs_defaults_s3_15():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.offset == 0

def test_qsc_r1_gate_definition_contains_qft_and_iqft_s3_16():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0)
    definition = gate.definition
    assert definition is not None
    names = [inst.operation.name for inst in definition.data]
    assert any(('qft' in n.lower() for n in names))
    assert any(('qft' in n.lower() and 'dg' in n.lower() for n in names))

def test_qsc_r1_gate_definition_qubit_count_s3_17():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0)
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_r1_gate_inverse_roundtrip_s3_18():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 1], [1, 0]], linear=[1, 0], offset=1)
    U = _quadratic_form_unitary(gate)
    U_inv = _quadratic_form_unitary(gate.inverse())
    d = U.shape[0]
    np.testing.assert_allclose(U @ U_inv, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_fractional_linear_produces_phase_s3_19():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[0.5, 0], offset=0)
    U = _quadratic_form_unitary(gate)
    assert np.max(np.abs(U.imag)) > 1e-06
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_fractional_offset_produces_phase_s3_20():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=0.25)
    U = _quadratic_form_unitary(gate)
    assert np.max(np.abs(U.imag)) > 1e-06
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _reference_quadratic_form_phase(quadratic, linear, offset, x_bits):
    """First-principles reference: f(x) = offset + sum l_i x_i + sum_{i,j} q_ij x_i x_j."""
    n = len(x_bits)
    value = float(offset)
    for i in range(n):
        value += float(linear[i]) * x_bits[i]
    for i in range(n):
        for j in range(n):
            value += float(quadratic[i][j]) * x_bits[i] * x_bits[j]
    return value

def _reference_quadratic_form_unitary(quadratic, linear, offset, num_result_qubits):
    """Build the exact reference unitary of the quadratic form on input+result qubits.

    The circuit maps |x>|0> -> |x>|f(x) mod 2^num_result_qubits> (little-endian result).
    """
    n_in = max(1, len(linear), len(quadratic))
    n_res = num_result_qubits
    dim_in = 2 ** n_in
    dim_res = 2 ** n_res
    dim = dim_in * dim_res
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim_in):
        x_bits = [x >> i & 1 for i in range(n_in)]
        f = _reference_quadratic_form_phase(quadratic, linear, offset, x_bits)
        res_val = int(round(f)) % dim_res
        col = x * dim_res + 0
        row = x * dim_res + res_val
        U[row, col] = 1.0
    return U

def _check_gate_against_reference(quadratic, linear, offset, n_res):
    """Helper: build gate, evolve all computational basis inputs, compare to reference."""
    gate = QuadraticFormGate(num_result_qubits=n_res, quadratic=quadratic, linear=linear, offset=offset)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    U_ref = _reference_quadratic_form_unitary(quadratic, linear, offset, n_res)
    n_in = max(1, len(linear), len(quadratic))
    dim_res = 2 ** n_res
    for x in range(2 ** n_in):
        col = x * dim_res
        init = np.zeros(2 ** gate.num_qubits, dtype=complex)
        init[col] = 1.0
        sv = Statevector(init).evolve(qc)
        np.testing.assert_allclose(sv.data, U_ref[:, col], rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_init_line116_parameterized_raises_s4_1():
    """Line 116: parameterized quadratic/linear/offset with num_result_qubits=None raises."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[theta, 0], [0, 0]], linear=[0, 0], offset=0)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[0, 0], [0, 0]], linear=[theta, 0], offset=0)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=theta)

def test_qsc_r2_quadratic_form_init_line116_nonparameterized_ok_s4_2():
    """Line 116: non-parameterized inputs with num_result_qubits=None compute result qubits."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    expected = QuadraticForm.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)
    assert qf.num_qubits == 2 + expected
    assert len(qf.qregs) == 2
    assert qf.qregs[0].size == 2
    assert qf.qregs[1].size == expected

def test_qsc_r2_quadratic_form_init_line116_parameterized_with_explicit_result_qubits_s4_3():
    """Line 116: parameterized inputs are allowed when num_result_qubits is explicit."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0], [0, 0]], linear=[0, 0], offset=0)
    assert qf.num_qubits == 2 + 3
    assert qf.qregs[1].size == 3

def test_qsc_r2_quadratic_form_init_line116_mismatched_sizes_raises_s4_4():
    """Line 98: mismatching quadratic/linear sizes raise ValueError."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1, 1])

def test_qsc_r2_quadratic_form_gate_validate_parameter_contracts_s4_5():
    """validate_parameter accepts scalars, sequences, and rejects nested invalid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    flat = [1, 2, 3]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) == nested
    bad = [[1, 'bad'], [2, 3]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r2_quadratic_form_gate_definition_adjoint_roundtrip_s4_6():
    """Applying the gate then its inverse recovers the original state."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    offset = 0
    n_res = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(num_result_qubits=n_res, quadratic=quadratic, linear=linear, offset=offset)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    qc.append(gate.inverse(), range(gate.num_qubits))
    dim = 2 ** gate.num_qubits
    rng = np.random.default_rng(42)
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    sv = Statevector(psi).evolve(qc)
    np.testing.assert_allclose(sv.data, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_gate_definition_all_zero_s4_7():
    """Differential cross-check with all-zero quadratic/linear/offset."""
    quadratic = [[0, 0], [0, 0]]
    linear = [0, 0]
    offset = 0
    n_res = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    _check_gate_against_reference(quadratic, linear, offset, n_res)
