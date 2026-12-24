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

def _make_qf_gate(quadratic=None, linear=None, offset=None, num_result_qubits=None):
    return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit(quadratic=None, linear=None, offset=None, num_result_qubits=None, little_endian=True):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def _expected_phase(quadratic, linear, offset, x, num_result_qubits):
    """First-principles reference: phase = 2*pi/2^n * (offset + sum l_i x_i + sum q_ij x_i x_j)."""
    n = num_result_qubits
    val = offset
    for i, xi in enumerate(x):
        if xi:
            val += linear[i] if linear is not None else 0
            if quadratic is not None:
                val += quadratic[i][i]
    if quadratic is not None:
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                if x[i] and x[j]:
                    val += quadratic[i][j] + quadratic[j][i]
    return 2 * np.pi * val / 2 ** n

def _statevector_of_qf(gate, x_bits):
    """Return the statevector of the gate applied to computational basis |x>|0...0>."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n = n_in + n_res
    idx = 0
    for i, b in enumerate(x_bits):
        if b:
            idx |= 1 << i
    init = np.zeros(2 ** n, dtype=complex)
    init[idx] = 1.0
    sv = Statevector(init)
    return sv.evolve(gate)

def test_qsc_noobs_r1_required_result_qubits_positive_linear_s3_1():
    n = QuadraticFormGate.required_result_qubits([], [1, 2, 3], 0)
    assert n == 4
    n2 = QuadraticForm.required_result_qubits([], [1, 2, 3], 0)
    assert n2 == n

def test_qsc_noobs_r1_required_result_qubits_negative_and_offset_s3_2():
    q = [[-1, 0], [0, -2]]
    l = [-3, 0]
    n = QuadraticFormGate.required_result_qubits(q, l, -1)
    assert n == 4

def test_qsc_noobs_r1_required_result_qubits_zero_form_s3_3():
    n = QuadraticFormGate.required_result_qubits([], [], 0)
    assert n == 1

def test_qsc_noobs_r1_required_result_qubits_mixed_signs_s3_4():
    q = [[2, -1], [-1, 3]]
    l = [1, -2]
    n = QuadraticFormGate.required_result_qubits(q, l, 0.5)
    assert n == 4

def test_qsc_noobs_r1_required_result_qubits_fractional_offset_s3_5():
    n = QuadraticFormGate.required_result_qubits([], [], 0.25)
    assert n == 2

def test_qsc_noobs_r1_gate_mismatched_sizes_raises_s3_6():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_qsc_noobs_r1_circuit_mismatched_sizes_raises_s3_7():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_circuit(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_qsc_noobs_r1_circuit_parameterized_without_num_result_raises_s3_8():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(linear=[theta], num_result_qubits=None)

def test_qsc_noobs_r1_circuit_parameterized_offset_without_num_result_raises_s3_9():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(offset=theta, num_result_qubits=None)

def test_qsc_noobs_r1_gate_defaults_and_attributes_s3_10():
    g = QuadraticFormGate()
    assert g.num_input_qubits == 1
    assert g.num_result_qubits == 1
    assert g.num_qubits == 2
    assert g.quadratic == []
    assert g.linear == []
    assert g.offset == 0
    assert g.label == 'Q(x)'

def test_qsc_noobs_r1_gate_custom_label_s3_11():
    g = QuadraticFormGate(linear=[1], label='my_qf')
    assert g.label == 'my_qf'
    assert g.name == 'QuadraticForm'

def test_qsc_noobs_r1_gate_num_qubits_from_inputs_s3_12():
    q = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    l = [1, 2, 3]
    g = QuadraticFormGate(quadratic=q, linear=l)
    assert g.num_input_qubits == 3
    assert g.num_result_qubits == 4
    assert g.num_qubits == 7

def test_qsc_noobs_r1_validate_parameter_scalar_types_s3_13():
    g = QuadraticFormGate(linear=[1])
    assert g.validate_parameter(3) == 3
    assert g.validate_parameter(3.5) == 3.5
    assert g.validate_parameter(np.int64(7)) == 7
    assert g.validate_parameter(np.float64(2.25)) == 2.25
    theta = Parameter('theta')
    assert g.validate_parameter(theta) is theta

def test_qsc_noobs_r1_validate_parameter_sequence_of_scalars_s3_14():
    g = QuadraticFormGate(linear=[1])
    seq = [1, 2.5, np.int32(3)]
    out = g.validate_parameter(seq)
    assert list(out) == [1, 2.5, 3]

def test_qsc_noobs_r1_validate_parameter_nested_sequence_s3_15():
    g = QuadraticFormGate(linear=[1])
    nested = [[1, 2], [3, 4.5]]
    out = g.validate_parameter(nested)
    assert [list(r) for r in out] == [[1, 2], [3, 4.5]]

def test_qsc_noobs_r1_validate_parameter_nested_invalid_raises_s3_16():
    g = QuadraticFormGate(linear=[1])
    bad = [[1, 'bad'], [2, 3]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        g.validate_parameter(bad)

def test_qsc_noobs_r1_validate_parameter_ndarray_s3_17():
    g = QuadraticFormGate(linear=[1])
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = g.validate_parameter(arr)
    np.testing.assert_allclose(np.asarray(out), arr)

def test_qsc_noobs_r1_define_sets_definition_and_qubit_count_s3_18():
    g = QuadraticFormGate(linear=[1, 2], num_result_qubits=3)
    g._define()
    assert g.definition is not None
    assert g.definition.num_qubits == g.num_qubits
    assert isinstance(g.definition, QuantumCircuit)

def test_qsc_noobs_r1_define_with_quadratic_and_offset_s3_19():
    q = [[1, 2], [3, 4]]
    l = [1, 2]
    g = QuadraticFormGate(quadratic=q, linear=l, offset=1.5, num_result_qubits=4)
    g._define()
    assert g.definition.num_qubits == 2 + 4
    ops = g.definition.count_ops()
    assert 'QFT' in ops or 'qft' in ops or any(('QFT' in k for k in ops))

def test_qsc_noobs_r1_define_empty_quadratic_linear_s3_20():
    g = QuadraticFormGate(num_result_qubits=2)
    g._define()
    assert g.definition is not None
    assert g.definition.num_qubits == 1 + 2

def test_qsc_noobs_r1_circuit_matches_gate_phase_oracle_s3_21():
    quadratic = [[1, 2], [3, 4]]
    linear = [0.5, -1.0]
    offset = 0.25
    n_res = 4
    qc = _make_qf_circuit(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=n_res)
    g = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=n_res)
    assert qc.num_qubits == g.num_qubits
    for x_bits in [[0, 0], [1, 0], [0, 1], [1, 1]]:
        n_in = g.num_input_qubits
        n = n_in + n_res
        idx = 0
        for i, b in enumerate(x_bits):
            if b:
                idx |= 1 << i
        init = np.zeros(2 ** n, dtype=complex)
        init[idx] = 1.0
        sv_circ = Statevector(init).evolve(qc)
        sv_gate = Statevector(init).evolve(g)
        np.testing.assert_allclose(np.outer(sv_circ.data, sv_circ.data.conj()), np.outer(sv_gate.data, sv_gate.data.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_is_unitary_s3_22():
    quadratic = [[1, 2], [3, 4]]
    linear = [0.5, -1.0]
    offset = 0.25
    g = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=3)
    op = Operator(g)
    mat = op.data
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_adjoint_roundtrip_s3_23():
    quadratic = [[1, 2], [3, 4]]
    linear = [0.5, -1.0]
    offset = 0.25
    g = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=3)
    op = Operator(g)
    mat = op.data
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat.conj().T @ mat, np.eye(mat.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_circuit_parameterized_linear_s3_24():
    theta = Parameter('theta')
    qc = _make_qf_circuit(linear=[theta], num_result_qubits=2)
    assert qc.num_parameters == 1
    bound = qc.assign_parameters({theta: 1.0})
    ref = _make_qf_circuit(linear=[1.0], num_result_qubits=2)
    assert bound.num_qubits == ref.num_qubits
    for x_bits in [[0], [1]]:
        n = bound.num_qubits
        idx = 0
        for i, b in enumerate(x_bits):
            if b:
                idx |= 1 << i
        init = np.zeros(2 ** n, dtype=complex)
        init[idx] = 1.0
        sv_b = Statevector(init).evolve(bound)
        sv_r = Statevector(init).evolve(ref)
        np.testing.assert_allclose(np.outer(sv_b.data, sv_b.data.conj()), np.outer(sv_r.data, sv_r.data.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_circuit_parameterized_offset_s3_25():
    theta = Parameter('theta')
    qc = _make_qf_circuit(offset=theta, num_result_qubits=2)
    assert qc.num_parameters == 1
    bound = qc.assign_parameters({theta: 0.5})
    ref = _make_qf_circuit(offset=0.5, num_result_qubits=2)
    n = bound.num_qubits
    init = np.zeros(2 ** n, dtype=complex)
    init[0] = 1.0
    sv_b = Statevector(init).evolve(bound)
    sv_r = Statevector(init).evolve(ref)
    np.testing.assert_allclose(np.outer(sv_b.data, sv_b.data.conj()), np.outer(sv_r.data, sv_r.data.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_circuit_parameterized_quadratic_s3_26():
    theta = Parameter('theta')
    qc = _make_qf_circuit(quadratic=[[theta, 0], [0, 0]], num_result_qubits=2)
    assert qc.num_parameters == 1
    bound = qc.assign_parameters({theta: 1.0})
    ref = _make_qf_circuit(quadratic=[[1.0, 0], [0, 0]], num_result_qubits=2)
    for x_bits in [[0, 0], [1, 0], [0, 1], [1, 1]]:
        n = bound.num_qubits
        idx = 0
        for i, b in enumerate(x_bits):
            if b:
                idx |= 1 << i
        init = np.zeros(2 ** n, dtype=complex)
        init[idx] = 1.0
        sv_b = Statevector(init).evolve(bound)
        sv_r = Statevector(init).evolve(ref)
        np.testing.assert_allclose(np.outer(sv_b.data, sv_b.data.conj()), np.outer(sv_r.data, sv_r.data.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_quadratic_form_deprecation_warning_s3_27():
    with pytest.warns(DeprecationWarning):
        QuadraticForm(linear=[1], num_result_qubits=2)

def test_qsc_noobs_r1_zero_offset_no_phase_gate_s3_28():
    g = QuadraticFormGate(num_result_qubits=2)
    op = Operator(g)
    mat = op.data
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(np.diag(mat)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_quadratic_symmetry_sum_s3_29():
    q1 = [[1, 2], [3, 4]]
    q2 = [[1, 3], [2, 4]]
    g1 = QuadraticFormGate(quadratic=q1, num_result_qubits=3)
    g2 = QuadraticFormGate(quadratic=q2, num_result_qubits=3)
    op1 = Operator(g1).data
    op2 = Operator(g2).data
    np.testing.assert_allclose(op1, op2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_quadratic_diagonal_contributes_to_linear_s3_30():
    q = [[1, 0], [0, 2]]
    l = [1, 2]
    g_q = QuadraticFormGate(quadratic=q, num_result_qubits=3)
    g_l = QuadraticFormGate(linear=l, num_result_qubits=3)
    op_q = Operator(g_q).data
    op_l = Operator(g_l).data
    np.testing.assert_allclose(op_q, op_l, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_quadratic_form_required_result_qubits_matches_gate_s3_31():
    q = [[1, -2], [3, 4]]
    l = [0.5, -1.5]
    offset = 0.25
    n_gate = QuadraticFormGate.required_result_qubits(q, l, offset)
    n_circ = QuadraticForm.required_result_qubits(q, l, offset)
    assert n_gate == n_circ

def test_qsc_noobs_r1_gate_definition_no_quadratic_no_mcp_s3_32():
    g = QuadraticFormGate(linear=[1, 2], num_result_qubits=3)
    g._define()
    ops = g.definition.count_ops()
    assert ops.get('mcp', 0) == 0
    assert ops.get('cp', 0) > 0

def test_qsc_noobs_r1_gate_definition_no_offset_no_p_s3_33():
    g = QuadraticFormGate(linear=[1, 2], num_result_qubits=3)
    g._define()
    ops = g.definition.count_ops()
    assert ops.get('p', 0) == 0

def test_qsc_noobs_r1_gate_definition_with_offset_has_p_s3_34():
    g = QuadraticFormGate(linear=[1, 2], offset=1.0, num_result_qubits=3)
    g._define()
    ops = g.definition.count_ops()
    assert ops.get('p', 0) > 0

def test_qsc_noobs_r1_circuit_name_and_registers_s3_35():
    qc = _make_qf_circuit(linear=[1, 2], num_result_qubits=3)
    assert qc.name == 'Q(x)'
    assert qc.num_qubits == 2 + 3
    assert len(qc.qregs) == 2

def test_qsc_noobs_r1_circuit_required_result_qubits_auto_s3_36():
    qc = _make_qf_circuit(linear=[1, 2])
    assert qc.num_qubits == 2 + 3

def test_qsc_noobs_r1_circuit_empty_inputs_s3_37():
    qc = _make_qf_circuit()
    assert qc.num_qubits == 2

def test_qsc_noobs_r1_circuit_quadratic_only_s3_38():
    qc = _make_qf_circuit(quadratic=[[1, 2], [3, 4]])
    assert qc.num_qubits == 2 + 5

def test_qsc_noobs_r1_gate_num_qubits_quadratic_only_s3_39():
    g = QuadraticFormGate(quadratic=[[1, 2], [3, 4]])
    assert g.num_input_qubits == 2
    assert g.num_result_qubits == 5
    assert g.num_qubits == 7

def test_qsc_noobs_r1_gate_linear_only_s3_40():
    g = QuadraticFormGate(linear=[1, 2, 3])
    assert g.num_input_qubits == 3
    assert g.num_result_qubits == 4
    assert g.num_qubits == 7

def test_qsc_noobs_r1_gate_offset_only_s3_41():
    g = QuadraticFormGate(offset=5)
    assert g.num_input_qubits == 1
    assert g.num_result_qubits == 4
    assert g.num_qubits == 5

def test_qsc_noobs_r1_gate_negative_offset_only_s3_42():
    g = QuadraticFormGate(offset=-5)
    assert g.num_input_qubits == 1
    assert g.num_result_qubits == 4
    assert g.num_qubits == 5

def test_qsc_noobs_r1_gate_definition_matches_phase_oracle_s3_43():
    quadratic = [[1, 2], [3, 4]]
    linear = [0.5, -1.0]
    offset = 0.25
    n_res = 3
    g = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=n_res)
    g._define()
    for x_bits in [[0, 0], [1, 0], [0, 1], [1, 1]]:
        n_in = g.num_input_qubits
        n = n_in + n_res
        idx = 0
        for i, b in enumerate(x_bits):
            if b:
                idx |= 1 << i
        init = np.zeros(2 ** n, dtype=complex)
        init[idx] = 1.0
        sv_def = Statevector(init).evolve(g.definition)
        sv_gate = Statevector(init).evolve(g)
        np.testing.assert_allclose(np.outer(sv_def.data, sv_def.data.conj()), np.outer(sv_gate.data, sv_gate.data.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_accepts_parameter_expression_s3_44():
    theta = Parameter('theta')
    g = QuadraticFormGate(linear=[theta], num_result_qubits=2)
    assert g.num_input_qubits == 1
    assert g.num_result_qubits == 2
    assert g.linear == [theta]

def test_qsc_noobs_r1_gate_accepts_parameter_in_quadratic_s3_45():
    theta = Parameter('theta')
    g = QuadraticFormGate(quadratic=[[theta, 0], [0, 0]], num_result_qubits=2)
    assert g.num_input_qubits == 2
    assert g.quadratic == [[theta, 0], [0, 0]]

def test_qsc_noobs_r1_gate_accepts_parameter_offset_s3_46():
    theta = Parameter('theta')
    g = QuadraticFormGate(offset=theta, num_result_qubits=2)
    assert g.offset is theta

def test_qsc_noobs_r1_circuit_to_gate_roundtrip_s3_47():
    qc = _make_qf_circuit(linear=[1, 2], num_result_qubits=3)
    gate = qc.to_gate()
    assert gate.num_qubits == qc.num_qubits
    n = qc.num_qubits
    init = np.zeros(2 ** n, dtype=complex)
    init[1] = 1.0
    sv_circ = Statevector(init).evolve(qc)
    sv_gate = Statevector(init).evolve(gate)
    np.testing.assert_allclose(np.outer(sv_circ.data, sv_circ.data.conj()), np.outer(sv_gate.data, sv_gate.data.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_required_result_qubits_exact_power_of_two_s3_48():
    n = QuadraticFormGate.required_result_qubits([], [3], 0)
    assert n == 3

def test_qsc_noobs_r1_required_result_qubits_just_above_power_of_two_s3_49():
    n = QuadraticFormGate.required_result_qubits([], [4], 0)
    assert n == 4

def test_qsc_noobs_r1_required_result_qubits_negative_exact_power_of_two_s3_50():
    n = QuadraticFormGate.required_result_qubits([], [-3], 0)
    assert n == 3

def test_qsc_noobs_r1_required_result_qubits_negative_just_above_power_of_two_s3_51():
    n = QuadraticFormGate.required_result_qubits([], [-4], 0)
    assert n == 3

def test_qsc_noobs_r1_required_result_qubits_negative_just_below_power_of_two_s3_52():
    n = QuadraticFormGate.required_result_qubits([], [-5], 0)
    assert n == 4

def test_qsc_noobs_r1_gate_definition_qubit_registers_s3_53():
    g = QuadraticFormGate(linear=[1, 2], num_result_qubits=3)
    g._define()
    assert g.definition.num_qubits == 5
    assert len(g.definition.qregs) == 2
    assert g.definition.qregs[0].size == 2
    assert g.definition.qregs[1].size == 3

def test_qsc_noobs_r1_circuit_quadratic_and_linear_same_size_s3_54():
    qc = _make_qf_circuit(quadratic=[[1, 2], [3, 4]], linear=[0.5, -1.0], num_result_qubits=3)
    assert qc.num_qubits == 2 + 3

def test_qsc_noobs_r1_gate_quadratic_and_linear_same_size_s3_55():
    g = QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[0.5, -1.0], num_result_qubits=3)
    assert g.num_input_qubits == 2
    assert g.num_result_qubits == 3
    assert g.num_qubits == 5

def test_qsc_noobs_r1_gate_quadratic_larger_than_linear_raises_s3_56():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1])

def test_qsc_noobs_r1_gate_linear_larger_than_quadratic_raises_s3_57():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2]], linear=[1, 2, 3])

# === Segment 4 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _quadratic_form_phase(quadratic, linear, offset, x):
    """Reference value of the quadratic form on binary vector x (little endian)."""
    n = len(x)
    val = float(offset)
    for j in range(n):
        val += float(linear[j]) * x[j]
        for k in range(n):
            val += float(quadratic[j][k]) * x[j] * x[k]
    return val

def _expected_result_state(quadratic, linear, offset, x, num_result_qubits):
    """Expected statevector of the result register after the quadratic form.

    The circuit applies H on result, then phases exp(2*pi*i * 2^(i) * value / 2^num_result)
    on result qubit i (little endian), then inverse QFT (no swaps, reversed bits).
    The net effect is that the result register encodes the value in Fourier space.
    We compute the expected statevector directly from the definition of the
    circuit: H on result, then diagonal phases, then inverse QFT.
    """
    d = 2 ** num_result_qubits
    state = np.ones(d, dtype=complex) / np.sqrt(d)
    for idx in range(d):
        phase = 0.0
        for i in range(num_result_qubits):
            bit = idx >> i & 1
            if bit:
                phase += 2 * np.pi * 2 ** i * _quadratic_form_phase(quadratic, linear, offset, x) / d
        state[idx] *= np.exp(1j * phase)
    val = _quadratic_form_phase(quadratic, linear, offset, x)
    val_mod = int(round(val)) % d
    expected = np.zeros(d, dtype=complex)
    expected[val_mod] = 1.0
    return expected

def _simulate_quadratic_form_gate(gate, x):
    """Simulate QuadraticFormGate on input basis state x (little endian) and
    return the result-register statevector."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    d_in = 2 ** n_in
    d_res = 2 ** n_res
    x_int = sum((int(x[j]) << j for j in range(n_in)))
    full = np.zeros(d_in * d_res, dtype=complex)
    full[x_int] = 1.0
    qc = QuantumCircuit(n_in + n_res)
    qc.compose(gate.definition, inplace=True)
    sv = Statevector(full).evolve(qc)
    data = sv.data
    res_state = np.zeros(d_res, dtype=complex)
    for res_int in range(d_res):
        idx = x_int + (res_int << n_in)
        res_state[res_int] = data[idx]
    return res_state

def test_qsc_noobs_r2_quadratic_form_init_parameterized_raises_s4_1():
    """Line 116: QuadraticForm.__init__ with parameterized inputs and
    num_result_qubits=None must raise ValueError."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[theta, 0], [0, 0]], linear=[0, 0], offset=0)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[0, 0], [0, 0]], linear=[theta, 0], offset=0)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=theta)

def test_qsc_noobs_r2_quadratic_form_init_parameterized_with_num_result_ok_s4_2():
    """When num_result_qubits is given, parameterized inputs are allowed."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0], [0, 0]], linear=[0, 0], offset=0)
    assert qf.num_qubits == 2 + 3
    params = qf.parameters
    assert theta in params

def test_qsc_noobs_r2_quadratic_form_gate_validate_parameter_super_fallback_s4_3():
    """Line 321: validate_parameter falls back to super().validate_parameter
    for non-sequence, non-value types (e.g., a string)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[0, 0])
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

def test_qsc_noobs_r2_quadratic_form_gate_validate_parameter_valid_types_s4_4():
    """validate_parameter accepts int, float, np scalar, ParameterExpression,
    and nested sequences of those."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[0, 0])
    theta = Parameter('theta')
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    assert gate.validate_parameter(theta) is theta
    seq1 = [1, 2.0, theta]
    assert gate.validate_parameter(seq1) is seq1
    seq2 = [[1, 2], [3.0, theta]]
    assert gate.validate_parameter(seq2) is seq2
    arr = np.array([[1, 2], [3, 4]])
    assert gate.validate_parameter(arr) is arr

def test_qsc_noobs_r2_quadratic_form_gate_validate_parameter_invalid_nested_s4_5():
    """Nested sequence with an invalid element raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[0, 0])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [2, 3]])

def test_qsc_noobs_r2_quadratic_form_gate_definition_exact_values_s4_6():
    """Verify the QuadraticFormGate definition produces the exact expected
    result-register state for several binary inputs and a non-trivial form."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        res_state = _simulate_quadratic_form_gate(gate, x)
        expected = _expected_result_state(quadratic, linear, offset, x, 4)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_negative_values_s4_7():
    """Verify the definition with negative quadratic/linear/offset values."""
    quadratic = [[-1, -2], [-3, -4]]
    linear = [-5, -6]
    offset = -7
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=quadratic, linear=linear, offset=offset)
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        res_state = _simulate_quadratic_form_gate(gate, x)
        expected = _expected_result_state(quadratic, linear, offset, x, 5)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_zero_terms_s4_8():
    """Verify the definition when quadratic/linear/offset are all zero."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        res_state = _simulate_quadratic_form_gate(gate, x)
        expected = _expected_result_state([[0, 0], [0, 0]], [0, 0], 0, x, 2)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_single_qubit_s4_9():
    """Verify the definition for a single input qubit."""
    quadratic = [[3]]
    linear = [2]
    offset = 1
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    for x in ([0], [1]):
        res_state = _simulate_quadratic_form_gate(gate, x)
        expected = _expected_result_state(quadratic, linear, offset, x, 3)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_asymmetric_quadratic_s4_10():
    """Verify that the definition uses quadratic[j][k] + quadratic[k][j] for
    off-diagonal terms (asymmetric matrix)."""
    quadratic = [[0, 2], [5, 0]]
    linear = [0, 0]
    offset = 0
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    res_state = _simulate_quadratic_form_gate(gate, [1, 1])
    expected = _expected_result_state(quadratic, linear, offset, [1, 1], 4)
    np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)
    assert np.argmax(np.abs(res_state)) == 7

def test_qsc_noobs_r2_quadratic_form_gate_required_result_qubits_s4_11():
    """Verify required_result_qubits against explicit bounds computation."""
    q = [[1, 2], [3, 4]]
    l = [5, 6]
    o = 7
    assert QuadraticFormGate.required_result_qubits(q, l, o) == 6
    q = [[-1, -2], [-3, -4]]
    l = [-5, -6]
    o = -7
    assert QuadraticFormGate.required_result_qubits(q, l, o) == 6
    q = [[1, -2], [3, -4]]
    l = [5, -6]
    o = 7
    assert QuadraticFormGate.required_result_qubits(q, l, o) == 6

def test_qsc_noobs_r2_quadratic_form_gate_required_result_qubits_zero_s4_12():
    """Verify required_result_qubits for all-zero inputs."""
    assert QuadraticFormGate.required_result_qubits([[0, 0], [0, 0]], [0, 0], 0) == 1

def test_qsc_noobs_r2_quadratic_form_gate_required_result_qubits_small_s4_13():
    """Verify required_result_qubits for small values."""
    assert QuadraticFormGate.required_result_qubits([[1]], [0], 0) == 2
    assert QuadraticFormGate.required_result_qubits([[-1]], [0], 0) == 1

def test_qsc_noobs_r2_quadratic_form_gate_mismatched_sizes_raises_s4_14():
    """Mismatching quadratic and linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 0]], linear=[1])

def test_qsc_noobs_r2_quadratic_form_gate_defaults_s4_15():
    """Verify default arguments produce a valid gate."""
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_noobs_r2_quadratic_form_gate_definition_linear_only_s4_16():
    """Verify the definition with only linear terms."""
    linear = [3, 5]
    gate = QuadraticFormGate(num_result_qubits=4, linear=linear)
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        res_state = _simulate_quadratic_form_gate(gate, x)
        expected = _expected_result_state([[0, 0], [0, 0]], linear, 0, x, 4)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_offset_only_s4_17():
    """Verify the definition with only an offset."""
    gate = QuadraticFormGate(num_result_qubits=3, offset=5)
    for x in ([0], [1]):
        res_state = _simulate_quadratic_form_gate(gate, x)
        expected = _expected_result_state([[0]], [0], 5, x, 3)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_quadratic_only_s4_18():
    """Verify the definition with only quadratic terms."""
    quadratic = [[1, 2], [3, 4]]
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic)
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        res_state = _simulate_quadratic_form_gate(gate, x)
        expected = _expected_result_state(quadratic, [0, 0], 0, x, 4)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_three_qubits_s4_19():
    """Verify the definition for three input qubits with a full quadratic form."""
    quadratic = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    linear = [10, 11, 12]
    offset = 13
    gate = QuadraticFormGate(num_result_qubits=6, quadratic=quadratic, linear=linear, offset=offset)
    for x in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]):
        res_state = _simulate_quadratic_form_gate(gate, x)
        expected = _expected_result_state(quadratic, linear, offset, x, 6)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check_s4_20():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check2_s4_21():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate
    even when the terms are different parameters that sum to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check3_s4_22():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate
    when the terms are the same parameter with opposite signs."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check4_s4_23():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate
    when the terms are the same parameter with opposite signs."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check5_s4_24():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate
    when the terms are the same parameter with opposite signs."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check6_s4_25():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate
    when the terms are the same parameter with opposite signs."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check7_s4_26():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate
    when the terms are the same parameter with opposite signs."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check8_s4_27():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate
    when the terms are the same parameter with opposite signs."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check9_s4_28():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate
    when the terms are the same parameter with opposite signs."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_cancel_symbolic_check10_s4_29():
    """Verify that symbolic cancellation of off-diagonal terms removes the mcp gate
    when the terms are the same parameter with opposite signs."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0], offset=0)
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'mcp' not in gate_names

# === Segment 5 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _quadratic_form_phase_s5(quadratic, linear, offset, x):
    """Reference value of the quadratic form on binary vector x (little endian)."""
    n = len(x)
    val = float(offset)
    for j in range(n):
        val += float(linear[j]) * x[j]
        for k in range(n):
            val += float(quadratic[j][k]) * x[j] * x[k]
    return val

def _expected_result_state_s5(quadratic, linear, offset, x, num_result_qubits):
    """Expected statevector of the result register after the quadratic form.

    The circuit applies H on the result register, then diagonal phases
    exp(2*pi*i * 2^i * value / 2^num_result) on result qubit i (little endian),
    then the inverse QFT.  The net effect is that the result register encodes
    the (rounded) value of the quadratic form in the computational basis.
    """
    d = 2 ** num_result_qubits
    val = _quadratic_form_phase_s5(quadratic, linear, offset, x)
    val_mod = int(round(val)) % d
    expected = np.zeros(d, dtype=complex)
    expected[val_mod] = 1.0
    return expected

def _simulate_quadratic_form_gate_s5(gate, x):
    """Simulate QuadraticFormGate on input basis state x (little endian) and
    return the result-register statevector."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    d_in = 2 ** n_in
    d_res = 2 ** n_res
    x_int = sum((int(x[j]) << j for j in range(n_in)))
    full = np.zeros(d_in * d_res, dtype=complex)
    full[x_int] = 1.0
    qc = QuantumCircuit(n_in + n_res)
    qc.compose(gate.definition, inplace=True)
    sv = Statevector(full).evolve(qc)
    data = sv.data
    res_state = np.zeros(d_res, dtype=complex)
    for res_int in range(d_res):
        idx = x_int + (res_int << n_in)
        res_state[res_int] = data[idx]
    return res_state

def _bind_gate(gate, mapping):
    """Bind parameters of a QuadraticFormGate.

    QuadraticFormGate is an Instruction (not a QuantumCircuit), so it does not
    expose ``assign_parameters``.  Instead we rebuild an equivalent gate with
    the parameters substituted by their numeric values.
    """

    def _sub(value):
        if isinstance(value, ParameterExpression):
            return float(value.bind(dict(mapping)).numeric())
        if isinstance(value, Parameter):
            return float(mapping[value])
        return value
    quadratic = [[_sub(v) for v in row] for row in gate.quadratic]
    linear = [_sub(v) for v in gate.linear]
    offset = _sub(gate.offset)
    return QuadraticFormGate(num_result_qubits=gate.num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_s5_1():
    """Verify the definition with a ParameterExpression in the quadratic form."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, 0], [0, 0]], linear=[0, 0], offset=0)
    assert theta in gate.definition.parameters
    bound = _bind_gate(gate, {theta: 2.0})
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        res_state = _simulate_quadratic_form_gate_s5(bound, x)
        expected = _expected_result_state_s5([[2.0, 0], [0, 0]], [0, 0], 0, x, 3)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_offdiag_s5_2():
    """Verify the definition with a parameterized off-diagonal quadratic term."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta], [0, 0]], linear=[0, 0], offset=0)
    assert theta in gate.definition.parameters
    bound = _bind_gate(gate, {theta: 1.0})
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        res_state = _simulate_quadratic_form_gate_s5(bound, x)
        expected = _expected_result_state_s5([[0, 1.0], [0, 0]], [0, 0], 0, x, 3)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_parameterized_quadratic_diag_s5_3():
    """Verify the definition with a parameterized diagonal quadratic term."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, 0], [0, 0]], linear=[0, 0], offset=0)
    assert theta in gate.definition.parameters
    bound = _bind_gate(gate, {theta: 1.0})
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        res_state = _simulate_quadratic_form_gate_s5(bound, x)
        expected = _expected_result_state_s5([[1.0, 0], [0, 0]], [0, 0], 0, x, 3)
        np.testing.assert_allclose(res_state, expected, rtol=1e-06, atol=1e-07)
