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

def _qform_value(quadratic, linear, offset, x):
    """Evaluate the quadratic form f(x) = x^T Q x + l^T x + offset for binary x."""
    x = np.asarray(x, dtype=float)
    val = float(offset)
    if linear is not None and len(linear) > 0:
        val += float(np.dot(np.asarray(linear, dtype=float), x))
    if quadratic is not None and len(quadratic) > 0:
        Q = np.asarray(quadratic, dtype=float)
        val += float(x @ Q @ x)
    return val

def _expected_phase(quadratic, linear, offset, x, num_result_qubits):
    """Expected phase (in radians) applied to the result register for input x."""
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    return scaling * _qform_value(quadratic, linear, offset, x)

def _input_bits(num_input_qubits, index):
    """Return little-endian bit list for integer index (qubit 0 = LSB)."""
    return [index >> j & 1 for j in range(num_input_qubits)]

def test_qsc_r1_validate_parameter_scalar_types_s3_1():
    """validate_parameter accepts int/float/np scalar/ParameterExpression and returns them."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[0.5, 0.5], offset=0.0)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(7)) == 7
    assert gate.validate_parameter(np.float64(2.25)) == 2.25
    p = Parameter('theta')
    assert gate.validate_parameter(p) is p

def test_qsc_r1_validate_parameter_sequence_and_nested_s3_2():
    """validate_parameter accepts flat and nested sequences of valid value types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[0.5, 0.5], offset=0.0)
    flat = [1, 2.0, np.int32(3)]
    assert gate.validate_parameter(flat) is flat
    nested = [[1, 2.0], [3, 4.0]]
    assert gate.validate_parameter(nested) is nested
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert gate.validate_parameter(arr) is arr

def test_qsc_r1_validate_parameter_invalid_nested_raises_s3_3():
    """Nested sequence with a non-value element raises CircuitError (documented contract)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[0.5, 0.5], offset=0.0)
    bad = [[1, 'bad'], [2, 3]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r1_validate_parameter_invalid_object_raises_s3_4():
    """A non-sequence, non-value object falls through to Gate.validate_parameter and raises."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[0.5, 0.5], offset=0.0)
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

def test_qsc_r1_required_result_qubits_exact_values_s3_5():
    """required_result_qubits returns exact bit counts for boundary cases."""
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 1) == 2
    assert QuadraticFormGate.required_result_qubits([], [], 3) == 3
    assert QuadraticFormGate.required_result_qubits([], [], -1) == 1
    assert QuadraticFormGate.required_result_qubits([], [], -2) == 2
    assert QuadraticFormGate.required_result_qubits([], [1, 1], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[1, 1], [1, 1]], [], 0) == 4

def test_qsc_r1_required_result_qubits_static_on_circuit_class_s3_6():
    """QuadraticForm.required_result_qubits delegates to QuadraticFormGate."""
    assert QuadraticForm.required_result_qubits([], [], 0) == 1
    assert QuadraticForm.required_result_qubits([], [], 3) == 3
    assert QuadraticForm.required_result_qubits([[1, 1], [1, 1]], [], 0) == 4

def test_qsc_r1_gate_define_zero_terms_no_phase_s3_7():
    """When all terms are zero, the gate acts as identity on the result register."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.x(1)
    qc.append(gate, range(4))
    sv = Statevector.from_instruction(qc)
    amp = sv.data[3]
    np.testing.assert_allclose(amp, 1.0 + 0j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_constructor_mismatched_sizes_raises_s3_8():
    """Mismatched quadratic/linear lengths raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r1_gate_constructor_defaults_s3_9():
    """None quadratic/linear/offset default to empty/zero and num_input_qubits >= 1."""
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2

def test_qsc_r1_gate_constructor_auto_result_qubits_s3_10():
    """num_result_qubits=None computes required_result_qubits automatically."""
    gate = QuadraticFormGate(quadratic=[[1.0, 1.0], [1.0, 1.0]], linear=[1.0, 1.0], offset=1.0)
    assert gate.num_result_qubits == 4
    assert gate.num_input_qubits == 2
    assert gate.num_qubits == 6

def test_qsc_r1_gate_constructor_label_s3_11():
    """Custom label is stored on the gate."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0], offset=0.0, label='my_qform')
    assert gate.label == 'my_qform'

def test_qsc_r1_quadratic_form_circuit_mismatched_sizes_raises_s3_12():
    """QuadraticForm raises ValueError on mismatched quadratic/linear sizes."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r1_quadratic_form_circuit_parameterized_requires_result_qubits_s3_13():
    """Parameterized quadratic form without num_result_qubits raises ValueError."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        theta = Parameter('theta')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[theta]], linear=[0.0], offset=0.0)

def test_qsc_r1_circuit_vs_gate_equivalence_s3_14():
    """QuadraticForm circuit and QuadraticFormGate produce identical action on all inputs."""
    quadratic = [[1.0, 0.5], [0.5, 2.0]]
    linear = [0.25, -0.75]
    offset = 0.5
    num_result = 4
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    num_input = 2
    total = num_input + num_result
    for idx in range(2 ** num_input):
        bits = _input_bits(num_input, idx)
        qc_c = QuantumCircuit(total)
        qc_g = QuantumCircuit(total)
        for j, b in enumerate(bits):
            if b:
                qc_c.x(j)
                qc_g.x(j)
        qc_c.compose(qf, range(total), inplace=True)
        qc_g.append(gate, range(total))
        sv_c = Statevector.from_instruction(qc_c)
        sv_g = Statevector.from_instruction(qc_g)
        np.testing.assert_allclose(np.outer(sv_c.data, sv_c.data.conj()), np.outer(sv_g.data, sv_g.data.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_is_unitary_s3_15():
    """The gate definition is a unitary operator (QFT/IQFT round-trip)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 0.5], [0.5, 1.0]], linear=[0.25, 0.75], offset=0.5)
    op = Operator(gate.definition)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_qubit_count_s3_16():
    """The gate definition has the same number of qubits as the gate."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[0.5], offset=0.0)
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_r1_gate_parameterized_definition_s3_17():
    """Parameterized QuadraticFormGate builds a valid definition with parameters."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta]], linear=[0.0], offset=0.0)
    assert gate.num_qubits == 3
    assert theta in gate.definition.parameters

def test_qsc_r1_quadratic_form_emits_deprecation_warning_s3_18():
    """QuadraticForm emits a DeprecationWarning on construction."""
    with pytest.warns(DeprecationWarning):
        QuadraticForm(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0], offset=0.0)

def test_qsc_r1_gate_name_and_num_qubits_s3_19():
    """QuadraticFormGate has name 'QuadraticForm' and correct qubit count."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[0.5, 0.5], offset=0.0)
    assert gate.name == 'QuadraticForm'
    assert gate.num_qubits == 4
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2

def test_qsc_r1_gate_empty_terms_identity_action_s3_20():
    """Empty quadratic/linear with zero offset acts as identity on result register."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.num_input_qubits == 1
    assert gate.num_qubits == 3
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, range(3))
    sv = Statevector.from_instruction(qc)
    amp = sv.data[1]
    np.testing.assert_allclose(amp, 1.0 + 0j, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _phase_from_statevector(sv: Statevector, num_result_qubits: int) -> float:
    """Extract the phase (in radians) encoded in the result register of a
    QuadraticForm circuit applied to a computational basis input.

    The circuit maps |x>|0> -> |x> * (1/sqrt(2^n)) * sum_y exp(2*pi*i * y * f(x) / 2^n) |y>
    so the amplitude of |x>|0> is exp(2*pi*i * 0 * f(x) / 2^n) / sqrt(2^n) = 1/sqrt(2^n)
    (real).  Instead we read the phase from the |x>|1> amplitude, which is
    exp(2*pi*i * f(x) / 2^n) / sqrt(2^n) (up to endianness of the result register).
    """
    data = np.asarray(sv.data)
    idx = int(x) << num_result_qubits | 1
    amp = data[idx]
    return float(np.angle(amp))

def _expected_phase_s4(f_val: float, num_result_qubits: int) -> float:
    """Expected phase (mod 2*pi) for the |x>|1> amplitude."""
    return float(2 * np.pi * f_val / 2 ** num_result_qubits % (2 * np.pi))

def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)

def test_qsc_r2_quadratic_form_parameterized_raises_without_num_result_qubits_s4_1():
    """Line 116-124: if num_result_qubits is None and any parameter is a
    ParameterExpression, QuadraticForm must raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[theta, 0], [0, 0]])
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=[theta, 0])
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=theta)

def test_qsc_r2_quadratic_form_parameterized_ok_with_num_result_qubits_s4_2():
    """When num_result_qubits is explicitly given, parameterized inputs are
    accepted and the resulting circuit contains ParameterExpression angles."""
    theta = Parameter('theta')
    qf = QuadraticForm(num_result_qubits=2, linear=[theta, 0], offset=theta)
    assert qf.num_qubits == 4
    found_param = False
    for inst in qf.data:
        for p in inst.operation.params:
            if isinstance(p, ParameterExpression):
                found_param = True
    assert found_param, 'Expected ParameterExpression in circuit parameters'

def test_qsc_r2_quadratic_form_non_parameterized_auto_result_qubits_s4_3():
    """Line 116 branch: non-parameterized inputs auto-compute num_result_qubits."""
    qf = QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    expected = QuadraticForm.required_result_qubits([[1, 0], [0, 1]], [1, 1], 1)
    assert qf.num_qubits == 2 + expected

def test_qsc_r2_quadratic_form_gate_matches_circuit_definition_s4_4():
    """QuadraticFormGate._define must produce a circuit whose action matches
    the deprecated QuadraticForm circuit on computational basis inputs."""
    quadratic = [[1.0, 0.5], [0.5, 2.0]]
    linear = [0.25, -0.75]
    offset = 0.5
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_res = gate.num_result_qubits
    for x in range(4):
        qc1 = QuantumCircuit(qf.num_qubits)
        qc2 = QuantumCircuit(gate.num_qubits)
        for bit in range(2):
            if x >> bit & 1:
                qc1.x(bit)
                qc2.x(bit)
        qc1.compose(qf, inplace=True)
        qc2.append(gate, range(gate.num_qubits))
        sv1 = Statevector(qc1)
        sv2 = Statevector(qc2)
        overlap = abs(np.vdot(sv1.data, sv2.data))
        assert abs(overlap - 1.0) < 1e-06, f'x={x}: overlap {overlap}'

def test_qsc_r2_quadratic_form_gate_required_result_qubits_boundary_s4_5():
    """Boundary checks for required_result_qubits with negative/positive values."""
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    n = QuadraticFormGate.required_result_qubits([], [], 3)
    assert n >= 1
    n_neg = QuadraticFormGate.required_result_qubits([], [], -3)
    assert n_neg >= 1
    n_mixed = QuadraticFormGate.required_result_qubits([[1, -1], [-1, 1]], [1, -1], 0)
    assert n_mixed >= 1

def test_qsc_r2_quadratic_form_gate_validate_parameter_contracts_s4_6():
    """validate_parameter accepts scalars, sequences of scalars, and nested
    sequences of scalars; rejects invalid nested types with CircuitError."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    flat = [1, 2, 3]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) == nested
    bad = [[1, 'bad'], [2, 3]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r2_quadratic_form_mismatched_sizes_raises_s4_7():
    """Mismatching quadratic/linear sizes must raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1, 1])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1, 1])

def test_qsc_r2_quadratic_form_gate_definition_structure_s4_8():
    """QuadraticFormGate._define must produce a circuit with the expected
    number of qubits and a QFT/IQFT structure."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits
    names = [inst.operation.name for inst in definition.data]
    assert any(('qft' in n.lower() for n in names)), f'No QFT found in {names}'

def test_qsc_r2_quadratic_form_gate_parameterized_definition_s4_9():
    """QuadraticFormGate with ParameterExpression parameters should still
    build a valid definition."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits
    found_param = False
    for inst in definition.data:
        for p in inst.operation.params:
            if isinstance(p, ParameterExpression):
                found_param = True
    assert found_param

def test_qsc_r2_quadratic_form_gate_validate_parameter_parameter_expression_s4_10():
    """validate_parameter must accept ParameterExpression scalars."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0], offset=0)
    assert gate.validate_parameter(theta) is theta
    nested = [[theta, 0], [0, 1]]
    assert gate.validate_parameter(nested) == nested

def test_qsc_r2_quadratic_form_gate_validate_parameter_numpy_s4_11():
    """validate_parameter must accept numpy arrays of scalars."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    arr = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = gate.validate_parameter(arr)
    assert result is arr

def test_qsc_r2_quadratic_form_gate_validate_parameter_invalid_scalar_s4_12():
    """validate_parameter must reject invalid scalar types via super()."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')

def test_qsc_r2_quadratic_form_gate_validate_parameter_invalid_nested_s4_13():
    """validate_parameter must reject nested sequences with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [2, 3]])

def test_qsc_r2_quadratic_form_gate_validate_parameter_empty_sequence_s4_14():
    """validate_parameter must accept an empty sequence (vacuously all scalars)."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert gate.validate_parameter([]) == []

def test_qsc_r2_quadratic_form_gate_validate_parameter_numpy_invalid_s4_15():
    """validate_parameter must reject numpy arrays with invalid element types."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    arr = np.array([['a', 'b'], ['c', 'd']])
    with pytest.raises(CircuitError):
        gate.validate_parameter(arr)

def test_qsc_r2_quadratic_form_gate_validate_parameter_numpy_1d_s4_16():
    """validate_parameter must accept 1D numpy arrays of scalars."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    arr = np.array([1.0, 2.0, 3.0])
    result = gate.validate_parameter(arr)
    assert result is arr

def test_qsc_r2_quadratic_form_gate_validate_parameter_numpy_2d_invalid_s4_17():
    """validate_parameter must reject 2D numpy arrays with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    arr = np.array([[1, 'bad'], [2, 3]], dtype=object)
    with pytest.raises(CircuitError):
        gate.validate_parameter(arr)

def test_qsc_r2_quadratic_form_gate_validate_parameter_tuple_s4_18():
    """validate_parameter must accept tuples of scalars."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    tup = (1, 2, 3)
    assert gate.validate_parameter(tup) == tup

def test_qsc_r2_quadratic_form_gate_validate_parameter_nested_tuple_s4_19():
    """validate_parameter must accept nested tuples of scalars."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    tup = ((1, 2), (3, 4))
    assert gate.validate_parameter(tup) == tup

def test_qsc_r2_quadratic_form_gate_validate_parameter_nested_tuple_invalid_s4_20():
    """validate_parameter must reject nested tuples with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    tup = ((1, 'bad'), (3, 4))
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(tup)

def test_qsc_r2_quadratic_form_gate_validate_parameter_numpy_scalar_s4_21():
    """validate_parameter must accept numpy scalar types."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert gate.validate_parameter(np.int64(5)) == 5
    assert gate.validate_parameter(np.float64(2.5)) == 2.5

def test_qsc_r2_quadratic_form_gate_validate_parameter_numpy_array_of_arrays_s4_22():
    """validate_parameter must accept a numpy array of numpy arrays."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    arr = np.array([np.array([1, 2]), np.array([3, 4])])
    result = gate.validate_parameter(arr)
    assert result is arr

def test_qsc_r2_quadratic_form_gate_validate_parameter_numpy_array_of_arrays_invalid_s4_23():
    """validate_parameter must reject a numpy array of arrays with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    arr = np.array([np.array([1, 'bad']), np.array([3, 4])], dtype=object)
    with pytest.raises(CircuitError):
        gate.validate_parameter(arr)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_s4_24():
    """validate_parameter must accept a list of lists of scalars."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[1, 2], [3, 4]]
    assert gate.validate_parameter(seq) == seq

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_invalid_s4_25():
    """validate_parameter must reject a list of lists with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_numpy_arrays_s4_26():
    """validate_parameter must accept a list of numpy arrays of scalars."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [np.array([1, 2]), np.array([3, 4])]
    result = gate.validate_parameter(seq)
    assert result is seq

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_numpy_arrays_invalid_s4_27():
    """validate_parameter must reject a list of numpy arrays with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [np.array([1, 'bad'], dtype=object), np.array([3, 4])]
    with pytest.raises(CircuitError):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_tuples_s4_28():
    """validate_parameter must accept a list of tuples of scalars."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [(1, 2), (3, 4)]
    assert gate.validate_parameter(seq) == seq

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_tuples_invalid_s4_29():
    """validate_parameter must reject a list of tuples with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [(1, 'bad'), (3, 4)]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_mixed_s4_30():
    """validate_parameter must accept a list of mixed sequences of scalars."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[1, 2], (3, 4), np.array([5, 6])]
    result = gate.validate_parameter(seq)
    assert result is seq

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_mixed_invalid_s4_31():
    """validate_parameter must reject a list of mixed sequences with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[1, 2], (3, 'bad'), np.array([5, 6])]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_sequences_invalid_s4_32():
    """validate_parameter must reject deeply nested sequences with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[1, 2], [3, 'bad']], [[5, 6], [7, 8]]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_numpy_arrays_invalid_s4_33():
    """validate_parameter must reject nested sequences of numpy arrays with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[np.array([1, 2]), np.array([3, 'bad'], dtype=object)], [np.array([5, 6]), np.array([7, 8])]]
    with pytest.raises(CircuitError):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_tuples_invalid_s4_34():
    """validate_parameter must reject nested sequences of tuples with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[(1, 2), (3, 'bad')], [(5, 6), (7, 8)]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_mixed_invalid_s4_35():
    """validate_parameter must reject nested sequences of mixed types with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[1, 2], (3, 'bad')], [np.array([5, 6]), (7, 8)]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_sequences_of_sequences_invalid_s4_36():
    """validate_parameter must reject very deeply nested sequences with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[[1, 2], [3, 'bad']], [[5, 6], [7, 8]]], [[[9, 10], [11, 12]], [[13, 14], [15, 16]]]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_sequences_of_numpy_arrays_invalid_s4_37():
    """validate_parameter must reject deeply nested sequences of numpy arrays with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[np.array([1, 2]), np.array([3, 'bad'], dtype=object)], [np.array([5, 6]), np.array([7, 8])]], [[np.array([9, 10]), np.array([11, 12])], [np.array([13, 14]), np.array([15, 16])]]]
    with pytest.raises(CircuitError):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_sequences_of_tuples_invalid_s4_38():
    """validate_parameter must reject deeply nested sequences of tuples with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[(1, 2), (3, 'bad')], [(5, 6), (7, 8)]], [[(9, 10), (11, 12)], [(13, 14), (15, 16)]]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_sequences_of_mixed_invalid_s4_39():
    """validate_parameter must reject deeply nested sequences of mixed types with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[[1, 2], (3, 'bad')], [np.array([5, 6]), (7, 8)]], [[[9, 10], (11, 12)], [np.array([13, 14]), (15, 16)]]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_sequences_of_sequences_of_sequences_invalid_s4_40():
    """validate_parameter must reject extremely deeply nested sequences with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[[[1, 2], [3, 'bad']], [[5, 6], [7, 8]]], [[[9, 10], [11, 12]], [[13, 14], [15, 16]]]], [[[[17, 18], [19, 20]], [[21, 22], [23, 24]]], [[[25, 26], [27, 28]], [[29, 30], [31, 32]]]]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_sequences_of_sequences_of_numpy_arrays_invalid_s4_41():
    """validate_parameter must reject extremely deeply nested sequences of numpy arrays with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[[np.array([1, 2]), np.array([3, 'bad'], dtype=object)], [np.array([5, 6]), np.array([7, 8])]], [[np.array([9, 10]), np.array([11, 12])], [np.array([13, 14]), np.array([15, 16])]]], [[[np.array([17, 18]), np.array([19, 20])], [np.array([21, 22]), np.array([23, 24])]], [[np.array([25, 26]), np.array([27, 28])], [np.array([29, 30]), np.array([31, 32])]]]]
    with pytest.raises(CircuitError):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_sequences_of_sequences_of_tuples_invalid_s4_42():
    """validate_parameter must reject extremely deeply nested sequences of tuples with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[[(1, 2), (3, 'bad')], [(5, 6), (7, 8)]], [[(9, 10), (11, 12)], [(13, 14), (15, 16)]]], [[[(17, 18), (19, 20)], [(21, 22), (23, 24)]], [[(25, 26), (27, 28)], [(29, 30), (31, 32)]]]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_sequences_of_sequences_of_sequences_of_mixed_invalid_s4_43():
    """validate_parameter must reject extremely deeply nested sequences of mixed types with invalid elements."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    seq = [[[[[1, 2], (3, 'bad')], [np.array([5, 6]), (7, 8)]], [[[9, 10], (11, 12)], [np.array([13, 14]), (15, 16)]]], [[[[17, 18], (19, 20)], [np.array([21, 22]), (23, 24)]], [[[25, 26], (27, 28)], [np.array([29, 30]), (31, 32)]]]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(seq)

# === Segment 5 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _phase_from_statevector_s5(sv: Statevector, num_result_qubits: int, x: int) -> float:
    """Extract the phase (in radians) encoded in the result register of a
    QuadraticForm circuit applied to a computational basis input ``x``.

    The circuit maps |x>|0> -> |x> * (1/sqrt(2^n)) * sum_y exp(2*pi*i * y * f(x) / 2^n) |y>
    so the amplitude of |x>|1> is exp(2*pi*i * f(x) / 2^n) / sqrt(2^n).
    """
    data = np.asarray(sv.data)
    idx = int(x) << num_result_qubits | 1
    amp = data[idx]
    return float(np.angle(amp))

def _expected_phase_s5(f_val: float, num_result_qubits: int) -> float:
    """Expected phase (mod 2*pi) for the |x>|1> amplitude."""
    return float(2 * np.pi * f_val / 2 ** num_result_qubits % (2 * np.pi))

def _wrap_angle_s5(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)

def test_qsc_r2_quadratic_form_little_endian_equivalence_s5_1():
    """little_endian=True and little_endian=False should encode the same
    quadratic form (up to result-register bit reversal)."""
    linear = [1.0, 2.0]
    offset = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf_le = QuadraticForm(linear=linear, offset=offset, little_endian=True)
        qf_be = QuadraticForm(linear=linear, offset=offset, little_endian=False)
    n_res = qf_le.num_qubits - 2
    for x in range(4):
        qc_le = QuantumCircuit(qf_le.num_qubits)
        qc_be = QuantumCircuit(qf_be.num_qubits)
        for bit in range(2):
            if x >> bit & 1:
                qc_le.x(bit)
                qc_be.x(bit)
        qc_le.compose(qf_le, inplace=True)
        qc_be.compose(qf_be, inplace=True)
        sv_le = Statevector(qc_le)
        sv_be = Statevector(qc_be)
        got_le = _phase_from_statevector_s5(sv_le, n_res, x)
        got_be = _phase_from_statevector_s5(sv_be, n_res, x)
        assert abs(_wrap_angle_s5(got_le - got_be)) < 1e-06, f'x={x}: LE phase {got_le}, BE phase {got_be}'
