# === Segment 0 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _build_qf_circuit(x_bits, quadratic, linear, offset, num_result_qubits):
    """Return (circuit, num_input, num_result) for a given classical input."""
    num_input = max(1, len(linear) if linear else 0, len(quadratic) if quadratic else 0)
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    qc = QuantumCircuit(num_input + num_result_qubits)
    for i, bit in enumerate(x_bits):
        if bit:
            qc.x(i)
    qc.append(gate, range(num_input + num_result_qubits))
    return (qc, num_input, num_result_qubits)

def _measure_result(qc, num_input, num_result):
    """Sample the result register and return the integer value."""
    sv = Statevector.from_instruction(qc)
    dim = sv.data.shape[0]
    probs = np.abs(sv.data) ** 2
    result_vals = []
    result_probs = []
    for idx in range(dim):
        if probs[idx] < 1e-10:
            continue
        val = 0
        for i in range(num_result):
            bit_pos = num_input + i
            bit_val = idx >> num_input + num_result - 1 - bit_pos & 1
            val += bit_val * (1 << num_result - 1 - i)
        result_vals.append(val)
        result_probs.append(probs[idx])
    return (result_vals, result_probs)

def _compute_quadratic_form(x_bits, quadratic, linear, offset):
    """Compute Q(x) = x^T Q x + l^T x + offset for binary x."""
    n = len(x_bits)
    result = offset if offset else 0.0
    if linear:
        for j in range(n):
            if j < len(linear):
                result += linear[j] * x_bits[j]
    if quadratic:
        for j in range(n):
            for k in range(n):
                if j < len(quadratic) and k < len(quadratic[j]):
                    result += quadratic[j][k] * x_bits[j] * x_bits[k]
    return result

def test_required_result_qubits_all_zeros_s0_1():
    """All-zero matrices should require at least 1 result qubit."""
    n = 2
    q = [[0.0] * n for _ in range(n)]
    l = [0.0] * n
    result = QuadraticFormGate.required_result_qubits(q, l, 0.0)
    assert result == 1

def test_required_result_qubits_positive_values_s0_2():
    """Positive coefficients should require enough qubits to represent the max."""
    q = [[1.0, 0.0], [0.0, 2.0]]
    l = [0.0, 0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(q, l, offset)
    assert result == 3

def test_required_result_qubits_negative_values_s0_3():
    """Negative coefficients should require enough qubits for the min."""
    q = [[-4.0, 0.0], [0.0, 0.0]]
    l = [0.0, 0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(q, l, offset)
    assert result == 3

def test_required_result_qubits_mixed_s0_4():
    """Both positive and negative contributions."""
    q = [[3.0, -1.0], [-1.0, 2.0]]
    l = [1.0, -2.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(q, l, offset)
    assert result == 4

def test_required_result_qubits_with_offset_s0_5():
    """Offset contributes to the bounds."""
    q = [[0.0]]
    l = [0.0]
    offset = 5.0
    result = QuadraticFormGate.required_result_qubits(q, l, offset)
    assert result == 4

def test_required_result_qubits_single_qubit_s0_6():
    """Simple case: single coefficient of 1."""
    q = [[1.0]]
    l = [0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(q, l, offset)
    assert result == 2

def test_required_result_qubits_large_value_s0_7():
    """Large coefficient requires more qubits."""
    q = [[16.0]]
    l = [0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(q, l, offset)
    assert result == 6

def test_quadratic_form_gate_basic_construction_s0_8():
    """Basic construction with known parameters."""
    q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=0.0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert gate.name == 'QuadraticForm'

def test_quadratic_form_gate_auto_result_qubits_s0_9():
    """Auto-determine result qubits when not specified."""
    q = [[1.0]]
    l = [0.0]
    gate = QuadraticFormGate(quadratic=q, linear=l, offset=0.0)
    expected = QuadraticFormGate.required_result_qubits(q, l, 0.0)
    assert gate.num_result_qubits == expected

def test_quadratic_form_gate_mismatched_sizes_s0_10():
    """Mismatching quadratic and linear sizes should raise ValueError."""
    q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0]
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=q, linear=l)

def test_quadratic_form_gate_none_parameters_s0_11():
    """All None parameters should work with defaults."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_quadratic_form_gate_offset_only_s0_12():
    """Only offset specified."""
    gate = QuadraticFormGate(num_result_qubits=3, offset=2.0)
    assert gate.offset == 2.0
    assert gate.num_input_qubits == 1

def test_quadratic_form_gate_linear_only_s0_13():
    """Only linear terms."""
    l = [1.0, 2.0, 3.0]
    gate = QuadraticFormGate(num_result_qubits=4, linear=l)
    assert gate.num_input_qubits == 3
    assert gate.linear == l

def test_quadratic_form_gate_label_s0_14():
    """Custom label should be stored."""
    gate = QuadraticFormGate(num_result_qubits=2, label='my_gate')
    assert gate.label == 'my_gate'

def test_quadratic_form_gate_definition_structure_s0_15():
    """The definition should be a valid QuantumCircuit with correct qubit count."""
    q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=0.0)
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)
    assert defn.num_qubits == gate.num_qubits

def test_quadratic_form_gate_definition_has_gates_s0_16():
    """The definition should contain actual gates (not empty)."""
    q = [[1.0]]
    l = [1.0]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=q, linear=l, offset=0.0)
    defn = gate.definition
    assert len(defn.data) > 0

def test_validate_parameter_int_s0_17():
    gate = QuadraticFormGate(num_result_qubits=2)
    result = gate.validate_parameter(5)
    assert result == 5

def test_validate_parameter_float_s0_18():
    gate = QuadraticFormGate(num_result_qubits=2)
    result = gate.validate_parameter(3.14)
    assert abs(result - 3.14) < 1e-10

def test_validate_parameter_numpy_s0_19():
    gate = QuadraticFormGate(num_result_qubits=2)
    val = np.float64(2.5)
    result = gate.validate_parameter(val)
    assert result == val

def test_validate_parameter_parameter_expression_s0_20():
    gate = QuadraticFormGate(num_result_qubits=2)
    p = Parameter('theta')
    result = gate.validate_parameter(p)
    assert result is p

def test_validate_parameter_list_of_valid_s0_21():
    gate = QuadraticFormGate(num_result_qubits=2)
    val = [1.0, 2.0, 3.0]
    result = gate.validate_parameter(val)
    assert result == val

def test_validate_parameter_nested_list_of_valid_s0_22():
    gate = QuadraticFormGate(num_result_qubits=2)
    val = [[1.0, 2.0], [3.0, 4.0]]
    result = gate.validate_parameter(val)
    assert result == val

def test_validate_parameter_nested_list_invalid_s0_23():
    """Nested list with non-numeric elements should raise CircuitError."""
    from qiskit.circuit import CircuitError
    gate = QuadraticFormGate(num_result_qubits=2)
    val = [['a', 'b'], ['c', 'd']]
    with pytest.raises(CircuitError):
        gate.validate_parameter(val)

def test_quadratic_form_gate_linear_only_x0_s0_24():
    """Q(x) = x_0 with linear=[1,0], check result register."""
    q = [[0.0, 0.0], [0.0, 0.0]]
    l = [1.0, 0.0]
    num_result = 2
    qc, ni, nr = _build_qf_circuit([1, 0], q, l, 0.0, num_result)
    vals, probs = _measure_result(qc, ni, nr)
    assert len(vals) == 1
    assert vals[0] == 1
    assert abs(probs[0] - 1.0) < 1e-06

def test_quadratic_form_gate_superposition_s0_25():
    """Test with input in superposition - result should be entangled."""
    q = [[1.0]]
    l = [0.0]
    offset = 0.0
    num_result = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=q, linear=l, offset=offset)
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.append(gate, [0, 1, 2])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    nonzero = np.sum(probs > 1e-06)
    assert nonzero >= 2, 'Expected superposition/entanglement'

def test_quadratic_form_deprecated_s0_26():
    """QuadraticForm should emit a deprecation warning."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0], offset=0.0)
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_circuit_structure_s0_27():
    """QuadraticForm should produce a valid QuantumCircuit."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0, 0.0], offset=0.0)
    assert qf.num_qubits == 5
    assert len(qf.data) > 0

def test_quadratic_form_mismatched_sizes_s0_28():
    """Mismatching sizes should raise ValueError."""
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_quadratic_form_auto_result_qubits_s0_29():
    """Auto-determine result qubits."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(quadratic=[[1.0]], linear=[0.0], offset=0.0)
    expected_result = QuadraticFormGate.required_result_qubits([[1.0]], [0.0], 0.0)
    assert qf.num_qubits == 1 + expected_result

def test_quadratic_form_parameterized_raises_s0_30():
    """Parameterized coefficients without num_result_qubits should raise."""
    p = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[p]], linear=[0.0], offset=0.0)

def test_quadratic_form_parameterized_linear_raises_s0_31():
    """Parameterized linear without num_result_qubits should raise."""
    p = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[1.0]], linear=[p], offset=0.0)

def test_quadratic_form_parameterized_offset_raises_s0_32():
    """Parameterized offset without num_result_qubits should raise."""
    p = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[1.0]], linear=[0.0], offset=p)

def test_quadratic_form_parameterized_with_result_qubits_s0_33():
    """Parameterized coefficients with explicit num_result_qubits should work."""
    p = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[p]], linear=[0.0], offset=0.0)
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_required_result_qubits_static_s0_34():
    """QuadraticForm.required_result_qubits should delegate to QuadraticFormGate."""
    q = [[1.0, 0.0], [0.0, 1.0]]
    l = [0.0, 0.0]
    result = QuadraticForm.required_result_qubits(q, l, 0.0)
    expected = QuadraticFormGate.required_result_qubits(q, l, 0.0)
    assert result == expected

def test_quadratic_form_empty_inputs_s0_35():
    """Empty quadratic and linear should work."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=2, offset=1.0)
    assert qf.num_qubits == 3

def test_quadratic_form_little_endian_s0_36():
    """Test little_endian parameter."""
    with pytest.warns(DeprecationWarning):
        qf_le = QuadraticForm(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0], offset=0.0, little_endian=True)
        qf_be = QuadraticForm(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0], offset=0.0, little_endian=False)
    assert qf_le.num_qubits == qf_be.num_qubits

def test_quadratic_form_gate_numpy_inputs_s0_37():
    """Test with numpy array inputs."""
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    l = np.array([1.0, 0.0])
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=0.0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3

def test_quadratic_form_gate_numpy_offset_s0_38():
    """Test with numpy offset."""
    gate = QuadraticFormGate(num_result_qubits=2, offset=np.float64(3.0))
    assert gate.offset == 3.0

def test_quadratic_form_gate_definition_is_unitary_s0_39():
    """The definition of the gate should be a valid unitary circuit."""
    q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=0.0)
    defn = gate.definition
    assert defn.num_qubits == 5
    assert len(defn.data) > 0

def test_quadratic_form_gate_append_to_circuit_s0_40():
    """Test appending the gate to a larger circuit."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0])
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, [0, 1, 2])
    assert qc.num_qubits == 3
    assert len(qc.data) == 2

def test_quadratic_form_gate_required_result_qubits_empty_s0_41():
    """Empty quadratic and linear with zero offset."""
    result = QuadraticFormGate.required_result_qubits([], [], 0.0)
    assert result == 1

def test_quadratic_form_gate_required_result_qubits_only_offset_s0_42():
    """Only offset, no quadratic or linear."""
    result = QuadraticFormGate.required_result_qubits([], [], 1.0)
    assert result == 2

def test_quadratic_form_gate_required_result_qubits_negative_offset_s0_43():
    """Only negative offset."""
    result = QuadraticFormGate.required_result_qubits([], [], -1.0)
    assert result == 1

def test_quadratic_form_gate_required_result_qubits_power_of_two_s0_44():
    """Exact power of two boundary."""
    q = [[4.0]]
    l = [0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(q, l, offset)
    assert result == 4

def test_quadratic_form_gate_required_result_qubits_exact_power_s0_45():
    """Value that is exactly a power of 2 minus 1."""
    q = [[3.0]]
    l = [0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(q, l, offset)
    assert result == 3

def test_quadratic_form_gate_probability_conservation_s0_46():
    """Total probability should always be 1."""
    q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0, 0.0]
    offset = 0.0
    num_result = 3
    qc, ni, nr = _build_qf_circuit([1, 0], q, l, offset, num_result)
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert abs(np.sum(probs) - 1.0) < 1e-10

def test_quadratic_form_gate_normalization_superposition_s0_47():
    """Test normalization when input is in superposition."""
    q = [[1.0, 0.0], [0.0, 1.0]]
    l = [0.0, 0.0]
    offset = 0.0
    num_result = 3
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=q, linear=l, offset=offset)
    qc = QuantumCircuit(5)
    qc.h(0)
    qc.h(1)
    qc.append(gate, range(5))
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert abs(np.sum(probs) - 1.0) < 1e-10

def test_quadratic_form_gate_parameter_expression_s0_48():
    """QuadraticFormGate should accept ParameterExpression values."""
    p = Parameter('theta')
    q = [[p]]
    l = [0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=0.0)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 3

def test_quadratic_form_gate_parameter_offset_s0_49():
    """ParameterExpression as offset."""
    p = Parameter('alpha')
    gate = QuadraticFormGate(num_result_qubits=3, offset=p)
    assert gate.offset is p

def test_quadratic_form_gate_stores_parameters_s0_50():
    """Verify that the gate stores the input parameters."""
    q = [[1.0, 2.0], [3.0, 4.0]]
    l = [5.0, 6.0]
    offset = 7.0
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=offset)
    assert gate.quadratic == q
    assert gate.linear == l
    assert gate.offset == offset
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 4

def test_quadratic_form_gate_default_label_s0_51():
    """Default label should be 'Q(x)'."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.label == 'Q(x)'

def test_quadratic_form_gate_define_circuit_qubits_s0_52():
    """The definition circuit should have the correct number of qubits."""
    for ni, nr in [(1, 2), (2, 3), (3, 4)]:
        q = [[1.0] * ni for _ in range(ni)]
        l = [0.0] * ni
        gate = QuadraticFormGate(num_result_qubits=nr, quadratic=q, linear=l, offset=0.0)
        defn = gate.definition
        assert defn.num_qubits == ni + nr

def test_quadratic_form_gate_define_with_offset_s0_53():
    """Definition with non-zero offset should have phase gates."""
    gate = QuadraticFormGate(num_result_qubits=3, offset=2.0)
    defn = gate.definition
    op_names = [inst.operation.name for inst in defn.data]
    assert 'p' in op_names or 'phase' in op_names.lower()

def test_quadratic_form_gate_define_with_linear_s0_54():
    """Definition with linear terms should have controlled-phase gates."""
    gate = QuadraticFormGate(num_result_qubits=3, linear=[1.0])
    defn = gate.definition
    op_names = [inst.operation.name for inst in defn.data]
    assert 'cp' in op_names

def test_quadratic_form_gate_decompose_s0_55():
    """Test that the gate can be decomposed."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0])
    qc = QuantumCircuit(3)
    qc.append(gate, [0, 1, 2])
    decomposed = qc.decompose()
    assert decomposed.num_qubits == 3
    assert len(decomposed.data) > 1

# === Segment 1 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _build_qf_circuit_s1(x_bits, quadratic, linear, offset, num_result_qubits):
    """Return (circuit, num_input, num_result) for a given classical input."""
    num_input = max(1, len(linear) if linear else 0, len(quadratic) if quadratic else 0)
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    qc = QuantumCircuit(num_input + num_result_qubits)
    for i, bit in enumerate(x_bits):
        if bit:
            qc.x(i)
    qc.append(gate, range(num_input + num_result_qubits))
    return (qc, num_input, num_result_qubits)

def _measure_result_s1(qc, num_input, num_result):
    """Sample the result register and return the integer value."""
    sv = Statevector.from_instruction(qc)
    dim = sv.data.shape[0]
    probs = np.abs(sv.data) ** 2
    idx = int(np.argmax(probs))
    result = 0
    for j in range(num_result):
        bit = idx >> num_input + j & 1
        result |= bit << j
    return result

def test_quadratic_form_offset_none_defaults_to_zero_s1_1():
    """When offset is None, it should default to 0 and the circuit should work."""
    qf = QuadraticForm(num_result_qubits=2, quadratic=[[1]], linear=None, offset=None)
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(qf.to_gate(), range(3))
    result = _measure_result_s1(qc, 1, 2)
    assert result == 1
    qc2 = QuantumCircuit(3)
    qc2.append(qf.to_gate(), range(3))
    result2 = _measure_result_s1(qc2, 1, 2)
    assert result2 == 0

def test_quadratic_form_parameterized_quadratic_no_result_qubits_raises_s1_2():
    """If quadratic has ParameterExpression and num_result_qubits is None, raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[theta]], linear=[1.0], offset=0)

def test_quadratic_form_parameterized_linear_no_result_qubits_raises_s1_3():
    """If linear has ParameterExpression and num_result_qubits is None, raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[1.0]], linear=[theta], offset=0)

def test_quadratic_form_parameterized_offset_no_result_qubits_raises_s1_4():
    """If offset is ParameterExpression and num_result_qubits is None, raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[1.0]], linear=[1.0], offset=theta)

def test_quadratic_form_parameterized_with_explicit_result_qubits_s1_5():
    """Parameterized quadratic form with explicit num_result_qubits should work."""
    theta = Parameter('theta')
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[theta]], linear=[1.0], offset=0)
    assert qf.num_qubits == 1 + 3
    gate = qf.to_gate()
    assert len(gate.params) > 0

def test_quadratic_form_gate_validate_parameter_invalid_type_s1_6():
    """validate_parameter should raise CircuitError for invalid types like strings."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')

def test_quadratic_form_gate_validate_parameter_none_s1_7():
    """validate_parameter should raise for None type."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter(None)

def test_quadratic_form_gate_validate_parameter_dict_s1_8():
    """validate_parameter should raise for dict type."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter({'key': 'value'})

def test_quadratic_form_gate_validate_parameter_valid_float_s1_9():
    """validate_parameter should accept a plain float."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter(3.14)
    assert result == 3.14

def test_quadratic_form_gate_validate_parameter_valid_int_s1_10():
    """validate_parameter should accept a plain int."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter(5)
    assert result == 5

def test_quadratic_form_gate_validate_parameter_valid_list_of_floats_s1_11():
    """validate_parameter should accept a list of floats."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter([1.0, 2.0, 3.0])
    assert result == [1.0, 2.0, 3.0]

def test_quadratic_form_gate_validate_parameter_valid_nested_list_s1_12():
    """validate_parameter should accept a nested list of floats."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter([[1.0, 2.0], [3.0, 4.0]])
    assert result == [[1.0, 2.0], [3.0, 4.0]]

def test_quadratic_form_gate_validate_parameter_nested_list_with_strings_s1_13():
    """validate_parameter should raise CircuitError for nested list containing strings."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])

def test_quadratic_form_all_none_s1_14():
    """QuadraticForm with all None should create a trivial circuit."""
    qf = QuadraticForm(num_result_qubits=1, quadratic=None, linear=None, offset=None)
    assert qf.num_qubits == 2
    qc = QuantumCircuit(2)
    qc.append(qf.to_gate(), range(2))
    result = _measure_result_s1(qc, 1, 1)
    assert result == 0

def test_quadratic_form_mismatching_sizes_s1_15():
    """Mismatching quadratic and linear sizes should raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(num_result_qubits=2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0], offset=0)

def test_quadratic_form_gate_mismatching_sizes_s1_16():
    """Mismatching quadratic and linear sizes should raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0], offset=0)

def test_quadratic_form_offset_none_with_parameters_s1_17():
    """offset=None with parameterized quadratic should still raise if num_result_qubits is None."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[theta]], linear=None, offset=None)

def test_quadratic_form_gate_offset_none_s1_18():
    """QuadraticFormGate with offset=None should default to 0."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=None)
    assert gate.offset == 0
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, range(3))
    result = _measure_result_s1(qc, 1, 2)
    assert result == 2

def test_quadratic_form_parameterized_offset_explicit_result_s1_19():
    """Parameterized offset with explicit num_result_qubits should work."""
    theta = Parameter('theta')
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=theta)
    assert qf.num_qubits == 1 + 3
    gate = qf.to_gate()
    assert len(gate.params) > 0

def test_quadratic_form_gate_validate_parameter_numpy_array_s1_20():
    """validate_parameter should accept numpy arrays."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    arr = np.array([1.0, 2.0, 3.0])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_quadratic_form_gate_validate_parameter_nested_numpy_s1_21():
    """validate_parameter should accept nested numpy arrays of floats."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_quadratic_form_empty_with_offset_s1_22():
    """QuadraticForm with empty quadratic/linear but non-zero offset."""
    qf = QuadraticForm(num_result_qubits=2, quadratic=[], linear=[], offset=3.0)
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(qf.to_gate(), range(3))
    result = _measure_result_s1(qc, 1, 2)
    assert result == 3

def test_quadratic_form_only_linear_s1_23():
    """QuadraticForm with only linear terms (no quadratic)."""
    qf = QuadraticForm(num_result_qubits=3, quadratic=None, linear=[2.0, 1.0], offset=0)
    assert qf.num_qubits == 2 + 3
    qc = QuantumCircuit(5)
    qc.x(0)
    qc.x(1)
    qc.append(qf.to_gate(), range(5))
    result = _measure_result_s1(qc, 2, 3)
    assert result == 3
    qc2 = QuantumCircuit(5)
    qc2.x(0)
    qc2.append(qf.to_gate(), range(5))
    result2 = _measure_result_s1(qc2, 2, 3)
    assert result2 == 2

def test_quadratic_form_only_quadratic_s1_24():
    """QuadraticForm with only quadratic terms (no linear)."""
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[2.0, 1.0], [1.0, 3.0]], linear=None, offset=0)
    assert qf.num_qubits == 2 + 3
    qc = QuantumCircuit(5)
    qc.x(0)
    qc.x(1)
    qc.append(qf.to_gate(), range(5))
    result = _measure_result_s1(qc, 2, 3)
    assert result == 7

def test_quadratic_form_gate_all_none_s1_25():
    """QuadraticFormGate with all None should create a trivial gate."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=None, linear=None, offset=None)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.offset == 0
    assert gate.num_qubits == 2
    qc = QuantumCircuit(2)
    qc.append(gate, range(2))
    result = _measure_result_s1(qc, 1, 1)
    assert result == 0
