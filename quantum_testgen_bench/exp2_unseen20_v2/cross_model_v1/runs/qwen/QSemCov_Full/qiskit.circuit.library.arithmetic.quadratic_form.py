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

# === Segment 2 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _classical_value(x, quadratic, linear, offset):
    """Compute Q(x) = x^T Q x + l^T x + offset for binary vector x."""
    n = len(x)
    val = float(offset)
    for j in range(n):
        if linear is not None and j < len(linear):
            val += float(linear[j]) * x[j]
        if quadratic is not None and j < len(quadratic):
            val += float(quadratic[j][j]) * x[j] * x[j]
            for k in range(j + 1, n):
                if k < len(quadratic) and k < len(quadratic[j]):
                    val += (float(quadratic[j][k]) + float(quadratic[k][j])) * x[j] * x[k]
    return val

def _expected_result_qubits_from_classical(quadratic, linear, offset):
    """Compute the minimum result qubits needed to represent all values."""
    n = max(len(linear) if linear else 0, len(quadratic) if quadratic else 0, 1)
    min_val = float(offset)
    max_val = float(offset)
    for bits in range(2 ** n):
        x = [bits >> i & 1 for i in range(n)]
        v = _classical_value(x, quadratic, linear, offset)
        min_val = min(min_val, v)
        max_val = max(max_val, v)
    bounds = []
    for condition in [lambda x: x < 0, lambda x: x > 0]:
        bound = 0.0
        bound += sum((sum((q_ij for q_ij in q_i if condition(q_ij))) for q_i in quadratic))
        bound += sum((l_i for l_i in linear if condition(l_i)))
        bound += offset if condition(offset) else 0
        bounds.append(bound)
    num_qubits_for_min = math.ceil(math.log2(max(-bounds[0], 1)))
    num_qubits_for_max = math.ceil(math.log2(bounds[1] + 1))
    return 1 + max(num_qubits_for_min, num_qubits_for_max)

def test_qsc_r2_param_expr_in_quadratic_raises_s2_1():
    """Line 116-124: ParameterExpression in quadratic matrix raises ValueError
    when num_result_qubits is None."""
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(num_result_qubits=None, quadratic=[[p, 0], [0, 1]], linear=[1, 0], offset=0)

def test_qsc_r2_param_expr_in_linear_raises_s2_2():
    """Line 118: ParameterExpression in linear vector raises ValueError."""
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[p, 1], offset=0)

def test_qsc_r2_param_expr_in_offset_raises_s2_3():
    """Line 119: ParameterExpression in offset raises ValueError."""
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=p)

def test_qsc_r2_param_expr_with_explicit_result_qubits_ok_s2_4():
    """When num_result_qubits is specified, ParameterExpressions are allowed."""
    p = Parameter('p')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[p, 0], [0, 1]], linear=[1, 1], offset=0)
    assert qf.num_qubits == 2 + 3

def test_qsc_r2_quadraticform_gate_validate_parameter_valid_int_s2_5():
    """validate_parameter accepts int values."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate.validate_parameter(5)
    assert result == 5

def test_qsc_r2_quadraticform_gate_validate_parameter_valid_float_s2_6():
    """validate_parameter accepts float values."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate.validate_parameter(3.14)
    assert result == pytest.approx(3.14)

def test_qsc_r2_quadraticform_gate_validate_parameter_valid_np_types_s2_7():
    """validate_parameter accepts numpy integer and float types."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    assert gate.validate_parameter(np.int64(7)) == 7
    assert gate.validate_parameter(np.float64(2.5)) == pytest.approx(2.5)

def test_qsc_r2_quadraticform_gate_validate_parameter_valid_list_of_numbers_s2_8():
    """validate_parameter accepts a list of valid numeric types."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate.validate_parameter([1, 2.5, np.int32(3)])
    assert result == [1, 2.5, np.int32(3)]

def test_qsc_r2_quadraticform_gate_validate_parameter_valid_nested_list_s2_9():
    """validate_parameter accepts nested list of valid numeric types."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    nested = [[1, 2], [3, 4]]
    result = gate.validate_parameter(nested)
    assert result == nested

def test_qsc_r2_quadraticform_gate_validate_parameter_invalid_nested_list_s2_10():
    """validate_parameter raises CircuitError for nested list with invalid types."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])

def test_qsc_r2_quadraticform_gate_validate_parameter_invalid_type_s2_11():
    """validate_parameter raises CircuitError for completely invalid type."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    with pytest.raises(CircuitError):
        gate.validate_parameter({'key': 'value'})

def test_qsc_r2_quadraticform_gate_define_produces_valid_circuit_s2_12():
    """QuadraticFormGate._define produces a valid circuit definition."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_qsc_r2_quadraticform_gate_define_with_offset_s2_13():
    """QuadraticFormGate._define with nonzero offset produces valid circuit."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[2, 0], [0, 1]], linear=[1, 0], offset=1)
    gate._define()
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_qsc_r2_quadraticform_gate_define_no_quadratic_no_linear_s2_14():
    """QuadraticFormGate._define with only offset (no quadratic/linear)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=3)
    gate._define()
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_qsc_r2_quadraticform_gate_define_cross_quadratic_s2_15():
    """QuadraticFormGate._define exercises cross-quadratic terms (j != k)."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 2], [2, 1]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_qsc_r2_quadraticform_gate_define_zero_cross_term_s2_16():
    """QuadraticFormGate._define with zero cross-quadratic terms (value==0 branch)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None

def test_qsc_r2_quadraticform_gate_define_zero_diagonal_s2_17():
    """QuadraticFormGate._define with zero diagonal (value==0 branch for linear+diag)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None

def test_qsc_r2_quadraticform_gate_required_result_qubits_all_positive_s2_18():
    """required_result_qubits with all positive coefficients."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[1, 0], [0, 2]], linear=[1, 1], offset=1)
    assert n == 4

def test_qsc_r2_quadraticform_gate_required_result_qubits_all_negative_s2_19():
    """required_result_qubits with all negative coefficients."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[-1, 0], [0, -2]], linear=[-1, -1], offset=-1)
    assert n == 4

def test_qsc_r2_quadraticform_gate_required_result_qubits_mixed_s2_20():
    """required_result_qubits with mixed positive and negative coefficients."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[-3, 0], [0, 2]], linear=[1, -1], offset=0)
    assert n == 3

def test_qsc_r2_quadraticform_gate_required_result_qubits_zero_s2_21():
    """required_result_qubits with all zeros returns 1."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    assert n == 1

def test_qsc_r2_quadraticform_gate_mismatched_sizes_raises_s2_22():
    """QuadraticFormGate raises ValueError for mismatched quadratic/linear sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r2_quadraticform_mismatched_sizes_raises_s2_23():
    """QuadraticForm raises ValueError for mismatched quadratic/linear sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r2_quadraticform_gate_unitary_action_simple_s2_24():
    """Verify QuadraticFormGate unitary action on a simple case.
    
    For Q=[[1]], l=[0], offset=0, num_result=2:
    The gate computes |x>|0..0> -> |x>|Q(x) mod 4> in the result register.
    For x=1: Q(1) = 1, so result should encode 1.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, [0, 1, 2])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[3] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_unitary_action_x0_s2_25():
    """Verify QuadraticFormGate for x=0 input with offset."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=1)
    qc = QuantumCircuit(3)
    qc.append(gate, [0, 1, 2])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[2] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_unitary_action_linear_s2_26():
    """Verify QuadraticFormGate with linear term only."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[1], offset=0)
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, [0, 1, 2])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[3] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_unitary_action_cross_term_s2_27():
    """Verify QuadraticFormGate with cross-quadratic term.
    
    Q = [[0, 1], [1, 0]], l=[0,0], offset=0
    Q(x) = (Q[0][1] + Q[1][0]) * x0 * x1 = 2 * x0 * x1
    For x=(1,1): Q = 2
    """
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0)
    qc = QuantumCircuit(5)
    qc.x(0)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3, 4])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[11] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_unitary_action_x00_s2_28():
    """Verify QuadraticFormGate with x=(0,0) gives offset only."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0)
    qc = QuantumCircuit(5)
    qc.append(gate, [0, 1, 2, 3, 4])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[0] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_deprecated_but_functional_s2_29():
    """QuadraticForm (deprecated) still produces correct circuit."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    assert qf.num_qubits == 3
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.compose(qf, inplace=True)
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[3] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_auto_result_qubits_s2_30():
    """QuadraticForm auto-computes num_result_qubits when None."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    expected_n_result = QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)
    assert qf.num_qubits == 2 + expected_n_result

def test_qsc_r2_quadraticform_gate_auto_result_qubits_s2_31():
    """QuadraticFormGate auto-computes num_result_qubits when None."""
    gate = QuadraticFormGate(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    expected = QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)
    assert gate.num_result_qubits == expected
    assert gate.num_qubits == 2 + expected

def test_qsc_r2_quadraticform_gate_stores_parameters_s2_32():
    """QuadraticFormGate correctly stores quadratic, linear, offset."""
    quad = [[2, 1], [1, 3]]
    lin = [1, 2]
    off = 1
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quad, linear=lin, offset=off)
    assert gate.quadratic == quad
    assert gate.linear == lin
    assert gate.offset == off
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 4

def test_qsc_r2_quadraticform_gate_default_parameters_s2_33():
    """QuadraticFormGate with default None parameters."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1

def test_qsc_r2_quadraticform_gate_label_s2_34():
    """QuadraticFormGate stores label correctly."""
    gate = QuadraticFormGate(num_result_qubits=2, label='my_gate')
    assert gate.label == 'my_gate'

def test_qsc_r2_quadraticform_gate_define_only_linear_s2_35():
    """QuadraticFormGate._define with only linear (no quadratic)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[1, 1], offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == 2 + 2

def test_qsc_r2_quadraticform_gate_define_only_quadratic_s2_36():
    """QuadraticFormGate._define with only quadratic (no linear)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=None, offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == 2 + 3

def test_qsc_r2_quadraticform_gate_define_only_offset_s2_37():
    """QuadraticFormGate._define with only offset."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=2)
    gate._define()
    defn = gate.definition
    assert defn is not None

def test_qsc_r2_quadraticform_gate_define_zero_offset_s2_38():
    """QuadraticFormGate._define with zero offset (offset==0 branch)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None

def test_qsc_r2_quadraticform_gate_required_result_qubits_single_positive_s2_39():
    """required_result_qubits with single positive value."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[1]], linear=[0], offset=0)
    assert n == 2

def test_qsc_r2_quadraticform_gate_required_result_qubits_large_s2_40():
    """required_result_qubits with large coefficients."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[10, 0], [0, 10]], linear=[0, 0], offset=0)
    assert n == 6

def test_qsc_r2_quadraticform_gate_required_result_qubits_with_offset_only_s2_41():
    """required_result_qubits with only offset."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=5)
    assert n == 4

def test_qsc_r2_quadraticform_gate_required_result_qubits_negative_offset_s2_42():
    """required_result_qubits with negative offset."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=-3)
    assert n == 3

def test_qsc_r2_quadraticform_gate_unitary_offset_only_s2_43():
    """Verify QuadraticFormGate with only offset (no input dependence)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=2)
    qc = QuantumCircuit(3)
    qc.append(gate, [0, 1, 2])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[4] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_unitary_wrap_around_s2_44():
    """Verify QuadraticFormGate wraps around modulo 2^num_result_qubits.
    
    Q = [[3]], num_result=2: Q(1) = 3, which fits in 2 qubits (max=3).
    Q = [[4]], num_result=2: Q(1) = 4, which wraps to 0 mod 4.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[4]], linear=[0], offset=0)
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, [0, 1, 2])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[1] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_unitary_max_value_s2_45():
    """Verify QuadraticFormGate with maximum representable value.
    
    Q = [[3]], num_result=2: Q(1) = 3 = max for 2 qubits.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[3]], linear=[0], offset=0)
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, [0, 1, 2])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[7] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_num_qubits_property_s2_46():
    """QuadraticFormGate.num_qubits equals input + result qubits."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1], [0, 0]], linear=[1, 1, 1], offset=0)
    assert gate.num_qubits == 3 + 3

def test_qsc_r2_quadraticform_gate_name_s2_47():
    """QuadraticFormGate has correct name."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.name == 'QuadraticForm'

def test_qsc_r2_quadraticform_gate_validate_parameter_np_ndarray_s2_48():
    """validate_parameter accepts numpy ndarray of valid types."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    arr = np.array([1, 2, 3])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_r2_quadraticform_gate_validate_parameter_2d_ndarray_s2_49():
    """validate_parameter accepts 2D numpy ndarray."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    arr = np.array([[1, 2], [3, 4]])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_r2_quadraticform_gate_validate_parameter_mixed_types_s2_50():
    """validate_parameter accepts mixed int/float/np types in list."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    mixed = [1, 2.5, np.float32(3.0), np.int8(4)]
    result = gate.validate_parameter(mixed)
    assert len(result) == 4

def test_qsc_r2_quadraticform_gate_validate_parameter_nested_mixed_s2_51():
    """validate_parameter accepts nested list with mixed valid types."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    nested = [[1, 2.5], [np.int32(3), 4.0]]
    result = gate.validate_parameter(nested)
    assert len(result) == 2
    assert len(result[0]) == 2
    assert len(result[1]) == 2

def test_qsc_r2_quadraticform_gate_validate_parameter_nested_invalid_s2_52():
    """validate_parameter raises for nested list with string in inner list."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_qsc_r2_quadraticform_gate_define_asymmetric_cross_s2_53():
    """QuadraticFormGate._define with asymmetric quadratic (Q[j][k] != Q[k][j])."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[0, 3], [1, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[19] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_define_asymmetric_x10_s2_54():
    """QuadraticFormGate asymmetric cross term with x=(1,0) gives 0."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[0, 3], [1, 0]], linear=[0, 0], offset=0)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[1] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_define_asymmetric_x01_s2_55():
    """QuadraticFormGate asymmetric cross term with x=(0,1) gives 0."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[0, 3], [1, 0]], linear=[0, 0], offset=0)
    qc = QuantumCircuit(6)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[2] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_define_diagonal_and_cross_s2_56():
    """QuadraticFormGate._define exercises both diagonal and cross terms."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[2, 1], [1, 3]], linear=[1, 0], offset=1)
    gate._define()
    defn = gate.definition
    assert defn is not None
    for x0 in [0, 1]:
        for x1 in [0, 1]:
            qc = QuantumCircuit(6)
            if x0:
                qc.x(0)
            if x1:
                qc.x(1)
            qc.append(gate, [0, 1, 2, 3, 4, 5])
            sv = Statevector.from_instruction(qc)
            probs = np.abs(sv.data) ** 2
            expected_val = 3 * x0 + 2 * x0 * x1 + 3 * x1 + 1
            result_bits = [expected_val >> i & 1 for i in range(4)]
            expected_index = x0 + 2 * x1 + 4 * result_bits[0] + 8 * result_bits[1] + 16 * result_bits[2] + 32 * result_bits[3]
            assert probs[expected_index] == pytest.approx(1.0, abs=1e-10), f'Failed for x=({x0},{x1}), expected_val={expected_val}'

def test_qsc_r2_quadraticform_gate_define_empty_quadratic_linear_s2_57():
    """QuadraticFormGate._define with empty quadratic and linear lists."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None
    qc = QuantumCircuit(3)
    qc.append(gate, [0, 1, 2])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[0] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_define_empty_with_offset_s2_58():
    """QuadraticFormGate._define with empty quadratic/linear but nonzero offset."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1)
    gate._define()
    defn = gate.definition
    assert defn is not None
    qc = QuantumCircuit(3)
    qc.append(gate, [0, 1, 2])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[2] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_qubits_s2_59():
    """QuadraticFormGate with 3 input qubits exercises all cross terms."""
    quad = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[31] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_cross_terms_s2_60():
    """QuadraticFormGate with 3 input qubits and cross terms."""
    quad = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[19] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_cross_x100_s2_61():
    """QuadraticFormGate cross terms with x=(1,0,0) gives 0."""
    quad = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[1] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_cross_x010_s2_62():
    """QuadraticFormGate cross terms with x=(0,1,0) gives 0."""
    quad = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[2] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_cross_x001_s2_63():
    """QuadraticFormGate cross terms with x=(0,0,1) gives 0."""
    quad = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(2)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[4] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_cross_x111_s2_64():
    """QuadraticFormGate cross terms with x=(1,1,1)."""
    quad = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[23] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_cross_x101_s2_65():
    """QuadraticFormGate cross terms with x=(1,0,1)."""
    quad = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.x(2)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[5] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_cross_x011_s2_66():
    """QuadraticFormGate cross terms with x=(0,1,1)."""
    quad = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(1)
    qc.x(2)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[6] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_all_cross_s2_67():
    """QuadraticFormGate with all cross terms nonzero."""
    quad = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[55] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_all_cross_x110_s2_68():
    """QuadraticFormGate all cross terms with x=(1,1,0)."""
    quad = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[19] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_all_cross_x101_s2_69():
    """QuadraticFormGate all cross terms with x=(1,0,1)."""
    quad = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.x(2)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[21] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_all_cross_x011_s2_70():
    """QuadraticFormGate all cross terms with x=(0,1,1)."""
    quad = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(1)
    qc.x(2)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[22] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_all_cross_single_s2_71():
    """QuadraticFormGate all cross terms with single input set."""
    quad = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(0)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[1] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_all_cross_zero_s2_72():
    """QuadraticFormGate all cross terms with all zeros."""
    quad = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[0] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_all_cross_x001_s2_73():
    """QuadraticFormGate all cross terms with x=(0,0,1)."""
    quad = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(2)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[4] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_all_cross_x010_s2_74():
    """QuadraticFormGate all cross terms with x=(0,1,0)."""
    quad = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    lin = [0, 0, 0]
    off = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    qc = QuantumCircuit(6)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3, 4, 5])
    sv = Statevector.from_instruction(qc)
    probs = np.abs(sv.data) ** 2
    assert probs[2] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_quadraticform_gate_3_input_diagonal_and_cross_s2_75():
    """QuadraticFormGate with both diagonal and cross terms, 3 inputs."""
    quad = [[1, 1, 0], [1, 2, 0], [0, 0, 3]]
    lin = [1, 0, 1]
    off = 1
    n_result = 4
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    for x0 in [0, 1]:
        for x1 in [0, 1]:
            for x2 in [0, 1]:
                qc = QuantumCircuit(7)
                if x0:
                    qc.x(0)

# === Segment 3 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_qsc_r2_quadraticform_gate_unitary_all_inputs_s3_1():
    """Exhaustively verify QuadraticFormGate for all inputs of a 2-qubit case.

    Q = [[1, 1], [1, 0]], l=[1, 0], offset=1
    Q(x0,x1) = x0^2 + 2*x0*x1 + 0*x1^2 + x0 + 1
    For binary: x^2 = x, so Q = x0 + 2*x0*x1 + x0 + 1 = 2*x0 + 2*x0*x1 + 1
    """
    quad = [[1, 1], [1, 0]]
    lin = [1, 0]
    off = 1
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    for x0 in [0, 1]:
        for x1 in [0, 1]:
            qc = QuantumCircuit(5)
            if x0:
                qc.x(0)
            if x1:
                qc.x(1)
            qc.append(gate, [0, 1, 2, 3, 4])
            sv = Statevector.from_instruction(qc)
            probs = np.abs(sv.data) ** 2
            x = [x0, x1]
            expected_val = int(round(off + lin[0] * x0 + lin[1] * x1 + quad[0][0] * x0 * x0 + (quad[0][1] + quad[1][0]) * x0 * x1 + quad[1][1] * x1 * x1))
            result_bits = [expected_val >> i & 1 for i in range(n_result)]
            expected_index = x0 + 2 * x1 + 4 * result_bits[0] + 8 * result_bits[1] + 16 * result_bits[2]
            assert probs[expected_index] == pytest.approx(1.0, abs=1e-10), f'Failed for x=({x0},{x1}), expected_val={expected_val}, expected_index={expected_index}'
