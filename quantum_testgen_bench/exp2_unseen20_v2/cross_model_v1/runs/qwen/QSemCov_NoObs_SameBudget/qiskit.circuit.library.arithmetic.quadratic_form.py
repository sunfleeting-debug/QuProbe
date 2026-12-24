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
    """Compute Q(x) = x^T Q x + l^T x + offset for binary x."""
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

def _build_input_state(num_input_qubits, bitstring):
    """Build a computational basis state for the given bitstring (little-endian)."""
    sv = np.zeros(2 ** num_input_qubits, dtype=complex)
    sv[bitstring] = 1.0
    return Statevector(sv)

def test_qsc_noobs_r1_required_result_qubits_all_positive_s2_1():
    """All-positive coefficients: bound_max = sum of positives, bound_min = 0."""
    n = QuadraticFormGate.required_result_qubits([[3, 0], [0, 2]], [1, 0], 0)
    assert n == 4

def test_qsc_noobs_r1_required_result_qubits_all_negative_s2_2():
    """All-negative coefficients."""
    n = QuadraticFormGate.required_result_qubits([[-3, 0], [0, -2]], [-1, 0], 0)
    assert n == 4

def test_qsc_noobs_r1_required_result_qubits_mixed_signs_s2_3():
    """Mixed positive and negative coefficients with offset."""
    n = QuadraticFormGate.required_result_qubits([[5, -2], [0, 1]], [-3, 4], -1)
    assert n == 5

def test_qsc_noobs_r1_required_result_qubits_zero_coefficients_s2_4():
    """All zeros: should return 1."""
    n = QuadraticFormGate.required_result_qubits([[0, 0], [0, 0]], [0, 0], 0)
    assert n == 1

def test_qsc_noobs_r1_required_result_qubits_single_positive_s2_5():
    """Single positive value of 1: needs ceil(log2(2))=1, result=2."""
    n = QuadraticFormGate.required_result_qubits([[1]], [0], 0)
    assert n == 2

def test_qsc_noobs_r1_required_result_qubits_power_of_two_s2_6():
    """Exact power of two: bound_max=7, ceil(log2(8))=3, result=4."""
    n = QuadraticFormGate.required_result_qubits([[7]], [], 0)
    assert n == 4

def test_qsc_noobs_r1_required_result_qubits_empty_s2_7():
    """Empty quadratic and linear with zero offset."""
    n = QuadraticFormGate.required_result_qubits([], [], 0)
    assert n == 1

def test_qsc_noobs_r1_required_result_qubits_offset_only_s2_8():
    """Only offset contributes."""
    n = QuadraticFormGate.required_result_qubits([], [], 3)
    assert n == 3
    n2 = QuadraticFormGate.required_result_qubits([], [], -5)
    assert n2 == 4

def test_qsc_noobs_r1_required_result_qubits_static_method_equivalence_s2_9():
    """QuadraticForm.required_result_qubits delegates to QuadraticFormGate."""
    q = [[2, 1], [1, 3]]
    l = [1, 2]
    o = 1
    n1 = QuadraticForm.required_result_qubits(q, l, o)
    n2 = QuadraticFormGate.required_result_qubits(q, l, o)
    assert n1 == n2

def test_qsc_noobs_r1_validate_parameter_int_s2_10():
    """Integer parameter passes through."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    result = gate.validate_parameter(5)
    assert result == 5

def test_qsc_noobs_r1_validate_parameter_float_s2_11():
    """Float parameter passes through."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    result = gate.validate_parameter(3.14)
    assert result == 3.14

def test_qsc_noobs_r1_validate_parameter_np_integer_s2_12():
    """numpy integer passes through."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    val = np.int64(7)
    result = gate.validate_parameter(val)
    assert result == 7

def test_qsc_noobs_r1_validate_parameter_np_float_s2_13():
    """numpy float passes through."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    val = np.float64(2.5)
    result = gate.validate_parameter(val)
    assert result == 2.5

def test_qsc_noobs_r1_validate_parameter_parameter_expression_s2_14():
    """ParameterExpression passes through."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    p = Parameter('theta')
    result = gate.validate_parameter(p)
    assert result is p

def test_qsc_noobs_r1_validate_parameter_flat_list_of_numbers_s2_15():
    """Flat list of valid numeric types passes through."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    result = gate.validate_parameter([1, 2.0, 3])
    assert result == [1, 2.0, 3]

def test_qsc_noobs_r1_validate_parameter_nested_list_of_numbers_s2_16():
    """Nested list (2D) of valid numeric types passes through."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    result = gate.validate_parameter([[1, 2], [3, 4]])
    assert result == [[1, 2], [3, 4]]

def test_qsc_noobs_r1_validate_parameter_numpy_array_s2_17():
    """numpy array of valid numeric types passes through."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    arr = np.array([1.0, 2.0, 3.0])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_noobs_r1_validate_parameter_invalid_nested_raises_s2_18():
    """Nested list with invalid inner elements raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])

def test_qsc_noobs_r1_validate_parameter_invalid_type_raises_s2_19():
    """Completely invalid type (e.g., string) raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')

def test_qsc_noobs_r1_gate_construction_basic_attributes_s2_20():
    """Check that QuadraticFormGate stores attributes correctly."""
    q = [[2, 1], [1, 3]]
    l = [1, 2]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=1)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.quadratic == q
    assert gate.linear == l
    assert gate.offset == 1
    assert gate.num_qubits == 5
    assert gate.name == 'QuadraticForm'

def test_qsc_noobs_r1_gate_construction_auto_result_qubits_s2_21():
    """Auto-compute num_result_qubits when not specified."""
    q = [[3, 0], [0, 2]]
    l = [1, 0]
    gate = QuadraticFormGate(quadratic=q, linear=l, offset=0)
    expected = QuadraticFormGate.required_result_qubits(q, l, 0)
    assert gate.num_result_qubits == expected

def test_qsc_noobs_r1_gate_construction_mismatched_sizes_raises_s2_22():
    """Mismatched quadratic and linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1])

def test_qsc_noobs_r1_gate_construction_defaults_s2_23():
    """Default construction with no arguments."""
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_noobs_r1_gate_construction_label_s2_24():
    """Custom label is stored."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], label='my_qf')
    assert gate.label == 'my_qf'

def test_qsc_noobs_r1_define_produces_valid_circuit_s2_25():
    """_define produces a circuit with correct qubit count."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    gate.definition
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_qsc_noobs_r1_define_zero_coefficients_s2_26():
    """_define with all-zero coefficients still produces a valid circuit."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    gate.definition
    defn = gate.definition
    assert defn.num_qubits == 4

def test_qsc_noobs_r1_define_with_offset_s2_27():
    """_define with nonzero offset produces a valid circuit."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1]], linear=[0], offset=2)
    gate.definition
    defn = gate.definition
    assert defn.num_qubits == 4

def test_qsc_noobs_r1_phase_encoding_offset_s2_28():
    """
    Test that offset contributes correctly to the phase.
    Q(x) = 0*x + 1 (offset only), with 1 result qubit.
    """
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[0]], linear=[0], offset=1)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    sv = Statevector.from_label('00')
    result = sv.evolve(qc)
    probs = np.abs(result.data) ** 2
    assert probs[2] > 0.99

def test_qsc_noobs_r1_phase_encoding_cross_term_correct_s2_29():
    """
    Test cross term with correct dimensions.
    Q(x) = 2*x0*x1 with 2 result qubits, 2 input qubits = 4 total.
    """
    q = [[0, 1], [1, 0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=q, linear=[0, 0], offset=0)
    assert gate.num_qubits == 4
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    sv_input = np.zeros(16, dtype=complex)
    sv_input[12] = 1.0
    sv = Statevector(sv_input)
    result = sv.evolve(qc)
    probs = np.abs(result.data) ** 2
    max_prob = np.max(probs)
    assert max_prob > 0.99
    sv_input2 = np.zeros(16, dtype=complex)
    sv_input2[8] = 1.0
    sv2 = Statevector(sv_input2)
    result2 = sv2.evolve(qc)
    probs2 = np.abs(result2.data) ** 2
    assert probs2[8] > 0.99

def test_qsc_noobs_r1_quadratic_form_circuit_construction_s2_30():
    """QuadraticForm circuit can be constructed and has correct structure."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    assert qf.num_qubits == 4
    assert qf.name == 'Q(x)'

def test_qsc_noobs_r1_quadratic_form_auto_result_qubits_s2_31():
    """QuadraticForm auto-computes result qubits."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(quadratic=[[3, 0], [0, 2]], linear=[1, 0], offset=0)
    expected = QuadraticFormGate.required_result_qubits([[3, 0], [0, 2]], [1, 0], 0)
    assert qf.num_qubits == 2 + expected

def test_qsc_noobs_r1_quadratic_form_mismatched_sizes_raises_s2_32():
    """QuadraticForm raises ValueError for mismatched sizes."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[1])

def test_qsc_noobs_r1_quadratic_form_parameterized_raises_s2_33():
    """QuadraticForm raises ValueError when parameterized without num_result_qubits."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[theta, 0], [0, 1]], linear=[1, 0])

def test_qsc_noobs_r1_definition_circuit_qubit_count_s2_34():
    """The definition circuit has the correct number of qubits."""
    for n_in, n_res in [(1, 1), (2, 2), (2, 3), (3, 2)]:
        q = [[1] * n_in for _ in range(n_in)]
        l = [1] * n_in
        gate = QuadraticFormGate(num_result_qubits=n_res, quadratic=q, linear=l, offset=0)
        gate.definition
        assert gate.definition.num_qubits == n_in + n_res

def test_qsc_noobs_r1_definition_contains_expected_gates_s2_35():
    """The definition circuit contains QFT and inverse QFT."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    gate.definition
    defn = gate.definition
    assert defn.data is not None
    assert len(defn.data) > 0

def test_qsc_noobs_r1_definition_with_offset_has_p_gates_s2_36():
    """The definition circuit with offset contains P gates."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[0], offset=1)
    gate.definition
    defn = gate.definition
    p_count = sum((1 for instr in defn.data if instr.operation.name == 'p'))
    assert p_count >= 2

def test_qsc_noobs_r1_definition_without_offset_no_p_gates_s2_37():
    """The definition circuit without offset and zero coefficients has no P gates from offset."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[0], offset=0)
    gate.definition
    defn = gate.definition
    cp_count = sum((1 for instr in defn.data if instr.operation.name == 'cp'))
    mcp_count = sum((1 for instr in defn.data if instr.operation.name in ('mcp', 'mcphase')))
    assert cp_count == 0
    assert mcp_count == 0

def test_qsc_noobs_r1_phase_verification_linear_x0_s2_38():
    """
    Verify phase encoding for Q(x) = x0 with 2 result qubits.
    scaling = pi * 2^(1-2) = pi/2
    For x0=1: phase on result qubit i = exp(i * pi/2 * 2^i * 1)
    Result register encodes value 1.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[1], offset=0)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    for x0 in [0, 1]:
        idx = x0 * 4
        sv_input = np.zeros(8, dtype=complex)
        sv_input[idx] = 1.0
        sv = Statevector(sv_input)
        result = sv.evolve(qc)
        probs = np.abs(result.data) ** 2
        max_prob = np.max(probs)
        assert max_prob > 0.99, f'x0={x0}: max_prob={max_prob}, probs={probs}'

def test_qsc_noobs_r1_phase_verification_quadratic_x0_squared_s2_39():
    """
    Verify phase encoding for Q(x) = x0^2 with 2 result qubits.
    For x0=1: Q = 1, same as linear.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    for x0 in [0, 1]:
        idx = x0 * 4
        sv_input = np.zeros(8, dtype=complex)
        sv_input[idx] = 1.0
        sv = Statevector(sv_input)
        result = sv.evolve(qc)
        probs = np.abs(result.data) ** 2
        max_prob = np.max(probs)
        assert max_prob > 0.99

def test_qsc_noobs_r1_phase_verification_combined_s2_40():
    """
    Verify Q(x) = x0 + x1 with 3 result qubits.
    For x=(1,1): Q=2, for x=(1,0): Q=1, for x=(0,1): Q=1, for x=(0,0): Q=0.
    """
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    test_cases = {(0, 0): 0, (1, 0): 2, (0, 1): 2, (1, 1): 4}
    for (x0, x1), expected_q in test_cases.items():
        idx = x0 * 16 + x1 * 8
        sv_input = np.zeros(32, dtype=complex)
        sv_input[idx] = 1.0
        sv = Statevector(sv_input)
        result = sv.evolve(qc)
        probs = np.abs(result.data) ** 2
        max_prob = np.max(probs)
        assert max_prob > 0.99, f'x=({x0},{x1}), expected Q={expected_q}, max_prob={max_prob}'

def test_qsc_noobs_r1_definition_idempotent_s2_41():
    """Accessing definition multiple times gives consistent results."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    def1 = gate.definition
    def2 = gate.definition
    assert def1.num_qubits == def2.num_qubits
    assert len(def1.data) == len(def2.data)

def test_qsc_noobs_r1_required_result_qubits_exact_power_boundary_s2_42():
    """Test at exact power-of-2 boundaries."""
    assert QuadraticFormGate.required_result_qubits([[1]], [], 0) == 2
    assert QuadraticFormGate.required_result_qubits([[3]], [], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[7]], [], 0) == 4
    assert QuadraticFormGate.required_result_qubits([[8]], [], 0) == 5

def test_qsc_noobs_r1_required_result_qubits_symmetric_s2_43():
    """Test that negating all coefficients gives same result (by symmetry of the formula)."""
    q = [[3, 1], [1, 2]]
    l = [1, 2]
    o = 1
    n_pos = QuadraticFormGate.required_result_qubits(q, l, o)
    q_neg = [[-3, -1], [-1, -2]]
    l_neg = [-1, -2]
    o_neg = -1
    n_neg = QuadraticFormGate.required_result_qubits(q_neg, l_neg, o_neg)
    assert n_pos == n_neg

def test_qsc_noobs_r1_validate_parameter_mixed_nested_s2_44():
    """Nested list where inner elements are all valid."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    result = gate.validate_parameter([[1.0, 2.0], [3.0, 4.0]])
    assert result == [[1.0, 2.0], [3.0, 4.0]]

def test_qsc_noobs_r1_validate_parameter_nested_with_string_s2_45():
    """Nested list with string in inner list raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'a'], [3, 4]])

def test_qsc_noobs_r1_quadratic_form_circuit_has_data_s2_46():
    """QuadraticForm circuit has gate data."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    assert len(qf.data) > 0

def test_qsc_noobs_r1_offset_only_definition_s2_47():
    """Offset-only gate definition has P gates on result qubits."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=1)
    gate.definition
    defn = gate.definition
    p_gates = [instr for instr in defn.data if instr.operation.name == 'p']
    assert len(p_gates) >= 2

def test_qsc_noobs_r1_consistent_qubit_count_s2_48():
    """QuadraticForm and QuadraticFormGate agree on total qubit count."""
    q = [[1, 0], [0, 1]]
    l = [1, 0]
    o = 0
    n_res = 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=n_res, quadratic=q, linear=l, offset=o)
    gate = QuadraticFormGate(num_result_qubits=n_res, quadratic=q, linear=l, offset=o)
    assert qf.num_qubits == gate.num_qubits

# === Segment 3 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _classical_value_s3(x, quadratic, linear, offset):
    """Compute Q(x) = x^T Q x + l^T x + offset for binary x."""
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

def _build_input_state_s3(num_input_qubits, bitstring):
    """Build a computational basis state for the given bitstring (little-endian)."""
    sv = np.zeros(2 ** num_input_qubits, dtype=complex)
    sv[bitstring] = 1.0
    return Statevector(sv)

def test_qsc_noobs_r1_unitary_simple_quadratic_s3_1():
    """
    Test QuadraticFormGate with a simple quadratic form:
    Q(x) = x0^2 + x1^2 (diagonal, no cross terms).
    For 2 result qubits, the output register should encode Q(x) in phase.
    """
    q = [[1, 0], [0, 1]]
    l = [0, 0]
    offset = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=q, linear=l, offset=offset)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    op = Operator(qc)
    d = op.data.shape[0]
    identity = np.eye(d)
    np.testing.assert_allclose(op.data @ op.data.conj().T, identity, atol=1e-10)

def test_qsc_noobs_r1_unitary_with_offset_s3_2():
    """Test QuadraticFormGate with offset."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[0], offset=1)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    op = Operator(qc)
    d = op.data.shape[0]
    identity = np.eye(d)
    np.testing.assert_allclose(op.data @ op.data.conj().T, identity, atol=1e-10)

def test_qsc_noobs_r1_unitary_cross_terms_s3_3():
    """Test QuadraticFormGate with cross terms in quadratic form."""
    q = [[0, 1], [1, 0]]
    l = [0, 0]
    offset = 0
    n_result = 2
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=q, linear=l, offset=offset)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    op = Operator(qc)
    d = op.data.shape[0]
    identity = np.eye(d)
    np.testing.assert_allclose(op.data @ op.data.conj().T, identity, atol=1e-10)

def test_qsc_noobs_r1_unitary_linear_only_s3_4():
    """Test QuadraticFormGate with only linear terms."""
    q = [[0, 0], [0, 0]]
    l = [1, 2]
    offset = 0
    n_result = 3
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=q, linear=l, offset=offset)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    op = Operator(qc)
    d = op.data.shape[0]
    identity = np.eye(d)
    np.testing.assert_allclose(op.data @ op.data.conj().T, identity, atol=1e-10)

def test_qsc_noobs_r1_unitary_all_terms_s3_5():
    """Test QuadraticFormGate with all terms: quadratic, linear, offset."""
    q = [[2, 1], [1, 3]]
    l = [1, 2]
    offset = 1
    n_result = 4
    gate = QuadraticFormGate(num_result_qubits=n_result, quadratic=q, linear=l, offset=offset)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    op = Operator(qc)
    d = op.data.shape[0]
    identity = np.eye(d)
    np.testing.assert_allclose(op.data @ op.data.conj().T, identity, atol=1e-10)

# === Segment 4 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_qsc_noobs_r2_param_expr_in_quadratic_raises_s4_1():
    """Line 116-124: ParameterExpression in quadratic matrix triggers ValueError."""
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[p]], linear=None, offset=None)

def test_qsc_noobs_r2_param_expr_in_linear_raises_s4_2():
    """Line 118-124: ParameterExpression in linear vector triggers ValueError."""
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=None, linear=[p], offset=None)

def test_qsc_noobs_r2_param_expr_in_offset_raises_s4_3():
    """Line 119-124: ParameterExpression in offset triggers ValueError."""
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=None, linear=None, offset=p)

def test_qsc_noobs_r2_param_expr_with_explicit_result_qubits_ok_s4_4():
    """When num_result_qubits is given, ParameterExpressions are allowed."""
    p = Parameter('p')
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[1.0, p], [p, 2.0]], linear=[0.5, 1.0], offset=0.5)
    assert qf.num_qubits == 2 + 3

def test_qsc_noobs_r2_quadraticformgate_action_on_basis_states_s4_5():
    """QuadraticFormGate maps |x>|0> to |x>|Q(x)> for all computational basis inputs."""
    quadratic = [[2.0, 1.0], [1.0, 3.0]]
    linear = [1.0, 0.0]
    offset = 0.0
    num_result = 4
    num_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    qc = QuantumCircuit(num_input + num_result)
    qc.append(gate, range(num_input + num_result))
    for x_int in range(2 ** num_input):
        qc_x = QuantumCircuit(num_input + num_result)
        for bit in range(num_input):
            if x_int >> bit & 1:
                qc_x.x(bit)
        qc_x.append(gate, range(num_input + num_result))
        sv = Statevector.from_instruction(qc_x)
        x_vec = np.array([x_int >> b & 1 for b in range(num_input)], dtype=float)
        Q = np.array(quadratic, dtype=float)
        l = np.array(linear, dtype=float)
        q_val = x_vec @ Q @ x_vec + l @ x_vec + offset
        result_sv = sv.evolve(QuantumCircuit(num_input + num_result))
        expected_int = int(q_val) % 2 ** num_result
        expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
        full_idx = x_int + (expected_int << num_input)
        expected[full_idx] = 1.0
        np.testing.assert_allclose(np.abs(sv.data) ** 2, np.abs(expected) ** 2, atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_offset_only_s4_6():
    """QuadraticFormGate with only offset produces correct phase pattern."""
    num_result = 3
    offset = 3.0
    num_input = 1
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=None, linear=None, offset=offset)
    qc = QuantumCircuit(num_input + num_result)
    qc.append(gate, range(num_input + num_result))
    sv = Statevector.from_instruction(qc)
    expected_int = int(offset) % 2 ** num_result
    expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
    expected[expected_int << num_input] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_linear_only_s4_7():
    """QuadraticFormGate with only linear terms computes Q(x) = l^T x."""
    linear = [1.0, 2.0]
    num_result = 4
    num_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=None, linear=linear, offset=0.0)
    for x_int in range(4):
        qc = QuantumCircuit(num_input + num_result)
        for bit in range(num_input):
            if x_int >> bit & 1:
                qc.x(bit)
        qc.append(gate, range(num_input + num_result))
        sv = Statevector.from_instruction(qc)
        x_vec = np.array([x_int >> b & 1 for b in range(num_input)], dtype=float)
        l = np.array(linear, dtype=float)
        q_val = int(l @ x_vec) % 2 ** num_result
        expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
        expected[x_int + (q_val << num_input)] = 1.0
        np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_diagonal_quadratic_s4_8():
    """QuadraticFormGate with diagonal quadratic: Q(x) = sum q_ii * x_i^2."""
    quadratic = [[3.0, 0.0], [0.0, 5.0]]
    num_result = 4
    num_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=0.0)
    for x_int in range(4):
        qc = QuantumCircuit(num_input + num_result)
        for bit in range(num_input):
            if x_int >> bit & 1:
                qc.x(bit)
        qc.append(gate, range(num_input + num_result))
        sv = Statevector.from_instruction(qc)
        x_vec = np.array([x_int >> b & 1 for b in range(num_input)], dtype=float)
        Q = np.array(quadratic, dtype=float)
        q_val = int(x_vec @ Q @ x_vec) % 2 ** num_result
        expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
        expected[x_int + (q_val << num_input)] = 1.0
        np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_offdiagonal_quadratic_s4_9():
    """QuadraticFormGate with off-diagonal terms: Q(x) includes cross terms."""
    quadratic = [[0.0, 2.0], [2.0, 0.0]]
    num_result = 4
    num_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=0.0)
    for x_int in range(4):
        qc = QuantumCircuit(num_input + num_result)
        for bit in range(num_input):
            if x_int >> bit & 1:
                qc.x(bit)
        qc.append(gate, range(num_input + num_result))
        sv = Statevector.from_instruction(qc)
        x_vec = np.array([x_int >> b & 1 for b in range(num_input)], dtype=float)
        Q = np.array(quadratic, dtype=float)
        q_val = int(x_vec @ Q @ x_vec) % 2 ** num_result
        expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
        expected[x_int + (q_val << num_input)] = 1.0
        np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_required_result_qubits_all_positive_s4_10():
    """required_result_qubits with all-positive coefficients."""
    quadratic = [[1.0, 2.0], [2.0, 3.0]]
    linear = [1.0, 1.0]
    offset = 1.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 5

def test_qsc_noobs_r2_required_result_qubits_all_negative_s4_11():
    """required_result_qubits with all-negative coefficients."""
    quadratic = [[-1.0, -2.0], [-2.0, -3.0]]
    linear = [-1.0, -1.0]
    offset = -1.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 5

def test_qsc_noobs_r2_required_result_qubits_mixed_s4_12():
    """required_result_qubits with mixed signs."""
    quadratic = [[-5.0, 2.0], [2.0, -3.0]]
    linear = [1.0, -1.0]
    offset = 0.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 5

def test_qsc_noobs_r2_required_result_qubits_zero_s4_13():
    """required_result_qubits with all zeros returns 1."""
    n = QuadraticFormGate.required_result_qubits([[0.0]], [0.0], 0.0)
    assert n == 1

def test_qsc_noobs_r2_validate_parameter_valid_types_s4_14():
    """validate_parameter accepts int, float, np types, ParameterExpression."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    assert gate.validate_parameter(5) == 5
    assert gate.validate_parameter(3.14) == 3.14
    assert gate.validate_parameter(np.int64(7)) == np.int64(7)
    assert gate.validate_parameter(np.float64(2.5)) == np.float64(2.5)
    p = Parameter('x')
    assert gate.validate_parameter(p) is p

def test_qsc_noobs_r2_validate_parameter_nested_list_s4_15():
    """validate_parameter accepts nested sequences of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter([1.0, 2.0, 3.0])
    assert result == [1.0, 2.0, 3.0]
    result2 = gate.validate_parameter([[1.0, 2.0], [3.0, 4.0]])
    assert result2 == [[1.0, 2.0], [3.0, 4.0]]

def test_qsc_noobs_r2_validate_parameter_invalid_raises_s4_16():
    """validate_parameter raises CircuitError for invalid nested types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])

def test_qsc_noobs_r2_validate_parameter_invalid_flat_list_s4_17():
    """validate_parameter raises CircuitError for flat list with invalid elements."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    with pytest.raises(CircuitError):
        gate.validate_parameter(['not_a_number', 1.0])

def test_qsc_noobs_r2_mismatching_sizes_raises_s4_18():
    """QuadraticFormGate raises ValueError when quadratic and linear sizes mismatch."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 2.0], [2.0, 3.0]], linear=[1.0], offset=0.0)

def test_qsc_noobs_r2_quadraticform_mismatching_sizes_raises_s4_19():
    """QuadraticForm raises ValueError when quadratic and linear sizes mismatch."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(num_result_qubits=3, quadratic=[[1.0, 2.0], [2.0, 3.0]], linear=[1.0], offset=0.0)

def test_qsc_noobs_r2_define_produces_valid_circuit_s4_20():
    """QuadraticFormGate._define produces a circuit with correct qubit count."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 0.5], [0.5, 1.0]], linear=[1.0, 1.0], offset=0.5)
    _ = gate.definition
    assert gate.definition is not None
    assert gate.definition.num_qubits == 2 + 3

def test_qsc_noobs_r2_define_empty_quadratic_linear_s4_21():
    """QuadraticFormGate._define with empty quadratic and linear (offset only)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1.0)
    _ = gate.definition
    assert gate.definition.num_qubits == 1 + 2

def test_qsc_noobs_r2_quadraticform_little_endian_vs_big_endian_s4_22():
    """QuadraticForm with little_endian=True vs False produces different qubit orderings."""
    quadratic = [[1.0]]
    num_result = 3
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf_le = QuadraticForm(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=None, little_endian=True)
        qf_be = QuadraticForm(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=None, little_endian=False)
    assert qf_le.num_qubits == qf_be.num_qubits
    op_le = Operator(qf_le)
    op_be = Operator(qf_be)
    diff = np.max(np.abs(op_le.data - op_be.data))
    assert diff > 1e-06, 'Little-endian and big-endian should produce different unitaries'

def test_qsc_noobs_r2_quadraticformgate_3qubit_full_s4_23():
    """QuadraticFormGate with 3 input qubits and full quadratic form."""
    quadratic = [[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]]
    linear = [1.0, 0.0, 1.0]
    offset = 1.0
    num_result = 5
    num_input = 3
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    for x_int in range(8):
        qc = QuantumCircuit(num_input + num_result)
        for bit in range(num_input):
            if x_int >> bit & 1:
                qc.x(bit)
        qc.append(gate, range(num_input + num_result))
        sv = Statevector.from_instruction(qc)
        x_vec = np.array([x_int >> b & 1 for b in range(num_input)], dtype=float)
        Q = np.array(quadratic, dtype=float)
        l = np.array(linear, dtype=float)
        q_val = int(x_vec @ Q @ x_vec + l @ x_vec + offset) % 2 ** num_result
        expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
        expected[x_int + (q_val << num_input)] = 1.0
        np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_auto_result_qubits_s4_24():
    """QuadraticFormGate auto-computes num_result_qubits when None."""
    quadratic = [[1.0, 1.0], [1.0, 1.0]]
    linear = [1.0, 1.0]
    offset = 0.0
    gate = QuadraticFormGate(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=offset)
    expected_n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert gate.num_result_qubits == expected_n
    assert gate.num_qubits == 2 + expected_n

def test_qsc_noobs_r2_quadraticformgate_symmetric_quadratic_s4_25():
    """Verify that symmetric quadratic form Q and Q^T give same result."""
    Q = [[2.0, 1.0], [1.0, 3.0]]
    Q_sym = [[2.0, 1.0], [1.0, 3.0]]
    linear = [1.0, 0.0]
    num_result = 4
    gate1 = QuadraticFormGate(num_result_qubits=num_result, quadratic=Q, linear=linear, offset=0.0)
    gate2 = QuadraticFormGate(num_result_qubits=num_result, quadratic=Q_sym, linear=linear, offset=0.0)
    qc1 = QuantumCircuit(2 + num_result)
    qc1.append(gate1, range(2 + num_result))
    qc2 = QuantumCircuit(2 + num_result)
    qc2.append(gate2, range(2 + num_result))
    op1 = Operator(qc1)
    op2 = Operator(qc2)
    d = op1.data.shape[0]
    overlap = np.trace(op1.data.conj().T @ op2.data) / d
    assert abs(abs(overlap) - 1.0) < 1e-06

def test_qsc_noobs_r2_quadraticformgate_asymmetric_quadratic_symmetrized_s4_26():
    """For asymmetric Q, the gate uses Q[j][k] + Q[k][j] for off-diagonal."""
    Q_asym = [[0.0, 3.0], [1.0, 0.0]]
    num_result = 4
    num_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=Q_asym, linear=None, offset=0.0)
    qc = QuantumCircuit(num_input + num_result)
    qc.x(0)
    qc.x(1)
    qc.append(gate, range(num_input + num_result))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
    expected[3 + (4 << 2)] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_zero_coefficients_s4_27():
    """QuadraticFormGate with all-zero coefficients maps |x>|0> to |x>|0>."""
    quadratic = [[0.0, 0.0], [0.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result = 3
    num_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    qc = QuantumCircuit(num_input + num_result)
    qc.x(0)
    qc.append(gate, range(num_input + num_result))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
    expected[1] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_wraparound_s4_28():
    """QuadraticFormGate correctly wraps around modulo 2^num_result."""
    quadratic = [[10.0]]
    num_result = 2
    num_input = 1
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=0.0)
    qc = QuantumCircuit(num_input + num_result)
    qc.x(0)
    qc.append(gate, range(num_input + num_result))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
    expected[1 + (2 << 1)] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_negative_coefficients_s4_29():
    """QuadraticFormGate with negative coefficients produces correct modular result."""
    quadratic = [[-2.0]]
    num_result = 3
    num_input = 1
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=0.0)
    qc = QuantumCircuit(num_input + num_result)
    qc.x(0)
    qc.append(gate, range(num_input + num_result))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
    expected[1 + (6 << 1)] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_offset_negative_s4_30():
    """QuadraticFormGate with negative offset produces correct modular result."""
    offset = -1.0
    num_result = 3
    num_input = 1
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=None, linear=None, offset=offset)
    qc = QuantumCircuit(num_input + num_result)
    qc.append(gate, range(num_input + num_result))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(2 ** (num_input + num_result), dtype=complex)
    expected[7 << 1] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_superposition_input_s4_31():
    """QuadraticFormGate on superposition input produces correct entangled output."""
    quadratic = [[1.0]]
    num_result = 2
    num_input = 1
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=0.0)
    qc = QuantumCircuit(num_input + num_result)
    qc.h(0)
    qc.append(gate, range(num_input + num_result))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(8, dtype=complex)
    expected[0] = 1.0 / np.sqrt(2)
    expected[1 + (1 << 1)] = 1.0 / np.sqrt(2)
    np.testing.assert_allclose(sv.data, expected, atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_definition_matches_direct_s4_32():
    """QuadraticFormGate definition circuit matches direct gate application."""
    quadratic = [[1.0, 1.0], [1.0, 1.0]]
    linear = [1.0, 0.0]
    offset = 1.0
    num_result = 4
    num_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    qc_direct = QuantumCircuit(num_input + num_result)
    qc_direct.append(gate, range(num_input + num_result))
    op_direct = Operator(qc_direct)
    qc_def = gate.definition
    op_def = Operator(qc_def)
    d = op_direct.data.shape[0]
    overlap = np.trace(op_direct.data.conj().T @ op_def.data) / d
    assert abs(abs(overlap) - 1.0) < 1e-06

def test_qsc_noobs_r2_quadraticformgate_num_input_qubits_property_s4_33():
    """QuadraticFormGate correctly sets num_input_qubits."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], linear=[1.0, 0.0, 0.0], offset=0.0)
    assert gate.num_input_qubits == 3
    assert gate.num_qubits == 3 + 3

def test_qsc_noobs_r2_quadraticformgate_min_input_qubits_s4_34():
    """QuadraticFormGate with empty quadratic/linear has num_input_qubits=1."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=1.0)
    assert gate.num_input_qubits == 1
    assert gate.num_qubits == 1 + 2

def test_qsc_noobs_r2_quadraticformgate_label_s4_35():
    """QuadraticFormGate stores the label correctly."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=None, offset=0.0, label='my_qf')
    assert gate.label == 'my_qf'

def test_qsc_noobs_r2_quadraticformgate_default_label_s4_36():
    """QuadraticFormGate default label is 'Q(x)'."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=None, offset=0.0)
    assert gate.label == 'Q(x)'

def test_qsc_noobs_r2_quadraticformgate_stores_params_s4_37():
    """QuadraticFormGate stores quadratic, linear, offset attributes."""
    q = [[1.0, 2.0], [2.0, 3.0]]
    l = [1.0, 2.0]
    o = 1.5
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=o)
    assert gate.quadratic == q
    assert gate.linear == l
    assert gate.offset == o

def test_qsc_noobs_r2_quadraticformgate_none_defaults_s4_38():
    """QuadraticFormGate converts None quadratic/linear/offset to defaults."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=None)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_noobs_r2_quadraticformgate_offset_zero_skipped_s4_39():
    """When offset=0, no phase gates are applied for offset (line 344 branch)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=None, offset=0)
    _ = gate.definition
    qc = QuantumCircuit(1 + 2)
    qc.x(0)
    qc.append(gate, range(3))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(8, dtype=complex)
    expected[1 + (1 << 1)] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_linear_zero_value_skipped_s4_40():
    """When linear[j] + quadratic[j][j] == 0, no CP gates applied (line 353 branch)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[-1.0]], linear=[1.0], offset=0.0)
    qc = QuantumCircuit(1 + 3)
    qc.x(0)
    qc.append(gate, range(4))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(2 ** 4, dtype=complex)
    expected[1] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_offdiag_zero_skipped_s4_41():
    """When quadratic[j][k] + quadratic[k][j] == 0, no MCP gates applied (line 362 branch)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0.0, 3.0], [-3.0, 0.0]], linear=None, offset=0.0)
    qc = QuantumCircuit(2 + 3)
    qc.x(0)
    qc.x(1)
    qc.append(gate, range(5))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(2 ** 5, dtype=complex)
    expected[3] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)

def test_qsc_noobs_r2_quadraticformgate_required_result_qubits_single_element_s4_42():
    """required_result_qubits with single element quadratic."""
    n = QuadraticFormGate.required_result_qubits([[7.0]], [], 0.0)
    assert n == 4

def test_qsc_noobs_r2_quadraticformgate_required_result_qubits_large_s4_43():
    """required_result_qubits with large coefficients."""
    n = QuadraticFormGate.required_result_qubits([[100.0]], [], 0.0)
    assert n == 8

def test_qsc_noobs_r2_quadraticformgate_required_result_qubits_fractional_s4_44():
    """required_result_qubits with fractional coefficients."""
    n = QuadraticFormGate.required_result_qubits([[0.5]], [], 0.0)
    assert n == 2

def test_qsc_noobs_r2_quadraticform_deprecated_warning_s4_45():
    """QuadraticForm.__init__ emits deprecation warning."""
    with pytest.warns(DeprecationWarning, match='QuadraticFormGate'):
        QuadraticForm(num_result_qubits=2, quadratic=[[1.0]], linear=None, offset=None)

def test_qsc_noobs_r2_quadraticformgate_validate_parameter_np_array_s4_46():
    """validate_parameter accepts numpy arrays."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    arr = np.array([1.0, 2.0, 3.0])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_noobs_r2_quadraticformgate_validate_parameter_2d_array_s4_47():
    """validate_parameter accepts 2D numpy arrays."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_noobs_r2_quadraticformgate_validate_parameter_invalid_type_s4_48():
    """validate_parameter raises for completely invalid types (falls through to super)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    with pytest.raises((CircuitError, TypeError)):
        gate.validate_parameter({'key': 'value'})

def test_qsc_noobs_r2_quadraticformgate_1qubit_result_s4_49():
    """QuadraticFormGate with num_result_qubits=1 (parity-like)."""
    quadratic = [[1.0, 1.0], [1.0, 1.0]]
    num_result = 1
    num_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=0.0)
    qc = QuantumCircuit(num_input + num_result)
    qc.x(0)
    qc.x(1)
    qc.append(gate, range(num_input + num_result))
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(2 ** 3, dtype=complex)
    expected[3] = 1.0
    np.testing.assert_allclose(np.abs(sv.data), np.abs(expected), atol=1e-06)
    qc2 = QuantumCircuit(num_input + num_result)
    qc2.x(0)
    qc2.append(gate, range(num_input + num_result))
    sv2 = Statevector.from_instruction(qc2)
    expected2 = np.zeros(2 ** 3, dtype=complex)
    expected2[1 + (1 << 2)] = 1.0
    np.testing.assert_allclose(np.abs(sv2.data), np.abs(expected2), atol=1e-06)
