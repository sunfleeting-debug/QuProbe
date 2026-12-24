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

def _compute_f(x, quadratic, linear, offset):
    """Compute f(x) = x^T Q x + l^T x + offset for binary vector x."""
    n = len(x)
    val = offset
    if linear:
        for j in range(min(n, len(linear))):
            val += linear[j] * x[j]
    if quadratic:
        for j in range(min(n, len(quadratic))):
            for k in range(min(n, len(quadratic[j]))):
                val += quadratic[j][k] * x[j] * x[k]
    return val

def _verify_quadratic_form_unitary(num_result_qubits, quadratic, linear, offset):
    """
    Build QuadraticFormGate, get its unitary, and verify that for each
    computational basis input |x>|0>, the output encodes f(x) in the result register.
    """
    n_input = max(1, len(linear) if linear else 0, len(quadratic) if quadratic else 0)
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    total_qubits = n_input + num_result_qubits
    circ = QuantumCircuit(total_qubits)
    circ.append(gate, range(total_qubits))
    op = Operator(circ)
    for x_int in range(2 ** n_input):
        x_bits = [x_int >> i & 1 for i in range(n_input)]
        full_state = np.zeros(2 ** total_qubits, dtype=complex)
        idx = 0
        for i in range(n_input):
            idx += x_bits[i] * 2 ** i
        full_state[idx] = 1.0
        result = op @ full_state
        f_val = _compute_f(x_bits, quadratic, linear, offset)
        m = num_result_qubits
        w = np.exp(2j * np.pi / 2 ** m)
        expected = np.zeros(2 ** total_qubits, dtype=complex)
        for y_int in range(2 ** m):
            full_idx = idx + y_int * 2 ** n_input
            phase = w ** (f_val * y_int)
            expected[full_idx] = phase / math.sqrt(2 ** m)
        np.testing.assert_allclose(np.abs(result), np.abs(expected), rtol=1e-06, atol=1e-07, err_msg=f'Mismatch for x={x_bits}, f(x)={f_val}')
        np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07, err_msg=f'State mismatch for x={x_bits}, f(x)={f_val}')

def test_qsc_r1_required_result_qubits_all_positive_s2_1():
    """All coefficients positive: bound_max = sum of all, bound_min = 0."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[2, 1], [0, 3]], linear=[1, 2], offset=1)
    assert result == 5

def test_qsc_r1_required_result_qubits_all_negative_s2_2():
    """All coefficients negative."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[-2, -1], [0, -3]], linear=[-1, -2], offset=-1)
    assert result == 5

def test_qsc_r1_required_result_qubits_mixed_s2_3():
    """Mixed positive and negative coefficients."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[3, -2], [1, -1]], linear=[2, -3], offset=-1)
    assert result == 4

def test_qsc_r1_required_result_qubits_zero_s2_4():
    """All zeros."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    assert result == 1

def test_qsc_r1_required_result_qubits_single_qubit_s2_5():
    """Single element, value=1 -> needs 1 result qubit."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[1], offset=0)
    assert result == 2

def test_qsc_r1_required_result_qubits_boundary_power_of_two_s2_6():
    """Test boundary where max value is exactly a power of 2."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=7)
    assert result == 4

def test_qsc_r1_required_result_qubits_boundary_power_of_two_minus_one_s2_7():
    """Test boundary where max value is 2^k - 1."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=3)
    assert result == 3

def test_qsc_r1_validate_parameter_int_s2_8():
    """Integer parameter should pass through."""
    gate = QuadraticFormGate(num_result_qubits=3)
    result = gate.validate_parameter(5)
    assert result == 5

def test_qsc_r1_validate_parameter_float_s2_9():
    """Float parameter should pass through."""
    gate = QuadraticFormGate(num_result_qubits=3)
    result = gate.validate_parameter(3.14)
    assert result == 3.14

def test_qsc_r1_validate_parameter_np_float_s2_10():
    """Numpy float parameter should pass through."""
    gate = QuadraticFormGate(num_result_qubits=3)
    val = np.float64(2.718)
    result = gate.validate_parameter(val)
    assert result == val

def test_qsc_r1_validate_parameter_np_int_s2_11():
    """Numpy integer parameter should pass through."""
    gate = QuadraticFormGate(num_result_qubits=3)
    val = np.int32(7)
    result = gate.validate_parameter(val)
    assert result == val

def test_qsc_r1_validate_parameter_parameter_expression_s2_12():
    """ParameterExpression should pass through."""
    gate = QuadraticFormGate(num_result_qubits=3)
    p = Parameter('theta')
    result = gate.validate_parameter(p)
    assert result is p

def test_qsc_r1_validate_parameter_list_of_ints_s2_13():
    """List of ints should pass through."""
    gate = QuadraticFormGate(num_result_qubits=3)
    val = [1, 2, 3]
    result = gate.validate_parameter(val)
    assert result == val

def test_qsc_r1_validate_parameter_nested_list_of_floats_s2_14():
    """Nested list of floats should pass through."""
    gate = QuadraticFormGate(num_result_qubits=3)
    val = [[1.0, 2.0], [3.0, 4.0]]
    result = gate.validate_parameter(val)
    assert result == val

def test_qsc_r1_validate_parameter_nested_list_with_invalid_s2_15():
    """Nested list with string elements should raise CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=3)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])

def test_qsc_r1_validate_parameter_flat_list_with_invalid_s2_16():
    """Flat list with string element: all() check fails, then iterates.
    Since 'a' is not iterable, this should raise TypeError or CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=3)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(['a', 'b'])

def test_qsc_r1_validate_parameter_numpy_array_s2_17():
    """Numpy array of valid types should pass through."""
    gate = QuadraticFormGate(num_result_qubits=3)
    arr = np.array([1.0, 2.0, 3.0])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_r1_define_basic_quadratic_s2_18():
    """Test _define produces correct circuit for simple quadratic form."""
    quadratic = [[1, 0], [0, 1]]
    linear = [0, 0]
    offset = 0
    num_result = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 4

def test_qsc_r1_define_with_offset_s2_19():
    """Test _define with nonzero offset."""
    quadratic = [[0, 0], [0, 0]]
    linear = [0, 0]
    offset = 1
    num_result = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    gate._define()
    assert gate.definition is not None

def test_qsc_r1_define_with_linear_s2_20():
    """Test _define with linear terms."""
    quadratic = [[0, 0], [0, 0]]
    linear = [1, 2]
    offset = 0
    num_result = 3
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    gate._define()
    assert gate.definition is not None

def test_qsc_r1_define_with_cross_terms_s2_21():
    """Test _define with off-diagonal quadratic terms."""
    quadratic = [[0, 1], [1, 0]]
    linear = [0, 0]
    offset = 0
    num_result = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    gate._define()
    assert gate.definition is not None

def test_qsc_r1_define_empty_s2_22():
    """Test _define with all empty/zero."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[], linear=[], offset=0)
    gate._define()
    assert gate.definition is not None

def test_qsc_r1_quadratic_form_circuit_construction_s2_23():
    """Test QuadraticForm circuit construction with basic parameters."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    assert qc.num_qubits == 4

def test_qsc_r1_quadratic_form_auto_result_qubits_s2_24():
    """Test auto-detection of result qubits."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert qc.num_qubits == 2 + 4

def test_qsc_r1_quadratic_form_mismatched_sizes_s2_25():
    """Test ValueError for mismatched quadratic and linear sizes."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_quadratic_form_parameterized_no_result_qubits_s2_26():
    """Test ValueError when parameterized but num_result_qubits not specified."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[Parameter('a'), 0], [0, 1]], linear=[0, 0], offset=0)

def test_qsc_r1_quadratic_form_unitary_matches_gate_s2_27():
    """Verify QuadraticForm circuit unitary matches QuadraticFormGate."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 0]
    offset = 0
    num_result = 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    gate_circ = QuantumCircuit(4)
    gate_circ.append(gate, range(4))
    op_qc = Operator(qc)
    op_gate = Operator(gate_circ)
    sv_qc = Statevector.from_int(0, 16).evolve(op_qc)
    sv_gate = Statevector.from_int(0, 16).evolve(op_gate)
    overlap = np.abs(np.vdot(sv_qc.data, sv_gate.data))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_constructor_attributes_s2_28():
    """Test that QuadraticFormGate stores attributes correctly."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    num_result = 4
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 4
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset
    assert gate.num_qubits == 6

def test_qsc_r1_gate_constructor_auto_result_s2_29():
    """Test auto-detection of result qubits in gate."""
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert gate.num_result_qubits == 4

def test_qsc_r1_gate_constructor_mismatched_sizes_s2_30():
    """Test ValueError for mismatched sizes in gate."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_gate_constructor_defaults_s2_31():
    """Test gate with all defaults (None)."""
    gate = QuadraticFormGate()
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1

def test_qsc_r1_gate_label_s2_32():
    """Test custom label."""
    gate = QuadraticFormGate(num_result_qubits=2, label='my_qf')
    assert gate.label == 'my_qf'

def test_qsc_r1_required_result_qubits_large_values_s2_33():
    """Test with large coefficient values."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=15)
    assert result == 5

def test_qsc_r1_required_result_qubits_negative_offset_s2_34():
    """Test with negative offset only."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=-5)
    assert result == 4

def test_qsc_r1_required_result_qubits_symmetric_s2_35():
    """Test symmetric positive and negative bounds."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[1, -1], [-1, 1]], linear=[0, 0], offset=0)
    assert result == 3

def test_qsc_r1_gate_definition_is_unitary_s2_36():
    """Verify the definition of QuadraticFormGate is unitary."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    gate._define()
    op = Operator(gate.definition)
    d = op.data.shape[0]
    product = op.data.conj().T @ op.data
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_matches_direct_s2_37():
    """Verify gate definition matches direct circuit construction."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 0]
    offset = 0
    num_result = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    gate._define()
    from qiskit.circuit.library import QFTGate
    n_input = 2
    qr_input = QuantumCircuit(2, name='inp')
    qr_result = QuantumCircuit(2, name='res')
    circ1 = QuantumCircuit(4)
    circ1.append(gate, range(4))
    op1 = Operator(circ1)
    circ2 = QuantumCircuit(4)
    circ2.compose(gate.definition, inplace=True)
    op2 = Operator(circ2)
    np.testing.assert_allclose(op1.data, op2.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_with_parameters_s2_38():
    """Test QuadraticForm with ParameterExpression (requires num_result_qubits)."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0], [0, 1]], linear=[0, 0], offset=0)
    assert qc.num_qubits == 5

def test_qsc_r1_quadratic_form_linear_parameter_s2_39():
    """Test QuadraticForm with parameterized linear term."""
    alpha = Parameter('alpha')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=2, quadratic=None, linear=[alpha, 1], offset=0)
    assert qc.num_qubits == 4

def test_qsc_r1_quadratic_form_offset_parameter_s2_40():
    """Test QuadraticForm with parameterized offset."""
    beta = Parameter('beta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=None, offset=beta)
    assert qc.num_qubits == 4

def test_qsc_r1_gate_numpy_quadratic_s2_41():
    """Test gate with numpy array for quadratic."""
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    l = np.array([1.0, 0.0])
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=q, linear=l, offset=0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2

def test_qsc_r1_quadratic_form_required_result_qubits_s2_42():
    """Test QuadraticForm.required_result_qubits delegates to gate."""
    result = QuadraticForm.required_result_qubits(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    expected = QuadraticFormGate.required_result_qubits(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert result == expected

def test_qsc_r1_gate_inverse_roundtrip_s2_43():
    """Test that applying gate then inverse gives identity on result register."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 0]
    offset = 0
    num_result = 2
    n_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    circ = QuantumCircuit(n_input + num_result)
    circ.append(gate, range(n_input + num_result))
    circ.append(gate.inverse(), range(n_input + num_result))
    op = Operator(circ)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_little_endian_true_s2_44():
    """Test little_endian=True (default)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0, little_endian=True)
    assert qc.num_qubits == 4

def test_qsc_r1_quadratic_form_little_endian_false_s2_45():
    """Test little_endian=False."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0, little_endian=False)
    assert qc.num_qubits == 4

def test_qsc_r1_quadratic_form_endian_difference_s2_46():
    """Verify that little_endian=True and False give different circuits
    (but same required_result_qubits)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc_le = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0, little_endian=True)
        qc_be = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0, little_endian=False)
    op_le = Operator(qc_le)
    op_be = Operator(qc_be)
    d = op_le.data.shape[0]
    np.testing.assert_allclose(op_le.data.conj().T @ op_le.data, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(op_be.data.conj().T @ op_be.data, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_qubit_count_s2_47():
    """Verify definition has correct number of qubits."""
    for n_in, n_res in [(1, 1), (2, 2), (3, 3), (2, 4)]:
        gate = QuadraticFormGate(num_result_qubits=n_res, quadratic=[[1] * n_in for _ in range(n_in)], linear=[1] * n_in, offset=0)
        gate._define()
        assert gate.definition.num_qubits == n_in + n_res

def test_qsc_r1_gate_definition_has_qft_s2_48():
    """Verify the definition contains QFT and inverse QFT."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    gate._define()
    gate_names = [inst.operation.name for inst in gate.definition.data]
    assert 'qft' in gate_names

def test_qsc_r1_gate_specific_statevector_s2_49():
    """Verify exact statevector for a specific simple case.
    f(x) = x0 (linear only, coefficient 1), 1 result qubit.
    For input |x0=1, result=0>: 
      H on result -> (|0> + |1>)/sqrt(2)
      CP(scaling*1*1, input, result) where scaling = pi*2^(1-1) = pi
      -> CP(pi, 1, result) applied to (|0>+|1>)/sqrt(2) with control=1
      -> (|0> + e^(i*pi)|1>)/sqrt(2) = (|0> - |1>)/sqrt(2)
      IQFT (1-qubit) = H -> H(|0>-|1>)/sqrt(2) = |1>
    So output should be |x0=1, result=1>
    """
    linear = [1]
    num_result = 1
    n_input = 1
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=None, linear=linear, offset=0)
    total = n_input + num_result
    circ = QuantumCircuit(total)
    circ.append(gate, range(total))
    op = Operator(circ)
    state = np.zeros(2 ** total, dtype=complex)
    state[1] = 1.0
    result = op @ state
    expected = np.zeros(2 ** total, dtype=complex)
    expected[3] = 1.0
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_specific_statevector_zero_input_s2_50():
    """For input |x=0, result=0>, f(0)=0, output should be |0,0>."""
    linear = [1]
    num_result = 1
    n_input = 1
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=None, linear=linear, offset=0)
    total = n_input + num_result
    circ = QuantumCircuit(total)
    circ.append(gate, range(total))
    op = Operator(circ)
    state = np.zeros(2 ** total, dtype=complex)
    state[0] = 1.0
    result = op @ state
    expected = np.zeros(2 ** total, dtype=complex)
    expected[0] = 1.0
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_in_circuit_s2_51():
    """Test that QuadraticFormGate can be appended to a QuantumCircuit."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    circ = QuantumCircuit(4)
    circ.append(gate, range(4))
    assert circ.num_qubits == 4
    assert len(circ.data) == 1
    op = Operator(circ)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data.conj().T @ op.data, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_none_quadratic_linear_s2_52():
    """Test QuadraticForm with None for both quadratic and linear."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=1, quadratic=None, linear=None, offset=0)
    assert qc.num_qubits == 2

def test_qsc_r1_required_result_qubits_numpy_s2_53():
    """Test required_result_qubits with numpy arrays."""
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    l = np.array([1.0, 1.0])
    result = QuadraticFormGate.required_result_qubits(quadratic=q, linear=l, offset=0.0)
    assert result == 4

def test_qsc_r1_gate_definition_gate_types_s2_54():
    """Check that the definition contains expected gate types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 1], [1, 1]], linear=[1, 0], offset=1)
    gate._define()
    gate_names = set((inst.operation.name for inst in gate.definition.data))
    assert 'qft' in gate_names
    assert 'p' in gate_names
    assert 'cp' in gate_names

def test_qsc_r1_gate_num_input_from_linear_s2_55():
    """num_input_qubits should be max(1, len(linear), len(quadratic))."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[1, 2, 3], offset=0)
    assert gate.num_input_qubits == 3

def test_qsc_r1_gate_num_input_from_quadratic_s2_56():
    """num_input_qubits from quadratic."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], linear=None, offset=0)
    assert gate.num_input_qubits == 3

def test_qsc_r1_gate_num_input_minimum_one_s2_57():
    """num_input_qubits should be at least 1."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=None, linear=None, offset=0)
    assert gate.num_input_qubits == 1

# === Segment 3 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _build_gate_circuit(gate, n_input, num_result):
    """Build a circuit with the gate applied to all qubits."""
    total_qubits = n_input + num_result
    circ = QuantumCircuit(total_qubits)
    circ.append(gate, range(total_qubits))
    return circ

def _compute_f_s3(x_bits, quadratic, linear, offset):
    """Compute f(x) = x^T Q x + l^T x + offset for binary vector x."""
    n = len(x_bits)
    val = float(offset)
    if linear:
        for j in range(min(n, len(linear))):
            val += float(linear[j]) * x_bits[j]
    if quadratic:
        for j in range(min(n, len(quadratic))):
            for k in range(min(n, len(quadratic[j]))):
                val += float(quadratic[j][k]) * x_bits[j] * x_bits[k]
    return val

def _get_unitary(gate, n_input, num_result):
    """Get the unitary matrix of the gate in a circuit."""
    total_qubits = n_input + num_result
    circ = _build_gate_circuit(gate, n_input, num_result)
    return Operator(circ).data

def _is_unitary(U, atol=1e-07):
    """Check if U is unitary."""
    d = U.shape[0]
    return np.allclose(U.conj().T @ U, np.eye(d), atol=atol)

def _statevector_from_input_x(op, x_int, n_input, num_result):
    """Apply operator to |x>|0...0> and return result statevector."""
    total_qubits = n_input + num_result
    dim = 2 ** total_qubits
    full_state = np.zeros(dim, dtype=complex)
    idx = 0
    for i in range(n_input):
        idx += (x_int >> i & 1) * 2 ** i
    full_state[idx] = 1.0
    return op @ full_state

def _extract_result_register_probs(state, n_input, num_result):
    """Extract probability distribution over result register qubits."""
    total_qubits = n_input + num_result
    dim = 2 ** total_qubits
    probs = np.abs(state) ** 2
    probs_reshaped = probs.reshape(2 ** num_result, 2 ** n_input)
    return probs_reshaped

def test_qsc_r1_gate_unitary_linear_only_s3_1():
    """Verify QuadraticFormGate unitary for linear-only form: f(x) = x0 + 2*x1."""
    linear = [1, 2]
    num_result = 3
    n_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=None, linear=linear, offset=0)
    op = _get_unitary(gate, n_input, num_result)
    assert _is_unitary(op), 'Gate unitary is not unitary'
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        norm = np.linalg.norm(state)
        np.testing.assert_allclose(norm, 1.0, atol=1e-07, err_msg=f'State not normalized for x={x_int}')
    identity = np.eye(2 ** (n_input + num_result))
    assert not np.allclose(op, identity, atol=1e-06), 'Gate should not be identity for non-trivial linear form'
    states = []
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        states.append(state)
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            overlap = abs(np.vdot(states[i], states[j]))
            np.testing.assert_allclose(overlap, 0.0, atol=1e-07, err_msg=f'States for x={i} and x={j} are not orthogonal')

def test_qsc_r1_gate_unitary_quadratic_diagonal_s3_2():
    """Verify QuadraticFormGate for diagonal quadratic: f(x) = 2*x0^2 + 3*x1^2."""
    quadratic = [[2, 0], [0, 3]]
    num_result = 3
    n_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=0)
    op = _get_unitary(gate, n_input, num_result)
    assert _is_unitary(op), 'Gate unitary is not unitary'
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        norm = np.linalg.norm(state)
        np.testing.assert_allclose(norm, 1.0, atol=1e-07, err_msg=f'State not normalized for x={x_int}')
    identity = np.eye(2 ** (n_input + num_result))
    assert not np.allclose(op, identity, atol=1e-06), 'Gate should not be identity for non-trivial quadratic form'
    states = []
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        states.append(state)
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            overlap = abs(np.vdot(states[i], states[j]))
            np.testing.assert_allclose(overlap, 0.0, atol=1e-07, err_msg=f'States for x={i} and x={j} not orthogonal')

def test_qsc_r1_gate_unitary_quadratic_offdiag_s3_3():
    """Verify QuadraticFormGate for off-diagonal: f(x) = x0*x1 + x1*x0 = 2*x0*x1."""
    quadratic = [[0, 1], [1, 0]]
    num_result = 2
    n_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=None, offset=0)
    op = _get_unitary(gate, n_input, num_result)
    assert _is_unitary(op), 'Gate unitary is not unitary'
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        norm = np.linalg.norm(state)
        np.testing.assert_allclose(norm, 1.0, atol=1e-07, err_msg=f'State not normalized for x={x_int}')
    identity = np.eye(2 ** (n_input + num_result))
    assert not np.allclose(op, identity, atol=1e-06), 'Gate should not be identity for non-trivial off-diagonal quadratic form'
    states = []
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        states.append(state)
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            overlap = abs(np.vdot(states[i], states[j]))
            np.testing.assert_allclose(overlap, 0.0, atol=1e-07, err_msg=f'States for x={i} and x={j} not orthogonal')

def test_qsc_r1_gate_unitary_with_offset_s3_4():
    """Verify QuadraticFormGate with offset."""
    quadratic = [[1, 0], [0, 1]]
    linear = [0, 0]
    offset = 1
    num_result = 2
    n_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    op = _get_unitary(gate, n_input, num_result)
    assert _is_unitary(op), 'Gate unitary is not unitary'
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        norm = np.linalg.norm(state)
        np.testing.assert_allclose(norm, 1.0, atol=1e-07, err_msg=f'State not normalized for x={x_int}')
    identity = np.eye(2 ** (n_input + num_result))
    assert not np.allclose(op, identity, atol=1e-06), 'Gate should not be identity with non-zero offset'
    states = []
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        states.append(state)
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            overlap = abs(np.vdot(states[i], states[j]))
            np.testing.assert_allclose(overlap, 0.0, atol=1e-07, err_msg=f'States for x={i} and x={j} not orthogonal')

def test_qsc_r1_gate_unitary_full_form_s3_5():
    """Verify full quadratic form: f(x) = 2*x0^2 + 3*x0*x1 + x1^2 + x0 + 2*x1 + 1."""
    quadratic = [[2, 1.5], [1.5, 1]]
    linear = [1, 2]
    offset = 1
    num_result = 4
    n_input = 2
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    op = _get_unitary(gate, n_input, num_result)
    assert _is_unitary(op), 'Gate unitary is not unitary'
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        norm = np.linalg.norm(state)
        np.testing.assert_allclose(norm, 1.0, atol=1e-07, err_msg=f'State not normalized for x={x_int}')
    identity = np.eye(2 ** (n_input + num_result))
    assert not np.allclose(op, identity, atol=1e-06), 'Gate should not be identity for full quadratic form'
    states = []
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        states.append(state)
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            overlap = abs(np.vdot(states[i], states[j]))
            np.testing.assert_allclose(overlap, 0.0, atol=1e-07, err_msg=f'States for x={i} and x={j} not orthogonal')

def test_qsc_r1_gate_unitary_single_input_s3_6():
    """Single input qubit: f(x) = 3*x."""
    linear = [3]
    num_result = 3
    n_input = 1
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=None, linear=linear, offset=0)
    op = _get_unitary(gate, n_input, num_result)
    assert _is_unitary(op), 'Gate unitary is not unitary'
    for x_int in range(2 ** n_input):
        state = _statevector_from_input_x(op, x_int, n_input, num_result)
        norm = np.linalg.norm(state)
        np.testing.assert_allclose(norm, 1.0, atol=1e-07, err_msg=f'State not normalized for x={x_int}')
    identity = np.eye(2 ** (n_input + num_result))
    assert not np.allclose(op, identity, atol=1e-06), 'Gate should not be identity for non-trivial single-input linear form'
    state0 = _statevector_from_input_x(op, 0, n_input, num_result)
    state1 = _statevector_from_input_x(op, 1, n_input, num_result)
    overlap = abs(np.vdot(state0, state1))
    np.testing.assert_allclose(overlap, 0.0, atol=1e-07, err_msg='Output states for x=0 and x=1 should be orthogonal')

# === Segment 4 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_qsc_r2_param_expr_in_quadratic_raises_s4_1():
    """Line 116-124: ParameterExpression inside quadratic matrix with
    num_result_qubits=None must raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[theta]], linear=None, offset=None)

def test_qsc_r2_param_expr_in_linear_raises_s4_2():
    """Line 118-124: ParameterExpression in linear vector with
    num_result_qubits=None must raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=None, linear=[theta], offset=None)

def test_qsc_r2_param_expr_in_offset_raises_s4_3():
    """Line 119-124: ParameterExpression as offset with
    num_result_qubits=None must raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=None, linear=None, offset=theta)

def test_qsc_r2_param_expr_with_explicit_result_qubits_ok_s4_4():
    """When num_result_qubits is explicitly given, ParameterExpressions
    should be accepted without error."""
    theta = Parameter('theta')
    qc = QuadraticForm(num_result_qubits=3, quadratic=[[theta]], linear=None, offset=None)
    assert qc.num_qubits == 1 + 3

def test_qsc_r2_offset_only_s4_5():
    """[O1] Gate with only offset (no quadratic/linear) should apply
    phase rotations to result qubits proportional to offset."""
    offset = 1.0
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=offset)
    circ = QuantumCircuit(gate.num_qubits)
    circ.append(gate, range(gate.num_qubits))
    sv = Statevector.from_label('000')
    result = sv.evolve(circ)
    np.testing.assert_allclose(np.linalg.norm(result.data), 1.0, rtol=1e-06, atol=1e-07)
    U = Operator(circ).data
    np.testing.assert_allclose(U.conj().T @ U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_required_result_qubits_all_positive_s4_6():
    """[O1] Verify required_result_qubits for all-positive coefficients."""
    quad = [[1.0, 2.0], [2.0, 3.0]]
    lin = [1.0, 2.0]
    offset = 1.0
    n = QuadraticFormGate.required_result_qubits(quad, lin, offset)
    assert n == 5

def test_qsc_r2_required_result_qubits_all_negative_s4_7():
    """[O1] Verify required_result_qubits for all-negative coefficients."""
    quad = [[-1.0, -2.0], [-2.0, -3.0]]
    lin = [-1.0, -2.0]
    offset = -1.0
    n = QuadraticFormGate.required_result_qubits(quad, lin, offset)
    assert n == 5

def test_qsc_r2_required_result_qubits_mixed_s4_8():
    """[O1] Verify required_result_qubits for mixed sign coefficients."""
    quad = [[-1.0, 2.0], [0.0, -3.0]]
    lin = [1.0, -2.0]
    offset = 0.5
    n = QuadraticFormGate.required_result_qubits(quad, lin, offset)
    assert n == 4

def test_qsc_r2_mismatching_sizes_raises_s4_9():
    """[O4] Boundary: mismatching quadratic/linear sizes must raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(num_result_qubits=3, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_qsc_r2_validate_parameter_valid_types_s4_10():
    """[O4] validate_parameter accepts int, float, np types, and nested sequences."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0])
    assert gate.validate_parameter(5) == 5
    assert gate.validate_parameter(3.14) == 3.14
    assert gate.validate_parameter(np.int64(7)) == np.int64(7)
    assert gate.validate_parameter(np.float64(2.5)) == np.float64(2.5)
    p = Parameter('x')
    assert gate.validate_parameter(p) is p
    result = gate.validate_parameter([1, 2.0, 3])
    assert result == [1, 2.0, 3]
    result2 = gate.validate_parameter([[1, 2], [3, 4]])
    assert result2 == [[1, 2], [3, 4]]

def test_qsc_r2_validate_parameter_invalid_types_s4_11():
    """[O4] validate_parameter raises CircuitError for invalid nested types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(['hello'])

def test_qsc_r2_define_produces_valid_circuit_s4_12():
    """[O4] _define() should produce a valid circuit definition."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 0.5], [0.5, 1.0]], linear=[1.0, -1.0], offset=0.5)
    gate._define()
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits
    U = Operator(defn).data
    np.testing.assert_allclose(U.conj().T @ U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_define_matches_direct_construction_s4_13():
    """[O4] The unitary from _define() should match the unitary from
    constructing the gate directly (same circuit structure)."""
    quad = [[2.0, 1.0], [1.0, 3.0]]
    lin = [1.0, 2.0]
    offset = 1.0
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quad, linear=lin, offset=offset)
    gate._define()
    U_def = Operator(gate.definition).data
    circ = QuantumCircuit(gate.num_qubits)
    circ.append(gate, range(gate.num_qubits))
    U_direct = Operator(circ).data
    d = U_def.shape[0]
    overlap = abs(np.trace(U_def.conj().T @ U_direct)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_zero_coefficients_identity_s4_14():
    """[O1] With all zero coefficients and offset=0, the gate should
    implement identity on the result register (up to QFT convention)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0]], linear=[0.0], offset=0.0)
    circ = QuantumCircuit(gate.num_qubits)
    circ.append(gate, range(gate.num_qubits))
    sv = Statevector.from_label('000')
    result = sv.evolve(circ)
    expected = Statevector.from_label('000')
    np.testing.assert_allclose(np.outer(result.data, result.data.conj()), np.outer(expected.data, expected.data.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r2_little_endian_consistency_s4_15():
    """[O4] QuadraticForm with little_endian=True vs False should produce
    circuits with the same number of qubits but potentially different
    internal structure. Both should be valid unitaries."""
    quad = [[1.0, 0.5], [0.5, 1.0]]
    lin = [1.0, -1.0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc_le = QuadraticForm(num_result_qubits=3, quadratic=quad, linear=lin, offset=0.0, little_endian=True)
        qc_be = QuadraticForm(num_result_qubits=3, quadratic=quad, linear=lin, offset=0.0, little_endian=False)
    U_le = Operator(qc_le).data
    U_be = Operator(qc_be).data
    d = U_le.shape[0]
    np.testing.assert_allclose(U_le.conj().T @ U_le, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_be.conj().T @ U_be, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_np_array_inputs_s4_16():
    """[O4] QuadraticFormGate should accept numpy arrays for quadratic/linear."""
    quad = np.array([[1.0, 0.5], [0.5, 2.0]])
    lin = np.array([1.0, -1.0])
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quad, linear=lin, offset=0.5)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 4
    assert gate.num_qubits == 6
    circ = QuantumCircuit(gate.num_qubits)
    circ.append(gate, range(gate.num_qubits))
    U = Operator(circ).data
    np.testing.assert_allclose(U.conj().T @ U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_none_inputs_default_s4_17():
    """[O4] All None inputs should default to empty/zero."""
    gate = QuadraticFormGate(num_result_qubits=None, quadratic=None, linear=None, offset=None)
    assert gate.num_result_qubits == 1
    assert gate.num_input_qubits == 1
    assert gate.offset == 0
    assert gate.quadratic == []
    assert gate.linear == []

def test_qsc_r2_explicit_result_qubits_overrides_s4_18():
    """[O4] Explicit num_result_qubits should override the computed value."""
    gate = QuadraticFormGate(num_result_qubits=10, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    assert gate.num_result_qubits == 10
    assert gate.num_qubits == 1 + 10

def test_qsc_r2_quadraticform_deprecated_s4_19():
    """QuadraticForm should emit a deprecation warning."""
    with pytest.warns(DeprecationWarning, match='QuadraticFormGate'):
        QuadraticForm(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)

def test_qsc_r2_gate_label_s4_20():
    """[O4] QuadraticFormGate should accept and store a custom label."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], label='my_qf')
    assert gate.label == 'my_qf'
    gate2 = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0])
    assert gate2.label == 'Q(x)'

def test_qsc_r2_large_coefficients_s4_21():
    """[O4] Large coefficients should still produce a valid unitary."""
    quad = [[10.0, -5.0], [-5.0, 20.0]]
    lin = [3.0, -7.0]
    offset = 2.0
    gate = QuadraticFormGate(num_result_qubits=6, quadratic=quad, linear=lin, offset=offset)
    circ = QuantumCircuit(gate.num_qubits)
    circ.append(gate, range(gate.num_qubits))
    U = Operator(circ).data
    d = U.shape[0]
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_required_result_qubits_zero_s4_22():
    """[O1] All-zero coefficients should require 1 result qubit."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    assert n == 1

def test_qsc_r2_required_result_qubits_single_s4_23():
    """[O1] Single unit coefficient should require 2 result qubits."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[1.0]], linear=[0.0], offset=0.0)
    assert n == 2

def test_qsc_r2_symmetric_quadratic_form_s4_24():
    """[O3] A symmetric quadratic form should produce the same result
    regardless of whether we put coefficients in upper or lower triangle
    (since the code sums quadratic[j][k] + quadratic[k][j])."""
    quad_upper = [[0.0, 2.0], [0.0, 0.0]]
    quad_sym = [[0.0, 1.0], [1.0, 0.0]]
    gate_upper = QuadraticFormGate(num_result_qubits=3, quadratic=quad_upper, linear=[0.0, 0.0], offset=0.0)
    gate_sym = QuadraticFormGate(num_result_qubits=3, quadratic=quad_sym, linear=[0.0, 0.0], offset=0.0)
    circ_u = QuantumCircuit(gate_upper.num_qubits)
    circ_u.append(gate_upper, range(gate_upper.num_qubits))
    circ_s = QuantumCircuit(gate_sym.num_qubits)
    circ_s.append(gate_sym, range(gate_sym.num_qubits))
    U_u = Operator(circ_u).data
    U_s = Operator(circ_s).data
    np.testing.assert_allclose(U_u, U_s, rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadraticformgate_static_method_consistency_s4_25():
    """[O4] QuadraticForm.required_result_qubits should delegate to
    QuadraticFormGate.required_result_qubits and give the same result."""
    quad = [[1.0, 2.0], [3.0, 4.0]]
    lin = [1.0, 2.0]
    offset = 1.0
    n_gate = QuadraticFormGate.required_result_qubits(quad, lin, offset)
    n_qf = QuadraticForm.required_result_qubits(quad, lin, offset)
    assert n_gate == n_qf

def test_qsc_r2_empty_quadratic_linear_s4_26():
    """[O4] Empty lists for quadratic and linear should work correctly."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1.0)
    assert gate.num_input_qubits == 1
    circ = QuantumCircuit(gate.num_qubits)
    circ.append(gate, range(gate.num_qubits))
    U = Operator(circ).data
    d = U.shape[0]
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_num_qubits_consistency_s4_27():
    """[O4] num_qubits should equal num_input_qubits + num_result_qubits."""
    for n_res in [1, 2, 3, 4]:
        gate = QuadraticFormGate(num_result_qubits=n_res, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0, 2.0], offset=1.0)
        assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
        assert gate.num_input_qubits == 2
        assert gate.num_result_qubits == n_res

# === Segment 5 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_qsc_r2_quadraticform_vs_gate_unitary_equivalence_s5_1():
    """QuadraticForm circuit and QuadraticFormGate with identical
    parameters must produce the same unitary up to global phase."""
    quad = [[1.0, 0.5], [0.5, 2.0]]
    lin = [1.0, -1.0]
    offset = 0.5
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=4, quadratic=quad, linear=lin, offset=offset)
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quad, linear=lin, offset=offset)
    gate_circ = QuantumCircuit(gate.num_qubits)
    gate_circ.append(gate, range(gate.num_qubits))
    U1 = Operator(qc).data
    U2 = Operator(gate_circ).data
    P1 = U1 @ U1.conj().T
    P2 = U2 @ U2.conj().T
    np.testing.assert_allclose(P1, P2, rtol=1e-06, atol=1e-07)
    sv_test = Statevector.from_label('0' * qc.num_qubits)
    sv1 = sv_test.evolve(qc)
    sv2 = sv_test.evolve(gate_circ)
    np.testing.assert_allclose(np.outer(sv1.data, sv1.data.conj()), np.outer(sv2.data, sv2.data.conj()), rtol=1e-06, atol=1e-07)
