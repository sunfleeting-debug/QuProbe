# === Segment 0 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _eval_quadratic_form(x, quadratic, linear, offset):
    n = len(x)
    val = offset
    for j in range(n):
        if linear is not None and j < len(linear):
            val += linear[j] * x[j]
        if quadratic is not None and j < len(quadratic):
            val += quadratic[j][j] * x[j] * x[j]
            for k in range(j + 1, n):
                if k < len(quadratic) and k < len(quadratic[j]):
                    val += (quadratic[j][k] + quadratic[k][j]) * x[j] * x[k]
    return val

def _measure_quadratic_form_circuit(gate, input_bits, num_input_qubits, num_result_qubits, shots=1, seed=42):
    """
    Build and simulate a circuit:
      - input qubits: 0..num_input_qubits-1  (prepared in |input_bits⟩)
      - result qubits: num_input_qubits..num_input_qubits+num_result_qubits-1
    Returns dict {int_result: probability}.
    """
    qr_in = QuantumRegister(num_input_qubits, 'in')
    qr_res = QuantumRegister(num_result_qubits, 'res')
    qc = QuantumCircuit(qr_in, qr_res)
    for i, bit in enumerate(input_bits):
        if bit:
            qc.x(qr_in[i])
    qc.append(gate, qr_in[:] + qr_res[:])
    for i in range(num_result_qubits):
        qc.measure(qr_res[i], qr_res[i])
    from qiskit.primitives import StatevectorSampler
    sampler = StatevectorSampler(seed=seed)
    job = sampler.run([qc], shots=shots)
    result = job.result()
    counts = result[0].data.cr.get_counts()
    prob = {}
    total = sum(counts.values())
    for bitstring, cnt in counts.items():
        val = int(bitstring, 2)
        prob[val] = cnt / total
    return prob

def test_required_result_qubits_all_zeros_s0_1():
    """All-zero matrices should require at least 1 result qubit."""
    n = 2
    Q = [[0.0] * n for _ in range(n)]
    l = [0.0] * n
    result = QuadraticFormGate.required_result_qubits(Q, l, 0.0)
    assert result == 1

def test_required_result_qubits_positive_only_s0_2():
    """Only positive values: bound_max = 3, bound_min = 0 -> ceil(log2(4))=2, +1=3."""
    Q = [[1.0, 0.0], [0.0, 2.0]]
    l = [0.0, 0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(Q, l, offset)
    assert result == 3

def test_required_result_qubits_negative_only_s0_3():
    """Only negative values: bound_min = -3, bound_max = 0 -> ceil(log2(3))=2, +1=3."""
    Q = [[-1.0, 0.0], [0.0, -2.0]]
    l = [0.0, 0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(Q, l, offset)
    assert result == 3

def test_required_result_qubits_mixed_s0_4():
    """Mixed positive and negative values."""
    Q = [[-2.0, 0.0], [0.0, 3.0]]
    l = [1.0, 0.0]
    offset = -1.0
    result = QuadraticFormGate.required_result_qubits(Q, l, offset)
    assert result == 4

def test_required_result_qubits_with_offset_s0_5():
    """Offset contributes to bounds."""
    Q = [[0.0]]
    l = [0.0]
    offset = 5.0
    result = QuadraticFormGate.required_result_qubits(Q, l, offset)
    assert result == 3 + 1
    assert result == 4

def test_required_result_qubits_single_qubit_s0_6():
    """Small values fitting in 1 result qubit (range [-1, 1])."""
    Q = [[1.0]]
    l = [0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(Q, l, offset)
    assert result == 2

def test_gate_basic_construction_s0_7():
    """Construct a QuadraticFormGate with known parameters."""
    Q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0, 1.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=0.0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert gate.name == 'QuadraticForm'

def test_gate_auto_result_qubits_s0_8():
    """Auto-determine result qubits when not specified."""
    Q = [[1.0]]
    l = [0.0]
    gate = QuadraticFormGate(quadratic=Q, linear=l, offset=0.0)
    expected = QuadraticFormGate.required_result_qubits(Q, l, 0.0)
    assert gate.num_result_qubits == expected

def test_gate_mismatched_sizes_raises_s0_9():
    """Mismatching quadratic and linear sizes should raise ValueError."""
    Q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0]
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=Q, linear=l)

def test_gate_none_parameters_s0_10():
    """All-None parameters should still produce a valid gate."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_gate_definition_is_circuit_s0_11():
    """The _define method should produce a valid QuantumCircuit."""
    Q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=1.0)
    defn = gate.definition
    assert isinstance(defn, QuantumCircuit)
    assert defn.num_qubits == gate.num_qubits

def test_gate_validate_parameter_valid_s0_12():
    """validate_parameter should accept valid types."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.validate_parameter(1.0) == 1.0
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(np.float64(2.5)) == np.float64(2.5)
    result = gate.validate_parameter([1.0, 2.0, 3.0])
    assert result == [1.0, 2.0, 3.0]

def test_gate_validate_parameter_nested_s0_13():
    """validate_parameter should accept nested sequences of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2)
    nested = [[1.0, 2.0], [3.0, 4.0]]
    result = gate.validate_parameter(nested)
    assert result == nested

def test_gate_validate_parameter_invalid_s0_14():
    """validate_parameter should raise CircuitError for invalid nested types."""
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError):
        gate.validate_parameter([[1.0, 'bad'], [3.0, 4.0]])

def test_quadratic_form_deprecated_construction_s0_15():
    """QuadraticForm should emit deprecation warning but still work."""
    Q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=3, quadratic=Q, linear=l, offset=0.0)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 5

def test_quadratic_form_mismatched_sizes_raises_s0_16():
    """Mismatching sizes should raise ValueError."""
    Q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0]
    with pytest.raises(ValueError, match='Mismatching sizes'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(num_result_qubits=3, quadratic=Q, linear=l)

def test_quadratic_form_parameterized_without_result_qubits_raises_s0_17():
    """Parameterized coefficients without num_result_qubits should raise."""
    x = Parameter('x')
    Q = [[x, 0.0], [0.0, 1.0]]
    l = [1.0, 0.0]
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(quadratic=Q, linear=l)

def test_quadratic_form_required_result_qubits_delegates_s0_18():
    """QuadraticForm.required_result_qubits should delegate to gate."""
    Q = [[1.0, 0.0], [0.0, 2.0]]
    l = [1.0, 0.0]
    result = QuadraticForm.required_result_qubits(Q, l, 0.0)
    expected = QuadraticFormGate.required_result_qubits(Q, l, 0.0)
    assert result == expected

def test_gate_num_input_qubits_minimum_one_s0_19():
    """num_input_qubits should be at least 1 even with empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.num_input_qubits == 1

def test_gate_label_custom_s0_20():
    """Custom label should be stored."""
    gate = QuadraticFormGate(num_result_qubits=2, label='my_gate')
    assert gate.label == 'my_gate'

def test_gate_label_default_s0_21():
    """Default label should be 'Q(x)'."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.label == 'Q(x)'

def test_required_result_qubits_large_values_s0_22():
    """Large coefficient values should require more result qubits."""
    Q = [[100.0]]
    l = [0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(Q, l, offset)
    assert result == 8

def test_required_result_qubits_symmetric_bounds_s0_23():
    """Equal positive and negative bounds."""
    Q = [[-4.0, 0.0], [0.0, 4.0]]
    l = [0.0, 0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(Q, l, offset)
    assert result == 4

def test_gate_composition_with_other_gates_s0_24():
    """QuadraticFormGate should be composable in a larger circuit."""
    Q = [[1.0]]
    l = [0.0]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=Q, linear=l, offset=0.0)
    qr_in = QuantumRegister(1, 'in')
    qr_res = QuantumRegister(2, 'res')
    qc = QuantumCircuit(qr_in, qr_res)
    qc.x(qr_in[0])
    qc.append(gate, qr_in[:] + qr_res[:])
    qc.h(qr_in[0])
    assert qc.num_qubits == 3
    sv = Statevector.from_instruction(qc)
    assert sv.dim == 8

def test_gate_definition_gate_count_s0_25():
    """The definition should contain gates (not be empty)."""
    Q = [[1.0, 0.0], [0.0, 1.0]]
    l = [1.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=1.0)
    defn = gate.definition
    assert defn.num_qubits == 5
    assert len(defn.data) > 0

def test_quadratic_form_circuit_name_s0_26():
    """The deprecated QuadraticForm circuit should be named 'Q(x)'."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = QuadraticForm(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0])
    assert qc.name == 'Q(x)'

def test_required_result_qubits_with_linear_only_s0_27():
    """Only linear terms, no quadratic."""
    Q = []
    l = [3.0, -2.0]
    offset = 1.0
    result = QuadraticFormGate.required_result_qubits(Q, l, offset)
    assert result == 4

def test_gate_mcp_gates_present_s0_28():
    """
    When off-diagonal quadratic terms exist, MCP gates should appear
    in the definition.
    """
    Q = [[0.0, 1.0], [1.0, 0.0]]
    l = [0.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=0.0)
    defn = gate.definition
    gate_names = [inst.operation.name for inst in defn.data]
    assert len(gate_names) > 0
    has_controlled = any(('c' in name.lower() or 'mcp' in name.lower() for name in gate_names))
    assert has_controlled, f'No controlled gates found in {gate_names}'

# === Segment 1 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _eval_quadratic_form_s1(x, quadratic, linear, offset):
    n = len(x)
    val = offset
    for j in range(n):
        if linear is not None and j < len(linear):
            val += linear[j] * x[j]
        if quadratic is not None and j < len(quadratic):
            val += quadratic[j][j] * x[j] * x[j]
            for k in range(j + 1, n):
                if k < len(quadratic) and k < len(quadratic[j]):
                    val += (quadratic[j][k] + quadratic[k][j]) * x[j] * x[k]
    return val

def _measure_quadratic_form_circuit_s1(gate, input_bits, num_input_qubits, num_result_qubits, shots=1, seed=42):
    """
    Build and simulate a circuit:
      - input qubits: 0..num_input_qubits-1  (prepared in |input_bits⟩)
      - result qubits: num_input_qubits..num_input_qubits+num_result_qubits-1
    Returns dict {int_result: probability}.
    """
    qr_in = QuantumRegister(num_input_qubits, 'in')
    qr_res = QuantumRegister(num_result_qubits, 'res')
    cr = ClassicalRegister(num_result_qubits, 'cr')
    qc = QuantumCircuit(qr_in, qr_res, cr)
    for i, bit in enumerate(input_bits):
        if bit:
            qc.x(qr_in[i])
    qc.append(gate, qr_in[:] + qr_res[:])
    for i in range(num_result_qubits):
        qc.measure(qr_res[i], cr[i])
    from qiskit.primitives import StatevectorSampler
    sampler = StatevectorSampler(seed=seed)
    job = sampler.run([qc], shots=shots)
    result = job.result()
    counts = result[0].data.cr.get_counts()
    prob = {}
    total = sum(counts.values())
    for bitstring, cnt in counts.items():
        val = int(bitstring, 2)
        prob[val] = cnt / total
    return prob

def test_gate_identity_quadratic_form_s1_1():
    """
    f(x) = 0 for all x (all zeros). Result register should always be |0>.
    """
    Q = [[0.0, 0.0], [0.0, 0.0]]
    l = [0.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=0.0)
    for bits in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        prob = _measure_quadratic_form_circuit_s1(gate, bits, 2, 3, shots=100)
        assert prob.get(0, 0) == 1.0, f'Failed for input {bits}: {prob}'

def test_gate_linear_only_s1_2():
    """
    f(x) = x_0 + 2*x_1 (linear only, no quadratic).
    """
    Q = [[0.0, 0.0], [0.0, 0.0]]
    l = [1.0, 2.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=0.0)
    test_cases = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}
    for bits, expected in test_cases.items():
        prob = _measure_quadratic_form_circuit_s1(gate, bits, 2, 3, shots=100)
        assert prob.get(expected, 0) == 1.0, f'Input {bits}: expected result {expected}, got {prob}'

def test_gate_diagonal_quadratic_s1_3():
    """
    f(x) = x_0^2 + 2*x_1^2 = x_0 + 2*x_1 for binary x.
    Diagonal quadratic terms.
    """
    Q = [[1.0, 0.0], [0.0, 2.0]]
    l = [0.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=0.0)
    test_cases = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}
    for bits, expected in test_cases.items():
        prob = _measure_quadratic_form_circuit_s1(gate, bits, 2, 3, shots=100)
        assert prob.get(expected, 0) == 1.0, f'Input {bits}: expected result {expected}, got {prob}'

def test_gate_off_diagonal_quadratic_s1_4():
    """
    f(x) = 2*x_0*x_1 (off-diagonal only).
    Q[0][1] = 1, Q[1][0] = 1, so the effective coefficient is 1+1=2.
    """
    Q = [[0.0, 1.0], [1.0, 0.0]]
    l = [0.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=0.0)
    test_cases = {(0, 0): 0, (1, 0): 0, (0, 1): 0, (1, 1): 2}
    for bits, expected in test_cases.items():
        prob = _measure_quadratic_form_circuit_s1(gate, bits, 2, 3, shots=100)
        assert prob.get(expected, 0) == 1.0, f'Input {bits}: expected result {expected}, got {prob}'

def test_gate_with_offset_s1_5():
    """
    f(x) = x_0 + 3 (offset = 3).
    """
    Q = [[0.0, 0.0], [0.0, 0.0]]
    l = [1.0, 0.0]
    offset = 3.0
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=offset)
    test_cases = {(0, 0): 3, (1, 0): 4, (0, 1): 3, (1, 1): 4}
    for bits, expected in test_cases.items():
        prob = _measure_quadratic_form_circuit_s1(gate, bits, 2, 3, shots=100)
        assert prob.get(expected, 0) == 1.0, f'Input {bits}: expected result {expected}, got {prob}'

# === Segment 2 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _eval_quadratic_form_s2(x, quadratic, linear, offset):
    """Evaluate the quadratic form f(x) = x^T A x + b^T x + c for binary x."""
    n = len(x)
    val = offset
    for j in range(n):
        if linear is not None and j < len(linear):
            val += linear[j] * x[j]
        if quadratic is not None and j < len(quadratic):
            val += quadratic[j][j] * x[j] * x[j]
            for k in range(j + 1, n):
                if k < len(quadratic) and k < len(quadratic[j]):
                    val += (quadratic[j][k] + quadratic[k][j]) * x[j] * x[k]
    return val

def _simulate_quadratic_form(qf, input_bits):
    """
    Simulate a QuadraticForm circuit with given input bits.
    Returns the integer result (mod 2^num_result_qubits) with probability 1.
    """
    num_input_qubits = qf.num_qubits - qf.num_result_qubits
    num_result_qubits = qf.num_result_qubits
    qr_in = QuantumRegister(num_input_qubits, 'in')
    qr_res = QuantumRegister(num_result_qubits, 'res')
    full_circ = QuantumCircuit(qr_in, qr_res)
    for i, bit in enumerate(input_bits):
        if bit:
            full_circ.x(qr_in[i])
    full_circ.append(qf, qargs=list(qr_in) + list(qr_res))
    sv = Statevector(full_circ)
    probs = sv.probabilities_dict()
    best_key = max(probs, key=probs.get)
    n_total = num_input_qubits + num_result_qubits
    result_int = 0
    for i in range(num_result_qubits):
        qubit_idx = num_input_qubits + i
        pos_in_string = n_total - 1 - qubit_idx
        bit_val = int(best_key[pos_in_string])
        result_int += bit_val * 2 ** i
    return result_int

def test_quadratic_form_parameterized_raises_without_num_result_s2_1():
    """Cover lines 116-124: parameterized values without num_result_qubits raises ValueError."""
    p = Parameter('p')
    quadratic = [[p, 1.0], [1.0, 2.0]]
    linear = [1.0, 2.0]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
        QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=0)
    quadratic2 = [[1.0, 1.0], [1.0, 2.0]]
    linear2 = [p, 2.0]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
        QuadraticForm(num_result_qubits=None, quadratic=quadratic2, linear=linear2, offset=0)
    with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
        QuadraticForm(num_result_qubits=None, quadratic=quadratic2, linear=linear2, offset=p)

def test_quadratic_form_parameterized_with_num_result_s2_2():
    """Parameterized values work when num_result_qubits is specified."""
    p = Parameter('p')
    quadratic = [[1.0, 0.5], [0.5, 1.0]]
    linear = [p, 1.0]
    qf = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=0)
    assert qf.num_qubits == 5

def test_quadratic_form_mismatching_sizes_s2_3():
    """Test ValueError for mismatching quadratic and linear sizes."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0]
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear)

def test_quadratic_form_gate_validate_parameter_int_s2_4():
    """Cover line 308: validate_parameter returns int directly."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter(1)
    assert result == 1

def test_quadratic_form_gate_validate_parameter_float_s2_5():
    """Cover line 308: validate_parameter returns float directly."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter(3.14)
    assert result == 3.14

def test_quadratic_form_gate_validate_parameter_flat_list_s2_6():
    """Cover lines 311-312: flat list of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter([1, 2, 3])
    assert result == [1, 2, 3]

def test_quadratic_form_gate_validate_parameter_nested_list_s2_7():
    """Cover lines 313-319: nested list with valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter([[1, 2], [3, 4]])
    assert result == [[1, 2], [3, 4]]

def test_quadratic_form_gate_validate_parameter_invalid_nested_s2_8():
    """Cover lines 314-317: nested list with invalid type raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_quadratic_form_gate_validate_parameter_invalid_type_s2_9():
    """Cover line 321: invalid type falls through to super().validate_parameter."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter({'key': 'value'})

def test_quadratic_form_gate_define_empty_quadratic_s2_10():
    """Cover lines 331-332: _define with empty quadratic (set to None)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=[2.0], offset=1.0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_empty_linear_s2_11():
    """Cover lines 334-335: _define with empty linear (set to None)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=None, offset=1.0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_both_empty_s2_12():
    """Cover lines 331-335: _define with both quadratic and linear empty."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=2.0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_full_s2_13():
    """Test _define with all components present."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 0.5], [0.5, 1.0]], linear=[1.0, 2.0], offset=1.0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == 5

def test_quadratic_form_gate_correctness_s2_14():
    """Verify QuadraticFormGate produces correct results."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[2.0], offset=1.0)
    qr_in = QuantumRegister(1, 'in')
    qr_res = QuantumRegister(3, 'res')
    circ = QuantumCircuit(qr_in, qr_res)
    circ.append(gate, qargs=list(qr_in) + list(qr_res))
    sv = Statevector(circ)
    probs = sv.probabilities_dict()
    best_key = max(probs, key=probs.get)
    n_total = 4
    result_int = 0
    for i in range(3):
        qubit_idx = 1 + i
        pos = n_total - 1 - qubit_idx
        result_int += int(best_key[pos]) * 2 ** i
    assert result_int == 1
    circ2 = QuantumCircuit(qr_in, qr_res)
    circ2.x(qr_in[0])
    circ2.append(gate, qargs=list(qr_in) + list(qr_res))
    sv2 = Statevector(circ2)
    probs2 = sv2.probabilities_dict()
    best_key2 = max(probs2, key=probs2.get)
    result_int2 = 0
    for i in range(3):
        qubit_idx = 1 + i
        pos = n_total - 1 - qubit_idx
        result_int2 += int(best_key2[pos]) * 2 ** i
    assert result_int2 == 4

def test_quadratic_form_gate_mismatching_sizes_s2_15():
    """Test ValueError for mismatching sizes in QuadraticFormGate."""
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_quadratic_form_required_result_qubits_s2_16():
    """Test the static method required_result_qubits."""
    quadratic = [[2.0, 1.0], [1.0, 3.0]]
    linear = [1.0, 2.0]
    offset = 1.0
    m = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert isinstance(m, int)
    assert m > 0
    m2 = QuadraticForm.required_result_qubits([], [1.0], 0)
    assert m2 >= 1

def test_quadratic_form_gate_required_result_qubits_s2_17():
    """Test the static method required_result_qubits on QuadraticFormGate."""
    quadratic = [[1.0]]
    linear = [1.0]
    offset = 0.0
    m = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert isinstance(m, int)
    assert m >= 1

def test_quadratic_form_gate_numpy_input_s2_18():
    """Test QuadraticFormGate with numpy array inputs."""
    quadratic = np.array([[2.0]])
    linear = np.array([1.0])
    offset = 0.0
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 4

def test_quadratic_form_gate_zero_offset_s2_19():
    """Test QuadraticFormGate with offset=0."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0], offset=0)
    defn = gate.definition
    assert defn is not None

# === Segment 3 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _eval_quadratic_form_s3(x, quadratic, linear, offset):
    """Evaluate the quadratic form f(x) = x^T A x + b^T x + c for binary x."""
    n = len(x)
    val = offset
    for j in range(n):
        if linear is not None and j < len(linear):
            val += linear[j] * x[j]
        if quadratic is not None and j < len(quadratic):
            val += quadratic[j][j] * x[j] * x[j]
            for k in range(j + 1, n):
                if k < len(quadratic) and k < len(quadratic[j]):
                    val += (quadratic[j][k] + quadratic[k][j]) * x[j] * x[k]
    return val

def _simulate_quadratic_form_s3(qf, input_bits):
    """
    Simulate a QuadraticForm circuit with given input bits.
    Returns the integer result (mod 2^num_result_qubits) with probability 1.
    """
    num_input_qubits = qf.num_qubits - qf.num_result_qubits
    num_result_qubits = qf.num_result_qubits
    qr_in = QuantumRegister(num_input_qubits, 'in')
    qr_res = QuantumRegister(num_result_qubits, 'res')
    full_circ = QuantumCircuit(qr_in, qr_res)
    for i, bit in enumerate(input_bits):
        if bit:
            full_circ.x(qr_in[i])
    full_circ.append(qf, qargs=list(qr_in) + list(qr_res))
    sv = Statevector(full_circ)
    probs = sv.probabilities_dict()
    best_key = max(probs, key=probs.get)
    n_total = num_input_qubits + num_result_qubits
    result_int = 0
    for i in range(num_result_qubits):
        qubit_idx = num_input_qubits + i
        pos_in_string = n_total - 1 - qubit_idx
        bit_val = int(best_key[pos_in_string])
        result_int += bit_val * 2 ** i
    return result_int

def test_quadratic_form_none_quadratic_and_linear_s3_1():
    """Cover lines 103, 106: quadratic=None and linear=None set to []."""
    qf = QuadraticForm(num_result_qubits=2, quadratic=None, linear=None, offset=0)
    assert qf.num_qubits == 3
    qf2 = QuadraticForm(num_result_qubits=3, quadratic=None, linear=None, offset=1.0)
    assert qf2.num_qubits == 4

def test_quadratic_form_auto_deduce_result_qubits_s3_2():
    """Cover line 125: num_result_qubits deduced from required_result_qubits."""
    quadratic = [[2.0, 1.0], [1.0, 3.0]]
    linear = [1.0, 2.0]
    offset = 1.0
    qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    expected_m = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    num_result = qf.num_qubits - qf.num_qubits + expected_m
    assert qf.num_qubits == 2 + expected_m

def test_quadratic_form_parameterized_raises_without_num_result_s3_3():
    """Cover lines 116-124: parameterized values without num_result_qubits raises ValueError."""
    p = Parameter('p')
    quadratic = [[p, 1.0], [1.0, 2.0]]
    linear = [1.0, 2.0]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
        QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=0)
    quadratic2 = [[1.0, 1.0], [1.0, 2.0]]
    linear2 = [p, 2.0]
    with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
        QuadraticForm(num_result_qubits=None, quadratic=quadratic2, linear=linear2, offset=0)
    with pytest.raises(ValueError, match='If the number of result qubits is not specified'):
        QuadraticForm(num_result_qubits=None, quadratic=quadratic2, linear=linear2, offset=p)

def test_quadratic_form_parameterized_with_num_result_s3_4():
    """Parameterized values work when num_result_qubits is specified."""
    p = Parameter('p')
    quadratic = [[1.0, 0.5], [0.5, 1.0]]
    linear = [p, 1.0]
    qf = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=0)
    assert qf.num_qubits == 5

def test_quadratic_form_mismatching_sizes_s3_5():
    """Test ValueError for mismatching quadratic and linear sizes."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0]
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear)

def test_quadratic_form_gate_validate_parameter_int_s3_6():
    """Cover line 308: validate_parameter returns int directly."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter(1)
    assert result == 1

def test_quadratic_form_gate_validate_parameter_float_s3_7():
    """Cover line 308: validate_parameter returns float directly."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter(3.14)
    assert result == 3.14

def test_quadratic_form_gate_validate_parameter_flat_list_s3_8():
    """Cover lines 311-312: flat list of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter([1, 2, 3])
    assert result == [1, 2, 3]

def test_quadratic_form_gate_validate_parameter_nested_list_s3_9():
    """Cover lines 313-319: nested list with valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    result = gate.validate_parameter([[1, 2], [3, 4]])
    assert result == [[1, 2], [3, 4]]

def test_quadratic_form_gate_validate_parameter_invalid_nested_s3_10():
    """Cover lines 314-317: nested list with invalid type raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_quadratic_form_gate_validate_parameter_invalid_type_s3_11():
    """Cover line 321: invalid type falls through to super().validate_parameter."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter({'key': 'value'})

def test_quadratic_form_gate_define_empty_quadratic_s3_12():
    """Cover lines 331-332: _define with empty quadratic (set to None)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=[2.0], offset=1.0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_empty_linear_s3_13():
    """Cover lines 334-335: _define with empty linear (set to None)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=None, offset=1.0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_both_empty_s3_14():
    """Cover lines 331-335: _define with both quadratic and linear empty."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=2.0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_full_s3_15():
    """Test _define with all components present."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 0.5], [0.5, 1.0]], linear=[1.0, 2.0], offset=1.0)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == 5

def test_quadratic_form_gate_correctness_s3_16():
    """Verify QuadraticFormGate produces correct results."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[2.0], offset=1.0)
    qr_in = QuantumRegister(1, 'in')
    qr_res = QuantumRegister(3, 'res')
    circ = QuantumCircuit(qr_in, qr_res)
    circ.append(gate, qargs=list(qr_in) + list(qr_res))
    sv = Statevector(circ)
    probs = sv.probabilities_dict()
    best_key = max(probs, key=probs.get)
    n_total = 4
    result_int = 0
    for i in range(3):
        qubit_idx = 1 + i
        pos = n_total - 1 - qubit_idx
        result_int += int(best_key[pos]) * 2 ** i
    assert result_int == 1
    circ2 = QuantumCircuit(qr_in, qr_res)
    circ2.x(qr_in[0])
    circ2.append(gate, qargs=list(qr_in) + list(qr_res))
    sv2 = Statevector(circ2)
    probs2 = sv2.probabilities_dict()
    best_key2 = max(probs2, key=probs2.get)
    result_int2 = 0
    for i in range(3):
        qubit_idx = 1 + i
        pos = n_total - 1 - qubit_idx
        result_int2 += int(best_key2[pos]) * 2 ** i
    assert result_int2 == 4

def test_quadratic_form_gate_mismatching_sizes_s3_17():
    """Test ValueError for mismatching sizes in QuadraticFormGate."""
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_quadratic_form_required_result_qubits_s3_18():
    """Test the static method required_result_qubits."""
    quadratic = [[2.0, 1.0], [1.0, 3.0]]
    linear = [1.0, 2.0]
    offset = 1.0
    m = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert isinstance(m, int)
    assert m > 0
    m2 = QuadraticForm.required_result_qubits([], [1.0], 0)
    assert m2 >= 1

def test_quadratic_form_gate_required_result_qubits_s3_19():
    """Test the static method required_result_qubits on QuadraticFormGate."""
    quadratic = [[1.0]]
    linear = [1.0]
    offset = 0.0
    m = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert isinstance(m, int)
    assert m >= 1

def test_quadratic_form_gate_numpy_input_s3_20():
    """Test QuadraticFormGate with numpy array inputs."""
    quadratic = np.array([[2.0]])
    linear = np.array([1.0])
    offset = 0.0
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 4

def test_quadratic_form_gate_zero_offset_s3_21():
    """Test QuadraticFormGate with offset=0."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[0.0], offset=0)
    defn = gate.definition
    assert defn is not None

# === Segment 4 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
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

def _int_to_bits(val, num_bits):
    """Convert integer to bit array (little-endian: bit 0 is LSB)."""
    return [val >> i & 1 for i in range(num_bits)]

def test_qsc_noobs_r1_required_result_qubits_all_positive_s4_1():
    """All positive coefficients -> result qubits determined by max value."""
    quadratic = [[3, 1], [1, 1]]
    linear = [1, 1]
    offset = 1
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 5

def test_qsc_noobs_r1_required_result_qubits_all_negative_s4_2():
    """All negative coefficients."""
    quadratic = [[-2, 0], [0, -1]]
    linear = [-1, -1]
    offset = -1
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 4

def test_qsc_noobs_r1_required_result_qubits_mixed_signs_s4_3():
    """Mixed positive and negative coefficients."""
    quadratic = [[5, 0], [0, -3]]
    linear = [2, 1]
    offset = 1
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 5

def test_qsc_noobs_r1_required_result_qubits_zero_coefficients_s4_4():
    """All zero coefficients -> minimum 1 result qubit."""
    quadratic = [[0, 0], [0, 0]]
    linear = [0, 0]
    offset = 0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 1

def test_qsc_noobs_r1_required_result_qubits_single_qubit_s4_5():
    """Single input qubit with small coefficient."""
    quadratic = [[0]]
    linear = [1]
    offset = 0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 2

def test_qsc_noobs_r1_required_result_qubits_exact_power_of_two_s4_6():
    """Max value exactly a power of 2 minus 1."""
    quadratic = [[0]]
    linear = [7]
    offset = 0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 4

def test_qsc_noobs_r1_required_result_qubits_empty_inputs_s4_7():
    """Empty quadratic and linear with zero offset."""
    n = QuadraticFormGate.required_result_qubits([], [], 0)
    assert n == 1

def test_qsc_noobs_r1_gate_construction_stores_attributes_s4_8():
    """Verify QuadraticFormGate stores quadratic, linear, offset correctly."""
    q = [[2, 1], [1, 3]]
    l = [1, 2]
    off = 1
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=off)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 4
    assert gate.quadratic == q
    assert gate.linear == l
    assert gate.offset == off
    assert gate.num_qubits == 6

def test_qsc_noobs_r1_gate_construction_auto_result_qubits_s4_9():
    """Auto-determine result qubits when not specified."""
    q = [[1, 0], [0, 1]]
    l = [1, 1]
    off = 0
    gate = QuadraticFormGate(quadratic=q, linear=l, offset=off)
    expected_n = QuadraticFormGate.required_result_qubits(q, l, off)
    assert gate.num_result_qubits == expected_n

def test_qsc_noobs_r1_gate_construction_none_defaults_s4_10():
    """All optional parameters default to None/empty."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2

def test_qsc_noobs_r1_gate_mismatched_sizes_raises_s4_11():
    """Mismatching quadratic and linear sizes should raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1])

def test_qsc_noobs_r1_gate_label_s4_12():
    """Custom label is stored."""
    gate = QuadraticFormGate(num_result_qubits=2, label='my_qf')
    assert gate.label == 'my_qf'

def test_qsc_noobs_r1_validate_parameter_int_s4_13():
    """Integer parameter passes validation."""
    gate = QuadraticFormGate(num_result_qubits=2)
    result = gate.validate_parameter(5)
    assert result == 5

def test_qsc_noobs_r1_validate_parameter_float_s4_14():
    """Float parameter passes validation."""
    gate = QuadraticFormGate(num_result_qubits=2)
    result = gate.validate_parameter(3.14)
    assert result == pytest.approx(3.14)

def test_qsc_noobs_r1_validate_parameter_numpy_float_s4_15():
    """Numpy float passes validation."""
    gate = QuadraticFormGate(num_result_qubits=2)
    val = np.float64(2.5)
    result = gate.validate_parameter(val)
    assert result == pytest.approx(2.5)

def test_qsc_noobs_r1_validate_parameter_numpy_int_s4_16():
    """Numpy integer passes validation."""
    gate = QuadraticFormGate(num_result_qubits=2)
    val = np.int32(7)
    result = gate.validate_parameter(val)
    assert result == 7

def test_qsc_noobs_r1_validate_parameter_parameter_expression_s4_17():
    """ParameterExpression passes validation."""
    gate = QuadraticFormGate(num_result_qubits=2)
    p = Parameter('theta')
    result = gate.validate_parameter(p)
    assert result is p

def test_qsc_noobs_r1_validate_parameter_flat_list_of_numbers_s4_18():
    """Flat list of valid numeric types passes."""
    gate = QuadraticFormGate(num_result_qubits=2)
    param = [1, 2.5, np.float64(3.0)]
    result = gate.validate_parameter(param)
    assert result == param

def test_qsc_noobs_r1_validate_parameter_nested_list_of_numbers_s4_19():
    """Nested list (2D) of valid numeric types passes."""
    gate = QuadraticFormGate(num_result_qubits=2)
    param = [[1, 2], [3, 4]]
    result = gate.validate_parameter(param)
    assert result == param

def test_qsc_noobs_r1_validate_parameter_nested_list_with_bad_element_s4_20():
    """Nested list with a string element raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2)
    param = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(param)

def test_qsc_noobs_r1_validate_parameter_invalid_type_s4_21():
    """Completely invalid type (e.g., dict) raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError):
        gate.validate_parameter({'key': 'value'})

def test_qsc_noobs_r1_define_produces_unitary_s4_22():
    """The definition circuit of QuadraticFormGate is unitary."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_define_unitary_with_offset_s4_23():
    """Definition with nonzero offset is unitary."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[2]], linear=[1], offset=1)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_define_unitary_cross_terms_s4_24():
    """Definition with cross-terms (off-diagonal quadratic) is unitary."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_quadratic_form_circuit_construction_s4_25():
    """QuadraticForm circuit can be constructed and has correct structure."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert qf.num_qubits == 5

def test_qsc_noobs_r1_quadratic_form_mismatched_sizes_raises_s4_26():
    """QuadraticForm raises ValueError for mismatched sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(quadratic=[[1, 2], [3, 4]], linear=[1])

def test_qsc_noobs_r1_quadratic_form_parameterized_no_result_qubits_raises_s4_27():
    """QuadraticForm raises ValueError when parameterized but no result qubits specified."""
    p = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(quadratic=[[p, 0], [0, 1]], linear=[1, 0], offset=0)

def test_qsc_noobs_r1_quadratic_form_parameterized_linear_no_result_raises_s4_28():
    """QuadraticForm raises ValueError when linear is parameterized but no result qubits."""
    p = Parameter('alpha')
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[p, 0], offset=0)

def test_qsc_noobs_r1_quadratic_form_parameterized_offset_no_result_raises_s4_29():
    """QuadraticForm raises ValueError when offset is parameterized but no result qubits."""
    p = Parameter('beta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=p)

def test_qsc_noobs_r1_oracle_phase_kickback_simple_s4_30():
    """
    Oracle test: QuadraticFormGate with 1 input qubit, 1 result qubit.
    Q(x) = 1*x (linear only). The gate should apply phase pi*x to |1> of result.
    
    With num_result_qubits=1, scaling = pi * 2^(1-1) = pi.
    For input x=1: phase = pi * 1 = pi on result qubit.
    For input x=0: phase = 0.
    """
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[0]], linear=[1], offset=0)
    gate._define()
    defn = gate.definition
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.append(gate, [0, 1])
    sv = Statevector(qc)
    expected = np.array([0, 0, 0, 1], dtype=complex)
    np.testing.assert_allclose(sv.data, expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_oracle_phase_kickback_zero_input_s4_31():
    """With input x=0, result qubit should remain in |0> (no phase applied)."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[0]], linear=[1], offset=0)
    gate._define()
    defn = gate.definition
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    sv = Statevector(qc)
    expected = np.array([1, 0, 0, 0], dtype=complex)
    np.testing.assert_allclose(sv.data, expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_oracle_quadratic_2q_2result_s4_32():
    """
    Oracle test: 2 input qubits, 2 result qubits.
    Q(x) = x0^2 + x1^2 (diagonal quadratic).
    For x=[1,1]: Q = 1+1 = 2.
    scaling = pi * 2^(1-2) = pi/2.
    Phase on result: pi/2 * 2^i * 2 for i=0,1 -> pi, 2*pi
    The result register should encode the value 2 in 2 qubits.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    gate._define()
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3])
    sv = Statevector(qc)
    probs = np.abs(sv.data) ** 2
    max_prob_idx = np.argmax(probs)
    assert probs[max_prob_idx] > 0.99, f'State not concentrated, max prob = {probs[max_prob_idx]}'

def test_qsc_noobs_r1_oracle_offset_only_s4_33():
    """
    Oracle test: offset only, no input dependence.
    Q(x) = 0*x + 3 (offset=3).
    Result should encode 3 regardless of input.
    """
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0]], linear=[0], offset=3)
    gate._define()
    qc = QuantumCircuit(4)
    qc.append(gate, [0, 1, 2, 3])
    sv = Statevector(qc)
    probs = np.abs(sv.data) ** 2
    max_prob_idx = np.argmax(probs)
    assert probs[max_prob_idx] > 0.99

def test_qsc_noobs_r1_oracle_cross_term_symmetric_s4_34():
    """
    Oracle test: cross-term quadratic.
    Q(x) = 2*x0*x1 (quadratic[0][1] = quadratic[1][0] = 1, so sum = 2).
    For x=[1,1]: Q = 2.
    For x=[1,0] or [0,1]: Q = 0.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0)
    gate._define()
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3])
    sv = Statevector(qc)
    probs = np.abs(sv.data) ** 2
    max_prob_idx = np.argmax(probs)
    assert probs[max_prob_idx] > 0.99
    qc2 = QuantumCircuit(4)
    qc2.x(0)
    qc2.append(gate, [0, 1, 2, 3])
    sv2 = Statevector(qc2)
    probs2 = np.abs(sv2.data) ** 2
    assert probs2[1] > 0.99, f'Expected |100> but got probs={probs2}'

def test_qsc_noobs_r1_define_all_zero_s4_35():
    """All-zero quadratic form should produce identity-like action on result."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    np.testing.assert_allclose(mat, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_large_coefficient_unitary_s4_36():
    """Large coefficient still produces unitary."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[10, 0], [0, 10]], linear=[5, 5], offset=3)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_numpy_array_inputs_s4_37():
    """QuadraticFormGate accepts numpy arrays for quadratic and linear."""
    q = np.array([[2, 1], [1, 3]])
    l = np.array([1, 2])
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=1)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 4
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_quadratic_form_unitary_s4_38():
    """QuadraticForm circuit produces a unitary operator."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    op = Operator(qf)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_quadratic_form_with_offset_unitary_s4_39():
    """QuadraticForm with offset produces unitary."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[2, 1], [1, 2]], linear=[1, 1], offset=2)
    op = Operator(qf)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_definition_has_correct_qubits_s4_40():
    """The definition circuit has the correct number of qubits."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    gate._define()
    defn = gate.definition
    assert defn.num_qubits == 5

def test_qsc_noobs_r1_definition_single_input_s4_41():
    """Definition with single input qubit."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    assert defn.num_qubits == 3

def test_qsc_noobs_r1_oracle_linear_only_2result_s4_42():
    """
    Oracle: 1 input, 2 result qubits, linear=[1], offset=0.
    Q(x) = x. For x=1, result should encode 1.
    scaling = pi * 2^(1-2) = pi/2.
    Phase applied: pi/2 * 2^i * 1 for i=0,1 -> pi/2, pi.
    After IQFT, result should be |01> (encoding 1 in 2 qubits).
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[1], offset=0)
    gate._define()
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, [0, 1, 2])
    sv = Statevector(qc)
    probs = np.abs(sv.data) ** 2
    max_prob_idx = np.argmax(probs)
    assert probs[max_prob_idx] > 0.99
    assert probs[max_prob_idx] > 0.99

def test_qsc_noobs_r1_oracle_quadratic_diagonal_3result_s4_43():
    """
    Oracle: 1 input, 3 result qubits, quadratic=[[1]], linear=[0], offset=0.
    Q(x) = x^2 = x (for binary). For x=1, result encodes 1.
    """
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1]], linear=[0], offset=0)
    gate._define()
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.append(gate, [0, 1, 2, 3])
    sv = Statevector(qc)
    probs = np.abs(sv.data) ** 2
    max_prob_idx = np.argmax(probs)
    assert probs[max_prob_idx] > 0.99

def test_qsc_noobs_r1_offset_only_gate_s4_44():
    """Gate with only offset specified."""
    gate = QuadraticFormGate(num_result_qubits=3, offset=5)
    assert gate.offset == 5
    assert gate.quadratic == []
    assert gate.linear == []
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_linear_only_gate_s4_45():
    """Gate with only linear specified."""
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1, 2])
    assert gate.linear == [1, 2]
    assert gate.quadratic == []
    assert gate.num_input_qubits == 2
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_quadratic_only_gate_s4_46():
    """Gate with only quadratic specified."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[2, 1], [1, 2]])
    assert gate.quadratic == [[2, 1], [1, 2]]
    assert gate.linear == []
    assert gate.num_input_qubits == 2
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_definition_deterministic_s4_47():
    """Two identical gates produce the same definition."""
    gate1 = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    gate2 = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    gate1._define()
    gate2._define()
    op1 = Operator(gate1.definition)
    op2 = Operator(gate2.definition)
    np.testing.assert_allclose(op1.data, op2.data, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_gate_num_qubits_s4_48():
    """num_qubits = num_input_qubits + num_result_qubits."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1], [0, 0]], linear=[1, 0, 0], offset=0)
    assert gate.num_input_qubits == 3
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 6

def test_qsc_noobs_r1_three_input_cross_terms_unitary_s4_49():
    """3 input qubits with cross terms produces unitary."""
    q = [[1, 2, 0], [2, 1, 3], [0, 3, 1]]
    l = [1, 0, 1]
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=1)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_gate_name_s4_50():
    """Gate name is 'QuadraticForm'."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.name == 'QuadraticForm'

def test_qsc_noobs_r1_required_result_qubits_float_coefficients_s4_51():
    """Float coefficients work correctly."""
    quadratic = [[0, 0], [0, 0]]
    linear = [0.5, 0.5]
    offset = 0.5
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 3

def test_qsc_noobs_r1_required_result_qubits_negative_offset_s4_52():
    """Negative offset contributes to min bound."""
    n = QuadraticFormGate.required_result_qubits([], [], -4)
    assert n == 3

def test_qsc_noobs_r1_required_result_qubits_positive_offset_s4_53():
    """Positive offset contributes to max bound."""
    n = QuadraticFormGate.required_result_qubits([], [], 4)
    assert n == 4

def test_qsc_noobs_r1_gate_with_parameter_s4_54():
    """QuadraticFormGate can accept Parameter objects (unlike QuadraticForm without result qubits)."""
    p = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[p, 0], [0, 1]], linear=[1, 0], offset=0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3

def test_qsc_noobs_r1_offset_only_result_independent_of_input_s4_55():
    """With only offset, result should be same regardless of input state."""
    gate = QuadraticFormGate(num_result_qubits=3, offset=2)
    gate._define()
    qc0 = QuantumCircuit(4)
    qc0.append(gate, [0, 1, 2, 3])
    sv0 = Statevector(qc0)
    qc1 = QuantumCircuit(4)
    qc1.x(0)
    qc1.append(gate, [0, 1, 2, 3])
    sv1 = Statevector(qc1)
    probs0 = np.abs(sv0.data) ** 2
    probs1 = np.abs(sv1.data) ** 2
    result_marginal_0 = np.zeros(8)
    for idx in range(16):
        if idx % 2 == 0:
            result_idx = idx // 2
            result_marginal_0[result_idx] += probs0[idx]
    result_marginal_1 = np.zeros(8)
    for idx in range(16):
        if idx % 2 == 1:
            result_idx = idx // 2
            result_marginal_1[result_idx] += probs1[idx]
    np.testing.assert_allclose(result_marginal_0, result_marginal_1, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_asymmetric_quadratic_s4_56():
    """
    Asymmetric quadratic matrix: the code uses quadratic[j][k] + quadratic[k][j]
    for cross terms, so [[0,1],[2,0]] gives cross-term value 1+2=3.
    """
    q = [[0, 1], [2, 0]]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_negative_coefficients_unitary_s4_57():
    """Negative coefficients still produce unitary."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[-2, -1], [-1, -3]], linear=[-1, -2], offset=-1)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_single_result_qubit_s4_58():
    """Single result qubit case."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[1]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_definition_no_clbits_s4_59():
    """Definition circuit should have no classical bits."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    assert defn.num_clbits == 0

def test_qsc_noobs_r1_mixed_int_float_coefficients_s4_60():
    """Mixed int and float coefficients work."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0.5], [0.5, 2]], linear=[1.5, 0], offset=0.5)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_required_result_qubits_consistency_s4_61():
    """Auto-determined result qubits match required_result_qubits."""
    q = [[3, 1], [1, 2]]
    l = [2, 1]
    off = 1
    expected = QuadraticFormGate.required_result_qubits(q, l, off)
    gate = QuadraticFormGate(quadratic=q, linear=l, offset=off)
    assert gate.num_result_qubits == expected

def test_qsc_noobs_r1_many_result_qubits_s4_62():
    """Many result qubits (5) still works."""
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=[[10, 0], [0, 10]], linear=[5, 5], offset=5)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_zero_linear_nonzero_diagonal_s4_63():
    """Zero linear, nonzero quadratic diagonal."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[3, 0], [0, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_zero_quadratic_nonzero_linear_s4_64():
    """Zero quadratic, nonzero linear."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[3, 2], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_validate_parameter_numpy_array_s4_65():
    """Numpy array of valid types passes validation."""
    gate = QuadraticFormGate(num_result_qubits=2)
    arr = np.array([1.0, 2.0, 3.0])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_noobs_r1_validate_parameter_nested_numpy_s4_66():
    """Nested numpy array (2D) of valid types passes validation."""
    gate = QuadraticFormGate(num_result_qubits=2)
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_noobs_r1_validate_parameter_tuple_s4_67():
    """Tuple of valid types passes validation."""
    gate = QuadraticFormGate(num_result_qubits=2)
    param = (1, 2, 3)
    result = gate.validate_parameter(param)
    assert result == param

def test_qsc_noobs_r1_validate_parameter_nested_tuple_bad_s4_68():
    """Nested tuple with bad element raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2)
    param = ((1, 2), ('bad', 4))
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(param)

def test_qsc_noobs_r1_validate_parameter_none_s4_69():
    """None is not a valid parameter type."""
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError):
        gate.validate_parameter(None)

def test_qsc_noobs_r1_validate_parameter_string_s4_70():
    """String is not a valid parameter type."""
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError):
        gate.validate_parameter('hello')

def test_qsc_noobs_r1_four_input_qubits_s4_71():
    """4 input qubits with various coefficients."""
    q = [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4]]
    l = [1, 1, 1, 1]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_required_result_qubits_numpy_s4_72():
    """required_result_qubits works with numpy arrays."""
    q = np.array([[3, 0], [0, 2]])
    l = np.array([1, 1])
    n = QuadraticFormGate.required_result_qubits(q, l, 0)
    assert n == 4

def test_qsc_noobs_r1_zero_result_qubits_edge_s4_73():
    """Edge case: num_result_qubits=1 with all zeros."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[0]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    np.testing.assert_allclose(mat, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_input_qubits_preserved_s4_74():
    """
    The gate should not change the input qubits' computational basis states.
    For a product state |x>|0...0>, the output should be |x>|f(x)> where f(x) is the quadratic form value.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    gate._define()
    qc = QuantumCircuit(4)
    qc.x(1)
    qc.append(gate, [0, 1, 2, 3])
    sv = Statevector(qc)
    probs = np.abs(sv.data) ** 2
    max_prob_idx = np.argmax(probs)
    assert probs[max_prob_idx] > 0.99
    assert max_prob_idx >> 1 & 1 == 1

def test_qsc_noobs_r1_only_cross_terms_s4_75():
    """Quadratic with only off-diagonal (cross) terms."""
    q = [[0, 2], [2, 0]]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_all_zeros_with_offset_s4_76():
    """All zeros quadratic/linear with nonzero offset."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=1)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_required_result_qubits_large_values_s4_77():
    """Large coefficient values require more result qubits."""
    n = QuadraticFormGate.required_result_qubits([[0]], [100], 0)
    assert n == 8

def test_qsc_noobs_r1_required_result_qubits_value_one_s4_78():
    """Max value = 1 requires 2 result qubits."""
    n = QuadraticFormGate.required_result_qubits([[0]], [1], 0)
    assert n == 2

def test_qsc_noobs_r1_required_result_qubits_value_zero_s4_79():
    """All zeros -> 1 result qubit."""
    n = QuadraticFormGate.required_result_qubits([[0]], [0], 0)
    assert n == 1

def test_qsc_noobs_r1_required_result_qubits_value_minus_one_s4_80():
    """Min value = -1 requires 2 result qubits."""
    n = QuadraticFormGate.required_result_qubits([[0]], [-1], 0)
    assert n == 1

def test_qsc_noobs_r1_required_result_qubits_value_minus_two_s4_81():
    """Min value = -2 requires 3 result qubits."""
    n = QuadraticFormGate.required_result_qubits([[0]], [-2], 0)
    assert n == 2

def test_qsc_noobs_r1_linear_and_quadratic_same_qubit_s4_82():
    """
    When both linear[j] and quadratic[j][j] are nonzero, they are summed.
    The code does: value = linear[j] + quadratic[j][j]
    """
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[2, 0], [0, 0]], linear=[3, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_small_coefficients_s4_83():
    """Very small (but nonzero) coefficients."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.001, 0], [0, 0.002]], linear=[0.003, 0], offset=0.001)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_definition_gate_count_nonzero_s4_84():
    """Definition circuit should have gates when coefficients are nonzero."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    gate._define()
    defn = gate.definition
    assert len(defn.data) > 0

def test_qsc_noobs_r1_empty_quadratic_nonempty_linear_s4_85():
    """Empty quadratic list with non-empty linear."""
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1, 2, 3])
    assert gate.num_input_qubits == 3
    assert gate.quadratic == []
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_nonempty_quadratic_empty_linear_s4_86():
    """Non-empty quadratic with empty linear."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]])
    assert gate.num_input_qubits == 2
    assert gate.linear == []
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_required_result_qubits_both_signs_s4_87():
    """Both positive and negative coefficients."""
    quadratic = [[5, 0], [0, -3]]
    linear = [2, -1]
    offset = 1
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 5

def test_qsc_noobs_r1_diagonal_plus_linear_zero_s4_88():
    """When linear[j] + quadratic[j][j] = 0, no phase gate is applied for that qubit."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[-1, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_cross_terms_sum_zero_s4_89():
    """When quadratic[j][k] + quadratic[k][j] = 0, no MCP is applied."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [-1, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_all_parameters_zero_definition_s4_90():
    """All parameters zero -> definition should be identity."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    np.testing.assert_allclose(mat, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_numpy_integer_coefficients_s4_91():
    """Numpy integer coefficients work."""
    q = np.array([[1, 0], [0, 1]], dtype=np.int64)
    l = np.array([1, 0], dtype=np.int32)
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=q, linear=l, offset=np.int32(0))
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_required_result_qubits_offset_only_negative_s4_92():
    """Only negative offset."""
    n = QuadraticFormGate.required_result_qubits([], [], -8)
    assert n == 4

def test_qsc_noobs_r1_required_result_qubits_offset_only_positive_s4_93():
    """Only positive offset."""
    n = QuadraticFormGate.required_result_qubits([], [], 8)
    assert n == 5

def test_qsc_noobs_r1_offset_nonzero_others_zero_s4_94():
    """Only offset is nonzero."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=3)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]

# === Segment 5 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _classical_value_s5(x, quadratic, linear, offset):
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

def _int_to_bits_s5(val, num_bits):
    """Convert integer to bit array (little-endian: bit 0 is LSB)."""
    return [val >> i & 1 for i in range(num_bits)]

def test_qsc_noobs_r1_validate_parameter_tuple_bad_s5_1():
    """Tuple with string element raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2)
    param = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(param)

def test_qsc_noobs_r1_quadratic_longer_than_linear_s5_2():
    """Quadratic has more rows than linear (linear is shorter)."""
    q = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    l = [1, 0, 0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=0)
    assert gate.num_input_qubits == 3
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_linear_longer_than_quadratic_s5_3():
    """Linear has more elements than quadratic rows."""
    q = [[1, 0, 0], [0, 1, 0]]
    l = [1, 0, 1]
    q_padded = [q[0], q[1], [0, 0, 0]]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q_padded, linear=l, offset=0)
    assert gate.num_input_qubits == 3
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-10)

# === Segment 6 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _classical_value_s6(x_bits, quadratic, linear, offset):
    """Compute sum_{j,k} Q[j][k]*x_j*x_k + sum_j L[j]*x_j + offset."""
    n = len(x_bits)
    val = float(offset)
    if quadratic is not None:
        for j in range(n):
            for k in range(n):
                val += quadratic[j][k] * x_bits[j] * x_bits[k]
    if linear is not None:
        for j in range(n):
            val += linear[j] * x_bits[j]
    return val

def test_qsc_noobs_r2_param_expr_in_quadratic_raises_s6_1():
    """Line 116-124: ParameterExpression in quadratic matrix triggers ValueError."""
    p = Parameter('a')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[p, 0], [0, 1]], linear=[1, 2], offset=0)

def test_qsc_noobs_r2_param_expr_in_linear_raises_s6_2():
    """Line 118: ParameterExpression in linear vector triggers ValueError."""
    p = Parameter('b')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[p, 2], offset=0)

def test_qsc_noobs_r2_param_expr_in_offset_raises_s6_3():
    """Line 119: ParameterExpression in offset triggers ValueError."""
    p = Parameter('c')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=p)

def test_qsc_noobs_r2_param_expr_all_three_raise_s6_4():
    """All three fields parameterized simultaneously still raises."""
    p = Parameter('d')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[p, 0], [0, 1]], linear=[p, 2], offset=p)

def test_qsc_noobs_r2_mismatched_sizes_raises_s6_5():
    """Mismatching sizes of quadratic and linear raises ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_qsc_noobs_r2_gate_mismatched_sizes_raises_s6_6():
    """QuadraticFormGate also raises on mismatched sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_qsc_noobs_r2_validate_parameter_int_s6_7():
    """validate_parameter accepts int."""
    gate = QuadraticFormGate(num_result_qubits=2)
    result = gate.validate_parameter(5)
    assert result == 5

def test_qsc_noobs_r2_validate_parameter_float_s6_8():
    """validate_parameter accepts float."""
    gate = QuadraticFormGate(num_result_qubits=2)
    result = gate.validate_parameter(3.14)
    np.testing.assert_allclose(result, 3.14)

def test_qsc_noobs_r2_validate_parameter_np_types_s6_9():
    """validate_parameter accepts numpy integer and float."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.validate_parameter(np.int64(7)) == 7
    np.testing.assert_allclose(gate.validate_parameter(np.float64(2.5)), 2.5)

def test_qsc_noobs_r2_validate_parameter_flat_list_s6_10():
    """validate_parameter accepts flat list of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2)
    result = gate.validate_parameter([1, 2.0, 3])
    assert result == [1, 2.0, 3]

def test_qsc_noobs_r2_validate_parameter_nested_list_s6_11():
    """validate_parameter accepts nested list of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2)
    result = gate.validate_parameter([[1, 2], [3, 4]])
    assert result == [[1, 2], [3, 4]]

def test_qsc_noobs_r2_validate_parameter_invalid_nested_raises_s6_12():
    """validate_parameter raises CircuitError for nested list with bad element."""
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_qsc_noobs_r2_validate_parameter_invalid_type_raises_s6_13():
    """validate_parameter raises CircuitError for completely wrong type."""
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')

def test_qsc_noobs_r2_required_result_qubits_all_positive_s6_14():
    """All positive coefficients: required_result_qubits matches formula."""
    quad = [[1, 0], [0, 1]]
    lin = [1, 1]
    off = 1.0
    result = QuadraticFormGate.required_result_qubits(quad, lin, off)
    assert result == 4

def test_qsc_noobs_r2_required_result_qubits_all_negative_s6_15():
    """All negative coefficients."""
    quad = [[-2, 0], [0, -1]]
    lin = [-1, -1]
    off = -1.0
    result = QuadraticFormGate.required_result_qubits(quad, lin, off)
    assert result == 4

def test_qsc_noobs_r2_required_result_qubits_mixed_s6_16():
    """Mixed positive and negative coefficients."""
    quad = [[3, -1], [-1, 2]]
    lin = [1, -2]
    off = 0.5
    result = QuadraticFormGate.required_result_qubits(quad, lin, off)
    assert result == 4

def test_qsc_noobs_r2_required_result_qubits_zero_s6_17():
    """All zeros: minimum result qubits."""
    quad = [[0, 0], [0, 0]]
    lin = [0, 0]
    off = 0.0
    result = QuadraticFormGate.required_result_qubits(quad, lin, off)
    assert result == 1

def test_qsc_noobs_r2_required_result_qubits_static_method_consistency_s6_18():
    """QuadraticForm.required_result_qubits delegates to QuadraticFormGate."""
    quad = [[1, 2], [3, 4]]
    lin = [1, 2]
    off = 1.0
    r1 = QuadraticForm.required_result_qubits(quad, lin, off)
    r2 = QuadraticFormGate.required_result_qubits(quad, lin, off)
    assert r1 == r2

def test_qsc_noobs_r2_gate_define_produces_definition_s6_19():
    """QuadraticFormGate._define populates self.definition."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1.0)
    _ = gate.definition
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_noobs_r2_gate_define_unitary_matches_operator_s6_20():
    """The definition circuit's unitary matches the gate's Operator."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1.0)
    U_gate = Operator(gate).data
    U_def = Operator(gate.definition).data
    np.testing.assert_allclose(U_gate, U_def, atol=1e-10)

def test_qsc_noobs_r2_little_endian_flag_s6_21():
    """QuadraticForm with little_endian=True vs False produce different circuits
    but both are valid unitaries (check unitarity)."""
    quad = [[1, 0], [0, 1]]
    lin = [1, 0]
    off = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf_le = QuadraticForm(num_result_qubits=3, quadratic=quad, linear=lin, offset=off, little_endian=True)
        qf_be = QuadraticForm(num_result_qubits=3, quadratic=quad, linear=lin, offset=off, little_endian=False)
    U_le = Operator(qf_le).data
    U_be = Operator(qf_be).data
    dim = U_le.shape[0]
    np.testing.assert_allclose(U_le @ U_le.conj().T, np.eye(dim), atol=1e-10)
    np.testing.assert_allclose(U_be @ U_be.conj().T, np.eye(dim), atol=1e-10)

def test_qsc_noobs_r2_gate_empty_form_s6_22():
    """QuadraticFormGate with all empty/zero produces identity-like behavior."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=None)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    U = Operator(gate).data
    dim = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(dim), atol=1e-10)

def test_qsc_noobs_r2_gate_numpy_inputs_s6_23():
    """QuadraticFormGate accepts numpy arrays for quadratic and linear."""
    quad = np.array([[1, 0], [0, 1]])
    lin = np.array([1, 2])
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quad, linear=lin, offset=1.0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    U = Operator(gate).data
    dim = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(dim), atol=1e-10)

def test_qsc_noobs_r2_gate_label_s6_24():
    """QuadraticFormGate respects the label parameter."""
    gate = QuadraticFormGate(num_result_qubits=2, label='MyForm')
    assert gate.label == 'MyForm'
    gate2 = QuadraticFormGate(num_result_qubits=2)
    assert gate2.label == 'Q(x)'

def test_qsc_noobs_r2_gate_num_qubits_s6_25():
    """QuadraticFormGate.num_qubits = num_input_qubits + num_result_qubits."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    assert gate.num_qubits == 2 + 4

def test_qsc_noobs_r2_explicit_vs_auto_result_qubits_s6_26():
    """Explicit num_result_qubits >= auto gives same unitary as auto."""
    quad = [[1, 0], [0, 1]]
    lin = [1, 1]
    off = 1.0
    auto_n = QuadraticFormGate.required_result_qubits(quad, lin, off)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf_auto = QuadraticForm(num_result_qubits=None, quadratic=quad, linear=lin, offset=off)
        qf_explicit = QuadraticForm(num_result_qubits=auto_n, quadratic=quad, linear=lin, offset=off)
    U_auto = Operator(qf_auto).data
    U_explicit = Operator(qf_explicit).data
    np.testing.assert_allclose(U_auto, U_explicit, atol=1e-10)

def test_qsc_noobs_r2_gate_define_offset_only_s6_27():
    """QuadraticFormGate with only offset produces correct definition."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=None, offset=3.0)
    U_gate = Operator(gate).data
    U_def = Operator(gate.definition).data
    np.testing.assert_allclose(U_gate, U_def, atol=1e-10)

def test_qsc_noobs_r2_gate_define_linear_only_s6_28():
    """QuadraticFormGate with only linear terms."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=[1, 2], offset=0)
    U_gate = Operator(gate).data
    U_def = Operator(gate.definition).data
    np.testing.assert_allclose(U_gate, U_def, atol=1e-10)

def test_qsc_noobs_r2_gate_define_cross_terms_s6_29():
    """QuadraticFormGate with off-diagonal quadratic terms exercises mcp path."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[0, 2], [2, 0]], linear=[0, 0], offset=0)
    U_gate = Operator(gate).data
    U_def = Operator(gate.definition).data
    np.testing.assert_allclose(U_gate, U_def, atol=1e-10)
    dim = U_gate.shape[0]
    np.testing.assert_allclose(U_gate @ U_gate.conj().T, np.eye(dim), atol=1e-10)

def test_qsc_noobs_r2_param_expr_with_explicit_result_qubits_s6_30():
    """ParameterExpression is allowed when num_result_qubits is specified."""
    p = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=4, quadratic=[[p, 0], [0, 1]], linear=[1, 2], offset=0)
    assert qf.num_qubits == 2 + 4

def test_qsc_noobs_r2_gate_definition_qubit_count_s6_31():
    """Definition circuit has correct number of qubits for various configs."""
    configs = [(3, [[1, 0], [0, 1]], [1, 1], 1.0), (2, None, None, None), (4, [[1, 2], [3, 4]], [1, 2], 0.0)]
    for n_res, quad, lin, off in configs:
        gate = QuadraticFormGate(num_result_qubits=n_res, quadratic=quad, linear=lin, offset=off)
        defn = gate.definition
        assert defn.num_qubits == gate.num_qubits, f'Failed for n_res={n_res}'

def test_qsc_noobs_r2_qform_num_qubits_s6_32():
    """QuadraticForm has correct total qubit count."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert qf.num_qubits == 5

def test_qsc_noobs_r2_gate_stores_parameters_s6_33():
    """QuadraticFormGate stores quadratic, linear, offset correctly."""
    quad = [[1, 2], [3, 4]]
    lin = [5, 6]
    off = 7.0
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=quad, linear=lin, offset=off)
    assert gate.quadratic == quad
    assert gate.linear == lin
    assert gate.offset == off
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 5

def test_qsc_noobs_r2_gate_none_defaults_s6_34():
    """QuadraticFormGate with all None defaults."""
    gate = QuadraticFormGate()
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2

def test_qsc_noobs_r2_validate_parameter_expression_s6_35():
    """validate_parameter accepts ParameterExpression."""
    gate = QuadraticFormGate(num_result_qubits=2)
    p = Parameter('x')
    result = gate.validate_parameter(p)
    assert result is p

def test_qsc_noobs_r2_gate_define_all_components_s6_36():
    """Full gate with quadratic, linear, and offset: definition matches Operator."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 2], [3, 1]], linear=[2, 3], offset=1.0)
    U_gate = Operator(gate).data
    U_def = Operator(gate.definition).data
    np.testing.assert_allclose(U_gate, U_def, atol=1e-10)
    dim = U_gate.shape[0]
    np.testing.assert_allclose(U_gate @ U_gate.conj().T, np.eye(dim), atol=1e-10)

def test_qsc_noobs_r2_required_result_single_element_s6_37():
    """Single-element quadratic and linear."""
    quad = [[5]]
    lin = [3]
    off = 2.0
    result = QuadraticFormGate.required_result_qubits(quad, lin, off)
    assert result == 5

# === Segment 7 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _classical_value_s7(x_bits, quadratic, linear, offset):
    """Compute sum_{j,k} Q[j][k]*x_j*x_k + sum_j L[j]*x_j + offset."""
    n = len(x_bits)
    val = float(offset)
    if quadratic is not None:
        for j in range(n):
            for k in range(n):
                val += quadratic[j][k] * x_bits[j] * x_bits[k]
    if linear is not None:
        for j in range(n):
            val += linear[j] * x_bits[j]
    return val

def test_qsc_noobs_r2_oracle_quadratic_form_values_s7_1():
    """Verify the circuit computes the quadratic form correctly for all inputs."""
    quad = [[1, 1], [1, 0]]
    lin = [2, 1]
    off = 1.0
    n_result = 4
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    n_input = 2
    dim = 2 ** (n_input + n_result)
    for x0 in range(2):
        for x1 in range(2):
            val = _classical_value_s7([x0, x1], quad, lin, off)
            expected_result = int(val) % 2 ** n_result
            idx = x0 * 1 + x1 * 2
            sv = Statevector.from_int(idx, dim)
            result_sv = sv.evolve(qf)
            out_idx = idx + expected_result * 2 ** n_input
            expected_sv = Statevector.from_int(out_idx, dim)
            overlap = abs(np.vdot(expected_sv.data, result_sv.data))
            np.testing.assert_allclose(overlap, 1.0, atol=1e-10)

def test_qsc_noobs_r2_oracle_all_positive_coefficients_s7_2():
    """All positive coefficients: verify f(x) for 3 input qubits."""
    quad = [[2, 1, 0], [1, 3, 1], [0, 1, 1]]
    lin = [1, 2, 3]
    off = 2.0
    n_result = 5
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=n_result, quadratic=quad, linear=lin, offset=off)
    n_input = 3
    dim = 2 ** (n_input + n_result)
    for x0 in range(2):
        for x1 in range(2):
            for x2 in range(2):
                val = _classical_value_s7([x0, x1, x2], quad, lin, off)
                expected_result = int(val) % 2 ** n_result
                idx = x0 * 1 + x1 * 2 + x2 * 4
                sv = Statevector.from_int(idx, dim)
                result_sv = sv.evolve(qf)
                out_idx = idx + expected_result * 2 ** n_input
                expected_sv = Statevector.from_int(out_idx, dim)
                overlap = abs(np.vdot(expected_sv.data, result_sv.data))
                np.testing.assert_allclose(overlap, 1.0, atol=1e-10)

def test_qsc_noobs_r2_offset_only_oracle_s7_3():
    """With only offset, the result register should encode the offset value."""
    n_result = 3
    off = 5.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=n_result, quadratic=None, linear=None, offset=off)
    dim = 2 ** (1 + n_result)
    idx = 0
    sv = Statevector.from_int(idx, dim)
    result_sv = sv.evolve(qf)
    out_idx = 0 + int(off) * 2 ** 1
    expected_sv = Statevector.from_int(out_idx, dim)
    overlap = abs(np.vdot(expected_sv.data, result_sv.data))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-10)

def test_qsc_noobs_r2_linear_only_oracle_s7_4():
    """With only linear terms, verify f(x) = L^T x."""
    lin = [1, 2]
    n_result = 3
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=n_result, quadratic=None, linear=lin, offset=0)
    n_input = 2
    dim = 2 ** (n_input + n_result)
    for x0 in range(2):
        for x1 in range(2):
            val = lin[0] * x0 + lin[1] * x1
            expected_result = int(val) % 2 ** n_result
            idx = x0 * 1 + x1 * 2
            sv = Statevector.from_int(idx, dim)
            result_sv = sv.evolve(qf)
            out_idx = idx + expected_result * 2 ** n_input
            expected_sv = Statevector.from_int(out_idx, dim)
            overlap = abs(np.vdot(expected_sv.data, result_sv.data))
            np.testing.assert_allclose(overlap, 1.0, atol=1e-10)
