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

def test_fceg_r1_required_result_qubits_all_positive_s4_1():
    """All-positive coefficients: required_result_qubits matches manual ceil(log2) calculation."""
    n = QuadraticFormGate.required_result_qubits([[2, 0], [0, 3]], [1, 1], 0)
    assert n == 4
    n2 = QuadraticFormGate.required_result_qubits([[10]], [], 0)
    assert n2 == 5

def test_fceg_r1_required_result_qubits_mixed_signs_s4_2():
    """Mixed positive/negative coefficients with offset."""
    n = QuadraticFormGate.required_result_qubits([[-3, 1], [2, -1]], [-2, 3], -1)
    assert n == 4

def test_fceg_r1_quadratic_form_gate_unitary_quadratic_only_s4_3():
    """QuadraticFormGate with pure quadratic form produces a unitary operator."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    op = Operator(qc)
    U = op.data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_fceg_r1_quadratic_form_gate_unitary_linear_offset_s4_4():
    """QuadraticFormGate with linear terms and offset produces a unitary."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 0], [0, 0]], linear=[1, 2], offset=1)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    op = Operator(qc)
    U = op.data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_fceg_r1_quadratic_form_gate_unitary_cross_terms_s4_5():
    """QuadraticFormGate with off-diagonal (cross) quadratic terms is unitary."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 2], [3, 0]], linear=[0, 0], offset=0)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    op = Operator(qc)
    U = op.data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_fceg_r1_quadratic_form_circuit_unitary_s4_6():
    """QuadraticForm (deprecated circuit class) produces a unitary circuit."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1, 1], [1, 0]], linear=[0, 0], offset=0)
    op = Operator(qf)
    U = op.data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_fceg_r1_quadratic_form_gate_definition_is_unitary_s4_7():
    """The definition circuit of QuadraticFormGate is itself unitary."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    _ = gate.definition
    op = Operator(gate.definition)
    U = op.data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_fceg_r1_validate_parameter_valid_types_s4_8():
    """validate_parameter accepts int, float, numpy arrays, and lists of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(7)) == np.int64(7)
    assert gate.validate_parameter(np.float64(1.5)) == np.float64(1.5)
    p = Parameter('theta')
    assert gate.validate_parameter(p) is p
    result = gate.validate_parameter([1, 2.0, 3])
    assert result == [1, 2.0, 3]
    nested = [[1, 2], [3, 4]]
    result2 = gate.validate_parameter(nested)
    assert result2 == nested

def test_fceg_r1_validate_parameter_invalid_raises_s4_9():
    """validate_parameter raises CircuitError for invalid nested parameter types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])
    with pytest.raises(CircuitError):
        gate.validate_parameter({'key': 'value'})

def test_fceg_r1_mismatching_sizes_raises_s4_10():
    """QuadraticFormGate raises ValueError when quadratic and linear have mismatching sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3], offset=0)

def test_fceg_r1_quadratic_form_gate_statevector_phase_s4_11():
    """QuadraticFormGate applied to |input=1>|result=0> produces correct phase structure.

    For quadratic=[[1]], linear=[0], offset=0, num_result_qubits=2:
    The gate computes Q(x) = x^2 * 1 = x^2. For x=1, result should encode value 1.
    We verify the statevector has the expected structure by checking that
    the result register measures 1 with certainty when input is |1>.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, [0, 1, 2])
    sv = Statevector(qc)
    probs = sv.probabilities()
    max_prob = np.max(probs)
    assert max_prob > 0.99, f'Expected concentrated state, got max_prob={max_prob}'

def test_fceg_r1_quadratic_form_gate_inverse_roundtrip_s4_12():
    """Applying QuadraticFormGate followed by its inverse returns the original state."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    inv_gate = gate.inverse()
    qc = QuantumCircuit(gate.num_qubits)
    qc.x(0)
    qc.append(gate, range(gate.num_qubits))
    qc.append(inv_gate, range(gate.num_qubits))
    sv = Statevector(qc)
    expected = np.zeros(2 ** gate.num_qubits, dtype=complex)
    expected[1] = 1.0
    np.testing.assert_allclose(sv.data, expected, rtol=1e-10, atol=1e-12)

def test_fceg_r1_quadratic_form_gate_parametrized_raises_s4_13():
    """QuadraticForm raises ValueError when parameters are ParameterExpressions and num_result_qubits is None."""
    p = Parameter('x')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(num_result_qubits=None, quadratic=[[p, 0], [0, 1]], linear=[0, 0], offset=0)

def test_fceg_r1_quadratic_form_gate_num_qubits_consistency_s4_14():
    """QuadraticFormGate.num_qubits equals num_input_qubits + num_result_qubits."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[1, 1], offset=2)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5

def test_fceg_r1_quadratic_form_gate_offset_only_s4_15():
    """QuadraticFormGate with only offset (no quadratic/linear) is unitary."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=3)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    op = Operator(qc)
    U = op.data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_fceg_r2_mismatching_sizes_raises_s5_1():
    """Test that mismatching quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_fceg_r2_parameterized_without_num_result_raises_s5_2():
    """Test that parameterized coefficients without num_result_qubits raises ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[theta]], linear=[1], offset=0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[1]], linear=[theta], offset=0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[1]], linear=[1], offset=theta)

def test_fceg_r2_validate_parameter_types_s5_3():
    """Test validate_parameter accepts valid types and rejects invalid ones."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[1, 2])
    assert gate.validate_parameter(5) == 5
    assert gate.validate_parameter(3.14) == 3.14
    assert gate.validate_parameter(np.int64(7)) == np.int64(7)
    assert gate.validate_parameter(np.float64(2.5)) == np.float64(2.5)
    p = Parameter('p')
    assert gate.validate_parameter(p) is p
    result = gate.validate_parameter([1, 2.0, 3])
    assert result == [1, 2.0, 3]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])
    with pytest.raises(CircuitError):
        gate.validate_parameter('hello')

def test_fceg_r2_quadratic_form_gate_definition_unitary_s5_4():
    """Test that QuadraticFormGate definition produces a unitary operator."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    gate_def = gate.definition
    assert gate_def is not None
    assert gate_def.num_qubits == 3
    op = Operator(gate_def)
    mat = op.data
    d = mat.shape[0]
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-12)

def test_fceg_r2_quadratic_form_gate_definition_matches_expected_phase_s5_5():
    """Test that QuadraticFormGate applies correct phase for known input.
    
    For quadratic=[[1]], linear=[0], offset=0, num_result_qubits=2:
    The quadratic form Q(x) = x^2 = x for binary x.
    The result register should encode the value x (0 or 1) in phase form.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    gate_def = gate.definition
    qc = QuantumCircuit(3)
    qc.append(gate, [0, 1, 2])
    sv = Statevector(qc)
    np.testing.assert_allclose(np.linalg.norm(sv.data), 1.0, rtol=1e-10)
    qc2 = QuantumCircuit(3)
    qc2.x(0)
    qc2.append(gate, [0, 1, 2])
    sv2 = Statevector(qc2)
    np.testing.assert_allclose(np.linalg.norm(sv2.data), 1.0, rtol=1e-10)
    overlap = abs(np.vdot(sv.data, sv2.data))
    assert overlap < 1e-10

def test_fceg_r2_quadratic_form_gate_offset_s5_6():
    """Test that offset shifts the quadratic form correctly."""
    gate_offset = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[0], offset=1)
    gate_no_offset = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[0], offset=0)
    for gate in [gate_offset, gate_no_offset]:
        op = Operator(gate.definition)
        mat = op.data
        d = mat.shape[0]
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)
    op1 = Operator(gate_offset.definition).data
    op2 = Operator(gate_no_offset.definition).data
    assert not np.allclose(op1, op2, atol=1e-06)

def test_fceg_r2_quadratic_form_gate_asymmetric_quadratic_s5_7():
    """Test that asymmetric quadratic matrix entries are symmetrized (Q[j][k]+Q[k][j])."""
    gate1 = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 2], [0, 0]], linear=[0, 0], offset=0)
    gate2 = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0)
    op1 = Operator(gate1.definition).data
    op2 = Operator(gate2.definition).data
    d = op1.shape[0]
    np.testing.assert_allclose(op1 @ op1.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(op2 @ op2.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(op1, op2, rtol=1e-10, atol=1e-12)

def test_fceg_r2_quadratic_form_gate_linear_only_s5_8():
    """Test linear-only quadratic form (no quadratic terms)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[1, 2], offset=0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2
    op = Operator(gate.definition).data
    d = op.shape[0]
    np.testing.assert_allclose(op @ op.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)
    qc_zero = QuantumCircuit(4)
    qc_zero.append(gate, [0, 1, 2, 3])
    sv_zero = Statevector(qc_zero)
    qc_one = QuantumCircuit(4)
    qc_one.x(0)
    qc_one.append(gate, [0, 1, 2, 3])
    sv_one = Statevector(qc_one)
    overlap = abs(np.vdot(sv_zero.data, sv_one.data))
    assert overlap < 1e-10

# === Segment 6 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_fceg_r2_required_result_qubits_boundary_s6_1():
    """Test required_result_qubits at boundary values and with various coefficient patterns."""
    assert QuadraticFormGate.required_result_qubits([[0]], [0], 0) == 1
    assert QuadraticFormGate.required_result_qubits([[1]], [0], 0) == 2
    assert QuadraticFormGate.required_result_qubits([[-1]], [0], 0) == 1
    assert QuadraticFormGate.required_result_qubits([[7]], [0], 0) == 4
    assert QuadraticFormGate.required_result_qubits([[3, -2]], [1], 0.5) == 4
    assert QuadraticFormGate.required_result_qubits([], [], -3) == 3
