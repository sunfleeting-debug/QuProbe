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

def _compute_form_value(quadratic, linear, offset, x):
    """Compute Q(x) = x^T Q x + l^T x + offset for binary vector x."""
    n = len(x)
    val = float(offset)
    for j in range(n):
        if linear is not None and j < len(linear):
            val += linear[j] * x[j]
        if quadratic is not None and j < len(quadratic):
            val += quadratic[j][j] * x[j] * x[j]
            for k in range(j + 1, n):
                if k < len(quadratic) and k < len(quadratic[j]):
                    val += (quadratic[j][k] + quadratic[k][j]) * x[j] * x[k]
    return val

def _apply_quadratic_form_gate(gate, x_bits):
    """Apply QuadraticFormGate to computational basis state |x>|0...0> and return result."""
    num_input = gate.num_input_qubits
    num_result = gate.num_result_qubits
    total_qubits = num_input + num_result
    input_val = 0
    for i, bit in enumerate(x_bits):
        input_val += int(bit) * 2 ** i
    full_idx = input_val
    psi = np.zeros(2 ** total_qubits, dtype=complex)
    psi[full_idx] = 1.0
    op = Operator(gate)
    result_psi = op @ psi
    result_probs = {}
    for idx in range(2 ** total_qubits):
        prob = abs(result_psi[idx]) ** 2
        if prob < 1e-12:
            continue
        result_val = idx >> num_input
        result_probs[result_val] = result_probs.get(result_val, 0) + prob
    return result_probs

def test_qsc_r1_inverse_gate_changes_object_s4_1():
    """[AIC-COLLAPSED] Verify that .inverse() produces a different gate for
    a non-self-inverse QuadraticFormGate with asymmetric parameters."""
    quadratic = [[1.0, 2.0], [0.0, 3.0]]
    linear = [1.5, -0.5]
    offset = 0.7
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    inv_gate = gate.inverse()
    op = Operator(gate)
    op_inv = Operator(inv_gate)
    product = op.data @ op_inv.data
    d = product.shape[0]
    identity = np.eye(d, dtype=complex)
    phase = product[0, 0]
    if abs(phase) < 1e-10:
        for i in range(d):
            if abs(product[i, i]) > 1e-10:
                phase = product[i, i]
                break
    normalized = product / phase
    np.testing.assert_allclose(normalized, identity, atol=1e-10, rtol=1e-08)

def test_qsc_r1_inverse_unitary_action_s4_2():
    """[AIC-COLLAPSED] Verify inverse gate undoes the forward gate action."""
    quadratic = [[2.0, 1.0], [0.5, 1.0]]
    linear = [1.0, 2.0]
    offset = 1.0
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    inv_gate = gate.inverse()
    num_input = gate.num_input_qubits
    num_result = gate.num_result_qubits
    total = num_input + num_result
    psi = np.zeros(2 ** total, dtype=complex)
    psi[2] = 1.0
    op = Operator(gate)
    op_inv = Operator(inv_gate)
    result = op_inv.data @ (op.data @ psi)
    np.testing.assert_allclose(result, psi, atol=1e-10, rtol=1e-08)

def test_qsc_r1_quadratic_form_gate_required_result_qubits_all_positive_s4_3():
    """[TDS-UNEXERCISED-KEYS] Test required_result_qubits with all positive values."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, 2.0]
    offset = 1.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 5

def test_qsc_r1_quadratic_form_gate_required_result_qubits_mixed_s4_4():
    """[TDS-UNEXERCISED-KEYS] Test required_result_qubits with mixed signs."""
    quadratic = [[-2.0, 3.0], [1.0, -1.0]]
    linear = [2.0, -3.0]
    offset = 0.5
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 4

def test_qsc_r1_quadratic_form_gate_required_result_qubits_zero_s4_5():
    """[TDS-UNEXERCISED-KEYS] Test required_result_qubits with all zeros."""
    quadratic = [[0.0, 0.0], [0.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 1

def test_qsc_r1_quadratic_form_gate_validate_parameter_int_s4_6():
    """[TDS-UNEXERCISED-KEYS] Test validate_parameter with integer."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter(5)
    assert result == 5

def test_qsc_r1_quadratic_form_gate_validate_parameter_float_s4_7():
    """[TDS-UNEXERCISED-KEYS] Test validate_parameter with float."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter(3.14)
    assert abs(result - 3.14) < 1e-10

def test_qsc_r1_quadratic_form_gate_validate_parameter_numpy_int_s4_8():
    """[TDS-UNEXERCISED-KEYS] Test validate_parameter with numpy integer."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter(np.int64(7))
    assert result == 7

def test_qsc_r1_quadratic_form_gate_validate_parameter_numpy_float_s4_9():
    """[TDS-UNEXERCISED-KEYS] Test validate_parameter with numpy float."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter(np.float64(2.5))
    assert abs(result - 2.5) < 1e-10

def test_qsc_r1_quadratic_form_gate_validate_parameter_parameter_expression_s4_10():
    """[TDS-UNEXERCISED-KEYS] Test validate_parameter with ParameterExpression."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    p = Parameter('theta')
    result = gate.validate_parameter(p)
    assert result is p

def test_qsc_r1_quadratic_form_gate_validate_parameter_flat_list_s4_11():
    """[TDS-UNEXERCISED-KEYS] Test validate_parameter with flat list of valid types."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter([1, 2.5, np.float64(3.0)])
    assert result == [1, 2.5, np.float64(3.0)]

def test_qsc_r1_quadratic_form_gate_validate_parameter_nested_list_s4_12():
    """[TDS-UNEXERCISED-KEYS] Test validate_parameter with nested list of valid types."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter([[1, 2], [3.0, 4.5]])
    assert result == [[1, 2], [3.0, 4.5]]

def test_qsc_r1_quadratic_form_gate_validate_parameter_invalid_nested_s4_13():
    """[TDS-UNEXERCISED-KEYS] Test validate_parameter raises on invalid nested list."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_qsc_r1_quadratic_form_gate_validate_parameter_invalid_type_s4_14():
    """[TDS-UNEXERCISED-KEYS] Test validate_parameter raises on completely invalid type."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    with pytest.raises(Exception):
        gate.validate_parameter({'key': 'value'})

def test_qsc_r1_quadratic_form_gate_define_execution_s4_15():
    """[TDS-UNEXERCISED-KEYS] Test that _define produces a valid circuit definition."""
    quadratic = [[1.0, 0.5], [0.5, 1.0]]
    linear = [1.0, 0.5]
    offset = 0.5
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_input_qubits + gate.num_result_qubits
    op_gate = Operator(gate)
    op_defn = Operator(defn)
    np.testing.assert_allclose(op_gate.data, op_defn.data, atol=1e-10, rtol=1e-08)

def test_qsc_r1_quadratic_form_gate_attributes_s4_16():
    """[TDS-UNEXERCISED-KEYS] Test all stored attributes of QuadraticFormGate."""
    quadratic = [[2.0, 1.0], [0.0, 3.0]]
    linear = [1.0, 2.0]
    offset = 0.5
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 4
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset
    assert gate.name == 'QuadraticForm'
    assert gate.num_qubits == 6

def test_qsc_r1_quadratic_form_gate_auto_result_qubits_s4_17():
    """[TDS-UNEXERCISED-KEYS] Test auto-computation of num_result_qubits."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0, 1.0]
    offset = 1.0
    gate = QuadraticFormGate(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=offset)
    expected_n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert gate.num_result_qubits == expected_n

def test_qsc_r1_quadratic_form_mismatched_sizes_raises_s4_18():
    """Test that mismatched quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(num_result_qubits=3, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r1_quadratic_form_gate_mismatched_sizes_raises_s4_19():
    """Test that mismatched quadratic/linear sizes raise ValueError for gate."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r1_quadratic_form_parameterized_raises_without_num_result_s4_20():
    """Test that parameterized form without num_result_qubits raises ValueError."""
    p = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(num_result_qubits=None, quadratic=[[p, 0.0], [0.0, 1.0]], linear=[1.0, 0.0])

def test_qsc_r1_quadratic_form_zero_input_s4_21():
    """Test QuadraticFormGate with zero quadratic and linear (only offset)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=None, offset=2.0)
    assert gate.num_input_qubits == 1
    total = gate.num_input_qubits + gate.num_result_qubits
    psi = np.zeros(2 ** total, dtype=complex)
    psi[0] = 1.0
    op = Operator(gate)
    result = op.data @ psi
    probs = np.abs(result) ** 2
    max_idx = np.argmax(probs)
    assert probs[max_idx] > 0.99
    result_val = max_idx >> gate.num_input_qubits
    assert result_val == 2

def test_qsc_r1_quadratic_form_gate_unitarity_s4_22():
    """Test that QuadraticFormGate produces a unitary operator."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, 2.0]
    offset = 1.0
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    op = Operator(gate)
    d = op.data.shape[0]
    product = op.data @ op.data.conj().T
    np.testing.assert_allclose(product, np.eye(d), atol=1e-10, rtol=1e-08)

def test_qsc_r1_quadratic_form_gate_definition_matches_operator_s4_23():
    """Test that the definition circuit matches the gate's operator exactly."""
    quadratic = [[2.0, 1.0], [0.0, 3.0]]
    linear = [1.0, 0.5]
    offset = 0.5
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    defn = gate.definition
    op_gate = Operator(gate)
    op_defn = Operator(defn)
    np.testing.assert_allclose(op_gate.data, op_defn.data, atol=1e-10, rtol=1e-08)

def test_qsc_r1_quadratic_form_gate_label_s4_24():
    """Test that label parameter is stored correctly."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0, label='my_quadratic_form')
    assert gate.label == 'my_quadratic_form'

def test_qsc_r1_quadratic_form_gate_default_label_s4_25():
    """Test default label."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    assert gate.label == 'Q(x)'

def test_qsc_r1_quadratic_form_required_result_qubits_static_method_s4_26():
    """Test QuadraticForm.required_result_qubits delegates to gate."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, 2.0]
    offset = 1.0
    n_form = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    n_gate = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n_form == n_gate

def test_qsc_r1_quadratic_form_gate_superposition_input_s4_27():
    """Test gate action on superposition input state [I1]."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    num_input = gate.num_input_qubits
    num_result = gate.num_result_qubits
    total = num_input + num_result
    psi = np.zeros(2 ** total, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = 1.0 / np.sqrt(2)
    op = Operator(gate)
    result = op.data @ psi
    expected = np.zeros(2 ** total, dtype=complex)
    expected[0] = 1.0 / np.sqrt(2)
    expected[11] = 1.0 / np.sqrt(2)
    np.testing.assert_allclose(result, expected, atol=1e-10, rtol=1e-08)

def test_qsc_r1_quadratic_form_gate_complex_phase_statevector_s4_28():
    """[I1] Test gate on complex-phase statevector input."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    num_input = gate.num_input_qubits
    num_result = gate.num_result_qubits
    total = num_input + num_result
    psi = np.zeros(2 ** total, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    op = Operator(gate)
    result = op.data @ psi
    expected = np.zeros(2 ** total, dtype=complex)
    expected[0] = 1.0 / np.sqrt(2)
    expected[11] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    np.testing.assert_allclose(result, expected, atol=1e-10, rtol=1e-08)

def test_qsc_r1_quadratic_form_gate_inverse_on_superposition_s4_29():
    """[O3] Test inverse gate recovers original superposition state."""
    quadratic = [[2.0, 1.0], [0.5, 1.5]]
    linear = [1.0, 0.5]
    offset = 0.5
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    inv_gate = gate.inverse()
    total = gate.num_input_qubits + gate.num_result_qubits
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2 ** total) + 1j * rng.normal(size=2 ** total)
    psi /= np.linalg.norm(psi)
    op = Operator(gate)
    op_inv = Operator(inv_gate)
    recovered = op_inv.data @ (op.data @ psi)
    np.testing.assert_allclose(recovered, psi, atol=1e-10, rtol=1e-08)

def test_qsc_r1_quadratic_form_gate_required_result_qubits_edge_cases_s4_30():
    """Test required_result_qubits with edge case values."""
    assert QuadraticFormGate.required_result_qubits([[1.0]], [1.0], 0.0) >= 1
    n = QuadraticFormGate.required_result_qubits([[100.0]], [0.0], 0.0)
    assert n == 8
    n = QuadraticFormGate.required_result_qubits([[-100.0]], [0.0], 0.0)
    assert n == 8

def test_qsc_r1_quadratic_form_gate_required_result_qubits_exact_boundary_s4_31():
    """Test required_result_qubits at exact power-of-2 boundaries."""
    n = QuadraticFormGate.required_result_qubits([[7.0]], [], 0.0)
    assert n == 4
    n = QuadraticFormGate.required_result_qubits([[8.0]], [], 0.0)
    assert n == 5
    n = QuadraticFormGate.required_result_qubits([[1.0]], [], 0.0)
    assert n == 2

def test_qsc_r1_quadratic_form_gate_definition_qubit_count_s4_32():
    """Test that definition has correct qubit count."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0, 2.0], offset=1.0)
    defn = gate.definition
    assert defn.num_qubits == gate.num_input_qubits + gate.num_result_qubits

def test_qsc_r1_quadratic_form_gate_validate_parameter_numpy_array_s4_33():
    """Test validate_parameter with numpy array."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    arr = np.array([1.0, 2.0, 3.0])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_r1_quadratic_form_gate_validate_parameter_2d_numpy_s4_34():
    """Test validate_parameter with 2D numpy array (nested path)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_r1_quadratic_form_gate_validate_parameter_list_with_invalid_element_s4_35():
    """Test validate_parameter with list containing invalid element type."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 2], ['invalid', 4]])

def test_qsc_r1_quadratic_form_gate_superposition_entangled_s4_36():
    """[I1] Test gate on entangled 2-qubit input state."""
    quadratic = [[1.0, 1.0], [1.0, 1.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    num_input = gate.num_input_qubits
    num_result = gate.num_result_qubits
    total = num_input + num_result
    psi = np.zeros(2 ** total, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = 1.0 / np.sqrt(2)
    op = Operator(gate)
    result = op.data @ psi
    expected = np.zeros(2 ** total, dtype=complex)
    expected[0] = 1.0 / np.sqrt(2)
    expected[19] = 1.0 / np.sqrt(2)
    np.testing.assert_allclose(result, expected, atol=1e-10, rtol=1e-08)

def test_qsc_r1_quadratic_form_gate_preserves_norm_s4_37():
    """Test that the gate preserves the norm of any input state."""
    quadratic = [[2.0, 1.0], [0.5, 3.0]]
    linear = [1.0, 2.0]
    offset = 0.5
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    total = gate.num_input_qubits + gate.num_result_qubits
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2 ** total) + 1j * rng.normal(size=2 ** total)
    psi /= np.linalg.norm(psi)
    op = Operator(gate)
    result = op.data @ psi
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, atol=1e-10)

def test_qsc_r1_quadratic_form_gate_circuit_append_s4_38():
    """Test that the gate can be appended to a QuantumCircuit."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0, 0.0], offset=0.0)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    assert qc.num_qubits == gate.num_qubits
    assert len(qc.data) == 1
    assert qc.data[0].operation is gate

def test_qsc_r1_quadratic_form_gate_inverse_definition_s4_39():
    """[AIC-COLLAPSED] Test that inverse gate's definition is the inverse circuit."""
    quadratic = [[1.0, 2.0], [3.0, 1.0]]
    linear = [1.0, 2.0]
    offset = 1.0
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=quadratic, linear=linear, offset=offset)
    inv_gate = gate.inverse()
    op = Operator(gate)
    op_inv = Operator(inv_gate)
    d = op.data.shape[0]
    product = op.data @ op_inv.data
    np.testing.assert_allclose(product, np.eye(d), atol=1e-10, rtol=1e-08)
    product2 = op_inv.data @ op.data
    np.testing.assert_allclose(product2, np.eye(d), atol=1e-10, rtol=1e-08)

def test_qsc_r1_quadratic_form_gate_required_result_qubits_single_positive_s4_40():
    """Test required_result_qubits with single positive value at boundary."""
    n = QuadraticFormGate.required_result_qubits([[0.0]], [1.0], 0.0)
    assert n == 2
    n = QuadraticFormGate.required_result_qubits([[0.0]], [3.0], 0.0)
    assert n == 3
    n = QuadraticFormGate.required_result_qubits([[0.0]], [15.0], 0.0)
    assert n == 5

# === Segment 5 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _compute_form_value_s5(quadratic, linear, offset, x):
    """Compute Q(x) = x^T Q x + l^T x + offset for binary vector x."""
    n = len(x)
    val = float(offset)
    for j in range(n):
        if linear is not None and j < len(linear):
            val += linear[j] * x[j]
        if quadratic is not None and j < len(quadratic):
            val += quadratic[j][j] * x[j] * x[j]
            for k in range(j + 1, n):
                if k < len(quadratic) and k < len(quadratic[j]):
                    val += (quadratic[j][k] + quadratic[k][j]) * x[j] * x[k]
    return val

def _apply_quadratic_form_gate_s5(gate, x_bits):
    """Apply QuadraticFormGate to computational basis state |x>|0...0> and return result probabilities."""
    num_input = gate.num_input_qubits
    num_result = gate.num_result_qubits
    total_qubits = num_input + num_result
    input_val = 0
    for i, bit in enumerate(x_bits):
        input_val += int(bit) * 2 ** i
    full_idx = input_val
    psi = np.zeros(2 ** total_qubits, dtype=complex)
    psi[full_idx] = 1.0
    op = Operator(gate)
    result_psi = op.data @ psi
    result_probs = {}
    for idx in range(2 ** total_qubits):
        prob = abs(result_psi[idx]) ** 2
        if prob < 1e-12:
            continue
        result_val = idx >> num_input
        result_probs[result_val] = result_probs.get(result_val, 0) + prob
    return result_probs

def test_qsc_r1_large_coefficients_exact_s5_1():
    """Test with larger integer coefficients for exact verification."""
    quadratic = [[3.0, 2.0], [2.0, 1.0]]
    linear = [1.0, 2.0]
    offset = 1.0
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=quadratic, linear=linear, offset=offset)
    x = [1, 1]
    expected_val = _compute_form_value_s5(quadratic, linear, offset, x)
    assert expected_val == 12.0
    probs = _apply_quadratic_form_gate_s5(gate, x)
    max_result = max(probs, key=probs.get)
    assert probs[max_result] > 0.99
    assert max_result == 12 % 32

def test_qsc_r1_quadratic_form_gate_required_result_qubits_all_negative_s5_2():
    """Test required_result_qubits with all negative values."""
    quadratic = [[-1.0, -2.0], [-3.0, -4.0]]
    linear = [-1.0, -2.0]
    offset = -1.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 5

def test_qsc_r1_quadratic_form_circuit_construction_s5_3():
    """Test QuadraticForm circuit construction with basic parameters."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0, 0.0], offset=0.0)
    assert qf.num_qubits == 5
    op = Operator(qf)
    assert op.dim == (32, 32)
    product = op.data @ op.data.conj().T
    np.testing.assert_allclose(product, np.eye(32), atol=1e-10, rtol=1e-08)

# === Segment 6 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _quad_form_value(quadratic, linear, offset, x):
    """Compute quadratic form value for binary vector x."""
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

def test_qsc_r2_parameter_in_quadratic_raises_s6_1():
    """Line 116-124: ParameterExpression in quadratic raises ValueError when num_result_qubits is None."""
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[p, 0], [0, 1]], linear=[1, 2], offset=0)

def test_qsc_r2_parameter_in_linear_raises_s6_2():
    """Line 118: ParameterExpression in linear raises ValueError."""
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[p, 2], offset=0)

def test_qsc_r2_parameter_in_offset_raises_s6_3():
    """Line 119: ParameterExpression in offset raises ValueError."""
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=p)

def test_qsc_r2_parameter_with_explicit_result_qubits_ok_s6_4():
    """When num_result_qubits is specified, parameters are allowed (no error)."""
    p = Parameter('p')
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[p, 0], [0, 1]], linear=[1, 2], offset=0)
    assert qf.num_qubits == 2 + 3

def test_qsc_r2_quadraticformgate_validate_parameter_int_s6_5():
    """validate_parameter accepts plain int."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    result = gate.validate_parameter(42)
    assert result == 42

def test_qsc_r2_quadraticformgate_validate_parameter_float_s6_6():
    """validate_parameter accepts float."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    result = gate.validate_parameter(3.14)
    assert result == pytest.approx(3.14)

def test_qsc_r2_quadraticformgate_validate_parameter_numpy_int_s6_7():
    """validate_parameter accepts np.integer."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    result = gate.validate_parameter(np.int64(7))
    assert result == 7

def test_qsc_r2_quadraticformgate_validate_parameter_numpy_float_s6_8():
    """validate_parameter accepts np.floating."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    result = gate.validate_parameter(np.float64(2.5))
    assert result == pytest.approx(2.5)

def test_qsc_r2_quadraticformgate_validate_parameter_flat_list_of_ints_s6_9():
    """validate_parameter accepts flat list of valid types (first branch of Sequence check)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    result = gate.validate_parameter([1, 2, 3])
    assert result == [1, 2, 3]

def test_qsc_r2_quadraticformgate_validate_parameter_nested_list_of_ints_s6_10():
    """validate_parameter accepts nested list of valid types (second branch)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    result = gate.validate_parameter([[1, 2], [3, 4]])
    assert result == [[1, 2], [3, 4]]

def test_qsc_r2_quadraticformgate_validate_parameter_nested_list_with_bad_element_s6_11():
    """validate_parameter raises CircuitError for nested list with invalid element."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_qsc_r2_quadraticformgate_validate_parameter_invalid_type_s6_12():
    """validate_parameter falls through to super() for truly invalid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    with pytest.raises(CircuitError):
        gate.validate_parameter({'key': 'value'})

def test_qsc_r2_quadraticformgate_define_executes_s6_13():
    """QuadraticFormGate._define produces a valid definition circuit."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=1)
    gate._define()
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_qsc_r2_quadraticformgate_define_unitary_action_s6_14():
    """Verify QuadraticFormGate unitary action matches expected quadratic form values."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 2 ** 3
    psi_000 = np.zeros(dim, dtype=complex)
    psi_000[0] = 1.0
    out_000 = mat @ psi_000
    assert abs(abs(out_000[0]) - 1.0) < 1e-10
    psi_100 = np.zeros(dim, dtype=complex)
    psi_100[1] = 1.0
    out_100 = mat @ psi_100
    assert abs(abs(out_100[3]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_required_result_qubits_all_negative_s6_15():
    """required_result_qubits with all negative coefficients."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[-2, 0], [0, -3]], linear=[-1, -1], offset=-1)
    assert n == 4

def test_qsc_r2_quadraticformgate_required_result_qubits_mixed_s6_16():
    """required_result_qubits with mixed positive and negative coefficients."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[-1, 0], [0, 2]], linear=[3, -2], offset=1)
    assert n == 4

def test_qsc_r2_quadraticformgate_required_result_qubits_zero_s6_17():
    """required_result_qubits with all zeros."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    assert n == 1

def test_qsc_r2_quadraticform_mismatching_sizes_raises_s6_18():
    """QuadraticForm raises ValueError for mismatching quadratic/linear sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r2_quadraticformgate_mismatching_sizes_raises_s6_19():
    """QuadraticFormGate raises ValueError for mismatching quadratic/linear sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r2_quadraticformgate_define_with_offset_s6_20():
    """QuadraticFormGate._define with nonzero offset produces correct action."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[0], offset=3)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 8
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0
    out = mat @ psi
    assert abs(abs(out[6]) - 1.0) < 1e-10
    psi2 = np.zeros(dim, dtype=complex)
    psi2[1] = 1.0
    out2 = mat @ psi2
    assert abs(abs(out2[7]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_linear_only_s6_21():
    """QuadraticFormGate with only linear terms."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[2], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 8
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0
    out = mat @ psi
    assert abs(abs(out[0]) - 1.0) < 1e-10
    psi2 = np.zeros(dim, dtype=complex)
    psi2[1] = 1.0
    out2 = mat @ psi2
    assert abs(abs(out2[5]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_symmetric_offdiag_s6_22():
    """QuadraticFormGate with symmetric off-diagonal: value = q[j][k] + q[k][j]."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 2], [3, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 32
    psi = np.zeros(dim, dtype=complex)
    psi[3] = 1.0
    out = mat @ psi
    assert abs(abs(out[23]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_diagonal_s6_23():
    """QuadraticFormGate with diagonal quadratic terms."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 2]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 16
    psi = np.zeros(dim, dtype=complex)
    psi[3] = 1.0
    out = mat @ psi
    assert abs(abs(out[15]) - 1.0) < 1e-10
    psi2 = np.zeros(dim, dtype=complex)
    psi2[2] = 1.0
    out2 = mat @ psi2
    assert abs(abs(out2[10]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_zero_offset_s6_24():
    """QuadraticFormGate with offset=0 skips offset gates."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 8
    psi = np.zeros(dim, dtype=complex)
    psi[1] = 1.0
    out = mat @ psi
    assert abs(abs(out[3]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_zero_linear_value_s6_25():
    """QuadraticFormGate where linear[j] + quadratic[j][j] = 0 skips CP gates."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[-1]], linear=[1], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 8
    psi = np.zeros(dim, dtype=complex)
    psi[1] = 1.0
    out = mat @ psi
    assert abs(abs(out[1]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_zero_offdiag_s6_26():
    """QuadraticFormGate where off-diagonal sum = 0 skips MCP gates."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [-1, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 16
    psi = np.zeros(dim, dtype=complex)
    psi[3] = 1.0
    out = mat @ psi
    assert abs(abs(out[3]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_all_zero_s6_27():
    """QuadraticFormGate with all zeros produces identity on result."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 16
    for idx in range(dim):
        psi = np.zeros(dim, dtype=complex)
        psi[idx] = 1.0
        out = mat @ psi
        assert abs(abs(out[idx]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_unitarity_s6_28():
    """QuadraticFormGate definition is unitary."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = mat.shape[0]
    product = mat.conj().T @ mat
    np.testing.assert_allclose(product, np.eye(dim), rtol=1e-10, atol=1e-12)

def test_qsc_r2_quadraticformgate_required_result_qubits_single_s6_29():
    """required_result_qubits with single element."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[5]], linear=[0], offset=0)
    assert n == 4

def test_qsc_r2_quadraticformgate_required_result_qubits_negative_only_s6_30():
    """required_result_qubits with only negative values."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[-4]], linear=[0], offset=0)
    assert n == 3

def test_qsc_r2_quadraticformgate_required_result_qubits_power_of_two_s6_31():
    """required_result_qubits where max is exactly a power of 2."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[4]], linear=[0], offset=0)
    assert n == 4

def test_qsc_r2_quadraticformgate_required_result_qubits_exact_power_s6_32():
    """required_result_qubits where max+1 is exactly a power of 2."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[3]], linear=[0], offset=0)
    assert n == 3

def test_qsc_r2_quadraticformgate_define_superset_state_s6_33():
    """QuadraticFormGate acts correctly on superposition input states."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[1], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 8
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0 / math.sqrt(2)
    psi[1] = 1.0 / math.sqrt(2)
    out = mat @ psi
    expected = np.zeros(dim, dtype=complex)
    expected[0] = 1.0 / math.sqrt(2)
    expected[3] = 1.0 / math.sqrt(2)
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_quadraticformgate_define_preserves_norm_s6_34():
    """QuadraticFormGate preserves state norm."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[2, 1], [3, 4]], linear=[1, 2], offset=1)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    rng = np.random.default_rng(42)
    dim = mat.shape[0]
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    out = mat @ psi
    assert abs(np.linalg.norm(out) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_inverse_consistency_s6_35():
    """Applying QFT then inverse QFT on result qubits gives identity (round-trip)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = mat.shape[0]
    np.testing.assert_allclose(mat, np.eye(dim), rtol=1e-10, atol=1e-12)

def test_qsc_r2_quadraticformgate_num_qubits_property_s6_36():
    """QuadraticFormGate has correct num_qubits."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    assert gate.num_qubits == 2 + 3
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3

def test_qsc_r2_quadraticformgate_auto_num_result_qubits_s6_37():
    """QuadraticFormGate auto-computes num_result_qubits when None."""
    gate = QuadraticFormGate(num_result_qubits=None, quadratic=[[1]], linear=[0], offset=0)
    assert gate.num_result_qubits == 2

def test_qsc_r2_quadraticformgate_stores_parameters_s6_38():
    """QuadraticFormGate stores quadratic, linear, offset correctly."""
    q = [[1, 2], [3, 4]]
    l = [5, 6]
    o = 7
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=o)
    assert gate.quadratic == q
    assert gate.linear == l
    assert gate.offset == o

def test_qsc_r2_quadraticformgate_default_parameters_s6_39():
    """QuadraticFormGate with None parameters defaults correctly."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=None)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_r2_quadraticformgate_define_large_offset_s6_40():
    """QuadraticFormGate with large offset value."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[0]], linear=[0], offset=15)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 32
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0
    out = mat @ psi
    assert abs(abs(out[30]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_negative_coefficients_s6_41():
    """QuadraticFormGate with negative coefficients (modular arithmetic)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[-1]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 8
    psi = np.zeros(dim, dtype=complex)
    psi[1] = 1.0
    out = mat @ psi
    assert abs(abs(out[7]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_float_coefficients_s6_42():
    """QuadraticFormGate with float coefficients."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0.5]], linear=[0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = mat.shape[0]
    product = mat.conj().T @ mat
    np.testing.assert_allclose(product, np.eye(dim), rtol=1e-10, atol=1e-12)

def test_qsc_r2_quadraticformgate_define_np_array_input_s6_43():
    """QuadraticFormGate accepts numpy array for quadratic and linear."""
    q = np.array([[1, 0], [0, 1]])
    l = np.array([1, 2])
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=q, linear=l, offset=0)
    gate._define()
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits

def test_qsc_r2_quadraticformgate_validate_parameter_numpy_array_s6_44():
    """validate_parameter accepts numpy array of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    arr = np.array([1, 2, 3])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_r2_quadraticformgate_validate_parameter_numpy_2d_s6_45():
    """validate_parameter accepts 2D numpy array of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0])
    arr = np.array([[1, 2], [3, 4]])
    result = gate.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_r2_quadraticformgate_define_mcp_zero_value_s6_46():
    """QuadraticFormGate skips MCP when off-diagonal sum is zero."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 2], [-2, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 16
    for idx in range(dim):
        psi = np.zeros(dim, dtype=complex)
        psi[idx] = 1.0
        out = mat @ psi
        assert abs(abs(out[idx]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_define_cp_zero_value_s6_47():
    """QuadraticFormGate skips CP when linear[j] + quadratic[j][j] = 0."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[-2]], linear=[2], offset=0)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 8
    for idx in range(dim):
        psi = np.zeros(dim, dtype=complex)
        psi[idx] = 1.0
        out = mat @ psi
        assert abs(abs(out[idx]) - 1.0) < 1e-10

def test_qsc_r2_quadraticformgate_label_s6_48():
    """QuadraticFormGate has correct label."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0, label='my_gate')
    assert gate.label == 'my_gate'

def test_qsc_r2_quadraticformgate_default_label_s6_49():
    """QuadraticFormGate default label is 'Q(x)'."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    assert gate.label == 'Q(x)'

def test_qsc_r2_quadraticformgate_name_s6_50():
    """QuadraticFormGate has correct name."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    assert gate.name == 'QuadraticForm'

def test_qsc_r2_quadraticformgate_define_no_params_s6_51():
    """QuadraticFormGate with all None/empty parameters."""
    gate = QuadraticFormGate(num_result_qubits=2)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = mat.shape[0]
    np.testing.assert_allclose(mat, np.eye(dim), rtol=1e-10, atol=1e-12)

def test_qsc_r2_quadraticformgate_required_result_qubits_consistency_s6_52():
    """QuadraticForm.required_result_qubits delegates to QuadraticFormGate."""
    q = [[1, 2], [3, 4]]
    l = [5, 6]
    o = 7
    n1 = QuadraticForm.required_result_qubits(q, l, o)
    n2 = QuadraticFormGate.required_result_qubits(q, l, o)
    assert n1 == n2

# === Segment 7 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def _quad_form_value_s7(quadratic, linear, offset, x):
    """Compute quadratic form value for binary vector x."""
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

def test_qsc_r2_quadraticformgate_required_result_qubits_all_positive_s7_1():
    """required_result_qubits with all positive coefficients."""
    n = QuadraticFormGate.required_result_qubits(quadratic=[[2, 0], [0, 3]], linear=[1, 1], offset=1)
    assert n == 5

def test_qsc_r2_quadraticformgate_define_empty_quadratic_s7_2():
    """QuadraticFormGate with empty quadratic list raises ValueError due to size mismatch."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[1], offset=0)

def test_qsc_r2_quadraticformgate_define_empty_linear_s7_3():
    """QuadraticFormGate with empty linear list raises ValueError due to size mismatch."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[], offset=0)

def test_qsc_r2_quadraticformgate_define_2qubit_full_s7_4():
    """Full 2-input, 4-result QuadraticFormGate with known values."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 1], [1, 3]], linear=[1, 2], offset=1)
    gate._define()
    defn = gate.definition
    op = Operator(defn)
    mat = np.array(op.data)
    dim = 64
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0
    out = mat @ psi
    np.testing.assert_allclose(abs(out[4]), 1.0, rtol=1e-10, atol=1e-10)
    psi2 = np.zeros(dim, dtype=complex)
    psi2[1] = 1.0
    out2 = mat @ psi2
    nonzero = np.where(np.abs(out2) > 0.5)[0]
    assert len(nonzero) == 1
    idx = nonzero[0]
    result_val = idx >> 2
    assert result_val == 3
    psi3 = np.zeros(dim, dtype=complex)
    psi3[2] = 1.0
    out3 = mat @ psi3
    nonzero3 = np.where(np.abs(out3) > 0.5)[0]
    assert len(nonzero3) == 1
    idx3 = nonzero3[0]
    result_val3 = idx3 >> 2
    assert result_val3 == 6
    psi4 = np.zeros(dim, dtype=complex)
    psi4[3] = 1.0
    out4 = mat @ psi4
    nonzero4 = np.where(np.abs(out4) > 0.5)[0]
    assert len(nonzero4) == 1
    idx4 = nonzero4[0]
    result_val4 = idx4 >> 2
    assert result_val4 == 10
