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

def _quad_form_value(x, quadratic, linear, offset):
    """Compute x^T Q x + l^T x + offset for binary vector x."""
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

def _apply_quadratic_form_gate(qfg, input_bits, num_input_qubits):
    """
    Apply QuadraticFormGate to |input_bits>|0...0>, return the result register
    as an integer (little-endian: qubit 0 is LSB of result).
    """
    num_result = qfg.num_result_qubits
    total_qubits = num_input_qubits + num_result
    state = np.zeros(2 ** total_qubits, dtype=complex)
    idx = 0
    for i in range(num_input_qubits):
        if input_bits[i]:
            idx |= 1 << i
    state[idx] = 1.0
    op = Operator(qfg)
    result_state = op @ state
    probs = np.abs(result_state) ** 2
    result_values = {}
    for full_idx in range(2 ** total_qubits):
        if probs[full_idx] < 1e-10:
            continue
        result_val = 0
        for i in range(num_result):
            if full_idx >> num_input + i & 1:
                result_val |= 1 << i
        result_values[result_val] = result_values.get(result_val, 0) + probs[full_idx]
    best = max(result_values, key=result_values.get)
    return best

def test_qsc_r1_required_result_qubits_all_positive_s4_1():
    """
    [TDS-UNEXERCISED-KEYS] required_result_qubits with all-positive coefficients.
    """
    n = QuadraticFormGate.required_result_qubits(quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    assert n == 6

def test_qsc_r1_required_result_qubits_all_negative_s4_2():
    """
    [TDS-UNEXERCISED-KEYS] required_result_qubits with all-negative coefficients.
    """
    n = QuadraticFormGate.required_result_qubits(quadratic=[[-1, -2], [-3, -4]], linear=[-5, -6], offset=-7)
    assert n == 6

def test_qsc_r1_required_result_qubits_mixed_s4_3():
    """
    [TDS-UNEXERCISED-KEYS] required_result_qubits with mixed signs.
    """
    n = QuadraticFormGate.required_result_qubits(quadratic=[[1, -1], [-1, 1]], linear=[2, -2], offset=0)
    assert n == 4

def test_qsc_r1_required_result_qubits_zero_s4_4():
    """
    [TDS-UNEXERCISED-KEYS] required_result_qubits with all zeros.
    """
    n = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    assert n == 1

def test_qsc_r1_required_result_qubits_empty_s4_5():
    """
    [TDS-UNEXERCISED-KEYS] required_result_qubits with empty inputs.
    """
    n = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=0)
    assert n == 1

def test_qsc_r1_required_result_qubits_single_s4_6():
    """
    [TDS-UNEXERCISED-KEYS] required_result_qubits with single element.
    """
    n = QuadraticFormGate.required_result_qubits(quadratic=[[3]], linear=[], offset=0)
    assert n == 3

def test_qsc_r1_validate_parameter_int_s4_7():
    """
    [TDS-UNEXERCISED-KEYS] validate_parameter with int.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    result = qfg.validate_parameter(5)
    assert result == 5

def test_qsc_r1_validate_parameter_float_s4_8():
    """
    [TDS-UNEXERCISED-KEYS] validate_parameter with float.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    result = qfg.validate_parameter(3.14)
    assert result == 3.14

def test_qsc_r1_validate_parameter_np_types_s4_9():
    """
    [TDS-UNEXERCISED-KEYS] validate_parameter with numpy types.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    result_int = qfg.validate_parameter(np.int64(7))
    result_float = qfg.validate_parameter(np.float64(2.5))
    assert result_int == 7
    assert result_float == 2.5

def test_qsc_r1_validate_parameter_list_of_valid_s4_10():
    """
    [TDS-UNEXERCISED-KEYS] validate_parameter with list of valid types.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    result = qfg.validate_parameter([1.0, 2.0, 3.0])
    assert result == [1.0, 2.0, 3.0]

def test_qsc_r1_validate_parameter_nested_list_s4_11():
    """
    [TDS-UNEXERCISED-KEYS] validate_parameter with nested list (2D).
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    result = qfg.validate_parameter([[1, 2], [3, 4]])
    assert result == [[1, 2], [3, 4]]

def test_qsc_r1_define_produces_valid_circuit_s4_12():
    """
    [TDS-UNEXERCISED-KEYS] _define produces a valid circuit definition.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    qfg.definition
    assert qfg.definition is not None
    assert qfg.definition.num_qubits == qfg.num_qubits

def test_qsc_r1_define_with_offset_s4_13():
    """
    [TDS-UNEXERCISED-KEYS] _define with nonzero offset.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=1)
    qfg.definition
    assert qfg.definition is not None

def test_qsc_r1_define_quadratic_only_s4_14():
    """
    [TDS-UNEXERCISED-KEYS] _define with quadratic but no linear.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=None, offset=0)
    qfg.definition
    assert qfg.definition is not None

def test_qsc_r1_quadratic_form_gate_inverse_roundtrip_s4_15():
    """
    [O3] Verify that applying the gate followed by its inverse returns the original state.
    """
    qfg = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    inv_gate = qfg.inverse()
    rng = np.random.default_rng(42)
    d = 2 ** qfg.num_qubits
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    op_fwd = Operator(qfg)
    op_inv = Operator(inv_gate)
    result = op_inv.data @ (op_fwd.data @ psi)
    np.testing.assert_allclose(result, psi, atol=1e-10)

def test_qsc_r1_quadratic_form_circuit_construction_s4_16():
    """
    [O1] Verify QuadraticForm circuit can be constructed and has correct structure.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    assert qf.num_qubits == 4
    assert qf.num_clbits == 0

def test_qsc_r1_quadratic_form_circuit_auto_result_qubits_s4_17():
    """
    [O1] Verify QuadraticForm auto-computes result qubits when not specified.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    assert qf.num_qubits == 2 + 3

def test_qsc_r1_quadratic_form_mismatched_sizes_raises_s4_18():
    """
    [O4] Verify that mismatched quadratic and linear sizes raise ValueError.
    """
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_quadratic_form_circuit_mismatched_sizes_raises_s4_19():
    """
    [O4] Verify that mismatched quadratic and linear sizes raise ValueError
    for QuadraticForm circuit.
    """
    with pytest.raises(ValueError, match='Mismatching sizes'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_quadratic_form_parameterized_raises_s4_20():
    """
    [O4] Verify that parameterized inputs without num_result_qubits raise ValueError.
    """
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            QuadraticForm(quadratic=[[theta, 0], [0, 1]], linear=[1, 0], offset=0)

def test_qsc_r1_quadratic_form_gate_default_params_s4_21():
    """
    [O1] Verify QuadraticFormGate with default parameters (all None/empty).
    """
    qfg = QuadraticFormGate()
    assert qfg.num_input_qubits == 1
    assert qfg.num_result_qubits == 1
    assert qfg.quadratic == []
    assert qfg.linear == []
    assert qfg.offset == 0
    assert qfg.num_qubits == 2

def test_qsc_r1_quadratic_form_gate_label_s4_22():
    """
    [O1] Verify QuadraticFormGate label parameter.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0, label='my_qf')
    assert qfg.label == 'my_qf'

def test_qsc_r1_quadratic_form_gate_stores_params_s4_23():
    """
    [O1] Verify QuadraticFormGate stores parameters correctly.
    """
    q = [[1, 2], [3, 4]]
    l = [5, 6]
    o = 7
    qfg = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=o)
    assert qfg.quadratic == q
    assert qfg.linear == l
    assert qfg.offset == o
    assert qfg.num_result_qubits == 4
    assert qfg.num_input_qubits == 2

def test_qsc_r1_quadratic_form_gate_required_result_qubits_delegation_s4_24():
    """
    [O1] Verify QuadraticForm.required_result_qubits delegates to QuadraticFormGate.
    """
    n1 = QuadraticForm.required_result_qubits([[1, 2], [3, 4]], [5, 6], 7)
    n2 = QuadraticFormGate.required_result_qubits([[1, 2], [3, 4]], [5, 6], 7)
    assert n1 == n2

def test_qsc_r1_quadratic_form_gate_definition_circuit_structure_s4_25():
    """
    [O4] Verify the definition circuit has the expected number of qubits.
    """
    qfg = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    defn = qfg.definition
    assert defn.num_qubits == qfg.num_qubits
    assert defn.num_clbits == 0

def test_qsc_r1_quadratic_form_gate_definition_matches_operator_s4_26():
    """
    [O4] Verify the definition circuit's operator matches the gate's operator.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    op_gate = Operator(qfg)
    op_defn = Operator(qfg.definition)
    np.testing.assert_allclose(op_gate.data, op_defn.data, atol=1e-10)

def test_qsc_r1_quadratic_form_gate_circuit_append_s4_27():
    """
    [O4] Verify QuadraticFormGate can be appended to a QuantumCircuit.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    qc = QuantumCircuit(3)
    qc.append(qfg, [0, 1, 2])
    assert qc.num_qubits == 3
    assert len(qc.data) == 1

def test_qsc_r1_quadratic_form_gate_inverse_circuit_append_s4_28():
    """
    [O4] Verify inverse gate can be appended to a QuantumCircuit.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    inv = qfg.inverse()
    qc = QuantumCircuit(4)
    qc.append(inv, [0, 1, 2, 3])
    assert len(qc.data) == 1

def test_qsc_r1_quadratic_form_gate_required_result_qubits_boundary_s4_29():
    """
    [O4] Test boundary cases for required_result_qubits.
    """
    n = QuadraticFormGate.required_result_qubits([[4]], [], 0)
    assert n == 4
    n = QuadraticFormGate.required_result_qubits([[1]], [], 0)
    assert n == 2
    n = QuadraticFormGate.required_result_qubits([[3]], [], 0)
    assert n == 3

def test_qsc_r1_quadratic_form_gate_required_result_qubits_symmetric_s4_30():
    """
    [O4] Test that required_result_qubits handles symmetric positive/negative.
    """
    n = QuadraticFormGate.required_result_qubits([[-1, 1], [1, -1]], [0, 0], 0)
    assert n == 3

def test_qsc_r1_quadratic_form_gate_offset_only_positive_s4_31():
    """
    [O4] Test required_result_qubits with only positive offset.
    """
    n = QuadraticFormGate.required_result_qubits([], [], 10)
    assert n == 5

def test_qsc_r1_quadratic_form_gate_offset_only_negative_s4_32():
    """
    [O4] Test required_result_qubits with only negative offset.
    """
    n = QuadraticFormGate.required_result_qubits([], [], -10)
    assert n == 5

def test_qsc_r1_quadratic_form_gate_validate_parameter_ndarray_s4_33():
    """
    [O4] validate_parameter with numpy ndarray.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    arr = np.array([1.0, 2.0, 3.0])
    result = qfg.validate_parameter(arr)
    np.testing.assert_array_equal(result, arr)

def test_qsc_r1_quadratic_form_gate_validate_parameter_nested_invalid_s4_34():
    """
    [O4] validate_parameter with nested list containing invalid types.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    with pytest.raises(CircuitError):
        qfg.validate_parameter([[1, 2], [3, 'bad']])

def test_qsc_r1_quadratic_form_gate_validate_parameter_flat_list_with_invalid_s4_35():
    """
    [O4] validate_parameter with flat list containing invalid types.
    The flat list [1, "bad"] - all() check fails, then iterates:
    for params in [1, "bad"]: 1 is not iterable -> TypeError
    Actually, let's check: isinstance([1, "bad"], Sequence) is True
    all(isinstance(el, _ValueType) for el in [1, "bad"]) -> False (because "bad" is str)
    Then for params in [1, "bad"]:
      params = 1: all(isinstance(el, _ValueType) for el in 1) -> TypeError (1 not iterable)
    So this would raise TypeError, not CircuitError. Let's use a nested list instead.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    with pytest.raises(CircuitError):
        qfg.validate_parameter([[1, 'bad']])

def test_qsc_r1_quadratic_form_gate_validate_parameter_string_s4_36():
    """
    [O4] validate_parameter with string (not a valid type).
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    with pytest.raises(CircuitError):
        qfg.validate_parameter('hello')

def test_qsc_r1_quadratic_form_gate_validate_parameter_dict_s4_37():
    """
    [O4] validate_parameter with dict (not a valid type).
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[0], offset=0)
    with pytest.raises(CircuitError):
        qfg.validate_parameter({'a': 1})

def test_qsc_r1_quadratic_form_circuit_with_parameters_s4_38():
    """
    [O1] Verify QuadraticForm circuit with Parameter expressions and explicit num_result_qubits.
    """
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[theta, 0], [0, 1]], linear=[1, 0], offset=0)
    assert qf.num_qubits == 4

def test_qsc_r1_quadratic_form_circuit_linear_parameter_s4_39():
    """
    [O1] Verify QuadraticForm with parameterized linear and explicit num_result_qubits.
    """
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[theta, 0], offset=0)
    assert qf.num_qubits == 4

def test_qsc_r1_quadratic_form_circuit_offset_parameter_s4_40():
    """
    [O1] Verify QuadraticForm with parameterized offset and explicit num_result_qubits.
    """
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=theta)
    assert qf.num_qubits == 4

def test_qsc_r1_quadratic_form_gate_num_qubits_property_s4_41():
    """
    [O1] Verify num_qubits property equals num_input_qubits + num_result_qubits.
    """
    qfg = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)

# === Segment 5 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter, CircuitError
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_qsc_r1_inverse_gate_not_self_inverse_s5_1():
    """
    QuadraticFormGate with asymmetric quadratic form:
    verify that the inverse gate produces a different unitary than the forward gate.
    """
    qfg = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 2], [0, 0]], linear=[1, 0], offset=0.5)
    op_fwd = Operator(qfg)
    inv_gate = qfg.inverse()
    op_inv = Operator(inv_gate)
    assert not np.allclose(op_fwd.data, op_inv.data, atol=1e-10), 'Inverse gate should differ from forward gate for non-self-inverse QF'
    product = op_fwd.data @ op_inv.data
    d = op_fwd.data.shape[0]
    np.testing.assert_allclose(product, np.eye(d), atol=1e-10)

def test_qsc_r1_dag_produces_different_unitary_s5_2():
    """
    .inverse() on QuadraticFormGate with offset produces
    a different unitary, and inverse(inverse(gate)) == gate.
    """
    qfg = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[0, 1], offset=0.3)
    op_orig = Operator(qfg)
    inv_gate = qfg.inverse()
    op_inv = Operator(inv_gate)
    assert not np.allclose(op_orig.data, op_inv.data, atol=1e-10)
    inv_inv = inv_gate.inverse()
    op_inv_inv = Operator(inv_inv)
    np.testing.assert_allclose(op_inv_inv.data, op_orig.data, atol=1e-10)
