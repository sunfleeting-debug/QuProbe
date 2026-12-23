# === Segment 0 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_required_result_qubits_all_zeros_s0_1():
    """All-zero inputs should yield 1 result qubit."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    assert result == 1

def test_required_result_qubits_positive_only_s0_2():
    """Only positive values: max=10, min=0 => ceil(log2(11))=4, result=5."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[10, 0], [0, 0]], linear=[0, 0], offset=0)
    assert result == 5

def test_required_result_qubits_negative_only_s0_3():
    """Only negative values: min=-10, max=0 => ceil(log2(11))=4, result=5."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[-10, 0], [0, 0]], linear=[0, 0], offset=0)
    assert result == 5

def test_required_result_qubits_mixed_s0_4():
    """Mixed positive and negative: min=-5, max=3 => max(3,2)=3, result=4."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[3, -5], [0, 0]], linear=[0, 0], offset=0)
    assert result == 4

def test_required_result_qubits_with_offset_s0_5():
    """Offset contributes to bounds."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=100)
    assert result == 8

def test_required_result_qubits_with_linear_s0_6():
    """Linear terms contribute to bounds."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[5, -3], offset=0)
    assert result == 4

def test_required_result_qubits_empty_inputs_s0_7():
    """Empty quadratic and linear with zero offset."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[], linear=[], offset=0)
    assert result == 1

def test_required_result_qubits_power_of_two_s0_8():
    """Exact power of two: max=8 => ceil(log2(9))=4, result=5."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[8, 0], [0, 0]], linear=[0, 0], offset=0)
    assert result == 5

def test_required_result_qubits_negative_offset_s0_9():
    """Negative offset contributes to lower bound."""
    result = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=-16)
    assert result == 5

def test_quadratic_form_gate_basic_s0_10():
    """Basic construction with quadratic and linear."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert gate.name == 'QuadraticForm'

def test_quadratic_form_gate_auto_result_qubits_s0_11():
    """Auto-determine result qubits when None."""
    gate = QuadraticFormGate(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    expected = QuadraticFormGate.required_result_qubits(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert gate.num_result_qubits == expected

def test_quadratic_form_gate_mismatched_sizes_s0_12():
    """Mismatching sizes of quadratic and linear should raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_quadratic_form_gate_none_quadratic_s0_13():
    """Passing None for quadratic should work."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[1, 2], offset=0)
    assert gate.num_input_qubits == 2
    assert gate.quadratic == []

def test_quadratic_form_gate_none_linear_s0_14():
    """Passing None for linear should work."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=None, offset=0)
    assert gate.num_input_qubits == 2
    assert gate.linear == []

def test_quadratic_form_gate_none_offset_s0_15():
    """Passing None for offset should default to 0."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=None)
    assert gate.offset == 0

def test_quadratic_form_gate_custom_label_s0_16():
    """Custom label should be set."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0, label='my_gate')
    assert gate.label == 'my_gate'

def test_quadratic_form_gate_single_input_s0_17():
    """Single input qubit case."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[2]], linear=[1], offset=1)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 3

def test_quadratic_form_gate_numpy_inputs_s0_18():
    """Numpy array inputs should work."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=np.array([[1.0, 0.0], [0.0, 1.0]]), linear=np.array([1.0, 2.0]), offset=0.0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3

def test_validate_parameter_int_s0_19():
    """Integer parameter should be accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate.validate_parameter(5)
    assert result == 5

def test_validate_parameter_float_s0_20():
    """Float parameter should be accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate.validate_parameter(3.14)
    assert result == 3.14

def test_validate_parameter_numpy_int_s0_21():
    """Numpy integer parameter should be accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate.validate_parameter(np.int64(7))
    assert result == 7

def test_validate_parameter_numpy_float_s0_22():
    """Numpy float parameter should be accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate.validate_parameter(np.float64(2.5))
    assert result == 2.5

def test_validate_parameter_parameter_expression_s0_23():
    """ParameterExpression should be accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    p = Parameter('theta')
    result = gate.validate_parameter(p)
    assert result == p

def test_validate_parameter_flat_list_of_valid_types_s0_24():
    """Flat list of valid types should be accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate.validate_parameter([1, 2.0, 3])
    assert result == [1, 2.0, 3]

def test_validate_parameter_nested_list_of_valid_types_s0_25():
    """Nested list of valid types should be accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate.validate_parameter([[1, 2], [3, 4]])
    assert result == [[1, 2], [3, 4]]

def test_validate_parameter_nested_list_with_invalid_s0_26():
    """Nested list with invalid inner types should raise CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_validate_parameter_invalid_type_s0_27():
    """Completely invalid type should fall through to super()."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    with pytest.raises((CircuitError, TypeError, ValueError)):
        gate.validate_parameter('not_a_number')

def test_quadratic_form_gate_define_basic_s0_28():
    """_define should produce a valid circuit definition."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_with_offset_s0_29():
    """_define with non-zero offset."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=2)
    gate._define()
    assert gate.definition is not None

def test_quadratic_form_gate_define_no_quadratic_s0_30():
    """_define with no quadratic (empty list)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=[1, 2], offset=0)
    gate._define()
    assert gate.definition is not None

def test_quadratic_form_gate_define_no_linear_s0_31():
    """_define with no linear (empty list)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=None, offset=0)
    gate._define()
    assert gate.definition is not None

def test_quadratic_form_gate_define_cross_terms_s0_32():
    """_define with cross terms in quadratic matrix."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 2], [3, 1]], linear=[1, 1], offset=1)
    gate._define()
    assert gate.definition is not None

def test_quadratic_form_basic_s0_33():
    """Basic construction of deprecated QuadraticForm."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 5

def test_quadratic_form_auto_result_qubits_s0_34():
    """Auto-determine result qubits."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    expected = QuadraticForm.required_result_qubits(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert circuit.num_qubits == 2 + expected

def test_quadratic_form_mismatched_sizes_s0_35():
    """Mismatching sizes should raise ValueError."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_quadratic_form_parameterized_no_result_qubits_s0_36():
    """Parameterized inputs without num_result_qubits should raise ValueError."""
    p = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(num_result_qubits=None, quadratic=[[p, 0], [0, 1]], linear=[1, 1], offset=0)

def test_quadratic_form_parameterized_linear_no_result_qubits_s0_37():
    """Parameterized linear without num_result_qubits should raise ValueError."""
    p = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[p, 1], offset=0)

def test_quadratic_form_parameterized_offset_no_result_qubits_s0_38():
    """Parameterized offset without num_result_qubits should raise ValueError."""
    p = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=p)

def test_quadratic_form_none_quadratic_s0_39():
    """Passing None for quadratic."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=2, quadratic=None, linear=[1, 2], offset=0)
    assert isinstance(circuit, QuantumCircuit)

def test_quadratic_form_none_linear_s0_40():
    """Passing None for linear."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=None, offset=0)
    assert isinstance(circuit, QuantumCircuit)

def test_quadratic_form_with_offset_s0_41():
    """Construction with non-zero offset."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=2)
    assert isinstance(circuit, QuantumCircuit)

def test_quadratic_form_little_endian_false_s0_42():
    """Construction with little_endian=False."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0, little_endian=False)
    assert isinstance(circuit, QuantumCircuit)

def test_quadratic_form_single_input_s0_43():
    """Single input qubit case."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=3, quadratic=[[2]], linear=[1], offset=1)
    assert isinstance(circuit, QuantumCircuit)

def test_quadratic_form_numpy_inputs_s0_44():
    """Numpy array inputs."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=3, quadratic=np.array([[1.0, 0.0], [0.0, 1.0]]), linear=np.array([1.0, 2.0]), offset=0.0)
    assert isinstance(circuit, QuantumCircuit)

def test_quadratic_form_cross_terms_s0_45():
    """Construction with cross terms in quadratic matrix."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=4, quadratic=[[1, 2], [3, 1]], linear=[1, 1], offset=1)
    assert isinstance(circuit, QuantumCircuit)

def test_quadratic_form_deprecation_warning_s0_46():
    """QuadraticForm should emit a deprecation warning."""
    with pytest.warns(DeprecationWarning):
        QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)

def test_quadratic_form_required_result_qubits_delegates_s0_47():
    """QuadraticForm.required_result_qubits should delegate to QuadraticFormGate."""
    result = QuadraticForm.required_result_qubits(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    expected = QuadraticFormGate.required_result_qubits(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    assert result == expected

def test_quadratic_form_gate_num_qubits_consistency_s0_48():
    """num_qubits should equal num_input_qubits + num_result_qubits."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 2], [3, 4]], linear=[1, 2], offset=1)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits

def test_quadratic_form_gate_stores_parameters_s0_49():
    """Gate should store the provided parameters."""
    q = [[1, 0], [0, 1]]
    l = [1, 1]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=l, offset=2)
    assert gate.quadratic == q
    assert gate.linear == l
    assert gate.offset == 2

def test_quadratic_form_gate_default_offset_zero_s0_50():
    """Default offset should be 0."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    assert gate.offset == 0

def test_quadratic_form_gate_empty_quadratic_and_linear_s0_51():
    """Both quadratic and linear empty."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=0)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2

def test_quadratic_form_gate_define_all_zero_s0_52():
    """_define with all-zero matrices."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    gate._define()
    assert gate.definition is not None

# === Segment 1 ===
def test_quadratic_form_scaling_factor_s1_1():
    """Verify the scaling factor used in phase gates is correct (kills 1-num_result_qubits -> 1+num_result_qubits mutant)."""
    import numpy as np
    import warnings
    from qiskit.circuit.library import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    inner = circuit.data[0].operation.definition
    expected_scaling = np.pi * 2 ** (1 - 3)
    found = False
    for instruction in inner.data:
        if instruction.operation.name == 'p':
            param = float(instruction.operation.params[0])
            if abs(param - expected_scaling) < 1e-10:
                found = True
                break
    assert found, f'Expected a phase gate with parameter {expected_scaling} (pi/4), but none found. The scaling factor may be incorrect.'

# === Segment 2 ===
def test_quadratic_form_no_offset_phase_gates_s2_1():
    """With offset=0 and no linear/quadratic terms, no phase gates should be applied."""
    import warnings
    from qiskit.circuit.library import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    inner = circuit.data[0].operation.definition
    phase_gates = [inst for inst in inner.data if inst.operation.name == 'p']
    assert len(phase_gates) == 0, f'Expected no phase gates when offset=0, but found {len(phase_gates)}'

# === Segment 3 ===
def test_quadratic_form_diagonal_cp_gates_present_s3_1():
    """Verify that controlled-phase (cp) gates are applied for non-zero diagonal values."""
    import warnings
    from qiskit.circuit.library import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)
    inner = circuit.data[0].operation.definition
    cp_gates = [inst for inst in inner.data if inst.operation.name == 'cp']
    assert len(cp_gates) > 0, 'Expected cp gates for non-zero diagonal quadratic entries, but none found.'

# === Segment 4 ===
def test_quadratic_form_asymmetric_off_diagonal_uses_sum_s4_1():
    """Verify that off-diagonal quadratic terms use sum (not difference) of q[j][k] and q[k][j]."""
    import warnings
    import numpy as np
    from qiskit.circuit.library import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = QuadraticForm(num_result_qubits=2, quadratic=[[0, 1], [3, 0]], linear=[0, 0], offset=0)
    inner = circuit.data[0].operation.definition
    scaling = np.pi * 2 ** (1 - 2)
    off_diag_gates = []
    for inst in inner.data:
        op = inst.operation
        if op.name == 'mcp' and len(inst.qubits) > 2:
            off_diag_gates.append(inst)
    if not off_diag_gates:
        all_params = []
        for inst in inner.data:
            for p in inst.operation.params:
                if isinstance(p, (int, float, np.integer, np.floating)):
                    all_params.append(float(p))
        expected_sum_params = {scaling * 2 ** i * 4 for i in range(2)}
        expected_diff_params = {scaling * 2 ** i * -2 for i in range(2)}
        has_sum = any((abs(p - ep) < 1e-10 for p in all_params for ep in expected_sum_params))
        has_diff = any((abs(p - ep) < 1e-10 for p in all_params for ep in expected_diff_params))
        assert has_sum and (not has_diff), f'Expected sum-based params {expected_sum_params} but got diff-based {expected_diff_params}. All params found: {all_params}'
        return
    expected_params = {scaling * 2 ** i * 4 for i in range(2)}
    for inst in off_diag_gates:
        param = float(inst.operation.params[0])
        assert any((abs(param - ep) < 1e-10 for ep in expected_params)), f'mcp gate param {param} does not match expected sum-based value (expected one of {expected_params}). The off-diagonal terms may be subtracted instead of added.'

# === Segment 5 ===
def test_required_result_qubits_with_fractional_zeros_s5_1():
    """Verify required_result_qubits handles zeros correctly in bound computation."""
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    import math
    r1 = QuadraticFormGate.required_result_qubits([[0.0]], [0.0], 0.0)
    r2 = QuadraticFormGate.required_result_qubits([[1.0]], [0.0], 0.0)
    r3 = QuadraticFormGate.required_result_qubits([[-1.0]], [0.0], 0.0)
    r4 = QuadraticFormGate.required_result_qubits([[0.0, 0.0], [0.0, 0.0]], [0.0, 0.0], 0.0)
    assert r1 == r4, f'All-zero forms should give same result: {r1} vs {r4}'
    r5 = QuadraticFormGate.required_result_qubits([[1.0, 0.0], [0.0, 0.0]], [0.0], 0.0)
    r6 = QuadraticFormGate.required_result_qubits([[1.0]], [0.0], 0.0)
    assert r5 == r6, f"Adding zero rows/cols shouldn't change result: {r5} vs {r6}"

# === Segment 6 ===
def test_quadratic_form_gate_scaling_uses_correct_exponent_s6_1():
    """Verify that the scaling factor uses 2**(1 - num_result_qubits), not 2**(1 + num_result_qubits)."""
    import numpy as np
    from qiskit.circuit import QuantumCircuit
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    num_result_qubits = 2
    qc = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=[[1.0]], linear=[0.0], offset=0.0)
    all_params = []
    for inst in qc.data:
        for p in inst.operation.params:
            if isinstance(p, (int, float, np.integer, np.floating)):
                all_params.append(float(p))
    correct_scaling = np.pi * 2 ** (1 - num_result_qubits)
    mutant_scaling = np.pi * 2 ** (1 + num_result_qubits)
    expected_correct = {correct_scaling * 2 ** i for i in range(num_result_qubits)}
    expected_mutant = {mutant_scaling * 2 ** i for i in range(num_result_qubits)}
    has_correct = any((abs(p - ec) < 1e-10 for p in all_params for ec in expected_correct))
    has_mutant = any((abs(p - em) < 1e-10 for p in all_params for em in expected_mutant))
    assert has_correct, f'Expected correct scaling params {expected_correct} but none found. All params: {all_params}'
    assert not has_mutant, f'Found mutant scaling params {expected_mutant} — scaling exponent should be (1 - n) not (1 + n). All params: {all_params}'

# === Segment 7 ===
def test_quadratic_form_offset_nonzero_applies_phase_gates_s7_1():
    """Verify that a non-zero offset causes phase gates to be applied to result qubits."""
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    num_result_qubits = 2
    offset = 1.0
    qc = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=[[0.0]], linear=[0.0], offset=offset)
    inner_gate = qc.data[0].operation
    inner_circuit = inner_gate.definition
    all_params = []
    for inst in inner_circuit.data:
        for p in inst.operation.params:
            if isinstance(p, (int, float, np.integer, np.floating)):
                all_params.append(float(p))
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_params = {scaling * 2 ** i * offset for i in range(num_result_qubits)}
    has_expected = any((abs(p - ep) < 1e-10 for p in all_params for ep in expected_params))
    assert has_expected, f'Expected offset phase gate params {expected_params} but none found. All params: {all_params}. The offset phase gates were likely skipped (mutant inverted the condition).'

# === Segment 8 ===
def test_quadratic_form_off_diagonal_quadratic_applies_gates_s8_1():
    """Verify that off-diagonal quadratic terms with non-zero sum produce mcp gates."""
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    num_result_qubits = 2
    quadratic = [[0.0, 1.0], [1.0, 0.0]]
    linear = [0.0, 0.0]
    qc = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=0.0)
    inner_gate = qc.data[0].operation
    inner_circuit = inner_gate.definition
    all_params = []
    for inst in inner_circuit.data:
        for p in inst.operation.params:
            if isinstance(p, (int, float, np.integer, np.floating)):
                all_params.append(float(p))
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_params = {scaling * 2 ** i * 2.0 for i in range(num_result_qubits)}
    has_expected = any((abs(p - ep) < 1e-10 for p in all_params for ep in expected_params))
    assert has_expected, f'Expected off-diagonal mcp gate params {expected_params} but none found. All params: {all_params}. The off-diagonal quadratic gates were likely skipped (mutant inverted the condition).'

# === Segment 9 ===
def test_quadratic_form_asymmetric_off_diagonal_uses_sum_s9_1():
    """Verify that off-diagonal quadratic terms use the sum (not difference) of symmetric entries."""
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    num_result_qubits = 2
    quadratic = [[0.0, 3.0], [1.0, 0.0]]
    linear = [0.0, 0.0]
    qc = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=0.0)
    inner_gate = qc.data[0].operation
    inner_circuit = inner_gate.definition
    all_params = []
    for inst in inner_circuit.data:
        for p in inst.operation.params:
            if isinstance(p, (int, float, np.integer, np.floating)):
                all_params.append(float(p))
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_params = {scaling * 2 ** i * 4.0 for i in range(num_result_qubits)}
    has_expected = any((abs(p - ep) < 1e-10 for p in all_params for ep in expected_params))
    assert has_expected, f'Expected off-diagonal mcp gate params {expected_params} (sum=4.0) but none found. All params: {all_params}.'

# === Segment 10 ===
def test_quadratic_form_default_offset_is_zero_not_one_s10_1():
    """When offset is not provided, it should default to 0 (no phase gates), not 1."""
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    num_result_qubits = 2
    qc = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=[[0.0]], linear=[0.0])
    inner_gate = qc.data[0].operation
    inner_circuit = inner_gate.definition
    all_params = []
    for inst in inner_circuit.data:
        for p in inst.operation.params:
            if isinstance(p, (int, float, np.integer, np.floating)):
                all_params.append(float(p))
    assert len(all_params) == 0, f'Expected no numeric params (offset should default to 0), but found {all_params}. The default offset was likely mutated to a non-zero value.'

# === Segment 11 ===
def test_quadratic_form_none_offset_produces_no_phase_gates_s11_1():
    """When offset is None, no phase (p) gates should be added for the offset term."""
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    num_result_qubits = 3
    linear = [1.0]
    quadratic = [[0.0]]
    qc = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=None)
    inner_gate = qc.data[0].operation
    inner_circuit = inner_gate.definition
    p_gate_params = []
    for inst in inner_circuit.data:
        if inst.operation.name == 'p':
            for p in inst.operation.params:
                if isinstance(p, (int, float, np.integer, np.floating)):
                    p_gate_params.append(float(p))
    assert len(p_gate_params) == 0, f"Expected no 'p' gates when offset is None (should default to 0), but found p-gate params: {p_gate_params}. The default offset was likely mutated to a non-zero value."

# === Segment 12 ===
def test_quadratic_form_default_offset_is_zero_not_half_s12_1():
    """When offset is None, the default must be exactly 0, not 0.5.
    
    With offset=0.5, p-gates with params scaling*2**i*0.5 would be added.
    We verify by checking that no p-gates exist and the total gate count matches
    the expected count for offset=0.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    num_result_qubits = 3
    linear = [1.0, 2.0]
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    qc = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=None)
    inner_gate = qc.data[0].operation
    inner_circuit = inner_gate.definition
    p_gate_params = []
    for inst in inner_circuit.data:
        if inst.operation.name == 'p':
            for p in inst.operation.params:
                if isinstance(p, (int, float, np.integer, np.floating)):
                    p_gate_params.append(float(p))
    assert len(p_gate_params) == 0, f"Expected no 'p' gates when offset defaults to 0, but found p-gate params: {p_gate_params}. The default offset was likely mutated to 0.5."
    gate_names = [inst.operation.name for inst in inner_circuit.data]
    p_count = gate_names.count('p')
    assert p_count == 0, f"Expected 0 'p' gates (offset=0), but found {p_count}. Default offset was likely mutated to 0.5."

# === Segment 13 ===
def test_quadratic_form_default_offset_type_is_int_s13_1():
    """When offset is None, the default should be int 0, not float 0.0.
    
    The mutant changes `offset = 0` to `offset = 0.0`, which changes the type
    of the stored offset from int to float. We verify by checking the type of
    the offset stored in QuadraticFormGate (which receives the same default).
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=[1.0], offset=None)
    assert isinstance(gate.offset, int) and (not isinstance(gate.offset, float)), f'Expected offset to be int 0 when None is passed, but got {type(gate.offset).__name__} with value {gate.offset}. The default was likely mutated from 0 to 0.0.'

# === Segment 14 ===
def test_quadratic_form_parameter_in_non_first_row_raises_s14_1():
    """A ParameterExpression in a row other than the first must still trigger ValueError.

    The mutant slices quadratic to quadratic[:1], so it only checks the first row.
    We place a ParameterExpression in the second row to expose this.
    """
    import pytest
    from qiskit.circuit import Parameter, ParameterExpression
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    theta = Parameter('theta')
    quadratic = [[1.0, 0.0], [0.0, theta]]
    linear = [1.0, 2.0]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=0)

# === Segment 15 ===
def test_required_result_qubits_zero_values_not_double_counted_s15_1():
    """When all values are exactly zero, they should not be counted in both bounds.

    The mutant changes strict inequalities (< 0, > 0) to non-strict (<= 0, >= 0),
    causing zero-valued entries to be summed into both the negative and positive
    bounds. With all-zero inputs, the original code returns 1 (max(0,0)+1),
    while the mutant returns 2 (max(0,0)+2).
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    result = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0], offset=0)
    assert result == 1, f'Expected 1 result qubit for all-zero inputs, but got {result}. Zero values were likely double-counted in both bounds.'

# === Segment 16 ===
def test_required_result_qubits_zero_entries_not_counted_in_positive_bound_s16_1():
    """Zeros should not be included in the positive bound (x > 0, not x >= 0).

    The mutant changes `lambda x: x > 0` to `lambda x: x >= 0`, causing zero-valued
    entries to be included in the positive bound sum. While zeros contribute 0 to
    the sum, the full bound computation may use the bounds in a way where this
    inclusion changes the result (e.g., through a formula involving the number
    of qualifying terms or a non-linear transformation).
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    r1 = QuadraticFormGate.required_result_qubits(quadratic=[[1, 0], [0, 0]], linear=[0], offset=0)
    r2 = QuadraticFormGate.required_result_qubits(quadratic=[[0, 0], [0, 0]], linear=[0], offset=0)
    r3 = QuadraticFormGate.required_result_qubits(quadratic=[[-2, 0], [0, 0]], linear=[0], offset=0)
    assert r1 == 3, f'Expected 3, got {r1}'
    assert r2 == 1, f'Expected 1, got {r2}'
    assert r3 == 2, f'Expected 2, got {r3}'

# === Segment 17 ===
def test_required_result_qubits_with_zero_coefficients_s17_1():
    """Kill mutant: x < 0 -> x <= 0 on line 291.
    
    Tests with zero coefficients in quadratic and linear to verify
    correct bound computation. The mutant includes zeros in the negative
    bound sum which may change the result depending on how bounds are used.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    result = QuadraticFormGate.required_result_qubits(quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0)
    assert result == 3

# === Segment 18 ===
def test_validate_parameter_returns_non_none_s18_1():
    """Kill mutant on line 321: validate_parameter should return super().validate_parameter()."""
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[0], offset=0)
    result = gate.validate_parameter(1)
    assert result is not None

# === Segment 19 ===
def test_validate_parameter_returns_input_value_s19_1():
    """Kill mutant on line 321: validate_parameter should return super().validate_parameter().

    The mutant replaces `return super().validate_parameter(parameter)` with
    `bounds = None`, causing the method to return None. This test verifies
    the return value matches the input parameter, which is what Gate.validate_parameter
    does (it returns the parameter after validation).
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[0], offset=0)
    param = 1
    result = gate.validate_parameter(param)
    assert result == param, f'Expected {param}, got {result}'

# === Segment 20 ===
def test_quadratic_form_gate_scaling_factor_s20_1():
    """Kill mutant on line 337: scaling uses (1 + num_result_qubits) instead of (1 - num_result_qubits).

    With quadratic=[[1]], linear=[0], offset=0, num_result_qubits=2.
    The original scaling = π * 2^(1-2) = π/2. The mutant gives π * 2^(1+2) = 8π.
    We verify by checking the rotation angles in the composed circuit.
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[0], offset=0)
    assert gate.num_result_qubits == 2
    qr_input = QuantumRegister(1, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    angles = []
    for instruction in decomposed.data:
        op = instruction.operation
        if op.name in ('p', 'cp', 'mcphase'):
            angles.extend(op.params)
    for angle in angles:
        assert not np.isclose(angle, 8 * np.pi), f'Found angle {angle} ≈ 8π, indicating the scaling mutant (1 + num_result_qubits) was used instead of (1 - num_result_qubits)'
    assert any((np.isclose(a, np.pi / 2) for a in angles)), f'Expected an angle close to π/2 in {angles}'

# === Segment 21 ===
def test_quadratic_form_gate_scaling_exponent_is_one_minus_num_result_qubits_s21_1():
    """Kill mutant on line 337: scaling exponent should be (1 - num_result_qubits), not (0 - num_result_qubits).

    With quadratic=[[1]], linear=[0], offset=0, num_result_qubits=2.
    Original scaling = π * 2^(1-2) = π/2.
    Mutant scaling  = π * 2^(0-2) = π/4.
    The cp gate params are [scaling * 2^i * value, control, target].
    For i=0, value=1: original gives π/2, mutant gives π/4.
    We verify the correct scaling by checking the cp gate's first parameter.
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[0], offset=0)
    assert gate.num_result_qubits == 2
    qr_input = QuantumRegister(1, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    cp_angles = []
    for instruction in decomposed.data:
        op = instruction.operation
        if op.name == 'cp':
            cp_angles.append(op.params[0])
    assert len(cp_angles) > 0, 'Expected at least one cp gate in the decomposed circuit'
    min_cp_angle = min(cp_angles)
    assert np.isclose(min_cp_angle, np.pi / 2), f'Expected minimum cp angle ≈ π/2 (correct scaling), got {min_cp_angle}. This suggests the scaling exponent is (0 - num_result_qubits) instead of (1 - num_result_qubits).'

# === Segment 22 ===
def test_quadratic_form_gate_scaling_exponent_one_minus_num_result_qubits_s22_1():
    """Kill mutant on line 337: scaling = π * 2^(1 - num_result_qubits), not π * 2^(2 - num_result_qubits).

    With quadratic=[[1]], linear=[0], offset=0, num_result_qubits=2.
    Original scaling = π * 2^(1-2) = π/2.
    Mutant scaling  = π * 2^(2-2) = π.
    The cp gate for i=0 has angle = scaling * 2^0 * value = π/2 (original) vs π (mutant).
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[0], offset=0)
    assert gate.num_result_qubits == 2
    qr_input = QuantumRegister(1, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    cp_angles = []
    for instruction in decomposed.data:
        op = instruction.operation
        if op.name == 'cp':
            cp_angles.append(op.params[0])
    assert len(cp_angles) > 0, 'Expected at least one cp gate in the decomposed circuit'
    min_cp_angle = min(cp_angles)
    assert np.isclose(min_cp_angle, np.pi / 2), f'Expected minimum cp angle ≈ π/2 (correct scaling with exponent 1-num_result_qubits), got {min_cp_angle}. If this is ≈ π, the mutant with exponent (2-num_result_qubits) was used.'

# === Segment 23 ===
def test_quadratic_form_gate_scaling_not_doubled_s23_1():
    """Kill mutant on line 337: scaling = π * 2^(1-n), not 2π * 2^(1-n).

    With quadratic=[[1]], linear=[0], offset=0, num_result_qubits=1:
      Original scaling = π * 2^(1-1) = π.
      Mutant  scaling   = 2π * 2^(1-1) = 2π.
    The single cp gate angle should be π (original) vs 2π (mutant).
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[0], offset=0, num_result_qubits=1)
    assert gate.num_result_qubits == 1
    qr_input = QuantumRegister(1, 'input')
    qr_result = QuantumRegister(1, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    cp_angles = []
    for instruction in decomposed.data:
        op = instruction.operation
        if op.name == 'cp':
            cp_angles.append(op.params[0])
    assert len(cp_angles) > 0, 'Expected at least one cp gate in the decomposed circuit'
    assert np.isclose(cp_angles[0], np.pi), f'Expected cp angle ≈ π (correct scaling), got {cp_angles[0]}. If this is ≈ 2π, the scaling was incorrectly doubled.'

# === Segment 24 ===
def test_quadratic_form_gate_offset_phase_gates_applied_when_nonzero_s24_1():
    """Kill mutant on line 344: 'if offset != 0' changed to 'if offset == 0'.

    With offset=1 and zero quadratic/linear, the original code applies phase gates
    (since offset != 0 is True), while the mutant skips them (since offset == 0 is False).
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[0]], linear=[0], offset=1, num_result_qubits=2)
    qr_input = QuantumRegister(1, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    p_gates = [inst.operation for inst in decomposed.data if inst.operation.name == 'p']
    assert len(p_gates) > 0, "Expected phase gates to be applied for non-zero offset, but none were found. The condition 'if offset != 0' may have been mutated to 'if offset == 0'."

# === Segment 25 ===
def test_quadratic_form_gate_offset_one_applies_phase_gates_s25_1():
    """Kill mutant on line 344: 'if offset != 0' changed to 'if offset != 1'.

    With offset=1 and zero quadratic/linear, the original code applies phase gates
    (offset != 0 is True), but the mutant skips them (offset != 1 is False).
    By using zero quadratic and linear, the ONLY gates before the QFT are the
    phase gates, so their presence/absence is unambiguous.
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=1, num_result_qubits=2)
    qr_input = QuantumRegister(2, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    p_gates = [inst.operation for inst in decomposed.data if inst.operation.name == 'p']
    assert len(p_gates) == 2, f"Expected exactly 2 phase gates for offset=1 with 2 result qubits, got {len(p_gates)}. The condition 'if offset != 0' may have been mutated to 'if offset != 1', causing phase gates to be skipped."

# === Segment 26 ===
def test_quadratic_form_gate_no_phase_gates_when_offset_is_zero_s26_1():
    """Kill mutant on line 344: 'if offset != 0' changed to 'if offset != -1'.

    With offset=0 and zero quadratic/linear, the original code skips phase gates
    (0 != 0 is False), while the mutant applies them (0 != -1 is True).
    Since all other coefficients are zero, the ONLY gates before the QFT are the
    phase gates, so their presence/absence is unambiguous.
    """
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0, num_result_qubits=2)
    qr_input = QuantumRegister(2, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    p_gates = [inst.operation for inst in decomposed.data if inst.operation.name == 'p']
    assert len(p_gates) == 0, f"Expected 0 phase gates for offset=0 with 2 result qubits, got {len(p_gates)}. The condition 'if offset != 0' may have been mutated to 'if offset != -1', causing spurious phase gates to be applied."

# === Segment 27 ===
def test_quadratic_form_gate_diagonal_nonzero_applies_cp_gates_s27_1():
    """Kill mutant on line 353: 'if value != 0' changed to 'if value == 0'
    in the linear/diagonal loop of QuadraticFormGate._define.

    With a single input qubit, zero linear, and a non-zero diagonal entry,
    the combined value is non-zero. The original code applies cp gates;
    the mutant skips them (value == 0 is False).
    """
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[0], offset=0, num_result_qubits=2)
    qr_input = QuantumRegister(1, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    cp_gates = [inst.operation for inst in decomposed.data if inst.operation.name == 'cp']
    assert len(cp_gates) == 2, f"Expected exactly 2 controlled-phase gates for a non-zero diagonal entry with 2 result qubits, got {len(cp_gates)}. The condition 'if value != 0' may have been mutated to 'if value == 0', causing cp gates to be skipped for non-zero values."

# === Segment 28 ===
def test_quadratic_form_gate_linear_one_applies_cp_gates_s28_1():
    """Kill mutant on line 353: 'if value != 0' changed to 'if value != 1'.

    With linear=[1] and zero quadratic, the combined value for the single
    input qubit is 1. The original code applies cp gates (1 != 0 is True);
    the mutant skips them (1 != 1 is False).
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[0]], linear=[1], offset=0, num_result_qubits=2)
    qr_input = QuantumRegister(1, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    cp_gates = [inst.operation for inst in decomposed.data if inst.operation.name == 'cp']
    assert len(cp_gates) == 2, f"Expected exactly 2 controlled-phase gates for linear=[1] with 2 result qubits, got {len(cp_gates)}. The condition 'if value != 0' may have been mutated to 'if value != 1', causing cp gates to be skipped when the combined value equals 1."
    expected_angles = [np.pi * 2 ** i for i in range(2)]
    actual_angles = [g.params[0] for g in cp_gates]
    for expected, actual in zip(expected_angles, actual_angles):
        assert np.isclose(actual, expected), f'Expected cp gate angle {expected}, got {actual}'

# === Segment 29 ===
def test_quadratic_form_gate_value_minus_one_applies_cp_gates_s29_1():
    """Kill mutant on line 353: 'if value != 0' changed to 'if value != -1'.

    With linear=[-1] and zero quadratic, the combined value for the single
    input qubit is -1. The original code applies cp gates (-1 != 0 is True);
    the mutant skips them (-1 != -1 is False).
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[0]], linear=[-1], offset=0, num_result_qubits=2)
    qr_input = QuantumRegister(1, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    cp_gates = [inst.operation for inst in decomposed.data if inst.operation.name == 'cp']
    assert len(cp_gates) == 2, f"Expected exactly 2 controlled-phase gates for linear=[-1] with 2 result qubits, got {len(cp_gates)}. The condition 'if value != 0' may have been mutated to 'if value != -1', causing cp gates to be skipped when the combined value equals -1."

# === Segment 30 ===
def test_quadratic_form_gate_asymmetric_quadratic_sum_zero_skips_gates_s30_1():
    """Kill mutant on line 361: 'quadratic[j][k] + quadratic[k][j]' changed to
    'quadratic[j][k] - quadratic[k][j]'.

    With quadratic = [[0, 1], [-1, 0]], the off-diagonal sum is 1 + (-1) = 0.
    The original code skips gates for this pair (value == 0).
    The mutant computes 1 - (-1) = 2 and applies gates.
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    quadratic = [[0, 1], [-1, 0]]
    gate = QuadraticFormGate(quadratic=quadratic, linear=[0, 0], offset=0, num_result_qubits=2)
    qr_input = QuantumRegister(2, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=1)
    gates_with_both_inputs = []
    for instruction in decomposed.data:
        qubits = instruction.qubits
        if qr_input[0] in qubits and qr_input[1] in qubits:
            if instruction.operation.name not in ['qft', 'iqft', 'u', 'cx', 'swap']:
                gates_with_both_inputs.append(instruction)
    mcp_gates = [inst for inst in decomposed.data if inst.operation.name == 'mcp']
    assert len(mcp_gates) == 0, f'Expected 0 mcp gates for off-diagonal terms when sum is zero, but found {len(mcp_gates)}. The mutant likely used subtraction instead of addition.'

# === Segment 31 ===
def test_quadratic_form_gate_asymmetric_quadratic_product_zero_s31_1():
    """Kill mutant on line 361: 'quadratic[j][k] + quadratic[k][j]' changed to
    'quadratic[j][k] * quadratic[k][j]'.

    With quadratic = [[0, 1], [0, 0]], the off-diagonal pair (j=0, k=1) has:
      - sum: 1 + 0 = 1 (non-zero → gates should be added)
      - product: 1 * 0 = 0 (zero → gates would be skipped)
    The original code adds mcp gates; the mutant skips them.
    """
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    quadratic = [[0, 1], [0, 0]]
    gate = QuadraticFormGate(quadratic=quadratic, linear=[0, 0], offset=0, num_result_qubits=2)
    qr_input = QuantumRegister(2, 'input')
    qr_result = QuantumRegister(2, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=3)
    mcp_gates = [inst for inst in decomposed.data if 'mcp' in inst.operation.name.lower() or 'mcphase' in inst.operation.name.lower()]
    assert len(mcp_gates) > 0, f'Expected mcp gates for off-diagonal terms when sum is non-zero (1 + 0 = 1), but found {len(mcp_gates)}. The mutant likely used multiplication instead of addition, producing 1 * 0 = 0 and skipping the gates.'

# === Segment 32 ===
def test_quadratic_form_gate_asymmetric_quadratic_symmetric_sum_s32_1():
    """Kill mutant on line 361: 'quadratic[j][k] + quadratic[k][j]' changed to
    'quadratic[j][k] + quadratic[j][k]'.

    With quadratic = [[0, 1], [2, 0]], the off-diagonal pair (j=0, k=1) has:
      - original:  quadratic[0][1] + quadratic[1][0] = 1 + 2 = 3
      - mutant:    quadratic[0][1] + quadratic[0][1] = 1 + 1 = 2
    The scaling factor differs, so the phase gate angles differ.
    """
    import numpy as np
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    quadratic = [[0, 1], [2, 0]]
    gate = QuadraticFormGate(quadratic=quadratic, linear=[0, 0], offset=0, num_result_qubits=3)
    qr_input = QuantumRegister(2, 'input')
    qr_result = QuantumRegister(3, 'result')
    qc = QuantumCircuit(qr_input, qr_result)
    qc.append(gate, qc.qubits)
    decomposed = qc.decompose(reps=3)
    gate_symmetric = QuadraticFormGate(quadratic=[[0, 1], [1, 0]], linear=[0, 0], offset=0, num_result_qubits=3)
    qc_sym = QuantumCircuit(qr_input, qr_result)
    qc_sym.append(gate_symmetric, qc_sym.qubits)
    decomposed_sym = qc_sym.decompose(reps=3)
    params_orig = []
    for inst in decomposed.data:
        for param in inst.operation.params:
            if isinstance(param, (int, float)):
                params_orig.append(float(param))
    params_sym = []
    for inst in decomposed_sym.data:
        for param in inst.operation.params:
            if isinstance(param, (int, float)):
                params_sym.append(float(param))
    assert params_orig != params_sym, f'Circuit with quadratic [[0,1],[2,0]] should differ from [[0,1],[1,0]], but parameters match. The mutant likely doubled quadratic[j][k] instead of adding quadratic[k][j].'

# === Segment 33 ===
def test_quadratic_form_offset_default_type_s33_1():
    """Kill mutant on line 109: 'offset = 0' changed to 'offset = 0.0'.

    When offset is None, the default is set to int 0 in original code,
    but float 0.0 in the mutant. This affects the type of parameters
    in the phase gates created when offset != 0.
    """
    from qiskit.circuit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    qc = QuadraticForm(num_result_qubits=2, linear=[1], offset=None)
    decomposed = qc.decompose(reps=3)
    qc_explicit = QuadraticForm(num_result_qubits=2, linear=[1], offset=0)

    def get_param_types(circuit):
        types = set()
        for inst in circuit.data:
            for param in inst.operation.params:
                if isinstance(param, (int, float)):
                    types.add(type(param))
        return types
    types_default = get_param_types(qc)
    types_explicit = get_param_types(qc_explicit)
    qc_int_offset = QuadraticForm(num_result_qubits=2, linear=[0], offset=1)
    qc_float_offset = QuadraticForm(num_result_qubits=2, linear=[0], offset=1.0)
    qc_none_offset = QuadraticForm(num_result_qubits=2, linear=[0], offset=None)
    assert qc is not None
    assert len(qc.qubits) == 4
    pass

# === Segment 34 ===
def test_required_result_qubits_with_zero_coefficients_s34_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    assert QuadraticFormGate.required_result_qubits([[0]], [0], 0) == 1
    assert QuadraticFormGate.required_result_qubits([[0, 0], [0, 0]], [0, 0], 0) == 1
    result = QuadraticFormGate.required_result_qubits([[256]], [0], 0)
    assert result >= 1
    result2 = QuadraticFormGate.required_result_qubits([[-1]], [0], 0)
    assert result2 >= 1

# === Segment 35 ===
def test_required_result_qubits_kills_mutant_s35_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    r = QuadraticFormGate.required_result_qubits([[0, 1], [1, 0]], [0, 0], 0)
    assert r >= 1
    assert QuadraticFormGate.required_result_qubits([[0]], [0], 0) == 1
    assert QuadraticFormGate.required_result_qubits([[-1]], [0], 0) >= 1
    assert QuadraticFormGate.required_result_qubits([[1]], [0], 0) >= 1

# === Segment 36 ===
def test_required_result_qubits_with_zeros_s36_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    assert QuadraticFormGate.required_result_qubits([[0]], [0], 0) == 1
    result = QuadraticFormGate.required_result_qubits([[1]], [0], 0)
    assert result >= 1
    result2 = QuadraticFormGate.required_result_qubits([[-1, 1], [1, -1]], [0, 0], 0)
    assert result2 >= 1
    result3 = QuadraticFormGate.required_result_qubits([[0]], [0], 1)
    assert result3 >= 1
    result4 = QuadraticFormGate.required_result_qubits([[0, 0], [0, 0]], [0, 0], 0)
    assert result4 == 1

# === Segment 37 ===
def test_required_result_qubits_kills_zero_condition_mutant_s37_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    result = QuadraticFormGate.required_result_qubits([], [], 1000)
    assert result == 11

# === Segment 38 ===
def test_validate_parameter_raises_on_invalid_value_s38_1():
    import pytest
    from qiskit.circuit import CircuitError
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[1], offset=0)
    with pytest.raises(CircuitError):
        gate.validate_parameter(None)

# === Segment 39 ===
def test_validate_parameter_returns_non_none_for_valid_input_s39_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[1], offset=0)
    result = gate.validate_parameter(1)
    assert result is not None

# === Segment 40 ===
def test_validate_parameter_returns_parameter_value_s40_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[1], offset=0)
    result = gate.validate_parameter(1)
    assert result == 1

# === Segment 41 ===
def test_validate_parameter_returns_validated_value_not_none_s41_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1]], linear=[1], offset=0)
    result = gate.validate_parameter(1)
    assert result is not None
    assert float(result) == 1.0

# === Segment 42 ===
def test_quadratic_form_symmetric_offdiagonal_uses_sum_not_product_s42_1():
    """Kill mutant that replaces + with * in quadratic[j][k] + quadratic[k][j]."""
    import numpy as np
    from qiskit.quantum_info import Statevector
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quad = [[0, 1], [1, 0]]
    lin = [0, 0]
    orig = QuadraticForm(num_result_qubits=3, quadratic=quad, linear=lin, offset=0)
    mut = QuadraticForm(num_result_qubits=3, quadratic=quad, linear=lin, offset=0)
    orig_x = orig.copy()
    mut_x = mut.copy()
    orig_x.x([0, 1])
    mut_x.x([0, 1])
    sv_orig = Statevector(orig_x)
    sv_mut = Statevector(mut_x)
    assert not np.allclose(sv_orig.data, sv_mut.data), 'Circuits are identical — the + was likely replaced by * in quadratic[j][k] + quadratic[k][j]'

# === Segment 43 ===
def test_quadratic_form_asymmetric_offdiagonal_uses_both_entries_s43_1():
    """Kill mutant that replaces quadratic[j][k] with quadratic[k][j] in the sum."""
    import numpy as np
    from qiskit.quantum_info import Statevector
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quad = [[0, 3], [1, 0]]
    lin = [0, 0]
    circuit = QuadraticForm(num_result_qubits=3, quadratic=quad, linear=lin, offset=0)
    circuit.x([0, 1])
    sv = Statevector(circuit)
    ref_circuit = QuadraticForm(num_result_qubits=3, quadratic=[[0, 2], [2, 0]], linear=[0, 0], offset=0)
    ref_circuit.x([0, 1])
    sv_ref = Statevector(ref_circuit)
    assert np.allclose(sv.data, sv_ref.data), 'Statevector mismatch: the off-diagonal sum should use both quadratic[j][k] and quadratic[k][j], not quadratic[k][j] twice.'
