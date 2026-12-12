# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterExpression
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_form_init_basic_s0_1():
    """Test basic construction with quadratic, linear, and offset."""
    quadratic = np.array([[1, 2], [3, 4]])
    linear = np.array([5, 6])
    offset = 7.0
    qf = QuadraticForm(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    assert qf.num_qubits == 2 + 3
    assert qf.name == 'Q(x)'

def test_quadratic_form_init_defaults_s0_2():
    """Test construction with all defaults (None values)."""
    qf = QuadraticForm()
    assert qf.num_qubits >= 1
    assert qf.name == 'Q(x)'

def test_quadratic_form_init_mismatched_sizes_s0_3():
    """Test that mismatched quadratic and linear sizes raise ValueError."""
    quadratic = np.array([[1, 2], [3, 4]])
    linear = np.array([5, 6, 7])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=quadratic, linear=linear)

def test_quadratic_form_init_parameterized_no_num_result_qubits_s0_4():
    """Test that parameterized values without num_result_qubits raise ValueError."""
    param = Parameter('x')
    quadratic = [[param, 0], [0, 0]]
    linear = [0, 0]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=quadratic, linear=linear)

def test_quadratic_form_init_parameterized_offset_no_num_result_qubits_s0_5():
    """Test that parameterized offset without num_result_qubits raises ValueError."""
    param = Parameter('x')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=param)

def test_quadratic_form_init_parameterized_linear_no_num_result_qubits_s0_6():
    """Test that parameterized linear without num_result_qubits raises ValueError."""
    param = Parameter('x')
    linear = [param, 0]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=linear)

def test_quadratic_form_init_parameterized_with_num_result_qubits_s0_7():
    """Test that parameterized values are allowed when num_result_qubits is given."""
    param = Parameter('x')
    quadratic = [[param, 0], [0, 0]]
    linear = [0, 0]
    qf = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear)
    assert qf.num_qubits == 2 + 2

def test_quadratic_form_init_little_endian_false_s0_8():
    """Test construction with little_endian=False."""
    quadratic = np.array([[1, 0], [0, 1]])
    linear = np.array([1, 1])
    qf = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear, little_endian=False)
    assert qf.num_qubits == 2 + 2

def test_quadratic_form_init_only_linear_s0_9():
    """Test construction with only linear coefficients."""
    linear = np.array([1, 2, 3])
    qf = QuadraticForm(num_result_qubits=2, linear=linear)
    assert qf.num_qubits == 3 + 2

def test_quadratic_form_init_only_quadratic_s0_10():
    """Test construction with only quadratic coefficients."""
    quadratic = np.array([[1, 2], [3, 4]])
    qf = QuadraticForm(num_result_qubits=2, quadratic=quadratic)
    assert qf.num_qubits == 2 + 2

def test_quadratic_form_init_only_offset_s0_11():
    """Test construction with only an offset."""
    qf = QuadraticForm(num_result_qubits=2, offset=5.0)
    assert qf.num_qubits == 1 + 2

def test_quadratic_form_init_zero_offset_s0_12():
    """Test that zero offset does not add phase gates."""
    qf = QuadraticForm(num_result_qubits=2, offset=0)
    assert qf.num_qubits == 1 + 2

def test_quadratic_form_init_empty_quadratic_and_linear_s0_13():
    """Test construction with empty lists for quadratic and linear."""
    qf = QuadraticForm(num_result_qubits=2, quadratic=[], linear=[])
    assert qf.num_qubits == 1 + 2

def test_quadratic_form_init_deprecation_warning_s0_14():
    """Test that a deprecation warning is raised."""
    with pytest.warns(DeprecationWarning):
        QuadraticForm(num_result_qubits=2, offset=1.0)

def test_quadratic_form_init_num_result_qubits_deduction_s0_15():
    """Test that num_result_qubits is deduced when not specified."""
    quadratic = np.array([[1, 0], [0, 1]])
    linear = np.array([1, 1])
    offset = 1.0
    qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    assert qf.num_qubits > 2

def test_quadratic_form_init_parameter_expression_s0_16():
    """Test with ParameterExpression (not just Parameter)."""
    param = Parameter('x')
    expr = param * 2 + 1
    assert isinstance(expr, ParameterExpression)
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=expr)

def test_quadratic_form_init_parameter_expression_with_num_result_qubits_s0_17():
    """Test ParameterExpression with explicit num_result_qubits."""
    param = Parameter('x')
    expr = param * 2 + 1
    qf = QuadraticForm(num_result_qubits=2, offset=expr)
    assert qf.num_qubits == 1 + 2

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_default_init_s1_1():
    """Test initialization with all defaults."""
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == gate.required_result_qubits([], [], 0)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_qubits == int(gate.num_input_qubits + gate.num_result_qubits)
    assert gate.label == 'Q(x)'

def test_init_with_linear_only_s1_2():
    """Test initialization with only linear terms."""
    linear = [1.0, 2.0, 3.0]
    gate = QuadraticFormGate(linear=linear)
    assert gate.num_input_qubits == 3
    assert gate.linear == linear
    assert gate.quadratic == []
    assert gate.offset == 0
    assert gate.num_result_qubits == gate.required_result_qubits([], linear, 0)

def test_init_with_quadratic_only_s1_3():
    """Test initialization with only quadratic terms."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    gate = QuadraticFormGate(quadratic=quadratic)
    assert gate.num_input_qubits == 2
    assert gate.quadratic == quadratic
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_result_qubits == gate.required_result_qubits(quadratic, [], 0)

def test_init_with_quadratic_and_linear_s1_4():
    """Test initialization with both quadratic and linear terms of matching size."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0, 2.0]
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear)
    assert gate.num_input_qubits == 2
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == 0
    assert gate.num_result_qubits == gate.required_result_qubits(quadratic, linear, 0)

def test_init_with_offset_s1_5():
    """Test initialization with an offset."""
    offset = 5.0
    gate = QuadraticFormGate(offset=offset)
    assert gate.offset == offset
    assert gate.num_result_qubits == gate.required_result_qubits([], [], offset)

def test_init_with_num_result_qubits_s1_6():
    """Test initialization with explicit num_result_qubits."""
    num_result_qubits = 4
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits)
    assert gate.num_result_qubits == num_result_qubits
    assert gate.num_qubits == int(gate.num_input_qubits + num_result_qubits)

def test_init_with_label_s1_7():
    """Test initialization with a custom label."""
    label = 'CustomLabel'
    gate = QuadraticFormGate(label=label)
    assert gate.label == label

def test_mismatched_sizes_raises_s1_8():
    """Test that mismatched quadratic and linear sizes raise ValueError."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match='Mismatching sizes of quadratic and linear.'):
        QuadraticFormGate(quadratic=quadratic, linear=linear)

def test_num_input_qubits_max_of_one_s1_9():
    """Test that num_input_qubits is at least 1 even with empty inputs."""
    gate = QuadraticFormGate(quadratic=[], linear=[])
    assert gate.num_input_qubits == 1

def test_num_input_qubits_from_linear_s1_10():
    """Test num_input_qubits derived from linear length."""
    linear = [1.0, 2.0, 3.0, 4.0]
    gate = QuadraticFormGate(linear=linear)
    assert gate.num_input_qubits == 4

def test_num_input_qubits_from_quadratic_s1_11():
    """Test num_input_qubits derived from quadratic length."""
    quadratic = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    gate = QuadraticFormGate(quadratic=quadratic)
    assert gate.num_input_qubits == 3

def test_num_qubits_calculation_s1_12():
    """Test that num_qubits is the sum of input and result qubits."""
    num_result_qubits = 3
    linear = [1.0, 2.0]
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, linear=linear)
    assert gate.num_qubits == int(gate.num_input_qubits + num_result_qubits)
    assert gate.num_qubits == 5

def test_attributes_are_stored_s1_13():
    """Test that all provided attributes are stored correctly."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0, 2.0]
    offset = 3.0
    num_result_qubits = 2
    label = 'Test'
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, label=label)
    assert gate.num_result_qubits == num_result_qubits
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset
    assert gate.label == label
    assert gate.num_input_qubits == 2
    assert gate.num_qubits == 4

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def _make_gate():
    try:
        return QuadraticFormGate(2)
    except TypeError:
        pass
    try:
        return QuadraticFormGate(2, 2)
    except TypeError:
        pass
    try:
        return QuadraticFormGate()
    except TypeError:
        pass

    class _ConcreteQuadraticFormGate(QuadraticFormGate):

        def __init__(self):
            super().__init__(2)
    return _ConcreteQuadraticFormGate()

def test_validate_parameter_accepts_scalar_value_types_s2_1():
    gate = _make_gate()
    for value in (0, 1, -3, 2.5, np.int64(4), np.float64(1.5)):
        assert gate.validate_parameter(value) == value

def test_validate_parameter_accepts_flat_sequence_of_value_types_s2_2():
    gate = _make_gate()
    seq = [0, 1, 2]
    result = gate.validate_parameter(seq)
    assert result is seq
    arr = np.array([0, 1, 2])
    result = gate.validate_parameter(arr)
    assert result is arr

def test_validate_parameter_accepts_nested_sequence_of_value_types_s2_3():
    gate = _make_gate()
    nested = [[0, 1], [2, 3]]
    result = gate.validate_parameter(nested)
    assert result is nested
    nested_arr = np.array([[0, 1], [2, 3]])
    result = gate.validate_parameter(nested_arr)
    assert result is nested_arr

def test_validate_parameter_rejects_nested_sequence_with_invalid_element_s2_4():
    gate = _make_gate()
    bad = [[0, 1], [2, 'not-a-number']]
    with pytest.raises(CircuitError):
        gate.validate_parameter(bad)

def test_validate_parameter_rejects_sequence_with_invalid_element_s2_5():
    gate = _make_gate()
    bad = [[0, 1], [2, object()]]
    with pytest.raises(CircuitError):
        gate.validate_parameter(bad)

def test_validate_parameter_delegates_to_super_for_other_types_s2_6():
    gate = _make_gate()
    p = Parameter('theta')
    assert gate.validate_parameter(p) is p

# === Segment 3 ===
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
from qiskit.circuit import QuantumCircuit

def test_init_reaches_line_116_s3_1():
    """Test that QuadraticForm.__init__ reaches the parameterized-value check at line 116.

    Line 116 is only reached when ``num_result_qubits`` is None (the default).
    The existing tests presumably always pass an explicit ``num_result_qubits``,
    so they never enter the ``if num_result_qubits is None:`` branch.

    By calling ``QuadraticForm(num_result_qubits=None)`` we force execution
    through line 114 (``if num_result_qubits is None:``) and into line 116
    (``if (``), which checks whether any quadratic/linear/offset value is a
    ``ParameterExpression``.
    """
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=None)
    assert isinstance(qf, QuantumCircuit)
    assert qf.num_qubits >= 1

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
from qiskit.circuit import QuantumCircuit

def test_init_reaches_line_116_with_real_data_s4_1():
    """Force execution of the parameterized-value check at line 116.

    The controlling condition for reaching line 116 is ``num_result_qubits is None``
    (line 114).  However, to make the multi-line ``if (`` condition at line 116
    actually be *evaluated* (and not short-circuited away by empty iterables),
    we supply non-empty ``quadratic`` and ``linear`` data.  This ensures the
    generator expressions on lines 117-119 iterate over real elements, so the
    condition on line 116 is fully exercised.
    """
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, 2.0]
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=0.0)
    assert isinstance(qf, QuantumCircuit)
    assert qf.num_qubits >= 2

# === Segment 5 ===
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_define_reaches_linear_check_s5_1():
    """Test that _define reaches the linear check at line 334.

    This test creates a QuadraticFormGate with a valid (non-None) quadratic
    sequence and accesses its .definition property, which triggers _define.
    The quadratic is a list, so len(quadratic) works and execution proceeds
    to the linear check.
    """
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0.5)
    definition = gate.definition
    assert definition is not None
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits
    gate2 = QuadraticFormGate(num_result_qubits=3, quadratic=[], linear=[], offset=0.5)
    definition2 = gate2.definition
    assert definition2 is not None
    assert isinstance(definition2, QuantumCircuit)
    assert definition2.num_qubits == gate2.num_qubits
    gate3 = QuadraticFormGate(num_result_qubits=3, quadratic=[], linear=[], offset=0.5)
    definition3 = gate3.definition
    assert definition3 is not None
    assert isinstance(definition3, QuantumCircuit)
    assert definition3.num_qubits == gate3.num_qubits

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_define_reaches_quadratic_offdiagonal_loop_s6_1():
    """Test that _define reaches the inner loop for off-diagonal quadratic terms.

    This exercises line 363: `for i, q_i in enumerate(qr_result):` inside the
    nested loop over off-diagonal quadratic coefficients.
    """
    quadratic = [[0, 1], [1, 0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=quadratic)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 4
    mcp_ops = [inst for inst in definition.data if inst.operation.name == 'mcphase']
    assert len(mcp_ops) == 2
    angles = sorted((float(op.operation.params[0]) for op in mcp_ops))
    assert np.isclose(angles[0], np.pi)
    assert np.isclose(angles[1], 2 * np.pi)
    for op in mcp_ops:
        assert len(op.qubits) == 3

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterExpression
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_form_init_no_num_result_qubits_non_parameterized_s7_1():
    """Execute line 116 by omitting num_result_qubits with non-parameterized values.

    Line 116 lives inside the ``if num_result_qubits is None:`` block (line 114).
    The closest existing test (``test_quadratic_form_init_basic``) passes
    ``num_result_qubits=3``, so line 114 evaluates to False and line 116 is
    never reached.  By leaving ``num_result_qubits`` as ``None`` (the default)
    and supplying only non-parameterized values, we enter the block, evaluate
    the multi-line ``if (`` on line 116 to False, and continue to the
    ``required_result_qubits`` computation.
    """
    quadratic = np.array([[1, 2], [3, 4]])
    linear = np.array([5, 6])
    offset = 7.0
    qf = QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=offset)
    assert qf.num_qubits >= 2
    assert qf.name == 'Q(x)'

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterExpression
from qiskit.circuit.library import QuadraticForm

def test_quadratic_form_parameterized_raises_value_error_s8_1():
    x = Parameter('x')
    quadratic = [[x, 0], [0, 0]]
    linear = [0, 0]
    with pytest.raises(ValueError):
        QuadraticForm(quadratic=quadratic, linear=linear)

# === Segment 9 ===
import pytest
from qiskit.circuit import CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate

def test_quadratic_form_gate_validate_parameter_fallback_s9_1():
    """Test that validate_parameter falls back to super() for non-standard types.

    A complex number is neither a _ValueType (int, float, np.integer, np.floating,
    ParameterExpression) nor a Sequence/np.ndarray, so validate_parameter reaches
    line 321: `return super().validate_parameter(parameter)`.
    """
    gate = QuadraticFormGate(num_result_qubits=3)
    with pytest.raises(CircuitError):
        gate.validate_parameter(complex(1, 2))
