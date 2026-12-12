# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def test_default_unit_is_dt_s0_1():
    d = Delay(5)
    assert d.unit == 'dt'
    assert d.duration == 5
    assert d.params == [5]
    assert d.name == 'delay'
    assert d.num_qubits == 1
    assert d.num_clbits == 0

def test_explicit_units_accepted_s0_2():
    for unit in ('s', 'ms', 'us', 'ns', 'ps', 'dt'):
        d = Delay(3, unit=unit)
        assert d.unit == unit
        assert d.duration == 3

def test_unknown_unit_raises_s0_3():
    with pytest.raises(CircuitError, match='Unknown unit'):
        Delay(1, unit='furlong')

def test_negative_int_duration_raises_s0_4():
    with pytest.raises(CircuitError, match='must be positive'):
        Delay(-1)

def test_negative_float_duration_raises_s0_5():
    with pytest.raises(CircuitError, match='must be positive'):
        Delay(-0.5, unit='s')

def test_float_dt_must_be_integer_valued_s0_6():
    d = Delay(3.0, unit='dt')
    assert d.duration == 3
    assert isinstance(d.duration, int)
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        Delay(3.5, unit='dt')

def test_float_non_dt_kept_as_float_s0_7():
    d = Delay(2.5, unit='ns')
    assert d.duration == 2.5
    assert isinstance(d.duration, float)

def test_invalid_param_type_raises_s0_8():
    with pytest.raises(CircuitError, match='Invalid param type'):
        Delay('not-a-duration')

def test_unit_setter_valid_s0_9():
    d = Delay(1)
    d.unit = 'ns'
    assert d.unit == 'ns'

def test_unit_setter_invalid_s0_10():
    d = Delay(1)
    with pytest.raises(CircuitError, match='Unknown unit'):
        d.unit = 'weeks'

def test_duration_setter_s0_11():
    d = Delay(1)
    d.duration = 7
    assert d.duration == 7
    assert d.params == [7]

def test_duration_setter_negative_raises_s0_12():
    d = Delay(1)
    with pytest.raises(CircuitError, match='must be positive'):
        d.duration = -3

def test_inverse_returns_self_s0_13():
    d = Delay(4, unit='us')
    assert d.inverse() is d
    assert d.inverse(annotated=True) is d

def test_to_matrix_is_identity_s0_14():
    d = Delay(2)
    m = d.to_matrix()
    assert m.shape == (2, 2)
    np.testing.assert_allclose(m, np.eye(2, dtype=complex))
    m2 = d.__array__(dtype=complex)
    np.testing.assert_allclose(m2, np.eye(2, dtype=complex))

def test_eq_same_unit_and_duration_s0_15():
    assert Delay(5, unit='ns') == Delay(5, unit='ns')

def test_eq_different_unit_s0_16():
    assert Delay(5, unit='ns') != Delay(5, unit='us')

def test_eq_different_duration_s0_17():
    assert Delay(5) != Delay(6)

def test_eq_non_delay_s0_18():
    assert Delay(5) != 5
    assert Delay(5) != 'delay'

def test_repr_contains_duration_and_unit_s0_19():
    d = Delay(9, unit='ms')
    r = repr(d)
    assert 'Delay' in r
    assert '9' in r
    assert 'ms' in r

def test_free_parameter_expression_accepted_s0_20():
    theta = Parameter('theta')
    d = Delay(theta)
    assert d.duration is theta
    assert d.unit == 'dt'

def test_expr_non_const_raises_s0_21():
    var = expr.Var.new('d', types.Duration())
    with pytest.raises(CircuitError, match='must be constant'):
        Delay(var)

def test_validate_parameter_int_ok_s0_22():
    d = Delay(1)
    assert d.validate_parameter(10) == 10

def test_validate_parameter_int_negative_s0_23():
    d = Delay(1)
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-2)

def test_validate_parameter_float_dt_integer_s0_24():
    d = Delay(1, unit='dt')
    assert d.validate_parameter(4.0) == 4
    assert isinstance(d.validate_parameter(4.0), int)

def test_validate_parameter_float_dt_non_integer_s0_25():
    d = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        d.validate_parameter(4.25)

def test_validate_parameter_float_non_dt_s0_26():
    d = Delay(1, unit='s')
    assert d.validate_parameter(4.25) == 4.25

def test_validate_parameter_expr_non_const_s0_27():
    d = Delay(1)
    var = expr.Var.new('d', types.Duration())
    with pytest.raises(CircuitError, match='must be constant'):
        d.validate_parameter(var)

def test_validate_parameter_invalid_type_s0_28():
    d = Delay(1)
    with pytest.raises(CircuitError, match='Invalid param type'):
        d.validate_parameter([1, 2, 3])

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def test_validate_arguments_expr_non_const_raises_s1_1():
    """Line 65: non-constant duration expression must raise."""
    var = expr.Var.new('d', types.Duration())
    with pytest.raises(CircuitError, match='must be constant'):
        Delay(var)

def test_validate_arguments_default_unit_is_dt_s1_2():
    """unit=None with numeric duration defaults to 'dt'."""
    d = Delay(5)
    assert d.unit == 'dt'
    assert d.duration == 5

def test_validate_arguments_unknown_unit_raises_s1_3():
    """Unknown unit string must raise."""
    with pytest.raises(CircuitError, match='Unknown unit'):
        Delay(5, unit='furlong')

def test_validate_arguments_valid_si_units_s1_4():
    """All SI-prefixed seconds units are accepted."""
    for u in ('s', 'ms', 'us', 'ns', 'ps', 'dt'):
        d = Delay(3, unit=u)
        assert d.unit == u
        assert d.duration == 3

def test_validate_parameter_int_positive_s1_5():
    """Line 119-124: positive int passes through unchanged."""
    d = Delay(5)
    assert d.validate_parameter(5) == 5
    assert d.validate_parameter(0) == 0

def test_validate_parameter_int_negative_raises_s1_6():
    """Line 120-123: negative int raises."""
    d = Delay(5)
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-1)

def test_validate_parameter_float_positive_dt_s1_7():
    """Line 125-135: float with dt unit must be integral."""
    d = Delay(5, unit='dt')
    assert d.validate_parameter(4.0) == 4
    assert isinstance(d.validate_parameter(4.0), int)

def test_validate_parameter_float_non_integral_dt_raises_s1_8():
    """Line 132-133: non-integral float with dt unit raises."""
    d = Delay(5, unit='dt')
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        d.validate_parameter(4.5)

def test_validate_parameter_float_negative_raises_s1_9():
    """Line 126-129: negative float raises."""
    d = Delay(5, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-2.0)

def test_validate_parameter_float_non_dt_unit_s1_10():
    """Line 135: float with non-dt unit returns float unchanged."""
    d = Delay(5, unit='us')
    assert d.validate_parameter(2.5) == 2.5
    assert isinstance(d.validate_parameter(2.5), float)

def test_validate_parameter_expr_non_const_raises_s1_11():
    """Line 139-140: non-constant expr raises."""
    d = Delay(5)
    var = expr.Var.new('x', types.Duration())
    with pytest.raises(CircuitError, match='must be constant'):
        d.validate_parameter(var)

def test_validate_parameter_parameter_expression_with_free_params_s1_12():
    """Line 142-144: ParameterExpression with free parameters is returned."""
    d = Delay(5)
    p = Parameter('theta')
    pe = p * 2
    assert isinstance(pe, ParameterExpression)
    assert len(pe.parameters) > 0
    assert d.validate_parameter(pe) is pe

def test_validate_parameter_bound_parameter_expression_imag_raises_s1_13():
    """Line 145-146: bound non-real ParameterExpression raises."""
    d = Delay(5)
    p = Parameter('theta')
    pe = p * 1j
    bound = pe.bind({p: 1.0})
    assert len(bound.parameters) == 0
    assert not bound.is_real()
    with pytest.raises(CircuitError):
        d.validate_parameter(bound)

def test_validate_parameter_unsupported_type_raises_s1_14():
    """Unsupported parameter type raises CircuitError."""
    d = Delay(5)
    with pytest.raises(CircuitError):
        d.validate_parameter('not a duration')

def test_inverse_returns_equivalent_delay_s1_15():
    """inverse() returns a Delay with same duration and unit."""
    d = Delay(4, unit='us')
    inv = d.inverse()
    assert isinstance(inv, Delay)
    assert inv.duration == 4
    assert inv.unit == 'us'

def test_to_matrix_identity_shape_s1_16():
    """to_matrix returns 2x2 identity for a Delay."""
    d = Delay(2, unit='dt')
    m = d.to_matrix()
    assert m.shape == (2, 2)
    np.testing.assert_allclose(m, np.eye(2))

def test_unit_setter_and_getter_s1_17():
    """unit property setter updates the stored unit."""
    d = Delay(3, unit='dt')
    assert d.unit == 'dt'
    d.unit = 'ns'
    assert d.unit == 'ns'

def test_duration_setter_and_getter_s1_18():
    """duration property setter updates the stored duration."""
    d = Delay(3, unit='dt')
    assert d.duration == 3
    d.duration = 7
    assert d.duration == 7

def test_duration_setter_negative_raises_s1_19():
    """Setting a negative duration raises."""
    d = Delay(3, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        d.duration = -5

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def test_validate_arguments_unknown_unit_raises_s2_1():
    """Unknown unit string must raise."""
    with pytest.raises(CircuitError, match='Unknown unit'):
        Delay(5, unit='furlong')

def test_validate_arguments_numeric_default_unit_dt_s2_2():
    """Numeric duration with no unit defaults to 'dt'."""
    d = Delay(5)
    assert d.unit == 'dt'
    assert d.duration == 5

@pytest.mark.parametrize('unit', ['s', 'ms', 'us', 'ns', 'ps', 'dt'])
def test_validate_arguments_all_valid_units_s2_3(unit):
    d = Delay(4, unit=unit)
    assert d.unit == unit
    assert d.duration == 4

def test_validate_parameter_int_positive_s2_4():
    d = Delay(5)
    assert d.validate_parameter(5) == 5
    assert d.validate_parameter(0) == 0

def test_validate_parameter_int_negative_raises_s2_5():
    d = Delay(5)
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-1)

def test_validate_parameter_float_positive_dt_s2_6():
    d = Delay(5, unit='dt')
    assert d.validate_parameter(3.0) == 3
    assert isinstance(d.validate_parameter(3.0), int)

def test_validate_parameter_float_non_integer_dt_raises_s2_7():
    d = Delay(5, unit='dt')
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        d.validate_parameter(3.5)

def test_validate_parameter_float_negative_raises_s2_8():
    d = Delay(5, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-2.0)

def test_validate_parameter_float_non_dt_returns_float_s2_9():
    d = Delay(5, unit='us')
    assert d.validate_parameter(2.5) == 2.5
    assert isinstance(d.validate_parameter(2.5), float)

def test_validate_parameter_parameter_expression_with_free_params_s2_10():
    """ParameterExpression with free parameters is returned as-is."""
    d = Delay(5)
    p = Parameter('theta')
    pe = p * 2
    assert isinstance(pe, ParameterExpression)
    assert len(pe.parameters) > 0
    result = d.validate_parameter(pe)
    assert result is pe

def test_validate_parameter_bound_parameter_expression_real_s2_11():
    """Bound ParameterExpression that is real and non-negative is accepted."""
    d = Delay(5)
    p = Parameter('theta')
    pe = p * 2
    bound = pe.bind({p: 3})
    assert len(bound.parameters) == 0
    assert bound.is_real()
    result = d.validate_parameter(bound)
    assert result == bound

def test_validate_parameter_bound_parameter_expression_negative_raises_s2_12():
    """Bound ParameterExpression that is negative must raise."""
    d = Delay(5)
    p = Parameter('theta')
    pe = p * 2
    bound = pe.bind({p: -3})
    assert len(bound.parameters) == 0
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(bound)

def test_validate_parameter_unsupported_type_raises_s2_13():
    """Unsupported parameter type must raise."""
    d = Delay(5)
    with pytest.raises(CircuitError):
        d.validate_parameter('not a duration')

def test_delay_inverse_returns_equivalent_delay_s2_14():
    d = Delay(4, unit='us')
    inv = d.inverse()
    assert isinstance(inv, Delay)
    assert inv.duration == d.duration
    assert inv.unit == d.unit

def test_delay_to_matrix_identity_s2_15():
    d = Delay(2, unit='dt')
    m = d.to_matrix()
    assert m.shape == (2, 2)
    np.testing.assert_allclose(m, np.eye(2))

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def test_validate_parameter_int_positive_returns_same_s3_1():
    d = Delay(5, unit='dt')
    assert d.validate_parameter(5) == 5
    assert d.validate_parameter(0) == 0

def test_validate_parameter_int_negative_raises_s3_2():
    d = Delay(5, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-1)

def test_validate_parameter_float_negative_raises_s3_3():
    d = Delay(5, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-2.5)

def test_validate_parameter_float_dt_integer_ok_s3_4():
    d = Delay(5, unit='dt')
    assert d.validate_parameter(3.0) == 3
    assert isinstance(d.validate_parameter(3.0), int)

def test_validate_parameter_float_dt_noninteger_raises_s3_5():
    d = Delay(5, unit='dt')
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        d.validate_parameter(3.5)

def test_validate_parameter_float_non_dt_returns_float_s3_6():
    d = Delay(5, unit='us')
    assert d.validate_parameter(3.5) == 3.5
    assert isinstance(d.validate_parameter(3.5), float)

def test_validate_parameter_expr_wrong_type_raises_s3_7():
    d = Delay(5, unit='dt')
    bad_expr = expr.lift(5)
    with pytest.raises(CircuitError, match='is not valid'):
        d.validate_parameter(bad_expr)

def test_validate_parameter_parameter_expression_with_free_params_s3_8():
    d = Delay(5, unit='dt')
    p = Parameter('theta')
    pe = p * 2
    assert isinstance(pe, ParameterExpression)
    assert len(pe.parameters) > 0
    result = d.validate_parameter(pe)
    assert result is pe

def test_validate_parameter_bound_parameter_expression_real_s3_9():
    d = Delay(5, unit='dt')
    p = Parameter('theta')
    pe = p * 2
    bound = pe.bind({p: 3})
    assert len(bound.parameters) == 0
    assert bound.is_real()
    result = d.validate_parameter(bound)
    assert result == bound

def test_validate_parameter_bound_parameter_expression_non_real_raises_s3_10():
    d = Delay(5, unit='dt')
    p = Parameter('theta')
    pe = p * 1j
    bound = pe.bind({p: 1})
    assert len(bound.parameters) == 0
    assert not bound.is_real()
    with pytest.raises(CircuitError, match='Bound parameter expression'):
        d.validate_parameter(bound)

def test_validate_arguments_expr_wrong_type_raises_s3_11():
    bad = expr.lift(5)
    with pytest.raises(CircuitError, match="is not valid for 'duration'"):
        Delay(bad)

def test_validate_arguments_numeric_default_unit_dt_s3_12():
    d = Delay(5)
    assert d.unit == 'dt'
    assert d.duration == 5

def test_validate_arguments_numeric_explicit_units_s3_13():
    for unit in ('s', 'ms', 'us', 'ns', 'ps', 'dt'):
        d = Delay(5, unit=unit)
        assert d.unit == unit
        assert d.duration == 5

def test_validate_arguments_unknown_unit_raises_s3_14():
    with pytest.raises(CircuitError, match='Unknown unit'):
        Delay(5, unit='furlong')

def test_inverse_returns_equivalent_delay_s3_15():
    d = Delay(4, unit='us')
    inv = d.inverse()
    assert isinstance(inv, Delay)
    assert inv.duration == d.duration
    assert inv.unit == d.unit

def test_to_matrix_identity_shape_and_values_s3_16():
    d = Delay(2, unit='dt')
    mat = d.to_matrix()
    assert mat.shape == (2, 2)
    np.testing.assert_allclose(mat, np.eye(2))

def test_unit_setter_and_getter_s3_17():
    d = Delay(5, unit='dt')
    assert d.unit == 'dt'
    d.unit = 'us'
    assert d.unit == 'us'

def test_duration_setter_and_getter_s3_18():
    d = Delay(5, unit='dt')
    assert d.duration == 5
    d.duration = 7
    assert d.duration == 7

def test_duration_setter_negative_raises_s3_19():
    d = Delay(5, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        d.duration = -3

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def test_qsc_r1_inverse_returns_self_identity_semantics_s4_1():
    d = Delay(4, unit='us')
    inv = d.inverse()
    assert inv is d
    assert inv == d
    assert inv.unit == 'us'
    assert inv.duration == 4
    assert d.inverse().inverse() is d

def test_qsc_r1_inverse_annotated_flag_ignored_s4_2():
    d = Delay(7, unit='ns')
    assert d.inverse(annotated=True) is d
    assert d.inverse(annotated=False) is d

def test_qsc_r1_to_matrix_exact_identity_complex_s4_3():
    d = Delay(2, unit='dt')
    m = d.to_matrix()
    assert m.shape == (2, 2)
    assert m.dtype == complex
    np.testing.assert_allclose(m, np.eye(2, dtype=complex), rtol=0, atol=0)
    np.testing.assert_allclose(m.imag, np.zeros((2, 2)), rtol=0, atol=0)
    np.testing.assert_allclose(m @ m.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_array_dunder_matches_to_matrix_s4_4():
    d = Delay(3, unit='s')
    a = np.asarray(d)
    b = d.to_matrix()
    np.testing.assert_allclose(a, b, rtol=0, atol=0)
    np.testing.assert_allclose(a, np.eye(2, dtype=complex), rtol=0, atol=0)

def test_qsc_r1_validate_parameter_int_positive_s4_5():
    d = Delay(1, unit='dt')
    assert d.validate_parameter(5) == 5
    assert isinstance(d.validate_parameter(5), int)

def test_qsc_r1_validate_parameter_int_negative_raises_s4_6():
    d = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-1)

def test_qsc_r1_validate_parameter_float_non_dt_keeps_float_s4_7():
    d = Delay(1, unit='us')
    out = d.validate_parameter(2.5)
    assert out == 2.5
    assert isinstance(out, float)

def test_qsc_r1_validate_parameter_float_dt_integer_ok_s4_8():
    d = Delay(1, unit='dt')
    out = d.validate_parameter(3.0)
    assert out == 3
    assert isinstance(out, int)

def test_qsc_r1_validate_parameter_float_dt_fractional_raises_s4_9():
    d = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        d.validate_parameter(2.5)

def test_qsc_r1_validate_parameter_float_negative_raises_s4_10():
    d = Delay(1, unit='us')
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-0.5)

def test_qsc_r1_validate_parameter_bound_parameter_expression_real_s4_11():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: 3.5})
    out = d.validate_parameter(bound)
    assert out == 3.5
    assert isinstance(out, float)

def test_qsc_r1_validate_parameter_bound_parameter_expression_complex_raises_s4_12():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: 1 + 2j})
    with pytest.raises(CircuitError, match='complex'):
        d.validate_parameter(bound)

def test_qsc_r1_validate_parameter_bound_parameter_expression_negative_raises_s4_13():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: -2.0})
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(bound)

def test_qsc_r1_validate_parameter_bound_parameter_expression_dt_fractional_raises_s4_14():
    d = Delay(1, unit='dt')
    p = Parameter('theta')
    bound = p.bind({p: 2.5})
    with pytest.raises(CircuitError, match='Integer parameter is required'):
        d.validate_parameter(bound)

def test_qsc_r1_validate_parameter_free_parameter_expression_passthrough_s4_15():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    out = d.validate_parameter(p)
    assert out is p

def test_qsc_r1_validate_parameter_invalid_type_raises_s4_16():
    d = Delay(1, unit='us')
    with pytest.raises(CircuitError, match='Invalid param type'):
        d.validate_parameter('not-a-duration')

def test_qsc_r1_init_default_unit_dt_s4_17():
    d = Delay(3)
    assert d.unit == 'dt'
    assert d.duration == 3

def test_qsc_r1_init_all_valid_units_s4_18():
    for u in ['s', 'ms', 'us', 'ns', 'ps', 'dt']:
        d = Delay(1, unit=u)
        assert d.unit == u

def test_qsc_r1_init_unknown_unit_raises_s4_19():
    with pytest.raises(CircuitError, match='Unknown unit'):
        Delay(1, unit='furlong')

def test_qsc_r1_init_expr_non_const_raises_s4_20():
    var = expr.Var.new('d', types.Duration())
    e = var
    with pytest.raises(CircuitError, match='must be constant'):
        Delay(e)

def test_qsc_r1_unit_setter_valid_s4_21():
    d = Delay(1, unit='dt')
    d.unit = 'ns'
    assert d.unit == 'ns'

def test_qsc_r1_unit_setter_invalid_raises_s4_22():
    d = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Unknown unit'):
        d.unit = 'bogus'

def test_qsc_r1_duration_setter_updates_params_s4_23():
    d = Delay(1, unit='us')
    d.duration = 9
    assert d.duration == 9
    assert d.params[0] == 9

def test_qsc_r1_eq_same_unit_and_duration_s4_24():
    assert Delay(3, unit='us') == Delay(3, unit='us')

def test_qsc_r1_eq_different_unit_not_equal_s4_25():
    assert Delay(3, unit='us') != Delay(3, unit='ns')

def test_qsc_r1_eq_different_duration_not_equal_s4_26():
    assert Delay(3, unit='us') != Delay(4, unit='us')

def test_qsc_r1_eq_non_delay_not_equal_s4_27():
    assert Delay(3, unit='us') != 3
    assert Delay(3, unit='us') != 'delay'

def test_qsc_r1_repr_exact_format_s4_28():
    d = Delay(4, unit='us')
    assert repr(d) == 'Delay(duration=4[unit=us])'

def test_qsc_r1_repr_default_unit_s4_29():
    d = Delay(2)
    assert repr(d) == 'Delay(duration=2[unit=dt])'

def test_qsc_r1_broadcast_arguments_missing_cargs_raises_s4_30():
    d = Delay(3, unit='dt')
    with pytest.raises(TypeError):
        d.broadcast_arguments([(0,)])

def test_qsc_r1_instruction_metadata_s4_31():
    d = Delay(1, unit='dt')
    assert d.name == 'delay'
    assert d.num_qubits == 1
    assert d.num_clbits == 0
    assert d.params == [1]

def test_qsc_r1_to_matrix_basis_change_invariance_s4_32():
    d = Delay(5, unit='us')
    U = d.to_matrix()
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    np.testing.assert_allclose(V @ U @ V.conj().T, U, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(V @ U @ V.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def _make_duration_expr(value):
    """Build a Duration-typed classical expression using the available API."""
    if hasattr(expr, 'Const'):
        return expr.Const(value, types.Duration())
    if hasattr(expr, 'Value'):
        return expr.Value(value, types.Duration())
    return expr.Cast(expr.Value(value, types.Int()), types.Duration())

def _make_int_expr(value):
    if hasattr(expr, 'Const'):
        return expr.Const(value, types.Int())
    if hasattr(expr, 'Value'):
        return expr.Value(value, types.Int())
    raise RuntimeError('No expression constructor available')

def test_qsc_r1_validate_parameter_expr_duration_ok_s5_1():
    d = Delay(1, unit='us')
    e = _make_duration_expr(5)
    out = d.validate_parameter(e)
    assert out is e

def test_qsc_r1_init_expr_duration_sets_expr_unit_s5_2():
    e = _make_duration_expr(4)
    d = Delay(e)
    assert d.unit == 'expr'
    assert d.duration is e

def test_qsc_r1_init_expr_with_unit_raises_s5_3():
    e = _make_duration_expr(4)
    with pytest.raises(CircuitError, match='must not be specified'):
        Delay(e, unit='us')

def test_qsc_r1_broadcast_arguments_single_qubit_s5_4():
    d = Delay(3, unit='dt')
    gen = d.broadcast_arguments([(0,)], [])
    out = list(gen)
    assert len(out) == 1
    item = out[0]
    assert len(item) == 2
    qargs, cargs = item
    assert qargs == [0]
    assert cargs == []

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def _duration_expr(value):
    """Build a constant Duration-typed classical expression."""
    return expr.Value(value, types.Duration())

def test_qsc_r2_validate_parameter_int_positive_exact_s6_1():
    d = Delay(3, unit='dt')
    assert d.validate_parameter(0) == 0
    assert d.validate_parameter(7) == 7
    assert isinstance(d.validate_parameter(7), int)

def test_qsc_r2_validate_parameter_int_negative_raises_exact_message_s6_2():
    d = Delay(3, unit='dt')
    with pytest.raises(CircuitError) as exc:
        d.validate_parameter(-1)
    assert 'Duration for Delay instruction must be positive. Found -1' in str(exc.value)

def test_qsc_r2_validate_parameter_float_dt_integer_ok_s6_3():
    d = Delay(3, unit='dt')
    out = d.validate_parameter(5.0)
    assert out == 5
    assert isinstance(out, int)

def test_qsc_r2_validate_parameter_float_dt_noninteger_raises_s6_4():
    d = Delay(3, unit='dt')
    with pytest.raises(CircuitError) as exc:
        d.validate_parameter(2.5)
    assert "Integer duration is expected for 'dt' unit." in str(exc.value)

def test_qsc_r2_validate_parameter_float_negative_raises_s6_5():
    d = Delay(3, unit='us')
    with pytest.raises(CircuitError) as exc:
        d.validate_parameter(-0.5)
    assert 'Duration for Delay instruction must be positive. Found -0.5' in str(exc.value)

def test_qsc_r2_validate_parameter_float_non_dt_returns_float_s6_6():
    d = Delay(3, unit='us')
    out = d.validate_parameter(2.5)
    assert out == 2.5
    assert isinstance(out, float)

def test_qsc_r2_validate_parameter_expr_duration_ok_s6_7():
    d = Delay(3, unit='dt')
    e = _duration_expr(4)
    out = d.validate_parameter(e)
    assert out is e

def test_qsc_r2_validate_parameter_bound_parameter_real_ok_s6_8():
    d = Delay(3, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: 2.5})
    out = d.validate_parameter(bound)
    assert out == 2.5
    assert isinstance(out, float)

def test_qsc_r2_validate_parameter_bound_parameter_dt_integer_ok_s6_9():
    d = Delay(3, unit='dt')
    p = Parameter('theta')
    bound = p.bind({p: 4.0})
    out = d.validate_parameter(bound)
    assert out == 4
    assert isinstance(out, int)

def test_qsc_r2_validate_parameter_bound_parameter_dt_noninteger_raises_s6_10():
    d = Delay(3, unit='dt')
    p = Parameter('theta')
    bound = p.bind({p: 2.5})
    with pytest.raises(CircuitError) as exc:
        d.validate_parameter(bound)
    assert "Integer parameter is required for duration in 'dt' unit." in str(exc.value)

def test_qsc_r2_validate_parameter_bound_parameter_negative_raises_s6_11():
    d = Delay(3, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: -1.5})
    with pytest.raises(CircuitError) as exc:
        d.validate_parameter(bound)
    assert 'Duration for Delay instruction must be positive. Found -1.5' in str(exc.value)

def test_qsc_r2_validate_parameter_free_parameter_returns_expression_s6_12():
    d = Delay(3, unit='us')
    p = Parameter('theta')
    out = d.validate_parameter(p)
    assert isinstance(out, ParameterExpression)
    assert out.parameters == {p}

def test_qsc_r2_validate_parameter_invalid_type_raises_s6_13():
    d = Delay(3, unit='us')
    with pytest.raises(CircuitError) as exc:
        d.validate_parameter('not-a-duration')
    assert 'Invalid param type' in str(exc.value)

def test_qsc_r2_validate_arguments_default_unit_dt_s6_14():
    duration, unit = Delay._validate_arguments(5, None)
    assert duration == 5
    assert unit == 'dt'

def test_qsc_r2_validate_arguments_known_units_s6_15():
    for u in ('s', 'ms', 'us', 'ns', 'ps', 'dt'):
        duration, unit = Delay._validate_arguments(5, u)
        assert duration == 5
        assert unit == u

def test_qsc_r2_validate_arguments_unknown_unit_raises_s6_16():
    with pytest.raises(CircuitError) as exc:
        Delay._validate_arguments(5, 'fortnight')
    assert 'Unknown unit fortnight is specified.' in str(exc.value)

def test_qsc_r2_validate_arguments_expr_with_unit_raises_s6_17():
    e = _duration_expr(4)
    with pytest.raises(CircuitError) as exc:
        Delay._validate_arguments(e, 'us')
    assert "Argument 'unit' must not be specified for a duration expression." in str(exc.value)

def test_qsc_r2_validate_arguments_expr_ok_sets_unit_expr_s6_18():
    e = _duration_expr(4)
    duration, unit = Delay._validate_arguments(e, None)
    assert duration is e
    assert unit == 'expr'

def test_qsc_r2_unit_setter_valid_units_s6_19():
    d = Delay(3, unit='dt')
    for u in ('s', 'ms', 'us', 'ns', 'ps', 'dt'):
        d.unit = u
        assert d.unit == u

def test_qsc_r2_unit_setter_invalid_raises_s6_20():
    d = Delay(3, unit='dt')
    with pytest.raises(CircuitError) as exc:
        d.unit = 'weeks'
    assert 'Unknown unit weeks is specified.' in str(exc.value)

def test_qsc_r2_duration_setter_getter_roundtrip_s6_21():
    d = Delay(3, unit='dt')
    d.duration = 9
    assert d.duration == 9
    assert d.params[0] == 9

def test_qsc_r2_inverse_returns_self_identity_s6_22():
    d = Delay(4, unit='us')
    inv = d.inverse()
    assert inv is d
    assert d.inverse(annotated=True) is d

def test_qsc_r2_to_matrix_is_identity_exact_s6_23():
    d = Delay(2, unit='dt')
    m = d.to_matrix()
    np.testing.assert_allclose(m, np.eye(2, dtype=complex), rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(d, dtype=complex), np.eye(2, dtype=complex), rtol=0, atol=0)

def test_qsc_r2_eq_same_unit_and_duration_s6_24():
    a = Delay(4, unit='us')
    b = Delay(4, unit='us')
    assert a == b
    assert not a != b

def test_qsc_r2_eq_different_unit_not_equal_s6_25():
    a = Delay(4, unit='us')
    b = Delay(4, unit='ns')
    assert a != b

def test_qsc_r2_eq_different_duration_not_equal_s6_26():
    a = Delay(4, unit='us')
    b = Delay(5, unit='us')
    assert a != b

def test_qsc_r2_eq_non_delay_not_equal_s6_27():
    a = Delay(4, unit='us')
    assert a != 'delay'

def test_qsc_r2_repr_exact_format_s6_28():
    d = Delay(4, unit='us')
    assert repr(d) == 'Delay(duration=4[unit=us])'

def test_qsc_r2_constructor_negative_duration_raises_s6_29():
    with pytest.raises(CircuitError) as exc:
        Delay(-1, unit='dt')
    assert 'Duration for Delay instruction must be positive. Found -1' in str(exc.value)

def test_qsc_r2_constructor_float_dt_noninteger_raises_s6_30():
    with pytest.raises(CircuitError) as exc:
        Delay(2.5, unit='dt')
    assert "Integer duration is expected for 'dt' unit." in str(exc.value)

def test_qsc_r2_constructor_unknown_unit_raises_s6_31():
    with pytest.raises(CircuitError) as exc:
        Delay(3, unit='parsec')
    assert 'Unknown unit parsec is specified.' in str(exc.value)

def test_qsc_r2_constructor_expr_with_unit_raises_s6_32():
    e = _duration_expr(4)
    with pytest.raises(CircuitError) as exc:
        Delay(e, unit='us')
    assert "Argument 'unit' must not be specified for a duration expression." in str(exc.value)

def test_qsc_r2_constructor_expr_sets_unit_expr_s6_33():
    e = _duration_expr(4)
    d = Delay(e)
    assert d.unit == 'expr'
    assert d.duration is e

def test_qsc_r2_constructor_default_unit_is_dt_s6_34():
    d = Delay(5)
    assert d.unit == 'dt'
    assert d.duration == 5

def test_qsc_r2_constructor_float_non_dt_preserved_s6_35():
    d = Delay(2.5, unit='us')
    assert d.duration == 2.5
    assert isinstance(d.duration, float)

def test_qsc_r2_constructor_float_dt_integer_coerced_to_int_s6_36():
    d = Delay(5.0, unit='dt')
    assert d.duration == 5
    assert isinstance(d.duration, int)

def test_qsc_r2_constructor_free_parameter_kept_as_expression_s6_37():
    p = Parameter('theta')
    d = Delay(p, unit='us')
    assert isinstance(d.duration, ParameterExpression)
    assert d.duration.parameters == {p}

def test_qsc_r2_constructor_invalid_type_raises_s6_38():
    with pytest.raises(CircuitError) as exc:
        Delay('nope', unit='us')
    assert 'Invalid param type' in str(exc.value)

def test_qsc_r2_broadcast_arguments_missing_cargs_raises_s6_39():
    d = Delay(3, unit='dt')
    with pytest.raises(TypeError):
        d.broadcast_arguments([(0,)])

def test_qsc_r2_to_matrix_agrees_with_identity_action_on_superposition_s6_40():
    d = Delay(7, unit='ns')
    U = d.to_matrix()
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2.0)
    out = U @ plus
    np.testing.assert_allclose(out, plus, rtol=1e-12, atol=1e-12)
    plus_i = np.array([1.0, 1j], dtype=complex) / np.sqrt(2.0)
    np.testing.assert_allclose(U @ plus_i, plus_i, rtol=1e-12, atol=1e-12)

def test_qsc_r2_to_matrix_unitary_and_hermitian_invariants_s6_41():
    d = Delay(11, unit='ps')
    U = d.to_matrix()
    d_dim = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d_dim), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U, U.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U @ U, np.eye(d_dim), rtol=1e-12, atol=1e-12)

def test_qsc_r2_inverse_roundtrip_identity_on_state_s6_42():
    d = Delay(6, unit='us')
    U = d.to_matrix()
    U_inv = d.inverse().to_matrix()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(U_inv @ (U @ psi), psi, rtol=1e-12, atol=1e-12)

def test_qsc_r2_eq_ignores_annotated_and_identity_of_inverse_s6_43():
    a = Delay(4, unit='us')
    b = a.inverse()
    assert a == b
    assert b == a

def test_qsc_r2_duration_setter_does_not_revalidate_but_reflects_value_s6_44():
    d = Delay(3, unit='dt')
    d.duration = 12
    assert d.params == [12]
    assert d.duration == 12

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def _duration_expr_s7(value):
    """Build a constant Duration-typed classical expression."""
    return expr.Value(value, types.Duration())

def _int_expr(value):
    """Build a constant integer-typed classical expression (Uint is the available int type)."""
    return expr.Value(value, types.Uint(32))

def test_qsc_r2_validate_parameter_expr_wrong_type_raises_s7_1():
    d = Delay(3, unit='dt')
    bad = _int_expr(4)
    with pytest.raises(CircuitError) as exc:
        d.validate_parameter(bad)
    assert 'is not valid' in str(exc.value)

def test_qsc_r2_validate_arguments_expr_wrong_type_raises_s7_2():
    bad = _int_expr(4)
    with pytest.raises(CircuitError) as exc:
        Delay._validate_arguments(bad, None)
    assert "is not valid for 'duration'." in str(exc.value)

def test_qsc_r2_constructor_bound_parameter_dt_integer_ok_s7_3():
    p = Parameter('theta')
    d = Delay(p.bind({p: 4.0}), unit='dt')
    assert d.duration == 4
    assert int(d.duration) == 4
    assert float(d.duration) == 4.0
