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

def test_qsc_r1_inverse_returns_self_identity_s4_1():
    d = Delay(4, unit='us')
    inv = d.inverse()
    assert inv is d
    assert inv.inverse() is d
    assert d.inverse(annotated=True) is d

def test_qsc_r1_inverse_preserves_duration_and_unit_s4_2():
    d = Delay(7, unit='ns')
    inv = d.inverse()
    assert inv.duration == 7
    assert inv.unit == 'ns'
    assert inv == d

def test_qsc_r1_to_matrix_exact_identity_s4_3():
    d = Delay(2, unit='dt')
    m = d.to_matrix()
    np.testing.assert_allclose(m, np.eye(2, dtype=complex), rtol=1e-12, atol=1e-12)
    assert m[0, 0] == 1 + 0j
    assert m[1, 1] == 1 + 0j
    assert m[0, 1] == 0 + 0j
    assert m[1, 0] == 0 + 0j

def test_qsc_r1_array_dunder_matches_to_matrix_s4_4():
    d = Delay(3, unit='us')
    a = np.asarray(d)
    b = d.to_matrix()
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a, np.eye(2, dtype=complex), rtol=1e-12, atol=1e-12)

def test_qsc_r1_to_matrix_is_unitary_and_hermitian_s4_5():
    d = Delay(5, unit='s')
    m = d.to_matrix()
    np.testing.assert_allclose(m @ m.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m, m.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_validate_parameter_int_positive_s4_6():
    d = Delay(1, unit='dt')
    assert d.validate_parameter(5) == 5
    assert d.validate_parameter(0) == 0

def test_qsc_r1_validate_parameter_int_negative_raises_s4_7():
    d = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-1)

def test_qsc_r1_validate_parameter_float_dt_integer_ok_s4_8():
    d = Delay(1, unit='dt')
    assert d.validate_parameter(4.0) == 4
    assert isinstance(d.validate_parameter(4.0), int)

def test_qsc_r1_validate_parameter_float_dt_fractional_raises_s4_9():
    d = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        d.validate_parameter(2.5)

def test_qsc_r1_validate_parameter_float_non_dt_fractional_ok_s4_10():
    d = Delay(1, unit='us')
    out = d.validate_parameter(2.5)
    assert out == 2.5
    assert isinstance(out, float)

def test_qsc_r1_validate_parameter_float_negative_raises_s4_11():
    d = Delay(1, unit='us')
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-0.5)

def test_qsc_r1_validate_parameter_bound_parameter_real_ok_s4_12():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: 3.5})
    out = d.validate_parameter(bound)
    assert out == 3.5

def test_qsc_r1_validate_parameter_bound_parameter_complex_raises_s4_13():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: 1 + 2j})
    with pytest.raises(CircuitError, match='complex'):
        d.validate_parameter(bound)

def test_qsc_r1_validate_parameter_bound_parameter_negative_raises_s4_14():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: -2.0})
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(bound)

def test_qsc_r1_validate_parameter_bound_parameter_dt_fractional_raises_s4_15():
    d = Delay(1, unit='dt')
    p = Parameter('theta')
    bound = p.bind({p: 2.5})
    with pytest.raises(CircuitError, match='Integer parameter is required'):
        d.validate_parameter(bound)

def test_qsc_r1_validate_parameter_bound_parameter_dt_integer_ok_s4_16():
    d = Delay(1, unit='dt')
    p = Parameter('theta')
    bound = p.bind({p: 4.0})
    out = d.validate_parameter(bound)
    assert out == 4
    assert isinstance(out, int)

def test_qsc_r1_validate_parameter_free_parameter_returns_expression_s4_17():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    out = d.validate_parameter(p)
    assert out is p

def test_qsc_r1_validate_parameter_invalid_type_raises_s4_18():
    d = Delay(1, unit='us')
    with pytest.raises(CircuitError, match='Invalid param type'):
        d.validate_parameter('not-a-duration')

def test_qsc_r1_init_default_unit_dt_s4_19():
    d = Delay(3)
    assert d.unit == 'dt'
    assert d.duration == 3

def test_qsc_r1_init_explicit_units_s4_20():
    for u in ('s', 'ms', 'us', 'ns', 'ps', 'dt'):
        d = Delay(2, unit=u)
        assert d.unit == u

def test_qsc_r1_init_unknown_unit_raises_s4_21():
    with pytest.raises(CircuitError, match='Unknown unit'):
        Delay(2, unit='furlong')

def test_qsc_r1_unit_setter_valid_s4_22():
    d = Delay(2, unit='dt')
    d.unit = 'ns'
    assert d.unit == 'ns'

def test_qsc_r1_unit_setter_invalid_raises_s4_23():
    d = Delay(2, unit='dt')
    with pytest.raises(CircuitError, match='Unknown unit'):
        d.unit = 'parsec'

def test_qsc_r1_duration_setter_updates_params_s4_24():
    d = Delay(2, unit='dt')
    d.duration = 9
    assert d.duration == 9
    assert d.params[0] == 9

def test_qsc_r1_eq_same_unit_and_duration_s4_25():
    assert Delay(3, unit='us') == Delay(3, unit='us')

def test_qsc_r1_eq_different_unit_not_equal_s4_26():
    assert Delay(3, unit='us') != Delay(3, unit='ns')

def test_qsc_r1_eq_different_duration_not_equal_s4_27():
    assert Delay(3, unit='us') != Delay(4, unit='us')

def test_qsc_r1_eq_non_delay_not_equal_s4_28():
    assert Delay(3, unit='us') != 3

def test_qsc_r1_repr_exact_format_s4_29():
    d = Delay(4, unit='us')
    assert repr(d) == 'Delay(duration=4[unit=us])'

def test_qsc_r1_repr_dt_default_s4_30():
    d = Delay(2)
    assert repr(d) == 'Delay(duration=2[unit=dt])'

def test_qsc_r1_broadcast_arguments_single_qubit_s4_31():
    d = Delay(3, unit='dt')
    gen = d.broadcast_arguments([(0,)], [])
    results = list(gen)
    assert len(results) == 1
    qargs, cargs = results[0]
    assert list(qargs) == [0]
    assert list(cargs) == []

def test_qsc_r1_broadcast_arguments_missing_cargs_raises_s4_32():
    d = Delay(3, unit='dt')
    with pytest.raises(TypeError):
        d.broadcast_arguments([(0,)])

def test_qsc_r1_instruction_metadata_s4_33():
    d = Delay(1, unit='dt')
    assert d.name == 'delay'
    assert d.num_qubits == 1
    assert d.num_clbits == 0
    assert d.params == [1]

def test_qsc_r1_inverse_involution_roundtrip_s4_34():
    d = Delay(6, unit='ms')
    assert d.inverse().inverse() is d
    np.testing.assert_allclose(d.inverse().to_matrix(), d.to_matrix(), rtol=1e-12, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def _const(value, type_):
    """Build a constant expression node across qiskit versions."""
    if hasattr(expr, 'Const'):
        return expr.Const(value, type_)
    if hasattr(expr, 'Value'):
        return expr.Value(value, type_)
    raise AttributeError('No constant expression constructor available')

def test_qsc_r1_validate_parameter_expr_duration_ok_s5_1():
    d = Delay(1, unit='dt')
    e = _const(5, types.Duration())
    out = d.validate_parameter(e)
    assert out is e

def test_qsc_r1_init_expr_duration_sets_expr_unit_s5_2():
    e = _const(5, types.Duration())
    d = Delay(e)
    assert d.unit == 'expr'
    assert d.duration is e

def test_qsc_r1_init_expr_with_unit_raises_s5_3():
    e = _const(5, types.Duration())
    with pytest.raises(CircuitError, match='must not be specified'):
        Delay(e, unit='us')

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def test_qsc_r2_validate_parameter_int_positive_s6_1():
    d = Delay(1)
    assert d.validate_parameter(0) == 0
    assert d.validate_parameter(5) == 5
    assert d.validate_parameter(123456) == 123456

def test_qsc_r2_validate_parameter_int_negative_raises_s6_2():
    d = Delay(1)
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-1)
    with pytest.raises(CircuitError, match='Found -7'):
        d.validate_parameter(-7)

def test_qsc_r2_validate_parameter_float_dt_integer_s6_3():
    d = Delay(1, unit='dt')
    assert d.validate_parameter(3.0) == 3
    assert isinstance(d.validate_parameter(3.0), int)

def test_qsc_r2_validate_parameter_float_dt_noninteger_raises_s6_4():
    d = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        d.validate_parameter(3.5)

def test_qsc_r2_validate_parameter_float_non_dt_s6_5():
    d = Delay(1, unit='us')
    assert d.validate_parameter(3.5) == 3.5
    assert d.validate_parameter(0.0) == 0.0

def test_qsc_r2_validate_parameter_float_negative_raises_s6_6():
    d = Delay(1, unit='us')
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(-2.5)

def test_qsc_r2_validate_parameter_parameter_expression_free_s6_7():
    d = Delay(1)
    p = Parameter('theta')
    out = d.validate_parameter(p)
    assert isinstance(out, ParameterExpression)
    assert out.parameters == {p}

def test_qsc_r2_validate_parameter_parameter_expression_bound_real_s6_8():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: 2.5})
    out = d.validate_parameter(bound)
    assert float(out) == 2.5

def test_qsc_r2_validate_parameter_parameter_expression_bound_complex_raises_s6_9():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: 1 + 2j})
    with pytest.raises(CircuitError, match='complex'):
        d.validate_parameter(bound)

def test_qsc_r2_validate_parameter_parameter_expression_bound_negative_raises_s6_10():
    d = Delay(1, unit='us')
    p = Parameter('theta')
    bound = p.bind({p: -3.0})
    with pytest.raises(CircuitError, match='must be positive'):
        d.validate_parameter(bound)

def test_qsc_r2_validate_parameter_parameter_expression_dt_integer_s6_11():
    d = Delay(1, unit='dt')
    p = Parameter('theta')
    bound = p.bind({p: 4.0})
    out = d.validate_parameter(bound)
    assert out == 4
    assert isinstance(out, int)

def test_qsc_r2_validate_parameter_parameter_expression_dt_noninteger_raises_s6_12():
    d = Delay(1, unit='dt')
    p = Parameter('theta')
    bound = p.bind({p: 4.5})
    with pytest.raises(CircuitError, match='Integer parameter is required'):
        d.validate_parameter(bound)

def test_qsc_r2_validate_parameter_invalid_type_raises_s6_13():
    d = Delay(1)
    with pytest.raises(CircuitError, match='Invalid param type'):
        d.validate_parameter('not-a-duration')
    with pytest.raises(CircuitError, match='Invalid param type'):
        d.validate_parameter([1, 2, 3])

def test_qsc_r2_validate_arguments_default_unit_dt_s6_14():
    dur, unit = Delay._validate_arguments(5, None)
    assert dur == 5
    assert unit == 'dt'

def test_qsc_r2_validate_arguments_explicit_units_s6_15():
    for u in ('s', 'ms', 'us', 'ns', 'ps', 'dt'):
        dur, unit = Delay._validate_arguments(3, u)
        assert dur == 3
        assert unit == u

def test_qsc_r2_validate_arguments_unknown_unit_raises_s6_16():
    with pytest.raises(CircuitError, match='Unknown unit'):
        Delay._validate_arguments(3, 'fortnight')

def test_qsc_r2_unit_setter_valid_s6_17():
    d = Delay(1, unit='dt')
    for u in ('s', 'ms', 'us', 'ns', 'ps', 'dt'):
        d.unit = u
        assert d.unit == u

def test_qsc_r2_unit_setter_invalid_raises_s6_18():
    d = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Unknown unit'):
        d.unit = 'bogus'

def test_qsc_r2_duration_setter_s6_19():
    d = Delay(1, unit='us')
    d.duration = 7
    assert d.duration == 7
    assert d.params[0] == 7

def test_qsc_r2_inverse_returns_self_s6_20():
    d = Delay(4, unit='us')
    assert d.inverse() is d
    assert d.inverse(annotated=True) is d

def test_qsc_r2_to_matrix_identity_s6_21():
    d = Delay(2, unit='dt')
    m = d.to_matrix()
    np.testing.assert_allclose(m, np.eye(2, dtype=complex), rtol=1e-12, atol=1e-12)
    m2 = np.asarray(d)
    np.testing.assert_allclose(m2, np.eye(2, dtype=complex), rtol=1e-12, atol=1e-12)

def test_qsc_r2_eq_and_repr_s6_22():
    a = Delay(3, unit='us')
    b = Delay(3, unit='us')
    c = Delay(3, unit='ns')
    assert a == b
    assert not a == c
    assert not a == 'not-a-delay'
    assert repr(a) == 'Delay(duration=3[unit=us])'

def test_qsc_r2_delay_identity_action_on_superposition_s6_23():
    """Delay is identity: acting on |+> and |+i> must leave them invariant."""
    d = Delay(5, unit='dt')
    U = d.to_matrix()
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    plusi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(U @ plus, plus, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U @ plusi, plusi, rtol=1e-12, atol=1e-12)

def test_qsc_r2_delay_unitary_invariants_s6_24():
    d = Delay(7, unit='ns')
    U = d.to_matrix()
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U, U.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U, U.T, rtol=1e-12, atol=1e-12)
    assert abs(np.trace(U) - 2) < 1e-12

def test_qsc_r2_delay_heisenberg_pauli_transfer_s6_25():
    """For identity U, Heisenberg transfer of any Pauli P is P itself."""
    d = Delay(1, unit='dt')
    U = d.to_matrix()
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for name, P in paulis.items():
        transferred = U.conj().T @ P @ U
        np.testing.assert_allclose(transferred, P, rtol=1e-12, atol=1e-12)

def test_qsc_r2_delay_hilbert_schmidt_overlap_with_identity_s6_26():
    d = Delay(9, unit='ps')
    U = d.to_matrix()
    I = np.eye(2, dtype=complex)
    overlap = abs(np.trace(I.conj().T @ U)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_delay_roundtrip_inverse_identity_s6_27():
    """inverse() returns self, so applying twice is still identity."""
    d = Delay(4, unit='us')
    U1 = d.inverse().to_matrix()
    U2 = d.inverse().inverse().to_matrix()
    np.testing.assert_allclose(U1, U2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U1 @ U2, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_delay_equality_ignores_duration_value_s6_28():
    """__eq__ compares unit and parameters; different durations differ."""
    a = Delay(1, unit='dt')
    b = Delay(2, unit='dt')
    assert not a == b
    c = Delay(1, unit='dt')
    assert a == c

def test_qsc_r2_delay_parameter_expression_roundtrip_s6_29():
    """Bound ParameterExpression duration should be usable and equal to float."""
    p = Parameter('t')
    d = Delay(p, unit='us')
    assert d.duration is p
    bound = p.bind({p: 3.0})
    d2 = Delay(bound, unit='us')
    assert float(d2.duration) == 3.0

def test_qsc_r2_delay_boundary_zero_duration_s6_30():
    d = Delay(0, unit='dt')
    assert d.duration == 0
    np.testing.assert_allclose(d.to_matrix(), np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_delay_float_dt_boundary_exact_integer_s6_31():
    d = Delay(1, unit='dt')
    out = d.validate_parameter(4.0)
    assert out == 4 and isinstance(out, int)

def test_qsc_r2_delay_float_dt_boundary_just_off_integer_s6_32():
    d = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        d.validate_parameter(4.0000001)

def test_qsc_r2_delay_parameter_expression_dt_boundary_rounding_s6_33():
    """Bound ParameterExpression with dt unit: rounding error > 1e-15 raises."""
    d = Delay(1, unit='dt')
    p = Parameter('t')
    bound = p.bind({p: 4.0 + 1e-12})
    with pytest.raises(CircuitError, match='Integer parameter is required'):
        d.validate_parameter(bound)

def test_qsc_r2_delay_parameter_expression_dt_exact_integer_s6_34():
    d = Delay(1, unit='dt')
    p = Parameter('t')
    bound = p.bind({p: 4.0})
    out = d.validate_parameter(bound)
    assert out == 4 and isinstance(out, int)

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def _duration_const(value):
    """Build a constant Duration expression using the available API."""
    if hasattr(expr, 'Const'):
        return expr.Const(value, types.Duration())
    if hasattr(expr, 'Value'):
        return expr.Value(value, types.Duration())
    raise RuntimeError('No constant expression constructor available')

def _int_const(value):
    if hasattr(expr, 'Const'):
        return expr.Const(value, types.Int())
    if hasattr(expr, 'Value'):
        return expr.Value(value, types.Int())
    raise RuntimeError('No constant expression constructor available')

def test_qsc_r2_validate_parameter_expr_duration_const_s7_1():
    d = Delay(1)
    e = _duration_const(5)
    out = d.validate_parameter(e)
    assert out is e

def test_qsc_r2_validate_arguments_expr_with_unit_raises_s7_2():
    e = _duration_const(5)
    with pytest.raises(CircuitError, match='must not be specified'):
        Delay._validate_arguments(e, 'us')
