# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError

def test_delay_default_unit_is_dt_s0_1_s0_1_s0_1():
    delay = Delay(10)
    assert delay.unit == 'dt'
    assert delay.duration == 10

def test_delay_name_and_num_qubits_s0_2_s0_2_s0_2():
    delay = Delay(5)
    assert delay.name == 'delay'
    assert delay.num_qubits == 1
    assert delay.num_clbits == 0

def test_delay_params_contains_duration_s0_3_s0_3_s0_3():
    delay = Delay(7)
    assert delay.params == [7]

@pytest.mark.parametrize('unit', ['s', 'ms', 'us', 'ns', 'ps', 'dt'])
def test_delay_valid_units_s0_4_s0_4_s0_4(unit):
    delay = Delay(1, unit=unit)
    assert delay.unit == unit

def test_delay_float_duration_with_time_unit_s0_5_s0_5_s0_5():
    delay = Delay(1.5, unit='ns')
    assert delay.duration == 1.5
    assert delay.unit == 'ns'

def test_delay_float_duration_dt_integer_value_converted_to_int_s0_6_s0_6_s0_6():
    delay = Delay(3.0, unit='dt')
    assert delay.duration == 3
    assert isinstance(delay.duration, int)

def test_delay_zero_duration_s0_7_s0_7_s0_7():
    delay = Delay(0)
    assert delay.duration == 0

def test_delay_negative_int_duration_raises_s0_8_s0_8_s0_8():
    with pytest.raises(CircuitError):
        Delay(-1)

def test_delay_negative_float_duration_raises_s0_9_s0_9_s0_9():
    with pytest.raises(CircuitError):
        Delay(-1.5, unit='ns')

def test_delay_non_integer_float_dt_raises_s0_10_s0_10_s0_10():
    with pytest.raises(CircuitError):
        Delay(1.5, unit='dt')

def test_delay_unknown_unit_raises_s0_11_s0_11_s0_11():
    with pytest.raises(CircuitError):
        Delay(1, unit='foo')

def test_delay_invalid_duration_type_raises_s0_12_s0_12_s0_12():
    with pytest.raises(CircuitError):
        Delay('10')

def test_delay_unit_setter_valid_s0_13_s0_13_s0_13():
    delay = Delay(1)
    delay.unit = 'ns'
    assert delay.unit == 'ns'

def test_delay_unit_setter_invalid_raises_s0_14_s0_14_s0_14():
    delay = Delay(1)
    with pytest.raises(CircuitError):
        delay.unit = 'invalid'

def test_delay_duration_setter_s0_15_s0_15_s0_15():
    delay = Delay(1)
    delay.duration = 5
    assert delay.duration == 5
    assert delay.params == [5]

def test_delay_inverse_returns_self_s0_16_s0_16_s0_16():
    delay = Delay(3)
    assert delay.inverse() is delay

def test_delay_inverse_with_annotated_returns_self_s0_17_s0_17_s0_17():
    delay = Delay(3)
    assert delay.inverse(annotated=True) is delay

def test_delay_to_matrix_is_identity_s0_18_s0_18_s0_18():
    delay = Delay(3)
    matrix = delay.to_matrix()
    np.testing.assert_array_equal(matrix, np.eye(2, dtype=complex))

def test_delay_equality_same_s0_19_s0_19_s0_19():
    assert Delay(3, unit='ns') == Delay(3, unit='ns')

def test_delay_equality_different_duration_s0_20_s0_20_s0_20():
    assert Delay(3, unit='ns') != Delay(4, unit='ns')

def test_delay_equality_different_unit_s0_21_s0_21_s0_21():
    assert Delay(3, unit='ns') != Delay(3, unit='us')

def test_delay_equality_with_non_delay_s0_22_s0_22_s0_22():
    assert Delay(3) != 3
    assert Delay(3) != 'delay'

def test_delay_repr_s0_23_s0_23_s0_23():
    delay = Delay(3, unit='ns')
    assert repr(delay) == 'Delay(duration=3[unit=ns])'

def test_delay_parameter_expression_unbound_s0_24_s0_24_s0_24():
    theta = Parameter('theta')
    delay = Delay(theta, unit='ns')
    assert delay.duration is theta
    assert delay.unit == 'ns'

def test_delay_parameter_expression_bound_real_s0_25_s0_25_s0_25():
    theta = Parameter('theta')
    delay = Delay(theta, unit='ns')
    bound = theta.bind({theta: 2.5})
    assert delay.validate_parameter(bound) == 2.5

def test_delay_parameter_expression_bound_dt_integer_s0_26_s0_26_s0_26():
    theta = Parameter('theta')
    delay = Delay(theta, unit='dt')
    bound = theta.bind({theta: 4})
    assert delay.validate_parameter(bound) == 4

def test_delay_parameter_expression_bound_negative_raises_s0_27_s0_27_s0_27():
    theta = Parameter('theta')
    delay = Delay(theta, unit='ns')
    bound = theta.bind({theta: -1.0})
    with pytest.raises(CircuitError):
        delay.validate_parameter(bound)

def test_delay_parameter_expression_bound_dt_non_integer_raises_s0_28_s0_28_s0_28():
    theta = Parameter('theta')
    delay = Delay(theta, unit='dt')
    bound = theta.bind({theta: 1.5})
    with pytest.raises(CircuitError):
        delay.validate_parameter(bound)

def test_delay_parameter_expression_bound_complex_raises_s0_29_s0_29_s0_29():
    theta = Parameter('theta')
    delay = Delay(theta, unit='ns')
    bound = theta.bind({theta: 1 + 2j})
    with pytest.raises(CircuitError):
        delay.validate_parameter(bound)

def test_delay_validate_parameter_int_s0_30_s0_30_s0_30():
    delay = Delay(1)
    assert delay.validate_parameter(5) == 5

def test_delay_validate_parameter_negative_int_raises_s0_31_s0_31_s0_31():
    delay = Delay(1)
    with pytest.raises(CircuitError):
        delay.validate_parameter(-5)

def test_delay_validate_parameter_float_time_unit_s0_32_s0_32_s0_32():
    delay = Delay(1, unit='ns')
    assert delay.validate_parameter(2.5) == 2.5

def test_delay_validate_parameter_float_dt_integer_s0_33_s0_33_s0_33():
    delay = Delay(1, unit='dt')
    assert delay.validate_parameter(2.0) == 2

def test_delay_validate_parameter_float_dt_non_integer_raises_s0_34_s0_34_s0_34():
    delay = Delay(1, unit='dt')
    with pytest.raises(CircuitError):
        delay.validate_parameter(2.5)

def test_delay_validate_parameter_negative_float_raises_s0_35_s0_35_s0_35():
    delay = Delay(1, unit='ns')
    with pytest.raises(CircuitError):
        delay.validate_parameter(-2.5)

def test_delay_validate_parameter_invalid_type_raises_s0_36_s0_36_s0_36():
    delay = Delay(1)
    with pytest.raises(CircuitError):
        delay.validate_parameter('not a number')

def test_delay_validate_parameter_bound_parameter_expression_s0_37_s0_37_s0_37():
    theta = Parameter('theta')
    delay = Delay(1, unit='ns')
    bound = theta.bind({theta: 3.0})
    assert delay.validate_parameter(bound) == 3.0

def test_delay_validate_parameter_unbound_parameter_expression_s0_38_s0_38_s0_38():
    theta = Parameter('theta')
    delay = Delay(1, unit='ns')
    result = delay.validate_parameter(theta)
    assert isinstance(result, ParameterExpression)

def test_delay_validate_parameter_bound_parameter_expression_dt_s0_39_s0_39_s0_39():
    theta = Parameter('theta')
    delay = Delay(1, unit='dt')
    bound = theta.bind({theta: 3})
    assert delay.validate_parameter(bound) == 3

def test_delay_validate_parameter_bound_parameter_expression_dt_non_integer_raises_s0_40_s0_40_s0_40():
    theta = Parameter('theta')
    delay = Delay(1, unit='dt')
    bound = theta.bind({theta: 3.5})
    with pytest.raises(CircuitError):
        delay.validate_parameter(bound)

def test_delay_validate_parameter_bound_parameter_expression_negative_raises_s0_41_s0_41_s0_41():
    theta = Parameter('theta')
    delay = Delay(1, unit='ns')
    bound = theta.bind({theta: -3.0})
    with pytest.raises(CircuitError):
        delay.validate_parameter(bound)

def test_delay_validate_parameter_bound_parameter_expression_complex_raises_s0_42_s0_42_s0_42():
    theta = Parameter('theta')
    delay = Delay(1, unit='ns')
    bound = theta.bind({theta: 1 + 2j})
    with pytest.raises(CircuitError):
        delay.validate_parameter(bound)

def test_delay_expression_duration_valid_s0_43_s0_43_s0_43():
    duration_expr = expr.Value(5, types.Duration())
    delay = Delay(duration_expr)
    assert delay.unit == 'expr'
    assert delay.duration is duration_expr

def test_delay_expression_duration_with_unit_raises_s0_44_s0_44_s0_44():
    duration_expr = expr.Value(5, types.Duration())
    with pytest.raises(CircuitError):
        Delay(duration_expr, unit='ns')

def test_delay_expression_duration_non_const_raises_s0_45_s0_45_s0_45():
    var = expr.Var.new('d', types.Duration())
    with pytest.raises(CircuitError):
        Delay(var)

def test_delay_validate_parameter_expression_valid_s0_46_s0_46_s0_46():
    delay = Delay(1)
    duration_expr = expr.Value(5, types.Duration())
    assert delay.validate_parameter(duration_expr) is duration_expr

def test_delay_validate_parameter_expression_non_const_raises_s0_47_s0_47_s0_47():
    delay = Delay(1)
    var = expr.Var.new('d', types.Duration())
    with pytest.raises(CircuitError):
        delay.validate_parameter(var)
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.classical import expr, types
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError

def test_delay_default_unit_is_dt_s1_1_s0_48_s0_48():
    delay = Delay(5)
    assert delay.unit == 'dt'
    assert delay.duration == 5
    assert delay.params == [5]

def test_delay_explicit_units_accepted_s1_2_s0_49_s0_49():
    for unit in ('s', 'ms', 'us', 'ns', 'ps', 'dt'):
        delay = Delay(1, unit=unit)
        assert delay.unit == unit

def test_delay_unknown_unit_raises_s1_3_s0_50_s0_50():
    with pytest.raises(CircuitError, match='Unknown unit'):
        Delay(1, unit='minutes')

def test_delay_negative_int_raises_s1_4_s0_51_s0_51():
    with pytest.raises(CircuitError, match='must be positive'):
        Delay(-1)

def test_delay_negative_float_raises_s1_5_s0_52_s0_52():
    with pytest.raises(CircuitError, match='must be positive'):
        Delay(-0.5, unit='s')

def test_delay_float_dt_non_integer_raises_s1_6_s0_53_s0_53():
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        Delay(1.5, unit='dt')

def test_delay_float_dt_integer_value_coerced_to_int_s1_7_s0_54_s0_54():
    delay = Delay(3.0, unit='dt')
    assert delay.duration == 3
    assert isinstance(delay.duration, int)

def test_delay_float_non_dt_preserved_s1_8_s0_55_s0_55():
    delay = Delay(1.5, unit='ns')
    assert delay.duration == 1.5
    assert isinstance(delay.duration, float)

def test_delay_invalid_param_type_raises_s1_9_s0_56_s0_56():
    with pytest.raises(CircuitError, match='Invalid param type'):
        Delay('5')

def test_delay_none_param_raises_s1_10_s0_57_s0_57():
    with pytest.raises(CircuitError, match='Invalid param type'):
        Delay(None)

def test_delay_parameter_expression_free_parameters_allowed_s1_11_s0_58_s0_58():
    theta = Parameter('theta')
    delay = Delay(theta)
    assert delay.duration is theta
    assert delay.unit == 'dt'

def test_delay_bound_parameter_expression_real_ok_s1_12_s0_59_s0_59():
    theta = Parameter('theta')
    bound = theta.bind({theta: 2.0})
    delay = Delay(bound, unit='s')
    assert delay.duration == 2.0

def test_delay_bound_parameter_expression_negative_raises_s1_13_s0_60_s0_60():
    theta = Parameter('theta')
    bound = theta.bind({theta: -1.0})
    with pytest.raises(CircuitError, match='must be positive'):
        Delay(bound, unit='s').validate_parameter(bound)

def test_delay_bound_parameter_expression_complex_raises_s1_14_s0_61_s0_61():
    theta = Parameter('theta')
    bound = theta.bind({theta: 1 + 2j})
    with pytest.raises(CircuitError, match='complex'):
        Delay(bound, unit='s').validate_parameter(bound)

def test_delay_bound_parameter_expression_dt_non_integer_raises_s1_15_s0_62_s0_62():
    theta = Parameter('theta')
    bound = theta.bind({theta: 1.5})
    with pytest.raises(CircuitError, match='Integer parameter is required'):
        Delay(bound, unit='dt').validate_parameter(bound)

def test_delay_bound_parameter_expression_dt_integer_ok_s1_16_s0_63_s0_63():
    theta = Parameter('theta')
    bound = theta.bind({theta: 4.0})
    delay = Delay(bound, unit='dt')
    assert delay.duration == 4

def test_delay_expr_duration_non_const_raises_s1_17_s0_64_s0_64():
    var = expr.Var.new('d', types.Duration())
    with pytest.raises(CircuitError, match='must be constant'):
        Delay(var)

def test_delay_unit_setter_valid_s1_18_s0_65_s0_65():
    delay = Delay(1, unit='dt')
    delay.unit = 'ns'
    assert delay.unit == 'ns'

def test_delay_unit_setter_invalid_raises_s1_19_s0_66_s0_66():
    delay = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Unknown unit'):
        delay.unit = 'bogus'

def test_delay_duration_setter_updates_params_s1_20_s0_67_s0_67():
    delay = Delay(1, unit='s')
    delay.duration = 7
    assert delay.duration == 7
    assert delay.params == [7]

def test_delay_inverse_returns_self_s1_21_s0_68_s0_68():
    delay = Delay(3, unit='ns')
    assert delay.inverse() is delay
    assert delay.inverse(annotated=True) is delay

def test_delay_to_matrix_is_identity_s1_22_s0_69_s0_69():
    delay = Delay(2, unit='dt')
    matrix = delay.to_matrix()
    np.testing.assert_array_equal(matrix, np.eye(2, dtype=complex))

def test_delay_equality_same_unit_and_duration_s1_23_s0_70_s0_70():
    assert Delay(3, unit='ns') == Delay(3, unit='ns')

def test_delay_equality_different_unit_s1_24_s0_71_s0_71():
    assert Delay(3, unit='ns') != Delay(3, unit='us')

def test_delay_equality_different_duration_s1_25_s0_72_s0_72():
    assert Delay(3, unit='ns') != Delay(4, unit='ns')

def test_delay_equality_non_delay_s1_26_s0_73_s0_73():
    assert Delay(3, unit='ns') != 3

def test_delay_repr_format_s1_27_s0_74_s0_74():
    delay = Delay(5, unit='ms')
    assert repr(delay) == 'Delay(duration=5[unit=ms])'

def test_delay_num_qubits_and_clbits_s1_28_s0_75_s0_75():
    delay = Delay(1, unit='dt')
    assert delay.num_qubits == 1
    assert delay.num_clbits == 0
    assert delay.name == 'delay'

def test_delay_validate_parameter_direct_int_negative_s1_29_s0_76_s0_76():
    delay = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        delay.validate_parameter(-5)

def test_delay_validate_parameter_direct_expr_non_const_s1_30_s0_77_s0_77():
    delay = Delay(1, unit='dt')
    var = expr.Var.new('d', types.Duration())
    with pytest.raises(CircuitError, match='must be constant'):
        delay.validate_parameter(var)

def test_delay_validate_parameter_direct_parameter_expression_free_s1_31_s0_78_s0_78():
    delay = Delay(1, unit='dt')
    theta = Parameter('theta')
    result = delay.validate_parameter(theta)
    assert result is theta

def test_delay_validate_parameter_direct_parameter_expression_bound_dt_ok_s1_32_s0_79_s0_79():
    delay = Delay(1, unit='dt')
    theta = Parameter('theta')
    bound = theta.bind({theta: 6.0})
    result = delay.validate_parameter(bound)
    assert result == 6
    assert isinstance(result, int)

def test_delay_validate_parameter_direct_parameter_expression_bound_dt_rounding_error_s1_33_s0_80_s0_80():
    delay = Delay(1, unit='dt')
    theta = Parameter('theta')
    bound = theta.bind({theta: 6.0001})
    with pytest.raises(CircuitError, match='Integer parameter is required'):
        delay.validate_parameter(bound)

def test_delay_validate_parameter_direct_parameter_expression_bound_non_dt_s1_34_s0_81_s0_81():
    delay = Delay(1, unit='us')
    theta = Parameter('theta')
    bound = theta.bind({theta: 2.5})
    result = delay.validate_parameter(bound)
    assert result == 2.5

def test_delay_validate_parameter_direct_parameter_expression_bound_negative_s1_35_s0_82_s0_82():
    delay = Delay(1, unit='us')
    theta = Parameter('theta')
    bound = theta.bind({theta: -2.5})
    with pytest.raises(CircuitError, match='must be positive'):
        delay.validate_parameter(bound)

def test_delay_validate_parameter_direct_parameter_expression_bound_complex_s1_36_s0_83_s0_83():
    delay = Delay(1, unit='us')
    theta = Parameter('theta')
    bound = theta.bind({theta: 1 + 1j})
    with pytest.raises(CircuitError, match='complex'):
        delay.validate_parameter(bound)

def test_delay_validate_parameter_direct_float_dt_non_integer_s1_37_s0_84_s0_84():
    delay = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Integer duration is expected'):
        delay.validate_parameter(2.5)

def test_delay_validate_parameter_direct_float_dt_integer_s1_38_s0_85_s0_85():
    delay = Delay(1, unit='dt')
    result = delay.validate_parameter(2.0)
    assert result == 2
    assert isinstance(result, int)

def test_delay_validate_parameter_direct_float_non_dt_s1_39_s0_86_s0_86():
    delay = Delay(1, unit='s')
    result = delay.validate_parameter(2.5)
    assert result == 2.5

def test_delay_validate_parameter_direct_float_negative_s1_40_s0_87_s0_87():
    delay = Delay(1, unit='s')
    with pytest.raises(CircuitError, match='must be positive'):
        delay.validate_parameter(-2.5)

def test_delay_validate_parameter_direct_invalid_type_s1_41_s0_88_s0_88():
    delay = Delay(1, unit='dt')
    with pytest.raises(CircuitError, match='Invalid param type'):
        delay.validate_parameter([1, 2, 3])

def test_delay_zero_duration_allowed_s1_42_s0_89_s0_89():
    delay = Delay(0, unit='dt')
    assert delay.duration == 0

def test_delay_zero_float_duration_allowed_s1_43_s0_90_s0_90():
    delay = Delay(0.0, unit='s')
    assert delay.duration == 0.0

def test_delay_validate_parameter_bound_dt_tight_rounding_tolerance_s1_1_s0_91():
    from qiskit.circuit.delay import Delay
    from qiskit.circuit import Parameter
    from qiskit.circuit.exceptions import CircuitError
    import pytest
    delay = Delay(1, unit='dt')
    theta = Parameter('theta')
    bound = theta.bind({theta: 1.0000001})
    with pytest.raises(CircuitError, match='Integer parameter is required'):
        delay.validate_parameter(bound)

# === Segment 1 ===
def test_delay_to_matrix_returns_complex_dtype_s1_1():
    import numpy as np
    from qiskit.circuit.delay import Delay
    delay = Delay(1, unit='dt')
    matrix = delay.to_matrix()
    assert isinstance(matrix, np.ndarray)
    assert np.iscomplexobj(matrix)
    assert matrix.dtype == complex
