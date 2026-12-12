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

def test_fceg_r1_complex_phase_statevector_identity_s4_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    d = Delay(2, unit='dt')
    U = d.to_matrix()
    out = U @ psi
    np.testing.assert_allclose(out, psi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(out, np.conj(out)), np.outer(psi, np.conj(psi)), rtol=1e-06, atol=1e-07)

def test_fceg_r1_local_unitary_covariance_s4_2():
    rng = np.random.default_rng(23)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_v = V @ rho @ V.conj().T
    U = Delay(4, unit='ms').to_matrix()
    lhs = U @ rho_v @ U.conj().T
    rhs = V @ (U @ rho @ U.conj().T) @ V.conj().T
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_fceg_r1_inverse_roundtrip_and_involution_s4_3():
    d = Delay(7, unit='us')
    inv = d.inverse()
    assert inv is d
    U = d.to_matrix()
    np.testing.assert_allclose(U @ U, np.eye(2, dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U.conj().T, U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_negative_duration_contract_s4_4():
    with pytest.raises(CircuitError) as excinfo:
        Delay(-1)
    assert 'must be positive' in str(excinfo.value)
    with pytest.raises(CircuitError) as excinfo2:
        Delay(-2.5, unit='us')
    assert 'must be positive' in str(excinfo2.value)

def test_fceg_r1_unknown_unit_contract_s4_5():
    with pytest.raises(CircuitError) as excinfo:
        Delay(3, unit='furlong')
    assert 'Unknown unit' in str(excinfo.value)
    d = Delay(3, unit='dt')
    with pytest.raises(CircuitError) as excinfo2:
        d.unit = 'parsec'
    assert 'Unknown unit' in str(excinfo2.value)
    d.unit = 'ns'
    assert d.unit == 'ns'

def test_fceg_r1_dt_integer_contract_s4_6():
    with pytest.raises(CircuitError) as excinfo:
        Delay(2.5, unit='dt')
    assert 'Integer duration' in str(excinfo.value)
    d = Delay(3.0, unit='dt')
    assert d.duration == 3
    assert isinstance(d.duration, int)
    d2 = Delay(2.5, unit='us')
    assert d2.duration == 2.5

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def test_fceg_r1_complex_density_matrix_identity_s5_1():
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    U = Delay(5, unit='us').to_matrix()
    assert U.shape == (d, d)
    out = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0 + 0j, rtol=1e-06, atol=1e-07)

def test_fceg_r1_generic_unitary_identity_matrix_s5_2():
    rng = np.random.default_rng(7)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    D = Delay(3, unit='dt').to_matrix()
    assert D.shape == (d, d)
    np.testing.assert_allclose(D, np.eye(d, dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ D @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_fceg_r1_nonhermitian_operator_identity_s5_3():
    rng = np.random.default_rng(11)
    d = 2
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U = Delay(1, unit='ns').to_matrix()
    assert U.shape == (d, d)
    out = U @ M @ U.conj().T
    np.testing.assert_allclose(out, M, rtol=1e-06, atol=1e-07)
    out_adj = U @ M.conj().T @ U.conj().T
    np.testing.assert_allclose(out_adj, out.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def test_fceg_r2_to_matrix_matches_array_and_identity_s6_1():
    d = Delay(7, unit='dt')
    m1 = d.to_matrix()
    m2 = np.asarray(d, dtype=complex)
    m3 = d.__array__(dtype=complex)
    ref = np.eye(2, dtype=complex)
    np.testing.assert_allclose(m1, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m2, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m3, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m1, m2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m2, m3, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m1 @ m1.conj().T, ref, rtol=1e-12, atol=1e-12)

def test_fceg_r2_inverse_involution_and_identity_s6_2():
    for dur, unit in [(0, 'dt'), (3, 'dt'), (4, 'us'), (2.5, 'ns'), (1.0, 's')]:
        d = Delay(dur, unit=unit)
        inv = d.inverse()
        assert inv is d
        assert inv == d
        assert inv.inverse() is d
        assert inv.inverse() == d
        assert inv.unit == unit
        assert inv.duration == d.duration

def test_fceg_r2_dt_integer_boundary_s6_3():
    d = Delay(5.0, unit='dt')
    assert d.duration == 5
    assert isinstance(d.duration, int)
    with pytest.raises(CircuitError, match="Integer duration is expected for 'dt' unit."):
        Delay(5.5, unit='dt')
    with pytest.raises(CircuitError, match="Integer duration is expected for 'dt' unit."):
        Delay(0.1, unit='dt')
    d2 = Delay(5.5, unit='us')
    assert d2.duration == 5.5
    assert isinstance(d2.duration, float)

def test_fceg_r2_negative_duration_boundary_s6_4():
    with pytest.raises(CircuitError, match='must be positive'):
        Delay(-1, unit='dt')
    with pytest.raises(CircuitError, match='must be positive'):
        Delay(-0.5, unit='us')
    with pytest.raises(CircuitError, match='must be positive'):
        Delay(-3, unit='s')
    assert Delay(0, unit='dt').duration == 0
    assert Delay(0.0, unit='us').duration == 0.0

def test_fceg_r2_unknown_unit_contract_s6_5():
    for bad in ['min', 'hour', 'DT', 'Us', '', 'seconds']:
        with pytest.raises(CircuitError, match='Unknown unit'):
            Delay(1, unit=bad)
    d = Delay(1, unit='dt')
    for bad in ['min', 'hour', 'DT', 'Us', '', 'seconds']:
        with pytest.raises(CircuitError, match='Unknown unit'):
            d.unit = bad
    for good in ['s', 'ms', 'us', 'ns', 'ps', 'dt']:
        d.unit = good
        assert d.unit == good

def test_fceg_r2_validate_parameter_differential_s6_6():
    d_dt = Delay(1, unit='dt')
    d_us = Delay(1, unit='us')
    assert d_dt.validate_parameter(7) == 7
    assert d_us.validate_parameter(7) == 7
    assert d_dt.validate_parameter(7.0) == 7
    assert isinstance(d_dt.validate_parameter(7.0), int)
    with pytest.raises(CircuitError, match="Integer duration is expected for 'dt' unit."):
        d_dt.validate_parameter(7.25)
    assert d_us.validate_parameter(7.25) == 7.25
    with pytest.raises(CircuitError, match='must be positive'):
        d_dt.validate_parameter(-2)
    with pytest.raises(CircuitError, match='must be positive'):
        d_us.validate_parameter(-2.5)
    with pytest.raises(CircuitError, match='Invalid param type'):
        d_dt.validate_parameter('5')
    with pytest.raises(CircuitError, match='Invalid param type'):
        d_dt.validate_parameter([1, 2])

def test_fceg_r2_equality_contract_s6_7():
    a = Delay(3, unit='dt')
    b = Delay(3, unit='dt')
    c = Delay(3, unit='us')
    e = Delay(4, unit='dt')
    assert a == b
    assert not a == c
    assert not a == e
    assert a != c
    assert a != e
    assert a != 'delay'
    assert a != 3
    assert a != None
    assert repr(a) == 'Delay(duration=3[unit=dt])'
    assert repr(c) == 'Delay(duration=3[unit=us])'

def test_fceg_r2_duration_setter_roundtrip_s6_8():
    d = Delay(2, unit='dt')
    d.duration = 9
    assert d.duration == 9
    assert d.params == [9]
    assert d.unit == 'dt'
    assert d == Delay(9, unit='dt')
    assert d != Delay(2, unit='dt')

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.circuit.delay import Delay
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.parameterexpression import ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.circuit import Parameter

def test_fceg_r2_parameter_expression_paths_s7_1():
    d_dt = Delay(1, unit='dt')
    d_us = Delay(1, unit='us')
    p = Parameter('p')
    out = d_dt.validate_parameter(p)
    assert out is p
    bound_int = p.bind({p: 4})
    out = d_dt.validate_parameter(bound_int)
    assert out == 4
    assert isinstance(out, int)
    bound_frac = p.bind({p: 4.5})
    with pytest.raises(CircuitError, match="Integer parameter is required for duration in 'dt' unit."):
        d_dt.validate_parameter(bound_frac)
    out = d_us.validate_parameter(bound_frac)
    assert out == 4.5
    assert isinstance(out, float)
    bound_neg = p.bind({p: -3})
    with pytest.raises(CircuitError, match='must be positive'):
        d_us.validate_parameter(bound_neg)
    bound_cplx = p.bind({p: 1 + 2j})
    with pytest.raises(CircuitError, match='complex in delay'):
        d_us.validate_parameter(bound_cplx)
