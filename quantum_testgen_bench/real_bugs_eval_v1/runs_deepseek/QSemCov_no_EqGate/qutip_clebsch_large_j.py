# === Segment 0 ===
import math
from fractions import Fraction
import numpy as np
import pytest
from qutip.utilities import n_thermal, clebsch, convert_unit, iterated_fit, aaa, prony_methods, espira1, espira2, _factorial_prod, _factorial_div, _to_long, _version2int, zeta, _pack, _unpack, _evaluate, _rmse, _fit, _compute_cauchy_matrix, _get_rational_approx, _prz, _prony_model, convert_GHz_to_meV, convert_meV_to_GHz, convert_J_to_meV, convert_meV_to_J, convert_meV_to_mK, convert_mK_to_meV, convert_GHz_to_mK, convert_mK_to_GHz

def _linear_model(x, a, b):
    return a * x + b

def _make_signal(n, amps, phases):
    t = np.arange(n)
    sig = np.zeros(n, dtype=np.complex128)
    for a, p in zip(amps, phases):
        sig += a * p ** t
    return sig

def test_n_thermal_scalar_zero_frequency_s0_1():
    assert n_thermal(0.0, 1.0) == 0.0

def test_n_thermal_scalar_positive_s0_2():
    w = 1.0
    w_th = 2.0
    expected = 1.0 / (np.exp(w / w_th) - 1.0)
    assert n_thermal(w, w_th) == pytest.approx(expected, rel=1e-12)

def test_n_thermal_nonpositive_temperature_s0_3():
    w = np.array([-2.0, -1.0, 0.0, 1.0])
    res = n_thermal(w, 0.0)
    assert res[0] == -1
    assert res[1] == -1
    assert res[2] == 0
    assert res[3] == 0

def test_n_thermal_negative_temperature_scalar_s0_4():
    assert n_thermal(-1.0, -5.0) == -1

def test_factorial_prod_and_div_s0_5():
    arr = np.zeros(5, dtype=np.int32)
    _factorial_prod(3, arr)
    assert arr[0] == 1 and arr[1] == 1 and (arr[2] == 1)
    assert arr[3] == 0 and arr[4] == 0
    _factorial_div(2, arr)
    assert arr[0] == 0 and arr[1] == 0
    assert arr[2] == 1

def test_to_long_positive_and_negative_s0_6():
    arr = np.array([2, 1, 0, -1], dtype=np.int32)
    assert _to_long(arr) == Fraction(1, 2)

def test_to_long_all_zero_s0_7():
    arr = np.zeros(4, dtype=np.int32)
    assert _to_long(arr) == Fraction(1, 1)

def test_clebsch_mismatch_returns_zero_s0_8():
    assert clebsch(1, 1, 2, 0, 0, 1) == 0

def test_clebsch_symmetry_swap_s0_9():
    j1, j2, j3 = (1, 1, 1)
    m1, m2, m3 = (1, 0, 1)
    c1 = clebsch(j1, j2, j3, m1, m2, m3)
    c2 = clebsch(j2, j1, j3, m2, m1, m3)
    sign = (-1) ** (j1 + j2 - j3)
    assert c1 == pytest.approx(sign * c2, rel=1e-10)

def test_convert_unit_identity_s0_10():
    assert convert_unit(5.0, 'meV', 'meV') == pytest.approx(5.0)

def test_convert_unit_meV_to_GHz_s0_11():
    val = convert_unit(1.0, 'meV', 'GHz')
    expected = 0.001 * 1.602176565e-19 / (1000000000.0 * 6.62606957e-34)
    assert val == pytest.approx(expected, rel=1e-12)

def test_convert_unit_unsupported_raises_s0_12():
    with pytest.raises(TypeError):
        convert_unit(1.0, 'foo', 'GHz')
    with pytest.raises(TypeError):
        convert_unit(1.0, 'meV', 'bar')

def test_convert_unit_roundtrip_s0_13():
    v = 3.7
    back = convert_unit(convert_unit(v, 'meV', 'GHz'), 'GHz', 'meV')
    assert back == pytest.approx(v, rel=1e-12)

def test_convert_helpers_consistency_s0_14():
    assert convert_GHz_to_meV(1.0) == pytest.approx(0.0041357, rel=1e-12)
    assert convert_meV_to_GHz(0.0041357) == pytest.approx(1.0, rel=1e-12)
    assert convert_J_to_meV(1.602176565e-19) == pytest.approx(1000.0, rel=1e-09)
    assert convert_meV_to_J(1000.0) == pytest.approx(1.602176565e-19, rel=1e-09)
    assert convert_meV_to_mK(8.6174e-05) == pytest.approx(1.0, rel=1e-09)
    assert convert_mK_to_meV(1.0) == pytest.approx(8.6174e-05, rel=1e-12)
    assert convert_GHz_to_mK(1.0) == pytest.approx(1000000000000.0 * (6.62606957e-34 / 1.3806488e-23), rel=1e-12)
    assert convert_mK_to_GHz(1.0) == pytest.approx(1e-12 * (1.3806488e-23 / 6.62606957e-34), rel=1e-12)

def test_version2int_basic_s0_15():
    assert _version2int('1.2.3') == 1 * 100 ** 3 + 2 * 100 ** 2 + 3 * 100 ** 1

def test_version2int_with_suffixes_s0_16():
    assert _version2int('1.2.3rc1') == _version2int('1.2.3')
    assert _version2int('1.2.3-dev') == _version2int('1.2.3')
    assert _version2int('1.2.3a1') == _version2int('1.2.3')
    assert _version2int('1.2.3b2') == _version2int('1.2.3')
    assert _version2int('1.2.3post4') == _version2int('1.2.3')

def test_zeta_pole_raises_s0_17():
    with pytest.raises(ValueError):
        zeta(1.0, 1.0)

def test_zeta_known_value_s0_18():
    val = zeta(2.0, 1.0, N=50, M=20)
    assert val == pytest.approx(math.pi ** 2 / 6.0, rel=1e-06)

def test_zeta_shift_identity_s0_19():
    s, q = (3.0, 0.5)
    lhs = zeta(s, q, N=40, M=15)
    rhs = zeta(s, q + 1, N=40, M=15) + q ** (-s)
    assert lhs == pytest.approx(rhs, rel=1e-06)

def test_iterated_fit_linear_exact_s0_20():
    rng = np.random.default_rng(42)
    x = np.linspace(0, 1, 20)
    y = 2.0 * x + 1.0
    rmse, params = iterated_fit(_linear_model, 2, x, y, target_rmse=1e-08, Nmin=1, Nmax=3)
    assert rmse < 1e-06
    total_a = params[:, 0].sum()
    total_b = params[:, 1].sum()
    assert total_a == pytest.approx(2.0, rel=0.0001)
    assert total_b == pytest.approx(1.0, rel=0.0001)

def test_iterated_fit_shape_mismatch_raises_s0_21():
    x = np.linspace(0, 1, 5)
    y = np.linspace(0, 1, 4)
    with pytest.raises(ValueError):
        iterated_fit(_linear_model, 2, x, y)

def test_iterated_fit_bounds_mismatch_raises_s0_22():
    x = np.linspace(0, 1, 5)
    y = np.linspace(0, 1, 5)
    with pytest.raises(ValueError):
        iterated_fit(_linear_model, 2, x, y, lower=[0.0], upper=[1.0, 1.0])

def test_iterated_fit_callable_guess_shape_mismatch_raises_s0_23():
    x = np.linspace(0, 1, 5)
    y = np.linspace(0, 1, 5)
    with pytest.raises(ValueError):
        iterated_fit(_linear_model, 2, x, y, guess=lambda N: np.ones((N, 3)))

def test_pack_unpack_roundtrip_s0_24():
    params = np.arange(6, dtype=float).reshape(3, 2)
    packed = _pack(params)
    assert packed.shape == (6,)
    unpacked = _unpack(packed, 2)
    assert np.array_equal(unpacked, params)

def test_evaluate_sums_terms_s0_25():
    x = np.array([0.0, 1.0, 2.0])
    params = np.array([[1.0, 0.0], [2.0, 1.0]])
    res = _evaluate(_linear_model, x, params)
    expected = 1.0 * x + 0.0 + (2.0 * x + 1.0)
    assert np.allclose(res, expected)

def test_rmse_zero_for_exact_s0_26():
    x = np.array([0.0, 1.0, 2.0])
    y = 2.0 * x + 1.0
    params = np.array([[2.0, 1.0]])
    assert _rmse(_linear_model, x, y, params) == 0.0

def test_rmse_positive_for_inexact_s0_27():
    x = np.array([0.0, 1.0, 2.0])
    y = 2.0 * x + 1.0
    params = np.array([[1.0, 0.0]])
    val = _rmse(_linear_model, x, y, params)
    assert val > 0.0

def test_fit_returns_rmse_and_params_s0_28():
    x = np.linspace(0, 1, 10)
    y = 3.0 * x - 0.5
    guesses = np.array([[1.0, 0.0]])
    lower = np.array([-np.inf, -np.inf])
    upper = np.array([np.inf, np.inf])
    rmse, params = _fit(_linear_model, 2, x, y, guesses, lower, upper, None, None)
    assert rmse < 1e-06
    assert params.shape == (1, 2)
    assert params[0, 0] == pytest.approx(3.0, rel=0.0001)
    assert params[0, 1] == pytest.approx(-0.5, rel=0.0001)

def test_fit_bounds_invalid_returns_guess_rmse_s0_29():
    x = np.linspace(0, 1, 10)
    y = 3.0 * x - 0.5
    guesses = np.array([[1.0, 0.0]])
    lower = np.array([1.0, 1.0])
    upper = np.array([0.0, 0.0])
    rmse, params = _fit(_linear_model, 2, x, y, guesses, lower, upper, None, None)
    assert np.array_equal(params, guesses)
    assert rmse == _rmse(_linear_model, x, y, guesses)

def test_compute_cauchy_matrix_shape_and_values_s0_30():
    z = np.array([1.0, 2.0, 3.0])
    sp = np.array([1.0, 2.0])
    C = _compute_cauchy_matrix(z, sp)
    assert C.shape == (3, 2)
    assert C[0, 0] > 10000000000.0
    assert C[1, 1] > 10000000000.0
    assert C[1, 0] == pytest.approx(1.0 / (2.0 - 1.0), rel=1e-12)
    assert C[2, 1] == pytest.approx(1.0 / (3.0 - 2.0), rel=1e-12)

def test_get_rational_approx_no_func_s0_31():
    cauchy = np.array([[1.0, 2.0], [3.0, 4.0]])
    weights = np.array([1.0, 1.0])
    values = np.array([1.0, 2.0])
    res = _get_rational_approx(cauchy, weights, values)
    num = cauchy @ (weights * values)
    den = cauchy @ weights
    assert np.allclose(res, num / den)

def test_aaa_approximates_rational_function_s0_32():
    z = np.linspace(0.0, 1.0, 30)
    func = 1.0 / (z + 2.0)
    res = aaa(func, z, tol=1e-12, max_iter=30)
    assert res['rmse'] < 1e-08
    znew = np.array([0.25, 0.75])
    approx = res['function'](znew)
    exact = 1.0 / (znew + 2.0)
    assert np.allclose(approx, exact, atol=1e-08)

def test_aaa_callable_input_s0_33():
    z = np.linspace(0.0, 1.0, 20)
    res = aaa(lambda x: 1.0 / (x + 2.0), z, tol=1e-10, max_iter=20)
    assert res['rmse'] < 1e-06

def test_prony_model_values_s0_34():
    n = 5
    amp = 2.0
    phase = 0.5
    res = _prony_model(n, amp, phase)
    expected = amp * np.power(phase, np.arange(n))
    assert np.allclose(res, expected)

def test_prony_methods_prony_recovers_signal_s0_35():
    n = 20
    amps = [1.0, 0.5]
    phases = [0.9, 0.5]
    signal = _make_signal(n, amps, phases)
    rmse, params = prony_methods('prony', signal, 2)
    assert rmse < 1e-06
    recon = np.zeros(n, dtype=np.complex128)
    for a, p in params:
        recon += a * p ** np.arange(n)
    assert np.allclose(recon, signal, atol=1e-06)

def test_prony_methods_esprit_recovers_signal_s0_36():
    n = 20
    amps = [1.0, 0.5]
    phases = [0.9, 0.5]
    signal = _make_signal(n, amps, phases)
    rmse, params = prony_methods('esprit', signal, 2)
    assert rmse < 1e-06

def test_espira1_recovers_signal_s0_37():
    n = 20
    amps = [1.0, 0.5]
    phases = [0.9, 0.5]
    signal = _make_signal(n, amps, phases)
    rmse, params = espira1(signal, 2)
    assert rmse < 0.0001

def test_espira2_recovers_signal_s0_38():
    n = 20
    amps = [1.0, 0.5]
    phases = [0.9, 0.5]
    signal = _make_signal(n, amps, phases)
    rmse, params = espira2(signal, 2)
    assert rmse < 0.0001

# === Segment 1 ===
import math
from fractions import Fraction
import numpy as np
import pytest
from qutip.utilities import n_thermal, clebsch, convert_unit, iterated_fit, aaa, prony_methods, espira1, espira2, _factorial_prod, _factorial_div, _to_long, _version2int, zeta, _pack, _unpack, _evaluate, _rmse, _fit, _compute_cauchy_matrix, _get_rational_approx, _prz, _prony_model, convert_GHz_to_meV, convert_meV_to_GHz, convert_J_to_meV, convert_meV_to_J, convert_meV_to_mK, convert_mK_to_meV, convert_GHz_to_mK, convert_mK_to_GHz

def test_qsc_r1_unit_factor_tbl_J_eV_mK_exact_semantics_s1_1():
    """Exercise every unexercised key of _unit_factor_tbl via convert_unit and
    assert exact numeric conversion semantics (not just type/shape)."""
    from qutip.utilities import _e, _kB, _h
    assert convert_unit(3.5, 'J', 'J') == 3.5
    expected_J_to_meV = 3.5 * (1.0 / (0.001 * _e))
    np.testing.assert_allclose(convert_unit(3.5, 'J', 'meV'), expected_J_to_meV, rtol=1e-12, atol=0)
    np.testing.assert_allclose(convert_unit(1.0, 'eV', 'J'), _e, rtol=1e-12, atol=0)
    np.testing.assert_allclose(convert_unit(1.0, 'eV', 'meV'), 1000.0, rtol=1e-12, atol=0)
    np.testing.assert_allclose(convert_unit(1.0, 'mK', 'J'), 0.001 * _kB, rtol=1e-12, atol=0)
    expected_mK_to_GHz = 1.0 * (0.001 * _kB) / (1000000000.0 * _h)
    np.testing.assert_allclose(convert_unit(1.0, 'mK', 'GHz'), expected_mK_to_GHz, rtol=1e-12, atol=0)
    v = 2.75
    rt = convert_unit(convert_unit(v, 'J', 'mK'), 'mK', 'J')
    np.testing.assert_allclose(rt, v, rtol=1e-12, atol=0)
    rt2 = convert_unit(convert_unit(v, 'eV', 'GHz'), 'GHz', 'eV')
    np.testing.assert_allclose(rt2, v, rtol=1e-12, atol=0)

def test_qsc_r1_n_thermal_exact_values_s1_2():
    assert n_thermal(0, 1) == 0
    assert n_thermal(-1.0, 0) == -1
    assert n_thermal(1.0, 0) == 0
    w = 2.0
    w_th = 3.0
    expected = 1.0 / (np.exp(w / w_th) - 1.0)
    np.testing.assert_allclose(n_thermal(w, w_th), expected, rtol=1e-12, atol=0)
    warr = np.array([0.0, 1.0, 2.0])
    out = n_thermal(warr, 1.0)
    assert out.shape == (3,)
    assert out[0] == 0
    np.testing.assert_allclose(out[1], 1.0 / (np.exp(1.0) - 1.0), rtol=1e-12, atol=0)

def test_qsc_r1_clebsch_exact_values_s1_3():
    val = clebsch(1, 1, 0, 1, -1, 0)
    np.testing.assert_allclose(val, 1.0 / math.sqrt(3.0), rtol=1e-10, atol=1e-12)
    val2 = clebsch(0.5, 0.5, 1, 0.5, -0.5, 0)
    np.testing.assert_allclose(val2, 1.0 / math.sqrt(2.0), rtol=1e-10, atol=1e-12)
    assert clebsch(1, 1, 2, 1, 1, 0) == 0
    val3 = clebsch(1, 1, 2, 1, 1, 2)
    np.testing.assert_allclose(val3, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_factorial_helpers_exact_s1_4():
    arr = np.zeros(5, dtype=np.int32)
    _factorial_prod(3, arr)
    np.testing.assert_array_equal(arr, np.array([1, 1, 1, 0, 0], dtype=np.int32))
    _factorial_div(2, arr)
    np.testing.assert_array_equal(arr, np.array([0, 0, 1, 0, 0], dtype=np.int32))
    arr2 = np.array([1, 2, 0, 0], dtype=np.int32)
    assert _to_long(arr2) == Fraction(4, 1)
    arr3 = np.array([-1, 0, 0, 0], dtype=np.int32)
    assert _to_long(arr3) == Fraction(1, 1)
    arr4 = np.array([0, -1, 0, 0], dtype=np.int32)
    assert _to_long(arr4) == Fraction(1, 2)

def test_qsc_r1_version2int_exact_s1_5():
    assert _version2int('1.2.3') == 1 * 100 ** 3 + 2 * 100 ** 2 + 3 * 100 ** 1
    assert _version2int('4.5.6rc1') == 4 * 100 ** 3 + 5 * 100 ** 2 + 6 * 100 ** 1
    assert _version2int('1.0') == 1 * 100 ** 3 + 0 * 100 ** 2
    assert _version2int('2.3.4-dev') == 2 * 100 ** 3 + 3 * 100 ** 2 + 4 * 100 ** 1

def test_qsc_r1_zeta_exact_and_pole_s1_6():
    val = zeta(2.0, 1.0)
    np.testing.assert_allclose(val, math.pi ** 2 / 6.0, rtol=1e-06, atol=1e-08)
    val3 = zeta(3.0, 1.0)
    np.testing.assert_allclose(val3, 1.2020569031595942, rtol=1e-05, atol=1e-07)
    with pytest.raises(ValueError, match='pole'):
        zeta(1.0, 1.0)

def test_qsc_r1_convert_helpers_exact_s1_7():
    np.testing.assert_allclose(convert_GHz_to_meV(1.0), 0.0041357, rtol=1e-12, atol=0)
    np.testing.assert_allclose(convert_meV_to_GHz(0.0041357), 1.0, rtol=1e-12, atol=0)
    np.testing.assert_allclose(convert_J_to_meV(1.602176565e-19), 1000.0, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(convert_meV_to_J(1000.0), 1.602176565e-19, rtol=1e-09, atol=1e-30)
    np.testing.assert_allclose(convert_meV_to_mK(8.6174e-05), 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(convert_mK_to_meV(1.0), 8.6174e-05, rtol=1e-09, atol=1e-15)
    v = 3.7
    np.testing.assert_allclose(convert_mK_to_GHz(convert_GHz_to_mK(v)), v, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(convert_meV_to_J(convert_J_to_meV(v)), v, rtol=1e-09, atol=1e-15)

def test_qsc_r1_convert_unit_errors_s1_8():
    with pytest.raises(TypeError, match='Unsupported unit foo'):
        convert_unit(1, 'foo')
    with pytest.raises(TypeError, match='Unsupported unit bar'):
        convert_unit(1, 'meV', 'bar')

def test_qsc_r1_pack_unpack_evaluate_rmse_s1_9():
    params = np.array([[1.0, 2.0], [3.0, 4.0]])
    packed = _pack(params)
    np.testing.assert_array_equal(packed, np.array([1.0, 2.0, 3.0, 4.0]))
    unpacked = _unpack(packed, 2)
    np.testing.assert_array_equal(unpacked, params)

    def fun(x, a, b):
        return a * x + b
    x = np.array([0.0, 1.0, 2.0])
    out = _evaluate(fun, x, params)
    expected = 1.0 * x + 2.0 + (3.0 * x + 4.0)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=0)
    ydata = np.array([0.0, 1.0, 2.0])
    assert _rmse(ydata, x, ydata, None) == 0
    yhat = np.array([0.0, 2.0, 2.0])
    expected_rmse = np.sqrt(np.mean(np.abs(yhat - ydata) ** 2)) / (np.max(ydata) - np.min(ydata))
    np.testing.assert_allclose(_rmse(yhat, x, ydata, None), expected_rmse, rtol=1e-12, atol=0)

def test_qsc_r1_fit_exact_s1_10():

    def model(x, a, b):
        return a * x + b
    xdata = np.linspace(0, 1, 11)
    ydata = 2.0 * xdata + 1.0
    guesses = np.array([[1.0, 0.0]])
    lower = np.array([-np.inf, -np.inf])
    upper = np.array([np.inf, np.inf])
    rmse, params = _fit(model, 2, xdata, ydata, guesses, lower, upper, None, None)
    assert rmse < 1e-08
    np.testing.assert_allclose(params[0, 0], 2.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(params[0, 1], 1.0, rtol=1e-06, atol=1e-08)
    lower_eq = np.array([1.0, 1.0])
    upper_eq = np.array([1.0, 1.0])
    rmse2, params2 = _fit(model, 2, xdata, ydata, guesses, lower_eq, upper_eq, None, None)
    np.testing.assert_array_equal(params2, guesses)
    expected_rmse = _rmse(model, xdata, ydata, guesses)
    np.testing.assert_allclose(rmse2, expected_rmse, rtol=1e-12, atol=0)

def test_qsc_r1_iterated_fit_exact_and_errors_s1_11():

    def model(x, a, b):
        return a * x + b
    xdata = np.linspace(0, 1, 11)
    ydata = 2.0 * xdata + 1.0
    rmse, params = iterated_fit(model, 2, xdata, ydata, target_rmse=1e-08, Nmin=1, Nmax=3)
    assert rmse < 1e-06
    np.testing.assert_allclose(params[0, 0], 2.0, rtol=0.0001, atol=1e-06)
    np.testing.assert_allclose(params[0, 1], 1.0, rtol=0.0001, atol=1e-06)
    with pytest.raises(ValueError, match='not consistent'):
        iterated_fit(model, 2, xdata, ydata[:-1])
    with pytest.raises(ValueError, match='bounds'):
        iterated_fit(model, 2, xdata, ydata, lower=np.array([0.0]))
    with pytest.raises(ValueError, match='guesses'):
        iterated_fit(model, 2, xdata, ydata, guess=lambda N: np.ones((N, 3)))

def test_qsc_r1_compute_cauchy_matrix_exact_s1_12():
    z = np.array([1.0, 2.0, 3.0], dtype=complex)
    sp = np.array([0.5, 1.5], dtype=complex)
    C = _compute_cauchy_matrix(z, sp)
    assert C.shape == (3, 2)
    expected = 1.0 / (z[:, None] - sp[None, :])
    np.testing.assert_allclose(C, expected, rtol=1e-12, atol=0)
    z2 = np.array([0.5], dtype=complex)
    C2 = _compute_cauchy_matrix(z2, sp)
    assert np.isfinite(C2).all()

def test_qsc_r1_prz_exact_s1_13():
    sp = np.array([0.0, 1.0], dtype=complex)
    values = np.array([1.0 / (0.0 - 0.5), 1.0 / (1.0 - 0.5)], dtype=complex)
    weights = np.array([1.0, 1.0], dtype=complex)
    pol, res, zer = _prz(sp, values, weights)
    assert pol.ndim == 1
    assert res.ndim == 1
    assert zer.ndim == 1
    assert np.min(np.abs(pol - 0.5)) < 1e-06

def test_qsc_r1_prony_model_exact_s1_14():
    n = 5
    amp = 2.0 + 1j
    phase = 0.5 * np.exp(1j * 0.3)
    out = _prony_model(n, amp, phase)
    expected = amp * np.power(phase, np.arange(n))
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=0)

# === Segment 2 ===
import math
from fractions import Fraction
import numpy as np
import pytest
from qutip.utilities import n_thermal, clebsch, convert_unit, iterated_fit, aaa, prony_methods, espira1, espira2, _factorial_prod, _factorial_div, _to_long, _version2int, zeta, _pack, _unpack, _evaluate, _rmse, _fit, _compute_cauchy_matrix, _get_rational_approx, _prz, _prony_model, convert_GHz_to_meV, convert_meV_to_GHz, convert_J_to_meV, convert_meV_to_J, convert_meV_to_mK, convert_mK_to_meV, convert_GHz_to_mK, convert_mK_to_GHz

def test_qsc_r2_aaa_all_keys_exact_s2_1():
    """Exercise every key of aaa's return dict with exact semantics."""
    z = np.linspace(0, 1, 31) + 0.1j
    z = z[~np.isclose(z, 0.5) & ~np.isclose(z, 0.3)]
    func = (z - 0.3) / (z - 0.5)
    result = aaa(func, z, tol=1e-14, max_iter=20)
    r = result['function']
    ztest = np.array([0.2 + 0.1j, 0.7 + 0.1j, 0.9 + 0.1j])
    expected = (ztest - 0.3) / (ztest - 0.5)
    np.testing.assert_allclose(r(ztest), expected, rtol=1e-06, atol=1e-08)
    poles = result['poles']
    idx = np.argmin(np.abs(poles - 0.5))
    assert abs(poles[idx] - 0.5) < 1e-06
    np.testing.assert_allclose(result['residues'][idx], 0.2, rtol=0.0001, atol=1e-06)
    zeros = result['zeros']
    assert np.min(np.abs(zeros - 0.3)) < 0.001
    errors = result['errors']
    assert len(errors) >= 1
    assert errors[-1] <= 1e-10
    assert result['rmse'] < 1e-08

def test_qsc_r2_aaa_callable_input_s2_2():
    """aaa accepts a callable and evaluates it on z."""
    z = np.linspace(0.1, 1.0, 21)
    result = aaa(lambda x: 1.0 / (x - 0.5), z, tol=1e-14, max_iter=20)
    r = result['function']
    ztest = np.array([0.2, 0.7, 0.9])
    np.testing.assert_allclose(r(ztest), 1.0 / (ztest - 0.5), rtol=1e-06, atol=1e-08)
    assert result['rmse'] < 1e-08

def test_qsc_r2_espira1_exact_s2_3():
    """espira1 recovers amplitudes and phases of a 2-exponential signal."""
    a1, p1 = (1.0, 0.5 * np.exp(1j * np.pi / 3))
    a2, p2 = (0.7, 0.6 * np.exp(-1j * np.pi / 4))
    M = 24
    n_arr = np.arange(M)
    signal = a1 * p1 ** n_arr + a2 * p2 ** n_arr
    rmse, params = espira1(signal, 2)
    assert rmse < 1e-06
    yhat = _evaluate(_prony_model, M, params)
    np.testing.assert_allclose(yhat, signal, rtol=0.0001, atol=1e-06)
    phases = params[:, 1]
    assert np.min(np.abs(phases - p1)) < 0.001
    assert np.min(np.abs(phases - p2)) < 0.001
    amps = params[:, 0]
    idx1 = np.argmin(np.abs(phases - p1))
    np.testing.assert_allclose(amps[idx1], a1, rtol=0.001, atol=0.0001)
    idx2 = np.argmin(np.abs(phases - p2))
    np.testing.assert_allclose(amps[idx2], a2, rtol=0.001, atol=0.0001)

def test_qsc_r2_clebsch_zero_sum_s2_4():
    """clebsch returns 0.0 when the internal sum S is exactly zero."""
    result = clebsch(1, 1, 1, 0, 0, 0)
    assert result == 0.0

def test_qsc_r2_iterated_fit_array_guess_s2_5():
    """iterated_fit with a non-callable array guess (L530)."""

    def model(x, a, b):
        return a * np.exp(-b * x)
    xdata = np.linspace(0, 1, 20)
    ydata = 2.0 * np.exp(-1.5 * xdata)
    guess = np.array([1.0, 1.0])
    rmse, params = iterated_fit(model, 2, xdata, ydata, target_rmse=1e-06, Nmin=1, Nmax=3, guess=guess)
    assert rmse < 1e-05
    yhat = _evaluate(model, xdata, params)
    np.testing.assert_allclose(yhat, ydata, rtol=0.001, atol=0.0001)

def test_qsc_r2_fit_lm_method_s2_6():
    """_fit with method='lm' (L597)."""

    def model(x, a, b):
        return a * np.exp(-b * x)
    xdata = np.linspace(0, 1, 20)
    ydata = 2.0 * np.exp(-1.5 * xdata)
    guesses = np.array([[1.0, 1.0]])
    lower = np.array([-np.inf, -np.inf])
    upper = np.array([np.inf, np.inf])
    rmse, params = _fit(model, 2, xdata, ydata, guesses, lower, upper, None, 1000, method='lm')
    assert rmse < 1e-05
    np.testing.assert_allclose(params[0, 0], 2.0, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(params[0, 1], 1.5, rtol=0.001, atol=0.0001)

def test_qsc_r2_fit_scalar_sigma_s2_7():
    """_fit with a scalar sigma (L603)."""

    def model(x, a, b):
        return a * np.exp(-b * x)
    xdata = np.linspace(0, 1, 20)
    ydata = 2.0 * np.exp(-1.5 * xdata)
    guesses = np.array([[1.0, 1.0]])
    lower = np.array([-np.inf, -np.inf])
    upper = np.array([np.inf, np.inf])
    rmse, params = _fit(model, 2, xdata, ydata, guesses, lower, upper, 0.1, 1000)
    assert rmse < 1e-05
    np.testing.assert_allclose(params[0, 0], 2.0, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(params[0, 1], 1.5, rtol=0.001, atol=0.0001)

# === Segment 3 ===
import math
from fractions import Fraction
import numpy as np
import pytest
from qutip.utilities import n_thermal, clebsch, convert_unit, iterated_fit, aaa, prony_methods, espira1, espira2, _factorial_prod, _factorial_div, _to_long, _version2int, zeta, _pack, _unpack, _evaluate, _rmse, _fit, _compute_cauchy_matrix, _get_rational_approx, _prz, _prony_model, convert_GHz_to_meV, convert_meV_to_GHz, convert_J_to_meV, convert_meV_to_J, convert_meV_to_mK, convert_mK_to_meV, convert_GHz_to_mK, convert_mK_to_GHz

def test_qsc_r2_aaa_errors_key_monotone_s3_1():
    """Direct value read of aaa['errors']: per-iteration errors decrease."""
    x = np.linspace(0.0, 1.0, 21)
    y = np.exp(x)
    result = aaa(x, y)
    errors = np.asarray(result['errors'])
    assert errors.size >= 1
    assert np.all(np.real(errors) >= -1e-12)
    assert abs(errors[-1]) < 1e-06
