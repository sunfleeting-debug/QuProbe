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
