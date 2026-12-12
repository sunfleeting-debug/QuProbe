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

def _make_prony_signal(amps, phases, n_samples):
    """Build a signal sum_k amps[k] * phases[k]**t for t=0..n_samples-1."""
    t = np.arange(n_samples)
    sig = np.zeros(n_samples, dtype=complex)
    for a, p in zip(amps, phases):
        sig += a * p ** t
    return sig

def test_qsc_r1_aaa_function_key_quantitative_on_complex_phase_s1_1():
    """aaa 'function' key must reproduce complex-phase values exactly."""
    z = np.linspace(0.1, 1.0, 25).astype(complex)
    f = np.exp(1j * np.pi / 3) * z ** 2 + 0.5j * z
    result = aaa(f, z, tol=1e-14, max_iter=15)
    r = result['function']
    z_eval = np.array([0.2 + 0j, 0.55 + 0j, 0.9 + 0j])
    expected = np.exp(1j * np.pi / 3) * z_eval ** 2 + 0.5j * z_eval
    np.testing.assert_allclose(r(z_eval), expected, rtol=1e-05, atol=1e-07)

def test_qsc_r1_n_thermal_exact_values_and_negative_branch_s1_2():
    assert n_thermal(0, 1) == 0
    w = np.array([1.0, 2.0])
    expected = 1.0 / (np.exp(w / 1.0) - 1.0)
    np.testing.assert_allclose(n_thermal(w, 1.0), expected, rtol=1e-12)
    res = n_thermal(np.array([-1.0, 1.0]), 0.0)
    np.testing.assert_allclose(res, np.array([-1.0, 0.0]))
    assert n_thermal(-2.0, -1.0) == -1

def test_qsc_r1_factorial_helpers_and_to_long_s1_3():
    arr = np.zeros(5, dtype=np.int32)
    _factorial_prod(3, arr)
    np.testing.assert_array_equal(arr, np.array([1, 1, 1, 0, 0], dtype=np.int32))
    _factorial_div(2, arr)
    np.testing.assert_array_equal(arr, np.array([0, 0, 1, 0, 0], dtype=np.int32))
    arr2 = np.array([1, 2, 0], dtype=np.int32)
    assert _to_long(arr2) == Fraction(4, 1)
    arr3 = np.array([-1, 0], dtype=np.int32)
    assert _to_long(arr3) == Fraction(1, 1)
    arr4 = np.array([0, -1], dtype=np.int32)
    assert _to_long(arr4) == Fraction(1, 2)

def test_qsc_r1_zeta_exact_and_pole_s1_4():
    val = zeta(2.0, 1.0)
    assert abs(val - math.pi ** 2 / 6.0) < 1e-06
    with pytest.raises(ValueError):
        zeta(1.0, 1.0)

def test_qsc_r1_pack_unpack_roundtrip_s1_5():
    params = np.arange(12, dtype=float).reshape(3, 4)
    packed = _pack(params)
    assert packed.shape == (12,)
    unpacked = _unpack(packed, 4)
    np.testing.assert_array_equal(unpacked, params)

def test_qsc_r1_evaluate_and_rmse_exact_s1_6():

    def model(x, a, b):
        return a * x + b
    x = np.array([0.0, 1.0, 2.0])
    params = np.array([[2.0, 1.0], [0.5, 0.0]])
    yhat = _evaluate(model, x, params)
    np.testing.assert_allclose(yhat, 2.5 * x + 1.0, rtol=1e-12)
    ydata = 2.5 * x + 1.0
    assert _rmse(model, x, ydata, params) == 0
    ydata2 = np.array([1.0, 3.5, 6.0])
    err = _rmse(model, x, ydata2, params)
    expected = np.sqrt(np.mean((yhat - ydata2) ** 2)) / (ydata2.max() - ydata2.min())
    assert err == pytest.approx(expected, rel=1e-12)

def test_qsc_r1_fit_exact_linear_recovery_s1_7():

    def model(x, a, b):
        return a * x + b
    x = np.linspace(0, 1, 10)
    y = 3.0 * x + 2.0
    guesses = np.array([[1.0, 1.0]])
    lower = np.array([-10.0, -10.0])
    upper = np.array([10.0, 10.0])
    rmse, params = _fit(model, 2, x, y, guesses, lower, upper, None, None)
    assert rmse < 1e-08
    np.testing.assert_allclose(params[0], [3.0, 2.0], rtol=1e-06, atol=1e-08)

def test_qsc_r1_iterated_fit_exact_s1_8():

    def model(x, a, b):
        return a * x + b
    x = np.linspace(0, 1, 10)
    y = 2.0 * x + 1.0
    rmse, params = iterated_fit(model, 2, x, y, target_rmse=1e-08, Nmin=1, Nmax=3)
    assert rmse < 1e-06
    yhat = _evaluate(model, x, params)
    np.testing.assert_allclose(yhat, y, rtol=1e-05, atol=1e-07)

def test_qsc_r1_iterated_fit_shape_mismatch_raises_s1_9():

    def model(x, a):
        return a * x
    with pytest.raises(ValueError):
        iterated_fit(model, 1, np.array([1.0, 2.0]), np.array([1.0]))

def test_qsc_r1_compute_cauchy_matrix_exact_s1_10():
    z = np.array([1.0, 2.0, 3.0])
    sp = np.array([0.5, 1.5])
    C = _compute_cauchy_matrix(z, sp)
    expected = 1.0 / (z[:, None] - sp[None, :])
    np.testing.assert_allclose(C, expected, rtol=1e-12)
    C2 = _compute_cauchy_matrix(np.array([1.0]), np.array([1.0]))
    assert C2[0, 0] == pytest.approx(1.0 / 1e-15, rel=1e-12)

def test_qsc_r1_get_rational_approx_exact_s1_11():
    z = np.array([1.0, 2.0, 3.0])
    sp = np.array([0.5, 1.5])
    cauchy = _compute_cauchy_matrix(z, sp)
    weights = np.array([1.0, 2.0])
    values = np.array([3.0, 4.0])
    num = cauchy @ (weights * values)
    den = cauchy @ weights
    expected = num / den
    result = _get_rational_approx(cauchy, weights, values)
    np.testing.assert_allclose(result, expected, rtol=1e-12)

def test_qsc_r1_prony_model_exact_s1_12():
    n = 5
    amp = 2.0 + 1j
    phase = 0.5 * np.exp(1j * 0.3)
    result = _prony_model(n, amp, phase)
    expected = amp * phase ** np.arange(n)
    np.testing.assert_allclose(result, expected, rtol=1e-12)

def test_qsc_r1_convert_unit_unsupported_raises_s1_13():
    with pytest.raises(TypeError):
        convert_unit(1.0, 'foo')
    with pytest.raises(TypeError):
        convert_unit(1.0, 'meV', 'bar')

def test_qsc_r1_converters_roundtrip_exact_s1_14():
    assert convert_meV_to_GHz(convert_GHz_to_meV(1.0)) == pytest.approx(1.0, rel=1e-10)
    assert convert_meV_to_J(convert_J_to_meV(1.0)) == pytest.approx(1.0, rel=1e-10)
    assert convert_mK_to_meV(convert_meV_to_mK(1.0)) == pytest.approx(1.0, rel=1e-10)
    assert convert_mK_to_GHz(convert_GHz_to_mK(1.0)) == pytest.approx(1.0, rel=1e-10)

# === Segment 2 ===
import math
from fractions import Fraction
import numpy as np
import pytest
from qutip.utilities import n_thermal, clebsch, convert_unit, iterated_fit, aaa, prony_methods, espira1, espira2, _factorial_prod, _factorial_div, _to_long, _version2int, zeta, _pack, _unpack, _evaluate, _rmse, _fit, _compute_cauchy_matrix, _get_rational_approx, _prz, _prony_model, convert_GHz_to_meV, convert_meV_to_GHz, convert_J_to_meV, convert_meV_to_J, convert_meV_to_mK, convert_mK_to_meV, convert_GHz_to_mK, convert_mK_to_GHz

def _make_two_tone_signal(M=24, seed=42):
    """Deterministic two-tone complex signal with known amplitudes/phases."""
    rng = np.random.default_rng(seed)
    n = np.arange(M)
    a1, p1 = (0.7, 0.3 + 0.4j)
    a2, p2 = (0.5, -0.2 + 0.6j)
    sig = a1 * p1 ** n + a2 * p2 ** n
    sig = sig + 1e-09 * (rng.normal(size=M) + 1j * rng.normal(size=M))
    return (sig, [(a1, p1), (a2, p2)])

def test_qsc_r2_unit_factor_tbl_J_eV_mK_exact_semantics_s2_1():
    """Exercise every previously-unread key of _unit_factor_tbl with exact
    numeric semantics via convert_unit."""
    e = 1.602176565e-19
    assert convert_unit(1.0, 'J', 'meV') == pytest.approx(1000.0 / e, rel=1e-12)
    assert convert_unit(1.0, 'eV', 'J') == pytest.approx(e, rel=1e-12)
    kB = 1.3806488e-23
    assert convert_unit(1.0, 'mK', 'J') == pytest.approx(0.001 * kB, rel=1e-12)
    assert convert_unit(1.0, 'J', 'mK') == pytest.approx(1.0 / (0.001 * kB), rel=1e-12)
    assert convert_unit(1.0, 'eV', 'mK') == pytest.approx(e / (0.001 * kB), rel=1e-12)
    assert convert_unit(1.0, 'mK', 'eV') == pytest.approx(0.001 * kB / e, rel=1e-12)
    assert convert_unit(convert_unit(2.5, 'J', 'eV'), 'eV', 'J') == pytest.approx(2.5, rel=1e-12)
    assert convert_unit(convert_unit(7.0, 'mK', 'J'), 'J', 'mK') == pytest.approx(7.0, rel=1e-12)

def test_qsc_r2_aaa_zeros_key_nonempty_s2_2():
    """Exercise 'zeros' key with a function that has a zero."""
    z = np.linspace(-1.0, 1.0, 31).astype(complex)
    f = z - 0.25
    res = aaa(f, z, tol=1e-13, max_iter=15)
    zeros = np.asarray(res['zeros'])
    assert zeros.size >= 1
    assert np.min(np.abs(zeros - 0.25)) < 1e-06
    np.testing.assert_allclose(res['function'](z), f, rtol=1e-06, atol=1e-08)

def test_qsc_r2_iterated_fit_guess_array_branch_L530_s2_3():
    """iterated_fit with a non-callable array guess exercises the np.tile
    branch (L530)."""

    def model(x, a, b):
        return a * np.exp(-b * x)
    xdata = np.linspace(0.0, 1.0, 12)
    ydata = 2.0 * np.exp(-1.5 * xdata)
    guess = np.array([1.0, 1.0])
    rmse, params = iterated_fit(model, 2, xdata, ydata, target_rmse=1e-08, Nmin=1, Nmax=3, guess=guess, maxfev=2000)
    assert rmse < 1e-06
    assert params.shape[1] == 2
    recon = _evaluate(model, xdata, params)
    np.testing.assert_allclose(recon, ydata, rtol=0.0001, atol=1e-06)

def test_qsc_r2_fit_lm_method_branch_L597_s2_4():
    """_fit with method='lm' exercises the maxfev_arg branch (L597)."""

    def model(x, a, b):
        return a * x + b
    xdata = np.linspace(0.0, 1.0, 10)
    ydata = 3.0 * xdata + 0.5
    guesses = np.array([[1.0, 0.0]])
    lower = np.array([-np.inf, -np.inf])
    upper = np.array([np.inf, np.inf])
    rmse, params = _fit(model, 2, xdata, ydata, guesses, lower, upper, sigma=None, maxfev=2000, method='lm')
    assert rmse < 1e-08
    np.testing.assert_allclose(params[0], [3.0, 0.5], rtol=1e-06, atol=1e-08)

def test_qsc_r2_fit_scalar_sigma_branch_L603_s2_5():
    """_fit with a scalar sigma exercises the sigma-list expansion (L603)."""

    def model(x, a, b):
        return a * x + b
    xdata = np.linspace(0.0, 1.0, 10)
    ydata = 2.0 * xdata - 1.0
    guesses = np.array([[1.0, 0.0]])
    lower = np.array([-np.inf, -np.inf])
    upper = np.array([np.inf, np.inf])
    rmse, params = _fit(model, 2, xdata, ydata, guesses, lower, upper, sigma=0.1, maxfev=2000, method='trf')
    assert rmse < 1e-06
    np.testing.assert_allclose(params[0], [2.0, -1.0], rtol=0.0001, atol=1e-06)

def test_qsc_r2_fit_bounds_collapse_branch_s2_6():
    """_fit returns guesses when upper <= lower everywhere."""

    def model(x, a):
        return a * x
    xdata = np.linspace(0.0, 1.0, 5)
    ydata = 2.0 * xdata
    guesses = np.array([[1.0]])
    lower = np.array([5.0])
    upper = np.array([1.0])
    rmse, params = _fit(model, 1, xdata, ydata, guesses, lower, upper, sigma=None, maxfev=100)
    np.testing.assert_allclose(params, guesses)
    expected = _rmse(model, xdata, ydata, guesses)
    assert rmse == pytest.approx(expected, rel=1e-12)

def test_qsc_r2_convert_unit_roundtrip_all_pairs_s2_7():
    """Differential cross-path: convert_unit round-trips for all unit pairs."""
    units = ['J', 'eV', 'meV', 'GHz', 'mK']
    for u in units:
        for v in units:
            x = 3.25
            y = convert_unit(convert_unit(x, u, v), v, u)
            assert y == pytest.approx(x, rel=1e-12)

def test_qsc_r2_convert_unit_unsupported_raises_s2_8():
    with pytest.raises(TypeError):
        convert_unit(1.0, 'foo', 'meV')
    with pytest.raises(TypeError):
        convert_unit(1.0, 'meV', 'bar')

def test_qsc_r2_zeta_pole_raises_s2_9():
    with pytest.raises(ValueError):
        zeta(1, 1)

def test_qsc_r2_zeta_known_values_s2_10():
    """zeta(s, q) for s=2, q=1 equals pi^2/6 (Hurwitz zeta at q=1)."""
    val = zeta(2, 1, N=40, M=20)
    assert abs(val - np.pi ** 2 / 6.0) < 1e-06

def test_qsc_r2_n_thermal_exact_s2_11():
    assert n_thermal(0, 1) == 0
    assert n_thermal(-1.0, 0) == -1
    assert n_thermal(1.0, 0) == 0
    w, w_th = (0.5, 2.0)
    assert n_thermal(w, w_th) == pytest.approx(1.0 / (np.exp(w / w_th) - 1.0), rel=1e-12)

def test_qsc_r2_to_long_exact_s2_12():
    assert _to_long(np.array([2, -1])) == Fraction(1, 2)
    assert _to_long(np.array([1, 1, 1])) == Fraction(6, 1)
    assert _to_long(np.array([0, 0])) == Fraction(1, 1)

def test_qsc_r2_factorial_prod_div_roundtrip_s2_13():
    arr = np.zeros(5, dtype=np.int32)
    _factorial_prod(3, arr)
    np.testing.assert_array_equal(arr[:3], np.ones(3, dtype=np.int32))
    np.testing.assert_array_equal(arr[3:], np.zeros(2, dtype=np.int32))
    _factorial_div(3, arr)
    np.testing.assert_array_equal(arr, np.zeros(5, dtype=np.int32))

def test_qsc_r2_pack_unpack_roundtrip_s2_14():
    params = np.arange(12, dtype=float).reshape(3, 4)
    packed = _pack(params)
    assert packed.shape == (12,)
    unpacked = _unpack(packed, 4)
    np.testing.assert_array_equal(unpacked, params)

def test_qsc_r2_evaluate_sums_terms_s2_15():

    def f(x, a, b):
        return a * x + b
    x = np.array([0.0, 1.0, 2.0])
    params = np.array([[1.0, 0.0], [2.0, 1.0]])
    np.testing.assert_allclose(_evaluate(f, x, params), 3.0 * x + 1.0)

def test_qsc_r2_rmse_exact_s2_16():

    def f(x, a):
        return a * x
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 2.0, 4.0])
    params = np.array([[2.0]])
    assert _rmse(f, x, y, params) == 0.0
    assert _rmse(y, x, y, None) == 0.0

def test_qsc_r2_compute_cauchy_matrix_exact_s2_17():
    z = np.array([1.0, 2.0, 3.0])
    sp = np.array([0.5, 1.5])
    C = _compute_cauchy_matrix(z, sp)
    expected = 1.0 / (z[:, None] - sp[None, :])
    np.testing.assert_allclose(C, expected, rtol=1e-12)

def test_qsc_r2_get_rational_approx_exact_s2_18():
    z = np.array([1.0, 2.0, 3.0])
    sp = np.array([0.5, 1.5])
    C = _compute_cauchy_matrix(z, sp)
    weights = np.array([1.0, 2.0])
    values = np.array([3.0, 4.0])
    r = _get_rational_approx(C, weights, values)
    expected = C @ (weights * values) / (C @ weights)
    np.testing.assert_allclose(r, expected, rtol=1e-12)

def test_qsc_r2_prz_poles_residues_zeros_s2_19():
    sp = np.array([0.0, 1.0], dtype=complex)
    values = 1.0 / (sp - 0.5)
    weights = np.array([1.0, 1.0], dtype=complex)
    pol, res, zer = _prz(sp, values, weights)
    assert np.min(np.abs(pol - 0.5)) < 1e-08
    idx = int(np.argmin(np.abs(pol - 0.5)))
    assert abs(res[idx] - 1.0) < 1e-06
    assert np.all(np.abs(zer) > 1e-06) or zer.size == 0

def test_qsc_r2_prony_model_exact_s2_20():
    n = 5
    amp = 2.0
    phase = 0.5 + 0.5j
    out = _prony_model(n, amp, phase)
    expected = amp * np.power(phase, np.arange(n))
    np.testing.assert_allclose(out, expected, rtol=1e-12)

def test_qsc_r2_convert_helpers_exact_s2_21():
    assert convert_GHz_to_meV(1.0) == pytest.approx(0.0041357, rel=1e-12)
    assert convert_meV_to_GHz(0.0041357) == pytest.approx(1.0, rel=1e-12)
    e = 1.602176565e-19
    assert convert_J_to_meV(e) == pytest.approx(1000.0, rel=1e-12)
    assert convert_meV_to_J(1000.0) == pytest.approx(e, rel=1e-12)
    assert convert_meV_to_mK(8.6174e-05) == pytest.approx(1.0, rel=1e-12)
    assert convert_mK_to_meV(1.0) == pytest.approx(8.6174e-05, rel=1e-12)
    h = 6.62606957e-34
    kB = 1.3806488e-23
    assert convert_GHz_to_mK(1.0) == pytest.approx(1000000000000.0 * (h / kB), rel=1e-12)
    assert convert_mK_to_GHz(1.0) == pytest.approx(1e-12 * (kB / h), rel=1e-12)

def test_qsc_r2_aaa_nan_raises_s2_22():
    z = np.linspace(0.0, 1.0, 11)
    f = np.full_like(z, np.nan)
    with pytest.raises(ValueError):
        aaa(f, z)

def test_qsc_r2_iterated_fit_shape_mismatch_raises_s2_23():

    def model(x, a):
        return a * x
    with pytest.raises(ValueError):
        iterated_fit(model, 1, np.arange(5), np.arange(4))

def test_qsc_r2_iterated_fit_bounds_mismatch_raises_s2_24():

    def model(x, a, b):
        return a * x + b
    x = np.linspace(0.0, 1.0, 5)
    y = x
    with pytest.raises(ValueError):
        iterated_fit(model, 2, x, y, lower=np.array([0.0]), upper=np.array([1.0, 1.0]))

def test_qsc_r2_iterated_fit_callable_guess_shape_mismatch_raises_s2_25():

    def model(x, a, b):
        return a * x + b
    x = np.linspace(0.0, 1.0, 5)
    y = x

    def bad_guess(N):
        return np.ones((N, 3))
    with pytest.raises(ValueError):
        iterated_fit(model, 2, x, y, guess=bad_guess)

# === Segment 3 ===
import math
from fractions import Fraction
import numpy as np
import pytest
from qutip.utilities import n_thermal, clebsch, convert_unit, iterated_fit, aaa, prony_methods, espira1, espira2, _factorial_prod, _factorial_div, _to_long, _version2int, zeta, _pack, _unpack, _evaluate, _rmse, _fit, _compute_cauchy_matrix, _get_rational_approx, _prz, _prony_model, convert_GHz_to_meV, convert_meV_to_GHz, convert_J_to_meV, convert_meV_to_J, convert_meV_to_mK, convert_mK_to_meV, convert_GHz_to_mK, convert_mK_to_GHz

def _make_two_tone_signal_s3(M=24, seed=42):
    rng = np.random.default_rng(seed)
    n = np.arange(M)
    a1, p1 = (0.7, 0.3 + 0.4j)
    a2, p2 = (0.5, -0.2 + 0.6j)
    sig = a1 * p1 ** n + a2 * p2 ** n
    sig = sig + 1e-09 * (rng.normal(size=M) + 1j * rng.normal(size=M))
    return (sig, [(a1, p1), (a2, p2)])

def _reconstruct(M, params):
    """Sum _prony_model over each (amp, phase) row."""
    out = np.zeros(M, dtype=complex)
    for a, p in params:
        out = out + _prony_model(M, a, p)
    return out

def test_qsc_r2_espira1_exact_reconstruction_s3_1():
    M = 24
    sig, truth = _make_two_tone_signal_s3(M=M, seed=42)
    rmse, params = espira1(sig, n=2, tol=1e-13)
    assert params.shape == (2, 2)
    recon = _reconstruct(M, params)
    np.testing.assert_allclose(recon, sig, rtol=0.0001, atol=1e-06)
    direct = _rmse(_prony_model, M, sig, params)
    assert rmse == pytest.approx(direct, rel=1e-09, abs=1e-12)
    assert rmse < 0.001
    got = sorted([(complex(a), complex(p)) for a, p in params], key=lambda t: -abs(t[0]))
    exp = sorted([(complex(a), complex(p)) for a, p in truth], key=lambda t: -abs(t[0]))
    for (ga, gp), (ea, ep) in zip(got, exp):
        assert abs(ga - ea) < 0.001
        assert abs(gp - ep) < 0.001

def test_qsc_r2_prony_methods_exact_s3_2():
    M = 20
    sig, truth = _make_two_tone_signal_s3(M=M, seed=3)
    rmse, params = prony_methods('prony', sig, n=2)
    assert params.shape == (2, 2)
    recon = _reconstruct(M, params)
    np.testing.assert_allclose(recon, sig, rtol=0.001, atol=1e-05)
    assert rmse < 0.01
