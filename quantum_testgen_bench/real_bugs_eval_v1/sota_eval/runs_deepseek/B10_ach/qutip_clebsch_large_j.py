# === Segment 0 ===
import math
import numpy as np
import pytest
from qutip.utilities import n_thermal, clebsch, convert_unit, iterated_fit, convert_GHz_to_meV, convert_meV_to_GHz, convert_J_to_meV, convert_meV_to_J, convert_meV_to_mK, convert_mK_to_meV, convert_GHz_to_mK, convert_mK_to_GHz, zeta, aaa, prony_methods, espira1, espira2

def test_n_thermal_scalar_positive_s0_1():
    result = n_thermal(1.0, 1.0)
    assert isinstance(result, float)
    assert result == pytest.approx(1.0 / (math.e - 1.0))

def test_n_thermal_zero_frequency_s0_2():
    assert n_thermal(0.0, 1.0) == pytest.approx(0.0)

def test_n_thermal_array_s0_3():
    w = np.array([0.0, 1.0, 2.0])
    result = n_thermal(w, 1.0)
    assert isinstance(result, np.ndarray)
    assert result.shape == w.shape
    assert result[0] == pytest.approx(0.0)
    assert result[1] == pytest.approx(1.0 / (math.e - 1.0))
    assert result[2] == pytest.approx(1.0 / (math.exp(2.0) - 1.0))

def test_n_thermal_nonpositive_temperature_s0_4():
    w = np.array([-1.0, 0.0, 1.0])
    result = n_thermal(w, 0.0)
    assert result[0] == pytest.approx(-1.0)
    assert result[1] == pytest.approx(0.0)
    assert result[2] == pytest.approx(0.0)

def test_n_thermal_negative_temperature_scalar_s0_5():
    result = n_thermal(-1.0, -5.0)
    assert result == pytest.approx(-1.0)

def test_clebsch_trivial_coupling_s0_6():
    assert clebsch(0, 0, 0, 0, 0, 0) == pytest.approx(1.0)

def test_clebsch_spin_half_triplet_s0_7():
    assert clebsch(0.5, 0.5, 1.0, 0.5, 0.5, 1.0) == pytest.approx(1.0)

def test_clebsch_spin_half_singlet_s0_8():
    val = clebsch(0.5, 0.5, 0.0, 0.5, -0.5, 0.0)
    assert val == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-10)

def test_clebsch_mismatched_m_s0_9():
    assert clebsch(1.0, 1.0, 1.0, 1.0, 0.0, 0.0) == 0

def test_clebsch_symmetry_s0_10():
    c1 = clebsch(1.0, 0.5, 1.5, 0.0, 0.5, 0.5)
    c2 = clebsch(0.5, 1.0, 1.5, 0.5, 0.0, 0.5)
    sign = (-1) ** int(1.0 + 0.5 - 1.5)
    assert c1 == pytest.approx(sign * c2, abs=1e-10)

def test_convert_unit_identity_s0_11():
    assert convert_unit(5.0, 'meV', 'meV') == pytest.approx(5.0)

def test_convert_unit_meV_to_GHz_s0_12():
    result = convert_unit(1.0, 'meV', 'GHz')
    assert result == pytest.approx(241.8, rel=0.001)

def test_convert_unit_roundtrip_s0_13():
    val = 3.7
    back = convert_unit(convert_unit(val, 'meV', 'GHz'), 'GHz', 'meV')
    assert back == pytest.approx(val, rel=1e-12)

def test_convert_unit_unsupported_orig_s0_14():
    with pytest.raises(TypeError):
        convert_unit(1.0, 'bogus', 'meV')

def test_convert_unit_unsupported_to_s0_15():
    with pytest.raises(TypeError):
        convert_unit(1.0, 'meV', 'bogus')

def test_convert_unit_array_s0_16():
    arr = np.array([1.0, 2.0, 3.0])
    result = convert_unit(arr, 'meV', 'meV')
    np.testing.assert_allclose(result, arr)

def test_convert_GHz_to_meV_s0_17():
    assert convert_GHz_to_meV(1.0) == pytest.approx(0.0041357)

def test_convert_meV_to_GHz_s0_18():
    assert convert_meV_to_GHz(0.0041357) == pytest.approx(1.0)

def test_convert_J_to_meV_s0_19():
    result = convert_J_to_meV(1.0)
    assert result == pytest.approx(1000.0 / 1.602176565e-19, rel=1e-09)

def test_convert_meV_to_J_s0_20():
    result = convert_meV_to_J(1000.0 / 1.602176565e-19)
    assert result == pytest.approx(1.0, rel=1e-09)

def test_convert_meV_to_mK_s0_21():
    assert convert_meV_to_mK(8.6174e-05) == pytest.approx(1.0, rel=1e-06)

def test_convert_mK_to_meV_s0_22():
    assert convert_mK_to_meV(1.0) == pytest.approx(8.6174e-05, rel=1e-06)

def test_convert_GHz_to_mK_s0_23():
    result = convert_GHz_to_mK(1.0)
    expected = 1000000000000.0 * (6.62606957e-34 / 1.3806488e-23)
    assert result == pytest.approx(expected, rel=1e-09)

def test_convert_mK_to_GHz_s0_24():
    result = convert_mK_to_GHz(1.0)
    expected = 1e-12 * (1.3806488e-23 / 6.62606957e-34)
    assert result == pytest.approx(expected, rel=1e-09)

def test_zeta_known_value_s2_q1_s0_25():
    result = zeta(2.0, 1.0)
    assert result == pytest.approx(math.pi ** 2 / 6.0, rel=1e-06)

def test_zeta_known_value_s2_q2_s0_26():
    result = zeta(2.0, 2.0)
    assert result == pytest.approx(math.pi ** 2 / 6.0 - 1.0, rel=1e-06)

def test_zeta_pole_at_one_s0_27():
    with pytest.raises(ValueError):
        zeta(1.0, 1.0)

def _linear_model(x, a, b):
    return a * x + b

def test_iterated_fit_linear_exact_s0_28():
    x = np.linspace(0, 10, 50)
    y = 2.0 * x + 3.0
    rmse, params = iterated_fit(_linear_model, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=3)
    assert rmse < 1e-06
    assert params.shape[1] == 2
    assert np.any(np.all(np.isclose(params, [2.0, 3.0], atol=0.001), axis=1))

def test_iterated_fit_mismatched_data_s0_29():
    x = np.linspace(0, 10, 50)
    y = np.linspace(0, 10, 40)
    with pytest.raises(ValueError):
        iterated_fit(_linear_model, 2, x, y)

def test_iterated_fit_mismatched_bounds_s0_30():
    x = np.linspace(0, 10, 50)
    y = 2.0 * x + 3.0
    with pytest.raises(ValueError):
        iterated_fit(_linear_model, 2, x, y, lower=[0.0], upper=[1.0, 1.0])

def test_iterated_fit_with_guess_array_s0_31():
    x = np.linspace(0, 10, 50)
    y = 2.0 * x + 3.0
    rmse, params = iterated_fit(_linear_model, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=2, guess=[1.0, 1.0])
    assert rmse < 1e-06

def test_iterated_fit_with_guess_callable_s0_32():
    x = np.linspace(0, 10, 50)
    y = 2.0 * x + 3.0
    rmse, params = iterated_fit(_linear_model, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=2, guess=lambda n: np.ones((n, 2)))
    assert rmse < 1e-06

def test_iterated_fit_bad_guess_shape_s0_33():
    x = np.linspace(0, 10, 50)
    y = 2.0 * x + 3.0
    with pytest.raises(ValueError):
        iterated_fit(_linear_model, 2, x, y, guess=lambda n: np.ones((n, 3)))

def test_aaa_constant_function_s0_34():
    z = np.linspace(0.1, 1.0, 20)
    func = np.ones_like(z) * 3.0
    result = aaa(func, z, tol=1e-10, max_iter=20)
    assert 'function' in result
    assert 'poles' in result
    assert 'residues' in result
    assert 'zeros' in result
    assert 'errors' in result
    assert 'rmse' in result
    approx = result['function'](z)
    np.testing.assert_allclose(approx, func, atol=1e-06)

def test_aaa_callable_input_s0_35():
    z = np.linspace(0.1, 1.0, 20)
    result = aaa(lambda x: 1.0 / (x + 1.0), z, tol=1e-10, max_iter=20)
    assert result['rmse'] < 1e-06

def test_aaa_rational_function_s0_36():
    z = np.linspace(0.1, 2.0, 30)
    func = 1.0 / (z + 1.0)
    result = aaa(func, z, tol=1e-12, max_iter=30)
    assert result['rmse'] < 1e-06
    approx = result['function'](z)
    np.testing.assert_allclose(approx, func, atol=1e-06)

def _make_exponential_signal(n, amp, phase):
    return amp * phase ** np.arange(n)

def test_prony_methods_prony_single_exponential_s0_37():
    n = 20
    signal = _make_exponential_signal(n, 2.0, 0.9)
    rmse, params = prony_methods('prony', signal, 1)
    assert rmse < 1e-06
    assert params.shape == (1, 2)
    assert params[0, 0] == pytest.approx(2.0, rel=0.001)
    assert params[0, 1] == pytest.approx(0.9, rel=0.001)

def test_prony_methods_esprit_single_exponential_s0_38():
    n = 20
    signal = _make_exponential_signal(n, 2.0, 0.9)
    rmse, params = prony_methods('esprit', signal, 1)
    assert rmse < 1e-06
    assert params.shape == (1, 2)
    assert params[0, 0] == pytest.approx(2.0, rel=0.001)
    assert params[0, 1] == pytest.approx(0.9, rel=0.001)

def test_espira1_single_exponential_s0_39():
    n = 20
    signal = _make_exponential_signal(n, 2.0, 0.9)
    rmse, params = espira1(signal, 1)
    assert rmse < 0.0001
    assert params.shape == (1, 2)

def test_espira2_single_exponential_s0_40():
    n = 20
    signal = _make_exponential_signal(n, 2.0, 0.9)
    rmse, params = espira2(signal, 1)
    assert rmse < 0.0001
    assert params.shape == (1, 2)

# === Segment 1 ===
import math
from fractions import Fraction
import numpy as np
import pytest
from qutip import utilities as u

def _linear_model_s1(x, a, b):
    return a * x + b

def _make_signal(n=32, amp=1.0, phase=0.9):
    return amp * phase ** np.arange(n)

def test_n_thermal_scalar_negative_w_returns_minus_one_s1_1():
    assert u.n_thermal(-1.0, -1.0) == -1

def test_n_thermal_scalar_zero_w_returns_zero_s1_2():
    assert u.n_thermal(0.0, 1.0) == 0.0

def test_n_thermal_scalar_positive_matches_formula_s1_3():
    w, w_th = (0.5, 2.0)
    expected = 1.0 / (math.exp(w / w_th) - 1.0)
    assert u.n_thermal(w, w_th) == pytest.approx(expected)

def test_n_thermal_array_mixed_signs_with_positive_wth_s1_4():
    w = np.array([-2.0, 0.0, 1.0])
    out = u.n_thermal(w, 1.0)
    assert out[0] == pytest.approx(1.0 / (math.exp(-2.0) - 1.0))
    assert out[1] == 0.0
    assert out[2] == pytest.approx(1.0 / (math.exp(1.0) - 1.0))

def test_n_thermal_array_negative_wth_marks_negative_w_s1_5():
    w = np.array([-1.0, 0.0, 1.0])
    out = u.n_thermal(w, -1.0)
    assert out[0] == -1
    assert out[1] == 0.0
    assert out[2] == 0.0

def test_n_thermal_zero_wth_returns_minus_one_for_negative_s1_6():
    assert u.n_thermal(-3.0, 0.0) == -1

def test_n_thermal_returns_scalar_for_0d_array_s1_7():
    out = u.n_thermal(np.array(1.0), 1.0)
    assert np.isscalar(out) or isinstance(out, float)

def test_clebsch_mismatched_m_returns_zero_s1_8():
    assert u.clebsch(1, 1, 2, 0, 0, 1) == 0

def test_clebsch_known_coupling_1_1_to_2_s1_9():
    assert u.clebsch(1, 1, 2, 1, 1, 2) == pytest.approx(1.0)

def test_clebsch_known_coupling_1_1_to_0_s1_10():
    assert u.clebsch(1, 1, 0, 1, -1, 0) == pytest.approx(1.0 / math.sqrt(3))

def test_clebsch_known_coupling_1_1_to_1_s1_11():
    assert abs(u.clebsch(1, 1, 1, 1, 0, 1)) == pytest.approx(1.0 / math.sqrt(2))

def test_clebsch_half_integer_spins_s1_12():
    assert u.clebsch(0.5, 0.5, 1, 0.5, -0.5, 0) == pytest.approx(1.0 / math.sqrt(2))

def test_clebsch_returns_float_type_s1_13():
    val = u.clebsch(1, 1, 2, 1, 1, 2)
    assert isinstance(val, float)

def test_convert_unit_identity_s1_14():
    assert u.convert_unit(3.5, orig='eV', to='eV') == pytest.approx(3.5)

def test_convert_unit_meV_to_eV_s1_15():
    assert u.convert_unit(1000.0, orig='meV', to='eV') == pytest.approx(1.0)

def test_convert_unit_eV_to_meV_s1_16():
    assert u.convert_unit(1.0, orig='eV', to='meV') == pytest.approx(1000.0)

def test_convert_unit_unsupported_orig_raises_typeerror_s1_17():
    with pytest.raises(TypeError, match='Unsupported unit'):
        u.convert_unit(1.0, orig='furlongs', to='eV')

def test_convert_unit_unsupported_to_raises_typeerror_s1_18():
    with pytest.raises(TypeError, match='Unsupported unit'):
        u.convert_unit(1.0, orig='eV', to='parsecs')

def test_convert_unit_array_input_s1_19():
    arr = np.array([1.0, 2.0, 3.0])
    out = u.convert_unit(arr, orig='meV', to='eV')
    np.testing.assert_allclose(out, arr / 1000.0)

def test_convert_unit_roundtrip_GHz_meV_s1_20():
    val = 5.0
    back = u.convert_unit(u.convert_unit(val, 'GHz', 'meV'), 'meV', 'GHz')
    assert back == pytest.approx(val)

def test_convert_GHz_to_meV_scalar_s1_21():
    assert u.convert_GHz_to_meV(1.0) == pytest.approx(0.0041357)

def test_convert_meV_to_GHz_scalar_s1_22():
    assert u.convert_meV_to_GHz(0.0041357) == pytest.approx(1.0)

def test_convert_J_to_meV_scalar_s1_23():
    assert u.convert_J_to_meV(1.0) == pytest.approx(1000.0 / u._e)

def test_convert_meV_to_J_scalar_s1_24():
    assert u.convert_meV_to_J(1000.0) == pytest.approx(u._e)

def test_convert_meV_to_mK_scalar_s1_25():
    assert u.convert_meV_to_mK(8.6174e-05) == pytest.approx(1.0)

def test_convert_mK_to_meV_scalar_s1_26():
    assert u.convert_mK_to_meV(1.0) == pytest.approx(8.6174e-05)

def test_convert_GHz_to_mK_scalar_s1_27():
    expected = 1000000000000.0 * (u._h / u._kB)
    assert u.convert_GHz_to_mK(1.0) == pytest.approx(expected)

def test_convert_mK_to_GHz_scalar_s1_28():
    expected = 1e-12 * (u._kB / u._h)
    assert u.convert_mK_to_GHz(1.0) == pytest.approx(expected)

def test_convert_helpers_array_input_s1_29():
    arr = np.array([1.0, 2.0])
    np.testing.assert_allclose(u.convert_GHz_to_meV(arr), arr * 0.0041357)
    np.testing.assert_allclose(u.convert_meV_to_GHz(arr), arr / 0.0041357)

def test_version2int_dev_suffix_stripped_s1_30():
    assert u._version2int('1.2.3-dev') == u._version2int('1.2.3')

def test_version2int_rc_suffix_stripped_s1_31():
    assert u._version2int('1.2.3rc1') == u._version2int('1.2.3')

def test_version2int_alpha_beta_post_suffixes_s1_32():
    base = u._version2int('2.0.1')
    assert u._version2int('2.0.1a1') == base
    assert u._version2int('2.0.1b2') == base
    assert u._version2int('2.0.1post3') == base

def test_zeta_pole_at_one_raises_s1_33():
    with pytest.raises(ValueError, match='pole'):
        u.zeta(1.0, 1.0)

def test_zeta_close_to_one_raises_s1_34():
    with pytest.raises(ValueError):
        u.zeta(1.0 + 1e-12, 1.0)

def test_zeta_s2_q1_matches_pi_squared_over_six_s1_35():
    assert u.zeta(2.0, 1.0) == pytest.approx(math.pi ** 2 / 6.0, rel=1e-06)

def test_zeta_s2_q2_matches_pi_squared_over_six_minus_one_s1_36():
    assert u.zeta(2.0, 2.0) == pytest.approx(math.pi ** 2 / 6.0 - 1.0, rel=1e-06)

def test_zeta_returns_complex_s1_37():
    val = u.zeta(2.0, 1.0)
    assert np.iscomplexobj(val)

def test_iterated_fit_mismatched_data_raises_s1_38():
    with pytest.raises(ValueError, match='shape of the provided fit data'):
        u.iterated_fit(_linear_model_s1, 2, [1, 2, 3], [1, 2])

def test_iterated_fit_mismatched_bounds_raises_s1_39():
    x = np.linspace(0, 1, 10)
    y = 2 * x + 1
    with pytest.raises(ValueError, match='shape of the provided fit bounds'):
        u.iterated_fit(_linear_model_s1, 2, x, y, lower=[0], upper=[1, 1])

def test_iterated_fit_callable_guess_wrong_shape_raises_s1_40():
    x = np.linspace(0, 1, 10)
    y = 2 * x + 1
    with pytest.raises(ValueError, match='shape of the provided fit guesses'):
        u.iterated_fit(_linear_model_s1, 2, x, y, guess=lambda N: np.ones((N, 3)))

def test_iterated_fit_recovers_linear_parameters_s1_41():
    x = np.linspace(0, 1, 20)
    y = 3.0 * x + 2.0
    rmse, params = u.iterated_fit(_linear_model_s1, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=3)
    assert rmse < 1e-06
    assert params.shape[1] == 2
    assert np.sum(params[:, 0]) == pytest.approx(3.0, rel=0.001)
    assert np.sum(params[:, 1]) == pytest.approx(2.0, rel=0.001)

def test_iterated_fit_with_callable_guess_s1_42():
    x = np.linspace(0, 1, 20)
    y = 2.0 * x + 1.0
    rmse, params = u.iterated_fit(_linear_model_s1, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=2, guess=lambda N: np.ones((N, 2)))
    assert rmse < 1e-06

def test_iterated_fit_with_array_guess_s1_43():
    x = np.linspace(0, 1, 20)
    y = 2.0 * x + 1.0
    rmse, params = u.iterated_fit(_linear_model_s1, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=2, guess=np.array([1.0, 1.0]))
    assert rmse < 1e-06

def test_iterated_fit_with_bounds_s1_44():
    x = np.linspace(0, 1, 20)
    y = 2.0 * x + 1.0
    rmse, params = u.iterated_fit(_linear_model_s1, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=2, lower=[0.0, 0.0], upper=[10.0, 10.0])
    assert rmse < 1e-06

def test_iterated_fit_with_sigma_scalar_s1_45():
    x = np.linspace(0, 1, 20)
    y = 2.0 * x + 1.0
    rmse, params = u.iterated_fit(_linear_model_s1, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=2, sigma=0.1)
    assert rmse < 1e-06

def test_iterated_fit_with_sigma_array_s1_46():
    x = np.linspace(0, 1, 20)
    y = 2.0 * x + 1.0
    rmse, params = u.iterated_fit(_linear_model_s1, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=2, sigma=np.full(20, 0.1))
    assert rmse < 1e-06

def test_iterated_fit_with_maxfev_s1_47():
    x = np.linspace(0, 1, 20)
    y = 2.0 * x + 1.0
    rmse, params = u.iterated_fit(_linear_model_s1, 2, x, y, target_rmse=1e-06, Nmin=1, Nmax=2, maxfev=1000)
    assert rmse < 1e-06

def test_rmse_perfect_fit_returns_zero_s1_48():
    x = np.linspace(0, 1, 10)
    y = 2 * x + 1
    params = np.array([[2.0, 1.0]])
    assert u._rmse(_linear_model_s1, x, y, params) == 0

def test_rmse_with_none_params_uses_fun_as_prediction_s1_49():
    x = np.linspace(0, 1, 10)
    y = 2 * x + 1
    assert u._rmse(y, x, y, None) == 0

def test_rmse_nonzero_for_imperfect_fit_s1_50():
    x = np.linspace(0, 1, 10)
    y = 2 * x + 1
    params = np.array([[1.0, 0.0]])
    val = u._rmse(_linear_model_s1, x, y, params)
    assert val > 0

def test_pack_and_unpack_roundtrip_s1_51():
    arr = np.arange(6, dtype=float).reshape(3, 2)
    packed = u._pack(arr)
    assert packed.shape == (6,)
    unpacked = u._unpack(packed, 2)
    np.testing.assert_array_equal(unpacked, arr)

def test_evaluate_sums_terms_s1_52():
    x = np.array([1.0, 2.0])
    params = np.array([[1.0, 0.0], [2.0, 0.0]])
    out = u._evaluate(_linear_model_s1, x, params)
    np.testing.assert_allclose(out, 3.0 * x)

def test_aaa_approximation_is_accurate_s1_53():
    z = np.linspace(-1, 1, 30)
    f = np.exp(z)
    result = u.aaa(f, z, tol=1e-10, max_iter=20)
    approx = result['function'](z)
    np.testing.assert_allclose(approx, f, atol=1e-06)

def test_aaa_errors_array_length_bounded_by_max_iter_s1_54():
    z = np.linspace(-1, 1, 20)
    f = np.exp(z)
    result = u.aaa(f, z, max_iter=5)
    assert len(result['errors']) <= 5

def test_aaa_rmse_is_small_for_smooth_function_s1_55():
    z = np.linspace(-1, 1, 30)
    f = np.exp(z)
    result = u.aaa(f, z, tol=1e-10, max_iter=20)
    assert result['rmse'] < 1e-06

def test_compute_cauchy_matrix_shape_s1_56():
    z = np.array([1.0, 2.0, 3.0])
    sp = np.array([0.5, 1.5])
    C = u._compute_cauchy_matrix(z, sp)
    assert C.shape == (3, 2)

def test_compute_cauchy_matrix_avoids_division_by_zero_s1_57():
    z = np.array([1.0, 2.0])
    sp = np.array([1.0, 2.0])
    C = u._compute_cauchy_matrix(z, sp)
    assert np.all(np.isfinite(C))

def test_compute_cauchy_matrix_values_s1_58():
    z = np.array([2.0])
    sp = np.array([1.0])
    C = u._compute_cauchy_matrix(z, sp)
    assert C[0, 0] == pytest.approx(1.0)

def test_get_rational_approx_without_func_s1_59():
    cauchy = np.array([[1.0], [0.5]])
    weights = np.array([1.0])
    values = np.array([2.0])
    out = u._get_rational_approx(cauchy, weights, values)
    np.testing.assert_allclose(out, np.array([2.0, 2.0]))

def test_prony_model_values_s1_60():
    out = u._prony_model(4, 2.0, 0.5)
    np.testing.assert_allclose(out, 2.0 * np.array([1.0, 0.5, 0.25, 0.125]))

def test_prony_methods_prony_recovers_single_exponential_s1_61():
    signal = _make_signal()
    rmse, params = u.prony_methods('prony', signal, 1)
    assert rmse < 1e-06
    assert params.shape == (1, 2)

def test_prony_methods_esprit_recovers_single_exponential_s1_62():
    signal = _make_signal()
    rmse, params = u.prony_methods('esprit', signal, 1)
    assert rmse < 1e-06
    assert params.shape == (1, 2)

def test_prony_methods_returns_tuple_s1_63():
    signal = _make_signal()
    out = u.prony_methods('prony', signal, 1)
    assert isinstance(out, tuple)
    assert len(out) == 2

def test_espira1_returns_tuple_with_small_rmse_s1_64():
    signal = _make_signal(n=32, amp=1.0, phase=0.9)
    rmse, params = u.espira1(signal, 1)
    assert isinstance(rmse, float)
    assert params.shape == (1, 2)
    assert rmse < 0.001

def test_espira2_returns_tuple_with_small_rmse_s1_65():
    signal = _make_signal(n=32, amp=1.0, phase=0.9)
    rmse, params = u.espira2(signal, 1)
    assert isinstance(rmse, float)
    assert params.shape == (1, 2)
    assert rmse < 0.001

def test_espira1_with_tol_argument_s1_66():
    signal = _make_signal(n=32, amp=1.0, phase=0.9)
    rmse, params = u.espira1(signal, 1, tol=1e-10)
    assert rmse < 0.001

def test_espira2_with_tol_argument_s1_67():
    signal = _make_signal(n=32, amp=1.0, phase=0.9)
    rmse, params = u.espira2(signal, 1, tol=1e-10)
    assert rmse < 0.001
