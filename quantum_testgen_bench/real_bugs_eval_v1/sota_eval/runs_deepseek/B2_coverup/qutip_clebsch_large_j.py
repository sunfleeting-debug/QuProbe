# === Segment 0 ===
import math
import numpy as np
import pytest
from qutip.utilities import clebsch

def test_clebsch_mismatched_m3_returns_zero_s0_1():
    assert clebsch(1, 1, 2, 1, 0, 0) == 0
    assert clebsch(0.5, 0.5, 1, 0.5, 0.5, 0) == 0

def test_clebsch_known_values_s0_2():
    val = clebsch(1, 1, 2, 1, -1, 0)
    assert val == pytest.approx(1.0 / math.sqrt(6.0), rel=1e-12)
    val = clebsch(1, 1, 2, 0, 0, 0)
    assert val == pytest.approx(math.sqrt(2.0 / 3.0), rel=1e-12)
    val = clebsch(0.5, 0.5, 1, 0.5, -0.5, 0)
    assert val == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-12)
    val = clebsch(0.5, 0.5, 1, 0.5, 0.5, 1)
    assert val == pytest.approx(1.0, rel=1e-12)

def test_clebsch_negative_sign_branch_s0_3():
    val = clebsch(1, 1, 1, 0, 1, 1)
    assert val == pytest.approx(-1.0 / math.sqrt(2.0), rel=1e-12)
    assert val < 0

def test_clebsch_zero_S_branch_s0_4():
    val = clebsch(1, 1, 1, 0, 0, 0)
    assert val == 0.0

def test_clebsch_large_angular_momentum_no_overflow_s0_5():
    val = clebsch(50, 50, 100, 50, -50, 0)
    assert np.isfinite(val)
    assert abs(val) <= 1.0 + 1e-12
    val_swapped = clebsch(50, 50, 100, -50, 50, 0)
    assert val == pytest.approx(val_swapped, rel=1e-12)

def test_clebsch_orthogonality_sum_s0_6():
    j1, j2, J, M = (2, 2, 3, 1)
    total = 0.0
    for m1 in np.arange(-j1, j1 + 1):
        m2 = M - m1
        if -j2 <= m2 <= j2:
            c = clebsch(j1, j2, J, m1, m2, M)
            total += c * c
    assert total == pytest.approx(1.0, rel=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
from qutip.utilities import aaa

def test_aaa_callable_function_returns_expected_dict_s1_1():
    z = np.linspace(0.1, 10.0, 200)
    func = lambda x: 1.0 / (x + 1.0)
    result = aaa(func, z, tol=1e-10, max_iter=50)
    assert isinstance(result, dict)
    expected_keys = {'function', 'poles', 'residues', 'zeros', 'errors', 'rmse', 'support points', 'values at support', 'indices', 'indices ordered'}
    assert expected_keys.issubset(result.keys())
    assert callable(result['function'])
    assert result['errors'].ndim == 1
    assert result['errors'].size >= 1
    assert result['errors'][-1] <= 1e-10 * np.linalg.norm(func(z), np.inf)
    assert result['rmse'] < 1e-08
    assert result['support points'].size == result['errors'].size
    assert result['values at support'].size == result['errors'].size
    assert result['indices ordered'].size == result['errors'].size
    assert result['indices'].size == z.size - result['errors'].size
    approx = result['function'](z)
    assert approx.shape == z.shape
    assert np.allclose(approx, func(z), atol=1e-08)

def test_aaa_array_input_and_reshaped_output_s1_2():
    z = np.linspace(0.5, 5.0, 100)
    values = np.exp(-z)
    result = aaa(values, z, tol=1e-10, max_iter=50)
    assert callable(result['function'])
    assert result['errors'][-1] <= 1e-10 * np.linalg.norm(values, np.inf)
    assert result['rmse'] < 1e-08
    approx = result['function'](z)
    assert approx.shape == z.shape
    assert np.allclose(approx, values, atol=1e-08)
    z2d = z.reshape(10, 10)
    approx2d = result['function'](z2d)
    assert approx2d.shape == z2d.shape
    assert np.allclose(approx2d.ravel(), values, atol=1e-08)

def test_aaa_max_iter_reached_without_convergence_s1_3():
    z = np.linspace(0.1, 10.0, 200)
    func = lambda x: 1.0 / (x + 1.0)
    result = aaa(func, z, tol=0.0, max_iter=3)
    assert result['errors'].size == 3
    assert result['support points'].size == 3
    assert result['values at support'].size == 3
    assert result['indices ordered'].size == 3
    assert result['indices'].size == z.size - 3
    assert callable(result['function'])
    assert np.isfinite(result['rmse'])

def test_aaa_early_break_on_tolerance_s1_4():
    z = np.linspace(0.1, 10.0, 200)
    func = lambda x: 1.0 / (x + 1.0)
    result = aaa(func, z, tol=1e-10, max_iter=100)
    assert result['errors'].size < 100
    assert result['errors'][-1] <= 1e-10 * np.linalg.norm(func(z), np.inf)
    assert result['support points'].size == result['errors'].size
    assert result['indices ordered'].size == result['errors'].size

# === Segment 2 ===
import numpy as np
from qutip.utilities import espira2

def _make_signal(n_modes=2, M=64, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(M)
    signal = np.zeros(M, dtype=np.complex128)
    for _ in range(n_modes):
        amp = rng.uniform(0.5, 1.5) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        phase = np.exp(1j * rng.uniform(0.1, 2.5))
        signal += amp * phase ** t
    return signal

def test_espira2_returns_rmse_and_params_s2_1():
    signal = _make_signal(n_modes=2, M=64, seed=1)
    rmse, params = espira2(signal, n=2, tol=1e-13)
    assert np.isscalar(rmse)
    assert np.isfinite(rmse)
    assert np.real(rmse) >= 0.0
    params = np.asarray(params)
    assert params.ndim == 2
    assert params.shape[1] == 2
    assert params.shape[0] >= 1
    assert np.all(np.isfinite(params))

def test_espira2_single_mode_returns_valid_parameters_s2_2():
    M = 32
    t = np.arange(M)
    amp = 1.3 * np.exp(1j * 0.4)
    phase = np.exp(1j * 0.7)
    signal = amp * phase ** t
    rmse, params = espira2(signal, n=1, tol=1e-13)
    assert np.isfinite(rmse)
    assert np.real(rmse) >= 0.0
    params = np.asarray(params)
    assert params.ndim == 2
    assert params.shape[1] == 2
    assert params.shape[0] >= 1
    assert np.all(np.isfinite(params))
    reconstructed = np.zeros(M, dtype=np.complex128)
    for a, p in params:
        reconstructed += a * p ** t
    assert reconstructed.shape == signal.shape
    assert np.all(np.isfinite(reconstructed))

def test_espira2_three_modes_s2_3():
    signal = _make_signal(n_modes=3, M=96, seed=7)
    rmse, params = espira2(signal, n=3, tol=1e-13)
    assert np.isfinite(rmse)
    assert np.real(rmse) >= 0.0
    params = np.asarray(params)
    assert params.shape[1] == 2
    assert np.all(np.isfinite(params))

def test_espira2_loose_tolerance_s2_4():
    signal = _make_signal(n_modes=2, M=48, seed=3)
    rmse, params = espira2(signal, n=2, tol=0.001)
    assert np.isfinite(rmse)
    assert np.real(rmse) >= 0.0
    params = np.asarray(params)
    assert params.shape[1] == 2
    assert np.all(np.isfinite(params))

# === Segment 3 ===
import numpy as np
import pytest
from scipy.special import zeta as scipy_zeta
from qutip.utilities import zeta

def test_zeta_pole_raises_value_error_s3_1():
    with pytest.raises(ValueError, match='pole'):
        zeta(1.0, 1.0)

def test_zeta_matches_scipy_for_real_arguments_s3_2():
    result = zeta(2.0, 1.0)
    assert np.isclose(result, scipy_zeta(2.0, 1.0), rtol=1e-10, atol=1e-12)

def test_zeta_accepts_complex_arguments_and_returns_complex_s3_3():
    result = zeta(2.0 + 0.5j, 1.0 + 0.25j, N=30, M=10)
    assert isinstance(result, (complex, np.complexfloating))
    assert np.isfinite(result.real)
    assert np.isfinite(result.imag)

def test_zeta_bernoulli_loop_branches_s3_4():
    result_m1 = zeta(2.0, 1.0, N=20, M=1)
    result_m3 = zeta(2.0, 1.0, N=20, M=3)
    assert np.isfinite(result_m1)
    assert np.isfinite(result_m3)
    assert np.isclose(result_m1, scipy_zeta(2.0, 1.0), rtol=1e-06, atol=1e-08)
    assert np.isclose(result_m3, scipy_zeta(2.0, 1.0), rtol=1e-10, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from qutip.utilities import prony_methods

def test_prony_methods_prony_branch_s4_1():
    phases = np.array([0.5 + 0.5j, -0.25 + 0.75j])
    amplitudes = np.array([1.5 - 0.5j, -0.75 + 1.25j])
    k = np.arange(8)
    signal = amplitudes[0] * phases[0] ** k + amplitudes[1] * phases[1] ** k
    rmse, params = prony_methods('prony', signal, 2)
    assert isinstance(rmse, (float, np.floating, complex, np.complexfloating))
    assert abs(rmse) == pytest.approx(0.0, abs=1e-10)
    assert params.shape == (2, 2)
    reconstructed = np.zeros_like(signal)
    for amp, phase in params:
        reconstructed += amp * phase ** k
    np.testing.assert_allclose(reconstructed, signal, atol=1e-08)

def test_prony_methods_esprit_branch_s4_2():
    phases = np.array([0.5 + 0.5j, -0.25 + 0.75j])
    amplitudes = np.array([1.5 - 0.5j, -0.75 + 1.25j])
    k = np.arange(8)
    signal = amplitudes[0] * phases[0] ** k + amplitudes[1] * phases[1] ** k
    rmse, params = prony_methods('esprit', signal, 2)
    assert isinstance(rmse, (float, np.floating, complex, np.complexfloating))
    assert abs(rmse) == pytest.approx(0.0, abs=1e-10)
    assert params.shape == (2, 2)
    reconstructed = np.zeros_like(signal)
    for amp, phase in params:
        reconstructed += amp * phase ** k
    np.testing.assert_allclose(reconstructed, signal, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import utilities

def test_espira1_basic_s5_1():
    """Exercise all lines of espira1 (959-981) with a simple signal."""
    M = 32
    t = np.arange(M)
    phases = np.array([0.9 * np.exp(1j * 0.3), 0.8 * np.exp(-1j * 0.5)])
    amps = np.array([1.0, 0.5])
    signal = amps[0] * phases[0] ** t + amps[1] * phases[1] ** t
    rmse, params = utilities.espira1(signal, n=2)
    assert np.isscalar(rmse)
    assert np.isfinite(rmse)
    assert np.real(rmse) >= 0.0
    assert isinstance(params, np.ndarray)
    assert params.ndim == 2
    assert params.shape[1] == 2
    assert params.shape[0] >= 1
    assert np.all(np.isfinite(params))

def test_espira1_single_mode_s5_2():
    """Exercise espira1 with a single mode (n=1)."""
    M = 16
    t = np.arange(M)
    phase = 0.95 * np.exp(1j * 0.2)
    signal = 2.0 * phase ** t
    rmse, params = utilities.espira1(signal, n=1)
    assert np.isscalar(rmse)
    assert np.isfinite(rmse)
    assert np.real(rmse) >= 0.0
    assert isinstance(params, np.ndarray)
    assert params.ndim == 2
    assert params.shape[1] == 2
    assert np.all(np.isfinite(params))

def test_espira1_loose_tol_s5_3():
    """Exercise espira1 with a loose tolerance so AAA converges early."""
    M = 24
    t = np.arange(M)
    signal = np.exp(1j * 0.4 * t) + 0.3 * np.exp(-1j * 0.7 * t)
    rmse, params = utilities.espira1(signal, n=2, tol=0.001)
    assert np.isscalar(rmse)
    assert np.isfinite(rmse)
    assert np.real(rmse) >= 0.0
    assert isinstance(params, np.ndarray)
    assert params.ndim == 2
    assert params.shape[1] == 2
    assert np.all(np.isfinite(params))

def test_espira1_real_signal_s5_4():
    """Exercise espira1 with a real-valued signal."""
    M = 20
    t = np.arange(M)
    signal = np.cos(0.5 * t) + 0.2 * np.sin(1.1 * t)
    rmse, params = utilities.espira1(signal, n=2)
    assert np.isscalar(rmse)
    assert np.isfinite(rmse)
    assert np.real(rmse) >= 0.0
    assert isinstance(params, np.ndarray)
    assert params.ndim == 2
    assert params.shape[1] == 2
    assert np.all(np.isfinite(params))

# === Segment 6 ===
import numpy as np
import pytest
from qutip.utilities import n_thermal

def test_n_thermal_nonpositive_temperature_scalar_s6_1():
    result = n_thermal(-1.0, 0.0)
    assert isinstance(result, float)
    assert result == -1.0
    result = n_thermal(1.0, -1.0)
    assert isinstance(result, float)
    assert result == 0.0

def test_n_thermal_nonpositive_temperature_array_s6_2():
    w = np.array([-2.0, 0.0, 3.0])
    result = n_thermal(w, 0.0)
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.array([-1.0, 0.0, 0.0]))

def test_n_thermal_positive_temperature_scalar_s6_3():
    result = n_thermal(1.0, 1.0)
    assert isinstance(result, float)
    assert result == pytest.approx(1.0 / (np.exp(1.0) - 1.0))
    result = n_thermal(0.0, 1.0)
    assert isinstance(result, float)
    assert result == 0.0

def test_n_thermal_positive_temperature_array_s6_4():
    w = np.array([0.0, 1.0, 2.0])
    result = n_thermal(w, 1.0)
    assert isinstance(result, np.ndarray)
    expected = np.array([0.0, 1.0 / (np.exp(1.0) - 1.0), 1.0 / (np.exp(2.0) - 1.0)])
    np.testing.assert_allclose(result, expected)

# === Segment 7 ===
import numpy as np
import pytest
from qutip.utilities import convert_unit, _unit_factor_tbl

def test_convert_unit_unsupported_orig_raises_s7_1():
    with pytest.raises(TypeError, match='Unsupported unit bad_unit'):
        convert_unit(1.0, orig='bad_unit', to='GHz')

def test_convert_unit_unsupported_to_raises_s7_2():
    with pytest.raises(TypeError, match='Unsupported unit bad_unit'):
        convert_unit(1.0, orig='meV', to='bad_unit')

def test_convert_unit_valid_conversion_s7_3():
    result = convert_unit(1.0, orig='meV', to='GHz')
    expected = _unit_factor_tbl['meV'] / _unit_factor_tbl['GHz']
    assert result == pytest.approx(expected)

def test_convert_unit_array_conversion_s7_4():
    values = np.array([1.0, 2.0, 3.0])
    result = convert_unit(values, orig='eV', to='mK')
    expected = values * (_unit_factor_tbl['eV'] / _unit_factor_tbl['mK'])
    np.testing.assert_allclose(result, expected)

# === Segment 8 ===
import numpy as np
import pytest
from qutip.utilities import convert_GHz_to_meV

def test_convert_GHz_to_meV_scalar_s8_1():
    result = convert_GHz_to_meV(1.0)
    assert result == pytest.approx(0.0041357)
    assert isinstance(result, float)

def test_convert_GHz_to_meV_zero_s8_2():
    assert convert_GHz_to_meV(0.0) == 0.0

def test_convert_GHz_to_meV_array_s8_3():
    w = np.array([1.0, 2.0, 3.0])
    result = convert_GHz_to_meV(w)
    expected = w * 0.0041357
    assert np.allclose(result, expected)
    assert result.shape == w.shape

# === Segment 9 ===
import numpy as np
import pytest
from qutip.utilities import convert_meV_to_GHz

def test_convert_meV_to_GHz_scalar_s9_1():
    """Test conversion of a scalar energy value from meV to GHz."""
    result = convert_meV_to_GHz(0.0041357)
    assert result == pytest.approx(1.0)
    assert isinstance(result, float)

def test_convert_meV_to_GHz_zero_s9_2():
    """Test conversion of zero energy."""
    result = convert_meV_to_GHz(0.0)
    assert result == 0.0

def test_convert_meV_to_GHz_array_s9_3():
    """Test conversion of an array of energy values from meV to GHz."""
    w_meV = np.array([0.0041357, 0.0082714, 0.0])
    result = convert_meV_to_GHz(w_meV)
    expected = np.array([1.0, 2.0, 0.0])
    assert np.allclose(result, expected)

def test_convert_meV_to_GHz_roundtrip_s9_4():
    """Test that converting meV -> GHz -> meV returns the original value."""
    from qutip.utilities import convert_GHz_to_meV
    original = 2.5
    converted = convert_meV_to_GHz(original)
    roundtrip = convert_GHz_to_meV(converted)
    assert roundtrip == pytest.approx(original)

# === Segment 10 ===
import numpy as np
import pytest
from qutip.utilities import convert_J_to_meV, convert_meV_to_J, _e

def test_convert_J_to_meV_scalar_s10_1():
    result = convert_J_to_meV(1.0)
    expected = 1000.0 / _e
    assert result == pytest.approx(expected)
    assert result == pytest.approx(6.241509074460763e+21)

def test_convert_J_to_meV_zero_s10_2():
    assert convert_J_to_meV(0.0) == 0.0

def test_convert_J_to_meV_array_s10_3():
    w = np.array([0.0, 1.0, 2.0])
    result = convert_J_to_meV(w)
    expected = 1000.0 * w / _e
    assert isinstance(result, np.ndarray)
    assert np.allclose(result, expected)

def test_convert_J_to_meV_roundtrip_s10_4():
    w_meV = 5.0
    w_J = convert_meV_to_J(w_meV)
    assert convert_J_to_meV(w_J) == pytest.approx(w_meV)

# === Segment 11 ===
import numpy as np
import pytest
from qutip.utilities import convert_meV_to_mK, convert_mK_to_meV

def test_convert_meV_to_mK_scalar_s11_1():
    result = convert_meV_to_mK(1.0)
    assert result == pytest.approx(1.0 / 8.6174e-05)
    assert isinstance(result, float)

def test_convert_meV_to_mK_array_s11_2():
    w = np.array([0.0, 8.6174e-05, 0.000172348])
    result = convert_meV_to_mK(w)
    expected = w / 8.6174e-05
    assert np.allclose(result, expected)
    assert np.allclose(result, [0.0, 1.0, 2.0])

def test_convert_meV_to_mK_roundtrip_s11_3():
    w = 0.5
    assert convert_mK_to_meV(convert_meV_to_mK(w)) == pytest.approx(w)

# === Segment 12 ===
import numpy as np
import pytest
from qutip import utilities

def test_convert_GHz_to_mK_scalar_s12_1():
    """Exercise the scalar conversion path and verify the result."""
    result = utilities.convert_GHz_to_mK(1.0)
    expected = 1000000000000.0 * (utilities._h / utilities._kB)
    assert result == pytest.approx(expected)
    assert result == pytest.approx(47.992433484894924, rel=1e-12)

def test_convert_GHz_to_mK_array_s12_2():
    """Exercise the array conversion path and verify elementwise results."""
    values = np.array([0.0, 1.0, 2.5])
    result = utilities.convert_GHz_to_mK(values)
    expected = values * 1000000000000.0 * (utilities._h / utilities._kB)
    assert isinstance(result, np.ndarray)
    assert result.shape == values.shape
    np.testing.assert_allclose(result, expected)
    assert result[0] == 0.0

# === Segment 13 ===
import numpy as np
import pytest
from qutip import utilities

def test_convert_mK_to_GHz_scalar_s13_1():
    w = 1.0
    expected = w * 1e-12 * (utilities._kB / utilities._h)
    result = utilities.convert_mK_to_GHz(w)
    assert result == pytest.approx(expected)
    assert result == pytest.approx(0.0208366, rel=0.0001)

def test_convert_mK_to_GHz_array_s13_2():
    w = np.array([0.0, 1.0, 2.5])
    expected = w * 1e-12 * (utilities._kB / utilities._h)
    result = utilities.convert_mK_to_GHz(w)
    assert isinstance(result, np.ndarray)
    assert result.shape == w.shape
    np.testing.assert_allclose(result, expected)

# === Segment 14 ===
import numpy as np
import pytest
from qutip.utilities import _fit

def _model(x, a, b):
    return a * x + b

def test_fit_returns_early_when_bounds_invalid_s14_1():
    xdata = np.array([0.0, 1.0, 2.0, 3.0])
    ydata = 2.0 * xdata + 1.0
    guesses = np.array([[2.0, 1.0]])
    lower = np.array([1.0, 1.0])
    upper = np.array([1.0, 1.0])
    rmse, params = _fit(_model, 2, xdata, ydata, guesses, lower, upper, sigma=None, maxfev=100, method='trf')
    assert np.allclose(params, guesses)
    assert rmse == pytest.approx(0.0)

def test_fit_trf_method_with_scalar_sigma_s14_2():
    xdata = np.linspace(0.0, 5.0, 20)
    ydata = 3.0 * xdata + 2.0
    guesses = np.array([[1.0, 1.0]])
    lower = np.array([-10.0, -10.0])
    upper = np.array([10.0, 10.0])
    rmse, params = _fit(_model, 2, xdata, ydata, guesses, lower, upper, sigma=0.1, maxfev=1000, method='trf')
    assert params.shape == (1, 2)
    assert np.allclose(params[0], [3.0, 2.0], atol=0.0001)
    assert rmse < 0.0001

def test_fit_lm_method_with_array_sigma_s14_3():
    xdata = np.linspace(0.0, 5.0, 20)
    ydata = 3.0 * xdata + 2.0
    guesses = np.array([[1.0, 1.0]])
    lower = np.array([-np.inf, -np.inf])
    upper = np.array([np.inf, np.inf])
    sigma = np.full_like(xdata, 0.1)
    rmse, params = _fit(_model, 2, xdata, ydata, guesses, lower, upper, sigma=sigma, maxfev=1000, method='lm')
    assert params.shape == (1, 2)
    assert np.allclose(params[0], [3.0, 2.0], atol=0.0001)
    assert rmse < 0.0001

def test_fit_trf_method_with_none_sigma_s14_4():
    xdata = np.linspace(0.0, 5.0, 20)
    ydata = 3.0 * xdata + 2.0
    guesses = np.array([[1.0, 1.0]])
    lower = np.array([-10.0, -10.0])
    upper = np.array([10.0, 10.0])
    rmse, params = _fit(_model, 2, xdata, ydata, guesses, lower, upper, sigma=None, maxfev=1000, method='trf')
    assert params.shape == (1, 2)
    assert np.allclose(params[0], [3.0, 2.0], atol=0.0001)
    assert rmse < 0.0001
