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

def test_fceg_r1_n_thermal_complex_phase_energy_s1_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    energies = np.abs(psi) ** 2
    w_th = 0.5
    res = n_thermal(energies, w_th)
    ref = 1.0 / (np.exp(energies / w_th) - 1.0)
    np.testing.assert_allclose(res, ref, rtol=1e-12, atol=1e-14)
    assert n_thermal(0.0, w_th) == 0.0
    neg = n_thermal(np.array([-1.0, 0.0, 1.0]), -2.0)
    np.testing.assert_allclose(neg, np.array([-1.0, 0.0, 0.0]))

def test_fceg_r1_clebsch_density_matrix_trace_s1_2():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    tr = float(np.real(np.trace(rho)))
    assert abs(tr - 1.0) < 1e-12
    c = clebsch(1, 1, 1, 1, -1, 0)
    np.testing.assert_allclose(c, 1.0 / math.sqrt(2.0), rtol=1e-12, atol=1e-14)
    assert clebsch(1, 1, 1, 1, 0, 0) == 0
    c2 = clebsch(0.5, 0.5, 1, 0.5, -0.5, 0)
    np.testing.assert_allclose(c2, 1.0 / math.sqrt(2.0), rtol=1e-12, atol=1e-14)

def test_fceg_r1_convert_unit_unitary_roundtrip_s1_3():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    val = float(np.abs(U[0, 0]))
    e = 1.602176565e-19
    h = 6.62606957e-34
    kB = 1.3806488e-23
    tbl = {'J': 1.0, 'eV': e, 'meV': 0.001 * e, 'GHz': 1000000000.0 * h, 'mK': 0.001 * kB}
    for orig in tbl:
        for to in tbl:
            expected = val * (tbl[orig] / tbl[to])
            got = convert_unit(val, orig, to)
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-30)
    np.testing.assert_allclose(convert_unit(convert_unit(val, 'meV', 'GHz'), 'GHz', 'meV'), val, rtol=1e-12, atol=1e-30)
    with pytest.raises(TypeError):
        convert_unit(1.0, 'foo')
    with pytest.raises(TypeError):
        convert_unit(1.0, 'meV', 'bar')

def test_fceg_r1_zeta_nonhermitian_complex_s1_4():
    rng = np.random.default_rng(42)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = complex(np.linalg.eigvals(M)[0])
    q = 0.5 + 0.25j
    res = zeta(s, q, N=20, M=15)
    Nref = 20000
    ref = sum(((k + q) ** (-s) for k in range(Nref + 1)))
    a = Nref + 1 + q
    ref += a ** (1 - s) / (s - 1) + 0.5 * a ** (-s)
    np.testing.assert_allclose(res, ref, rtol=0.0001, atol=1e-06)
    with pytest.raises(ValueError):
        zeta(1.0, 0.5)

def test_fceg_r1_aaa_noncommuting_invariance_s1_5():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    assert np.linalg.norm(A @ B - B @ A) > 1e-06
    z = np.linspace(-1.0, 1.0, 8) + 0.1j * np.linspace(-1.0, 1.0, 8)
    func = np.exp(z) / (1.0 + z ** 2)
    res = aaa(func, z, tol=1e-13, max_iter=20)
    r = res['function']
    np.testing.assert_allclose(r(z), func, rtol=1e-06, atol=1e-08)
    assert res['rmse'] < 1e-06
    assert res['poles'].shape == res['residues'].shape
    assert res['zeros'].shape[0] >= 0

def test_fceg_r1_iterated_fit_complex_density_s1_6():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    xdata = np.linspace(0.0, 1.0, 6)
    ydata = np.real(rho[0, 0]) * xdata + np.real(rho[0, 1])

    def _linear_model(x, a, b):
        return a * x + b
    rmse, params = iterated_fit(_linear_model, 2, xdata, ydata, target_rmse=1e-08, Nmin=1, Nmax=3)
    assert rmse < 1e-06
    ref_params = np.polyfit(xdata, ydata, 1)
    total = params.sum(axis=0)
    np.testing.assert_allclose(total[0], ref_params[0], rtol=0.0001, atol=1e-06)
    np.testing.assert_allclose(total[1], ref_params[1], rtol=0.0001, atol=1e-06)
    with pytest.raises(ValueError):
        iterated_fit(_linear_model, 2, xdata, ydata[:-1])

def test_fceg_r1_factorial_exact_rationals_s1_7():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    exps = np.round(np.angle(U[0, 0]) * 4).astype(int)
    arr = np.array([exps, 1, -1, 2, 0], dtype=np.int32)
    expected_num = 1
    expected_den = 1
    for i, v in enumerate(arr):
        v = int(v)
        if v > 0:
            expected_num *= (i + 1) ** v
        elif v < 0:
            expected_den *= (i + 1) ** (-v)
    expected = Fraction(expected_num, expected_den)
    got = _to_long(arr)
    assert got == expected
    a = np.zeros(5, dtype=np.int32)
    _factorial_prod(3, a)
    np.testing.assert_array_equal(a, np.array([1, 1, 1, 0, 0]))
    _factorial_div(2, a)
    np.testing.assert_array_equal(a, np.array([0, 0, 1, 0, 0]))

def test_fceg_r1_version2int_general_matrix_s1_8():
    rng = np.random.default_rng(42)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    major = int(abs(np.real(M[0, 0])) * 10) % 10
    minor = int(abs(np.imag(M[0, 1])) * 10) % 10
    patch = int(abs(np.real(M[1, 1])) * 10) % 10
    version = f'{major}.{minor}.{patch}'
    expected = major * 100 ** 3 + minor * 100 ** 2 + patch * 100 ** 1
    assert _version2int(version) == expected
    assert _version2int('1.2.3-dev') == _version2int('1.2.3')
    assert _version2int('1.2.3rc1') == _version2int('1.2.3')
    assert _version2int('1.2.3a1') == _version2int('1.2.3')
    assert _version2int('1.2.3b1') == _version2int('1.2.3')
    assert _version2int('1.2.3post1') == _version2int('1.2.3')

# === Segment 2 ===
import math
from fractions import Fraction
import numpy as np
import pytest
from qutip.utilities import n_thermal, clebsch, convert_unit, iterated_fit, aaa, prony_methods, espira1, espira2, _factorial_prod, _factorial_div, _to_long, _version2int, zeta, _pack, _unpack, _evaluate, _rmse, _fit, _compute_cauchy_matrix, _get_rational_approx, _prz, _prony_model, convert_GHz_to_meV, convert_meV_to_GHz, convert_J_to_meV, convert_meV_to_J, convert_meV_to_mK, convert_mK_to_meV, convert_GHz_to_mK, convert_mK_to_GHz

def _linear_model_s2(x, a, b):
    return a * x + b

def test_fceg_r2_convert_unit_roundtrip_and_identity_s2_1():
    for unit in ('J', 'eV', 'meV', 'GHz', 'mK'):
        assert convert_unit(3.25, unit, unit) == pytest.approx(3.25, rel=1e-12)
    w = 0.5
    back = convert_unit(convert_unit(w, 'meV', 'mK'), 'mK', 'meV')
    np.testing.assert_allclose(back, w, rtol=1e-12, atol=1e-15)
    wj = 1.602176565e-19
    backj = convert_unit(convert_unit(wj, 'J', 'meV'), 'meV', 'J')
    np.testing.assert_allclose(backj, wj, rtol=1e-12, atol=1e-30)

def test_fceg_r2_convert_unit_invalid_units_contract_s2_2():
    with pytest.raises(TypeError, match='Unsupported unit foo'):
        convert_unit(1, 'foo')
    with pytest.raises(TypeError, match='Unsupported unit bar'):
        convert_unit(1, 'meV', 'bar')

def test_fceg_r2_dedicated_converters_cross_consistency_s2_3():
    w = 0.123
    np.testing.assert_allclose(convert_mK_to_meV(convert_meV_to_mK(w)), w, rtol=1e-12, atol=1e-15)
    g = 2.0
    np.testing.assert_allclose(convert_mK_to_GHz(convert_GHz_to_mK(g)), g, rtol=1e-12, atol=1e-15)
    j = 1.602176565e-19
    np.testing.assert_allclose(convert_meV_to_J(convert_J_to_meV(j)), j, rtol=1e-12, atol=1e-30)

def test_fceg_r2_clebsch_selection_and_known_values_s2_4():
    assert clebsch(1, 1, 2, 0, 0, 1) == 0
    assert clebsch(1, 1, 1, 1, 0, 0) == 0
    val = clebsch(1, 1, 1, 1, -1, 0)
    np.testing.assert_allclose(abs(val), 1.0 / math.sqrt(2.0), rtol=1e-10, atol=1e-12)
    val2 = clebsch(0.5, 0.5, 1, 0.5, -0.5, 0)
    np.testing.assert_allclose(abs(val2), 1.0 / math.sqrt(2.0), rtol=1e-10, atol=1e-12)
    a = clebsch(1, 1, 2, 1, -1, 0)
    b = clebsch(1, 1, 2, -1, 1, 0)
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)

def test_fceg_r2_to_long_exact_fraction_s2_5():
    arr = np.array([2, 1, 0, 0], dtype=int)
    assert _to_long(arr) == Fraction(2, 1)
    arr2 = np.array([-1, 2], dtype=int)
    assert _to_long(arr2) == Fraction(4, 1)
    arr3 = np.array([0, -1], dtype=int)
    assert _to_long(arr3) == Fraction(1, 2)
    arr4 = np.array([1, -1, 1], dtype=int)
    assert _to_long(arr4) == Fraction(3, 2)

def test_fceg_r2_factorial_prod_div_inverse_s2_6():
    base = np.zeros(6, dtype=np.int32)
    _factorial_prod(3, base)
    assert list(base[:3]) == [1, 1, 1]
    assert list(base[3:]) == [0, 0, 0]
    _factorial_div(2, base)
    assert list(base[:2]) == [0, 0]
    assert list(base[2:]) == [1, 0, 0, 0]

def test_fceg_r2_zeta_pole_and_known_value_s2_7():
    with pytest.raises(ValueError, match='pole at x = 1'):
        zeta(1, 1)
    val = zeta(2, 1)
    np.testing.assert_allclose(val, math.pi ** 2 / 6.0, rtol=1e-06, atol=1e-08)
    val3 = zeta(3, 1)
    np.testing.assert_allclose(val3, 1.2020569031595942, rtol=1e-05, atol=1e-06)

def test_fceg_r2_version2int_parsing_s2_8():
    assert _version2int('1.2.3') == 1 * 100 ** 3 + 2 * 100 ** 2 + 3 * 100
    assert _version2int('0.0.0') == 0
    assert _version2int('1.2.3rc1') == _version2int('1.2.3')
    assert _version2int('1.2.3-dev') == _version2int('1.2.3')
    assert _version2int('1.2.3a1') == _version2int('1.2.3')
    assert _version2int('1.2.3b2') == _version2int('1.2.3')
    assert _version2int('1.2.3post4') == _version2int('1.2.3')

def test_fceg_r2_iterated_fit_contract_and_exact_s2_9():
    with pytest.raises(ValueError, match='shape of the provided fit data'):
        iterated_fit(_linear_model_s2, 2, np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match='shape of the provided fit bounds'):
        iterated_fit(_linear_model_s2, 2, np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), lower=np.array([0.0]))
    x = np.linspace(0.0, 1.0, 6)
    y = 2.0 * x + 1.0
    rmse, params = iterated_fit(_linear_model_s2, 2, x, y, target_rmse=1e-10, Nmin=1, Nmax=1)
    assert rmse < 1e-08
    assert params.shape == (1, 2)
    np.testing.assert_allclose(params[0, 0], 2.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(params[0, 1], 1.0, rtol=1e-06, atol=1e-08)

def test_fceg_r2_pack_unpack_evaluate_rmse_s2_10():
    params = np.array([[1.0, 2.0], [3.0, 4.0]])
    packed = _pack(params)
    assert packed.shape == (4,)
    unpacked = _unpack(packed, 2)
    np.testing.assert_allclose(unpacked, params)
    x = np.array([0.0, 1.0, 2.0])
    val = _evaluate(_linear_model_s2, x, params)
    expected = 1.0 * x + 2.0 + (3.0 * x + 4.0)
    np.testing.assert_allclose(val, expected)
    ydata = expected
    assert _rmse(_linear_model_s2, x, ydata, params) == 0
    assert _rmse(ydata, x, ydata, None) == 0

def test_fceg_r2_prony_methods_recovery_s2_11():
    a1, p1 = (1.0, 0.6 + 0.2j)
    a2, p2 = (0.5, -0.3 + 0.4j)
    n = 12
    k = np.arange(n)
    signal = a1 * p1 ** k + a2 * p2 ** k
    rmse, params = prony_methods('prony', signal, 2)
    assert rmse < 1e-06
    assert params.shape == (2, 2)
    recon = _evaluate(_prony_model, n, params)
    np.testing.assert_allclose(recon, signal, rtol=1e-05, atol=1e-07)

def test_fceg_r2_cauchy_and_rational_approx_s2_12():
    z = np.array([0.0, 1.0, 2.0, 3.0], dtype=complex)
    support = np.array([0.0, 2.0], dtype=complex)
    cauchy = _compute_cauchy_matrix(z, support)
    assert cauchy.shape == (4, 2)
    np.testing.assert_allclose(cauchy[1, 0], 1.0 / 1.0)
    np.testing.assert_allclose(cauchy[3, 1], 1.0 / 1.0)
    weights = np.array([1.0, 1.0], dtype=complex)
    values = np.array([1.0, 2.0], dtype=complex)
    approx = _get_rational_approx(cauchy, weights, values)
    assert approx.shape == (4,)
    assert np.isfinite(approx[0])
    assert np.isfinite(approx[3])

# === Segment 3 ===
import math
from fractions import Fraction
import numpy as np
import pytest
from qutip.utilities import n_thermal, clebsch, convert_unit, iterated_fit, aaa, prony_methods, espira1, espira2, _factorial_prod, _factorial_div, _to_long, _version2int, zeta, _pack, _unpack, _evaluate, _rmse, _fit, _compute_cauchy_matrix, _get_rational_approx, _prz, _prony_model, convert_GHz_to_meV, convert_meV_to_GHz, convert_J_to_meV, convert_meV_to_J, convert_meV_to_mK, convert_mK_to_meV, convert_GHz_to_mK, convert_mK_to_GHz

def _linear_model_s3(x, a, b):
    return a * x + b

def test_fceg_r2_convert_unit_cross_path_meV_GHz_s3_1():
    for w in (0.0, 0.0041357, 1.0, 2.5):
        a = convert_unit(w, 'meV', 'GHz')
        b = convert_meV_to_GHz(w)
        np.testing.assert_allclose(a, b, rtol=0.0001, atol=1e-09)
    for w in (0.0, 1.0, 3.7):
        a = convert_unit(w, 'GHz', 'meV')
        b = convert_GHz_to_meV(w)
        np.testing.assert_allclose(a, b, rtol=0.0001, atol=1e-09)

def test_fceg_r2_n_thermal_boundaries_s3_2():
    assert n_thermal(-1.0, 0.0) == -1
    assert n_thermal(0.0, 0.0) == 0
    assert n_thermal(1.0, -2.0) == 0
    assert n_thermal(-3.0, -1.0) == -1
    assert n_thermal(0.0, 1.0) == 0
    w, wth = (0.7, 1.3)
    expected = 1.0 / (math.exp(w / wth) - 1.0)
    np.testing.assert_allclose(n_thermal(w, wth), expected, rtol=1e-12, atol=1e-15)
    ws = np.array([-1.0, 0.0, 0.5, 1.0])
    out = n_thermal(ws, 1.0)
    assert out.shape == ws.shape
    assert out[1] == 0.0
    np.testing.assert_allclose(out[0], 1.0 / (math.exp(-1.0) - 1.0), rtol=1e-12)
    np.testing.assert_allclose(out[2], 1.0 / (math.exp(0.5) - 1.0), rtol=1e-12)
    np.testing.assert_allclose(out[3], 1.0 / (math.exp(1.0) - 1.0), rtol=1e-12)

def test_fceg_r2_aaa_rational_recovery_s3_3():

    def f(z):
        return 1.0 / (z - 0.5)
    z = np.linspace(-1.0, 1.0, 21).astype(complex)
    z = z[np.abs(z - 0.5) > 1e-09]
    assert np.all(np.isfinite(f(z)))
    result = aaa(f, z, tol=1e-13, max_iter=20)
    assert result['rmse'] < 1e-08
    poles = np.asarray(result['poles'])
    assert poles.size >= 1
    dist = np.min(np.abs(poles - 0.5))
    assert dist < 1e-06
    approx = result['function'](z)
    np.testing.assert_allclose(approx, f(z), rtol=1e-06, atol=1e-08)

def test_fceg_r2_espira_recovery_s3_4():
    a1, p1 = (1.0, 0.6 + 0.2j)
    a2, p2 = (0.5, -0.3 + 0.4j)
    n = 12
    k = np.arange(n)
    signal = a1 * p1 ** k + a2 * p2 ** k
    rmse1, params1 = espira1(signal, 2)
    assert rmse1 < 1e-06
    recon1 = _evaluate(_prony_model, n, params1)
    np.testing.assert_allclose(recon1, signal, rtol=1e-05, atol=1e-07)
    rmse2, params2 = espira2(signal, 2)
    assert np.isfinite(rmse2)
    assert np.real(rmse2) >= 0.0
    recon2 = _evaluate(_prony_model, n, params2)
    assert recon2.shape == signal.shape
    assert np.all(np.isfinite(recon2))

def test_fceg_r2_prz_poles_zeros_s3_5():
    support = np.array([0.0, 1.0, 3.0, 4.0], dtype=complex)
    values = (support - 1.0) / (support - 2.0)
    assert np.all(np.isfinite(values))
    weights = np.array([1.0, 1.0, 1.0, 1.0], dtype=complex)
    pol, res, zer = _prz(support, values, weights)
    assert np.min(np.abs(pol - 2.0)) < 1e-06
    assert np.min(np.abs(zer - 1.0)) < 1e-06
