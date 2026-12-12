# === Segment 0 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def test_cfexponent_fermionic_types_s0_1():
    plus = CFExponent('+', 1.0, 2.0)
    minus = CFExponent('-', 1.0, 2.0)
    assert plus.fermionic is True
    assert minus.fermionic is True
    assert plus.type != minus.type

def test_exponential_bosonic_correlation_function_analytic_s0_2():
    env = ExponentialBosonicEnvironment(ck_real=[2.0], vk_real=[1.0], ck_imag=[], vk_imag=[], T=0.0)
    t = np.array([0.0, 1.0, 2.0])
    corr = env.correlation_function(t)
    expected = 2.0 * np.exp(-1.0 * t)
    np.testing.assert_allclose(corr, expected, rtol=1e-12)

def test_exponential_bosonic_correlation_function_negative_time_conjugate_s0_3():
    env = ExponentialBosonicEnvironment(ck_real=[1.0 + 0.5j], vk_real=[0.7 + 0.2j], ck_imag=[], vk_imag=[], T=0.0)
    t = np.array([-1.0, -2.0])
    corr = env.correlation_function(t)
    pos = env.correlation_function(np.abs(t))
    np.testing.assert_allclose(corr, np.conj(pos), rtol=1e-12)

def test_exponential_bosonic_power_spectrum_analytic_s0_4():
    c = 1.5 + 0.3j
    v = 0.8 + 0.1j
    env = ExponentialBosonicEnvironment(ck_real=[c], vk_real=[v], ck_imag=[], vk_imag=[], T=0.0)
    w = np.array([0.0, 0.5, 1.0])
    S = env.power_spectrum(w)
    expected = 2 * np.real(c / (v - 1j * w))
    np.testing.assert_allclose(S, expected, rtol=1e-12)

def test_exponential_bosonic_spectral_density_requires_temperature_s0_5():
    env = ExponentialBosonicEnvironment(ck_real=[1.0], vk_real=[1.0], ck_imag=[], vk_imag=[], T=None)
    with pytest.raises(ValueError):
        env.spectral_density(np.array([1.0]))

def test_drude_lorentz_spectral_density_formula_s0_6():
    lam, gamma = (0.5, 2.0)
    env = DrudeLorentzEnvironment(T=1.0, lam=lam, gamma=gamma)
    w = np.array([0.0, 1.0, 2.0])
    J = env.spectral_density(w)
    expected = 2 * lam * gamma * w / (w ** 2 + gamma ** 2)
    np.testing.assert_allclose(J, expected, rtol=1e-12)

def test_drude_lorentz_correlation_function_at_zero_s0_7():
    lam, gamma, T = (0.5, 2.0, 1.0)
    env = DrudeLorentzEnvironment(T=T, lam=lam, gamma=gamma)
    C0 = env.correlation_function(0.0)
    assert np.isfinite(C0)
    assert np.real(C0) > 0

def test_drude_lorentz_power_spectrum_positive_s0_8():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.5, gamma=2.0)
    w = np.array([0.5, 1.0, 2.0])
    S = env.power_spectrum(w)
    assert np.all(S > 0)

def test_underdamped_spectral_density_formula_s0_9():
    lam, gamma, w0 = (0.4, 0.3, 1.5)
    env = UnderDampedEnvironment(T=1.0, lam=lam, gamma=gamma, w0=w0)
    w = np.array([0.5, 1.0, 2.0])
    J = env.spectral_density(w)
    expected = lam ** 2 * gamma * w / ((w0 ** 2 - w ** 2) ** 2 + (gamma * w) ** 2)
    np.testing.assert_allclose(J, expected, rtol=1e-12)

def test_lorentzian_spectral_density_formula_s0_10():
    T, mu, gamma, W = (1.0, 0.5, 0.3, 2.0)
    env = LorentzianEnvironment(T=T, mu=mu, gamma=gamma, W=W)
    w = np.array([0.0, 0.5, 1.0])
    J = env.spectral_density(w)
    expected = gamma * W ** 2 / ((w - mu) ** 2 + W ** 2)
    np.testing.assert_allclose(J, expected, rtol=1e-12)

def test_lorentzian_power_spectrum_plus_minus_relation_s0_11():
    T, mu, gamma, W = (1.0, 0.5, 0.3, 2.0)
    env = LorentzianEnvironment(T=T, mu=mu, gamma=gamma, W=W)
    w = np.array([0.0, 0.5, 1.0])
    Sp = env.power_spectrum_plus(w)
    Sm = env.power_spectrum_minus(w)
    np.testing.assert_allclose(Sp + Sm, env.spectral_density(w), rtol=1e-12)

def test_lorentzian_power_spectrum_plus_formula_s0_12():
    T, mu, gamma, W = (1.0, 0.5, 0.3, 2.0)
    env = LorentzianEnvironment(T=T, mu=mu, gamma=gamma, W=W)
    w = np.array([0.0, 0.5, 1.0])
    expected = env.spectral_density(w) / (np.exp((w - mu) / T) + 1)
    np.testing.assert_allclose(env.power_spectrum_plus(w), expected, rtol=1e-12)

def test_lorentzian_zero_temperature_raises_s0_13():
    env = LorentzianEnvironment(T=0.0, mu=0.5, gamma=0.3, W=2.0)
    with pytest.raises(NotImplementedError):
        env.correlation_function_plus(0.0)
    with pytest.raises(NotImplementedError):
        env.correlation_function_minus(0.0)

def test_lorentzian_approx_by_matsubara_returns_exponential_env_s0_14():
    env = LorentzianEnvironment(T=1.0, mu=0.5, gamma=0.3, W=2.0)
    approx = env.approx_by_matsubara(Nk=2)
    assert isinstance(approx, ExponentialFermionicEnvironment)
    w = np.array([0.0, 0.5, 1.0])
    Sp_approx = approx.power_spectrum_plus(w)
    Sp_exact = env.power_spectrum_plus(w)
    np.testing.assert_allclose(Sp_approx, Sp_exact, rtol=0.5, atol=0.1)

def test_lorentzian_approx_by_pade_returns_exponential_env_s0_15():
    env = LorentzianEnvironment(T=1.0, mu=0.5, gamma=0.3, W=2.0)
    approx = env.approx_by_pade(Nk=2)
    assert isinstance(approx, ExponentialFermionicEnvironment)

def test_exponential_fermionic_requires_exponents_or_lists_s0_16():
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment()

def test_exponential_fermionic_partial_lists_raises_s0_17():
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[1.0], ck_minus=None, vk_minus=None)

def test_exponential_fermionic_mismatched_lengths_raises_s0_18():
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment(ck_plus=[1.0, 2.0], vk_plus=[1.0], ck_minus=[1.0], vk_minus=[1.0])

def test_exponential_fermionic_bosonic_exponent_raises_s0_19():
    bosonic_exp = CFExponent('R', 1.0, 1.0)
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment(exponents=[bosonic_exp])

def test_exponential_fermionic_correlation_functions_s0_20():
    ck_plus = [1.0 + 0.2j]
    vk_plus = [0.5 + 0.1j]
    ck_minus = [0.7 - 0.1j]
    vk_minus = [0.3 + 0.2j]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    t = np.array([0.0, 1.0, 2.0])
    cp = env.correlation_function_plus(t)
    cm = env.correlation_function_minus(t)
    expected_p = ck_plus[0] * np.exp(-vk_plus[0] * t)
    expected_m = ck_minus[0] * np.exp(-vk_minus[0] * t)
    np.testing.assert_allclose(cp, expected_p, rtol=1e-12)
    np.testing.assert_allclose(cm, expected_m, rtol=1e-12)

def test_exponential_fermionic_power_spectrum_plus_formula_s0_21():
    ck_plus = [1.0 + 0.2j]
    vk_plus = [0.5 + 0.1j]
    ck_minus = [0.7 - 0.1j]
    vk_minus = [0.3 + 0.2j]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    w = np.array([0.0, 0.5, 1.0])
    Sp = env.power_spectrum_plus(w)
    expected = 2 * np.real(ck_plus[0] / (vk_plus[0] + 1j * w))
    np.testing.assert_allclose(Sp, expected, rtol=1e-12)

def test_exponential_fermionic_spectral_density_sum_of_spectra_s0_22():
    ck_plus = [1.0 + 0.2j]
    vk_plus = [0.5 + 0.1j]
    ck_minus = [0.7 - 0.1j]
    vk_minus = [0.3 + 0.2j]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    w = np.array([0.0, 0.5, 1.0])
    J = env.spectral_density(w)
    np.testing.assert_allclose(J, env.power_spectrum_plus(w) + env.power_spectrum_minus(w), rtol=1e-12)

def test_fermionic_from_correlation_functions_not_implemented_s0_23():
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_correlation_functions()

def test_fermionic_from_power_spectra_not_implemented_s0_24():
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_power_spectra()

def test_fermionic_from_spectral_density_not_implemented_s0_25():
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_spectral_density()

def test_system_terminator_returns_qobj_s0_26():
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    delta = 0.5
    term = system_terminator(Q, delta)
    assert isinstance(term, Qobj)

def test_system_terminator_linear_in_delta_s0_27():
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    t1 = system_terminator(Q, 1.0)
    t2 = system_terminator(Q, 2.0)
    np.testing.assert_allclose(t2.full(), 2.0 * t1.full(), rtol=1e-12)

def test_system_terminator_zero_delta_is_zero_s0_28():
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    term = system_terminator(Q, 0.0)
    np.testing.assert_allclose(term.full(), 0.0, atol=1e-14)

def test_system_terminator_matches_manual_construction_s0_29():
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    delta = 0.7
    term = system_terminator(Q, delta)
    op = 2 * spre(Q) * spost(Q.dag()) - spre(Q.dag() * Q) - spost(Q.dag() * Q)
    expected = delta * op
    np.testing.assert_allclose(term.full(), expected.full(), rtol=1e-12)

def test_bosonic_from_correlation_function_callable_s0_30():

    def C(t):
        return np.exp(-np.abs(t))
    env = BosonicEnvironment.from_correlation_function(C, T=0.0)
    t = np.array([0.0, 1.0, 2.0])
    np.testing.assert_allclose(env.correlation_function(t), C(t), rtol=1e-12)

def test_bosonic_from_spectral_density_callable_s0_31():

    def J(w):
        return 2 * 0.1 * w * np.exp(-np.abs(w) / 5.0)
    env = BosonicEnvironment.from_spectral_density(J, T=1.0)
    w = np.array([0.5, 1.0, 2.0])
    np.testing.assert_allclose(env.spectral_density(w), J(w), rtol=1e-12)

def test_bosonic_from_power_spectrum_callable_s0_32():

    def S(w):
        return 1.0 / (1.0 + w ** 2)
    env = BosonicEnvironment.from_power_spectrum(S, T=1.0)
    w = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(env.power_spectrum(w), S(w), rtol=1e-12)

def test_bosonic_from_correlation_function_discrete_requires_tlist_s0_33():
    with pytest.raises(ValueError):
        BosonicEnvironment.from_correlation_function(np.array([1.0, 0.5, 0.2]), T=0.0)

def test_bosonic_from_spectral_density_discrete_requires_wlist_s0_34():
    with pytest.raises(ValueError):
        BosonicEnvironment.from_spectral_density(np.array([0.0, 0.1, 0.2]), T=1.0)

def test_approximate_unsupported_method_raises_s0_35():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.5, gamma=2.0)
    with pytest.raises(ValueError, match='Unsupported method'):
        env.approximate('nonexistent_method', np.linspace(0, 1, 5))

def test_ps_from_sd_zero_temperature_heaviside_s0_36():
    env = DrudeLorentzEnvironment(T=0.0, lam=0.5, gamma=2.0)
    w = np.array([-1.0, 0.0, 1.0, 2.0])
    S = env._ps_from_sd(w, eps=1e-10)
    expected = 2 * np.heaviside(w, 0) * env.spectral_density(w)
    np.testing.assert_allclose(S, expected, rtol=1e-12)

def test_ps_from_sd_requires_temperature_s0_37():
    env = DrudeLorentzEnvironment(T=None, lam=0.5, gamma=2.0)
    with pytest.raises(ValueError):
        env._ps_from_sd(np.array([1.0]), eps=1e-10)

def test_sd_from_ps_requires_temperature_s0_38():
    env = DrudeLorentzEnvironment(T=None, lam=0.5, gamma=2.0)
    with pytest.raises(ValueError):
        env._sd_from_ps(np.array([1.0]))

def test_exponential_bosonic_combine_merges_same_frequency_s0_39():
    env = ExponentialBosonicEnvironment(ck_real=[1.0, 2.0], vk_real=[1.0, 1.0], ck_imag=[], vk_imag=[], T=0.0, combine=True)
    real_exps = [e for e in env.exponents if e.type == CFExponent.types['R']]
    assert len(real_exps) == 1
    assert real_exps[0].coefficient == pytest.approx(3.0)

def test_exponential_bosonic_no_combine_keeps_separate_s0_40():
    env = ExponentialBosonicEnvironment(ck_real=[1.0, 2.0], vk_real=[1.0, 1.0], ck_imag=[], vk_imag=[], T=0.0, combine=False)
    real_exps = [e for e in env.exponents if e.type == CFExponent.types['R']]
    assert len(real_exps) == 2

# === Segment 1 ===
import numpy as np
import pytest
import warnings
from qutip.core.environment import OhmicEnvironment, BosonicEnvironment

def test_ohmic_init_stores_parameters_s1_1():
    env = OhmicEnvironment(T=1.5, alpha=0.3, wc=2.0, s=1.0, tag='mytag')
    assert env.T == 1.5
    assert env.alpha == 0.3
    assert env.wc == 2.0
    assert env.s == 1.0
    assert env.tag == 'mytag'

def test_ohmic_init_default_tag_is_none_s1_2():
    env = OhmicEnvironment(T=0.0, alpha=0.1, wc=1.0, s=0.5)
    assert env.tag is None
    assert env.alpha == 0.1
    assert env.wc == 1.0
    assert env.s == 0.5

def test_ohmic_init_is_bosonic_environment_s1_3():
    env = OhmicEnvironment(T=1.0, alpha=0.2, wc=3.0, s=1.0)
    assert isinstance(env, BosonicEnvironment)

def test_ohmic_init_warns_when_mpmath_unavailable_s1_4(monkeypatch):
    import qutip.core.environment as envmod
    monkeypatch.setattr(envmod, '_mpmath_available', False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        OhmicEnvironment(T=1.0, alpha=0.1, wc=1.0, s=1.0)
    assert any(('mpmath' in str(w.message) for w in caught))

def test_ohmic_spectral_density_scalar_positive_s1_5():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    w = 1.0
    expected = 0.5 * w ** 1.0 / 2.0 ** (1.0 - 1.0) * np.exp(-abs(w) / 2.0)
    result = env.spectral_density(w)
    assert np.isscalar(result) or np.ndim(result) == 0
    assert np.isclose(float(result), expected, rtol=1e-12)

def test_ohmic_spectral_density_scalar_negative_is_zero_s1_6():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    result = env.spectral_density(-1.0)
    assert np.isclose(float(result), 0.0)

def test_ohmic_spectral_density_scalar_zero_is_zero_s1_7():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    result = env.spectral_density(0.0)
    assert np.isclose(float(result), 0.0)

def test_ohmic_spectral_density_array_mixed_signs_s1_8():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    w = np.array([-2.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    result = env.spectral_density(w)
    assert isinstance(result, np.ndarray)
    assert result.shape == w.shape
    assert np.all(result[:3] == 0.0)
    expected_pos = 0.5 * w[3:] ** 1.0 / 2.0 ** (1.0 - 1.0) * np.exp(-np.abs(w[3:]) / 2.0)
    assert np.allclose(result[3:], expected_pos, rtol=1e-12)

def test_ohmic_spectral_density_array_all_negative_s1_9():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    w = np.array([-3.0, -1.0, -0.1])
    result = env.spectral_density(w)
    assert np.all(result == 0.0)

def test_ohmic_spectral_density_superohmic_s_s1_10():
    env = OhmicEnvironment(T=0.0, alpha=0.7, wc=1.5, s=3.0)
    w = np.array([0.5, 1.0, 2.0])
    result = env.spectral_density(w)
    expected = 0.7 * w ** 3.0 / 1.5 ** (3.0 - 1.0) * np.exp(-np.abs(w) / 1.5)
    assert np.allclose(result, expected, rtol=1e-12)

def test_ohmic_spectral_density_returns_float_for_scalar_s1_11():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    result = env.spectral_density(1.0)
    assert np.ndim(result) == 0

def test_ohmic_correlation_function_scalar_zero_T_s1_12():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    t = 0.3
    result = env.correlation_function(t)
    assert np.ndim(result) == 0
    c0 = env.correlation_function(0.0)
    assert np.isclose(np.imag(c0), 0.0, atol=1e-12)
    assert np.real(c0) > 0.0

def test_ohmic_correlation_function_array_zero_T_s1_13():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    t = np.array([0.0, 0.5, 1.0, 2.0])
    result = env.correlation_function(t)
    assert isinstance(result, np.ndarray)
    assert result.shape == t.shape
    assert result.dtype == np.cdouble
    assert np.isclose(np.imag(result[0]), 0.0, atol=1e-12)
    assert np.real(result[0]) > 0.0

def test_ohmic_correlation_function_zero_T_formula_s1_14():
    import mpmath as mp
    alpha, wc, s = (0.4, 1.7, 1.0)
    env = OhmicEnvironment(T=0.0, alpha=alpha, wc=wc, s=s)
    t = np.array([0.0, 0.25, 0.75])
    result = env.correlation_function(t)
    expected = alpha * wc ** 2 / np.pi * float(mp.gamma(s + 1)) * (1 + 1j * wc * t) ** (-s - 1)
    assert np.allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_ohmic_correlation_function_scalar_nonzero_T_s1_15():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=1.0)
    t = 0.4
    result = env.correlation_function(t)
    assert np.ndim(result) == 0
    assert np.isfinite(np.real(result))
    assert np.isfinite(np.imag(result))

def test_ohmic_correlation_function_array_nonzero_T_s1_16():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=1.0)
    t = np.array([0.0, 0.3, 0.6, 1.2])
    result = env.correlation_function(t)
    assert isinstance(result, np.ndarray)
    assert result.shape == t.shape
    assert result.dtype == np.cdouble
    assert np.all(np.isfinite(result))

def test_ohmic_correlation_function_nonzero_T_formula_s1_17():
    import mpmath as mp
    alpha, wc, s, T = (0.3, 1.5, 1.0, 0.8)
    env = OhmicEnvironment(T=T, alpha=alpha, wc=wc, s=s)
    t = np.array([0.0, 0.2, 0.5])
    result = env.correlation_function(t)
    corr = alpha * wc ** (1 - s) / np.pi * float(mp.gamma(s + 1)) * T ** (s + 1)
    z1_u = (1 + wc / T - 1j * wc * t) / (wc / T)
    z2_u = (1 + 1j * wc * t) / (wc / T)
    expected = np.asarray([corr * (complex(mp.zeta(s + 1, u1)) + complex(mp.zeta(s + 1, u2))) for u1, u2 in zip(z1_u, z2_u)], dtype=np.cdouble)
    assert np.allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_ohmic_correlation_function_scalar_matches_array_element_s1_18():
    env = OhmicEnvironment(T=0.7, alpha=0.4, wc=1.3, s=1.0)
    t_scalar = 0.45
    scalar_result = env.correlation_function(t_scalar)
    array_result = env.correlation_function(np.array([t_scalar]))
    assert np.isclose(scalar_result, array_result[0], rtol=1e-12, atol=1e-14)

def test_ohmic_correlation_function_zero_T_scalar_matches_array_s1_19():
    env = OhmicEnvironment(T=0.0, alpha=0.4, wc=1.3, s=1.0)
    t_scalar = 0.45
    scalar_result = env.correlation_function(t_scalar)
    array_result = env.correlation_function(np.array([t_scalar]))
    assert np.isclose(scalar_result, array_result[0], rtol=1e-12, atol=1e-14)

def test_ohmic_correlation_function_hermitian_symmetry_zero_T_s1_20():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    t = np.array([0.1, 0.5, 1.0])
    c_pos = env.correlation_function(t)
    c_neg = env.correlation_function(-t)
    assert np.allclose(c_neg, np.conj(c_pos), rtol=1e-10, atol=1e-12)

def test_ohmic_correlation_function_accepts_list_input_s1_21():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    result = env.correlation_function([0.0, 0.5, 1.0])
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)

# === Segment 2 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, CFExponent

def test_ohmic_power_spectrum_s_greater_than_one_s2_1():
    """s > 1 branch: sd_derivative = 0."""
    env = OhmicEnvironment(T=0.5, alpha=0.1, wc=5.0, s=2.0)
    w = np.array([0.1, 1.0, 2.0])
    ps = env.power_spectrum(w)
    ps = np.asarray(ps)
    assert ps.shape == w.shape
    assert np.all(np.isfinite(ps))
    from qutip.core.environment import n_thermal
    J = env.spectral_density(w)
    expected = 2 * J * (n_thermal(w, env.T) + 1)
    np.testing.assert_allclose(ps, expected, rtol=1e-08, atol=1e-10)

def test_ohmic_power_spectrum_s_equal_one_s2_2():
    """s == 1 branch: sd_derivative = alpha."""
    env = OhmicEnvironment(T=0.5, alpha=0.1, wc=5.0, s=1.0)
    w = np.array([0.1, 1.0, 2.0])
    ps = np.asarray(env.power_spectrum(w))
    assert ps.shape == w.shape
    assert np.all(np.isfinite(ps))
    from qutip.core.environment import n_thermal
    J = env.spectral_density(w)
    expected = 2 * J * (n_thermal(w, env.T) + 1)
    np.testing.assert_allclose(ps, expected, rtol=1e-08, atol=1e-10)

def test_ohmic_power_spectrum_s_less_than_one_s2_3():
    """s < 1 branch: sd_derivative = np.inf."""
    env = OhmicEnvironment(T=0.5, alpha=0.1, wc=5.0, s=0.5)
    w = np.array([0.1, 1.0, 2.0])
    ps = np.asarray(env.power_spectrum(w))
    assert ps.shape == w.shape
    assert np.all(np.isfinite(ps[1:]))
    ps0 = np.asarray(env.power_spectrum(0.0))
    assert np.isinf(ps0) or ps0 > 10000000000.0

def test_ohmic_power_spectrum_scalar_input_s2_4():
    """Scalar input should return scalar-like output."""
    env = OhmicEnvironment(T=0.5, alpha=0.1, wc=5.0, s=2.0)
    ps = env.power_spectrum(1.0)
    assert np.isscalar(ps) or np.asarray(ps).ndim == 0
    assert np.isfinite(float(ps))

def test_approximate_unsupported_method_raises_s2_5():
    """Unsupported method should raise ValueError with informative message."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=1.0)
    with pytest.raises(ValueError, match='Unsupported method'):
        env.approximate('not_a_method', np.linspace(0, 1, 5))

# === Segment 3 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def test_fceg_r1_exp_bosonic_cf_explicit_sum_s3_1():
    rng = np.random.default_rng(42)
    ck_real = [0.6 + 0.3j, 0.4 - 0.2j]
    vk_real = [0.5 + 0.7j, 0.9 - 0.1j]
    ck_imag = [0.2 + 0.1j, -0.3 + 0.4j]
    vk_imag = [0.8 + 0.2j, 0.3 - 0.6j]
    env = ExponentialBosonicEnvironment(ck_real, vk_real, ck_imag, vk_imag, T=1.0, combine=False)
    t = np.array([-1.3, -0.2, 0.0, 0.4, 1.7])
    res = env.correlation_function(t)
    ref = np.zeros_like(t, dtype=complex)
    for exp in env.exponents:
        ref += exp.coefficient * np.exp(-exp.exponent * np.abs(t))
    ref[t < 0] = np.conj(ref[t < 0])
    np.testing.assert_allclose(res, ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(env.correlation_function(-t), np.conj(env.correlation_function(t)), rtol=1e-10, atol=1e-12)

def test_fceg_r1_exp_bosonic_ps_explicit_s3_2():
    ck_real = [0.7 + 0.2j, 0.3 - 0.5j]
    vk_real = [0.4 + 0.6j, 1.1 - 0.3j]
    ck_imag = [0.1 + 0.4j, -0.2 + 0.3j]
    vk_imag = [0.5 + 0.1j, 0.7 - 0.4j]
    env = ExponentialBosonicEnvironment(ck_real, vk_real, ck_imag, vk_imag, T=1.0, combine=False)
    w = np.array([-2.0, -0.5, 0.0, 0.3, 1.5, 3.0])
    res = env.power_spectrum(w)
    ref = np.zeros_like(w)
    for exp in env.exponents:
        ref += 2 * np.real(exp.coefficient / (exp.exponent - 1j * w))
    np.testing.assert_allclose(res, ref, rtol=1e-10, atol=1e-12)
    assert np.all(np.isreal(res))

def test_fceg_r1_exp_fermionic_cf_branches_s3_3():
    ck_plus = [0.5 + 0.2j, 0.3 - 0.1j]
    vk_plus = [0.4 + 0.6j, 0.8 - 0.2j]
    ck_minus = [0.2 + 0.3j, -0.1 + 0.4j]
    vk_minus = [0.6 + 0.1j, 0.5 - 0.3j]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    t = np.array([-1.0, -0.1, 0.0, 0.3, 1.2])
    res_plus = env.correlation_function_plus(t)
    res_minus = env.correlation_function_minus(t)
    ref_plus = np.zeros_like(t, dtype=complex)
    ref_minus = np.zeros_like(t, dtype=complex)
    for exp in env.exponents:
        if exp.type == CFExponent.types['+']:
            ref_plus += exp.coefficient * np.exp(-exp.exponent * np.abs(t))
        else:
            ref_minus += exp.coefficient * np.exp(-exp.exponent * np.abs(t))
    ref_plus[t < 0] = np.conj(ref_plus[t < 0])
    ref_minus[t < 0] = np.conj(ref_minus[t < 0])
    np.testing.assert_allclose(res_plus, ref_plus, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res_minus, ref_minus, rtol=1e-10, atol=1e-12)
    w = np.array([-1.0, -0.2, 0.0, 0.5, 1.5])
    sd = env.spectral_density(w)
    np.testing.assert_allclose(sd, env.power_spectrum_plus(w) + env.power_spectrum_minus(w), rtol=1e-10, atol=1e-12)

def test_fceg_r1_system_terminator_exact_s3_4():
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    delta = 0.37
    res = system_terminator(Q, delta)
    expected = delta * (2 * spre(Q) * spost(Q.dag()) - spre(Q.dag() * Q) - spost(Q.dag() * Q))
    np.testing.assert_allclose(res.full(), expected.full(), rtol=1e-10, atol=1e-12)
    res2 = system_terminator(Q, 2 * delta)
    np.testing.assert_allclose(res2.full(), 2 * res.full(), rtol=1e-10, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def test_fceg_r2_ps_from_sd_boundaries_s4_1():
    env0 = DrudeLorentzEnvironment(T=0, lam=0.1, gamma=0.5)
    w = np.array([-1.0, 0.0, 1.0, 2.0])
    S = env0._ps_from_sd(w, eps=1e-10)
    expected = 2 * np.heaviside(w, 0) * env0.spectral_density(w)
    np.testing.assert_allclose(S, expected, rtol=1e-08, atol=1e-10)
    env_none = DrudeLorentzEnvironment(T=None, lam=0.1, gamma=0.5)
    with pytest.raises(ValueError):
        env_none._ps_from_sd(w, eps=1e-10)
    with pytest.raises(ValueError):
        env_none._sd_from_ps(w)

def test_fceg_r2_exponential_fermionic_validation_s4_2():
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment()
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[1.0], ck_minus=None, vk_minus=None)
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment(ck_plus=[1.0, 2.0], vk_plus=[1.0], ck_minus=[1.0], vk_minus=[1.0])
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment(exponents=[CFExponent('R', 1.0, 1.0)])

def test_fceg_r2_exponential_fermionic_branches_s4_3():
    ck_p = [0.4 + 0.1j, 0.2 - 0.05j]
    vk_p = [1.0 + 0.2j, 1.5 - 0.1j]
    ck_m = [0.3 - 0.2j, 0.1 + 0.05j]
    vk_m = [0.8 + 0.3j, 1.2 - 0.2j]
    env = ExponentialFermionicEnvironment(ck_p, vk_p, ck_m, vk_m, T=0.5, mu=0.1)
    t = np.array([-0.4, 0.0, 0.6])
    cf_p = env.correlation_function_plus(t)
    cf_m = env.correlation_function_minus(t)
    ref_p = np.zeros_like(t, dtype=complex)
    ref_m = np.zeros_like(t, dtype=complex)
    for c, v in zip(ck_p, vk_p):
        ref_p += c * np.exp(-v * np.abs(t))
    for c, v in zip(ck_m, vk_m):
        ref_m += c * np.exp(-v * np.abs(t))
    ref_p[t < 0] = np.conj(ref_p[t < 0])
    ref_m[t < 0] = np.conj(ref_m[t < 0])
    np.testing.assert_allclose(cf_p, ref_p, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(cf_m, ref_m, rtol=1e-08, atol=1e-10)
    w = np.array([0.0, 0.5, 1.0])
    sd = env.spectral_density(w)
    ps_p = env.power_spectrum_plus(w)
    ps_m = env.power_spectrum_minus(w)
    np.testing.assert_allclose(sd, ps_p + ps_m, rtol=1e-08, atol=1e-10)

def test_fceg_r2_system_terminator_structure_s4_4():
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    delta = 0.25
    term = system_terminator(Q, delta)
    expected = delta * (2 * spre(Q) * spost(Q.dag()) - spre(Q.dag() * Q) - spost(Q.dag() * Q))
    np.testing.assert_allclose(term.full(), expected.full(), rtol=1e-08, atol=1e-10)
    term2 = system_terminator(Q, 2 * delta)
    np.testing.assert_allclose(term2.full(), 2 * term.full(), rtol=1e-08, atol=1e-10)

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def test_fceg_r2_drude_ps_vs_cf_fft_s5_1():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.2, gamma=1.0)
    w = np.array([0.5, 1.0, 2.0])
    ps_analytic = env.power_spectrum(w)
    ps_fft = env._ps_from_cf(w, tMax=20.0)
    np.testing.assert_allclose(ps_analytic, ps_fft, rtol=0.05, atol=0.01)
    assert np.all(np.real(ps_analytic) >= -1e-10)

def test_fceg_r2_lorentzian_zero_temperature_boundary_s5_2():
    env = LorentzianEnvironment(T=0, mu=0.0, gamma=0.1, W=1.0)
    with pytest.raises(NotImplementedError):
        env.correlation_function_plus(0.5)
    with pytest.raises(NotImplementedError):
        env.correlation_function_minus(0.5)
    with pytest.raises(NotImplementedError):
        env.approx_by_matsubara(3)
    with pytest.raises(NotImplementedError):
        env.approx_by_pade(3)
    w = np.array([-1.0, 0.0, 1.0])
    ps_p = env.power_spectrum_plus(w)
    ps_m = env.power_spectrum_minus(w)
    w_off = np.array([-1.0, 1.0])
    ps_p_off = env.power_spectrum_plus(w_off)
    ps_m_off = env.power_spectrum_minus(w_off)
    assert np.all(np.isfinite(ps_p_off))
    assert np.all(np.isfinite(ps_m_off))
    assert np.all(np.isreal(ps_p))
    assert np.all(np.isreal(ps_m))
