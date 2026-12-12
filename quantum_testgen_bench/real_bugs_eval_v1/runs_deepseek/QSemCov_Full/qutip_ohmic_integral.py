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

def test_qsc_r1_efermionic_ps_complex_phase_s3_1():
    """L3036: S += 2*Re(ck/(vk + sigma*i*w)) with complex ck/vk."""
    ck_plus = [0.6 + 0.3j, -0.2 + 0.7j]
    vk_plus = [1.1 + 0.4j, 0.9 - 0.5j]
    ck_minus = [0.5 - 0.2j, 0.3 + 0.6j]
    vk_minus = [1.3 + 0.2j, 0.7 + 0.8j]
    env = ExponentialFermionicEnvironment(ck_plus=ck_plus, vk_plus=vk_plus, ck_minus=ck_minus, vk_minus=vk_minus)
    w = np.array([0.0, 0.4, 1.1, 2.2])
    Sp = env.power_spectrum_plus(w)
    Sm = env.power_spectrum_minus(w)
    ref_p = np.zeros_like(w)
    for c, v in zip(ck_plus, vk_plus):
        ref_p += 2 * np.real(c / (v + 1j * w))
    ref_m = np.zeros_like(w)
    for c, v in zip(ck_minus, vk_minus):
        ref_m += 2 * np.real(c / (v - 1j * w))
    np.testing.assert_allclose(Sp, ref_p, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(Sm, ref_m, rtol=1e-12, atol=1e-14)
    imag_p = sum((np.imag(c / (v + 1j * w)) for c, v in zip(ck_plus, vk_plus)))
    assert np.max(np.abs(imag_p)) > 0.001
    Sp0 = env.power_spectrum_plus(0.9)
    ref_p0 = sum((2 * np.real(c / (v + 1j * 0.9)) for c, v in zip(ck_plus, vk_plus)))
    np.testing.assert_allclose(Sp0, ref_p0, rtol=1e-12, atol=1e-14)

def test_qsc_r1_approx_by_cf_fit_keys_s3_2():
    """L571: fit_info must contain all 9 documented keys with correct types."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    tlist = np.linspace(0, 2.0, 8)
    approx, info = env.approximate('cf', tlist, target_rsme=0.01, Nr_max=2, Ni_max=2)
    for key in ('Nr', 'Ni', 'fit_time_real', 'fit_time_imag', 'rmse_real', 'rmse_imag', 'params_real', 'params_imag', 'summary'):
        assert key in info, f'missing key {key}'
    assert isinstance(info['Nr'], int) and info['Nr'] >= 1
    assert isinstance(info['Ni'], int) and info['Ni'] >= 1
    assert info['fit_time_real'] >= 0.0
    assert info['fit_time_imag'] >= 0.0
    assert info['rmse_real'] >= 0.0
    assert info['rmse_imag'] >= 0.0
    assert len(info['params_real']) == info['Nr']
    assert len(info['params_imag']) == info['Ni']
    assert isinstance(info['summary'], str)
    assert 'Correlation function fit' in info['summary']
    t = np.linspace(0, 1.5, 6)
    np.testing.assert_allclose(approx.correlation_function(t), env.correlation_function(t), rtol=0.2, atol=0.05)

def test_qsc_r1_approx_by_sd_fit_keys_s3_3():
    """L648: fit_info must contain all 6 documented keys."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.01, 3.0, 10)
    approx, info = env.approximate('sd', wlist, Nk=1, target_rmse=0.1, Nmax=2)
    for key in ('N', 'Nk', 'fit_time', 'rmse', 'params', 'summary'):
        assert key in info, f'missing key {key}'
    assert isinstance(info['N'], int) and info['N'] >= 1
    assert info['Nk'] == 1
    assert info['fit_time'] >= 0.0
    assert info['rmse'] >= 0.0
    assert len(info['params']) == info['N']
    assert isinstance(info['summary'], str)
    assert 'spectral density' in info['summary']

def test_qsc_r1_approx_by_ps_fit_keys_s3_4():
    """L714: fit_info must contain all 5 documented keys."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.01, 3.0, 10)
    approx, info = env.approximate('ps', wlist, target_rmse=0.1, Nmax=2)
    for key in ('N', 'fit_time', 'rmse', 'params', 'summary'):
        assert key in info, f'missing key {key}'
    assert isinstance(info['N'], int) and info['N'] >= 1
    assert info['fit_time'] >= 0.0
    assert info['rmse'] >= 0.0
    assert len(info['params']) == info['N']
    assert isinstance(info['summary'], str)
    assert 'power spectrum' in info['summary']

def test_qsc_r1_approx_by_aaa_keys_s3_5():
    """L775: fit_info must contain all 5 documented keys."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.01, 3.0, 12)
    approx, info = env.approximate('aaa', wlist, tol=1e-06, Nmax=3)
    for key in ('N', 'fit_time', 'rmse', 'params', 'summary'):
        assert key in info, f'missing key {key}'
    assert isinstance(info['N'], int) and info['N'] >= 0
    assert info['fit_time'] >= 0.0
    assert info['rmse'] >= 0.0
    assert len(info['params']) == info['N']
    assert isinstance(info['summary'], str)
    assert 'power spectrum' in info['summary']

def test_qsc_r1_approx_by_pade_quantitative_s3_6():
    """approx_by_pade must produce an ExponentialFermionicEnvironment whose
    correlation functions match the Lorentzian reference quantitatively."""
    T, mu, gamma, W = (0.7, 0.3, 0.4, 1.5)
    env = LorentzianEnvironment(T=T, mu=mu, gamma=gamma, W=W, Nk=6)
    Nk = 4
    approx = env.approx_by_pade(Nk)
    assert isinstance(approx, ExponentialFermionicEnvironment)
    t = np.linspace(0.0, 1.5, 6)
    cp_ref = env.correlation_function_plus(t, Nk=Nk)
    cm_ref = env.correlation_function_minus(t, Nk=Nk)
    cp_ap = approx.correlation_function_plus(t)
    cm_ap = approx.correlation_function_minus(t)
    np.testing.assert_allclose(cp_ap, cp_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(cm_ap, cm_ref, rtol=1e-10, atol=1e-12)
    w = np.array([-1.0, 0.0, 0.5, 1.2])
    np.testing.assert_allclose(approx.power_spectrum_plus(w), env.power_spectrum_plus(w), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(approx.power_spectrum_minus(w), env.power_spectrum_minus(w), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(approx.spectral_density(w), approx.power_spectrum_plus(w) + approx.power_spectrum_minus(w), rtol=1e-12, atol=1e-14)

def test_qsc_r1_ps_fit_conj_paths_s3_7():
    """L725-727: ck.conj()/vk.conj() must be exercised with non-degenerate
    complex inputs. Verify the resulting ExponentialBosonicEnvironment
    reproduces the fitted power spectrum."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.01, 3.0, 10)
    approx, info = env.approximate('ps', wlist, target_rmse=0.1, Nmax=2)
    cks = [exp.coefficient for exp in approx.exponents]
    vks = [exp.exponent for exp in approx.exponents]
    assert any((abs(np.imag(c)) > 1e-08 for c in cks))
    assert any((abs(np.imag(v)) > 1e-08 for v in vks))
    S_approx = approx.power_spectrum(wlist)
    S_target = env.power_spectrum(wlist)
    np.testing.assert_allclose(S_approx, S_target, rtol=0.5, atol=0.5)

def test_qsc_r1_aaa_conj_path_s3_8():
    """L759: ck.conj() must be exercised in _approx_by_aaa."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.01, 3.0, 12)
    approx, info = env.approximate('aaa', wlist, tol=1e-06, Nmax=3)
    cks = [exp.coefficient for exp in approx.exponents]
    vks = [exp.exponent for exp in approx.exponents]
    assert any((abs(np.imag(c)) > 1e-08 for c in cks))
    assert any((abs(np.imag(v)) > 1e-08 for v in vks))
    S_approx = approx.power_spectrum(wlist)
    S_target = env.power_spectrum(wlist)
    np.testing.assert_allclose(S_approx, S_target, rtol=0.5, atol=0.5)

def test_qsc_r1_cf_fit_div_path_s3_9():
    """L586: (a + 1j*d)/2 and (a - 1j*d)/2 must be exercised with
    full_ansatz=True so d != 0."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    tlist = np.linspace(0, 2.0, 8)
    approx, info = env.approximate('cf', tlist, target_rsme=0.01, Nr_max=2, Ni_max=2, full_ansatz=True)
    for p in info['params_real']:
        assert len(p) == 4
    for p in info['params_imag']:
        assert len(p) == 4
    cks = [exp.coefficient for exp in approx.exponents]
    vks = [exp.exponent for exp in approx.exponents]
    assert any((abs(np.imag(c)) > 1e-08 for c in cks))
    assert any((abs(np.imag(v)) > 1e-08 for v in vks))
    t = np.linspace(0, 1.5, 6)
    np.testing.assert_allclose(approx.correlation_function(t), env.correlation_function(t), rtol=0.3, atol=0.1)

def test_qsc_r1_system_terminator_quantitative_s3_10():
    """system_terminator(Q, delta) = delta * (2 spre(Q) spost(Q^dag)
    - spre(Q^dag Q) - spost(Q^dag Q))."""
    Q = Qobj(np.array([[0.3 + 0.4j, 0.1 - 0.2j], [0.5 + 0.1j, -0.2 + 0.3j]]))
    delta = 0.7
    term = system_terminator(Q, delta)
    expected = delta * (2 * spre(Q) * spost(Q.dag()) - spre(Q.dag() * Q) - spost(Q.dag() * Q))
    np.testing.assert_allclose(term.full(), expected.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_lorentzian_spectral_density_s3_11():
    T, mu, gamma, W, omega0 = (0.7, 0.3, 0.4, 1.5, 0.2)
    env = LorentzianEnvironment(T=T, mu=mu, gamma=gamma, W=W, omega0=omega0, Nk=4)
    w = np.array([-1.0, 0.0, 0.5, 1.2])
    J = env.spectral_density(w)
    ref = gamma * W ** 2 / ((w - omega0) ** 2 + W ** 2)
    np.testing.assert_allclose(J, ref, rtol=1e-12, atol=1e-14)
    Sp = env.power_spectrum_plus(w)
    Sm = env.power_spectrum_minus(w)
    np.testing.assert_allclose(Sp, J / (np.exp((w - mu) / T) + 1), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(Sm, J / (np.exp((mu - w) / T) + 1), rtol=1e-12, atol=1e-14)
    env0 = LorentzianEnvironment(T=0.0, mu=mu, gamma=gamma, W=W)
    with pytest.raises(NotImplementedError):
        env0.correlation_function_plus(0.5)
    with pytest.raises(NotImplementedError):
        env0.approx_by_pade(2)

def test_qsc_r1_underdamped_quantitative_s3_12():
    T, lam, gamma, w0 = (0.5, 0.1, 0.3, 1.0)
    env = UnderDampedEnvironment(T=T, lam=lam, gamma=gamma, w0=w0)
    w = np.array([0.1, 0.5, 1.0, 2.0])
    J = env.spectral_density(w)
    ref = lam ** 2 * gamma * w / ((w ** 2 - w0 ** 2) ** 2 + gamma ** 2 * w ** 2)
    np.testing.assert_allclose(J, ref, rtol=1e-12, atol=1e-14)

def test_qsc_r1_from_correlation_function_s3_13():

    def C(t):
        return 0.5 * np.exp(-1.0 * np.abs(t)) * np.exp(1j * 0.3 * t)
    env = BosonicEnvironment.from_correlation_function(C, T=0.5)
    t = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(env.correlation_function(t), C(t), rtol=1e-10, atol=1e-12)

def test_qsc_r1_from_power_spectrum_s3_14():

    def S(w):
        return 1.0 / (1.0 + w ** 2)
    env = BosonicEnvironment.from_power_spectrum(S, T=0.5)
    w = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(env.power_spectrum(w), S(w), rtol=1e-10, atol=1e-12)

def test_qsc_r1_efermionic_correlation_functions_s3_15():
    ck_plus = [0.6 + 0.3j, -0.2 + 0.7j]
    vk_plus = [1.1 + 0.4j, 0.9 - 0.5j]
    ck_minus = [0.5 - 0.2j, 0.3 + 0.6j]
    vk_minus = [1.3 + 0.2j, 0.7 + 0.8j]
    env = ExponentialFermionicEnvironment(ck_plus=ck_plus, vk_plus=vk_plus, ck_minus=ck_minus, vk_minus=vk_minus)
    t = np.array([-1.0, 0.0, 0.5, 1.5])
    cp = env.correlation_function_plus(t)
    cm = env.correlation_function_minus(t)
    ref_p = np.zeros_like(t, dtype=complex)
    for c, v in zip(ck_plus, vk_plus):
        ref_p += c * np.exp(-v * np.abs(t))
    ref_p[t < 0] = np.conj(ref_p[t < 0])
    ref_m = np.zeros_like(t, dtype=complex)
    for c, v in zip(ck_minus, vk_minus):
        ref_m += c * np.exp(-v * np.abs(t))
    ref_m[t < 0] = np.conj(ref_m[t < 0])
    np.testing.assert_allclose(cp, ref_p, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(cm, ref_m, rtol=1e-12, atol=1e-14)
    w = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(env.spectral_density(w), env.power_spectrum_plus(w) + env.power_spectrum_minus(w), rtol=1e-12, atol=1e-14)

def test_qsc_r1_efermionic_validation_s3_16():
    with pytest.raises(ValueError, match='all must be provided'):
        ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[1.0], ck_minus=None, vk_minus=None)
    with pytest.raises(ValueError, match='same length'):
        ExponentialFermionicEnvironment(ck_plus=[1.0, 2.0], vk_plus=[1.0], ck_minus=[1.0], vk_minus=[1.0])
    with pytest.raises(ValueError, match='must be provided'):
        ExponentialFermionicEnvironment()
    bos_exp = CFExponent('R', 1.0, 1.0)
    with pytest.raises(ValueError, match='Bosonic exponent'):
        ExponentialFermionicEnvironment(exponents=[bos_exp])

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def test_qsc_r1_approximation_methods_keys_s4_1():
    """L464: every key in _approximation_methods must be present and map to
    the correct callable + description."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    methods = env._approximation_methods
    expected = {'cf': 'Correlation Function NLSQ', 'ps': 'Power Spectrum NLSQ', 'sd': 'Spectral Density NLSQ', 'aaa': 'Power spectrum AAA', 'prony': 'Correlation Function Prony', 'esprit': 'Correlation Function ESPRIT', 'espira-i': 'Correlation Function ESPIRA-I', 'espira-ii': 'Correlation Function ESPIRA-II'}
    for key in expected:
        assert key in methods, f'missing key {key}'
    for key, desc in expected.items():
        func, description = methods[key]
        assert description == desc
        assert callable(func)
    for key in ('prony', 'esprit', 'espira-i', 'espira-ii'):
        assert methods[key][0] == env._approx_by_prony
    with pytest.raises(ValueError, match='Unsupported method'):
        env.approximate('nonexistent', np.linspace(0, 1, 5))

def test_qsc_r1_cfexponent_combine_classmethod_s4_2():
    """CFExponent combine behavior via _combine on matching frequencies."""
    exps = [CFExponent('R', 1.0, 1.0), CFExponent('R', 0.5, 1.0), CFExponent('R', 0.3, 2.0)]
    combined = exps[0]._combine(exps[1])
    np.testing.assert_allclose(combined.coefficient, 1.5, rtol=1e-12)
    np.testing.assert_allclose(combined.exponent, 1.0, rtol=1e-12)
    assert not combined._can_combine(exps[2], 1e-08, 1e-08)

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def _make_underdamped(T=0.7, lam=0.9, gamma=0.4, w0=1.3):
    return UnderDampedEnvironment(T, lam, gamma, w0)

def _make_drude(T=0.8, lam=0.5, gamma=0.3):
    return DrudeLorentzEnvironment(T, lam, gamma)

def test_qsc_r2_cf_imag_fit_model_complex_s5_1():
    """L2226: _cf_imag_fit_model with d != 0 -> nonzero imaginary part."""
    from qutip.core.environment import _cf_imag_fit_model
    tlist = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    a, b, c, d = (0.7, -0.5, 0.9, 0.4)
    result = _cf_imag_fit_model(tlist, a, b, c, d)
    ref = np.sign(tlist) * np.imag((a + 1j * d) * np.exp((b + 1j * c) * np.abs(tlist)))
    np.testing.assert_allclose(result, ref, rtol=1e-10, atol=1e-12)
    inner = (a + 1j * d) * np.exp((b + 1j * c) * np.abs(tlist))
    assert np.max(np.abs(np.imag(inner))) > 1e-08
    assert np.max(np.abs(result)) > 1e-08

def test_qsc_r2_exp_fermionic_ps_complex_s5_2():
    """L3036: _ps with complex ck/vk -> nonzero imaginary phase."""
    ck_plus = [0.6 + 0.4j, -0.3 + 0.5j]
    vk_plus = [1.2 + 0.3j, 0.9 - 0.2j]
    ck_minus = [0.1 - 0.2j]
    vk_minus = [1.5 + 0.1j]
    env = ExponentialFermionicEnvironment(ck_plus=ck_plus, vk_plus=vk_plus, ck_minus=ck_minus, vk_minus=vk_minus, T=0.5, mu=0.0)
    w = np.array([0.0, 0.5, 1.0, 2.0])
    S_plus = env.power_spectrum_plus(w)
    S_minus = env.power_spectrum_minus(w)
    ref_plus = np.zeros_like(w)
    for c, v in zip(ck_plus, vk_plus):
        ref_plus += 2 * np.real(c / (v + 1j * w))
    np.testing.assert_allclose(S_plus, ref_plus, rtol=1e-10, atol=1e-12)
    ref_minus = np.zeros_like(w)
    for c, v in zip(ck_minus, vk_minus):
        ref_minus += 2 * np.real(c / (v - 1j * w))
    np.testing.assert_allclose(S_minus, ref_minus, rtol=1e-10, atol=1e-12)
    summand = np.array([c / (v + 1j * w[1]) for c, v in zip(ck_plus, vk_plus)])
    assert np.max(np.abs(np.imag(summand))) > 1e-08

def test_qsc_r2_aaa_fit_info_keys_s5_3():
    """L775: _approx_by_aaa fit_info must contain all 5 keys."""
    env = _make_drude(T=0.8, lam=0.5, gamma=0.3)
    wlist = np.linspace(0.1, 3.0, 8)
    approx_env, fit_info = env._approx_by_aaa('aaa', wlist, tol=1e-06, Nmax=3)
    expected_keys = {'N', 'fit_time', 'rmse', 'params', 'summary'}
    assert set(fit_info.keys()) == expected_keys
    assert isinstance(fit_info['N'], int) and fit_info['N'] >= 0
    assert fit_info['fit_time'] >= 0.0
    assert fit_info['rmse'] >= 0.0
    assert isinstance(fit_info['params'], list)
    assert isinstance(fit_info['summary'], str)
    assert 'power spectrum' in fit_info['summary']

def test_qsc_r2_prony_methods_dict_keys_s5_4():
    """L797: the internal methods dict must contain all 4 keys."""
    env = _make_drude(T=0.8, lam=0.5, gamma=0.3)
    tlist = np.linspace(0.0, 2.0, 8)
    for method in ['prony', 'esprit', 'espira-I', 'espira-II']:
        approx_env, fit_info = env._approx_by_prony(method, tlist, Nr=2, Ni=2)
        assert isinstance(approx_env, ExponentialBosonicEnvironment)
        assert isinstance(fit_info, dict)

def test_qsc_r2_public_approx_by_cf_fit_s5_5():
    """L862/864: public approx_by_cf_fit wrapper."""
    env = _make_drude(T=0.8, lam=0.5, gamma=0.3)
    tlist = np.linspace(0.0, 2.0, 8)
    approx_env, fit_info = env.approx_by_cf_fit(tlist, target_rsme=0.01, Nr_max=2, Ni_max=2)
    assert isinstance(approx_env, ExponentialBosonicEnvironment)
    assert 'Nr' in fit_info and 'Ni' in fit_info

def test_qsc_r2_public_approx_by_sd_fit_s5_6():
    """L868/870: public approx_by_sd_fit wrapper."""
    env = _make_drude(T=0.8, lam=0.5, gamma=0.3)
    wlist = np.linspace(0.1, 3.0, 8)
    approx_env, fit_info = env.approx_by_sd_fit(wlist, Nk=1, target_rmse=0.01, Nmax=2)
    assert isinstance(approx_env, ExponentialBosonicEnvironment)
    assert 'N' in fit_info and 'Nk' in fit_info

def test_qsc_r2_lorentzian_ps_sd_consistency_s5_7():
    """Differential: Lorentzian PS branches must sum to spectral density."""
    env = LorentzianEnvironment(T=0.8, mu=0.2, gamma=0.5, W=1.0, Nk=4)
    w = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    J = env.spectral_density(w)
    S_plus = env.power_spectrum_plus(w)
    S_minus = env.power_spectrum_minus(w)
    ref_J = env.gamma * env.W ** 2 / ((w - env.omega0) ** 2 + env.W ** 2)
    np.testing.assert_allclose(J, ref_J, rtol=1e-10, atol=1e-12)
    ref_plus = ref_J / (np.exp((w - env.mu) / env.T) + 1)
    ref_minus = ref_J / (np.exp((env.mu - w) / env.T) + 1)
    np.testing.assert_allclose(S_plus, ref_plus, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(S_minus, ref_minus, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(S_plus + S_minus, J, rtol=1e-10, atol=1e-12)

def test_qsc_r2_lorentzian_matsubara_pade_s5_8():
    """Differential: Matsubara and Pade approximations of Lorentzian env."""
    env = LorentzianEnvironment(T=0.8, mu=0.2, gamma=0.5, W=1.0, Nk=4)
    env_mat = env.approx_by_matsubara(Nk=4)
    env_pade = env.approx_by_pade(Nk=4)
    assert isinstance(env_mat, ExponentialFermionicEnvironment)
    assert isinstance(env_pade, ExponentialFermionicEnvironment)
    assert len(env_mat.exponents) >= 1
    assert len(env_pade.exponents) >= 1
    t = np.array([0.0])
    C_plus_exact = env.correlation_function_plus(t, Nk=20)
    C_plus_mat = env_mat.correlation_function_plus(t)
    C_plus_pade = env_pade.correlation_function_plus(t)
    np.testing.assert_allclose(C_plus_mat, C_plus_exact, rtol=0.1, atol=0.01)
    np.testing.assert_allclose(C_plus_pade, C_plus_exact, rtol=0.1, atol=0.01)

def test_qsc_r2_system_terminator_identity_s5_9():
    """Differential: system_terminator must equal delta * (2 spre(Q) spost(Q†) - ...)."""
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    delta = 0.7
    term = system_terminator(Q, delta)
    op = 2 * spre(Q) * spost(Q.dag()) - spre(Q.dag() * Q) - spost(Q.dag() * Q)
    ref = delta * op
    np.testing.assert_allclose(term.full(), ref.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_drude_cf_ps_roundtrip_s5_10():
    """Differential: Drude CF and PS must be consistent via FFT round-trip."""
    env = _make_drude(T=0.8, lam=0.5, gamma=0.3)
    w = np.array([0.5, 1.0, 1.5])
    S_direct = env.power_spectrum(w)
    S_fft = env._ps_from_cf(w, tMax=20.0)
    np.testing.assert_allclose(S_fft, S_direct, rtol=0.1, atol=0.01)

def test_qsc_r2_underdamped_sd_cf_consistency_s5_11():
    """Differential: UnderDamped SD and CF must be consistent."""
    env = _make_underdamped(T=0.7, lam=0.9, gamma=0.4, w0=1.3)
    w = np.array([0.5, 1.0, 1.5])
    J = env.spectral_density(w)
    ref_J = env.lam ** 2 * env.gamma * w / ((env.w0 ** 2 - w ** 2) ** 2 + (env.gamma * w) ** 2)
    np.testing.assert_allclose(J, ref_J, rtol=1e-10, atol=1e-12)

def test_qsc_r2_exp_fermionic_sd_sum_s5_12():
    """Differential: fermionic SD = PS_minus + PS_plus."""
    ck_plus = [0.6 + 0.4j, -0.3 + 0.5j]
    vk_plus = [1.2 + 0.3j, 0.9 - 0.2j]
    ck_minus = [0.1 - 0.2j]
    vk_minus = [1.5 + 0.1j]
    env = ExponentialFermionicEnvironment(ck_plus=ck_plus, vk_plus=vk_plus, ck_minus=ck_minus, vk_minus=vk_minus, T=0.5, mu=0.0)
    w = np.array([0.0, 0.5, 1.0, 2.0])
    J = env.spectral_density(w)
    S_plus = env.power_spectrum_plus(w)
    S_minus = env.power_spectrum_minus(w)
    np.testing.assert_allclose(J, S_plus + S_minus, rtol=1e-10, atol=1e-12)

def test_qsc_r2_from_cf_roundtrip_s5_13():
    """Differential: from_correlation_function must reproduce the CF."""

    def C(t):
        return 0.5 * np.exp(-1.0 * np.abs(t)) + 0.3 * np.exp(-2.0 * np.abs(t))
    env = BosonicEnvironment.from_correlation_function(C, tlist=np.linspace(0, 3, 10))
    t = np.array([0.0, 0.5, 1.0, 1.5])
    C_out = env.correlation_function(t)
    np.testing.assert_allclose(C_out, C(t), rtol=1e-06, atol=1e-08)

def test_qsc_r2_from_ps_roundtrip_s5_14():
    """Differential: from_power_spectrum must reproduce the PS."""

    def S(w):
        return 1.0 / (1.0 + w ** 2)
    env = BosonicEnvironment.from_power_spectrum(S, wlist=np.linspace(-3, 3, 20))
    w = np.array([0.0, 0.5, 1.0])
    S_out = env.power_spectrum(w)
    np.testing.assert_allclose(S_out, S(w), rtol=1e-06, atol=1e-08)

def test_qsc_r2_from_sd_roundtrip_s5_15():
    """Differential: from_spectral_density must reproduce the SD."""

    def J(w):
        return 0.5 * w * np.exp(-w)
    env = BosonicEnvironment.from_spectral_density(J, wlist=np.linspace(0, 5, 20), T=0.8)
    w = np.array([0.5, 1.0, 1.5])
    J_out = env.spectral_density(w)
    np.testing.assert_allclose(J_out, J(w), rtol=1e-06, atol=1e-08)

def test_qsc_r2_approximate_invalid_method_s5_16():
    """Boundary: approximate() with invalid method must raise ValueError."""
    env = _make_drude(T=0.8, lam=0.5, gamma=0.3)
    with pytest.raises(ValueError, match='Unsupported method'):
        env.approximate('nonexistent', np.linspace(0, 1, 5))

def test_qsc_r2_exp_fermionic_constructor_errors_s5_17():
    """Boundary: constructor must raise on partial lists or bosonic exponents."""
    with pytest.raises(ValueError, match='all must be provided'):
        ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[1.0], ck_minus=None, vk_minus=None)
    with pytest.raises(ValueError, match='same length'):
        ExponentialFermionicEnvironment(ck_plus=[1.0, 2.0], vk_plus=[1.0], ck_minus=[1.0], vk_minus=[1.0])
    with pytest.raises(ValueError, match='Bosonic exponent'):
        ExponentialFermionicEnvironment(exponents=[CFExponent('R', 1.0, 1.0)])
    with pytest.raises(ValueError, match='must be provided'):
        ExponentialFermionicEnvironment()

def test_qsc_r2_lorentzian_zero_T_errors_s5_18():
    """Boundary: zero-temperature Lorentzian must raise NotImplementedError."""
    env = LorentzianEnvironment(T=0.0, mu=0.0, gamma=0.5, W=1.0)
    with pytest.raises(NotImplementedError):
        env.correlation_function_plus(np.array([0.0, 1.0]))
    with pytest.raises(NotImplementedError):
        env.approx_by_matsubara(Nk=2)
    with pytest.raises(NotImplementedError):
        env.approx_by_pade(Nk=2)

def test_qsc_r2_fermionic_classmethod_stubs_s5_19():
    """Boundary: fermionic from_* classmethods must raise NotImplementedError."""
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_correlation_functions()
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_power_spectra()
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_spectral_density()

def test_qsc_r2_ps_from_sd_no_T_s5_20():
    """Boundary: _ps_from_sd without T must raise ValueError."""
    env = _make_drude(T=None, lam=0.5, gamma=0.3)
    with pytest.raises(ValueError, match='temperature must be specified'):
        env._ps_from_sd(np.array([0.5, 1.0]), eps=1e-10)

def test_qsc_r2_sd_from_ps_no_T_s5_21():
    """Boundary: _sd_from_ps without T must raise ValueError."""
    env = _make_drude(T=None, lam=0.5, gamma=0.3)
    with pytest.raises(ValueError, match='temperature must be specified'):
        env._sd_from_ps(np.array([0.5, 1.0]))

def test_qsc_r2_real_interpolation_error_s5_22():
    """Boundary: _real_interpolation with mismatched xlist must raise."""
    from qutip.core.environment import _real_interpolation
    with pytest.raises(ValueError, match='same length'):
        _real_interpolation([1.0, 2.0, 3.0], [0.0, 1.0], 'test')

def test_qsc_r2_fit_summary_error_s5_23():
    """Boundary: _fit_summary with unsupported columns must raise."""
    from qutip.core.environment import _fit_summary
    with pytest.raises(ValueError, match='Unsupported number of columns'):
        _fit_summary(0.1, 0.01, 1, 'test', [(1.0, 2.0)], columns=['a', 'b'])

def test_qsc_r2_exp_bosonic_ck_imag_s5_24():
    """Differential: ck_imag/vk_imag must contribute to CF."""
    ck_real = [0.5]
    vk_real = [1.0]
    ck_imag = [0.3]
    vk_imag = [1.5]
    env = ExponentialBosonicEnvironment(ck_real=ck_real, vk_real=vk_real, ck_imag=ck_imag, vk_imag=vk_imag)
    t = np.array([0.0, 0.5, 1.0])
    C = env.correlation_function(t)
    ref = np.zeros_like(t, dtype=complex)
    for c, v in zip(ck_real, vk_real):
        ref += c * np.exp(-v * np.abs(t))
    for c, v in zip(ck_imag, vk_imag):
        ref += 1j * c * np.exp(-v * np.abs(t))
    np.testing.assert_allclose(C, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_exp_fermionic_exponents_kwarg_s5_25():
    """Differential: constructing with exponents kwarg must work."""
    exps = [CFExponent('+', 0.5 + 0.2j, 1.0 + 0.1j), CFExponent('-', 0.3 - 0.1j, 1.2 + 0.2j)]
    env = ExponentialFermionicEnvironment(exponents=exps, T=0.5, mu=0.0)
    t = np.array([0.0, 0.5, 1.0])
    C_plus = env.correlation_function_plus(t)
    C_minus = env.correlation_function_minus(t)
    ref_plus = 0.5 + 0.2j * np.exp(-(1.0 + 0.1j) * np.abs(t))
    ref_plus = (0.5 + 0.2j) * np.exp(-(1.0 + 0.1j) * np.abs(t))
    ref_minus = (0.3 - 0.1j) * np.exp(-(1.2 + 0.2j) * np.abs(t))
    np.testing.assert_allclose(C_plus, ref_plus, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(C_minus, ref_minus, rtol=1e-10, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def _make_underdamped_s6(T=0.7, lam=0.9, gamma=0.4, w0=1.3):
    return UnderDampedEnvironment(T, lam, gamma, w0)

def _make_drude_s6(T=0.8, lam=0.5, gamma=0.3):
    return DrudeLorentzEnvironment(T, lam, gamma)

def test_qsc_r2_approximation_methods_all_keys_s6_1():
    """L464: every key in _approximation_methods must be present and callable.

    The actual dict includes 'matsubara' and 'pade' in addition to the
    expected keys. We assert the required keys are a subset and that all
    values are (callable, str) pairs.
    """
    env = _make_drude_s6(T=0.8, lam=0.5, gamma=0.3)
    methods = env._approximation_methods
    required_keys = {'cf', 'ps', 'sd', 'aaa', 'prony', 'esprit', 'espira-i', 'espira-ii'}
    assert required_keys.issubset(set(methods.keys()))
    for key, (func, label) in methods.items():
        assert callable(func)
        assert isinstance(label, str) and len(label) > 0

def test_qsc_r2_cf_fit_info_keys_s6_2():
    """L571: _approx_by_cf_fit fit_info must contain all 9 keys.

    params_real and params_imag are ndarrays, not lists.
    """
    env = _make_drude_s6(T=0.8, lam=0.5, gamma=0.3)
    tlist = np.linspace(0.0, 2.0, 8)
    approx_env, fit_info = env._approx_by_cf_fit('cf', tlist, target_rsme=0.01, Nr_max=2, Ni_max=2)
    expected_keys = {'Nr', 'Ni', 'fit_time_real', 'fit_time_imag', 'rmse_real', 'rmse_imag', 'params_real', 'params_imag', 'summary'}
    assert set(fit_info.keys()) == expected_keys
    assert isinstance(fit_info['Nr'], (int, np.integer)) and fit_info['Nr'] >= 1
    assert isinstance(fit_info['Ni'], (int, np.integer)) and fit_info['Ni'] >= 1
    assert fit_info['fit_time_real'] >= 0.0
    assert fit_info['fit_time_imag'] >= 0.0
    assert fit_info['rmse_real'] >= 0.0
    assert fit_info['rmse_imag'] >= 0.0
    assert isinstance(fit_info['params_real'], np.ndarray)
    assert isinstance(fit_info['params_imag'], np.ndarray)
    assert isinstance(fit_info['summary'], str)
    assert 'Correlation function fit' in fit_info['summary']

def test_qsc_r2_sd_fit_info_keys_s6_3():
    """L648: _approx_by_sd_fit fit_info must contain all 6 keys.

    params is an ndarray, not a list.
    """
    env = _make_drude_s6(T=0.8, lam=0.5, gamma=0.3)
    wlist = np.linspace(0.1, 3.0, 8)
    approx_env, fit_info = env._approx_by_sd_fit('sd', wlist, Nk=1, target_rmse=0.01, Nmax=2)
    expected_keys = {'N', 'Nk', 'fit_time', 'rmse', 'params', 'summary'}
    assert set(fit_info.keys()) == expected_keys
    assert isinstance(fit_info['N'], (int, np.integer)) and fit_info['N'] >= 1
    assert fit_info['Nk'] == 1
    assert fit_info['fit_time'] >= 0.0
    assert fit_info['rmse'] >= 0.0
    assert isinstance(fit_info['params'], np.ndarray)
    assert isinstance(fit_info['summary'], str)
    assert 'spectral density' in fit_info['summary']
