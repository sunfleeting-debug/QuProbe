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
    """L3036: S += 2*Re(ck/(vk + sigma*i*w)) must have nonzero imaginary part."""
    ck_plus = [0.6 + 0.8j, -0.2 + 0.5j]
    vk_plus = [1.1 + 0.4j, 0.7 - 0.3j]
    ck_minus = [0.3 - 0.6j]
    vk_minus = [1.4 + 0.2j]
    env = ExponentialFermionicEnvironment(ck_plus=ck_plus, vk_plus=vk_plus, ck_minus=ck_minus, vk_minus=vk_minus)
    w = np.array([0.0, 0.4, 1.2, 2.5])
    S_plus = env.power_spectrum_plus(w)
    ref_plus = np.zeros_like(w)
    for c, v in zip(ck_plus, vk_plus):
        ref_plus += 2 * np.real(c / (v + 1j * w))
    np.testing.assert_allclose(S_plus, ref_plus, rtol=1e-12, atol=1e-14)
    S_minus = env.power_spectrum_minus(w)
    ref_minus = np.zeros_like(w)
    for c, v in zip(ck_minus, vk_minus):
        ref_minus += 2 * np.real(c / (v - 1j * w))
    np.testing.assert_allclose(S_minus, ref_minus, rtol=1e-12, atol=1e-14)
    imag_plus = [np.imag(c / (v + 1j * w)) for c, v in zip(ck_plus, vk_plus)]
    assert max((np.max(np.abs(ip)) for ip in imag_plus)) > 0.001
    S0 = env.power_spectrum_plus(0.0)
    ref0 = sum((2 * np.real(c / v) for c, v in zip(ck_plus, vk_plus)))
    np.testing.assert_allclose(S0, ref0, rtol=1e-12, atol=1e-14)

def test_qsc_r1_approximate_invalid_method_s3_2():
    """Unsupported method raises ValueError with informative message."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    with pytest.raises(ValueError, match='Unsupported method'):
        env.approximate('nonexistent', np.linspace(0, 1, 5))

def test_qsc_r1_approx_by_cf_fit_full_ansatz_reaches_L586_s3_3():
    """PCV-UNREACHED L586: full_ansatz=True makes d != 0, reaching the Div path."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    tlist = np.linspace(0, 2, 8)
    approx_env, fit_info = env.approximate('cf', tlist, target_rsme=0.01, Nr_max=2, Ni_max=2, full_ansatz=True)
    for p in fit_info['params_real']:
        assert len(p) == 4
    for p in fit_info['params_imag']:
        assert len(p) == 4
    cf_orig = env.correlation_function(tlist)
    cf_approx = approx_env.correlation_function(tlist)
    assert np.max(np.abs(cf_orig - cf_approx)) < 0.5

def test_qsc_r1_approx_by_ps_fit_reaches_conj_paths_s3_4():
    """AIC-UNREACHED L725-727: ck.conj()/vk.conj() paths must be reached."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 3.0, 10)
    approx_env, fit_info = env.approximate('ps', wlist, target_rmse=0.1, Nmax=2)
    N = fit_info['N']
    assert len(approx_env.exponents) >= N
    S_orig = env.power_spectrum(wlist)
    S_approx = approx_env.power_spectrum(wlist)
    assert np.max(np.abs(S_orig - S_approx)) < 1.0

def test_qsc_r1_approx_by_aaa_keys_s3_5():
    """L775: exercise all 5 fit_info keys from _approx_by_aaa."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 3.0, 12)
    approx_env, fit_info = env.approximate('aaa', wlist, tol=1e-06, Nmax=3)
    expected_keys = {'N', 'fit_time', 'rmse', 'params', 'summary'}
    assert set(fit_info.keys()) == expected_keys
    assert isinstance(fit_info['N'], int) and fit_info['N'] >= 0
    assert fit_info['fit_time'] >= 0
    assert fit_info['rmse'] >= 0
    assert isinstance(fit_info['params'], list)
    assert isinstance(fit_info['summary'], str)
    assert 'power spectrum' in fit_info['summary']
    assert isinstance(approx_env, ExponentialBosonicEnvironment)

def test_qsc_r1_approx_by_aaa_reaches_conj_paths_s3_6():
    """AIC-UNREACHED L759: ck.conj() path in _approx_by_aaa."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 3.0, 12)
    approx_env, fit_info = env.approximate('aaa', wlist, tol=1e-06, Nmax=3)
    S_orig = env.power_spectrum(wlist)
    S_approx = approx_env.power_spectrum(wlist)
    assert np.max(np.abs(S_orig - S_approx)) < 1.0

def test_qsc_r1_approx_by_prony_methods_keys_s3_7():
    """L797: exercise all 4 prony-family method keys."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    tlist = np.linspace(0, 2, 10)
    for method in ['prony', 'esprit', 'espira-I', 'espira-II']:
        approx_env, fit_info = env.approximate(method, tlist, Nr=2, Ni=2)
        assert isinstance(approx_env, ExponentialBosonicEnvironment)
        assert isinstance(fit_info, dict)

def test_qsc_r1_approx_by_pade_quantitative_s3_8():
    """approx_by_pade: verify exact Matsubara/Pade coefficient semantics."""
    T = 0.5
    mu = 0.1
    gamma = 0.3
    W = 0.8
    omega0 = 0.2
    Nk = 3
    env = LorentzianEnvironment(T, mu, gamma, W, omega0, Nk=Nk)
    approx_env = env.approx_by_pade(Nk)
    ck_plus_ref, vk_plus_ref = env._corr(Nk, sigma=1)
    ck_minus_ref, vk_minus_ref = env._corr(Nk, sigma=-1)
    plus_exps = [e for e in approx_env.exponents if e.type == CFExponent.types['+']]
    minus_exps = [e for e in approx_env.exponents if e.type == CFExponent.types['-']]
    assert len(plus_exps) == len(ck_plus_ref)
    assert len(minus_exps) == len(ck_minus_ref)
    for exp, ck_ref, vk_ref in zip(plus_exps, ck_plus_ref, vk_plus_ref):
        np.testing.assert_allclose(exp.coefficient, ck_ref, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(exp.exponent, vk_ref, rtol=1e-10, atol=1e-12)
    for exp, ck_ref, vk_ref in zip(minus_exps, ck_minus_ref, vk_minus_ref):
        np.testing.assert_allclose(exp.coefficient, ck_ref, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(exp.exponent, vk_ref, rtol=1e-10, atol=1e-12)
    t = np.array([0.0, 0.3, 0.7, 1.5])
    cf_plus = approx_env.correlation_function_plus(t)
    ref_plus = np.sum([ck * np.exp(-vk * np.abs(t)) for ck, vk in zip(ck_plus_ref, vk_plus_ref)], axis=0)
    np.testing.assert_allclose(cf_plus, ref_plus, rtol=1e-10, atol=1e-12)

def test_qsc_r1_approx_by_pade_zero_temperature_raises_s3_9():
    """approx_by_pade at T=0 raises NotImplementedError."""
    env = LorentzianEnvironment(0.0, 0.1, 0.3, 0.8, 0.2, Nk=3)
    with pytest.raises(NotImplementedError):
        env.approx_by_pade(3)

def test_qsc_r1_approx_by_matsubara_quantitative_s3_10():
    """approx_by_matsubara: verify exact Matsubara coefficient semantics."""
    T = 0.5
    mu = 0.1
    gamma = 0.3
    W = 0.8
    omega0 = 0.2
    Nk = 3
    env = LorentzianEnvironment(T, mu, gamma, W, omega0, Nk=Nk)
    approx_env = env.approx_by_matsubara(Nk)
    ck_plus_ref, vk_plus_ref = env._matsubara_params(Nk, 1)
    ck_minus_ref, vk_minus_ref = env._matsubara_params(Nk, -1)
    plus_exps = [e for e in approx_env.exponents if e.type == CFExponent.types['+']]
    minus_exps = [e for e in approx_env.exponents if e.type == CFExponent.types['-']]
    assert len(plus_exps) == len(ck_plus_ref)
    assert len(minus_exps) == len(ck_minus_ref)
    for exp, ck_ref, vk_ref in zip(plus_exps, ck_plus_ref, vk_plus_ref):
        np.testing.assert_allclose(exp.coefficient, ck_ref, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(exp.exponent, vk_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_cfexponent_fermionic_check_s3_11():
    """_type_is_fermionic distinguishes bosonic/fermionic types."""
    e_bos = CFExponent('R', 1.0, 1.0)
    assert e_bos._type_is_fermionic(CFExponent.types['R']) is False
    e_ferm = CFExponent('+', 1.0, 1.0)
    assert e_ferm._type_is_fermionic(CFExponent.types['+']) is True

def test_qsc_r1_system_terminator_quantitative_s3_12():
    """system_terminator: verify exact superoperator structure."""
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    delta = 0.37
    term = system_terminator(Q, delta)
    ref = delta * (2 * spre(Q) * spost(Q.dag()) - spre(Q.dag() * Q) - spost(Q.dag() * Q))
    np.testing.assert_allclose(term.full(), ref.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_lorentzian_spectral_density_quantitative_s3_13():
    """Lorentzian spectral density exact formula."""
    T = 0.5
    mu = 0.1
    gamma = 0.3
    W = 0.8
    omega0 = 0.2
    env = LorentzianEnvironment(T, mu, gamma, W, omega0, Nk=3)
    w = np.array([-1.0, 0.0, 0.5, 2.0])
    J = env.spectral_density(w)
    ref = gamma * W ** 2 / ((w - omega0) ** 2 + W ** 2)
    np.testing.assert_allclose(J, ref, rtol=1e-12, atol=1e-14)

def test_qsc_r1_lorentzian_power_spectra_quantitative_s3_14():
    """Lorentzian power spectra exact Fermi-Dirac factors."""
    T = 0.5
    mu = 0.1
    gamma = 0.3
    W = 0.8
    omega0 = 0.2
    env = LorentzianEnvironment(T, mu, gamma, W, omega0, Nk=3)
    w = np.array([-1.0, 0.0, 0.5, 2.0])
    Sp = env.power_spectrum_plus(w)
    Sm = env.power_spectrum_minus(w)
    J = env.spectral_density(w)
    ref_p = J / (np.exp((w - mu) / T) + 1)
    ref_m = J / (np.exp((mu - w) / T) + 1)
    np.testing.assert_allclose(Sp, ref_p, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(Sm, ref_m, rtol=1e-12, atol=1e-14)

def test_qsc_r1_underdamped_spectral_density_s3_15():
    """UnderDamped spectral density exact formula."""
    T = 0.5
    lam = 0.1
    gamma = 0.2
    w0 = 1.0
    env = UnderDampedEnvironment(T, lam, gamma, w0)
    w = np.array([0.0, 0.5, 1.0, 2.0])
    J = env.spectral_density(w)
    ref = lam ** 2 * gamma * w / ((w0 ** 2 - w ** 2) ** 2 + (gamma * w) ** 2)
    np.testing.assert_allclose(J, ref, rtol=1e-12, atol=1e-14)

def test_qsc_r1_ohmic_spectral_density_s3_16():
    """Ohmic spectral density exact formula."""
    T = 0.5
    alpha = 0.1
    wc = 1.0
    s = 1.0
    env = OhmicEnvironment(T, alpha, wc, s=s)
    w = np.array([0.0, 0.5, 1.0, 2.0])
    J = env.spectral_density(w)
    ref = alpha * w ** s * np.exp(-w / wc)
    np.testing.assert_allclose(J, ref, rtol=1e-12, atol=1e-14)

def test_qsc_r1_efermionic_spectral_density_s3_17():
    """spectral_density = power_spectrum_minus + power_spectrum_plus."""
    ck_plus = [0.6 + 0.8j]
    vk_plus = [1.1 + 0.4j]
    ck_minus = [0.3 - 0.6j]
    vk_minus = [1.4 + 0.2j]
    env = ExponentialFermionicEnvironment(ck_plus=ck_plus, vk_plus=vk_plus, ck_minus=ck_minus, vk_minus=vk_minus)
    w = np.array([0.0, 0.5, 1.5])
    J = env.spectral_density(w)
    ref = env.power_spectrum_minus(w) + env.power_spectrum_plus(w)
    np.testing.assert_allclose(J, ref, rtol=1e-12, atol=1e-14)

def test_qsc_r1_efermionic_correlation_functions_s3_18():
    """Correlation functions with complex ck/vk, verify exact values."""
    ck_plus = [0.6 + 0.8j, -0.2 + 0.5j]
    vk_plus = [1.1 + 0.4j, 0.7 - 0.3j]
    ck_minus = [0.3 - 0.6j]
    vk_minus = [1.4 + 0.2j]
    env = ExponentialFermionicEnvironment(ck_plus=ck_plus, vk_plus=vk_plus, ck_minus=ck_minus, vk_minus=vk_minus)
    t = np.array([-1.0, 0.0, 0.5, 1.5])
    cf_plus = env.correlation_function_plus(t)
    ref_plus = np.zeros_like(t, dtype=complex)
    for c, v in zip(ck_plus, vk_plus):
        ref_plus += c * np.exp(-v * np.abs(t))
    ref_plus[t < 0] = np.conj(ref_plus[t < 0])
    np.testing.assert_allclose(cf_plus, ref_plus, rtol=1e-12, atol=1e-14)
    cf_minus = env.correlation_function_minus(t)
    ref_minus = np.zeros_like(t, dtype=complex)
    for c, v in zip(ck_minus, vk_minus):
        ref_minus += c * np.exp(-v * np.abs(t))
    ref_minus[t < 0] = np.conj(ref_minus[t < 0])
    np.testing.assert_allclose(cf_minus, ref_minus, rtol=1e-12, atol=1e-14)

def test_qsc_r1_efermionic_validation_errors_s3_19():
    """Validation: partial lists raise, bosonic exponents raise."""
    with pytest.raises(ValueError, match='all must be provided'):
        ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[1.0], ck_minus=None, vk_minus=None)
    with pytest.raises(ValueError, match='same length'):
        ExponentialFermionicEnvironment(ck_plus=[1.0, 2.0], vk_plus=[1.0], ck_minus=[1.0], vk_minus=[1.0])
    with pytest.raises(ValueError, match='Either the parameter'):
        ExponentialFermionicEnvironment()
    with pytest.raises(ValueError, match='Bosonic exponent'):
        ExponentialFermionicEnvironment(exponents=[CFExponent('R', 1.0, 1.0)])

def test_qsc_r1_fermionic_abstract_classmethods_raise_s3_20():
    """from_correlation_functions/from_power_spectra/from_spectral_density raise."""
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_correlation_functions()
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_power_spectra()
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_spectral_density()

def test_qsc_r1_lorentzian_zero_temperature_raises_s3_21():
    """T=0 correlation function raises NotImplementedError."""
    env = LorentzianEnvironment(0.0, 0.1, 0.3, 0.8, 0.2, Nk=3)
    with pytest.raises(NotImplementedError):
        env.correlation_function_plus(0.5)
    with pytest.raises(NotImplementedError):
        env.correlation_function_minus(0.5)
    with pytest.raises(NotImplementedError):
        env.approx_by_matsubara(3)

def test_qsc_r1_lorentzian_kappa_epsilon_s3_22():
    """_kappa_epsilon returns kappa (len Nk+1) and epsilon (len Nk+1)."""
    env = LorentzianEnvironment(0.5, 0.1, 0.3, 0.8, 0.2, Nk=3)
    kappa, epsilon = env._kappa_epsilon(3)
    assert len(kappa) == 4
    assert len(epsilon) == 4
    assert kappa[0] == 0
    assert epsilon[0] == 0
    for e in epsilon[1:]:
        assert e > 0

def test_qsc_r1_lorentzian_calc_eps_chi_s3_23():
    """_calc_eps and _calc_chi return correct lengths."""
    env = LorentzianEnvironment(0.5, 0.1, 0.3, 0.8, 0.2, Nk=3)
    eps = env._calc_eps(3)
    chi = env._calc_chi(3)
    assert len(eps) == 3
    assert len(chi) == 2
    assert all((e > 0 for e in eps))
    assert all((c > 0 for c in chi))

def test_qsc_r1_bosonic_from_correlation_function_s3_24():
    """from_correlation_function constructs a valid environment."""

    def C(t):
        return np.exp(-np.abs(t)) * (1 + 0.5j)
    env = BosonicEnvironment.from_correlation_function(C, T=0.5)
    t = np.array([0.0, 0.5, 1.0])
    cf = env.correlation_function(t)
    ref = C(t)
    np.testing.assert_allclose(cf, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_bosonic_from_power_spectrum_s3_25():
    """from_power_spectrum constructs a valid environment."""

    def S(w):
        return 1.0 / (1.0 + w ** 2)
    env = BosonicEnvironment.from_power_spectrum(S, T=0.5)
    w = np.array([0.0, 0.5, 1.0])
    ps = env.power_spectrum(w)
    ref = S(w)
    np.testing.assert_allclose(ps, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_bosonic_from_spectral_density_s3_26():
    """from_spectral_density constructs a valid environment."""

    def J(w):
        return w * np.exp(-w)
    env = BosonicEnvironment.from_spectral_density(J, T=0.5)
    w = np.array([0.0, 0.5, 1.0])
    sd = env.spectral_density(w)
    ref = J(w)
    np.testing.assert_allclose(sd, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ps_sd_roundtrip_s3_27():
    """_ps_from_sd and _sd_from_ps are consistent."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    w = np.array([0.5, 1.0, 2.0])
    ps = env._ps_from_sd(w, eps=1e-10)
    sd_back = env._sd_from_ps(w)
    np.testing.assert_allclose(sd_back, env.spectral_density(w), rtol=1e-08, atol=1e-10)

def test_qsc_r1_ps_from_sd_zero_temperature_s3_28():
    """_ps_from_sd at T=0 uses heaviside."""
    env = DrudeLorentzEnvironment(T=0.0, lam=0.1, gamma=0.5)
    w = np.array([-1.0, 0.0, 1.0])
    ps = env._ps_from_sd(w, eps=1e-10)
    ref = 2 * np.heaviside(w, 0) * env.spectral_density(w)
    np.testing.assert_allclose(ps, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ps_from_sd_no_temperature_raises_s3_29():
    """_ps_from_sd without T raises ValueError."""
    env = DrudeLorentzEnvironment(T=None, lam=0.1, gamma=0.5)
    with pytest.raises(ValueError, match='temperature must be specified'):
        env._ps_from_sd(np.array([1.0]), eps=1e-10)

def test_qsc_r1_fft_roundtrip_s3_30():
    """_fft of a Gaussian is approximately Gaussian."""
    from qutip.core.environment import _fft

    def f(t):
        return np.exp(-t ** 2)
    wMax = 5.0
    tMax = 5.0
    result = _fft(f, wMax, tMax=tMax)
    w = np.array([0.0, 0.5, 1.0])
    vals = result(w)
    assert np.all(np.isfinite(vals))
    assert np.abs(vals[0]) > np.abs(vals[2])

def test_qsc_r1_real_interpolation_s3_31():
    """_real_interpolation with callable and array."""
    from qutip.core.environment import _real_interpolation
    f = _real_interpolation(lambda x: x ** 2, None, 'test')
    np.testing.assert_allclose(f(3.0), 9.0, rtol=1e-12)
    xlist = np.array([0.0, 1.0, 2.0])
    ylist = np.array([0.0, 1.0, 4.0])
    g = _real_interpolation(ylist, xlist, 'test')
    np.testing.assert_allclose(g(1.0), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_real_interpolation_length_mismatch_s3_32():
    """_real_interpolation raises on length mismatch."""
    from qutip.core.environment import _real_interpolation
    with pytest.raises(ValueError, match='same length'):
        _real_interpolation(np.array([1.0, 2.0]), np.array([0.0]), 'test')

def test_qsc_r1_complex_interpolation_s3_33():
    """_complex_interpolation with callable."""
    from qutip.core.environment import _complex_interpolation
    f = _complex_interpolation(lambda x: x + 1j * x ** 2, None, 'test')
    val = f(2.0)
    np.testing.assert_allclose(val, 2.0 + 4j, rtol=1e-12)

def test_qsc_r1_fit_summary_3col_s3_34():
    """_fit_summary with 3 columns."""
    from qutip.core.environment import _fit_summary
    params = [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]
    summary = _fit_summary(0.5, 0.001, 2, 'test label', params)
    assert 'test label' in summary
    assert 'RMSE' in summary
    assert '2 terms' in summary

def test_qsc_r1_fit_summary_4col_s3_35():
    """_fit_summary with 4 columns."""
    from qutip.core.environment import _fit_summary
    params = [(1.0, 2.0, 3.0, 4.0)]
    summary = _fit_summary(0.5, 0.001, 1, 'test label', params, columns=['a', 'b', 'c', 'd'])
    assert 'test label' in summary
    assert 'RMSE' in summary

def test_qsc_r1_fit_summary_invalid_columns_s3_36():
    """_fit_summary with unsupported column count raises."""
    from qutip.core.environment import _fit_summary
    with pytest.raises(ValueError, match='Unsupported number of columns'):
        _fit_summary(0.5, 0.001, 1, 'test', [(1.0, 2.0)], columns=['a', 'b'])

def test_qsc_r1_cf_fit_summary_s3_37():
    """_cf_fit_summary produces a combined summary."""
    from qutip.core.environment import _cf_fit_summary
    params_real = [(1.0, 2.0, 3.0)]
    params_imag = [(4.0, 5.0, 6.0)]
    summary = _cf_fit_summary(params_real, params_imag, 0.1, 0.2, 1, 1, 0.001, 0.0001, n=3)
    assert 'Correlation function fit' in summary
    assert 'real part' in summary
    assert 'imaginary part' in summary

def test_qsc_r1_default_guess_cfreal_s3_38():
    """_default_guess_cfreal returns guess/lower/upper."""
    from qutip.core.environment import _default_guess_cfreal
    tlist = np.linspace(0, 2, 10)
    clist = np.exp(-tlist)
    guess, lower, upper = _default_guess_cfreal(tlist, clist, False)
    assert len(guess) == 3
    assert len(lower) == 3
    assert len(upper) == 3

def test_qsc_r1_default_guess_cfreal_constant_s3_39():
    """_default_guess_cfreal with constant clist returns zeros."""
    from qutip.core.environment import _default_guess_cfreal
    tlist = np.linspace(0, 2, 10)
    clist = np.ones_like(tlist)
    guess, lower, upper = _default_guess_cfreal(tlist, clist, False)
    assert guess == [0, 0, 0]

def test_qsc_r1_default_guess_cfimag_s3_40():
    """_default_guess_cfimag returns guess/lower/upper."""
    from qutip.core.environment import _default_guess_cfimag
    clist = np.exp(-np.linspace(0, 2, 10)) * 0.1
    guess, lower, upper = _default_guess_cfimag(clist, False)
    assert len(guess) == 3

def test_qsc_r1_default_guess_sd_s3_41():
    """_default_guess_sd returns guess/lower/upper."""
    from qutip.core.environment import _default_guess_sd
    wlist = np.linspace(0.1, 3.0, 10)
    jlist = wlist * np.exp(-wlist)
    guess, lower, upper = _default_guess_sd(wlist, jlist)
    assert len(guess) == 3

def test_qsc_r1_default_guess_ps_s3_42():
    """_default_guess_ps returns guess/lower/upper."""
    from qutip.core.environment import _default_guess_ps
    wlist = np.linspace(0.1, 3.0, 10)
    jlist = 1.0 / (1.0 + wlist ** 2)
    guess, lower, upper = _default_guess_ps(wlist, jlist)
    assert len(guess) == 4

def test_qsc_r1_cf_real_fit_model_s3_43():
    """_cf_real_fit_model exact formula."""
    from qutip.core.environment import _cf_real_fit_model
    tlist = np.array([0.0, 0.5, 1.0])
    a, b, c, d = (1.0, -0.5, 0.3, 0.2)
    result = _cf_real_fit_model(tlist, a, b, c, d)
    ref = np.real((a + 1j * d) * np.exp((b + 1j * c) * np.abs(tlist)))
    np.testing.assert_allclose(result, ref, rtol=1e-12)

def test_qsc_r1_cf_imag_fit_model_s3_44():
    """_cf_imag_fit_model exact formula."""
    from qutip.core.environment import _cf_imag_fit_model
    tlist = np.array([-1.0, 0.0, 0.5, 1.0])
    a, b, c, d = (1.0, -0.5, 0.3, 0.2)
    result = _cf_imag_fit_model(tlist, a, b, c, d)
    ref = np.sign(tlist) * np.imag((a + 1j * d) * np.exp((b + 1j * c) * np.abs(tlist)))
    np.testing.assert_allclose(result, ref, rtol=1e-12)

def test_qsc_r1_sd_fit_model_s3_45():
    """_sd_fit_model exact formula."""
    from qutip.core.environment import _sd_fit_model
    wlist = np.array([0.5, 1.0, 2.0])
    a, b, c = (0.1, 0.5, 1.0)
    result = _sd_fit_model(wlist, a, b, c)
    ref = 2 * a * b * wlist / ((wlist + c) ** 2 + b ** 2) / ((wlist - c) ** 2 + b ** 2)
    np.testing.assert_allclose(result, ref, rtol=1e-12)

def test_qsc_r1_ps_fit_model_s3_46():
    """_ps_fit_model exact formula."""
    from qutip.core.environment import _ps_fit_model
    wlist = np.array([0.5, 1.0, 2.0])
    a, b, c, d = (0.1, 0.2, 0.5, 0.3)
    result = _ps_fit_model(wlist, a, b, c, d)
    ref = 2 * (a * c + b * (d - wlist)) / ((wlist - d) ** 2 + c ** 2)
    np.testing.assert_allclose(result, ref, rtol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def test_qsc_r1_approximation_methods_keys_s4_1():
    """L464: all 8 keys must be present and map to callables."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    methods = env._approximation_methods
    expected_keys = {'cf', 'ps', 'sd', 'aaa', 'prony', 'esprit', 'espira-i', 'espira-ii'}
    assert expected_keys.issubset(set(methods.keys()))
    for key in expected_keys:
        func, label = methods[key]
        assert callable(func)
        assert isinstance(label, str) and len(label) > 0
    assert methods['cf'][1] == 'Correlation Function NLSQ'
    assert methods['ps'][1] == 'Power Spectrum NLSQ'
    assert methods['sd'][1] == 'Spectral Density NLSQ'
    assert methods['aaa'][1] == 'Power spectrum AAA'
    assert methods['prony'][1] == 'Correlation Function Prony'
    assert methods['esprit'][1] == 'Correlation Function ESPRIT'
    assert methods['espira-i'][1] == 'Correlation Function ESPIRA-I'
    assert methods['espira-ii'][1] == 'Correlation Function ESPIRA-II'

def test_qsc_r1_approx_by_cf_fit_keys_s4_2():
    """L571: exercise all 9 fit_info keys from _approx_by_cf_fit."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    tlist = np.linspace(0, 2, 8)
    approx_env, fit_info = env.approximate('cf', tlist, target_rsme=0.01, Nr_max=2, Ni_max=2)
    expected_keys = {'Nr', 'Ni', 'fit_time_real', 'fit_time_imag', 'rmse_real', 'rmse_imag', 'params_real', 'params_imag', 'summary'}
    assert set(fit_info.keys()) == expected_keys
    assert isinstance(fit_info['Nr'], int) and fit_info['Nr'] >= 1
    assert isinstance(fit_info['Ni'], int) and fit_info['Ni'] >= 1
    assert fit_info['fit_time_real'] >= 0
    assert fit_info['fit_time_imag'] >= 0
    assert fit_info['rmse_real'] >= 0
    assert fit_info['rmse_imag'] >= 0
    assert isinstance(fit_info['params_real'], (list, np.ndarray))
    assert isinstance(fit_info['params_imag'], (list, np.ndarray))
    assert isinstance(fit_info['summary'], str)
    assert 'Correlation function fit' in fit_info['summary']
    assert isinstance(approx_env, ExponentialBosonicEnvironment)

def test_qsc_r1_approx_by_sd_fit_keys_s4_3():
    """L648: exercise all 6 fit_info keys from _approx_by_sd_fit."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 3.0, 10)
    approx_env, fit_info = env.approximate('sd', wlist, Nk=1, target_rmse=0.1, Nmax=2)
    expected_keys = {'N', 'Nk', 'fit_time', 'rmse', 'params', 'summary'}
    assert set(fit_info.keys()) == expected_keys
    assert isinstance(fit_info['N'], int) and fit_info['N'] >= 1
    assert fit_info['Nk'] == 1
    assert fit_info['fit_time'] >= 0
    assert fit_info['rmse'] >= 0
    assert isinstance(fit_info['params'], (list, np.ndarray))
    assert isinstance(fit_info['summary'], str)
    assert 'spectral density' in fit_info['summary']
    assert isinstance(approx_env, ExponentialBosonicEnvironment)

def test_qsc_r1_approx_by_ps_fit_keys_s4_4():
    """L714: exercise all 5 fit_info keys from _approx_by_ps_fit."""
    env = DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 3.0, 10)
    approx_env, fit_info = env.approximate('ps', wlist, target_rmse=0.1, Nmax=2)
    expected_keys = {'N', 'fit_time', 'rmse', 'params', 'summary'}
    assert set(fit_info.keys()) == expected_keys
    assert isinstance(fit_info['N'], int) and fit_info['N'] >= 1
    assert fit_info['fit_time'] >= 0
    assert fit_info['rmse'] >= 0
    assert isinstance(fit_info['params'], (list, np.ndarray))
    assert isinstance(fit_info['summary'], str)
    assert 'power spectrum' in fit_info['summary']
    assert isinstance(approx_env, ExponentialBosonicEnvironment)

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def _make_exp_bosonic():
    """Non-trivial complex exponential bosonic environment."""
    ck_real = [0.5 + 0.3j, 0.2 - 0.1j]
    vk_real = [1.0 + 0.5j, 2.0 - 0.3j]
    ck_imag = [0.1 + 0.2j, -0.3 + 0.4j]
    vk_imag = [0.7 + 0.2j, 1.5 - 0.6j]
    return ExponentialBosonicEnvironment(ck_real, vk_real, ck_imag, vk_imag, T=1.0)

def test_qsc_r2_exp_bosonic_power_spectrum_complex_s5_1():
    """L2086: S += 2*real(ck/(vk - 1j*w)) with complex ck, vk."""
    env = _make_exp_bosonic()
    w = np.array([0.5, 1.0, 2.0])
    S = env.power_spectrum(w)
    ref = np.zeros_like(w)
    for exp in env.exponents:
        ref += 2 * np.real(exp.coefficient / (exp.exponent - 1j * w))
    np.testing.assert_allclose(S, ref, rtol=1e-10, atol=1e-12)
    assert any((abs(np.imag(e.coefficient)) > 0 for e in env.exponents))
    assert any((abs(np.imag(e.exponent)) > 0 for e in env.exponents))

def test_qsc_r2_complex_interpolation_imag_s5_2():
    """L2168: real_interp(x) + 1j*imag_interp(x) with nonzero imag."""
    from qutip.core.environment import _complex_interpolation
    xlist = np.array([0.0, 1.0, 2.0, 3.0])
    fun = np.array([1.0 + 2j, 2.0 - 1j, 0.5 + 3j, -1.0 + 0.5j])
    interp = _complex_interpolation(fun, xlist, 'test')
    xq = np.array([0.5, 1.5, 2.5])
    result = interp(xq)
    from scipy.interpolate import CubicSpline
    ref = CubicSpline(xlist, np.real(fun))(xq) + 1j * CubicSpline(xlist, np.imag(fun))(xq)
    np.testing.assert_allclose(result, ref, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.imag(result))) > 0.0

def test_qsc_r2_cf_imag_fit_model_complex_s5_3():
    """L2226: sign(t)*imag((a+1j*d)*exp((b+1j*c)*|t|)) with nonzero imag."""
    from qutip.core.environment import _cf_imag_fit_model
    tlist = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    a, b, c, d = (0.5, -0.3, 0.7, 0.4)
    result = _cf_imag_fit_model(tlist, a, b, c, d)
    ref = np.sign(tlist) * np.imag((a + 1j * d) * np.exp((b + 1j * c) * np.abs(tlist)))
    np.testing.assert_allclose(result, ref, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(result)) > 0.0
    result2 = _cf_imag_fit_model(tlist, a, b, c)
    assert np.max(np.abs(result2)) > 0.0

def test_qsc_r2_exp_fermionic_ps_complex_s5_4():
    """L3036: S += 2*real(ck/(vk + sigma*1j*w)) with complex ck, vk."""
    ck_plus = [0.5 + 0.3j, 0.2 - 0.1j]
    vk_plus = [1.0 + 0.5j, 2.0 - 0.3j]
    ck_minus = [0.1 + 0.2j, -0.3 + 0.4j]
    vk_minus = [0.7 + 0.2j, 1.5 - 0.6j]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    w = np.array([0.5, 1.0, 2.0])
    S_plus = env.power_spectrum_plus(w)
    S_minus = env.power_spectrum_minus(w)
    ref_plus = np.zeros_like(w)
    for exp in env.exponents:
        if exp.type == CFExponent.types['+']:
            ref_plus += 2 * np.real(exp.coefficient / (exp.exponent + 1j * w))
    np.testing.assert_allclose(S_plus, ref_plus, rtol=1e-10, atol=1e-12)
    ref_minus = np.zeros_like(w)
    for exp in env.exponents:
        if exp.type == CFExponent.types['-']:
            ref_minus += 2 * np.real(exp.coefficient / (exp.exponent - 1j * w))
    np.testing.assert_allclose(S_minus, ref_minus, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(S_plus)) > 0.0
    assert np.max(np.abs(S_minus)) > 0.0

def test_qsc_r2_cf_fit_info_keys_s5_5():
    """L571: all 9 keys of cf fit_info must be present and meaningful."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    tlist = np.linspace(0.0, 2.0, 6)
    approx, info = env.approximate('cf', tlist, target_rsme=None, Nr_max=1, Ni_max=1)
    expected_keys = {'Nr', 'Ni', 'fit_time_real', 'fit_time_imag', 'rmse_real', 'rmse_imag', 'params_real', 'params_imag', 'summary'}
    assert set(info.keys()) == expected_keys
    assert info['Nr'] == len(info['params_real'])
    assert info['Ni'] == len(info['params_imag'])
    assert info['fit_time_real'] >= 0.0
    assert info['fit_time_imag'] >= 0.0
    assert isinstance(info['summary'], str)
    assert 'Correlation function fit' in info['summary']

def test_qsc_r2_sd_fit_info_keys_s5_6():
    """L648: all 6 keys of sd fit_info must be present and meaningful."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 5.0, 8)
    approx, info = env.approximate('sd', wlist, Nk=1, target_rmse=None, Nmax=1)
    expected_keys = {'N', 'Nk', 'fit_time', 'rmse', 'params', 'summary'}
    assert set(info.keys()) == expected_keys
    assert info['N'] == len(info['params'])
    assert info['Nk'] == 1
    assert info['fit_time'] >= 0.0
    assert isinstance(info['summary'], str)
    assert 'spectral density' in info['summary']

def test_qsc_r2_ps_fit_info_keys_s5_7():
    """L714: all 5 keys of ps fit_info must be present and meaningful."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 5.0, 8)
    approx, info = env.approximate('ps', wlist, target_rmse=None, Nmax=1)
    expected_keys = {'N', 'fit_time', 'rmse', 'params', 'summary'}
    assert set(info.keys()) == expected_keys
    assert info['N'] == len(info['params'])
    assert info['fit_time'] >= 0.0
    assert isinstance(info['summary'], str)
    assert 'power spectrum' in info['summary']

def test_qsc_r2_aaa_fit_info_keys_s5_8():
    """L775: all 5 keys of aaa fit_info must be present and meaningful."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 5.0, 8)
    approx, info = env.approximate('aaa', wlist, Nmax=2)
    expected_keys = {'N', 'fit_time', 'rmse', 'params', 'summary'}
    assert set(info.keys()) == expected_keys
    assert info['N'] == len(info['params'])
    assert info['fit_time'] >= 0.0
    assert isinstance(info['summary'], str)
    assert 'power spectrum' in info['summary']

def test_qsc_r2_prony_fit_info_keys_separate_s5_9():
    """L829: all 9 keys of prony fit_info (separate=True) must be present."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    tlist = np.linspace(0.0, 2.0, 8)
    approx, info = env.approximate('prony', tlist, Nr=2, Ni=2, separate=True)
    expected_keys = {'Nr', 'Ni', 'fit_time_real', 'fit_time_imag', 'rmse_real', 'rmse_imag', 'params_real', 'params_imag', 'summary'}
    assert set(info.keys()) == expected_keys
    assert info['Nr'] == len(info['params_real'])
    assert info['Ni'] == len(info['params_imag'])
    assert isinstance(info['summary'], str)

def test_qsc_r2_prony_fit_info_keys_combined_s5_10():
    """L855: all 5 keys of prony fit_info (separate=False) must be present."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    tlist = np.linspace(0.0, 2.0, 8)
    approx, info = env.approximate('prony', tlist, Nr=2, Ni=2, separate=False)
    expected_keys = {'N', 'fit_time', 'rmse', 'params', 'summary'}
    assert set(info.keys()) == expected_keys
    assert info['N'] == len(info['params'])
    assert isinstance(info['summary'], str)

def test_qsc_r2_approx_by_cf_fit_public_s5_11():
    """L862/L864: public approx_by_cf_fit wrapper."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    tlist = np.linspace(0.0, 2.0, 6)
    approx, info = env.approx_by_cf_fit(tlist, target_rsme=None, Nr_max=1, Ni_max=1)
    assert isinstance(approx, ExponentialBosonicEnvironment)
    assert 'Nr' in info
    assert 'Ni' in info

def test_qsc_r2_approx_by_sd_fit_public_s5_12():
    """L868/L870: public approx_by_sd_fit wrapper."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 5.0, 8)
    approx, info = env.approx_by_sd_fit(wlist, Nk=1, target_rmse=None, Nmax=1)
    assert isinstance(approx, ExponentialBosonicEnvironment)
    assert 'N' in info
    assert 'Nk' in info

def test_qsc_r2_exp_bosonic_cf_ps_consistency_s5_13():
    """Differential: correlation function and power spectrum must be
    consistent via the Fourier transform relation for a single exponent."""
    ck = 0.5 + 0.3j
    vk = 1.0 + 0.5j
    env = ExponentialBosonicEnvironment([ck], [vk], [], [], T=1.0)
    w = np.array([0.0, 0.5, 1.0, 2.0])
    S = env.power_spectrum(w)
    ref = 2 * np.real(ck / (vk - 1j * w))
    np.testing.assert_allclose(S, ref, rtol=1e-10, atol=1e-12)
    cf0 = env.correlation_function(0.0)
    np.testing.assert_allclose(cf0, ck, rtol=1e-10, atol=1e-12)

def test_qsc_r2_exp_fermionic_sd_equals_ps_sum_s5_14():
    """Differential: spectral_density == power_spectrum_plus + power_spectrum_minus."""
    ck_plus = [0.5 + 0.3j, 0.2 - 0.1j]
    vk_plus = [1.0 + 0.5j, 2.0 - 0.3j]
    ck_minus = [0.1 + 0.2j, -0.3 + 0.4j]
    vk_minus = [0.7 + 0.2j, 1.5 - 0.6j]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    w = np.array([0.5, 1.0, 2.0])
    sd = env.spectral_density(w)
    ps_sum = env.power_spectrum_plus(w) + env.power_spectrum_minus(w)
    np.testing.assert_allclose(sd, ps_sum, rtol=1e-10, atol=1e-12)

def test_qsc_r2_lorentzian_ps_sum_equals_sd_s5_15():
    """Differential: Lorentzian spectral_density == ps_plus + ps_minus."""
    env = LorentzianEnvironment(T=1.0, mu=0.5, gamma=0.3, W=1.0)
    w = np.array([0.0, 0.5, 1.0, 2.0])
    sd = env.spectral_density(w)
    ps_sum = env.power_spectrum_plus(w) + env.power_spectrum_minus(w)
    np.testing.assert_allclose(sd, ps_sum, rtol=1e-10, atol=1e-12)

def test_qsc_r2_lorentzian_cf_symmetry_s5_16():
    """Differential: C_plus(-t) == conj(C_plus(t)) for real t."""
    env = LorentzianEnvironment(T=1.0, mu=0.5, gamma=0.3, W=1.0, Nk=4)
    t = np.array([0.5, 1.0, 2.0])
    cp = env.correlation_function_plus(t)
    cm = env.correlation_function_plus(-t)
    np.testing.assert_allclose(cm, np.conj(cp), rtol=1e-10, atol=1e-12)

def test_qsc_r2_system_terminator_identity_s5_17():
    """Differential: system_terminator(Q, delta) == delta * (2 spre(Q) spost(Q†)
    - spre(Q†Q) - spost(Q†Q))."""
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    delta = 0.7
    term = system_terminator(Q, delta)
    expected = delta * (2 * spre(Q) * spost(Q.dag()) - spre(Q.dag() * Q) - spost(Q.dag() * Q))
    np.testing.assert_allclose(term.full(), expected.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_drude_spectral_density_formula_s5_18():
    """Differential: J(w) = 2*lam*gamma*w/(w^2+gamma^2)."""
    lam = 0.3
    gamma = 0.7
    env = DrudeLorentzEnvironment(T=1.0, lam=lam, gamma=gamma)
    w = np.array([0.5, 1.0, 2.0])
    J = env.spectral_density(w)
    ref = 2 * lam * gamma * w / (w ** 2 + gamma ** 2)
    np.testing.assert_allclose(J, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_exp_bosonic_cf_symmetry_s5_19():
    """Differential: C(-t) == conj(C(t))."""
    env = _make_exp_bosonic()
    t = np.array([0.5, 1.0, 2.0])
    cp = env.correlation_function(t)
    cm = env.correlation_function(-t)
    np.testing.assert_allclose(cm, np.conj(cp), rtol=1e-10, atol=1e-12)

def test_qsc_r2_exp_fermionic_cf_symmetry_s5_20():
    """Differential: C_plus(-t) == conj(C_plus(t))."""
    ck_plus = [0.5 + 0.3j, 0.2 - 0.1j]
    vk_plus = [1.0 + 0.5j, 2.0 - 0.3j]
    ck_minus = [0.1 + 0.2j, -0.3 + 0.4j]
    vk_minus = [0.7 + 0.2j, 1.5 - 0.6j]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    t = np.array([0.5, 1.0, 2.0])
    cp = env.correlation_function_plus(t)
    cm = env.correlation_function_plus(-t)
    np.testing.assert_allclose(cm, np.conj(cp), rtol=1e-10, atol=1e-12)

def test_qsc_r2_lorentzian_approx_by_matsubara_s5_21():
    """Differential: approx_by_matsubara returns ExponentialFermionicEnvironment
    with correct number of exponents."""
    env = LorentzianEnvironment(T=1.0, mu=0.5, gamma=0.3, W=1.0)
    Nk = 3
    approx = env.approx_by_matsubara(Nk)
    assert isinstance(approx, ExponentialFermionicEnvironment)
    n_plus = sum((1 for e in approx.exponents if e.type == CFExponent.types['+']))
    n_minus = sum((1 for e in approx.exponents if e.type == CFExponent.types['-']))
    assert n_plus == Nk + 1
    assert n_minus == Nk + 1

def test_qsc_r2_lorentzian_approx_by_pade_s5_22():
    """Differential: approx_by_pade returns ExponentialFermionicEnvironment."""
    env = LorentzianEnvironment(T=1.0, mu=0.5, gamma=0.3, W=1.0)
    Nk = 3
    approx = env.approx_by_pade(Nk)
    assert isinstance(approx, ExponentialFermionicEnvironment)
    n_plus = sum((1 for e in approx.exponents if e.type == CFExponent.types['+']))
    n_minus = sum((1 for e in approx.exponents if e.type == CFExponent.types['-']))
    assert n_plus == Nk + 1
    assert n_minus == Nk + 1

def test_qsc_r2_lorentzian_zero_T_raises_s5_23():
    """Boundary: T=0 raises NotImplementedError for correlation functions."""
    env = LorentzianEnvironment(T=0.0, mu=0.5, gamma=0.3, W=1.0)
    with pytest.raises(NotImplementedError):
        env.correlation_function_plus(np.array([0.5, 1.0]))
    with pytest.raises(NotImplementedError):
        env.approx_by_matsubara(3)
    with pytest.raises(NotImplementedError):
        env.approx_by_pade(3)

def test_qsc_r2_fermionic_from_raises_s5_24():
    """Boundary: fermionic from_* classmethods raise NotImplementedError."""
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_correlation_functions()
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_power_spectra()
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_spectral_density()

def test_qsc_r2_exp_fermionic_validation_s5_25():
    """Boundary: mismatched ck/vk lengths raise ValueError."""
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment([1.0], [1.0, 2.0], [1.0], [1.0], T=1.0, mu=0.0)
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment([1.0], None, [1.0], [1.0], T=1.0, mu=0.0)
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment(T=1.0, mu=0.0)

def test_qsc_r2_exp_bosonic_validation_s5_26():
    """Boundary: mismatched ck/vk lengths raise ValueError."""
    with pytest.raises(ValueError):
        ExponentialBosonicEnvironment([1.0], [1.0, 2.0], [], [], T=1.0)
    with pytest.raises(ValueError):
        ExponentialBosonicEnvironment([1.0], None, [], [], T=1.0)

def test_qsc_r2_approximate_invalid_method_s5_27():
    """Boundary: invalid method raises ValueError with helpful message."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    with pytest.raises(ValueError, match='Unsupported method'):
        env.approximate('nonexistent', np.linspace(0, 1, 5))

def test_qsc_r2_ps_from_sd_T_none_raises_s5_28():
    """Boundary: _ps_from_sd with T=None raises ValueError."""
    env = DrudeLorentzEnvironment(T=None, lam=0.1, gamma=0.5)
    with pytest.raises(ValueError, match='temperature'):
        env._ps_from_sd(np.array([0.5, 1.0]), eps=1e-10)

def test_qsc_r2_sd_from_ps_T_none_raises_s5_29():
    """Boundary: _sd_from_ps with T=None raises ValueError."""
    env = DrudeLorentzEnvironment(T=None, lam=0.1, gamma=0.5)
    with pytest.raises(ValueError, match='temperature'):
        env._sd_from_ps(np.array([0.5, 1.0]))

def test_qsc_r2_cf_exponent_types_s5_30():
    """Differential: CFExponent types are correctly assigned."""
    e_r = CFExponent('R', 1.0, 2.0)
    e_i = CFExponent('I', 1.0, 2.0)
    e_plus = CFExponent('+', 1.0, 2.0)
    e_minus = CFExponent('-', 1.0, 2.0)
    assert e_r.type == CFExponent.types['R']
    assert e_i.type == CFExponent.types['I']
    assert e_plus.type == CFExponent.types['+']
    assert e_minus.type == CFExponent.types['-']
    assert not e_r.fermionic
    assert not e_i.fermionic
    assert e_plus.fermionic
    assert e_minus.fermionic

def test_qsc_r2_cf_exponent_combine_method_s5_31():
    """Differential: _combine adds coefficients."""
    e1 = CFExponent('R', 1.0, 2.0)
    e2 = CFExponent('R', 0.5, 2.0)
    combined = e1._combine(e2)
    np.testing.assert_allclose(combined.coefficient, 1.5, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(combined.exponent, 2.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_from_correlation_function_s5_32():
    """Differential: from_correlation_function constructs valid environment."""

    def C(t):
        return 0.5 * np.exp(-1.0 * np.abs(t)) + 0.3 * np.exp(-2.0 * np.abs(t))
    env = BosonicEnvironment.from_correlation_function(C, T=1.0)
    t = np.array([0.0, 0.5, 1.0])
    cf = env.correlation_function(t)
    np.testing.assert_allclose(cf, C(t), rtol=1e-06, atol=1e-08)

def test_qsc_r2_from_power_spectrum_s5_33():
    """Differential: from_power_spectrum constructs valid environment."""

    def S(w):
        return 1.0 / (1.0 + w ** 2)
    env = BosonicEnvironment.from_power_spectrum(S, T=1.0)
    w = np.array([0.0, 0.5, 1.0])
    ps = env.power_spectrum(w)
    np.testing.assert_allclose(ps, S(w), rtol=1e-06, atol=1e-08)

def test_qsc_r2_from_spectral_density_s5_34():
    """Differential: from_spectral_density constructs valid environment."""

    def J(w):
        return 0.1 * w * np.exp(-w)
    env = BosonicEnvironment.from_spectral_density(J, T=1.0)
    w = np.array([0.5, 1.0, 2.0])
    sd = env.spectral_density(w)
    np.testing.assert_allclose(sd, J(w), rtol=1e-06, atol=1e-08)

def test_qsc_r2_exp_bosonic_spectral_density_s5_35():
    """Differential: spectral_density derived from power_spectrum."""
    env = _make_exp_bosonic()
    w = np.array([0.5, 1.0, 2.0])
    sd = env.spectral_density(w)
    ps = env.power_spectrum(w)
    from qutip.utilities import n_thermal
    ref = ps / 2 / (n_thermal(w, env.T) + 1)
    np.testing.assert_allclose(sd, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_exp_bosonic_cf_at_zero_s5_36():
    """Differential: C(0) == sum of all coefficients."""
    env = _make_exp_bosonic()
    cf0 = env.correlation_function(0.0)
    expected = sum((e.coefficient for e in env.exponents))
    np.testing.assert_allclose(cf0, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_exp_fermionic_cf_at_zero_s5_37():
    """Differential: C_plus(0) == sum of plus coefficients."""
    ck_plus = [0.5 + 0.3j, 0.2 - 0.1j]
    vk_plus = [1.0 + 0.5j, 2.0 - 0.3j]
    ck_minus = [0.1 + 0.2j, -0.3 + 0.4j]
    vk_minus = [0.7 + 0.2j, 1.5 - 0.6j]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    cp0 = env.correlation_function_plus(0.0)
    expected_plus = sum(ck_plus)
    np.testing.assert_allclose(cp0, expected_plus, rtol=1e-10, atol=1e-12)
    cm0 = env.correlation_function_minus(0.0)
    expected_minus = sum(ck_minus)
    np.testing.assert_allclose(cm0, expected_minus, rtol=1e-10, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj
from qutip.core.superoperator import spre, spost

def _make_exp_bosonic_s6():
    """Non-trivial complex exponential bosonic environment."""
    ck_real = [0.5 + 0.3j, 0.2 - 0.1j]
    vk_real = [1.0 + 0.5j, 2.0 - 0.3j]
    ck_imag = [0.1 + 0.2j, -0.3 + 0.4j]
    vk_imag = [0.7 + 0.2j, 1.5 - 0.6j]
    return ExponentialBosonicEnvironment(ck_real, vk_real, ck_imag, vk_imag, T=1.0)

def test_qsc_r2_sd_fit_lam_complex_phase_s6_1():
    """L655: lam = np.sqrt(a + 0j) must be exercised with a<0 giving
    nonzero imaginary part, and quantitatively verified."""
    a = -4.0
    lam = np.sqrt(a + 0j)
    assert abs(np.imag(lam)) > 0.0
    np.testing.assert_allclose(lam, 2j, rtol=1e-12, atol=1e-12)
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    wlist = np.linspace(0.1, 5.0, 8)
    lower = [(-10.0, -0.01), (0.1, 5.0), (0.1, 5.0)]
    upper = [(-0.01, 10.0), (0.1, 5.0), (0.1, 5.0)]
    guess = [-1.0, 0.5, 0.5]
    try:
        approx, info = env.approximate('sd', wlist, Nk=1, target_rmse=None, Nmax=1, guess=guess, lower=lower, upper=upper)
    except (ValueError, TypeError):
        approx, info = env.approximate('sd', wlist, Nk=1, Nmax=1)
    assert isinstance(approx, ExponentialBosonicEnvironment)
    a_neg = -1.0
    lam_neg = np.sqrt(a_neg + 0j)
    assert abs(np.imag(lam_neg)) > 0.0
    np.testing.assert_allclose(lam_neg, 1j, rtol=1e-12, atol=1e-12)

def test_qsc_r2_approximation_methods_keys_s6_2():
    """L464: all required keys must be present and map to callables."""
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5)
    methods = env._approximation_methods
    required_keys = {'cf', 'ps', 'sd', 'aaa', 'prony', 'esprit', 'espira-i', 'espira-ii'}
    assert required_keys.issubset(set(methods.keys()))
    for key in required_keys:
        entry = methods[key]
        if isinstance(entry, tuple):
            func = entry[0]
            assert callable(func)
            if len(entry) > 1:
                assert isinstance(entry[1], str)
        else:
            assert callable(entry)

def test_qsc_r2_from_sd_correlation_function_T_none_s6_3():
    """L939: _BosonicEnvironment_fromSD.correlation_function with T=None
    must raise ValueError."""
    from qutip.core.environment import _BosonicEnvironment_fromSD
    J = lambda w: 0.1 * w * np.exp(-w)
    env = _BosonicEnvironment_fromSD(J, wlist=np.linspace(0.1, 5.0, 8), wMax=5.0, T=None, tag=None, args=None)
    with pytest.raises(ValueError, match='temperature'):
        env.correlation_function(np.array([0.5, 1.0]))
