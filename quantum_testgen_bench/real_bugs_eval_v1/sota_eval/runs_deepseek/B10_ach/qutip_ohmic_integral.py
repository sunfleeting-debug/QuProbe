# === Segment 0 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator
from qutip.core.qobj import Qobj

def _make_drude(T=1.0, lam=0.1, gamma=0.5):
    return DrudeLorentzEnvironment(T=T, lam=lam, gamma=gamma)

def _make_underdamped(T=1.0, lam=0.1, gamma=0.5, w0=1.0):
    return UnderDampedEnvironment(T=T, lam=lam, gamma=gamma, w0=w0)

def _make_ohmic(T=1.0, alpha=0.1, wc=5.0, s=1.0):
    return OhmicEnvironment(T=T, alpha=alpha, wc=wc, s=s)

def _make_lorentzian(T=1.0, mu=0.0, gamma=0.1, W=1.0):
    return LorentzianEnvironment(T=T, mu=mu, gamma=gamma, W=W)

def _make_exp_bosonic(ck_real, vk_real, ck_imag=None, vk_imag=None, T=1.0):
    if ck_imag is None:
        ck_imag = []
    if vk_imag is None:
        vk_imag = []
    return ExponentialBosonicEnvironment(ck_real=ck_real, vk_real=vk_real, ck_imag=ck_imag, vk_imag=vk_imag, T=T)

def test_bosonic_environment_is_abstract_s0_1_s0_1():
    with pytest.raises(TypeError):
        BosonicEnvironment()

def test_bosonic_environment_from_correlation_function_callable_s0_2_s0_2():

    def C(t):
        return np.exp(-np.abs(t))
    env = BosonicEnvironment.from_correlation_function(C, T=1.0, tag='cf')
    assert env.T == 1.0
    assert env.tag == 'cf'
    assert np.isclose(env.correlation_function(0.0), 1.0)

def test_bosonic_environment_from_correlation_function_array_s0_3_s0_3():
    tlist = np.linspace(0, 5, 50)
    C = np.exp(-tlist)
    env = BosonicEnvironment.from_correlation_function(C, tlist=tlist, T=1.0)
    assert np.isclose(env.correlation_function(0.0), 1.0, atol=0.01)

def test_bosonic_environment_from_power_spectrum_callable_s0_4_s0_4():

    def S(w):
        return 1.0 / (1.0 + w ** 2)
    env = BosonicEnvironment.from_power_spectrum(S, T=1.0)
    assert np.isclose(env.power_spectrum(0.0), 1.0)

def test_bosonic_environment_from_spectral_density_callable_s0_5_s0_5():

    def J(w):
        return w * np.exp(-w)
    env = BosonicEnvironment.from_spectral_density(J, T=1.0)
    assert np.isclose(env.spectral_density(1.0), np.exp(-1.0))

def test_bosonic_environment_from_spectral_density_array_s0_6_s0_6():
    wlist = np.linspace(0, 5, 50)
    J = wlist * np.exp(-wlist)
    env = BosonicEnvironment.from_spectral_density(J, wlist=wlist, T=1.0)
    assert np.isclose(env.spectral_density(1.0), np.exp(-1.0), atol=0.01)

def test_bosonic_environment_from_spectral_density_array_missing_wlist_s0_7_s0_7():
    J = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        BosonicEnvironment.from_spectral_density(J, T=1.0)

def test_drude_lorentz_spectral_density_s0_8_s0_8():
    env = _make_drude(T=1.0, lam=0.1, gamma=0.5)
    w = np.array([0.0, 0.5, 1.0])
    J = env.spectral_density(w)
    expected = 2 * 0.1 * 0.5 * w / (w ** 2 + 0.5 ** 2)
    assert np.allclose(J, expected)

def test_drude_lorentz_spectral_density_scalar_s0_9_s0_9():
    env = _make_drude()
    val = env.spectral_density(1.0)
    assert np.isscalar(val) or np.ndim(val) == 0

def test_drude_lorentz_correlation_function_scalar_s0_10_s0_10():
    env = _make_drude()
    val = env.correlation_function(0.0)
    assert np.iscomplexobj(val) or np.isrealobj(val)

def test_drude_lorentz_correlation_function_array_s0_11_s0_11():
    env = _make_drude()
    t = np.linspace(0, 2, 10)
    C = env.correlation_function(t)
    assert C.shape == t.shape

def test_drude_lorentz_power_spectrum_s0_12_s0_12():
    env = _make_drude()
    w = np.linspace(-2, 2, 20)
    S = env.power_spectrum(w)
    assert S.shape == w.shape

def test_drude_lorentz_requires_temperature_for_ps_s0_13_s0_13():
    env = DrudeLorentzEnvironment(T=None, lam=0.1, gamma=0.5)
    with pytest.raises(ValueError):
        env.power_spectrum(1.0)

def test_drude_lorentz_zero_temperature_ps_s0_14_s0_14():
    env = DrudeLorentzEnvironment(T=0, lam=0.1, gamma=0.5)
    w = np.array([-1.0, 0.0, 1.0])
    S = env.power_spectrum(w)
    assert np.allclose(S[w < 0], 0.0)

def test_drude_lorentz_approximate_matsubara_s0_15_s0_15():
    env = _make_drude()
    approx = env.approximate('matsubara', Nk=2)
    assert isinstance(approx, ExponentialBosonicEnvironment)

def test_drude_lorentz_approximate_pade_s0_16_s0_16():
    env = _make_drude()
    approx = env.approximate('pade', Nk=2)
    assert isinstance(approx, ExponentialBosonicEnvironment)

def test_underdamped_spectral_density_s0_17_s0_17():
    env = _make_underdamped(T=1.0, lam=0.1, gamma=0.5, w0=1.0)
    w = np.array([0.0, 0.5, 1.0, 2.0])
    J = env.spectral_density(w)
    assert J.shape == w.shape
    assert np.all(J >= 0)

def test_underdamped_correlation_function_s0_18_s0_18():
    env = _make_underdamped()
    t = np.linspace(0, 2, 10)
    C = env.correlation_function(t)
    assert C.shape == t.shape

def test_underdamped_power_spectrum_s0_19_s0_19():
    env = _make_underdamped()
    w = np.linspace(-2, 2, 20)
    S = env.power_spectrum(w)
    assert S.shape == w.shape

def test_underdamped_approximate_matsubara_s0_20_s0_20():
    env = _make_underdamped()
    approx = env.approximate('matsubara', Nk=2)
    assert isinstance(approx, ExponentialBosonicEnvironment)

def test_ohmic_spectral_density_s0_21_s0_21():
    env = _make_ohmic(T=1.0, alpha=0.1, wc=5.0, s=1.0)
    w = np.array([0.0, 1.0, 2.0])
    J = env.spectral_density(w)
    assert J.shape == w.shape
    assert np.all(J >= 0)

def test_ohmic_correlation_function_s0_22_s0_22():
    env = _make_ohmic()
    t = np.linspace(0, 2, 10)
    C = env.correlation_function(t)
    assert C.shape == t.shape

def test_ohmic_power_spectrum_s0_23_s0_23():
    env = _make_ohmic()
    w = np.linspace(-2, 2, 20)
    S = env.power_spectrum(w)
    assert S.shape == w.shape

def test_exponential_bosonic_environment_construction_s0_24_s0_24():
    env = _make_exp_bosonic([1.0, 0.5], [1.0, 2.0], T=1.0)
    assert len(env.exponents) == 2

def test_exponential_bosonic_environment_correlation_function_s0_25_s0_25():
    env = _make_exp_bosonic([1.0], [1.0], T=1.0)
    t = np.array([0.0, 1.0, 2.0])
    C = env.correlation_function(t)
    expected = np.exp(-t)
    assert np.allclose(C, expected)

def test_exponential_bosonic_environment_power_spectrum_s0_26_s0_26():
    env = _make_exp_bosonic([1.0], [1.0], T=1.0)
    w = np.array([0.0, 1.0])
    S = env.power_spectrum(w)
    expected = 2 * np.real(1.0 / (1.0 - 1j * w))
    assert np.allclose(S, expected)

def test_exponential_bosonic_environment_spectral_density_s0_27_s0_27():
    env = _make_exp_bosonic([1.0], [1.0], T=1.0)
    w = np.array([0.5, 1.0])
    J = env.spectral_density(w)
    assert J.shape == w.shape

def test_exponential_bosonic_environment_requires_exponents_s0_28_s0_28():
    with pytest.raises(ValueError):
        ExponentialBosonicEnvironment()

def test_cf_exponent_fermionic_plus_s0_29_s0_29():
    exp = CFExponent('+', 1.0, 2.0)
    assert exp.fermionic is True
    assert exp.type == CFExponent.types['+']

def test_cf_exponent_fermionic_minus_s0_30_s0_30():
    exp = CFExponent('-', 1.0, 2.0)
    assert exp.fermionic is True
    assert exp.type == CFExponent.types['-']

def test_fermionic_environment_is_abstract_s0_31_s0_31():
    with pytest.raises(TypeError):
        FermionicEnvironment()

def test_fermionic_environment_from_correlation_functions_not_implemented_s0_32_s0_32():
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_correlation_functions()

def test_fermionic_environment_from_power_spectra_not_implemented_s0_33_s0_33():
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_power_spectra()

def test_fermionic_environment_from_spectral_density_not_implemented_s0_34_s0_34():
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_spectral_density()

def test_lorentzian_spectral_density_s0_35_s0_35():
    env = _make_lorentzian(T=1.0, mu=0.0, gamma=0.1, W=1.0)
    w = np.array([0.0, 1.0, 2.0])
    J = env.spectral_density(w)
    expected = 0.1 * 1.0 ** 2 / ((w - 0.0) ** 2 + 1.0 ** 2)
    assert np.allclose(J, expected)

def test_lorentzian_power_spectrum_plus_s0_36_s0_36():
    env = _make_lorentzian(T=1.0, mu=0.0, gamma=0.1, W=1.0)
    w = np.array([0.0, 1.0])
    S = env.power_spectrum_plus(w)
    expected = env.spectral_density(w) / (np.exp((w - 0.0) / 1.0) + 1)
    assert np.allclose(S, expected)

def test_lorentzian_power_spectrum_minus_s0_37_s0_37():
    env = _make_lorentzian(T=1.0, mu=0.0, gamma=0.1, W=1.0)
    w = np.array([0.0, 1.0])
    S = env.power_spectrum_minus(w)
    expected = env.spectral_density(w) / (np.exp((0.0 - w) / 1.0) + 1)
    assert np.allclose(S, expected)

def test_lorentzian_zero_temperature_correlation_not_implemented_s0_38_s0_38():
    env = _make_lorentzian(T=0, mu=0.0, gamma=0.1, W=1.0)
    with pytest.raises(NotImplementedError):
        env.correlation_function_plus(1.0)

def test_lorentzian_approx_by_matsubara_s0_39_s0_39():
    env = _make_lorentzian(T=1.0, mu=0.0, gamma=0.1, W=1.0)
    approx = env.approx_by_matsubara(Nk=2)
    assert isinstance(approx, ExponentialFermionicEnvironment)

def test_lorentzian_approx_by_pade_s0_40_s0_40():
    env = _make_lorentzian(T=1.0, mu=0.0, gamma=0.1, W=1.0)
    approx = env.approx_by_pade(Nk=2)
    assert isinstance(approx, ExponentialFermionicEnvironment)

def test_exponential_fermionic_environment_construction_s0_41_s0_41():
    ck_plus = [1.0]
    vk_plus = [1.0]
    ck_minus = [0.5]
    vk_minus = [2.0]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    assert len(env.exponents) == 2

def test_exponential_fermionic_environment_requires_exponents_s0_42_s0_42():
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment()

def test_exponential_fermionic_environment_partial_lists_s0_43_s0_43():
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[1.0])

def test_exponential_fermionic_environment_mismatched_lengths_s0_44_s0_44():
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment(ck_plus=[1.0, 2.0], vk_plus=[1.0], ck_minus=[1.0], vk_minus=[1.0])

def test_exponential_fermionic_environment_correlation_function_plus_s0_45_s0_45():
    ck_plus = [1.0]
    vk_plus = [1.0]
    ck_minus = [0.5]
    vk_minus = [2.0]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    t = np.array([0.0, 1.0, 2.0])
    C = env.correlation_function_plus(t)
    expected = np.exp(-t)
    assert np.allclose(C, expected)

def test_exponential_fermionic_environment_correlation_function_minus_s0_46_s0_46():
    ck_plus = [1.0]
    vk_plus = [1.0]
    ck_minus = [0.5]
    vk_minus = [2.0]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    t = np.array([0.0, 1.0, 2.0])
    C = env.correlation_function_minus(t)
    expected = 0.5 * np.exp(-2.0 * t)
    assert np.allclose(C, expected)

def test_exponential_fermionic_environment_power_spectrum_plus_s0_47_s0_47():
    ck_plus = [1.0]
    vk_plus = [1.0]
    ck_minus = [0.5]
    vk_minus = [2.0]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    w = np.array([0.0, 1.0])
    S = env.power_spectrum_plus(w)
    expected = 2 * np.real(1.0 / (1.0 + 1j * w))
    assert np.allclose(S, expected)

def test_exponential_fermionic_environment_power_spectrum_minus_s0_48_s0_48():
    ck_plus = [1.0]
    vk_plus = [1.0]
    ck_minus = [0.5]
    vk_minus = [2.0]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    w = np.array([0.0, 1.0])
    S = env.power_spectrum_minus(w)
    expected = 2 * np.real(0.5 / (2.0 - 1j * w))
    assert np.allclose(S, expected)

def test_exponential_fermionic_environment_spectral_density_s0_49_s0_49():
    ck_plus = [1.0]
    vk_plus = [1.0]
    ck_minus = [0.5]
    vk_minus = [2.0]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=1.0, mu=0.0)
    w = np.array([0.0, 1.0])
    J = env.spectral_density(w)
    expected = env.power_spectrum_plus(w) + env.power_spectrum_minus(w)
    assert np.allclose(J, expected)

def test_system_terminator_returns_qobj_s0_50_s0_50():
    Q = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    term = system_terminator(Q, 0.1)
    assert isinstance(term, Qobj)

def test_system_terminator_scales_with_delta_s0_51_s0_51():
    Q = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    t1 = system_terminator(Q, 0.1)
    t2 = system_terminator(Q, 0.2)
    assert np.allclose(t2.full(), 2 * t1.full())

def test_system_terminator_zero_delta_s0_52_s0_52():
    Q = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    term = system_terminator(Q, 0.0)
    assert np.allclose(term.full(), 0.0)
import numpy as np
import pytest
from qutip.core import environment as env_mod
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment, UnderDampedEnvironment, OhmicEnvironment, ExponentialBosonicEnvironment, FermionicEnvironment, LorentzianEnvironment, ExponentialFermionicEnvironment, CFExponent, system_terminator, _real_interpolation, _complex_interpolation, _fit_summary, _cf_fit_summary, _default_guess_cfreal, _default_guess_cfimag, _default_guess_sd, _default_guess_ps
from qutip.core.qobj import Qobj

def _make_drude_s1(T=1.0, lam=0.1, gamma=0.5, Nk=0, tag=None):
    return DrudeLorentzEnvironment(T=T, lam=lam, gamma=gamma, Nk=Nk, tag=tag)

def _make_ohmic_s1(T=1.0, alpha=0.1, wc=5.0):
    return OhmicEnvironment(T=T, alpha=alpha, wc=wc)

def _make_underdamped_s1(T=1.0, lam=0.1, gamma=0.5, w0=1.0, Nk=0):
    return UnderDampedEnvironment(T=T, lam=lam, gamma=gamma, w0=w0, Nk=Nk)

def test_bosonic_environment_is_abstract_s1_1_s0_53():
    with pytest.raises(TypeError):
        BosonicEnvironment()

def test_bosonic_environment_init_defaults_s1_2_s0_54():

    class Dummy(BosonicEnvironment):

        def spectral_density(self, w):
            return np.zeros_like(np.asarray(w, dtype=float))

        def correlation_function(self, t, *, eps=1e-10):
            return np.zeros_like(np.asarray(t, dtype=float))

        def power_spectrum(self, w, *, eps=1e-10):
            return np.zeros_like(np.asarray(w, dtype=float))
    d = Dummy()
    assert d.T is None
    assert d.tag is None

def test_bosonic_environment_init_with_values_s1_3_s0_55():

    class Dummy(BosonicEnvironment):

        def spectral_density(self, w):
            return np.zeros_like(np.asarray(w, dtype=float))

        def correlation_function(self, t, *, eps=1e-10):
            return np.zeros_like(np.asarray(t, dtype=float))

        def power_spectrum(self, w, *, eps=1e-10):
            return np.zeros_like(np.asarray(w, dtype=float))
    d = Dummy(T=2.5, tag='mytag')
    assert d.T == 2.5
    assert d.tag == 'mytag'

def test_ps_from_sd_requires_temperature_s1_4_s0_56():
    env = _make_drude_s1(T=None)
    with pytest.raises(ValueError, match='temperature must be specified'):
        env._ps_from_sd(1.0, eps=1e-10)

def test_sd_from_ps_requires_temperature_s1_5_s0_57():
    env = _make_drude_s1(T=None)
    with pytest.raises(ValueError, match='temperature must be specified'):
        env._sd_from_ps(1.0)

def test_ps_from_sd_zero_temperature_heaviside_s1_6_s0_58():
    env = _make_drude_s1(T=0)
    w = np.array([-1.0, 0.0, 1.0])
    S = env._ps_from_sd(w, eps=1e-10)
    assert S[0] == 0.0
    assert S[2] > 0.0

def test_ps_from_sd_scalar_returns_scalar_s1_7_s0_59():
    env = _make_drude_s1(T=1.0)
    S = env._ps_from_sd(1.0, eps=1e-10)
    assert np.ndim(S) == 0

def test_ps_from_sd_with_derivative_at_zero_s1_8_s0_60():
    env = _make_drude_s1(T=1.0)
    S = env._ps_from_sd(0.0, eps=1e-10, derivative=0.5)
    assert np.isclose(S, 2 * 1.0 * 0.5)

def test_sd_from_ps_scalar_returns_scalar_s1_9_s0_61():
    env = _make_drude_s1(T=1.0)
    J = env._sd_from_ps(1.0)
    assert np.ndim(J) == 0

def test_sd_from_ps_negative_frequencies_zero_s1_10_s0_62():
    env = _make_drude_s1(T=1.0)
    w = np.array([-2.0, -1.0, 0.0])
    J = env._sd_from_ps(w)
    assert np.all(J == 0.0)

def test_ps_from_cf_empty_array_s1_11_s0_63():
    env = _make_drude_s1(T=1.0)
    result = env._ps_from_cf(np.array([]), tMax=1.0)
    assert isinstance(result, np.ndarray)
    assert result.size == 0

def test_cf_from_ps_empty_array_s1_12_s0_64():
    env = _make_drude_s1(T=1.0)
    result = env._cf_from_ps(np.array([]), wMax=1.0)
    assert isinstance(result, np.ndarray)
    assert result.size == 0

def test_approximate_unsupported_method_raises_s1_13_s0_65():
    env = _make_drude_s1(T=1.0)
    with pytest.raises(ValueError, match='Unsupported method'):
        env.approximate('not-a-method', np.linspace(0, 1, 10))

def test_approximate_method_case_insensitive_dispatch_s1_14_s0_66():
    env = _make_drude_s1(T=1.0)
    approx, info = env.approximate('CF', np.linspace(0, 1, 5), target_rsme=0.1, Nr_max=1, Ni_max=1)
    assert isinstance(approx, ExponentialBosonicEnvironment)
    assert isinstance(info, dict)

def test_from_correlation_function_callable_s1_15_s0_67():

    def C(t):
        return np.exp(-np.abs(t))
    env = BosonicEnvironment.from_correlation_function(C, T=1.0)
    assert isinstance(env, BosonicEnvironment)
    assert env.T == 1.0

def test_from_correlation_function_array_without_tlist_raises_s1_16_s0_68():
    with pytest.raises(ValueError):
        BosonicEnvironment.from_correlation_function(np.array([1.0, 0.5, 0.2]), T=1.0)

def test_from_power_spectrum_array_without_wlist_raises_s1_17_s0_69():
    with pytest.raises(ValueError):
        BosonicEnvironment.from_power_spectrum(np.array([1.0, 0.5, 0.2]), T=1.0)

def test_from_spectral_density_array_without_wlist_raises_s1_18_s0_70():
    with pytest.raises(ValueError):
        BosonicEnvironment.from_spectral_density(np.array([1.0, 0.5, 0.2]), T=1.0)

def test_from_correlation_function_array_with_tlist_s1_19_s0_71():
    tlist = np.linspace(0, 5, 20)
    C = np.exp(-tlist)
    env = BosonicEnvironment.from_correlation_function(C, tlist=tlist, T=1.0)
    assert isinstance(env, BosonicEnvironment)

def test_from_power_spectrum_array_with_wlist_s1_20_s0_72():
    wlist = np.linspace(-5, 5, 20)
    S = np.exp(-np.abs(wlist))
    env = BosonicEnvironment.from_power_spectrum(S, wlist=wlist, T=1.0)
    assert isinstance(env, BosonicEnvironment)

def test_from_spectral_density_array_with_wlist_s1_21_s0_73():
    wlist = np.linspace(0, 5, 20)
    J = wlist * np.exp(-wlist)
    env = BosonicEnvironment.from_spectral_density(J, wlist=wlist, T=1.0)
    assert isinstance(env, BosonicEnvironment)

def test_real_interpolation_callable_s1_22_s0_74():
    f = _real_interpolation(lambda x: x ** 2, None, 'test')
    assert f(3.0) == 9.0

def test_real_interpolation_callable_with_args_s1_23_s0_75():
    f = _real_interpolation(lambda x, a: a * x, None, 'test', args={'a': 2})
    assert f(3.0) == 6.0

def test_real_interpolation_array_mismatched_length_raises_s1_24_s0_76():
    with pytest.raises(ValueError, match='same length'):
        _real_interpolation(np.array([1.0, 2.0]), np.array([1.0]), 'test')

def test_real_interpolation_array_none_xlist_raises_s1_25_s0_77():
    with pytest.raises(ValueError, match='same length'):
        _real_interpolation(np.array([1.0, 2.0]), None, 'test')

def test_complex_interpolation_callable_s1_26_s0_78():
    f = _complex_interpolation(lambda t: t + 1j * t, None, 'test')
    val = f(2.0)
    assert np.isclose(val, 2.0 + 2j)

def test_complex_interpolation_array_s1_27_s0_79():
    x = np.linspace(0, 1, 5)
    y = x + 1j * x
    f = _complex_interpolation(y, x, 'test')
    val = f(0.5)
    assert np.isclose(val, 0.5 + 0.5j)

def test_fit_summary_three_columns_s1_28_s0_80():
    params = [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]
    s = _fit_summary(1.0, 0.01, 2, 'the spectral density', params)
    assert 'Result of fitting' in s
    assert 'RMSE' in s

def test_fit_summary_four_columns_s1_29_s0_81():
    params = [(1.0, 2.0, 3.0, 4.0)]
    s = _fit_summary(1.0, 0.01, 1, 'the power spectrum', params, columns=['a', 'b', 'c', 'd'])
    assert 'Result of fitting' in s

def test_fit_summary_unsupported_columns_raises_s1_30_s0_82():
    params = [(1.0, 2.0)]
    with pytest.raises(ValueError, match='Unsupported number of columns'):
        _fit_summary(1.0, 0.01, 1, 'label', params, columns=['a', 'b'])

def test_cf_fit_summary_three_params_s1_31_s0_83():
    params_real = [(1.0, 2.0, 3.0)]
    params_imag = [(4.0, 5.0, 6.0)]
    s = _cf_fit_summary(params_real, params_imag, 0.1, 0.2, 1, 1, 0.01, 0.02, n=3)
    assert 'Correlation function fit' in s

def test_cf_fit_summary_four_params_s1_32_s0_84():
    params_real = [(1.0, 2.0, 3.0, 4.0)]
    params_imag = [(5.0, 6.0, 7.0, 8.0)]
    s = _cf_fit_summary(params_real, params_imag, 0.1, 0.2, 1, 1, 0.01, 0.02, n=4)
    assert 'Correlation function fit' in s

def test_default_guess_cfreal_constant_signal_s1_33_s0_85():
    tlist = np.linspace(0, 1, 10)
    clist = np.ones_like(tlist)
    guess, lower, upper = _default_guess_cfreal(tlist, clist, False)
    assert len(guess) == 3
    assert all((g == 0 for g in guess))

def test_default_guess_cfreal_constant_signal_full_ansatz_s1_34_s0_86():
    tlist = np.linspace(0, 1, 10)
    clist = np.ones_like(tlist)
    guess, lower, upper = _default_guess_cfreal(tlist, clist, True)
    assert len(guess) == 4

def test_default_guess_cfimag_constant_signal_s1_35_s0_87():
    clist = np.ones(10)
    guess, lower, upper = _default_guess_cfimag(clist, False)
    assert len(guess) == 3

def test_default_guess_cfimag_constant_signal_full_ansatz_s1_36_s0_88():
    clist = np.ones(10)
    guess, lower, upper = _default_guess_cfimag(clist, True)
    assert len(guess) == 4

def test_default_guess_sd_zero_signal_s1_37_s0_89():
    wlist = np.linspace(0, 5, 10)
    jlist = np.zeros_like(wlist)
    guess = _default_guess_sd(wlist, jlist)
    assert guess == [0] * 3

def test_default_guess_ps_zero_signal_s1_38_s0_90():
    wlist = np.linspace(-5, 5, 10)
    jlist = np.zeros_like(wlist)
    guess = _default_guess_ps(wlist, jlist)
    assert guess == [0] * 4

def test_drude_spectral_density_scalar_s1_39_s0_91():
    env = _make_drude_s1(T=1.0, lam=0.1, gamma=0.5)
    val = env.spectral_density(1.0)
    assert np.ndim(val) == 0

def test_drude_spectral_density_array_s1_40_s0_92():
    env = _make_drude_s1(T=1.0, lam=0.1, gamma=0.5)
    w = np.array([-1.0, 0.0, 1.0])
    val = env.spectral_density(w)
    assert val.shape == w.shape

def test_drude_spectral_density_negative_frequencies_zero_s1_41_s0_93():
    env = _make_drude_s1(T=1.0, lam=0.1, gamma=0.5)
    w = np.array([-2.0, -1.0, -0.5])
    assert np.allclose(env.spectral_density(w), 0.0)

def test_drude_spectral_density_positive_frequencies_positive_s1_42_s0_94():
    env = _make_drude_s1(T=1.0, lam=0.1, gamma=0.5)
    w = np.array([0.5, 1.0, 2.0])
    assert np.all(env.spectral_density(w) > 0)

def test_drude_correlation_function_scalar_s1_43_s0_95():
    env = _make_drude_s1(T=1.0, lam=0.1, gamma=0.5)
    val = env.correlation_function(0.5)
    assert np.ndim(val) == 0

def test_drude_correlation_function_array_s1_44_s0_96():
    env = _make_drude_s1(T=1.0, lam=0.1, gamma=0.5)
    t = np.array([0.0, 0.5, 1.0])
    val = env.correlation_function(t)
    assert val.shape == t.shape

def test_drude_power_spectrum_scalar_s1_45_s0_97():
    env = _make_drude_s1(T=1.0, lam=0.1, gamma=0.5)
    val = env.power_spectrum(1.0)
    assert np.ndim(val) == 0

def test_drude_power_spectrum_array_s1_46_s0_98():
    env = _make_drude_s1(T=1.0, lam=0.1, gamma=0.5)
    w = np.array([-1.0, 0.0, 1.0])
    val = env.power_spectrum(w)
    assert val.shape == w.shape

def test_drude_approximate_by_matsubara_s1_47_s0_99():
    env = _make_drude_s1(T=1.0, lam=0.1, gamma=0.5)
    approx = env.approximate('cf', np.linspace(0, 1, 5), target_rsme=0.1, Nr_max=1, Ni_max=1)
    assert isinstance(approx, tuple)
    assert isinstance(approx[0], ExponentialBosonicEnvironment)

def test_exponential_bosonic_environment_no_args_raises_s1_48_s0_100():
    with pytest.raises(ValueError):
        ExponentialBosonicEnvironment()

def test_exponential_bosonic_environment_partial_lists_raises_s1_49_s0_101():
    with pytest.raises(ValueError):
        ExponentialBosonicEnvironment(ck_real=[1.0], vk_real=None, ck_imag=[1.0], vk_imag=[1.0])

def test_exponential_bosonic_environment_mismatched_lengths_raises_s1_50_s0_102():
    with pytest.raises(ValueError):
        ExponentialBosonicEnvironment(ck_real=[1.0, 2.0], vk_real=[1.0], ck_imag=[1.0], vk_imag=[1.0])

def test_exponential_bosonic_environment_from_lists_s1_51_s0_103():
    env = ExponentialBosonicEnvironment(ck_real=[1.0], vk_real=[2.0], ck_imag=[0.5], vk_imag=[3.0], T=1.0)
    assert isinstance(env, BosonicEnvironment)
    assert env.T == 1.0

def test_exponential_bosonic_environment_correlation_function_scalar_s1_52_s0_104():
    env = ExponentialBosonicEnvironment(ck_real=[1.0], vk_real=[2.0], ck_imag=[0.5], vk_imag=[3.0], T=1.0)
    val = env.correlation_function(0.5)
    assert np.ndim(val) == 0

def test_exponential_bosonic_environment_power_spectrum_scalar_s1_53_s0_105():
    env = ExponentialBosonicEnvironment(ck_real=[1.0], vk_real=[2.0], ck_imag=[0.5], vk_imag=[3.0], T=1.0)
    val = env.power_spectrum(1.0)
    assert np.ndim(val) == 0

def test_fermionic_environment_is_abstract_s1_54_s0_106():
    with pytest.raises(TypeError):
        FermionicEnvironment()

def test_fermionic_from_correlation_functions_not_implemented_s1_55_s0_107():
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_correlation_functions()

def test_fermionic_from_power_spectra_not_implemented_s1_56_s0_108():
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_power_spectra()

def test_fermionic_from_spectral_density_not_implemented_s1_57_s0_109():
    with pytest.raises(NotImplementedError):
        FermionicEnvironment.from_spectral_density()

def test_lorentzian_spectral_density_scalar_s1_58_s0_110():
    env = LorentzianEnvironment(T=1.0, mu=0.0, gamma=0.1, W=1.0)
    val = env.spectral_density(1.0)
    assert np.ndim(val) == 0

def test_lorentzian_spectral_density_array_s1_59_s0_111():
    env = LorentzianEnvironment(T=1.0, mu=0.0, gamma=0.1, W=1.0)
    w = np.array([-1.0, 0.0, 1.0])
    val = env.spectral_density(w)
    assert val.shape == w.shape

def test_lorentzian_omega0_defaults_to_mu_s1_60_s0_112():
    env = LorentzianEnvironment(T=1.0, mu=0.5, gamma=0.1, W=1.0)
    assert env.omega0 == 0.5

def test_lorentzian_omega0_explicit_s1_61_s0_113():
    env = LorentzianEnvironment(T=1.0, mu=0.5, gamma=0.1, W=1.0, omega0=2.0)
    assert env.omega0 == 2.0

def test_lorentzian_correlation_function_plus_scalar_s1_62_s0_114():
    env = LorentzianEnvironment(T=1.0, mu=0.0, gamma=0.1, W=1.0, Nk=2)
    val = env.correlation_function_plus(0.5)
    assert np.ndim(val) == 0

def test_lorentzian_correlation_function_minus_scalar_s1_63_s0_115():
    env = LorentzianEnvironment(T=1.0, mu=0.0, gamma=0.1, W=1.0, Nk=2)
    val = env.correlation_function_minus(0.5)
    assert np.ndim(val) == 0

def test_lorentzian_correlation_function_zero_temperature_raises_s1_64_s0_116():
    env = LorentzianEnvironment(T=0, mu=0.0, gamma=0.1, W=1.0, Nk=2)
    with pytest.raises(NotImplementedError):
        env.correlation_function_plus(0.5)

def test_lorentzian_power_spectrum_plus_scalar_s1_65_s0_117():
    env = LorentzianEnvironment(T=1.0, mu=0.0, gamma=0.1, W=1.0)
    val = env.power_spectrum_plus(1.0)
    assert np.ndim(val) == 0

def test_lorentzian_power_spectrum_minus_scalar_s1_66_s0_118():
    env = LorentzianEnvironment(T=1.0, mu=0.0, gamma=0.1, W=1.0)
    val = env.power_spectrum_minus(1.0)
    assert np.ndim(val) == 0

def test_lorentzian_approx_by_matsubara_s1_67_s0_119():
    env = LorentzianEnvironment(T=1.0, mu=0.0, gamma=0.1, W=1.0, Nk=2)
    approx = env.approx_by_matsubara(2)
    assert isinstance(approx, ExponentialFermionicEnvironment)

def test_lorentzian_approx_by_matsubara_zero_temperature_raises_s1_68_s0_120():
    env = LorentzianEnvironment(T=0, mu=0.0, gamma=0.1, W=1.0, Nk=2)
    with pytest.raises(NotImplementedError):
        env.approx_by_matsubara(2)

def test_lorentzian_approx_by_pade_s1_69_s0_121():
    env = LorentzianEnvironment(T=1.0, mu=0.0, gamma=0.1, W=1.0, Nk=2)
    approx = env.approx_by_pade(2)
    assert isinstance(approx, ExponentialFermionicEnvironment)

def test_lorentzian_approx_by_pade_zero_temperature_raises_s1_70_s0_122():
    env = LorentzianEnvironment(T=0, mu=0.0, gamma=0.1, W=1.0, Nk=2)
    with pytest.raises(NotImplementedError):
        env.approx_by_pade(2)

def test_exponential_fermionic_environment_no_args_raises_s1_71_s0_123():
    with pytest.raises(ValueError):
        ExponentialFermionicEnvironment()

def test_exponential_fermionic_environment_partial_lists_raises_s1_72_s0_124():
    with pytest.raises(ValueError, match='all must be provided'):
        ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[2.0], ck_minus=None, vk_minus=None)

def test_exponential_fermionic_environment_mismatched_lengths_raises_s1_73_s0_125():
    with pytest.raises(ValueError, match='same length'):
        ExponentialFermionicEnvironment(ck_plus=[1.0, 2.0], vk_plus=[1.0], ck_minus=[1.0], vk_minus=[1.0])

def test_exponential_fermionic_environment_from_lists_s1_74_s0_126():
    env = ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[2.0], ck_minus=[0.5], vk_minus=[3.0], T=1.0)
    assert isinstance(env, FermionicEnvironment)
    assert env.T == 1.0

def test_exponential_fermionic_environment_from_exponents_s1_75_s0_127():
    exps = [CFExponent('+', 1.0, 2.0), CFExponent('-', 0.5, 3.0)]
    env = ExponentialFermionicEnvironment(exponents=exps, T=1.0)
    assert len(env.exponents) == 2

def test_exponential_fermionic_environment_correlation_function_plus_scalar_s1_76_s0_128():
    env = ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[2.0], ck_minus=[0.5], vk_minus=[3.0], T=1.0)
    val = env.correlation_function_plus(0.5)
    assert np.ndim(val) == 0

def test_exponential_fermionic_environment_correlation_function_minus_scalar_s1_77_s0_129():
    env = ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[2.0], ck_minus=[0.5], vk_minus=[3.0], T=1.0)
    val = env.correlation_function_minus(0.5)
    assert np.ndim(val) == 0

def test_exponential_fermionic_environment_power_spectrum_plus_scalar_s1_78_s0_130():
    env = ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[2.0], ck_minus=[0.5], vk_minus=[3.0], T=1.0)
    val = env.power_spectrum_plus(1.0)
    assert np.ndim(val) == 0

def test_exponential_fermionic_environment_power_spectrum_minus_scalar_s1_79_s0_131():
    env = ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[2.0], ck_minus=[0.5], vk_minus=[3.0], T=1.0)
    val = env.power_spectrum_minus(1.0)
    assert np.ndim(val) == 0

def test_exponential_fermionic_environment_spectral_density_scalar_s1_80_s0_132():
    env = ExponentialFermionicEnvironment(ck_plus=[1.0], vk_plus=[2.0], ck_minus=[0.5], vk_minus=[3.0], T=1.0)
    val = env.spectral_density(1.0)
    assert np.ndim(val) == 0

def test_system_terminator_returns_qobj_s1_81_s0_133():
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    term = system_terminator(Q, 0.1)
    assert isinstance(term, Qobj)

def test_system_terminator_zero_delta_s1_82_s0_134():
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    term = system_terminator(Q, 0.0)
    assert isinstance(term, Qobj)
    assert np.allclose(term.full(), 0.0)

# === Segment 1 ===
import numpy as np
import pytest
from qutip.core.environment import DrudeLorentzEnvironment

def test_drude_lorentz_correlation_function_negative_time_conjugation_s1_1():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5, Nk=2)
    t = np.array([-1.0, -0.5, 0.5, 1.0])
    result = env.correlation_function(t)
    neg = result[t < 0]
    pos = result[t > 0][::-1]
    assert np.allclose(neg, np.conj(pos))
    assert not np.allclose(neg, -np.conj(pos))
