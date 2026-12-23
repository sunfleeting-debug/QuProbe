# === Segment 0 ===
import pytest
from qutip.core.environment import CFExponent, ExponentialBosonicEnvironment

def test_init_raises_when_no_exponents_and_no_lists_s0_1():
    with pytest.raises(ValueError, match='Either the parameter `exponents`'):
        ExponentialBosonicEnvironment()

def test_init_raises_when_fermionic_exponent_passed_s0_2():
    fermionic = CFExponent('+', ck=1.0, vk=2.0)
    with pytest.raises(ValueError, match='Fermionic exponent'):
        ExponentialBosonicEnvironment(exponents=[fermionic])

def test_init_with_exponents_only_s0_3():
    exp = CFExponent('R', ck=1.0, vk=2.0)
    env = ExponentialBosonicEnvironment(exponents=[exp], T=0.5, tag='mytag')
    assert env.T == 0.5
    assert env.tag == 'mytag'
    assert len(env.exponents) == 1
    assert env.exponents[0].ck == 1.0
    assert env.exponents[0].vk == 2.0

def test_init_with_lists_only_s0_4():
    env = ExponentialBosonicEnvironment(ck_real=[1.0, 2.0], vk_real=[0.5, 1.5], ck_imag=[3.0], vk_imag=[2.5], tag='listtag')
    assert env.tag == 'listtag'
    assert len(env.exponents) == 3
    types = sorted((e.type.name for e in env.exponents))
    assert types == ['I', 'R', 'R']

def test_init_with_lists_and_exponents_combined_s0_5():
    exp = CFExponent('R', ck=1.0, vk=0.5)
    env = ExponentialBosonicEnvironment(ck_real=[2.0], vk_real=[0.5], ck_imag=[3.0], vk_imag=[2.5], exponents=[exp], combine=True)
    r_exps = [e for e in env.exponents if e.type.name == 'R']
    i_exps = [e for e in env.exponents if e.type.name == 'I']
    assert len(r_exps) == 1
    assert r_exps[0].ck == pytest.approx(3.0)
    assert len(i_exps) == 1
    assert i_exps[0].ck == pytest.approx(3.0)

def test_init_with_combine_false_s0_6():
    env = ExponentialBosonicEnvironment(ck_real=[1.0, 2.0], vk_real=[0.5, 0.5], ck_imag=[3.0], vk_imag=[2.5], combine=False)
    r_exps = [e for e in env.exponents if e.type.name == 'R']
    assert len(r_exps) == 2

def test_init_with_empty_exponents_list_s0_7():
    env = ExponentialBosonicEnvironment(exponents=[])
    assert env.exponents == []

def test_init_with_empty_lists_s0_8():
    env = ExponentialBosonicEnvironment(ck_real=[], vk_real=[], ck_imag=[], vk_imag=[])
    assert env.exponents == []

# === Segment 1 ===
import numpy as np
import pytest
from qutip.core.environment import OhmicEnvironment

def test_ohmic_correlation_function_finite_temperature_scalar_s1_1():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=1.0)
    result = env.correlation_function(0.5)
    assert np.isscalar(result) or np.ndim(result) == 0
    assert np.iscomplexobj(result)
    assert np.isfinite(result)

def test_ohmic_correlation_function_finite_temperature_array_s1_2():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=1.0)
    tlist = np.array([0.0, 0.5, 1.0])
    result = env.correlation_function(tlist)
    assert isinstance(result, np.ndarray)
    assert result.shape == tlist.shape
    assert np.iscomplexobj(result)
    assert np.all(np.isfinite(result))

def test_ohmic_correlation_function_zero_temperature_scalar_s1_3():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    result = env.correlation_function(0.5)
    assert np.isscalar(result) or np.ndim(result) == 0
    assert np.iscomplexobj(result)
    assert np.isfinite(result)

def test_ohmic_correlation_function_zero_temperature_array_s1_4():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    tlist = np.array([0.0, 0.5, 1.0])
    result = env.correlation_function(tlist)
    assert isinstance(result, np.ndarray)
    assert result.shape == tlist.shape
    assert np.iscomplexobj(result)
    assert np.all(np.isfinite(result))

def test_ohmic_correlation_function_zero_temperature_consistency_s1_5():
    env = OhmicEnvironment(T=0.0, alpha=0.5, wc=2.0, s=1.0)
    t = 0.3
    scalar = env.correlation_function(t)
    array = env.correlation_function(np.array([t]))
    assert np.allclose(scalar, array[0])

# === Segment 2 ===
import pytest
from qutip.core.environment import CFExponent, ExponentialFermionicEnvironment

def test_exponential_fermionic_environment_from_lists_s2_1():
    ck_plus = [0.5, 0.25]
    vk_plus = [1.0, 2.0]
    ck_minus = [0.75]
    vk_minus = [3.0]
    env = ExponentialFermionicEnvironment(ck_plus, vk_plus, ck_minus, vk_minus, T=0.5, mu=1.5, tag='test-env')
    assert env.T == 0.5
    assert env.mu == 1.5
    assert env.tag == 'test-env'
    assert len(env.exponents) == 3
    plus_exps = [e for e in env.exponents if e.type == CFExponent.types['+']]
    minus_exps = [e for e in env.exponents if e.type == CFExponent.types['-']]
    assert len(plus_exps) == 2
    assert len(minus_exps) == 1
    assert [e.ck for e in plus_exps] == ck_plus
    assert [e.vk for e in plus_exps] == vk_plus
    assert [e.ck for e in minus_exps] == ck_minus
    assert [e.vk for e in minus_exps] == vk_minus
    assert all((e.tag == 'test-env' for e in env.exponents))
    assert all((e.fermionic for e in env.exponents))

def test_exponential_fermionic_environment_from_exponents_s2_2():
    exps = [CFExponent('+', 0.5, 1.0, tag='t'), CFExponent('-', 0.25, 2.0, tag='t')]
    env = ExponentialFermionicEnvironment(exponents=exps, T=1.0, mu=0.0, tag='t')
    assert env.T == 1.0
    assert env.mu == 0.0
    assert env.tag == 't'
    assert env.exponents == exps
    assert len(env.exponents) == 2

def test_exponential_fermionic_environment_no_arguments_raises_s2_3():
    with pytest.raises(ValueError, match='Either the parameter `exponents`'):
        ExponentialFermionicEnvironment()

def test_exponential_fermionic_environment_bosonic_exponent_raises_s2_4():
    bosonic = CFExponent('R', 0.5, 1.0)
    assert not bosonic.fermionic
    with pytest.raises(ValueError, match='Bosonic exponent passed'):
        ExponentialFermionicEnvironment(exponents=[bosonic])

def test_exponential_fermionic_environment_partial_lists_raises_s2_5():
    with pytest.raises(ValueError, match='all must be provided'):
        ExponentialFermionicEnvironment(ck_plus=[0.5], vk_plus=[1.0])

def test_exponential_fermionic_environment_mismatched_lengths_raises_s2_6():
    with pytest.raises(ValueError, match='must be the same length'):
        ExponentialFermionicEnvironment(ck_plus=[0.5, 0.25], vk_plus=[1.0], ck_minus=[0.75], vk_minus=[3.0])

def test_exponential_fermionic_environment_empty_lists_s2_7():
    env = ExponentialFermionicEnvironment(ck_plus=[], vk_plus=[], ck_minus=[], vk_minus=[])
    assert env.exponents == []

# === Segment 3 ===
import numpy as np
import pytest
from qutip.core.environment import DrudeLorentzEnvironment

def test_drude_lorentz_correlation_function_zero_temperature_raises_s3_1():
    env = DrudeLorentzEnvironment(T=0, lam=0.1, gamma=0.5)
    with pytest.raises(ValueError, match='diverges at zero temperature'):
        env.correlation_function(1.0)

def test_drude_lorentz_correlation_function_scalar_positive_time_s3_2():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5, Nk=4)
    result = env.correlation_function(0.5)
    assert isinstance(result, complex)
    assert np.isfinite(result)
    result0 = env.correlation_function(0.0)
    assert isinstance(result0, complex)
    assert result0.imag == pytest.approx(-env.lam * env.gamma)
    assert result0.real > 0

def test_drude_lorentz_correlation_function_scalar_negative_time_conjugate_s3_3():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5, Nk=4)
    pos = env.correlation_function(0.7)
    neg = env.correlation_function(-0.7)
    assert isinstance(neg, complex)
    assert neg == pytest.approx(np.conj(pos))

def test_drude_lorentz_correlation_function_array_mixed_signs_s3_4():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5, Nk=4)
    t = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    result = env.correlation_function(t)
    assert isinstance(result, np.ndarray)
    assert result.shape == t.shape
    assert result.dtype == complex
    assert result[0] == pytest.approx(np.conj(result[4]))
    assert result[1] == pytest.approx(np.conj(result[3]))
    assert result[2].imag == pytest.approx(-env.lam * env.gamma)

def test_drude_lorentz_correlation_function_explicit_Nk_override_s3_5():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5, Nk=4)
    result_default = env.correlation_function(0.5)
    result_override = env.correlation_function(0.5, Nk=6)
    assert isinstance(result_override, complex)
    assert np.isfinite(result_override)
    assert result_default != result_override

def test_drude_lorentz_correlation_function_list_input_s3_6():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.1, gamma=0.5, Nk=4)
    result = env.correlation_function([0.1, 0.2, 0.3])
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)
    assert result.dtype == complex

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core.environment import BosonicEnvironment

class _DummyEnv(BosonicEnvironment):
    """Minimal concrete subclass used to exercise approximate()."""

    def spectral_density(self, w):
        return np.zeros_like(np.asarray(w, dtype=float))

    def correlation_function(self, t, *, eps=1e-10):
        return np.zeros_like(np.asarray(t, dtype=float))

    def power_spectrum(self, w, *, eps=1e-10):
        return np.zeros_like(np.asarray(w, dtype=float))

def test_approximate_unsupported_method_raises_value_error_s4_1():
    env = _DummyEnv(T=1.0, tag='dummy')
    with pytest.raises(ValueError) as excinfo:
        env.approximate('not-a-real-method', np.linspace(0, 1, 5))
    msg = str(excinfo.value)
    assert 'Unsupported method: not-a-real-method.' in msg
    assert 'The available methods are:' in msg
    for key in env._approximation_methods:
        assert f'({key})' in msg
    assert 'ESPIRA-I' in msg
    assert 'Power Spectrum NLSQ' in msg
    assert 'Users Guide' in msg

def test_approximate_dispatches_to_registered_method_s4_2(monkeypatch):
    env = _DummyEnv(T=1.0, tag='dummy')
    calls = []

    def fake_approx(method, *args, **kwargs):
        calls.append((method, args, kwargs))
        return 'sentinel-result'
    monkeypatch.setattr(type(env), '_approximation_methods', property(lambda self: {'cf': (fake_approx, 'Correlation Function NLSQ')}))
    result = env.approximate('CF', 'arg1', key='value')
    assert result == 'sentinel-result'
    assert len(calls) == 1
    method, args, kwargs = calls[0]
    assert method == 'CF'
    assert args == ('arg1',)
    assert kwargs == {'key': 'value'}

def test_approximate_method_lookup_is_case_insensitive_s4_3(monkeypatch):
    env = _DummyEnv(T=1.0, tag='dummy')
    calls = []

    def fake_approx(method, *args, **kwargs):
        calls.append(method)
        return 'ok'
    monkeypatch.setattr(type(env), '_approximation_methods', property(lambda self: {'espira-i': (fake_approx, 'Correlation Function ESPIRA-I')}))
    assert env.approximate('ESPIRA-I') == 'ok'
    assert env.approximate('Espira-I') == 'ok'
    assert calls == ['ESPIRA-I', 'Espira-I']

# === Segment 5 ===
import pytest
from qutip.core.environment import CFExponent

def test_cfexponent_coefficient_real_type_s5_1():
    exponent = CFExponent('R', ck=2.5, vk=1.0)
    assert exponent.coefficient == 2.5

def test_cfexponent_coefficient_imaginary_type_s5_2():
    exponent = CFExponent('I', ck=2.5, vk=1.0)
    assert exponent.coefficient == 1j * 2.5

def test_cfexponent_coefficient_combined_real_imaginary_type_s5_3():
    exponent = CFExponent('RI', ck=2.5, vk=1.0, ck2=3.5)
    assert exponent.coefficient == 2.5 + 1j * 3.5

def test_cfexponent_coefficient_fermionic_types_s5_4():
    plus = CFExponent('+', ck=1.5, vk=1.0)
    minus = CFExponent('-', ck=-1.5, vk=1.0)
    assert plus.coefficient == 1.5
    assert minus.coefficient == -1.5

def test_cfexponent_combined_type_requires_ck2_s5_5():
    with pytest.raises(ValueError, match='RI exponents require ck2'):
        CFExponent('RI', ck=1.0, vk=1.0)

def test_cfexponent_non_combined_type_rejects_ck2_s5_6():
    with pytest.raises(ValueError, match='Second co-efficient'):
        CFExponent('R', ck=1.0, vk=1.0, ck2=2.0)

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core.environment import LorentzianEnvironment, ExponentialFermionicEnvironment

def test_approx_by_matsubara_zero_temperature_raises_s6_1():
    env = LorentzianEnvironment(T=0, mu=0.0, gamma=0.1, W=1.0)
    with pytest.raises(NotImplementedError):
        env.approx_by_matsubara(3)

def test_approx_by_matsubara_with_tag_generates_derived_tag_s6_2():
    env = LorentzianEnvironment(T=0.5, mu=0.2, gamma=0.1, W=1.0, tag='myenv')
    approx = env.approx_by_matsubara(3)
    assert isinstance(approx, ExponentialFermionicEnvironment)
    assert approx.tag == ('myenv', 'Matsubara Truncation')
    assert approx.T == env.T
    assert approx.mu == env.mu
    plus_exps = [e for e in approx.exponents if e.type.name == '+']
    minus_exps = [e for e in approx.exponents if e.type.name == '-']
    assert len(plus_exps) == 4
    assert len(minus_exps) == 4

def test_approx_by_matsubara_without_tag_keeps_none_s6_3():
    env = LorentzianEnvironment(T=0.5, mu=0.2, gamma=0.1, W=1.0, tag=None)
    approx = env.approx_by_matsubara(2)
    assert isinstance(approx, ExponentialFermionicEnvironment)
    assert approx.tag is None
    assert approx.T == env.T
    assert approx.mu == env.mu

def test_approx_by_matsubara_explicit_tag_overrides_s6_4():
    env = LorentzianEnvironment(T=0.5, mu=0.2, gamma=0.1, W=1.0, tag='myenv')
    approx = env.approx_by_matsubara(2, tag='custom')
    assert approx.tag == 'custom'

def test_approx_by_matsubara_matches_matsubara_params_s6_5():
    env = LorentzianEnvironment(T=0.5, mu=0.2, gamma=0.1, W=1.0, omega0=0.3)
    Nk = 3
    approx = env.approx_by_matsubara(Nk)
    ck_plus, vk_plus = env._matsubara_params(Nk, 1)
    ck_minus, vk_minus = env._matsubara_params(Nk, -1)
    plus_exps = [e for e in approx.exponents if e.type.name == '+']
    minus_exps = [e for e in approx.exponents if e.type.name == '-']
    assert len(plus_exps) == len(ck_plus) == Nk + 1
    assert len(minus_exps) == len(ck_minus) == Nk + 1
    for exp, ck, vk in zip(plus_exps, ck_plus, vk_plus):
        assert np.isclose(exp.ck, ck)
        assert np.isclose(exp.vk, vk)
    for exp, ck, vk in zip(minus_exps, ck_minus, vk_minus):
        assert np.isclose(exp.ck, ck)
        assert np.isclose(exp.vk, vk)

# === Segment 7 ===
import pytest
import numpy as np
from qutip.core.environment import LorentzianEnvironment, ExponentialFermionicEnvironment

def test_approx_by_pade_zero_temperature_raises_s7_1():
    env = LorentzianEnvironment(T=0, mu=0.0, gamma=0.1, W=1.0)
    with pytest.raises(NotImplementedError):
        env.approx_by_pade(2)

def test_approx_by_pade_returns_exponential_environment_s7_2():
    env = LorentzianEnvironment(T=0.5, mu=0.0, gamma=0.1, W=1.0)
    approx = env.approx_by_pade(2)
    assert isinstance(approx, ExponentialFermionicEnvironment)
    assert approx.T == env.T
    assert approx.mu == env.mu
    plus_exps = [e for e in approx.exponents if e.type.name == '+']
    minus_exps = [e for e in approx.exponents if e.type.name == '-']
    assert len(plus_exps) == 3
    assert len(minus_exps) == 3

def test_approx_by_pade_tag_generated_from_environment_tag_s7_3():
    env = LorentzianEnvironment(T=0.5, mu=0.0, gamma=0.1, W=1.0, tag='myenv')
    approx = env.approx_by_pade(2)
    assert approx.tag == ('myenv', 'Pade Truncation')

def test_approx_by_pade_explicit_tag_overrides_s7_4():
    env = LorentzianEnvironment(T=0.5, mu=0.0, gamma=0.1, W=1.0, tag='myenv')
    approx = env.approx_by_pade(2, tag='custom')
    assert approx.tag == 'custom'

def test_approx_by_pade_no_tag_when_environment_has_no_tag_s7_5():
    env = LorentzianEnvironment(T=0.5, mu=0.0, gamma=0.1, W=1.0, tag=None)
    approx = env.approx_by_pade(2)
    assert approx.tag is None

def test_approx_by_pade_coefficients_match_corr_s7_6():
    env = LorentzianEnvironment(T=0.5, mu=0.0, gamma=0.1, W=1.0)
    Nk = 2
    approx = env.approx_by_pade(Nk)
    ck_plus, vk_plus = env._corr(Nk, sigma=1)
    ck_minus, vk_minus = env._corr(Nk, sigma=-1)
    plus_exps = [e for e in approx.exponents if e.type.name == '+']
    minus_exps = [e for e in approx.exponents if e.type.name == '-']
    for exp, ck, vk in zip(plus_exps, ck_plus, vk_plus):
        assert np.isclose(exp.ck, ck)
        assert np.isclose(exp.vk, vk)
    for exp, ck, vk in zip(minus_exps, ck_minus, vk_minus):
        assert np.isclose(exp.ck, ck)
        assert np.isclose(exp.vk, vk)

# === Segment 8 ===
import numpy as np
import pytest
from qutip.core.environment import OhmicEnvironment

def test_power_spectrum_super_ohmic_s_greater_than_one_s8_1():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=2.0)
    result = env.power_spectrum(0.0)
    assert result == pytest.approx(0.0)

def test_power_spectrum_ohmic_s_equal_one_s8_2():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=1.0)
    result = env.power_spectrum(0.0)
    assert result == pytest.approx(2 * 1.0 * 0.5)

def test_power_spectrum_sub_ohmic_s_less_than_one_s8_3():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=0.5)
    result = env.power_spectrum(0.0)
    assert np.isinf(result)

def test_power_spectrum_array_with_zero_super_ohmic_s8_4():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=2.0)
    w = np.array([0.0, 1.0, -1.0])
    result = env.power_spectrum(w)
    assert result.shape == w.shape
    assert result[0] == pytest.approx(0.0)
    assert np.isfinite(result[1])
    assert np.isfinite(result[2])

def test_power_spectrum_array_with_zero_ohmic_s8_5():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=1.0)
    w = np.array([0.0, 1.0])
    result = env.power_spectrum(w)
    assert result[0] == pytest.approx(2 * 1.0 * 0.5)
    assert np.isfinite(result[1])

def test_power_spectrum_array_with_zero_sub_ohmic_s8_6():
    env = OhmicEnvironment(T=1.0, alpha=0.5, wc=2.0, s=0.5)
    w = np.array([0.0, 1.0])
    result = env.power_spectrum(w)
    assert np.isinf(result[0])
    assert np.isfinite(result[1])

# === Segment 9 ===
import warnings
import pytest
import qutip.core.environment as environment

def test_ohmic_environment_warns_when_mpmath_unavailable_s9_1(monkeypatch):
    monkeypatch.setattr(environment, '_mpmath_available', False)
    with pytest.warns(UserWarning, match='The mpmath module is required for some operations on Ohmic environments, but it is not installed.'):
        env = environment.OhmicEnvironment(T=1.0, alpha=0.1, wc=2.0, s=1.0, tag='ohmic-test')
    assert env.T == 1.0
    assert env.alpha == 0.1
    assert env.wc == 2.0
    assert env.s == 1.0
    assert env.tag == 'ohmic-test'

def test_ohmic_environment_does_not_warn_when_mpmath_available_s9_2(monkeypatch):
    monkeypatch.setattr(environment, '_mpmath_available', True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        env = environment.OhmicEnvironment(T=0.5, alpha=0.2, wc=3.0, s=2.0)
    assert not caught
    assert env.T == 0.5
    assert env.alpha == 0.2
    assert env.wc == 3.0
    assert env.s == 2.0

# === Segment 10 ===
import numpy as np
import pytest
from qutip.core.environment import CFExponent, ExponentialBosonicEnvironment

def test_correlation_function_scalar_returns_python_scalar_s10_1():
    env = ExponentialBosonicEnvironment(ck_real=[1.0, 0.5], vk_real=[0.1, 0.2], ck_imag=[0.3], vk_imag=[0.4])
    result = env.correlation_function(0.0)
    assert not isinstance(result, np.ndarray)
    assert isinstance(result, complex)
    expected = sum((exp.coefficient for exp in env.exponents))
    assert result == pytest.approx(expected)

def test_correlation_function_array_returns_array_s10_2():
    env = ExponentialBosonicEnvironment(ck_real=[1.0, 0.5], vk_real=[0.1, 0.2], ck_imag=[0.3], vk_imag=[0.4])
    t = np.array([0.0, 0.5, 1.0])
    result = env.correlation_function(t)
    assert isinstance(result, np.ndarray)
    assert result.shape == t.shape
    expected = np.zeros_like(t, dtype=complex)
    for exp in env.exponents:
        expected += exp.coefficient * np.exp(-exp.exponent * np.abs(t))
    np.testing.assert_allclose(result, expected)

def test_correlation_function_negative_times_conjugated_s10_3():
    env = ExponentialBosonicEnvironment(ck_real=[1.0], vk_real=[0.1], ck_imag=[0.3], vk_imag=[0.4])
    t = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    result = env.correlation_function(t)
    positive = env.correlation_function(np.abs(t))
    np.testing.assert_allclose(result[t < 0], np.conj(positive[t < 0]))
    np.testing.assert_allclose(result[t >= 0], positive[t >= 0])

def test_correlation_function_negative_scalar_conjugated_s10_4():
    env = ExponentialBosonicEnvironment(ck_real=[1.0], vk_real=[0.1], ck_imag=[0.3], vk_imag=[0.4])
    neg = env.correlation_function(-0.7)
    pos = env.correlation_function(0.7)
    assert neg == pytest.approx(np.conj(pos))

def test_correlation_function_with_exponents_list_s10_5():
    exponents = [CFExponent('R', 1.0, 0.1), CFExponent('I', 0.3, 0.4)]
    env = ExponentialBosonicEnvironment(exponents=exponents, combine=False)
    t = np.array([-0.5, 0.0, 0.5])
    result = env.correlation_function(t)
    expected = np.zeros_like(t, dtype=complex)
    for exp in env.exponents:
        expected += exp.coefficient * np.exp(-exp.exponent * np.abs(t))
    expected[t < 0] = np.conj(expected[t < 0])
    np.testing.assert_allclose(result, expected)

# === Segment 11 ===
import numpy as np
import pytest
from qutip.core.environment import CFExponent, ExponentialBosonicEnvironment

def test_power_spectrum_scalar_s11_1():
    env = ExponentialBosonicEnvironment(ck_real=[1.0, 2.0], vk_real=[0.5, 1.5], ck_imag=[0.3], vk_imag=[0.7])
    w = 0.4
    result = env.power_spectrum(w)
    assert np.isscalar(result) or isinstance(result, np.floating)
    assert not isinstance(result, np.ndarray)
    expected = 0.0
    for exp in env.exponents:
        expected += 2 * np.real(exp.coefficient / (exp.exponent - 1j * w))
    assert result == pytest.approx(expected)

def test_power_spectrum_array_s11_2():
    env = ExponentialBosonicEnvironment(ck_real=[1.0, 2.0], vk_real=[0.5, 1.5], ck_imag=[0.3], vk_imag=[0.7])
    w = np.array([-1.0, 0.0, 0.5, 2.0])
    result = env.power_spectrum(w)
    assert isinstance(result, np.ndarray)
    assert result.shape == w.shape
    expected = np.zeros_like(w)
    for exp in env.exponents:
        expected += 2 * np.real(exp.coefficient / (exp.exponent - 1j * w))
    np.testing.assert_allclose(result, expected)

def test_power_spectrum_list_input_s11_3():
    env = ExponentialBosonicEnvironment(ck_real=[1.0], vk_real=[0.5], ck_imag=[], vk_imag=[])
    w = [0.1, 0.2, 0.3]
    result = env.power_spectrum(w)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)
    expected = 2 * np.real(env.exponents[0].coefficient / (env.exponents[0].exponent - 1j * np.asarray(w)))
    np.testing.assert_allclose(result, expected)

def test_power_spectrum_with_exponents_objects_s11_4():
    exps = [CFExponent('R', 1.0, 0.5), CFExponent('I', 0.3, 0.7), CFExponent('RI', 0.2, 1.1, ck2=0.4)]
    env = ExponentialBosonicEnvironment(exponents=exps, combine=False)
    w = np.array([0.0, 0.5, 1.0])
    result = env.power_spectrum(w)
    expected = np.zeros_like(w)
    for exp in env.exponents:
        expected += 2 * np.real(exp.coefficient / (exp.exponent - 1j * w))
    np.testing.assert_allclose(result, expected)

def test_power_spectrum_empty_exponents_s11_5():
    env = ExponentialBosonicEnvironment(exponents=[], combine=False)
    w = np.array([0.0, 1.0])
    result = env.power_spectrum(w)
    np.testing.assert_allclose(result, np.zeros_like(w))
    scalar_result = env.power_spectrum(0.5)
    assert scalar_result == pytest.approx(0.0)

# === Segment 12 ===
import numpy as np
import pytest
from qutip.core.environment import CFExponent, ExponentialBosonicEnvironment

def test_rescale_multiplies_ck_and_ck2_s12_1():
    """Execute lines 2115-2119: rescale multiplies ck and ck2 by alpha."""
    exps = [CFExponent('RI', ck=1.0, vk=0.5, ck2=2.0), CFExponent('RI', ck=3.0, vk=1.5, ck2=4.0)]
    env = ExponentialBosonicEnvironment(exponents=exps, combine=False)
    orig_ck = [e.ck for e in env.exponents]
    orig_ck2 = [e.ck2 for e in env.exponents]
    alpha = 2.5
    env.rescale(alpha)
    for e, ck0, ck20 in zip(env.exponents, orig_ck, orig_ck2):
        assert e.ck == pytest.approx(ck0 * alpha)
        assert e.ck2 == pytest.approx(ck20 * alpha)
    assert env.exponents is exps

def test_rescale_affects_correlation_function_and_power_spectrum_s12_2():
    """Rescaling should scale correlation function and power spectrum by alpha."""
    exps = [CFExponent('RI', ck=1.0, vk=0.5, ck2=2.0), CFExponent('RI', ck=3.0, vk=1.5, ck2=4.0)]
    env = ExponentialBosonicEnvironment(exponents=exps, combine=False)
    t = np.array([0.0, 0.5, 1.0])
    w = np.array([0.0, 0.5, 1.0])
    corr_before = env.correlation_function(t)
    ps_before = env.power_spectrum(w)
    alpha = 3.0
    env.rescale(alpha)
    corr_after = env.correlation_function(t)
    ps_after = env.power_spectrum(w)
    np.testing.assert_allclose(corr_after, alpha * corr_before)
    np.testing.assert_allclose(ps_after, alpha * ps_before)

def test_rescale_empty_exponents_s12_3():
    """rescale on an environment with no exponents should be a no-op."""
    env = ExponentialBosonicEnvironment(exponents=[], combine=False)
    env.rescale(5.0)
    assert env.exponents == []

# === Segment 13 ===
import numpy as np
import pytest
from qutip.core.environment import DrudeLorentzEnvironment

def test_spectral_density_scalar_positive_s13_1():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.5, gamma=2.0)
    w = 3.0
    result = env.spectral_density(w)
    expected = 2 * 0.5 * 2.0 * w / (2.0 ** 2 + w ** 2)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)

def test_spectral_density_scalar_zero_and_negative_s13_2():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.5, gamma=2.0)
    assert env.spectral_density(0.0) == 0.0
    assert env.spectral_density(-1.0) == 0.0

def test_spectral_density_array_mixed_signs_s13_3():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.5, gamma=2.0)
    w = np.array([-2.0, 0.0, 1.0, 3.0])
    result = env.spectral_density(w)
    assert isinstance(result, np.ndarray)
    assert result.shape == w.shape
    expected = np.zeros_like(w)
    pos = w > 0
    expected[pos] = 2 * 0.5 * 2.0 * w[pos] / (2.0 ** 2 + w[pos] ** 2)
    np.testing.assert_allclose(result, expected)
    assert result[0] == 0.0
    assert result[1] == 0.0

def test_spectral_density_list_input_s13_4():
    env = DrudeLorentzEnvironment(T=1.0, lam=0.5, gamma=2.0)
    w = [1.0, 2.0]
    result = env.spectral_density(w)
    assert isinstance(result, np.ndarray)
    expected = np.array([2 * 0.5 * 2.0 * x / (2.0 ** 2 + x ** 2) for x in w])
    np.testing.assert_allclose(result, expected)
