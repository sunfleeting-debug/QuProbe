# === Segment 0 ===
"""Deterministic pytest suite for the installed ``qutip.distributions`` module.

Symbols are imported from the real installed package (never from the local
``target_source_readonly`` copy).  matplotlib is not required: the tests avoid
any code path that needs a live display, and instead exercise the dispatch /
logic layers directly.
"""
import numpy as np
import pytest
from scipy.special import hermite, factorial
import qutip
from qutip import basis, ket2dm, coherent, thermal_dm, tensor, Qobj
from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction, TwoModeQuadratureCorrelation
_trapezoid = getattr(np, 'trapezoid', None) or np.trapz
pytestmark = pytest.mark.filterwarnings('ignore', message='matplotlib not found')

def _integral(y, x):
    return _trapezoid(np.asarray(y).real, x)

class _RecordingDistribution(Distribution):
    """Distribution whose private visualizers record their call kwargs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def _record(self, name, kwargs):
        self.calls.append((name, kwargs))
        return ('FIG', 'AX')

    def _visualize_2d_colormap(self, **kwargs):
        return self._record('colormap', kwargs)

    def _visualize_2d_surface(self, **kwargs):
        return self._record('surface', kwargs)

    def _visualize_1d(self, **kwargs):
        return self._record('1d', kwargs)

def test_module_all_exact_s0_1():
    import qutip.distributions as dist
    assert dist.__all__ == ['Distribution', 'HarmonicOscillatorWaveFunction', 'HarmonicOscillatorProbabilityFunction']

def test_module_public_symbols_s0_2():
    import qutip.distributions as dist
    for name in ('Distribution', 'HarmonicOscillatorWaveFunction', 'HarmonicOscillatorProbabilityFunction', 'TwoModeQuadratureCorrelation'):
        assert hasattr(dist, name)

def test_public_classes_are_importable_types_s0_3():
    assert isinstance(Distribution, type)
    assert isinstance(HarmonicOscillatorWaveFunction, type)
    assert isinstance(HarmonicOscillatorProbabilityFunction, type)
    assert isinstance(TwoModeQuadratureCorrelation, type)

def test_inheritance_s0_4():
    assert issubclass(HarmonicOscillatorWaveFunction, Distribution)
    assert issubclass(HarmonicOscillatorProbabilityFunction, Distribution)
    assert issubclass(TwoModeQuadratureCorrelation, Distribution)

def test_distribution_init_defaults_s0_5():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_init_sets_attributes_s0_6():
    data = np.arange(6.0).reshape(2, 3)
    xvecs = [np.arange(2), np.arange(3)]
    xlabels = ['a', 'b']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert d.data is data
    assert d.xvecs is xvecs
    assert d.xlabels is xlabels

def test_visualize_dispatch_1d_s0_7():
    d = _RecordingDistribution(data=np.arange(5.0), xvecs=[np.arange(5)], xlabels=['x'])
    out = d.visualize()
    assert out == ('FIG', 'AX')
    (name, kwargs), = d.calls
    assert name == '1d'
    assert kwargs['fig'] is None
    assert kwargs['ax'] is None
    assert kwargs['figsize'] == (8, 6)
    assert kwargs['show_xlabel'] is True
    assert kwargs['show_ylabel'] is True
    assert 'colorbar' not in kwargs
    assert 'cmap' not in kwargs

def test_visualize_dispatch_2d_colormap_default_s0_8():
    d = _RecordingDistribution(data=np.zeros((2, 3)), xvecs=[np.arange(2), np.arange(3)], xlabels=['x', 'y'])
    d.visualize()
    (name, kwargs), = d.calls
    assert name == 'colormap'
    assert kwargs['colorbar'] is True
    assert kwargs['cmap'] is None

def test_visualize_dispatch_2d_surface_explicit_and_other_style_s0_9():
    d = _RecordingDistribution(data=np.zeros((2, 3)), xvecs=[np.arange(2), np.arange(3)], xlabels=['x', 'y'])
    d.visualize(style='surface', colorbar=False, figsize=(4, 4))
    (name, kwargs), = d.calls
    assert name == 'surface'
    assert kwargs['colorbar'] is False
    assert kwargs['figsize'] == (4, 4)
    d2 = _RecordingDistribution(data=np.zeros((2, 3)), xvecs=[np.arange(2), np.arange(3)], xlabels=['x', 'y'])
    d2.visualize(style='weird')
    assert d2.calls[0][0] == 'surface'

def test_visualize_2d_passthrough_flags_s0_10():
    d = _RecordingDistribution(data=np.zeros((2, 3)), xvecs=[np.arange(2), np.arange(3)], xlabels=['x', 'y'])
    d.visualize(show_xlabel=False, show_ylabel=False, colorbar=False, cmap='X')
    _, kwargs = d.calls[0]
    assert kwargs['show_xlabel'] is False
    assert kwargs['show_ylabel'] is False
    assert kwargs['colorbar'] is False
    assert kwargs['cmap'] == 'X'

@pytest.mark.parametrize('xvecs', [[], [np.arange(2)] * 3, [np.arange(2)] * 4])
def test_visualize_not_implemented_dimensionality_s0_11(xvecs):
    n = len(xvecs)
    d = Distribution(data=0.0, xvecs=xvecs, xlabels=['x'] * n)
    with pytest.raises(NotImplementedError) as exc:
        d.visualize()
    assert f'{n} dimensions' in str(exc.value)

def test_marginal_returns_distribution_and_values_s0_12():
    data = np.arange(6.0).reshape(2, 3)
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)], xlabels=['a', 'b'])
    m = d.marginal()
    assert isinstance(m, Distribution)
    assert type(m) is Distribution
    np.testing.assert_allclose(m.data, data.mean(axis=0))
    np.testing.assert_array_equal(m.xvecs[0], np.arange(2))
    assert m.xlabels == ['a']
    assert len(m.xvecs) == 1

def test_marginal_explicit_dim_s0_13():
    data = np.arange(12.0).reshape(3, 4)
    d = Distribution(data=data, xvecs=[np.arange(3), np.arange(4)], xlabels=['c0', 'c1'])
    m = d.marginal(dim=1)
    np.testing.assert_allclose(m.data, data.mean(axis=1))
    np.testing.assert_array_equal(m.xvecs[0], np.arange(4))
    assert m.xlabels == ['c1']

def test_marginal_1d_collapses_to_scalar_mean_s0_14():
    data = np.array([1.0, 2.0, 3.0, 4.0])
    d = Distribution(data=data, xvecs=[np.arange(4)], xlabels=['x'])
    m = d.marginal(dim=0)
    assert m.data == pytest.approx(data.mean())
    np.testing.assert_array_equal(m.xvecs[0], np.arange(4))
    assert m.xlabels == ['x']

def test_project_returns_distribution_and_values_s0_15():
    data = np.array([[1.0, 5.0, 2.0], [9.0, 0.0, 3.0]])
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)], xlabels=['a', 'b'])
    p = d.project()
    np.testing.assert_allclose(p.data, data.max(axis=0))
    np.testing.assert_array_equal(p.xvecs[0], np.arange(2))
    assert p.xlabels == ['a']
    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1))
    np.testing.assert_array_equal(p1.xvecs[0], np.arange(3))
    assert p1.xlabels == ['b']

def test_marginal_and_project_preserve_input_s0_16():
    data = np.arange(6.0).reshape(2, 3)
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)], xlabels=['a', 'b'])
    d.marginal()
    d.project()
    np.testing.assert_allclose(d.data, np.arange(6.0).reshape(2, 3))

def test_twomode_init_attributes_s0_17():
    t = TwoModeQuadratureCorrelation()
    assert len(t.xvecs) == 2
    assert t.theta1 == 0.0
    assert t.theta2 == 0.0
    assert t.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']
    for vec in t.xvecs:
        assert len(vec) == 250
        assert vec[0] == pytest.approx(-5.0)
        assert vec[-1] == pytest.approx(5.0)
    assert not hasattr(t, 'data')

def test_twomode_init_custom_extent_steps_s0_18():
    t = TwoModeQuadratureCorrelation(theta1=0.3, theta2=-0.7, extent=[[-2, 2], [-3, 3]], steps=17)
    assert t.theta1 == 0.3
    assert t.theta2 == -0.7
    np.testing.assert_allclose(t.xvecs[0], np.linspace(-2, 2, 17))
    np.testing.assert_allclose(t.xvecs[1], np.linspace(-3, 3, 17))

def test_twomode_update_dispatches_ket_vs_rho_s0_19():
    psi = basis([2, 2], [0, 0])
    t_ket = TwoModeQuadratureCorrelation(psi, extent=[[-3, 3], [-3, 3]], steps=20)
    t_rho = TwoModeQuadratureCorrelation(ket2dm(psi), extent=[[-3, 3], [-3, 3]], steps=20)
    assert t_ket.data.shape == (20, 20)
    assert t_rho.data.shape == (20, 20)
    np.testing.assert_allclose(t_ket.data, t_rho.data, atol=1e-10)

def test_twomode_vacuum_matches_analytic_gaussian_s0_20():
    steps = 53
    extent = [[-4, 4], [-4, 4]]
    t = TwoModeQuadratureCorrelation(basis([2, 2], [0, 0]), extent=extent, steps=steps)
    X1, X2 = np.meshgrid(t.xvecs[0], t.xvecs[1])
    analytic = np.exp(-(X1 ** 2 + X2 ** 2)) / np.pi
    np.testing.assert_allclose(t.data, analytic, atol=1e-12)
    assert np.all(t.data.real >= -1e-15)

def test_twomode_psi_is_real_nonnegative_after_abs_squared_s0_21():
    psi = (basis([3, 3], [0, 0]) + basis([3, 3], [1, 2])).unit()
    t = TwoModeQuadratureCorrelation(psi, extent=[[-4, 4], [-4, 4]], steps=41)
    assert t.data.shape == (41, 41)
    np.testing.assert_allclose(t.data.imag, 0.0, atol=1e-15)
    assert np.all(t.data.real >= -1e-14)

def test_twomode_rho_matches_psi_for_pure_state_s0_22():
    psi = tensor(coherent(4, 0.4), coherent(4, -0.3))
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=37)
    t_psi = TwoModeQuadratureCorrelation(psi, theta1=0.2, theta2=-0.5, **kw)
    t_rho = TwoModeQuadratureCorrelation(ket2dm(psi), theta1=0.2, theta2=-0.5, **kw)
    np.testing.assert_allclose(t_psi.data, t_rho.data, atol=1e-10)

def test_twomode_theta_affects_nonvacuum_superposition_s0_23():
    psi = (basis([2, 2], [0, 0]) + basis([2, 2], [1, 1])).unit()
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=31)
    t0 = TwoModeQuadratureCorrelation(psi, theta1=0.0, theta2=0.0, **kw)
    t1 = TwoModeQuadratureCorrelation(psi, theta1=0.5, theta2=0.5, **kw)
    assert not np.allclose(t0.data, t1.data)
    assert t0.data.sum() == pytest.approx(t1.data.sum(), rel=1e-09)

def test_twomode_vacuum_theta_invariant_s0_24():
    psi = basis([2, 2], [0, 0])
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=25)
    t0 = TwoModeQuadratureCorrelation(psi, theta1=0.0, theta2=0.0, **kw)
    t1 = TwoModeQuadratureCorrelation(psi, theta1=1.1, theta2=2.2, **kw)
    np.testing.assert_allclose(t0.data, t1.data, atol=1e-12)

def test_twomode_update_overwrites_data_s0_25():
    t = TwoModeQuadratureCorrelation(extent=[[-3, 3], [-3, 3]], steps=15)
    t.update(basis([2, 2], [0, 0]))
    first = t.data.copy()
    t.update(basis([2, 2], [1, 1]))
    assert not np.allclose(first, t.data)

def test_wavefunction_init_attributes_and_no_data_s0_26():
    w = HarmonicOscillatorWaveFunction(omega=2.0, extent=[-3, 3], steps=50)
    assert w.omega == 2.0
    assert len(w.xvecs) == 1
    assert w.xlabels == ['$x$']
    np.testing.assert_allclose(w.xvecs[0], np.linspace(-3, 3, 50))
    assert not hasattr(w, 'data')

def test_wavefunction_init_with_psi_populates_data_s0_27():
    w = HarmonicOscillatorWaveFunction(basis(4, 0), extent=[-4, 4], steps=40)
    assert hasattr(w, 'data')
    assert w.data.shape == (40,)
    assert np.iscomplexobj(w.data)

def test_wavefunction_fock_matches_analytic_hermite_s0_28():
    x = np.linspace(-8, 8, 401)
    for n in range(5):
        w = HarmonicOscillatorWaveFunction(basis(6, n), omega=1.0, extent=[-8, 8], steps=401)
        analytic = 1.0 / np.sqrt(2 ** n * factorial(n) * np.sqrt(np.pi)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
        np.testing.assert_allclose(w.data, analytic, atol=1e-10)

def test_wavefunction_fock_normalization_s0_29():
    x = np.linspace(-9, 9, 4001)
    for n in range(4):
        w = HarmonicOscillatorWaveFunction(basis(6, n), omega=1.0, extent=[-9, 9], steps=4001)
        assert _integral(np.abs(w.data) ** 2, x) == pytest.approx(1.0, abs=1e-06)

def test_wavefunction_omega_scaling_is_fourth_root_s0_30():
    kw = dict(extent=[-6, 6], steps=200)
    w1 = HarmonicOscillatorWaveFunction(basis(5, 1), omega=1.0, **kw)
    w16 = HarmonicOscillatorWaveFunction(basis(5, 1), omega=16.0, **kw)
    ratio = w16.data / w1.data
    np.testing.assert_allclose(ratio.real, 16.0 ** 0.25, rtol=1e-10)
    np.testing.assert_allclose(ratio.imag, 0.0, atol=1e-12)

def test_wavefunction_is_linear_in_coefficients_s0_31():
    psi = (basis(4, 0) + 2.0 * basis(4, 2)).unit()
    kw = dict(extent=[-6, 6], steps=201)
    sup = HarmonicOscillatorWaveFunction(psi, **kw).data
    c0 = psi.full()[0, 0]
    c2 = psi.full()[2, 0]
    lin = c0 * HarmonicOscillatorWaveFunction(basis(4, 0), **kw).data + c2 * HarmonicOscillatorWaveFunction(basis(4, 2), **kw).data
    np.testing.assert_allclose(sup, lin, atol=1e-12)

def test_wavefunction_fock_states_are_orthogonal_s0_32():
    x = np.linspace(-9, 9, 5000)
    w0 = HarmonicOscillatorWaveFunction(basis(6, 0), extent=[-9, 9], steps=5000)
    w1 = HarmonicOscillatorWaveFunction(basis(6, 1), extent=[-9, 9], steps=5000)
    overlap = _trapezoid((np.conj(w0.data) * w1.data).real, x)
    assert overlap == pytest.approx(0.0, abs=1e-06)

def test_wavefunction_update_overwrites_s0_33():
    w = HarmonicOscillatorWaveFunction(extent=[-5, 5], steps=120)
    w.update(basis(5, 0))
    a = w.data.copy()
    w.update(basis(5, 1))
    assert not np.allclose(a, w.data)
    assert w.data.shape == (120,)

def test_probability_init_attributes_and_no_data_s0_34():
    p = HarmonicOscillatorProbabilityFunction(omega=3.0, extent=[-2, 2], steps=33)
    assert p.omega == 3.0
    assert len(p.xvecs) == 1
    assert p.xlabels == ['$x$']
    np.testing.assert_allclose(p.xvecs[0], np.linspace(-2, 2, 33))
    assert not hasattr(p, 'data')
    assert HarmonicOscillatorProbabilityFunction(None, 3.0, [-2, 2], 33).omega == 3.0

def test_probability_ket_is_converted_to_dm_s0_35():
    kw = dict(extent=[-6, 6], steps=300)
    p_ket = HarmonicOscillatorProbabilityFunction(basis(4, 2), **kw)
    p_dm = HarmonicOscillatorProbabilityFunction(ket2dm(basis(4, 2)), **kw)
    np.testing.assert_allclose(p_ket.data, p_dm.data, atol=1e-12)

def test_probability_vacuum_matches_analytic_s0_36():
    x = np.linspace(-4, 4, 121)
    p = HarmonicOscillatorProbabilityFunction(ket2dm(basis(4, 0)), omega=1.0, extent=[-4, 4], steps=121)
    analytic = 1.0 / np.sqrt(np.pi) * np.exp(-x ** 2)
    np.testing.assert_allclose(p.data, analytic, atol=1e-12)

def test_probability_equals_abs_wavefunction_squared_s0_37():
    kw = dict(extent=[-6, 6], steps=300)
    psi = (basis(5, 0) + 0.5 * basis(5, 2) + 0.3j * basis(5, 3)).unit()
    w = HarmonicOscillatorWaveFunction(psi, omega=1.4, **kw)
    p = HarmonicOscillatorProbabilityFunction(ket2dm(psi), omega=1.4, **kw)
    np.testing.assert_allclose(p.data.real, np.abs(w.data) ** 2, atol=1e-10)
    np.testing.assert_allclose(p.data.imag, 0.0, atol=1e-12)

def test_probability_diagonal_is_real_and_nonnegative_s0_38():
    x = np.linspace(-8, 8, 3001)
    rho = 0.3 * thermal_dm(6, 1.0) + 0.7 * ket2dm(coherent(6, 0.6))
    p = HarmonicOscillatorProbabilityFunction(rho, omega=1.0, extent=[-8, 8], steps=3001)
    np.testing.assert_allclose(p.data.imag, 0.0, atol=1e-12)
    assert np.all(p.data.real >= -1e-10)
    assert _integral(p.data, x) == pytest.approx(rho.tr(), abs=1e-06)

def test_probability_offdiagonal_contribution_is_complex_capable_s0_39():
    rho = Qobj(np.array([[0.5, 0.5j], [0.0, 0.5]], dtype=complex))
    p = HarmonicOscillatorProbabilityFunction(rho, omega=1.0, extent=[-3, 3], steps=40)
    assert np.iscomplexobj(p.data)
    assert np.abs(p.data.imag).max() > 0

def test_probability_update_overwrites_s0_40():
    p = HarmonicOscillatorProbabilityFunction(extent=[-4, 4], steps=100)
    p.update(basis(4, 0))
    a = p.data.copy()
    p.update(basis(4, 3))
    assert not np.allclose(a, p.data)

def test_probability_matches_wavefunction_for_fock_states_s0_41():
    x = np.linspace(-8, 8, 2001)
    for n in range(4):
        w = HarmonicOscillatorWaveFunction(basis(5, n), extent=[-8, 8], steps=2001)
        p = HarmonicOscillatorProbabilityFunction(ket2dm(basis(5, n)), extent=[-8, 8], steps=2001)
        np.testing.assert_allclose(p.data.real, np.abs(w.data) ** 2, atol=1e-10)
        assert _integral(p.data, x) == pytest.approx(1.0, abs=1e-05)

def test_marginal_negative_dim_s0_42():
    data = np.arange(6.0).reshape(2, 3)
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)], xlabels=['a', 'b'])
    m = d.marginal(dim=-1)
    np.testing.assert_allclose(m.data, data.mean(axis=-1))
    np.testing.assert_array_equal(m.xvecs[0], np.arange(3))
    assert m.xlabels == ['b']

def test_project_negative_dim_s0_43():
    data = np.arange(6.0).reshape(2, 3)
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)], xlabels=['a', 'b'])
    p = d.project(dim=-1)
    np.testing.assert_allclose(p.data, data.max(axis=-1))
    np.testing.assert_array_equal(p.xvecs[0], np.arange(3))
    assert p.xlabels == ['b']

def test_distribution_default_lists_not_aliased_by_mutation_s0_44():
    d1 = Distribution()
    d2 = Distribution()
    assert d1.xvecs == [] and d2.xvecs == []
    assert d1.xlabels == [] and d2.xlabels == []

def test_wavefunction_parity_s0_45():
    for n in range(5):
        w = HarmonicOscillatorWaveFunction(basis(5, n), omega=1.0, extent=[-6, 6], steps=401)
        np.testing.assert_allclose(w.data, (-1) ** n * w.data[::-1], atol=1e-10)

def test_probability_reflection_symmetry_s0_46():
    for n in range(5):
        p = HarmonicOscillatorProbabilityFunction(ket2dm(basis(5, n)), omega=1.0, extent=[-6, 6], steps=401)
        np.testing.assert_allclose(p.data.real, p.data.real[::-1], atol=1e-10)

def test_wavefunction_numpy_array_argument_raises_valueerror_s0_47():
    with pytest.raises(ValueError):
        HarmonicOscillatorWaveFunction(np.array([1.0, 0.0, 0.0]), extent=[-3, 3], steps=10)

def test_twomode_update_psi_matches_update_s0_48():
    psi = tensor(coherent(3, 0.3), coherent(3, -0.2))
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=30)
    t_update = TwoModeQuadratureCorrelation(psi, **kw)
    t_direct = TwoModeQuadratureCorrelation(**kw)
    t_direct.update_psi(psi)
    np.testing.assert_allclose(t_update.data, t_direct.data, atol=1e-12)

def test_twomode_update_rho_matches_update_s0_49():
    rho = ket2dm(tensor(coherent(3, 0.3), coherent(3, -0.2)))
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=30)
    t_update = TwoModeQuadratureCorrelation(rho, **kw)
    t_direct = TwoModeQuadratureCorrelation(**kw)
    t_direct.update_rho(rho)
    np.testing.assert_allclose(t_update.data, t_direct.data, atol=1e-12)

def test_twomode_vacuum_2d_integral_is_unity_s0_50():
    t = TwoModeQuadratureCorrelation(basis([2, 2], [0, 0]), extent=[[-4, 4], [-4, 4]], steps=81)
    inner = _trapezoid(t.data.real, t.xvecs[1], axis=1)
    total = _trapezoid(inner, t.xvecs[0])
    assert total == pytest.approx(1.0, abs=1e-05)

def test_twomode_inherited_marginal_produces_1d_distribution_s0_51():
    psi = basis([2, 2], [0, 0])
    t = TwoModeQuadratureCorrelation(psi, extent=[[-3, 3], [-3, 3]], steps=41)
    m = t.marginal(dim=0)
    assert type(m) is Distribution
    assert m.data.shape == (41,)
    np.testing.assert_allclose(m.data, t.data.mean(axis=0))
    np.testing.assert_array_equal(m.xvecs[0], t.xvecs[0])

def test_twomode_data_dtype_differs_between_psi_and_rho_paths_s0_52():
    psi = basis([2, 2], [0, 0])
    kw = dict(extent=[[-3, 3], [-3, 3]], steps=16)
    t_psi = TwoModeQuadratureCorrelation(psi, **kw)
    t_rho = TwoModeQuadratureCorrelation(ket2dm(psi), **kw)
    assert not np.iscomplexobj(t_psi.data)
    assert np.iscomplexobj(t_rho.data)

# === Segment 1 ===
import numpy as np
import pytest
from scipy.special import hermite, factorial
import qutip
from qutip import basis, ket2dm, coherent, thermal_dm, tensor, Qobj
from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction, TwoModeQuadratureCorrelation

def _complex_mixed_rho(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_ket(d, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return v

def _ho_wavefunction_ref(n, x, omega=1.0):
    """Reference harmonic oscillator wavefunction (complex-safe)."""
    norm = 1.0 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.polyval(hermite(n), x) * np.exp(-x ** 2 / 2.0)

def test_qsc_r1_aic_conjugate_omega_scaling_s1_1():
    """
    Verify omega scaling in HarmonicOscillatorProbabilityFunction with a
    complex mixed state and omega != 1.
    """
    d = 2
    rho_np = _complex_mixed_rho(d, seed=5)
    rho = Qobj(rho_np, dims=[[d], [d]])
    x = np.linspace(-2.0, 2.0, 9)
    omega = 2.0
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-2.0, 2.0], steps=9)
    ref = np.zeros(len(x), dtype=complex)
    for m in range(d):
        k_m = (omega / np.pi) ** 0.25 / np.sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(d):
            k_n = (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            ref += np.conjugate(k_n) * k_m * rho_np[m, n]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_distribution_marginal_and_project_s1_2():
    """
    Distribution.marginal and .project on a non-symmetric 2D complex array.
    """
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))
    xvecs = [np.linspace(0, 1, 4), np.linspace(0, 1, 5)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = dist.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0), rtol=1e-06, atol=1e-07)
    assert len(m0.xvecs) == 1
    np.testing.assert_allclose(m0.xvecs[0], xvecs[0])
    assert m0.xlabels == [xlabels[0]]
    m1 = dist.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(m1.xvecs[0], xvecs[1])
    p0 = dist.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0), rtol=1e-06, atol=1e-07)
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1), rtol=1e-06, atol=1e-07)

def test_qsc_r1_distribution_visualize_not_implemented_s1_3():
    """
    Distribution.visualize raises NotImplementedError for n != 1, 2.
    """
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

def test_qsc_r1_two_mode_quadrature_ket_complex_s1_4():
    """
    TwoModeQuadratureCorrelation.update_psi on a complex two-mode ket.
    Verify against a first-principles reference.
    """
    N = 2
    rng = np.random.default_rng(42)
    psi_np = rng.normal(size=(N * N, 1)) + 1j * rng.normal(size=(N * N, 1))
    psi_np = psi_np / np.linalg.norm(psi_np)
    psi = Qobj(psi_np, dims=[[N, N], [1, 1]])
    theta1, theta2 = (0.3, 0.7)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 5
    corr = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1, X2 = np.meshgrid(corr.xvecs[0], corr.xvecs[1])
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = qutip.state_number_index([N, N], [n1, n2])
            p += kn1 * kn2 * psi_np[i, 0]
    ref = np.abs(p) ** 2
    np.testing.assert_allclose(corr.data, ref, rtol=1e-06, atol=1e-07)
    assert np.all(corr.data.real >= -1e-10)

def test_qsc_r1_two_mode_quadrature_rho_complex_s1_5():
    """
    TwoModeQuadratureCorrelation.update_rho on a complex two-mode density
    matrix.  Verify against a first-principles reference.
    """
    N = 2
    d = N * N
    rho_np = _complex_mixed_rho(d, seed=42)
    rho = Qobj(rho_np, dims=[[N, N], [N, N]])
    theta1, theta2 = (0.3, 0.7)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 5
    corr = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1, X2 = np.meshgrid(corr.xvecs[0], corr.xvecs[1])
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = qutip.state_number_index([N, N], [n1, n2])
            for p1 in range(N):
                for p2 in range(N):
                    j = qutip.state_number_index([N, N], [p1, p2])
                    p += M1[n1, p1] * M2[n2, p2] * rho_np[i, j]
    np.testing.assert_allclose(corr.data, p, rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_mode_quadrature_theta_phase_sensitivity_s1_6():
    """
    Changing theta1/theta2 must change the distribution for a complex ket
    (phase-sensitive).  This exercises the exp(-1j*theta*n) factors.
    """
    N = 2
    rng = np.random.default_rng(3)
    psi_np = rng.normal(size=(N * N, 1)) + 1j * rng.normal(size=(N * N, 1))
    psi_np = psi_np / np.linalg.norm(psi_np)
    psi = Qobj(psi_np, dims=[[N, N], [1, 1]])
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 5
    c1 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    c2 = TwoModeQuadratureCorrelation(state=psi, theta1=0.5, theta2=0.9, extent=extent, steps=steps)
    assert np.max(np.abs(c1.data - c2.data)) > 0.0001

def test_qsc_r1_distribution_defaults_s1_7():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_qsc_r1_ho_constructors_without_state_s1_8():
    wf = HarmonicOscillatorWaveFunction(omega=1.5, extent=[-1, 1], steps=5)
    assert wf.omega == 1.5
    assert len(wf.xvecs[0]) == 5
    assert wf.xlabels == ['$x$']
    pf = HarmonicOscillatorProbabilityFunction(omega=1.5, extent=[-1, 1], steps=5)
    assert pf.omega == 1.5
    assert len(pf.xvecs[0]) == 5
    assert pf.xlabels == ['$x$']

def test_qsc_r1_two_mode_constructor_without_state_s1_9():
    corr = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.4, extent=[[-1, 1], [-1, 1]], steps=4)
    assert corr.theta1 == 0.2
    assert corr.theta2 == 0.4
    assert len(corr.xvecs) == 2
    assert len(corr.xvecs[0]) == 4
    assert corr.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']

# === Segment 2 ===
import numpy as np
import pytest
from scipy.special import hermite, factorial
import qutip
from qutip import basis, ket2dm, coherent, thermal_dm, tensor, Qobj
from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction, TwoModeQuadratureCorrelation

def _complex_mixed_rho_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_ket_s2(d, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return v

def _ho_wavefunction_ref_s2(n, x, omega=1.0):
    """
    Reference harmonic oscillator wavefunction for frequency omega.

    psi_n(x) = (omega/pi)^(1/4) / sqrt(2^n n!) * H_n(sqrt(omega) x)
               * exp(-omega x^2 / 2)
    """
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.polyval(hermite(n), np.sqrt(omega) * x) * np.exp(-omega * x ** 2 / 2.0)

def test_qsc_r1_aic_conjugate_ket_input_complex_s2_1():
    """
    Same [AIC-COLLAPSED] line, but with a complex ket input (converted to
    ket2dm internally).  The resulting probability density must equal
    |psi(x)|^2 computed from the complex wavefunction.
    """
    d = 3
    psi_np = _complex_ket_s2(d, seed=11)
    psi = Qobj(psi_np.reshape(-1, 1), dims=[[d], [1]])
    x = np.linspace(-3.0, 3.0, 11)
    omega = 1.0
    dist = HarmonicOscillatorProbabilityFunction(rho=psi, omega=omega, extent=[-3.0, 3.0], steps=11)
    wf = np.zeros(len(x), dtype=complex)
    for n in range(d):
        wf += _ho_wavefunction_ref_s2(n, x, omega) * psi_np[n]
    ref = np.abs(wf) ** 2
    np.testing.assert_allclose(dist.data, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)

def test_qsc_r1_wavefunction_complex_ket_s2_2():
    """
    HarmonicOscillatorWaveFunction.update on a complex ket: verify the
    complex wavefunction against a first-principles reference.
    """
    d = 3
    psi_np = _complex_ket_s2(d, seed=13)
    psi = Qobj(psi_np.reshape(-1, 1), dims=[[d], [1]])
    x = np.linspace(-3.0, 3.0, 11)
    omega = 1.0
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=[-3.0, 3.0], steps=11)
    ref = np.zeros(len(x), dtype=complex)
    for n in range(d):
        ref += _ho_wavefunction_ref_s2(n, x, omega) * psi_np[n]
    np.testing.assert_allclose(wf.data, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(wf.data.imag)) > 0.0001

# === Segment 3 ===
import numpy as np
import pytest
from scipy.special import hermite, factorial
import qutip
from qutip import basis, ket2dm, coherent, thermal_dm, tensor, Qobj
from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction, TwoModeQuadratureCorrelation

def _complex_mixed_rho_s3(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_ket_s3(d=3, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _ref_ho_prob(rho_full, x, omega=1.0):
    """First-principles reference for HarmonicOscillatorProbabilityFunction."""
    M, N = rho_full.shape
    out = np.zeros(len(x), dtype=complex)
    for m in range(M):
        k_m = (omega / np.pi) ** 0.25 / np.sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(N):
            k_n = (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            out += np.conjugate(k_n) * k_m * rho_full[m, n]
    return out

def test_qsc_r2_ho_prob_update_ket_and_rho_agree_s3_1():
    """update() on a ket must equal update() on its density matrix."""
    psi = _complex_ket_s3(d=3, seed=11)
    rho = ket2dm(psi)
    d_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-3.0, 3.0], steps=9)
    d_rho = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-3.0, 3.0], steps=9)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-06, atol=1e-07)
    x = np.linspace(-3.0, 3.0, 9)
    ref = _ref_ho_prob(rho.full(), x, omega=1.0)
    np.testing.assert_allclose(d_ket.data, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ho_prob_update_omega_scaling_s3_2():
    """Changing omega must change the distribution (non-trivial scaling)."""
    rho = _complex_mixed_rho_s3(d=2, seed=3)
    d1 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-3.0, 3.0], steps=9)
    d2 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=2.0, extent=[-3.0, 3.0], steps=9)
    assert not np.allclose(d1.data, d2.data)
    x = np.linspace(-3.0, 3.0, 9)
    np.testing.assert_allclose(d2.data, _ref_ho_prob(rho.full(), x, omega=2.0), rtol=1e-06, atol=1e-07)

def test_qsc_r2_ho_wavefunction_update_complex_ket_s3_3():
    """Wavefunction of a complex superposition must match reference."""
    psi = _complex_ket_s3(d=3, seed=5)
    x = np.linspace(-3.0, 3.0, 9)
    omega = 1.0
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=[-3.0, 3.0], steps=9)
    ref = np.zeros(len(x), dtype=complex)
    for n in range(3):
        phi_n = (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), np.sqrt(omega) * x)
        ref += phi_n * psi.full()[n, 0]
    np.testing.assert_allclose(wf.data, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(wf.data.imag)) > 0.0001

def test_qsc_r2_ho_wavefunction_probability_consistency_s3_4():
    """|wavefunction|^2 must equal the probability function for a pure state."""
    psi = _complex_ket_s3(d=3, seed=13)
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3.0, 3.0], steps=9)
    prob = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-3.0, 3.0], steps=9)
    np.testing.assert_allclose(np.abs(wf.data) ** 2, prob.data.real, rtol=1e-06, atol=1e-07)

def test_qsc_r2_distribution_marginal_and_project_s3_5():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(5, 7)) + 1j * rng.normal(size=(5, 7))
    xvecs = [np.linspace(-1, 1, 5), np.linspace(-2, 2, 7)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = dist.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0), rtol=1e-12, atol=1e-12)
    assert len(m0.xvecs) == 1
    np.testing.assert_allclose(m0.xvecs[0], xvecs[0])
    assert m0.xlabels == ['x']
    m1 = dist.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m1.xvecs[0], xvecs[1])
    assert m1.xlabels == ['y']
    p0 = dist.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p0.xvecs[0], xvecs[0])
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1.xvecs[0], xvecs[1])

def test_qsc_r2_two_mode_quadrature_psi_vs_rho_s3_6():
    """update_psi and update_rho must agree for a pure state."""
    rng = np.random.default_rng(21)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(4, 1), dims=[[2, 2], [1]])
    rho = ket2dm(psi)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    d_psi = TwoModeQuadratureCorrelation(state=psi, theta1=0.3, theta2=0.7, extent=extent, steps=steps)
    d_rho = TwoModeQuadratureCorrelation(state=rho, theta1=0.3, theta2=0.7, extent=extent, steps=steps)
    np.testing.assert_allclose(d_psi.data, d_rho.data, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(d_psi.data.imag)) < 1e-10
    assert np.all(d_psi.data.real >= -1e-10)

def test_qsc_r2_two_mode_quadrature_theta_dependence_s3_7():
    """Changing theta1/theta2 must change the distribution for a complex state."""
    rng = np.random.default_rng(22)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(4, 1), dims=[[2, 2], [1]])
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    d1 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    d2 = TwoModeQuadratureCorrelation(state=psi, theta1=0.5, theta2=0.9, extent=extent, steps=steps)
    assert not np.allclose(d1.data, d2.data)

def test_qsc_r2_two_mode_quadrature_update_dispatch_s3_8():
    """update() must dispatch to update_psi for kets and update_rho for operators."""
    rng = np.random.default_rng(23)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(4, 1), dims=[[2, 2], [1]])
    rho = ket2dm(psi)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 5
    d = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.4, extent=extent, steps=steps)
    d.update(psi)
    data_psi = d.data.copy()
    d.update(rho)
    data_rho = d.data.copy()
    np.testing.assert_allclose(data_psi, data_rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_visualize_3d_raises_s3_9():
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()
