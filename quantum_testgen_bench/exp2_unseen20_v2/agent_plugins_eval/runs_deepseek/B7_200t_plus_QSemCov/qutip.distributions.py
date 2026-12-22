# === Segment 0 ===
"""Unit tests for qutip.distributions."""
import numpy as np
import pytest
from scipy.special import factorial as sp_factorial
from scipy.special import hermite
import qutip
import qutip.distributions as distributions
from qutip.distributions import Distribution, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, TwoModeQuadratureCorrelation

def _ho_basis_function(n, x):
    """Analytic 1D harmonic oscillator eigenfunction (omega = 1)."""
    norm = 1.0 / np.sqrt(np.sqrt(np.pi) * 2 ** n * sp_factorial(n))
    return norm * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)

class _FakeAxes:
    """Record plotting calls without requiring matplotlib."""

    def __init__(self):
        self.calls = []

    def plot(self, *args, **kwargs):
        self.calls.append(('plot', args, kwargs))
        return []

    def set_xlabel(self, *args, **kwargs):
        self.calls.append(('xlabel', args, kwargs))

    def set_ylabel(self, *args, **kwargs):
        self.calls.append(('ylabel', args, kwargs))

def test_module_all_exports_s0_1():
    assert set(distributions.__all__) == {'Distribution', 'HarmonicOscillatorWaveFunction', 'HarmonicOscillatorProbabilityFunction'}
    for name in distributions.__all__:
        assert hasattr(distributions, name)

def test_subclass_relationships_s0_2():
    assert issubclass(TwoModeQuadratureCorrelation, Distribution)
    assert issubclass(HarmonicOscillatorWaveFunction, Distribution)
    assert issubclass(HarmonicOscillatorProbabilityFunction, Distribution)

def test_distribution_defaults_s0_3():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_init_stores_attributes_s0_4():
    data = np.arange(6.0).reshape(2, 3)
    xvecs = [np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert d.data is data
    assert d.xvecs is xvecs
    assert d.xlabels is xlabels

def test_distribution_marginal_dim0_s0_5():
    data = np.arange(6.0).reshape(2, 3)
    x0, x1 = (np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0]))
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['x', 'y'])
    m = d.marginal(dim=0)
    assert isinstance(m, Distribution)
    np.testing.assert_allclose(m.data, data.mean(axis=0))
    assert len(m.xvecs) == 1 and m.xvecs[0] is x0
    assert m.xlabels == ['x']
    np.testing.assert_allclose(d.data, data)

def test_distribution_marginal_dim1_s0_6():
    data = np.arange(6.0).reshape(2, 3)
    x0, x1 = (np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0]))
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['x', 'y'])
    m = d.marginal(dim=1)
    np.testing.assert_allclose(m.data, data.mean(axis=1))
    assert m.xvecs[0] is x1
    assert m.xlabels == ['y']

def test_distribution_project_dim0_and_1_s0_7():
    data = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    x0, x1 = (np.array([0.0, 1.0]), np.array([10.0, 20.0, 30.0]))
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['a', 'b'])
    p0 = d.project(dim=0)
    np.testing.assert_allclose(p0.data, [4.0, 5.0, 6.0])
    assert p0.xlabels == ['a']
    assert p0.xvecs[0] is x0
    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, [5.0, 6.0])
    assert p1.xlabels == ['b']
    assert p1.xvecs[0] is x1

def test_distribution_marginal_invalid_dim_raises_s0_8():
    data = np.ones((2, 3))
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)], xlabels=['a', 'b'])
    with pytest.raises((np.exceptions.AxisError, IndexError, ValueError)):
        d.marginal(dim=5)
    with pytest.raises((np.exceptions.AxisError, IndexError, ValueError)):
        d.project(dim=5)

def test_distribution_visualize_unsupported_dimensionality_s0_9():
    d = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.arange(2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError, match='3 dimensions'):
        d.visualize()
    d0 = Distribution(data=np.zeros(()), xvecs=[], xlabels=[])
    with pytest.raises(NotImplementedError, match='0 dimensions'):
        d0.visualize()

def test_distribution_visualize_1d_with_supplied_axes_s0_10():
    x = np.linspace(-1, 1, 5)
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0]) + 0j
    d = Distribution(data=data, xvecs=[x], xlabels=['position'])
    fig = object()
    ax = _FakeAxes()
    out_fig, out_ax = d.visualize(fig=fig, ax=ax, show_xlabel=True, show_ylabel=True)
    assert out_fig is fig
    assert out_ax is ax
    kinds = [c[0] for c in ax.calls]
    assert kinds == ['plot', 'xlabel', 'ylabel']
    np.testing.assert_allclose(ax.calls[0][1][0], x)
    np.testing.assert_allclose(ax.calls[0][1][1], data.real)
    assert ax.calls[1][1][0] == 'position'
    assert ax.calls[2][1][0] == 'Marginal distribution'

def test_distribution_visualize_1d_hides_labels_s0_11():
    x = np.linspace(0, 1, 4)
    d = Distribution(data=np.arange(4.0), xvecs=[x], xlabels=['position'])
    fig, ax = (object(), _FakeAxes())
    out_fig, out_ax = d.visualize(fig=fig, ax=ax, show_xlabel=False, show_ylabel=False)
    assert out_fig is fig and out_ax is ax
    assert [c[0] for c in ax.calls] == ['plot']

def test_distribution_visualize_requires_matplotlib_or_fails_s0_12():
    d = Distribution(data=np.arange(4.0), xvecs=[np.linspace(0, 1, 4)], xlabels=['x'])
    if not hasattr(distributions, 'plt'):
        with pytest.raises(NameError):
            d.visualize()
    else:
        import matplotlib
        matplotlib.use('Agg')
        fig, ax = d.visualize()
        assert ax is not None

def test_ho_wavefunction_defaults_without_psi_s0_13():
    hw = HarmonicOscillatorWaveFunction(steps=11)
    assert not hasattr(hw, 'data')
    assert hw.omega == 1.0
    assert hw.xlabels == ['$x$']
    assert len(hw.xvecs) == 1
    np.testing.assert_allclose(hw.xvecs[0], np.linspace(-5, 5, 11))

def test_ho_wavefunction_coordinate_grid_s0_14():
    hw = HarmonicOscillatorWaveFunction(psi=qutip.basis(3, 0), extent=[-2, 4], steps=7)
    np.testing.assert_allclose(hw.xvecs[0], np.linspace(-2, 4, 7))
    assert hw.data.shape == (7,)
    assert np.iscomplexobj(hw.data)

@pytest.mark.parametrize('n', [0, 1, 2, 3, 4])
def test_ho_wavefunction_matches_analytic_s0_15(n):
    psi = qutip.basis(n + 1, n)
    hw = HarmonicOscillatorWaveFunction(psi=psi, extent=[-5, 5], steps=201)
    expected = _ho_basis_function(n, hw.xvecs[0])
    np.testing.assert_allclose(hw.data, expected, atol=1e-12, rtol=1e-12)

def test_ho_wavefunction_is_normalized_numerically_s0_16():
    psi = (qutip.basis(5, 0) + 0.5 * qutip.basis(5, 2)).unit()
    hw = HarmonicOscillatorWaveFunction(psi=psi, extent=[-6, 6], steps=1201)
    integral = np.trapezoid(np.abs(hw.data) ** 2, hw.xvecs[0])
    np.testing.assert_allclose(integral, 1.0, atol=1e-06)

def test_ho_wavefunction_superposition_linearity_s0_17():
    psi_a = qutip.basis(5, 1)
    psi_b = qutip.basis(5, 3)
    wf_a = HarmonicOscillatorWaveFunction(psi=psi_a, steps=101).data
    wf_b = HarmonicOscillatorWaveFunction(psi=psi_b, steps=101).data
    coeff = 0.5 - 0.25j
    psi = qutip.Qobj(np.array((psi_a.full().ravel() + coeff * psi_b.full().ravel())[:, None]), dims=psi_a.dims)
    wf = HarmonicOscillatorWaveFunction(psi=psi, steps=101).data
    np.testing.assert_allclose(wf, wf_a + coeff * wf_b, atol=1e-12)

def test_ho_wavefunction_omega_scales_as_fourth_root_s0_18():
    psi = qutip.basis(4, 2)
    wf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=51).data
    wf4 = HarmonicOscillatorWaveFunction(psi=psi, omega=4.0, steps=51).data
    np.testing.assert_allclose(wf4, 4.0 ** 0.25 * wf1, atol=1e-12)

def test_ho_wavefunction_update_replaces_data_s0_19():
    hw = HarmonicOscillatorWaveFunction(steps=101)
    hw.update(qutip.basis(3, 0))
    first = hw.data.copy()
    hw.update(qutip.basis(3, 1))
    second = hw.data.copy()
    assert first.shape == second.shape
    assert not np.allclose(first, second)
    np.testing.assert_allclose(second, _ho_basis_function(1, hw.xvecs[0]), atol=1e-12)

def test_ho_wavefunction_update_accepts_array_like_s0_20():
    hw = HarmonicOscillatorWaveFunction(steps=41)
    coeffs = np.array([[0.0], [1.0], [0.0]])
    hw.update(coeffs)
    np.testing.assert_allclose(hw.data, _ho_basis_function(1, hw.xvecs[0]), atol=1e-12)

def test_ho_probability_defaults_without_rho_s0_21():
    hp = HarmonicOscillatorProbabilityFunction(steps=9)
    assert not hasattr(hp, 'data')
    assert hp.omega == 1.0
    assert hp.xlabels == ['$x$']
    np.testing.assert_allclose(hp.xvecs[0], np.linspace(-5, 5, 9))

def test_ho_probability_ket_matches_ket2dm_s0_22():
    psi = qutip.basis(2, 1)
    hp_ket = HarmonicOscillatorProbabilityFunction(rho=psi, steps=101)
    hp_rho = HarmonicOscillatorProbabilityFunction(rho=qutip.ket2dm(psi), steps=101)
    np.testing.assert_allclose(hp_ket.data, hp_rho.data, atol=1e-13)

@pytest.mark.parametrize('n', [0, 1, 2, 3])
def test_ho_probability_equals_squared_wavefunction_s0_23(n):
    psi = qutip.basis(n + 1, n)
    hp = HarmonicOscillatorProbabilityFunction(rho=psi, extent=[-5, 5], steps=201)
    expected = _ho_basis_function(n, hp.xvecs[0]) ** 2
    np.testing.assert_allclose(hp.data.real, expected, atol=1e-12)
    np.testing.assert_allclose(hp.data.imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(hp.data, expected, atol=1e-12)

def test_ho_probability_superposition_matches_wavefunction_modulus_s0_24():
    psi = (qutip.basis(6, 1) + 0.3j * qutip.basis(6, 4)).unit()
    steps = 201
    hp = HarmonicOscillatorProbabilityFunction(rho=psi, steps=steps)
    hw = HarmonicOscillatorWaveFunction(psi=psi, steps=steps)
    np.testing.assert_allclose(hp.data, np.abs(hw.data) ** 2, atol=1e-12)

def test_ho_probability_mixed_state_linearity_s0_25():
    p0 = HarmonicOscillatorProbabilityFunction(rho=qutip.basis(2, 0), steps=101).data
    p1 = HarmonicOscillatorProbabilityFunction(rho=qutip.basis(2, 1), steps=101).data
    rho = 0.25 * qutip.ket2dm(qutip.basis(2, 0)) + 0.75 * qutip.ket2dm(qutip.basis(2, 1))
    mixed = HarmonicOscillatorProbabilityFunction(rho=rho, steps=101).data
    np.testing.assert_allclose(mixed, 0.25 * p0 + 0.75 * p1, atol=1e-12)

def test_ho_probability_off_diagonal_coherence_s0_26():
    rho = qutip.Qobj(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex), dims=[[2], [2]])
    hp = HarmonicOscillatorProbabilityFunction(rho=rho, steps=101)
    psi = (qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    hp_pure = HarmonicOscillatorProbabilityFunction(rho=psi, steps=101)
    np.testing.assert_allclose(hp.data, hp_pure.data, atol=1e-12)

def test_ho_probability_omega_scaling_s0_27():
    psi = qutip.basis(3, 1)
    p1 = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, steps=101).data
    p9 = HarmonicOscillatorProbabilityFunction(rho=psi, omega=9.0, steps=101).data
    np.testing.assert_allclose(p9, 3.0 * p1, atol=1e-12)
    x = np.linspace(-5, 5, 101)
    np.testing.assert_allclose(np.trapezoid(p1.real, x), 1.0, atol=1e-06)

def test_ho_probability_expectation_energy_consistency_s0_28():
    n = 2
    hp = HarmonicOscillatorProbabilityFunction(rho=qutip.basis(n + 1, n), extent=[-8, 8], steps=2001)
    x = hp.xvecs[0]
    p = hp.data.real
    x2 = np.trapezoid(x ** 2 * p, x)
    np.testing.assert_allclose(x2, n + 0.5, atol=0.001)

def test_two_mode_defaults_without_state_s0_29():
    t = TwoModeQuadratureCorrelation(steps=5)
    assert not hasattr(t, 'data')
    assert t.theta1 == 0.0
    assert t.theta2 == 0.0
    assert t.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']
    assert len(t.xvecs) == 2
    np.testing.assert_allclose(t.xvecs[0], np.linspace(-5, 5, 5))
    np.testing.assert_allclose(t.xvecs[1], np.linspace(-5, 5, 5))

def test_two_mode_custom_extent_and_theta_s0_30():
    extent = [[-1, 2], [3, 4]]
    t = TwoModeQuadratureCorrelation(theta1=0.3, theta2=-0.7, extent=extent, steps=6)
    np.testing.assert_allclose(t.xvecs[0], np.linspace(-1, 2, 6))
    np.testing.assert_allclose(t.xvecs[1], np.linspace(3, 4, 6))
    assert t.theta1 == 0.3
    assert t.theta2 == -0.7

@pytest.mark.parametrize('n1,n2', [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_two_mode_ket_matches_analytic_product_s0_31(n1, n2):
    N = 2
    state = qutip.basis([N, N], [n1, n2])
    t = TwoModeQuadratureCorrelation(state=state, extent=[[-3, 3], [-3, 3]], steps=13)
    x1, x2 = t.xvecs
    expected = np.outer(_ho_basis_function(n1, x1), _ho_basis_function(n2, x2)).T ** 2
    np.testing.assert_allclose(t.data, expected, atol=1e-12)
    assert t.data.shape == (13, 13)
    assert np.isrealobj(t.data)

def test_two_mode_basis_state_invariant_under_theta_s0_32():
    state = qutip.basis([2, 2], [1, 0])
    t0 = TwoModeQuadratureCorrelation(state=state, extent=[[-3, 3], [-3, 3]], steps=9)
    t1 = TwoModeQuadratureCorrelation(state=state, theta1=1.1, theta2=-2.2, extent=[[-3, 3], [-3, 3]], steps=9)
    np.testing.assert_allclose(t0.data, t1.data, atol=1e-12)

def test_two_mode_superposition_depends_on_theta_s0_33():
    sup = (qutip.basis([2, 2], [0, 0]) + 0.5 * qutip.basis([2, 2], [1, 1])).unit()
    t0 = TwoModeQuadratureCorrelation(state=sup, extent=[[-3, 3], [-3, 3]], steps=11)
    t1 = TwoModeQuadratureCorrelation(state=sup, theta1=np.pi / 2, theta2=np.pi / 2, extent=[[-3, 3], [-3, 3]], steps=11)
    assert not np.allclose(t0.data, t1.data)
    np.testing.assert_allclose(t0.data.sum(), t1.data.sum(), rtol=1e-10)

def test_two_mode_normalization_pure_state_s0_34():
    sup = (qutip.basis([2, 2], [0, 1]) + 0.4j * qutip.basis([2, 2], [1, 0])).unit()
    t = TwoModeQuadratureCorrelation(state=sup, extent=[[-5, 5], [-5, 5]], steps=61)
    integral = np.trapezoid(np.trapezoid(t.data, t.xvecs[1]), t.xvecs[0])
    np.testing.assert_allclose(integral, 1.0, atol=0.01)

def test_two_mode_rho_matches_psi_for_pure_state_s0_35():
    sup = (qutip.basis([2, 2], [0, 1]) + 0.6 * qutip.basis([2, 2], [1, 1])).unit()
    t_psi = TwoModeQuadratureCorrelation(state=sup, extent=[[-3, 3], [-3, 3]], steps=9)
    t_rho = TwoModeQuadratureCorrelation(state=qutip.ket2dm(sup), extent=[[-3, 3], [-3, 3]], steps=9)
    np.testing.assert_allclose(t_psi.data, t_rho.data.real, atol=1e-12)
    np.testing.assert_allclose(t_rho.data.imag, 0.0, atol=1e-12)

def test_two_mode_mixed_rho_linearity_s0_36():
    rho_a = qutip.ket2dm(qutip.basis([2, 2], [1, 0]))
    rho_b = qutip.ket2dm(qutip.basis([2, 2], [0, 1]))
    ta = TwoModeQuadratureCorrelation(state=rho_a, extent=[[-3, 3], [-3, 3]], steps=7)
    tb = TwoModeQuadratureCorrelation(state=rho_b, extent=[[-3, 3], [-3, 3]], steps=7)
    rho = 0.6 * rho_a + 0.4 * rho_b
    tm = TwoModeQuadratureCorrelation(state=rho, extent=[[-3, 3], [-3, 3]], steps=7)
    np.testing.assert_allclose(tm.data, 0.6 * ta.data + 0.4 * tb.data, atol=1e-12)

def test_two_mode_update_dispatch_and_reuse_s0_37():
    t = TwoModeQuadratureCorrelation(extent=[[-3, 3], [-3, 3]], steps=7)
    t.update(qutip.basis([2, 2], [0, 0]))
    first = t.data.copy()
    t.update(qutip.basis([2, 2], [1, 1]))
    second = t.data.copy()
    assert not np.allclose(first, second)
    assert first.shape == second.shape == (7, 7)

def test_two_mode_update_psi_and_update_rho_direct_s0_38():
    state = qutip.basis([2, 2], [0, 1])
    via_psi = TwoModeQuadratureCorrelation(steps=7)
    via_psi.update_psi(state)
    via_rho = TwoModeQuadratureCorrelation(steps=7)
    via_rho.update_rho(qutip.ket2dm(state))
    np.testing.assert_allclose(via_psi.data, via_rho.data.real, atol=1e-12)

def test_two_mode_data_shape_tracks_coordinate_lengths_s0_39():
    t = TwoModeQuadratureCorrelation(state=qutip.basis([2, 2], [0, 0]), extent=[[-1, 1], [-2, 2]], steps=11)
    assert t.data.shape == (11, 11)
    assert t.data[5, 5] > t.data[0, 0]
    assert np.unravel_index(np.argmax(t.data), t.data.shape) == (5, 5)

def test_two_mode_state_number_index_ordering_s0_40():
    state = qutip.basis([2, 2], [0, 1])
    t = TwoModeQuadratureCorrelation(state=state, extent=[[-1, 1], [-1, 1]], steps=11)
    mid = 5
    assert abs(t.data[mid, 0]) < 1e-10
    assert t.data[4, mid] > t.data[mid, mid]
    assert t.data[mid, mid] < 1e-10

def test_visualize_dispatches_to_1d_helper_s0_41(monkeypatch):
    d = Distribution(data=np.arange(4.0), xvecs=[np.arange(4)], xlabels=['x'])
    captured = {}

    def fake_1d(fig=None, ax=None, figsize=(8, 6), show_xlabel=True, show_ylabel=True):
        captured.update(fig=fig, ax=ax, figsize=figsize, show_xlabel=show_xlabel, show_ylabel=show_ylabel)
        return ('fig1', 'ax1')
    monkeypatch.setattr(d, '_visualize_1d', fake_1d)
    out = d.visualize(figsize=(3, 2), show_xlabel=False, show_ylabel=False)
    assert out == ('fig1', 'ax1')
    assert captured == {'fig': None, 'ax': None, 'figsize': (3, 2), 'show_xlabel': False, 'show_ylabel': False}

@pytest.mark.parametrize('style,helper_name', [('colormap', '_visualize_2d_colormap'), ('surface', '_visualize_2d_surface')])
def test_visualize_dispatches_to_2d_helpers_s0_42(monkeypatch, style, helper_name):
    data = np.zeros((2, 2))
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(2)], xlabels=['x', 'y'])
    captured = {}

    def fake(fig=None, ax=None, figsize=(8, 6), colorbar=True, cmap=None, show_xlabel=True, show_ylabel=True):
        captured.update(fig=fig, ax=ax, figsize=figsize, colorbar=colorbar, cmap=cmap, show_xlabel=show_xlabel, show_ylabel=show_ylabel)
        return ('fig2', 'ax2')
    monkeypatch.setattr(d, helper_name, fake)
    fig, ax = (object(), object())
    out = d.visualize(fig=fig, ax=ax, figsize=(4, 5), colorbar=False, cmap='viridis', style=style, show_xlabel=False)
    assert out == ('fig2', 'ax2')
    assert captured['fig'] is fig and captured['ax'] is ax
    assert captured['figsize'] == (4, 5)
    assert captured['colorbar'] is False
    assert captured['cmap'] == 'viridis'
    assert captured['show_xlabel'] is False
    assert captured['show_ylabel'] is True

def test_visualize_2d_default_style_uses_colormap_s0_43(monkeypatch):
    d = Distribution(data=np.zeros((2, 2)), xvecs=[np.arange(2), np.arange(2)], xlabels=['x', 'y'])
    monkeypatch.setattr(d, '_visualize_2d_colormap', lambda **kw: 'cm')
    monkeypatch.setattr(d, '_visualize_2d_surface', lambda **kw: 'surf')
    assert d.visualize() == 'cm'

def test_visualize_without_matplotlib_raises_name_error_s0_44():
    if hasattr(distributions, 'plt'):
        pytest.skip('matplotlib is installed')
    d2 = Distribution(data=np.zeros((2, 2)), xvecs=[np.arange(2), np.arange(2)], xlabels=['x', 'y'])
    with pytest.raises(NameError):
        d2.visualize(fig=object(), ax=object(), style='colormap')
    with pytest.raises(NameError):
        d2.visualize(fig=object(), ax=object(), style='surface')

def test_two_mode_single_mode_dim_state_s0_45():
    state = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    t = TwoModeQuadratureCorrelation(state=state, extent=[[-2, 2], [-2, 2]], steps=5)
    assert t.data.shape == (5, 5)
    assert np.all(t.data >= 0)
    np.testing.assert_allclose(t.data, t.data.T, atol=1e-14)

def test_two_mode_three_level_superposition_normalization_s0_46():
    sup = (qutip.basis([3, 3], [2, 0]) + 1j * qutip.basis([3, 3], [0, 2])).unit()
    t = TwoModeQuadratureCorrelation(state=sup, extent=[[-5, 5], [-5, 5]], steps=61)
    integral = np.trapezoid(np.trapezoid(t.data.real, t.xvecs[1]), t.xvecs[0])
    np.testing.assert_allclose(integral, 1.0, atol=0.02)
    assert np.all(t.data >= -1e-14)

def test_two_mode_phase_rotation_periodicity_s0_47():
    sup = (qutip.basis([2, 2], [0, 1]) + 0.5 * qutip.basis([2, 2], [1, 0])).unit()
    t0 = TwoModeQuadratureCorrelation(state=sup, extent=[[-2, 2], [-2, 2]], steps=9)
    t2pi = TwoModeQuadratureCorrelation(state=sup, theta1=2 * np.pi, theta2=-2 * np.pi, extent=[[-2, 2], [-2, 2]], steps=9)
    np.testing.assert_allclose(t0.data, t2pi.data, atol=1e-12)

def test_ho_wavefunction_complex_coefficient_s0_48():
    n = 1
    coeff = 1j
    psi = qutip.Qobj(np.array([[0.0], [coeff]]), dims=[[2], [1]])
    hw = HarmonicOscillatorWaveFunction(psi=psi, steps=101)
    np.testing.assert_allclose(hw.data, coeff * _ho_basis_function(n, hw.xvecs[0]), atol=1e-12)

def test_ho_wavefunction_odd_state_symmetry_s0_49():
    hw = HarmonicOscillatorWaveFunction(psi=qutip.basis(2, 1), extent=[-5, 5], steps=101)
    np.testing.assert_allclose(hw.data, -hw.data[::-1], atol=1e-12)

def test_ho_wavefunction_even_state_symmetry_s0_50():
    hw = HarmonicOscillatorWaveFunction(psi=qutip.basis(3, 2), extent=[-5, 5], steps=101)
    np.testing.assert_allclose(hw.data, hw.data[::-1], atol=1e-12)

def test_ho_probability_trace_preserving_for_density_matrix_s0_51():
    psi = (qutip.basis(4, 1) + 0.7 * qutip.basis(4, 3)).unit()
    rho = 0.5 * qutip.ket2dm(psi) + 0.5 * qutip.ket2dm(qutip.basis(4, 0))
    hp = HarmonicOscillatorProbabilityFunction(rho=rho, extent=[-7, 7], steps=1001)
    np.testing.assert_allclose(np.trapezoid(hp.data.real, hp.xvecs[0]), 1.0, atol=1e-05)
    assert np.all(hp.data.real >= -1e-14)

def test_base_distribution_subclass_update_not_required_s0_52():
    t = TwoModeQuadratureCorrelation(steps=4)
    assert t.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']
    t.update_rho(qutip.ket2dm(qutip.basis([2, 2], [0, 0])))
    assert t.data.shape == (4, 4)

class _FakeMplColors:

    @staticmethod
    def Normalize(vmin, vmax):
        return ('norm', vmin, vmax)

class _FakeMpl:

    def __init__(self):
        self.colors = _FakeMplColors()
        self.colormaps = {'RdBu': 'RdBu-cmap'}

class _FakeFig:

    def __init__(self):
        self.cbars = []

    def colorbar(self, mappable, **kwargs):
        self.cbars.append((mappable, kwargs))
        return 'cbar'

class _FakeContourAxes(_FakeAxes):

    def contourf(self, X, Y, Z, levels, norm=None, cmap=None):
        self.calls.append(('contourf', (X, Y, Z, levels), {'norm': norm, 'cmap': cmap}))
        return 'cf'

    def plot_surface(self, X, Y, Z, **kwargs):
        self.calls.append(('plot_surface', (X, Y, Z), kwargs))
        return 'surf'

def test_visualize_2d_colormap_helper_with_fakes_s0_53(monkeypatch):
    fake_mpl = _FakeMpl()
    monkeypatch.setattr(distributions, 'mpl', fake_mpl, raising=False)
    x = np.linspace(-1, 1, 3)
    data = np.array([[1.0, -2.0, 0.5], [-1.0, 2.0, -0.5], [0.0, 1.0, -1.0]])
    d = Distribution(data=data, xvecs=[x, x], xlabels=['X', 'Y'])
    fig, ax = (_FakeFig(), _FakeContourAxes())
    out_fig, out_ax = d.visualize(fig=fig, ax=ax, colorbar=True, cmap='viridis')
    assert out_fig is fig and out_ax is ax
    kinds = [c[0] for c in ax.calls]
    assert kinds == ['contourf', 'xlabel', 'ylabel']
    _, args, kwargs = ax.calls[0]
    np.testing.assert_allclose(args[2], data.real)
    assert args[3] == 100
    assert kwargs['norm'] == ('norm', -2.0, 2.0)
    assert kwargs['cmap'] == 'viridis'
    assert len(fig.cbars) == 1
    assert fig.cbars[0][0] == 'cf'

def test_visualize_2d_colormap_helper_no_colorbar_no_labels_s0_54(monkeypatch):
    monkeypatch.setattr(distributions, 'mpl', _FakeMpl(), raising=False)
    x = np.linspace(0, 1, 2)
    d = Distribution(data=np.ones((2, 2)), xvecs=[x, x], xlabels=['X', 'Y'])
    fig, ax = (_FakeFig(), _FakeContourAxes())
    d.visualize(fig=fig, ax=ax, colorbar=False, show_xlabel=False, show_ylabel=False)
    assert [c[0] for c in ax.calls] == ['contourf']
    assert ax.calls[0][2]['cmap'] == 'RdBu-cmap'
    assert fig.cbars == []

def test_visualize_2d_helper_creates_figure_when_missing_s0_55(monkeypatch):
    monkeypatch.setattr(distributions, 'mpl', _FakeMpl(), raising=False)
    created = {}

    class _FakePlt:

        @staticmethod
        def subplots(nrows, ncols, figsize=None):
            created['subplots'] = (nrows, ncols, figsize)
            return (_FakeFig(), _FakeContourAxes())
    monkeypatch.setattr(distributions, 'plt', _FakePlt, raising=False)
    x = np.linspace(0, 1, 2)
    d = Distribution(data=np.ones((2, 2)), xvecs=[x, x], xlabels=['X', 'Y'])
    fig, ax = d.visualize(figsize=(3, 4))
    assert isinstance(fig, _FakeFig)
    assert isinstance(ax, _FakeContourAxes)
    assert created['subplots'] == (1, 1, (3, 4))

def test_visualize_1d_helper_creates_figure_when_missing_s0_56(monkeypatch):
    monkeypatch.setattr(distributions, 'mpl', _FakeMpl(), raising=False)
    created = {}

    class _FakePlt:

        @staticmethod
        def subplots(nrows, ncols, figsize=None):
            created['subplots'] = (nrows, ncols, figsize)
            return (_FakeFig(), _FakeAxes())
    monkeypatch.setattr(distributions, 'plt', _FakePlt, raising=False)
    d = Distribution(data=np.arange(3.0), xvecs=[np.arange(3)], xlabels=['x'])
    fig, ax = d.visualize(figsize=(2, 2))
    assert isinstance(fig, _FakeFig)
    assert isinstance(ax, _FakeAxes)
    assert created['subplots'] == (1, 1, (2, 2))

def test_visualize_2d_surface_helper_with_fakes_s0_57(monkeypatch):
    monkeypatch.setattr(distributions, 'mpl', _FakeMpl(), raising=False)

    class _FakeAxes3D(_FakeContourAxes):

        def __init__(self, fig, azim=None, elev=None):
            super().__init__()
            self.fig = fig
            self.angles = (azim, elev)

    class _FakeFig2(_FakeFig):
        pass

    class _FakePlt:

        @staticmethod
        def figure(figsize=None):
            fig = _FakeFig2()
            fig.figsize = figsize
            return fig
    monkeypatch.setattr(distributions, 'plt', _FakePlt, raising=False)
    monkeypatch.setattr(distributions, 'Axes3D', _FakeAxes3D, raising=False)
    x = np.linspace(-1, 1, 3)
    data = np.array([[1.0, -2.0, 0.5], [-1.0, 2.0, -0.5], [0.0, 1.0, -1.0]])
    d = Distribution(data=data, xvecs=[x, x], xlabels=['X', 'Y'])
    fig, ax = d.visualize(style='surface', figsize=(5, 6))
    assert isinstance(ax, _FakeAxes3D)
    assert ax.fig is fig
    assert fig.figsize == (5, 6)
    assert ax.angles == (-62, 25)
    kinds = [c[0] for c in ax.calls]
    assert kinds == ['plot_surface', 'xlabel', 'ylabel']
    assert ax.calls[0][2]['rstride'] == 5
    assert ax.calls[0][2]['cstride'] == 5
    assert len(fig.cbars) == 1
    assert fig.cbars[0][1]['shrink'] == 0.5
    assert fig.cbars[0][1]['ax'] is ax

def test_two_mode_n1_coupling_only_affects_proper_axis_s0_58():
    state = qutip.basis([2, 2], [1, 0])
    t = TwoModeQuadratureCorrelation(state=state, extent=[[-1, 1], [-1, 1]], steps=11)
    mid = 5
    assert abs(t.data[0, mid]) < 1e-10
    assert t.data[mid, 4] > 0
    assert t.data[mid, mid] < 1e-10

def test_two_mode_extent_is_razor_edge_cases_s0_59():
    t = TwoModeQuadratureCorrelation(state=qutip.basis([2, 2], [0, 0]), extent=[[0, 0], [0, 0]], steps=1)
    assert t.data.shape == (1, 1)
    assert t.data[0, 0] > 0

# === Segment 1 ===
import numpy as np
import pytest
from scipy.special import factorial as sp_factorial
from scipy.special import hermite
import qutip
import qutip.distributions as distributions
from qutip.distributions import Distribution, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, TwoModeQuadratureCorrelation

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
    """Reference harmonic oscillator wavefunction (omega scaling)."""
    pref = (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * sp_factorial(n))
    return pref * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)

def test_qsc_r1_distribution_marginal_and_project_s1_1():
    """Distribution.marginal and .project must reduce along the requested
    axis and preserve the corresponding xvec/xlabel."""
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))
    xvecs = [np.linspace(0, 1, 4), np.linspace(-1, 1, 5)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    marg0 = dist.marginal(dim=0)
    np.testing.assert_allclose(marg0.data, data.mean(axis=0), rtol=1e-06, atol=1e-07)
    assert len(marg0.xvecs) == 1
    np.testing.assert_allclose(marg0.xvecs[0], xvecs[0])
    assert marg0.xlabels == [xlabels[0]]
    marg1 = dist.marginal(dim=1)
    np.testing.assert_allclose(marg1.data, data.mean(axis=1), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(marg1.xvecs[0], xvecs[1])
    assert marg1.xlabels == [xlabels[1]]
    proj0 = dist.project(dim=0)
    np.testing.assert_allclose(proj0.data, data.max(axis=0), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(proj0.xvecs[0], xvecs[0])
    proj1 = dist.project(dim=1)
    np.testing.assert_allclose(proj1.data, data.max(axis=1), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(proj1.xvecs[0], xvecs[1])

def test_qsc_r1_distribution_visualize_not_implemented_s1_2():
    """visualize must raise NotImplementedError for unsupported dims."""
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

def test_qsc_r1_ho_wavefunction_complex_ket_s1_3():
    """HarmonicOscillatorWaveFunction.update must produce the exact
    complex wavefunction for a complex superposition state."""
    d = 3
    psi_np = _complex_ket(d, seed=7)
    psi = qutip.Qobj(psi_np, dims=[[d], [1]])
    x = np.linspace(-3.0, 3.0, 11)
    omega = 1.0
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=[-3.0, 3.0], steps=11)
    ref = np.zeros_like(x, dtype=complex)
    for n in range(d):
        ref += _ho_wavefunction_ref(n, x, omega) * psi_np[n]
    ref *= omega ** 0.25
    np.testing.assert_allclose(wf.data, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(wf.data.imag)) > 0.0001

def test_qsc_r1_ho_probability_ket_matches_dm_s1_4():
    """HarmonicOscillatorProbabilityFunction must give the same result
    for a ket and its density matrix."""
    d = 3
    psi_np = _complex_ket(d, seed=11)
    psi = qutip.Qobj(psi_np, dims=[[d], [1]])
    rho = qutip.ket2dm(psi)
    x = np.linspace(-2.5, 2.5, 9)
    omega = 1.0
    dist_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=omega, extent=[-2.5, 2.5], steps=9)
    dist_dm = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-2.5, 2.5], steps=9)
    np.testing.assert_allclose(dist_ket.data, dist_dm.data, rtol=1e-06, atol=1e-07)
    ref = np.zeros_like(x, dtype=complex)
    for n in range(d):
        ref += _ho_wavefunction_ref(n, x, omega) * psi_np[n]
    ref *= omega ** 0.25
    np.testing.assert_allclose(dist_ket.data, np.abs(ref) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_mode_psi_vs_rho_consistency_s1_5():
    """TwoModeQuadratureCorrelation.update_psi and update_rho must agree
    for a pure two-mode state."""
    N = 2
    d = N * N
    psi_np = _complex_ket(d, seed=21)
    psi = qutip.Qobj(psi_np, dims=[[N, N], [1, 1]])
    rho = qutip.ket2dm(psi)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    theta1, theta2 = (0.37, 0.73)
    dist_psi = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    dist_rho = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    np.testing.assert_allclose(dist_psi.data, dist_rho.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_mode_psi_reference_s1_6():
    """Verify update_psi against a first-principles reference."""
    N = 2
    d = N * N
    psi_np = _complex_ket(d, seed=33)
    psi = qutip.Qobj(psi_np, dims=[[N, N], [1, 1]])
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    theta1, theta2 = (0.37, 0.73)
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * sp_factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * sp_factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = qutip.state_number_index([N, N], [n1, n2])
            p += kn1 * kn2 * psi_np[i]
    ref = np.abs(p) ** 2
    np.testing.assert_allclose(dist.data, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_mode_theta_zero_real_s1_7():
    """With theta1=theta2=0 and a real density matrix, the output must be
    purely real (sanity check on the phase factors)."""
    N = 2
    d = N * N
    rho_np = np.zeros((d, d), dtype=complex)
    rho_np[0, 0] = 0.5
    rho_np[3, 3] = 0.5
    rho_np[0, 3] = 0.25
    rho_np[3, 0] = 0.25
    rho = qutip.Qobj(rho_np, dims=[[N, N], [N, N]])
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)

def test_qsc_r1_ho_probability_omega_scaling_s1_8():
    """Verify the omega^(1/4) prefactor scaling in the probability
    function."""
    d = 2
    rho_np = _complex_mixed_rho(d, seed=5)
    rho = qutip.Qobj(rho_np, dims=[[d], [d]])
    x = np.linspace(-2.0, 2.0, 7)
    omega = 2.0
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-2.0, 2.0], steps=7)
    ref = np.zeros_like(x, dtype=complex)
    for m in range(d):
        k_m = _ho_wavefunction_ref(m, x, omega)
        for n in range(d):
            k_n = _ho_wavefunction_ref(n, x, omega)
            ref += np.conjugate(k_n) * k_m * rho_np[m, n]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
from scipy.special import factorial as sp_factorial
from scipy.special import hermite
import qutip
import qutip.distributions as distributions
from qutip.distributions import Distribution, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, TwoModeQuadratureCorrelation

def _complex_mixed_rho_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _ho_wavefunction_ref_s2(n, x, omega=1.0):
    """Reference harmonic oscillator wavefunction (module convention)."""
    pref = (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * sp_factorial(n))
    return pref * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)

def test_qsc_r1_aic_conjugate_nonzero_imaginary_part_s2_1():
    """L532: np.conjugate(k_n) must NOT collapse to identity.

    The probability function is a real-valued probability density:
    p(x) = sum_{m,n} conj(k_n(x)) k_m(x) rho[m, n].  Because k_n are real
    and rho is Hermitian, the imaginary parts cancel pairwise, so the
    output is real.  We verify the exact real output against a
    first-principles reference and confirm the off-diagonal (conjugate)
    terms genuinely contribute (i.e. the result differs from the
    diagonal-only sum).
    """
    d = 3
    rho_np = _complex_mixed_rho_s2(d, seed=42)
    assert np.max(np.abs(rho_np.imag)) > 0.001
    rho = qutip.Qobj(rho_np, dims=[[d], [d]])
    x = np.linspace(-3.0, 3.0, 11)
    omega = 1.0
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-3.0, 3.0], steps=11)
    ref = np.zeros_like(x, dtype=complex)
    for m in range(d):
        k_m = _ho_wavefunction_ref_s2(m, x, omega)
        for n in range(d):
            k_n = _ho_wavefunction_ref_s2(n, x, omega)
            ref += np.conjugate(k_n) * k_m * rho_np[m, n]
    np.testing.assert_allclose(dist.data, ref.real, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(dist.data.imag)) < 1e-10
    diag_only = np.zeros_like(x, dtype=float)
    for m in range(d):
        k_m = _ho_wavefunction_ref_s2(m, x, omega)
        diag_only += np.abs(k_m) ** 2 * rho_np[m, m].real
    assert np.max(np.abs(dist.data.real - diag_only)) > 0.0001
    assert np.all(dist.data.real >= -1e-10)

def test_qsc_r1_pcv_theta_phase_nonzero_imaginary_s2_2():
    """L359/L363: exp(-1j*theta*(m-n)) must produce a nonzero imaginary
    phase.  Use fractional theta1, theta2 and a complex non-diagonal
    two-mode density matrix, then verify the exact complex output."""
    N = 2
    d = N * N
    rho_np = _complex_mixed_rho_s2(d, seed=123)
    assert np.max(np.abs(rho_np.imag)) > 0.001
    rho = qutip.Qobj(rho_np, dims=[[N, N], [N, N]])
    theta1 = 0.37
    theta2 = 0.73
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * sp_factorial(n) * sp_factorial(m)) * np.exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * sp_factorial(n) * sp_factorial(m)) * np.exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    ref = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = qutip.state_number_index([N, N], [n1, n2])
            for p1 in range(N):
                for p2 in range(N):
                    j = qutip.state_number_index([N, N], [p1, p2])
                    ref += M1[n1, p1] * M2[n2, p2] * rho_np[i, j]
    np.testing.assert_allclose(dist.data, ref.real, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(dist.data.imag)) < 1e-10
    dist_zero = TwoModeQuadratureCorrelation(state=rho, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    assert np.max(np.abs(dist.data.real - dist_zero.data.real)) > 0.0001

def test_qsc_r1_pcv_theta_phase_direct_matrix_check_s2_3():
    """Directly verify the M1/M2 phase factors by comparing the
    distribution for theta=0 vs theta=0.37 on a state with a known
    off-diagonal coherence."""
    N = 2
    d = N * N
    rho_np = np.zeros((d, d), dtype=complex)
    rho_np[0, 0] = 0.5
    rho_np[3, 3] = 0.5
    rho_np[0, 3] = 0.25j
    rho_np[3, 0] = -0.25j
    rho = qutip.Qobj(rho_np, dims=[[N, N], [N, N]])
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    dist_zero = TwoModeQuadratureCorrelation(state=rho, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    dist_phase = TwoModeQuadratureCorrelation(state=rho, theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    assert np.max(np.abs(dist_zero.data.imag)) < 1e-10
    assert np.max(np.abs(dist_phase.data.imag)) < 1e-10
    assert not np.allclose(dist_zero.data, dist_phase.data, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(dist_phase.data.real - dist_zero.data.real)) > 0.0001

# === Segment 3 ===
import numpy as np
import pytest
from scipy.special import factorial as sp_factorial
from scipy.special import hermite
import qutip
import qutip.distributions as distributions
from qutip.distributions import Distribution, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, TwoModeQuadratureCorrelation

def _complex_mixed_rho_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return qutip.Qobj(rho, dims=[[d], [d]])

def _complex_ket_s3(d, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return qutip.Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _ho_basis(x, n, omega=1.0):
    """First-principles harmonic oscillator eigenfunction (real, omega-scaled)."""
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * sp_factorial(n))
    return norm * np.exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), np.sqrt(omega) * x)

def _two_mode_ket(seed=13):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v = v / np.linalg.norm(v)
    return qutip.Qobj(v.reshape(-1, 1), dims=[[2, 2], [1]])

def test_qsc_r2_ho_prob_update_ket_vs_dm_consistency_s3_1():
    """update(ket) must equal update(ket2dm(ket)) for a complex ket."""
    d = 3
    psi = _complex_ket_s3(d, seed=11)
    rho = qutip.ket2dm(psi)
    dist_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-3.0, 3.0], steps=11)
    dist_dm = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-3.0, 3.0], steps=11)
    np.testing.assert_allclose(dist_ket.data, dist_dm.data, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dist_ket.data.imag, 0.0, atol=1e-10)
    assert np.all(dist_ket.data.real >= -1e-10)

def test_qsc_r2_ho_wavefunction_update_complex_ket_oracle_s3_2():
    d = 3
    psi = _complex_ket_s3(d, seed=5)
    psi_np = psi.full()[:, 0]
    xvec = np.linspace(-3.0, 3.0, 11)
    omega = 1.0
    dist = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=[-3.0, 3.0], steps=11)
    ref = np.zeros_like(xvec, dtype=complex)
    for n in range(d):
        ref += _ho_basis(xvec, n, omega) * psi_np[n]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(dist.data.imag)) > 0.0001
    prob = HarmonicOscillatorProbabilityFunction(rho=psi, omega=omega, extent=[-3.0, 3.0], steps=11)
    np.testing.assert_allclose(np.abs(dist.data) ** 2, prob.data.real, rtol=1e-06, atol=1e-07)

def test_qsc_r2_two_mode_update_psi_oracle_s3_3():
    psi = _two_mode_ket(seed=13)
    psi_np = psi.full()[:, 0]
    theta1, theta2 = (0.37, 0.73)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(-2.0, 2.0, steps)
    x2 = np.linspace(-2.0, 2.0, steps)
    X1, X2 = np.meshgrid(x1, x2)
    N = 2
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * sp_factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * sp_factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi_np[i]
    np.testing.assert_allclose(dist.data, np.abs(p) ** 2, rtol=1e-06, atol=1e-07)
    assert np.all(dist.data.real >= -1e-10)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)

def test_qsc_r2_two_mode_update_rho_oracle_s3_4():
    psi = _two_mode_ket(seed=17)
    rho = qutip.ket2dm(psi)
    rho_np = rho.full()
    theta1, theta2 = (0.37, 0.73)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(-2.0, 2.0, steps)
    x2 = np.linspace(-2.0, 2.0, steps)
    X1, X2 = np.meshgrid(x1, x2)
    N = 2
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * sp_factorial(n) * sp_factorial(m)) * np.exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * sp_factorial(n) * sp_factorial(m)) * np.exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p += M1[n1, p1] * M2[n2, p2] * rho_np[i, j]
    np.testing.assert_allclose(dist.data, p, rtol=1e-06, atol=1e-07)
    dist_psi = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    np.testing.assert_allclose(dist.data, dist_psi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_two_mode_update_dispatch_ket_vs_rho_s3_5():
    """update() must dispatch to update_psi for kets and update_rho for operators."""
    psi = _two_mode_ket(seed=19)
    rho = qutip.ket2dm(psi)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 5
    d_ket = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.4, extent=extent, steps=steps)
    d_ket.update(psi)
    d_rho = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.4, extent=extent, steps=steps)
    d_rho.update(rho)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_distribution_visualize_3d_raises_s3_6():
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.arange(2), np.arange(2), np.arange(2)], xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError, match='3 dimensions'):
        dist.visualize()
