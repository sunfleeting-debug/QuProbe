# === Segment 0 ===
"""Deterministic unit tests for the installed ``qutip.distributions`` module.

The tests import symbols exclusively from the real installed package
``qutip.distributions`` (never from ``target_source_readonly.py``).

The suite is self-contained and fast: heavy distribution computations are run
on small grids, and randomness (none is required) is avoided entirely.
"""
import importlib.util
import typing
import numpy as np
import pytest
import qutip
import qutip.distributions as distributions
from qutip.distributions import Distribution, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, TwoModeQuadratureCorrelation
MATPLOTLIB_AVAILABLE = importlib.util.find_spec('matplotlib') is not None
_DEFAULT_ATOL = 1e-12
_DEFAULT_RTOL = 1e-09

def assert_allclose(actual, desired, atol=_DEFAULT_ATOL, rtol=_DEFAULT_RTOL):
    """Convenience wrapper around numpy's array comparison."""
    np.testing.assert_allclose(np.asarray(actual), np.asarray(desired), atol=atol, rtol=rtol)

def two_mode_vacuum():
    return qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))

class RecordingAxes1D:
    """Minimal stand-in for a matplotlib Axes used by ``_visualize_1d``."""

    def __init__(self):
        self.plotted = None
        self.xlabel = None
        self.ylabel = None

    def plot(self, *args, **kwargs):
        self.plotted = (args, kwargs)
        return []

    def set_xlabel(self, label, fontsize=None):
        self.xlabel = (label, fontsize)

    def set_ylabel(self, label, fontsize=None):
        self.ylabel = (label, fontsize)

def test_all_exports_exact_s0_1():
    assert distributions.__all__ == ['Distribution', 'HarmonicOscillatorWaveFunction', 'HarmonicOscillatorProbabilityFunction']

def test_all_exports_are_classes_s0_2():
    for name in distributions.__all__:
        assert isinstance(getattr(distributions, name), type)

def test_two_mode_correlation_exists_but_is_not_exported_s0_3():
    assert isinstance(distributions.TwoModeQuadratureCorrelation, type)
    assert 'TwoModeQuadratureCorrelation' not in distributions.__all__

def test_subclass_relationships_s0_4():
    assert issubclass(HarmonicOscillatorWaveFunction, Distribution)
    assert issubclass(HarmonicOscillatorProbabilityFunction, Distribution)
    assert issubclass(TwoModeQuadratureCorrelation, Distribution)

def test_imported_helper_symbols_are_available_s0_5():
    assert distributions.Qobj is qutip.Qobj
    assert distributions.isket is qutip.isket
    assert distributions.ket2dm is qutip.ket2dm
    assert distributions.state_number_index is qutip.state_number_index
    assert callable(distributions.wigner)
    assert callable(distributions.qfunc)

def test_numpy_reexports_s0_6():
    assert distributions.pi is np.pi
    assert distributions.exp is np.exp
    assert distributions.sqrt is np.sqrt

@pytest.mark.skipif(MATPLOTLIB_AVAILABLE, reason='matplotlib is installed')
def test_matplotlib_missing_fallback_aliases_are_typing_any_s0_7():
    assert distributions.Figure is typing.Any
    assert distributions.Axes is typing.Any
    assert distributions.Colormap is typing.Any

def test_distribution_default_construction_s0_8():
    dist = Distribution()
    assert dist.data is None
    assert dist.xvecs == []
    assert dist.xlabels == []
    assert isinstance(dist.xvecs, list)
    assert isinstance(dist.xlabels, list)

def test_distribution_stores_arguments_by_reference_s0_9():
    data = np.ones((2, 2))
    xvecs = [np.arange(2), np.arange(2)]
    xlabels = ['a', 'b']
    dist = Distribution(data, xvecs=xvecs, xlabels=xlabels)
    assert dist.data is data
    assert dist.xvecs is xvecs
    assert dist.xlabels is xlabels

def test_distribution_keyword_construction_s0_10():
    data = np.arange(6).reshape(2, 3)
    dist = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)], xlabels=['x', 'y'])
    assert dist.data.shape == (2, 3)
    assert dist.xlabels == ['x', 'y']

@pytest.fixture
def data2d():
    return np.arange(12, dtype=float).reshape(3, 4)

@pytest.fixture
def dist2d(data2d):
    return Distribution(data=data2d, xvecs=[np.array([0.0, 1.0, 2.0]), np.array([10.0, 11.0, 12.0, 13.0])], xlabels=['x0', 'x1'])

def test_marginal_default_is_axis_zero_s0_11(dist2d, data2d):
    marg = dist2d.marginal()
    assert isinstance(marg, Distribution)
    assert_allclose(marg.data, data2d.mean(axis=0))

def test_marginal_axis_zero_s0_12(dist2d, data2d):
    marg = dist2d.marginal(0)
    assert_allclose(marg.data, data2d.mean(axis=0))
    assert marg.xlabels == ['x0']
    assert len(marg.xvecs) == 1
    assert_allclose(marg.xvecs[0], dist2d.xvecs[0])

def test_marginal_axis_one_s0_13(dist2d, data2d):
    marg = dist2d.marginal(1)
    assert_allclose(marg.data, data2d.mean(axis=1))
    assert marg.xlabels == ['x1']
    assert_allclose(marg.xvecs[0], dist2d.xvecs[1])

def test_marginal_uses_mean_not_sum_s0_14(dist2d, data2d):
    marg = dist2d.marginal(0)
    assert not np.allclose(marg.data, data2d.sum(axis=0))
    assert_allclose(marg.data, data2d.sum(axis=0) / data2d.shape[0])

def test_project_default_is_axis_zero_s0_15(dist2d, data2d):
    proj = dist2d.project()
    assert isinstance(proj, Distribution)
    assert_allclose(proj.data, data2d.max(axis=0))

def test_project_axis_zero_s0_16(dist2d, data2d):
    proj = dist2d.project(0)
    assert_allclose(proj.data, data2d.max(axis=0))
    assert proj.xlabels == ['x0']
    assert_allclose(proj.xvecs[0], dist2d.xvecs[0])

def test_project_axis_one_s0_17(dist2d, data2d):
    proj = dist2d.project(1)
    assert_allclose(proj.data, data2d.max(axis=1))
    assert proj.xlabels == ['x1']
    assert_allclose(proj.xvecs[0], dist2d.xvecs[1])

def test_marginal_and_project_return_new_instances_s0_18(dist2d):
    assert dist2d.marginal() is not dist2d
    assert dist2d.project() is not dist2d

def _patch_private(monkeypatch, name):
    """Replace ``Distribution.<name>`` with a recorder; return the record dict."""
    record = {}

    def fake(self, **kwargs):
        record['kwargs'] = kwargs
        return ('sentinel-fig', 'sentinel-ax')
    monkeypatch.setattr(Distribution, name, fake)
    return record

def test_visualize_default_style_uses_2d_colormap_s0_19(monkeypatch, dist2d):
    record = _patch_private(monkeypatch, '_visualize_2d_colormap')
    out = dist2d.visualize()
    assert out == ('sentinel-fig', 'sentinel-ax')
    assert 'kwargs' in record

def test_visualize_style_colormap_uses_2d_colormap_s0_20(monkeypatch, dist2d):
    record = _patch_private(monkeypatch, '_visualize_2d_colormap')
    dist2d.visualize(style='colormap')
    assert 'kwargs' in record

@pytest.mark.parametrize('style', ['surface', 'SURFACE', 'anything-else'])
def test_visualize_any_non_colormap_style_uses_2d_surface_s0_21(monkeypatch, dist2d, style):
    record = _patch_private(monkeypatch, '_visualize_2d_surface')
    dist2d.visualize(style=style)
    assert 'kwargs' in record

def test_visualize_1d_dispatch_s0_22(monkeypatch):
    dist = Distribution(data=np.array([1.0, 2.0]), xvecs=[np.arange(2)], xlabels=['x'])
    record = _patch_private(monkeypatch, '_visualize_1d')
    out = dist.visualize()
    assert out == ('sentinel-fig', 'sentinel-ax')
    assert 'kwargs' in record

def test_visualize_2d_forwards_all_arguments_s0_23(monkeypatch):
    dist = Distribution(data=np.zeros((2, 2)), xvecs=[np.arange(2), np.arange(2)], xlabels=['x', 'y'])
    record = _patch_private(monkeypatch, '_visualize_2d_colormap')
    sentinel_fig = object()
    sentinel_ax = object()
    dist.visualize(fig=sentinel_fig, ax=sentinel_ax, figsize=(3, 4), colorbar=False, cmap='viridis', show_xlabel=False, show_ylabel=False)
    kwargs = record['kwargs']
    assert kwargs['fig'] is sentinel_fig
    assert kwargs['ax'] is sentinel_ax
    assert kwargs['figsize'] == (3, 4)
    assert kwargs['colorbar'] is False
    assert kwargs['cmap'] == 'viridis'
    assert kwargs['show_xlabel'] is False
    assert kwargs['show_ylabel'] is False

def test_visualize_1d_forwards_only_relevant_arguments_s0_24(monkeypatch):
    dist = Distribution(data=np.array([1.0]), xvecs=[np.arange(1)], xlabels=['x'])
    record = _patch_private(monkeypatch, '_visualize_1d')
    dist.visualize(figsize=(2, 2), show_xlabel=False, show_ylabel=False)
    kwargs = record['kwargs']
    assert kwargs['figsize'] == (2, 2)
    assert kwargs['show_xlabel'] is False
    assert kwargs['show_ylabel'] is False
    assert 'colorbar' not in kwargs
    assert 'cmap' not in kwargs

@pytest.mark.parametrize('ndim', [0, 3, 4])
def test_visualize_unsupported_dimensionality_raises_s0_25(ndim):
    if ndim == 0:
        dist = Distribution()
    else:
        dist = Distribution(data=np.zeros((2,) * ndim), xvecs=[np.arange(2)] * ndim, xlabels=['x'] * ndim)
    with pytest.raises(NotImplementedError, match=f'{ndim} dimensions'):
        dist.visualize()

def test_visualize_1d_draws_line_against_xvecs_s0_26():
    data = np.array([1.0, 2.0, 3.0])
    dist = Distribution(data=data, xvecs=[np.array([0.0, 1.0, 2.0])], xlabels=['pos'])
    ax = RecordingAxes1D()
    fig = object()
    out_fig, out_ax = dist._visualize_1d(fig=fig, ax=ax)
    assert out_fig is fig
    assert out_ax is ax
    args, _ = ax.plotted
    assert_allclose(args[0], dist.xvecs[0])
    assert_allclose(args[1], data)
    assert ax.xlabel == ('pos', 12)
    assert ax.ylabel == ('Marginal distribution', 12)

def test_visualize_1d_honours_label_flags_s0_27():
    dist = Distribution(data=np.array([1.0, 2.0]), xvecs=[np.array([0.0, 1.0])], xlabels=['pos'])
    ax = RecordingAxes1D()
    dist._visualize_1d(fig=object(), ax=ax, show_xlabel=False, show_ylabel=False)
    assert ax.xlabel is None
    assert ax.ylabel is None

class FakeNormalize:

    def __init__(self, vmin, vmax):
        self.vmin = vmin
        self.vmax = vmax

class FakeColors:
    Normalize = FakeNormalize

class FakeMpl:
    colormaps = {'RdBu': 'RdBu-cmap'}
    colors = FakeColors()

class FakeFigure:

    def __init__(self):
        self.colorbar_calls = []

    def colorbar(self, mappable, **kwargs):
        self.colorbar_calls.append((mappable, kwargs))
        return 'colorbar'

class FakeAxes2D:

    def __init__(self):
        self.contourf_call = None
        self.surface_call = None
        self.xlabel = None
        self.ylabel = None

    def contourf(self, *args, **kwargs):
        self.contourf_call = (args, kwargs)
        return 'contour-set'

    def plot_surface(self, *args, **kwargs):
        self.surface_call = (args, kwargs)
        return 'surface-set'

    def set_xlabel(self, label, fontsize=None):
        self.xlabel = (label, fontsize)

    def set_ylabel(self, label, fontsize=None):
        self.ylabel = (label, fontsize)

class FakePlt:

    def __init__(self):
        self.subplots_calls = []
        self.figure_calls = []
        self.next_axes = FakeAxes2D()

    def subplots(self, *args, **kwargs):
        self.subplots_calls.append((args, kwargs))
        return (FakeFigure(), self.next_axes)

    def figure(self, *args, **kwargs):
        self.figure_calls.append((args, kwargs))
        return FakeFigure()

@pytest.fixture
def fake_backend(monkeypatch):
    fake_mpl = FakeMpl()
    fake_plt = FakePlt()
    monkeypatch.setattr(distributions, 'mpl', fake_mpl, raising=False)
    monkeypatch.setattr(distributions, 'plt', fake_plt, raising=False)
    monkeypatch.setattr(distributions, 'Axes3D', lambda fig, **kwargs: fake_plt.next_axes, raising=False)
    return (fake_mpl, fake_plt)

def test_visualize_2d_colormap_body_s0_28(fake_backend):
    _, fake_plt = fake_backend
    xs = np.array([0.0, 1.0, 2.0])
    ys = np.array([-1.0, 0.0, 1.0, 2.0])
    data = np.linspace(-3.0, 5.0, 12).reshape(3, 4)
    dist = Distribution(data=data, xvecs=[xs, ys], xlabels=['x', 'y'])
    fig, ax = dist._visualize_2d_colormap()
    assert isinstance(fig, FakeFigure)
    assert fake_plt.subplots_calls[0][1].get('figsize') == (8, 6)
    args, kwargs = ax.contourf_call
    assert_allclose(args[0], xs)
    assert_allclose(args[1], ys)
    assert_allclose(args[2], data.real)
    assert args[3] == 100
    assert kwargs['norm'].vmin == -5.0
    assert kwargs['norm'].vmax == 5.0
    assert kwargs['cmap'] == 'RdBu-cmap'
    assert ax.xlabel == ('x', 12)
    assert ax.ylabel == ('y', 12)
    assert fig.colorbar_calls[0][0] == 'contour-set'

def test_visualize_2d_colormap_explicit_objects_and_flags_s0_29(fake_backend):
    _, fake_plt = fake_backend
    dist = Distribution(data=np.ones((2, 2)), xvecs=[np.arange(2), np.arange(2)], xlabels=['x', 'y'])
    fig = FakeFigure()
    ax = FakeAxes2D()
    out = dist._visualize_2d_colormap(fig=fig, ax=ax, cmap='custom', colorbar=False, show_xlabel=False, show_ylabel=False)
    assert out == (fig, ax)
    assert fake_plt.subplots_calls == []
    assert ax.contourf_call[1]['cmap'] == 'custom'
    assert ax.contourf_call[1]['norm'].vmin == -1.0
    assert ax.xlabel is None
    assert ax.ylabel is None
    assert fig.colorbar_calls == []

def test_visualize_2d_surface_body_s0_30(fake_backend):
    _, fake_plt = fake_backend
    xs = np.array([0.0, 1.0, 2.0])
    ys = np.array([-1.0, 0.0, 1.0])
    data = np.arange(9, dtype=float).reshape(3, 3)
    dist = Distribution(data=data, xvecs=[xs, ys], xlabels=['x', 'y'])
    fig, ax = dist._visualize_2d_surface()
    assert isinstance(fig, FakeFigure)
    assert fake_plt.figure_calls[0][1].get('figsize') == (8, 6)
    args, kwargs = ax.surface_call
    expected_x, expected_y = np.meshgrid(xs, ys)
    assert_allclose(args[0], expected_x)
    assert_allclose(args[1], expected_y)
    assert_allclose(args[2], data.real)
    assert kwargs['rstride'] == 5
    assert kwargs['cstride'] == 5
    assert kwargs['lw'] == 0.1
    assert kwargs['cmap'] == 'RdBu-cmap'
    assert kwargs['norm'].vmin == -8.0
    assert kwargs['norm'].vmax == 8.0
    assert ax.xlabel == ('x', 12)
    assert ax.ylabel == ('y', 12)
    assert fig.colorbar_calls[0][1]['shrink'] == 0.5

def test_visualize_2d_surface_explicit_objects_and_flags_s0_31(fake_backend):
    _, fake_plt = fake_backend
    dist = Distribution(data=np.eye(2), xvecs=[np.arange(2), np.arange(2)], xlabels=['x', 'y'])
    fig = FakeFigure()
    ax = FakeAxes2D()
    out = dist._visualize_2d_surface(fig=fig, ax=ax, cmap='other', colorbar=False, show_xlabel=False, show_ylabel=False)
    assert out == (fig, ax)
    assert fake_plt.figure_calls == []
    assert ax.surface_call[1]['cmap'] == 'other'
    assert ax.xlabel is None
    assert ax.ylabel is None
    assert fig.colorbar_calls == []

@pytest.mark.skipif(MATPLOTLIB_AVAILABLE, reason='matplotlib is installed')
def test_visualize_requires_matplotlib_when_absent_s0_32():
    dist = Distribution(data=np.zeros((3, 3)), xvecs=[np.arange(3), np.arange(3)], xlabels=['x', 'y'])
    with pytest.raises(NameError):
        dist.visualize()

@pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason='matplotlib is not installed')
def test_visualize_1d_with_matplotlib_s0_33():
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    dist = Distribution(data=np.array([0.0, 1.0, 0.0]), xvecs=[np.linspace(-1, 1, 3)], xlabels=['x'])
    try:
        fig, ax = dist.visualize()
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert ax.get_xlabel() == 'x'
    finally:
        plt.close('all')

@pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason='matplotlib is not installed')
def test_visualize_2d_colormap_with_matplotlib_s0_34():
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    xs = np.linspace(-1, 1, 5)
    dist = Distribution(data=np.outer(xs, xs), xvecs=[xs, xs], xlabels=['x', 'y'])
    try:
        fig, ax = dist.visualize()
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert ax.get_xlabel() == 'x'
        assert ax.get_ylabel() == 'y'
    finally:
        plt.close('all')

def test_tmqc_defaults_s0_35():
    dist = TwoModeQuadratureCorrelation()
    assert isinstance(dist, Distribution)
    assert dist.theta1 == 0.0
    assert dist.theta2 == 0.0
    assert dist.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']
    assert len(dist.xvecs) == 2
    assert len(dist.xvecs[0]) == 250
    assert len(dist.xvecs[1]) == 250
    assert dist.xvecs[0][0] == -5.0
    assert dist.xvecs[0][-1] == 5.0
    assert not hasattr(dist, 'data')

def test_tmqc_custom_extent_and_steps_s0_36():
    dist = TwoModeQuadratureCorrelation(extent=[[-1, 2], [-3, 4]], steps=7)
    assert len(dist.xvecs[0]) == 7
    assert len(dist.xvecs[1]) == 7
    assert dist.xvecs[0][0] == -1.0
    assert dist.xvecs[0][-1] == 2.0
    assert dist.xvecs[1][0] == -3.0
    assert dist.xvecs[1][-1] == 4.0

def test_tmqc_stores_angles_s0_37():
    dist = TwoModeQuadratureCorrelation(theta1=0.3, theta2=1.1)
    assert dist.theta1 == 0.3
    assert dist.theta2 == 1.1

def test_tmqc_construction_with_ket_populates_real_data_s0_38():
    dist = TwoModeQuadratureCorrelation(two_mode_vacuum(), steps=8, extent=[[-2, 2], [-2, 2]])
    assert dist.data.shape == (8, 8)
    assert np.isrealobj(dist.data)
    assert np.all(dist.data >= 0)

def test_tmqc_update_dispatches_kets_to_update_psi_s0_39(monkeypatch):
    calls = {}
    monkeypatch.setattr(TwoModeQuadratureCorrelation, 'update_psi', lambda self, s: calls.setdefault('psi', s))
    monkeypatch.setattr(TwoModeQuadratureCorrelation, 'update_rho', lambda self, s: calls.setdefault('rho', s))
    dist = TwoModeQuadratureCorrelation()
    dist.update(two_mode_vacuum())
    assert 'psi' in calls
    assert 'rho' not in calls

def test_tmqc_update_dispatches_density_matrices_to_update_rho_s0_40(monkeypatch):
    calls = {}
    monkeypatch.setattr(TwoModeQuadratureCorrelation, 'update_psi', lambda self, s: calls.setdefault('psi', s))
    monkeypatch.setattr(TwoModeQuadratureCorrelation, 'update_rho', lambda self, s: calls.setdefault('rho', s))
    dist = TwoModeQuadratureCorrelation()
    dist.update(qutip.ket2dm(two_mode_vacuum()))
    assert 'rho' in calls
    assert 'psi' not in calls

def test_tmqc_vacuum_psi_matches_analytic_gaussian_s0_41():
    steps = 9
    dist = TwoModeQuadratureCorrelation(two_mode_vacuum(), steps=steps, extent=[[-3, 3], [-3, 3]])
    x1, x2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    expected = np.exp(-(x1 ** 2 + x2 ** 2)) / np.pi
    assert_allclose(dist.data, expected, atol=1e-14, rtol=1e-12)

def test_tmqc_vacuum_rho_matches_analytic_gaussian_s0_42():
    dist = TwoModeQuadratureCorrelation(qutip.ket2dm(two_mode_vacuum()), steps=9, extent=[[-3, 3], [-3, 3]])
    x1, x2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    expected = np.exp(-(x1 ** 2 + x2 ** 2)) / np.pi
    assert_allclose(dist.data, expected, atol=1e-14, rtol=1e-12)

def test_tmqc_psi_data_is_normalised_s0_43():
    dist = TwoModeQuadratureCorrelation(two_mode_vacuum(), steps=201, extent=[[-8, 8], [-8, 8]])
    integral = np.trapezoid(np.trapezoid(dist.data, dist.xvecs[1], axis=1), dist.xvecs[0])
    assert integral == pytest.approx(1.0, abs=1e-06)

def test_tmqc_fock_state_is_theta_independent_s0_44():
    state = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    ref = TwoModeQuadratureCorrelation(state, steps=10, extent=[[-2, 2], [-2, 2]])
    rotated = TwoModeQuadratureCorrelation(state, theta1=0.7, theta2=-1.2, steps=10, extent=[[-2, 2], [-2, 2]])
    assert_allclose(ref.data, rotated.data, atol=1e-14, rtol=1e-10)

def test_tmqc_superposition_depends_on_theta_s0_45():
    state = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    ref = TwoModeQuadratureCorrelation(state, steps=16, extent=[[-2, 2], [-2, 2]])
    rotated = TwoModeQuadratureCorrelation(state, theta1=np.pi / 2, steps=16, extent=[[-2, 2], [-2, 2]])
    assert not np.allclose(ref.data, rotated.data)

def test_tmqc_rho_pure_state_matches_psi_result_s0_46():
    state = two_mode_vacuum()
    psi_result = TwoModeQuadratureCorrelation(state, steps=10, extent=[[-2, 2], [-2, 2]])
    rho_result = TwoModeQuadratureCorrelation(qutip.ket2dm(state), steps=10, extent=[[-2, 2], [-2, 2]])
    assert np.iscomplexobj(rho_result.data)
    assert_allclose(rho_result.data, psi_result.data, atol=1e-14, rtol=1e-10)

def test_tmqc_excited_two_mode_state_shape_and_positivity_s0_47():
    state = qutip.tensor(qutip.basis(3, 1), qutip.basis(3, 2))
    dist = TwoModeQuadratureCorrelation(state, steps=6, extent=[[-2, 2], [-2, 2]])
    assert dist.data.shape == (6, 6)
    assert np.all(dist.data >= 0)

def test_tmqc_rho_matches_psi_for_excited_state_s0_48():
    state = qutip.tensor(qutip.basis(3, 1), qutip.basis(3, 2))
    psi_result = TwoModeQuadratureCorrelation(state, steps=6, extent=[[-2, 2], [-2, 2]]).data
    rho_result = TwoModeQuadratureCorrelation(qutip.ket2dm(state), steps=6, extent=[[-2, 2], [-2, 2]]).data
    assert_allclose(rho_result, psi_result, atol=1e-14, rtol=1e-09)

def test_tmqc_mixed_state_is_convex_combination_s0_49():
    s00 = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    s11 = qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))
    rho = 0.5 * qutip.ket2dm(s00) + 0.5 * qutip.ket2dm(s11)
    kwargs = dict(steps=10, extent=[[-2, 2], [-2, 2]])
    mixed = TwoModeQuadratureCorrelation(rho, **kwargs).data
    p00 = TwoModeQuadratureCorrelation(s00, **kwargs).data
    p11 = TwoModeQuadratureCorrelation(s11, **kwargs).data
    assert_allclose(mixed, 0.5 * p00 + 0.5 * p11, atol=1e-14, rtol=1e-10)

def test_tmqc_update_psi_can_be_called_directly_s0_50():
    dist = TwoModeQuadratureCorrelation(steps=8, extent=[[-2, 2], [-2, 2]])
    assert not hasattr(dist, 'data')
    dist.update_psi(two_mode_vacuum())
    assert dist.data.shape == (8, 8)

def test_tmqc_update_rho_can_be_called_directly_s0_51():
    dist = TwoModeQuadratureCorrelation(steps=8, extent=[[-2, 2], [-2, 2]])
    dist.update_rho(qutip.ket2dm(two_mode_vacuum()))
    assert dist.data.shape == (8, 8)
    assert np.iscomplexobj(dist.data)

def test_tmqc_theta2_changes_superposition_s0_52():
    state = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    ref = TwoModeQuadratureCorrelation(state, steps=16, extent=[[-2, 2], [-2, 2]])
    rotated = TwoModeQuadratureCorrelation(state, theta2=np.pi / 2, steps=16, extent=[[-2, 2], [-2, 2]])
    assert not np.allclose(ref.data, rotated.data)

def test_tmqc_coherent_superposition_is_normalised_s0_53():
    state = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    dist = TwoModeQuadratureCorrelation(state, steps=201, extent=[[-8, 8], [-8, 8]])
    integral = np.trapezoid(np.trapezoid(dist.data, dist.xvecs[1], axis=1), dist.xvecs[0])
    assert integral == pytest.approx(1.0, abs=1e-05)

def test_howf_defaults_s0_54():
    dist = HarmonicOscillatorWaveFunction()
    assert isinstance(dist, Distribution)
    assert dist.omega == 1.0
    assert dist.xlabels == ['$x$']
    assert len(dist.xvecs) == 1
    assert len(dist.xvecs[0]) == 250
    assert dist.xvecs[0][0] == -5.0
    assert dist.xvecs[0][-1] == 5.0
    assert not hasattr(dist, 'data')

def test_howf_custom_extent_steps_omega_s0_55():
    dist = HarmonicOscillatorWaveFunction(omega=2.5, extent=[-2, 3], steps=11)
    assert dist.omega == 2.5
    assert len(dist.xvecs[0]) == 11
    assert dist.xvecs[0][0] == -2.0
    assert dist.xvecs[0][-1] == 3.0

def test_howf_vacuum_matches_ground_state_s0_56():
    dist = HarmonicOscillatorWaveFunction(qutip.basis(4, 0), extent=[-4, 4], steps=41)
    x = dist.xvecs[0]
    expected = np.pi ** (-0.25) * np.exp(-x ** 2 / 2.0)
    assert_allclose(dist.data, expected, atol=1e-14, rtol=1e-12)

def test_howf_first_excited_matches_analytic_s0_57():
    dist = HarmonicOscillatorWaveFunction(qutip.basis(4, 1), extent=[-4, 4], steps=41)
    x = dist.xvecs[0]
    expected = np.pi ** (-0.25) * np.sqrt(2.0) * x * np.exp(-x ** 2 / 2.0)
    assert_allclose(dist.data, expected, atol=1e-14, rtol=1e-11)

def test_howf_superposition_is_linear_combination_s0_58():
    kwargs = dict(extent=[-4, 4], steps=41)
    w0 = HarmonicOscillatorWaveFunction(qutip.basis(4, 0), **kwargs).data
    w1 = HarmonicOscillatorWaveFunction(qutip.basis(4, 1), **kwargs).data
    psi = (qutip.basis(4, 0) + qutip.basis(4, 1)).unit()
    combined = HarmonicOscillatorWaveFunction(psi, **kwargs).data
    c0 = psi.full()[0, 0]
    c1 = psi.full()[1, 0]
    assert_allclose(combined, c0 * w0 + c1 * w1, atol=1e-13, rtol=1e-10)

def test_howf_omega_scales_by_fourth_root_s0_59():
    kwargs = dict(extent=[-4, 4], steps=21)
    base = HarmonicOscillatorWaveFunction(qutip.basis(4, 0), omega=1.0, **kwargs).data
    scaled = HarmonicOscillatorWaveFunction(qutip.basis(4, 0), omega=16.0, **kwargs).data
    assert_allclose(scaled, 16.0 ** 0.25 * base, atol=1e-12, rtol=1e-10)

def test_howf_data_is_complex_vector_s0_60():
    dist = HarmonicOscillatorWaveFunction(qutip.basis(3, 0), steps=7)
    assert dist.data.shape == (7,)
    assert np.iscomplexobj(dist.data)

def test_howf_wavefunction_is_normalised_s0_61():
    dist = HarmonicOscillatorWaveFunction(qutip.basis(5, 2), extent=[-10, 10], steps=2001)
    integral = np.trapezoid(np.abs(dist.data) ** 2, dist.xvecs[0])
    assert integral == pytest.approx(1.0, abs=1e-06)

def test_howf_distinct_fock_states_are_orthogonal_s0_62():
    kwargs = dict(extent=[-10, 10], steps=2001)
    w0 = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), **kwargs).data
    w1 = HarmonicOscillatorWaveFunction(qutip.basis(5, 1), **kwargs).data
    overlap = np.trapezoid(np.conjugate(w0) * w1, np.linspace(-10, 10, 2001))
    assert abs(overlap) < 1e-06

def test_howf_update_can_be_called_directly_s0_63():
    dist = HarmonicOscillatorWaveFunction(steps=9)
    assert not hasattr(dist, 'data')
    dist.update(qutip.basis(3, 0))
    assert dist.data.shape == (9,)

def test_howf_second_excited_matches_analytic_s0_64():
    dist = HarmonicOscillatorWaveFunction(qutip.basis(4, 2), extent=[-4, 4], steps=41)
    x = dist.xvecs[0]
    expected = np.pi ** (-0.25) * (4.0 * x ** 2 - 2.0) / np.sqrt(8.0) * np.exp(-x ** 2 / 2.0)
    assert_allclose(dist.data, expected, atol=1e-13, rtol=1e-10)

def test_howf_update_recomputes_data_in_place_s0_65():
    dist = HarmonicOscillatorWaveFunction(qutip.basis(4, 0), extent=[-4, 4], steps=21)
    first = dist.data.copy()
    dist.update(qutip.basis(4, 1))
    assert not np.allclose(dist.data, first)
    assert dist.data.shape == (21,)

def test_howf_multielement_arraylike_constructor_raises_value_error_s0_66():
    with pytest.raises(ValueError):
        HarmonicOscillatorWaveFunction(np.zeros(3))

def test_howf_plain_list_input_raises_attribute_error_s0_67():
    with pytest.raises(AttributeError):
        HarmonicOscillatorWaveFunction([[1.0], [0.0]])

def test_hopf_defaults_s0_68():
    dist = HarmonicOscillatorProbabilityFunction()
    assert isinstance(dist, Distribution)
    assert dist.omega == 1.0
    assert dist.xlabels == ['$x$']
    assert len(dist.xvecs) == 1
    assert len(dist.xvecs[0]) == 250
    assert not hasattr(dist, 'data')

def test_hopf_custom_extent_steps_omega_s0_69():
    dist = HarmonicOscillatorProbabilityFunction(omega=3.0, extent=[-1, 1], steps=5)
    assert dist.omega == 3.0
    assert len(dist.xvecs[0]) == 5
    assert dist.xvecs[0][0] == -1.0
    assert dist.xvecs[0][-1] == 1.0

def test_hopf_vacuum_matches_analytic_s0_70():
    dist = HarmonicOscillatorProbabilityFunction(qutip.ket2dm(qutip.basis(4, 0)), extent=[-4, 4], steps=41)
    x = dist.xvecs[0]
    expected = np.pi ** (-0.5) * np.exp(-x ** 2)
    assert_allclose(dist.data.real, expected, atol=1e-14, rtol=1e-12)
    assert_allclose(dist.data.imag, 0.0, atol=1e-14)

def test_hopf_first_excited_matches_analytic_s0_71():
    dist = HarmonicOscillatorProbabilityFunction(qutip.ket2dm(qutip.basis(4, 1)), extent=[-4, 4], steps=41)
    x = dist.xvecs[0]
    expected = np.pi ** (-0.5) * 2.0 * x ** 2 * np.exp(-x ** 2)
    assert_allclose(dist.data.real, expected, atol=1e-14, rtol=1e-11)

def test_hopf_ket_input_equivalent_to_density_matrix_input_s0_72():
    ket = qutip.basis(4, 2)
    kwargs = dict(steps=31, extent=[-4, 4])
    from_ket = HarmonicOscillatorProbabilityFunction(ket, **kwargs).data
    from_dm = HarmonicOscillatorProbabilityFunction(qutip.ket2dm(ket), **kwargs).data
    assert_allclose(from_ket, from_dm, atol=1e-14, rtol=1e-12)

def test_hopf_pure_state_matches_wavefunction_modulus_squared_s0_73():
    ket = (qutip.basis(4, 0) + 2.0 * qutip.basis(4, 1)).unit()
    kwargs = dict(steps=51, extent=[-4, 4])
    wf = HarmonicOscillatorWaveFunction(ket, **kwargs).data
    prob = HarmonicOscillatorProbabilityFunction(ket, **kwargs).data
    assert_allclose(prob, np.abs(wf) ** 2, atol=1e-13, rtol=1e-10)
    assert np.all(prob.real >= -1e-14)

def test_hopf_omega_scales_by_sqrt_s0_74():
    kwargs = dict(steps=21, extent=[-4, 4])
    base = HarmonicOscillatorProbabilityFunction(qutip.ket2dm(qutip.basis(3, 0)), omega=1.0, **kwargs).data
    scaled = HarmonicOscillatorProbabilityFunction(qutip.ket2dm(qutip.basis(3, 0)), omega=4.0, **kwargs).data
    assert_allclose(scaled, 4.0 ** 0.5 * base, atol=1e-12, rtol=1e-10)

def test_hopf_probability_is_normalised_s0_75():
    dist = HarmonicOscillatorProbabilityFunction(qutip.ket2dm(qutip.basis(6, 3)), extent=[-10, 10], steps=2001)
    integral = np.trapezoid(dist.data.real, dist.xvecs[0])
    assert integral == pytest.approx(1.0, abs=1e-06)

def test_hopf_data_is_complex_vector_s0_76():
    dist = HarmonicOscillatorProbabilityFunction(qutip.ket2dm(qutip.basis(3, 0)), steps=7)
    assert dist.data.shape == (7,)
    assert np.iscomplexobj(dist.data)

def test_hopf_mixed_state_is_weighted_sum_s0_77():
    k0 = qutip.ket2dm(qutip.basis(3, 0))
    k2 = qutip.ket2dm(qutip.basis(3, 2))
    rho = 0.7 * k0 + 0.3 * k2
    kwargs = dict(steps=21, extent=[-4, 4])
    mixed = HarmonicOscillatorProbabilityFunction(rho, **kwargs).data
    p0 = HarmonicOscillatorProbabilityFunction(k0, **kwargs).data
    p2 = HarmonicOscillatorProbabilityFunction(k2, **kwargs).data
    assert_allclose(mixed, 0.7 * p0 + 0.3 * p2, atol=1e-13, rtol=1e-10)

def test_hopf_coherent_superposition_differs_from_incoherent_mixture_s0_78():
    k0 = qutip.basis(4, 0)
    k1 = qutip.basis(4, 1)
    kwargs = dict(steps=101, extent=[-4, 4])
    pure = HarmonicOscillatorProbabilityFunction((k0 + k1).unit(), **kwargs).data.real
    mixture = HarmonicOscillatorProbabilityFunction(0.5 * qutip.ket2dm(k0) + 0.5 * qutip.ket2dm(k1), **kwargs).data.real
    assert not np.allclose(pure, mixture)
    assert np.all(pure >= -1e-12)

def test_hopf_update_can_be_called_directly_s0_79():
    dist = HarmonicOscillatorProbabilityFunction(steps=9)
    assert not hasattr(dist, 'data')
    dist.update(qutip.ket2dm(qutip.basis(3, 0)))
    assert dist.data.shape == (9,)

def test_hopf_multielement_arraylike_constructor_raises_value_error_s0_80():
    with pytest.raises(ValueError):
        HarmonicOscillatorProbabilityFunction(np.zeros(3))

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, ket2dm, basis, sigmax, sigmay, sigmaz, tensor
from qutip.distributions import Distribution, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, TwoModeQuadratureCorrelation

def test_qsc_r1_update_psi_exact_quantitative_s1_1():
    """update_psi: exact complex matrix semantics vs first-principles reference."""
    theta1 = 0.37
    theta2 = 0.73
    N = 2
    psi_vec = np.array([0.5, 0.3j, 0.4 * np.exp(1j * np.pi / 3), 0.2], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec, dims=[[N, N], [1, 1]])
    steps = 5
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=[[-2, 2], [-2, 2]], steps=steps)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    from scipy.special import hermite, factorial
    from numpy import pi, exp, sqrt
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = exp(-1j * theta1 * n1) / sqrt(sqrt(pi) * 2 ** n1 * factorial(n1)) * exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = exp(-1j * theta2 * n2) / sqrt(sqrt(pi) * 2 ** n2 * factorial(n2)) * exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi_vec[i]
    ref = np.abs(p) ** 2
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-12)
    assert np.all(dist.data.real >= -1e-12)
    assert np.max(np.abs(dist.data.imag)) < 1e-12

def test_qsc_r1_update_rho_exact_quantitative_s1_2():
    """update_rho: exact complex matrix semantics vs first-principles reference."""
    theta1 = 0.37
    theta2 = 0.73
    N = 2
    rng = np.random.default_rng(7)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[N, N], [N, N]])
    steps = 5
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=[[-2, 2], [-2, 2]], steps=steps)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    from scipy.special import hermite, factorial
    from numpy import pi, exp, sqrt
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = exp(-1j * theta1 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = exp(-1j * theta2 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    ref = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    ref += M1[n1, p1] * M2[n2, p2] * rho_mat[i, j]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r1_distribution_marginal_exact_s1_3():
    """marginal: exact mean along axis, with xvecs/xlabels propagated."""
    data = np.arange(24, dtype=float).reshape(2, 3, 4)
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['a', 'b', 'c']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = d.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0))
    assert m0.xvecs[0] is xvecs[0]
    assert m0.xlabels[0] == 'a'
    m2 = d.marginal(dim=2)
    np.testing.assert_allclose(m2.data, data.mean(axis=2))
    assert m2.xlabels[0] == 'c'

def test_qsc_r1_distribution_project_exact_s1_4():
    """project: exact max along axis."""
    data = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p0 = d.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0))
    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1))

def test_qsc_r1_distribution_visualize_unsupported_dim_s1_5():
    """visualize raises NotImplementedError for >2 dims."""
    d = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_qsc_r1_ho_wavefunction_exact_complex_s1_6():
    """HarmonicOscillatorWaveFunction.update: exact complex wavefunction."""
    omega = 1.7
    psi_vec = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(psi_vec)
    steps = 9
    dist = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=[-2, 2], steps=steps)
    from qutip.distributions import psi_n_single_fock_multiple_position_complex
    x = dist.xvecs[0]
    ref = np.zeros(steps, dtype=complex)
    for n in range(2):
        ref += psi_n_single_fock_multiple_position_complex(n, x.astype(complex)) * psi_vec[n]
    ref *= omega ** 0.25
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-12)
    assert np.max(np.abs(dist.data.imag)) > 1e-06

def test_qsc_r1_ho_wavefunction_omega_scaling_s1_7():
    """omega**0.25 scaling is exact."""
    psi_vec = np.array([1.0, 0.0], dtype=complex)
    psi = Qobj(psi_vec)
    d1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-1, 1], steps=5)
    d2 = HarmonicOscillatorWaveFunction(psi=psi, omega=16.0, extent=[-1, 1], steps=5)
    np.testing.assert_allclose(d2.data, 2.0 * d1.data, rtol=1e-09, atol=1e-12)

def test_qsc_r1_ho_prob_ket_vs_rho_consistency_s1_8():
    """Probability function from ket equals that from its density matrix."""
    psi_vec = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(psi_vec)
    rho = ket2dm(psi)
    omega = 1.2
    d_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=omega, extent=[-2, 2], steps=11)
    d_rho = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-2, 2], steps=11)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-09, atol=1e-12)

def test_qsc_r1_ho_prob_exact_reference_s1_9():
    """Exact reference for HarmonicOscillatorProbabilityFunction.update."""
    omega = 1.3
    rho_mat = np.array([[0.5, 0.2 + 0.1j], [0.2 - 0.1j, 0.5]], dtype=complex)
    rho = Qobj(rho_mat)
    steps = 7
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-2, 2], steps=steps)
    from scipy.special import hermite, factorial
    from numpy import pi, exp, sqrt
    x = dist.xvecs[0]
    M, N = rho.shape
    ref = np.zeros(steps, dtype=complex)
    for m in range(M):
        k_m = (omega / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(N):
            k_n = (omega / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            ref += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r1_twomode_theta_zero_matches_theta_2pi_s1_10():
    """theta and theta+2pi give identical distributions (periodicity)."""
    N = 2
    rng = np.random.default_rng(11)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[N, N], [N, N]])
    d1 = TwoModeQuadratureCorrelation(state=rho, theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=5)
    d2 = TwoModeQuadratureCorrelation(state=rho, theta1=0.37 + 2 * np.pi, theta2=0.73 + 2 * np.pi, extent=[[-2, 2], [-2, 2]], steps=5)
    np.testing.assert_allclose(d1.data, d2.data, rtol=1e-09, atol=1e-12)

def test_qsc_r1_twomode_psi_vs_rho_consistency_s1_11():
    """update_psi and update_rho agree for a pure state."""
    N = 2
    psi_vec = np.array([0.5, 0.3j, 0.4 * np.exp(1j * np.pi / 3), 0.2], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec, dims=[[N, N], [1, 1]])
    rho = ket2dm(psi)
    d_psi = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=5)
    d_rho = TwoModeQuadratureCorrelation(state=rho, theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=5)
    np.testing.assert_allclose(d_psi.data, d_rho.data, rtol=1e-09, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, ket2dm, basis, sigmax, sigmay, sigmaz, tensor
from qutip.distributions import Distribution, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, TwoModeQuadratureCorrelation

def test_qsc_r1_twomode_initialization_no_state_s2_1():
    """Constructor without state leaves data unset (None)."""
    d = TwoModeQuadratureCorrelation(theta1=0.37, theta2=0.73, extent=[[-1, 1], [-1, 1]], steps=4)
    if hasattr(d, 'data'):
        assert d.data is None
    else:
        assert getattr(d, '_data', None) is None
    assert d.theta1 == 0.37
    assert d.theta2 == 0.73
    assert len(d.xvecs) == 2
    assert d.xvecs[0].shape == (4,)

def test_qsc_r1_twomode_update_rho_exact_semantics_s2_2():
    """update_rho must produce the exact two-mode quadrature distribution.

    Contract-safe quantitative assertion: compare against a first-principles
    reference built from Hermite polynomials and the phase factors.
    """
    theta1 = 0.41
    theta2 = 0.29
    N = 2
    rng = np.random.default_rng(7)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[N, N], [N, N]])
    steps = 4
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    dist = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    dist.update_rho(rho)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    from scipy.special import hermite, factorial
    from numpy import pi, exp, sqrt
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = exp(-1j * theta1 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = exp(-1j * theta2 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    ref = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    ref += M1[n1, p1] * M2[n2, p2] * rho_mat[i, j]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r1_twomode_update_psi_exact_semantics_s2_3():
    """update_psi must produce the exact two-mode quadrature distribution.

    Contract-safe quantitative assertion: compare against a first-principles
    reference built from Hermite polynomials and the phase factors, using the
    pure-state density matrix |psi><psi|.
    """
    theta1 = 0.41
    theta2 = 0.29
    N = 2
    rng = np.random.default_rng(11)
    psi_vec = rng.normal(size=(N * N,)) + 1j * rng.normal(size=(N * N,))
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(-1, 1), dims=[[N, N], [1, 1]])
    rho_mat = np.outer(psi_vec, np.conj(psi_vec))
    steps = 4
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    dist = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    dist.update_psi(psi)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    from scipy.special import hermite, factorial
    from numpy import pi, exp, sqrt
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = exp(-1j * theta1 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = exp(-1j * theta2 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    ref = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    ref += M1[n1, p1] * M2[n2, p2] * rho_mat[i, j]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
import qutip.distributions as distributions
from qutip.distributions import Distribution, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, TwoModeQuadratureCorrelation

def test_qsc_r2_ho_prob_hermitian_real_diagonal_consistency_s3_1():
    """For a Hermitian rho, the probability function must be real and
    non-negative (it is a probability density)."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = qutip.Qobj(rho_np, dims=[[3], [3]])
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-4, 4], steps=21)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-10)

def test_qsc_r2_ho_prob_ket_vs_dm_equivalence_s3_2():
    """update() with a ket must equal update() with its density matrix."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = qutip.Qobj(psi, dims=[[2], [1]])
    dm = qutip.ket2dm(ket)
    d_ket = HarmonicOscillatorProbabilityFunction(rho=ket, omega=1.0, extent=[-3, 3], steps=15)
    d_dm = HarmonicOscillatorProbabilityFunction(rho=dm, omega=1.0, extent=[-3, 3], steps=15)
    np.testing.assert_allclose(d_ket.data, d_dm.data, rtol=1e-10, atol=1e-12)

def test_qsc_r2_visualize_3d_raises_notimplemented_s3_3():
    """Boundary contract: 3+ dimensions must raise NotImplementedError."""
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.arange(2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

def test_qsc_r2_ho_wavefunction_fock0_gaussian_s3_4():
    """For |0>, the wavefunction is the ground-state Gaussian times
    omega^{1/4}."""
    omega = 1.0
    xvec = np.linspace(-3, 3, 13)
    ket = qutip.basis(2, 0)
    dist = HarmonicOscillatorWaveFunction(psi=ket, omega=omega, extent=[-3, 3], steps=13)
    ref = (1.0 / np.pi) ** 0.25 * np.exp(-xvec ** 2 / 2.0)
    np.testing.assert_allclose(dist.data, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_ho_wavefunction_superposition_linearity_s3_5():
    """Wavefunction is linear in the ket amplitudes."""
    omega = 1.0
    extent = [-3, 3]
    steps = 15
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = qutip.Qobj(psi, dims=[[2], [1]])
    d_full = HarmonicOscillatorWaveFunction(psi=ket, omega=omega, extent=extent, steps=steps)
    d0 = HarmonicOscillatorWaveFunction(psi=qutip.basis(2, 0), omega=omega, extent=extent, steps=steps)
    d1 = HarmonicOscillatorWaveFunction(psi=qutip.basis(2, 1), omega=omega, extent=extent, steps=steps)
    ref = psi[0] * d0.data + psi[1] * d1.data
    np.testing.assert_allclose(d_full.data, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_ho_wavefunction_omega_scaling_s3_6():
    """data scales as omega^{1/4}."""
    extent = [-2, 2]
    steps = 11
    ket = qutip.basis(2, 0)
    d1 = HarmonicOscillatorWaveFunction(psi=ket, omega=1.0, extent=extent, steps=steps)
    d16 = HarmonicOscillatorWaveFunction(psi=ket, omega=16.0, extent=extent, steps=steps)
    np.testing.assert_allclose(d16.data, 2.0 * d1.data, rtol=1e-10, atol=1e-12)

def test_qsc_r2_tmqc_psi_vacuum_gaussian_s3_7():
    """For |00>, the two-mode quadrature distribution is a product of
    Gaussians: |psi_0(X1)|^2 |psi_0(X2)|^2."""
    steps = 9
    extent = [[-2, 2], [-2, 2]]
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    g1 = 1.0 / np.sqrt(np.sqrt(np.pi)) * np.exp(-X1 ** 2 / 2.0)
    g2 = 1.0 / np.sqrt(np.sqrt(np.pi)) * np.exp(-X2 ** 2 / 2.0)
    ref = np.abs(g1 * g2) ** 2
    np.testing.assert_allclose(dist.data, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_tmqc_psi_vs_rho_equivalence_s3_8():
    """update_psi and update_rho must agree for a pure state."""
    steps = 7
    extent = [[-2, 2], [-2, 2]]
    psi_np = np.zeros(4, dtype=complex)
    psi_np[0] = 0.6
    psi_np[3] = 0.8 * np.exp(1j * np.pi / 3)
    psi = qutip.Qobj(psi_np, dims=[[2, 2], [1]])
    rho = qutip.ket2dm(psi)
    d_psi = TwoModeQuadratureCorrelation(state=psi, theta1=0.3, theta2=0.7, extent=extent, steps=steps)
    d_rho = TwoModeQuadratureCorrelation(state=rho, theta1=0.3, theta2=0.7, extent=extent, steps=steps)
    np.testing.assert_allclose(d_psi.data, d_rho.data, rtol=1e-10, atol=1e-12)

def test_qsc_r2_tmqc_theta_phase_sensitivity_s3_9():
    """Changing theta1 must change the distribution for a phase-rich state."""
    steps = 7
    extent = [[-2, 2], [-2, 2]]
    psi_np = np.zeros(4, dtype=complex)
    psi_np[0] = 0.6
    psi_np[3] = 0.8 * np.exp(1j * np.pi / 3)
    psi = qutip.Qobj(psi_np, dims=[[2, 2], [1]])
    d_a = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    d_b = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    assert not np.allclose(d_a.data, d_b.data, rtol=1e-06, atol=1e-08)

def test_qsc_r2_tmqc_update_dispatch_ket_and_rho_s3_10():
    """update() must dispatch to update_psi for kets and update_rho for
    density matrices, producing identical results for a pure state."""
    steps = 7
    extent = [[-2, 2], [-2, 2]]
    psi_np = np.zeros(4, dtype=complex)
    psi_np[0] = 0.6
    psi_np[3] = 0.8 * np.exp(1j * np.pi / 3)
    psi = qutip.Qobj(psi_np, dims=[[2, 2], [1]])
    rho = qutip.ket2dm(psi)
    d1 = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.4, extent=extent, steps=steps)
    d1.update(psi)
    d2 = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.4, extent=extent, steps=steps)
    d2.update(rho)
    np.testing.assert_allclose(d1.data, d2.data, rtol=1e-10, atol=1e-12)

def test_qsc_r2_tmqc_normalization_approximate_s3_11():
    """The two-mode quadrature distribution integrates to 1 (Riemann sum
    on a sufficiently wide grid)."""
    steps = 41
    extent = [[-6, 6], [-6, 6]]
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    dx1 = x1[1] - x1[0]
    dx2 = x2[1] - x2[0]
    total = np.sum(dist.data.real) * dx1 * dx2
    np.testing.assert_allclose(total, 1.0, rtol=0.001, atol=0.001)
