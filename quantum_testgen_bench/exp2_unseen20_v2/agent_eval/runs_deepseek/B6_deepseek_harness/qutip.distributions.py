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
from qutip.distributions import (
    Distribution,
    HarmonicOscillatorProbabilityFunction,
    HarmonicOscillatorWaveFunction,
    TwoModeQuadratureCorrelation,
)

# The source module falls back to ``typing.Any`` when matplotlib is missing.
MATPLOTLIB_AVAILABLE = importlib.util.find_spec("matplotlib") is not None

_DEFAULT_ATOL = 1e-12
_DEFAULT_RTOL = 1e-9


def assert_allclose(actual, desired, atol=_DEFAULT_ATOL, rtol=_DEFAULT_RTOL):
    """Convenience wrapper around numpy's array comparison."""
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(desired), atol=atol, rtol=rtol
    )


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


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------


def test_all_exports_exact():
    assert distributions.__all__ == [
        "Distribution",
        "HarmonicOscillatorWaveFunction",
        "HarmonicOscillatorProbabilityFunction",
    ]


def test_all_exports_are_classes():
    for name in distributions.__all__:
        assert isinstance(getattr(distributions, name), type)


def test_two_mode_correlation_exists_but_is_not_exported():
    assert isinstance(distributions.TwoModeQuadratureCorrelation, type)
    assert "TwoModeQuadratureCorrelation" not in distributions.__all__


def test_subclass_relationships():
    assert issubclass(HarmonicOscillatorWaveFunction, Distribution)
    assert issubclass(HarmonicOscillatorProbabilityFunction, Distribution)
    assert issubclass(TwoModeQuadratureCorrelation, Distribution)


def test_imported_helper_symbols_are_available():
    assert distributions.Qobj is qutip.Qobj
    assert distributions.isket is qutip.isket
    assert distributions.ket2dm is qutip.ket2dm
    assert distributions.state_number_index is qutip.state_number_index
    assert callable(distributions.wigner)
    assert callable(distributions.qfunc)


def test_numpy_reexports():
    assert distributions.pi is np.pi
    assert distributions.exp is np.exp
    assert distributions.sqrt is np.sqrt


@pytest.mark.skipif(MATPLOTLIB_AVAILABLE, reason="matplotlib is installed")
def test_matplotlib_missing_fallback_aliases_are_typing_any():
    assert distributions.Figure is typing.Any
    assert distributions.Axes is typing.Any
    assert distributions.Colormap is typing.Any


# ---------------------------------------------------------------------------
# Distribution: construction, marginal, project
# ---------------------------------------------------------------------------


def test_distribution_default_construction():
    dist = Distribution()
    assert dist.data is None
    assert dist.xvecs == []
    assert dist.xlabels == []
    assert isinstance(dist.xvecs, list)
    assert isinstance(dist.xlabels, list)


def test_distribution_stores_arguments_by_reference():
    data = np.ones((2, 2))
    xvecs = [np.arange(2), np.arange(2)]
    xlabels = ["a", "b"]
    dist = Distribution(data, xvecs=xvecs, xlabels=xlabels)
    assert dist.data is data
    assert dist.xvecs is xvecs
    assert dist.xlabels is xlabels


def test_distribution_keyword_construction():
    data = np.arange(6).reshape(2, 3)
    dist = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                        xlabels=["x", "y"])
    assert dist.data.shape == (2, 3)
    assert dist.xlabels == ["x", "y"]


@pytest.fixture
def data2d():
    return np.arange(12, dtype=float).reshape(3, 4)


@pytest.fixture
def dist2d(data2d):
    return Distribution(
        data=data2d,
        xvecs=[np.array([0.0, 1.0, 2.0]), np.array([10.0, 11.0, 12.0, 13.0])],
        xlabels=["x0", "x1"],
    )


def test_marginal_default_is_axis_zero(dist2d, data2d):
    marg = dist2d.marginal()
    assert isinstance(marg, Distribution)
    assert_allclose(marg.data, data2d.mean(axis=0))


def test_marginal_axis_zero(dist2d, data2d):
    marg = dist2d.marginal(0)
    assert_allclose(marg.data, data2d.mean(axis=0))
    # The source keeps the coordinate/label at index ``dim``.
    assert marg.xlabels == ["x0"]
    assert len(marg.xvecs) == 1
    assert_allclose(marg.xvecs[0], dist2d.xvecs[0])


def test_marginal_axis_one(dist2d, data2d):
    marg = dist2d.marginal(1)
    assert_allclose(marg.data, data2d.mean(axis=1))
    assert marg.xlabels == ["x1"]
    assert_allclose(marg.xvecs[0], dist2d.xvecs[1])


def test_marginal_uses_mean_not_sum(dist2d, data2d):
    marg = dist2d.marginal(0)
    assert not np.allclose(marg.data, data2d.sum(axis=0))
    assert_allclose(marg.data, data2d.sum(axis=0) / data2d.shape[0])


def test_project_default_is_axis_zero(dist2d, data2d):
    proj = dist2d.project()
    assert isinstance(proj, Distribution)
    assert_allclose(proj.data, data2d.max(axis=0))


def test_project_axis_zero(dist2d, data2d):
    proj = dist2d.project(0)
    assert_allclose(proj.data, data2d.max(axis=0))
    # The source keeps the coordinate/label at index ``dim``.
    assert proj.xlabels == ["x0"]
    assert_allclose(proj.xvecs[0], dist2d.xvecs[0])


def test_project_axis_one(dist2d, data2d):
    proj = dist2d.project(1)
    assert_allclose(proj.data, data2d.max(axis=1))
    assert proj.xlabels == ["x1"]
    assert_allclose(proj.xvecs[0], dist2d.xvecs[1])


def test_marginal_and_project_return_new_instances(dist2d):
    assert dist2d.marginal() is not dist2d
    assert dist2d.project() is not dist2d


# ---------------------------------------------------------------------------
# Distribution.visualize dispatch (matplotlib-independent)
# ---------------------------------------------------------------------------


def _patch_private(monkeypatch, name):
    """Replace ``Distribution.<name>`` with a recorder; return the record dict."""
    record = {}

    def fake(self, **kwargs):
        record["kwargs"] = kwargs
        return ("sentinel-fig", "sentinel-ax")

    monkeypatch.setattr(Distribution, name, fake)
    return record


def test_visualize_default_style_uses_2d_colormap(monkeypatch, dist2d):
    record = _patch_private(monkeypatch, "_visualize_2d_colormap")
    out = dist2d.visualize()
    assert out == ("sentinel-fig", "sentinel-ax")
    assert "kwargs" in record


def test_visualize_style_colormap_uses_2d_colormap(monkeypatch, dist2d):
    record = _patch_private(monkeypatch, "_visualize_2d_colormap")
    dist2d.visualize(style="colormap")
    assert "kwargs" in record


@pytest.mark.parametrize("style", ["surface", "SURFACE", "anything-else"])
def test_visualize_any_non_colormap_style_uses_2d_surface(monkeypatch, dist2d, style):
    record = _patch_private(monkeypatch, "_visualize_2d_surface")
    dist2d.visualize(style=style)
    assert "kwargs" in record


def test_visualize_1d_dispatch(monkeypatch):
    dist = Distribution(data=np.array([1.0, 2.0]),
                        xvecs=[np.arange(2)], xlabels=["x"])
    record = _patch_private(monkeypatch, "_visualize_1d")
    out = dist.visualize()
    assert out == ("sentinel-fig", "sentinel-ax")
    assert "kwargs" in record


def test_visualize_2d_forwards_all_arguments(monkeypatch):
    dist = Distribution(data=np.zeros((2, 2)),
                        xvecs=[np.arange(2), np.arange(2)],
                        xlabels=["x", "y"])
    record = _patch_private(monkeypatch, "_visualize_2d_colormap")
    sentinel_fig = object()
    sentinel_ax = object()
    dist.visualize(fig=sentinel_fig, ax=sentinel_ax, figsize=(3, 4),
                   colorbar=False, cmap="viridis", show_xlabel=False,
                   show_ylabel=False)
    kwargs = record["kwargs"]
    assert kwargs["fig"] is sentinel_fig
    assert kwargs["ax"] is sentinel_ax
    assert kwargs["figsize"] == (3, 4)
    assert kwargs["colorbar"] is False
    assert kwargs["cmap"] == "viridis"
    assert kwargs["show_xlabel"] is False
    assert kwargs["show_ylabel"] is False


def test_visualize_1d_forwards_only_relevant_arguments(monkeypatch):
    dist = Distribution(data=np.array([1.0]),
                        xvecs=[np.arange(1)], xlabels=["x"])
    record = _patch_private(monkeypatch, "_visualize_1d")
    dist.visualize(figsize=(2, 2), show_xlabel=False, show_ylabel=False)
    kwargs = record["kwargs"]
    assert kwargs["figsize"] == (2, 2)
    assert kwargs["show_xlabel"] is False
    assert kwargs["show_ylabel"] is False
    assert "colorbar" not in kwargs
    assert "cmap" not in kwargs


@pytest.mark.parametrize("ndim", [0, 3, 4])
def test_visualize_unsupported_dimensionality_raises(ndim):
    if ndim == 0:
        dist = Distribution()
    else:
        dist = Distribution(data=np.zeros((2,) * ndim),
                            xvecs=[np.arange(2)] * ndim,
                            xlabels=["x"] * ndim)
    with pytest.raises(NotImplementedError, match=f"{ndim} dimensions"):
        dist.visualize()


# ---------------------------------------------------------------------------
# Distribution private 1D renderer (driven with a lightweight fake Axes)
# ---------------------------------------------------------------------------


def test_visualize_1d_draws_line_against_xvecs():
    data = np.array([1.0, 2.0, 3.0])
    dist = Distribution(data=data, xvecs=[np.array([0.0, 1.0, 2.0])],
                        xlabels=["pos"])
    ax = RecordingAxes1D()
    fig = object()
    out_fig, out_ax = dist._visualize_1d(fig=fig, ax=ax)
    assert out_fig is fig
    assert out_ax is ax
    args, _ = ax.plotted
    assert_allclose(args[0], dist.xvecs[0])
    assert_allclose(args[1], data)
    assert ax.xlabel == ("pos", 12)
    assert ax.ylabel == ("Marginal distribution", 12)


def test_visualize_1d_honours_label_flags():
    dist = Distribution(data=np.array([1.0, 2.0]),
                        xvecs=[np.array([0.0, 1.0])], xlabels=["pos"])
    ax = RecordingAxes1D()
    dist._visualize_1d(fig=object(), ax=ax, show_xlabel=False, show_ylabel=False)
    assert ax.xlabel is None
    assert ax.ylabel is None


# --- Drive the 2D renderer bodies with a lightweight fake backend -----------
# This works whether or not matplotlib is actually installed because the
# module globals used by the private renderers are monkeypatched.


class FakeNormalize:
    def __init__(self, vmin, vmax):
        self.vmin = vmin
        self.vmax = vmax


class FakeColors:
    Normalize = FakeNormalize


class FakeMpl:
    colormaps = {"RdBu": "RdBu-cmap"}
    colors = FakeColors()


class FakeFigure:
    def __init__(self):
        self.colorbar_calls = []

    def colorbar(self, mappable, **kwargs):
        self.colorbar_calls.append((mappable, kwargs))
        return "colorbar"


class FakeAxes2D:
    def __init__(self):
        self.contourf_call = None
        self.surface_call = None
        self.xlabel = None
        self.ylabel = None

    def contourf(self, *args, **kwargs):
        self.contourf_call = (args, kwargs)
        return "contour-set"

    def plot_surface(self, *args, **kwargs):
        self.surface_call = (args, kwargs)
        return "surface-set"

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
        return FakeFigure(), self.next_axes

    def figure(self, *args, **kwargs):
        self.figure_calls.append((args, kwargs))
        return FakeFigure()


@pytest.fixture
def fake_backend(monkeypatch):
    fake_mpl = FakeMpl()
    fake_plt = FakePlt()
    monkeypatch.setattr(distributions, "mpl", fake_mpl, raising=False)
    monkeypatch.setattr(distributions, "plt", fake_plt, raising=False)
    monkeypatch.setattr(
        distributions, "Axes3D",
        lambda fig, **kwargs: fake_plt.next_axes, raising=False,
    )
    return fake_mpl, fake_plt


def test_visualize_2d_colormap_body(fake_backend):
    _, fake_plt = fake_backend
    xs = np.array([0.0, 1.0, 2.0])
    ys = np.array([-1.0, 0.0, 1.0, 2.0])
    data = np.linspace(-3.0, 5.0, 12).reshape(3, 4)
    dist = Distribution(data=data, xvecs=[xs, ys], xlabels=["x", "y"])

    fig, ax = dist._visualize_2d_colormap()

    assert isinstance(fig, FakeFigure)
    assert fake_plt.subplots_calls[0][1].get("figsize") == (8, 6)
    args, kwargs = ax.contourf_call
    assert_allclose(args[0], xs)
    assert_allclose(args[1], ys)
    assert_allclose(args[2], data.real)
    assert args[3] == 100
    assert kwargs["norm"].vmin == -5.0
    assert kwargs["norm"].vmax == 5.0
    assert kwargs["cmap"] == "RdBu-cmap"
    assert ax.xlabel == ("x", 12)
    assert ax.ylabel == ("y", 12)
    assert fig.colorbar_calls[0][0] == "contour-set"


def test_visualize_2d_colormap_explicit_objects_and_flags(fake_backend):
    _, fake_plt = fake_backend
    dist = Distribution(data=np.ones((2, 2)),
                        xvecs=[np.arange(2), np.arange(2)],
                        xlabels=["x", "y"])
    fig = FakeFigure()
    ax = FakeAxes2D()
    out = dist._visualize_2d_colormap(fig=fig, ax=ax, cmap="custom",
                                      colorbar=False, show_xlabel=False,
                                      show_ylabel=False)
    assert out == (fig, ax)
    assert fake_plt.subplots_calls == []
    assert ax.contourf_call[1]["cmap"] == "custom"
    assert ax.contourf_call[1]["norm"].vmin == -1.0
    assert ax.xlabel is None
    assert ax.ylabel is None
    assert fig.colorbar_calls == []


def test_visualize_2d_surface_body(fake_backend):
    _, fake_plt = fake_backend
    xs = np.array([0.0, 1.0, 2.0])
    ys = np.array([-1.0, 0.0, 1.0])
    data = np.arange(9, dtype=float).reshape(3, 3)
    dist = Distribution(data=data, xvecs=[xs, ys], xlabels=["x", "y"])

    fig, ax = dist._visualize_2d_surface()

    assert isinstance(fig, FakeFigure)
    assert fake_plt.figure_calls[0][1].get("figsize") == (8, 6)
    args, kwargs = ax.surface_call
    expected_x, expected_y = np.meshgrid(xs, ys)
    assert_allclose(args[0], expected_x)
    assert_allclose(args[1], expected_y)
    assert_allclose(args[2], data.real)
    assert kwargs["rstride"] == 5
    assert kwargs["cstride"] == 5
    assert kwargs["lw"] == 0.1
    assert kwargs["cmap"] == "RdBu-cmap"
    assert kwargs["norm"].vmin == -8.0
    assert kwargs["norm"].vmax == 8.0
    assert ax.xlabel == ("x", 12)
    assert ax.ylabel == ("y", 12)
    assert fig.colorbar_calls[0][1]["shrink"] == 0.5


def test_visualize_2d_surface_explicit_objects_and_flags(fake_backend):
    _, fake_plt = fake_backend
    dist = Distribution(data=np.eye(2),
                        xvecs=[np.arange(2), np.arange(2)],
                        xlabels=["x", "y"])
    fig = FakeFigure()
    ax = FakeAxes2D()
    out = dist._visualize_2d_surface(fig=fig, ax=ax, cmap="other",
                                     colorbar=False, show_xlabel=False,
                                     show_ylabel=False)
    assert out == (fig, ax)
    assert fake_plt.figure_calls == []
    assert ax.surface_call[1]["cmap"] == "other"
    assert ax.xlabel is None
    assert ax.ylabel is None
    assert fig.colorbar_calls == []


@pytest.mark.skipif(MATPLOTLIB_AVAILABLE, reason="matplotlib is installed")
def test_visualize_requires_matplotlib_when_absent():
    dist = Distribution(data=np.zeros((3, 3)),
                        xvecs=[np.arange(3), np.arange(3)],
                        xlabels=["x", "y"])
    with pytest.raises(NameError):
        dist.visualize()


@pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason="matplotlib is not installed")
def test_visualize_1d_with_matplotlib():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    dist = Distribution(data=np.array([0.0, 1.0, 0.0]),
                        xvecs=[np.linspace(-1, 1, 3)], xlabels=["x"])
    try:
        fig, ax = dist.visualize()
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert ax.get_xlabel() == "x"
    finally:
        plt.close("all")


@pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason="matplotlib is not installed")
def test_visualize_2d_colormap_with_matplotlib():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    xs = np.linspace(-1, 1, 5)
    dist = Distribution(data=np.outer(xs, xs),
                        xvecs=[xs, xs], xlabels=["x", "y"])
    try:
        fig, ax = dist.visualize()
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert ax.get_xlabel() == "x"
        assert ax.get_ylabel() == "y"
    finally:
        plt.close("all")


# ---------------------------------------------------------------------------
# TwoModeQuadratureCorrelation
# ---------------------------------------------------------------------------


def test_tmqc_defaults():
    dist = TwoModeQuadratureCorrelation()
    assert isinstance(dist, Distribution)
    assert dist.theta1 == 0.0
    assert dist.theta2 == 0.0
    assert dist.xlabels == [r"$X_1(\theta_1)$", r"$X_2(\theta_2)$"]
    assert len(dist.xvecs) == 2
    assert len(dist.xvecs[0]) == 250
    assert len(dist.xvecs[1]) == 250
    assert dist.xvecs[0][0] == -5.0
    assert dist.xvecs[0][-1] == 5.0
    assert not hasattr(dist, "data")


def test_tmqc_custom_extent_and_steps():
    dist = TwoModeQuadratureCorrelation(extent=[[-1, 2], [-3, 4]], steps=7)
    assert len(dist.xvecs[0]) == 7
    assert len(dist.xvecs[1]) == 7
    assert dist.xvecs[0][0] == -1.0
    assert dist.xvecs[0][-1] == 2.0
    assert dist.xvecs[1][0] == -3.0
    assert dist.xvecs[1][-1] == 4.0


def test_tmqc_stores_angles():
    dist = TwoModeQuadratureCorrelation(theta1=0.3, theta2=1.1)
    assert dist.theta1 == 0.3
    assert dist.theta2 == 1.1


def test_tmqc_construction_with_ket_populates_real_data():
    dist = TwoModeQuadratureCorrelation(
        two_mode_vacuum(), steps=8, extent=[[-2, 2], [-2, 2]]
    )
    assert dist.data.shape == (8, 8)
    assert np.isrealobj(dist.data)
    assert np.all(dist.data >= 0)


def test_tmqc_update_dispatches_kets_to_update_psi(monkeypatch):
    calls = {}
    monkeypatch.setattr(
        TwoModeQuadratureCorrelation, "update_psi",
        lambda self, s: calls.setdefault("psi", s),
    )
    monkeypatch.setattr(
        TwoModeQuadratureCorrelation, "update_rho",
        lambda self, s: calls.setdefault("rho", s),
    )
    dist = TwoModeQuadratureCorrelation()
    dist.update(two_mode_vacuum())
    assert "psi" in calls
    assert "rho" not in calls


def test_tmqc_update_dispatches_density_matrices_to_update_rho(monkeypatch):
    calls = {}
    monkeypatch.setattr(
        TwoModeQuadratureCorrelation, "update_psi",
        lambda self, s: calls.setdefault("psi", s),
    )
    monkeypatch.setattr(
        TwoModeQuadratureCorrelation, "update_rho",
        lambda self, s: calls.setdefault("rho", s),
    )
    dist = TwoModeQuadratureCorrelation()
    dist.update(qutip.ket2dm(two_mode_vacuum()))
    assert "rho" in calls
    assert "psi" not in calls


def test_tmqc_vacuum_psi_matches_analytic_gaussian():
    steps = 9
    dist = TwoModeQuadratureCorrelation(
        two_mode_vacuum(), steps=steps, extent=[[-3, 3], [-3, 3]]
    )
    x1, x2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    expected = np.exp(-(x1 ** 2 + x2 ** 2)) / np.pi
    assert_allclose(dist.data, expected, atol=1e-14, rtol=1e-12)


def test_tmqc_vacuum_rho_matches_analytic_gaussian():
    dist = TwoModeQuadratureCorrelation(
        qutip.ket2dm(two_mode_vacuum()), steps=9, extent=[[-3, 3], [-3, 3]]
    )
    x1, x2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    expected = np.exp(-(x1 ** 2 + x2 ** 2)) / np.pi
    assert_allclose(dist.data, expected, atol=1e-14, rtol=1e-12)


def test_tmqc_psi_data_is_normalised():
    dist = TwoModeQuadratureCorrelation(
        two_mode_vacuum(), steps=201, extent=[[-8, 8], [-8, 8]]
    )
    integral = np.trapezoid(
        np.trapezoid(dist.data, dist.xvecs[1], axis=1), dist.xvecs[0]
    )
    assert integral == pytest.approx(1.0, abs=1e-6)


def test_tmqc_fock_state_is_theta_independent():
    state = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    ref = TwoModeQuadratureCorrelation(state, steps=10, extent=[[-2, 2], [-2, 2]])
    rotated = TwoModeQuadratureCorrelation(
        state, theta1=0.7, theta2=-1.2, steps=10, extent=[[-2, 2], [-2, 2]]
    )
    assert_allclose(ref.data, rotated.data, atol=1e-14, rtol=1e-10)


def test_tmqc_superposition_depends_on_theta():
    state = (
        qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
        + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))
    ).unit()
    ref = TwoModeQuadratureCorrelation(state, steps=16, extent=[[-2, 2], [-2, 2]])
    rotated = TwoModeQuadratureCorrelation(
        state, theta1=np.pi / 2, steps=16, extent=[[-2, 2], [-2, 2]]
    )
    assert not np.allclose(ref.data, rotated.data)


def test_tmqc_rho_pure_state_matches_psi_result():
    state = two_mode_vacuum()
    psi_result = TwoModeQuadratureCorrelation(
        state, steps=10, extent=[[-2, 2], [-2, 2]]
    )
    rho_result = TwoModeQuadratureCorrelation(
        qutip.ket2dm(state), steps=10, extent=[[-2, 2], [-2, 2]]
    )
    assert np.iscomplexobj(rho_result.data)
    assert_allclose(rho_result.data, psi_result.data, atol=1e-14, rtol=1e-10)


def test_tmqc_excited_two_mode_state_shape_and_positivity():
    state = qutip.tensor(qutip.basis(3, 1), qutip.basis(3, 2))
    dist = TwoModeQuadratureCorrelation(state, steps=6, extent=[[-2, 2], [-2, 2]])
    assert dist.data.shape == (6, 6)
    assert np.all(dist.data >= 0)


def test_tmqc_rho_matches_psi_for_excited_state():
    state = qutip.tensor(qutip.basis(3, 1), qutip.basis(3, 2))
    psi_result = TwoModeQuadratureCorrelation(
        state, steps=6, extent=[[-2, 2], [-2, 2]]
    ).data
    rho_result = TwoModeQuadratureCorrelation(
        qutip.ket2dm(state), steps=6, extent=[[-2, 2], [-2, 2]]
    ).data
    assert_allclose(rho_result, psi_result, atol=1e-14, rtol=1e-9)


def test_tmqc_mixed_state_is_convex_combination():
    s00 = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    s11 = qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))
    rho = 0.5 * qutip.ket2dm(s00) + 0.5 * qutip.ket2dm(s11)
    kwargs = dict(steps=10, extent=[[-2, 2], [-2, 2]])
    mixed = TwoModeQuadratureCorrelation(rho, **kwargs).data
    p00 = TwoModeQuadratureCorrelation(s00, **kwargs).data
    p11 = TwoModeQuadratureCorrelation(s11, **kwargs).data
    assert_allclose(mixed, 0.5 * p00 + 0.5 * p11, atol=1e-14, rtol=1e-10)


def test_tmqc_update_psi_can_be_called_directly():
    dist = TwoModeQuadratureCorrelation(steps=8, extent=[[-2, 2], [-2, 2]])
    assert not hasattr(dist, "data")
    dist.update_psi(two_mode_vacuum())
    assert dist.data.shape == (8, 8)


def test_tmqc_update_rho_can_be_called_directly():
    dist = TwoModeQuadratureCorrelation(steps=8, extent=[[-2, 2], [-2, 2]])
    dist.update_rho(qutip.ket2dm(two_mode_vacuum()))
    assert dist.data.shape == (8, 8)
    assert np.iscomplexobj(dist.data)


def test_tmqc_theta2_changes_superposition():
    state = (
        qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
        + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))
    ).unit()
    ref = TwoModeQuadratureCorrelation(state, steps=16, extent=[[-2, 2], [-2, 2]])
    rotated = TwoModeQuadratureCorrelation(
        state, theta2=np.pi / 2, steps=16, extent=[[-2, 2], [-2, 2]]
    )
    assert not np.allclose(ref.data, rotated.data)


def test_tmqc_coherent_superposition_is_normalised():
    state = (
        qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
        + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))
    ).unit()
    dist = TwoModeQuadratureCorrelation(
        state, steps=201, extent=[[-8, 8], [-8, 8]]
    )
    integral = np.trapezoid(
        np.trapezoid(dist.data, dist.xvecs[1], axis=1), dist.xvecs[0]
    )
    assert integral == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# HarmonicOscillatorWaveFunction
# ---------------------------------------------------------------------------


def test_howf_defaults():
    dist = HarmonicOscillatorWaveFunction()
    assert isinstance(dist, Distribution)
    assert dist.omega == 1.0
    assert dist.xlabels == [r"$x$"]
    assert len(dist.xvecs) == 1
    assert len(dist.xvecs[0]) == 250
    assert dist.xvecs[0][0] == -5.0
    assert dist.xvecs[0][-1] == 5.0
    assert not hasattr(dist, "data")


def test_howf_custom_extent_steps_omega():
    dist = HarmonicOscillatorWaveFunction(omega=2.5, extent=[-2, 3], steps=11)
    assert dist.omega == 2.5
    assert len(dist.xvecs[0]) == 11
    assert dist.xvecs[0][0] == -2.0
    assert dist.xvecs[0][-1] == 3.0


def test_howf_vacuum_matches_ground_state():
    dist = HarmonicOscillatorWaveFunction(
        qutip.basis(4, 0), extent=[-4, 4], steps=41
    )
    x = dist.xvecs[0]
    expected = np.pi ** -0.25 * np.exp(-(x ** 2) / 2.0)
    assert_allclose(dist.data, expected, atol=1e-14, rtol=1e-12)


def test_howf_first_excited_matches_analytic():
    dist = HarmonicOscillatorWaveFunction(
        qutip.basis(4, 1), extent=[-4, 4], steps=41
    )
    x = dist.xvecs[0]
    expected = np.pi ** -0.25 * np.sqrt(2.0) * x * np.exp(-(x ** 2) / 2.0)
    assert_allclose(dist.data, expected, atol=1e-14, rtol=1e-11)


def test_howf_superposition_is_linear_combination():
    kwargs = dict(extent=[-4, 4], steps=41)
    w0 = HarmonicOscillatorWaveFunction(qutip.basis(4, 0), **kwargs).data
    w1 = HarmonicOscillatorWaveFunction(qutip.basis(4, 1), **kwargs).data
    psi = (qutip.basis(4, 0) + qutip.basis(4, 1)).unit()
    combined = HarmonicOscillatorWaveFunction(psi, **kwargs).data
    c0 = psi.full()[0, 0]
    c1 = psi.full()[1, 0]
    assert_allclose(combined, c0 * w0 + c1 * w1, atol=1e-13, rtol=1e-10)


def test_howf_omega_scales_by_fourth_root():
    kwargs = dict(extent=[-4, 4], steps=21)
    base = HarmonicOscillatorWaveFunction(
        qutip.basis(4, 0), omega=1.0, **kwargs
    ).data
    scaled = HarmonicOscillatorWaveFunction(
        qutip.basis(4, 0), omega=16.0, **kwargs
    ).data
    assert_allclose(scaled, 16.0 ** 0.25 * base, atol=1e-12, rtol=1e-10)


def test_howf_data_is_complex_vector():
    dist = HarmonicOscillatorWaveFunction(qutip.basis(3, 0), steps=7)
    assert dist.data.shape == (7,)
    assert np.iscomplexobj(dist.data)


def test_howf_wavefunction_is_normalised():
    dist = HarmonicOscillatorWaveFunction(
        qutip.basis(5, 2), extent=[-10, 10], steps=2001
    )
    integral = np.trapezoid(np.abs(dist.data) ** 2, dist.xvecs[0])
    assert integral == pytest.approx(1.0, abs=1e-6)


def test_howf_distinct_fock_states_are_orthogonal():
    kwargs = dict(extent=[-10, 10], steps=2001)
    w0 = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), **kwargs).data
    w1 = HarmonicOscillatorWaveFunction(qutip.basis(5, 1), **kwargs).data
    overlap = np.trapezoid(np.conjugate(w0) * w1, np.linspace(-10, 10, 2001))
    assert abs(overlap) < 1e-6


def test_howf_update_can_be_called_directly():
    dist = HarmonicOscillatorWaveFunction(steps=9)
    assert not hasattr(dist, "data")
    dist.update(qutip.basis(3, 0))
    assert dist.data.shape == (9,)


def test_howf_second_excited_matches_analytic():
    dist = HarmonicOscillatorWaveFunction(
        qutip.basis(4, 2), extent=[-4, 4], steps=41
    )
    x = dist.xvecs[0]
    # Hermite H_2(x) = 4x^2 - 2, normalisation 1/sqrt(2^2 * 2!).
    expected = (
        np.pi ** -0.25 * (4.0 * x ** 2 - 2.0) / np.sqrt(8.0)
        * np.exp(-(x ** 2) / 2.0)
    )
    assert_allclose(dist.data, expected, atol=1e-13, rtol=1e-10)


def test_howf_update_recomputes_data_in_place():
    dist = HarmonicOscillatorWaveFunction(
        qutip.basis(4, 0), extent=[-4, 4], steps=21
    )
    first = dist.data.copy()
    dist.update(qutip.basis(4, 1))
    assert not np.allclose(dist.data, first)
    assert dist.data.shape == (21,)


def test_howf_multielement_arraylike_constructor_raises_value_error():
    # ``if psi:`` is ambiguous for arrays with more than one element.
    with pytest.raises(ValueError):
        HarmonicOscillatorWaveFunction(np.zeros(3))


def test_howf_plain_list_input_raises_attribute_error():
    with pytest.raises(AttributeError):
        HarmonicOscillatorWaveFunction([[1.0], [0.0]])


# ---------------------------------------------------------------------------
# HarmonicOscillatorProbabilityFunction
# ---------------------------------------------------------------------------


def test_hopf_defaults():
    dist = HarmonicOscillatorProbabilityFunction()
    assert isinstance(dist, Distribution)
    assert dist.omega == 1.0
    assert dist.xlabels == [r"$x$"]
    assert len(dist.xvecs) == 1
    assert len(dist.xvecs[0]) == 250
    assert not hasattr(dist, "data")


def test_hopf_custom_extent_steps_omega():
    dist = HarmonicOscillatorProbabilityFunction(omega=3.0, extent=[-1, 1], steps=5)
    assert dist.omega == 3.0
    assert len(dist.xvecs[0]) == 5
    assert dist.xvecs[0][0] == -1.0
    assert dist.xvecs[0][-1] == 1.0


def test_hopf_vacuum_matches_analytic():
    dist = HarmonicOscillatorProbabilityFunction(
        qutip.ket2dm(qutip.basis(4, 0)), extent=[-4, 4], steps=41
    )
    x = dist.xvecs[0]
    expected = np.pi ** -0.5 * np.exp(-(x ** 2))
    assert_allclose(dist.data.real, expected, atol=1e-14, rtol=1e-12)
    assert_allclose(dist.data.imag, 0.0, atol=1e-14)


def test_hopf_first_excited_matches_analytic():
    dist = HarmonicOscillatorProbabilityFunction(
        qutip.ket2dm(qutip.basis(4, 1)), extent=[-4, 4], steps=41
    )
    x = dist.xvecs[0]
    expected = np.pi ** -0.5 * 2.0 * x ** 2 * np.exp(-(x ** 2))
    assert_allclose(dist.data.real, expected, atol=1e-14, rtol=1e-11)


def test_hopf_ket_input_equivalent_to_density_matrix_input():
    ket = qutip.basis(4, 2)
    kwargs = dict(steps=31, extent=[-4, 4])
    from_ket = HarmonicOscillatorProbabilityFunction(ket, **kwargs).data
    from_dm = HarmonicOscillatorProbabilityFunction(qutip.ket2dm(ket), **kwargs).data
    assert_allclose(from_ket, from_dm, atol=1e-14, rtol=1e-12)


def test_hopf_pure_state_matches_wavefunction_modulus_squared():
    ket = (qutip.basis(4, 0) + 2.0 * qutip.basis(4, 1)).unit()
    kwargs = dict(steps=51, extent=[-4, 4])
    wf = HarmonicOscillatorWaveFunction(ket, **kwargs).data
    prob = HarmonicOscillatorProbabilityFunction(ket, **kwargs).data
    assert_allclose(prob, np.abs(wf) ** 2, atol=1e-13, rtol=1e-10)
    assert np.all(prob.real >= -1e-14)


def test_hopf_omega_scales_by_sqrt():
    kwargs = dict(steps=21, extent=[-4, 4])
    base = HarmonicOscillatorProbabilityFunction(
        qutip.ket2dm(qutip.basis(3, 0)), omega=1.0, **kwargs
    ).data
    scaled = HarmonicOscillatorProbabilityFunction(
        qutip.ket2dm(qutip.basis(3, 0)), omega=4.0, **kwargs
    ).data
    assert_allclose(scaled, 4.0 ** 0.5 * base, atol=1e-12, rtol=1e-10)


def test_hopf_probability_is_normalised():
    dist = HarmonicOscillatorProbabilityFunction(
        qutip.ket2dm(qutip.basis(6, 3)), extent=[-10, 10], steps=2001
    )
    integral = np.trapezoid(dist.data.real, dist.xvecs[0])
    assert integral == pytest.approx(1.0, abs=1e-6)


def test_hopf_data_is_complex_vector():
    dist = HarmonicOscillatorProbabilityFunction(
        qutip.ket2dm(qutip.basis(3, 0)), steps=7
    )
    assert dist.data.shape == (7,)
    assert np.iscomplexobj(dist.data)


def test_hopf_mixed_state_is_weighted_sum():
    k0 = qutip.ket2dm(qutip.basis(3, 0))
    k2 = qutip.ket2dm(qutip.basis(3, 2))
    rho = 0.7 * k0 + 0.3 * k2
    kwargs = dict(steps=21, extent=[-4, 4])
    mixed = HarmonicOscillatorProbabilityFunction(rho, **kwargs).data
    p0 = HarmonicOscillatorProbabilityFunction(k0, **kwargs).data
    p2 = HarmonicOscillatorProbabilityFunction(k2, **kwargs).data
    assert_allclose(mixed, 0.7 * p0 + 0.3 * p2, atol=1e-13, rtol=1e-10)


def test_hopf_coherent_superposition_differs_from_incoherent_mixture():
    k0 = qutip.basis(4, 0)
    k1 = qutip.basis(4, 1)
    kwargs = dict(steps=101, extent=[-4, 4])
    pure = HarmonicOscillatorProbabilityFunction(
        (k0 + k1).unit(), **kwargs
    ).data.real
    mixture = HarmonicOscillatorProbabilityFunction(
        0.5 * qutip.ket2dm(k0) + 0.5 * qutip.ket2dm(k1), **kwargs
    ).data.real
    assert not np.allclose(pure, mixture)
    assert np.all(pure >= -1e-12)


def test_hopf_update_can_be_called_directly():
    dist = HarmonicOscillatorProbabilityFunction(steps=9)
    assert not hasattr(dist, "data")
    dist.update(qutip.ket2dm(qutip.basis(3, 0)))
    assert dist.data.shape == (9,)


def test_hopf_multielement_arraylike_constructor_raises_value_error():
    with pytest.raises(ValueError):
        HarmonicOscillatorProbabilityFunction(np.zeros(3))
