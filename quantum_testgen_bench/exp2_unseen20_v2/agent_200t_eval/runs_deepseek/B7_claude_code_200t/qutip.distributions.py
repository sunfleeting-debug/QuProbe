"""Unit tests for qutip.distributions."""

import numpy as np
import pytest
from scipy.special import factorial as sp_factorial
from scipy.special import hermite

import qutip
import qutip.distributions as distributions
from qutip.distributions import (
    Distribution,
    HarmonicOscillatorProbabilityFunction,
    HarmonicOscillatorWaveFunction,
    TwoModeQuadratureCorrelation,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ho_basis_function(n, x):
    """Analytic 1D harmonic oscillator eigenfunction (omega = 1)."""
    norm = 1.0 / np.sqrt(np.sqrt(np.pi) * 2 ** n * sp_factorial(n))
    return norm * np.exp(-(x ** 2) / 2.0) * np.polyval(hermite(n), x)


class _FakeAxes:
    """Record plotting calls without requiring matplotlib."""

    def __init__(self):
        self.calls = []

    def plot(self, *args, **kwargs):
        self.calls.append(("plot", args, kwargs))
        return []

    def set_xlabel(self, *args, **kwargs):
        self.calls.append(("xlabel", args, kwargs))

    def set_ylabel(self, *args, **kwargs):
        self.calls.append(("ylabel", args, kwargs))


# ---------------------------------------------------------------------------
# Module-level API
# ---------------------------------------------------------------------------

def test_module_all_exports():
    assert set(distributions.__all__) == {
        "Distribution",
        "HarmonicOscillatorWaveFunction",
        "HarmonicOscillatorProbabilityFunction",
    }
    for name in distributions.__all__:
        assert hasattr(distributions, name)


def test_subclass_relationships():
    assert issubclass(TwoModeQuadratureCorrelation, Distribution)
    assert issubclass(HarmonicOscillatorWaveFunction, Distribution)
    assert issubclass(HarmonicOscillatorProbabilityFunction, Distribution)


# ---------------------------------------------------------------------------
# Distribution base class
# ---------------------------------------------------------------------------

def test_distribution_defaults():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []


def test_distribution_init_stores_attributes():
    data = np.arange(6.0).reshape(2, 3)
    xvecs = [np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])]
    xlabels = ["x", "y"]
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert d.data is data
    assert d.xvecs is xvecs
    assert d.xlabels is xlabels


def test_distribution_marginal_dim0():
    data = np.arange(6.0).reshape(2, 3)
    x0, x1 = np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=["x", "y"])
    m = d.marginal(dim=0)
    assert isinstance(m, Distribution)
    np.testing.assert_allclose(m.data, data.mean(axis=0))
    assert len(m.xvecs) == 1 and m.xvecs[0] is x0
    assert m.xlabels == ["x"]
    # original untouched
    np.testing.assert_allclose(d.data, data)


def test_distribution_marginal_dim1():
    data = np.arange(6.0).reshape(2, 3)
    x0, x1 = np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=["x", "y"])
    m = d.marginal(dim=1)
    np.testing.assert_allclose(m.data, data.mean(axis=1))
    assert m.xvecs[0] is x1
    assert m.xlabels == ["y"]


def test_distribution_project_dim0_and_1():
    data = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    x0, x1 = np.array([0.0, 1.0]), np.array([10.0, 20.0, 30.0])
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=["a", "b"])
    p0 = d.project(dim=0)
    np.testing.assert_allclose(p0.data, [4.0, 5.0, 6.0])
    assert p0.xlabels == ["a"]
    assert p0.xvecs[0] is x0
    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, [5.0, 6.0])
    assert p1.xlabels == ["b"]
    assert p1.xvecs[0] is x1


def test_distribution_marginal_invalid_dim_raises():
    data = np.ones((2, 3))
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)], xlabels=["a", "b"])
    with pytest.raises((np.exceptions.AxisError, IndexError, ValueError)):
        d.marginal(dim=5)
    with pytest.raises((np.exceptions.AxisError, IndexError, ValueError)):
        d.project(dim=5)


def test_distribution_visualize_unsupported_dimensionality():
    # 3 coordinates -> NotImplementedError regardless of matplotlib presence
    d = Distribution(
        data=np.zeros((2, 2, 2)),
        xvecs=[np.arange(2)] * 3,
        xlabels=["a", "b", "c"],
    )
    with pytest.raises(NotImplementedError, match="3 dimensions"):
        d.visualize()

    d0 = Distribution(data=np.zeros(()), xvecs=[], xlabels=[])
    with pytest.raises(NotImplementedError, match="0 dimensions"):
        d0.visualize()


def test_distribution_visualize_1d_with_supplied_axes():
    x = np.linspace(-1, 1, 5)
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0]) + 0.0j
    d = Distribution(data=data, xvecs=[x], xlabels=["position"])
    fig = object()
    ax = _FakeAxes()
    out_fig, out_ax = d.visualize(fig=fig, ax=ax, show_xlabel=True, show_ylabel=True)
    assert out_fig is fig
    assert out_ax is ax
    kinds = [c[0] for c in ax.calls]
    assert kinds == ["plot", "xlabel", "ylabel"]
    np.testing.assert_allclose(ax.calls[0][1][0], x)
    np.testing.assert_allclose(ax.calls[0][1][1], data.real)
    assert ax.calls[1][1][0] == "position"
    assert ax.calls[2][1][0] == "Marginal distribution"


def test_distribution_visualize_1d_hides_labels():
    x = np.linspace(0, 1, 4)
    d = Distribution(data=np.arange(4.0), xvecs=[x], xlabels=["position"])
    fig, ax = object(), _FakeAxes()
    out_fig, out_ax = d.visualize(fig=fig, ax=ax, show_xlabel=False, show_ylabel=False)
    assert out_fig is fig and out_ax is ax
    assert [c[0] for c in ax.calls] == ["plot"]


def test_distribution_visualize_requires_matplotlib_or_fails():
    # matplotlib is optional in qutip; when missing, visualize must fail cleanly
    # with NameError (plt is undefined), when installed it should work.
    d = Distribution(data=np.arange(4.0), xvecs=[np.linspace(0, 1, 4)],
                     xlabels=["x"])
    if not hasattr(distributions, "plt"):
        with pytest.raises(NameError):
            d.visualize()
    else:  # pragma: no cover - only when matplotlib is installed
        import matplotlib
        matplotlib.use("Agg")
        fig, ax = d.visualize()
        assert ax is not None


# ---------------------------------------------------------------------------
# HarmonicOscillatorWaveFunction
# ---------------------------------------------------------------------------

def test_ho_wavefunction_defaults_without_psi():
    hw = HarmonicOscillatorWaveFunction(steps=11)
    assert not hasattr(hw, "data")
    assert hw.omega == 1.0
    assert hw.xlabels == [r"$x$"]
    assert len(hw.xvecs) == 1
    np.testing.assert_allclose(hw.xvecs[0], np.linspace(-5, 5, 11))


def test_ho_wavefunction_coordinate_grid():
    hw = HarmonicOscillatorWaveFunction(psi=qutip.basis(3, 0), extent=[-2, 4], steps=7)
    np.testing.assert_allclose(hw.xvecs[0], np.linspace(-2, 4, 7))
    assert hw.data.shape == (7,)
    assert np.iscomplexobj(hw.data)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4])
def test_ho_wavefunction_matches_analytic(n):
    psi = qutip.basis(n + 1, n)
    hw = HarmonicOscillatorWaveFunction(psi=psi, extent=[-5, 5], steps=201)
    expected = _ho_basis_function(n, hw.xvecs[0])
    np.testing.assert_allclose(hw.data, expected, atol=1e-12, rtol=1e-12)


def test_ho_wavefunction_is_normalized_numerically():
    psi = (qutip.basis(5, 0) + 0.5 * qutip.basis(5, 2)).unit()
    hw = HarmonicOscillatorWaveFunction(psi=psi, extent=[-6, 6], steps=1201)
    integral = np.trapezoid(np.abs(hw.data) ** 2, hw.xvecs[0])
    np.testing.assert_allclose(integral, 1.0, atol=1e-6)


def test_ho_wavefunction_superposition_linearity():
    psi_a = qutip.basis(5, 1)
    psi_b = qutip.basis(5, 3)
    wf_a = HarmonicOscillatorWaveFunction(psi=psi_a, steps=101).data
    wf_b = HarmonicOscillatorWaveFunction(psi=psi_b, steps=101).data
    coeff = 0.5 - 0.25j
    psi = qutip.Qobj(np.array(
        (psi_a.full().ravel() + coeff * psi_b.full().ravel())[:, None]
    ), dims=psi_a.dims)
    wf = HarmonicOscillatorWaveFunction(psi=psi, steps=101).data
    np.testing.assert_allclose(wf, wf_a + coeff * wf_b, atol=1e-12)


def test_ho_wavefunction_omega_scales_as_fourth_root():
    psi = qutip.basis(4, 2)
    wf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=51).data
    wf4 = HarmonicOscillatorWaveFunction(psi=psi, omega=4.0, steps=51).data
    np.testing.assert_allclose(wf4, (4.0 ** 0.25) * wf1, atol=1e-12)


def test_ho_wavefunction_update_replaces_data():
    hw = HarmonicOscillatorWaveFunction(steps=101)
    hw.update(qutip.basis(3, 0))
    first = hw.data.copy()
    hw.update(qutip.basis(3, 1))
    second = hw.data.copy()
    assert first.shape == second.shape
    assert not np.allclose(first, second)
    np.testing.assert_allclose(second, _ho_basis_function(1, hw.xvecs[0]),
                               atol=1e-12)


def test_ho_wavefunction_update_accepts_array_like():
    hw = HarmonicOscillatorWaveFunction(steps=41)
    coeffs = np.array([[0.0], [1.0], [0.0]])
    hw.update(coeffs)
    np.testing.assert_allclose(hw.data, _ho_basis_function(1, hw.xvecs[0]),
                               atol=1e-12)


# ---------------------------------------------------------------------------
# HarmonicOscillatorProbabilityFunction
# ---------------------------------------------------------------------------

def test_ho_probability_defaults_without_rho():
    hp = HarmonicOscillatorProbabilityFunction(steps=9)
    assert not hasattr(hp, "data")
    assert hp.omega == 1.0
    assert hp.xlabels == [r"$x$"]
    np.testing.assert_allclose(hp.xvecs[0], np.linspace(-5, 5, 9))


def test_ho_probability_ket_matches_ket2dm():
    psi = qutip.basis(2, 1)
    hp_ket = HarmonicOscillatorProbabilityFunction(rho=psi, steps=101)
    hp_rho = HarmonicOscillatorProbabilityFunction(rho=qutip.ket2dm(psi), steps=101)
    np.testing.assert_allclose(hp_ket.data, hp_rho.data, atol=1e-13)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_ho_probability_equals_squared_wavefunction(n):
    psi = qutip.basis(n + 1, n)
    hp = HarmonicOscillatorProbabilityFunction(rho=psi, extent=[-5, 5], steps=201)
    expected = _ho_basis_function(n, hp.xvecs[0]) ** 2
    np.testing.assert_allclose(hp.data.real, expected, atol=1e-12)
    np.testing.assert_allclose(hp.data.imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(hp.data, expected, atol=1e-12)


def test_ho_probability_superposition_matches_wavefunction_modulus():
    psi = (qutip.basis(6, 1) + 0.3j * qutip.basis(6, 4)).unit()
    steps = 201
    hp = HarmonicOscillatorProbabilityFunction(rho=psi, steps=steps)
    hw = HarmonicOscillatorWaveFunction(psi=psi, steps=steps)
    np.testing.assert_allclose(hp.data, np.abs(hw.data) ** 2, atol=1e-12)


def test_ho_probability_mixed_state_linearity():
    p0 = HarmonicOscillatorProbabilityFunction(rho=qutip.basis(2, 0), steps=101).data
    p1 = HarmonicOscillatorProbabilityFunction(rho=qutip.basis(2, 1), steps=101).data
    rho = 0.25 * qutip.ket2dm(qutip.basis(2, 0)) + 0.75 * qutip.ket2dm(qutip.basis(2, 1))
    mixed = HarmonicOscillatorProbabilityFunction(rho=rho, steps=101).data
    np.testing.assert_allclose(mixed, 0.25 * p0 + 0.75 * p1, atol=1e-12)


def test_ho_probability_off_diagonal_coherence():
    rho = qutip.Qobj(
        np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex),
        dims=[[2], [2]],
    )
    hp = HarmonicOscillatorProbabilityFunction(rho=rho, steps=101)
    psi = (qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    hp_pure = HarmonicOscillatorProbabilityFunction(rho=psi, steps=101)
    np.testing.assert_allclose(hp.data, hp_pure.data, atol=1e-12)


def test_ho_probability_omega_scaling():
    psi = qutip.basis(3, 1)
    p1 = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, steps=101).data
    p9 = HarmonicOscillatorProbabilityFunction(rho=psi, omega=9.0, steps=101).data
    # probability amplitude scales as omega^(1/2)
    np.testing.assert_allclose(p9, 3.0 * p1, atol=1e-12)
    x = np.linspace(-5, 5, 101)
    np.testing.assert_allclose(np.trapezoid(p1.real, x), 1.0, atol=1e-6)


def test_ho_probability_expectation_energy_consistency():
    # <x^2> for Fock state |n> with omega=1 is n + 1/2
    n = 2
    hp = HarmonicOscillatorProbabilityFunction(rho=qutip.basis(n + 1, n),
                                               extent=[-8, 8], steps=2001)
    x = hp.xvecs[0]
    p = hp.data.real
    x2 = np.trapezoid(x ** 2 * p, x)
    np.testing.assert_allclose(x2, n + 0.5, atol=1e-3)


# ---------------------------------------------------------------------------
# TwoModeQuadratureCorrelation
# ---------------------------------------------------------------------------

def test_two_mode_defaults_without_state():
    t = TwoModeQuadratureCorrelation(steps=5)
    assert not hasattr(t, "data")
    assert t.theta1 == 0.0
    assert t.theta2 == 0.0
    assert t.xlabels == [r"$X_1(\theta_1)$", r"$X_2(\theta_2)$"]
    assert len(t.xvecs) == 2
    np.testing.assert_allclose(t.xvecs[0], np.linspace(-5, 5, 5))
    np.testing.assert_allclose(t.xvecs[1], np.linspace(-5, 5, 5))


def test_two_mode_custom_extent_and_theta():
    extent = [[-1, 2], [3, 4]]
    t = TwoModeQuadratureCorrelation(theta1=0.3, theta2=-0.7, extent=extent, steps=6)
    np.testing.assert_allclose(t.xvecs[0], np.linspace(-1, 2, 6))
    np.testing.assert_allclose(t.xvecs[1], np.linspace(3, 4, 6))
    assert t.theta1 == 0.3
    assert t.theta2 == -0.7


@pytest.mark.parametrize("n1,n2", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_two_mode_ket_matches_analytic_product(n1, n2):
    N = 2
    state = qutip.basis([N, N], [n1, n2])
    t = TwoModeQuadratureCorrelation(state=state, extent=[[-3, 3], [-3, 3]], steps=13)
    x1, x2 = t.xvecs
    expected = np.outer(_ho_basis_function(n1, x1),
                        _ho_basis_function(n2, x2)).T ** 2
    np.testing.assert_allclose(t.data, expected, atol=1e-12)
    assert t.data.shape == (13, 13)
    assert np.isrealobj(t.data)


def test_two_mode_basis_state_invariant_under_theta():
    state = qutip.basis([2, 2], [1, 0])
    t0 = TwoModeQuadratureCorrelation(state=state, extent=[[-3, 3], [-3, 3]], steps=9)
    t1 = TwoModeQuadratureCorrelation(state=state, theta1=1.1, theta2=-2.2,
                                      extent=[[-3, 3], [-3, 3]], steps=9)
    np.testing.assert_allclose(t0.data, t1.data, atol=1e-12)


def test_two_mode_superposition_depends_on_theta():
    sup = (qutip.basis([2, 2], [0, 0]) + 0.5 * qutip.basis([2, 2], [1, 1])).unit()
    t0 = TwoModeQuadratureCorrelation(state=sup, extent=[[-3, 3], [-3, 3]], steps=11)
    t1 = TwoModeQuadratureCorrelation(state=sup, theta1=np.pi / 2, theta2=np.pi / 2,
                                      extent=[[-3, 3], [-3, 3]], steps=11)
    assert not np.allclose(t0.data, t1.data)
    np.testing.assert_allclose(t0.data.sum(), t1.data.sum(), rtol=1e-10)


def test_two_mode_normalization_pure_state():
    sup = (qutip.basis([2, 2], [0, 1]) + 0.4j * qutip.basis([2, 2], [1, 0])).unit()
    t = TwoModeQuadratureCorrelation(state=sup, extent=[[-5, 5], [-5, 5]], steps=61)
    integral = np.trapezoid(np.trapezoid(t.data, t.xvecs[1]), t.xvecs[0])
    np.testing.assert_allclose(integral, 1.0, atol=1e-2)


def test_two_mode_rho_matches_psi_for_pure_state():
    sup = (qutip.basis([2, 2], [0, 1]) + 0.6 * qutip.basis([2, 2], [1, 1])).unit()
    t_psi = TwoModeQuadratureCorrelation(state=sup, extent=[[-3, 3], [-3, 3]], steps=9)
    t_rho = TwoModeQuadratureCorrelation(state=qutip.ket2dm(sup),
                                         extent=[[-3, 3], [-3, 3]], steps=9)
    np.testing.assert_allclose(t_psi.data, t_rho.data.real, atol=1e-12)
    np.testing.assert_allclose(t_rho.data.imag, 0.0, atol=1e-12)


def test_two_mode_mixed_rho_linearity():
    rho_a = qutip.ket2dm(qutip.basis([2, 2], [1, 0]))
    rho_b = qutip.ket2dm(qutip.basis([2, 2], [0, 1]))
    ta = TwoModeQuadratureCorrelation(state=rho_a, extent=[[-3, 3], [-3, 3]], steps=7)
    tb = TwoModeQuadratureCorrelation(state=rho_b, extent=[[-3, 3], [-3, 3]], steps=7)
    rho = 0.6 * rho_a + 0.4 * rho_b
    tm = TwoModeQuadratureCorrelation(state=rho, extent=[[-3, 3], [-3, 3]], steps=7)
    np.testing.assert_allclose(tm.data, 0.6 * ta.data + 0.4 * tb.data, atol=1e-12)


def test_two_mode_update_dispatch_and_reuse():
    t = TwoModeQuadratureCorrelation(extent=[[-3, 3], [-3, 3]], steps=7)
    t.update(qutip.basis([2, 2], [0, 0]))
    first = t.data.copy()
    t.update(qutip.basis([2, 2], [1, 1]))
    second = t.data.copy()
    assert not np.allclose(first, second)
    assert first.shape == second.shape == (7, 7)


def test_two_mode_update_psi_and_update_rho_direct():
    state = qutip.basis([2, 2], [0, 1])
    via_psi = TwoModeQuadratureCorrelation(steps=7)
    via_psi.update_psi(state)
    via_rho = TwoModeQuadratureCorrelation(steps=7)
    via_rho.update_rho(qutip.ket2dm(state))
    np.testing.assert_allclose(via_psi.data, via_rho.data.real, atol=1e-12)


def test_two_mode_data_shape_tracks_coordinate_lengths():
    # equal steps but distinct extent per axis
    t = TwoModeQuadratureCorrelation(state=qutip.basis([2, 2], [0, 0]),
                                     extent=[[-1, 1], [-2, 2]], steps=11)
    assert t.data.shape == (11, 11)
    assert t.data[5, 5] > t.data[0, 0]
    # peak at x=0 for ground state
    assert np.unravel_index(np.argmax(t.data), t.data.shape) == (5, 5)


def test_two_mode_state_number_index_ordering():
    # consistency: ket |0,1> should peak where mode 2 has the node at x=0
    state = qutip.basis([2, 2], [0, 1])
    t = TwoModeQuadratureCorrelation(state=state, extent=[[-1, 1], [-1, 1]], steps=11)
    # array axes are (x2, x1) because the analytical grid is transposed:
    # data[i, j] = |f_{n2}(x2[i]) f_{n1}(x1[j])|^2.
    # mode 2 is in |1> so it has a node at x2 = 0 (row `mid`)
    mid = 5
    assert abs(t.data[mid, 0]) < 1e-10
    assert t.data[4, mid] > t.data[mid, mid]
    assert t.data[mid, mid] < 1e-10


# ---------------------------------------------------------------------------
# Visualization dispatch (matplotlib is optional in this environment)
# ---------------------------------------------------------------------------

def test_visualize_dispatches_to_1d_helper(monkeypatch):
    d = Distribution(data=np.arange(4.0), xvecs=[np.arange(4)], xlabels=["x"])
    captured = {}

    def fake_1d(fig=None, ax=None, figsize=(8, 6), show_xlabel=True,
                show_ylabel=True):
        captured.update(fig=fig, ax=ax, figsize=figsize,
                        show_xlabel=show_xlabel, show_ylabel=show_ylabel)
        return ("fig1", "ax1")

    monkeypatch.setattr(d, "_visualize_1d", fake_1d)
    out = d.visualize(figsize=(3, 2), show_xlabel=False, show_ylabel=False)
    assert out == ("fig1", "ax1")
    assert captured == {"fig": None, "ax": None, "figsize": (3, 2),
                        "show_xlabel": False, "show_ylabel": False}


@pytest.mark.parametrize("style,helper_name", [
    ("colormap", "_visualize_2d_colormap"),
    ("surface", "_visualize_2d_surface"),
])
def test_visualize_dispatches_to_2d_helpers(monkeypatch, style, helper_name):
    data = np.zeros((2, 2))
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(2)],
                     xlabels=["x", "y"])
    captured = {}

    def fake(fig=None, ax=None, figsize=(8, 6), colorbar=True, cmap=None,
             show_xlabel=True, show_ylabel=True):
        captured.update(fig=fig, ax=ax, figsize=figsize, colorbar=colorbar,
                        cmap=cmap, show_xlabel=show_xlabel,
                        show_ylabel=show_ylabel)
        return ("fig2", "ax2")

    monkeypatch.setattr(d, helper_name, fake)
    fig, ax = object(), object()
    out = d.visualize(fig=fig, ax=ax, figsize=(4, 5), colorbar=False,
                      cmap="viridis", style=style, show_xlabel=False)
    assert out == ("fig2", "ax2")
    assert captured["fig"] is fig and captured["ax"] is ax
    assert captured["figsize"] == (4, 5)
    assert captured["colorbar"] is False
    assert captured["cmap"] == "viridis"
    assert captured["show_xlabel"] is False
    assert captured["show_ylabel"] is True


def test_visualize_2d_default_style_uses_colormap(monkeypatch):
    d = Distribution(data=np.zeros((2, 2)),
                     xvecs=[np.arange(2), np.arange(2)],
                     xlabels=["x", "y"])
    monkeypatch.setattr(d, "_visualize_2d_colormap", lambda **kw: "cm")
    monkeypatch.setattr(d, "_visualize_2d_surface", lambda **kw: "surf")
    assert d.visualize() == "cm"


def test_visualize_without_matplotlib_raises_name_error():
    # In this environment matplotlib is absent, so `plt`/`mpl` are undefined.
    if hasattr(distributions, "plt"):  # pragma: no cover
        pytest.skip("matplotlib is installed")
    d2 = Distribution(data=np.zeros((2, 2)),
                      xvecs=[np.arange(2), np.arange(2)],
                      xlabels=["x", "y"])
    with pytest.raises(NameError):
        d2.visualize(fig=object(), ax=object(), style="colormap")
    with pytest.raises(NameError):
        d2.visualize(fig=object(), ax=object(), style="surface")


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------

def test_two_mode_single_mode_dim_state():
    # N = 1 two-mode state should still work
    state = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    t = TwoModeQuadratureCorrelation(state=state, extent=[[-2, 2], [-2, 2]],
                                     steps=5)
    assert t.data.shape == (5, 5)
    assert np.all(t.data >= 0)
    np.testing.assert_allclose(t.data, t.data.T, atol=1e-14)


def test_two_mode_three_level_superposition_normalization():
    sup = (qutip.basis([3, 3], [2, 0]) + 1j * qutip.basis([3, 3], [0, 2])).unit()
    t = TwoModeQuadratureCorrelation(state=sup, extent=[[-5, 5], [-5, 5]],
                                     steps=61)
    integral = np.trapezoid(np.trapezoid(t.data.real, t.xvecs[1]), t.xvecs[0])
    np.testing.assert_allclose(integral, 1.0, atol=2e-2)
    assert np.all(t.data >= -1e-14)


def test_two_mode_phase_rotation_periodicity():
    sup = (qutip.basis([2, 2], [0, 1]) + 0.5 * qutip.basis([2, 2], [1, 0])).unit()
    t0 = TwoModeQuadratureCorrelation(state=sup, extent=[[-2, 2], [-2, 2]],
                                      steps=9)
    t2pi = TwoModeQuadratureCorrelation(state=sup, theta1=2 * np.pi,
                                        theta2=-2 * np.pi,
                                        extent=[[-2, 2], [-2, 2]], steps=9)
    np.testing.assert_allclose(t0.data, t2pi.data, atol=1e-12)


def test_ho_wavefunction_complex_coefficient():
    n = 1
    coeff = 1j
    psi = qutip.Qobj(np.array([[0.0], [coeff]]), dims=[[2], [1]])
    hw = HarmonicOscillatorWaveFunction(psi=psi, steps=101)
    np.testing.assert_allclose(hw.data, coeff * _ho_basis_function(n, hw.xvecs[0]),
                               atol=1e-12)


def test_ho_wavefunction_odd_state_symmetry():
    hw = HarmonicOscillatorWaveFunction(psi=qutip.basis(2, 1),
                                        extent=[-5, 5], steps=101)
    # n=1 wavefunction is odd around x=0
    np.testing.assert_allclose(hw.data, -hw.data[::-1], atol=1e-12)


def test_ho_wavefunction_even_state_symmetry():
    hw = HarmonicOscillatorWaveFunction(psi=qutip.basis(3, 2),
                                        extent=[-5, 5], steps=101)
    np.testing.assert_allclose(hw.data, hw.data[::-1], atol=1e-12)


def test_ho_probability_trace_preserving_for_density_matrix():
    # Any normalized density matrix gives probability integrating to 1
    psi = (qutip.basis(4, 1) + 0.7 * qutip.basis(4, 3)).unit()
    rho = 0.5 * qutip.ket2dm(psi) + 0.5 * qutip.ket2dm(qutip.basis(4, 0))
    hp = HarmonicOscillatorProbabilityFunction(rho=rho, extent=[-7, 7],
                                               steps=1001)
    np.testing.assert_allclose(np.trapezoid(hp.data.real, hp.xvecs[0]), 1.0,
                               atol=1e-5)
    assert np.all(hp.data.real >= -1e-14)


def test_base_distribution_subclass_update_not_required():
    # TwoModeQuadratureCorrelation can be constructed without data and
    # updated later; attributes stay intact.
    t = TwoModeQuadratureCorrelation(steps=4)
    assert t.xlabels == [r"$X_1(\theta_1)$", r"$X_2(\theta_2)$"]
    t.update_rho(qutip.ket2dm(qutip.basis([2, 2], [0, 0])))
    assert t.data.shape == (4, 4)


# ---------------------------------------------------------------------------
# Private visualization helpers exercised with lightweight fakes
# ---------------------------------------------------------------------------

class _FakeMplColors:
    @staticmethod
    def Normalize(vmin, vmax):
        return ("norm", vmin, vmax)


class _FakeMpl:
    def __init__(self):
        self.colors = _FakeMplColors()
        self.colormaps = {"RdBu": "RdBu-cmap"}


class _FakeFig:
    def __init__(self):
        self.cbars = []

    def colorbar(self, mappable, **kwargs):
        self.cbars.append((mappable, kwargs))
        return "cbar"


class _FakeContourAxes(_FakeAxes):
    def contourf(self, X, Y, Z, levels, norm=None, cmap=None):
        self.calls.append(("contourf", (X, Y, Z, levels), {"norm": norm,
                                                           "cmap": cmap}))
        return "cf"

    def plot_surface(self, X, Y, Z, **kwargs):
        self.calls.append(("plot_surface", (X, Y, Z), kwargs))
        return "surf"


def test_visualize_2d_colormap_helper_with_fakes(monkeypatch):
    fake_mpl = _FakeMpl()
    monkeypatch.setattr(distributions, "mpl", fake_mpl, raising=False)
    x = np.linspace(-1, 1, 3)
    data = np.array([[1.0, -2.0, 0.5], [-1.0, 2.0, -0.5], [0.0, 1.0, -1.0]])
    d = Distribution(data=data, xvecs=[x, x], xlabels=["X", "Y"])
    fig, ax = _FakeFig(), _FakeContourAxes()
    out_fig, out_ax = d.visualize(fig=fig, ax=ax, colorbar=True,
                                  cmap="viridis")
    assert out_fig is fig and out_ax is ax
    kinds = [c[0] for c in ax.calls]
    assert kinds == ["contourf", "xlabel", "ylabel"]
    _, args, kwargs = ax.calls[0]
    np.testing.assert_allclose(args[2], data.real)
    assert args[3] == 100
    assert kwargs["norm"] == ("norm", -2.0, 2.0)
    assert kwargs["cmap"] == "viridis"
    assert len(fig.cbars) == 1
    assert fig.cbars[0][0] == "cf"


def test_visualize_2d_colormap_helper_no_colorbar_no_labels(monkeypatch):
    monkeypatch.setattr(distributions, "mpl", _FakeMpl(), raising=False)
    x = np.linspace(0, 1, 2)
    d = Distribution(data=np.ones((2, 2)), xvecs=[x, x], xlabels=["X", "Y"])
    fig, ax = _FakeFig(), _FakeContourAxes()
    d.visualize(fig=fig, ax=ax, colorbar=False, show_xlabel=False,
                show_ylabel=False)
    assert [c[0] for c in ax.calls] == ["contourf"]
    assert ax.calls[0][2]["cmap"] == "RdBu-cmap"
    assert fig.cbars == []


def test_visualize_2d_helper_creates_figure_when_missing(monkeypatch):
    monkeypatch.setattr(distributions, "mpl", _FakeMpl(), raising=False)
    created = {}

    class _FakePlt:
        @staticmethod
        def subplots(nrows, ncols, figsize=None):
            created["subplots"] = (nrows, ncols, figsize)
            return _FakeFig(), _FakeContourAxes()

    monkeypatch.setattr(distributions, "plt", _FakePlt, raising=False)
    x = np.linspace(0, 1, 2)
    d = Distribution(data=np.ones((2, 2)), xvecs=[x, x], xlabels=["X", "Y"])
    fig, ax = d.visualize(figsize=(3, 4))
    assert isinstance(fig, _FakeFig)
    assert isinstance(ax, _FakeContourAxes)
    assert created["subplots"] == (1, 1, (3, 4))


def test_visualize_1d_helper_creates_figure_when_missing(monkeypatch):
    monkeypatch.setattr(distributions, "mpl", _FakeMpl(), raising=False)
    created = {}

    class _FakePlt:
        @staticmethod
        def subplots(nrows, ncols, figsize=None):
            created["subplots"] = (nrows, ncols, figsize)
            return _FakeFig(), _FakeAxes()

    monkeypatch.setattr(distributions, "plt", _FakePlt, raising=False)
    d = Distribution(data=np.arange(3.0), xvecs=[np.arange(3)],
                     xlabels=["x"])
    fig, ax = d.visualize(figsize=(2, 2))
    assert isinstance(fig, _FakeFig)
    assert isinstance(ax, _FakeAxes)
    assert created["subplots"] == (1, 1, (2, 2))


def test_visualize_2d_surface_helper_with_fakes(monkeypatch):
    monkeypatch.setattr(distributions, "mpl", _FakeMpl(), raising=False)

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

    monkeypatch.setattr(distributions, "plt", _FakePlt, raising=False)
    monkeypatch.setattr(distributions, "Axes3D", _FakeAxes3D, raising=False)
    x = np.linspace(-1, 1, 3)
    data = np.array([[1.0, -2.0, 0.5], [-1.0, 2.0, -0.5], [0.0, 1.0, -1.0]])
    d = Distribution(data=data, xvecs=[x, x], xlabels=["X", "Y"])
    fig, ax = d.visualize(style="surface", figsize=(5, 6))
    assert isinstance(ax, _FakeAxes3D)
    assert ax.fig is fig
    assert fig.figsize == (5, 6)
    assert ax.angles == (-62, 25)
    kinds = [c[0] for c in ax.calls]
    assert kinds == ["plot_surface", "xlabel", "ylabel"]
    assert ax.calls[0][2]["rstride"] == 5
    assert ax.calls[0][2]["cstride"] == 5
    assert len(fig.cbars) == 1
    assert fig.cbars[0][1]["shrink"] == 0.5
    assert fig.cbars[0][1]["ax"] is ax


def test_two_mode_n1_coupling_only_affects_proper_axis():
    # |1, 0>: mode 1 is excited. With the analytical grid's axis ordering
    # data[i, j] ~ |f_{n2}(x2[i]) f_{n1}(x1[j])|^2, the node is at column mid.
    state = qutip.basis([2, 2], [1, 0])
    t = TwoModeQuadratureCorrelation(state=state, extent=[[-1, 1], [-1, 1]],
                                     steps=11)
    mid = 5
    assert abs(t.data[0, mid]) < 1e-10
    assert t.data[mid, 4] > 0
    assert t.data[mid, mid] < 1e-10


def test_two_mode_extent_is_razor_edge_cases():
    # Degenerate single-point grids still produce shape (1, 1)
    t = TwoModeQuadratureCorrelation(state=qutip.basis([2, 2], [0, 0]),
                                     extent=[[0, 0], [0, 0]], steps=1)
    assert t.data.shape == (1, 1)
    assert t.data[0, 0] > 0
