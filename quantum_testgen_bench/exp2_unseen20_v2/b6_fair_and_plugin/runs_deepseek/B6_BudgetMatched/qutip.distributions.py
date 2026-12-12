"""Deterministic pytest suite for the installed ``qutip.distributions`` module.

Notes
-----
* Symbols are imported from the real installed package ``qutip.distributions``.
* Tests are self-contained, fast and deterministic (no randomness).
* matplotlib is optional: plotting tests are skipped when it is missing, and the
  no-matplotlib error paths are exercised explicitly instead.
"""

import numpy as np
import pytest
from numpy import exp, pi, sqrt
from scipy.special import factorial, hermite

import qutip
import qutip.distributions as dist
from qutip import Qobj, basis, ket2dm, state_number_index, tensor
from qutip.distributions import (
    Distribution,
    HarmonicOscillatorProbabilityFunction,
    HarmonicOscillatorWaveFunction,
    TwoModeQuadratureCorrelation,
)

try:  # pragma: no cover - environment dependent
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:  # pragma: no cover - environment dependent
    HAS_MPL = False

requires_mpl = pytest.mark.skipif(not HAS_MPL, reason="matplotlib is not installed")
requires_no_mpl = pytest.mark.skipif(HAS_MPL, reason="matplotlib is installed")


# ---------------------------------------------------------------------------
# helpers / analytic references
# ---------------------------------------------------------------------------
def _k(n, x, theta=0.0):
    """Analytic single-mode quadrature wavefunction used by the 2-mode class."""
    return (
        exp(-1j * theta * n)
        / sqrt(sqrt(pi) * 2 ** n * factorial(n))
        * exp(-x ** 2 / 2.0)
        * np.polyval(hermite(n), x)
    )


def _fock_prob_2mode(n1, n2, x1, x2, theta1=0.0, theta2=0.0):
    return np.abs(_k(n1, x1, theta1) * _k(n2, x2, theta2)) ** 2


def _integrate(x, y, axis=-1):
    return np.trapezoid(y, x, axis=axis)


def _integrate_2d(d):
    inner = np.trapezoid(d.data.real, d.xvecs[0], axis=0)
    return np.trapezoid(inner, d.xvecs[1])


def _two_mode_fock(n1, n2, dim=3):
    return tensor(basis(dim, n1), basis(dim, n2))


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------
def test_public_api_and_all():
    assert set(dist.__all__) == {
        "Distribution",
        "HarmonicOscillatorWaveFunction",
        "HarmonicOscillatorProbabilityFunction",
    }
    for name in dist.__all__:
        assert hasattr(dist, name)
    # extras that the source imports at module level
    assert callable(dist.psi_n_single_fock_multiple_position_complex)
    assert callable(dist.isket) and callable(dist.ket2dm)
    assert callable(dist.state_number_index) and callable(dist.Qobj)


def test_matplotlib_fallback_attributes_exist():
    for name in ("Figure", "Axes", "Colormap"):
        assert hasattr(dist, name)


# ---------------------------------------------------------------------------
# Distribution base class
# ---------------------------------------------------------------------------
def test_distribution_init_defaults():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []


def test_distribution_init_custom_and_reference_semantics():
    data = np.arange(12.0).reshape(3, 4)
    xvecs = [np.linspace(-1, 1, 3), np.linspace(-2, 2, 4)]
    xlabels = ["a", "b"]
    d = Distribution(data, xvecs, xlabels)
    assert d.data is data  # stored, not copied
    assert d.xvecs is xvecs
    assert d.xlabels is xlabels


def test_marginal_along_axis0():
    data = np.arange(12.0).reshape(3, 4)
    x0 = np.linspace(-1, 1, 3)
    x1 = np.linspace(-2, 2, 4)
    d = Distribution(data, [x0, x1], ["a", "b"])

    m = d.marginal(dim=0)
    assert isinstance(m, Distribution)
    np.testing.assert_allclose(m.data, data.mean(axis=0))
    # NB: the implementation pairs mean(axis=dim) with xvecs[dim]/xlabels[dim]
    assert len(m.xvecs) == 1 and m.xvecs[0] is x0
    assert m.xlabels == ["a"]
    # original untouched
    np.testing.assert_allclose(d.data, data)


def test_marginal_along_axis1_and_negative_axis():
    data = np.arange(12.0).reshape(3, 4)
    x0 = np.linspace(-1, 1, 3)
    x1 = np.linspace(-2, 2, 4)
    d = Distribution(data, [x0, x1], ["a", "b"])

    m1 = d.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1))
    assert m1.xvecs[0] is x1
    assert m1.xlabels == ["b"]

    mneg = d.marginal(dim=-1)
    np.testing.assert_allclose(mneg.data, data.mean(axis=-1))
    assert mneg.xlabels == ["b"]


def test_project_along_axes():
    data = np.arange(12.0).reshape(3, 4)
    d = Distribution(data, [np.arange(3), np.arange(4)], ["a", "b"])

    p0 = d.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0))
    assert p0.xlabels == ["a"]
    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1))
    assert p1.xlabels == ["b"]


def test_marginal_project_are_plain_distributions():
    d = Distribution(np.ones((2, 3)), [np.arange(2), np.arange(3)], ["a", "b"])
    assert type(d.marginal()) is Distribution
    assert type(d.project()) is Distribution


def test_marginal_invalid_dim_raises():
    d = Distribution(np.ones((2, 2)), [np.arange(2), np.arange(2)], ["a", "b"])
    with pytest.raises((IndexError, ValueError)):
        d.marginal(dim=5)


# --- visualize dispatch -----------------------------------------------------
def test_visualize_unsupported_dimensions_raise():
    d3 = Distribution(np.ones((2, 2, 2)), [np.arange(2)] * 3, ["a", "b", "c"])
    with pytest.raises(NotImplementedError) as exc:
        d3.visualize()
    assert "3" in str(exc.value)

    d0 = Distribution()
    with pytest.raises(NotImplementedError) as exc0:
        d0.visualize()
    assert "0" in str(exc0.value)


@requires_no_mpl
def test_visualize_without_matplotlib_raises():
    d1 = Distribution(np.arange(5.0), [np.arange(5)], ["x"])
    with pytest.raises((NameError, AttributeError)):
        d1.visualize()

    d2 = Distribution(np.ones((4, 4)), [np.arange(4), np.arange(4)], ["x", "y"])
    with pytest.raises((NameError, AttributeError)):
        d2.visualize()


@requires_mpl
def test_visualize_1d_contents():
    x = np.linspace(-3, 3, 50)
    data = np.exp(-x ** 2) + 0j
    d = Distribution(data, [x], ["position"])

    fig, ax = d.visualize(figsize=(4, 3))
    assert fig is not None and ax is not None
    np.testing.assert_allclose(ax.lines[0].get_ydata(), data.real)
    np.testing.assert_allclose(ax.lines[0].get_xdata(), x)
    assert ax.get_xlabel() == "position"
    assert ax.get_ylabel() == "Marginal distribution"
    plt.close(fig)


@requires_mpl
def test_visualize_1d_label_toggles_and_reuse_axes():
    x = np.arange(10.0)
    d = Distribution(np.arange(10.0), [x], ["xlabel"])
    fig, ax = plt.subplots(1, 1)
    out_fig, out_ax = d.visualize(fig=fig, ax=ax, show_xlabel=False, show_ylabel=False)
    assert out_fig is fig and out_ax is ax
    assert ax.get_xlabel() == ""
    assert ax.get_ylabel() == ""
    assert len(ax.lines) == 1
    plt.close(fig)


@requires_mpl
def test_visualize_2d_colormap_and_colorbar():
    n = 21
    x = np.linspace(-2, 2, n)
    X, Y = np.meshgrid(x, x)
    data = np.exp(-(X ** 2 + Y ** 2))
    d = Distribution(data, [x, x], ["qx", "qy"])

    fig, ax = d.visualize(colorbar=True)
    assert ax.get_xlabel() == "qx" and ax.get_ylabel() == "qy"
    assert len(fig.axes) >= 2  # main axes + colorbar axes
    plt.close(fig)

    fig2, ax2 = d.visualize(colorbar=False)
    assert len(fig2.axes) == 1
    plt.close(fig2)


@requires_mpl
def test_visualize_2d_custom_cmap_and_label_toggles():
    n = 15
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    d = Distribution(np.sin(X) * np.cos(Y), [x, x], ["a", "b"])
    cmap = matplotlib.colormaps["viridis"]
    fig, ax = d.visualize(cmap=cmap, show_xlabel=False, show_ylabel=False, colorbar=False)
    assert ax.get_xlabel() == "" and ax.get_ylabel() == ""
    plt.close(fig)


@requires_mpl
def test_visualize_2d_surface_style():
    n = 15
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    d = Distribution(np.exp(-(X ** 2 + Y ** 2)), [x, x], ["a", "b"])
    fig, ax = d.visualize(style="surface", colorbar=False)
    assert hasattr(ax, "plot_surface")
    assert len(ax.collections) >= 1
    plt.close(fig)

    # any non-"colormap" style dispatches to the surface branch
    fig2, _ = d.visualize(style="anything-else", colorbar=True)
    plt.close(fig2)


# ---------------------------------------------------------------------------
# TwoModeQuadratureCorrelation
# ---------------------------------------------------------------------------
def test_tmc_init_defaults_without_state():
    d = TwoModeQuadratureCorrelation()
    assert len(d.xvecs) == 2
    assert d.xvecs[0].shape == (250,)
    np.testing.assert_allclose(d.xvecs[0][[0, -1]], [-5, 5])
    np.testing.assert_allclose(d.xvecs[1][[0, -1]], [-5, 5])
    assert d.xlabels == [r"$X_1(\theta_1)$", r"$X_2(\theta_2)$"]
    assert d.theta1 == 0.0 and d.theta2 == 0.0
    # __init__ does not call Distribution.__init__, so no data yet
    assert not hasattr(d, "data")


def test_tmc_init_custom_extent_steps_thetas():
    d = TwoModeQuadratureCorrelation(
        theta1=0.3, theta2=-1.2, extent=[[-2, 3], [0, 4]], steps=33
    )
    assert d.theta1 == 0.3 and d.theta2 == -1.2
    assert len(d.xvecs[0]) == 33 and len(d.xvecs[1]) == 33
    assert d.xvecs[0][0] == pytest.approx(-2)
    assert d.xvecs[0][-1] == pytest.approx(3)
    assert d.xvecs[1][0] == pytest.approx(0)
    assert d.xvecs[1][-1] == pytest.approx(4)


def test_tmc_update_psi_vacuum_normalized():
    d = TwoModeQuadratureCorrelation(
        state=_two_mode_fock(0, 0), extent=[[-4, 4], [-4, 4]], steps=61
    )
    assert d.data.shape == (61, 61)
    # update_psi stores abs(p) ** 2, a real-valued array
    assert not np.iscomplexobj(d.data)
    assert np.all(d.data.real >= -1e-14)
    np.testing.assert_allclose(d.data.imag, 0, atol=1e-12)
    assert _integrate_2d(d) == pytest.approx(1.0, rel=1e-5)
    # analytic vacuum value
    X1, X2 = np.meshgrid(d.xvecs[0], d.xvecs[1])
    np.testing.assert_allclose(
        d.data, _fock_prob_2mode(0, 0, X1, X2), rtol=1e-10, atol=1e-14
    )


def test_tmc_update_psi_fock_state_analytic():
    d = TwoModeQuadratureCorrelation(
        state=_two_mode_fock(1, 0), extent=[[-4, 4], [-4, 4]], steps=51
    )
    X1, X2 = np.meshgrid(d.xvecs[0], d.xvecs[1])
    np.testing.assert_allclose(
        d.data, _fock_prob_2mode(1, 0, X1, X2), rtol=1e-10, atol=1e-14
    )
    assert _integrate_2d(d) == pytest.approx(1.0, rel=1e-4)


def test_tmc_single_fock_probability_is_theta_invariant():
    a = TwoModeQuadratureCorrelation(
        state=_two_mode_fock(1, 2), extent=[[-3, 3], [-3, 3]], steps=41
    )
    b = TwoModeQuadratureCorrelation(
        state=_two_mode_fock(1, 2),
        theta1=0.7,
        theta2=-1.9,
        extent=[[-3, 3], [-3, 3]],
        steps=41,
    )
    np.testing.assert_allclose(a.data, b.data, rtol=1e-12, atol=1e-14)


def test_tmc_superposition_shows_theta_interference():
    psi = (_two_mode_fock(0, 0) + _two_mode_fock(1, 1)).unit()
    kwargs = dict(extent=[[-4, 4], [-4, 4]], steps=61)
    in_phase = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, **kwargs)
    anti = TwoModeQuadratureCorrelation(state=psi, theta1=pi, theta2=0.0, **kwargs)
    # relative phase flips the interference term
    assert not np.allclose(in_phase.data, anti.data, atol=1e-8)
    # |a+b|^2 + |a-b|^2 == p00 + p11 for the (|00> + |11>)/sqrt(2) state
    X1, X2 = np.meshgrid(in_phase.xvecs[0], in_phase.xvecs[1])
    np.testing.assert_allclose(
        in_phase.data + anti.data,
        _fock_prob_2mode(0, 0, X1, X2) + _fock_prob_2mode(1, 1, X1, X2),
        rtol=1e-8,
        atol=1e-10,
    )
    assert _integrate_2d(in_phase) == pytest.approx(1.0, rel=1e-4)
    assert _integrate_2d(anti) == pytest.approx(1.0, rel=1e-4)


def test_tmc_update_dispatches_ket_vs_dm():
    psi = _two_mode_fock(1, 0)
    d = TwoModeQuadratureCorrelation(
        theta1=0.4, extent=[[-3, 3], [-3, 3]], steps=31
    )
    d.update(psi)
    psi_data = d.data.copy()

    d2 = TwoModeQuadratureCorrelation(
        theta1=0.4, extent=[[-3, 3], [-3, 3]], steps=31
    )
    d2.update_psi(psi)
    np.testing.assert_allclose(psi_data, d2.data, rtol=1e-12)

    d3 = TwoModeQuadratureCorrelation(
        theta1=0.4, extent=[[-3, 3], [-3, 3]], steps=31
    )
    d3.update(ket2dm(psi))
    d4 = TwoModeQuadratureCorrelation(
        theta1=0.4, extent=[[-3, 3], [-3, 3]], steps=31
    )
    d4.update_rho(ket2dm(psi))
    np.testing.assert_allclose(d3.data, d4.data, rtol=1e-12)


def test_tmc_pure_density_matrix_matches_wavefunction():
    psi = (_two_mode_fock(0, 0) + 1j * _two_mode_fock(1, 1)).unit()
    kwargs = dict(theta1=0.2, theta2=0.9, extent=[[-3, 3], [-3, 3]], steps=31)
    from_psi = TwoModeQuadratureCorrelation(state=psi, **kwargs)
    from_rho = TwoModeQuadratureCorrelation(state=ket2dm(psi), **kwargs)
    np.testing.assert_allclose(from_psi.data, from_rho.data, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(from_rho.data.imag, 0, atol=1e-12)


def test_tmc_mixed_density_matrix():
    rho = 0.5 * ket2dm(_two_mode_fock(0, 0)) + 0.5 * ket2dm(_two_mode_fock(1, 1))
    d = TwoModeQuadratureCorrelation(
        state=rho, extent=[[-4, 4], [-4, 4]], steps=51
    )
    assert np.all(d.data.real >= -1e-12)
    np.testing.assert_allclose(d.data.imag, 0, atol=1e-12)
    assert _integrate_2d(d) == pytest.approx(1.0, rel=1e-4)

    X1, X2 = np.meshgrid(d.xvecs[0], d.xvecs[1])
    expected = 0.5 * (
        _fock_prob_2mode(0, 0, X1, X2) + _fock_prob_2mode(1, 1, X1, X2)
    )
    np.testing.assert_allclose(d.data, expected, rtol=1e-10, atol=1e-13)


def test_tmc_invalid_state_raises():
    d = TwoModeQuadratureCorrelation()
    with pytest.raises((AttributeError, TypeError, ValueError)):
        d.update(42)


# ---------------------------------------------------------------------------
# HarmonicOscillatorWaveFunction
# ---------------------------------------------------------------------------
def test_howf_init_without_psi():
    d = HarmonicOscillatorWaveFunction(omega=2.0, extent=[-3, 4], steps=17)
    assert len(d.xvecs) == 1 and d.xvecs[0].shape == (17,)
    assert d.xvecs[0][0] == pytest.approx(-3)
    assert d.xvecs[0][-1] == pytest.approx(4)
    assert d.xlabels == [r"$x$"]
    assert d.omega == 2.0
    assert not hasattr(d, "data")


def test_howf_ground_state_analytic():
    d = HarmonicOscillatorWaveFunction(
        psi=basis(4, 0), omega=1.0, extent=[-6, 6], steps=201
    )
    x = d.xvecs[0]
    assert np.iscomplexobj(d.data)
    np.testing.assert_allclose(
        d.data, pi ** -0.25 * np.exp(-x ** 2 / 2.0), rtol=1e-10, atol=1e-12
    )
    assert _integrate(x, np.abs(d.data) ** 2) == pytest.approx(1.0, rel=1e-6)


def test_howf_matches_explicit_psi_n_reference():
    x = np.linspace(-4, 4, 41)
    for n in range(4):
        got = dist.psi_n_single_fock_multiple_position_complex(n, x.astype(complex))
        expected = (
            pi ** -0.25
            / sqrt(2 ** n * factorial(n))
            * np.exp(-x ** 2 / 2.0)
            * np.polyval(hermite(n), x)
        )
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)


def test_howf_superposition_and_orthogonality():
    c = (basis(4, 0) + 1j * basis(4, 1)).unit()
    d = HarmonicOscillatorWaveFunction(psi=c, omega=1.0, extent=[-8, 8], steps=401)
    x = d.xvecs[0]
    # coefficients are (1, i)/sqrt(2); k_1 = sqrt(2) x * pi**-0.25 * exp(-x^2/2)
    ref = pi ** -0.25 * np.exp(-x ** 2 / 2.0) * (1 / sqrt(2) + 1j * x)
    np.testing.assert_allclose(d.data, ref, rtol=1e-10, atol=1e-12)
    assert _integrate(x, np.abs(d.data) ** 2) == pytest.approx(1.0, rel=1e-6)

    # orthogonality between |0> and |1>
    d0 = HarmonicOscillatorWaveFunction(psi=basis(4, 0), extent=[-8, 8], steps=401)
    d1 = HarmonicOscillatorWaveFunction(psi=basis(4, 1), extent=[-8, 8], steps=401)
    overlap = _integrate(d0.xvecs[0], np.conj(d0.data) * d1.data)
    assert abs(overlap) == pytest.approx(0.0, abs=1e-6)
    assert _integrate(d1.xvecs[0], np.abs(d1.data) ** 2) == pytest.approx(1.0, rel=1e-6)


def test_howf_omega_scaling_and_norm():
    psi = basis(3, 2)
    d1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-8, 8], steps=301)
    d4 = HarmonicOscillatorWaveFunction(psi=psi, omega=4.0, extent=[-8, 8], steps=301)
    np.testing.assert_allclose(d4.data, 4.0 ** 0.25 * d1.data, rtol=1e-12)
    assert _integrate(d1.xvecs[0], np.abs(d1.data) ** 2) == pytest.approx(1.0, rel=1e-6)
    assert _integrate(d4.xvecs[0], np.abs(d4.data) ** 2) == pytest.approx(
        sqrt(4.0), rel=1e-6
    )


def test_howf_update_uses_coefficients_linearly():
    psi = (basis(3, 0) - 0.5 * basis(3, 1)).unit()
    d = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-5, 5], steps=101)
    assert not hasattr(d, "data")
    d.update(psi)
    x = d.xvecs[0]
    c = psi.full()[:, 0]
    ref = np.zeros_like(x, dtype=complex)
    for n in range(psi.shape[0]):
        ref += dist.psi_n_single_fock_multiple_position_complex(
            n, x.astype(complex)
        ) * c[n]
    ref *= 1.0 ** 0.25
    np.testing.assert_allclose(d.data, ref, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# HarmonicOscillatorProbabilityFunction
# ---------------------------------------------------------------------------
def test_hopf_init_without_rho():
    d = HarmonicOscillatorProbabilityFunction(omega=3.0, extent=[-2, 2], steps=11)
    assert len(d.xvecs) == 1 and d.xvecs[0].shape == (11,)
    assert d.xvecs[0][0] == pytest.approx(-2)
    assert d.xvecs[0][-1] == pytest.approx(2)
    assert d.xlabels == [r"$x$"]
    assert d.omega == 3.0
    assert not hasattr(d, "data")


def test_hopf_ground_state_analytic():
    d = HarmonicOscillatorProbabilityFunction(
        rho=ket2dm(basis(4, 0)), omega=1.0, extent=[-6, 6], steps=201
    )
    x = d.xvecs[0]
    expected = np.sqrt(1.0 / pi) * np.exp(-x ** 2)
    assert np.iscomplexobj(d.data)
    np.testing.assert_allclose(d.data, expected, rtol=1e-10, atol=1e-12)
    assert _integrate(x, d.data.real) == pytest.approx(1.0, rel=1e-6)


def test_hopf_accepts_ket_and_dm_equivalently():
    ket = basis(4, 1)
    dk = HarmonicOscillatorProbabilityFunction(
        rho=ket, omega=1.0, extent=[-6, 6], steps=201
    )
    dm = HarmonicOscillatorProbabilityFunction(
        rho=ket2dm(ket), omega=1.0, extent=[-6, 6], steps=201
    )
    np.testing.assert_allclose(dk.data, dm.data, rtol=1e-12, atol=1e-14)
    assert _integrate(dm.xvecs[0], dm.data.real) == pytest.approx(1.0, rel=1e-6)


def test_hopf_pure_state_matches_wavefunction_probability():
    psi = (basis(4, 0) + 1j * basis(4, 2)).unit()
    kwargs = dict(omega=1.0, extent=[-6, 6], steps=401)
    prob = HarmonicOscillatorProbabilityFunction(rho=ket2dm(psi), **kwargs)
    wave = HarmonicOscillatorWaveFunction(psi=psi, **kwargs)
    np.testing.assert_allclose(
        prob.data, np.abs(wave.data) ** 2, rtol=1e-9, atol=1e-11
    )
    np.testing.assert_allclose(prob.data.imag, 0, atol=1e-12)


def test_hopf_mixed_state_normalization_and_realness():
    rho = 0.25 * ket2dm(basis(4, 0)) + 0.75 * ket2dm(basis(4, 2))
    d = HarmonicOscillatorProbabilityFunction(
        rho=rho, omega=1.0, extent=[-8, 8], steps=301
    )
    assert np.all(d.data.real >= -1e-12)
    np.testing.assert_allclose(d.data.imag, 0, atol=1e-12)
    assert _integrate(d.xvecs[0], d.data.real) == pytest.approx(1.0, rel=1e-6)


def test_hopf_omega_scaling():
    rho = ket2dm(basis(3, 1))
    d1 = HarmonicOscillatorProbabilityFunction(
        rho=rho, omega=1.0, extent=[-8, 8], steps=301
    )
    d4 = HarmonicOscillatorProbabilityFunction(
        rho=rho, omega=4.0, extent=[-8, 8], steps=301
    )
    np.testing.assert_allclose(d4.data, sqrt(4.0) * d1.data, rtol=1e-12)


def test_hopf_omega_changes_gaussian_width_only_via_prefactor():
    # The implementation leaves exp(-x**2/2) unscaled, so the ground state is
    # sqrt(omega/pi) * exp(-x**2) and integrates to sqrt(omega).
    omega = 4.0
    d = HarmonicOscillatorProbabilityFunction(
        rho=ket2dm(basis(3, 0)), omega=omega, extent=[-8, 8], steps=401
    )
    x = d.xvecs[0]
    np.testing.assert_allclose(
        d.data, np.sqrt(omega / pi) * np.exp(-x ** 2), rtol=1e-10, atol=1e-12
    )
    assert _integrate(x, d.data.real) == pytest.approx(sqrt(omega), rel=1e-6)


def test_hopf_update_called_lazily():
    d = HarmonicOscillatorProbabilityFunction(omega=1.0, extent=[-4, 4], steps=51)
    with pytest.raises(AttributeError):
        _ = d.data
    d.update(basis(3, 0))
    assert d.data.shape == (51,)
    assert hasattr(d.data, "dtype")
