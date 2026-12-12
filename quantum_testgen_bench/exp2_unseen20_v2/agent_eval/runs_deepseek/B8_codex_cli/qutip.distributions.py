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

from qutip.distributions import (
    Distribution,
    HarmonicOscillatorWaveFunction,
    HarmonicOscillatorProbabilityFunction,
    TwoModeQuadratureCorrelation,
)

# numpy>=2 renamed trapz -> trapezoid; support both without warnings.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

# The qutip import emits a UserWarning when matplotlib is absent; it is
# irrelevant to these tests, so keep the output clean and deterministic.
pytestmark = pytest.mark.filterwarnings("ignore", message="matplotlib not found")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _integral(y, x):
    return _trapezoid(np.asarray(y).real, x)


class _RecordingDistribution(Distribution):
    """Distribution whose private visualizers record their call kwargs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def _record(self, name, kwargs):
        self.calls.append((name, kwargs))
        return ("FIG", "AX")

    def _visualize_2d_colormap(self, **kwargs):
        return self._record("colormap", kwargs)

    def _visualize_2d_surface(self, **kwargs):
        return self._record("surface", kwargs)

    def _visualize_1d(self, **kwargs):
        return self._record("1d", kwargs)


# ---------------------------------------------------------------------------
# module metadata
# ---------------------------------------------------------------------------
def test_module_all_exact():
    import qutip.distributions as dist
    assert dist.__all__ == [
        "Distribution",
        "HarmonicOscillatorWaveFunction",
        "HarmonicOscillatorProbabilityFunction",
    ]


def test_module_public_symbols():
    import qutip.distributions as dist
    for name in (
        "Distribution",
        "HarmonicOscillatorWaveFunction",
        "HarmonicOscillatorProbabilityFunction",
        "TwoModeQuadratureCorrelation",
    ):
        assert hasattr(dist, name)


def test_public_classes_are_importable_types():
    assert isinstance(Distribution, type)
    assert isinstance(HarmonicOscillatorWaveFunction, type)
    assert isinstance(HarmonicOscillatorProbabilityFunction, type)
    assert isinstance(TwoModeQuadratureCorrelation, type)


def test_inheritance():
    assert issubclass(HarmonicOscillatorWaveFunction, Distribution)
    assert issubclass(HarmonicOscillatorProbabilityFunction, Distribution)
    assert issubclass(TwoModeQuadratureCorrelation, Distribution)


# ---------------------------------------------------------------------------
# Distribution
# ---------------------------------------------------------------------------
def test_distribution_init_defaults():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []


def test_distribution_init_sets_attributes():
    data = np.arange(6.0).reshape(2, 3)
    xvecs = [np.arange(2), np.arange(3)]
    xlabels = ["a", "b"]
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert d.data is data
    assert d.xvecs is xvecs
    assert d.xlabels is xlabels


def test_visualize_dispatch_1d():
    d = _RecordingDistribution(data=np.arange(5.0), xvecs=[np.arange(5)],
                               xlabels=["x"])
    out = d.visualize()
    assert out == ("FIG", "AX")
    (name, kwargs), = d.calls
    assert name == "1d"
    assert kwargs["fig"] is None
    assert kwargs["ax"] is None
    assert kwargs["figsize"] == (8, 6)
    assert kwargs["show_xlabel"] is True
    assert kwargs["show_ylabel"] is True
    # 1D path never forwards colorbar / cmap.
    assert "colorbar" not in kwargs
    assert "cmap" not in kwargs


def test_visualize_dispatch_2d_colormap_default():
    d = _RecordingDistribution(data=np.zeros((2, 3)),
                               xvecs=[np.arange(2), np.arange(3)],
                               xlabels=["x", "y"])
    d.visualize()
    (name, kwargs), = d.calls
    assert name == "colormap"
    assert kwargs["colorbar"] is True
    assert kwargs["cmap"] is None


def test_visualize_dispatch_2d_surface_explicit_and_other_style():
    d = _RecordingDistribution(data=np.zeros((2, 3)),
                               xvecs=[np.arange(2), np.arange(3)],
                               xlabels=["x", "y"])
    d.visualize(style="surface", colorbar=False, figsize=(4, 4))
    (name, kwargs), = d.calls
    assert name == "surface"
    assert kwargs["colorbar"] is False
    assert kwargs["figsize"] == (4, 4)

    # Anything that is not the literal "colormap" falls back to surface.
    d2 = _RecordingDistribution(data=np.zeros((2, 3)),
                                xvecs=[np.arange(2), np.arange(3)],
                                xlabels=["x", "y"])
    d2.visualize(style="weird")
    assert d2.calls[0][0] == "surface"


def test_visualize_2d_passthrough_flags():
    d = _RecordingDistribution(data=np.zeros((2, 3)),
                              xvecs=[np.arange(2), np.arange(3)],
                              xlabels=["x", "y"])
    d.visualize(show_xlabel=False, show_ylabel=False, colorbar=False, cmap="X")
    _, kwargs = d.calls[0]
    assert kwargs["show_xlabel"] is False
    assert kwargs["show_ylabel"] is False
    assert kwargs["colorbar"] is False
    assert kwargs["cmap"] == "X"


@pytest.mark.parametrize("xvecs", [[], [np.arange(2)] * 3, [np.arange(2)] * 4])
def test_visualize_not_implemented_dimensionality(xvecs):
    n = len(xvecs)
    d = Distribution(data=0.0, xvecs=xvecs,
                     xlabels=["x"] * n)
    with pytest.raises(NotImplementedError) as exc:
        d.visualize()
    assert f"{n} dimensions" in str(exc.value)


def test_marginal_returns_distribution_and_values():
    data = np.arange(6.0).reshape(2, 3)
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                     xlabels=["a", "b"])
    m = d.marginal()
    assert isinstance(m, Distribution)
    assert type(m) is Distribution
    np.testing.assert_allclose(m.data, data.mean(axis=0))
    # The reduced data drops axis ``dim`` while the surviving coordinate
    # vector/label is the one selected by ``dim``.
    np.testing.assert_array_equal(m.xvecs[0], np.arange(2))
    assert m.xlabels == ["a"]
    assert len(m.xvecs) == 1


def test_marginal_explicit_dim():
    data = np.arange(12.0).reshape(3, 4)
    d = Distribution(data=data, xvecs=[np.arange(3), np.arange(4)],
                     xlabels=["c0", "c1"])
    m = d.marginal(dim=1)
    np.testing.assert_allclose(m.data, data.mean(axis=1))
    np.testing.assert_array_equal(m.xvecs[0], np.arange(4))
    assert m.xlabels == ["c1"]


def test_marginal_1d_collapses_to_scalar_mean():
    data = np.array([1.0, 2.0, 3.0, 4.0])
    d = Distribution(data=data, xvecs=[np.arange(4)], xlabels=["x"])
    m = d.marginal(dim=0)
    assert m.data == pytest.approx(data.mean())
    np.testing.assert_array_equal(m.xvecs[0], np.arange(4))
    assert m.xlabels == ["x"]


def test_project_returns_distribution_and_values():
    data = np.array([[1.0, 5.0, 2.0], [9.0, 0.0, 3.0]])
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                     xlabels=["a", "b"])
    p = d.project()
    np.testing.assert_allclose(p.data, data.max(axis=0))
    np.testing.assert_array_equal(p.xvecs[0], np.arange(2))
    assert p.xlabels == ["a"]

    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1))
    np.testing.assert_array_equal(p1.xvecs[0], np.arange(3))
    assert p1.xlabels == ["b"]


def test_marginal_and_project_preserve_input():
    data = np.arange(6.0).reshape(2, 3)
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                     xlabels=["a", "b"])
    d.marginal()
    d.project()
    np.testing.assert_allclose(d.data, np.arange(6.0).reshape(2, 3))


# ---------------------------------------------------------------------------
# TwoModeQuadratureCorrelation
# ---------------------------------------------------------------------------
def test_twomode_init_attributes():
    t = TwoModeQuadratureCorrelation()
    assert len(t.xvecs) == 2
    assert t.theta1 == 0.0
    assert t.theta2 == 0.0
    assert t.xlabels == [r"$X_1(\theta_1)$", r"$X_2(\theta_2)$"]
    # default extent [[-5, 5], [-5, 5]] with 250 steps each
    for vec in t.xvecs:
        assert len(vec) == 250
        assert vec[0] == pytest.approx(-5.0)
        assert vec[-1] == pytest.approx(5.0)
    assert not hasattr(t, "data")


def test_twomode_init_custom_extent_steps():
    t = TwoModeQuadratureCorrelation(theta1=0.3, theta2=-0.7,
                                     extent=[[-2, 2], [-3, 3]], steps=17)
    assert t.theta1 == 0.3
    assert t.theta2 == -0.7
    np.testing.assert_allclose(t.xvecs[0], np.linspace(-2, 2, 17))
    np.testing.assert_allclose(t.xvecs[1], np.linspace(-3, 3, 17))


def test_twomode_update_dispatches_ket_vs_rho():
    psi = basis([2, 2], [0, 0])
    t_ket = TwoModeQuadratureCorrelation(psi, extent=[[-3, 3], [-3, 3]], steps=20)
    t_rho = TwoModeQuadratureCorrelation(ket2dm(psi), extent=[[-3, 3], [-3, 3]],
                                         steps=20)
    # update() picks the right branch: both shapes are (steps, steps).
    assert t_ket.data.shape == (20, 20)
    assert t_rho.data.shape == (20, 20)
    np.testing.assert_allclose(t_ket.data, t_rho.data, atol=1e-10)


def test_twomode_vacuum_matches_analytic_gaussian():
    steps = 53
    extent = [[-4, 4], [-4, 4]]
    t = TwoModeQuadratureCorrelation(basis([2, 2], [0, 0]),
                                     extent=extent, steps=steps)
    X1, X2 = np.meshgrid(t.xvecs[0], t.xvecs[1])
    analytic = np.exp(-(X1 ** 2 + X2 ** 2)) / np.pi
    np.testing.assert_allclose(t.data, analytic, atol=1e-12)
    assert np.all(t.data.real >= -1e-15)


def test_twomode_psi_is_real_nonnegative_after_abs_squared():
    psi = (basis([3, 3], [0, 0]) + basis([3, 3], [1, 2])).unit()
    t = TwoModeQuadratureCorrelation(psi, extent=[[-4, 4], [-4, 4]], steps=41)
    assert t.data.shape == (41, 41)
    np.testing.assert_allclose(t.data.imag, 0.0, atol=1e-15)
    assert np.all(t.data.real >= -1e-14)


def test_twomode_rho_matches_psi_for_pure_state():
    psi = tensor(coherent(4, 0.4), coherent(4, -0.3))
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=37)
    t_psi = TwoModeQuadratureCorrelation(psi, theta1=0.2, theta2=-0.5, **kw)
    t_rho = TwoModeQuadratureCorrelation(ket2dm(psi), theta1=0.2, theta2=-0.5, **kw)
    np.testing.assert_allclose(t_psi.data, t_rho.data, atol=1e-10)


def test_twomode_theta_affects_nonvacuum_superposition():
    psi = (basis([2, 2], [0, 0]) + basis([2, 2], [1, 1])).unit()
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=31)
    t0 = TwoModeQuadratureCorrelation(psi, theta1=0.0, theta2=0.0, **kw)
    t1 = TwoModeQuadratureCorrelation(psi, theta1=0.5, theta2=0.5, **kw)
    assert not np.allclose(t0.data, t1.data)
    # theta only rotates phases, so the total probability is conserved.
    assert t0.data.sum() == pytest.approx(t1.data.sum(), rel=1e-9)


def test_twomode_vacuum_theta_invariant():
    psi = basis([2, 2], [0, 0])
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=25)
    t0 = TwoModeQuadratureCorrelation(psi, theta1=0.0, theta2=0.0, **kw)
    t1 = TwoModeQuadratureCorrelation(psi, theta1=1.1, theta2=2.2, **kw)
    np.testing.assert_allclose(t0.data, t1.data, atol=1e-12)


def test_twomode_update_overwrites_data():
    t = TwoModeQuadratureCorrelation(extent=[[-3, 3], [-3, 3]], steps=15)
    t.update(basis([2, 2], [0, 0]))
    first = t.data.copy()
    t.update(basis([2, 2], [1, 1]))
    assert not np.allclose(first, t.data)


# ---------------------------------------------------------------------------
# HarmonicOscillatorWaveFunction
# ---------------------------------------------------------------------------
def test_wavefunction_init_attributes_and_no_data():
    w = HarmonicOscillatorWaveFunction(omega=2.0, extent=[-3, 3], steps=50)
    assert w.omega == 2.0
    assert len(w.xvecs) == 1
    assert w.xlabels == [r"$x$"]
    np.testing.assert_allclose(w.xvecs[0], np.linspace(-3, 3, 50))
    assert not hasattr(w, "data")


def test_wavefunction_init_with_psi_populates_data():
    w = HarmonicOscillatorWaveFunction(basis(4, 0), extent=[-4, 4], steps=40)
    assert hasattr(w, "data")
    assert w.data.shape == (40,)
    assert np.iscomplexobj(w.data)


def test_wavefunction_fock_matches_analytic_hermite():
    x = np.linspace(-8, 8, 401)
    for n in range(5):
        w = HarmonicOscillatorWaveFunction(basis(6, n), omega=1.0,
                                           extent=[-8, 8], steps=401)
        analytic = (1.0 / np.sqrt(2 ** n * factorial(n) * np.sqrt(np.pi))
                    * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x))
        np.testing.assert_allclose(w.data, analytic, atol=1e-10)


def test_wavefunction_fock_normalization():
    x = np.linspace(-9, 9, 4001)
    for n in range(4):
        w = HarmonicOscillatorWaveFunction(basis(6, n), omega=1.0,
                                           extent=[-9, 9], steps=4001)
        assert _integral(np.abs(w.data) ** 2, x) == pytest.approx(1.0, abs=1e-6)


def test_wavefunction_omega_scaling_is_fourth_root():
    kw = dict(extent=[-6, 6], steps=200)
    w1 = HarmonicOscillatorWaveFunction(basis(5, 1), omega=1.0, **kw)
    w16 = HarmonicOscillatorWaveFunction(basis(5, 1), omega=16.0, **kw)
    ratio = w16.data / w1.data
    np.testing.assert_allclose(ratio.real, 16.0 ** 0.25, rtol=1e-10)
    np.testing.assert_allclose(ratio.imag, 0.0, atol=1e-12)


def test_wavefunction_is_linear_in_coefficients():
    psi = (basis(4, 0) + 2.0 * basis(4, 2)).unit()
    kw = dict(extent=[-6, 6], steps=201)
    sup = HarmonicOscillatorWaveFunction(psi, **kw).data
    c0 = psi.full()[0, 0]
    c2 = psi.full()[2, 0]
    lin = (c0 * HarmonicOscillatorWaveFunction(basis(4, 0), **kw).data
           + c2 * HarmonicOscillatorWaveFunction(basis(4, 2), **kw).data)
    np.testing.assert_allclose(sup, lin, atol=1e-12)


def test_wavefunction_fock_states_are_orthogonal():
    x = np.linspace(-9, 9, 5000)
    w0 = HarmonicOscillatorWaveFunction(basis(6, 0), extent=[-9, 9], steps=5000)
    w1 = HarmonicOscillatorWaveFunction(basis(6, 1), extent=[-9, 9], steps=5000)
    overlap = _trapezoid((np.conj(w0.data) * w1.data).real, x)
    assert overlap == pytest.approx(0.0, abs=1e-6)


def test_wavefunction_update_overwrites():
    w = HarmonicOscillatorWaveFunction(extent=[-5, 5], steps=120)
    w.update(basis(5, 0))
    a = w.data.copy()
    w.update(basis(5, 1))
    assert not np.allclose(a, w.data)
    assert w.data.shape == (120,)


# ---------------------------------------------------------------------------
# HarmonicOscillatorProbabilityFunction
# ---------------------------------------------------------------------------
def test_probability_init_attributes_and_no_data():
    p = HarmonicOscillatorProbabilityFunction(omega=3.0, extent=[-2, 2], steps=33)
    assert p.omega == 3.0
    assert len(p.xvecs) == 1
    assert p.xlabels == [r"$x$"]
    np.testing.assert_allclose(p.xvecs[0], np.linspace(-2, 2, 33))
    assert not hasattr(p, "data")
    # wrong / real-valued Qobj: irrelevant here; but the third positional
    # parameter is the extent, guard against accidental signature drift.
    assert HarmonicOscillatorProbabilityFunction(
        None, 3.0, [-2, 2], 33).omega == 3.0


def test_probability_ket_is_converted_to_dm():
    kw = dict(extent=[-6, 6], steps=300)
    p_ket = HarmonicOscillatorProbabilityFunction(basis(4, 2), **kw)
    p_dm = HarmonicOscillatorProbabilityFunction(ket2dm(basis(4, 2)), **kw)
    np.testing.assert_allclose(p_ket.data, p_dm.data, atol=1e-12)


def test_probability_vacuum_matches_analytic():
    x = np.linspace(-4, 4, 121)
    p = HarmonicOscillatorProbabilityFunction(ket2dm(basis(4, 0)), omega=1.0,
                                              extent=[-4, 4], steps=121)
    analytic = (1.0 / np.sqrt(np.pi)) * np.exp(-x ** 2)
    np.testing.assert_allclose(p.data, analytic, atol=1e-12)


def test_probability_equals_abs_wavefunction_squared():
    kw = dict(extent=[-6, 6], steps=300)
    psi = (basis(5, 0) + 0.5 * basis(5, 2) + 0.3j * basis(5, 3)).unit()
    w = HarmonicOscillatorWaveFunction(psi, omega=1.4, **kw)
    p = HarmonicOscillatorProbabilityFunction(ket2dm(psi), omega=1.4, **kw)
    np.testing.assert_allclose(p.data.real, np.abs(w.data) ** 2, atol=1e-10)
    np.testing.assert_allclose(p.data.imag, 0.0, atol=1e-12)


def test_probability_diagonal_is_real_and_nonnegative():
    x = np.linspace(-8, 8, 3001)
    rho = 0.3 * thermal_dm(6, 1.0) + 0.7 * ket2dm(coherent(6, 0.6))
    p = HarmonicOscillatorProbabilityFunction(rho, omega=1.0,
                                              extent=[-8, 8], steps=3001)
    np.testing.assert_allclose(p.data.imag, 0.0, atol=1e-12)
    assert np.all(p.data.real >= -1e-10)
    # For a normalised state the distribution integrates to the trace.
    assert _integral(p.data, x) == pytest.approx(rho.tr(), abs=1e-6)


def test_probability_offdiagonal_contribution_is_complex_capable():
    # A non-Hermitian matrix must produce a complex-valued grid (the code
    # deliberately keeps the full matrix product, not just the real part).
    rho = Qobj(np.array([[0.5, 0.5j], [0.0, 0.5]], dtype=complex))
    p = HarmonicOscillatorProbabilityFunction(rho, omega=1.0,
                                              extent=[-3, 3], steps=40)
    assert np.iscomplexobj(p.data)
    assert np.abs(p.data.imag).max() > 0


def test_probability_update_overwrites():
    p = HarmonicOscillatorProbabilityFunction(extent=[-4, 4], steps=100)
    p.update(basis(4, 0))
    a = p.data.copy()
    p.update(basis(4, 3))
    assert not np.allclose(a, p.data)


def test_probability_matches_wavefunction_for_fock_states():
    x = np.linspace(-8, 8, 2001)
    for n in range(4):
        w = HarmonicOscillatorWaveFunction(basis(5, n), extent=[-8, 8], steps=2001)
        p = HarmonicOscillatorProbabilityFunction(ket2dm(basis(5, n)),
                                                  extent=[-8, 8], steps=2001)
        np.testing.assert_allclose(p.data.real, np.abs(w.data) ** 2, atol=1e-10)
        assert _integral(p.data, x) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# refinement pass: edge cases and additional invariants
# ---------------------------------------------------------------------------
def test_marginal_negative_dim():
    data = np.arange(6.0).reshape(2, 3)
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                     xlabels=["a", "b"])
    m = d.marginal(dim=-1)
    np.testing.assert_allclose(m.data, data.mean(axis=-1))
    np.testing.assert_array_equal(m.xvecs[0], np.arange(3))
    assert m.xlabels == ["b"]


def test_project_negative_dim():
    data = np.arange(6.0).reshape(2, 3)
    d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                     xlabels=["a", "b"])
    p = d.project(dim=-1)
    np.testing.assert_allclose(p.data, data.max(axis=-1))
    np.testing.assert_array_equal(p.xvecs[0], np.arange(3))
    assert p.xlabels == ["b"]


def test_distribution_default_lists_not_aliased_by_mutation():
    d1 = Distribution()
    d2 = Distribution()
    # Defaults are never mutated by the class; a fresh call still sees [].
    assert d1.xvecs == [] and d2.xvecs == []
    assert d1.xlabels == [] and d2.xlabels == []


def test_wavefunction_parity():
    # Real Fock amplitudes satisfy psi_n(-x) = (-1)^n psi_n(x).
    for n in range(5):
        w = HarmonicOscillatorWaveFunction(basis(5, n), omega=1.0,
                                           extent=[-6, 6], steps=401)
        np.testing.assert_allclose(w.data, ((-1) ** n) * w.data[::-1], atol=1e-10)


def test_probability_reflection_symmetry():
    for n in range(5):
        p = HarmonicOscillatorProbabilityFunction(ket2dm(basis(5, n)), omega=1.0,
                                                  extent=[-6, 6], steps=401)
        np.testing.assert_allclose(p.data.real, p.data.real[::-1], atol=1e-10)


def test_wavefunction_numpy_array_argument_raises_valueerror():
    # ``__init__`` uses ``if psi:`` on the truthiness of the argument; a numpy
    # array with >1 element is ambiguous, which surfaces as a ValueError.
    with pytest.raises(ValueError):
        HarmonicOscillatorWaveFunction(np.array([1.0, 0.0, 0.0]),
                                       extent=[-3, 3], steps=10)


def test_twomode_update_psi_matches_update():
    psi = tensor(coherent(3, 0.3), coherent(3, -0.2))
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=30)
    t_update = TwoModeQuadratureCorrelation(psi, **kw)
    t_direct = TwoModeQuadratureCorrelation(**kw)
    t_direct.update_psi(psi)
    np.testing.assert_allclose(t_update.data, t_direct.data, atol=1e-12)


def test_twomode_update_rho_matches_update():
    rho = ket2dm(tensor(coherent(3, 0.3), coherent(3, -0.2)))
    kw = dict(extent=[[-4, 4], [-4, 4]], steps=30)
    t_update = TwoModeQuadratureCorrelation(rho, **kw)
    t_direct = TwoModeQuadratureCorrelation(**kw)
    t_direct.update_rho(rho)
    np.testing.assert_allclose(t_update.data, t_direct.data, atol=1e-12)


def test_twomode_vacuum_2d_integral_is_unity():
    t = TwoModeQuadratureCorrelation(basis([2, 2], [0, 0]),
                                     extent=[[-4, 4], [-4, 4]], steps=81)
    inner = _trapezoid(t.data.real, t.xvecs[1], axis=1)
    total = _trapezoid(inner, t.xvecs[0])
    assert total == pytest.approx(1.0, abs=1e-5)


def test_twomode_inherited_marginal_produces_1d_distribution():
    psi = basis([2, 2], [0, 0])
    t = TwoModeQuadratureCorrelation(psi, extent=[[-3, 3], [-3, 3]], steps=41)
    m = t.marginal(dim=0)
    assert type(m) is Distribution
    assert m.data.shape == (41,)
    np.testing.assert_allclose(m.data, t.data.mean(axis=0))
    np.testing.assert_array_equal(m.xvecs[0], t.xvecs[0])


def test_twomode_data_dtype_differs_between_psi_and_rho_paths():
    psi = basis([2, 2], [0, 0])
    kw = dict(extent=[[-3, 3], [-3, 3]], steps=16)
    t_psi = TwoModeQuadratureCorrelation(psi, **kw)
    t_rho = TwoModeQuadratureCorrelation(ket2dm(psi), **kw)
    # psi path stores |p|^2 (real); rho path stores the complex amplitude.
    assert not np.iscomplexobj(t_psi.data)
    assert np.iscomplexobj(t_rho.data)
