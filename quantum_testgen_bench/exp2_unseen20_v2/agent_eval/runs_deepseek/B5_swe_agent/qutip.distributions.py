"""Deterministic pytest unit tests for qutip.distributions."""

import numpy as np
import pytest

import qutip
from qutip.distributions import (
    Distribution,
    HarmonicOscillatorWaveFunction,
    HarmonicOscillatorProbabilityFunction,
    TwoModeQuadratureCorrelation,
)

try:
    import matplotlib  # noqa: F401
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

requires_mpl = pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")


class TestModule:
    def test_all_exports(self):
        import qutip.distributions as mod
        assert set(mod.__all__) == {
            "Distribution",
            "HarmonicOscillatorWaveFunction",
            "HarmonicOscillatorProbabilityFunction",
        }

    def test_symbols_importable(self):
        import qutip.distributions as mod
        for name in mod.__all__:
            assert hasattr(mod, name)

    def test_two_mode_class_available(self):
        import qutip.distributions as mod
        assert hasattr(mod, "TwoModeQuadratureCorrelation")


# ---------------------------------------------------------------------------
# Distribution base class
# ---------------------------------------------------------------------------

class TestDistributionInit:
    def test_defaults(self):
        d = Distribution()
        assert d.data is None
        assert d.xvecs == []
        assert d.xlabels == []

    def test_explicit(self):
        data = np.arange(6).reshape(2, 3)
        xvecs = [np.arange(2), np.arange(3)]
        xlabels = ["a", "b"]
        d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
        assert d.data is data
        assert d.xvecs is xvecs
        assert d.xlabels is xlabels

    def test_default_xvecs_is_shared_mutable(self):
        # NOTE: the source uses mutable default arguments, so the default
        # list object is shared between instances.  We assert the actual
        # (documented) behaviour and restore state afterwards.
        d1 = Distribution()
        d2 = Distribution()
        assert d1.xvecs is d2.xvecs
        try:
            d1.xvecs.append(1)
            assert d2.xvecs == [1]
        finally:
            d1.xvecs.clear()


class TestMarginal:
    def test_marginal_dim0(self):
        data = np.arange(6).reshape(2, 3).astype(float)
        d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                         xlabels=["a", "b"])
        m = d.marginal(0)
        assert isinstance(m, Distribution)
        np.testing.assert_allclose(m.data, data.mean(axis=0))
        assert len(m.xvecs) == 1
        # source selects xvecs[dim] (not the reduced axis)
        np.testing.assert_array_equal(m.xvecs[0], np.arange(2))
        assert m.xlabels == ["a"]

    def test_marginal_dim1(self):
        data = np.arange(6).reshape(2, 3).astype(float)
        d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                         xlabels=["a", "b"])
        m = d.marginal(1)
        np.testing.assert_allclose(m.data, data.mean(axis=1))
        np.testing.assert_array_equal(m.xvecs[0], np.arange(3))
        assert m.xlabels == ["b"]

    def test_marginal_default_dim(self):
        data = np.arange(6).reshape(2, 3).astype(float)
        d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                         xlabels=["a", "b"])
        np.testing.assert_allclose(d.marginal().data, d.marginal(0).data)

    def test_marginal_returns_new_object(self):
        data = np.arange(6).reshape(2, 3).astype(float)
        d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                         xlabels=["a", "b"])
        m = d.marginal(0)
        assert m is not d
        assert m.data is not d.data


class TestProject:
    def test_project_dim0(self):
        data = np.arange(6).reshape(2, 3).astype(float)
        d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                         xlabels=["a", "b"])
        p = d.project(0)
        assert isinstance(p, Distribution)
        np.testing.assert_allclose(p.data, data.max(axis=0))
        np.testing.assert_array_equal(p.xvecs[0], np.arange(2))
        assert p.xlabels == ["a"]

    def test_project_dim1(self):
        data = np.arange(6).reshape(2, 3).astype(float)
        d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                         xlabels=["a", "b"])
        p = d.project(1)
        np.testing.assert_allclose(p.data, data.max(axis=1))
        np.testing.assert_array_equal(p.xvecs[0], np.arange(3))
        assert p.xlabels == ["b"]

    def test_project_default_dim(self):
        data = np.arange(6).reshape(2, 3).astype(float)
        d = Distribution(data=data, xvecs=[np.arange(2), np.arange(3)],
                         xlabels=["a", "b"])
        np.testing.assert_allclose(d.project().data, d.project(0).data)


class TestMarginalProject1D:
    def test_marginal_1d_collapses_to_scalar(self):
        # For 1D data, mean(axis=0) reduces to a scalar.
        x = np.linspace(0, 1, 5)
        data = np.arange(5).astype(float)
        d = Distribution(data=data, xvecs=[x], xlabels=["x"])
        m = d.marginal(0)
        assert np.ndim(m.data) == 0
        assert float(m.data) == pytest.approx(data.mean())
        np.testing.assert_array_equal(m.xvecs[0], x)
        assert m.xlabels == ["x"]

    def test_project_1d_collapses_to_scalar(self):
        x = np.linspace(0, 1, 5)
        data = np.arange(5).astype(float)
        d = Distribution(data=data, xvecs=[x], xlabels=["x"])
        p = d.project(0)
        assert np.ndim(p.data) == 0
        assert float(p.data) == pytest.approx(data.max())


class TestVisualizeDispatch:
    def test_zero_dim_raises(self):
        d = Distribution()
        with pytest.raises(NotImplementedError):
            d.visualize()

    def test_three_dim_raises(self):
        d = Distribution(data=np.zeros((2, 2, 2)),
                         xvecs=[np.arange(2)] * 3,
                         xlabels=["a", "b", "c"])
        with pytest.raises(NotImplementedError):
            d.visualize()

    def test_error_message_contains_dim(self):
        d = Distribution(data=np.zeros((2, 2, 2, 2)),
                         xvecs=[np.arange(2)] * 4,
                         xlabels=list("abcd"))
        with pytest.raises(NotImplementedError, match="4 dimensions"):
            d.visualize()


@requires_mpl
class TestVisualize1D:
    def _dist(self):
        x = np.linspace(-3, 3, 40)
        return Distribution(data=np.exp(-x ** 2).astype(complex),
                            xvecs=[x], xlabels=["x"])

    def test_returns_fig_ax(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize()
        assert fig is not None and ax is not None
        plt.close(fig)

    def test_uses_given_ax(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        f2, a2 = self._dist().visualize(fig=fig, ax=ax)
        assert a2 is ax
        plt.close(fig)

    def test_labels(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize()
        assert ax.get_xlabel() == "x"
        assert ax.get_ylabel() == "Marginal distribution"
        plt.close(fig)

    def test_no_labels(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize(show_xlabel=False,
                                         show_ylabel=False)
        assert ax.get_xlabel() == ""
        assert ax.get_ylabel() == ""
        plt.close(fig)


@requires_mpl
class TestVisualize2D:
    def _dist(self):
        x = np.linspace(-3, 3, 20)
        y = np.linspace(-3, 3, 20)
        X, Y = np.meshgrid(x, y)
        return Distribution(data=np.exp(-(X ** 2 + Y ** 2)).astype(complex),
                            xvecs=[x, y], xlabels=["x", "y"])

    def test_colormap(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize(style="colormap")
        assert fig is not None and ax is not None
        plt.close(fig)

    def test_surface(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize(style="surface")
        assert fig is not None and ax is not None
        plt.close(fig)

    def test_unknown_style_falls_back_to_surface(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize(style="not-a-style")
        assert fig is not None and ax is not None
        plt.close(fig)

    def test_colorbar_false(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize(colorbar=False)
        assert len(fig.axes) == 1
        plt.close(fig)

    def test_colorbar_true(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize(colorbar=True)
        assert len(fig.axes) >= 2
        plt.close(fig)

    def test_custom_cmap(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize(cmap=matplotlib.colormaps["viridis"])
        assert fig is not None
        plt.close(fig)

    def test_labels(self):
        import matplotlib.pyplot as plt
        fig, ax = self._dist().visualize()
        assert ax.get_xlabel() == "x"
        assert ax.get_ylabel() == "y"
        plt.close(fig)


# ---------------------------------------------------------------------------
# HarmonicOscillatorWaveFunction
# ---------------------------------------------------------------------------

class TestHOWaveFunction:
    def test_no_psi_no_data(self):
        w = HarmonicOscillatorWaveFunction()
        assert not hasattr(w, "data")
        assert w.omega == 1.0
        assert w.xlabels == [r"$x$"]
        assert len(w.xvecs) == 1

    def test_xvecs_extent_steps(self):
        w = HarmonicOscillatorWaveFunction(extent=[-2, 3], steps=11)
        x = w.xvecs[0]
        assert len(x) == 11
        assert x[0] == pytest.approx(-2.0)
        assert x[-1] == pytest.approx(3.0)

    def test_ground_state_analytic(self):
        w = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), steps=101)
        x = w.xvecs[0]
        expected = (1 / np.pi) ** 0.25 * np.exp(-x ** 2 / 2)
        np.testing.assert_allclose(w.data, expected, atol=1e-10)

    def test_data_dtype_complex(self):
        w = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), steps=20)
        assert w.data.dtype == complex
        assert w.data.shape == (20,)

    def test_omega_scaling(self):
        w1 = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), omega=1.0,
                                            steps=50)
        w4 = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), omega=4.0,
                                            steps=50)
        np.testing.assert_allclose(w4.data, w1.data * 4.0 ** 0.25)

    def test_first_excited_orthogonal_to_ground(self):
        w0 = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), steps=201)
        w1 = HarmonicOscillatorWaveFunction(qutip.basis(5, 1), steps=201)
        x = w0.xvecs[0]
        overlap = np.trapezoid(np.conj(w0.data) * w1.data, x)
        assert abs(overlap) < 1e-6

    def test_superposition_linearity(self):
        psi0 = qutip.basis(5, 0)
        psi1 = qutip.basis(5, 1)
        w0 = HarmonicOscillatorWaveFunction(psi0, steps=101)
        w1 = HarmonicOscillatorWaveFunction(psi1, steps=101)
        c0, c1 = 0.6, 0.8
        psi = (c0 * psi0 + c1 * psi1).unit()
        w = HarmonicOscillatorWaveFunction(psi, steps=101)
        np.testing.assert_allclose(w.data, c0 * w0.data + c1 * w1.data,
                                   atol=1e-10)

    def test_update_method(self):
        w = HarmonicOscillatorWaveFunction(steps=50)
        w.update(qutip.basis(5, 0))
        x = w.xvecs[0]
        expected = (1 / np.pi) ** 0.25 * np.exp(-x ** 2 / 2)
        np.testing.assert_allclose(w.data, expected, atol=1e-10)

    def test_update_overwrites(self):
        w = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), steps=50)
        first = w.data.copy()
        w.update(qutip.basis(5, 1))
        assert not np.allclose(first, w.data)

    def test_normalization_ground(self):
        w = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), steps=501)
        x = w.xvecs[0]
        norm = np.trapezoid(np.abs(w.data) ** 2, x)
        assert norm == pytest.approx(1.0, abs=1e-4)

    def test_first_excited_analytic(self):
        w = HarmonicOscillatorWaveFunction(qutip.basis(5, 1), steps=201)
        x = w.xvecs[0]
        expected = (1 / np.pi) ** 0.25 * np.sqrt(2) * x * np.exp(-x ** 2 / 2)
        np.testing.assert_allclose(w.data, expected, atol=1e-8)

    def test_complex_coefficient_phase(self):
        psi = (1j * qutip.basis(5, 0)).unit()
        w = HarmonicOscillatorWaveFunction(psi, steps=50)
        x = w.xvecs[0]
        expected = 1j * (1 / np.pi) ** 0.25 * np.exp(-x ** 2 / 2)
        np.testing.assert_allclose(w.data, expected, atol=1e-10)

    def test_orthonormal_states(self):
        w0 = HarmonicOscillatorWaveFunction(qutip.basis(5, 0), steps=301)
        w1 = HarmonicOscillatorWaveFunction(qutip.basis(5, 1), steps=301)
        w2 = HarmonicOscillatorWaveFunction(qutip.basis(5, 2), steps=301)
        x = w0.xvecs[0]
        for a, b in [(w0, w1), (w0, w2), (w1, w2)]:
            overlap = np.trapezoid(np.conj(a.data) * b.data, x)
            assert abs(overlap) < 1e-6

    def test_omega_does_not_change_xvecs(self):
        w1 = HarmonicOscillatorWaveFunction(omega=1.0, steps=20)
        w2 = HarmonicOscillatorWaveFunction(omega=3.0, steps=20)
        np.testing.assert_array_equal(w1.xvecs[0], w2.xvecs[0])


# ---------------------------------------------------------------------------
# HarmonicOscillatorProbabilityFunction
# ---------------------------------------------------------------------------

class TestHOProbabilityFunction:
    def test_no_rho_no_data(self):
        p = HarmonicOscillatorProbabilityFunction()
        assert not hasattr(p, "data")
        assert p.omega == 1.0
        assert p.xlabels == [r"$x$"]

    def test_xvecs_extent_steps(self):
        p = HarmonicOscillatorProbabilityFunction(extent=[-1, 1], steps=7)
        assert len(p.xvecs[0]) == 7
        assert p.xvecs[0][0] == pytest.approx(-1.0)
        assert p.xvecs[0][-1] == pytest.approx(1.0)

    def test_ground_state_density_matrix(self):
        rho = qutip.ket2dm(qutip.basis(5, 0))
        p = HarmonicOscillatorProbabilityFunction(rho, steps=101)
        x = p.xvecs[0]
        expected = (1 / np.pi) ** 0.5 * np.exp(-x ** 2)
        np.testing.assert_allclose(p.data, expected, atol=1e-10)

    def test_ket_input_converted(self):
        p_ket = HarmonicOscillatorProbabilityFunction(qutip.basis(5, 0),
                                                      steps=101)
        p_rho = HarmonicOscillatorProbabilityFunction(
            qutip.ket2dm(qutip.basis(5, 0)), steps=101)
        np.testing.assert_allclose(p_ket.data, p_rho.data, atol=1e-12)

    def test_data_shape(self):
        p = HarmonicOscillatorProbabilityFunction(
            qutip.ket2dm(qutip.basis(5, 0)), steps=33)
        assert p.data.shape == (33,)

    def test_omega_scaling(self):
        rho = qutip.ket2dm(qutip.basis(5, 0))
        p1 = HarmonicOscillatorProbabilityFunction(rho, omega=1.0, steps=50)
        p4 = HarmonicOscillatorProbabilityFunction(rho, omega=4.0, steps=50)
        np.testing.assert_allclose(p4.data, p1.data * np.sqrt(4.0))

    def test_update_method(self):
        p = HarmonicOscillatorProbabilityFunction(steps=50)
        p.update(qutip.ket2dm(qutip.basis(5, 0)))
        x = p.xvecs[0]
        expected = (1 / np.pi) ** 0.5 * np.exp(-x ** 2)
        np.testing.assert_allclose(p.data, expected, atol=1e-10)

    def test_normalization_ground(self):
        p = HarmonicOscillatorProbabilityFunction(
            qutip.ket2dm(qutip.basis(5, 0)), steps=501)
        x = p.xvecs[0]
        norm = np.trapezoid(np.real(p.data), x)
        assert norm == pytest.approx(1.0, abs=1e-4)

    def test_thermal_like_mixture_nonnegative(self):
        rho = 0.5 * qutip.ket2dm(qutip.basis(5, 0)) + \
            0.5 * qutip.ket2dm(qutip.basis(5, 1))
        p = HarmonicOscillatorProbabilityFunction(rho, steps=101)
        assert np.all(np.real(p.data) >= -1e-12)

    def test_first_excited_analytic(self):
        p = HarmonicOscillatorProbabilityFunction(
            qutip.ket2dm(qutip.basis(5, 1)), steps=201)
        x = p.xvecs[0]
        expected = (1 / np.pi) ** 0.5 * 2 * x ** 2 * np.exp(-x ** 2)
        np.testing.assert_allclose(p.data, expected, atol=1e-8)

    def test_mixture_is_weighted_sum(self):
        rho0 = qutip.ket2dm(qutip.basis(5, 0))
        rho1 = qutip.ket2dm(qutip.basis(5, 1))
        p0 = HarmonicOscillatorProbabilityFunction(rho0, steps=101)
        p1 = HarmonicOscillatorProbabilityFunction(rho1, steps=101)
        w = 0.3
        rho = (1 - w) * rho0 + w * rho1
        p = HarmonicOscillatorProbabilityFunction(rho, steps=101)
        np.testing.assert_allclose(p.data, (1 - w) * p0.data + w * p1.data,
                                   atol=1e-10)

    def test_update_overwrites(self):
        p = HarmonicOscillatorProbabilityFunction(
            qutip.ket2dm(qutip.basis(5, 0)), steps=50)
        first = p.data.copy()
        p.update(qutip.ket2dm(qutip.basis(5, 1)))
        assert not np.allclose(first, p.data)


# ---------------------------------------------------------------------------
# TwoModeQuadratureCorrelation
# ---------------------------------------------------------------------------

class TestTwoModeQuadratureCorrelation:
    def _psi(self, n=3):
        return qutip.tensor(qutip.basis(n, 0), qutip.basis(n, 0))

    def test_init_no_state(self):
        c = TwoModeQuadratureCorrelation(steps=10)
        assert not hasattr(c, "data")
        assert c.theta1 == 0.0
        assert c.theta2 == 0.0
        assert len(c.xvecs) == 2
        assert len(c.xvecs[0]) == 10
        assert c.xlabels == [r"$X_1(\theta_1)$", r"$X_2(\theta_2)$"]

    def test_extent(self):
        c = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-3, 3]], steps=5)
        np.testing.assert_allclose(c.xvecs[0][0], -2.0)
        np.testing.assert_allclose(c.xvecs[0][-1], 2.0)
        np.testing.assert_allclose(c.xvecs[1][0], -3.0)
        np.testing.assert_allclose(c.xvecs[1][-1], 3.0)

    def test_theta_stored(self):
        c = TwoModeQuadratureCorrelation(theta1=0.3, theta2=0.7, steps=5)
        assert c.theta1 == 0.3
        assert c.theta2 == 0.7

    def test_update_psi(self):
        c = TwoModeQuadratureCorrelation(self._psi(), steps=20)
        assert c.data.shape == (20, 20)
        assert np.all(np.real(c.data) >= -1e-12)

    def test_update_rho(self):
        rho = qutip.tensor(qutip.ket2dm(qutip.basis(3, 0)),
                           qutip.ket2dm(qutip.basis(3, 0)))
        c = TwoModeQuadratureCorrelation(rho, steps=20)
        assert c.data.shape == (20, 20)

    def test_update_dispatch(self):
        c = TwoModeQuadratureCorrelation(steps=20)
        c.update(self._psi())
        assert c.data.shape == (20, 20)

    def test_psi_rho_consistency(self):
        psi = self._psi()
        rho = qutip.ket2dm(psi)
        c_psi = TwoModeQuadratureCorrelation(psi, steps=15)
        c_rho = TwoModeQuadratureCorrelation(rho, steps=15)
        np.testing.assert_allclose(np.real(c_psi.data),
                                   np.real(c_rho.data), atol=1e-8)

    def test_theta_effect_on_superposition(self):
        # A single Fock state |00> is phase-insensitive; use a superposition
        # so that theta1 actually changes the distribution.
        psi = (qutip.tensor(qutip.basis(3, 0), qutip.basis(3, 0))
               + qutip.tensor(qutip.basis(3, 1), qutip.basis(3, 0))).unit()
        c0 = TwoModeQuadratureCorrelation(psi, theta1=0.0, steps=15)
        c1 = TwoModeQuadratureCorrelation(psi, theta1=0.5, steps=15)
        assert not np.allclose(c0.data, c1.data)

    def test_theta_no_effect_on_fock00(self):
        c0 = TwoModeQuadratureCorrelation(self._psi(), theta1=0.0, steps=15)
        c1 = TwoModeQuadratureCorrelation(self._psi(), theta1=0.5, steps=15)
        np.testing.assert_allclose(c0.data, c1.data, atol=1e-12)

    def test_theta_zero_symmetric(self):
        c = TwoModeQuadratureCorrelation(self._psi(), steps=15)
        np.testing.assert_allclose(c.data, c.data.T, atol=1e-10)

    def test_update_rho_direct(self):
        rho = qutip.tensor(qutip.ket2dm(qutip.basis(3, 0)),
                           qutip.ket2dm(qutip.basis(3, 0)))
        c = TwoModeQuadratureCorrelation(steps=15)
        c.update_rho(rho)
        assert c.data.shape == (15, 15)

    def test_update_psi_direct(self):
        c = TwoModeQuadratureCorrelation(steps=15)
        c.update_psi(self._psi())
        assert c.data.shape == (15, 15)

    def test_update_psi_rho_agree(self):
        psi = self._psi()
        c1 = TwoModeQuadratureCorrelation(steps=15)
        c1.update_psi(psi)
        c2 = TwoModeQuadratureCorrelation(steps=15)
        c2.update_rho(qutip.ket2dm(psi))
        np.testing.assert_allclose(np.real(c1.data), np.real(c2.data),
                                   atol=1e-8)

    def test_data_nonnegative(self):
        c = TwoModeQuadratureCorrelation(self._psi(), steps=15)
        assert np.all(np.real(c.data) >= -1e-12)

    def test_theta2_effect_on_superposition(self):
        psi = (qutip.tensor(qutip.basis(3, 0), qutip.basis(3, 0))
               + qutip.tensor(qutip.basis(3, 0), qutip.basis(3, 1))).unit()
        c0 = TwoModeQuadratureCorrelation(psi, theta2=0.0, steps=15)
        c1 = TwoModeQuadratureCorrelation(psi, theta2=0.5, steps=15)
        assert not np.allclose(c0.data, c1.data)

    def test_is_distribution_subclass(self):
        assert issubclass(TwoModeQuadratureCorrelation, Distribution)
        c = TwoModeQuadratureCorrelation(self._psi(), steps=10)
        m = c.marginal(0)
        assert isinstance(m, Distribution)
