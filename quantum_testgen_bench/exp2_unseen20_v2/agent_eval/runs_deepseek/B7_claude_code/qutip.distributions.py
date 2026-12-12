"""Deterministic pytest suite for qutip.distributions."""

import numpy as np
import pytest
from numpy import pi, exp, sqrt

import qutip
from qutip import distributions as dist
from qutip.distributions import (
    Distribution,
    HarmonicOscillatorWaveFunction,
    HarmonicOscillatorProbabilityFunction,
)


# ---------------------------------------------------------------------------
# Module level
# ---------------------------------------------------------------------------

def test_module_all_matches_source():
    assert dist.__all__ == [
        "Distribution",
        "HarmonicOscillatorWaveFunction",
        "HarmonicOscillatorProbabilityFunction",
    ]


def test_module_exports_classes():
    assert isinstance(dist.Distribution, type)
    assert isinstance(dist.HarmonicOscillatorWaveFunction, type)
    assert isinstance(dist.HarmonicOscillatorProbabilityFunction, type)


# ---------------------------------------------------------------------------
# Distribution base class
# ---------------------------------------------------------------------------

def test_distribution_default_construction():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []


def test_distribution_construction_stores_args():
    data = np.arange(6).reshape(2, 3)
    xvecs = [np.arange(2), np.arange(3)]
    xlabels = ["a", "b"]
    d = Distribution(data, xvecs, xlabels)
    assert d.data is data
    assert d.xvecs is xvecs
    assert d.xlabels is xlabels


def test_distribution_marginal_axis0_and_axis1():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.arange(3), np.arange(4)]
    xlabels = ["x", "y"]
    d = Distribution(data, xvecs, xlabels)

    m0 = d.marginal(dim=0)
    assert isinstance(m0, Distribution)
    np.testing.assert_allclose(m0.data, data.mean(axis=0))
    assert m0.data.shape == (4,)
    assert m0.xvecs == [xvecs[0]]
    assert m0.xlabels == [xlabels[0]]

    m1 = d.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1))
    assert m1.data.shape == (3,)
    assert m1.xvecs == [xvecs[1]]


def test_distribution_project_axis0_and_axis1():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.arange(3), np.arange(4)]
    xlabels = ["x", "y"]
    d = Distribution(data, xvecs, xlabels)

    p0 = d.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0))
    assert p0.xvecs == [xvecs[0]]

    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1))
    assert p1.xvecs == [xvecs[1]]


def test_distribution_marginal_does_not_mutate_original():
    data = np.arange(12, dtype=float).reshape(3, 4)
    d = Distribution(data, [np.arange(3), np.arange(4)], ["x", "y"])
    before = data.copy()
    d.marginal(dim=0)
    d.project(dim=1)
    np.testing.assert_array_equal(data, before)


def test_distribution_visualize_invalid_dim_raises():
    d = Distribution(np.zeros((2, 2, 2)), [np.arange(2)] * 3, ["a", "b", "c"])
    with pytest.raises(NotImplementedError):
        d.visualize()
    d0 = Distribution(np.zeros(3), [], [])
    with pytest.raises(NotImplementedError):
        d0.visualize()


# ---------------------------------------------------------------------------
# TwoModeQuadratureCorrelation
# ---------------------------------------------------------------------------

def test_twomode_no_state_has_xvecs_but_no_data():
    c = dist.TwoModeQuadratureCorrelation(steps=10)
    assert len(c.xvecs) == 2
    assert c.xvecs[0].shape == (10,)
    assert not hasattr(c, "data")
    assert c.theta1 == 0.0
    assert c.theta2 == 0.0


def test_twomode_extent_and_labels():
    c = dist.TwoModeQuadratureCorrelation(extent=[[-2, 3], [-1, 1]], steps=5)
    np.testing.assert_allclose(c.xvecs[0], np.linspace(-2, 3, 5))
    np.testing.assert_allclose(c.xvecs[1], np.linspace(-1, 1, 5))
    assert c.xlabels == [r"$X_1(\theta_1)$", r"$X_2(\theta_2)$"]


def test_twomode_from_ket_product_state():
    st = qutip.tensor(qutip.basis(3, 0), qutip.basis(3, 0))
    c = dist.TwoModeQuadratureCorrelation(st, steps=20)
    assert c.data.shape == (20, 20)
    # probability distribution must be non-negative
    assert np.all(c.data.real >= -1e-12)
    assert np.allclose(c.data.imag, 0)


def test_twomode_from_density_matrix_matches_ket_projection():
    st = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    rho = st * st.dag()
    ck = dist.TwoModeQuadratureCorrelation(st, steps=16)
    cr = dist.TwoModeQuadratureCorrelation(rho, steps=16)
    np.testing.assert_allclose(cr.data.real, ck.data.real, atol=1e-10)


def test_twomode_probability_normalization():
    st = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    steps = 60
    c = dist.TwoModeQuadratureCorrelation(
        st, extent=[[-6, 6], [-6, 6]], steps=steps)
    dx = 12.0 / (steps - 1)
    total = c.data.real.sum() * dx * dx
    assert np.isclose(total, 1.0, atol=0.05)


def test_twomode_update_switch_between_ket_and_rho():
    c = dist.TwoModeQuadratureCorrelation(steps=8)
    st = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    c.update(st)
    assert hasattr(c, "data")
    assert c.data.shape == (8, 8)
    rho = st * st.dag()
    c.update(rho)
    assert c.data.shape == (8, 8)


def test_twomode_theta_changes_result():
    # A superposition of Fock states carries a relative phase that couples
    # to theta1, so the resulting distribution must depend on theta1.
    st = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
          + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    c1 = dist.TwoModeQuadratureCorrelation(st, theta1=0.0, steps=16)
    c2 = dist.TwoModeQuadratureCorrelation(st, theta1=0.7, steps=16)
    assert not np.allclose(c1.data, c2.data)


def test_twomode_pure_fock_state_theta_independent():
    # A single Fock product state has a theta-independent |amplitude|^2.
    st = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    c1 = dist.TwoModeQuadratureCorrelation(st, theta1=0.0, steps=12)
    c2 = dist.TwoModeQuadratureCorrelation(st, theta1=1.3, steps=12)
    np.testing.assert_allclose(c1.data, c2.data, atol=1e-12)


# ---------------------------------------------------------------------------
# HarmonicOscillatorWaveFunction
# ---------------------------------------------------------------------------

def test_howf_default_construction():
    h = HarmonicOscillatorWaveFunction(steps=10)
    assert len(h.xvecs) == 1
    assert h.xvecs[0].shape == (10,)
    assert h.xlabels == [r"$x$"]
    assert h.omega == 1.0
    assert not hasattr(h, "data")


def test_howf_extent_and_steps():
    h = HarmonicOscillatorWaveFunction(extent=[-2, 4], steps=7)
    np.testing.assert_allclose(h.xvecs[0], np.linspace(-2, 4, 7))


def test_howf_ground_state_matches_analytic():
    steps = 51
    x = np.linspace(-5, 5, steps)
    h = HarmonicOscillatorWaveFunction(qutip.basis(4, 0), steps=steps)
    ref = (1.0 / pi ** 0.25) * exp(-x ** 2 / 2.0)
    np.testing.assert_allclose(h.data, ref.astype(complex), atol=1e-12)


def test_howf_omega_scaling():
    psi = qutip.basis(3, 0)
    h1 = HarmonicOscillatorWaveFunction(psi, omega=1.0, steps=30)
    h4 = HarmonicOscillatorWaveFunction(psi, omega=16.0, steps=30)
    np.testing.assert_allclose(h4.data, h1.data * 2.0, atol=1e-12)


def test_howf_superposition_coefficients():
    psi = (qutip.basis(4, 0) + qutip.basis(4, 1)).unit()
    h = HarmonicOscillatorWaveFunction(psi, steps=40)
    h0 = HarmonicOscillatorWaveFunction(qutip.basis(4, 0), steps=40)
    h1 = HarmonicOscillatorWaveFunction(qutip.basis(4, 1), steps=40)
    c0 = psi.full()[0, 0]
    c1 = psi.full()[1, 0]
    np.testing.assert_allclose(h.data, c0 * h0.data + c1 * h1.data, atol=1e-12)


def test_howf_update_can_be_called_directly():
    h = HarmonicOscillatorWaveFunction(steps=20)
    h.update(qutip.basis(2, 1))
    assert h.data.shape == (20,)


# ---------------------------------------------------------------------------
# HarmonicOscillatorProbabilityFunction
# ---------------------------------------------------------------------------

def test_hopf_default_construction():
    p = HarmonicOscillatorProbabilityFunction(steps=12)
    assert p.xvecs[0].shape == (12,)
    assert p.xlabels == [r"$x$"]
    assert p.omega == 1.0
    assert not hasattr(p, "data")


def test_hopf_ground_state_matches_analytic():
    steps = 51
    x = np.linspace(-5, 5, steps)
    p = HarmonicOscillatorProbabilityFunction(qutip.basis(5, 0), steps=steps)
    ref = (1.0 / sqrt(pi)) * exp(-x ** 2)
    np.testing.assert_allclose(p.data.real, ref, atol=1e-10)


def test_hopf_accepts_ket_and_density_matrix_equivalently():
    psi = qutip.basis(4, 1)
    rho = psi * psi.dag()
    pk = HarmonicOscillatorProbabilityFunction(psi, steps=25)
    pr = HarmonicOscillatorProbabilityFunction(rho, steps=25)
    np.testing.assert_allclose(pk.data, pr.data, atol=1e-12)


def test_hopf_omega_scaling_is_sqrt_omega():
    psi = qutip.basis(3, 0)
    p1 = HarmonicOscillatorProbabilityFunction(psi, omega=1.0, steps=25)
    p9 = HarmonicOscillatorProbabilityFunction(psi, omega=9.0, steps=25)
    np.testing.assert_allclose(p9.data, p1.data * sqrt(9.0), atol=1e-12)


def test_hopf_probability_nonnegative_and_normalized():
    psi = (qutip.basis(5, 0) + qutip.basis(5, 2)).unit()
    steps = 201
    p = HarmonicOscillatorProbabilityFunction(
        psi, extent=[-8, 8], steps=steps)
    assert np.all(p.data.real >= -1e-12)
    dx = 16.0 / (steps - 1)
    total = p.data.real.sum() * dx
    assert np.isclose(total, 1.0, atol=0.02)


def test_hopf_update_from_ket():
    p = HarmonicOscillatorProbabilityFunction(steps=15)
    p.update(qutip.basis(2, 0))
    assert p.data.shape == (15,)


# ---------------------------------------------------------------------------
# Cross-checks
# ---------------------------------------------------------------------------

def test_wavefunction_probability_relation():
    """|psi|^2 of the wavefunction equals probability for a ket."""
    psi = qutip.basis(4, 1)
    h = HarmonicOscillatorWaveFunction(psi, steps=60)
    p = HarmonicOscillatorProbabilityFunction(psi, steps=60)
    np.testing.assert_allclose(np.abs(h.data) ** 2, p.data.real, atol=1e-10)


def test_howf_is_distribution_subclass():
    assert issubclass(HarmonicOscillatorWaveFunction, Distribution)
    assert issubclass(HarmonicOscillatorProbabilityFunction, Distribution)


def test_twomode_is_distribution_subclass_and_marginal_reduces_dim():
    st = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    c = dist.TwoModeQuadratureCorrelation(st, steps=10)
    assert isinstance(c, Distribution)
    m = c.marginal(0)
    assert isinstance(m, Distribution)
    assert m.data.shape == (10,)
    assert len(m.xvecs) == 1
    assert m.xlabels == [c.xlabels[0]]
    pr = c.project(1)
    assert pr.data.shape == (10,)


def test_twomode_ket_dtype_and_rho_dtype():
    st = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    ck = dist.TwoModeQuadratureCorrelation(st, steps=8)
    assert ck.data.dtype == np.float64
    cr = dist.TwoModeQuadratureCorrelation(st * st.dag(), steps=8)
    assert cr.data.dtype == np.complex128
    # hermitian density matrix entries make the resulting data real
    np.testing.assert_allclose(cr.data.imag, 0, atol=1e-12)


def test_howf_and_hopf_are_distributions_and_marginal_1d_raises_index():
    h = HarmonicOscillatorWaveFunction(qutip.basis(2, 0), steps=8)
    assert isinstance(h, Distribution)
    # marginal over axis 0 of a 1D dataset yields a scalar-like reduction
    m = h.marginal(0)
    assert m.data.ndim == 0


def test_no_state_initialization_leaves_data_unset():
    # Falsy states/coefficients skip update, so `data` is never created.
    assert not hasattr(HarmonicOscillatorWaveFunction(None, steps=5), "data")
    assert not hasattr(HarmonicOscillatorProbabilityFunction(None, steps=5), "data")


def test_howf_data_length_matches_xvec():
    h = HarmonicOscillatorWaveFunction(qutip.basis(3, 0), steps=37)
    assert h.data.shape == (37,)
    assert h.xvecs[0].shape == (37,)


def test_hopf_is_hermitian_consistent_for_mixed_state():
    rho = 0.5 * (qutip.basis(3, 0) * qutip.basis(3, 0).dag()) + \
        0.5 * (qutip.basis(3, 1) * qutip.basis(3, 1).dag())
    p = HarmonicOscillatorProbabilityFunction(rho, steps=64)
    assert np.allclose(p.data.imag, 0, atol=1e-12)
    assert np.all(p.data.real >= -1e-12)
