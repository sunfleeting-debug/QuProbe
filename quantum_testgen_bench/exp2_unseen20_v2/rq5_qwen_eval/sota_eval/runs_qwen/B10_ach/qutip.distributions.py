# === Segment 0 ===
import numpy as np
import pytest
from numpy import pi, sqrt
from qutip import Qobj, basis, sigmax, destroy, tensor, qeye

def _make_two_mode_state(N=5):
    """Return a simple two-mode ket state."""
    psi = basis(N, [0, 0]) + 0.5 * basis(N, [1, 0]) + 0.3 * basis(N, [0, 1])
    return psi.unit()

def _make_two_mode_rho(N=3):
    """Return a simple two-mode density matrix."""
    psi = basis(N, [0, 0]) + 0.5 * basis(N, [1, 0])
    return (psi * psi.dag()).unit()

def _make_single_mode_state(N=5):
    """Return a simple single-mode ket state."""
    psi = basis(N, 0) + 0.5 * basis(N, 1) + 0.3 * basis(N, 2)
    return psi.unit()

def test_all_exports_s0_1():
    import qutip.distributions as dist
    assert 'Distribution' in dist.__all__
    assert 'HarmonicOscillatorWaveFunction' in dist.__all__
    assert 'HarmonicOscillatorProbabilityFunction' in dist.__all__

def test_distribution_is_base_class_s0_2():
    """Subclasses should be instances of Distribution."""
    from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction
    assert issubclass(HarmonicOscillatorWaveFunction, Distribution)
    assert issubclass(HarmonicOscillatorProbabilityFunction, Distribution)

def test_wavefunction_marginal_s0_3():
    """Marginal of a 1D wavefunction distribution should work."""
    from qutip.distributions import HarmonicOscillatorWaveFunction
    psi = basis(5, 0)
    d = HarmonicOscillatorWaveFunction(psi=psi, steps=100)
    m = d.marginal(dim=0)
    assert m.data is not None
    assert len(m.xvecs) == 1

def test_probability_function_project_s0_4():
    """Project of a 1D probability distribution should work."""
    from qutip.distributions import HarmonicOscillatorProbabilityFunction
    rho = (basis(5, 0) * basis(5, 0).dag()).unit()
    d = HarmonicOscillatorProbabilityFunction(rho=rho, steps=100)
    p = d.project(dim=0)
    assert p.data is not None

def test_wavefunction_probability_consistency_s0_5():
    """|wavefunction|^2 should match probability for a pure state."""
    from qutip.distributions import HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction
    psi = _make_single_mode_state(5)
    rho = psi * psi.dag()
    d_psi = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=500)
    d_prob = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=500)
    np.testing.assert_allclose(np.abs(d_psi.data) ** 2, d_prob.data.real, atol=1e-08)

class TestDistributionInit:

    def test_default_init(self):
        from qutip.distributions import Distribution
        d = Distribution()
        assert d.data is None
        assert d.xvecs == []
        assert d.xlabels == []

    def test_init_with_data(self):
        from qutip.distributions import Distribution
        data = np.array([1, 2, 3])
        xvecs = [np.linspace(0, 1, 3)]
        xlabels = ['x']
        d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
        np.testing.assert_array_equal(d.data, data)
        assert len(d.xvecs) == 1
        assert d.xlabels == ['x']

    def test_init_with_2d_data(self):
        from qutip.distributions import Distribution
        data = np.zeros((10, 10))
        xvecs = [np.linspace(-1, 1, 10), np.linspace(-2, 2, 10)]
        xlabels = ['x', 'y']
        d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
        assert d.data.shape == (10, 10)
        assert len(d.xvecs) == 2

class TestDistributionMarginal:

    def test_marginal_dim0(self):
        from qutip.distributions import Distribution
        data = np.array([[1, 2, 3], [4, 5, 6]])
        xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
        xlabels = ['x', 'y']
        d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
        m = d.marginal(dim=0)
        expected = data.mean(axis=0)
        np.testing.assert_allclose(m.data, expected)
        assert len(m.xvecs) == 1
        assert m.xlabels == ['x']

    def test_marginal_dim1(self):
        from qutip.distributions import Distribution
        data = np.array([[1, 2, 3], [4, 5, 6]])
        xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
        xlabels = ['x', 'y']
        d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
        m = d.marginal(dim=1)
        expected = data.mean(axis=1)
        np.testing.assert_allclose(m.data, expected)
        assert len(m.xvecs) == 1
        assert m.xlabels == ['y']

    def test_marginal_1d_data(self):
        from qutip.distributions import Distribution
        data = np.array([1.0, 2.0, 3.0, 4.0])
        xvecs = [np.linspace(0, 3, 4)]
        xlabels = ['x']
        d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
        m = d.marginal(dim=0)
        np.testing.assert_allclose(m.data, np.mean(data))

class TestDistributionProject:

    def test_project_dim0(self):
        from qutip.distributions import Distribution
        data = np.array([[1, 2, 3], [4, 5, 6]])
        xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
        xlabels = ['x', 'y']
        d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
        p = d.project(dim=0)
        expected = data.max(axis=0)
        np.testing.assert_allclose(p.data, expected)
        assert len(p.xvecs) == 1
        assert p.xlabels == ['x']

    def test_project_dim1(self):
        from qutip.distributions import Distribution
        data = np.array([[1, 2, 3], [4, 5, 6]])
        xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
        xlabels = ['x', 'y']
        d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
        p = d.project(dim=1)
        expected = data.max(axis=1)
        np.testing.assert_allclose(p.data, expected)
        assert len(p.xvecs) == 1
        assert p.xlabels == ['y']

class TestHarmonicOscillatorWaveFunction:

    def test_init_default(self):
        from qutip.distributions import HarmonicOscillatorWaveFunction
        d = HarmonicOscillatorWaveFunction()
        assert not hasattr(d, 'data') or d.data is None
        assert len(d.xvecs) == 1
        assert d.xlabels == ['$x$']
        assert d.omega == 1.0

    def test_init_with_state(self):
        from qutip.distributions import HarmonicOscillatorWaveFunction
        psi = _make_single_mode_state(5)
        d = HarmonicOscillatorWaveFunction(psi=psi, steps=100)
        assert d.data is not None
        assert d.data.shape == (100,)

    def test_ground_state_wavefunction(self):
        """Ground state wavefunction should be a Gaussian."""
        from qutip.distributions import HarmonicOscillatorWaveFunction
        psi = basis(5, 0)
        d = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=500)
        x = d.xvecs[0]
        expected = (1.0 / pi) ** 0.25 * np.exp(-x ** 2 / 2.0)
        np.testing.assert_allclose(d.data.real, expected, atol=1e-10)

    def test_first_excited_state_wavefunction(self):
        """First excited state wavefunction should be antisymmetric."""
        from qutip.distributions import HarmonicOscillatorWaveFunction
        psi = basis(5, 1)
        d = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=500)
        np.testing.assert_allclose(d.data, -d.data[::-1], atol=1e-10)

    def test_update_method(self):
        from qutip.distributions import HarmonicOscillatorWaveFunction
        d = HarmonicOscillatorWaveFunction(steps=100)
        psi = _make_single_mode_state(5)
        d.update(psi)
        assert d.data is not None
        assert d.data.shape == (100,)

    def test_omega_scaling(self):
        """Changing omega should change the wavefunction."""
        from qutip.distributions import HarmonicOscillatorWaveFunction
        psi = basis(5, 0)
        d1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=200)
        d2 = HarmonicOscillatorWaveFunction(psi=psi, omega=2.0, steps=200)
        assert not np.allclose(d1.data, d2.data)

    def test_custom_extent(self):
        from qutip.distributions import HarmonicOscillatorWaveFunction
        psi = basis(5, 0)
        d = HarmonicOscillatorWaveFunction(psi=psi, extent=[-10, 10], steps=100)
        assert d.xvecs[0][0] == pytest.approx(-10.0)
        assert d.xvecs[0][-1] == pytest.approx(10.0)
        assert len(d.xvecs[0]) == 100

    def test_superposition_state(self):
        """Superposition state should produce complex wavefunction."""
        from qutip.distributions import HarmonicOscillatorWaveFunction
        psi = (basis(5, 0) + 1j * basis(5, 1)).unit()
        d = HarmonicOscillatorWaveFunction(psi=psi, steps=200)
        assert np.max(np.abs(d.data.imag)) > 0

class TestHarmonicOscillatorProbabilityFunction:

    def test_init_default(self):
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        d = HarmonicOscillatorProbabilityFunction()
        assert not hasattr(d, 'data') or d.data is None
        assert len(d.xvecs) == 1
        assert d.xlabels == ['$x$']
        assert d.omega == 1.0

    def test_init_with_rho(self):
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        rho = (basis(5, 0) * basis(5, 0).dag()).unit()
        d = HarmonicOscillatorProbabilityFunction(rho=rho, steps=100)
        assert d.data is not None
        assert d.data.shape == (100,)

    def test_ground_state_probability(self):
        """Ground state probability should be a Gaussian squared."""
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        rho = (basis(5, 0) * basis(5, 0).dag()).unit()
        d = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=500)
        x = d.xvecs[0]
        expected = np.sqrt(1.0 / pi) * np.exp(-x ** 2)
        np.testing.assert_allclose(d.data.real, expected, atol=1e-10)

    def test_probability_is_nonnegative(self):
        """Probability distribution should be non-negative everywhere."""
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        psi = _make_single_mode_state(5)
        rho = psi * psi.dag()
        d = HarmonicOscillatorProbabilityFunction(rho=rho, steps=200)
        assert np.all(d.data.real >= -1e-12)

    def test_accepts_ket(self):
        """Should accept a ket and convert to density matrix internally."""
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        psi = basis(5, 0)
        d = HarmonicOscillatorProbabilityFunction(rho=psi, steps=200)
        assert d.data is not None
        rho = psi * psi.dag()
        d2 = HarmonicOscillatorProbabilityFunction(rho=rho, steps=200)
        np.testing.assert_allclose(d.data, d2.data, atol=1e-12)

    def test_update_method(self):
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        d = HarmonicOscillatorProbabilityFunction(steps=100)
        rho = (basis(5, 0) * basis(5, 0).dag()).unit()
        d.update(rho)
        assert d.data is not None
        assert d.data.shape == (100,)

    def test_mixed_state_probability(self):
        """Mixed state should give valid probability distribution."""
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        rho = 0.5 * (basis(5, 0) * basis(5, 0).dag()) + 0.5 * (basis(5, 1) * basis(5, 1).dag())
        d = HarmonicOscillatorProbabilityFunction(rho=rho, steps=200)
        assert d.data is not None
        assert np.all(d.data.real >= -1e-12)

    def test_omega_scaling(self):
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        rho = (basis(5, 0) * basis(5, 0).dag()).unit()
        d1 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, steps=200)
        d2 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=2.0, steps=200)
        assert not np.allclose(d1.data, d2.data)

    def test_custom_extent(self):
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        rho = (basis(5, 0) * basis(5, 0).dag()).unit()
        d = HarmonicOscillatorProbabilityFunction(rho=rho, extent=[-10, 10], steps=100)
        assert d.xvecs[0][0] == pytest.approx(-10.0)
        assert d.xvecs[0][-1] == pytest.approx(10.0)

    def test_probability_normalization(self):
        """Integral of probability should be approximately 1 for normalized state."""
        from qutip.distributions import HarmonicOscillatorProbabilityFunction
        rho = (basis(5, 0) * basis(5, 0).dag()).unit()
        d = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-10, 10], steps=2000)
        dx = d.xvecs[0][1] - d.xvecs[0][0]
        integral = np.sum(d.data.real) * dx
        np.testing.assert_allclose(integral, 1.0, atol=0.001)

class TestTwoModeQuadratureCorrelation:

    def test_init_default(self):
        from qutip.distributions import TwoModeQuadratureCorrelation
        d = TwoModeQuadratureCorrelation()
        assert not hasattr(d, 'data') or d.data is None
        assert len(d.xvecs) == 2
        assert d.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']
        assert d.theta1 == 0.0
        assert d.theta2 == 0.0

# === Segment 1 ===
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from qutip import Qobj, basis, fock
from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction, TwoModeQuadratureCorrelation

def test_distribution_default_construction_s1_1():
    """Distribution() with no arguments should have None data and empty lists."""
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_construction_with_data_s1_2():
    d = Distribution(data=np.array([1, 2, 3]), xvecs=[[0, 1, 2]], xlabels=['x'])
    np.testing.assert_array_equal(d.data, [1, 2, 3])
    assert d.xlabels == ['x']

def test_visualize_raises_for_zero_dimensions_s1_3():
    """n == 0 xvecs should raise NotImplementedError."""
    d = Distribution(data=np.array(1.0), xvecs=[], xlabels=[])
    with pytest.raises(NotImplementedError, match='0 dimensions'):
        d.visualize()

def test_visualize_raises_for_three_dimensions_s1_4():
    """n == 3 xvecs should raise NotImplementedError."""
    data = np.random.rand(3, 4, 5)
    d = Distribution(data=data, xvecs=[[0] * 4, [0] * 5, [0] * 5], xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError, match='3 dimensions'):
        d.visualize()

def test_marginal_dim0_s1_5():
    x = np.linspace(0, 1, 10)
    y = np.linspace(0, 1, 20)
    data = np.ones((10, 20))
    d = Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])
    m = d.marginal(dim=0)
    assert isinstance(m, Distribution)
    assert m.data.shape == (20,)
    assert m.xlabels == ['x']

def test_marginal_dim1_s1_6():
    x = np.linspace(0, 1, 10)
    y = np.linspace(0, 1, 20)
    data = np.ones((10, 20))
    d = Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])
    m = d.marginal(dim=1)
    assert m.data.shape == (10,)
    assert m.xlabels == ['y']

def test_project_dim0_s1_7():
    data = np.array([[1, 5], [3, 2]])
    d = Distribution(data=data, xvecs=[[0, 1], [0, 1]], xlabels=['a', 'b'])
    p = d.project(dim=0)
    np.testing.assert_array_equal(p.data, [3, 5])
    assert p.xlabels == ['a']

def test_project_dim1_s1_8():
    data = np.array([[1, 5], [3, 2]])
    d = Distribution(data=data, xvecs=[[0, 1], [0, 1]], xlabels=['a', 'b'])
    p = d.project(dim=1)
    np.testing.assert_array_equal(p.data, [5, 3])
    assert p.xlabels == ['b']

def test_howf_custom_extent_and_steps_s1_9():
    h = HarmonicOscillatorWaveFunction(extent=[-10, 10], steps=500)
    assert h.xvecs[0][0] == pytest.approx(-10)
    assert h.xvecs[0][-1] == pytest.approx(10)
    assert len(h.xvecs[0]) == 500

def test_howf_omega_scaling_s1_10():
    """Changing omega should scale the wavefunction amplitude."""
    psi0 = basis(10, 0)
    h1 = HarmonicOscillatorWaveFunction(psi=psi0, omega=1.0, steps=200)
    h2 = HarmonicOscillatorWaveFunction(psi=psi0, omega=2.0, steps=200)
    ratio = np.max(np.abs(h2.data)) / np.max(np.abs(h1.data))
    assert ratio == pytest.approx(2 ** 0.25, rel=1e-05)

def test_hopf_probability_nonnegative_s1_11():
    """Probability should be non-negative everywhere for a valid state."""
    rho = fock(10, 0) * fock(10, 0).dag()
    h = HarmonicOscillatorProbabilityFunction(rho=rho, steps=200)
    assert np.all(h.data.real >= -1e-10)

def test_tmqc_custom_extent_and_steps_s1_12():
    t = TwoModeQuadratureCorrelation(extent=[[-3, 3], [-3, 3]], steps=50)
    assert len(t.xvecs[0]) == 50
    assert t.xvecs[0][0] == pytest.approx(-3)
    assert t.xvecs[0][-1] == pytest.approx(3)

def test_tmqc_with_ket_state_s1_13():
    """Passing a ket should trigger update_psi path."""
    psi = basis([4, 4], [0, 0])
    t = TwoModeQuadratureCorrelation(state=psi, steps=30)
    assert t.data is not None
    assert t.data.shape == (30, 30)
    assert np.all(t.data.real >= -1e-10)

def test_tmqc_with_density_matrix_s1_14():
    """Passing a density matrix should trigger update_rho path."""
    rho = fock([4, 4], [0, 0]) * fock([4, 4], [0, 0]).dag()
    t = TwoModeQuadratureCorrelation(state=rho, steps=30)
    assert t.data is not None
    assert t.data.shape == (30, 30)

def test_tmqc_update_with_theta_s1_15():
    """Non-zero theta values should still produce valid data."""
    psi = basis([4, 4], [0, 0])
    t = TwoModeQuadratureCorrelation(state=psi, theta1=np.pi / 4, theta2=np.pi / 2, steps=30)
    assert t.data is not None
    assert t.theta1 == pytest.approx(np.pi / 4)
    assert t.theta2 == pytest.approx(np.pi / 2)

def test_all_exports_s1_16():
    import qutip.distributions as dist_mod
    for name in dist_mod.__all__:
        assert hasattr(dist_mod, name), f'{name} listed in __all__ but not found'

def test_distribution_complex_data_marginal_s1_17():
    """marginal() on complex data should still work (uses .mean)."""
    data = np.array([1 + 2j, 3 + 4j, 5 + 6j])
    d = Distribution(data=data, xvecs=[[0, 1, 2]], xlabels=['x'])
    m = d.marginal(dim=0)
    assert m.data == pytest.approx(np.mean(data))

def test_hopf_mixed_state_s1_18():
    """A maximally mixed state should give a flat-ish distribution."""
    N = 5
    rho = Qobj(np.eye(N) / N, dims=[[N], [N]])
    h = HarmonicOscillatorProbabilityFunction(rho=rho, steps=200)
    assert h.data is not None
    assert np.all(np.abs(h.data.imag) < 1e-10)
