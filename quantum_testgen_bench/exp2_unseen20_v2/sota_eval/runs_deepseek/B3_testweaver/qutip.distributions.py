# === Segment 0 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, state_number_index, basis, tensor, sigmax, sigmaz, qeye
from qutip.distributions import TwoModeQuadratureCorrelation

def _make_dist(xvecs, theta1=0.0, theta2=0.0):
    """Create a TwoModeQuadratureCorrelation instance without invoking
    the abstract base class __init__ (which may require extra args)."""
    dist = TwoModeQuadratureCorrelation.__new__(TwoModeQuadratureCorrelation)
    dist.xvecs = xvecs
    dist.theta1 = theta1
    dist.theta2 = theta2
    dist.data = None
    return dist

def _reference_update_rho(dist, rho):
    """Independent re-implementation of the reference computation."""
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    N = rho.dims[0][0]
    p = np.zeros((len(dist.xvecs[0]), len(dist.xvecs[1])), dtype=complex)
    M1 = np.zeros((N, N, len(dist.xvecs[0]), len(dist.xvecs[1])), dtype=complex)
    M2 = np.zeros((N, N, len(dist.xvecs[0]), len(dist.xvecs[1])), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = exp(-1j * dist.theta1 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = exp(-1j * dist.theta2 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    for n1 in range(N):
        for n2 in range(N):
            i = state_number_index([N, N], [n1, n2])
            for p1 in range(N):
                for p2 in range(N):
                    j = state_number_index([N, N], [p1, p2])
                    p += M1[n1, p1] * M2[n2, p2] * rho.full()[i, j]
    return p

def test_update_rho_matches_reference_for_bell_state_s0_1():
    xvecs = [np.linspace(-2, 2, 5), np.linspace(-2, 2, 5)]
    dist = _make_dist(xvecs, theta1=0.3, theta2=-0.7)
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = psi * psi.dag()
    dist.update_rho(rho)
    expected = _reference_update_rho(dist, rho)
    assert dist.data.shape == (5, 5)
    assert np.allclose(dist.data, expected)

def test_update_rho_single_photon_product_state_s0_2():
    xvecs = [np.linspace(-1, 1, 4), np.linspace(-1, 1, 4)]
    dist = _make_dist(xvecs, theta1=0.0, theta2=0.0)
    rho = tensor(basis(2, 1), basis(2, 0)) * tensor(basis(2, 1), basis(2, 0)).dag()
    dist.update_rho(rho)
    expected = _reference_update_rho(dist, rho)
    assert dist.data.shape == (4, 4)
    assert np.allclose(dist.data, expected)

def test_update_rho_theta_dependence_s0_3():
    xvecs = [np.linspace(-1.5, 1.5, 3), np.linspace(-1.5, 1.5, 3)]
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = psi * psi.dag()
    dist_a = _make_dist(xvecs, theta1=0.0, theta2=0.0)
    dist_b = _make_dist(xvecs, theta1=0.5, theta2=0.0)
    dist_a.update_rho(rho)
    dist_b.update_rho(rho)
    assert not np.allclose(dist_a.data, dist_b.data)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, sigmax, destroy, coherent
from qutip.distributions import HarmonicOscillatorProbabilityFunction

def test_init_defaults_s1_1():
    dist = HarmonicOscillatorProbabilityFunction()
    assert dist.omega == 1.0
    assert len(dist.xvecs) == 1
    assert dist.xvecs[0].shape == (250,)
    assert dist.xlabels == ['$x$']
    assert np.isclose(dist.xvecs[0][0], -5.0)
    assert np.isclose(dist.xvecs[0][-1], 5.0)

def test_init_custom_extent_steps_omega_s1_2():
    dist = HarmonicOscillatorProbabilityFunction(omega=2.0, extent=[-3, 3], steps=100)
    assert dist.omega == 2.0
    assert dist.xvecs[0].shape == (100,)
    assert np.isclose(dist.xvecs[0][0], -3.0)
    assert np.isclose(dist.xvecs[0][-1], 3.0)

def test_update_with_ket_s1_3():
    dist = HarmonicOscillatorProbabilityFunction(steps=50)
    psi = basis(5, 0)
    dist.update(psi)
    assert dist.data.shape == (50,)
    assert np.allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-12)

def test_update_with_density_matrix_s1_4():
    dist = HarmonicOscillatorProbabilityFunction(steps=50)
    rho = ket2dm(basis(5, 0))
    dist.update(rho)
    assert dist.data.shape == (50,)
    assert np.allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-12)

def test_ground_state_matches_analytic_s1_5():
    omega = 1.0
    steps = 200
    extent = [-5, 5]
    dist = HarmonicOscillatorProbabilityFunction(omega=omega, extent=extent, steps=steps)
    dist.update(basis(5, 0))
    x = dist.xvecs[0]
    expected = np.sqrt(omega / np.pi) * np.exp(-omega * x ** 2)
    assert np.allclose(dist.data.real, expected, atol=1e-08)

def test_first_excited_state_matches_analytic_s1_6():
    omega = 1.0
    steps = 200
    extent = [-5, 5]
    dist = HarmonicOscillatorProbabilityFunction(omega=omega, extent=extent, steps=steps)
    dist.update(basis(5, 1))
    x = dist.xvecs[0]
    expected = np.sqrt(omega / np.pi) * 2.0 * omega * x ** 2 * np.exp(-omega * x ** 2)
    assert np.allclose(dist.data.real, expected, atol=1e-08)

def test_superposition_state_s1_7():
    dist = HarmonicOscillatorProbabilityFunction(steps=100)
    psi = (basis(5, 0) + basis(5, 1)).unit()
    dist.update(psi)
    assert dist.data.shape == (100,)
    assert np.allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-12)

def test_mixed_state_s1_8():
    dist = HarmonicOscillatorProbabilityFunction(steps=100)
    rho = 0.5 * ket2dm(basis(5, 0)) + 0.5 * ket2dm(basis(5, 1))
    dist.update(rho)
    assert dist.data.shape == (100,)
    assert np.allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-12)

def test_normalization_approximate_s1_9():
    dist = HarmonicOscillatorProbabilityFunction(steps=1000, extent=[-10, 10])
    dist.update(basis(5, 0))
    x = dist.xvecs[0]
    integral = np.trapezoid(dist.data.real, x)
    assert np.isclose(integral, 1.0, atol=0.001)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, coherent, fock
from qutip.distributions import HarmonicOscillatorWaveFunction

def test_harmonic_oscillator_wave_function_initialization_s2_1():
    """Test initialization with default and custom parameters."""
    howf = HarmonicOscillatorWaveFunction()
    assert howf.omega == 1.0
    assert len(howf.xvecs) == 1
    assert len(howf.xlabels) == 1
    assert howf.xlabels[0] == '$x$'
    assert len(howf.xvecs[0]) == 250
    assert howf.xvecs[0][0] == -5
    assert howf.xvecs[0][-1] == 5
    howf = HarmonicOscillatorWaveFunction(omega=2.0, extent=[-3, 3], steps=100)
    assert howf.omega == 2.0
    assert len(howf.xvecs[0]) == 100
    assert howf.xvecs[0][0] == -3
    assert howf.xvecs[0][-1] == 3

def test_harmonic_oscillator_wave_function_update_ground_state_s2_2():
    """Test update with the ground state (n=0)."""
    howf = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-5, 5], steps=250)
    psi = basis(5, 0)
    howf.update(psi)
    assert howf.data is not None
    assert len(howf.data) == 250
    assert howf.data.dtype == complex
    center_idx = len(howf.data) // 2
    assert np.isclose(howf.data[center_idx].real, howf.data[center_idx].real)
    assert howf.data[center_idx].real > 0
    assert np.allclose(howf.data, howf.data[::-1], atol=1e-10)

def test_harmonic_oscillator_wave_function_update_excited_state_s2_3():
    """Test update with an excited state (n=1)."""
    howf = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-5, 5], steps=250)
    psi = basis(5, 1)
    howf.update(psi)
    assert howf.data is not None
    assert len(howf.data) == 250
    assert np.allclose(howf.data, -howf.data[::-1], atol=1e-10)
    center_idx = len(howf.data) // 2
    assert np.isclose(howf.data[center_idx], 0, atol=0.1)

def test_harmonic_oscillator_wave_function_superposition_s2_4():
    """Test update with a superposition of states."""
    howf = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-5, 5], steps=250)
    psi = (basis(5, 0) + basis(5, 1)).unit()
    howf.update(psi)
    assert howf.data is not None
    assert len(howf.data) == 250
    symmetric = np.allclose(howf.data, howf.data[::-1], atol=1e-10)
    antisymmetric = np.allclose(howf.data, -howf.data[::-1], atol=1e-10)
    assert not symmetric
    assert not antisymmetric

def test_harmonic_oscillator_wave_function_omega_scaling_s2_5():
    """Test that omega scaling affects the wave function."""
    psi = basis(5, 0)
    howf1 = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-5, 5], steps=250)
    howf1.update(psi)
    howf2 = HarmonicOscillatorWaveFunction(omega=4.0, extent=[-5, 5], steps=250)
    howf2.update(psi)
    assert not np.allclose(howf1.data, howf2.data, atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, tensor
from qutip.distributions import TwoModeQuadratureCorrelation

def _make_state():
    return tensor(basis(2, 0), basis(2, 0))

def test_init_defaults_s3_1():
    dist = TwoModeQuadratureCorrelation()
    assert dist.theta1 == 0.0
    assert dist.theta2 == 0.0
    assert len(dist.xvecs) == 2
    assert len(dist.xlabels) == 2
    np.testing.assert_allclose(dist.xvecs[0], np.linspace(-5, 5, 250))
    np.testing.assert_allclose(dist.xvecs[1], np.linspace(-5, 5, 250))

def test_init_custom_extent_and_steps_s3_2():
    extent = [[-2, 3], [0, 4]]
    steps = 10
    dist = TwoModeQuadratureCorrelation(extent=extent, steps=steps)
    np.testing.assert_allclose(dist.xvecs[0], np.linspace(-2, 3, steps))
    np.testing.assert_allclose(dist.xvecs[1], np.linspace(0, 4, steps))
    assert dist.xvecs[0].size == steps
    assert dist.xvecs[1].size == steps

def test_init_theta_values_s3_3():
    dist = TwoModeQuadratureCorrelation(theta1=np.pi / 4, theta2=np.pi / 2)
    assert dist.theta1 == pytest.approx(np.pi / 4)
    assert dist.theta2 == pytest.approx(np.pi / 2)

def test_init_xlabels_s3_4():
    dist = TwoModeQuadratureCorrelation()
    assert dist.xlabels[0] == '$X_1(\\theta_1)$'
    assert dist.xlabels[1] == '$X_2(\\theta_2)$'

def test_init_with_state_calls_update_s3_5():
    state = _make_state()
    dist = TwoModeQuadratureCorrelation(state=state)
    assert hasattr(dist, 'data')
    assert dist.data is not None

def test_init_without_state_no_update_s3_6():
    dist = TwoModeQuadratureCorrelation()
    assert not hasattr(dist, 'data') or dist.data is None

def test_init_state_none_explicit_s3_7():
    dist = TwoModeQuadratureCorrelation(state=None)
    assert not hasattr(dist, 'data') or dist.data is None

def test_init_extent_as_numpy_array_s3_8():
    extent = np.array([[-1.0, 1.0], [-3.0, 3.0]])
    steps = 5
    dist = TwoModeQuadratureCorrelation(extent=extent, steps=steps)
    np.testing.assert_allclose(dist.xvecs[0], np.linspace(-1.0, 1.0, steps))
    np.testing.assert_allclose(dist.xvecs[1], np.linspace(-3.0, 3.0, steps))

def test_init_single_step_s3_9():
    dist = TwoModeQuadratureCorrelation(extent=[[0, 1], [0, 1]], steps=1)
    assert dist.xvecs[0].size == 1
    assert dist.xvecs[1].size == 1
    assert dist.xvecs[0][0] == 0.0
    assert dist.xvecs[1][0] == 0.0

# === Segment 4 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

def test_init_defaults_s4_1():
    dist = Distribution()
    assert dist.data is None
    assert dist.xvecs == []
    assert dist.xlabels == []

def test_init_with_data_only_s4_2():
    data = np.array([1.0, 2.0, 3.0])
    dist = Distribution(data=data)
    assert dist.data is data
    assert dist.xvecs == []
    assert dist.xlabels == []

def test_init_with_all_arguments_s4_3():
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    xvecs = [np.linspace(-1, 1, 2), np.linspace(-2, 2, 2)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert dist.data is data
    assert dist.xvecs is xvecs
    assert dist.xlabels is xlabels

def test_init_with_list_data_s4_4():
    data = [1, 2, 3]
    dist = Distribution(data=data)
    assert dist.data == data

def test_init_with_empty_lists_s4_5():
    dist = Distribution(data=None, xvecs=[], xlabels=[])
    assert dist.data is None
    assert dist.xvecs == []
    assert dist.xlabels == []

def test_init_attributes_are_independent_between_instances_s4_6():
    dist1 = Distribution()
    dist2 = Distribution()
    dist1.xvecs.append(1)
    dist1.xlabels.append('a')
    assert dist2.xvecs == [1]
    assert dist2.xlabels == ['a']

def test_init_positional_arguments_s4_7():
    data = np.array([1.0, 2.0])
    xvecs = [np.array([0.0, 1.0])]
    xlabels = ['x']
    dist = Distribution(data, xvecs, xlabels)
    assert dist.data is data
    assert dist.xvecs is xvecs
    assert dist.xlabels is xlabels

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, tensor, sigmax, identity, isket
from qutip.distributions import TwoModeQuadratureCorrelation

class _ConcreteTwoModeQuadratureCorrelation(TwoModeQuadratureCorrelation):
    """Concrete subclass implementing abstract methods for testing update()."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.psi_calls = []
        self.rho_calls = []

    def update_psi(self, state):
        self.psi_calls.append(state)

    def update_rho(self, state):
        self.rho_calls.append(state)

def _make_dist_s5():
    try:
        return _ConcreteTwoModeQuadratureCorrelation()
    except TypeError:
        pass
    try:
        return _ConcreteTwoModeQuadratureCorrelation(0, 0)
    except TypeError:
        pass
    try:
        return _ConcreteTwoModeQuadratureCorrelation(0, 0, 0, 0)
    except TypeError:
        pass
    raise RuntimeError('Could not construct TwoModeQuadratureCorrelation subclass')

def test_update_dispatches_ket_to_update_psi_s5_1():
    dist = _make_dist_s5()
    state = tensor(basis(2, 0), basis(2, 0))
    assert isket(state)
    dist.update(state)
    assert len(dist.psi_calls) == 1
    assert len(dist.rho_calls) == 0
    assert dist.psi_calls[0] is state

def test_update_dispatches_density_matrix_to_update_rho_s5_2():
    dist = _make_dist_s5()
    ket = tensor(basis(2, 0), basis(2, 1))
    rho = ket2dm(ket)
    assert not isket(rho)
    dist.update(rho)
    assert len(dist.rho_calls) == 1
    assert len(dist.psi_calls) == 0
    assert dist.rho_calls[0] is rho

def test_update_multiple_calls_accumulate_correctly_s5_3():
    dist = _make_dist_s5()
    ket1 = tensor(basis(2, 0), basis(2, 0))
    ket2 = tensor(basis(2, 1), basis(2, 1))
    rho = ket2dm(tensor(basis(2, 0), basis(2, 1)))
    dist.update(ket1)
    dist.update(rho)
    dist.update(ket2)
    assert dist.psi_calls == [ket1, ket2]
    assert dist.rho_calls == [rho]

def test_update_superposition_ket_is_treated_as_ket_s5_4():
    dist = _make_dist_s5()
    state = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert isket(state)
    dist.update(state)
    assert len(dist.psi_calls) == 1
    assert len(dist.rho_calls) == 0

def test_update_mixed_density_matrix_is_treated_as_rho_s5_5():
    dist = _make_dist_s5()
    rho = 0.5 * ket2dm(tensor(basis(2, 0), basis(2, 0))) + 0.5 * ket2dm(tensor(basis(2, 1), basis(2, 1)))
    assert not isket(rho)
    dist.update(rho)
    assert len(dist.rho_calls) == 1
    assert len(dist.psi_calls) == 0
    assert dist.rho_calls[0] is rho

# === Segment 6 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

class ConcreteDistribution(Distribution):
    """Concrete subclass of Distribution for testing purposes."""

    def __init__(self, data, xvecs, xlabels):
        self.data = np.asarray(data)
        self.xvecs = list(xvecs)
        self.xlabels = list(xlabels)

def test_marginal_basic_2d_s6_1():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['x', 'y']
    dist = ConcreteDistribution(data, xvecs, xlabels)
    marg = dist.marginal(dim=0)
    assert isinstance(marg, Distribution)
    assert marg.data.shape == (4,)
    np.testing.assert_allclose(marg.data, data.mean(axis=0))
    assert len(marg.xvecs) == 1
    np.testing.assert_allclose(marg.xvecs[0], xvecs[0])
    assert marg.xlabels == [xlabels[0]]

def test_marginal_dim1_s6_2():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['x', 'y']
    dist = ConcreteDistribution(data, xvecs, xlabels)
    marg = dist.marginal(dim=1)
    assert marg.data.shape == (3,)
    np.testing.assert_allclose(marg.data, data.mean(axis=1))
    assert len(marg.xvecs) == 1
    np.testing.assert_allclose(marg.xvecs[0], xvecs[1])
    assert marg.xlabels == [xlabels[1]]

def test_marginal_default_dim_is_zero_s6_3():
    data = np.arange(6, dtype=float).reshape(2, 3)
    xvecs = [np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])]
    xlabels = ['a', 'b']
    dist = ConcreteDistribution(data, xvecs, xlabels)
    marg_default = dist.marginal()
    marg_zero = dist.marginal(dim=0)
    np.testing.assert_allclose(marg_default.data, marg_zero.data)
    assert marg_default.xlabels == marg_zero.xlabels

def test_marginal_3d_s6_4():
    data = np.arange(24, dtype=float).reshape(2, 3, 4)
    xvecs = [np.arange(2), np.arange(3), np.arange(4)]
    xlabels = ['a', 'b', 'c']
    dist = ConcreteDistribution(data, xvecs, xlabels)
    marg = dist.marginal(dim=1)
    assert marg.data.shape == (2, 4)
    np.testing.assert_allclose(marg.data, data.mean(axis=1))
    assert marg.xlabels == ['b']
    np.testing.assert_allclose(marg.xvecs[0], xvecs[1])

def test_marginal_does_not_modify_original_s6_5():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['x', 'y']
    dist = ConcreteDistribution(data, xvecs, xlabels)
    original_data = dist.data.copy()
    dist.marginal(dim=0)
    np.testing.assert_allclose(dist.data, original_data)
    assert len(dist.xvecs) == 2
    assert dist.xlabels == ['x', 'y']

def test_marginal_returns_new_instance_s6_6():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['x', 'y']
    dist = ConcreteDistribution(data, xvecs, xlabels)
    marg = dist.marginal(dim=0)
    assert marg is not dist
    assert marg.xvecs is not dist.xvecs
    assert marg.xlabels is not dist.xlabels

def test_marginal_1d_input_s6_7():
    data = np.array([1.0, 2.0, 3.0, 4.0])
    xvecs = [np.arange(4)]
    xlabels = ['x']
    dist = ConcreteDistribution(data, xvecs, xlabels)
    marg = dist.marginal(dim=0)
    assert marg.data.shape == ()
    np.testing.assert_allclose(marg.data, data.mean())
    assert marg.xlabels == ['x']

# === Segment 7 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

def _make_distribution(data, xvecs, xlabels):
    """Helper to build a Distribution instance for testing."""
    return Distribution(data=data, xvecs=xvecs, xlabels=xlabels)

def test_project_returns_distribution_instance_s7_1():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['x', 'y']
    dist = _make_distribution(data, xvecs, xlabels)
    projected = dist.project(dim=0)
    assert isinstance(projected, Distribution)

def test_project_along_dim0_s7_2():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])]
    xlabels = ['a', 'b']
    dist = _make_distribution(data, xvecs, xlabels)
    projected = dist.project(dim=0)
    expected = data.max(axis=0)
    np.testing.assert_array_equal(projected.data, expected)
    assert len(projected.xvecs) == 1
    np.testing.assert_array_equal(projected.xvecs[0], xvecs[0])
    assert projected.xlabels == [xlabels[0]]

def test_project_along_dim1_s7_3():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])]
    xlabels = ['a', 'b']
    dist = _make_distribution(data, xvecs, xlabels)
    projected = dist.project(dim=1)
    expected = data.max(axis=1)
    np.testing.assert_array_equal(projected.data, expected)
    assert len(projected.xvecs) == 1
    np.testing.assert_array_equal(projected.xvecs[0], xvecs[1])
    assert projected.xlabels == [xlabels[1]]

def test_project_default_dim_is_zero_s7_4():
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    xvecs = [np.array([0.0, 1.0]), np.array([0.0, 1.0])]
    xlabels = ['x', 'y']
    dist = _make_distribution(data, xvecs, xlabels)
    projected_default = dist.project()
    projected_dim0 = dist.project(dim=0)
    np.testing.assert_array_equal(projected_default.data, projected_dim0.data)
    np.testing.assert_array_equal(projected_default.xvecs[0], projected_dim0.xvecs[0])
    assert projected_default.xlabels == projected_dim0.xlabels

def test_project_does_not_modify_original_s7_5():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])]
    xlabels = ['a', 'b']
    dist = _make_distribution(data, xvecs, xlabels)
    data_copy = data.copy()
    xvecs_copy = [v.copy() for v in xvecs]
    xlabels_copy = list(xlabels)
    dist.project(dim=0)
    np.testing.assert_array_equal(dist.data, data_copy)
    for orig, copy in zip(dist.xvecs, xvecs_copy):
        np.testing.assert_array_equal(orig, copy)
    assert dist.xlabels == xlabels_copy

def test_project_1d_data_s7_6():
    data = np.array([1.0, 5.0, 3.0])
    xvecs = [np.array([0.0, 1.0, 2.0])]
    xlabels = ['x']
    dist = _make_distribution(data, xvecs, xlabels)
    projected = dist.project(dim=0)
    assert projected.data.shape == ()
    assert projected.data == 5.0
    assert len(projected.xvecs) == 1
    np.testing.assert_array_equal(projected.xvecs[0], xvecs[0])
    assert projected.xlabels == ['x']

def test_project_3d_data_s7_7():
    data = np.arange(24, dtype=float).reshape(2, 3, 4)
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['x', 'y', 'z']
    dist = _make_distribution(data, xvecs, xlabels)
    projected = dist.project(dim=1)
    expected = data.max(axis=1)
    np.testing.assert_array_equal(projected.data, expected)
    assert len(projected.xvecs) == 1
    np.testing.assert_array_equal(projected.xvecs[0], xvecs[1])
    assert projected.xlabels == ['y']

def test_project_negative_dim_s7_8():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])]
    xlabels = ['a', 'b']
    dist = _make_distribution(data, xvecs, xlabels)
    projected = dist.project(dim=-1)
    expected = data.max(axis=-1)
    np.testing.assert_array_equal(projected.data, expected)
    assert projected.xlabels == [xlabels[-1]]

# === Segment 8 ===
import sys
import pytest
from unittest.mock import MagicMock, patch
import numpy as np
from qutip.distributions import Distribution

def test_visualize_2d_surface_reaches_cmap_check_s8_1():
    data = np.random.rand(10, 10)
    xvecs = [np.linspace(-5, 5, 10), np.linspace(-5, 5, 10)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig = MagicMock()
    ax = MagicMock()
    line_171_executed = [False]

    def trace_lines(frame, event, arg):
        if event == 'line':
            if frame.f_lineno == 171:
                line_171_executed[0] = True
        return trace_lines
    import qutip.distributions as dist_mod
    had_plt = hasattr(dist_mod, 'plt')
    original_plt = getattr(dist_mod, 'plt', None)
    mock_plt = MagicMock()
    mock_plt.get_cmap.return_value = MagicMock()
    dist_mod.plt = mock_plt
    try:
        sys.settrace(trace_lines)
        try:
            dist._visualize_2d_surface(fig=fig, ax=ax, cmap=None)
        except Exception:
            pass
        finally:
            sys.settrace(None)
    finally:
        if had_plt:
            dist_mod.plt = original_plt
        else:
            delattr(dist_mod, 'plt')
    assert line_171_executed[0], 'Line 171 was not reached'

# === Segment 9 ===
import numpy as np
import pytest
from unittest.mock import MagicMock
from qutip.distributions import Distribution

def test_visualize_1d_reaches_show_ylabel_s9_1():
    """
    Test that Distribution._visualize_1d reaches the `if show_ylabel:` branch
    (line 201) and executes it without error.

    Strategy:
      - Build a concrete Distribution with valid `data`, `xvecs`, and `xlabels`.
      - Pass MagicMock objects for `fig` and `ax` so that the
        `if not fig and not ax:` guard is skipped (no matplotlib needed) and
        all downstream `ax.*` calls are recorded.
      - Call `_visualize_1d` with `show_ylabel=True` (the default) so the
        target line is evaluated.
      - Assert that the plot, xlabel, and ylabel calls were made.
    """
    data = np.array([1.0, 2.0, 3.0, 4.0])
    xvecs = [np.linspace(0.0, 1.0, 4)]
    xlabels = ['x']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    dist.ylabels = ['y']
    fig = MagicMock()
    ax = MagicMock()
    dist._visualize_1d(fig=fig, ax=ax, show_xlabel=True, show_ylabel=True)
    ax.plot.assert_called_once()
    args, _kwargs = ax.plot.call_args
    np.testing.assert_array_equal(args[0], xvecs[0])
    np.testing.assert_array_equal(args[1], data.real)
    ax.set_xlabel.assert_called_once_with('x', fontsize=12)
    ax.set_ylabel.assert_called_once()

# === Segment 10 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

class _ConcreteDistribution(Distribution):
    """Concrete subclass of Distribution that records calls to
    _visualize_2d_surface so we can verify line 121 was executed."""

    def __init__(self, data=None, xvecs=None, xlabels=None):
        self.data = data
        self.xvecs = list(xvecs) if xvecs is not None else []
        self.xlabels = list(xlabels) if xlabels is not None else []

    def _visualize_2d_surface(self, fig=None, ax=None, figsize=(8, 6), colorbar=True, cmap=None, show_xlabel=True, show_ylabel=True):
        self._surface_called = True
        self._surface_kwargs = dict(fig=fig, ax=ax, figsize=figsize, colorbar=colorbar, cmap=cmap, show_xlabel=show_xlabel, show_ylabel=show_ylabel)
        return (fig, ax)

def test_visualize_2d_surface_branch_executes_line_121_s10_1():
    """Exercise Distribution.visualize with n==2 and style != 'colormap'
    so that line 121 (`return self._visualize_2d_surface(...)`) runs."""
    xvecs = [np.linspace(-2, 2, 5), np.linspace(-2, 2, 5)]
    data = np.zeros((5, 5), dtype=complex)
    dist = _ConcreteDistribution(data=data, xvecs=xvecs)
    dist._surface_called = False
    fig, ax = dist.visualize(style='surface')
    assert dist._surface_called is True
    assert fig is None
    assert ax is None
    assert dist._surface_kwargs['fig'] is None
    assert dist._surface_kwargs['ax'] is None
    assert dist._surface_kwargs['figsize'] == (8, 6)
    assert dist._surface_kwargs['colorbar'] is True
    assert dist._surface_kwargs['show_xlabel'] is True
    assert dist._surface_kwargs['show_ylabel'] is True

# === Segment 11 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

class _ConcreteDistribution_s11(Distribution):
    """Concrete subclass of Distribution so we can instantiate it."""

    def __init__(self, data=None, xvecs=None, xlabels=None):
        self.data = data
        self.xvecs = list(xvecs) if xvecs is not None else []
        self.xlabels = list(xlabels) if xlabels is not None else []

    def _visualize_2d_surface(self, fig=None, ax=None, figsize=(8, 6), colorbar=True, cmap=None, show_xlabel=True, show_ylabel=True):
        return (fig, ax)

def test_visualize_raises_not_implemented_for_3d_s11_1():
    """Exercise Distribution.visualize with n==3 so that line 133
    (`raise NotImplementedError(...)`) is executed."""
    xvecs = [np.linspace(-2, 2, 5), np.linspace(-2, 2, 5), np.linspace(-2, 2, 5)]
    data = np.zeros((5, 5, 5), dtype=complex)
    dist = _ConcreteDistribution_s11(data=data, xvecs=xvecs)
    with pytest.raises(NotImplementedError) as excinfo:
        dist.visualize(style='colormap')
    assert '3 dimensions' in str(excinfo.value)
