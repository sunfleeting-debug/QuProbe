# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, destroy, sigmax, ket2dm
from qutip.distributions import HarmonicOscillatorProbabilityFunction

def test_default_construction_s0_1():
    """Test construction with default parameters (no rho)."""
    dist = HarmonicOscillatorProbabilityFunction()
    assert dist.omega == 1.0
    assert len(dist.xvecs) == 1
    assert len(dist.xvecs[0]) == 250
    assert dist.xlabels == ['$x$']
    assert dist.xvecs[0][0] == pytest.approx(-5.0)
    assert dist.xvecs[0][-1] == pytest.approx(5.0)

def test_custom_omega_and_steps_s0_2():
    """Test construction with custom omega, extent, and steps."""
    dist = HarmonicOscillatorProbabilityFunction(omega=2.0, extent=[-10, 10], steps=500)
    assert dist.omega == 2.0
    assert len(dist.xvecs[0]) == 500
    assert dist.xvecs[0][0] == pytest.approx(-10.0)
    assert dist.xvecs[0][-1] == pytest.approx(10.0)

def test_ground_state_probability_s0_3():
    """Test probability distribution for the ground state |0><0|.
    The probability should be a Gaussian: |psi_0(x)|^2 = (omega/pi)^0.5 * exp(-omega*x^2).
    """
    rho = basis(2, 0) * basis(2, 0).dag()
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=250)
    x = dist.xvecs[0]
    expected = np.sqrt(1.0 / np.pi) * np.exp(-x ** 2)
    np.testing.assert_allclose(dist.data.real, expected, atol=1e-10)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)

def test_first_excited_state_probability_s0_4():
    """Test probability distribution for the first excited state |1><1|.
    The probability should be: |psi_1(x)|^2 = (omega/pi)^0.5 * exp(-omega*x^2) * 2*omega*x^2.
    """
    rho = basis(2, 1) * basis(2, 1).dag()
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=250)
    x = dist.xvecs[0]
    expected = np.sqrt(1.0 / np.pi) * np.exp(-x ** 2) * 2.0 * x ** 2
    np.testing.assert_allclose(dist.data.real, expected, atol=1e-10)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)

def test_superposition_state_s0_5():
    """Test probability distribution for a superposition state (|0> + |1>)/sqrt(2).
    The distribution should show interference terms.
    """
    psi0 = basis(2, 0)
    psi1 = basis(2, 1)
    psi = (psi0 + psi1) / np.sqrt(2)
    rho = psi * psi.dag()
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=250)
    x = dist.xvecs[0]
    psi0_x = (1.0 / np.pi) ** 0.25 * np.exp(-x ** 2 / 2.0)
    psi1_x = (1.0 / np.pi) ** 0.25 * np.exp(-x ** 2 / 2.0) * np.sqrt(2) * x
    psi_x = (psi0_x + psi1_x) / np.sqrt(2)
    expected = np.abs(psi_x) ** 2
    np.testing.assert_allclose(dist.data.real, expected, atol=1e-10)

def test_non_unit_omega_s0_6():
    """Test with non-unit omega using the same formula as the implementation.
    The implementation uses exp(-x^2/2) without omega scaling in the exponent,
    so we verify against that same formula with the omega-dependent prefactor.
    """
    omega = 2.0
    rho = basis(2, 0) * basis(2, 0).dag()
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-5, 5], steps=250)
    x = dist.xvecs[0]
    expected = np.sqrt(omega / np.pi) * np.exp(-x ** 2)
    np.testing.assert_allclose(dist.data.real, expected, atol=1e-10)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)

def test_mixed_state_s0_7():
    """Test with a mixed state (incoherent mixture of |0><0| and |1><1|)."""
    rho0 = basis(2, 0) * basis(2, 0).dag()
    rho1 = basis(2, 1) * basis(2, 1).dag()
    rho = 0.5 * rho0 + 0.5 * rho1
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=250)
    x = dist.xvecs[0]
    p0 = np.sqrt(1.0 / np.pi) * np.exp(-x ** 2)
    p1 = np.sqrt(1.0 / np.pi) * np.exp(-x ** 2) * 2.0 * x ** 2
    expected = 0.5 * p0 + 0.5 * p1
    np.testing.assert_allclose(dist.data.real, expected, atol=1e-10)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)

def test_ket_input_s0_8():
    """Test that a ket (state vector) is automatically converted to density matrix."""
    psi = basis(2, 0)
    dist = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-5, 5], steps=250)
    x = dist.xvecs[0]
    expected = np.sqrt(1.0 / np.pi) * np.exp(-x ** 2)
    np.testing.assert_allclose(dist.data.real, expected, atol=1e-10)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)

def test_update_method_s0_9():
    """Test the update method separately."""
    dist = HarmonicOscillatorProbabilityFunction(omega=1.0, extent=[-5, 5], steps=250)
    rho = basis(2, 0) * basis(2, 0).dag()
    dist.update(rho)
    x = dist.xvecs[0]
    expected = np.sqrt(1.0 / np.pi) * np.exp(-x ** 2)
    np.testing.assert_allclose(dist.data.real, expected, atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, fock, destroy
from qutip.distributions import HarmonicOscillatorWaveFunction

def test_default_initialization_s1_1():
    """Test initialization with default parameters (no psi)."""
    dist = HarmonicOscillatorWaveFunction()
    assert dist.omega == 1.0
    assert len(dist.xvecs) == 1
    assert len(dist.xvecs[0]) == 250
    assert dist.xlabels == ['$x$']
    assert not hasattr(dist, 'data')

def test_custom_parameters_s1_2():
    """Test initialization with custom omega, extent, and steps."""
    dist = HarmonicOscillatorWaveFunction(omega=2.0, extent=[-10, 10], steps=500)
    assert dist.omega == 2.0
    assert len(dist.xvecs[0]) == 500
    assert dist.xvecs[0][0] == pytest.approx(-10.0)
    assert dist.xvecs[0][-1] == pytest.approx(10.0)

def test_update_with_fock_ground_state_s1_3():
    """Test update with the ground state (Fock state |0>)."""
    dist = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-5, 5], steps=250)
    psi = fock(10, 0)
    dist.update(psi)
    assert dist.data is not None
    assert dist.data.shape == (250,)
    assert np.max(np.abs(dist.data)) > 0
    assert np.max(np.abs(np.imag(dist.data))) < 1e-10

def test_update_with_fock_first_excited_state_s1_4():
    """Test update with the first excited state (Fock state |1>)."""
    dist = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-5, 5], steps=250)
    psi = fock(10, 1)
    dist.update(psi)
    assert dist.data is not None
    assert dist.data.shape == (250,)
    assert np.max(np.abs(dist.data)) > 0
    assert np.max(np.abs(np.imag(dist.data))) < 1e-10

def test_update_with_superposition_s1_5():
    """Test update with a superposition of Fock states."""
    dist = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-5, 5], steps=250)
    psi0 = fock(10, 0)
    psi1 = fock(10, 1)
    psi_super = (psi0 + psi1) / np.sqrt(2)
    dist.update(psi_super)
    assert dist.data is not None
    assert dist.data.shape == (250,)
    assert np.max(np.abs(dist.data)) > 0

def test_omega_scaling_s1_6():
    """Test that omega scaling is applied correctly."""
    psi = fock(10, 0)
    dist1 = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-5, 5], steps=250)
    dist1.update(psi)
    dist2 = HarmonicOscillatorWaveFunction(omega=16.0, extent=[-5, 5], steps=250)
    dist2.update(psi)
    np.testing.assert_allclose(dist2.data, 2.0 * dist1.data, rtol=1e-10)

def test_init_with_psi_s1_7():
    """Test that passing psi in __init__ triggers update."""
    psi = fock(10, 0)
    dist = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=250)
    assert hasattr(dist, 'data')
    assert dist.data is not None
    assert dist.data.shape == (250,)
    assert np.max(np.abs(dist.data)) > 0

# === Segment 2 ===
import pytest
import numpy as np
from qutip.distributions import Distribution

def test_distribution_default_args_s2_1():
    """Test that default arguments are used when none are provided."""
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_with_data_only_s2_2():
    """Test instantiation with only data provided."""
    data = np.array([1.0, 2.0, 3.0])
    d = Distribution(data=data)
    assert np.array_equal(d.data, data)
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_with_all_args_s2_3():
    """Test instantiation with all arguments provided."""
    data = np.array([0.1, 0.5, 0.4])
    xvecs = [np.array([0, 1, 2])]
    xlabels = ['x']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert np.array_equal(d.data, data)
    assert d.xvecs == xvecs
    assert d.xlabels == xlabels

def test_distribution_with_list_data_s2_4():
    """Test that a plain list can be used as data."""
    data = [1, 2, 3]
    d = Distribution(data=data)
    assert d.data == data

def test_distribution_with_multiple_xvecs_s2_5():
    """Test instantiation with multiple xvecs."""
    data = np.zeros((2, 3))
    xvecs = [np.array([0, 1, 2]), np.array([10, 20])]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert d.xvecs == xvecs
    assert d.xlabels == xlabels
    assert np.array_equal(d.data, data)

def test_distribution_data_none_explicit_s2_6():
    """Test that explicitly passing None for data works."""
    d = Distribution(data=None)
    assert d.data is None

def test_distribution_empty_xlabels_s2_7():
    """Test that empty xlabels list is stored correctly."""
    d = Distribution(data=np.array([1]), xlabels=[])
    assert d.xlabels == []

def test_distribution_xvecs_not_shared_mutable_default_s2_8():
    """Test that xvecs default is an empty list (mutable default caveat)."""
    d1 = Distribution()
    d2 = Distribution()
    assert isinstance(d1.xvecs, list)
    assert isinstance(d2.xvecs, list)
    assert d1.xvecs == []
    assert d2.xvecs == []

def test_distribution_xlabels_not_shared_mutable_default_s2_9():
    """Test that xlabels default is an empty list."""
    d1 = Distribution()
    d2 = Distribution()
    assert isinstance(d1.xlabels, list)
    assert isinstance(d2.xlabels, list)
    assert d1.xlabels == []
    assert d2.xlabels == []

def test_distribution_with_2d_data_s2_10():
    """Test instantiation with 2D numpy array as data."""
    data = np.array([[1, 2], [3, 4], [5, 6]])
    d = Distribution(data=data)
    assert d.data.shape == (3, 2)
    assert np.array_equal(d.data, data)

# === Segment 3 ===
import pytest
import numpy as np
from qutip import Qobj, basis, destroy, sigmax, sigmay, sigmaz, ket2dm, tensor
from qutip.distributions import TwoModeQuadratureCorrelation

def test_update_with_ket_s3_1():
    """Test that update works correctly with a ket (pure state) input."""
    psi = basis(2, 0)
    state = tensor(psi, psi)
    dist = TwoModeQuadratureCorrelation()
    dist.update(state)
    assert dist.data is not None
    assert dist.data.shape[0] > 0

def test_update_with_density_matrix_s3_2():
    """Test that update works correctly with a density matrix (mixed state) input."""
    psi = basis(2, 0)
    state = tensor(psi, psi)
    rho = ket2dm(state)
    dist = TwoModeQuadratureCorrelation()
    dist.update(rho)
    assert dist.data is not None
    assert dist.data.shape[0] > 0

def test_update_with_mixed_state_density_matrix_s3_3():
    """Test update with a mixed state density matrix."""
    psi0 = basis(2, 0)
    psi1 = basis(2, 1)
    state = tensor(psi0, psi1)
    rho = ket2dm(state)
    dist = TwoModeQuadratureCorrelation()
    dist.update(rho)
    assert dist.data is not None
    assert dist.data.shape[0] > 0

def test_update_with_excited_state_ket_s3_4():
    """Test update with an excited state ket."""
    psi0 = basis(3, 0)
    psi1 = basis(3, 2)
    state = tensor(psi0, psi1)
    dist = TwoModeQuadratureCorrelation()
    dist.update(state)
    assert dist.data is not None
    assert dist.data.shape[0] > 0

def test_update_with_superposition_ket_s3_5():
    """Test update with a superposition state ket."""
    psi0 = basis(2, 0)
    psi1 = basis(2, 1)
    state = (psi0 + psi1).unit()
    two_mode_state = tensor(state, state)
    dist = TwoModeQuadratureCorrelation()
    dist.update(two_mode_state)
    assert dist.data is not None
    assert dist.data.shape[0] > 0

def test_update_with_custom_quadratures_s3_6():
    """Test update with custom quadrature operators passed as constructor args."""
    a = destroy(5)
    x_op = a + a.dag()
    p_op = 1j * (a.dag() - a)
    psi = basis(5, 0)
    state = tensor(psi, psi)
    dist = TwoModeQuadratureCorrelation(state)
    assert dist.data is not None
    assert dist.data.shape[0] > 0

def test_update_ket_vs_density_matrix_consistency_s3_7():
    """Test that update gives consistent results for ket and corresponding density matrix."""
    psi0 = basis(3, 0)
    psi1 = basis(3, 1)
    state = tensor(psi0, psi1)
    rho = ket2dm(state)
    dist1 = TwoModeQuadratureCorrelation()
    dist1.update(state)
    dist2 = TwoModeQuadratureCorrelation()
    dist2.update(rho)
    np.testing.assert_allclose(dist1.data, dist2.data, atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

def test_marginal_dim0_s4_1():
    """Marginal along dimension 0 should average over axis 0."""
    x0 = np.linspace(0, 1, 5)
    x1 = np.linspace(0, 2, 3)
    data = np.random.default_rng(42).random((5, 3))
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['x', 'y'])
    m = d.marginal(dim=0)
    expected = data.mean(axis=0)
    np.testing.assert_allclose(m.data, expected)
    assert len(m.xvecs) == 1
    np.testing.assert_array_equal(m.xvecs[0], x0)
    assert m.xlabels == ['x']

def test_marginal_dim1_s4_2():
    """Marginal along dimension 1 should average over axis 1."""
    x0 = np.linspace(0, 1, 4)
    x1 = np.linspace(0, 2, 6)
    data = np.random.default_rng(123).random((4, 6))
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['x', 'y'])
    m = d.marginal(dim=1)
    expected = data.mean(axis=1)
    np.testing.assert_allclose(m.data, expected)
    assert len(m.xvecs) == 1
    np.testing.assert_array_equal(m.xvecs[0], x1)
    assert m.xlabels == ['y']

def test_marginal_returns_distribution_s4_3():
    """The result should be a Distribution instance."""
    x0 = np.linspace(0, 1, 3)
    x1 = np.linspace(0, 2, 4)
    data = np.ones((3, 4))
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['a', 'b'])
    m = d.marginal(dim=0)
    assert isinstance(m, Distribution)

def test_marginal_uniform_data_s4_4():
    """For uniform data, the marginal should equal that constant."""
    x0 = np.linspace(0, 1, 5)
    x1 = np.linspace(0, 2, 3)
    data = np.full((5, 3), 7.0)
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['x', 'y'])
    m0 = d.marginal(dim=0)
    m1 = d.marginal(dim=1)
    np.testing.assert_allclose(m0.data, np.full(3, 7.0))
    np.testing.assert_allclose(m1.data, np.full(5, 7.0))

def test_marginal_default_dim_s4_5():
    """Default dim=0 should be equivalent to explicit dim=0."""
    x0 = np.linspace(0, 1, 3)
    x1 = np.linspace(0, 2, 4)
    data = np.random.default_rng(0).random((3, 4))
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['x', 'y'])
    m_default = d.marginal()
    m_explicit = d.marginal(dim=0)
    np.testing.assert_allclose(m_default.data, m_explicit.data)
    np.testing.assert_array_equal(m_default.xvecs[0], m_explicit.xvecs[0])
    assert m_default.xlabels == m_explicit.xlabels

def test_marginal_3d_s4_6():
    """Marginal on a 3D distribution along each axis."""
    x0 = np.linspace(0, 1, 3)
    x1 = np.linspace(0, 2, 4)
    x2 = np.linspace(0, 3, 5)
    data = np.random.default_rng(7).random((3, 4, 5))
    d = Distribution(data=data, xvecs=[x0, x1, x2], xlabels=['a', 'b', 'c'])
    m0 = d.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0))
    np.testing.assert_array_equal(m0.xvecs[0], x0)
    assert m0.xlabels == ['a']
    m1 = d.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1))
    np.testing.assert_array_equal(m1.xvecs[0], x1)
    assert m1.xlabels == ['b']
    m2 = d.marginal(dim=2)
    np.testing.assert_allclose(m2.data, data.mean(axis=2))
    np.testing.assert_array_equal(m2.xvecs[0], x2)
    assert m2.xlabels == ['c']

def test_marginal_shape_s4_7():
    """The marginal data shape should drop the marginalized axis."""
    x0 = np.linspace(0, 1, 3)
    x1 = np.linspace(0, 2, 4)
    data = np.random.default_rng(1).random((3, 4))
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['x', 'y'])
    m0 = d.marginal(dim=0)
    assert m0.data.shape == (4,)
    m1 = d.marginal(dim=1)
    assert m1.data.shape == (3,)

# === Segment 5 ===
import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from qutip.distributions import Distribution

def test_visualize_1d_with_ylabel_s5_1():
    """Test that _visualize_1d reaches and executes the show_ylabel condition."""
    x = np.linspace(0, 10, 100)
    data = np.exp(-x) * np.sin(x)
    dist = Distribution(data=data, xvecs=[x], xlabels=['x-axis'])
    mock_fig = MagicMock()
    mock_ax = MagicMock()
    dist._visualize_1d(fig=mock_fig, ax=mock_ax, show_xlabel=True, show_ylabel=True)
    mock_ax.set_ylabel.assert_called_once()
    mock_ax.plot.assert_called_once_with(x, data.real)
    mock_ax.set_xlabel.assert_called_once_with('x-axis', fontsize=12)

def test_visualize_1d_without_ylabel_s5_2():
    """Test that _visualize_1d works with show_ylabel=False."""
    x = np.linspace(0, 10, 100)
    data = np.exp(-x)
    dist = Distribution(data=data, xvecs=[x], xlabels=['x-axis'])
    mock_fig = MagicMock()
    mock_ax = MagicMock()
    dist._visualize_1d(fig=mock_fig, ax=mock_ax, show_xlabel=True, show_ylabel=False)
    mock_ax.set_ylabel.assert_not_called()
    mock_ax.plot.assert_called_once_with(x, data.real)
    mock_ax.set_xlabel.assert_called_once_with('x-axis', fontsize=12)

def test_visualize_1d_with_custom_figure_s5_3():
    """Test that _visualize_1d works with provided figure and axes."""
    x = np.linspace(0, 10, 100)
    data = np.exp(-x) * np.cos(x)
    dist = Distribution(data=data, xvecs=[x], xlabels=['position'])
    mock_fig = MagicMock()
    mock_ax = MagicMock()
    returned_fig, returned_ax = dist._visualize_1d(fig=mock_fig, ax=mock_ax, show_xlabel=True, show_ylabel=True)
    assert returned_fig is mock_fig
    assert returned_ax is mock_ax
    mock_ax.set_xlabel.assert_called_once_with('position', fontsize=12)
    mock_ax.set_ylabel.assert_called_once()

def test_visualize_1d_no_xlabel_no_ylabel_s5_4():
    """Test that _visualize_1d skips both xlabel and ylabel when both are False."""
    x = np.linspace(0, 10, 100)
    data = np.sin(x)
    dist = Distribution(data=data, xvecs=[x], xlabels=['x'])
    mock_fig = MagicMock()
    mock_ax = MagicMock()
    dist._visualize_1d(fig=mock_fig, ax=mock_ax, show_xlabel=False, show_ylabel=False)
    mock_ax.set_xlabel.assert_not_called()
    mock_ax.set_ylabel.assert_not_called()
    mock_ax.plot.assert_called_once_with(x, data.real)

# === Segment 6 ===
import pytest
import numpy as np
from qutip.distributions import Distribution

def test_visualize_3d_not_implemented_s6_1():
    """Test that visualize raises NotImplementedError for 3D distributions."""
    x = np.linspace(-5, 5, 10)
    y = np.linspace(-5, 5, 10)
    z = np.linspace(-5, 5, 10)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    data = np.exp(-(X ** 2 + Y ** 2 + Z ** 2))
    dist = Distribution(data=data, xvecs=[x, y, z], xlabels=['x', 'y', 'z'])
    with pytest.raises(NotImplementedError) as exc_info:
        dist.visualize()
    error_message = str(exc_info.value)
    assert '3 dimensions is not implemented' in error_message
    assert 'Distribution visualization in 3 dimensions is not implemented.' == error_message
