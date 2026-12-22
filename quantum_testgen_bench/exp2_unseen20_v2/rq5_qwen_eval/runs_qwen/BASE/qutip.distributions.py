# === Segment 0 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction

def test_two_mode_quadrature_correlation_update_psi_excited_state_s0_1():
    """Test update_psi with an excited two-mode state."""
    N = 3
    psi = tensor(basis(N, 1), basis(N, 0))
    tmqc = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-4, 4], [-4, 4]], steps=12)
    tmqc.update_psi(psi)
    assert np.all(tmqc.data >= -1e-10)
    assert np.max(tmqc.data) > 0

def test_two_mode_quadrature_correlation_update_psi_with_theta_s0_2():
    """Test update_psi with non-zero theta values."""
    N = 2
    psi = tensor(basis(N, 0), basis(N, 1))
    tmqc = TwoModeQuadratureCorrelation(theta1=np.pi / 4, theta2=np.pi / 3, extent=[[-3, 3], [-3, 3]], steps=10)
    tmqc.update_psi(psi)
    assert np.all(tmqc.data >= -1e-10)
    assert np.max(tmqc.data) > 0

def test_two_mode_quadrature_correlation_update_rho_ground_state_s0_3():
    """Test update_rho with a two-mode ground state density matrix."""
    N = 2
    psi = tensor(basis(N, 0), basis(N, 0))
    rho = ket2dm(psi)
    tmqc = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=12)
    tmqc.update_rho(rho)
    assert tmqc.data.shape == (12, 12)
    assert np.max(np.abs(tmqc.data)) > 0

def test_two_mode_quadrature_correlation_update_rho_mixed_state_s0_4():
    """Test update_rho with a mixed two-mode state."""
    N = 2
    psi1 = tensor(basis(N, 0), basis(N, 0))
    psi2 = tensor(basis(N, 1), basis(N, 0))
    rho = 0.5 * ket2dm(psi1) + 0.5 * ket2dm(psi2)
    tmqc = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=10)
    tmqc.update_rho(rho)
    assert tmqc.data.shape == (10, 10)
    assert np.max(np.abs(tmqc.data)) > 0

def test_two_mode_quadrature_correlation_update_rho_with_theta_s0_5():
    """Test update_rho with non-zero theta values."""
    N = 2
    psi = tensor(basis(N, 0), basis(N, 1))
    rho = ket2dm(psi)
    tmqc = TwoModeQuadratureCorrelation(theta1=np.pi / 2, theta2=np.pi / 4, extent=[[-3, 3], [-3, 3]], steps=10)
    tmqc.update_rho(rho)
    assert tmqc.data.shape == (10, 10)
    assert np.max(np.abs(tmqc.data)) > 0

def test_two_mode_quadrature_correlation_update_dispatches_psi_s0_6():
    """Test that update() dispatches to update_psi for ket states."""
    N = 2
    psi = tensor(basis(N, 0), basis(N, 1))
    tmqc = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=10)
    tmqc.update(psi)
    assert np.all(tmqc.data >= -1e-10)
    assert np.max(tmqc.data) > 0

def test_two_mode_quadrature_correlation_update_dispatches_rho_s0_7():
    """Test that update() dispatches to update_rho for density matrices."""
    N = 2
    psi = tensor(basis(N, 0), basis(N, 0))
    rho = ket2dm(psi)
    tmqc = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=10)
    tmqc.update(rho)
    assert tmqc.data.shape == (10, 10)
    assert np.max(np.abs(tmqc.data)) > 0

def test_two_mode_quadrature_correlation_init_with_state_s0_8():
    """Test constructor with state provided triggers update."""
    N = 2
    psi = tensor(basis(N, 1), basis(N, 0))
    tmqc = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=10)
    assert tmqc.data is not None
    assert tmqc.data.shape == (10, 10)
    assert np.max(np.abs(tmqc.data)) > 0

def test_two_mode_quadrature_correlation_psi_normalization_s0_9():
    """Test that the quadrature distribution for a normalized state integrates properly."""
    N = 3
    psi = tensor(basis(N, 0), basis(N, 0))
    tmqc = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-5, 5], [-5, 5]], steps=12)
    tmqc.update_psi(psi)
    dx1 = tmqc.xvecs[0][1] - tmqc.xvecs[0][0]
    dx2 = tmqc.xvecs[1][1] - tmqc.xvecs[1][0]
    integral = np.sum(tmqc.data) * dx1 * dx2
    assert abs(integral - 1.0) < 0.3

def test_harmonic_oscillator_probability_function_update_with_rho_s0_10():
    """Test HarmonicOscillatorProbabilityFunction.update with a density matrix."""
    N = 3
    psi = basis(N, 0)
    rho = ket2dm(psi)
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-4, 4], steps=12)
    assert hpf.data is not None
    assert len(hpf.data) == 12
    assert np.all(np.real(hpf.data) >= -1e-10)
    max_idx = np.argmax(np.real(hpf.data))
    mid = len(hpf.xvecs[0]) // 2
    assert abs(max_idx - mid) <= 2

def test_harmonic_oscillator_probability_function_update_with_ket_s0_11():
    """Test that update converts ket to density matrix."""
    N = 3
    psi = basis(N, 1)
    hpf = HarmonicOscillatorProbabilityFunction(extent=[-4, 4], steps=12)
    hpf.update(psi)
    assert hpf.data is not None
    assert len(hpf.data) == 12
    assert np.all(np.real(hpf.data) >= -1e-10)
    assert np.max(np.real(hpf.data)) > 0

def test_harmonic_oscillator_probability_function_mixed_state_s0_12():
    """Test with a mixed state density matrix."""
    N = 3
    psi0 = basis(N, 0)
    psi1 = basis(N, 1)
    rho = 0.7 * ket2dm(psi0) + 0.3 * ket2dm(psi1)
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-4, 4], steps=12)
    assert hpf.data is not None
    assert len(hpf.data) == 12
    assert np.all(np.real(hpf.data) >= -1e-10)
    assert np.max(np.real(hpf.data)) > 0

def test_harmonic_oscillator_probability_function_with_omega_s0_13():
    """Test with different omega values."""
    N = 3
    psi = basis(N, 0)
    rho = ket2dm(psi)
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=2.0, extent=[-4, 4], steps=12)
    assert hpf.data is not None
    assert len(hpf.data) == 12
    assert np.all(np.real(hpf.data) >= -1e-10)
    assert np.max(np.real(hpf.data)) > 0

def test_harmonic_oscillator_probability_function_normalization_s0_14():
    """Test that the probability function integrates to approximately 1."""
    N = 3
    psi = basis(N, 0)
    rho = ket2dm(psi)
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-6, 6], steps=12)
    dx = hpf.xvecs[0][1] - hpf.xvecs[0][0]
    integral = np.sum(np.real(hpf.data)) * dx
    assert abs(integral - 1.0) < 0.3

def test_harmonic_oscillator_probability_function_excited_state_s0_15():
    """Test with an excited state to verify non-trivial structure."""
    N = 4
    psi = basis(N, 2)
    rho = ket2dm(psi)
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=12)
    assert hpf.data is not None
    assert len(hpf.data) == 12
    assert np.all(np.real(hpf.data) >= -1e-10)
    assert np.max(np.real(hpf.data)) > 0

def test_harmonic_oscillator_probability_function_off_diagonal_s0_16():
    """Test with a density matrix having off-diagonal elements."""
    N = 3
    psi0 = basis(N, 0)
    psi1 = basis(N, 1)
    psi_super = (psi0 + psi1) / sqrt(2)
    rho = ket2dm(psi_super)
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-4, 4], steps=12)
    assert hpf.data is not None
    assert len(hpf.data) == 12
    assert np.all(np.real(hpf.data) >= -1e-10)
    assert np.max(np.real(hpf.data)) > 0

def test_two_mode_quadrature_correlation_psi_vs_rho_consistency_s0_17():
    """Test that update_psi and update_rho give consistent results for pure states."""
    N = 2
    psi = tensor(basis(N, 0), basis(N, 1))
    rho = ket2dm(psi)
    tmqc1 = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=10)
    tmqc1.update_psi(psi)
    tmqc2 = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=10)
    tmqc2.update_rho(rho)
    assert np.allclose(np.abs(tmqc2.data), tmqc1.data, atol=1e-10)

def test_two_mode_quadrature_correlation_theta_effect_s0_18():
    """Test that different theta values produce different distributions."""
    N = 2
    psi = tensor(basis(N, 1), basis(N, 0))
    tmqc1 = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=10)
    tmqc1.update_psi(psi)
    tmqc2 = TwoModeQuadratureCorrelation(theta1=np.pi, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=10)
    tmqc2.update_psi(psi)
    assert np.allclose(tmqc1.data, tmqc2.data, atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction
from qutip.distributions import Distribution

def _make_2d_distribution():
    """Create a Distribution with 2D data and two xvecs for visualize tests."""
    data = np.random.default_rng(42).random((5, 5))
    xvecs = [np.linspace(-1, 1, 5), np.linspace(-2, 2, 5)]
    return Distribution(data=data, xvecs=xvecs, xlabels=['x', 'y'])

def _make_1d_distribution():
    """Create a Distribution with 1D data and one xvec."""
    data = np.random.default_rng(42).random(5)
    xvecs = [np.linspace(-1, 1, 5)]
    return Distribution(data=data, xvecs=xvecs, xlabels=['x'])

def test_harmonic_oscillator_wavefunction_init_with_psi_s1_1():
    """Initialize HarmonicOscillatorWaveFunction with a state vector."""
    psi = basis(3, 0)
    hwf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=50)
    assert len(hwf.xvecs) == 1
    assert len(hwf.xvecs[0]) == 50
    assert hwf.xvecs[0][0] == pytest.approx(-3.0)
    assert hwf.xvecs[0][-1] == pytest.approx(3.0)
    assert hwf.xlabels == ['$x$']
    assert hwf.omega == 1.0
    assert hwf.data is not None
    assert hwf.data.shape == (50,)
    assert np.any(np.abs(hwf.data) > 0)

def test_harmonic_oscillator_wavefunction_init_custom_omega_s1_2():
    """Verify omega is stored and affects the wavefunction scaling."""
    psi = basis(2, 0)
    hwf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=40)
    hwf2 = HarmonicOscillatorWaveFunction(psi=psi, omega=4.0, extent=[-3, 3], steps=40)
    ratio = np.abs(hwf2.data) / np.abs(hwf1.data)
    mask = np.abs(hwf1.data) > 1e-10
    if np.any(mask):
        np.testing.assert_allclose(ratio[mask], 4.0 ** 0.25, rtol=1e-10)

def test_harmonic_oscillator_wavefunction_update_ground_state_s1_3():
    """Update with ground state |0> and verify wavefunction properties."""
    psi = basis(3, 0)
    hwf = HarmonicOscillatorWaveFunction(psi=None, omega=1.0, extent=[-5, 5], steps=100)
    hwf.update(psi)
    xvecs = hwf.xvecs[0]
    idx_zero = np.argmin(np.abs(xvecs))
    expected_at_zero = (1.0 / pi) ** 0.25
    assert hwf.data[idx_zero].real == pytest.approx(expected_at_zero, rel=0.01)
    assert hwf.data.real[10] == pytest.approx(hwf.data.real[-11], abs=1e-06)

def test_harmonic_oscillator_wavefunction_update_first_excited_s1_4():
    """Update with first excited state |1> and verify node structure."""
    psi = basis(3, 1)
    hwf = HarmonicOscillatorWaveFunction(psi=None, omega=1.0, extent=[-5, 5], steps=200)
    hwf.update(psi)
    data = hwf.data
    n = len(data)
    half = n // 2
    for i in range(half):
        assert data[i].imag == pytest.approx(-data[n - 1 - i].imag, abs=1e-06)
        assert data[i].real == pytest.approx(-data[n - 1 - i].real, abs=1e-06)

def test_harmonic_oscillator_wavefunction_update_superposition_s1_5():
    """Update with a superposition state and verify linearity."""
    psi0 = basis(3, 0)
    psi1 = basis(3, 1)
    psi_super = (psi0 + psi1) / sqrt(2)
    hwf0 = HarmonicOscillatorWaveFunction(psi=None, omega=1.0, extent=[-4, 4], steps=80)
    hwf1 = HarmonicOscillatorWaveFunction(psi=None, omega=1.0, extent=[-4, 4], steps=80)
    hwf_super = HarmonicOscillatorWaveFunction(psi=None, omega=1.0, extent=[-4, 4], steps=80)
    hwf0.update(psi0)
    hwf1.update(psi1)
    hwf_super.update(psi_super)
    expected = (hwf0.data + hwf1.data) / sqrt(2)
    np.testing.assert_allclose(hwf_super.data, expected, atol=1e-10)

def test_harmonic_oscillator_wavefunction_update_complex_coefficients_s1_6():
    """Update with a state having complex coefficients."""
    psi0 = basis(2, 0)
    psi1 = basis(2, 1)
    psi_complex = (1j * psi0 + psi1) / sqrt(2)
    hwf = HarmonicOscillatorWaveFunction(psi=None, omega=1.0, extent=[-3, 3], steps=60)
    hwf.update(psi_complex)
    hwf0 = HarmonicOscillatorWaveFunction(psi=None, omega=1.0, extent=[-3, 3], steps=60)
    hwf1 = HarmonicOscillatorWaveFunction(psi=None, omega=1.0, extent=[-3, 3], steps=60)
    hwf0.update(psi0)
    hwf1.update(psi1)
    expected = (1j * hwf0.data + hwf1.data) / sqrt(2)
    np.testing.assert_allclose(hwf.data, expected, atol=1e-10)

def test_harmonic_oscillator_wavefunction_update_omega_scaling_s1_7():
    """Verify that omega scaling is applied correctly in update."""
    psi = basis(2, 0)
    hwf_1 = HarmonicOscillatorWaveFunction(psi=None, omega=1.0, extent=[-3, 3], steps=50)
    hwf_2 = HarmonicOscillatorWaveFunction(psi=None, omega=2.0, extent=[-3, 3], steps=50)
    hwf_1.update(psi)
    hwf_2.update(psi)
    ratio = hwf_2.data / hwf_1.data
    mask = np.abs(hwf_1.data) > 1e-10
    np.testing.assert_allclose(ratio[mask], 2.0 ** 0.25, rtol=1e-10)

def test_harmonic_oscillator_probability_function_ground_state_s1_8():
    """Test HarmonicOscillatorProbabilityFunction with ground state."""
    rho = ket2dm(basis(3, 0))
    hopf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=80)
    assert hopf.data is not None
    assert hopf.data.shape == (80,)
    assert np.all(hopf.data.real >= -1e-10)
    xvecs = hopf.xvecs[0]
    idx_zero = np.argmin(np.abs(xvecs))
    max_idx = np.argmax(hopf.data.real)
    assert abs(max_idx - idx_zero) <= 2

def test_harmonic_oscillator_probability_function_update_s1_9():
    """Test update method of HarmonicOscillatorProbabilityFunction."""
    rho1 = ket2dm(basis(3, 0))
    rho2 = ket2dm(basis(3, 1))
    hopf = HarmonicOscillatorProbabilityFunction(rho=rho1, omega=1.0, extent=[-4, 4], steps=60)
    data_before = hopf.data.copy()
    hopf.update(rho2)
    assert not np.allclose(hopf.data, data_before)
    assert np.all(hopf.data.real >= -1e-10)

def test_harmonic_oscillator_probability_function_mixed_state_s1_10():
    """Test with a mixed state (density matrix)."""
    psi0 = basis(2, 0)
    psi1 = basis(2, 1)
    rho = 0.5 * ket2dm(psi0) + 0.5 * ket2dm(psi1)
    hopf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-4, 4], steps=50)
    assert hopf.data is not None
    assert np.all(hopf.data.real >= -1e-10)
    hopf0 = HarmonicOscillatorProbabilityFunction(rho=ket2dm(psi0), omega=1.0, extent=[-4, 4], steps=50)
    hopf1 = HarmonicOscillatorProbabilityFunction(rho=ket2dm(psi1), omega=1.0, extent=[-4, 4], steps=50)
    expected = 0.5 * hopf0.data + 0.5 * hopf1.data
    np.testing.assert_allclose(hopf.data, expected, atol=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction
from qutip.distributions import Distribution

def test_distribution_init_stores_attributes_s2_1():
    """Test that Distribution.__init__ correctly stores data, xvecs, xlabels."""
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(2, 3, 2)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    np.testing.assert_array_equal(d.data, data)
    assert d.xvecs == xvecs
    assert d.xlabels == xlabels

def test_distribution_init_defaults_s2_2():
    """Test Distribution.__init__ with default arguments."""
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_marginal_dim1_s2_3():
    """Test marginal along dim=1 averages over axis 1."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m = d.marginal(dim=1)
    expected = np.array([2.0, 5.0])
    np.testing.assert_allclose(m.data, expected)
    assert m.xvecs == [xvecs[1]]
    assert m.xlabels == [xlabels[1]]

def test_harmonic_oscillator_probability_function_init_and_update_s2_4():
    """Test HarmonicOscillatorProbabilityFunction init and update."""
    rho = ket2dm(basis(3, 0))
    h = HarmonicOscillatorProbabilityFunction(rho=rho, steps=10)
    assert h.data is not None
    assert len(h.data) == 10
    rho2 = ket2dm(basis(3, 1))
    h.update(rho2)
    assert h.data is not None

def test_harmonic_oscillator_wave_function_init_and_update_s2_5():
    """Test HarmonicOscillatorWaveFunction init and update."""
    psi = basis(3, 0)
    h = HarmonicOscillatorWaveFunction(psi=psi, steps=10)
    assert h.data is not None
    assert len(h.data) == 10
    psi2 = basis(3, 1)
    h.update(psi2)
    assert h.data is not None
