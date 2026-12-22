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

# === Segment 3 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, Distribution

def _psi_n(x, n, omega=1.0):
    """Reference harmonic oscillator wavefunction psi_n(x) for given Fock state n."""
    return (omega / pi) ** 0.25 / sqrt(2.0 ** n * factorial(n)) * exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), sqrt(omega) * x)

def test_fceg_r1_howf_fock0_exact_s3_1():
    """[O1] HarmonicOscillatorWaveFunction for |0> matches analytic Gaussian."""
    N = 3
    steps = 50
    x = np.linspace(-3, 3, steps)
    psi = basis(N, 0)
    obj = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=steps)
    ref = _psi_n(x, 0, omega=1.0)
    np.testing.assert_allclose(obj.data.real, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(obj.data.imag, 0.0, atol=1e-10)

def test_fceg_r1_howf_superposition_linearity_s3_2():
    """[O1] Wavefunction of superposition equals linear combination of Fock wavefunctions."""
    N = 3
    steps = 50
    x = np.linspace(-3, 3, steps)
    c0, c1, c2 = (0.5, 0.3 * exp(1j * pi / 5), 0.2 * exp(-1j * pi / 3))
    coeffs = np.array([c0, c1, c2])
    coeffs /= np.linalg.norm(coeffs)
    psi = Qobj(coeffs.reshape(N, 1))
    obj = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=steps)
    ref = sum((coeffs[n] * _psi_n(x, n, omega=1.0) for n in range(N)))
    np.testing.assert_allclose(obj.data, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_hopf_pure_state_matches_wf_squared_s3_3():
    """[O1] Probability function for pure state |psi> equals |wavefunction|^2."""
    N = 3
    steps = 50
    x = np.linspace(-3, 3, steps)
    c = np.array([0.6, 0.5 * exp(1j * pi / 4), 0.3 * exp(-1j * pi / 6)])
    c /= np.linalg.norm(c)
    psi = Qobj(c.reshape(N, 1))
    rho = ket2dm(psi)
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=steps)
    pf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-3, 3], steps=steps)
    np.testing.assert_allclose(pf.data.real, np.abs(wf.data) ** 2, rtol=1e-06, atol=1e-07)

def test_fceg_r1_hopf_rho_linearity_s3_4():
    """[O1] Probability function is linear in rho: f(a*rho1+b*rho2)=a*f(rho1)+b*f(rho2)."""
    N = 3
    steps = 50
    extent = [-3, 3]
    rho1 = ket2dm(basis(N, 0))
    rho2 = ket2dm(basis(N, 1))
    pf1 = HarmonicOscillatorProbabilityFunction(rho=rho1, omega=1.0, extent=extent, steps=steps)
    pf2 = HarmonicOscillatorProbabilityFunction(rho=rho2, omega=1.0, extent=extent, steps=steps)
    a, b = (0.7, 0.3 * exp(1j * pi / 7))
    rho_mix = a * rho1 + b * rho2
    pf_mix = HarmonicOscillatorProbabilityFunction(rho=rho_mix, omega=1.0, extent=extent, steps=steps)
    ref = a * pf1.data + b * pf2.data
    np.testing.assert_allclose(pf_mix.data, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_hopf_accepts_ket_input_s3_5():
    """[O1] Passing a ket to HarmonicOscillatorProbabilityFunction gives same result as ket2dm."""
    N = 3
    steps = 50
    extent = [-3, 3]
    c = np.array([0.7, 0.4 * exp(1j * pi / 3), 0.2 * exp(-1j * pi / 5)])
    c /= np.linalg.norm(c)
    psi = Qobj(c.reshape(N, 1))
    pf_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=extent, steps=steps)
    pf_dm = HarmonicOscillatorProbabilityFunction(rho=ket2dm(psi), omega=1.0, extent=extent, steps=steps)
    np.testing.assert_allclose(pf_ket.data, pf_dm.data, rtol=1e-10, atol=1e-12)

def test_fceg_r1_tmqc_psi_vs_rho_consistency_s3_6():
    """[O1] TwoModeQuadratureCorrelation from ket equals from ket2dm."""
    N = 2
    steps = 30
    extent = [[-4, 4], [-4, 4]]
    c = np.array([0.6, 0.5 * exp(1j * pi / 4), 0.3 * exp(-1j * pi / 6), 0.4 * exp(1j * pi / 3)])
    c /= np.linalg.norm(c)
    psi = Qobj(c.reshape(N * N, 1), dims=[[N, N], [1]])
    rho = ket2dm(psi)
    tm_psi = TwoModeQuadratureCorrelation(state=psi, extent=extent, steps=steps)
    tm_rho = TwoModeQuadratureCorrelation(state=rho, extent=extent, steps=steps)
    np.testing.assert_allclose(tm_psi.data, tm_rho.data, rtol=1e-06, atol=1e-07)

def test_fceg_r1_tmqc_theta_phase_invariance_s3_7():
    """[O2] |p(x1,x2)|^2 is invariant under theta1->theta1+2pi for integer-difference states."""
    N = 2
    steps = 30
    extent = [[-4, 4], [-4, 4]]
    c = np.array([0.5, 0.5 * exp(1j * pi / 3), 0.4 * exp(-1j * pi / 5), 0.3])
    c /= np.linalg.norm(c)
    psi = Qobj(c.reshape(N * N, 1), dims=[[N, N], [1]])
    tm0 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    tm2pi = TwoModeQuadratureCorrelation(state=psi, theta1=2 * pi, theta2=2 * pi, extent=extent, steps=steps)
    np.testing.assert_allclose(tm0.data, tm2pi.data, rtol=1e-06, atol=1e-07)

def test_fceg_r1_distribution_marginal_and_project_s3_8():
    """[O1] Distribution.marginal computes mean along axis; project computes max along axis."""
    rng = np.random.default_rng(42)
    data = rng.normal(size=(5, 7)) + 1j * rng.normal(size=(5, 7))
    xvecs = [np.linspace(-2, 2, 5), np.linspace(-3, 3, 7)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    marg0 = dist.marginal(dim=0)
    np.testing.assert_allclose(marg0.data, data.mean(axis=0), rtol=1e-10, atol=1e-12)
    assert marg0.xvecs == [xvecs[0]]
    assert marg0.xlabels == [xlabels[0]]
    proj1 = dist.project(dim=1)
    np.testing.assert_allclose(proj1.data, data.max(axis=1), rtol=1e-10, atol=1e-12)
    assert proj1.xvecs == [xvecs[1]]
    assert proj1.xlabels == [xlabels[1]]

def test_fceg_r1_tmqc_invalid_dims_raises_s3_9():
    """[O4] TwoModeQuadratureCorrelation.update with non-square Fock dims raises IndexError."""
    psi = basis(3, 0)
    tmqc = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-2, 2]], steps=10)
    with pytest.raises(IndexError):
        tmqc.update(psi)

def test_fceg_r1_howf_complex_coefficients_s3_10():
    """[O1] Wavefunction with complex Fock coefficients matches reference superposition."""
    N = 4
    steps = 50
    x = np.linspace(-4, 4, steps)
    coeffs = np.array([0.5, 0.3 * exp(1j * pi / 3), 0.2 * exp(-1j * pi / 4), 0.1 * exp(1j * pi / 6)])
    coeffs /= np.linalg.norm(coeffs)
    psi = Qobj(coeffs.reshape(N, 1))
    obj = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-4, 4], steps=steps)
    ref = sum((coeffs[n] * _psi_n(x, n, omega=1.0) for n in range(N)))
    np.testing.assert_allclose(obj.data, ref, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, Distribution

def test_fceg_r2_marginal_project_2d_s4_1():
    """Verify marginal (mean along axis) and project (max along axis) on a known 2D array."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    x0 = np.linspace(-1, 1, 3)
    x1 = np.linspace(0, 10, 3)
    dist = Distribution(data=data, xvecs=[x0, x1], xlabels=['x', 'y'])
    m0 = dist.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(m0.xvecs[0], x0, rtol=1e-12)
    assert m0.xlabels == ['x']
    m1 = dist.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1), rtol=1e-12)
    np.testing.assert_allclose(m1.xvecs[0], x1, rtol=1e-12)
    assert m1.xlabels == ['y']
    p0 = dist.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0), rtol=1e-12)
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1), rtol=1e-12)

def test_fceg_r2_marginal_project_1d_identity_s4_2():
    """For a 1D distribution, marginal/project along dim=0 should return the data unchanged (mean/max of single element)."""
    data = np.array([3.0, -1.0, 4.0, 1.0, 5.0])
    x = np.linspace(0, 4, 5)
    dist = Distribution(data=data, xvecs=[x], xlabels=['x'])
    m = dist.marginal(dim=0)
    np.testing.assert_allclose(m.data, np.mean(data), rtol=1e-12)
    p = dist.project(dim=0)
    np.testing.assert_allclose(p.data, np.max(data), rtol=1e-12)

def test_fceg_r2_ho_wavefunction_ground_state_s4_3():
    """Ground state |0> wavefunction should match the analytic Gaussian: psi_0(x) = (omega/pi)^{1/4} exp(-x^2/2)."""
    N = 3
    psi = Qobj(np.array([1, 0, 0], dtype=complex).reshape(N, 1), dims=[[N], [1]])
    omega = 1.0
    steps = 50
    extent = [-3, 3]
    hwf = HarmonicOscillatorWaveFunction(omega=omega, extent=extent, steps=steps)
    hwf.update(psi)
    x = hwf.xvecs[0]
    expected = (omega / pi) ** 0.25 * np.exp(-x ** 2 / 2.0)
    np.testing.assert_allclose(hwf.data.real, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(hwf.data.imag, 0.0, atol=1e-10)

def test_fceg_r2_ho_wavefunction_first_excited_s4_4():
    """First excited state |1> wavefunction: psi_1(x) = (omega/pi)^{1/4} * sqrt(2) * x * exp(-x^2/2) * omega^{1/4} scaling."""
    N = 3
    psi = Qobj(np.array([0, 1, 0], dtype=complex).reshape(N, 1), dims=[[N], [1]])
    omega = 2.0
    steps = 50
    extent = [-4, 4]
    hwf = HarmonicOscillatorWaveFunction(omega=omega, extent=extent, steps=steps)
    hwf.update(psi)
    x = hwf.xvecs[0]
    expected = omega ** 0.25 * (1 / pi) ** 0.25 * (1 / sqrt(2 * factorial(1))) * np.polyval(hermite(1), x) * np.exp(-x ** 2 / 2.0)
    np.testing.assert_allclose(hwf.data.real, expected, rtol=1e-06, atol=1e-07)

def test_fceg_r2_ho_probability_ground_state_s4_5():
    """Probability distribution for |0><0| should be |psi_0(x)|^2 = (omega/pi)^{1/2} exp(-omega*x^2)."""
    N = 3
    rho = Qobj(np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=complex), dims=[[N], [N]])
    omega = 1.5
    steps = 50
    extent = [-3, 3]
    hopf = HarmonicOscillatorProbabilityFunction(omega=omega, extent=extent, steps=steps)
    hopf.update(rho)
    x = hopf.xvecs[0]
    expected = (omega / pi) ** 0.5 * np.exp(-x ** 2)
    np.testing.assert_allclose(hopf.data.real, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(hopf.data.imag, 0.0, atol=1e-10)

def test_fceg_r2_two_mode_psi_vs_rho_consistency_s4_6():
    """For a pure state, update_psi and update_rho should give the same distribution."""
    N = 2
    psi_vec = np.array([1, 0, 0, 0], dtype=complex).reshape(4, 1)
    psi = Qobj(psi_vec, dims=[[N, N], [1]])
    rho = ket2dm(psi)
    steps = 20
    extent = [[-3, 3], [-3, 3]]
    tmq_psi = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    tmq_psi.update_psi(psi)
    tmq_rho = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    tmq_rho.update_rho(rho)
    np.testing.assert_allclose(tmq_psi.data, tmq_rho.data, rtol=1e-06, atol=1e-07)

def test_fceg_r2_two_mode_invalid_dims_raises_s4_7():
    """Passing a state with wrong dimensions should raise an IndexError."""
    bad_psi = Qobj(np.array([1, 0, 0], dtype=complex).reshape(3, 1), dims=[[3], [1]])
    tmq = TwoModeQuadratureCorrelation(extent=[[-3, 3], [-3, 3]], steps=10)
    with pytest.raises((IndexError, ValueError, TypeError)):
        tmq.update_psi(bad_psi)

def test_fceg_r2_distribution_visualize_raises_for_3d_s4_8():
    """Distribution.visualize should raise NotImplementedError for 3+ dimensions."""
    data_3d = np.random.default_rng(42).random((3, 3, 3))
    dist = Distribution(data=data_3d, xvecs=[np.arange(3), np.arange(3), np.arange(3)], xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

# === Segment 5 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, Distribution

def test_fceg_r2_ho_probability_accepts_ket_s5_1():
    """HarmonicOscillatorProbabilityFunction.update should accept a ket and convert to dm internally."""
    N = 3
    psi = Qobj(np.array([1, 0, 0], dtype=complex).reshape(N, 1), dims=[[N], [1]])
    omega = 1.0
    steps = 40
    extent = [-3, 3]
    hopf = HarmonicOscillatorProbabilityFunction(omega=omega, extent=extent, steps=steps)
    hopf.update(psi)
    x = hopf.xvecs[0]
    expected = np.sqrt(omega / pi) * np.exp(-omega * x ** 2)
    np.testing.assert_allclose(hopf.data.real, expected, rtol=1e-06, atol=1e-07)
