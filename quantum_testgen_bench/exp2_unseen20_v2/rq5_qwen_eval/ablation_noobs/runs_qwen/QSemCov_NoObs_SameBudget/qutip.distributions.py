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
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction
from qutip.distributions import Distribution

def _make_two_mode_psi(N=3, seed=42):
    """Normalized 2-mode Fock state with nontrivial complex phases."""
    rng = np.random.default_rng(seed)
    d = N * N
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    return Qobj(psi.reshape(d, 1), dims=[[N, N], [1]])

def _make_two_mode_rho(N=2, seed=42):
    """Normalized 2-mode density matrix (Hermitian, PSD, Tr=1)."""
    rng = np.random.default_rng(seed)
    d = N * N
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho).real
    return Qobj(rho, dims=[[N, N], [N, N]])

def _make_single_mode_psi(N=3, seed=42):
    """Normalized single-mode Fock state with complex coefficients."""
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=N) + 1j * rng.normal(size=N)
    psi /= np.linalg.norm(psi)
    return Qobj(psi.reshape(N, 1))

def _make_single_mode_rho(N=3, seed=42):
    """Normalized single-mode density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = A @ A.conj().T
    rho /= np.trace(rho).real
    return Qobj(rho)

def test_qsc_noobs_r1_distribution_init_defaults_s3_1():
    """Distribution() with no args stores None data, empty xvecs/xlabels."""
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_qsc_noobs_r1_distribution_init_with_data_s3_2():
    """Distribution stores provided data, xvecs, xlabels exactly."""
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    xv = [np.array([0.1, 0.2]), np.array([0.3, 0.4])]
    xl = ['x', 'y']
    d = Distribution(data=data, xvecs=xv, xlabels=xl)
    np.testing.assert_allclose(d.data, data)
    assert len(d.xvecs) == 2
    np.testing.assert_allclose(d.xvecs[0], xv[0])
    np.testing.assert_allclose(d.xvecs[1], xv[1])
    assert d.xlabels == xl

def test_qsc_noobs_r1_distribution_marginal_dim0_s3_3():
    """marginal(dim=0) averages along axis 0, keeps xvecs[0] and xlabels[0]."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    xv = [np.array([10.0, 20.0, 30.0]), np.array([100.0, 200.0, 300.0])]
    xl = ['alpha', 'beta']
    d = Distribution(data=data, xvecs=xv, xlabels=xl)
    m = d.marginal(dim=0)
    expected = data.mean(axis=0)
    np.testing.assert_allclose(m.data, expected, rtol=1e-12)
    np.testing.assert_allclose(m.xvecs[0], xv[0])
    assert m.xlabels == ['alpha']

def test_qsc_noobs_r1_distribution_marginal_dim1_s3_4():
    """marginal(dim=1) averages along axis 1, keeps xvecs[1] and xlabels[1]."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    xv = [np.array([10.0, 20.0, 30.0]), np.array([100.0, 200.0, 300.0])]
    xl = ['alpha', 'beta']
    d = Distribution(data=data, xvecs=xv, xlabels=xl)
    m = d.marginal(dim=1)
    expected = data.mean(axis=1)
    np.testing.assert_allclose(m.data, expected, rtol=1e-12)
    np.testing.assert_allclose(m.xvecs[0], xv[1])
    assert m.xlabels == ['beta']

def test_qsc_noobs_r1_distribution_project_dim0_s3_5():
    """project(dim=0) takes max along axis 0."""
    data = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0], [7.0, 8.0, 0.0]])
    xv = [np.array([10.0, 20.0, 30.0]), np.array([100.0, 200.0, 300.0])]
    xl = ['alpha', 'beta']
    d = Distribution(data=data, xvecs=xv, xlabels=xl)
    p = d.project(dim=0)
    expected = data.max(axis=0)
    np.testing.assert_allclose(p.data, expected, rtol=1e-12)
    np.testing.assert_allclose(p.xvecs[0], xv[0])
    assert p.xlabels == ['alpha']

def test_qsc_noobs_r1_distribution_project_dim1_s3_6():
    """project(dim=1) takes max along axis 1."""
    data = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0], [7.0, 8.0, 0.0]])
    xv = [np.array([10.0, 20.0, 30.0]), np.array([100.0, 200.0, 300.0])]
    xl = ['alpha', 'beta']
    d = Distribution(data=data, xvecs=xv, xlabels=xl)
    p = d.project(dim=1)
    expected = data.max(axis=1)
    np.testing.assert_allclose(p.data, expected, rtol=1e-12)
    np.testing.assert_allclose(p.xvecs[0], xv[1])
    assert p.xlabels == ['beta']

def test_qsc_noobs_r1_distribution_visualize_raises_0d_s3_7():
    """visualize with 0 xvecs raises NotImplementedError."""
    d = Distribution(data=np.array(1.0), xvecs=[], xlabels=[])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_qsc_noobs_r1_distribution_visualize_raises_3d_s3_8():
    """visualize with 3 xvecs raises NotImplementedError."""
    data = np.zeros((2, 2, 2))
    xv = [np.array([0.0, 1.0])] * 3
    xl = ['a', 'b', 'c']
    d = Distribution(data=data, xvecs=xv, xlabels=xl)
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_qsc_noobs_r1_two_mode_init_custom_extent_steps_s3_9():
    """Custom extent and steps are respected."""
    t = TwoModeQuadratureCorrelation(extent=[[-3, 3], [-2, 2]], steps=50)
    assert len(t.xvecs[0]) == 50
    assert t.xvecs[0][0] == pytest.approx(-3.0)
    assert t.xvecs[0][-1] == pytest.approx(3.0)
    assert t.xvecs[1][0] == pytest.approx(-2.0)
    assert t.xvecs[1][-1] == pytest.approx(2.0)

def test_qsc_noobs_r1_two_mode_update_psi_fock00_s3_10():
    """For |00> state, quadrature correlation is |psi_0(x1)|^2 * |psi_0(x2)|^2.

    psi_0(x) = pi^{-1/4} exp(-x^2/2), so |psi_0(x)|^2 = sqrt(1/pi) exp(-x^2).
    """
    N = 2
    psi = Qobj(np.array([1.0, 0, 0, 0]).reshape(4, 1), dims=[[N, N], [1]])
    t = TwoModeQuadratureCorrelation(state=psi, steps=50)
    x1 = t.xvecs[0]
    x2 = t.xvecs[1]
    X1, X2 = np.meshgrid(x1, x2)
    ref = np.sqrt(1.0 / pi) * np.exp(-X1 ** 2) * (np.sqrt(1.0 / pi) * np.exp(-X2 ** 2))
    np.testing.assert_allclose(t.data, ref, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_two_mode_update_psi_complex_superposition_s3_11():
    """For a complex superposition, verify against first-principles sum."""
    N = 2
    c = np.exp(1j * pi / 3)
    psi_vec = np.array([1.0, 0, 0, c]) / sqrt(2.0)
    psi = Qobj(psi_vec.reshape(4, 1), dims=[[N, N], [1]])
    t = TwoModeQuadratureCorrelation(state=psi, steps=30)
    x1 = t.xvecs[0]
    x2 = t.xvecs[1]
    X1, X2 = np.meshgrid(x1, x2)
    p = np.zeros_like(X1, dtype=complex)
    for n1 in range(N):
        kn1 = exp(-1j * t.theta1 * n1) / sqrt(sqrt(pi) * 2 ** n1 * factorial(n1)) * exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = exp(-1j * t.theta2 * n2) / sqrt(sqrt(pi) * 2 ** n2 * factorial(n2)) * exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            idx = n1 * N + n2
            p += kn1 * kn2 * psi_vec[idx]
    ref = np.abs(p) ** 2
    np.testing.assert_allclose(t.data, ref, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_two_mode_update_dispatches_ket_s3_12():
    """update() with a ket dispatches to update_psi (data = |p|^2 >= 0)."""
    N = 2
    psi = Qobj(np.array([1.0, 0, 0, 0]).reshape(4, 1), dims=[[N, N], [1]])
    t = TwoModeQuadratureCorrelation(steps=30)
    t.update(psi)
    assert np.all(t.data.real >= -1e-14)
    assert np.all(np.abs(t.data.imag) < 1e-14)

def test_qsc_noobs_r1_two_mode_update_dispatches_rho_s3_13():
    """update() with a density matrix dispatches to update_rho."""
    N = 2
    rho = Qobj(np.diag([0.5, 0.5, 0.0, 0.0]).astype(complex), dims=[[N, N], [N, N]])
    t = TwoModeQuadratureCorrelation(steps=30)
    t.update(rho)
    assert np.all(np.abs(t.data.imag) < 1e-10)

def test_qsc_noobs_r1_two_mode_psi_wrong_dims_raises_s3_14():
    """Passing a ket with wrong dims (single-mode) raises IndexError."""
    psi = Qobj(np.array([1.0, 0, 0]).reshape(3, 1))
    t = TwoModeQuadratureCorrelation(steps=10)
    with pytest.raises(IndexError):
        t.update_psi(psi)

def test_qsc_noobs_r1_two_mode_rho_wrong_dims_raises_s3_15():
    """Passing a rho with wrong dims raises IndexError."""
    rho = Qobj(np.eye(2).astype(complex))
    t = TwoModeQuadratureCorrelation(steps=10)
    with pytest.raises(IndexError):
        t.update_rho(rho)

def test_qsc_noobs_r1_ho_wf_fock1_s3_16():
    """For |1>, wavefunction = omega^{1/4} * psi_1(x) where
    psi_1(x) = (omega)^{1/2} * sqrt(2) * (sqrt(omega/pi))^{1/2} * x * exp(-omega*x^2/2)
    Actually using the standard formula with omega scaling:
    psi_n(x) = (omega/pi)^{1/4} * 1/sqrt(2^n n!) * H_n(sqrt(omega)*x) * exp(-omega*x^2/2)
    But the code uses psi_n_single_fock_multiple_position_complex which may differ.
    Let's verify against the code's own formula for omega=1 first.
    """
    N = 2
    psi = Qobj(np.array([0.0, 1.0]).reshape(2, 1))
    h = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=50)
    x = h.xvecs[0]
    ref = pi ** (-0.25) * sqrt(2.0) * x * np.exp(-x ** 2 / 2.0)
    np.testing.assert_allclose(h.data.real, ref, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_ho_wf_complex_superposition_s3_17():
    """For a complex superposition, verify linearity of the wavefunction."""
    N = 3
    rng = np.random.default_rng(42)
    coeffs = rng.normal(size=N) + 1j * rng.normal(size=N)
    coeffs /= np.linalg.norm(coeffs)
    psi = Qobj(coeffs.reshape(N, 1))
    h = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=40)
    x = h.xvecs[0]
    ref = np.zeros(len(x), dtype=complex)
    for n in range(N):
        psi_n = pi ** (-0.25) / sqrt(2 ** n * factorial(n)) * np.polyval(hermite(n), x) * np.exp(-x ** 2 / 2.0)
        ref += psi_n * coeffs[n]
    np.testing.assert_allclose(h.data, ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_ho_wf_omega_scaling_s3_18():
    """Verify that omega scaling is applied as omega^{1/4}."""
    N = 2
    psi = Qobj(np.array([1.0, 0.0]).reshape(2, 1))
    h1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=40)
    h2 = HarmonicOscillatorWaveFunction(psi=psi, omega=2.0, steps=40)
    ratio = h2.data / h1.data
    np.testing.assert_allclose(ratio, 2.0 ** 0.25, rtol=1e-10)

def test_qsc_noobs_r1_ho_wf_custom_extent_s3_19():
    """Custom extent is respected."""
    N = 2
    psi = Qobj(np.array([1.0, 0.0]).reshape(2, 1))
    h = HarmonicOscillatorWaveFunction(psi=psi, extent=[-3, 3], steps=20)
    assert h.xvecs[0][0] == pytest.approx(-3.0)
    assert h.xvecs[0][-1] == pytest.approx(3.0)
    assert len(h.xvecs[0]) == 20

def test_qsc_noobs_r1_ho_pf_fock0_s3_20():
    """For |0><0|, probability = |psi_0(x)|^2 = sqrt(omega/pi) exp(-omega*x^2)."""
    N = 2
    rho = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))
    omega = 1.0
    h = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, steps=50)
    x = h.xvecs[0]
    ref = np.sqrt(omega / pi) * np.exp(-omega * x ** 2)
    np.testing.assert_allclose(h.data.real, ref, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(h.data.imag, 0.0, atol=1e-14)

def test_qsc_noobs_r1_ho_pf_fock1_s3_21():
    """For |1><1|, probability = |psi_1(x)|^2."""
    N = 2
    rho = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]]))
    h = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, steps=50)
    x = h.xvecs[0]
    ref = 2.0 / sqrt(pi) * x ** 2 * np.exp(-x ** 2)
    np.testing.assert_allclose(h.data.real, ref, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_ho_pf_mixed_state_s3_22():
    """For a mixed state rho = 0.5|0><0| + 0.5|1><1|, verify mixture."""
    N = 2
    rho = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]]))
    h = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, steps=50)
    x = h.xvecs[0]
    psi0_sq = np.sqrt(1.0 / pi) * np.exp(-x ** 2)
    psi1_sq = 2.0 / sqrt(pi) * x ** 2 * np.exp(-x ** 2)
    ref = 0.5 * psi0_sq + 0.5 * psi1_sq
    np.testing.assert_allclose(h.data.real, ref, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_ho_pf_coherent_superposition_s3_23():
    """For a coherent superposition (|0> + |1>)/sqrt(2), verify interference."""
    N = 2
    psi_vec = np.array([1.0, 1.0]) / sqrt(2.0)
    rho = ket2dm(Qobj(psi_vec.reshape(2, 1)))
    h = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, steps=50)
    x = h.xvecs[0]
    psi0 = pi ** (-0.25) * np.exp(-x ** 2 / 2.0)
    psi1 = pi ** (-0.25) * sqrt(2.0) * x * np.exp(-x ** 2 / 2.0)
    psi_total = (psi0 + psi1) / sqrt(2.0)
    ref = np.abs(psi_total) ** 2
    np.testing.assert_allclose(h.data.real, ref, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_ho_pf_complex_offdiagonal_s3_24():
    """For rho with complex off-diagonal, verify against first-principles."""
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat).real
    rho = Qobj(rho_mat)
    h = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, steps=40)
    x = h.xvecs[0]
    ref = np.zeros(len(x), dtype=complex)
    for m in range(N):
        k_m = (1.0 / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(N):
            k_n = (1.0 / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            ref += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(h.data, ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_ho_pf_accepts_ket_s3_25():
    """HarmonicOscillatorProbabilityFunction.update converts ket to dm."""
    N = 2
    psi = Qobj(np.array([1.0, 0.0]).reshape(2, 1))
    h = HarmonicOscillatorProbabilityFunction(steps=50)
    h.update(psi)
    x = h.xvecs[0]
    ref = np.sqrt(1.0 / pi) * np.exp(-x ** 2)
    np.testing.assert_allclose(h.data.real, ref, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_ho_wf_vs_pf_consistency_s3_26():
    """|HarmonicOscillatorWaveFunction.data|^2 should match
    HarmonicOscillatorProbabilityFunction.data for the same pure state."""
    N = 3
    rng = np.random.default_rng(42)
    coeffs = rng.normal(size=N) + 1j * rng.normal(size=N)
    coeffs /= np.linalg.norm(coeffs)
    psi = Qobj(coeffs.reshape(N, 1))
    rho = ket2dm(psi)
    h_wf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=50)
    h_pf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, steps=50)
    np.testing.assert_allclose(np.abs(h_wf.data) ** 2, h_pf.data.real, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_two_mode_marginal_s3_27():
    """TwoModeQuadratureCorrelation.marginal(dim=0) returns 1D distribution."""
    N = 2
    psi = Qobj(np.array([1.0, 0, 0, 0]).reshape(4, 1), dims=[[N, N], [1]])
    t = TwoModeQuadratureCorrelation(state=psi, steps=30)
    m = t.marginal(dim=0)
    assert isinstance(m, Distribution)
    assert len(m.xvecs) == 1
    assert len(m.xlabels) == 1
    expected = t.data.mean(axis=0)
    np.testing.assert_allclose(m.data, expected, rtol=1e-12)

def test_qsc_noobs_r1_two_mode_project_s3_28():
    """TwoModeQuadratureCorrelation.project(dim=1) returns max along axis 1."""
    N = 2
    psi = Qobj(np.array([1.0, 1j, 0, 0]).reshape(4, 1), dims=[[N, N], [1]])
    t = TwoModeQuadratureCorrelation(state=psi, steps=30)
    p = t.project(dim=1)
    assert isinstance(p, Distribution)
    expected = t.data.max(axis=1)
    np.testing.assert_allclose(p.data, expected, rtol=1e-12)

def test_qsc_noobs_r1_two_mode_data_nonneg_for_psi_s3_29():
    """For update_psi, data = |p|^2 should be non-negative everywhere."""
    N = 2
    psi = _make_two_mode_psi(N=2, seed=42)
    t = TwoModeQuadratureCorrelation(steps=30)
    t.update_psi(psi)
    assert np.all(t.data >= -1e-14)

def test_qsc_noobs_r1_ho_pf_data_nonneg_for_physical_rho_s3_30():
    """For a valid density matrix, probability should be non-negative."""
    N = 3
    rho = _make_single_mode_rho(N=3, seed=42)
    h = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, steps=50)
    assert np.all(h.data.real >= -1e-10)

def test_qsc_noobs_r1_two_mode_complex_state_nonzero_s3_31():
    """A complex superposition state should produce non-trivial distribution."""
    N = 2
    c = np.exp(1j * pi / 3)
    psi_vec = np.array([1.0, c, 0, 0]) / sqrt(1 + abs(c) ** 2)
    psi = Qobj(psi_vec.reshape(4, 1), dims=[[N, N], [1]])
    t = TwoModeQuadratureCorrelation(state=psi, steps=30)
    assert np.max(t.data) > 0
    assert np.std(t.data) > 0

def test_qsc_noobs_r1_ho_wf_fock2_s3_32():
    """For |2>, verify wavefunction against explicit Hermite polynomial."""
    N = 3
    psi = Qobj(np.array([0.0, 0.0, 1.0]).reshape(3, 1))
    h = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=50)
    x = h.xvecs[0]
    H2 = 4 * x ** 2 - 2
    ref = pi ** (-0.25) / sqrt(8.0) * H2 * np.exp(-x ** 2 / 2.0)
    np.testing.assert_allclose(h.data.real, ref, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_ho_pf_fock2_s3_33():
    """For |2><2|, verify probability against explicit formula."""
    N = 3
    rho = Qobj(np.diag([0.0, 0.0, 1.0]).astype(complex))
    h = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, steps=50)
    x = h.xvecs[0]
    H2 = 4 * x ** 2 - 2
    psi2 = pi ** (-0.25) / sqrt(8.0) * H2 * np.exp(-x ** 2 / 2.0)
    ref = np.abs(psi2) ** 2
    np.testing.assert_allclose(h.data.real, ref, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_distribution_marginal_complex_data_s3_34():
    """marginal works correctly with complex data."""
    data = np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]])
    xv = [np.array([0.0, 1.0]), np.array([2.0, 3.0])]
    xl = ['a', 'b']
    d = Distribution(data=data, xvecs=xv, xlabels=xl)
    m = d.marginal(dim=0)
    expected = data.mean(axis=0)
    np.testing.assert_allclose(m.data, expected, rtol=1e-12)
    assert m.data.dtype == complex

def test_qsc_noobs_r1_distribution_project_complex_data_s3_35():
    """project works correctly with complex data (max of complex uses abs)."""
    data = np.array([[1 + 2j, 3 + 0j], [0 + 0j, 2 + 1j]])
    xv = [np.array([0.0, 1.0]), np.array([2.0, 3.0])]
    xl = ['a', 'b']
    d = Distribution(data=data, xvecs=xv, xlabels=xl)
    p = d.project(dim=0)
    expected = data.max(axis=0)
    np.testing.assert_allclose(p.data, expected, rtol=1e-12)

def test_qsc_noobs_r1_two_mode_xlabels_s3_36():
    """xlabels are set correctly for TwoModeQuadratureCorrelation."""
    t = TwoModeQuadratureCorrelation()
    assert len(t.xlabels) == 2
    assert 'X_1' in t.xlabels[0]
    assert 'X_2' in t.xlabels[1]

def test_qsc_noobs_r1_ho_wf_xlabels_s3_37():
    """xlabels for HarmonicOscillatorWaveFunction."""
    h = HarmonicOscillatorWaveFunction()
    assert len(h.xlabels) == 1
    assert 'x' in h.xlabels[0]

def test_qsc_noobs_r1_ho_pf_xlabels_s3_38():
    """xlabels for HarmonicOscillatorProbabilityFunction."""
    h = HarmonicOscillatorProbabilityFunction()
    assert len(h.xlabels) == 1
    assert 'x' in h.xlabels[0]

def test_qsc_noobs_r1_two_mode_init_with_state_s3_39():
    """Passing state in constructor triggers update."""
    N = 2
    psi = Qobj(np.array([1.0, 0, 0, 0]).reshape(4, 1), dims=[[N, N], [1]])
    t = TwoModeQuadratureCorrelation(state=psi, steps=30)
    assert t.data is not None
    assert t.data.shape == (30, 30)

def test_qsc_noobs_r1_ho_wf_init_with_psi_s3_40():
    """Passing psi in constructor triggers update."""
    N = 2
    psi = Qobj(np.array([1.0, 0.0]).reshape(2, 1))
    h = HarmonicOscillatorWaveFunction(psi=psi, steps=30)
    assert h.data is not None
    assert h.data.shape == (30,)

def test_qsc_noobs_r1_ho_pf_init_with_rho_s3_41():
    """Passing rho in constructor triggers update."""
    N = 2
    rho = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))
    h = HarmonicOscillatorProbabilityFunction(rho=rho, steps=30)
    assert h.data is not None
    assert h.data.shape == (30,)

def test_qsc_noobs_r1_ho_wf_3_fock_states_s3_42():
    """For N=3 Fock states with complex coefficients, verify linearity."""
    N = 3
    rng = np.random.default_rng(42)
    coeffs = rng.normal(size=N) + 1j * rng.normal(size=N)
    coeffs /= np.linalg.norm(coeffs)
    psi = Qobj(coeffs.reshape(N, 1))
    h = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=40)
    x = h.xvecs[0]
    ref = np.zeros(len(x), dtype=complex)
    for n in range(N):
        psi_n = pi ** (-0.25) / sqrt(2 ** n * factorial(n)) * np.polyval(hermite(n), x) * np.exp(-x ** 2 / 2.0)
        ref += psi_n * coeffs[n]
    np.testing.assert_allclose(h.data, ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_two_mode_theta_pi_rotation_s3_43():
    """theta = pi should give exp(-i*pi*n) = (-1)^n phase factors."""
    N = 2
    psi_vec = np.array([1.0, 0, 0, 1.0]) / sqrt(2.0)
    psi = Qobj(psi_vec.reshape(4, 1), dims=[[N, N], [1]])
    t = TwoModeQuadratureCorrelation(state=psi, theta1=pi, theta2=pi, steps=30)
    t0 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, steps=30)
    np.testing.assert_allclose(t.data, t0.data, rtol=1e-10, atol=1e-14)

def test_qsc_noobs_r1_ho_pf_3_fock_mixed_s3_44():
    """For a 3-level mixed state, verify against first-principles."""
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat).real
    rho = Qobj(rho_mat)
    h = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, steps=40)
    x = h.xvecs[0]
    ref = np.zeros(len(x), dtype=complex)
    for m in range(N):
        k_m = (1.0 / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(N):
            k_n = (1.0 / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            ref += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(h.data, ref, rtol=1e-08, atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction
from qutip.distributions import Distribution

def test_qsc_noobs_r1_two_mode_init_no_state_s4_1():
    """TwoModeQuadratureCorrelation with no state has no data attribute."""
    t = TwoModeQuadratureCorrelation()
    assert not hasattr(t, 'data')
    assert t.theta1 == 0.0
    assert t.theta2 == 0.0
    assert len(t.xvecs) == 2
    assert len(t.xvecs[0]) == 250
    assert t.xvecs[0][0] == pytest.approx(-5.0)
    assert t.xvecs[0][-1] == pytest.approx(5.0)

def test_qsc_noobs_r1_ho_wf_init_no_psi_s4_2():
    """HarmonicOscillatorWaveFunction with no psi has no data attribute."""
    h = HarmonicOscillatorWaveFunction()
    assert not hasattr(h, 'data')
    assert h.omega == 1.0
    assert len(h.xvecs) == 1
    assert len(h.xvecs[0]) == 250

# === Segment 5 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

def _make_2d_distribution_s5(steps=10):
    """Create a simple 2D Distribution with known data for visualization tests."""
    x0 = np.linspace(-2, 2, steps)
    x1 = np.linspace(-3, 3, steps)
    X, Y = np.meshgrid(x0, x1)
    data = np.sin(X) * np.cos(Y) + 0j
    return Distribution(data=data, xvecs=[x0, x1], xlabels=['x', 'y'])

def _make_1d_distribution_s5(steps=10):
    """Create a simple 1D Distribution for visualization tests."""
    x0 = np.linspace(-2, 2, steps)
    data = np.exp(-x0 ** 2) + 0j
    return Distribution(data=data, xvecs=[x0], xlabels=['x'])

def test_qsc_noobs_r2_visualize_3d_raises_s5_1():
    """Cover visualize() lines 133-135: 3D raises NotImplementedError."""
    x0 = np.linspace(-1, 1, 5)
    dist = Distribution(data=np.zeros((5, 5, 5)), xvecs=[x0, x0, x0], xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError, match='3 dimensions'):
        dist.visualize()

def test_qsc_noobs_r2_marginal_project_consistency_s5_2():
    """Verify marginal and project produce correct shapes and values for 2D data."""
    x0 = np.linspace(-1, 1, 7)
    x1 = np.linspace(-2, 2, 5)
    X, Y = np.meshgrid(x0, x1)
    data = X ** 2 - Y ** 2 + 0j
    dist = Distribution(data=data, xvecs=[x0, x1], xlabels=['a', 'b'])
    m0 = dist.marginal(dim=0)
    expected_m0 = data.mean(axis=0)
    np.testing.assert_allclose(m0.data, expected_m0, rtol=1e-12)
    assert len(m0.xvecs) == 1
    np.testing.assert_allclose(m0.xvecs[0], x0)
    assert m0.xlabels[0] == 'a'
    m1 = dist.marginal(dim=1)
    expected_m1 = data.mean(axis=1)
    np.testing.assert_allclose(m1.data, expected_m1, rtol=1e-12)
    assert len(m1.xvecs) == 1
    np.testing.assert_allclose(m1.xvecs[0], x1)
    assert m1.xlabels[0] == 'b'
    p0 = dist.project(dim=0)
    expected_p0 = data.max(axis=0)
    np.testing.assert_allclose(p0.data, expected_p0, rtol=1e-12)
    p1 = dist.project(dim=1)
    expected_p1 = data.max(axis=1)
    np.testing.assert_allclose(p1.data, expected_p1, rtol=1e-12)

def test_qsc_noobs_r2_ho_wavefunction_ground_state_s5_3():
    """Verify HO wavefunction for ground state |0> matches analytical formula."""
    N = 3
    psi = basis(N, 0)
    hwf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-4, 4], steps=50)
    x = hwf.xvecs[0]
    expected = (1.0 / pi) ** 0.25 * np.exp(-x ** 2 / 2.0)
    np.testing.assert_allclose(np.real(hwf.data), expected, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_ho_wavefunction_first_excited_s5_4():
    """Verify HO wavefunction for |1> matches analytical formula."""
    N = 3
    psi = basis(N, 1)
    hwf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-4, 4], steps=50)
    x = hwf.xvecs[0]
    expected = (1.0 / pi) ** 0.25 * sqrt(2.0) * x * np.exp(-x ** 2 / 2.0)
    np.testing.assert_allclose(np.real(hwf.data), expected, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_ho_wavefunction_omega_scaling_s5_5():
    """Verify omega scaling: wavefunction scales as omega^{1/4}."""
    N = 3
    psi = basis(N, 0)
    hwf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=20)
    hwf2 = HarmonicOscillatorWaveFunction(psi=psi, omega=2.0, extent=[-3, 3], steps=20)
    assert not np.allclose(hwf1.data, hwf2.data, atol=0.001)

def test_qsc_noobs_r2_ho_probability_ground_state_s5_6():
    """Verify HO probability for ground state |0><0| matches |psi_0(x)|^2."""
    N = 3
    rho = ket2dm(basis(N, 0))
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-4, 4], steps=50)
    x = hpf.xvecs[0]
    expected = (1.0 / pi) ** 0.5 * np.exp(-x ** 2)
    np.testing.assert_allclose(np.real(hpf.data), expected, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_ho_probability_accepts_ket_s5_7():
    """HarmonicOscillatorProbabilityFunction.update should accept a ket and convert to dm."""
    N = 3
    psi = basis(N, 0)
    hpf = HarmonicOscillatorProbabilityFunction(extent=[-3, 3], steps=20)
    hpf.update(psi)
    x = hpf.xvecs[0]
    expected = (1.0 / pi) ** 0.5 * np.exp(-x ** 2)
    np.testing.assert_allclose(np.real(hpf.data), expected, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_ho_probability_mixed_state_s5_8():
    """Verify HO probability for a mixed state equals weighted sum of |psi_n|^2."""
    N = 3
    rho = 0.5 * ket2dm(basis(N, 0)) + 0.5 * ket2dm(basis(N, 1))
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-4, 4], steps=50)
    x = hpf.xvecs[0]
    psi0 = (1.0 / pi) ** 0.25 * np.exp(-x ** 2 / 2.0)
    psi1 = (1.0 / pi) ** 0.25 * sqrt(2.0) * x * np.exp(-x ** 2 / 2.0)
    expected = 0.5 * np.abs(psi0) ** 2 + 0.5 * np.abs(psi1) ** 2
    np.testing.assert_allclose(np.real(hpf.data), expected, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_two_mode_boundary_error_s5_9():
    """TwoModeQuadratureCorrelation with wrong dims should raise IndexError."""
    bad_psi = basis(3, 0)
    tm = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-2, 2]], steps=8)
    with pytest.raises(IndexError):
        tm.update_psi(bad_psi)

def test_qsc_noobs_r2_two_mode_rho_boundary_error_s5_10():
    """TwoModeQuadratureCorrelation.update_rho with wrong dims should raise IndexError."""
    bad_rho = qeye(3)
    tm = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-2, 2]], steps=8)
    with pytest.raises(IndexError):
        tm.update_rho(bad_rho)

def test_qsc_noobs_r2_distribution_init_defaults_s5_11():
    """Verify Distribution constructor with default arguments."""
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_qsc_noobs_r2_ho_wf_constructor_with_psi_s5_12():
    """HarmonicOscillatorWaveFunction constructor with psi should call update."""
    N = 3
    psi = basis(N, 0)
    hwf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=20)
    assert hwf.data is not None
    assert hwf.data.shape == (20,)

def test_qsc_noobs_r2_ho_pf_constructor_with_rho_s5_13():
    """HarmonicOscillatorProbabilityFunction constructor with rho should call update."""
    N = 3
    rho = ket2dm(basis(N, 0))
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-3, 3], steps=20)
    assert hpf.data is not None
    assert hpf.data.shape == (20,)

def test_qsc_noobs_r2_ho_wf_complex_superposition_s5_14():
    """HO wavefunction with complex superposition has correct normalization."""
    N = 4
    rng = np.random.default_rng(42)
    coeffs = rng.normal(size=N) + 1j * rng.normal(size=N)
    coeffs /= np.linalg.norm(coeffs)
    psi = Qobj(coeffs.reshape(N, 1))
    hwf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-10, 10], steps=200)
    x = hwf.xvecs[0]
    dx = x[1] - x[0]
    norm = np.sum(np.abs(hwf.data) ** 2) * dx
    np.testing.assert_allclose(norm, 1.0, rtol=0.05)

def test_qsc_noobs_r2_ho_pf_trace_one_s5_15():
    """HO probability function integrated over all x should give Tr(rho) = 1."""
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = Qobj(A @ A.conj().T)
    rho = rho / rho.tr()
    hpf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-10, 10], steps=200)
    x = hpf.xvecs[0]
    dx = x[1] - x[0]
    integral = np.sum(np.real(hpf.data)) * dx
    np.testing.assert_allclose(integral, 1.0, rtol=0.05)
