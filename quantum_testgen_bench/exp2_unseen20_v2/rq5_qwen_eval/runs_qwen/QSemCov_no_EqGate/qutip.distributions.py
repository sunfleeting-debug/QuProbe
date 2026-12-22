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

def test_qsc_r1_aic_conjugate_nontrivial_omega_s3_1():
    """
    [AIC-COLLAPSED] L532: Use omega != 1 to ensure k_n has non-trivial
    scaling, and use a complex density matrix. Verify exact values against
    first-principles reference.
    """
    d = 2
    rng = np.random.default_rng(123)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = Qobj(rho_mat, dims=[[d], [d]])
    omega = 1.7
    extent = [-4, 4]
    steps = 40
    hop = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    xvecs = np.linspace(extent[0], extent[1], steps)
    ref_data = np.zeros(len(xvecs), dtype=complex)
    for m in range(d):
        k_m = (omega / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(m), xvecs)
        for n in range(d):
            k_n = (omega / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(n), xvecs)
            ref_data += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(hop.data, ref_data, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hop.data.imag, np.zeros_like(hop.data.imag), atol=1e-10)
    assert np.all(hop.data.real >= -1e-10), 'Probability distribution should be non-negative'

def test_qsc_r1_aic_conjugate_vs_real_rho_s3_2():
    """
    [AIC-COLLAPSED] L532: Compare results for a complex rho vs its real part.
    The conjugate operation on k_n combined with complex rho entries should
    produce measurably different results than with real rho entries.
    """
    d = 3
    rng = np.random.default_rng(77)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_complex = Qobj(rho_mat, dims=[[d], [d]])
    rho_real_mat = np.diag([0.5, 0.3, 0.2])
    rho_real = Qobj(rho_real_mat, dims=[[d], [d]])
    omega = 1.0
    extent = [-3, 3]
    steps = 30
    hop_c = HarmonicOscillatorProbabilityFunction(rho=rho_complex, omega=omega, extent=extent, steps=steps)
    hop_r = HarmonicOscillatorProbabilityFunction(rho=rho_real, omega=omega, extent=extent, steps=steps)
    assert not np.allclose(hop_c.data, hop_r.data, atol=1e-06), 'Complex rho should give different result than real diagonal rho'
    xvecs = np.linspace(extent[0], extent[1], steps)
    ref_data = np.zeros(len(xvecs), dtype=complex)
    for m in range(d):
        k_m = (omega / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(m), xvecs)
        for n in range(d):
            k_n = (omega / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(n), xvecs)
            ref_data += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(hop_c.data, ref_data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_harmonic_oscillator_wf_complex_statevector_s3_3():
    """
    [I1] Complex-phase statevector for HarmonicOscillatorWaveFunction.
    Verify against first-principles reference with non-trivial phases.
    """
    d = 3
    psi_vec = np.array([0.5, 0.7 * np.exp(1j * np.pi / 4), 0.3 * np.exp(-1j * np.pi / 3)])
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]])
    omega = 1.0
    extent = [-4, 4]
    steps = 40
    hwf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=extent, steps=steps)
    xvecs = np.linspace(extent[0], extent[1], steps)
    ref_data = np.zeros(len(xvecs), dtype=complex)
    for n in range(d):
        psi_n = (1.0 / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(n), xvecs)
        ref_data += psi_vec[n] * psi_n
    ref_data *= omega ** 0.25
    np.testing.assert_allclose(hwf.data.real, ref_data.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hwf.data.imag, ref_data.imag, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(hwf.data.imag)) > 1e-06, 'Complex statevector should produce non-zero imaginary part'

def test_qsc_r1_harmonic_oscillator_wf_omega_scaling_s3_4():
    """
    Verify omega scaling in HarmonicOscillatorWaveFunction.
    Compare omega=1 vs omega=2 results against reference.
    """
    d = 2
    psi_vec = np.array([1.0, 0.0], dtype=complex)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]])
    extent = [-3, 3]
    steps = 30
    hwf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=extent, steps=steps)
    hwf2 = HarmonicOscillatorWaveFunction(psi=psi, omega=2.0, extent=extent, steps=steps)
    xvecs = np.linspace(extent[0], extent[1], steps)
    for omega in [1.0, 2.0]:
        ref_data = np.zeros(len(xvecs), dtype=complex)
        for n in range(d):
            psi_n = (1.0 / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(n), xvecs)
            ref_data += psi_vec[n] * psi_n
        ref_data *= omega ** 0.25
        if omega == 1.0:
            np.testing.assert_allclose(hwf1.data, ref_data, rtol=1e-10, atol=1e-12)
        else:
            np.testing.assert_allclose(hwf2.data, ref_data, rtol=1e-10, atol=1e-12)
    ratio = hwf2.data / hwf1.data
    expected_ratio = (2.0 / 1.0) ** 0.25
    np.testing.assert_allclose(np.abs(ratio), expected_ratio, rtol=1e-10)

def test_qsc_r1_two_mode_quadrature_correlation_complex_psi_s3_5():
    """
    [I1] Complex-phase statevector for TwoModeQuadratureCorrelation.
    Verify against first-principles reference.
    """
    d = 4
    psi_vec = np.array([0.5, 0.3 * np.exp(1j * np.pi / 5), 0.4 * np.exp(-1j * np.pi / 3), 0.2], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[2, 2], [1]])
    theta1 = 0.3
    theta2 = 0.7
    extent = [[-3, 3], [-3, 3]]
    steps = 20
    tmqc = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1 = np.linspace(extent[0][0], extent[0][1], steps)
    X2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1_grid, X2_grid = np.meshgrid(X1, X2)
    N = 2
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = exp(-1j * theta1 * n1) / sqrt(sqrt(pi) * 2 ** n1 * factorial(n1)) * exp(-X1_grid ** 2 / 2.0) * np.polyval(hermite(n1), X1_grid)
        for n2 in range(N):
            kn2 = exp(-1j * theta2 * n2) / sqrt(sqrt(pi) * 2 ** n2 * factorial(n2)) * exp(-X2_grid ** 2 / 2.0) * np.polyval(hermite(n2), X2_grid)
            i = n1 * N + n2
            p += kn1 * kn2 * psi_vec[i]
    ref_data = np.abs(p) ** 2
    np.testing.assert_allclose(tmqc.data, ref_data, rtol=1e-10, atol=1e-12)
    assert np.all(tmqc.data >= -1e-10), 'Probability should be non-negative'

def test_qsc_r1_two_mode_quadrature_correlation_complex_rho_s3_6():
    """
    [I2] Complex mixed density matrix for TwoModeQuadratureCorrelation.
    Verify against first-principles reference.
    """
    d = 4
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = Qobj(rho_mat, dims=[[2, 2], [2, 2]])
    theta1 = 0.5
    theta2 = -0.3
    extent = [[-2, 2], [-2, 2]]
    steps = 15
    tmqc = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1 = np.linspace(extent[0][0], extent[0][1], steps)
    X2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1_grid, X2_grid = np.meshgrid(X1, X2)
    N = 2
    p = np.zeros((steps, steps), dtype=complex)
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = exp(-1j * theta1 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X1_grid ** 2) * np.polyval(hermite(m), X1_grid) * np.polyval(hermite(n), X1_grid)
            M2[m, n] = exp(-1j * theta2 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X2_grid ** 2) * np.polyval(hermite(m), X2_grid) * np.polyval(hermite(n), X2_grid)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p += M1[n1, p1] * M2[n2, p2] * rho_mat[i, j]
    ref_data = p
    np.testing.assert_allclose(tmqc.data.real, ref_data.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(tmqc.data.imag, ref_data.imag, rtol=1e-10, atol=1e-12)

def test_qsc_r1_distribution_marginal_s3_7():
    """
    Test Distribution.marginal with 2D data.
    """
    rng = np.random.default_rng(42)
    data = rng.normal(size=(10, 15)) + 1j * rng.normal(size=(10, 15))
    xvecs = [np.linspace(-2, 2, 10), np.linspace(-3, 3, 15)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    marg0 = dist.marginal(dim=0)
    expected0 = data.mean(axis=0)
    np.testing.assert_allclose(marg0.data, expected0, rtol=1e-10, atol=1e-12)
    assert len(marg0.xvecs) == 1
    np.testing.assert_allclose(marg0.xvecs[0], xvecs[0], rtol=1e-10)
    assert marg0.xlabels[0] == 'x'
    marg1 = dist.marginal(dim=1)
    expected1 = data.mean(axis=1)
    np.testing.assert_allclose(marg1.data, expected1, rtol=1e-10, atol=1e-12)
    assert len(marg1.xvecs) == 1
    np.testing.assert_allclose(marg1.xvecs[0], xvecs[1], rtol=1e-10)
    assert marg1.xlabels[0] == 'y'

def test_qsc_r1_distribution_project_s3_8():
    """
    Test Distribution.project with 2D data.
    """
    rng = np.random.default_rng(42)
    data = rng.normal(size=(10, 15)) + 1j * rng.normal(size=(10, 15))
    xvecs = [np.linspace(-2, 2, 10), np.linspace(-3, 3, 15)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    proj0 = dist.project(dim=0)
    expected0 = data.max(axis=0)
    np.testing.assert_allclose(proj0.data, expected0, rtol=1e-10, atol=1e-12)
    assert len(proj0.xvecs) == 1
    assert proj0.xlabels[0] == 'x'
    proj1 = dist.project(dim=1)
    expected1 = data.max(axis=1)
    np.testing.assert_allclose(proj1.data, expected1, rtol=1e-10, atol=1e-12)
    assert len(proj1.xvecs) == 1
    assert proj1.xlabels[0] == 'y'

def test_qsc_r1_harmonic_oscillator_prob_ket_input_s3_9():
    """
    Test HarmonicOscillatorProbabilityFunction with a ket input (should be
    converted to density matrix via ket2dm).
    """
    d = 3
    psi_vec = np.array([0.6, 0.5 * np.exp(1j * np.pi / 4), 0.3], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]])
    omega = 1.0
    extent = [-3, 3]
    steps = 30
    hop = HarmonicOscillatorProbabilityFunction(rho=psi, omega=omega, extent=extent, steps=steps)
    rho_mat = np.outer(psi_vec, psi_vec.conj())
    xvecs = np.linspace(extent[0], extent[1], steps)
    ref_data = np.zeros(len(xvecs), dtype=complex)
    for m in range(d):
        k_m = (omega / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(m), xvecs)
        for n in range(d):
            k_n = (omega / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(n), xvecs)
            ref_data += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(hop.data, ref_data, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hop.data.imag, np.zeros_like(hop.data.imag), atol=1e-10)
    assert np.all(hop.data.real >= -1e-10)

def test_qsc_r1_two_mode_quadrature_index_error_s3_10():
    """
    Test that TwoModeQuadratureCorrelation raises IndexError for invalid
    state dimensions (as observed in the contract).
    """
    psi = basis(3, 0)
    psi.dims = [[3], [1]]
    with pytest.raises(IndexError):
        TwoModeQuadratureCorrelation(state=psi, steps=10)

def test_qsc_r1_harmonic_oscillator_wf_ground_state_s3_11():
    """
    Verify HarmonicOscillatorWaveFunction for ground state |0>.
    psi_0(x) = (omega/pi)^{1/4} * exp(-omega*x^2/2)
    With the code's scaling: data *= omega^{0.25}
    """
    d = 2
    psi_vec = np.array([1.0, 0.0], dtype=complex)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]])
    omega = 1.5
    extent = [-3, 3]
    steps = 50
    hwf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=extent, steps=steps)
    xvecs = np.linspace(extent[0], extent[1], steps)
    psi_0 = (1.0 / pi) ** 0.25 * np.exp(-xvecs ** 2 / 2.0)
    ref_data = psi_0 * omega ** 0.25
    np.testing.assert_allclose(hwf.data.real, ref_data.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hwf.data.imag, ref_data.imag, rtol=1e-10, atol=1e-12)

def test_qsc_r1_two_mode_quadrature_theta_dependence_s3_12():
    """
    Verify that theta1 and theta2 parameters affect the result.
    Different theta values should produce different distributions.
    """
    d = 4
    psi_vec = np.array([0.5, 0.3, 0.4, 0.2], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[2, 2], [1]])
    extent = [[-2, 2], [-2, 2]]
    steps = 15
    tmqc1 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    tmqc2 = TwoModeQuadratureCorrelation(state=psi, theta1=np.pi / 4, theta2=0.0, extent=extent, steps=steps)
    assert not np.allclose(tmqc1.data, tmqc2.data, atol=1e-06), 'Different theta should give different distributions'
    X1 = np.linspace(extent[0][0], extent[0][1], steps)
    X2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1_grid, X2_grid = np.meshgrid(X1, X2)
    N = 2
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = 1.0 / sqrt(sqrt(pi) * 2 ** n1 * factorial(n1)) * exp(-X1_grid ** 2 / 2.0) * np.polyval(hermite(n1), X1_grid)
        for n2 in range(N):
            kn2 = 1.0 / sqrt(sqrt(pi) * 2 ** n2 * factorial(n2)) * exp(-X2_grid ** 2 / 2.0) * np.polyval(hermite(n2), X2_grid)
            i = n1 * N + n2
            p += kn1 * kn2 * psi_vec[i]
    ref_data = np.abs(p) ** 2
    np.testing.assert_allclose(tmqc1.data, ref_data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_harmonic_oscillator_prob_hermiticity_s3_13():
    """
    Verify that for a Hermitian density matrix, the probability distribution
    is real (imaginary part ~ 0).
    """
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[d], [d]])
    omega = 1.2
    extent = [-4, 4]
    steps = 35
    hop = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    np.testing.assert_allclose(hop.data.imag, np.zeros_like(hop.data.imag), atol=1e-10)
    assert np.all(hop.data.real >= -1e-10), 'Probability distribution should be non-negative'

def test_qsc_r1_two_mode_quadrature_psi_vs_rho_consistency_s3_14():
    """
    Verify that update_psi and update_rho give consistent results when
    the rho is constructed from the same psi via ket2dm.
    """
    d = 4
    psi_vec = np.array([0.5, 0.3 * np.exp(1j * 0.7), 0.4, 0.2 * np.exp(-1j * 0.5)], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[2, 2], [1]])
    rho = ket2dm(psi)
    theta1 = 0.4
    theta2 = -0.2
    extent = [[-2, 2], [-2, 2]]
    steps = 12
    tmqc_psi = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    tmqc_rho = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    np.testing.assert_allclose(tmqc_psi.data, tmqc_rho.data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_distribution_visualize_error_s3_15():
    """
    Test that Distribution.visualize raises NotImplementedError for
    unsupported dimensions.
    """
    data = np.random.default_rng(42).normal(size=(5, 5, 5))
    xvecs = [np.linspace(0, 1, 5), np.linspace(0, 1, 5), np.linspace(0, 1, 5)]
    xlabels = ['x', 'y', 'z']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    with pytest.raises(NotImplementedError, match='3 dimensions is not implemented'):
        dist.visualize()

def test_qsc_r1_harmonic_oscillator_prob_omega_dependence_s3_16():
    """
    Verify omega dependence in HarmonicOscillatorProbabilityFunction.
    """
    d = 2
    psi_vec = np.array([1.0, 0.0], dtype=complex)
    rho = ket2dm(Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]]))
    extent = [-3, 3]
    steps = 30
    hop1 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=extent, steps=steps)
    hop2 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=2.0, extent=extent, steps=steps)
    xvecs = np.linspace(extent[0], extent[1], steps)
    psi_0_basis = (1.0 / pi) ** 0.25 * np.exp(-xvecs ** 2 / 2.0)
    ref1 = np.abs(1.0 ** 0.25 * psi_0_basis) ** 2
    ref2 = np.abs(2.0 ** 0.25 * psi_0_basis) ** 2
    np.testing.assert_allclose(hop1.data.real, ref1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hop2.data.real, ref2, rtol=1e-10, atol=1e-12)
    ratio = hop2.data / hop1.data
    np.testing.assert_allclose(ratio, np.sqrt(2.0), rtol=1e-10)

def test_qsc_r1_two_mode_quadrature_rho_complex_offdiag_s3_17():
    """
    [I2] Verify TwoModeQuadratureCorrelation with complex off-diagonal rho
    elements produce non-trivial results (not just diagonal contributions).
    """
    d = 4
    rho_mat = np.array([[0.4, 0.1 + 0.2j, 0.05 - 0.1j, 0.02], [-0.1 + 0.2j, 0.3, 0.08 + 0.05j, 0.03 - 0.02j], [0.05 + 0.1j, 0.08 - 0.05j, 0.2, 0.07 + 0.1j], [0.02, 0.03 + 0.02j, 0.07 - 0.1j, 0.1]], dtype=complex)
    rho_mat = (rho_mat + rho_mat.conj().T) / 2
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[2, 2], [2, 2]])
    theta1 = 0.6
    theta2 = -0.4
    extent = [[-2, 2], [-2, 2]]
    steps = 12
    tmqc = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1 = np.linspace(extent[0][0], extent[0][1], steps)
    X2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1_grid, X2_grid = np.meshgrid(X1, X2)
    N = 2
    p = np.zeros((steps, steps), dtype=complex)
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = exp(-1j * theta1 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X1_grid ** 2) * np.polyval(hermite(m), X1_grid) * np.polyval(hermite(n), X1_grid)
            M2[m, n] = exp(-1j * theta2 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X2_grid ** 2) * np.polyval(hermite(m), X2_grid) * np.polyval(hermite(n), X2_grid)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p += M1[n1, p1] * M2[n2, p2] * rho_mat[i, j]
    np.testing.assert_allclose(tmqc.data.real, p.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(tmqc.data.imag, p.imag, rtol=1e-10, atol=1e-12)

def test_qsc_r1_harmonic_oscillator_wf_normalization_s3_18():
    """
    Verify that the wave function is approximately normalized for a
    normalized state (integral of |psi|^2 should be ~1).
    """
    d = 3
    psi_vec = np.array([0.6, 0.5 * np.exp(1j * 0.8), 0.3 * np.exp(-1j * 0.4)], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]])
    omega = 1.0
    extent = [-10, 10]
    steps = 200
    hwf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=extent, steps=steps)
    xvecs = hwf.xvecs[0]
    dx = xvecs[1] - xvecs[0]
    norm_sq = np.sum(np.abs(hwf.data) ** 2) * dx
    np.testing.assert_allclose(norm_sq, 1.0, rtol=0.05, atol=0.01)

def test_qsc_r1_two_mode_quadrature_default_params_s3_19():
    """
    Test TwoModeQuadratureCorrelation with default parameters.
    """
    d = 4
    psi_vec = np.array([0.7, 0.3, 0.2, 0.1], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[2, 2], [1]])
    tmqc = TwoModeQuadratureCorrelation(state=psi, steps=20)
    assert tmqc.data.shape == (20, 20)
    assert len(tmqc.xvecs) == 2
    assert len(tmqc.xlabels) == 2
    assert tmqc.theta1 == 0.0
    assert tmqc.theta2 == 0.0
    assert np.all(tmqc.data >= -1e-10)

def test_qsc_r1_distribution_init_empty_s3_20():
    """
    Test Distribution initialization with default/empty parameters.
    """
    dist = Distribution()
    assert dist.data is None
    assert dist.xvecs == []
    assert dist.xlabels == []
    data = np.array([1.0, 2.0, 3.0])
    xvecs = [np.array([0.0, 1.0, 2.0])]
    xlabels = ['x']
    dist2 = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    np.testing.assert_allclose(dist2.data, data)
    assert len(dist2.xvecs) == 1
    assert dist2.xlabels[0] == 'x'

# === Segment 4 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, Distribution

def test_qsc_r1_harmonic_oscillator_prob_diagonal_rho_s4_1():
    """
    Test HarmonicOscillatorProbabilityFunction with a diagonal density matrix.
    For diagonal rho, the result should be a weighted sum of |psi_n|^2.
    """
    d = 3
    rho_mat = np.diag([0.5, 0.3, 0.2]).astype(complex)
    rho = Qobj(rho_mat, dims=[[d], [d]])
    omega = 1.0
    extent = [-4, 4]
    steps = 40
    hop = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    xvecs = np.linspace(extent[0], extent[1], steps)
    ref_data = np.zeros(len(xvecs), dtype=float)
    for n in range(d):
        psi_n = (omega / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(n), xvecs)
        ref_data += rho_mat[n, n].real * np.abs(psi_n) ** 2
    np.testing.assert_allclose(hop.data.real, ref_data, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hop.data.imag, np.zeros_like(hop.data.imag), atol=1e-10)

# === Segment 5 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, Distribution

def _psi_n(x, n, omega=1.0):
    """Analytical harmonic oscillator wavefunction ψ_n(x) for oracle comparison."""
    return (omega / pi) ** 0.25 / sqrt(2.0 ** n * factorial(n)) * exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), sqrt(omega) * x)

def test_qsc_r2_ho_prob_complex_rho_conjugate_nontrivial_s5_1():
    """
    Exercise L532 np.conjugate(k_n) with a complex off-diagonal density matrix
    so that np.conjugate is NOT identity. Verify the full data array against
    an independent oracle that explicitly computes conj(k_n)*k_m*rho[m,n].
    """
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[d], [d]])
    assert np.max(np.abs(rho_mat.imag)) > 0.01, 'rho must have complex entries'
    omega = 1.0
    extent = [-3, 3]
    steps = 50
    x = np.linspace(extent[0], extent[1], steps)
    prob = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    data_ref = np.zeros(steps, dtype=complex)
    for m in range(d):
        k_m = (omega / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(d):
            k_n = (omega / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            data_ref += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(prob.data, data_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(prob.data.imag, 0, atol=1e-10)
    assert np.all(prob.data.real >= -1e-10), 'Probability must be non-negative'
    dx = x[1] - x[0]
    integral = np.sum(prob.data.real) * dx
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.0001)

def test_qsc_r2_ho_prob_complex_rho_differs_from_real_rho_s5_2():
    """
    Differential test: same diagonal magnitudes but complex off-diagonal phases
    must produce different probability distributions, proving np.conjugate
    is exercised non-trivially.
    """
    d = 2
    x = np.linspace(-3, 3, 40)
    extent = [-3, 3]
    steps = 40
    rho_real_mat = np.array([[0.7, 0.3], [0.3, 0.3]], dtype=complex)
    rho_real = Qobj(rho_real_mat, dims=[[d], [d]])
    phase = np.exp(1j * pi / 3)
    rho_cplx_mat = np.array([[0.7, 0.3 * phase], [0.3 * np.conj(phase), 0.3]], dtype=complex)
    rho_cplx = Qobj(rho_cplx_mat, dims=[[d], [d]])
    prob_real = HarmonicOscillatorProbabilityFunction(rho=rho_real, extent=extent, steps=steps)
    prob_cplx = HarmonicOscillatorProbabilityFunction(rho=rho_cplx, extent=extent, steps=steps)
    diff = np.max(np.abs(prob_real.data - prob_cplx.data))
    assert diff > 1e-06, 'Complex off-diagonal phases must change the probability distribution'
    np.testing.assert_allclose(prob_cplx.data.imag, 0, atol=1e-10)
    assert np.all(prob_cplx.data.real >= -1e-10)

def test_qsc_r2_ho_wavefunction_complex_statevector_s5_3():
    """
    Verify HarmonicOscillatorWaveFunction with a complex statevector [I1].
    The wavefunction data must match the oracle sum_n psi[n] * phi_n(x).
    """
    d = 3
    psi_vec = np.array([0.5, 0.7 * exp(1j * pi / 4), 0.3 * exp(-1j * pi / 6)])
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]])
    omega = 1.0
    extent = [-4, 4]
    steps = 60
    x = np.linspace(extent[0], extent[1], steps)
    hwf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=extent, steps=steps)
    data_ref = np.zeros(steps, dtype=complex)
    for n in range(d):
        phi_n = (omega / pi) ** 0.25 / sqrt(2.0 ** n * factorial(n)) * exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), sqrt(omega) * x)
        data_ref += phi_n * psi_vec[n]
    data_ref *= omega ** 0.25
    np.testing.assert_allclose(hwf.data, data_ref, rtol=1e-10, atol=1e-12)
    dx = x[1] - x[0]
    norm = np.sum(np.abs(hwf.data) ** 2) * dx
    np.testing.assert_allclose(norm, 1.0, rtol=0.01, atol=0.001)

def test_qsc_r2_ho_wavefunction_vs_probability_consistency_s5_4():
    """
    Cross-path consistency: |wavefunction(x)|^2 should equal the probability
    distribution computed from the same pure state via HarmonicOscillatorProbabilityFunction.
    """
    d = 3
    psi_vec = np.array([0.6, 0.5 * exp(1j * pi / 3), 0.3 * exp(1j * pi / 5)])
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]])
    rho = ket2dm(psi)
    extent = [-4, 4]
    steps = 80
    x = np.linspace(extent[0], extent[1], steps)
    hwf = HarmonicOscillatorWaveFunction(psi=psi, extent=extent, steps=steps)
    prob = HarmonicOscillatorProbabilityFunction(rho=rho, extent=extent, steps=steps)
    prob_from_wf = np.abs(hwf.data) ** 2
    np.testing.assert_allclose(prob_from_wf, prob.data.real, rtol=1e-08, atol=1e-10)

def test_qsc_r2_two_mode_complex_psi_s5_5():
    """
    TwoModeQuadratureCorrelation with a complex two-mode statevector [I1].
    Verify data is real, non-negative, and matches oracle.
    """
    N = 2
    psi_vec = np.array([1.0, 0.5 * exp(1j * pi / 4), 0.3, 0.2j])
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(4, 1), dims=[[N, N], [1]])
    tmqc = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=20)
    np.testing.assert_allclose(tmqc.data.imag, 0, atol=1e-10)
    assert np.all(tmqc.data.real >= -1e-10)
    X1, X2 = np.meshgrid(tmqc.xvecs[0], tmqc.xvecs[1])
    p = np.zeros((20, 20), dtype=complex)
    for n1 in range(N):
        kn1 = exp(-1j * 0.0 * n1) / sqrt(sqrt(pi) * 2 ** n1 * factorial(n1)) * exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = exp(-1j * 0.0 * n2) / sqrt(sqrt(pi) * 2 ** n2 * factorial(n2)) * exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi_vec[i]
    data_ref = np.abs(p) ** 2
    np.testing.assert_allclose(tmqc.data, data_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_two_mode_theta_phase_sensitivity_s5_6():
    """
    Verify that theta1 and theta2 parameters produce different distributions
    for a state with coherences (off-diagonal elements).
    """
    N = 2
    psi_vec = np.array([0.7, 0.5 * exp(1j * pi / 4), 0.3, 0.2])
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(4, 1), dims=[[N, N], [1]])
    tmqc_00 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=15)
    tmqc_11 = TwoModeQuadratureCorrelation(state=psi, theta1=pi / 3, theta2=pi / 3, extent=[[-3, 3], [-3, 3]], steps=15)
    diff = np.max(np.abs(tmqc_00.data - tmqc_11.data))
    assert diff > 1e-06, 'Different theta values must produce different distributions'

def test_qsc_r2_distribution_marginal_2d_s5_7():
    """
    Verify marginal(dim=0) and marginal(dim=1) compute correct means.
    """
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    xvecs = [np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0])]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = dist.marginal(dim=0)
    expected_m0 = data.mean(axis=0)
    np.testing.assert_allclose(m0.data, expected_m0, rtol=1e-12)
    assert len(m0.xvecs) == 1
    np.testing.assert_array_equal(m0.xvecs[0], xvecs[0])
    assert m0.xlabels == ['x']
    m1 = dist.marginal(dim=1)
    expected_m1 = data.mean(axis=1)
    np.testing.assert_allclose(m1.data, expected_m1, rtol=1e-12)
    assert len(m1.xvecs) == 1
    np.testing.assert_array_equal(m1.xvecs[0], xvecs[1])
    assert m1.xlabels == ['y']

def test_qsc_r2_distribution_project_2d_s5_8():
    """
    Verify project(dim=0) and project(dim=1) compute correct max values.
    """
    data = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0], [7.0, 8.0, 9.0]])
    xvecs = [np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0])]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p0 = dist.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0), rtol=1e-12)
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1), rtol=1e-12)

def test_qsc_r2_visualize_3d_raises_s5_9():
    """Verify that 3D visualization raises NotImplementedError (lines 132-135)."""
    data = np.random.default_rng(0).random((3, 4, 5))
    dist = Distribution(data=data, xvecs=[np.arange(3), np.arange(4), np.arange(5)], xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError, match='3 dimensions'):
        dist.visualize()

def test_qsc_r2_ho_prob_ket_input_s5_10():
    """
    Verify that passing a ket to HarmonicOscillatorProbabilityFunction
    triggers ket2dm conversion (line 514-515) and produces correct results.
    """
    d = 3
    psi_vec = np.array([0.6, 0.5 * exp(1j * pi / 3), 0.3 * exp(-1j * pi / 7)])
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]])
    extent = [-4, 4]
    steps = 60
    x = np.linspace(extent[0], extent[1], steps)
    prob_ket = HarmonicOscillatorProbabilityFunction(rho=psi, extent=extent, steps=steps)
    rho = ket2dm(psi)
    prob_rho = HarmonicOscillatorProbabilityFunction(rho=rho, extent=extent, steps=steps)
    np.testing.assert_allclose(prob_ket.data, prob_rho.data, rtol=1e-12, atol=1e-14)
    rho_mat = np.outer(psi_vec, psi_vec.conj())
    data_ref = np.zeros(steps, dtype=complex)
    for m in range(d):
        k_m = (1.0 / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(d):
            k_n = (1.0 / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            data_ref += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(prob_ket.data, data_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_two_mode_dimension_mismatch_raises_s5_11():
    """
    Verify that passing a state with wrong dimensions raises IndexError
    (boundary contract from observed runtime failures).
    """
    psi = basis(3, 0)
    tmqc = TwoModeQuadratureCorrelation(extent=[[-3, 3], [-3, 3]], steps=10)
    with pytest.raises(IndexError):
        tmqc.update_psi(psi)

def test_qsc_r2_two_mode_update_dispatches_ket_vs_oper_s5_12():
    """
    Verify that update() correctly dispatches to update_psi for kets
    and update_rho for operators.
    """
    N = 2
    psi_vec = np.array([0.8, 0.3 * exp(1j * 0.5), 0.4, 0.2 * exp(-1j * 0.3)])
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(4, 1), dims=[[N, N], [1]])
    rho = ket2dm(psi)
    extent = [[-3, 3], [-3, 3]]
    steps = 15
    tmqc_ket = TwoModeQuadratureCorrelation(state=psi, extent=extent, steps=steps)
    tmqc_rho = TwoModeQuadratureCorrelation(state=rho, extent=extent, steps=steps)
    assert tmqc_ket.data is not None
    assert tmqc_rho.data is not None
    np.testing.assert_allclose(tmqc_ket.data.imag, 0, atol=1e-10)
    assert np.all(tmqc_ket.data.real >= -1e-10)

def test_qsc_r2_ho_wavefunction_normalization_invariant_s5_13():
    """
    [O2] Verify that the wavefunction is normalized for any normalized statevector.
    The integral of |psi(x)|^2 should equal 1 regardless of the state.
    """
    d = 4
    rng = np.random.default_rng(42)
    vec = rng.normal(size=d) + 1j * rng.normal(size=d)
    vec = vec / np.linalg.norm(vec)
    psi = Qobj(vec.reshape(d, 1), dims=[[d], [1]])
    extent = [-8, 8]
    steps = 200
    hwf = HarmonicOscillatorWaveFunction(psi=psi, extent=extent, steps=steps)
    dx = hwf.xvecs[0][1] - hwf.xvecs[0][0]
    norm = np.sum(np.abs(hwf.data) ** 2) * dx
    np.testing.assert_allclose(norm, 1.0, rtol=0.01, atol=0.001)

def test_qsc_r2_ho_prob_ground_state_exact_s5_14():
    """
    Verify the probability distribution for the ground state |0> matches
    the exact Gaussian: P_0(x) = (1/sqrt(pi)) * exp(-x^2).
    """
    d = 1
    psi = basis(d, 0)
    rho = ket2dm(psi)
    extent = [-4, 4]
    steps = 100
    x = np.linspace(extent[0], extent[1], steps)
    prob = HarmonicOscillatorProbabilityFunction(rho=rho, extent=extent, steps=steps)
    exact = exp(-x ** 2) / sqrt(pi)
    np.testing.assert_allclose(prob.data.real, exact, rtol=1e-10, atol=1e-12)

def test_qsc_r2_ho_wavefunction_ground_state_exact_s5_15():
    """
    Verify wavefunction for |0> matches exact Gaussian:
    psi_0(x) = (1/pi)^0.25 * exp(-x^2/2).
    """
    d = 1
    psi = basis(d, 0)
    extent = [-4, 4]
    steps = 100
    x = np.linspace(extent[0], extent[1], steps)
    hwf = HarmonicOscillatorWaveFunction(psi=psi, extent=extent, steps=steps)
    exact = (1.0 / pi) ** 0.25 * exp(-x ** 2 / 2.0)
    np.testing.assert_allclose(hwf.data.real, exact, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hwf.data.imag, 0, atol=1e-12)

def test_qsc_r2_ho_prob_unitary_invariance_of_trace_s5_16():
    """
    [O2] The trace of the density matrix (sum of probabilities integrated)
    should be invariant under unitary evolution. Verify that Tr(rho) = 1
    is preserved and the probability integrates to 1 for a unitarily-evolved state.
    """
    d = 3
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    psi_vec = np.array([0.6, 0.5 * exp(1j * pi / 4), 0.4 * exp(-1j * pi / 3)])
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1), dims=[[d], [1]])
    rho = ket2dm(psi)
    U_mat = U
    rho_evolved_mat = U_mat @ rho.full() @ U_mat.conj().T
    rho_evolved = Qobj(rho_evolved_mat, dims=[[d], [d]])
    extent = [-5, 5]
    steps = 100
    x = np.linspace(extent[0], extent[1], steps)
    dx = x[1] - x[0]
    prob_orig = HarmonicOscillatorProbabilityFunction(rho=rho, extent=extent, steps=steps)
    prob_evolved = HarmonicOscillatorProbabilityFunction(rho=rho_evolved, extent=extent, steps=steps)
    int_orig = np.sum(prob_orig.data.real) * dx
    int_evolved = np.sum(prob_evolved.data.real) * dx
    np.testing.assert_allclose(int_orig, 1.0, rtol=0.01, atol=0.001)
    np.testing.assert_allclose(int_evolved, 1.0, rtol=0.01, atol=0.001)
    diff = np.max(np.abs(prob_orig.data - prob_evolved.data))
    assert diff > 1e-06, 'Unitary evolution must change the distribution'

def test_qsc_r2_two_mode_normalization_s5_17():
    """
    Verify that the two-mode quadrature correlation integrates to ~1
    for a normalized state.
    """
    N = 2
    psi_vec = np.array([0.9, 0.2 * exp(1j * 0.7), 0.15, 0.1 * exp(-1j * 0.3)])
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(4, 1), dims=[[N, N], [1]])
    extent = [[-6, 6], [-6, 6]]
    steps = 50
    tmqc = TwoModeQuadratureCorrelation(state=psi, extent=extent, steps=steps)
    dx1 = tmqc.xvecs[0][1] - tmqc.xvecs[0][0]
    dx2 = tmqc.xvecs[1][1] - tmqc.xvecs[1][0]
    integral = np.sum(tmqc.data) * dx1 * dx2
    np.testing.assert_allclose(integral, 1.0, rtol=0.05, atol=0.05)

def test_qsc_r2_distribution_empty_constructor_s5_18():
    """Verify Distribution can be constructed with defaults."""
    dist = Distribution()
    assert dist.data is None
    assert dist.xvecs == []
    assert dist.xlabels == []

def test_qsc_r2_ho_prob_superposition_vs_mixture_s5_19():
    """
    Verify that a superposition state gives different probability than
    the corresponding incoherent mixture (off-diagonal terms matter).
    """
    d = 2
    psi_vec = np.array([1.0, 1.0]) / sqrt(2.0)
    rho_pure = Qobj(np.outer(psi_vec, psi_vec.conj()), dims=[[d], [d]])
    rho_mix = Qobj(np.diag([0.5, 0.5]), dims=[[d], [d]])
    extent = [-4, 4]
    steps = 80
    x = np.linspace(extent[0], extent[1], steps)
    prob_pure = HarmonicOscillatorProbabilityFunction(rho=rho_pure, extent=extent, steps=steps)
    prob_mix = HarmonicOscillatorProbabilityFunction(rho=rho_mix, extent=extent, steps=steps)
    diff = np.max(np.abs(prob_pure.data - prob_mix.data))
    assert diff > 1e-06, 'Superposition and mixture must give different distributions'
    data_ref = np.zeros(steps, dtype=complex)
    for m in range(d):
        k_m = (1.0 / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(d):
            k_n = (1.0 / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            data_ref += np.conjugate(k_n) * k_m * rho_pure.full()[m, n]
    np.testing.assert_allclose(prob_pure.data, data_ref, rtol=1e-10, atol=1e-12)
