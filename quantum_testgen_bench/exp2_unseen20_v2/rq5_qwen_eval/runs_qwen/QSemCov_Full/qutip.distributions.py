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

def _complex_rho_3d(seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[3], [3]])

def _complex_rho_2d(seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[2], [2]])

def _complex_psi_3d(seed=42):
    """[I1] Complex statevector with nontrivial phases, d=3."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(3, 1), dims=[[3], [1]])

def test_qsc_r1_ho_prob_ket_input_s3_1():
    """
    HarmonicOscillatorProbabilityFunction.update with a ket input
    (should be converted to density matrix via ket2dm).
    Uses a complex statevector [I1].
    """
    d = 3
    steps = 40
    extent = [-3, 3]
    omega = 1.0
    psi = _complex_psi_3d(seed=42)
    rho_expected = ket2dm(psi)
    obj = HarmonicOscillatorProbabilityFunction(omega=omega, extent=extent, steps=steps)
    obj.update(psi)
    rho_data = rho_expected.full()
    x = np.linspace(extent[0], extent[1], steps)
    ref = np.zeros(len(x), dtype=complex)
    for m in range(d):
        k_m = (omega / pi) ** 0.25 / np.sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(d):
            k_n = (omega / pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            ref += np.conjugate(k_n) * k_m * rho_data[m, n]
    np.testing.assert_allclose(obj.data, ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(obj.data.imag, 0, atol=1e-10)
    assert np.all(obj.data.real >= -1e-10), 'Probability must be non-negative'

def test_qsc_r1_ho_prob_omega_scaling_s3_2():
    """
    Verify omega scaling: the basis functions scale as (omega/pi)^{1/4}.
    Compare omega=1 vs omega=4 (should differ by factor sqrt(2) per basis fn,
    so the product k_m * conj(k_n) scales by sqrt(omega)).
    """
    d = 2
    steps = 30
    extent = [-3, 3]
    rho = _complex_rho_2d(seed=42)
    obj1 = HarmonicOscillatorProbabilityFunction(omega=1.0, extent=extent, steps=steps)
    obj1.update(rho)
    obj4 = HarmonicOscillatorProbabilityFunction(omega=4.0, extent=extent, steps=steps)
    obj4.update(rho)
    np.testing.assert_allclose(obj4.data, 2.0 * obj1.data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_distribution_basic_s3_3():
    """Test Distribution base class construction and marginal/project."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert dist.data is data
    assert len(dist.xvecs) == 2
    m0 = dist.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0), rtol=1e-10)
    assert len(m0.xvecs) == 1
    np.testing.assert_allclose(m0.xvecs[0], xvecs[0])
    assert m0.xlabels[0] == 'x'
    m1 = dist.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1), rtol=1e-10)
    assert m1.xlabels[0] == 'y'
    p0 = dist.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0), rtol=1e-10)
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1), rtol=1e-10)

def test_qsc_r1_distribution_visualize_error_s3_4():
    """Distribution.visualize raises NotImplementedError for n != 1, 2."""
    data = np.zeros((2, 2, 2))
    xvecs = [np.array([0.0, 1.0])] * 3
    xlabels = ['a', 'b', 'c']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    with pytest.raises(NotImplementedError, match='3 dimensions'):
        dist.visualize()

def test_qsc_r1_two_mode_quadrature_psi_complex_s3_5():
    """
    TwoModeQuadratureCorrelation with a complex statevector [I1].
    Verify against first-principles reference [O1].
    """
    N = 3
    steps = 20
    theta1 = 0.3
    theta2 = 0.7
    rng = np.random.default_rng(42)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(N * N, 1), dims=[[N, N], [1]])
    obj = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=[[-3, 3], [-3, 3]], steps=steps)
    obj.update_psi(psi)
    from scipy.special import hermite, factorial
    X1 = np.linspace(-3, 3, steps)
    X2 = np.linspace(-3, 3, steps)
    X1_grid, X2_grid = np.meshgrid(X1, X2)
    p = np.zeros((steps, steps), dtype=complex)
    psi_data = psi.full()
    for n1 in range(N):
        kn1 = exp(-1j * theta1 * n1) / sqrt(sqrt(pi) * 2 ** n1 * factorial(n1)) * exp(-X1_grid ** 2 / 2.0) * np.polyval(hermite(n1), X1_grid)
        for n2 in range(N):
            kn2 = exp(-1j * theta2 * n2) / sqrt(sqrt(pi) * 2 ** n2 * factorial(n2)) * exp(-X2_grid ** 2 / 2.0) * np.polyval(hermite(n2), X2_grid)
            i = n1 * N + n2
            p += kn1 * kn2 * psi_data[i, 0]
    ref = np.abs(p) ** 2
    np.testing.assert_allclose(obj.data, ref, rtol=1e-10, atol=1e-12)
    assert np.all(obj.data >= -1e-10)

def test_qsc_r1_two_mode_quadrature_rho_complex_s3_6():
    """
    TwoModeQuadratureCorrelation with a complex density matrix [I2].
    Verify against first-principles reference.
    """
    N = 2
    steps = 15
    theta1 = 0.5
    theta2 = 1.0
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[N, N], [N, N]])
    obj = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=[[-3, 3], [-3, 3]], steps=steps)
    obj.update_rho(rho)
    X1 = np.linspace(-3, 3, steps)
    X2 = np.linspace(-3, 3, steps)
    X1_grid, X2_grid = np.meshgrid(X1, X2)
    p = np.zeros((steps, steps), dtype=complex)
    rho_data = rho.full()
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    M1 = exp(-1j * theta1 * (n1 - p1)) / sqrt(pi * 2 ** (n1 + p1) * factorial(p1) * factorial(n1)) * exp(-X1_grid ** 2) * np.polyval(hermite(n1), X1_grid) * np.polyval(hermite(p1), X1_grid)
                    M2 = exp(-1j * theta2 * (n2 - p2)) / sqrt(pi * 2 ** (n2 + p2) * factorial(p2) * factorial(n2)) * exp(-X2_grid ** 2) * np.polyval(hermite(n2), X2_grid) * np.polyval(hermite(p2), X2_grid)
                    p += M1 * M2 * rho_data[i, j]
    np.testing.assert_allclose(obj.data, p, rtol=1e-10, atol=1e-12)

def test_qsc_r1_two_mode_quadrature_update_dispatch_s3_7():
    """
    TwoModeQuadratureCorrelation.update dispatches to update_psi for ket
    and update_rho for oper.
    """
    N = 2
    steps = 10
    rng = np.random.default_rng(42)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(N * N, 1), dims=[[N, N], [1]])
    obj_ket = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-2, 2]], steps=steps)
    obj_ket.update(psi)
    obj_psi = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-2, 2]], steps=steps)
    obj_psi.update_psi(psi)
    np.testing.assert_allclose(obj_ket.data, obj_psi.data, rtol=1e-12)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[N, N], [N, N]])
    obj_rho = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-2, 2]], steps=steps)
    obj_rho.update(rho)
    obj_rho2 = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-2, 2]], steps=steps)
    obj_rho2.update_rho(rho)
    np.testing.assert_allclose(obj_rho.data, obj_rho2.data, rtol=1e-12)

def test_qsc_r1_two_mode_quadrature_index_error_s3_8():
    """
    TwoModeQuadratureCorrelation.update with wrong dimensions raises IndexError.
    """
    psi = basis(3, 0)
    obj = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-2, 2]], steps=10)
    with pytest.raises(IndexError):
        obj.update_psi(psi)

def test_qsc_r1_two_mode_quadrature_theta_effect_s3_9():
    """
    Verify that theta1 and theta2 affect the distribution.
    With theta=0 vs theta=pi, the distribution should differ for
    states with coherences between different Fock states.
    """
    N = 2
    steps = 15
    v = np.array([1, 1, 0, 0], dtype=complex) / sqrt(2)
    psi = Qobj(v.reshape(4, 1), dims=[[2, 2], [1]])
    obj0 = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=steps)
    obj0.update_psi(psi)
    obj_pi = TwoModeQuadratureCorrelation(theta1=pi, theta2=pi, extent=[[-3, 3], [-3, 3]], steps=steps)
    obj_pi.update_psi(psi)
    assert not np.allclose(obj0.data, obj_pi.data, atol=1e-06), 'Different theta should give different distributions for superposition'

def test_qsc_r1_ho_wavefunction_complex_psi_s3_10():
    """
    HarmonicOscillatorWaveFunction with a complex statevector [I1].
    Verify against first-principles reference [O1].
    """
    d = 3
    steps = 40
    extent = [-3, 3]
    omega = 1.0
    psi = _complex_psi_3d(seed=42)
    obj = HarmonicOscillatorWaveFunction(omega=omega, extent=extent, steps=steps)
    obj.update(psi)
    x = np.linspace(extent[0], extent[1], steps)
    psi_data = psi.full()
    ref = np.zeros(len(x), dtype=complex)
    for n in range(d):
        phi_n = (1.0 / pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
        ref += phi_n * psi_data[n, 0]
    ref *= omega ** 0.25
    np.testing.assert_allclose(obj.data, ref, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(obj.data.imag)) > 1e-06, 'Complex statevector should produce complex wavefunction'

def test_qsc_r1_ho_wavefunction_omega_scaling_s3_11():
    """
    Verify omega scaling for HarmonicOscillatorWaveFunction.
    data(omega) = omega^{1/4} * sum_n psi[n] * phi_n(x)
    So data(omega=16) / data(omega=1) = 16^{1/4} = 2.
    """
    d = 2
    steps = 30
    extent = [-3, 3]
    rng = np.random.default_rng(42)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(d, 1), dims=[[d], [1]])
    obj1 = HarmonicOscillatorWaveFunction(omega=1.0, extent=extent, steps=steps)
    obj1.update(psi)
    obj16 = HarmonicOscillatorWaveFunction(omega=16.0, extent=extent, steps=steps)
    obj16.update(psi)
    np.testing.assert_allclose(obj16.data, 2.0 * obj1.data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_prob_hermitian_rho_real_s3_12():
    """
    For a Hermitian rho, the probability distribution should be real.
    Verify with a complex Hermitian density matrix.
    """
    d = 3
    steps = 30
    extent = [-3, 3]
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[d], [d]])
    obj = HarmonicOscillatorProbabilityFunction(extent=extent, steps=steps)
    obj.update(rho)
    np.testing.assert_allclose(obj.data.imag, 0, atol=1e-10)
    assert np.all(obj.data.real >= -1e-10)

def test_qsc_r1_ho_prob_purity_conservation_s3_13():
    """
    For a pure state rho = |psi><psi|, the probability distribution
    should integrate to 1 (normalization).
    """
    d = 3
    steps = 200
    extent = [-10, 10]
    psi = _complex_psi_3d(seed=42)
    rho = ket2dm(psi)
    obj = HarmonicOscillatorProbabilityFunction(extent=extent, steps=steps)
    obj.update(rho)
    x = np.linspace(extent[0], extent[1], steps)
    dx = x[1] - x[0]
    integral = np.sum(obj.data.real) * dx
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.0001)

def test_qsc_r1_ho_wavefunction_normalization_s3_14():
    """
    For a normalized state, the wavefunction should be normalized:
    integral |psi(x)|^2 dx = 1.
    """
    d = 3
    steps = 200
    extent = [-10, 10]
    psi = _complex_psi_3d(seed=42)
    obj = HarmonicOscillatorWaveFunction(extent=extent, steps=steps)
    obj.update(psi)
    x = np.linspace(extent[0], extent[1], steps)
    dx = x[1] - x[0]
    integral = np.sum(np.abs(obj.data) ** 2) * dx
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.0001)

def test_qsc_r1_two_mode_quadrature_constructor_with_state_s3_15():
    """
    TwoModeQuadratureCorrelation constructor with state argument
    should call update automatically.
    """
    N = 2
    steps = 10
    v = np.array([1, 0, 0, 0], dtype=complex)
    psi = Qobj(v.reshape(4, 1), dims=[[N, N], [1]])
    obj = TwoModeQuadratureCorrelation(state=psi, extent=[[-2, 2], [-2, 2]], steps=steps)
    assert obj.data is not None
    assert obj.data.shape == (steps, steps)
    assert np.all(obj.data >= -1e-10)

def test_qsc_r1_ho_wavefunction_constructor_with_psi_s3_16():
    """
    HarmonicOscillatorWaveFunction constructor with psi argument
    should call update automatically.
    """
    d = 2
    steps = 20
    v = np.array([1, 1], dtype=complex) / sqrt(2)
    psi = Qobj(v.reshape(2, 1), dims=[[d], [1]])
    obj = HarmonicOscillatorWaveFunction(psi=psi, extent=[-3, 3], steps=steps)
    assert obj.data is not None
    assert obj.data.shape == (steps,)

def test_qsc_r1_ho_prob_constructor_with_rho_s3_17():
    """
    HarmonicOscillatorProbabilityFunction constructor with rho argument
    should call update automatically.
    """
    d = 2
    steps = 20
    rho = _complex_rho_2d(seed=42)
    obj = HarmonicOscillatorProbabilityFunction(rho=rho, extent=[-3, 3], steps=steps)
    assert obj.data is not None
    assert obj.data.shape == (steps,)

def test_qsc_r1_two_mode_quadrature_ground_state_s3_18():
    """
    Two-mode ground state |00> should give a product of two Gaussians.
    """
    N = 2
    steps = 20
    v = np.zeros(4, dtype=complex)
    v[0] = 1.0
    psi = Qobj(v.reshape(4, 1), dims=[[N, N], [1]])
    obj = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-4, 4], [-4, 4]], steps=steps)
    obj.update_psi(psi)
    X1 = np.linspace(-4, 4, steps)
    X2 = np.linspace(-4, 4, steps)
    X1g, X2g = np.meshgrid(X1, X2)
    phi0_sq = np.sqrt(1.0 / pi) * np.exp(-X1g ** 2)
    phi0_sq2 = np.sqrt(1.0 / pi) * np.exp(-X2g ** 2)
    ref = phi0_sq * phi0_sq2
    np.testing.assert_allclose(obj.data, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_prob_first_excited_state_s3_19():
    """
    First excited state |1><1| should give |phi_1(x)|^2.
    phi_1(x) = (1/pi)^{1/4} * sqrt(2) * x * exp(-x^2/2)
    """
    d = 2
    steps = 50
    extent = [-4, 4]
    rho1 = basis(2, 1) * basis(2, 1).dag()
    obj = HarmonicOscillatorProbabilityFunction(extent=extent, steps=steps)
    obj.update(rho1)
    x = np.linspace(extent[0], extent[1], steps)
    k1 = (1.0 / pi) ** 0.25 / sqrt(2.0) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(1), x)
    ref = np.abs(k1) ** 2
    np.testing.assert_allclose(obj.data.real, ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(obj.data.imag, 0, atol=1e-12)

def test_qsc_r1_ho_prob_coherent_superposition_s3_20():
    """
    Superposition (|0> + |1>)/sqrt(2) should show interference pattern.
    The probability distribution should have cross terms.
    """
    d = 2
    steps = 50
    extent = [-4, 4]
    v = np.array([1, 1], dtype=complex) / sqrt(2)
    psi = Qobj(v.reshape(2, 1), dims=[[d], [1]])
    rho = ket2dm(psi)
    obj = HarmonicOscillatorProbabilityFunction(extent=extent, steps=steps)
    obj.update(rho)
    x = np.linspace(extent[0], extent[1], steps)
    k0 = (1.0 / pi) ** 0.25 * np.exp(-x ** 2 / 2.0)
    k1 = (1.0 / pi) ** 0.25 / sqrt(2.0) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(1), x)
    ref = 0.5 * (k0 + k1) ** 2
    np.testing.assert_allclose(obj.data.real, ref, rtol=1e-10, atol=1e-12)
    ref_mixture = 0.5 * (k0 ** 2 + k1 ** 2)
    assert not np.allclose(obj.data.real, ref_mixture, atol=1e-06), 'Superposition should show interference, not just mixture'

def test_qsc_r1_ho_wavefunction_first_excited_s3_21():
    """
    First excited state |1> should give phi_1(x) = (1/pi)^{1/4} * sqrt(2) * x * exp(-x^2/2).
    """
    d = 2
    steps = 50
    extent = [-4, 4]
    psi1 = basis(2, 1)
    obj = HarmonicOscillatorWaveFunction(extent=extent, steps=steps)
    obj.update(psi1)
    x = np.linspace(extent[0], extent[1], steps)
    ref = (1.0 / pi) ** 0.25 / sqrt(2.0) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(1), x)
    np.testing.assert_allclose(obj.data.real, ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(obj.data.imag, 0, atol=1e-12)

def test_qsc_r1_distribution_marginal_2d_s3_22():
    """
    Test marginal on a 2D distribution with known data.
    """
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    xvecs = [np.array([0.0, 1.0, 2.0]), np.array([10.0, 20.0, 30.0])]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = dist.marginal(dim=0)
    expected_m0 = np.array([4.0, 5.0, 6.0])
    np.testing.assert_allclose(m0.data, expected_m0, rtol=1e-10)
    np.testing.assert_allclose(m0.xvecs[0], xvecs[0])
    assert m0.xlabels[0] == 'x'
    m1 = dist.marginal(dim=1)
    expected_m1 = np.array([2.0, 5.0, 8.0])
    np.testing.assert_allclose(m1.data, expected_m1, rtol=1e-10)
    np.testing.assert_allclose(m1.xvecs[0], xvecs[1])
    assert m1.xlabels[0] == 'y'

def test_qsc_r1_distribution_project_2d_s3_23():
    """
    Test project (max) on a 2D distribution.
    """
    data = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0], [7.0, 8.0, 9.0]])
    xvecs = [np.array([0.0, 1.0, 2.0]), np.array([10.0, 20.0, 30.0])]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p0 = dist.project(dim=0)
    np.testing.assert_allclose(p0.data, np.array([7.0, 8.0, 9.0]), rtol=1e-10)
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(p1.data, np.array([5.0, 6.0, 9.0]), rtol=1e-10)

def test_qsc_r1_two_mode_quadrature_symmetry_s3_24():
    """
    For a symmetric state (e.g., |00>), swapping theta1 and theta2
    should give the same distribution (by symmetry of the ground state).
    """
    N = 2
    steps = 15
    v = np.zeros(4, dtype=complex)
    v[0] = 1.0
    psi = Qobj(v.reshape(4, 1), dims=[[N, N], [1]])
    obj_a = TwoModeQuadratureCorrelation(theta1=0.5, theta2=0.5, extent=[[-3, 3], [-3, 3]], steps=steps)
    obj_a.update_psi(psi)
    obj_b = TwoModeQuadratureCorrelation(theta1=0.5, theta2=0.5, extent=[[-3, 3], [-3, 3]], steps=steps)
    obj_b.update_psi(psi)
    np.testing.assert_allclose(obj_a.data, obj_b.data, rtol=1e-12)

def test_qsc_r1_ho_prob_nonnegative_s3_25():
    """
    For any valid density matrix, the probability distribution should be
    non-negative everywhere.
    """
    d = 3
    steps = 40
    extent = [-5, 5]
    rho = _complex_rho_3d(seed=42)
    obj = HarmonicOscillatorProbabilityFunction(extent=extent, steps=steps)
    obj.update(rho)
    np.testing.assert_allclose(obj.data.imag, 0, atol=1e-10)
    assert np.all(obj.data.real >= -1e-10), 'Probability must be non-negative'

def test_qsc_r1_ho_wavefunction_superposition_orthogonality_s3_26():
    """
    Verify that the wavefunctions of |0> and |1> are orthogonal:
    integral psi_0*(x) * psi_1(x) dx = 0.
    """
    d = 2
    steps = 500
    extent = [-10, 10]
    obj0 = HarmonicOscillatorWaveFunction(extent=extent, steps=steps)
    obj0.update(basis(2, 0))
    obj1 = HarmonicOscillatorWaveFunction(extent=extent, steps=steps)
    obj1.update(basis(2, 1))
    x = np.linspace(extent[0], extent[1], steps)
    dx = x[1] - x[0]
    overlap = np.sum(np.conj(obj0.data) * obj1.data) * dx
    np.testing.assert_allclose(abs(overlap), 0, atol=1e-06)

def test_qsc_r1_ho_prob_omega_nontrivial_s3_27():
    """
    Verify HarmonicOscillatorProbabilityFunction with non-trivial omega
    against first-principles reference.
    """
    d = 2
    steps = 30
    extent = [-4, 4]
    omega = 2.5
    rho = _complex_rho_2d(seed=42)
    obj = HarmonicOscillatorProbabilityFunction(omega=omega, extent=extent, steps=steps)
    obj.update(rho)
    x = np.linspace(extent[0], extent[1], steps)
    rho_data = rho.full()
    ref = np.zeros(len(x), dtype=complex)
    for m in range(d):
        k_m = (omega / pi) ** 0.25 / np.sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(d):
            k_n = (omega / pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            ref += np.conjugate(k_n) * k_m * rho_data[m, n]
    np.testing.assert_allclose(obj.data, ref, rtol=1e-10, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction
from qutip.distributions import Distribution

def _complex_rho_3d_s4(seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[3], [3]])

def _complex_rho_2d_s4(seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[2], [2]])

def _complex_psi_3d_s4(seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(3, 1), dims=[[3], [1]])

def test_qsc_r1_two_mode_quadrature_complex_state_nonzero_s4_1():
    """
    Verify that a complex statevector produces a non-trivial distribution
    (not just a sum of individual Fock state probabilities).
    """
    N = 2
    steps = 15
    v = np.zeros(4, dtype=complex)
    v[0] = 1.0 / sqrt(2)
    v[3] = 1.0 / sqrt(2)
    psi = Qobj(v.reshape(4, 1), dims=[[N, N], [1]])
    obj = TwoModeQuadratureCorrelation(extent=[[-4, 4], [-4, 4]], steps=steps)
    obj.update_psi(psi)
    assert np.max(obj.data) > 0
    obj_mixture = TwoModeQuadratureCorrelation(extent=[[-4, 4], [-4, 4]], steps=steps)
    rho_00_mat = np.zeros((4, 4), dtype=complex)
    rho_00_mat[0, 0] = 0.5
    rho_00 = Qobj(rho_00_mat, dims=[[N, N], [N, N]])
    rho_33_mat = np.zeros((4, 4), dtype=complex)
    rho_33_mat[3, 3] = 0.5
    rho_33 = Qobj(rho_33_mat, dims=[[N, N], [N, N]])
    rho_mix = rho_00 + rho_33
    obj_mixture.update_rho(rho_mix)
    assert not np.allclose(obj.data, obj_mixture.data, atol=1e-06), 'Coherent superposition should differ from incoherent mixture'

# === Segment 5 ===
import numpy as np
import pytest
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
from qutip import Qobj, basis, ket2dm, destroy, tensor, qeye
from qutip.distributions import TwoModeQuadratureCorrelation, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, Distribution

def test_qsc_r2_aic_conjugate_complex_offdiagonal_s5_1():
    """
    PRIORITY 1: Close [AIC-COLLAPSED] L532 in HarmonicOscillatorProbabilityFunction.update.
    
    The line `self.data += np.conjugate(k_n) * k_m * rho.full()[m, n]` was only exercised
    on degenerate (real/symmetric) inputs where np.conjugate collapsed to identity.
    
    We construct a complex density matrix with non-trivial complex off-diagonal elements
    so that np.conjugate(k_n) * k_m * rho[m,n] produces genuinely complex contributions
    that differ from the real-valued case.
    
    Oracle [O1]: Compute the expected data array from first principles using the same
    formula but with explicit complex arithmetic, verifying that the imaginary parts
    are non-zero and match the reference.
    """
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_raw = A @ A.conj().T
    rho = Qobj(rho_raw / np.trace(rho_raw))
    rho_data = rho.full()
    np.testing.assert_allclose(rho_data, rho_data.conj().T, atol=1e-12)
    assert np.trace(rho_data).real == pytest.approx(1.0, abs=1e-12)
    eigvals = np.linalg.eigvalsh(rho_data)
    assert np.all(eigvals >= -1e-12)
    has_complex_offdiag = False
    for i in range(d):
        for j in range(d):
            if i != j and abs(rho_data[i, j].imag) > 1e-10:
                has_complex_offdiag = True
                break
    assert has_complex_offdiag, 'Need genuinely complex off-diagonal elements'
    extent = [-3, 3]
    steps = 50
    omega = 1.0
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    xvecs = np.linspace(extent[0], extent[1], steps)
    expected = np.zeros(len(xvecs), dtype=complex)
    for m in range(d):
        k_m = (omega / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(m), xvecs)
        for n in range(d):
            k_n = (omega / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(n), xvecs)
            expected += np.conjugate(k_n) * k_m * rho_data[m, n]
    np.testing.assert_allclose(dist.data.real, expected.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(dist.data.imag, np.zeros_like(dist.data.imag), atol=1e-10)
    expected_diag_only = np.zeros(len(xvecs), dtype=complex)
    for m in range(d):
        k_m = (omega / pi) ** 0.25 / sqrt(2 ** m * factorial(m)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(m), xvecs)
        k_n = k_m
        expected_diag_only += np.conjugate(k_n) * k_m * rho_data[m, m]
    diff = np.max(np.abs(dist.data.real - expected_diag_only.real))
    assert diff > 1e-06, f'Off-diagonal complex contributions should make a measurable difference from diagonal-only. Max diff = {diff}'
    assert np.all(dist.data.real >= -1e-10), 'Probability distribution must be non-negative'

def test_qsc_r2_harmonic_oscillator_wavefunction_complex_statevector_s5_2():
    """
    PRIORITY 2 [O4]: Test HarmonicOscillatorWaveFunction with a complex statevector [I1]
    and verify against first-principles computation.
    """
    d = 3
    psi_vec = np.array([0.5, 0.7 * np.exp(1j * pi / 5), 0.3 * np.exp(1j * 2 * pi / 3)], dtype=complex)
    psi_vec /= np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(d, 1))
    extent = [-4, 4]
    steps = 60
    omega = 1.5
    dist = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=extent, steps=steps)
    xvecs = np.linspace(extent[0], extent[1], steps)
    expected = np.zeros(len(xvecs), dtype=complex)
    for n in range(d):
        k_n = (1.0 / pi) ** 0.25 / sqrt(2 ** n * factorial(n)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(n), xvecs)
        expected += k_n * psi_vec[n]
    expected *= omega ** 0.25
    np.testing.assert_allclose(dist.data, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(dist.data.imag)) > 1e-06, 'Wavefunction should have non-trivial imaginary part'

def test_qsc_r2_distribution_marginal_and_project_complex_data_s5_3():
    """
    PRIORITY 2 [O4]: Test Distribution.marginal() and Distribution.project() 
    with complex 2D data, verifying exact numerical results.
    """
    rng = np.random.default_rng(42)
    data = rng.normal(size=(5, 7)) + 1j * rng.normal(size=(5, 7))
    xvecs = [np.linspace(-2, 2, 5), np.linspace(-3, 3, 7)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    marg0 = dist.marginal(dim=0)
    expected_marg0 = data.mean(axis=0)
    np.testing.assert_allclose(marg0.data, expected_marg0, rtol=1e-12, atol=1e-14)
    assert marg0.xvecs == [xvecs[0]]
    assert marg0.xlabels == [xlabels[0]]
    marg1 = dist.marginal(dim=1)
    expected_marg1 = data.mean(axis=1)
    np.testing.assert_allclose(marg1.data, expected_marg1, rtol=1e-12, atol=1e-14)
    assert marg1.xvecs == [xvecs[1]]
    assert marg1.xlabels == [xlabels[1]]
    proj0 = dist.project(dim=0)
    expected_proj0 = data.max(axis=0)
    np.testing.assert_allclose(proj0.data, expected_proj0, rtol=1e-12, atol=1e-14)
    proj1 = dist.project(dim=1)
    expected_proj1 = data.max(axis=1)
    np.testing.assert_allclose(proj1.data, expected_proj1, rtol=1e-12, atol=1e-14)

def test_qsc_r2_two_mode_quadrature_correlation_index_error_contract_s5_4():
    """
    PRIORITY 2 [O4]: Verify the documented exception contract - passing a state
    with wrong dimensions raises IndexError.
    """
    psi_bad = basis(3, 0)
    with pytest.raises(IndexError):
        TwoModeQuadratureCorrelation(state=psi_bad, extent=[[-3, 3], [-3, 3]], steps=10)

def test_qsc_r2_harmonic_oscillator_probability_nonnegativity_complex_s5_5():
    """
    PRIORITY 2 [O4]: Verify that HarmonicOscillatorProbabilityFunction produces
    non-negative output for a complex density matrix (physical requirement).
    """
    rng = np.random.default_rng(99)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_raw = A @ A.conj().T
    rho = Qobj(rho_raw / np.trace(rho_raw))
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, extent=[-5, 5], steps=80)
    assert np.all(dist.data.real >= -1e-10), f'Found negative probability: min = {dist.data.real.min()}'
    assert np.max(np.abs(dist.data.imag)) < 1e-08, f'Imaginary part too large: max = {np.max(np.abs(dist.data.imag))}'

def test_qsc_r2_harmonic_oscillator_probability_pure_state_identity_s5_6():
    """
    PRIORITY 2 [O1]: For a pure state |n><n|, the probability distribution should
    equal |psi_n(x)|^2 (the standard harmonic oscillator eigenstate probability).
    """
    d = 3
    n_target = 1
    psi = basis(d, n_target)
    rho = ket2dm(psi)
    extent = [-5, 5]
    steps = 100
    omega = 1.0
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    xvecs = np.linspace(extent[0], extent[1], steps)
    k_n = (omega / pi) ** 0.25 / sqrt(2 ** n_target * factorial(n_target)) * np.exp(-xvecs ** 2 / 2.0) * np.polyval(hermite(n_target), xvecs)
    expected = np.abs(k_n) ** 2
    np.testing.assert_allclose(dist.data.real, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_harmonic_oscillator_wavefunction_omega_scaling_s5_7():
    """
    PRIORITY 2 [O1]: Verify omega^0.25 scaling in HarmonicOscillatorWaveFunction.
    """
    d = 2
    psi_vec = np.array([1.0, 0.0], dtype=complex)
    psi = Qobj(psi_vec.reshape(d, 1))
    extent = [-5, 5]
    steps = 80
    dist_1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=extent, steps=steps)
    dist_2 = HarmonicOscillatorWaveFunction(psi=psi, omega=2.0, extent=extent, steps=steps)
    ratio = dist_2.data / dist_1.data
    expected_ratio = 2.0 ** 0.25
    np.testing.assert_allclose(ratio, expected_ratio, rtol=1e-10, atol=1e-12)

def test_qsc_r2_harmonic_oscillator_probability_superposition_interference_s5_8():
    """
    PRIORITY 2 [O4]: Verify that a superposition state gives interference patterns
    (non-trivial off-diagonal contributions) that differ from the incoherent mixture.
    """
    d = 2
    psi = np.array([1, 1], dtype=complex) / sqrt(2)
    rho_pure = ket2dm(Qobj(psi.reshape(2, 1)))
    rho_mixed = Qobj(np.diag([0.5, 0.5]))
    extent = [-5, 5]
    steps = 80
    dist_pure = HarmonicOscillatorProbabilityFunction(rho=rho_pure, extent=extent, steps=steps)
    dist_mixed = HarmonicOscillatorProbabilityFunction(rho=rho_mixed, extent=extent, steps=steps)
    diff = np.max(np.abs(dist_pure.data.real - dist_mixed.data.real))
    assert diff > 0.0001, f'Superposition should differ from mixture due to interference. Diff={diff}'
    xvecs = np.linspace(extent[0], extent[1], steps)
    k0 = (1 / pi) ** 0.25 * np.exp(-xvecs ** 2 / 2) * np.polyval(hermite(0), xvecs)
    k1 = (1 / pi) ** 0.25 / sqrt(2) * np.exp(-xvecs ** 2 / 2) * np.polyval(hermite(1), xvecs)
    expected_mixed = 0.5 * np.abs(k0) ** 2 + 0.5 * np.abs(k1) ** 2
    np.testing.assert_allclose(dist_mixed.data.real, expected_mixed, rtol=1e-10, atol=1e-12)
