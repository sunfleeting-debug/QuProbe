# === Segment 0 ===
import numpy as np
import pytest
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def test_distribution_init_defaults_s0_1():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_init_with_data_s0_2():
    data = np.arange(6, dtype=float).reshape(2, 3)
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
    xlabels = ['a', 'b']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert np.array_equal(d.data, data)
    assert len(d.xvecs) == 2
    assert d.xlabels == ['a', 'b']

def test_distribution_visualize_3d_raises_s0_3():
    d = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.arange(2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_two_mode_quadrature_init_defaults_s0_4():
    t = TwoModeQuadratureCorrelation()
    assert t.theta1 == 0.0
    assert t.theta2 == 0.0
    assert len(t.xvecs) == 2
    assert t.xvecs[0].shape == (250,)
    assert t.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']

def test_two_mode_quadrature_psi_normalization_s0_5():
    psi = tensor(basis(3, 0), basis(3, 0))
    t = TwoModeQuadratureCorrelation(state=psi, extent=[[-4, 4], [-4, 4]], steps=60)
    assert t.data.shape == (60, 60)
    assert np.all(t.data >= -1e-12)
    dx = t.xvecs[0][1] - t.xvecs[0][0]
    dy = t.xvecs[1][1] - t.xvecs[1][0]
    integral = np.sum(t.data) * dx * dy
    assert abs(integral - 1.0) < 0.01

def test_two_mode_quadrature_psi_theta_shift_s0_6():
    psi = tensor(basis(3, 1), basis(3, 0))
    t0 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=[[-4, 4], [-4, 4]], steps=50)
    t1 = TwoModeQuadratureCorrelation(state=psi, theta1=np.pi / 2, theta2=0.0, extent=[[-4, 4], [-4, 4]], steps=50)
    m0 = t0.data.mean(axis=0)
    m1 = t1.data.mean(axis=0)
    assert np.allclose(m0, m1, atol=1e-08)

def test_two_mode_quadrature_rho_matches_psi_s0_7():
    psi = tensor(basis(3, 0), basis(3, 1))
    rho = psi * psi.dag()
    t_psi = TwoModeQuadratureCorrelation(state=psi, extent=[[-4, 4], [-4, 4]], steps=40)
    t_rho = TwoModeQuadratureCorrelation(state=rho, extent=[[-4, 4], [-4, 4]], steps=40)
    assert np.allclose(t_psi.data, t_rho.data, atol=1e-08)

def test_two_mode_quadrature_update_switches_s0_8():
    psi = tensor(basis(3, 0), basis(3, 0))
    t = TwoModeQuadratureCorrelation(extent=[[-3, 3], [-3, 3]], steps=30)
    t.update(psi)
    d_psi = t.data.copy()
    rho = psi * psi.dag()
    t.update(rho)
    assert np.allclose(t.data, d_psi, atol=1e-08)

def test_ho_wavefunction_init_defaults_s0_9():
    w = HarmonicOscillatorWaveFunction()
    assert w.omega == 1.0
    assert len(w.xvecs) == 1
    assert w.xvecs[0].shape == (250,)
    assert w.xlabels == ['$x$']

def test_ho_wavefunction_ground_state_s0_10():
    psi = basis(4, 0)
    w = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=200)
    x = w.xvecs[0]
    expected = (1.0 / np.pi) ** 0.25 * np.exp(-x ** 2 / 2.0)
    assert np.allclose(w.data.real, expected, atol=1e-08)
    assert np.allclose(w.data.imag, 0.0, atol=1e-12)

def test_ho_wavefunction_normalization_s0_11():
    psi = basis(4, 1)
    w = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-8, 8], steps=400)
    dx = w.xvecs[0][1] - w.xvecs[0][0]
    norm = np.sum(np.abs(w.data) ** 2) * dx
    assert abs(norm - 1.0) < 0.001

def test_ho_wavefunction_superposition_s0_12():
    psi = (basis(4, 0) + basis(4, 1)).unit()
    w = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-6, 6], steps=300)
    dx = w.xvecs[0][1] - w.xvecs[0][0]
    norm = np.sum(np.abs(w.data) ** 2) * dx
    assert abs(norm - 1.0) < 0.001
    assert w.data.dtype == complex

def test_ho_wavefunction_omega_scaling_s0_13():
    psi = basis(4, 0)
    w1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=100)
    w4 = HarmonicOscillatorWaveFunction(psi=psi, omega=4.0, extent=[-5, 5], steps=100)
    ratio = w4.data / w1.data
    mask = np.abs(w1.data) > 1e-10
    assert np.allclose(ratio[mask].real, 4.0 ** 0.25, atol=1e-08)

def test_ho_prob_init_defaults_s0_14():
    p = HarmonicOscillatorProbabilityFunction()
    assert p.omega == 1.0
    assert len(p.xvecs) == 1
    assert p.xvecs[0].shape == (250,)
    assert p.xlabels == ['$x$']

def test_ho_prob_ground_state_s0_15():
    rho = fock(4, 0) * fock(4, 0).dag()
    p = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=200)
    x = p.xvecs[0]
    expected = (1.0 / np.pi) ** 0.5 * np.exp(-x ** 2)
    assert np.allclose(p.data.real, expected, atol=1e-08)

def test_ho_prob_normalization_s0_16():
    rho = fock(4, 2) * fock(4, 2).dag()
    p = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-8, 8], steps=400)
    dx = p.xvecs[0][1] - p.xvecs[0][0]
    norm = np.sum(p.data.real) * dx
    assert abs(norm - 1.0) < 0.001

def test_ho_prob_thermal_state_s0_17():
    rho_th = thermal_dm(4, 1.0)
    p_th = HarmonicOscillatorProbabilityFunction(rho=rho_th, omega=1.0, extent=[-6, 6], steps=200)
    rho_0 = fock(4, 0) * fock(4, 0).dag()
    p_0 = HarmonicOscillatorProbabilityFunction(rho=rho_0, omega=1.0, extent=[-6, 6], steps=200)
    x = p_th.xvecs[0]
    var_th = np.sum(x ** 2 * p_th.data.real) * (x[1] - x[0])
    var_0 = np.sum(x ** 2 * p_0.data.real) * (x[1] - x[0])
    assert var_th > var_0

def test_ho_prob_coherent_state_s0_18():
    alpha = 1.0
    psi = coherent(6, alpha)
    p = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-6, 6], steps=300)
    x = p.xvecs[0]
    mean_x = np.sum(x * p.data.real) * (x[1] - x[0])
    assert abs(mean_x - np.sqrt(2) * alpha) < 0.1

# === Segment 1 ===
import numpy as np
import pytest
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def test_distribution_marginal_exact_values_s1_1():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(-1, 1, 3), np.linspace(-2, 2, 4)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = d.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0))
    assert m0.data.shape == (4,)
    assert len(m0.xvecs) == 1
    np.testing.assert_allclose(m0.xvecs[0], xvecs[0])
    assert m0.xlabels == [xlabels[0]]
    m1 = d.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1))
    assert m1.data.shape == (3,)
    np.testing.assert_allclose(m1.xvecs[0], xvecs[1])
    assert m1.xlabels == [xlabels[1]]

def test_distribution_project_exact_values_s1_2():
    data = np.array([[1.0, 5.0, 2.0], [7.0, 3.0, 4.0]])
    xvecs = [np.array([0.0, 1.0]), np.array([10.0, 20.0, 30.0])]
    xlabels = ['a', 'b']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p0 = d.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0))
    np.testing.assert_array_equal(p0.data, [7.0, 5.0, 4.0])
    np.testing.assert_allclose(p0.xvecs[0], xvecs[0])
    assert p0.xlabels == ['a']
    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1))
    np.testing.assert_array_equal(p1.data, [5.0, 7.0])
    np.testing.assert_allclose(p1.xvecs[0], xvecs[1])
    assert p1.xlabels == ['b']

def test_distribution_visualize_3d_raises_s1_3():
    x = np.linspace(-1, 1, 4)
    y = np.linspace(-1, 1, 4)
    z = np.linspace(-1, 1, 4)
    data = np.zeros((4, 4, 4))
    d = Distribution(data=data, xvecs=[x, y, z], xlabels=['x', 'y', 'z'])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_two_mode_quadrature_correlation_update_psi_s1_4():
    psi = tensor(basis(3, 0), basis(3, 0))
    corr = TwoModeQuadratureCorrelation(state=psi, steps=12)
    assert corr.data is not None
    assert corr.data.shape == (12, 12)
    assert np.all(np.isfinite(corr.data))
    assert np.all(corr.data >= -1e-12)
    psi2 = tensor(basis(3, 1), basis(3, 1))
    corr.update_psi(psi2)
    assert corr.data.shape == (12, 12)
    assert np.all(np.isfinite(corr.data))

def test_two_mode_quadrature_correlation_update_rho_s1_5():
    rho = tensor(fock(3, 0), fock(3, 0)).proj()
    corr = TwoModeQuadratureCorrelation(state=rho, steps=10)
    assert corr.data.shape == (10, 10)
    assert np.all(np.isfinite(corr.data))
    rho2 = tensor(fock(3, 1), fock(3, 1)).proj()
    corr.update_rho(rho2)
    assert corr.data.shape == (10, 10)
    assert np.all(np.isfinite(corr.data))

def test_two_mode_quadrature_correlation_update_dispatch_s1_6():
    psi = tensor(basis(3, 0), basis(3, 0))
    corr = TwoModeQuadratureCorrelation(state=psi, steps=8)
    corr.update(tensor(basis(3, 1), basis(3, 0)))
    assert corr.data.shape == (8, 8)
    corr.update(tensor(fock(3, 0), fock(3, 1)).proj())
    assert corr.data.shape == (8, 8)
    assert np.all(np.isfinite(corr.data))

def test_harmonic_oscillator_wave_function_update_s1_7():
    psi = basis(4, 0)
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=12)
    assert wf.data is not None
    assert wf.data.shape == (12,)
    assert np.all(np.isfinite(wf.data))
    wf.update(basis(4, 1))
    assert wf.data.shape == (12,)
    assert np.all(np.isfinite(wf.data))

def test_harmonic_oscillator_probability_function_update_s1_8():
    rho = fock(4, 0).proj()
    pf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-3, 3], steps=12)
    assert pf.data is not None
    assert pf.data.shape == (12,)
    assert np.all(np.isfinite(pf.data))
    assert np.all(pf.data >= -1e-12)
    pf.update(fock(4, 1).proj())
    assert pf.data.shape == (12,)
    assert np.all(np.isfinite(pf.data))
    assert np.all(pf.data >= -1e-12)

# === Segment 2 ===
import numpy as np
import pytest
from scipy.special import hermite, factorial
from qutip import Qobj, basis, fock, ket2dm, tensor, sigmax, sigmay, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _two_mode_ket(N=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[N, N], [1, 1]])

def _two_mode_rho(N=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[N, N], [N, N]])

def _ho_basis_func(n, x, omega=1.0):
    """Reference harmonic oscillator eigenfunction (omega scaling)."""
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), np.sqrt(omega) * x)

def test_qsc_r1_two_mode_update_psi_nonzero_phase_s2_1():
    """L328: exp(-1j*theta2*n2) must produce a nonzero imaginary phase."""
    N = 3
    theta1 = 0.37
    theta2 = 0.73
    psi = _two_mode_ket(N=N, seed=5)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    p = np.zeros((steps, steps), dtype=complex)
    psi_np = psi.full()
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi_np[i, 0]
    ref = np.abs(p) ** 2
    np.testing.assert_allclose(dist.data, ref, rtol=1e-06, atol=1e-07)
    dist_zero = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=0.0, extent=extent, steps=steps)
    assert np.max(np.abs(dist.data - dist_zero.data)) > 0.0001

def test_qsc_r1_update_psi_exact_matrix_s2_2():
    """Exact quantitative assertion on update_psi output (not just shape)."""
    N = 2
    theta1 = 0.41
    theta2 = 1.13
    psi = _two_mode_ket(N=N, seed=3)
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    dist = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    dist.update_psi(psi)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    p = np.zeros((steps, steps), dtype=complex)
    psi_np = psi.full()
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            p += kn1 * kn2 * psi_np[n1 * N + n2, 0]
    np.testing.assert_allclose(dist.data, np.abs(p) ** 2, rtol=1e-06, atol=1e-07)
    assert np.all(dist.data >= -1e-12)
    assert np.max(dist.data) > 0

def test_qsc_r1_update_rho_exact_matrix_s2_3():
    """Exact quantitative assertion on update_rho output (not just shape)."""
    N = 2
    theta1 = 0.41
    theta2 = 1.13
    rho = _two_mode_rho(N=N, seed=13)
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    dist = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    dist.update_rho(rho)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    p = np.zeros((steps, steps), dtype=complex)
    rho_np = rho.full()
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p += M1[n1, p1] * M2[n2, p2] * rho_np[i, j]
    np.testing.assert_allclose(dist.data, p, rtol=1e-06, atol=1e-07)

def test_qsc_r1_update_psi_vs_rho_consistency_s2_4():
    """update_psi(psi) and update_rho(ket2dm(psi)) must agree exactly."""
    N = 2
    theta1 = 0.37
    theta2 = 0.73
    psi = _two_mode_ket(N=N, seed=21)
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    d_psi = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    d_psi.update_psi(psi)
    d_rho = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    d_rho.update_rho(ket2dm(psi))
    np.testing.assert_allclose(d_psi.data, d_rho.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_distribution_marginal_and_project_s2_5():
    """marginal/project must reduce along the requested axis with exact values."""
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.array([0.0, 1.0, 2.0]), np.array([10.0, 20.0, 30.0, 40.0])]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = dist.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0))
    assert len(m0.xvecs) == 1
    np.testing.assert_allclose(m0.xvecs[0], xvecs[0])
    assert m0.xlabels == [xlabels[0]]
    m1 = dist.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1))
    np.testing.assert_allclose(m1.xvecs[0], xvecs[1])
    p0 = dist.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0))
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1))

def test_qsc_r1_distribution_visualize_3d_raises_s2_6():
    """3D distribution visualization must raise NotImplementedError."""
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.arange(2), np.arange(2), np.arange(2)], xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

def test_qsc_r1_ho_wavefunction_complex_ket_s2_7():
    """Wavefunction must match first-principles complex superposition."""
    d = 3
    psi = _complex_ket(d=d, seed=17)
    omega = 1.3
    extent = [-2.0, 2.0]
    steps = 9
    dist = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=extent, steps=steps)
    x = dist.xvecs[0]
    ref = np.zeros(len(x), dtype=complex)
    psi_np = psi.full()
    for n in range(d):
        norm = 1.0 / np.sqrt(np.sqrt(np.pi) * 2 ** n * factorial(n))
        ref += norm * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x) * psi_np[n, 0]
    ref *= omega ** 0.25
    np.testing.assert_allclose(dist.data, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(dist.data.imag)) > 0.0001

def test_qsc_r1_ho_probability_omega_scaling_s2_8():
    """Probability distribution must scale with omega."""
    rho = ket2dm(fock(1))
    d1 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-3.0, 3.0], steps=9)
    d2 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=2.0, extent=[-3.0, 3.0], steps=9)
    assert np.max(np.abs(d1.data - d2.data)) > 0.001
    assert np.all(d1.data.real >= -1e-12)
    assert np.all(d2.data.real >= -1e-12)

def test_qsc_r1_two_mode_update_dispatch_ket_and_rho_s2_9():
    """update() must dispatch to update_psi for kets and update_rho for ops."""
    N = 2
    theta1 = 0.37
    theta2 = 0.73
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    psi = _two_mode_ket(N=N, seed=31)
    rho = ket2dm(psi)
    d_ket = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    d_ket.update(psi)
    d_rho = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    d_rho.update(rho)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_mode_theta_phase_sensitivity_s2_10():
    """Changing theta1/theta2 must change the distribution for complex states."""
    N = 2
    psi = _two_mode_ket(N=N, seed=41)
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    d_a = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    d_b = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    assert np.max(np.abs(d_a.data - d_b.data)) > 0.0001

# === Segment 3 ===
import numpy as np
import pytest
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz, ket2dm
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def _complex_mixed_rho(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_ket_s3(d=3, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _make_2d_distribution():
    x = np.linspace(-2.0, 2.0, 9)
    y = np.linspace(-2.0, 2.0, 9)
    X, Y = np.meshgrid(x, y)
    data = np.exp(-(X ** 2 + Y ** 2)) * np.cos(X) + 0.1j * np.sin(Y)
    return Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])

def test_qsc_r2_aic_conjugate_phase_sensitive_offdiagonal_s3_1():
    """
    Isolate the conjugate effect with a pure 2-level superposition whose
    off-diagonal rho[0,1] has a nontrivial phase.  The probability function
    must be invariant under the global phase of the ket, but the
    cross-term depends on conj(k_n) * k_m * rho[m,n] with the correct
    orientation.
    """
    psi = Qobj(np.array([[1.0], [np.exp(1j * np.pi / 3)]]) / np.sqrt(2.0), dims=[[2], [1]])
    rho = ket2dm(psi)
    rho_np = rho.full()
    assert abs(rho_np[0, 1].imag) > 0.001
    omega = 1.0
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-3, 3], steps=9)
    x = dist.xvecs[0]
    from scipy.special import hermite, factorial

    def k_func(n, xv):
        return (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-xv ** 2 / 2.0) * np.polyval(hermite(n), xv)
    k0 = k_func(0, x)
    k1 = k_func(1, x)
    ref = np.conjugate(k0) * k0 * rho_np[0, 0] + np.conjugate(k1) * k1 * rho_np[1, 1] + np.conjugate(k1) * k0 * rho_np[0, 1] + np.conjugate(k0) * k1 * rho_np[1, 0]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-10, atol=1e-12)
    psi2 = Qobj(np.exp(1j * 0.9) * np.array([[1.0], [np.exp(1j * np.pi / 3)]]) / np.sqrt(2.0), dims=[[2], [1]])
    dist2 = HarmonicOscillatorProbabilityFunction(rho=ket2dm(psi2), omega=omega, extent=[-3, 3], steps=9)
    np.testing.assert_allclose(dist2.data, dist.data, rtol=1e-10, atol=1e-12)

def test_qsc_r2_probability_function_accepts_ket_and_matches_rho_s3_2():
    """update() converts a ket to a density matrix; results must agree."""
    psi = _complex_ket_s3(d=3, seed=11)
    rho = ket2dm(psi)
    d_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.3, extent=[-3, 3], steps=9)
    d_rho = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.3, extent=[-3, 3], steps=9)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-10, atol=1e-12)

def test_qsc_r2_visualize_unsupported_dimension_raises_s3_3():
    """n == 0 or n >= 3 must raise NotImplementedError."""
    dist0 = Distribution(data=np.zeros((2, 2)), xvecs=[], xlabels=[])
    with pytest.raises(NotImplementedError):
        dist0.visualize()
    x = np.linspace(-1, 1, 3)
    dist3 = Distribution(data=np.zeros((3, 3, 3)), xvecs=[x, x, x], xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist3.visualize()

def test_qsc_r2_two_mode_quadrature_psi_vs_rho_consistency_s3_4():
    """
    update_psi and update_rho must agree for a pure state, and the
    distribution must be real, non-negative, and normalized.
    """
    d = 2
    rng = np.random.default_rng(5)
    v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(d * d, 1), dims=[[d, d], [1]])
    rho = ket2dm(psi)
    extent = [[-3, 3], [-3, 3]]
    steps = 9
    theta1, theta2 = (0.37, 0.73)
    d_psi = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    d_rho = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    np.testing.assert_allclose(d_psi.data, d_rho.data, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(d_psi.data.imag, 0.0, atol=1e-10)
    assert np.all(d_psi.data.real >= -1e-10)
    x1 = d_psi.xvecs[0]
    x2 = d_psi.xvecs[1]
    integral = np.trapezoid(np.trapezoid(d_psi.data.real, x2, axis=1), x1)
    np.testing.assert_allclose(integral, 1.0, rtol=0.05, atol=0.05)

def test_qsc_r2_two_mode_quadrature_theta_phase_effect_s3_5():
    """
    Changing theta1 must change the distribution for a state with
    coherences between different n1 levels (non-degenerate input).
    """
    d = 2
    v = np.zeros(d * d, dtype=complex)
    v[0] = 1.0 / np.sqrt(2.0)
    v[d] = np.exp(1j * np.pi / 3) / np.sqrt(2.0)
    psi = Qobj(v.reshape(d * d, 1), dims=[[d, d], [1]])
    extent = [[-3, 3], [-3, 3]]
    steps = 9
    d0 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    d1 = TwoModeQuadratureCorrelation(state=psi, theta1=0.6, theta2=0.0, extent=extent, steps=steps)
    assert np.max(np.abs(d0.data - d1.data)) > 0.0001

def test_qsc_r2_two_mode_quadrature_update_dispatch_s3_6():
    """update() dispatches ket -> update_psi and oper -> update_rho."""
    d = 2
    rng = np.random.default_rng(9)
    v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(d * d, 1), dims=[[d, d], [1]])
    rho = ket2dm(psi)
    extent = [[-2, 2], [-2, 2]]
    steps = 7
    dist = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.4, extent=extent, steps=steps)
    dist.update(psi)
    data_psi = dist.data.copy()
    dist.update(rho)
    data_rho = dist.data.copy()
    np.testing.assert_allclose(data_psi, data_rho, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wavefunction_matches_probability_function_s3_7():
    """
    |wavefunction|^2 must equal the probability function for the same
    state (differential cross-path check, O4).
    """
    psi = _complex_ket_s3(d=3, seed=13)
    omega = 1.4
    extent = [-3, 3]
    steps = 11
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=extent, steps=steps)
    pf = HarmonicOscillatorProbabilityFunction(rho=psi, omega=omega, extent=extent, steps=steps)
    np.testing.assert_allclose(np.abs(wf.data) ** 2, pf.data.real, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wavefunction_omega_scaling_s3_8():
    """
    The wavefunction scales as omega^(1/4) (documented in update()).
    """
    psi = _complex_ket_s3(d=2, seed=17)
    extent = [-3, 3]
    steps = 9
    wf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=extent, steps=steps)
    wf2 = HarmonicOscillatorWaveFunction(psi=psi, omega=16.0, extent=extent, steps=steps)
    np.testing.assert_allclose(wf2.data, 2.0 * wf1.data, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wavefunction_global_phase_invariance_s3_9():
    """Global phase of the ket must not change |psi(x)|^2."""
    psi = _complex_ket_s3(d=3, seed=19)
    psi_phased = Qobj(np.exp(1j * 1.1) * psi.full(), dims=psi.dims)
    wf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=9)
    wf2 = HarmonicOscillatorWaveFunction(psi=psi_phased, omega=1.0, extent=[-3, 3], steps=9)
    np.testing.assert_allclose(np.abs(wf1.data) ** 2, np.abs(wf2.data) ** 2, rtol=1e-10, atol=1e-12)
