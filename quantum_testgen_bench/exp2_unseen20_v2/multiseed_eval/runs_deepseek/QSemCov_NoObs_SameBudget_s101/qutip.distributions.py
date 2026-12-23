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
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def _complex_ket(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _two_mode_ket(N=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(N * N, 1), dims=[[N, N], [1, 1]])

def _two_mode_rho(N=3, seed=42):
    rng = np.random.default_rng(seed)
    d = N * N
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[N, N], [N, N]])

def _ho_wavefunction_ref(n, x, omega=1.0):
    """Reference harmonic oscillator wavefunction (n-th Fock state)."""
    xi = np.sqrt(omega) * x
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.polyval(hermite(n), xi) * np.exp(-omega * x ** 2 / 2.0)

def test_qsc_noobs_r1_distribution_init_and_attributes_s2_1():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(-1, 1, 4)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    np.testing.assert_allclose(dist.data, data)
    assert len(dist.xvecs) == 2
    np.testing.assert_allclose(dist.xvecs[0], xvecs[0])
    np.testing.assert_allclose(dist.xvecs[1], xvecs[1])
    assert dist.xlabels == ['x', 'y']

def test_qsc_noobs_r1_distribution_marginal_exact_values_s2_2():
    data = np.array([[1.0, 2.0, 4.0], [3.0, 6.0, 8.0], [5.0, 10.0, 12.0]])
    xvecs = [np.array([0.0, 1.0, 2.0]), np.array([-1.0, 0.0, 1.0])]
    xlabels = ['a', 'b']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = dist.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0))
    np.testing.assert_allclose(m0.xvecs[0], xvecs[0])
    assert m0.xlabels == ['a']
    m1 = dist.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1))
    np.testing.assert_allclose(m1.xvecs[0], xvecs[1])
    assert m1.xlabels == ['b']

def test_qsc_noobs_r1_distribution_project_exact_values_s2_3():
    data = np.array([[1.0, 5.0, 2.0], [7.0, 3.0, 4.0], [0.0, 9.0, 6.0]])
    xvecs = [np.array([0.0, 1.0, 2.0]), np.array([-1.0, 0.0, 1.0])]
    xlabels = ['a', 'b']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p0 = dist.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0))
    np.testing.assert_allclose(p0.xvecs[0], xvecs[0])
    assert p0.xlabels == ['a']
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1))
    np.testing.assert_allclose(p1.xvecs[0], xvecs[1])
    assert p1.xlabels == ['b']

def test_qsc_noobs_r1_distribution_visualize_3d_not_implemented_s2_4():
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError, match='3 dimensions'):
        dist.visualize()

def test_qsc_noobs_r1_two_mode_quadrature_ket_matches_reference_s2_5():
    N = 3
    psi = _two_mode_ket(N=N, seed=7)
    theta1, theta2 = (0.37, 0.73)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 9
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    p_ref = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            idx = n1 * N + n2
            p_ref += kn1 * kn2 * psi.full()[idx, 0]
    np.testing.assert_allclose(dist.data, np.abs(p_ref) ** 2, rtol=1e-06, atol=1e-07)
    assert np.all(dist.data.real >= -1e-12)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-12)

def test_qsc_noobs_r1_two_mode_quadrature_rho_matches_reference_s2_6():
    N = 3
    rho = _two_mode_rho(N=N, seed=11)
    theta1, theta2 = (0.37, 0.73)
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    p_ref = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p_ref += M1[n1, p1] * M2[n2, p2] * rho.full()[i, j]
    np.testing.assert_allclose(dist.data, p_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_two_mode_quadrature_update_dispatch_s2_7():
    N = 2
    psi = _two_mode_ket(N=N, seed=3)
    rho = _two_mode_rho(N=N, seed=4)
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    d_psi = TwoModeQuadratureCorrelation(state=psi, theta1=0.2, theta2=0.5, extent=extent, steps=steps)
    d_rho = TwoModeQuadratureCorrelation(state=rho, theta1=0.2, theta2=0.5, extent=extent, steps=steps)
    d_psi2 = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.5, extent=extent, steps=steps)
    d_psi2.update(psi)
    np.testing.assert_allclose(d_psi2.data, d_psi.data, rtol=1e-06, atol=1e-07)
    d_rho2 = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.5, extent=extent, steps=steps)
    d_rho2.update(rho)
    np.testing.assert_allclose(d_rho2.data, d_rho.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_two_mode_quadrature_theta_phase_sensitivity_s2_8():
    """Changing theta must change the distribution for a phase-rich state."""
    N = 2
    psi = _two_mode_ket(N=N, seed=5)
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    d0 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    d1 = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    assert not np.allclose(d0.data, d1.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ho_wavefunction_update_and_omega_scaling_s2_9():
    extent = [-2.0, 2.0]
    steps = 7
    psi = fock(1)
    wf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=extent, steps=steps)
    wf2 = HarmonicOscillatorWaveFunction(omega=4.0, extent=extent, steps=steps)
    wf2.update(psi)
    np.testing.assert_allclose(wf2.data, np.sqrt(2.0) * wf1.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ho_probability_mixed_state_matches_reference_s2_10():
    omega = 1.0
    extent = [-2.5, 2.5]
    steps = 9
    rho = _complex_rho(d=3, seed=13)
    pf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    x = np.linspace(extent[0], extent[1], steps)
    ref = np.zeros(steps, dtype=complex)
    for m in range(3):
        km = _ho_wavefunction_ref(m, x, omega=omega)
        for n in range(3):
            kn = _ho_wavefunction_ref(n, x, omega=omega)
            ref += np.conjugate(kn) * km * rho.full()[m, n]
    np.testing.assert_allclose(pf.data, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pf.data.imag, 0.0, atol=1e-10)
    assert np.all(pf.data.real >= -1e-10)

def test_qsc_noobs_r1_ho_probability_update_dispatch_s2_11():
    omega = 1.4
    extent = [-2.0, 2.0]
    steps = 7
    rho = _complex_rho(d=2, seed=17)
    pf1 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    pf2 = HarmonicOscillatorProbabilityFunction(omega=omega, extent=extent, steps=steps)
    pf2.update(rho)
    np.testing.assert_allclose(pf2.data, pf1.data, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
requires_mpl = pytest.mark.skipif(not HAS_MPL, reason='matplotlib not installed')

def _make_2d_distribution(n=12, seed=42):
    """Build a generic 2D Distribution with complex data and distinct xvecs."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-2.0, 2.0, n)
    y = np.linspace(-1.5, 1.5, n)
    data = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return Distribution(data=data, xvecs=[x, y], xlabels=['$x$', '$y$'])

def _make_1d_distribution(n=12, seed=7):
    rng = np.random.default_rng(seed)
    x = np.linspace(-3.0, 3.0, n)
    data = rng.normal(size=n) + 1j * rng.normal(size=n)
    return Distribution(data=data, xvecs=[x], xlabels=['$x$'])

@requires_mpl
def test_qsc_noobs_r2_visualize_dispatch_2d_colormap_s3_1():
    """Distribution.visualize with 2 xvecs and style='colormap' dispatches to
    _visualize_2d_colormap and returns (Figure, Axes)."""
    dist = _make_2d_distribution()
    fig, ax = dist.visualize(style='colormap')
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert len(ax.collections) >= 1
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == '$y$'
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_visualize_dispatch_2d_surface_s3_2():
    """Distribution.visualize with 2 xvecs and style != 'colormap' dispatches
    to _visualize_2d_surface and returns a 3D Axes."""
    dist = _make_2d_distribution()
    fig, ax = dist.visualize(style='surface')
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert hasattr(ax, 'zaxis')
        assert len(ax.collections) >= 1
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == '$y$'
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_visualize_dispatch_1d_s3_3():
    """Distribution.visualize with 1 xvec dispatches to _visualize_1d."""
    dist = _make_1d_distribution()
    fig, ax = dist.visualize()
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert len(ax.lines) == 1
        np.testing.assert_allclose(ax.lines[0].get_ydata(), dist.data.real, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ax.lines[0].get_xdata(), dist.xvecs[0], rtol=1e-12, atol=1e-12)
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == 'Marginal distribution'
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_visualize_3d_not_implemented_s3_4():
    """Distribution.visualize with 3 xvecs raises NotImplementedError."""
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

@requires_mpl
def test_qsc_noobs_r2_colormap_creates_fig_ax_and_colorbar_s3_5():
    """_visualize_2d_colormap with fig=None, ax=None creates its own figure,
    applies default RdBu cmap, labels, and a colorbar."""
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_colormap()
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert len(ax.collections) >= 1
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == '$y$'
        assert len(fig.axes) >= 2
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_colormap_no_colorbar_no_labels_s3_6():
    """_visualize_2d_colormap with colorbar=False and labels disabled."""
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_colormap(colorbar=False, show_xlabel=False, show_ylabel=False)
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert len(ax.collections) >= 1
        assert ax.get_xlabel() == ''
        assert ax.get_ylabel() == ''
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_colormap_custom_cmap_and_existing_axes_s3_7():
    """_visualize_2d_colormap with a user-supplied cmap and pre-existing fig/ax."""
    dist = _make_2d_distribution()
    fig, ax = plt.subplots(1, 1)
    try:
        cmap = matplotlib.colormaps['viridis']
        out_fig, out_ax = dist._visualize_2d_colormap(fig=fig, ax=ax, cmap=cmap, colorbar=True)
        assert out_fig is fig
        assert out_ax is ax
        assert len(ax.collections) >= 1
        assert len(fig.axes) >= 2
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_colormap_symmetric_norm_limits_s3_8():
    """_visualize_2d_colormap uses a symmetric Normalize(-lim, lim) where
    lim = max(|Re(data)|)."""
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_colormap(colorbar=False)
    try:
        coll = ax.collections[0]
        norm = coll.norm
        lim = abs(dist.data.real).max()
        np.testing.assert_allclose(norm.vmin, -lim, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(norm.vmax, lim, rtol=1e-12, atol=1e-12)
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_surface_creates_fig_ax_and_colorbar_s3_9():
    """_visualize_2d_surface with fig=None, ax=None creates a 3D figure,
    applies default RdBu cmap, labels, and a colorbar."""
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_surface()
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert hasattr(ax, 'zaxis')
        assert len(ax.collections) >= 1
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == '$y$'
        assert len(fig.axes) >= 2
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_surface_no_colorbar_no_labels_s3_10():
    """_visualize_2d_surface with colorbar=False and labels disabled."""
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_surface(colorbar=False, show_xlabel=False, show_ylabel=False)
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert hasattr(ax, 'zaxis')
        assert len(ax.collections) >= 1
        assert ax.get_xlabel() == ''
        assert ax.get_ylabel() == ''
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_surface_custom_cmap_and_existing_axes_s3_11():
    """_visualize_2d_surface with a user-supplied cmap and pre-existing 3D axes."""
    dist = _make_2d_distribution()
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    try:
        cmap = matplotlib.colormaps['plasma']
        out_fig, out_ax = dist._visualize_2d_surface(fig=fig, ax=ax, cmap=cmap, colorbar=True)
        assert out_fig is fig
        assert out_ax is ax
        assert len(ax.collections) >= 1
        assert len(fig.axes) >= 2
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_surface_uses_real_part_and_meshgrid_s3_12():
    """_visualize_2d_surface plots Re(data) on the meshgrid of xvecs."""
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_surface(colorbar=False)
    try:
        coll = ax.collections[0]
        verts = coll._vec if hasattr(coll, '_vec') else None
        if verts is not None:
            zvals = np.asarray(verts)[..., 2]
            np.testing.assert_allclose(zvals.min(), dist.data.real.min(), rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(zvals.max(), dist.data.real.max(), rtol=1e-06, atol=1e-07)
        norm = coll.norm
        lim = abs(dist.data.real).max()
        np.testing.assert_allclose(norm.vmin, -lim, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(norm.vmax, lim, rtol=1e-12, atol=1e-12)
    finally:
        plt.close(fig)

@requires_mpl
def test_qsc_noobs_r2_visualize_1d_existing_axes_no_labels_s3_13():
    """_visualize_1d with pre-existing fig/ax and labels disabled."""
    dist = _make_1d_distribution()
    fig, ax = plt.subplots(1, 1)
    try:
        out_fig, out_ax = dist.visualize(fig=fig, ax=ax, show_xlabel=False, show_ylabel=False)
        assert out_fig is fig
        assert out_ax is ax
        assert len(ax.lines) == 1
        assert ax.get_xlabel() == ''
        assert ax.get_ylabel() == ''
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_marginal_and_project_quantitative_s3_14():
    """marginal averages along axis, project takes max along axis; both
    preserve the corresponding xvec and xlabel."""
    dist = _make_2d_distribution()
    m0 = dist.marginal(dim=0)
    m1 = dist.marginal(dim=1)
    p0 = dist.project(dim=0)
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(m0.data, dist.data.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m1.data, dist.data.mean(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p0.data, dist.data.max(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1.data, dist.data.max(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m0.xvecs[0], dist.xvecs[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m1.xvecs[0], dist.xvecs[1], rtol=1e-12, atol=1e-12)
    assert m0.xlabels == [dist.xlabels[0]]
    assert m1.xlabels == [dist.xlabels[1]]
    assert p0.xlabels == [dist.xlabels[0]]
    assert p1.xlabels == [dist.xlabels[1]]

@requires_mpl
def test_qsc_noobs_r2_marginal_then_visualize_1d_s3_15():
    """A marginal of a 2D distribution is 1D and can be visualized."""
    dist = _make_2d_distribution()
    marg = dist.marginal(dim=0)
    fig, ax = marg.visualize()
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert len(ax.lines) == 1
        np.testing.assert_allclose(ax.lines[0].get_ydata(), marg.data.real, rtol=1e-12, atol=1e-12)
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_two_mode_quadrature_ket_vs_rho_consistency_s3_16():
    """For a pure state, update_psi and update_rho must produce the same
    probability distribution (|psi><psi|)."""
    psi = tensor(basis(3, 0), basis(3, 1))
    dist_ket = TwoModeQuadratureCorrelation(psi, theta1=0.3, theta2=0.7, extent=[[-2, 2], [-2, 2]], steps=8)
    dist_rho = TwoModeQuadratureCorrelation(psi * psi.dag(), theta1=0.3, theta2=0.7, extent=[[-2, 2], [-2, 2]], steps=8)
    np.testing.assert_allclose(dist_ket.data, dist_rho.data, rtol=1e-06, atol=1e-07)
    assert np.all(dist_ket.data.real >= -1e-12)
    assert np.allclose(dist_ket.data.imag, 0.0, atol=1e-10)

def test_qsc_noobs_r2_two_mode_quadrature_update_dispatch_s3_17():
    """update() dispatches ket -> update_psi and oper -> update_rho."""
    psi = tensor(basis(2, 0), basis(2, 1))
    dist = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-2, 2]], steps=6)
    dist.update(psi)
    data_ket = dist.data.copy()
    dist.update(psi * psi.dag())
    data_rho = dist.data.copy()
    np.testing.assert_allclose(data_ket, data_rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_two_mode_quadrature_theta_phase_invariance_s3_18():
    """Changing theta1/theta2 rotates phases but |p|^2 for a Fock state is
    invariant under theta (single Fock number has fixed phase)."""
    psi = tensor(basis(2, 0), basis(2, 0))
    d1 = TwoModeQuadratureCorrelation(psi, theta1=0.0, theta2=0.0, extent=[[-2, 2], [-2, 2]], steps=6)
    d2 = TwoModeQuadratureCorrelation(psi, theta1=0.5, theta2=1.1, extent=[[-2, 2], [-2, 2]], steps=6)
    np.testing.assert_allclose(d1.data, d2.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_harmonic_wavefunction_norm_and_omega_scaling_s3_19():
    """HarmonicOscillatorWaveFunction for |0> has Gaussian shape; omega scaling
    multiplies amplitude by omega**0.25."""
    psi = basis(3, 0)
    wf1 = HarmonicOscillatorWaveFunction(psi, omega=1.0, extent=[-4, 4], steps=20)
    wf2 = HarmonicOscillatorWaveFunction(psi, omega=2.0, extent=[-4, 4], steps=20)
    np.testing.assert_allclose(wf2.data, wf1.data * 2.0 ** 0.25, rtol=1e-06, atol=1e-07)
    x = wf1.xvecs[0]
    idx0 = np.argmin(np.abs(x))
    assert wf1.data[idx0].real > 0
    assert np.allclose(wf1.data.imag, 0.0, atol=1e-10)

def test_qsc_noobs_r2_harmonic_probability_ket_vs_rho_consistency_s3_20():
    """HarmonicOscillatorProbabilityFunction for a ket and its density matrix
    must agree."""
    psi = (basis(3, 0) + 0.5 * basis(3, 1)).unit()
    pf_ket = HarmonicOscillatorProbabilityFunction(psi, omega=1.0, extent=[-4, 4], steps=20)
    pf_rho = HarmonicOscillatorProbabilityFunction(psi * psi.dag(), omega=1.0, extent=[-4, 4], steps=20)
    np.testing.assert_allclose(pf_ket.data, pf_rho.data, rtol=1e-06, atol=1e-07)
    assert np.all(pf_ket.data.real >= -1e-12)
    assert np.allclose(pf_ket.data.imag, 0.0, atol=1e-10)

def test_qsc_noobs_r2_harmonic_probability_matches_wavefunction_squared_s3_21():
    """Probability function for a pure state equals |wavefunction|^2."""
    psi = (basis(3, 0) + 0.3j * basis(3, 2)).unit()
    wf = HarmonicOscillatorWaveFunction(psi, omega=1.0, extent=[-4, 4], steps=20)
    pf = HarmonicOscillatorProbabilityFunction(psi, omega=1.0, extent=[-4, 4], steps=20)
    np.testing.assert_allclose(pf.data, np.abs(wf.data) ** 2, rtol=1e-06, atol=1e-07)

@requires_mpl
def test_qsc_noobs_r2_harmonic_wavefunction_visualize_1d_s3_22():
    """HarmonicOscillatorWaveFunction can be visualized in 1D."""
    psi = basis(3, 0)
    wf = HarmonicOscillatorWaveFunction(psi, omega=1.0, extent=[-4, 4], steps=20)
    fig, ax = wf.visualize()
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert len(ax.lines) == 1
        np.testing.assert_allclose(ax.lines[0].get_ydata(), wf.data.real, rtol=1e-12, atol=1e-12)
    finally:
        plt.close(fig)
