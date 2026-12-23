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
from qutip import Qobj, basis, fock, coherent, ket2dm, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def _complex_ket(d=4, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(d=4, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _two_mode_ket(N=3, seed=11):
    rng = np.random.default_rng(seed)
    d = N * N
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[N, N], [1, 1]])

def _two_mode_rho(N=3, seed=13):
    rng = np.random.default_rng(seed)
    d = N * N
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[N, N], [N, N]])

def _ho_wavefunction_ref(n, x, omega=1.0):
    """Reference harmonic oscillator wavefunction (n-th Fock state)."""
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), np.sqrt(omega) * x)

def test_qsc_noobs_r1_distribution_init_and_attributes_s2_1():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(-1, 1, 4)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    np.testing.assert_allclose(d.data, data)
    assert len(d.xvecs) == 2
    np.testing.assert_allclose(d.xvecs[0], xvecs[0])
    np.testing.assert_allclose(d.xvecs[1], xvecs[1])
    assert d.xlabels == ['x', 'y']

def test_qsc_noobs_r1_distribution_marginal_axis0_and_axis1_s2_2():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 5))
    xvecs = [np.linspace(0, 1, 4), np.linspace(-2, 2, 5)]
    xlabels = ['a', 'b']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = d.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0), rtol=1e-12, atol=1e-12)
    assert len(m0.xvecs) == 1
    np.testing.assert_allclose(m0.xvecs[0], xvecs[0])
    assert m0.xlabels == ['a']
    m1 = d.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m1.xvecs[0], xvecs[1])
    assert m1.xlabels == ['b']

def test_qsc_noobs_r1_distribution_project_axis0_and_axis1_s2_3():
    rng = np.random.default_rng(43)
    data = rng.normal(size=(3, 6))
    xvecs = [np.linspace(0, 1, 3), np.linspace(-1, 1, 6)]
    xlabels = ['p', 'q']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p0 = d.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p0.xvecs[0], xvecs[0])
    assert p0.xlabels == ['p']
    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1.xvecs[0], xvecs[1])
    assert p1.xlabels == ['q']

def test_qsc_noobs_r1_distribution_visualize_3d_raises_s2_4():
    d = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['x', 'y', 'z'])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_qsc_noobs_r1_two_mode_quadrature_update_psi_matches_reference_s2_5():
    N = 3
    psi = _two_mode_ket(N=N, seed=11)
    theta1, theta2 = (0.37, 0.73)
    t = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=[[-2, 2], [-2, 2]], steps=9)
    t.update_psi(psi)
    X1, X2 = np.meshgrid(t.xvecs[0], t.xvecs[1])
    p = np.zeros_like(X1, dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi.full()[i, 0]
    expected = np.abs(p) ** 2
    np.testing.assert_allclose(t.data, expected, rtol=1e-10, atol=1e-12)
    assert np.all(t.data >= -1e-12)
    assert np.all(np.isreal(t.data))

def test_qsc_noobs_r1_two_mode_quadrature_update_rho_matches_reference_s2_6():
    N = 3
    rho = _two_mode_rho(N=N, seed=13)
    theta1, theta2 = (0.37, 0.73)
    t = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=[[-2, 2], [-2, 2]], steps=7)
    t.update_rho(rho)
    X1, X2 = np.meshgrid(t.xvecs[0], t.xvecs[1])
    p = np.zeros_like(X1, dtype=complex)
    M1 = np.zeros((N, N, X1.shape[0], X1.shape[1]), dtype=complex)
    M2 = np.zeros((N, N, X1.shape[0], X1.shape[1]), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p += M1[n1, p1] * M2[n2, p2] * rho.full()[i, j]
    np.testing.assert_allclose(t.data, p, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_two_mode_quadrature_update_dispatch_ket_vs_rho_s2_7():
    N = 3
    psi = _two_mode_ket(N=N, seed=21)
    rho = ket2dm(psi)
    t_ket = TwoModeQuadratureCorrelation(theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=7)
    t_rho = TwoModeQuadratureCorrelation(theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=7)
    t_ket.update(psi)
    t_rho.update(rho)
    np.testing.assert_allclose(t_ket.data, t_rho.data, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_two_mode_quadrature_theta_phase_sensitivity_s2_8():
    """Changing theta1 should change the distribution for a complex superposition."""
    N = 2
    psi = Qobj(np.array([1.0, 0.0, np.exp(1j * np.pi / 3), 0.0]).reshape(-1, 1) / np.sqrt(2), dims=[[N, N], [1, 1]])
    t1 = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-2, 2], [-2, 2]], steps=7)
    t2 = TwoModeQuadratureCorrelation(theta1=0.37, theta2=0.0, extent=[[-2, 2], [-2, 2]], steps=7)
    t1.update_psi(psi)
    t2.update_psi(psi)
    assert not np.allclose(t1.data, t2.data)

def test_qsc_noobs_r1_ho_wavefunction_complex_superposition_s2_9():
    """Complex superposition: wavefunction must be complex and match linear combination."""
    N = 4
    rng = np.random.default_rng(42)
    v = rng.normal(size=N) + 1j * rng.normal(size=N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[N], [1]])
    omega = 1.0
    w = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=[-4, 4], steps=31)
    x = w.xvecs[0]
    expected = np.zeros_like(x, dtype=complex)
    for n in range(N):
        expected += _ho_wavefunction_ref(n, x, omega=omega) * v[n]
    np.testing.assert_allclose(w.data, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(w.data.imag)) > 1e-06

def test_qsc_noobs_r1_ho_probability_ket_and_rho_agree_s2_10():
    N = 4
    rng = np.random.default_rng(42)
    v = rng.normal(size=N) + 1j * rng.normal(size=N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[N], [1]])
    rho = ket2dm(psi)
    p_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-4, 4], steps=31)
    p_rho = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-4, 4], steps=31)
    np.testing.assert_allclose(p_ket.data, p_rho.data, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_ho_probability_complex_mixed_state_s2_11():
    """Complex mixed state: probability function must match explicit reference."""
    N = 4
    rng = np.random.default_rng(7)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[N], [N]])
    omega = 1.0
    p = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-4, 4], steps=31)
    x = p.xvecs[0]
    expected = np.zeros_like(x, dtype=complex)
    for m in range(N):
        k_m = (omega / np.pi) ** 0.25 / np.sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(N):
            k_n = (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            expected += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(p.data, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(p.data.imag)) < 1e-10

def test_qsc_noobs_r1_wavefunction_probability_consistency_s2_12():
    """|psi(x)|^2 from HarmonicOscillatorWaveFunction must equal probability function."""
    N = 4
    rng = np.random.default_rng(42)
    v = rng.normal(size=N) + 1j * rng.normal(size=N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[N], [1]])
    omega = 1.3
    w = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=[-4, 4], steps=31)
    p = HarmonicOscillatorProbabilityFunction(rho=psi, omega=omega, extent=[-4, 4], steps=31)
    np.testing.assert_allclose(np.abs(w.data) ** 2, p.data, rtol=1e-10, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
from scipy.special import hermite, factorial
from qutip import Qobj, basis, fock, coherent, ket2dm, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def _complex_ket_s3(d=4, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s3(d=4, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _two_mode_ket_s3(N=3, seed=11):
    rng = np.random.default_rng(seed)
    d = N * N
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[N, N], [1, 1]])

def _two_mode_rho_s3(N=3, seed=13):
    rng = np.random.default_rng(seed)
    d = N * N
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[N, N], [N, N]])

def _ho_wavefunction_ref_s3(n, x, omega=1.0):
    """Reference harmonic oscillator wavefunction (n-th Fock state)."""
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), np.sqrt(omega) * x)

def test_qsc_noobs_r1_two_mode_quadrature_init_attributes_s3_1():
    t = TwoModeQuadratureCorrelation(theta1=0.37, theta2=0.73, extent=[[-2, 2], [-3, 3]], steps=11)
    assert t.theta1 == pytest.approx(0.37)
    assert t.theta2 == pytest.approx(0.73)
    assert len(t.xvecs) == 2
    np.testing.assert_allclose(t.xvecs[0], np.linspace(-2, 2, 11))
    np.testing.assert_allclose(t.xvecs[1], np.linspace(-3, 3, 11))
    assert t.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']
    assert getattr(t, 'data', None) is None

def test_qsc_noobs_r1_ho_wavefunction_init_attributes_s3_2():
    w = HarmonicOscillatorWaveFunction(omega=1.5, extent=[-3, 3], steps=15)
    assert w.omega == pytest.approx(1.5)
    assert len(w.xvecs) == 1
    np.testing.assert_allclose(w.xvecs[0], np.linspace(-3, 3, 15))
    assert w.xlabels == ['$x$']
    assert getattr(w, 'data', None) is None

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, fock, coherent, thermal_dm, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def _make_2d_distribution(seed=42, n=12):
    """Build a small complex-valued 2D Distribution with distinct xvecs."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, n)
    y = np.linspace(-2.0, 2.0, n)
    data = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return Distribution(data=data, xvecs=[x, y], xlabels=['$x$', '$y$'])

def _make_1d_distribution(seed=7, n=10):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.5, 1.5, n)
    data = rng.normal(size=n) + 1j * rng.normal(size=n)
    return Distribution(data=data, xvecs=[x], xlabels=['$x$'])

def test_qsc_noobs_r2_visualize_dispatch_2d_colormap_s4_1():
    """n == 2 and style == 'colormap' must dispatch to _visualize_2d_colormap."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    dist = _make_2d_distribution()
    fig, ax = dist.visualize(style='colormap')
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert len(ax.collections) >= 1
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == '$y$'
        assert len(fig.axes) >= 2
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_visualize_dispatch_2d_surface_s4_2():
    """n == 2 and style != 'colormap' must dispatch to _visualize_2d_surface."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    dist = _make_2d_distribution()
    fig, ax = dist.visualize(style='surface')
    try:
        assert isinstance(fig, Figure)
        assert hasattr(ax, 'plot_surface')
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == '$y$'
        assert len(ax.collections) >= 1
        assert len(fig.axes) >= 2
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_visualize_dispatch_1d_s4_3():
    """n == 1 must dispatch to _visualize_1d and plot the real part."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    dist = _make_1d_distribution()
    fig, ax = dist.visualize()
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        lines = ax.get_lines()
        assert len(lines) == 1
        np.testing.assert_allclose(lines[0].get_ydata(), dist.data.real, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lines[0].get_xdata(), dist.xvecs[0], rtol=1e-12, atol=1e-12)
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == 'Marginal distribution'
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_visualize_3d_raises_notimplemented_s4_4():
    """n == 3 must raise NotImplementedError with the documented message."""
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError, match='3 dimensions'):
        dist.visualize()

def test_qsc_noobs_r2_colormap_creates_fig_ax_and_defaults_s4_5():
    """When fig and ax are None, colormap path creates them and uses RdBu."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_colormap()
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert len(ax.collections) >= 1
        coll = ax.collections[0]
        assert coll.cmap.name == 'RdBu'
        lim = abs(dist.data.real).max()
        np.testing.assert_allclose(coll.norm.vmin, -lim, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(coll.norm.vmax, lim, rtol=1e-12, atol=1e-12)
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == '$y$'
        assert len(fig.axes) >= 2
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_colormap_custom_cmap_and_no_colorbar_no_labels_s4_6():
    """Custom cmap, colorbar=False, and hidden labels must be honored."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_colormap(colorbar=False, cmap=matplotlib.colormaps['viridis'], show_xlabel=False, show_ylabel=False)
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        coll = ax.collections[0]
        assert coll.cmap.name == 'viridis'
        assert len(fig.axes) == 1
        assert ax.get_xlabel() == ''
        assert ax.get_ylabel() == ''
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_colormap_reuses_supplied_fig_ax_s4_7():
    """Supplying fig and ax must reuse them rather than creating new ones."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dist = _make_2d_distribution()
    fig, ax = plt.subplots(1, 1)
    try:
        out_fig, out_ax = dist._visualize_2d_colormap(fig=fig, ax=ax, colorbar=False)
        assert out_fig is fig
        assert out_ax is ax
        assert len(ax.collections) >= 1
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_surface_creates_3d_axes_and_defaults_s4_8():
    """Surface path creates a 3D axes, uses RdBu, and adds a colorbar."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_surface()
    try:
        assert isinstance(fig, Figure)
        assert hasattr(ax, 'plot_surface')
        assert len(ax.collections) >= 1
        surf = ax.collections[0]
        assert surf.cmap.name == 'RdBu'
        lim = abs(dist.data.real).max()
        np.testing.assert_allclose(surf.norm.vmin, -lim, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(surf.norm.vmax, lim, rtol=1e-12, atol=1e-12)
        assert ax.get_xlabel() == '$x$'
        assert ax.get_ylabel() == '$y$'
        assert len(fig.axes) >= 2
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_surface_custom_cmap_no_colorbar_no_labels_s4_9():
    """Custom cmap, colorbar=False, and hidden labels must be honored."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    dist = _make_2d_distribution()
    fig, ax = dist._visualize_2d_surface(colorbar=False, cmap=matplotlib.colormaps['plasma'], show_xlabel=False, show_ylabel=False)
    try:
        assert isinstance(fig, Figure)
        assert hasattr(ax, 'plot_surface')
        surf = ax.collections[0]
        assert surf.cmap.name == 'plasma'
        assert len(fig.axes) == 1
        assert ax.get_xlabel() == ''
        assert ax.get_ylabel() == ''
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_surface_reuses_supplied_fig_ax_s4_10():
    """Supplying fig and ax must reuse them in the surface path."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dist = _make_2d_distribution()
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    try:
        out_fig, out_ax = dist._visualize_2d_surface(fig=fig, ax=ax, colorbar=False)
        assert out_fig is fig
        assert out_ax is ax
        assert len(ax.collections) >= 1
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_1d_hidden_labels_and_reuse_s4_11():
    """1D path honors show_xlabel/show_ylabel=False and reuses fig/ax."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dist = _make_1d_distribution()
    fig, ax = plt.subplots(1, 1)
    try:
        out_fig, out_ax = dist._visualize_1d(fig=fig, ax=ax, show_xlabel=False, show_ylabel=False)
        assert out_fig is fig
        assert out_ax is ax
        assert ax.get_xlabel() == ''
        assert ax.get_ylabel() == ''
        lines = ax.get_lines()
        assert len(lines) == 1
        np.testing.assert_allclose(lines[0].get_ydata(), dist.data.real, rtol=1e-12, atol=1e-12)
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_marginal_and_project_quantitative_s4_12():
    """marginal/project must match numpy mean/max along the requested axis."""
    dist = _make_2d_distribution(seed=11, n=8)
    for dim in (0, 1):
        m = dist.marginal(dim=dim)
        np.testing.assert_allclose(m.data, dist.data.mean(axis=dim), rtol=1e-12, atol=1e-12)
        assert len(m.xvecs) == 1
        np.testing.assert_allclose(m.xvecs[0], dist.xvecs[dim])
        assert m.xlabels == [dist.xlabels[dim]]
        p = dist.project(dim=dim)
        np.testing.assert_allclose(p.data, dist.data.max(axis=dim), rtol=1e-12, atol=1e-12)
        assert len(p.xvecs) == 1
        np.testing.assert_allclose(p.xvecs[0], dist.xvecs[dim])
        assert p.xlabels == [dist.xlabels[dim]]

def test_qsc_noobs_r2_marginal_then_visualize_1d_s4_13():
    """A 2D distribution's marginal must be visualizable as a 1D plot."""
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    dist = _make_2d_distribution(seed=13, n=8)
    marg = dist.marginal(dim=0)
    fig, ax = marg.visualize()
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        lines = ax.get_lines()
        assert len(lines) == 1
        np.testing.assert_allclose(lines[0].get_ydata(), dist.data.mean(axis=0).real, rtol=1e-12, atol=1e-12)
    finally:
        plt.close(fig)

def test_qsc_noobs_r2_two_mode_quadrature_ket_vs_rho_consistency_s4_14():
    """For a pure state, update_psi and update_rho must agree."""
    psi = tensor(basis(2, 0), basis(2, 1))
    rho = psi * psi.dag()
    d_ket = TwoModeQuadratureCorrelation(psi, theta1=0.3, theta2=0.7, extent=[[-2, 2], [-2, 2]], steps=8)
    d_rho = TwoModeQuadratureCorrelation(rho, theta1=0.3, theta2=0.7, extent=[[-2, 2], [-2, 2]], steps=8)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-10, atol=1e-10)
    assert np.isrealobj(d_ket.data)
    assert np.all(d_ket.data >= -1e-12)

def test_qsc_noobs_r2_two_mode_quadrature_theta_phase_invariance_s4_15():
    """Global phase on a ket must not change the probability distribution."""
    psi = tensor(basis(2, 0), basis(2, 1))
    phase = np.exp(1j * np.pi / 3)
    psi_phased = phase * psi
    d1 = TwoModeQuadratureCorrelation(psi, theta1=0.2, theta2=0.5, extent=[[-2, 2], [-2, 2]], steps=6)
    d2 = TwoModeQuadratureCorrelation(psi_phased, theta1=0.2, theta2=0.5, extent=[[-2, 2], [-2, 2]], steps=6)
    np.testing.assert_allclose(d1.data, d2.data, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_harmonic_wavefunction_ground_state_gaussian_s4_16():
    """Ground state wavefunction must be the normalized Gaussian."""
    omega = 1.0
    extent = [-4.0, 4.0]
    steps = 9
    wf = HarmonicOscillatorWaveFunction(basis(3, 0), omega=omega, extent=extent, steps=steps)
    x = np.linspace(extent[0], extent[1], steps)
    expected = (omega / np.pi) ** 0.25 * np.exp(-omega * x ** 2 / 2.0)
    np.testing.assert_allclose(wf.data, expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_harmonic_probability_matches_wavefunction_squared_s4_17():
    """Probability function for a pure state must equal |wavefunction|^2."""
    psi = (basis(3, 0) + 0.5 * basis(3, 1)).unit()
    extent = [-4.0, 4.0]
    steps = 9
    wf = HarmonicOscillatorWaveFunction(psi, omega=1.0, extent=extent, steps=steps)
    pf = HarmonicOscillatorProbabilityFunction(psi, omega=1.0, extent=extent, steps=steps)
    np.testing.assert_allclose(pf.data, np.abs(wf.data) ** 2, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_harmonic_probability_ket_vs_rho_consistency_s4_18():
    """Probability function must agree for ket and its density matrix."""
    psi = (basis(3, 0) + 0.5j * basis(3, 2)).unit()
    rho = psi * psi.dag()
    extent = [-4.0, 4.0]
    steps = 7
    pf_ket = HarmonicOscillatorProbabilityFunction(psi, omega=1.0, extent=extent, steps=steps)
    pf_rho = HarmonicOscillatorProbabilityFunction(rho, omega=1.0, extent=extent, steps=steps)
    np.testing.assert_allclose(pf_ket.data, pf_rho.data, rtol=1e-10, atol=1e-10)
