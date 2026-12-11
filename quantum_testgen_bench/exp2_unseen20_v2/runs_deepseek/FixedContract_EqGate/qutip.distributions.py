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
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def state_number_index_local(N, n1, n2):
    return n1 * N + n2

def test_fceg_r1_distribution_visualize_3d_raises_s2_1():
    d = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.arange(2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_fceg_r1_two_mode_quadrature_psi_vs_rho_pure_s2_2():
    N = 3
    psi = np.zeros(N * N, dtype=complex)
    psi[0] = 0.6
    psi[state_number_index_local(N, 1, 1)] = 0.8 * np.exp(1j * np.pi / 3)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[N, N], [1]])
    theta1, theta2 = (0.37, 0.73)
    extent = [[-2, 2], [-2, 2]]
    steps = 12
    d_psi = TwoModeQuadratureCorrelation(ket, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    rho = ket * ket.dag()
    d_rho = TwoModeQuadratureCorrelation(rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    np.testing.assert_allclose(d_psi.data, d_rho.data, rtol=1e-08, atol=1e-10)
    assert np.all(d_psi.data.real >= -1e-12)
    assert np.all(np.abs(d_psi.data.imag) < 1e-10)

def test_fceg_r1_two_mode_quadrature_update_psi_matches_constructor_s2_3():
    N = 2
    psi = np.array([0.5, 0.5j, 0.5, 0.5 * np.exp(1j * 0.4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[N, N], [1]])
    d1 = TwoModeQuadratureCorrelation(ket, theta1=0.2, theta2=0.5, extent=[[-1, 1], [-1, 1]], steps=8)
    d2 = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.5, extent=[[-1, 1], [-1, 1]], steps=8)
    d2.update(ket)
    np.testing.assert_allclose(d1.data, d2.data, rtol=1e-10, atol=1e-12)

def test_fceg_r1_two_mode_quadrature_theta_phase_shift_s2_4():
    N = 2
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.0, 0.0], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[N, N], [1]])
    d1 = TwoModeQuadratureCorrelation(ket, theta1=0.0, theta2=0.0, extent=[[-1, 1], [-1, 1]], steps=8)
    d2 = TwoModeQuadratureCorrelation(ket, theta1=2 * np.pi, theta2=2 * np.pi, extent=[[-1, 1], [-1, 1]], steps=8)
    np.testing.assert_allclose(d1.data, d2.data, rtol=1e-08, atol=1e-10)

def test_fceg_r1_harmonic_wavefunction_fock0_gaussian_s2_5():
    N = 4
    ket = fock(N, 0)
    omega = 1.0
    extent = [-3, 3]
    steps = 11
    d = HarmonicOscillatorWaveFunction(ket, omega=omega, extent=extent, steps=steps)
    x = np.linspace(extent[0], extent[1], steps)
    ref = (omega / np.pi) ** 0.25 * np.exp(-omega * x ** 2 / 2.0)
    np.testing.assert_allclose(d.data, ref, rtol=1e-08, atol=1e-10)

def test_fceg_r1_harmonic_wavefunction_superposition_linearity_s2_6():
    N = 4
    a0 = 0.6
    a1 = 0.8 * np.exp(1j * np.pi / 3)
    psi = np.zeros(N, dtype=complex)
    psi[0] = a0
    psi[1] = a1
    ket = Qobj(psi.reshape(-1, 1), dims=[[N], [1]])
    extent = [-3, 3]
    steps = 11
    d = HarmonicOscillatorWaveFunction(ket, omega=1.0, extent=extent, steps=steps)
    d0 = HarmonicOscillatorWaveFunction(fock(N, 0), omega=1.0, extent=extent, steps=steps)
    d1 = HarmonicOscillatorWaveFunction(fock(N, 1), omega=1.0, extent=extent, steps=steps)
    ref = a0 * d0.data + a1 * d1.data
    np.testing.assert_allclose(d.data, ref, rtol=1e-08, atol=1e-10)

def test_fceg_r1_harmonic_probability_pure_vs_dm_s2_7():
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[N], [N]])
    extent = [-3, 3]
    steps = 11
    d_rho = HarmonicOscillatorProbabilityFunction(rho_q, omega=1.0, extent=extent, steps=steps)
    x = np.linspace(extent[0], extent[1], steps)
    from scipy.special import hermite, factorial
    ks = []
    for m in range(N):
        k_m = (1.0 / np.pi) ** 0.25 / np.sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        ks.append(k_m)
    ref = np.zeros(steps, dtype=complex)
    for m in range(N):
        for n in range(N):
            ref += np.conjugate(ks[n]) * ks[m] * rho[m, n]
    np.testing.assert_allclose(d_rho.data, ref, rtol=1e-08, atol=1e-10)

def test_fceg_r1_harmonic_probability_ket_equals_dm_s2_8():
    N = 3
    psi = np.array([0.5, 0.5j, 0.5 * np.exp(1j * 0.7)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[N], [1]])
    dm = ket * ket.dag()
    extent = [-3, 3]
    steps = 11
    d_ket = HarmonicOscillatorProbabilityFunction(ket, omega=1.0, extent=extent, steps=steps)
    d_dm = HarmonicOscillatorProbabilityFunction(dm, omega=1.0, extent=extent, steps=steps)
    np.testing.assert_allclose(d_ket.data, d_dm.data, rtol=1e-08, atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def test_fceg_r2_distribution_marginal_project_consistency_s3_1():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(5, 7)) + 1j * rng.normal(size=(5, 7))
    x0 = np.linspace(-1, 1, 5)
    x1 = np.linspace(-2, 2, 7)
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['a', 'b'])
    m0 = d.marginal(0)
    m1 = d.marginal(1)
    np.testing.assert_allclose(m0.data, data.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m1.data, data.mean(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m0.xvecs[0], x0)
    np.testing.assert_allclose(m1.xvecs[0], x1)
    p0 = d.project(0)
    p1 = d.project(1)
    np.testing.assert_allclose(p0.data, data.max(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1.data, data.max(axis=1), rtol=1e-12, atol=1e-12)

def test_fceg_r2_distribution_visualize_3d_raises_s3_2():
    d = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_fceg_r2_two_mode_quadrature_psi_vs_rho_pure_state_s3_3():
    psi = (basis(3, 0) + 1j * basis(3, 1) + 0.5 * basis(3, 2)).unit()
    rho = psi * psi.dag()
    tq_psi = TwoModeQuadratureCorrelation(state=tensor(psi, psi), theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=8)
    tq_rho = TwoModeQuadratureCorrelation(state=tensor(rho, rho), theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=8)
    np.testing.assert_allclose(tq_psi.data, tq_rho.data, rtol=1e-06, atol=1e-07)
    assert np.all(tq_psi.data.real >= -1e-12)
    assert np.allclose(tq_psi.data.imag, 0.0, atol=1e-10)

def test_fceg_r2_two_mode_quadrature_theta_shift_invariance_s3_4():
    psi = (basis(3, 0) + 0.6 * np.exp(1j * np.pi / 3) * basis(3, 2)).unit()
    state = tensor(psi, psi)
    tq_a = TwoModeQuadratureCorrelation(state=state, theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=6)
    tq_b = TwoModeQuadratureCorrelation(state=state, theta1=0.37 + 2 * np.pi, theta2=0.73 - 2 * np.pi, extent=[[-2, 2], [-2, 2]], steps=6)
    np.testing.assert_allclose(tq_a.data, tq_b.data, rtol=1e-06, atol=1e-07)

def test_fceg_r2_harmonic_wavefunction_normalization_s3_5():
    psi = (basis(4, 0) + 0.5 * np.exp(1j * np.pi / 3) * basis(4, 2)).unit()
    extent = [-6, 6]
    steps = 400
    hw = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=extent, steps=steps)
    x = hw.xvecs[0]
    dx = x[1] - x[0]
    integral = np.sum(np.abs(hw.data) ** 2) * dx
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.001)

def test_fceg_r2_harmonic_probability_matches_wavefunction_s3_6():
    psi = (basis(4, 0) + 0.5 * np.exp(1j * np.pi / 3) * basis(4, 2)).unit()
    rho = psi * psi.dag()
    extent = [-5, 5]
    steps = 200
    hw = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=extent, steps=steps)
    hp = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=extent, steps=steps)
    np.testing.assert_allclose(hp.data, np.abs(hw.data) ** 2, rtol=1e-06, atol=1e-07)

def test_fceg_r2_harmonic_probability_ket_vs_dm_s3_7():
    psi = (basis(4, 1) + 0.7 * np.exp(1j * 0.4) * basis(4, 3)).unit()
    rho = psi * psi.dag()
    extent = [-4, 4]
    steps = 100
    hp_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=extent, steps=steps)
    hp_dm = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=extent, steps=steps)
    np.testing.assert_allclose(hp_ket.data, hp_dm.data, rtol=1e-06, atol=1e-07)

def test_fceg_r2_harmonic_wavefunction_omega_scaling_s3_8():
    psi = basis(3, 0)
    extent = [-4, 4]
    steps = 50
    hw1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=extent, steps=steps)
    hw16 = HarmonicOscillatorWaveFunction(psi=psi, omega=16.0, extent=extent, steps=steps)
    ratio = hw16.data / hw1.data
    np.testing.assert_allclose(ratio, 2.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_two_mode_quadrature_update_psi_matches_constructor_s3_9():
    psi = (basis(3, 0) + 0.5 * np.exp(1j * 0.9) * basis(3, 2)).unit()
    state = tensor(psi, psi)
    tq1 = TwoModeQuadratureCorrelation(state=state, theta1=0.2, theta2=0.5, extent=[[-2, 2], [-2, 2]], steps=6)
    tq2 = TwoModeQuadratureCorrelation(theta1=0.2, theta2=0.5, extent=[[-2, 2], [-2, 2]], steps=6)
    tq2.update_psi(state)
    np.testing.assert_allclose(tq1.data, tq2.data, rtol=1e-06, atol=1e-07)
