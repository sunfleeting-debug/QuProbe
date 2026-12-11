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

def test_g2_r1_howf_complex_phase_statevector_matches_reference_s2_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    extent = [-3.0, 3.0]
    steps = 11
    omega = 1.0
    howf = HarmonicOscillatorWaveFunction(ket, omega=omega, extent=extent, steps=steps)
    x = np.linspace(extent[0], extent[1], steps)
    from scipy.special import hermite, factorial
    ref = np.zeros(steps, dtype=complex)
    for n in range(2):
        phi_n = 1.0 / np.sqrt(2.0 ** n * factorial(n) * np.sqrt(np.pi)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
        ref += psi[n] * phi_n
    ref *= omega ** 0.25
    np.testing.assert_allclose(howf.data, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(howf.data.imag)) > 0.001

def test_g2_r1_howf_unitary_covariance_s2_2():
    rng = np.random.default_rng(7)
    d = 3
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[d], [1]])
    extent = [-2.0, 2.0]
    steps = 7
    howf1 = HarmonicOscillatorWaveFunction(ket, extent=extent, steps=steps)
    psi2 = U @ psi
    ket2 = Qobj(psi2.reshape(-1, 1), dims=[[d], [1]])
    howf2 = HarmonicOscillatorWaveFunction(ket2, extent=extent, steps=steps)
    from scipy.special import hermite, factorial
    x = np.linspace(extent[0], extent[1], steps)
    basis_wf = np.zeros((d, steps), dtype=complex)
    for n in range(d):
        basis_wf[n] = 1.0 / np.sqrt(2.0 ** n * factorial(n) * np.sqrt(np.pi)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
    ref2 = U @ psi @ basis_wf
    np.testing.assert_allclose(howf2.data, ref2, rtol=1e-06, atol=1e-07)
    ref1 = psi @ basis_wf
    np.testing.assert_allclose(howf1.data, ref1, rtol=1e-06, atol=1e-07)

def test_g2_r1_hopf_ket_vs_dm_consistency_s2_3():
    psi = np.array([0.5, 0.5j, 0.5, 0.5 * np.exp(1j * 0.7)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[4], [1]])
    dm = ket * ket.dag()
    extent = [-2.0, 2.0]
    steps = 8
    hopf_ket = HarmonicOscillatorProbabilityFunction(ket, extent=extent, steps=steps)
    hopf_dm = HarmonicOscillatorProbabilityFunction(dm, extent=extent, steps=steps)
    np.testing.assert_allclose(hopf_ket.data, hopf_dm.data, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(hopf_ket.data.imag)) < 1e-08
    assert np.all(hopf_ket.data.real >= -1e-10)

def test_g2_r1_tmqc_complex_phase_ket_matches_reference_s2_4():
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2.0)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2.0)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    theta1 = 0.37
    theta2 = 0.73
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 6
    tmqc = TwoModeQuadratureCorrelation(ket, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1, X2 = np.meshgrid(np.linspace(extent[0][0], extent[0][1], steps), np.linspace(extent[1][0], extent[1][1], steps))
    from scipy.special import hermite, factorial
    N = 2
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi[i]
    ref = np.abs(p) ** 2
    np.testing.assert_allclose(tmqc.data, ref, rtol=1e-06, atol=1e-07)
    assert np.all(tmqc.data >= -1e-12)

def test_g2_r1_tmqc_update_psi_rho_roundtrip_s2_5():
    psi = np.array([0.5, 0.5j, 0.5, 0.5 * np.exp(1j * 0.9)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    dm = ket * ket.dag()
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 6
    tmqc_ket = TwoModeQuadratureCorrelation(ket, theta1=0.3, theta2=0.6, extent=extent, steps=steps)
    tmqc_dm = TwoModeQuadratureCorrelation(dm, theta1=0.3, theta2=0.6, extent=extent, steps=steps)
    np.testing.assert_allclose(tmqc_ket.data, tmqc_dm.data, rtol=1e-06, atol=1e-07)
    tmqc = TwoModeQuadratureCorrelation(None, theta1=0.3, theta2=0.6, extent=extent, steps=steps)
    tmqc.update_psi(ket)
    d1 = tmqc.data.copy()
    tmqc.update_rho(dm)
    d2 = tmqc.data.copy()
    np.testing.assert_allclose(d1, d2, rtol=1e-06, atol=1e-07)

def test_g2_r1_distribution_marginal_project_complex_s2_6():
    rng = np.random.default_rng(3)
    data = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))
    xvecs = [np.linspace(-1, 1, 4), np.linspace(-2, 2, 5)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    marg0 = dist.marginal(dim=0)
    np.testing.assert_allclose(marg0.data, data.mean(axis=0), rtol=1e-12, atol=1e-12)
    assert marg0.xvecs[0] is xvecs[0]
    assert marg0.xlabels[0] == 'x'
    marg1 = dist.marginal(dim=1)
    np.testing.assert_allclose(marg1.data, data.mean(axis=1), rtol=1e-12, atol=1e-12)
    assert marg1.xvecs[0] is xvecs[1]
    proj0 = dist.project(dim=0)
    np.testing.assert_allclose(proj0.data, data.max(axis=0), rtol=1e-12, atol=1e-12)
    proj1 = dist.project(dim=1)
    np.testing.assert_allclose(proj1.data, data.max(axis=1), rtol=1e-12, atol=1e-12)

def test_g2_r1_distribution_visualize_raises_for_3d_s2_7():
    data = np.zeros((2, 2, 2), dtype=complex)
    xvecs = [np.linspace(0, 1, 2)] * 3
    xlabels = ['a', 'b', 'c']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    with pytest.raises(NotImplementedError):
        dist.visualize()

# === Segment 3 ===
import numpy as np
import pytest
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def _complex_ket(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_g2_r2_visualize_3d_raises_notimplemented_s3_1():
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

def test_g2_r2_ho_wavefunction_linearity_and_phase_s3_2():
    a = 0.6 + 0.3j
    b = 0.5 - 0.4j
    psi = Qobj(np.array([[a], [b]], dtype=complex), dims=[[2], [1]])
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=41)
    from qutip._distributions import psi_n_single_fock_multiple_position_complex
    x = wf.xvecs[0].astype(complex)
    ref = psi_n_single_fock_multiple_position_complex(0, x) * a + psi_n_single_fock_multiple_position_complex(1, x) * b
    ref = ref * 1.0 ** 0.25
    np.testing.assert_allclose(wf.data, ref, rtol=1e-10, atol=1e-12)
    phase = np.exp(1j * 0.37)
    psi2 = Qobj(np.array([[a * phase], [b * phase]], dtype=complex), dims=[[2], [1]])
    wf2 = HarmonicOscillatorWaveFunction(psi=psi2, omega=1.0, extent=[-3, 3], steps=41)
    np.testing.assert_allclose(wf2.data, phase * wf.data, rtol=1e-10, atol=1e-12)

def test_g2_r2_ho_probability_ket_vs_rho_consistency_s3_3():
    psi = _complex_ket(d=3, seed=5)
    rho = psi * psi.dag()
    pf_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-3, 3], steps=41)
    pf_rho = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-3, 3], steps=41)
    np.testing.assert_allclose(pf_ket.data, pf_rho.data, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(pf_ket.data.imag)) < 1e-10
    assert np.min(pf_ket.data.real) > -1e-10

def test_g2_r2_ho_probability_omega_scaling_s3_4():
    psi = _complex_ket(d=2, seed=9)
    pf1 = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-2, 2], steps=31)
    pf4 = HarmonicOscillatorProbabilityFunction(rho=psi, omega=4.0, extent=[-2, 2], steps=31)
    ratio = pf4.data.real / np.where(np.abs(pf1.data.real) > 1e-12, pf1.data.real, 1.0)
    mask = np.abs(pf1.data.real) > 1e-08
    np.testing.assert_allclose(ratio[mask], 2.0, rtol=1e-08, atol=1e-08)

def test_g2_r2_two_mode_quadrature_psi_vs_rho_consistency_s3_5():
    rng = np.random.default_rng(13)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[2, 2], [1]])
    rho = psi * psi.dag()
    tmq_psi = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=21)
    tmq_rho = TwoModeQuadratureCorrelation(state=rho, theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=21)
    np.testing.assert_allclose(tmq_psi.data, tmq_rho.data, rtol=1e-08, atol=1e-10)
    assert np.max(np.abs(tmq_psi.data.imag)) < 1e-10
    assert np.min(tmq_psi.data.real) > -1e-10

def test_g2_r2_two_mode_quadrature_theta_phase_shift_s3_6():
    rng = np.random.default_rng(17)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[2, 2], [1]])
    tmq_a = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=21)
    tmq_b = TwoModeQuadratureCorrelation(state=psi, theta1=0.37 + 2 * np.pi, theta2=0.73, extent=[[-2, 2], [-2, 2]], steps=21)
    np.testing.assert_allclose(tmq_a.data, tmq_b.data, rtol=1e-08, atol=1e-10)

def test_g2_r2_two_mode_quadrature_update_roundtrip_s3_7():
    rng = np.random.default_rng(23)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[2, 2], [1]])
    rho = psi * psi.dag()
    tmq = TwoModeQuadratureCorrelation(theta1=0.1, theta2=0.2, extent=[[-2, 2], [-2, 2]], steps=21)
    tmq.update_psi(psi)
    data_psi = tmq.data.copy()
    tmq.update_rho(rho)
    data_rho = tmq.data.copy()
    np.testing.assert_allclose(data_psi, data_rho, rtol=1e-08, atol=1e-10)
