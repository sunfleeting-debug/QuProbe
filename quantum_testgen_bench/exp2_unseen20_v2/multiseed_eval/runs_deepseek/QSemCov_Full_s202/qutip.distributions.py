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
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz, ket2dm
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def _complex_rho(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_ket(d, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1))

def _hermite_poly(n, x):
    return np.polyval(hermite(n), x)

def test_qsc_r1_ho_prob_ket_vs_rho_consistency_s2_1():
    """Probability function from a ket equals that from its density matrix."""
    psi = _complex_ket(3, seed=5)
    rho = ket2dm(psi)
    d_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.3, extent=[-2.0, 2.0], steps=7)
    d_rho = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.3, extent=[-2.0, 2.0], steps=7)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(d_ket.data.imag, 0.0, atol=1e-10)

def test_qsc_r1_two_mode_update_psi_phase_theta2_s2_2():
    """L328: theta2 phase must produce a non-zero imaginary contribution."""
    N = 3
    rng = np.random.default_rng(23)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[N, N], [1, 1]])
    theta1 = 0.37
    theta2 = 0.73
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 7
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * _hermite_poly(n1, X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * _hermite_poly(n2, X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi.full()[i, 0]
    ref = np.abs(p) ** 2
    np.testing.assert_allclose(dist.data, ref, rtol=1e-10, atol=1e-12)
    dist0 = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=0.0, extent=extent, steps=steps)
    assert np.max(np.abs(dist.data - dist0.data)) > 0.0001

def test_qsc_r1_two_mode_update_rho_phase_theta1_theta2_s2_3():
    """L359/L363: M1 and M2 must carry non-trivial complex phases."""
    N = 3
    rng = np.random.default_rng(31)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[N, N], [N, N]])
    theta1 = 0.41
    theta2 = 0.83
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 6
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X1 ** 2) * _hermite_poly(m, X1) * _hermite_poly(n, X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X2 ** 2) * _hermite_poly(m, X2) * _hermite_poly(n, X2)
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p += M1[n1, p1] * M2[n2, p2] * rho.full()[i, j]
    np.testing.assert_allclose(dist.data, p, rtol=1e-10, atol=1e-12)
    dist_zero = TwoModeQuadratureCorrelation(state=rho, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    assert np.max(np.abs(dist.data - dist_zero.data)) > 0.0001
    assert np.max(np.abs(M1.imag)) > 0.001
    assert np.max(np.abs(M2.imag)) > 0.001

def test_qsc_r1_update_psi_exact_quantitative_s2_4():
    """Exact quantitative check of update_psi on a complex two-mode ket."""
    N = 2
    psi_vec = np.zeros(N * N, dtype=complex)
    psi_vec[0] = 1.0 / np.sqrt(2)
    psi_vec[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    psi = Qobj(psi_vec.reshape(-1, 1), dims=[[N, N], [1, 1]])
    theta1 = 0.29
    theta2 = 0.61
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    dist = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    dist.update_psi(psi)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * _hermite_poly(n1, X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * _hermite_poly(n2, X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi.full()[i, 0]
    np.testing.assert_allclose(dist.data, np.abs(p) ** 2, rtol=1e-10, atol=1e-12)
    assert np.all(dist.data >= -1e-12)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-12)

def test_qsc_r1_update_rho_exact_quantitative_s2_5():
    """Exact quantitative check of update_rho on a complex two-mode rho."""
    N = 2
    rng = np.random.default_rng(17)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[N, N], [N, N]])
    theta1 = 0.53
    theta2 = 0.19
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    dist = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    dist.update_rho(rho)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X1 ** 2) * _hermite_poly(m, X1) * _hermite_poly(n, X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X2 ** 2) * _hermite_poly(m, X2) * _hermite_poly(n, X2)
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p += M1[n1, p1] * M2[n2, p2] * rho.full()[i, j]
    np.testing.assert_allclose(dist.data, p, rtol=1e-10, atol=1e-12)

def test_qsc_r1_update_dispatch_ket_and_rho_s2_6():
    """update() dispatches to update_psi for kets and update_rho for operators."""
    N = 2
    psi = _complex_ket(N * N, seed=3)
    psi = Qobj(psi.full(), dims=[[N, N], [1, 1]])
    rho = ket2dm(psi)
    extent = [[-1.0, 1.0], [-1.0, 1.0]]
    steps = 4
    d1 = TwoModeQuadratureCorrelation(theta1=0.3, theta2=0.7, extent=extent, steps=steps)
    d1.update(psi)
    d2 = TwoModeQuadratureCorrelation(theta1=0.3, theta2=0.7, extent=extent, steps=steps)
    d2.update(rho)
    np.testing.assert_allclose(d1.data, d2.data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_distribution_marginal_and_project_s2_7():
    """marginal() averages along axis, project() takes max along axis."""
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))
    xvecs = [np.linspace(0, 1, 4), np.linspace(-1, 1, 5)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m0 = dist.marginal(dim=0)
    np.testing.assert_allclose(m0.data, data.mean(axis=0), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(m0.xvecs[0], xvecs[0])
    assert m0.xlabels == [xlabels[0]]
    m1 = dist.marginal(dim=1)
    np.testing.assert_allclose(m1.data, data.mean(axis=1), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(m1.xvecs[0], xvecs[1])
    assert m1.xlabels == [xlabels[1]]
    p0 = dist.project(dim=0)
    np.testing.assert_allclose(p0.data, data.max(axis=0), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(p0.xvecs[0], xvecs[0])
    p1 = dist.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(p1.xvecs[0], xvecs[1])

def test_qsc_r1_distribution_visualize_3d_raises_s2_8():
    """visualize() with 3 xvecs must raise NotImplementedError."""
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

def test_qsc_r1_ho_wavefunction_complex_ket_s2_9():
    """Wavefunction of a complex superposition matches first-principles."""
    d = 3
    psi = _complex_ket(d, seed=9)
    omega = 1.4
    extent = [-2.0, 2.0]
    steps = 8
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=extent, steps=steps)
    x = np.linspace(extent[0], extent[1], steps)
    ref = np.zeros(len(x), dtype=complex)
    for n in range(d):
        phi_n = 1.0 / (np.pi ** 0.25 * np.sqrt(2 ** n * factorial(n))) * _hermite_poly(n, x) * np.exp(-x ** 2 / 2.0)
        ref += phi_n * psi.full()[n, 0]
    ref *= omega ** 0.25
    np.testing.assert_allclose(wf.data, ref, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(wf.data.imag)) > 0.0001

def test_qsc_r1_ho_wavefunction_omega_scaling_s2_10():
    """Wavefunction scales as omega^(1/4) with omega."""
    psi = _complex_ket(2, seed=13)
    wf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-1.5, 1.5], steps=6)
    wf2 = HarmonicOscillatorWaveFunction(psi=psi, omega=4.0, extent=[-1.5, 1.5], steps=6)
    np.testing.assert_allclose(wf2.data, wf1.data * 4.0 ** 0.25, rtol=1e-10, atol=1e-12)

def test_qsc_r1_two_mode_theta_phase_sensitivity_s2_11():
    """Changing theta1/theta2 must change the distribution for complex states."""
    N = 2
    psi_vec = np.zeros(N * N, dtype=complex)
    psi_vec[0] = 0.6
    psi_vec[3] = 0.8 * np.exp(1j * np.pi / 3)
    psi = Qobj(psi_vec.reshape(-1, 1), dims=[[N, N], [1, 1]])
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 5
    d_a = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    d_b = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    d_c = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.0, extent=extent, steps=steps)
    assert np.max(np.abs(d_a.data - d_b.data)) > 0.0001
    assert np.max(np.abs(d_b.data - d_c.data)) > 0.0001
    for d in (d_a, d_b, d_c):
        assert np.all(d.data >= -1e-12)
        np.testing.assert_allclose(d.data.imag, 0.0, atol=1e-12)

def test_qsc_r1_two_mode_rho_hermiticity_real_output_s2_12():
    """For a Hermitian rho, the quadrature distribution must be real."""
    N = 2
    rho = _complex_rho(N * N, seed=29)
    rho = Qobj(rho.full(), dims=[[N, N], [N, N]])
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=0.47, theta2=0.89, extent=[[-1.5, 1.5], [-1.5, 1.5]], steps=5)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import basis, fock, coherent, thermal_dm, Qobj, tensor, sigmax, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def _complex_mixed_rho(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_ket_s3(d=3, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return v

def _has_matplotlib():
    try:
        import matplotlib
        return True
    except ImportError:
        return False

def test_qsc_r2_ho_prob_ket_vs_rho_consistency_s3_1():
    """
    Differential cross-path: HarmonicOscillatorProbabilityFunction on a
    complex ket must equal the result on its density matrix ket2dm(ket).
    """
    d = 3
    v = _complex_ket_s3(d=d, seed=11)
    ket = Qobj(v.reshape(-1, 1), dims=[[d], [1]])
    rho = Qobj(np.outer(v, v.conj()), dims=[[d], [d]])
    extent = [-3.0, 3.0]
    steps = 9
    dist_ket = HarmonicOscillatorProbabilityFunction(rho=ket, omega=1.0, extent=extent, steps=steps)
    dist_rho = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=extent, steps=steps)
    np.testing.assert_allclose(dist_ket.data, dist_rho.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ho_prob_omega_scaling_s3_2():
    """
    Differential: changing omega changes the probability density in a
    predictable way (peak location / width).  Verify the reference formula
    with omega != 1.
    """
    d = 2
    rho_np = _complex_mixed_rho(d=d, seed=5)
    rho = Qobj(rho_np, dims=[[d], [d]])
    omega = 2.0
    extent = [-2.0, 2.0]
    steps = 9
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    x = dist.xvecs[0]
    from scipy.special import hermite, factorial
    k = np.zeros((d, len(x)), dtype=complex)
    for n in range(d):
        k[n] = (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
    ref = np.zeros(len(x), dtype=complex)
    for m in range(d):
        for n in range(d):
            ref += np.conjugate(k[n]) * k[m] * rho_np[m, n]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_visualize_3d_not_implemented_s3_3():
    """Boundary contract: 3 xvecs raises NotImplementedError."""
    x = np.linspace(-1, 1, 3)
    data = np.zeros((3, 3, 3))
    dist = Distribution(data=data, xvecs=[x, x, x], xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

def test_qsc_r2_two_mode_quadrature_ket_rho_consistency_s3_4():
    """
    Differential cross-path: TwoModeQuadratureCorrelation.update_psi on a
    complex two-mode ket must match update_rho on its density matrix.
    """
    N = 2
    rng = np.random.default_rng(21)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    ket = Qobj(v.reshape(-1, 1), dims=[[N, N], [1, 1]])
    rho = Qobj(np.outer(v, v.conj()), dims=[[N, N], [N, N]])
    extent = [[-2, 2], [-2, 2]]
    steps = 7
    theta1, theta2 = (0.37, 0.73)
    d_ket = TwoModeQuadratureCorrelation(state=ket, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    d_rho = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(d_ket.data.imag, 0.0, atol=1e-10)
    assert np.all(d_ket.data.real >= -1e-12)

def test_qsc_r2_two_mode_quadrature_theta_phase_sensitivity_s3_5():
    """
    Changing theta1/theta2 must change the distribution for a complex
    superposition state (non-trivial phase dependence).
    """
    N = 2
    v = np.zeros(N * N, dtype=complex)
    v[0] = 1.0 / np.sqrt(2)
    v[-1] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    ket = Qobj(v.reshape(-1, 1), dims=[[N, N], [1, 1]])
    extent = [[-2, 2], [-2, 2]]
    steps = 7
    d0 = TwoModeQuadratureCorrelation(state=ket, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    d1 = TwoModeQuadratureCorrelation(state=ket, theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    assert np.max(np.abs(d0.data - d1.data)) > 0.0001

def test_qsc_r2_ho_wavefunction_complex_superposition_s3_6():
    """
    HarmonicOscillatorWaveFunction.update on a complex superposition must
    match the explicit sum of Fock wavefunctions weighted by complex
    amplitudes, and |psi(x)|^2 must match the probability function.
    """
    d = 3
    v = _complex_ket_s3(d=d, seed=13)
    ket = Qobj(v.reshape(-1, 1), dims=[[d], [1]])
    extent = [-3.0, 3.0]
    steps = 9
    omega = 1.0
    wf = HarmonicOscillatorWaveFunction(psi=ket, omega=omega, extent=extent, steps=steps)
    x = wf.xvecs[0]
    from scipy.special import hermite, factorial
    ref = np.zeros(len(x), dtype=complex)
    for n in range(d):
        phi_n = (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
        ref += phi_n * v[n]
    np.testing.assert_allclose(wf.data, ref, rtol=1e-06, atol=1e-07)
    prob = HarmonicOscillatorProbabilityFunction(rho=ket, omega=omega, extent=extent, steps=steps)
    np.testing.assert_allclose(np.abs(wf.data) ** 2, prob.data.real, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ho_wavefunction_omega_scaling_s3_7():
    """Changing omega scales the wavefunction amplitude by omega**0.25."""
    d = 2
    v = _complex_ket_s3(d=d, seed=17)
    ket = Qobj(v.reshape(-1, 1), dims=[[d], [1]])
    extent = [-2.0, 2.0]
    steps = 7
    wf1 = HarmonicOscillatorWaveFunction(psi=ket, omega=1.0, extent=extent, steps=steps)
    wf2 = HarmonicOscillatorWaveFunction(psi=ket, omega=4.0, extent=extent, steps=steps)
    x = wf1.xvecs[0]
    from scipy.special import hermite, factorial
    ref2 = np.zeros(len(x), dtype=complex)
    for n in range(d):
        phi_n = (4.0 / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
        ref2 += phi_n * v[n]
    np.testing.assert_allclose(wf2.data, ref2, rtol=1e-06, atol=1e-07)
