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

def test_qsc_r1_aic_collapsed_ho_prob_conjugate_nonreal_s2_1():
    """L532: np.conjugate(k_n) must NOT collapse to identity.

    Use a complex non-diagonal density matrix so that rho[m,n] has a
    nonzero imaginary part and the conjugate of k_n (which is real here)
    still multiplies a complex rho entry.  We verify the exact value
    against a first-principles NumPy reference.
    """
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    assert np.max(np.abs(rho_np.imag)) > 0.001
    rho = Qobj(rho_np, dims=[[d], [d]])
    omega = 1.0
    extent = [-3.0, 3.0]
    steps = 7
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    x = np.linspace(extent[0], extent[1], steps)
    from scipy.special import hermite, factorial
    ref = np.zeros(steps, dtype=complex)
    for m in range(d):
        k_m = (omega / np.pi) ** 0.25 / np.sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(d):
            k_n = (omega / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            ref += np.conjugate(k_n) * k_m * rho_np[m, n]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-10)
    assert np.max(np.abs(dist.data.imag)) < 1e-10
    assert np.all(dist.data.real >= -1e-12)

def test_qsc_r1_aic_collapsed_ho_prob_ket_complex_phase_s2_2():
    """L532 with a complex-phase ket: conjugate of k_n matters when rho
    is built from a complex ket (off-diagonal complex entries)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi, dims=[[2], [1]])
    dist = HarmonicOscillatorProbabilityFunction(rho=ket, omega=1.0, extent=[-2.0, 2.0], steps=5)
    rho_np = np.outer(psi, psi.conj())
    assert np.max(np.abs(rho_np.imag)) > 0.001
    x = np.linspace(-2.0, 2.0, 5)
    from scipy.special import hermite, factorial
    ref = np.zeros(5, dtype=complex)
    for m in range(2):
        k_m = (1.0 / np.pi) ** 0.25 / np.sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(2):
            k_n = (1.0 / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            ref += np.conjugate(k_n) * k_m * rho_np[m, n]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r1_pcv_collapsed_update_psi_theta2_phase_s2_3():
    """L328: exp(-1j*theta2*n2) must have nonzero imaginary part.

    Use theta2 = pi/3 (fractional) and a complex-phase 2-mode ket.
    Verify exact complex p against a first-principles reference.
    """
    theta1 = 0.0
    theta2 = np.pi / 3.0
    N = 2
    psi_np = np.zeros((N * N, 1), dtype=complex)
    psi_np[0, 0] = 0.6
    psi_np[3, 0] = 0.8 * np.exp(1j * np.pi / 3)
    psi = Qobj(psi_np, dims=[[N, N], [1]])
    steps = 5
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    from scipy.special import hermite, factorial
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi_np[i, 0]
    ref = np.abs(p) ** 2
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-10)
    dist0 = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=0.0, extent=extent, steps=steps)
    assert not np.allclose(dist.data, dist0.data, atol=1e-06)

def test_qsc_r1_pcv_collapsed_update_rho_theta1_theta2_phase_s2_4():
    """L359 & L363: exp(-1j*theta1*(m-n)) and exp(-1j*theta2*(m-n))
    must have nonzero imaginary parts.  Use fractional thetas and a
    complex non-diagonal 2-mode density matrix."""
    theta1 = np.pi / 5.0
    theta2 = np.pi / 7.0
    N = 2
    rng = np.random.default_rng(7)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[N, N], [N, N]])
    steps = 4
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    from scipy.special import hermite, factorial
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p += M1[n1, p1] * M2[n2, p2] * rho_np[i, j]
    np.testing.assert_allclose(dist.data, p, rtol=1e-09, atol=1e-10)
    dist0 = TwoModeQuadratureCorrelation(state=rho, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    assert not np.allclose(dist.data, dist0.data, atol=1e-06)

def test_qsc_r1_shallow_oracle_update_psi_exact_s2_5():
    """Exact quantitative check of update_psi for a complex 2-mode ket."""
    N = 2
    theta1 = 0.37
    theta2 = 0.73
    psi_np = np.zeros((N * N, 1), dtype=complex)
    psi_np[0, 0] = 0.5
    psi_np[1, 0] = 0.3 * np.exp(1j * 0.4)
    psi_np[2, 0] = 0.4 * np.exp(-1j * 0.9)
    psi_np[3, 0] = 0.6 * np.exp(1j * 1.1)
    psi_np = psi_np / np.linalg.norm(psi_np)
    psi = Qobj(psi_np, dims=[[N, N], [1]])
    steps = 4
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    from scipy.special import hermite, factorial
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = n1 * N + n2
            p += kn1 * kn2 * psi_np[i, 0]
    np.testing.assert_allclose(dist.data, np.abs(p) ** 2, rtol=1e-09, atol=1e-10)
    assert np.max(np.abs(dist.data.imag)) < 1e-12
    assert np.all(dist.data.real >= -1e-12)

def test_qsc_r1_shallow_oracle_update_rho_exact_s2_6():
    """Exact quantitative check of update_rho for a complex 2-mode rho."""
    N = 2
    theta1 = 0.37
    theta2 = 0.73
    rng = np.random.default_rng(11)
    A = rng.normal(size=(N * N, N * N)) + 1j * rng.normal(size=(N * N, N * N))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[N, N], [N, N]])
    steps = 4
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    from scipy.special import hermite, factorial
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    p = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p += M1[n1, p1] * M2[n2, p2] * rho_np[i, j]
    np.testing.assert_allclose(dist.data, p, rtol=1e-09, atol=1e-10)

def test_qsc_r1_distribution_project_exact_s2_7():
    data = np.arange(24, dtype=float).reshape(2, 3, 4)
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['a', 'b', 'c']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p1 = d.project(dim=1)
    np.testing.assert_allclose(p1.data, data.max(axis=1))
    assert p1.xlabels == ['b']

def test_qsc_r1_distribution_visualize_3d_raises_s2_8():
    d = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_qsc_r1_ho_wavefunction_exact_complex_ket_s2_9():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi, dims=[[2], [1]])
    omega = 1.0
    extent = [-2.0, 2.0]
    steps = 5
    dist = HarmonicOscillatorWaveFunction(psi=ket, omega=omega, extent=extent, steps=steps)
    x = np.linspace(extent[0], extent[1], steps)
    from qutip._distributions import psi_n_single_fock_multiple_position_complex
    ref = np.zeros(steps, dtype=complex)
    for n in range(2):
        ref += psi_n_single_fock_multiple_position_complex(n, x.astype(complex)) * psi[n]
    ref *= omega ** 0.25
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-10)
    assert np.max(np.abs(dist.data.imag)) > 1e-06

def test_qsc_r1_ho_wavefunction_omega_scaling_s2_10():
    psi = np.array([1.0, 0.0], dtype=complex)
    ket = Qobj(psi, dims=[[2], [1]])
    extent = [-2.0, 2.0]
    steps = 5
    d1 = HarmonicOscillatorWaveFunction(psi=ket, omega=1.0, extent=extent, steps=steps)
    d4 = HarmonicOscillatorWaveFunction(psi=ket, omega=4.0, extent=extent, steps=steps)
    np.testing.assert_allclose(d4.data, d1.data * 4.0 ** 0.25, rtol=1e-09, atol=1e-10)

def test_qsc_r1_tmqc_update_dispatch_ket_vs_rho_s2_11():
    N = 2
    psi_np = np.zeros((N * N, 1), dtype=complex)
    psi_np[0, 0] = 1.0
    psi = Qobj(psi_np, dims=[[N, N], [1]])
    rho = psi * psi.dag()
    theta1, theta2 = (0.3, 0.7)
    extent = [[-1.0, 1.0], [-1.0, 1.0]]
    steps = 3
    d_psi = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    d_rho = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    np.testing.assert_allclose(np.abs(d_rho.data), d_psi.data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_tmqc_theta_phase_sensitivity_s2_12():
    """Changing theta1/theta2 must change the distribution for a
    non-trivial complex state."""
    N = 2
    psi_np = np.zeros((N * N, 1), dtype=complex)
    psi_np[0, 0] = 0.5
    psi_np[3, 0] = 0.5 * np.exp(1j * 0.7)
    psi_np = psi_np / np.linalg.norm(psi_np)
    psi = Qobj(psi_np, dims=[[N, N], [1]])
    extent = [[-1.5, 1.5], [-1.5, 1.5]]
    steps = 4
    d_a = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    d_b = TwoModeQuadratureCorrelation(state=psi, theta1=np.pi / 3, theta2=np.pi / 5, extent=extent, steps=steps)
    assert not np.allclose(d_a.data, d_b.data, atol=1e-06)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, fock, coherent, ket2dm, sigmax, sigmay, sigmaz
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
requires_mpl = pytest.mark.skipif(not _HAS_MPL, reason='matplotlib not installed')

def test_qsc_r2_ho_prob_update_psi_vs_rho_consistency_s3_1():
    """update(ket) must equal update(ket2dm(ket)) for a complex-phase ket."""
    omega = 1.0
    extent = [-3.0, 3.0]
    steps = 33
    psi_np = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(psi_np, dims=[[2], [1]])
    d_psi = HarmonicOscillatorProbabilityFunction(rho=psi, omega=omega, extent=extent, steps=steps)
    d_rho = HarmonicOscillatorProbabilityFunction(rho=ket2dm(psi), omega=omega, extent=extent, steps=steps)
    np.testing.assert_allclose(d_psi.data, d_rho.data, rtol=1e-09, atol=1e-12)

def test_qsc_r2_tmqc_update_psi_exact_quantitative_s3_2():
    """Exact quantitative check of update_psi against a NumPy reference."""
    from scipy.special import hermite, factorial
    from numpy import pi, exp, sqrt
    N = 2
    theta1 = 0.37
    theta2 = 0.73
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 17
    rng = np.random.default_rng(7)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[N, N], [1]])
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    p_ref = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        kn1 = exp(-1j * theta1 * n1) / sqrt(sqrt(pi) * 2 ** n1 * factorial(n1)) * exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = exp(-1j * theta2 * n2) / sqrt(sqrt(pi) * 2 ** n2 * factorial(n2)) * exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = n1 * N + n2
            p_ref += kn1 * kn2 * v[i]
    expected = np.abs(p_ref) ** 2
    np.testing.assert_allclose(dist.data, expected, rtol=1e-09, atol=1e-12)
    assert not np.allclose(dist.data, dist.data.T, rtol=1e-06, atol=1e-09)

def test_qsc_r2_tmqc_update_psi_theta_phase_sensitivity_s3_3():
    """Changing theta1 must change the distribution (phase is not identity)."""
    N = 2
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 13
    rng = np.random.default_rng(11)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[N, N], [1]])
    d0 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=extent, steps=steps)
    d1 = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.0, extent=extent, steps=steps)
    assert not np.allclose(d0.data, d1.data, rtol=1e-06, atol=1e-09)

def test_qsc_r2_tmqc_update_rho_exact_quantitative_s3_4():
    """Exact quantitative check of update_rho against a NumPy reference."""
    from scipy.special import hermite, factorial
    from numpy import pi, exp, sqrt
    N = 2
    theta1 = 0.37
    theta2 = 0.73
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 15
    rng = np.random.default_rng(23)
    d = N * N
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[N, N], [N, N]])
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    x1 = np.linspace(extent[0][0], extent[0][1], steps)
    x2 = np.linspace(extent[1][0], extent[1][1], steps)
    X1, X2 = np.meshgrid(x1, x2)
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = exp(-1j * theta1 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = exp(-1j * theta2 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    p_ref = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = n1 * N + n2
            for p1 in range(N):
                for p2 in range(N):
                    j = p1 * N + p2
                    p_ref += M1[n1, p1] * M2[n2, p2] * rho_np[i, j]
    np.testing.assert_allclose(dist.data, p_ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_tmqc_update_rho_psi_consistency_s3_5():
    """update_rho(ket2dm(psi)) must equal update_psi(psi)."""
    N = 2
    theta1 = 0.37
    theta2 = 0.73
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 13
    rng = np.random.default_rng(31)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[N, N], [1]])
    d_psi = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    d_rho = TwoModeQuadratureCorrelation(state=ket2dm(psi), theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    np.testing.assert_allclose(d_psi.data, d_rho.data, rtol=1e-09, atol=1e-12)

def test_qsc_r2_ho_wavefunction_update_quantitative_s3_6():
    """Exact quantitative check of HarmonicOscillatorWaveFunction.update."""
    from qutip.distributions import psi_n_single_fock_multiple_position_complex
    omega = 1.0
    extent = [-3.0, 3.0]
    steps = 33
    psi_np = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(psi_np, dims=[[2], [1]])
    dist = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=extent, steps=steps)
    xvec = np.linspace(extent[0], extent[1], steps)
    ref = np.zeros(steps, dtype=complex)
    for n in range(2):
        ref += psi_n_single_fock_multiple_position_complex(n, xvec.astype(complex)) * psi_np[n]
    ref *= omega ** 0.25
    np.testing.assert_allclose(dist.data, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_visualize_3d_raises_notimplemented_s3_7():
    dist = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

def test_qsc_r2_distribution_project_invalid_kwarg_s3_8():
    dist = Distribution(data=np.zeros((3, 3)), xvecs=[np.linspace(0, 1, 3)] * 2, xlabels=['a', 'b'])
    with pytest.raises(TypeError):
        dist.project(value=0)

def test_qsc_r2_tmqc_update_dispatch_ket_and_rho_s3_9():
    N = 2
    extent = [[-2.0, 2.0], [-2.0, 2.0]]
    steps = 11
    rng = np.random.default_rng(77)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[N, N], [1]])
    d_ket = TwoModeQuadratureCorrelation(state=psi, theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    d_rho = TwoModeQuadratureCorrelation(state=ket2dm(psi), theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-09, atol=1e-12)
    d2 = TwoModeQuadratureCorrelation(theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    d2.update(psi)
    np.testing.assert_allclose(d2.data, d_ket.data, rtol=1e-09, atol=1e-12)
    d3 = TwoModeQuadratureCorrelation(theta1=0.37, theta2=0.73, extent=extent, steps=steps)
    d3.update(ket2dm(psi))
    np.testing.assert_allclose(d3.data, d_rho.data, rtol=1e-09, atol=1e-12)

def test_qsc_r2_ho_prob_update_ket_input_s3_10():
    omega = 1.0
    extent = [-3.0, 3.0]
    steps = 25
    psi_np = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(psi_np, dims=[[2], [1]])
    dist = HarmonicOscillatorProbabilityFunction(rho=psi, omega=omega, extent=extent, steps=steps)
    assert np.max(np.abs(dist.data.imag)) < 1e-10
    assert np.min(dist.data.real) >= -1e-12
    dist2 = HarmonicOscillatorProbabilityFunction(rho=ket2dm(psi), omega=omega, extent=extent, steps=steps)
    np.testing.assert_allclose(dist.data, dist2.data, rtol=1e-09, atol=1e-12)
