# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, ket2dm, isket, state_number_index
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction
from scipy.special import hermite, factorial

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _ho_wf_ref(n, x, omega=1.0):
    """Reference harmonic oscillator wavefunction (n-th Fock state)."""
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), np.sqrt(omega) * x)

def test_qsc_r1_distribution_init_and_attributes_s0_1():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(-1, 1, 4)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    np.testing.assert_allclose(d.data, data)
    assert len(d.xvecs) == 2
    np.testing.assert_allclose(d.xvecs[0], xvecs[0])
    np.testing.assert_allclose(d.xvecs[1], xvecs[1])
    assert d.xlabels == xlabels

def test_qsc_r1_distribution_defaults_s0_2():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_qsc_r1_distribution_visualize_not_implemented_3d_s0_3():
    data = np.zeros((2, 2, 2))
    xvecs = [np.linspace(0, 1, 2)] * 3
    xlabels = ['a', 'b', 'c']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_qsc_r1_tmqc_init_attributes_s0_4():
    t = TwoModeQuadratureCorrelation(theta1=0.3, theta2=0.7, extent=[[-2, 2], [-3, 3]], steps=11)
    assert t.theta1 == 0.3
    assert t.theta2 == 0.7
    assert len(t.xvecs) == 2
    assert len(t.xvecs[0]) == 11
    assert len(t.xvecs[1]) == 11
    np.testing.assert_allclose(t.xvecs[0][0], -2.0)
    np.testing.assert_allclose(t.xvecs[0][-1], 2.0)
    np.testing.assert_allclose(t.xvecs[1][0], -3.0)
    np.testing.assert_allclose(t.xvecs[1][-1], 3.0)
    assert t.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']

def test_qsc_r1_tmqc_update_psi_vacuum_s0_5():
    """For |00> the quadrature distribution is |k0(x1) k0(x2)|^2."""
    N = 2
    psi = Qobj(np.array([[1.0], [0.0], [0.0], [0.0]], dtype=complex), dims=[[N, N], [1, 1]])
    t = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=[[-2, 2], [-2, 2]], steps=9)
    X1, X2 = np.meshgrid(t.xvecs[0], t.xvecs[1])
    k0 = np.exp(-X1 ** 2 / 2.0) / np.pi ** 0.25
    k0b = np.exp(-X2 ** 2 / 2.0) / np.pi ** 0.25
    expected = np.abs(k0 * k0b) ** 2
    np.testing.assert_allclose(t.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tmqc_update_psi_complex_phase_s0_6():
    """Complex phase statevector: verify exact |p|^2 with theta phases."""
    N = 2
    psi_vec = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.0, 0.0], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(4, 1), dims=[[N, N], [1, 1]])
    theta1, theta2 = (0.37, 0.73)
    t = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, extent=[[-2, 2], [-2, 2]], steps=7)
    X1, X2 = np.meshgrid(t.xvecs[0], t.xvecs[1])
    p = np.zeros_like(X1, dtype=complex)
    for n1 in range(N):
        kn1 = np.exp(-1j * theta1 * n1) / np.sqrt(np.sqrt(np.pi) * 2 ** n1 * factorial(n1)) * np.exp(-X1 ** 2 / 2.0) * np.polyval(hermite(n1), X1)
        for n2 in range(N):
            kn2 = np.exp(-1j * theta2 * n2) / np.sqrt(np.sqrt(np.pi) * 2 ** n2 * factorial(n2)) * np.exp(-X2 ** 2 / 2.0) * np.polyval(hermite(n2), X2)
            i = state_number_index([N, N], [n1, n2])
            p += kn1 * kn2 * psi_vec[i]
    np.testing.assert_allclose(t.data, np.abs(p) ** 2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tmqc_update_rho_complex_s0_7():
    """Complex mixed density matrix: verify exact complex p output."""
    N = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[N, N], [N, N]])
    theta1, theta2 = (0.37, 0.73)
    t = TwoModeQuadratureCorrelation(state=rho, theta1=theta1, theta2=theta2, extent=[[-2, 2], [-2, 2]], steps=6)
    X1, X2 = np.meshgrid(t.xvecs[0], t.xvecs[1])
    M1 = np.zeros((N, N, len(t.xvecs[0]), len(t.xvecs[1])), dtype=complex)
    M2 = np.zeros((N, N, len(t.xvecs[0]), len(t.xvecs[1])), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = np.exp(-1j * theta1 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = np.exp(-1j * theta2 * (m - n)) / np.sqrt(np.pi * 2 ** (m + n) * factorial(n) * factorial(m)) * np.exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    p = np.zeros_like(X1, dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = state_number_index([N, N], [n1, n2])
            for p1 in range(N):
                for p2 in range(N):
                    j = state_number_index([N, N], [p1, p2])
                    p += M1[n1, p1] * M2[n2, p2] * rho_mat[i, j]
    np.testing.assert_allclose(t.data, p, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tmqc_update_rho_equals_psi_for_pure_s0_8():
    """For a pure state, update_rho should match update_psi (|p|^2)."""
    N = 2
    psi_vec = np.array([0.5, 0.5j, 0.5, -0.5], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(4, 1), dims=[[N, N], [1, 1]])
    rho = ket2dm(psi)
    t_psi = TwoModeQuadratureCorrelation(state=psi, theta1=0.2, theta2=0.4, extent=[[-2, 2], [-2, 2]], steps=6)
    t_rho = TwoModeQuadratureCorrelation(state=rho, theta1=0.2, theta2=0.4, extent=[[-2, 2], [-2, 2]], steps=6)
    np.testing.assert_allclose(t_rho.data, t_psi.data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tmqc_update_method_dispatch_s0_9():
    """update() should dispatch to update_psi for kets and update_rho for rho."""
    N = 2
    psi = Qobj(np.array([[1.0], [0.0], [0.0], [0.0]], dtype=complex), dims=[[N, N], [1, 1]])
    t = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-1, 1], [-1, 1]], steps=5)
    t.update(psi)
    data_ket = t.data.copy()
    t.update(ket2dm(psi))
    np.testing.assert_allclose(t.data, data_ket, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_wavefunction_init_attributes_s0_10():
    wf = HarmonicOscillatorWaveFunction(omega=2.0, extent=[-3, 3], steps=21)
    assert wf.omega == 2.0
    assert len(wf.xvecs) == 1
    assert len(wf.xvecs[0]) == 21
    np.testing.assert_allclose(wf.xvecs[0][0], -3.0)
    np.testing.assert_allclose(wf.xvecs[0][-1], 3.0)
    assert wf.xlabels == ['$x$']

def test_qsc_r1_ho_wavefunction_ground_state_s0_11():
    """Ground state wavefunction should match reference."""
    psi = Qobj(np.array([[1.0], [0.0], [0.0]], dtype=complex), dims=[[3], [1]])
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=31)
    x = wf.xvecs[0]
    expected = _ho_wf_ref(0, x, omega=1.0)
    np.testing.assert_allclose(wf.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_wavefunction_complex_superposition_s0_12():
    """Complex superposition: verify exact complex wavefunction."""
    psi_vec = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.0], dtype=complex)
    psi_vec = psi_vec / np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(3, 1), dims=[[3], [1]])
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-3, 3], steps=25)
    x = wf.xvecs[0]
    expected = np.zeros_like(x, dtype=complex)
    for n in range(3):
        expected += _ho_wf_ref(n, x, omega=1.0) * psi_vec[n]
    np.testing.assert_allclose(wf.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_wavefunction_omega_scaling_s0_13():
    """omega scaling: verify omega^0.25 factor and x scaling."""
    psi = Qobj(np.array([[1.0], [0.0]], dtype=complex), dims=[[2], [1]])
    wf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-2, 2], steps=15)
    wf2 = HarmonicOscillatorWaveFunction(psi=psi, omega=4.0, extent=[-2, 2], steps=15)
    x = wf1.xvecs[0]
    np.testing.assert_allclose(wf2.data, 4.0 ** 0.25 * wf1.data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_wavefunction_update_method_s0_14():
    psi = Qobj(np.array([[0.0], [1.0]], dtype=complex), dims=[[2], [1]])
    wf = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-2, 2], steps=11)
    wf.update(psi)
    x = wf.xvecs[0]
    expected = _ho_wf_ref(1, x, omega=1.0)
    np.testing.assert_allclose(wf.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_prob_init_attributes_s0_15():
    pf = HarmonicOscillatorProbabilityFunction(omega=1.5, extent=[-2, 2], steps=17)
    assert pf.omega == 1.5
    assert len(pf.xvecs) == 1
    assert len(pf.xvecs[0]) == 17
    assert pf.xlabels == ['$x$']

def test_qsc_r1_ho_prob_ground_state_s0_16():
    """Ground state probability should be |psi_0|^2."""
    rho = ket2dm(Qobj(np.array([[1.0], [0.0], [0.0]], dtype=complex), dims=[[3], [1]]))
    pf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-3, 3], steps=31)
    x = pf.xvecs[0]
    expected = np.abs(_ho_wf_ref(0, x, omega=1.0)) ** 2
    np.testing.assert_allclose(pf.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_prob_complex_mixed_state_s0_17():
    """Complex mixed state: verify exact probability function."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[3], [3]])
    pf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-2, 2], steps=13)
    x = pf.xvecs[0]
    expected = np.zeros_like(x, dtype=complex)
    for m in range(3):
        k_m = (1.0 / np.pi) ** 0.25 / np.sqrt(2 ** m * factorial(m)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(m), x)
        for n in range(3):
            k_n = (1.0 / np.pi) ** 0.25 / np.sqrt(2 ** n * factorial(n)) * np.exp(-x ** 2 / 2.0) * np.polyval(hermite(n), x)
            expected += np.conjugate(k_n) * k_m * rho_mat[m, n]
    np.testing.assert_allclose(pf.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_prob_update_method_s0_18():
    rho = ket2dm(Qobj(np.array([[0.0], [1.0]], dtype=complex), dims=[[2], [1]]))
    pf = HarmonicOscillatorProbabilityFunction(omega=1.0, extent=[-2, 2], steps=11)
    pf.update(rho)
    x = pf.xvecs[0]
    expected = np.abs(_ho_wf_ref(1, x, omega=1.0)) ** 2
    np.testing.assert_allclose(pf.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_prob_omega_scaling_s0_19():
    """omega scaling: verify omega^0.5 factor in probability."""
    rho = ket2dm(Qobj(np.array([[1.0], [0.0]], dtype=complex), dims=[[2], [1]]))
    pf1 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-2, 2], steps=15)
    pf2 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=4.0, extent=[-2, 2], steps=15)
    np.testing.assert_allclose(pf2.data, 4.0 ** 0.5 * pf1.data, rtol=1e-10, atol=1e-12)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, ket2dm, isket, state_number_index
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction
from scipy.special import hermite, factorial

def _complex_ket_s1(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s1(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _ho_wf_ref_s1(n, x, omega=1.0):
    """Reference harmonic oscillator wavefunction (n-th Fock state)."""
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), np.sqrt(omega) * x)

def test_qsc_r1_ho_prob_ket_input_s1_1():
    """Ket input should be converted to density matrix internally."""
    psi = Qobj(np.array([[0.0], [1.0]], dtype=complex), dims=[[2], [1]])
    pf = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-2, 2], steps=15)
    x = pf.xvecs[0]
    expected = np.abs(_ho_wf_ref_s1(1, x, omega=1.0)) ** 2
    np.testing.assert_allclose(pf.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ho_prob_update_complex_conjugate_distinguishing_s1_2():
    """Q-SemCov AIC-COLLAPSED obligation for L532 in
    HarmonicOscillatorProbabilityFunction.update:

        self.data += np.conjugate(k_n) * k_m * rho.full()[m, n]

    Use a genuinely complex (non-real, non-symmetric) density matrix so that
    np.conjugate is NOT the identity, and assert the resulting probability
    distribution matches the exact reference built from the same formula.
    """
    rng = np.random.default_rng(1234)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_arr = A @ A.conj().T
    rho_arr = rho_arr / np.trace(rho_arr)
    assert np.max(np.abs(rho_arr.imag)) > 0.001
    rho = Qobj(rho_arr, dims=[[d], [d]])
    omega = 1.0
    extent = [-2.0, 2.0]
    steps = 21
    pf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    x = pf.xvecs[0]
    wfs = np.array([_ho_wf_ref_s1(n, x, omega=omega) for n in range(d)])
    expected = np.zeros_like(x, dtype=complex)
    for m in range(d):
        for n in range(d):
            expected += np.conjugate(wfs[n]) * wfs[m] * rho_arr[m, n]
    np.testing.assert_allclose(pf.data, expected.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(expected.imag, 0.0, atol=1e-10)
    pf2 = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=extent, steps=steps)
    pf2.update(rho)
    np.testing.assert_allclose(pf2.data, expected.real, rtol=1e-10, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, ket2dm, tensor, qeye, sigmax, sigmay, sigmaz
from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction, TwoModeQuadratureCorrelation

def _complex_ket_s2(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s2(d=3, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _hermite_wavefunction_ref(n, x, omega=1.0):
    """Reference harmonic oscillator eigenfunction (n-th Fock state)."""
    from scipy.special import hermite, factorial
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), np.sqrt(omega) * x)

def test_qsc_r2_ho_prob_complex_offdiagonal_conjugate_s2_1():
    """
    Line 532: self.data += np.conjugate(k_n) * k_m * rho.full()[m, n]

    Use a complex, non-diagonal density matrix so that np.conjugate(k_n)
    is NOT the identity (k_n is real here, but the *rho* off-diagonals are
    complex).  The key semantic check: the result must be real and equal to
    the first-principles reference sum over m,n of k_m k_n rho[m,n].
    """
    d = 3
    rho = _complex_rho_s2(d=d, seed=11)
    rho_np = rho.full()
    assert np.max(np.abs(rho_np.imag)) > 0.001
    assert np.max(np.abs(rho_np - np.diag(np.diag(rho_np)))) > 0.001
    x = np.linspace(-3.0, 3.0, 25)
    omega = 1.0
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=omega, extent=[-3.0, 3.0], steps=25)
    ks = np.array([_hermite_wavefunction_ref(n, x, omega) for n in range(d)])
    ref = np.zeros_like(x, dtype=complex)
    for m in range(d):
        for n in range(d):
            ref += ks[m] * ks[n] * rho_np[m, n]
    np.testing.assert_allclose(dist.data, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-10)

def test_qsc_r2_ho_prob_ket_vs_rho_consistency_s2_2():
    """update(ket) must equal update(ket2dm(ket)) for a complex ket."""
    psi = _complex_ket_s2(d=3, seed=5)
    rho = ket2dm(psi)
    x = np.linspace(-2.5, 2.5, 21)
    d_ket = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-2.5, 2.5], steps=21)
    d_rho = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-2.5, 2.5], steps=21)
    np.testing.assert_allclose(d_ket.data, d_rho.data, rtol=1e-06, atol=1e-07)
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-2.5, 2.5], steps=21)
    np.testing.assert_allclose(d_ket.data, np.abs(wf.data) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ho_prob_omega_scaling_s2_3():
    """Changing omega must change the distribution (non-trivial scaling)."""
    psi = _complex_ket_s2(d=2, seed=3)
    d1 = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-3.0, 3.0], steps=31)
    d2 = HarmonicOscillatorProbabilityFunction(rho=psi, omega=2.0, extent=[-3.0, 3.0], steps=31)
    assert not np.allclose(d1.data, d2.data)
    assert np.all(d1.data.real >= -1e-10)
    assert np.all(d2.data.real >= -1e-10)

def test_qsc_r2_ho_wavefunction_complex_ket_s2_4():
    """Wavefunction of a complex superposition must match reference."""
    d = 3
    psi = _complex_ket_s2(d=d, seed=13)
    x = np.linspace(-3.0, 3.0, 25)
    omega = 1.0
    wf = HarmonicOscillatorWaveFunction(psi=psi, omega=omega, extent=[-3.0, 3.0], steps=25)
    ref = np.zeros_like(x, dtype=complex)
    for n in range(d):
        ref += _hermite_wavefunction_ref(n, x, omega) * psi.full()[n, 0]
    np.testing.assert_allclose(wf.data, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(wf.data.imag)) > 0.001

def test_qsc_r2_two_mode_quadrature_psi_s2_5():
    """TwoModeQuadratureCorrelation.update_psi on a complex 2-mode ket."""
    N = 2
    rng = np.random.default_rng(21)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(N * N, 1), dims=[[N, N], [1, 1]])
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=0.3, theta2=0.7, extent=[[-2.0, 2.0], [-2.0, 2.0]], steps=15)
    assert dist.data.shape == (15, 15)
    np.testing.assert_allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-10)
    assert np.max(dist.data.real) > 1e-06

def test_qsc_r2_two_mode_quadrature_rho_matches_psi_s2_6():
    """update_rho(ket2dm(psi)) must equal update_psi(psi)."""
    N = 2
    rng = np.random.default_rng(22)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(N * N, 1), dims=[[N, N], [1, 1]])
    rho = ket2dm(psi)
    d_psi = TwoModeQuadratureCorrelation(state=psi, theta1=0.2, theta2=0.5, extent=[[-2.0, 2.0], [-2.0, 2.0]], steps=15)
    d_rho = TwoModeQuadratureCorrelation(state=rho, theta1=0.2, theta2=0.5, extent=[[-2.0, 2.0], [-2.0, 2.0]], steps=15)
    np.testing.assert_allclose(d_psi.data, d_rho.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_two_mode_quadrature_theta_dependence_s2_7():
    """Changing theta1/theta2 must change the distribution for a complex ket."""
    N = 2
    rng = np.random.default_rng(23)
    v = rng.normal(size=N * N) + 1j * rng.normal(size=N * N)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(N * N, 1), dims=[[N, N], [1, 1]])
    d1 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=[[-2.0, 2.0], [-2.0, 2.0]], steps=15)
    d2 = TwoModeQuadratureCorrelation(state=psi, theta1=0.4, theta2=0.9, extent=[[-2.0, 2.0], [-2.0, 2.0]], steps=15)
    assert not np.allclose(d1.data, d2.data)

def test_qsc_r2_distribution_visualize_3d_raises_s2_8():
    """3D distribution must raise NotImplementedError."""
    data = np.zeros((2, 2, 2))
    dist = Distribution(data=data, xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        dist.visualize()

def test_qsc_r2_distribution_defaults_s2_9():
    """Default constructor must produce empty data and empty xvecs."""
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, ket2dm, tensor, qeye, sigmax, sigmay, sigmaz
from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction, TwoModeQuadratureCorrelation

def _complex_ket_s3(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s3(d=3, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _hermite_wavefunction_ref_s3(n, x, omega=1.0):
    """Reference harmonic oscillator eigenfunction (n-th Fock state)."""
    from scipy.special import hermite, factorial
    norm = (omega / np.pi) ** 0.25 / np.sqrt(2.0 ** n * factorial(n))
    return norm * np.exp(-omega * x ** 2 / 2.0) * np.polyval(hermite(n), np.sqrt(omega) * x)

def test_qsc_r2_distribution_visualize_3d_not_implemented_s3_1():
    """3D visualization must raise NotImplementedError."""
    rng = np.random.default_rng(43)
    data = rng.normal(size=(3, 4, 5))
    x0 = np.linspace(0, 1, 3)
    x1 = np.linspace(0, 1, 4)
    x2 = np.linspace(0, 1, 5)
    dist = Distribution(data=data, xvecs=[x0, x1, x2], xlabels=['x', 'y', 'z'])
    with pytest.raises(NotImplementedError):
        dist.visualize()
