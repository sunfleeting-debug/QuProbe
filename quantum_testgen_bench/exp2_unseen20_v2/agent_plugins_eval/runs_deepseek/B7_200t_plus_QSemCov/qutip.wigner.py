# === Segment 0 ===
import numpy as np
import pytest
import scipy.linalg as la
import scipy.special
import qutip
from qutip import Qobj, jmat, ket2dm, basis, coherent, fock, sigmax, sigmay, sigmaz
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _par_wig_eval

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

def _complex_unitary(d=3, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_wigner_complex_rho_and_bra_s0_1():
    rho = _complex_rho(3, seed=11)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W1 = wigner(rho, xvec, yvec, method='clenshaw')
    W2 = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W1, W2, rtol=1e-06, atol=1e-07)
    psi = _complex_ket(3, seed=13)
    Wk = wigner(psi, xvec, yvec, method='clenshaw')
    Wb = wigner(psi.dag(), xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(Wk, Wb, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_sparse_matches_dense_s0_2():
    rho = _complex_rho(3, seed=17)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    Wd = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    Ws = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(Wd, Ws, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_fft_offset_notimplemented_s0_3():
    psi = _complex_ket(2, seed=29)
    xvec = np.linspace(-1.0, 1.0, 8)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r1_wigner_parfor_laguerre_sparse_s0_4():
    rho = _complex_rho(3, seed=37)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_ser = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    W_par = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    np.testing.assert_allclose(W_ser, W_par, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_class_matches_function_s0_5():
    rho = _complex_rho(3, seed=43)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    Qf = qfunc(rho, xvec, yvec)
    Qc = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Qf, Qc, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_memory_fallback_warning_s0_6():
    rho = _complex_rho(3, seed=47)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    Q_ref = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q, Q_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_check_state_errors_s0_7():
    with pytest.raises(TypeError):
        _qfunc_check_state('not a qobj')
    A = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError):
        _qfunc_check_state(A)
    psi = Qobj(np.array([1, 0, 0, 0], dtype=complex).reshape(4, 1), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(psi)

def test_qsc_r1_qfunc_check_coordinates_errors_s0_8():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.array([[1.0]]), np.array([1.0]))
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.array([1.0]), np.array([[1.0]]))

def test_qsc_r1_qfunc_coherent_grid_values_s0_9():
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out0 = grid(0, 1)
    x, y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    expected = np.exp(-0.5 * (x * x + y * y))
    np.testing.assert_allclose(out0[:, :, 0], expected, rtol=1e-06, atol=1e-07)
    out1 = grid(1, 2)
    alpha = x - 1j * y
    np.testing.assert_allclose(out1[:, :, 0], alpha * expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_cutoff_branch_s0_10():
    d = 6
    psi = _complex_ket(d, seed=53)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    Q = qfunc(psi, xvec, yvec, cutoff=3)
    assert Q.shape == (4, 4)
    assert np.all(np.isfinite(Q))

def test_qsc_r1_spin_q_function_ket_and_bra_s0_11():
    psi = _complex_ket(3, seed=61)
    theta = np.linspace(0.1, np.pi - 0.1, 4)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    Qk, _, _ = spin_q_function(psi, theta, phi)
    Qb, _, _ = spin_q_function(psi.dag(), theta, phi)
    np.testing.assert_allclose(Qk, Qb, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_wigner_ket_and_bra_s0_12():
    psi = _complex_ket(3, seed=71)
    theta = np.linspace(0.1, np.pi - 0.1, 4)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    Wk, _, _ = spin_wigner(psi, theta, phi)
    Wb, _, _ = spin_wigner(psi.dag(), theta, phi)
    np.testing.assert_allclose(Wk, Wb, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rho_kq_values_s0_13():
    rho = ket2dm(basis(2, 0))
    v = _rho_kq(rho, 0.5, 0, 0)
    np.testing.assert_allclose(v, 1.0 / np.sqrt(2), rtol=1e-06, atol=1e-07)
    psi = _complex_ket(2, seed=73)
    rho = ket2dm(psi)
    v10 = _rho_kq(rho, 0.5, 1, 0)
    j = 0.5
    data = rho.full()
    expected = 0j
    for m1 in np.arange(-j, j + 1):
        for m2 in np.arange(-j, j + 1):
            expected += (-1) ** (2 * j - 1 - m1 - m2) * np.sqrt(3 / 2) * qutip.utilities.clebsch(j, 1, j, -m1, 0, -m2) * data[int(j - m1), int(j - m2)]
    np.testing.assert_allclose(v10, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_transform_fullparity_and_bra_s0_14():
    psi = _complex_ket(2, seed=83)
    steps = 3
    W1 = wigner_transform(psi, 0.5, True, steps, ['x'])
    W2 = wigner_transform(psi.dag(), 0.5, True, steps, ['x'])
    np.testing.assert_allclose(W1, W2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rotation_matrix_unitary_s0_15():
    theta, phi = (0.37, 0.73)
    U = _rotation_matrix(theta, phi, 0.5)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    expected = la.expm(1j * phi * jmat(0.5, 'z').full()) @ la.expm(1j * theta * jmat(0.5, 'y').full())
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_kernelsu2_hermitian_s0_16():
    theta = np.array([0.37, 0.73])
    phi = np.array([0.11, 0.29])
    parity = _parity(2, 0.5)
    K = _kernelsu2(theta, phi, 2, 0.5, parity, False)
    assert K.shape == (4, 4)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-06, atol=1e-07)
    pari_full = _parity(4, 0.5)
    Kf = _kernelsu2(theta, phi, 2, 0.5, pari_full, True)
    np.testing.assert_allclose(Kf, Kf.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_angle_slice_s0_17():
    theta = np.array([[0.5, 1.0], [0.5, 1.0]])
    phi = np.array([[0.2, 0.4], [0.2, 0.4]])
    th, ph = _angle_slice(np.array(['x', 'y']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th[0], np.pi - theta[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ph[0], -phi[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(th[1], np.pi - theta[1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ph[1], np.pi - phi[1], rtol=1e-06, atol=1e-07)
    th2, ph2 = _angle_slice(np.array(['z']), theta[:1].copy(), phi[:1].copy())
    np.testing.assert_allclose(ph2[0], phi[0] + np.pi, rtol=1e-06, atol=1e-07)

def test_qsc_r1_osc_eigen_values_s0_18():
    pnts = np.array([0.0, 1.0, -1.0])
    A = _osc_eigen(3, pnts)
    assert A.shape == (3, 3)
    np.testing.assert_allclose(A[0], np.exp(-pnts ** 2 / 2) / np.pi ** 0.25, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(A[1], np.sqrt(2) * pnts * A[0], rtol=1e-06, atol=1e-07)
    A1 = _osc_eigen(1, pnts)
    assert A1.shape == (1, 3)

def test_qsc_r1_wig_laguerre_val_branches_s0_19():
    x = np.array([0.5, 1.0])
    y = _wig_laguerre_val(0, x, np.array([2.0]))
    np.testing.assert_allclose(y, 2.0, rtol=1e-06, atol=1e-07)
    y2 = _wig_laguerre_val(1, x, np.array([1.0, 2.0]))
    expected = 1.0 - 2.0 * (2.0 - x) / np.sqrt(2)
    np.testing.assert_allclose(y2, expected, rtol=1e-06, atol=1e-07)
    c = np.array([1.0, 2.0, 3.0])
    y3 = _wig_laguerre_val(2, x, c)
    assert y3.shape == x.shape
    assert np.all(np.isfinite(y3))

def test_qsc_r1_wigner_fourier_bra_s0_20():
    psi = _complex_ket(3, seed=97)
    xvec = np.linspace(-2.0, 2.0, 16)
    W_ket, yvec = _wigner_fourier(psi, xvec)
    W_bra, yvec2 = _wigner_fourier(psi.dag(), xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(yvec, yvec2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_fft_private_s0_21():
    psi = _complex_ket(3, seed=101)
    xvec = np.linspace(-2.0, 2.0, 16)
    W, yvec = _psi_wigner_fft(psi.full(), xvec)
    assert W.shape == (len(yvec), len(xvec))
    xpsi = np.dot(psi.full().T, _osc_eigen(3, xvec * np.sqrt(2) / np.sqrt(2)))
    W2, p = _wigner_fft(xpsi, xvec)
    assert W2.shape[0] == len(p)

def test_qsc_r1_wigner_clenshaw_offset_sparse_s0_22():
    rho = _complex_rho(3, seed=103)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    Wd = _wigner_clenshaw(rho, xvec, yvec, offset=1, sparse=False)
    Ws = _wigner_clenshaw(rho, xvec, yvec, offset=1, sparse=True)
    np.testing.assert_allclose(Wd, Ws, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_iterative_offset_s0_23():
    rho = _complex_rho(3, seed=107)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W = _wigner_iterative(rho, xvec, yvec, offset=1)
    assert W.shape == (5, 5)
    assert np.isrealobj(W)

def test_qsc_r1_wigner_laguerre_sparse_parfor_s0_24():
    rho = _complex_rho(3, seed=109)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_ser = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), False, offset=0)
    W_par = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), True, offset=0)
    np.testing.assert_allclose(W_ser, W_par, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_iterative_single_cutoff_s0_25():
    psi = _complex_ket(6, seed=113)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = _qfunc_iterative_single(psi.full().ravel(), grid, np.sqrt(2), cutoff=3)
    assert out.shape == (4, 4)
    assert np.all(out >= -1e-12)

# === Segment 1 ===
import numpy as np
import pytest
import scipy.linalg as la
import scipy.special
import qutip
from qutip import Qobj, jmat, ket2dm, basis, coherent, fock, sigmax, sigmay, sigmaz
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _par_wig_eval

def _trapz(y, x=None, axis=-1):
    """NumPy 2.x compatible trapezoid integration."""
    if hasattr(np, 'trapezoid'):
        return np.trapezoid(y, x=x, axis=axis)
    return np.trapz(y, x=x, axis=axis)

def _complex_ket_s1(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s1(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s1(d=3, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_wigner_methods_agree_complex_ket_s1_1():
    psi = _complex_ket_s1(3, seed=7)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_iter = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    W_clen = wigner(psi, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_iter, W_lag, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_iter, W_clen, rtol=1e-06, atol=1e-07)
    assert np.isrealobj(W_iter)
    xf = np.linspace(-6, 6, 61)
    yf = np.linspace(-6, 6, 61)
    Wf = wigner(psi, xf, yf, method='clenshaw')
    integral = _trapz(_trapz(Wf, yf, axis=0), xf)
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.01)

def test_qsc_r1_wigner_invalid_method_and_type_s1_2():
    psi = _complex_ket_s1(2, seed=31)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, yvec, method='bogus')
    with pytest.raises((TypeError, AttributeError)):
        wigner('not a qobj', xvec, yvec)

def test_qsc_r1_qfunc_ket_and_rho_agree_s1_3():
    psi = _complex_ket_s1(3, seed=41)
    rho = ket2dm(psi)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    Qk = qfunc(psi, xvec, yvec)
    Qr = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Qk, Qr, rtol=1e-06, atol=1e-07)
    assert np.all(Qk >= -1e-12)
    xf = np.linspace(-6, 6, 61)
    yf = np.linspace(-6, 6, 61)
    Qf = qfunc(psi, xf, yf)
    integral = _trapz(_trapz(Qf, yf, axis=0), xf)
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.01)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.linalg as la
from scipy.special import binom, factorial, genlaguerre
import qutip
from qutip import Qobj, jmat, ket2dm, basis, sigmax, sigmay, sigmaz, qeye
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _parity, _kernelsu2, _rotation_matrix, _angle_slice, _rho_kq, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single

def _complex_ket_s2(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s2(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _spin_rho(j, seed=7):
    """Complex non-diagonal spin-j density matrix (dim 2j+1)."""
    d = int(2 * j + 1)
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_qsc_r2_spin_q_function_complex_offdiag_phase_s2_1():
    """
    L1014 in spin_q_function: the off-diagonal term
        sqrt(binom(2j, j+m1)) * sqrt(binom(2j, j+m2)) * cos^(...) * sin^(...)
        * (exp(1j*(m1-m2)*PHI) * rho[j-m1, j-m2] + exp(1j*(m2-m1)*PHI) * rho[j-m2, j-m1])
    must be exercised with a genuinely complex, non-diagonal rho so that the
    imaginary phase exp(1j*(m1-m2)*PHI) is non-trivial and quantitatively
    verified against an independent first-principles reference.
    """
    j = 1.0
    rho = _spin_rho(j, seed=11)
    data = rho.full()
    assert np.max(np.abs(data.imag)) > 0.001, 'rho must have complex off-diagonals'
    theta = np.linspace(0.2, np.pi - 0.2, 5)
    phi = np.linspace(0.1, 2 * np.pi - 0.1, 6)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    J = rho.shape[0]
    jj = (J - 1) / 2
    TH, PH = np.meshgrid(theta, phi)
    Qref = np.zeros_like(TH, dtype=complex)
    ms = np.arange(-jj, jj + 1)
    for m1 in ms:
        for m2 in ms:
            i1 = int(jj - m1)
            i2 = int(jj - m2)
            coeff = np.sqrt(binom(2 * jj, jj + m1)) * np.sqrt(binom(2 * jj, jj + m2)) * np.cos(TH / 2) ** (2 * jj + m1 + m2) * np.sin(TH / 2) ** (2 * jj - m1 - m2)
            Qref += coeff * np.exp(1j * (m1 - m2) * PH) * data[i1, i2]
    Qref = Qref.real
    np.testing.assert_allclose(Q, Qref, rtol=1e-10, atol=1e-12)
    Qdiag = np.zeros_like(TH, dtype=complex)
    for m1 in ms:
        i1 = int(jj - m1)
        Qdiag += binom(2 * jj, jj + m1) * np.cos(TH / 2) ** (2 * (jj + m1)) * np.sin(TH / 2) ** (2 * (jj - m1)) * data[i1, i1]
    Qdiag = Qdiag.real
    assert np.max(np.abs(Q - Qdiag)) > 0.001, 'off-diagonal L1014 term must contribute non-trivially'
    assert np.max(np.abs(Q[:, 0] - Q[:, -1])) > 0.0001

def test_qsc_r2_spin_q_function_ket_and_bra_paths_s2_2():
    """spin_q_function must project kets/bras to density matrices."""
    j = 0.5
    d = 2
    rng = np.random.default_rng(3)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    ket = Qobj(v.reshape(d, 1), dims=[[d], [1]])
    bra = ket.dag()
    theta = np.linspace(0.3, np.pi - 0.3, 4)
    phi = np.linspace(0.2, 2 * np.pi - 0.2, 4)
    Qk, TH, PH = spin_q_function(ket, theta, phi)
    Qb, _, _ = spin_q_function(bra, theta, phi)
    Qr, _, _ = spin_q_function(ket2dm(ket), theta, phi)
    np.testing.assert_allclose(Qk, Qr, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Qb, Qr, rtol=1e-10, atol=1e-12)
    assert np.min(Qk) >= -1e-10

def test_qsc_r2_wigner_transform_invalid_type_raises_s2_3():
    """Line 79: non-ket/oper/bra input must raise TypeError."""

    class _Fake:
        type = 'super'
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(_Fake(), 0.5, False, 3, ['z'])

def test_qsc_r2_wigner_invalid_type_raises_s2_4():
    """Line 251: invalid Qobj type must raise TypeError."""

    class _Fake:
        type = 'super'
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(_Fake(), np.linspace(-1, 1, 3))

def test_qsc_r2_wigner_fft_method_and_offset_notimplemented_s2_5():
    """
    Line 259: method='fft' returns _wigner_fourier output.
    Also verify offset>0 with fft returns NotImplementedError instance.
    """
    ket = _complex_ket_s2(3, seed=13)
    xvec = np.linspace(-2, 2, 8)
    W, yvec = wigner(ket, xvec, method='fft')
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))
    res = wigner(ket, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r2_wigner_methods_agree_on_complex_state_s2_6():
    """
    Differential cross-consistency: iterative, laguerre, clenshaw must agree
    on a complex non-diagonal density matrix.
    """
    rho = _complex_rho_s2(3, seed=17)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    W_it = wigner(rho, xvec, yvec, method='iterative')
    W_lag = wigner(rho, xvec, yvec, method='laguerre')
    W_cl = wigner(rho, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_it, W_lag, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_it, W_cl, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_bra_and_ket_equivalence_s2_7():
    """wigner on ket and bra must match wigner on the projected density matrix."""
    ket = _complex_ket_s2(3, seed=19)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_ket = wigner(ket, xvec, yvec, method='clenshaw')
    W_bra = wigner(ket.dag(), xvec, yvec, method='clenshaw')
    W_dm = wigner(ket2dm(ket), xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(W_bra, W_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_invalid_method_raises_s2_8():
    ket = _complex_ket_s2(2, seed=21)
    xvec = np.linspace(-1, 1, 3)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(ket, xvec, method='bogus')

def test_qsc_r2_qfunc_call_ket_branch_s2_9():
    """
    Line 828: QFunc.__call__ with a ket must use the _single path and match
    the iterative qfunc reference.
    """
    ket = _complex_ket_s2(3, seed=23)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    qf = QFunc(xvec, yvec)
    Q_ket = qf(ket)
    Q_ref = qfunc(ket, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_ref, rtol=1e-08, atol=1e-10)
    assert np.min(Q_ket) >= -1e-12

def test_qsc_r2_qfunc_call_operator_branch_s2_10():
    """QFunc.__call__ with a density matrix must use the eigendecomposition path."""
    rho = _complex_rho_s2(3, seed=29)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    qf = QFunc(xvec, yvec)
    Q_op = qf(rho)
    Q_ref = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_op, Q_ref, rtol=1e-08, atol=1e-10)

def test_qsc_r2_qfunc_ket_vs_dm_consistency_s2_11():
    """QFunc on ket and on its density matrix must agree."""
    ket = _complex_ket_s2(3, seed=31)
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    qf = QFunc(xvec, yvec)
    Q_ket = qf(ket)
    Q_dm = qf(ket2dm(ket))
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_clenshaw_sparse_matches_dense_s2_12():
    """Sparse and dense clenshaw paths must agree on a complex density matrix."""
    rho = _complex_rho_s2(3, seed=37)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_laguerre_sparse_matches_dense_s2_13():
    """Sparse and dense laguerre paths must agree."""
    rho = _complex_rho_s2(3, seed=41)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_dense = wigner(rho, xvec, yvec, method='laguerre')
    rho_sp = Qobj(rho.full(), dims=rho.dims).to('csr')
    W_sparse = wigner(rho_sp, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_offset_consistency_s2_14():
    """
    offset shifts the Fock basis; verify iterative and clenshaw agree with
    offset > 0 on a complex density matrix.
    """
    rho = _complex_rho_s2(3, seed=43)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_it = wigner(rho, xvec, yvec, method='iterative', offset=1)
    W_cl = wigner(rho, xvec, yvec, method='clenshaw', offset=1)
    np.testing.assert_allclose(W_it, W_cl, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_fourier_ket_and_operator_s2_15():
    """_wigner_fourier must handle ket, bra, and operator inputs."""
    ket = _complex_ket_s2(3, seed=47)
    xvec = np.linspace(-2, 2, 8)
    W_ket, yvec = _wigner_fourier(ket, xvec)
    W_bra, yvec_b = _wigner_fourier(ket.dag(), xvec)
    W_op, yvec_o = _wigner_fourier(ket2dm(ket), xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_ket, W_op, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(yvec, yvec_b, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(yvec, yvec_o, rtol=1e-10, atol=1e-12)

def test_qsc_r2_osc_eigen_orthonormality_s2_16():
    """_osc_eigen must produce orthonormal harmonic oscillator eigenfunctions."""
    N = 4
    pnts = np.linspace(-4, 4, 200)
    A = _osc_eigen(N, pnts)
    assert A.shape == (N, len(pnts))
    dp = pnts[1] - pnts[0]
    gram = A @ A.T * dp
    np.testing.assert_allclose(gram, np.eye(N), rtol=0.001, atol=0.001)

def test_qsc_r2_wig_laguerre_val_small_lengths_s2_17():
    """_wig_laguerre_val must handle len(c) == 1, 2, and >2."""
    x = np.linspace(0, 2, 5)
    y1 = _wig_laguerre_val(0, x, np.array([2.0]))
    np.testing.assert_allclose(y1, 2.0 * np.ones_like(x))
    y2 = _wig_laguerre_val(1, x, np.array([1.0, 2.0]))
    assert y2.shape == x.shape
    y3 = _wig_laguerre_val(2, x, np.array([1.0, 2.0, 3.0]))
    assert y3.shape == x.shape
    assert np.all(np.isfinite(y3))

def test_qsc_r2_parity_and_rotation_matrix_s2_18():
    """_parity and _rotation_matrix must produce finite, well-formed matrices."""
    for j in (0.5, 1.0):
        d = int(2 * j + 1)
        P = _parity(d, j)
        assert P.shape == (d, d)
        assert np.all(np.isfinite(P))
    R = _rotation_matrix(0.3, 0.7, 0.5)
    assert R.shape == (2, 2)
    np.testing.assert_allclose(R @ R.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_kernelsu2_hermitian_s2_19():
    """_kernelsu2 must return a Hermitian kernel."""
    j = 0.5
    N = 1
    theta = np.array([0.4])
    phi = np.array([0.9])
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=False)
    assert K.shape == (2, 2)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_angle_slice_transformations_s2_20():
    """_angle_slice must transform theta/phi for x, y, z slices."""
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.3, 0.8]])
    th_x, ph_x = _angle_slice(np.array(['x']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_x, np.pi - theta)
    np.testing.assert_allclose(ph_x, -phi)
    th_y, ph_y = _angle_slice(np.array(['y']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_y, np.pi - theta)
    np.testing.assert_allclose(ph_y, np.pi - phi)
    th_z, ph_z = _angle_slice(np.array(['z']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_z, theta)
    np.testing.assert_allclose(ph_z, phi + np.pi)

def test_qsc_r2_spin_wigner_complex_state_s2_21():
    """spin_wigner must produce finite real output for a complex spin state."""
    j = 1.0
    rho = _spin_rho(j, seed=53)
    theta = np.linspace(0.2, np.pi - 0.2, 5)
    phi = np.linspace(0.1, 2 * np.pi - 0.1, 5)
    W, TH, PH = spin_wigner(rho, theta, phi)
    assert W.shape == TH.shape == PH.shape
    assert np.all(np.isfinite(W))
    d = int(2 * j + 1)
    rng = np.random.default_rng(59)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    ket = Qobj(v.reshape(d, 1), dims=[[d], [1]])
    W_ket, _, _ = spin_wigner(ket, theta, phi)
    W_dm, _, _ = spin_wigner(ket2dm(ket), theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rho_kq_trace_property_s2_22():
    """_rho_kq for k=0, q=0 must equal Tr(rho)/sqrt(2j+1)."""
    j = 1.0
    rho = _spin_rho(j, seed=61)
    val = _rho_kq(rho, j, 0, 0)
    expected = rho.tr() / np.sqrt(2 * j + 1)
    np.testing.assert_allclose(val, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_qfunc_check_state_errors_s2_23():
    """_qfunc_check_state must reject invalid inputs."""
    with pytest.raises(TypeError, match='state must be Qobj'):
        _qfunc_check_state('not a qobj')
    rng = np.random.default_rng(67)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    bad = Qobj(A, dims=[[2], [2]])
    with pytest.raises(ValueError, match='state must be a ket or density matrix'):
        _qfunc_check_state(bad)
    ket2 = Qobj(np.array([1, 0, 0, 0]).reshape(4, 1), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError, match='state must not have tensor structure'):
        _qfunc_check_state(ket2)

def test_qsc_r2_qfunc_check_coordinates_errors_s2_24():
    """_qfunc_check_coordinates must reject scalars and non-1D arrays."""
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.array([1.0]), None)
    with pytest.raises(ValueError, match='must be 1D'):
        _qfunc_check_coordinates(np.zeros((2, 2)), np.array([1.0]))

def test_qsc_r2_qfunc_memory_error_s2_25():
    """QFunc must raise MemoryError when precompute exceeds allowed memory."""
    xvec = np.linspace(-1, 1, 20)
    yvec = np.linspace(-1, 1, 20)
    qf = QFunc(xvec, yvec, memory=0.001)
    ket = _complex_ket_s2(3, seed=71)
    with pytest.raises(MemoryError):
        qf(ket)

def test_qsc_r2_qfunc_iterative_single_cutoff_path_s2_26():
    """_qfunc_iterative_single must handle vector length > cutoff."""
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 4)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    rng = np.random.default_rng(73)
    v = rng.normal(size=6) + 1j * rng.normal(size=6)
    v = v / np.linalg.norm(v)
    out = _qfunc_iterative_single(v, grid, np.sqrt(2), cutoff=3)
    assert out.shape == (4, 4)
    assert np.all(np.isfinite(out))
    assert np.min(out) >= -1e-12

def test_qsc_r2_qfunc_coherent_grid_cutoff_path_s2_27():
    """_QFuncCoherentGrid must handle cutoff boundary in __call__."""
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 5, cutoff=2)
    assert out.shape == (3, 3, 5)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out[:, :, 0], grid.prefactor, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_fft_psi_roundtrip_s2_28():
    """_psi_wigner_fft must return a real Wigner array and a yvec."""
    ket = _complex_ket_s2(3, seed=79)
    xvec = np.linspace(-2, 2, 8)
    W, yvec = _psi_wigner_fft(ket.full(), xvec)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))
    assert np.isrealobj(W)

def test_qsc_r2_wigner_fft_internal_s2_29():
    """_wigner_fft must return a real array and momentum grid."""
    rng = np.random.default_rng(83)
    psi = rng.normal(size=(1, 8)) + 1j * rng.normal(size=(1, 8))
    xvec = np.linspace(-2, 2, 8)
    w, p = _wigner_fft(psi, xvec)
    assert w.shape[0] == len(p)
    assert np.all(np.isfinite(w))
    assert np.isrealobj(w)
