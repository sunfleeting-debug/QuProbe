# === Segment 0 ===
import numpy as np
import pytest
import scipy.linalg as la
import scipy.special
import qutip
from qutip import Qobj, ket2dm, jmat, basis
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _par_wig_eval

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

def test_qsc_r1_wigner_complex_rho_methods_and_sparse_s0_1():
    rho = _complex_rho(3, seed=11)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_iter = wigner(rho, xvec, yvec, method='iterative')
    W_lag = wigner(rho, xvec, yvec, method='laguerre')
    W_clen = wigner(rho, xvec, yvec, method='clenshaw')
    W_clen_sp = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_iter, W_lag, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_iter, W_clen, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_clen, W_clen_sp, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_bra_input_equals_ket_s0_2():
    psi = _complex_ket(3, seed=13)
    bra = psi.dag()
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_fft_bra_s0_3():
    psi = _complex_ket(3, seed=23)
    xvec = np.linspace(-1.5, 1.5, 12)
    W_ket, yvec = wigner(psi, xvec, method='fft')
    W_bra, yvec_b = wigner(psi.dag(), xvec, method='fft')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(yvec, yvec_b, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_fft_offset_not_implemented_s0_4():
    psi = basis(3, 0)
    xvec = np.linspace(-1.0, 1.0, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r1_qfunc_class_matches_function_s0_5():
    rho = _complex_rho(3, seed=37)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q_func = qfunc(rho, xvec, yvec)
    Q_cls = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_func, Q_cls, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_memory_fallback_warning_s0_6():
    rho = _complex_rho(3, seed=41)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    Q_ref = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q, Q_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_cutoff_truncation_s0_7():
    psi = _complex_ket(4, seed=43)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    Q_full = qfunc(psi, xvec, yvec, cutoff=170)
    Q_cut = qfunc(psi, xvec, yvec, cutoff=2)
    assert np.all(np.isfinite(Q_cut))
    assert np.all(Q_cut >= -1e-12)
    np.testing.assert_allclose(Q_cut, Q_full, rtol=0.01, atol=0.01)

def test_qsc_r1_qfunc_check_state_errors_s0_8():
    with pytest.raises(TypeError):
        _qfunc_check_state('not a qobj')
    A = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError):
        _qfunc_check_state(A)
    psi = Qobj(np.array([1, 0, 0, 0], dtype=complex).reshape(4, 1), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(psi)

def test_qsc_r1_qfunc_check_coordinates_errors_s0_9():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.array([[1.0, 2.0]]), np.array([1.0]))
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.array([1.0]), np.array([[1.0, 2.0]]))

def test_qsc_r1_qfunc_coherent_grid_values_s0_10():
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    x, y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    expected = x - 1j * y
    np.testing.assert_allclose(grid.grid, expected, rtol=1e-12, atol=1e-12)
    expected_pref = np.exp(-0.5 * (x * x + y * y))
    np.testing.assert_allclose(grid.prefactor, expected_pref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grid._start(0), grid.prefactor, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grid._start(1), grid.grid * grid.prefactor, rtol=1e-12, atol=1e-12)

def test_qsc_r1_qfunc_coherent_grid_call_s0_11():
    xvec = np.array([0.0, 0.5])
    yvec = np.array([0.0, 0.5])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 3)
    assert out.shape == (2, 2, 3)
    np.testing.assert_allclose(out[:, :, 0], grid.prefactor, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out[:, :, 1], grid.grid * grid.prefactor, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out[:, :, 2], grid.grid ** 2 * grid.prefactor / np.sqrt(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_qfunc_class_memory_error_s0_12():
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    qf = QFunc(xvec, yvec, memory=1e-09)
    rho = _complex_rho(3, seed=47)
    with pytest.raises(MemoryError):
        qf(rho)

def test_qsc_r1_qfunc_class_cache_growth_s0_13():
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    qf = QFunc(xvec, yvec)
    rho2 = _complex_rho(2, seed=53)
    Q2 = qf(rho2)
    assert qf._current_size == 2
    rho3 = _complex_rho(3, seed=59)
    Q3 = qf(rho3)
    assert qf._current_size == 3
    Q3_ref = QFunc(xvec, yvec)(rho3)
    np.testing.assert_allclose(Q3, Q3_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_q_function_ket_and_bra_s0_14():
    psi = _complex_ket(2, seed=67)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_bra, _, _ = spin_q_function(psi.dag(), theta, phi)
    np.testing.assert_allclose(Q_ket, Q_bra, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_wigner_ket_and_bra_s0_15():
    psi = _complex_ket(3, seed=73)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_bra, _, _ = spin_wigner(psi.dag(), theta, phi)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rho_kq_values_s0_16():
    rho = Qobj(np.eye(2) / 2)
    j = 0.5
    v00 = _rho_kq(rho, j, 0, 0)
    np.testing.assert_allclose(v00, 1.0 / np.sqrt(2), rtol=1e-06, atol=1e-07)
    v10 = _rho_kq(rho, j, 1, 0)
    np.testing.assert_allclose(v10, 0.0, atol=1e-07)
    rho_up = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    v10_up = _rho_kq(rho_up, j, 1, 0)
    assert abs(v10_up) > 1e-06
    assert np.isreal(v10_up)

def test_qsc_r1_wigner_transform_ket_s0_17():
    psi = _complex_ket(2, seed=79)
    steps = 5
    W = wigner_transform(psi, 0.5, False, steps, ['x'])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_wigner_transform_fullparity_s0_18():
    psi = _complex_ket(4, seed=89)
    steps = 4
    W = wigner_transform(psi, 0.5, True, steps, ['x', 'y'])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_parity_j_half_s0_19():
    P = _parity(2, 0.5)
    assert P.shape == (2, 2)
    np.testing.assert_allclose(P, P.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.trace(P), 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_parity_j_gt_half_s0_20():
    P = _parity(3, 1.0)
    assert P.shape == (3, 3)
    np.testing.assert_allclose(np.trace(P), 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_lambda_f_s0_21():
    N = 3
    L = _lambda_f(N)
    assert L.shape == (N, N)
    expected_diag = np.full(N, np.sqrt(2 / (N * (N - 1))))
    expected_diag[-1] = -np.sqrt(2 * (N - 1) / N)
    np.testing.assert_allclose(np.diag(L), expected_diag, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rotation_matrix_s0_22():
    theta = 0.37
    phi = 0.73
    j = 0.5
    R = _rotation_matrix(theta, phi, j)
    Jz = jmat(j, 'z').full()
    Jy = jmat(j, 'y').full()
    expected = la.expm(1j * phi * Jz) @ la.expm(1j * theta * Jy)
    np.testing.assert_allclose(R, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(R @ R.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_kernelsu2_s0_23():
    theta = np.array([0.37])
    phi = np.array([0.73])
    N = 1
    j = 0.5
    parity = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, parity, False)
    U = _rotation_matrix(theta[0], phi[0], j)
    expected = U @ parity @ U.conj().T
    np.testing.assert_allclose(K, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_angle_slice_s0_24():
    theta = np.array([[0.5, 1.0], [0.5, 1.0]])
    phi = np.array([[0.2, 0.4], [0.2, 0.4]])
    slicearray = np.array(['x', 'y'])
    th, ph = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(th[0], np.pi - theta[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph[0], -phi[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(th[1], np.pi - theta[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph[1], np.pi - phi[1], rtol=1e-12, atol=1e-12)
    theta2 = np.array([[0.5, 1.0]])
    phi2 = np.array([[0.2, 0.4]])
    th2, ph2 = _angle_slice(np.array(['z']), theta2.copy(), phi2.copy())
    np.testing.assert_allclose(th2, theta2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph2, phi2 + np.pi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_wig_laguerre_val_s0_25():
    x = np.array([0.0, 1.0, 2.0])
    c = np.array([3.0])
    res = _wig_laguerre_val(0, x, c)
    np.testing.assert_allclose(res, 3.0, rtol=1e-12, atol=1e-12)
    c2 = np.array([1.0, 2.0])
    res2 = _wig_laguerre_val(1, x, c2)
    expected2 = 1.0 - 2.0 * (2.0 - x) / np.sqrt(2.0)
    np.testing.assert_allclose(res2, expected2, rtol=1e-12, atol=1e-12)
    c3 = np.array([1.0, 2.0, 3.0])
    res3 = _wig_laguerre_val(2, x, c3)
    assert res3.shape == x.shape
    assert np.all(np.isfinite(res3))

def test_qsc_r1_osc_eigen_s0_26():
    N = 4
    pnts = np.array([0.0, 0.5, 1.0])
    A = _osc_eigen(N, pnts)
    assert A.shape == (N, 3)
    np.testing.assert_allclose(A[0], np.exp(-pnts ** 2 / 2) / np.pi ** 0.25, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(A[1], np.sqrt(2) * pnts * A[0], rtol=1e-12, atol=1e-12)
    A1 = _osc_eigen(1, pnts)
    assert A1.shape == (1, 3)

def test_qsc_r1_wigner_fourier_private_s0_27():
    psi = _complex_ket(3, seed=101)
    xvec = np.linspace(-1.5, 1.5, 12)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (len(xvec), len(yvec))
    W_bra, yvec_b = _wigner_fourier(psi.dag(), xvec)
    np.testing.assert_allclose(W, W_bra, rtol=1e-06, atol=1e-07)
    rho = ket2dm(psi)
    W_rho, yvec_r = _wigner_fourier(rho, xvec)
    np.testing.assert_allclose(W, W_rho, rtol=0.0001, atol=0.0001)

def test_qsc_r1_wigner_iterative_private_s0_28():
    rho = _complex_rho(3, seed=107)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W = _wigner_iterative(rho, xvec, yvec)
    W_pub = wigner(rho, xvec, yvec, method='iterative')
    np.testing.assert_allclose(W, W_pub, rtol=1e-12, atol=1e-12)

def test_qsc_r1_wigner_laguerre_private_s0_29():
    rho = _complex_rho(3, seed=109)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), False)
    W_pub = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W, W_pub, rtol=1e-12, atol=1e-12)

def test_qsc_r1_wigner_clenshaw_private_s0_30():
    rho = _complex_rho(3, seed=113)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W = _wigner_clenshaw(rho, xvec, yvec)
    W_pub = wigner(rho, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W, W_pub, rtol=1e-12, atol=1e-12)

def test_qsc_r1_qfunc_iterative_single_s0_31():
    psi = _complex_ket(3, seed=127)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    Q = _qfunc_iterative_single(psi.full().ravel(), grid, np.sqrt(2))
    Q_pub = qfunc(psi, xvec, yvec) * np.pi
    np.testing.assert_allclose(Q, Q_pub, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_iterative_single_cutoff_branch_s0_32():
    psi = _complex_ket(4, seed=131)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    Q = _qfunc_iterative_single(psi.full().ravel(), grid, np.sqrt(2), cutoff=2)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-12)

def test_qsc_r1_wigner_complex_phase_sensitivity_s0_33():
    psi_a = np.array([0.6, 0.8], dtype=complex)
    psi_b = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_a = wigner(Qobj(psi_a.reshape(2, 1)), xvec, yvec, method='clenshaw')
    W_b = wigner(Qobj(psi_b.reshape(2, 1)), xvec, yvec, method='clenshaw')
    assert np.max(np.abs(W_a - W_b)) > 0.001

def test_qsc_r1_qfunc_complex_phase_sensitivity_s0_34():
    psi_a = np.array([0.6, 0.8], dtype=complex)
    psi_b = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q_a = qfunc(Qobj(psi_a.reshape(2, 1)), xvec, yvec)
    Q_b = qfunc(Qobj(psi_b.reshape(2, 1)), xvec, yvec)
    assert np.max(np.abs(Q_a - Q_b)) > 0.001

def test_qsc_r1_spin_wigner_complex_phase_sensitivity_s0_35():
    psi_a = np.array([0.6, 0.8], dtype=complex)
    psi_b = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W_a, _, _ = spin_wigner(Qobj(psi_a.reshape(2, 1)), theta, phi)
    W_b, _, _ = spin_wigner(Qobj(psi_b.reshape(2, 1)), theta, phi)
    assert np.max(np.abs(W_a - W_b)) > 0.001

def test_qsc_r1_spin_q_function_complex_phase_sensitivity_s0_36():
    psi_a = np.array([0.6, 0.8], dtype=complex)
    psi_b = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q_a, _, _ = spin_q_function(Qobj(psi_a.reshape(2, 1)), theta, phi)
    Q_b, _, _ = spin_q_function(Qobj(psi_b.reshape(2, 1)), theta, phi)
    assert np.max(np.abs(Q_a - Q_b)) > 0.001

def test_qsc_r1_wigner_transform_complex_phase_sensitivity_s0_37():
    psi_a = np.array([0.6, 0.8], dtype=complex)
    psi_b = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    W_a = wigner_transform(Qobj(psi_a.reshape(2, 1)), 0.5, False, 5, ['x'])
    W_b = wigner_transform(Qobj(psi_b.reshape(2, 1)), 0.5, False, 5, ['x'])
    assert np.max(np.abs(W_a - W_b)) > 0.001

def test_qsc_r1_wigner_rho_offdiag_imaginary_part_s0_38():
    rho_re = np.array([[0.5, 0.3], [0.3, 0.5]], dtype=complex)
    rho_im = np.array([[0.5, 0.3j], [-0.3j, 0.5]], dtype=complex)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_re = wigner(Qobj(rho_re), xvec, yvec, method='clenshaw')
    W_im = wigner(Qobj(rho_im), xvec, yvec, method='clenshaw')
    assert np.max(np.abs(W_re - W_im)) > 0.001

def test_qsc_r1_qfunc_rho_offdiag_imaginary_part_s0_39():
    rho_re = np.array([[0.5, 0.3], [0.3, 0.5]], dtype=complex)
    rho_im = np.array([[0.5, 0.3j], [-0.3j, 0.5]], dtype=complex)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q_re = qfunc(Qobj(rho_re), xvec, yvec)
    Q_im = qfunc(Qobj(rho_im), xvec, yvec)
    assert np.max(np.abs(Q_re - Q_im)) > 0.001

def test_qsc_r1_wigner_parfor_laguerre_sparse_s0_40():
    rho = _complex_rho(3, seed=137).to('csr')
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_par = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    W_seq = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    np.testing.assert_allclose(W_par, W_seq, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_clenshaw_sparse_offset_s0_41():
    rho = _complex_rho(3, seed=139).to('csr')
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_sp = wigner(rho, xvec, yvec, method='clenshaw', sparse=True, offset=1)
    W_dn = wigner(rho, xvec, yvec, method='clenshaw', sparse=False, offset=1)
    np.testing.assert_allclose(W_sp, W_dn, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_laguerre_sparse_offset_s0_42():
    rho = _complex_rho(3, seed=149).to('csr')
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_sp = wigner(rho, xvec, yvec, method='laguerre', offset=1)
    W_dn = wigner(rho.to('dense'), xvec, yvec, method='laguerre', offset=1)
    np.testing.assert_allclose(W_sp, W_dn, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_iterative_offset_s0_43():
    rho = _complex_rho(3, seed=151)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_it = wigner(rho, xvec, yvec, method='iterative', offset=1)
    W_cl = wigner(rho, xvec, yvec, method='clenshaw', offset=1)
    np.testing.assert_allclose(W_it, W_cl, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_rho_eigen_decomposition_s0_44():
    rho = _complex_rho(3, seed=157)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    Q = QFunc(xvec, yvec)(rho)
    vals, vecs = np.linalg.eigh(rho.full())
    Q_exp = np.zeros_like(Q)
    for lam, v in zip(vals, vecs.T):
        ket = Qobj(v.reshape(-1, 1))
        Q_exp += lam * qfunc(ket, xvec, yvec)
    np.testing.assert_allclose(Q, Q_exp, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_wigner_rho_eigen_decomposition_s0_45():
    rho = _complex_rho(3, seed=163)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W = spin_wigner(rho, theta, phi)[0]
    vals, vecs = np.linalg.eigh(rho.full())
    W_exp = np.zeros_like(W)
    for lam, v in zip(vals, vecs.T):
        ket = Qobj(v.reshape(-1, 1))
        W_exp += lam * spin_wigner(ket, theta, phi)[0]
    np.testing.assert_allclose(W, W_exp, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_q_function_rho_eigen_decomposition_s0_46():
    rho = _complex_rho(3, seed=167)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q = spin_q_function(rho, theta, phi)[0]
    vals, vecs = np.linalg.eigh(rho.full())
    Q_exp = np.zeros_like(Q)
    for lam, v in zip(vals, vecs.T):
        ket = Qobj(v.reshape(-1, 1))
        Q_exp += lam * spin_q_function(ket, theta, phi)[0]
    np.testing.assert_allclose(Q, Q_exp, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_transform_slicearray_z_s0_47():
    psi = _complex_ket(2, seed=179)
    steps = 5
    W_z = wigner_transform(psi, 0.5, False, steps, ['z'])
    W_x = wigner_transform(psi, 0.5, False, steps, ['x'])
    assert np.max(np.abs(W_z - W_x)) > 0.001

def test_qsc_r1_wigner_transform_slicearray_y_s0_48():
    psi = _complex_ket(2, seed=181)
    steps = 5
    W_y = wigner_transform(psi, 0.5, False, steps, ['y'])
    W_x = wigner_transform(psi, 0.5, False, steps, ['x'])
    assert np.max(np.abs(W_y - W_x)) > 0.001

def test_qsc_r1_wigner_transform_two_qubit_fullparity_false_s0_49():
    psi = _complex_ket(4, seed=191)
    steps = 4
    W = wigner_transform(psi, 0.5, False, steps, ['x', 'y'])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_wigner_transform_spin1_s0_50():
    psi = _complex_ket(3, seed=193)
    steps = 4
    W = wigner_transform(psi, 1.0, False, steps, ['x'])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_wigner_transform_spin1_fullparity_s0_51():
    psi = _complex_ket(3, seed=197)
    steps = 4
    W = wigner_transform(psi, 1.0, True, steps, ['x'])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_qfunc_ket_cutoff_asymptotic_s0_52():
    psi = _complex_ket(4, seed=199)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    Q = qfunc(psi, xvec, yvec, cutoff=1)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-12)

def test_qsc_r1_qfunc_coherent_grid_cutoff_branch_s0_53():
    xvec = np.array([0.0, 0.5])
    yvec = np.array([0.0, 0.5])
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 4, cutoff=2)
    assert out.shape == (2, 2, 4)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out[:, :, 0], grid.prefactor, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out[:, :, 1], grid.grid * grid.prefactor, rtol=1e-12, atol=1e-12)

def test_qsc_r1_qfunc_coherent_grid_first_nonzero_s0_54():
    xvec = np.array([0.0, 0.5])
    yvec = np.array([0.0, 0.5])
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(2, 4)
    assert out.shape == (2, 2, 2)
    np.testing.assert_allclose(out[:, :, 0], grid.grid ** 2 * grid.prefactor / np.sqrt(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out[:, :, 1], grid.grid ** 3 * grid.prefactor / np.sqrt(6), rtol=1e-12, atol=1e-12)

def test_qsc_r1_wigner_fft_rho_eigen_decomposition_s0_55():
    rho = _complex_rho(3, seed=211)
    xvec = np.linspace(-1.5, 1.5, 12)
    W_rho, yvec = wigner(rho, xvec, method='fft')
    vals, vecs = np.linalg.eigh(rho.full())
    W_exp = np.zeros_like(W_rho)
    for lam, v in zip(vals, vecs.T):
        ket = Qobj(v.reshape(-1, 1))
        W_k, _ = wigner(ket, xvec, method='fft')
        W_exp += lam * W_k
    np.testing.assert_allclose(W_rho, W_exp, rtol=0.0001, atol=0.0001)

def test_qsc_r1_wigner_fft_ket_bra_consistency_s0_56():
    psi = _complex_ket(3, seed=227)
    xvec = np.linspace(-1.5, 1.5, 12)
    W_ket, yvec = wigner(psi, xvec, method='fft')
    W_bra, yvec_b = wigner(psi.dag(), xvec, method='fft')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(yvec, yvec_b, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_fft_ket_rho_consistency_s0_57():
    psi = _complex_ket(3, seed=229)
    rho = ket2dm(psi)
    xvec = np.linspace(-1.5, 1.5, 12)
    W_ket, yvec = wigner(psi, xvec, method='fft')
    W_rho, yvec_r = wigner(rho, xvec, method='fft')
    np.testing.assert_allclose(W_ket, W_rho, rtol=0.0001, atol=0.0001)
    np.testing.assert_allclose(yvec, yvec_r, rtol=1e-06, atol=1e-07)

# === Segment 1 ===
import numpy as np
import pytest
import scipy.linalg as la
from scipy.special import binom, factorial, genlaguerre
import qutip
from qutip import Qobj, jmat, ket2dm, basis, coherent, fock, sigmax, sigmay, sigmaz
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _rho_kq, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single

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

def _complex_unitary(d=3, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_spin_q_function_complex_offdiag_phase_s1_1():
    """L1014 must be exercised with non-trivial complex off-diagonal density
    matrix entries so the imaginary phase is nonzero and quantitatively
    verified against an explicit first-principles reference."""
    d = 3
    rng = np.random.default_rng(7)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    assert np.max(np.abs(rho_np.imag)) > 0.001
    rho = Qobj(rho_np, dims=[[d], [d]])
    theta = np.linspace(0.2, np.pi - 0.2, 5)
    phi = np.linspace(0.1, 2 * np.pi - 0.1, 6)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    j = (d - 1) / 2
    ref = np.zeros_like(THETA, dtype=float)
    for it in range(THETA.shape[0]):
        for ip in range(THETA.shape[1]):
            th = THETA[it, ip]
            ph = PHI[it, ip]
            vec = np.zeros(d, dtype=complex)
            for m in np.arange(-j, j + 1):
                idx = int(j - m)
                amp = np.sqrt(binom(2 * j, j + m)) * np.cos(th / 2) ** (j + m) * np.sin(th / 2) ** (j - m) * np.exp(-1j * m * ph)
                vec[idx] = amp
            ref[it, ip] = np.real(vec.conj() @ rho_np @ vec)
    np.testing.assert_allclose(Q, ref, rtol=1e-10, atol=1e-12)
    rho_diag = Qobj(np.diag(np.diag(rho_np)), dims=[[d], [d]])
    Q_diag, _, _ = spin_q_function(rho_diag, theta, phi)
    diff = Q - Q_diag
    assert np.max(np.abs(diff)) > 0.0001, 'off-diagonal phase contribution vanished'
    rho_conj = Qobj(rho_np.conj(), dims=[[d], [d]])
    Q_conj, _, _ = spin_q_function(rho_conj, theta, phi)
    assert np.max(np.abs(Q - Q_conj)) > 1e-06

def test_qsc_r2_spin_q_function_ket_and_bra_s1_2():
    """spin_q_function accepts kets/bras and projects them."""
    psi = _complex_ket_s1(d=3, seed=11)
    theta = np.linspace(0.3, np.pi - 0.3, 4)
    phi = np.linspace(0.2, 2 * np.pi - 0.2, 5)
    Q_ket, THETA, PHI = spin_q_function(psi, theta, phi)
    Q_bra, _, _ = spin_q_function(psi.dag(), theta, phi)
    Q_dm, _, _ = spin_q_function(psi.proj(), theta, phi)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Q_bra, Q_dm, rtol=1e-10, atol=1e-12)
    assert np.min(Q_ket) >= -1e-12

def test_qsc_r2_wigner_transform_invalid_type_raises_s1_3():
    """Line 79: invalid Qobj type must raise TypeError."""
    sup = qutip.to_super(sigmax())
    assert sup.type == 'super'
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(sup, 0.5, False, 3, ['x'])

def test_qsc_r2_wigner_invalid_type_raises_s1_4():
    """Line 251: invalid Qobj type must raise TypeError."""
    sup = qutip.to_super(sigmax())
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(sup, xvec)

def test_qsc_r2_wigner_invalid_method_raises_s1_5():
    """Line 278: unknown method must raise TypeError."""
    psi = _complex_ket_s1(d=3, seed=9)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(psi, xvec, method='not_a_method')

def test_qsc_r2_wigner_fft_offset_notimplemented_s1_6():
    """Line 255: fft method with offset > 0 returns NotImplementedError."""
    psi = _complex_ket_s1(d=3, seed=9)
    xvec = np.linspace(-2, 2, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r2_qfunc_call_ket_branch_s1_7():
    """Line 828: QFunc.__call__ with a ket state."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    psi = _complex_ket_s1(d=3, seed=13)
    qf = QFunc(xvec, yvec)
    Q_ket = qf(psi)
    assert Q_ket.shape == (yvec.size, xvec.size)
    assert np.all(np.isfinite(Q_ket))
    assert np.min(Q_ket) >= -1e-12
    Q_dm = qf(psi.proj())
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-10, atol=1e-12)
    Q_func = qfunc(psi, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_func, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_methods_agree_complex_rho_s1_8():
    """iterative, laguerre, clenshaw must agree on a complex density matrix."""
    rho = _complex_rho_s1(d=3, seed=21)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    W_it = wigner(rho, xvec, yvec, method='iterative')
    W_lag = wigner(rho, xvec, yvec, method='laguerre')
    W_cl = wigner(rho, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_it, W_lag, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_it, W_cl, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_clenshaw_sparse_matches_dense_s1_9():
    """Sparse and dense clenshaw must agree."""
    rho = _complex_rho_s1(d=3, seed=23)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_ket_bra_operator_consistency_s1_10():
    """wigner on ket, bra, and density matrix must agree."""
    psi = _complex_ket_s1(d=3, seed=25)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(psi.dag(), xvec, yvec, method='clenshaw')
    W_dm = wigner(psi.proj(), xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_bra, W_dm, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_fft_operator_matches_ket_s1_11():
    """FFT on a density matrix must match FFT on the corresponding ket."""
    psi = _complex_ket_s1(d=4, seed=29)
    xvec = np.linspace(-2, 2, 8)
    W_ket, yvec = wigner(psi, xvec, method='fft')
    W_dm, yvec2 = wigner(psi.proj(), xvec, method='fft')
    np.testing.assert_allclose(yvec, yvec2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-06, atol=1e-08)

def test_qsc_r2_wigner_fft_bra_s1_12():
    """FFT on a bra must match FFT on the corresponding ket."""
    psi = _complex_ket_s1(d=4, seed=31)
    xvec = np.linspace(-2, 2, 8)
    W_ket, yvec = wigner(psi, xvec, method='fft')
    W_bra, yvec2 = wigner(psi.dag(), xvec, method='fft')
    np.testing.assert_allclose(yvec, yvec2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-08)

def test_qsc_r2_qfunc_functional_matches_class_s1_13():
    """qfunc functional and QFunc class must agree on a complex density matrix."""
    rho = _complex_rho_s1(d=3, seed=33)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    Q_func = qfunc(rho, xvec, yvec)
    Q_cls = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_func, Q_cls, rtol=1e-08, atol=1e-10)

def test_qsc_r2_qfunc_ket_matches_dm_s1_14():
    """qfunc on ket and density matrix must agree."""
    psi = _complex_ket_s1(d=3, seed=35)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_dm = qfunc(psi.proj(), xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-08, atol=1e-10)

def test_qsc_r2_qfunc_memory_fallback_warning_s1_15():
    """qfunc with insufficient precompute_memory warns and falls back."""
    rho = _complex_rho_s1(d=3, seed=37)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    assert Q.shape == (yvec.size, xvec.size)
    assert np.all(np.isfinite(Q))

def test_qsc_r2_qfunc_memory_error_s1_16():
    """QFunc raises MemoryError when cache exceeds allowed memory."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    qf = QFunc(xvec, yvec, memory=1e-09)
    rho = _complex_rho_s1(d=3, seed=39)
    with pytest.raises(MemoryError):
        qf(rho)

def test_qsc_r2_qfunc_check_state_errors_s1_17():
    """_qfunc_check_state must reject invalid inputs."""
    with pytest.raises(TypeError):
        _qfunc_check_state(np.eye(2))
    A = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError):
        _qfunc_check_state(Qobj(A))
    psi = qutip.tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError, match='tensor structure'):
        _qfunc_check_state(psi)

def test_qsc_r2_qfunc_check_coordinates_errors_s1_18():
    """_qfunc_check_coordinates must reject scalars and non-1D arrays."""
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.ones(2))
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones(2), np.ones((2, 2)))

def test_qsc_r2_wig_laguerre_val_lengths_s1_19():
    """_wig_laguerre_val handles len(c) == 1, 2, and >2."""
    x = np.linspace(0, 2, 4)
    y1 = _wig_laguerre_val(0, x, np.array([2.0]))
    np.testing.assert_allclose(y1, 2.0 * np.ones_like(x), rtol=1e-12)
    y2 = _wig_laguerre_val(1, x, np.array([1.0, 2.0]))
    assert y2.shape == x.shape
    y3 = _wig_laguerre_val(2, x, np.array([1.0, 2.0, 3.0]))
    assert y3.shape == x.shape
    assert np.all(np.isfinite(y3))

def test_qsc_r2_rotation_matrix_unitary_s1_20():
    """_rotation_matrix must be unitary."""
    theta, phi = (0.37, 0.73)
    for j in (0.5, 1.0):
        U = _rotation_matrix(theta, phi, j)
        np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-10, atol=1e-12)

def test_qsc_r2_kernelsu2_hermitian_s1_21():
    """_kernelsu2 must produce a Hermitian kernel."""
    theta = np.array([0.3, 0.7])
    phi = np.array([0.2, 0.9])
    N = 2
    j = 0.5
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=False)
    assert K.shape == (4, 4)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_angle_slice_s1_22():
    """_angle_slice modifies theta/phi for x, y, z slices."""
    theta = np.array([[0.5, 1.0], [0.5, 1.0]])
    phi = np.array([[0.2, 0.4], [0.2, 0.4]])
    th_x, ph_x = _angle_slice(np.array(['x', 'y']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_x[0], np.pi - theta[0], rtol=1e-12)
    np.testing.assert_allclose(ph_x[0], -phi[0], rtol=1e-12)
    np.testing.assert_allclose(th_x[1], np.pi - theta[1], rtol=1e-12)
    np.testing.assert_allclose(ph_x[1], np.pi - phi[1], rtol=1e-12)
    th_z, ph_z = _angle_slice(np.array(['z', 'z']), theta.copy(), phi.copy())
    np.testing.assert_allclose(ph_z, phi + np.pi, rtol=1e-12)

def test_qsc_r2_rho_kq_trace_s1_23():
    """_rho_kq for k=0, q=0 must equal trace(rho)/sqrt(2j+1)."""
    rho = _complex_rho_s1(d=3, seed=41)
    j = 1.0
    val = _rho_kq(rho, j, 0, 0)
    expected = np.trace(rho.full()) / np.sqrt(2 * j + 1)
    np.testing.assert_allclose(val, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_spin_wigner_consistency_s1_24():
    """spin_wigner must be real and finite for a complex density matrix."""
    rho = _complex_rho_s1(d=3, seed=43)
    theta = np.linspace(0.2, np.pi - 0.2, 5)
    phi = np.linspace(0.1, 2 * np.pi - 0.1, 6)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == THETA.shape == PHI.shape
    assert np.all(np.isfinite(W))
    rho2 = _complex_rho_s1(d=2, seed=45)
    th2 = np.linspace(0.2, np.pi - 0.2, 4)
    ph2 = np.linspace(0.1, 2 * np.pi - 0.1, 5)
    W2, _, _ = spin_wigner(rho2, th2, ph2)
    Q2, _, _ = spin_q_function(rho2, th2, ph2)
    assert np.all(np.isfinite(W2))
    assert np.all(np.isfinite(Q2))

def test_qsc_r2_qfunc_coherent_grid_cutoff_s1_25():
    """_QFuncCoherentGrid with cutoff smaller than basis size."""
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 2)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 5, cutoff=2)
    assert out.shape == (2, 3, 5)
    assert np.all(np.isfinite(out))
    alpha = grid.grid
    for n in range(2):
        expected = alpha ** n * grid.prefactor / np.sqrt(factorial(n))
        np.testing.assert_allclose(out[:, :, n], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_qfunc_iterative_single_cutoff_s1_26():
    """_qfunc_iterative_single with cutoff smaller than vector size."""
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 2)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    vec = np.array([0.5, 0.3 + 0.2j, 0.1 - 0.4j, 0.2 + 0.1j])
    out = _qfunc_iterative_single(vec, grid, np.sqrt(2), cutoff=2)
    assert out.shape == (2, 3)
    assert np.all(np.isfinite(out))
    assert np.min(out) >= -1e-12

def test_qsc_r2_wigner_offset_s1_27():
    """wigner with offset > 0 for iterative, laguerre, clenshaw."""
    rho = _complex_rho_s1(d=3, seed=47)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    W_it = wigner(rho, xvec, yvec, method='iterative', offset=1)
    W_lag = wigner(rho, xvec, yvec, method='laguerre', offset=1)
    W_cl = wigner(rho, xvec, yvec, method='clenshaw', offset=1)
    np.testing.assert_allclose(W_it, W_lag, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_it, W_cl, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_laguerre_parallel_s1_28():
    """laguerre with parfor=True on sparse rho."""
    rho = _complex_rho_s1(d=3, seed=49)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 4)
    W_par = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    W_ser = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    np.testing.assert_allclose(W_par, W_ser, rtol=1e-08, atol=1e-10)
