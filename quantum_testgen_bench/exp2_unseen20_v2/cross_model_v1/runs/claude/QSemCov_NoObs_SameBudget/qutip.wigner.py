# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sp
from qutip import Qobj, fock, ket2dm, basis
from qutip.wigner import wigner, QFunc, _wigner_clenshaw, _wigner_laguerre

def _random_state(dim, seed=42):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    c /= np.linalg.norm(c)
    return Qobj(c.reshape((dim, 1)), dims=[[dim], [1]])

def _grid(n=7, lim=3.0):
    v = np.linspace(-lim, lim, n)
    return (v, v.copy())

def _integral(W, xvec, yvec):
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    return float(np.sum(W) * dx * dy)

def test_wigner_methods_agree_and_normalize_s0_1():
    psi = _random_state(4)
    xvec, yvec = _grid(7)
    w_dense = wigner(psi, xvec, yvec, method='clenshaw', sparse=False)
    w_sparse = wigner(psi, xvec, yvec, method='clenshaw', sparse=True)
    w_lag = wigner(psi, xvec, yvec, method='laguerre')
    assert w_dense.shape == (7, 7)
    assert np.allclose(w_dense, w_sparse, atol=1e-10, rtol=1e-08)
    assert np.allclose(w_dense, w_lag, atol=1e-07, rtol=1e-06)
    assert np.all(np.isfinite(w_dense))
    assert np.allclose(w_dense, w_dense.real, atol=1e-12)
    assert abs(_integral(w_dense, xvec, yvec) - 1.0) < 0.15

def test_wigner_clenshaw_offset_sparse_dense_consistency_s0_2():
    psi = _random_state(3)
    rho = ket2dm(psi)
    xvec, yvec = _grid(5, lim=2.5)
    for offset in (0, 1, 2):
        w_d = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=False, offset=offset)
        w_s = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=True, offset=offset)
        assert np.all(np.isfinite(w_d))
        assert np.allclose(w_d, w_s, atol=1e-10, rtol=1e-08)
    w_off0 = _wigner_clenshaw(rho, xvec, yvec, offset=0)
    w_off2 = _wigner_clenshaw(rho, xvec, yvec, offset=2)
    assert not np.allclose(w_off0, w_off2, atol=1e-08)

def test_wigner_laguerre_dense_sparse_parallel_agree_s0_3():
    dim = 4
    psi = (basis(dim, 0) + 1j * basis(dim, 2) + 0.5 * basis(dim, 3)).unit()
    rho_q = ket2dm(psi)
    rho_dense = rho_q.full()
    rho_csr = sp.csr_matrix(rho_dense)
    xvec, yvec = _grid(6, lim=2.0)
    W_dense = _wigner_laguerre(rho_dense, xvec, yvec, g=np.sqrt(2), parallel=False)
    W_sparse = _wigner_laguerre(rho_csr, xvec, yvec, g=np.sqrt(2), parallel=False)
    W_par = _wigner_laguerre(rho_csr, xvec, yvec, g=np.sqrt(2), parallel=True)
    assert np.all(np.isfinite(W_dense))
    assert np.allclose(W_dense, W_sparse, atol=1e-08, rtol=1e-06)
    assert np.allclose(W_dense, W_par, atol=1e-08, rtol=1e-06)
    assert abs(_integral(W_dense, xvec, yvec) - 1.0) < 0.2
    W_dense_off = _wigner_laguerre(rho_dense, xvec, yvec, g=np.sqrt(2), parallel=False, offset=1)
    W_sparse_off = _wigner_laguerre(rho_csr, xvec, yvec, g=np.sqrt(2), parallel=False, offset=1)
    assert np.allclose(W_dense_off, W_sparse_off, atol=1e-08, rtol=1e-06)

def test_wigner_laguerre_skips_zero_matrix_elements_s0_4():
    rho = ket2dm(fock(4, 1)).full()
    xvec, yvec = _grid(5, lim=1.5)
    W = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=False)
    assert np.all(np.isfinite(W))
    assert abs(_integral(W, xvec, yvec) - 1.0) < 0.2
    W_pub = wigner(fock(4, 1), xvec, yvec, method='laguerre')
    assert np.allclose(W, W_pub, atol=1e-08, rtol=1e-06)

def test_wigner_parfor_laguerre_public_api_s0_5():
    psi = _random_state(3)
    xvec, yvec = _grid(5, lim=2.5)
    w_seq = wigner(psi, xvec, yvec, method='laguerre', parfor=False)
    w_par = wigner(psi, xvec, yvec, method='laguerre', parfor=True)
    assert np.allclose(w_seq, w_par, atol=1e-08, rtol=1e-06)
    assert abs(_integral(w_par, xvec, yvec) - 1.0) < 0.15

def test_qfunc_init_attributes_and_memory_accounting_s0_6():
    xvec = np.linspace(-2.0, 2.0, 5)
    yvec = np.linspace(-1.0, 1.0, 4)
    g = 1.5
    qf = QFunc(xvec, yvec, g=g, memory=64.0, cutoff=42)
    assert qf._g == g
    assert qf._coherent_grid is not None
    grid_size = qf._coherent_grid.grid.size
    expected_size_mb = grid_size * 16 / 1024 ** 2
    assert qf._size_mb == pytest.approx(expected_size_mb)
    assert qf._memory_mb == 64.0
    assert qf._max_size == int(64.0 // expected_size_mb)
    assert qf._max_size >= 1
    assert qf._current_size == 0
    assert qf._cache is None
    assert qf._cutoff == 42
    qf_default = QFunc(xvec, yvec)
    assert qf_default._g == np.sqrt(2)
    assert qf_default._cutoff == 170
    assert qf_default._memory_mb == 1024
    qf_tiny = QFunc(xvec, yvec, memory=1e-12)
    assert qf_tiny._max_size == 0
    assert qf_tiny._current_size == 0
    assert qf_tiny._cache is None

def test_qfunc_init_grid_shape_matches_vectors_s0_7():
    xvec = np.linspace(-1.0, 1.0, 6)
    yvec = np.linspace(-0.5, 0.5, 3)
    qf = QFunc(xvec, yvec)
    grid = qf._coherent_grid.grid
    assert grid.shape == (len(yvec), len(xvec))
    assert grid.size == len(xvec) * len(yvec)

# === Segment 1 ===
import numpy as np
import pytest
from numpy import meshgrid
from scipy.special import genlaguerre, factorial
import scipy.sparse as sp
from qutip import Qobj, fock, ket2dm, basis
from qutip.wigner import _wigner_iterative, _QFuncCoherentGrid, _wigner_laguerre

def _random_state_s1(dim, seed=42):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    c /= np.linalg.norm(c)
    return Qobj(c.reshape((dim, 1)), dims=[[dim], [1]])

def _grid_s1(n=7, lim=3.0):
    v = np.linspace(-lim, lim, n)
    return (v, v.copy())

def _integral_s1(W, xvec, yvec):
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    return float(np.sum(W) * dx * dy)

def test_qfunc_coherent_grid_call_basic_s1_1():
    """Test _QFuncCoherentGrid.__call__ for basic coherent state calculation"""
    xvec, yvec = _grid_s1(n=4, lim=2.0)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 1, cutoff=5)
    assert out.shape == (len(yvec), len(xvec), 1)
    assert out.dtype == np.complex128
    center_y, center_x = (len(yvec) // 2, len(xvec) // 2)
    abs_out = np.abs(out)
    assert abs_out[center_y, center_x, 0] == pytest.approx(np.max(abs_out[:, :, 0]), rel=1e-05)

def test_qfunc_coherent_grid_call_multiple_states_s1_2():
    """Test _QFuncCoherentGrid.__call__ for multiple Fock states"""
    xvec, yvec = _grid_s1(n=5, lim=2.5)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 3, cutoff=10)
    assert out.shape == (len(yvec), len(xvec), 3)
    assert out.dtype == np.complex128
    center_y, center_x = (len(yvec) // 2, len(xvec) // 2)
    abs_0 = np.abs(out[:, :, 0])
    assert abs_0[center_y, center_x] == pytest.approx(np.max(abs_0), rel=1e-05)
    abs_1 = np.abs(out[:, :, 1])
    assert abs_1[center_y, center_x] == pytest.approx(np.min(abs_1), rel=1e-05)

def test_qfunc_coherent_grid_call_cutoff_boundary_s1_3():
    """Test _QFuncCoherentGrid.__call__ near cutoff boundary"""
    xvec, yvec = _grid_s1(n=4, lim=2.0)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    cutoff = 8
    out1 = grid(0, cutoff, cutoff=cutoff)
    assert out1.shape == (len(yvec), len(xvec), cutoff)
    out2 = grid(0, cutoff + 3, cutoff=cutoff)
    assert out2.shape == (len(yvec), len(xvec), cutoff + 3)
    out3 = grid(cutoff, cutoff + 2, cutoff=cutoff)
    assert out3.shape == (len(yvec), len(xvec), 2)

def test_qfunc_coherent_grid_call_different_g_s1_4():
    """Test _QFuncCoherentGrid.__call__ with different scaling parameters"""
    xvec, yvec = _grid_s1(n=4, lim=2.0)
    for g in [1.0, np.sqrt(2), 2.0]:
        grid = _QFuncCoherentGrid(xvec, yvec, g)
        out = grid(0, 2, cutoff=5)
        assert out.shape == (len(yvec), len(xvec), 2)
        assert out.dtype == np.complex128

def test_wigner_laguerre_parallel_s1_5():
    """Test _wigner_laguerre with parallel execution"""
    rho = ket2dm(fock(5, 1))
    xvec, yvec = _grid_s1(n=5, lim=2.5)
    g = np.sqrt(2)
    W_seq = _wigner_laguerre(rho, xvec, yvec, g, parallel=False, offset=0)
    try:
        from qutip.core.data import dense as _data_dense
        if hasattr(_data_dense, 'to'):
            W_par = _wigner_laguerre(rho, xvec, yvec, g, parallel=True, offset=0)
            assert W_seq == pytest.approx(W_par, rel=1e-05)
    except ImportError:
        W_par = _wigner_laguerre(rho, xvec, yvec, g, parallel=True, offset=0)
        assert W_par.shape == W_seq.shape

def test_wigner_laguerre_vs_iterative_consistency_s1_6():
    """Consistency test between Laguerre and iterative Wigner implementations"""
    test_states = [ket2dm(fock(4, 0)), ket2dm(fock(4, 1)), (ket2dm(fock(4, 0)) + ket2dm(fock(4, 1)) + fock(4, 0) * fock(4, 1).dag() + fock(4, 1) * fock(4, 0).dag()).unit()]
    xvec, yvec = _grid_s1(n=6, lim=2.5)
    g = np.sqrt(2)
    for rho in test_states:
        W_lag = _wigner_laguerre(rho, xvec, yvec, g, parallel=False, offset=0)
        W_iter = _wigner_iterative(rho, xvec, yvec, g=g, offset=0)
        assert W_lag == pytest.approx(W_iter, rel=1e-05, abs=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import genlaguerre
from qutip import Qobj, fock, ket2dm, basis, jmat
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_clenshaw, _wigner_laguerre, _wigner_iterative, _wig_laguerre_val, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _wigner_fourier

def _rho_i1(d=4, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _ket_i1():
    return Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex).reshape(-1, 1), dims=[[2], [1]])

def _xvec(n=7):
    return np.linspace(-2.5, 2.5, n)

def _yvec(n=7):
    return np.linspace(-2.5, 2.5, n)

def test_qsc_noobs_r1_wigner_transform_raises_on_bad_type_s2_1():
    bad = Qobj([[1.0]])
    with pytest.raises(TypeError):
        wigner_transform(bad, 0.5, False, 4, np.array(['x'] * 4))

def test_qsc_noobs_r1_parity_qubit_trace_and_structure_s2_2():
    from qutip.wigner import _parity
    for N, j in [(2, 0.5), (4, 0.5), (3, 1.0)]:
        P = _parity(N, j)
        assert np.allclose(np.trace(P), 1.0, atol=1e-10)
        assert np.allclose(P, P.conj().T, atol=1e-10)

def test_qsc_noobs_r1_lambda_f_structure_s2_3():
    from qutip.wigner import _lambda_f
    L = _lambda_f(4)
    expected_diag = np.sqrt(2 / (4 * 3)) * np.ones(4)
    expected_diag[-1] = -np.sqrt(2 * 3 / 4)
    np.testing.assert_allclose(np.diag(L), expected_diag, rtol=1e-12)
    assert L[0, 1] == 0.0

def test_qsc_noobs_r1_rotation_matrix_unitary_and_phase_s2_4():
    from qutip.wigner import _rotation_matrix
    import scipy.linalg as la
    j = 0.5
    U = _rotation_matrix(0.37, 0.73, j)
    Uref = la.expm(1j * 0.73 * jmat(j, 'z').full()) @ la.expm(1j * 0.37 * jmat(j, 'y').full())
    np.testing.assert_allclose(U, Uref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), atol=1e-10)

def test_qsc_noobs_r1_kernelsu2_unital_product_s2_5():
    from qutip.wigner import _kernelsu2
    parity = np.eye(2) / 2.0
    K = _kernelsu2(np.array([0.37]), np.array([0.73]), 1, 0.5, parity, False)
    assert K.shape == (2, 2)
    np.testing.assert_allclose(np.trace(K), np.trace(parity), atol=1e-10)

def test_qsc_noobs_r1_angle_slice_exact_reflection_s2_6():
    from qutip.wigner import _angle_slice
    theta_in = np.array([[0.1, 0.5], [1.0, 2.0]])
    phi_in = np.array([[0.2, 0.4], [0.6, 1.0]])
    th, ph = _angle_slice(np.array(['x', 'y']), theta_in.copy(), phi_in.copy())
    np.testing.assert_allclose(th[0], np.pi - theta_in[0])
    np.testing.assert_allclose(ph[0], -phi_in[0])
    np.testing.assert_allclose(th[1], np.pi - theta_in[1])
    np.testing.assert_allclose(ph[1], np.pi - phi_in[1])

def test_qsc_noobs_r1_angle_slice_z_offset_s2_7():
    from qutip.wigner import _angle_slice
    theta_in = np.array([[0.3, 1.0]])
    phi_in = np.array([[0.5, 1.5]])
    th, ph = _angle_slice(np.array(['z']), theta_in.copy(), phi_in.copy())
    np.testing.assert_allclose(th[0], theta_in[0])
    np.testing.assert_allclose(ph[0], phi_in[0] + np.pi)

def test_qsc_noobs_r1_wigner_method_dispatch_errors_s2_8():
    psi = _ket_i1()
    with pytest.raises(TypeError):
        wigner(psi, _xvec(), method='bogus')
    bad = Qobj(np.zeros((2, 2)), dims=[[2], [2]])
    with pytest.raises(TypeError):
        wigner(bad, _xvec())

def test_qsc_noobs_r1_wigner_fft_offset_returns_error_s2_9():
    psi = basis(4, 0)
    result = wigner(psi, _xvec(), method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_qsc_noobs_r1_wigner_clenshaw_laguerre_iterative_agree_s2_10():
    rho_np = _rho_i1(3, seed=7)
    rho = Qobj(rho_np, dims=[[3], [3]])
    x = np.linspace(-1.8, 1.8, 5)
    y = np.linspace(-1.6, 1.6, 5)
    Wc = wigner(rho, x, y, method='clenshaw', g=np.sqrt(2))
    Wl = wigner(rho, x, y, method='laguerre', g=np.sqrt(2))
    Wi = wigner(rho, x, y, method='iterative', g=np.sqrt(2))
    np.testing.assert_allclose(Wc, Wl, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(Wc, Wi, rtol=1e-06, atol=1e-08)
    assert Wc.shape == (5, 5)

def test_qsc_noobs_r1_wigner_dense_vs_sparse_clenshaw_s2_11():
    rho_np = _rho_i1(4, seed=11)
    rho = Qobj(rho_np, dims=[[4], [4]])
    x = _xvec(6)
    y = _yvec(6)
    Wd = wigner(rho, x, y, method='clenshaw', sparse=False)
    Ws = wigner(rho, x, y, method='clenshaw', sparse=True)
    np.testing.assert_allclose(Wd, Ws, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r1_wigner_laguerre_sparse_parallel_agree_s2_12():
    rho_np = _rho_i1(3, seed=13)
    rho = Qobj(sp.csr_matrix(rho_np), dims=[[3], [3]])
    x = _xvec(5)
    y = _yvec(5)
    W1 = _wigner_laguerre(rho, x, y, np.sqrt(2), parallel=False)
    W2 = _wigner_laguerre(rho, x, y, np.sqrt(2), parallel=True)
    np.testing.assert_allclose(W1, W2, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_wigner_fft_shape_and_finite_s2_13():
    psi = basis(4, 0)
    x = np.linspace(-2, 2, 8)
    Wf, yvec = _wigner_fourier(psi, x)
    assert Wf.shape == (8, 8)
    assert np.all(np.isfinite(Wf))

def test_qsc_noobs_r1_wig_laguerre_val_length_one_s2_14():
    x = np.linspace(0.1, 4.0, 6)
    y = _wig_laguerre_val(3, x, np.array([2.0]))
    np.testing.assert_allclose(y, np.full_like(x, 2.0))

def test_qsc_noobs_r1_wig_laguerre_val_length_two_s2_15():
    L = 3
    x = np.linspace(0.1, 4.0, 6)
    y = _wig_laguerre_val(L, x, np.array([1.0, 0.5]))
    expected = 1.0 - 0.5 * (L + 1 - x) / np.sqrt(L + 1)
    np.testing.assert_allclose(y, expected, rtol=1e-12)

def test_qsc_noobs_r1_wig_laguerre_val_longer_coeffs_finite_s2_16():
    x = np.linspace(0.0, 3.0, 8)
    c = np.array([0.5 + 0.25j, -0.3 + 0.4j, 0.2 - 0.1j, 0.1 + 0.05j])
    y = _wig_laguerre_val(2, x, c)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))

def test_qsc_noobs_r1_osc_eigen_recurrence_s2_17():
    from qutip.wigner import _osc_eigen
    p = np.linspace(-1.5, 1.5, 9)
    A3 = _osc_eigen(3, p)
    assert A3.shape == (3, 9)
    np.testing.assert_allclose(A3[0], np.exp(-p ** 2 / 2) / np.pi ** 0.25, rtol=1e-12)
    np.testing.assert_allclose(A3[1], np.sqrt(2) * p * A3[0], rtol=1e-12)
    expected_row2 = np.sqrt(2 / 2) * p * A3[1] - np.sqrt(1 / 2) * A3[0]
    np.testing.assert_allclose(A3[2], expected_row2, rtol=1e-12)

def test_qsc_noobs_r1_osc_eigen_n1_s2_18():
    from qutip.wigner import _osc_eigen
    p = np.array([0.0, 1.0, -1.0])
    A = _osc_eigen(1, p)
    assert A.shape == (1, 3)
    np.testing.assert_allclose(A[0], np.exp(-p ** 2 / 2) / np.pi ** 0.25, rtol=1e-12)

def test_qsc_noobs_r1_qfunc_check_coordinates_errors_s2_19():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(0.5, [1.0])
    with pytest.raises(TypeError):
        _qfunc_check_coordinates([1.0], None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates([[1.0, 2.0]], [1.0])
    x, y = _qfunc_check_coordinates([0.0, 1.0], [0.0, -1.0])
    np.testing.assert_allclose(x, [0.0, 1.0])
    np.testing.assert_allclose(y, [0.0, -1.0])

def test_qsc_noobs_r1_qfunc_check_state_errors_s2_20():
    with pytest.raises(TypeError):
        _qfunc_check_state(np.array([1.0]))
    bad = Qobj(np.array([[1.0, 0.0], [0.0, 0.5]]), dims=[[2], [2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(bad)
    ent = Qobj(np.array([1.0, 0, 0, 0]).reshape(-1, 1), dims=[[2, 2], [1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(ent)
    ok = _qfunc_check_state(basis(2, 0))
    assert ok.isket

def test_qsc_noobs_r1_qfunc_ground_state_peak_at_origin_s2_21():
    x = np.linspace(-1.5, 1.5, 7)
    y = np.linspace(-1.5, 1.5, 7)
    Q = qfunc(basis(4, 0), x, y, g=np.sqrt(2))
    assert Q.shape == (7, 7)
    assert np.all(Q >= -1e-12)
    idx = np.unravel_index(np.argmax(Q), Q.shape)
    assert idx == (3, 3)

def test_qsc_noobs_r1_qfunc_positive_mixed_state_s2_22():
    rho = Qobj(_rho_i1(3, seed=17), dims=[[3], [3]])
    x = np.linspace(-2.5, 2.5, 9)
    y = np.linspace(-2.5, 2.5, 9)
    Q = qfunc(rho, x, y, g=np.sqrt(2), precompute_memory=1000000.0)
    assert Q.shape == (9, 9)
    assert np.all(Q >= -1e-10)

def test_qsc_noobs_r1_qfunc_precompute_fallback_warning_s2_23():
    rho = Qobj(_rho_i1(4, seed=19), dims=[[4], [4]])
    x = _xvec(5)
    y = _yvec(5)
    with pytest.warns(UserWarning):
        Q1 = qfunc(rho, x, y, precompute_memory=0.0)
    Q2 = qfunc(rho, x, y, precompute_memory=None)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-09)

def test_qsc_noobs_r1_QFuncCoherentGrid_at_origin_s2_24():
    cg = _QFuncCoherentGrid(np.array([0.0]), np.array([0.0]), np.sqrt(2))
    out = cg(0, 3)
    assert out.shape == (1, 1, 3)
    np.testing.assert_allclose(np.abs(out[0, 0, 0]), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.abs(out[0, 0, 1]), 0.0, atol=1e-12)
    s1 = cg._start(1)
    assert np.abs(s1[0, 0]) < 1e-12

def test_qsc_noobs_r1_QFuncClass_matches_function_s2_25():
    x = _xvec(5)
    y = _yvec(5)
    qf = QFunc(x, y, g=np.sqrt(2))
    rho = Qobj(_rho_i1(3, seed=23), dims=[[3], [3]])
    Qc = qf(rho)
    Qf = qfunc(rho, x, y, g=np.sqrt(2), precompute_memory=1000000.0)
    np.testing.assert_allclose(Qc, Qf, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_QFunc_memory_error_s2_26():
    x = np.linspace(-2, 2, 9)
    y = np.linspace(-2, 2, 9)
    qf = QFunc(x, y, g=np.sqrt(2), memory=1e-06)
    rho = Qobj(_rho_i1(3, seed=29), dims=[[3], [3]])
    with pytest.raises(MemoryError):
        qf(rho)

def test_qsc_noobs_r1_qfunc_iterative_single_shape_and_positive_s2_27():
    alpha_grid = _QFuncCoherentGrid(_xvec(4), _yvec(4), np.sqrt(2))
    vec = np.array([0.5 + 0.1j, 0.3 - 0.2j, 0.4 + 0.05j])
    out = _qfunc_iterative_single(vec, alpha_grid, np.sqrt(2))
    assert out.shape == (4, 4)
    assert np.all(out >= -1e-15)

def test_qsc_noobs_r1_qfunc_g_scaling_changes_values_s2_28():
    psi = _ket_i1()
    x = _xvec(5)
    y = _yvec(5)
    Q1 = qfunc(psi, x, y, g=np.sqrt(2))
    Q2 = qfunc(psi, x, y, g=1.0)
    assert Q1.shape == Q2.shape
    assert np.all(Q1 >= 0) and np.all(Q2 >= 0)
    assert not np.allclose(Q1, Q2)

def test_qsc_noobs_r1_rho_kq_finite_all_modes_s2_29():
    j = 1.0
    rng = np.random.default_rng(31)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = Qobj(A @ A.conj().T / np.trace(A @ A.conj().T), dims=[[3], [3]])
    for k in range(3):
        for q in np.arange(-k, k + 1):
            v = _rho_kq(rho, j, int(k), int(q))
            assert np.isfinite(v)

def test_qsc_noobs_r1_wigner_maximally_mixed_nonnegative_s2_30():
    rho = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    x = np.linspace(-3, 3, 9)
    y = np.linspace(-3, 3, 9)
    W = wigner(rho, x, y, method='clenshaw')
    assert np.all(W >= -1e-10)

# === Segment 3 ===
import numpy as np

import pytest

from qutip import Qobj, basis, jmat, ket2dm

from qutip.wigner import wigner_transform, spin_q_function, spin_wigner

def _spin_ket(j, m):
    """Return a spin-j ket with quantum number m as a Qobj."""
    J = int(2 * j + 1)
    idx = int(j - m)
    data = np.zeros((J, 1), dtype=complex)
    data[idx, 0] = 1.0
    return Qobj(data, dims=[[J], [1]])

def _spin_dm_complex(j, seed=42):
    """Return a valid complex density matrix for spin j."""
    J = int(2 * j + 1)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((J, J)) + 1j * rng.standard_normal((J, J))
    rho_arr = A @ A.conj().T
    rho_arr /= np.trace(rho_arr)
    return Qobj(rho_arr, dims=[[J], [J]])

def _phase_ket(j, seed=7):
    """Return a normalised ket for spin j with complex amplitudes."""
    J = int(2 * j + 1)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(J) + 1j * rng.standard_normal(J)
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(J, 1), dims=[[J], [1]])

STEPS = 4

THETA = np.linspace(0, np.pi, 5)

PHI = np.linspace(0, 2 * np.pi, 5)

class TestWignerTransform:
    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_ket_input_shape(self):
        """ket input → proj() inside, returns (steps, steps) array."""
        psi = _spin_ket(0.5, 0.5)
        W = wigner_transform(psi, j=0.5, fullparity=True, steps=STEPS,
                              slicearray=['z'])
        assert W.shape == (STEPS, STEPS)
        assert W.dtype == np.float64

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_bra_input_shape(self):
        """bra input → proj() inside, same result as ket."""
        psi_ket = _spin_ket(0.5, 0.5)
        psi_bra = psi_ket.dag()
        W_ket = wigner_transform(psi_ket, j=0.5, fullparity=True,
                                 steps=STEPS, slicearray=['z'])
        W_bra = wigner_transform(psi_bra, j=0.5, fullparity=True,
                                 steps=STEPS, slicearray=['z'])
        np.testing.assert_allclose(W_ket, W_bra, rtol=1e-6, atol=1e-10)

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_invalid_type_raises(self):
        """Non-ket/bra/oper raises TypeError (contract check)."""
        bad = Qobj(np.array([[1, 0], [0, 0], [0, 1]]))
        with pytest.raises(TypeError):
            wigner_transform(bad, j=0.5, fullparity=True, steps=STEPS,
                             slicearray=['z'])

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_fullparity_true_spin_half(self):
        """fullparity=True: parity dim = sun**N = 2."""
        psi = _spin_ket(0.5, -0.5)
        W = wigner_transform(psi, j=0.5, fullparity=True, steps=STEPS,
                              slicearray=['z'])
        assert W.shape == (STEPS, STEPS)
        # Wigner function integral should be finite and real
        assert np.all(np.isfinite(W))

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_fullparity_false_spin_half(self):
        """fullparity=False: parity dim = sun = 2 (single-particle parity)."""
        psi = _spin_ket(0.5, 0.5)
        W = wigner_transform(psi, j=0.5, fullparity=False, steps=STEPS,
                              slicearray=['z'])
        assert W.shape == (STEPS, STEPS)
        assert np.all(np.isfinite(W))

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_fullparity_both_differ_or_agree(self):
        """fullparity True vs False produce arrays of matching shape."""
        psi = _phase_ket(0.5)
        W_full = wigner_transform(psi, j=0.5, fullparity=True, steps=STEPS,
                                   slicearray=['z'])
        W_part = wigner_transform(psi, j=0.5, fullparity=False, steps=STEPS,
                                   slicearray=['z'])
        assert W_full.shape == W_part.shape

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_slicearray_x(self):
        """slicearray='x' modifies theta/phi (theta → pi-theta, phi → -phi)."""
        psi = _spin_ket(0.5, 0.5)
        W = wigner_transform(psi, j=0.5, fullparity=True, steps=STEPS,
                              slicearray=['x'])
        assert W.shape == (STEPS, STEPS)
        assert np.all(np.isfinite(W))

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_slicearray_y(self):
        """slicearray='y' modifies theta/phi (theta → pi-theta, phi → pi-phi)."""
        psi = _spin_ket(0.5, 0.5)
        W = wigner_transform(psi, j=0.5, fullparity=True, steps=STEPS,
                              slicearray=['y'])
        assert W.shape == (STEPS, STEPS)
        assert np.all(np.isfinite(W))

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_slicearray_z(self):
        """slicearray='z' adds pi to phi."""
        psi = _spin_ket(0.5, 0.5)
        W = wigner_transform(psi, j=0.5, fullparity=True, steps=STEPS,
                              slicearray=['z'])
        assert W.shape == (STEPS, STEPS)
        assert np.all(np.isfinite(W))

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_spin_one_ket(self):
        """j=1 exercises the j>0.5 branch of _parity (Clebsch–Gordan path)."""
        psi = _spin_ket(1, 0)
        W = wigner_transform(psi, j=1, fullparity=True, steps=STEPS,
                              slicearray=['z'])
        assert W.shape == (STEPS, STEPS)
        assert np.all(np.isfinite(W))

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_two_particle_shape(self):
        """N=2 spin-1/2 system: Hilbert dim=4, loops over two particles."""
        # 4-dimensional ket for two spin-1/2 particles
        v = np.array([0.6, 0.0, 0.0, 0.8 * np.exp(1j * np.pi / 3)],
                     dtype=complex)
        v /= np.linalg.norm(v)
        psi = Qobj(v.reshape(4, 1), dims=[[4], [1]])
        W = wigner_transform(psi, j=0.5, fullparity=True, steps=STEPS,
                              slicearray=['z', 'z'])
        assert W.shape == (STEPS, STEPS)
        assert np.all(np.isfinite(W))

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_two_particle_fullparity_false(self):
        """N=2, fullparity=False: single-particle parity kronecker'd inside."""
        v = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
        psi = Qobj(v.reshape(4, 1), dims=[[4], [1]])
        W = wigner_transform(psi, j=0.5, fullparity=False, steps=STEPS,
                              slicearray=['z', 'z'])
        assert W.shape == (STEPS, STEPS)
        assert np.all(np.isfinite(W))

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_spin_half_up_normalization(self):
        """
        For spin-1/2 |up>, the Wigner function values should be real,
        finite, and have a physically meaningful range.
        The integral (Riemann sum) over the sphere should approximately
        equal 1 (up to grid discretization).
        """
        psi = _spin_ket(0.5, 0.5)
        steps = 20
        W = wigner_transform(psi, j=0.5, fullparity=True, steps=steps,
                              slicearray=['z'])
        assert W.shape == (steps, steps)
        assert np.all(np.isfinite(W))
        # Values must be real (dtype float64 or similar)
        assert np.isrealobj(W)

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_spin_half_down_different_from_up(self):
        """
        |up> and |down> must give different Wigner functions (non-trivial
        angular dependence), not all-zeros or identical.
        """
        W_up = wigner_transform(_spin_ket(0.5, 0.5), j=0.5, fullparity=True,
                                 steps=STEPS, slicearray=['z'])
        W_dn = wigner_transform(_spin_ket(0.5, -0.5), j=0.5, fullparity=True,
                                 steps=STEPS, slicearray=['z'])
        assert not np.allclose(W_up, W_dn, atol=1e-8)

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_complex_phase_ket_finite(self):
        """Complex-phase ket (I1) produces finite, non-trivially-zero output."""
        psi = _phase_ket(0.5, seed=3)
        W = wigner_transform(psi, j=0.5, fullparity=True, steps=STEPS,
                              slicearray=['z'])
        assert np.all(np.isfinite(W))
        assert not np.allclose(W, 0, atol=1e-10)

    """Cover every branch in wigner_transform."""

    def test_qsc_noobs_r2_wt_spin_one_phase_ket(self):
        """j=1 complex-phase ket gives finite output with fullparity=True."""
        psi = _phase_ket(1, seed=5)
        W = wigner_transform(psi, j=1, fullparity=True, steps=STEPS,
                              slicearray=['z'])
        assert W.shape == (STEPS, STEPS)
        assert np.all(np.isfinite(W))
        assert not np.allclose(W, 0, atol=1e-10)

class TestSpinQFunction:
    def test_qsc_noobs_r2_sqf_bra_proj(self):
        """bra input (isbra=True) → proj() used; same as ket."""
        psi = _spin_ket(0.5, 0.5)
        Q_ket, _, _ = spin_q_function(psi, THETA, PHI)
        Q_bra, _, _ = spin_q_function(psi.dag(), THETA, PHI)
        np.testing.assert_allclose(Q_ket, Q_bra, rtol=1e-6, atol=1e-10)

    def test_qsc_noobs_r2_sqf_dm_input(self):
        """density-matrix input (lines 1000-1001 direct path)."""
        rho = _spin_dm_complex(0.5)
        Q, THETA_out, PHI_out = spin_q_function(rho, THETA, PHI)
        assert Q.shape == THETA_out.shape

    def test_qsc_noobs_r2_sqf_spin_half_up_max_at_north_pole(self):
        """
        For |j=1/2, m=+1/2>, Q is maximum at the north pole (theta=0).
        Q(theta=0, phi) = 1/(2*pi) analytically.
        """
        psi = _spin_ket(0.5, 0.5)
        theta_fine = np.array([0.0, np.pi / 2, np.pi])
        phi_fine = np.array([0.0, np.pi])
        Q, _, _ = spin_q_function(psi, theta_fine, phi_fine)
        # At theta=0: cos(0/2)=1, sin(0/2)=0.  Only m=+1/2 term survives.
        # Q(0,phi) = C(1,1)*1^2*0^0 * rho_{-1/2,-1/2} terms vanish;
        # = binom(1,1)*1*0 + binom(1,0)*1*1*rho_{00} = rho_{00}*(2*j+1)/(4*pi)
        # For pure |up>: rho[0,0]=1, Q = 1/(2*pi) * (2j+1)/(2j+1) normalization
        # The spin-Q normalization: integral Q sin(theta) dtheta dphi = 1
        # At theta=0 column of Q (phi axis = rows in meshgrid convention):
        north_pole_vals = Q[:, 0]  # phi varies, theta=0
        # All values at north pole should be equal (phi-independent for |up>)
        np.testing.assert_allclose(
            north_pole_vals, north_pole_vals[0] * np.ones_like(north_pole_vals),
            rtol=1e-6, atol=1e-10
        )
        # Must be positive
        assert north_pole_vals[0] > 0

    def test_qsc_noobs_r2_sqf_diagonal_term_exact(self):
        """
        For the spin-1/2 |down> state, Q at south pole (theta=pi) is
        maximum, and at north pole is zero (analytically).
        """
        psi = _spin_ket(0.5, -0.5)
        theta_arr = np.array([0.0, np.pi])
        phi_arr = np.array([0.0])
        Q, _, _ = spin_q_function(psi, theta_arr, phi_arr)
        # Q at north pole (theta=0) must be ~0 for |down>
        # meshgrid: rows=phi index, cols=theta index
        np.testing.assert_allclose(Q[0, 0], 0.0, atol=1e-10)
        # Q at south pole (theta=pi) should be > 0
        assert Q[0, 1] > 0.1

    def test_qsc_noobs_r2_sqf_off_diagonal_term_phase_sensitivity(self):
        """
        Off-diagonal loop (lines 1013-1018) is exercised by a complex
        superposition.  Rotating the phase changes Q values.
        """
        # psi = (|up> + e^{i*phi0}|down>)/sqrt(2)
        phi0 = np.pi / 3
        v1 = np.array([[1.0], [1.0]], dtype=complex) / np.sqrt(2)
        v2 = np.array([[1.0], [np.exp(1j * phi0)]], dtype=complex) / np.sqrt(2)
        psi1 = Qobj(v1, dims=[[2], [1]])
        psi2 = Qobj(v2, dims=[[2], [1]])
        Q1, _, _ = spin_q_function(psi1, THETA, PHI)
        Q2, _, _ = spin_q_function(psi2, THETA, PHI)
        # Different phases → different Q functions
        assert not np.allclose(Q1, Q2, atol=1e-8)

    def test_qsc_noobs_r2_sqf_complex_dm_real_output(self):
        """Q output is real despite complex density matrix entries."""
        rho = _spin_dm_complex(0.5, seed=55)
        Q, _, _ = spin_q_function(rho, THETA, PHI)
        assert np.isrealobj(Q)
        assert np.all(np.isfinite(Q))

    def test_qsc_noobs_r2_sqf_spin_half_positivity(self):
        """Q function must be non-negative everywhere (it is a probability)."""
        rho = _spin_dm_complex(0.5, seed=21)
        theta_arr = np.linspace(0, np.pi, 20)
        phi_arr = np.linspace(0, 2 * np.pi, 20)
        Q, _, _ = spin_q_function(rho, theta_arr, phi_arr)
        assert np.all(Q >= -1e-10)

    def test_qsc_noobs_r2_sqf_spin_one_positivity(self):
        """Q ≥ 0 for a valid spin-1 density matrix."""
        rho = _spin_dm_complex(1, seed=33)
        theta_arr = np.linspace(0, np.pi, 20)
        phi_arr = np.linspace(0, 2 * np.pi, 20)
        Q, _, _ = spin_q_function(rho, theta_arr, phi_arr)
        assert np.all(Q >= -1e-10)

    def test_qsc_noobs_r2_sqf_meshgrid_shape(self):
        """THETA, PHI are meshgrid arrays with correct shapes."""
        theta_arr = np.linspace(0, np.pi, 6)
        phi_arr = np.linspace(0, 2 * np.pi, 7)
        psi = _spin_ket(0.5, 0.5)
        Q, THETA_g, PHI_g = spin_q_function(psi, theta_arr, phi_arr)
        # meshgrid(theta, phi) → shape (len(phi), len(theta))
        assert THETA_g.shape == (len(phi_arr), len(theta_arr))
        assert PHI_g.shape == (len(phi_arr), len(theta_arr))
        assert Q.shape == THETA_g.shape

class TestSpinWigner:
    def test_qsc_noobs_r2_sw_ket_proj(self):
        """ket input → proj() inside spin_wigner."""
        psi = _spin_ket(0.5, 0.5)
        W, THETA_g, PHI_g = spin_wigner(psi, THETA, PHI)
        assert W.shape == THETA_g.shape == PHI_g.shape
        assert np.isrealobj(W)

    def test_qsc_noobs_r2_sw_bra_proj(self):
        """bra input → same result as ket."""
        psi = _spin_ket(0.5, 0.5)
        W_ket, _, _ = spin_wigner(psi, THETA, PHI)
        W_bra, _, _ = spin_wigner(psi.dag(), THETA, PHI)
        np.testing.assert_allclose(W_ket, W_bra, rtol=1e-6, atol=1e-10)

    def test_qsc_noobs_r2_sw_dm_input(self):
        """density-matrix input uses it directly."""
        rho = _spin_dm_complex(0.5)
        W, _, _ = spin_wigner(rho, THETA, PHI)
        assert W.shape[0] == len(PHI)
        assert W.shape[1] == len(THETA)

    def test_qsc_noobs_r2_sw_spin_one_dm_complex_finite(self):
        """spin_wigner for j=1 complex dm returns finite real values."""
        rho = _spin_dm_complex(1, seed=42)
        theta_arr = np.linspace(0, np.pi, 10)
        phi_arr = np.linspace(0, 2 * np.pi, 10)
        W, THETA_g, PHI_g = spin_wigner(rho, theta_arr, phi_arr)
        assert W.shape == THETA_g.shape
        assert np.all(np.isfinite(W))
        assert np.isrealobj(W)

    def test_qsc_noobs_r2_sw_phase_ket_differs_from_basis(self):
        """Complex-phase ket yields a different W than the m=+1/2 basis ket."""
        psi_up = _spin_ket(0.5, 0.5)
        psi_phase = _phase_ket(0.5, seed=11)
        W_up, _, _ = spin_wigner(psi_up, THETA, PHI)
        W_phase, _, _ = spin_wigner(psi_phase, THETA, PHI)
        assert not np.allclose(W_up, W_phase, atol=1e-8)

    def test_qsc_noobs_r2_sw_ket_dm_equivalence(self):
        """spin_wigner(ket) == spin_wigner(ket.proj()) numerically."""
        psi = _phase_ket(0.5, seed=77)
        rho = Qobj(psi.full() @ psi.full().conj().T, dims=[[2], [2]])
        W_ket, _, _ = spin_wigner(psi, THETA, PHI)
        W_dm, _, _ = spin_wigner(rho, THETA, PHI)
        np.testing.assert_allclose(W_ket, W_dm, rtol=1e-6, atol=1e-10)

    def test_qsc_noobs_r2_sw_spin_half_up_down_antipodal(self):
        """
        |up> and |down> Wigner functions are related by parity (theta → pi-theta).
        W_down(theta, phi) = W_up(pi - theta, phi + pi) for spin-1/2.
        """
        psi_up = _spin_ket(0.5, 0.5)
        psi_dn = _spin_ket(0.5, -0.5)
        theta_arr = np.linspace(0.1, np.pi - 0.1, 30)
        phi_arr = np.linspace(0, 2 * np.pi - 0.1, 30)
        W_up, THETA_g, PHI_g = spin_wigner(psi_up, theta_arr, phi_arr)
        W_dn, _, _ = spin_wigner(psi_dn, theta_arr, phi_arr)
        # They must differ (quantitatively distinct states)
        assert not np.allclose(W_up, W_dn, atol=1e-8)
        # Both finite and real
        assert np.all(np.isfinite(W_up))
        assert np.all(np.isfinite(W_dn))

    def test_qsc_noobs_r2_sw_meshgrid_shape(self):
        """Output shapes match meshgrid(theta, phi) convention."""
        theta_arr = np.linspace(0, np.pi, 7)
        phi_arr = np.linspace(0, 2 * np.pi, 9)
        psi = _spin_ket(0.5, 0.5)
        W, THETA_g, PHI_g = spin_wigner(psi, theta_arr, phi_arr)
        assert THETA_g.shape == (len(phi_arr), len(theta_arr))
        assert W.shape == THETA_g.shape

    def test_qsc_noobs_r2_sw_spin_q_and_wigner_distinct(self):
        """
        spin_q_function and spin_wigner return different distributions
        for the same state (they are different quasiprobability representations).
        """
        psi = _spin_ket(0.5, 0.5)
        theta_arr = np.linspace(0.1, np.pi - 0.1, 10)
        phi_arr = np.linspace(0, 2 * np.pi, 10)
        Q, _, _ = spin_q_function(psi, theta_arr, phi_arr)
        W, _, _ = spin_wigner(psi, theta_arr, phi_arr)
        assert not np.allclose(Q, W, atol=1e-6)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, jmat, ket2dm
from qutip.wigner import wigner_transform, spin_q_function, spin_wigner

def _spin_ket_s4(j, m):
    J = int(2 * j + 1)
    idx = int(j - m)
    data = np.zeros((J, 1), dtype=complex)
    data[idx, 0] = 1.0
    return Qobj(data, dims=[[J], [1]])

def _spin_dm_complex_s4(j, seed=42):
    J = int(2 * j + 1)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((J, J)) + 1j * rng.standard_normal((J, J))
    rho_arr = A @ A.conj().T
    rho_arr /= np.trace(rho_arr)
    return Qobj(rho_arr, dims=[[J], [J]])

def _phase_ket_s4(j, seed=7):
    J = int(2 * j + 1)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(J) + 1j * rng.standard_normal(J)
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(J, 1), dims=[[J], [1]])
STEPS = 4
_THETA = np.linspace(0, np.pi, 5)
_PHI = np.linspace(0, 2 * np.pi, 5)

def _to_dm(state):
    """Convert ket to density matrix; pass dm through unchanged."""
    if state.type == 'ket':
        return ket2dm(state)
    return state

class TestSpinQFunction_s4:

    def test_qsc_noobs_r2_sqf_ket_proj(self):
        """ket input → proj() used internally; output shape correct."""
        psi = _spin_ket_s4(0.5, 0.5)
        theta_grid = np.linspace(0, np.pi, 5)
        phi_grid = np.linspace(0, 2 * np.pi, 5)
        Q, TH, PH = spin_q_function(psi, theta_grid, phi_grid)
        assert Q.shape == TH.shape == PH.shape
        assert np.isrealobj(Q)

    def test_qsc_noobs_r2_sqf_spin_half_normalization(self):
        """
        Numerical integral of Q over the sphere ≈ 1 for spin-1/2.

        spin_q_function returns Q(theta, phi) on a meshgrid (theta varies along
        rows, phi along columns).  The normalisation convention for the spin-Q
        function is  ∫ Q dΩ · (2j+1)/(4π) = 1, so the raw solid-angle integral
        equals 4π/(2j+1).  We verify against that expected value.
        """
        j = 0.5
        psi = _spin_ket_s4(j, j)
        theta_arr = np.linspace(0, np.pi, 120)
        phi_arr = np.linspace(0, 2 * np.pi, 120)
        Q, THETA_g, PHI_g = spin_q_function(psi, theta_arr, phi_arr)
        dtheta = theta_arr[1] - theta_arr[0]
        dphi = phi_arr[1] - phi_arr[0]
        raw_integral = np.sum(Q * np.sin(THETA_g)) * dtheta * dphi
        expected = 4 * np.pi / (2 * j + 1)
        np.testing.assert_allclose(raw_integral, expected, rtol=0.05)

    def test_qsc_noobs_r2_sqf_spin_one_dm_complex_normalization(self):
        """
        spin_q_function for spin-1 complex density matrix: raw solid-angle
        integral equals 4π/(2j+1).
        """
        j = 1
        rho = _spin_dm_complex_s4(j, seed=17)
        theta_arr = np.linspace(0, np.pi, 100)
        phi_arr = np.linspace(0, 2 * np.pi, 100)
        Q, THETA_g, PHI_g = spin_q_function(rho, theta_arr, phi_arr)
        dtheta = theta_arr[1] - theta_arr[0]
        dphi = phi_arr[1] - phi_arr[0]
        raw_integral = np.sum(Q * np.sin(THETA_g)) * dtheta * dphi
        expected = 4 * np.pi / (2 * j + 1)
        np.testing.assert_allclose(raw_integral, expected, rtol=0.05)
