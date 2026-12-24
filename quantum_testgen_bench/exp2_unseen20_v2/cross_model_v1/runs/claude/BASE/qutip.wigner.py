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
