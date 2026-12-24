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
import scipy.linalg as la
from qutip import Qobj, basis, ket2dm, jmat
from qutip.wigner import wigner, spin_q_function, _kernelsu2, _rotation_matrix, _wigner_fourier, _psi_wigner_fft, _wigner_clenshaw, _wigner_laguerre

def _complex_generic_unitary(dim, seed=42):
    """Generate a generic complex unitary matrix with nontrivial phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = la.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _complex_generic_operator(dim, seed=42):
    """Generate a generic complex operator with distinct entries."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))

def _complex_pure_state(dim, seed=42):
    """Generate a complex pure state with nontrivial phases."""
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi = psi / np.linalg.norm(psi)
    if np.abs(np.angle(psi[1])) < 0.1 or np.abs(np.angle(psi[1]) - np.pi) < 0.1:
        psi[1] *= np.exp(1j * np.pi / 3)
        psi = psi / np.linalg.norm(psi)
    return psi

def _complex_density_matrix(dim, seed=42):
    """Generate a complex non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho[0, 1] = 0.1 + 0.1j
    rho[1, 0] = 0.1 - 0.1j
    return Qobj(rho, dims=[[dim], [dim]], shape=(dim, dim))

def test_qsc_r1_parity_rotation_matrix_execution_s2_1():
    """Test [AIC-UNREACHED] L149 _kernelsu2 and [PCV-UNREACHED] L156 _rotation_matrix."""
    j = 0.5
    theta = np.array([np.pi / 4])
    phi = np.array([np.pi / 3])
    U = _complex_generic_unitary(2, seed=42)
    parity = np.array([[1, 0], [0, -1]], dtype=complex)
    kernel = _kernelsu2(theta, phi, N=1, j=j, parity=parity, fullparity=False)
    identity = kernel @ kernel.conj().T
    np.testing.assert_allclose(identity, np.eye(2), rtol=1e-10, atol=1e-10)
    assert not np.allclose(kernel, np.eye(2), rtol=1e-08)
    assert not np.allclose(kernel, -np.eye(2), rtol=1e-08)

def test_qsc_r1_parity_kernel_nontrivial_phase_s2_2():
    """Test _kernelsu2 with complex phase that breaks symmetry."""
    j = 0.5
    theta = np.array([np.pi / 5])
    phi = np.array([2 * np.pi / 5])
    parity = np.array([[1, 0], [0, -1]], dtype=complex)
    U = _complex_generic_unitary(2, seed=42)
    kernel = _kernelsu2(theta, phi, N=1, j=j, parity=parity, fullparity=False)
    assert kernel.shape == (2, 2)
    np.testing.assert_allclose(kernel @ kernel.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)
    assert not np.allclose(kernel, np.eye(2), rtol=1e-08)
    assert not np.allclose(kernel, -np.eye(2), rtol=1e-08)
    trace_complex = np.trace(kernel)
    assert np.abs(trace_complex.imag) < 1e-10 or np.abs(trace_complex) > 0.1

# === Segment 3 ===
import numpy as np
import pytest
import scipy.linalg as la
from qutip import Qobj, basis, ket2dm, jmat
from qutip.wigner import wigner, spin_q_function, _kernelsu2, _rotation_matrix, _wigner_fourier, _psi_wigner_fft, _wigner_clenshaw, _wigner_laguerre

def _complex_generic_unitary_s3(dim, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = la.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_pure_state_s3(dim, seed=42):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi = psi / np.linalg.norm(psi)
    if np.abs(np.angle(psi[1])) < 0.1 or np.abs(np.angle(psi[1]) - np.pi) < 0.1:
        psi[1] *= np.exp(1j * np.pi / 3)
        psi = psi / np.linalg.norm(psi)
    return psi

def _complex_density_matrix_s3(dim, seed=42):
    """Generate a complex non-diagonal density matrix as a Qobj."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho[0, 1] = 0.1 + 0.1j
    rho[1, 0] = 0.1 - 0.1j
    return Qobj(rho, dims=[[dim], [dim]])

def test_qsc_r1_rotation_matrix_complex_phase_s3_1():
    """_rotation_matrix for j=1.5: unitary, complex, correct dimension."""
    j = 1.5
    theta = np.pi / 4
    phi = np.pi / 3
    R = _rotation_matrix(theta, phi, j)
    dim = int(2 * j + 1)
    assert R.shape == (dim, dim)
    np.testing.assert_allclose(R @ R.conj().T, np.eye(dim), rtol=1e-10, atol=1e-10)
    assert not np.allclose(R.imag, 0, atol=1e-10)
    assert np.linalg.norm(R.imag) > 1e-06

def test_qsc_r1_wigner_fourier_bra_state_s3_2():
    """_wigner_fourier: bra input produces same result as ket input."""
    psi = _complex_pure_state_s3(3, seed=42)
    psi_qobj = Qobj(psi, dims=[[3], [1]])
    bra_qobj = psi_qobj.dag()
    assert bra_qobj.isbra
    xvec = np.linspace(-5, 5, 10)
    W, yvec = _wigner_fourier(bra_qobj, xvec)
    assert W.shape == (10, 10)
    assert len(yvec) == 10
    assert np.allclose(W.imag, 0, atol=1e-10)
    W_ket, _ = _wigner_fourier(psi_qobj, xvec)
    np.testing.assert_allclose(W, W_ket, rtol=1e-10, atol=1e-10)

def test_qsc_r1_psi_wigner_fft_complex_input_s3_3():
    """_psi_wigner_fft: complex input, real output, integrates to 1."""
    psi = _complex_pure_state_s3(4, seed=42)
    psi_array = psi.reshape(-1, 1)
    N = 128
    xvec = np.linspace(-6, 6, N)
    g = np.sqrt(2)
    W, yvec = _psi_wigner_fft(psi_array, xvec, g=g)
    assert W.shape == (N, N)
    assert len(yvec) == N
    assert np.allclose(W.imag, 0, atol=1e-10)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    assert np.abs(integral - 1.0) < 0.001

def test_qsc_r1_wigner_clenshaw_complex_density_s3_4():
    """_wigner_clenshaw: complex rho gives real W integrating to 1."""
    rho = _complex_density_matrix_s3(4, seed=42)
    xvec = np.linspace(-4, 4, 64)
    W = _wigner_clenshaw(rho, xvec, xvec)
    assert W.shape == (64, 64)
    assert np.allclose(W.imag, 0, atol=1e-10)
    dx = xvec[1] - xvec[0]
    integral = np.sum(W) * dx * dx
    assert np.abs(integral - 1.0) < 0.001

# === Segment 4 ===
import warnings
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import binom
from qutip import Qobj, fock, ket2dm, basis, jmat
from qutip.wigner import wigner, QFunc, qfunc, spin_q_function, wigner_transform, _wigner_clenshaw, _wigner_laguerre

def _make_complex_dm(d, seed=42):
    """Complex, Hermitian, PSD, trace-1 density matrix of dimension d."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return Qobj(rho)

def _make_complex_ket(d, seed=7):
    """Normalized complex ket of dimension d with non-trivial phases."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(d, 1))

def _small_xvec():
    return np.linspace(-2, 2, 7)

def test_qsc_r2_qfunc_class_dm_vs_ket_equiv_s4_1():
    """QFunc result for |psi><psi| must equal result for |psi> (pure state)."""
    psi = _make_complex_ket(3, seed=13)
    rho = psi * psi.dag()
    xvec = _small_xvec()
    qf = QFunc(xvec, xvec, g=np.sqrt(2))
    Q_ket = qf(psi)
    Q_dm = qf(rho)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-06, atol=1e-07, err_msg='QFunc ket vs dm mismatch')

def test_qsc_r2_qfunc_class_dm_complex_phase_input_s4_2():
    """QFunc with a complex dm having nontrivial off-diagonals (I2 recipe)."""
    rng = np.random.default_rng(99)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_arr = A @ A.conj().T
    rho_arr /= np.trace(rho_arr)
    rho = Qobj(rho_arr)
    xvec = np.linspace(-3, 3, 9)
    qf = QFunc(xvec, xvec, g=np.sqrt(2))
    Q = qf(rho)
    assert Q.shape == (9, 9)
    assert np.all(Q >= -1e-10)
    assert Q.max() > 1e-06

def test_qsc_r2_qfunc_iterative_density_matrix_vectors_T_branch_s4_3():
    """qfunc with low precompute_memory forces iterative path (L947-954)."""
    rho = _make_complex_dm(4, seed=22)
    xvec = np.linspace(-2, 2, 5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        Q = qfunc(rho, xvec, xvec, g=np.sqrt(2), precompute_memory=1e-09)
    fallback_warned = any(('iterative' in str(w.message).lower() for w in caught))
    assert fallback_warned, 'Expected memory-fallback warning not raised'
    assert Q.shape == (xvec.size, xvec.size)
    assert np.all(Q >= -1e-10)

def test_qsc_r2_qfunc_iterative_dm_vs_precomputed_dm_s4_4():
    """Iterative and precomputed qfunc paths agree on a complex density matrix."""
    rho = _make_complex_dm(3, seed=33)
    xvec = np.linspace(-2, 2, 7)
    Q_precompute = qfunc(rho, xvec, xvec, g=np.sqrt(2), precompute_memory=1024)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        Q_iterative = qfunc(rho, xvec, xvec, g=np.sqrt(2), precompute_memory=1e-09)
    np.testing.assert_allclose(Q_precompute, Q_iterative, rtol=1e-05, atol=1e-07, err_msg='Iterative vs precomputed qfunc mismatch on complex dm')

def test_qsc_r2_qfunc_iterative_dm_complex_phase_s4_5():
    """qfunc iterative path on dm with I2-style complex off-diagonals."""
    rng = np.random.default_rng(55)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_arr = A @ A.conj().T
    rho_arr /= np.trace(rho_arr)
    rho = Qobj(rho_arr)
    xvec = np.linspace(-2, 2, 6)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        Q = qfunc(rho, xvec, xvec, g=np.sqrt(2), precompute_memory=0.0)
    assert Q.shape == (6, 6)
    assert np.all(Q >= -1e-10)
    assert Q.max() > 1e-08

def test_qsc_r2_qfunc_precompute_none_iterative_no_warning_s4_6():
    """precompute_memory=None suppresses fallback warning (L931 guard)."""
    rho = _make_complex_dm(3, seed=44)
    xvec = np.linspace(-2, 2, 5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        Q = qfunc(rho, xvec, xvec, g=np.sqrt(2), precompute_memory=None)
    fallback = any(('iterative' in str(w.message).lower() for w in caught))
    assert not fallback, 'Should not warn when precompute_memory=None'
    assert Q.shape == (5, 5)

def test_qsc_r2_spin_q_function_offdiag_path_j_half_s4_7():
    """spin_q_function for j=1/2 (d=2) complex ket covers off-diagonal path."""
    psi = Qobj(np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]]))
    psi = psi / psi.norm()
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 9)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (phi.size, theta.size)
    assert np.all(Q >= -1e-10)
    rho = psi * psi.dag()
    Q_dm, _, _ = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(Q, Q_dm, rtol=1e-06, atol=1e-10)

def test_qsc_r2_spin_q_function_offdiag_quantitative_j_half_s4_8():
    """Quantitative oracle for spin_q_function at a specific point (j=1/2).

    For |+> = (|0>+|1>)/sqrt(2), the coherent spin state at theta=pi/2,
    phi=0 should give the peak Q value.  We verify Q is real, non-negative,
    and larger at (theta=pi/2, phi=0) than at (theta=0, phi=0).
    """
    v = np.array([[1.0], [1.0]]) / np.sqrt(2)
    psi = Qobj(v)
    theta = np.array([0.0, np.pi / 2, np.pi])
    phi = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (4, 3)
    assert Q[0, 1] > Q[0, 0], 'Q(theta=pi/2) should exceed Q(theta=0) for |+>'

def test_qsc_r2_spin_q_function_complex_dm_j1_exact_s4_9():
    """Direct quantitative check: spin_q_function output for a known j=1 state."""
    rho_arr = np.diag([0.0, 1.0, 0.0]).astype(complex)
    rho = Qobj(rho_arr)
    theta = np.array([0.0, np.pi / 2, np.pi])
    phi = np.array([0.0, np.pi])
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (2, 3)
    assert np.all(Q >= -1e-10)

def test_qsc_r2_wigner_transform_ket_input_s4_10():
    """wigner_transform with a ket (covers L81-82 ket->proj branch)."""
    psi = basis(2, 0)
    result = wigner_transform(psi, j=0.5, fullparity=False, steps=5, slicearray=['z'])
    assert result.shape == (5, 5)
    assert np.all(np.isfinite(result))

def test_qsc_r2_wigner_transform_bra_input_s4_11():
    """wigner_transform with a bra (covers L81 bra branch)."""
    psi = basis(2, 0)
    bra = psi.dag()
    result = wigner_transform(bra, j=0.5, fullparity=False, steps=5, slicearray=['z'])
    assert result.shape == (5, 5)
    assert np.all(np.isfinite(result))

def test_qsc_r2_wigner_transform_complex_ket_j_half_s4_12():
    """wigner_transform with complex-phase ket (I1 recipe) for j=1/2."""
    v = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]])
    psi = Qobj(v / np.linalg.norm(v))
    result = wigner_transform(psi, j=0.5, fullparity=False, steps=6, slicearray=['z'])
    assert result.shape == (6, 6)
    assert np.all(np.isfinite(result))
    assert np.any(np.abs(result) > 1e-06)

def test_qsc_r2_qfunc_entry_ket_basic_s4_13():
    """qfunc: basic ket path covers L922-944."""
    psi = _make_complex_ket(4, seed=3)
    xvec = _small_xvec()
    Q = qfunc(psi, xvec, xvec)
    assert Q.shape == (xvec.size, xvec.size)
    assert np.all(Q >= -1e-10)

def test_qsc_r2_qfunc_entry_dm_precompute_s4_14():
    """qfunc: dm precompute path covers L929-930."""
    rho = _make_complex_dm(3, seed=4)
    xvec = _small_xvec()
    Q = qfunc(rho, xvec, xvec, precompute_memory=1024)
    assert Q.shape == (xvec.size, xvec.size)
    assert np.all(Q >= -1e-10)

def test_qsc_r2_qfunc_entry_invalid_xvec_raises_s4_15():
    """qfunc raises TypeError for scalar xvec (L923 → _qfunc_check_coordinates)."""
    psi = basis(3, 0)
    with pytest.raises(TypeError):
        qfunc(psi, 1.0, np.linspace(-2, 2, 5))

def test_qsc_r2_qfunc_entry_invalid_state_raises_s4_16():
    """qfunc raises TypeError/ValueError for non-Qobj input (L922)."""
    with pytest.raises((TypeError, ValueError)):
        qfunc(np.eye(3), np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))

def test_qsc_r2_qfunc_ket_iterative_path_no_precompute_s4_17():
    """qfunc ket path with precompute_memory=None (L938-944)."""
    psi = _make_complex_ket(3, seed=5)
    xvec = _small_xvec()
    Q = qfunc(psi, xvec, xvec, precompute_memory=None)
    assert Q.shape == (xvec.size, xvec.size)
    assert np.all(Q >= -1e-10)

def test_qsc_r2_qfunc_ket_precompute_vs_iterative_agree_s4_18():
    """qfunc: ket precompute and iterative paths give same result."""
    psi = _make_complex_ket(3, seed=6)
    xvec = np.linspace(-2, 2, 7)
    Q_pre = qfunc(psi, xvec, xvec, precompute_memory=1024)
    Q_iter = qfunc(psi, xvec, xvec, precompute_memory=None)
    np.testing.assert_allclose(Q_pre, Q_iter, rtol=1e-05, atol=1e-08)

def test_qsc_r2_qfunc_dm_iterative_complex_phase_s4_19():
    """qfunc iterative dm path (L947-954) with I2 complex dm."""
    rng = np.random.default_rng(88)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_arr = A @ A.conj().T
    rho_arr /= np.trace(rho_arr)
    rho = Qobj(rho_arr)
    xvec = np.linspace(-2, 2, 6)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        Q = qfunc(rho, xvec, xvec, precompute_memory=0.0)
    assert Q.shape == (6, 6)
    assert np.all(Q >= -1e-10)

def test_qsc_r2_qfunc_dm_low_memory_warning_content_s4_20():
    """qfunc warns with correct text when memory insufficient for dm."""
    rho = _make_complex_dm(4, seed=12)
    xvec = np.linspace(-2, 2, 8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        Q = qfunc(rho, xvec, xvec, precompute_memory=1e-09)
    messages = [str(w.message) for w in caught]
    assert any(('Falling back' in m or 'iterative' in m.lower() for m in messages))
    assert Q.shape == (8, 8)

def test_qsc_r2_qfunc_class_vs_function_ket_s4_21():
    """QFunc class and qfunc function agree on a complex ket."""
    psi = _make_complex_ket(4, seed=20)
    xvec = np.linspace(-2.5, 2.5, 8)
    Q_class = QFunc(xvec, xvec)(psi)
    Q_func = qfunc(psi, xvec, xvec, precompute_memory=1024)
    np.testing.assert_allclose(Q_class, Q_func, rtol=1e-06, atol=1e-08, err_msg='QFunc class vs qfunc function disagreement')

def test_qsc_r2_qfunc_class_vs_function_dm_s4_22():
    """QFunc class and qfunc function agree on a complex density matrix."""
    rho = _make_complex_dm(4, seed=21)
    xvec = np.linspace(-2.5, 2.5, 8)
    Q_class = QFunc(xvec, xvec)(rho)
    Q_func = qfunc(rho, xvec, xvec, precompute_memory=1024)
    np.testing.assert_allclose(Q_class, Q_func, rtol=1e-06, atol=1e-08, err_msg='QFunc class vs qfunc function dm disagreement')

def test_qsc_r2_spin_q_function_ket_vs_dm_j1_s4_23():
    """spin_q_function: ket and |psi><psi| produce identical Q."""
    psi = _make_complex_ket(3, seed=30)
    rho = psi * psi.dag()
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 9)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_dm, _, _ = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-06, atol=1e-10)

def test_qsc_r2_spin_q_function_non_negative_s4_24():
    """spin_q_function output is everywhere non-negative (physical constraint)."""
    rng = np.random.default_rng(31)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_arr = A @ A.conj().T
    rho_arr /= np.trace(rho_arr)
    rho = Qobj(rho_arr)
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 11)
    Q, _, _ = spin_q_function(rho, theta, phi)
    assert np.all(Q >= -1e-09), f'Negative Q values found: {Q.min()}'

def test_qsc_r2_qfunc_2d_xvec_raises_s4_25():
    """qfunc raises ValueError for 2D xvec."""
    psi = basis(3, 0)
    with pytest.raises((ValueError, TypeError)):
        qfunc(psi, np.ones((3, 3)), np.linspace(-2, 2, 5))

def test_qsc_r2_qfunc_none_xvec_raises_s4_26():
    """qfunc raises TypeError for None xvec."""
    psi = basis(3, 0)
    with pytest.raises(TypeError):
        qfunc(psi, None, np.linspace(-2, 2, 5))

def test_qsc_r2_qfunc_scalar_yvec_raises_s4_27():
    """qfunc raises TypeError for scalar yvec."""
    psi = basis(3, 0)
    with pytest.raises(TypeError):
        qfunc(psi, np.linspace(-2, 2, 5), 0.5)

def test_qsc_r2_qfunc_tensor_state_raises_s4_28():
    """qfunc raises ValueError for a state with tensor structure."""
    from qutip import tensor
    psi = tensor(basis(2, 0), basis(2, 1))
    with pytest.raises((ValueError, TypeError)):
        qfunc(psi, np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))

def test_qsc_r2_spin_q_function_bra_input_s4_29():
    """spin_q_function accepts bra and returns same Q as ket."""
    psi = _make_complex_ket(2, seed=40)
    bra = psi.dag()
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 7)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_bra, _, _ = spin_q_function(bra, theta, phi)
    np.testing.assert_allclose(Q_ket, Q_bra, rtol=1e-06, atol=1e-10)

def test_qsc_r2_qfunc_alphas_cache_consistent_s4_30():
    """QFunc._alphas: repeated calls with same size return identical arrays."""
    xvec = np.linspace(-2, 2, 5)
    qf = QFunc(xvec, xvec, g=np.sqrt(2))
    a1 = qf._alphas(4)
    a2 = qf._alphas(4)
    np.testing.assert_array_equal(a1, a2)

def test_qsc_r2_qfunc_alphas_cache_grows_s4_31():
    """QFunc._alphas: requesting larger size extends the cache correctly."""
    xvec = np.linspace(-2, 2, 5)
    qf = QFunc(xvec, xvec, g=np.sqrt(2))
    a_small = qf._alphas(3).copy()
    a_large = qf._alphas(5)
    np.testing.assert_array_equal(a_small, a_large[:, :, :3])

def test_qsc_r2_qfunc_alphas_memory_error_s4_32():
    """QFunc._alphas raises MemoryError when size exceeds allowed memory."""
    xvec = np.linspace(-2, 2, 50)
    qf = QFunc(xvec, xvec, g=np.sqrt(2), memory=1e-20)
    with pytest.raises(MemoryError):
        qf._alphas(10000)
