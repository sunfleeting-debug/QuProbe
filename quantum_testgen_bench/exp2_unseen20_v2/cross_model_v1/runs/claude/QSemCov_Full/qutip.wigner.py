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
import importlib
import numpy as np
import pytest
import scipy.linalg as la
import scipy.special
from qutip import Qobj, basis, ket2dm, qeye, spre, tensor
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform
qw = importlib.import_module('qutip.wigner')

def test_qsc_r1_rotation_matrix_and_complex_kernel_use_adjoint_s2_1():
    theta = 0.73
    phi = 0.37
    j = 1
    actual_rotation = qw._rotation_matrix(theta, phi, j)
    expected_rotation = la.expm(1j * phi * qw.jmat(j, 'z').full()) @ la.expm(1j * theta * qw.jmat(j, 'y').full())
    np.testing.assert_allclose(actual_rotation, expected_rotation, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(actual_rotation.conj().T @ actual_rotation, np.eye(3), rtol=1e-13, atol=1e-14)
    assert np.linalg.norm(actual_rotation.imag) > 0.2
    assert np.linalg.norm(actual_rotation - actual_rotation.T) > 0.2
    theta_pair = np.array([0.43, 1.11])
    phi_pair = np.array([0.29, 0.83])
    one_particle_parity = qw._parity(2, 0.5)
    unitary = np.kron(qw._rotation_matrix(theta_pair[0], phi_pair[0], 0.5), qw._rotation_matrix(theta_pair[1], phi_pair[1], 0.5))
    product_parity = np.kron(one_particle_parity, one_particle_parity)
    expected_kernel = unitary @ product_parity @ unitary.conj().T
    actual_kernel = qw._kernelsu2(theta_pair, phi_pair, N=2, j=0.5, parity=one_particle_parity.copy(), fullparity=False)
    np.testing.assert_allclose(actual_kernel, expected_kernel, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(actual_kernel, actual_kernel.conj().T, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(actual_kernel), np.linalg.eigvalsh(product_parity), rtol=1e-12, atol=1e-13)
    wrong_transpose_kernel = unitary @ product_parity @ unitary.T
    assert np.linalg.norm(actual_kernel - wrong_transpose_kernel) > 0.1
    full_parity = qw._parity(4, 0.5)
    actual_full_kernel = qw._kernelsu2(theta_pair, phi_pair, 2, 0.5, full_parity, True)
    expected_full_kernel = unitary @ full_parity @ unitary.conj().T
    np.testing.assert_allclose(actual_full_kernel, expected_full_kernel, rtol=1e-13, atol=1e-14)

def test_qsc_r1_parity_lambda_and_angle_slices_have_exact_semantics_s2_2():
    expected_lambda = np.diag([np.sqrt(1 / 3), np.sqrt(1 / 3), -2 * np.sqrt(1 / 3)])
    np.testing.assert_allclose(qw._lambda_f(3), expected_lambda, rtol=1e-14, atol=1e-14)
    expected_parity = (np.eye(3) - np.sqrt((3 - 1) * 3 * (3 + 1) / 2) * expected_lambda) / 3
    np.testing.assert_allclose(qw._parity(3, 0.5), expected_parity, rtol=1e-14, atol=1e-14)
    theta = np.array([[0.1, 0.4, 0.9], [0.2, 0.5, 1.0], [0.3, 0.6, 1.1], [0.7, 0.8, 1.2]])
    phi = np.array([[0.11, 0.22, 0.33], [0.44, 0.55, 0.66], [0.77, 0.88, 0.99], [1.1, 1.2, 1.3]])
    expected_theta = theta.copy()
    expected_phi = phi.copy()
    expected_theta[0] = np.pi - expected_theta[0]
    expected_phi[0] = -expected_phi[0]
    expected_theta[1] = np.pi - expected_theta[1]
    expected_phi[1] = np.pi - expected_phi[1]
    expected_phi[2] += np.pi
    actual_theta, actual_phi = qw._angle_slice(np.array(['x', 'y', 'z', '']), theta.copy(), phi.copy())
    np.testing.assert_allclose(actual_theta, expected_theta, atol=0, rtol=0)
    np.testing.assert_allclose(actual_phi, expected_phi, atol=0, rtol=0)

def test_qsc_r1_wigner_transform_matches_explicit_rotated_parity_expectations_s2_3():
    coefficients = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(coefficients)
    rho = np.outer(coefficients, coefficients.conj())
    steps = 4
    actual = wigner_transform(psi, j=0.5, fullparity=True, steps=steps, slicearray=['z'])
    theta = np.linspace(0, np.pi, steps)[None, :]
    phi = np.linspace(0, 2 * np.pi, steps)[None, :]
    theta, phi = qw._angle_slice(np.array(['z']), theta.copy(), phi.copy())
    parity = qw._parity(2, 0.5)
    expected = np.empty((steps, steps))
    for t in range(steps):
        for p in range(steps):
            rotation = qw._rotation_matrix(theta[0, t], phi[0, p], 0.5)
            kernel = rotation @ parity @ rotation.conj().T
            expected[t, p] = np.trace(rho @ kernel).real
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    assert np.ptp(actual) > 0.5
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_transform(spre(qeye(2)), 0.5, True, steps=2, slicearray=['z'])

def test_qsc_r1_wigner_methods_agree_for_phase_rich_state_and_offset_embedding_s2_4():
    coefficients = np.array([0.37, 0.53 * np.exp(0.47j), 0.71 * np.exp(-0.81j)], dtype=complex)
    coefficients /= np.linalg.norm(coefficients)
    state = Qobj(coefficients)
    rho = ket2dm(state)
    xvec = np.linspace(-1.7, 1.5, 7)
    yvec = np.linspace(-1.4, 1.8, 6)
    iterative = wigner(state, xvec, yvec, method='iterative')
    laguerre = wigner(state, xvec, yvec, method='laguerre')
    clenshaw = wigner(state, xvec, yvec, method='clenshaw')
    sparse_clenshaw = wigner(Qobj(rho.full(), dims=rho.dims), xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(iterative, laguerre, rtol=2e-11, atol=2e-12)
    np.testing.assert_allclose(iterative, clenshaw, rtol=2e-11, atol=2e-12)
    np.testing.assert_allclose(sparse_clenshaw, clenshaw, rtol=2e-11, atol=2e-12)
    assert np.ptp(iterative) > 0.1
    embedded = np.zeros((4, 4), dtype=complex)
    embedded[1:, 1:] = rho.full()
    embedded_rho = Qobj(embedded)
    expected_offset = wigner(embedded_rho, xvec, yvec, method='clenshaw')
    for method in ('iterative', 'laguerre', 'clenshaw'):
        actual_offset = wigner(rho, xvec, yvec, method=method, offset=1)
        np.testing.assert_allclose(actual_offset, expected_offset, rtol=3e-11, atol=3e-12)
    vacuum = basis(4, 0)
    vacuum_wigner = wigner(vacuum, xvec, yvec, method='clenshaw')
    xgrid, ygrid = np.meshgrid(xvec, yvec)
    expected_vacuum = np.exp(-(xgrid ** 2 + ygrid ** 2)) / np.pi
    np.testing.assert_allclose(vacuum_wigner, expected_vacuum, rtol=1e-13, atol=1e-14)

def test_qsc_r1_oscillator_and_laguerre_helpers_match_special_functions_s2_5():
    points = np.array([-1.3, -0.4, 0.2, 1.1])
    actual = qw._osc_eigen(4, points)
    expected = np.empty_like(actual)
    for n in range(4):
        expected[n] = np.exp(-points ** 2 / 2) * scipy.special.eval_hermite(n, points) / (np.pi ** 0.25 * np.sqrt(2 ** n * scipy.special.factorial(n)))
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)
    x = np.array([[0.2, 1.1], [2.3, 4.0]])
    coefficients = np.array([0.7 + 0.2j, -0.3 + 0.8j, 1.1 - 0.4j, -0.2 - 0.6j])
    degree = 2
    expected_series = np.zeros_like(x, dtype=complex)
    for n, coefficient in enumerate(coefficients):
        normalization = (-1) ** n * np.sqrt(scipy.special.factorial(degree) * scipy.special.factorial(n) / scipy.special.factorial(degree + n))
        expected_series += coefficient * normalization * scipy.special.eval_genlaguerre(n, degree, x)
    actual_series = qw._wig_laguerre_val(degree, x, coefficients)
    np.testing.assert_allclose(actual_series, expected_series, rtol=1e-12, atol=1e-13)
    assert np.linalg.norm(actual_series.imag) > 0.1

def test_qsc_r1_qfunc_matches_explicit_coherent_state_quadratic_form_s2_6():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=4) + 1j * rng.normal(size=4)
    raw /= np.linalg.norm(raw)
    ket = Qobj(raw)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    density = matrix @ matrix.conj().T
    density /= np.trace(density)
    rho = Qobj(density)
    xvec = np.array([-1.1, -0.2, 0.7, 1.4])
    yvec = np.array([-0.8, 0.3, 1.2])
    g = 1.31
    xgrid, ygrid = np.meshgrid(xvec, yvec)
    alpha_conjugate = 0.5 * g * (xgrid - 1j * ygrid)
    prefactor = np.exp(-0.5 * np.abs(alpha_conjugate) ** 2)
    coherent_coefficients = np.stack([prefactor * alpha_conjugate ** n / np.sqrt(scipy.special.factorial(n)) for n in range(4)], axis=-1)
    expected_ket = g ** 2 / 4 * np.abs(np.einsum('...n,n->...', coherent_coefficients, raw)) ** 2 / np.pi
    expected_rho = g ** 2 / 4 * np.einsum('...i,ij,...j->...', coherent_coefficients, density, coherent_coefficients.conj()).real / np.pi
    np.testing.assert_allclose(qfunc(ket, xvec, yvec, g=g), expected_ket, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(QFunc(xvec, yvec, g=g)(ket), expected_ket, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(QFunc(xvec, yvec, g=g)(rho), expected_rho, rtol=2e-12, atol=2e-13)
    with pytest.warns(UserWarning, match='Falling back to iterative algorithm'):
        iterative_rho = qfunc(rho, xvec, yvec, g=g, precompute_memory=0)
    np.testing.assert_allclose(iterative_rho, expected_rho, rtol=3e-12, atol=3e-13)

def test_qsc_r1_coherent_grid_cache_and_cutoff_formula_are_quantitative_s2_7():
    xvec = np.array([-0.6, 0.4])
    yvec = np.array([-0.3, 0.8])
    g = 1.2
    grid = qw._QFuncCoherentGrid(xvec, yvec, g)
    exact = grid(0, 4, cutoff=170)
    expected_exact = np.stack([grid.prefactor * grid.grid ** n / np.sqrt(scipy.special.factorial(n)) for n in range(4)], axis=-1)
    np.testing.assert_allclose(exact, expected_exact, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(grid._start(3), grid.prefactor * grid.grid ** 3, rtol=1e-14, atol=1e-15)
    cutoff_values = grid(0, 4, cutoff=2)
    expected_cutoff = expected_exact.copy()
    for n in (2, 3):
        expected_cutoff[:, :, n] = (grid.grid * np.e ** 0.5 * n ** (-0.5)) ** n * ((2 * n + 1 / 3) * np.pi) ** (-0.25) * grid.prefactor
    np.testing.assert_allclose(cutoff_values, expected_cutoff, rtol=1e-13, atol=1e-14)
    calculator = QFunc(xvec, yvec, g=g, memory=1)
    first_two = calculator._alphas(2).copy()
    first_four = calculator._alphas(4)
    np.testing.assert_allclose(first_two, expected_exact[:, :, :2], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(first_four, expected_exact, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(calculator._alphas(3), expected_exact[:, :, :3], rtol=1e-13, atol=1e-14)
    no_memory = QFunc(xvec, yvec, g=g, memory=0)
    with pytest.raises(MemoryError, match='Refusing to precompute up to 2'):
        no_memory._alphas(2)

def test_qsc_r1_spin_q_function_matches_explicit_spin_coherent_overlap_s2_8():
    coefficients = np.array([0.41, 0.57 * np.exp(0.63j), 0.71 * np.exp(-0.84j)], dtype=complex)
    coefficients /= np.linalg.norm(coefficients)
    ket = Qobj(coefficients)
    rho = np.outer(coefficients, coefficients.conj())
    theta = np.array([0.23, 0.91, 1.74, 2.62])
    phi = np.array([0.17, 1.08, 2.31])
    actual, theta_grid, phi_grid = spin_q_function(ket, theta, phi)
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    expected = np.empty_like(expected_theta)
    j = 1
    for row in range(phi.size):
        for column in range(theta.size):
            coherent = np.empty(3, dtype=complex)
            for index, m in enumerate((1, 0, -1)):
                coherent[index] = np.sqrt(scipy.special.binom(2 * j, j + m)) * np.cos(theta[column] / 2) ** (j + m) * np.sin(theta[column] / 2) ** (j - m) * np.exp(-1j * m * phi[row])
            expected[row, column] = np.real(coherent.conj() @ rho @ coherent)
    np.testing.assert_allclose(theta_grid, expected_theta, atol=0, rtol=0)
    np.testing.assert_allclose(phi_grid, expected_phi, atol=0, rtol=0)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)
    bra_result, _, _ = spin_q_function(ket.dag(), theta, phi)
    np.testing.assert_allclose(bra_result, expected, rtol=2e-12, atol=2e-13)
    diagonal_result, _, _ = spin_q_function(Qobj(np.diag(np.diag(rho))), theta, phi)
    assert np.max(np.abs(actual - diagonal_result)) > 0.08

def test_qsc_r1_spin_wigner_has_exact_qubit_bloch_semantics_s2_9():
    theta = np.array([0.0, np.pi / 2, np.pi])
    phi = np.array([0.0, np.pi / 2, 1.37])
    maximally_mixed = qeye(2) / 2
    mixed_wigner, theta_grid, phi_grid = spin_wigner(maximally_mixed, theta, phi)
    expected_constant = np.full_like(theta_grid, 1 / np.sqrt(8 * np.pi), dtype=float)
    np.testing.assert_allclose(mixed_wigner, expected_constant, rtol=2e-12, atol=2e-13)
    coefficients = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(coefficients)
    rho = np.outer(coefficients, coefficients.conj())
    bloch_x = 2 * rho[0, 1].real
    bloch_y = -2 * rho[0, 1].imag
    bloch_z = rho[0, 0].real - rho[1, 1].real
    pure_wigner, theta_grid, phi_grid = spin_wigner(ket, theta, phi)
    nx = np.sin(theta_grid) * np.cos(phi_grid)
    ny = np.sin(theta_grid) * np.sin(phi_grid)
    nz = np.cos(theta_grid)
    expected = (1 + np.sqrt(3) * (bloch_x * nx + bloch_y * ny + bloch_z * nz)) / np.sqrt(8 * np.pi)
    np.testing.assert_allclose(pure_wigner, expected, rtol=3e-12, atol=3e-13)
    assert np.ptp(pure_wigner) > 0.3

# === Segment 3 ===
import importlib
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, qeye, spre, tensor
from qutip.wigner import qfunc, spin_q_function, wigner
qw = importlib.import_module('qutip.wigner')

def test_qsc_r1_qfunc_and_wigner_reject_invalid_contract_inputs_s3_1():
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 3)
    with pytest.raises(TypeError, match='state must be Qobj'):
        qfunc(np.array([1.0, 0.0]), xvec, yvec)
    nonhermitian = Qobj(np.array([[0.5, 0.7j], [0.0, 0.5]], dtype=complex))
    with pytest.raises(ValueError, match='ket or density matrix'):
        qfunc(nonhermitian, xvec, yvec)
    composite_ket = tensor(basis(2, 0), basis(2, 1))
    with pytest.raises(ValueError, match='must not have tensor structure'):
        qfunc(composite_ket, xvec, yvec)
    with pytest.raises(TypeError, match='xvec must be array-like'):
        qfunc(basis(2, 0), 0.5, yvec)
    with pytest.raises(TypeError, match='yvec must be array-like'):
        qfunc(basis(2, 0), xvec, None)
    with pytest.raises(ValueError, match='must be 1D'):
        qfunc(basis(2, 0), np.zeros((2, 2)), yvec)
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner(spre(qeye(2)), xvec, yvec)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(basis(2, 0), xvec, yvec, method='unknown')
    result = wigner(basis(2, 0), xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)
    compact_message = ''.join(str(result).split())
    assert compact_message == "The'fft'methoddoesnotcurrentlysupportthe'offset'parameter."

# === Segment 4 ===
import numpy as np
import pytest
import scipy.sparse as sp
from qutip import Qobj, fock, ket2dm, basis
from qutip.wigner import wigner, qfunc, spin_q_function, wigner_transform, QFunc, _wigner_clenshaw, _wigner_laguerre, _wigner_fourier, _psi_wigner_fft, _wigner_fft

def test_wigner_fft_transpose_path_s4_1():
    """Test _wigner_fft to hit L455: n = 2*len(psi.T)."""
    psi = np.array([[0.5 + 0.3j], [0.4 - 0.2j], [0.3 + 0.1j], [0.6 - 0.4j]])
    psi = psi / np.linalg.norm(psi)
    xvec = np.linspace(-3, 3, 6)
    W, p = _wigner_fft(psi.T, xvec)
    assert W.shape[0] == len(p)
    assert not np.allclose(W, 0)
    assert np.all(np.abs(W.imag) < 1e-10)

# === Segment 5 ===
import numpy as np
from scipy.special import binom
from qutip import Qobj, ket2dm
from qutip.wigner import qfunc, spin_q_function, wigner, wigner_transform, _psi_wigner_fft, _wigner_clenshaw, _wigner_fft, _wigner_fourier

def test_spin_q_function_complex_phase_nonzero_imag_s5_1():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_array = matrix @ matrix.conj().T
    rho_array /= np.trace(rho_array)
    rho = Qobj(rho_array, dims=[[3], [3]])
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    result, theta_grid, phi_grid = spin_q_function(rho, theta, phi)
    j = 1
    direct = np.zeros_like(theta_grid, dtype=complex)
    largest_term_imaginary_part = 0.0
    for m1 in np.arange(-j, j + 1):
        for m2 in np.arange(-j, j + 1):
            term = np.sqrt(binom(2 * j, j + m1)) * np.sqrt(binom(2 * j, j + m2)) * np.cos(theta_grid / 2) ** (2 * j + m1 + m2) * np.sin(theta_grid / 2) ** (2 * j - m1 - m2) * np.exp(1j * (m1 - m2) * phi_grid) * rho_array[int(j - m1), int(j - m2)]
            largest_term_imaginary_part = max(largest_term_imaginary_part, float(np.max(np.abs(term.imag))))
            direct += term
    assert largest_term_imaginary_part > 0.001
    np.testing.assert_allclose(direct.imag, 0.0, rtol=0, atol=2e-16)
    np.testing.assert_allclose(result, direct.real, rtol=1e-13, atol=1e-14)
    assert result.shape == theta_grid.shape == phi_grid.shape == (8, 8)
    assert np.min(result) >= -1e-14
    assert np.ptp(result) > 0.01

def test_wigner_transform_branch_coverage_s5_2():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    unitary, triangular = np.linalg.qr(matrix)
    phases = np.diag(triangular) / np.abs(np.diag(triangular))
    unitary = unitary * phases
    psi = Qobj(unitary[:, [0]], dims=[[3], [1]])
    psi = psi / psi.norm()
    j = 1.0
    steps = 6
    wigner_full = wigner_transform(psi, j, fullparity=True, steps=steps, slicearray=['z'])
    wigner_single = wigner_transform(psi, j, fullparity=False, steps=steps, slicearray=['z'])
    phase = np.exp(0.37j)
    wigner_full_phase = wigner_transform(phase * psi, j, fullparity=True, steps=steps, slicearray=['z'])
    wigner_single_phase = wigner_transform(phase * psi, j, fullparity=False, steps=steps, slicearray=['z'])
    np.testing.assert_allclose(wigner_full_phase, wigner_full, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(wigner_single_phase, wigner_single, rtol=2e-13, atol=2e-14)
    assert wigner_full.shape == (steps, steps)
    assert wigner_single.shape == (steps, steps)
    assert np.all(np.isfinite(wigner_full))
    assert np.all(np.isfinite(wigner_single))
    assert np.max(np.abs(np.imag(wigner_full))) < 1e-13
    assert np.max(np.abs(np.imag(wigner_single))) < 1e-13
    assert np.ptp(np.real(wigner_full)) > 0.001
    assert np.ptp(np.real(wigner_single)) > 0.001

def test_qfunc_branch_coverage_line_930_s5_3():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_array = matrix @ matrix.conj().T
    rho_array /= np.trace(rho_array)
    rho = Qobj(rho_array, dims=[[3], [3]])
    xvec = np.linspace(-4, 4, 8)
    yvec = np.linspace(-4, 4, 8)
    result_precomputed = qfunc(rho, xvec, yvec, precompute_memory=1024)
    result_iterative = qfunc(rho, xvec, yvec, precompute_memory=0.001)
    assert result_precomputed.shape == (8, 8)
    assert np.min(result_precomputed) >= -1e-14
    assert np.ptp(result_precomputed) > 0.001
    np.testing.assert_allclose(result_precomputed, result_iterative, rtol=2e-13, atol=2e-15)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    finite_window_integral = np.sum(result_precomputed) * dx * dy
    np.testing.assert_allclose(finite_window_integral, 1.0, rtol=0, atol=0.0001)

def test_wigner_fft_vs_clenshaw_complex_state_s5_4():
    psi = Qobj(np.array([0.5 + 0.3j, 0.4 - 0.2j, 0.6 + 0.1j, 0.3 - 0.4j]), dims=[[4], [1]])
    psi = psi / psi.norm()
    rho = ket2dm(psi)
    xvec = np.linspace(-5, 5, 10)
    wigner_fft, yvec = wigner(psi, xvec, method='fft')
    wigner_fft_reference, yvec_reference = _wigner_fourier(psi, xvec)
    wigner_clenshaw = wigner(psi, xvec, yvec, method='clenshaw')
    wigner_clenshaw_reference = _wigner_clenshaw(rho, xvec, yvec)
    wigner_laguerre = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(yvec, yvec_reference, rtol=0, atol=0)
    np.testing.assert_allclose(wigner_fft, wigner_fft_reference, rtol=0, atol=2e-15)
    np.testing.assert_allclose(wigner_clenshaw, wigner_clenshaw_reference, rtol=2e-13, atol=2e-15)
    np.testing.assert_allclose(wigner_clenshaw, wigner_laguerre, rtol=2e-12, atol=2e-14)
    rms_discretization_error = np.sqrt(np.mean((wigner_fft - wigner_clenshaw) ** 2))
    assert rms_discretization_error < 0.1
    assert np.max(np.abs(wigner_clenshaw)) <= 1 / np.pi + 2e-14
    assert np.ptp(wigner_fft) > 0.01
    assert np.ptp(wigner_clenshaw) > 0.01
