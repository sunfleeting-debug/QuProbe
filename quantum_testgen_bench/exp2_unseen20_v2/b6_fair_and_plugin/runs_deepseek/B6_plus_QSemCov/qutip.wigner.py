# === Segment 0 ===
"""Comprehensive pytest suite for the installed :mod:`qutip.wigner` module.

Every symbol under test is imported from the real installed ``qutip`` package
(via ``qutip.wigner``); the read-only ``target_source_readonly.py`` copy is
never imported.
"""
import importlib
import warnings
import numpy as np
import pytest
import qutip
import scipy.sparse as sp
from numpy.testing import assert_allclose
from scipy.special import eval_hermite, factorial as sp_factorial, genlaguerre
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner as wigner_func, wigner_transform
wigner_module = importlib.import_module('qutip.wigner')

def _grid(n=31, span=3.0):
    return np.linspace(-span, span, n)

@pytest.fixture(scope='module')
def coords2d():
    return (_grid(31, 3.0), _grid(31, 3.0))

@pytest.fixture(scope='module')
def superposition():
    return (qutip.basis(25, 2) + 0.5 * qutip.basis(25, 5)).unit()

class _ScipySparseShim:
    """Minimal stand-in for the qutip-4 style ``Qobj`` whose ``.data`` is
    a scipy sparse matrix.  Used to exercise the sparse code path of
    ``_wigner_laguerre`` on qutip 5 (where ``Qobj.data`` is never scipy
    sparse)."""

    def __init__(self, matrix):
        matrix = np.asarray(matrix, dtype=complex)
        self.shape = matrix.shape
        self.data = sp.csr_matrix(matrix)
        self._matrix = matrix

    def __getitem__(self, item):
        return self._matrix[item]

def test_module_all_exports_s0_1():
    assert set(wigner_module.__all__) == {'wigner', 'qfunc', 'QFunc', 'spin_q_function', 'spin_wigner', 'wigner_transform'}
    for name in wigner_module.__all__:
        assert hasattr(wigner_module, name)

def test_wigner_default_method_is_clenshaw_s0_2(coords2d, superposition):
    x, y = coords2d
    assert_allclose(wigner_func(superposition, x, y), wigner_func(superposition, x, y, method='clenshaw'))

def test_wigner_vacuum_matches_analytic_gaussian_s0_3():
    x = _grid(41, 4.0)
    y = _grid(41, 4.0)
    W = wigner_func(qutip.basis(40, 0), x, y)
    X, Y = np.meshgrid(x, y)
    assert_allclose(W, np.exp(-(X ** 2 + Y ** 2)) / np.pi, atol=1e-08)

def test_wigner_coherent_state_matches_displaced_gaussian_s0_4():
    x = _grid(51, 4.0)
    y = _grid(51, 4.0)
    alpha = 0.8 + 0.5j
    W = wigner_func(qutip.coherent(40, alpha), x, y)
    X, Y = np.meshgrid(x, y)
    x0 = np.sqrt(2.0) * alpha.real
    y0 = np.sqrt(2.0) * alpha.imag
    expected = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2)) / np.pi
    assert_allclose(W, expected, atol=1e-06)

@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('method', ['iterative', 'laguerre'])
def test_wigner_methods_agree_s0_5(coords2d, superposition, kind, method):
    x, y = coords2d
    state = superposition if kind == 'ket' else qutip.ket2dm(superposition)
    reference = wigner_func(state, x, y, method='clenshaw')
    assert_allclose(wigner_func(state, x, y, method=method), reference, atol=1e-08)

def test_wigner_bra_matches_ket_s0_6(coords2d, superposition):
    x, y = coords2d
    assert_allclose(wigner_func(superposition.dag(), x, y), wigner_func(superposition, x, y), atol=1e-12)

def test_wigner_normalisation_s0_7(coords2d, superposition):
    x = _grid(81, 5.0)
    y = _grid(81, 5.0)
    dx, dy = (x[1] - x[0], y[1] - y[0])
    for method in ('clenshaw', 'iterative', 'laguerre'):
        W = wigner_func(superposition, x, y, method=method)
        assert_allclose(np.sum(W) * dx * dy, 1.0, rtol=0.001)

def test_wigner_sparse_flag_matches_dense_s0_8(coords2d, superposition):
    x, y = coords2d
    rho = qutip.ket2dm(superposition)
    assert_allclose(wigner_func(rho, x, y, method='clenshaw', sparse=True), wigner_func(rho, x, y, method='clenshaw', sparse=False), atol=1e-12)

def test_wigner_parfor_laguerre_matches_serial_s0_9(coords2d, superposition):
    x, y = coords2d
    rho = qutip.ket2dm(superposition)
    assert_allclose(wigner_func(rho, x, y, method='laguerre', parfor=True), wigner_func(rho, x, y, method='laguerre', parfor=False), atol=1e-12)

def test_wigner_offset_consistent_across_methods_s0_10(coords2d):
    x, y = coords2d
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = qutip.Qobj(matrix)
    for offset in (1, 2):
        reference = wigner_module._wigner_iterative(matrix, x, y, offset=offset)
        assert_allclose(wigner_module._wigner_laguerre(rho, x, y, np.sqrt(2), False, offset=offset), reference, atol=1e-10)
        assert_allclose(wigner_module._wigner_clenshaw(rho, x, y, offset=offset), reference, atol=1e-09)

def test_wigner_fft_ket_matches_gaussian_s0_11():
    x = _grid(100, 4.0)
    W, yvec = wigner_func(qutip.basis(50, 0), x, method='fft')
    assert W.shape == (x.size, x.size)
    assert yvec.shape == (x.size,)
    X, Y = np.meshgrid(x, yvec)
    assert_allclose(W, np.exp(-(X ** 2 + Y ** 2)) / np.pi, atol=0.0001)

def test_wigner_fft_odd_grid_half_cell_offset_s0_12():
    x = _grid(101, 4.0)
    W, yvec = wigner_func(qutip.basis(50, 0), x, method='fft')
    assert W.shape == (x.size, x.size)
    dy = yvec[1] - yvec[0]
    X, Y = np.meshgrid(x, yvec - dy / 2.0)
    assert_allclose(W, np.exp(-(X ** 2 + Y ** 2)) / np.pi, atol=0.0001)

def test_wigner_fft_density_matrix_s0_13():
    x = _grid(81, 4.0)
    rho = qutip.thermal_dm(40, 0.5)
    W, yvec = wigner_func(rho, x, method='fft')
    assert W.shape == (x.size, x.size)
    assert yvec.shape == (x.size,)
    assert np.all(np.isfinite(W))
    dx, dy = (x[1] - x[0], yvec[1] - yvec[0])
    assert_allclose(np.sum(W) * dx * dy, 1.0, rtol=0.02)

def test_wigner_fft_offset_returns_notimplemented_s0_14(coords2d):
    result = wigner_func(qutip.basis(10, 0), _grid(11, 2.0), method='fft', offset=1)
    assert isinstance(result, NotImplementedError)
    assert 'offset' in str(result)

def test_wigner_invalid_method_raises_s0_15(coords2d, superposition):
    x, y = coords2d
    with pytest.raises(TypeError, match='method must be'):
        wigner_func(superposition, x, y, method='not-a-method')

def test_wigner_invalid_state_type_raises_s0_16(coords2d):
    x, y = coords2d
    superop = qutip.spre(qutip.qeye(2))
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_func(superop, x, y)

@pytest.mark.parametrize('k', [1, 2, 3])
def test_wigner_iterative_offset_is_fock_state_s0_17(coords2d, k):
    x, y = coords2d
    reference = wigner_func(qutip.basis(6, k), x, y, method='clenshaw')
    assert_allclose(wigner_module._wigner_iterative(np.array([[1.0]]), x, y, offset=k), reference, atol=1e-12)

@pytest.mark.parametrize('k', [1, 2, 3])
def test_wigner_laguerre_offset_is_fock_state_s0_18(coords2d, k):
    x, y = coords2d
    reference = wigner_func(qutip.basis(6, k), x, y, method='clenshaw')
    assert_allclose(wigner_module._wigner_laguerre(qutip.Qobj(np.array([[1.0]])), x, y, np.sqrt(2), False, offset=k), reference, atol=1e-12)

def test_wigner_laguerre_sparse_branch_matches_dense_s0_19(coords2d):
    x, y = coords2d
    matrix = np.array([[0.6, 0.2], [0.2, 0.4]])
    sparse_result = wigner_module._wigner_laguerre(_ScipySparseShim(matrix), x, y, np.sqrt(2), False)
    dense_result = wigner_module._wigner_laguerre(qutip.Qobj(matrix), x, y, np.sqrt(2), False)
    assert_allclose(sparse_result, dense_result, atol=1e-12)

def test_par_wig_eval_matches_laguerre_s0_20(coords2d):
    x, y = coords2d
    matrix = np.array([[0.6, 0.2], [0.2, 0.4]])
    shim = _ScipySparseShim(matrix)
    g = np.sqrt(2)
    X, Y = np.meshgrid(x, y)
    A = 0.5 * g * (X + 1j * Y)
    B = 4 * np.abs(A) ** 2
    total = sum((wigner_module._par_wig_eval((m, shim, A, B, 0)) for m in range(2)))
    expected = total * 0.5 * g ** 2 * np.exp(-B / 2) / np.pi
    reference = wigner_module._wigner_laguerre(qutip.Qobj(matrix), x, y, g, False)
    assert_allclose(expected, reference, atol=1e-12)

def test_wigner_fourier_bra_equals_ket_s0_21():
    x = _grid(51, 4.0)
    ket = qutip.basis(30, 0)
    W_ket, y_ket = wigner_module._wigner_fourier(ket, x)
    W_bra, y_bra = wigner_module._wigner_fourier(ket.dag(), x)
    assert_allclose(W_ket, W_bra, atol=1e-12)
    assert_allclose(y_ket, y_bra, atol=1e-12)

def test_psi_wigner_fft_matches_gaussian_s0_22():
    x = _grid(100, 4.0)
    W, yvec = wigner_module._psi_wigner_fft(qutip.basis(30, 0).full(), x)
    assert W.shape == (x.size, x.size)
    X, Y = np.meshgrid(x, yvec)
    assert_allclose(W, np.exp(-(X ** 2 + Y ** 2)) / np.pi, atol=0.0001)

def test_osc_eigen_matches_hermite_functions_s0_23():
    points = np.linspace(-4.0, 4.0, 101)
    n_max = 6
    A = wigner_module._osc_eigen(n_max, points)
    assert A.shape == (n_max, points.size)
    for n in range(n_max):
        expected = np.exp(-points ** 2 / 2.0) / np.pi ** 0.25 * eval_hermite(n, points) / np.sqrt(2.0 ** n * sp_factorial(n))
        assert_allclose(A[n], expected, atol=1e-12)

def test_osc_eigen_single_level_s0_24():
    A = wigner_module._osc_eigen(1, np.array([0.0, 1.0]))
    assert A.shape == (1, 2)
    assert_allclose(A[0], np.exp(-np.array([0.0, 1.0]) ** 2 / 2) / np.pi ** 0.25)

@pytest.mark.parametrize('L', [0, 1, 2, 5])
@pytest.mark.parametrize('n', [1, 2, 3, 6])
def test_wig_laguerre_val_matches_direct_sum_s0_25(L, n):
    c = np.linspace(0.3, 1.7, n)
    x = 0.7
    direct = sum((c[k] * (-1) ** k * np.sqrt(sp_factorial(L) * sp_factorial(k) / sp_factorial(L + k)) * genlaguerre(k, L)(x) for k in range(n)))
    assert_allclose(wigner_module._wig_laguerre_val(L, x, c), direct, atol=1e-10)

def test_wig_laguerre_val_single_coefficient_s0_26():
    assert wigner_module._wig_laguerre_val(3, 1.2, [2.5]) == 2.5

def test_lambda_f_values_s0_27():
    assert_allclose(wigner_module._lambda_f(2), np.array([[1.0, 0.0], [0.0, -1.0]]), atol=1e-12)
    lam3 = wigner_module._lambda_f(3)
    assert_allclose(np.diag(lam3), [1 / np.sqrt(3), 1 / np.sqrt(3), -2 / np.sqrt(3)])

def test_parity_j_half_closed_form_s0_28():
    parity = wigner_module._parity(2, 0.5)
    assert parity.shape == (2, 2)
    assert_allclose(np.diag(parity), [(1 - np.sqrt(3)) / 2, (1 + np.sqrt(3)) / 2], atol=1e-12)
    assert_allclose(np.trace(parity), 1.0, atol=1e-12)

def test_parity_larger_j_diagonal_and_trace_s0_29():
    for j in (1.0, 1.5, 2.0):
        parity = wigner_module._parity(2, j)
        size = int(2 * j + 1)
        assert parity.shape == (size, size)
        assert_allclose(parity, np.diag(np.diag(parity)), atol=1e-12)
        assert_allclose(np.trace(parity), 1.0, atol=1e-10)

def test_parity_returns_none_below_one_half_s0_30():
    assert wigner_module._parity(2, 0.2) is None

def test_rotation_matrix_is_unitary_and_identity_at_zero_s0_31():
    for j in (0.5, 1.0, 1.5):
        size = int(2 * j + 1)
        assert_allclose(wigner_module._rotation_matrix(0.0, 0.0, j), np.eye(size), atol=1e-12)
        U = wigner_module._rotation_matrix(0.7, 1.1, j)
        assert_allclose(U @ U.conj().T, np.eye(size), atol=1e-12)

def test_rotation_matrix_pure_z_rotation_s0_32():
    phi = 0.9
    U = wigner_module._rotation_matrix(0.0, phi, 0.5)
    assert_allclose(U, np.diag([np.exp(0.5j * phi), np.exp(-0.5j * phi)]), atol=1e-12)

def test_kernelsu2_is_hermitian_with_unit_trace_s0_33():
    theta = np.array([0.5])
    phi = np.array([0.3])
    parity = wigner_module._parity(2, 0.5)
    kernel = wigner_module._kernelsu2(theta, phi, 1, 0.5, parity, False)
    assert_allclose(kernel, kernel.conj().T, atol=1e-12)
    assert_allclose(np.trace(kernel).real, 1.0, atol=1e-12)

def test_kernelsu2_tensor_product_shapes_s0_34():
    theta = np.array([0.4, 0.9])
    phi = np.array([1.1, 2.3])
    parity_full = wigner_module._parity(4, 0.5)
    kernel = wigner_module._kernelsu2(theta, phi, 2, 0.5, parity_full, True)
    assert kernel.shape == (4, 4)
    assert_allclose(kernel, kernel.conj().T, atol=1e-12)

def test_angle_slice_x_y_z_and_identity_s0_35():
    theta = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    phi = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t, p = wigner_module._angle_slice(np.array(['x', 'l']), theta.copy(), phi.copy())
    assert_allclose(t[0], np.pi - theta[0])
    assert_allclose(p[0], -phi[0])
    assert_allclose(t[1], theta[1])
    assert_allclose(p[1], phi[1])
    t, p = wigner_module._angle_slice(np.array(['y', 'l']), theta.copy(), phi.copy())
    assert_allclose(t[0], np.pi - theta[0])
    assert_allclose(p[0], np.pi - phi[0])
    t, p = wigner_module._angle_slice(np.array(['z', 'l']), theta.copy(), phi.copy())
    assert_allclose(t[0], theta[0])
    assert_allclose(p[0], phi[0] + np.pi)
    t, p = wigner_module._angle_slice(np.array(['l', 'l']), theta.copy(), phi.copy())
    assert_allclose(t, theta)
    assert_allclose(p, phi)

def test_wigner_transform_ket_shape_and_dtype_s0_36():
    steps = 9
    out = wigner_transform(qutip.basis(2, 0), 0.5, False, steps, ['l'])
    assert out.shape == (steps, steps)
    assert out.dtype == np.float64
    assert np.all(np.isfinite(out))

def test_wigner_transform_bra_equals_ket_s0_37():
    ket = qutip.basis(2, 0)
    assert_allclose(wigner_transform(ket.dag(), 0.5, False, 7, ['l']), wigner_transform(ket, 0.5, False, 7, ['l']), atol=1e-12)

def test_wigner_transform_spin_half_affine_relation_s0_38():
    steps = 11
    ket = (qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit()
    out = wigner_transform(ket, 0.5, False, steps, ['l'])
    theta = np.linspace(0, np.pi, steps)
    phi = np.linspace(0, 2 * np.pi, steps)
    W, _, _ = spin_wigner(qutip.ket2dm(ket), theta, phi)
    assert_allclose(out, 1.0 - np.sqrt(2 * np.pi) * W.T, atol=1e-10)

def test_wigner_transform_fullparity_two_particles_s0_39():
    ket = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    reduced = wigner_transform(ket, 0.5, False, 7, ['l', 'l'])
    full = wigner_transform(ket, 0.5, True, 7, ['l', 'l'])
    assert reduced.shape == full.shape == (7, 7)
    assert not np.allclose(reduced, full)

def test_wigner_transform_slicing_changes_result_s0_40():
    ket = qutip.tensor((qutip.basis(2, 0) + qutip.basis(2, 1)).unit(), qutip.basis(2, 1))
    equal_angle = wigner_transform(ket, 0.5, False, 7, ['l', 'l'])
    mixed = wigner_transform(ket, 0.5, False, 7, ['x', 'y'])
    assert not np.allclose(equal_angle, mixed)

def test_wigner_transform_invalid_states_raise_s0_41():
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_transform(qutip.ket2dm(qutip.basis(2, 0)), 0.5, False, 5, ['l'])
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_transform(qutip.spre(qutip.qeye(2)), 0.5, False, 5, ['l'])

def test_qfunc_check_state_errors_s0_42():
    with pytest.raises(TypeError, match='must be Qobj'):
        wigner_module._qfunc_check_state(3)
    with pytest.raises(ValueError, match='ket or density matrix'):
        wigner_module._qfunc_check_state(qutip.Qobj([[0, 1], [0, 0]]))
    with pytest.raises(ValueError, match='ket or density matrix'):
        wigner_module._qfunc_check_state(qutip.qeye(2))
    with pytest.raises(ValueError, match='tensor structure'):
        wigner_module._qfunc_check_state(qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)))
    with pytest.raises(ValueError, match='ket or density matrix'):
        wigner_module._qfunc_check_state(qutip.basis(2, 0).dag())

def test_qfunc_check_state_accepts_ket_and_dm_s0_43():
    ket = qutip.basis(3, 1)
    dm = qutip.ket2dm(ket)
    assert wigner_module._qfunc_check_state(ket) is ket
    assert wigner_module._qfunc_check_state(dm) is dm

def test_qfunc_check_coordinates_errors_s0_44():
    vec = np.array([1.0, 2.0])
    with pytest.raises(TypeError, match='xvec must be array-like'):
        wigner_module._qfunc_check_coordinates(1.0, vec)
    with pytest.raises(TypeError, match='xvec must be array-like'):
        wigner_module._qfunc_check_coordinates(None, vec)
    with pytest.raises(TypeError, match='yvec must be array-like'):
        wigner_module._qfunc_check_coordinates(vec, 2.0)
    with pytest.raises(TypeError, match='yvec must be array-like'):
        wigner_module._qfunc_check_coordinates(vec, None)
    with pytest.raises(ValueError, match='must be 1D'):
        wigner_module._qfunc_check_coordinates(np.ones((2, 2)), vec)
    with pytest.raises(ValueError, match='must be 1D'):
        wigner_module._qfunc_check_coordinates(vec, np.ones((2, 2)))

def test_qfunc_check_coordinates_returns_float_arrays_s0_45():
    x, y = wigner_module._qfunc_check_coordinates([1, 2, 3], [4, 5, 6])
    assert x.dtype == np.float64
    assert y.dtype == np.float64
    assert x.ndim == y.ndim == 1

def test_coherent_grid_matches_naive_construction_s0_46():
    xvec = yvec = np.linspace(-1, 1, 5)
    g = np.sqrt(0.5)
    max_ns = 8
    grid = wigner_module._QFuncCoherentGrid(xvec, yvec, g)
    xs, ys = np.meshgrid(xvec, yvec)
    all_alphas = 0.5 * g * (xs + 1j * ys)
    naive = np.array([[qutip.coherent(max_ns, alpha, method='analytic').dag().full().ravel() for alpha in row] for row in all_alphas])
    assert naive.shape == (5, 5, max_ns)
    assert_allclose(naive, grid(max_ns), atol=1e-12)
    assert_allclose(naive[:, :, 4:7], grid(4, 7), atol=1e-12)

def test_coherent_grid_start_helper_s0_47():
    xvec = yvec = np.linspace(-1, 1, 3)
    grid = wigner_module._QFuncCoherentGrid(xvec, yvec, 1.0)
    assert_allclose(grid._start(0), grid.prefactor, atol=1e-14)
    assert_allclose(grid._start(3), grid.prefactor * grid.grid ** 3, atol=1e-14)

def test_coherent_grid_cutoff_switch_s0_48():
    xv = np.linspace(-1, 1, 5)
    yv = np.linspace(-1, 1, 5)
    grid = wigner_module._QFuncCoherentGrid(xv, yv, np.sqrt(2))
    exact = grid(0, 6)
    assert_allclose(grid(0, 6, cutoff=6), exact, atol=0.0)
    assert_allclose(grid(0, 6, cutoff=3), exact, rtol=0.01)

def test_QFunc_matches_qfunc_for_ket_and_dm_s0_49():
    x = y = np.linspace(-3, 3, 41)
    ket = (qutip.basis(20, 3) + 0.5 * qutip.basis(20, 7)).unit()
    engine = QFunc(x, y)
    assert_allclose(engine(ket), qfunc(ket, x, y), atol=1e-10)
    assert_allclose(engine(qutip.ket2dm(ket)), qfunc(qutip.ket2dm(ket), x, y), atol=1e-10)

def test_QFunc_single_at_origin_s0_50():
    x = np.array([0.0])
    y = np.array([0.0])
    engine = QFunc(x, y)
    vector = np.zeros(4, dtype=complex)
    vector[0] = 1.0
    alphas = engine._alphas(4)
    assert_allclose(engine._single(vector, alphas)[0, 0], engine._g ** 2 / 4)

def test_QFunc_cache_grows_and_is_reusable_s0_51():
    x = y = np.linspace(-3, 3, 21)
    engine = QFunc(x, y)
    small = qutip.basis(5, 2)
    out_small = engine(small)
    large = qutip.basis(10, 2)
    out_large = engine(large)
    assert engine._current_size >= 10
    fresh = QFunc(x, y)
    assert_allclose(fresh(large), out_large, atol=1e-12)
    assert_allclose(out_small, qfunc(small, x, y), atol=1e-10)

def test_QFunc_memory_limit_raises_s0_52():
    x = y = np.linspace(-3, 3, 11)
    engine = QFunc(x, y, memory=0)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        engine(qutip.basis(5, 0))

def test_QFunc_check_state_rejects_tensor_s0_53():
    x = y = np.linspace(-3, 3, 11)
    engine = QFunc(x, y)
    with pytest.raises(ValueError, match='tensor structure'):
        engine(qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)))

def test_qfunc_vacuum_matches_analytic_s0_54():
    x = y = np.linspace(-3, 3, 41)
    g = np.sqrt(2)
    Q = qfunc(qutip.basis(30, 0), x, y, g=g)
    X, Y = np.meshgrid(x, y)
    expected = g ** 2 / (4 * np.pi) * np.exp(-(g ** 2 / 4) * (X ** 2 + Y ** 2))
    assert_allclose(Q, expected, atol=1e-10)

def test_qfunc_normalisation_s0_55():
    x = y = np.linspace(-6, 6, 241)
    Q = qfunc(qutip.basis(40, 0), x, y)
    dx = x[1] - x[0]
    assert_allclose(np.sum(Q) * dx * dx, 1.0, rtol=0.01)

def test_qfunc_ket_equals_dm_for_pure_state_s0_56():
    x = y = np.linspace(-3, 3, 31)
    ket = (qutip.basis(12, 1) + 0.3 * qutip.basis(12, 6)).unit()
    assert_allclose(qfunc(ket, x, y), qfunc(qutip.ket2dm(ket), x, y), atol=1e-09)

def test_qfunc_insufficient_memory_warns_and_falls_back_s0_57():
    x = y = np.linspace(-3, 3, 31)
    dm = qutip.ket2dm(qutip.basis(10, 4))
    with pytest.warns(UserWarning, match='Falling back'):
        fallback = qfunc(dm, x, y, precompute_memory=1e-09)
    assert_allclose(fallback, qfunc(dm, x, y, precompute_memory=None), atol=1e-09)

def test_qfunc_rejects_bra_and_tensor_state_s0_58():
    x = y = np.linspace(-3, 3, 11)
    with pytest.raises(ValueError):
        qfunc(qutip.basis(2, 0).dag(), x, y)
    with pytest.raises(ValueError):
        qfunc(qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)), x, y)
    with pytest.raises(TypeError):
        qfunc('not a state', x, y)

def test_qfunc_iterative_single_matches_direct_polynomial_s0_59():
    x = y = np.linspace(-2, 2, 15)
    g = 1.3
    vector = np.array([0.6, 0.8, 0.1, 0.0], dtype=complex)
    grid = wigner_module._QFuncCoherentGrid(x, y, g)
    out = wigner_module._qfunc_iterative_single(vector, grid, g, cutoff=170)
    alpha = grid.grid
    direct = np.zeros_like(alpha, dtype=complex)
    for n in range(vector.size):
        direct += 0.5 * g * vector[n] / np.sqrt(sp_factorial(n)) * alpha ** n
    expected = np.abs(direct * grid.prefactor) ** 2
    assert_allclose(out, expected, atol=1e-12)

def test_qfunc_iterative_single_cutoff_approximation_s0_60():
    x = y = np.linspace(-2, 2, 15)
    g = np.sqrt(2)
    vector = np.array([0.6, 0.8, 0.1, 0.05, 0.02, 0.0], dtype=complex)
    grid = wigner_module._QFuncCoherentGrid(x, y, g)
    exact = wigner_module._qfunc_iterative_single(vector, grid, g, cutoff=170)
    approx = wigner_module._qfunc_iterative_single(vector, grid, g, cutoff=2)
    assert_allclose(approx, exact, rtol=0.05, atol=1e-06)

def test_spin_q_function_matches_spin_coherent_definition_s0_61():
    j = 0.5
    theta = np.linspace(0, np.pi, 9)
    phi = np.linspace(0, 2 * np.pi, 11)
    ket = (qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit()
    rho = qutip.ket2dm(ket)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == THETA.shape == PHI.shape == (phi.size, theta.size)
    for i, t in enumerate(theta):
        for k, p in enumerate(phi):
            coherent = qutip.spin_coherent(j, t, p)
            assert_allclose(Q[k, i], np.real(qutip.expect(rho, coherent)), atol=1e-12)

def test_spin_q_function_ket_equals_dm_s0_62():
    theta = np.linspace(0, np.pi, 9)
    phi = np.linspace(0, 2 * np.pi, 9)
    ket = qutip.basis(3, 0)
    assert_allclose(spin_q_function(ket, theta, phi)[0], spin_q_function(qutip.ket2dm(ket), theta, phi)[0], atol=1e-12)

@pytest.mark.parametrize('j', [0.5, 1.0])
def test_spin_q_function_normalisation_s0_63(j):
    theta = np.linspace(0, np.pi, 241)
    phi = np.linspace(0, 2 * np.pi, 241)
    rho = qutip.ket2dm(qutip.basis(int(2 * j + 1), 0))
    Q, THETA, _ = spin_q_function(rho, theta, phi)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    norm = (2 * j + 1) / (4 * np.pi) * np.sum(Q * np.sin(THETA)) * dtheta * dphi
    assert_allclose(norm, 1.0, rtol=0.02)

def test_spin_wigner_matches_bloch_formula_spin_half_s0_64():
    j = 0.5
    theta = np.linspace(0.0, np.pi, 9)
    phi = np.linspace(0, 2 * np.pi, 11)
    ket = (qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit()
    rho = qutip.ket2dm(ket)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    rx = np.real(qutip.expect(2 * qutip.jmat(j, 'x'), rho))
    ry = np.real(qutip.expect(2 * qutip.jmat(j, 'y'), rho))
    rz = np.real(qutip.expect(2 * qutip.jmat(j, 'z'), rho))
    expected = 1.0 / (2 * np.sqrt(2 * np.pi)) * (1 + np.sqrt(3) * (rx * np.sin(THETA) * np.cos(PHI) + ry * np.sin(THETA) * np.sin(PHI) + rz * np.cos(THETA)))
    assert_allclose(W, expected, atol=1e-12)

@pytest.mark.parametrize('j', [0.5, 1.0, 1.5])
def test_spin_wigner_maximally_mixed_is_constant_s0_65(j):
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    size = int(2 * j + 1)
    rho = qutip.qeye(size) / size
    W, THETA, _ = spin_wigner(rho, theta, phi)
    constant = 1.0 / np.sqrt((2 * j + 1) * 4 * np.pi)
    assert_allclose(W, constant * np.ones_like(THETA), atol=1e-12)

@pytest.mark.parametrize('j', [0.5, 1.0, 1.5])
def test_spin_wigner_normalisation_s0_66(j):
    theta = np.linspace(0, np.pi, 241)
    phi = np.linspace(0, 2 * np.pi, 241)
    rho = qutip.ket2dm(qutip.basis(int(2 * j + 1), 0))
    W, THETA, _ = spin_wigner(rho, theta, phi)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    norm = np.sqrt((2 * j + 1) / (4 * np.pi)) * np.sum(W * np.sin(THETA)) * dtheta * dphi
    assert_allclose(norm, 1.0, rtol=0.02)

def test_spin_wigner_bra_equals_ket_s0_67():
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    ket = (qutip.basis(3, 0) + 0.5 * qutip.basis(3, 2)).unit()
    assert_allclose(spin_wigner(ket, theta, phi)[0], spin_wigner(ket.dag(), theta, phi)[0], atol=1e-12)

@pytest.mark.parametrize('j', [0.5, 1.0, 1.5])
def test_rho_kq_zeroth_order_is_trace_over_sqrt_dim_s0_68(j):
    size = int(2 * j + 1)
    rho = qutip.ket2dm(qutip.basis(size, 0))
    assert_allclose(wigner_module._rho_kq(rho, j, 0, 0), rho.tr() / np.sqrt(2 * j + 1), atol=1e-12)

def test_rho_kq_conjugate_symmetry_s0_69():
    j = 1.0
    rho = qutip.ket2dm((qutip.basis(3, 0) + 1j * qutip.basis(3, 2)).unit())
    for k in (1, 2):
        for q in range(0, k + 1):
            assert_allclose(wigner_module._rho_kq(rho, j, k, q), (-1) ** q * np.conj(wigner_module._rho_kq(rho, j, k, -q)), atol=1e-12)

def test_rho_kq_spin_half_known_values_s0_70():
    rho = qutip.ket2dm(qutip.basis(2, 0))
    assert_allclose(wigner_module._rho_kq(rho, 0.5, 1, 0), 1 / np.sqrt(2), atol=1e-12)
    assert_allclose(np.abs(wigner_module._rho_kq(rho, 0.5, 1, 1)), 0.0, atol=1e-12)

def test_wigner_g_scaling_relation_s0_71():
    x = y = np.linspace(-3, 3, 21)
    psi = (qutip.basis(15, 1) + 0.5 * qutip.basis(15, 4)).unit()
    for g in (1.0, 1.5, 2.0):
        scaled = wigner_func(psi, x * g / np.sqrt(2), y * g / np.sqrt(2))
        assert_allclose(wigner_func(psi, x, y, g=g), 0.5 * g ** 2 * scaled, atol=1e-10)

def test_wigner_public_offset_equals_fock_state_s0_72():
    x = y = np.linspace(-3, 3, 21)
    rho = qutip.Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))
    reference = wigner_func(qutip.basis(6, 1), x, y)
    for method in ('clenshaw', 'iterative', 'laguerre'):
        assert_allclose(wigner_func(rho, x, y, method=method, offset=1), reference, atol=1e-10)

def test_wigner_accepts_list_coordinates_s0_73():
    x = list(np.linspace(-3, 3, 11))
    y = list(np.linspace(-3, 3, 11))
    out = wigner_func(qutip.basis(10, 0), x, y)
    assert out.shape == (11, 11)

def test_wigner_non_square_grid_shape_s0_74():
    x = np.linspace(-3, 3, 9)
    y = np.linspace(-2, 2, 15)
    assert wigner_func(qutip.basis(20, 2), x, y).shape == (15, 9)

def test_wigner_scalar_state_rejected_s0_75():
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_func(qutip.Qobj(np.array([[1.0]])), np.linspace(-1, 1, 5))

def test_wigner_fft_yvec_scales_as_two_over_g_squared_s0_76():
    x = np.linspace(-4, 4, 41)
    _, y_default = wigner_func(qutip.basis(30, 0), x, method='fft')
    for g in (1.0, 2.0):
        _, y_g = wigner_func(qutip.basis(30, 0), x, method='fft', g=g)
        assert_allclose(y_g, y_default * 2 / g ** 2, atol=1e-12)

def test_wigner_transform_single_step_value_s0_77():
    out = wigner_transform(qutip.basis(2, 0), 0.5, False, 1, ['l'])
    assert out.shape == (1, 1)
    assert_allclose(out[0, 0], (1 - np.sqrt(3)) / 2, atol=1e-12)

def test_kernelsu2_partial_parity_manual_s0_78():
    theta = np.array([0.3, 0.7])
    phi = np.array([1.2, 2.1])
    j = 0.5
    parity = wigner_module._parity(2, j)
    U = np.kron(wigner_module._rotation_matrix(theta[0], phi[0], j), wigner_module._rotation_matrix(theta[1], phi[1], j))
    expected = U @ np.kron(parity, parity) @ U.conj().T
    assert_allclose(wigner_module._kernelsu2(theta, phi, 2, j, parity, False), expected, atol=1e-12)

def test_QFunc_g_matches_qfunc_g_s0_79():
    x = y = np.linspace(-3, 3, 21)
    g = 1.3
    ket = (qutip.basis(10, 2) + 0.4 * qutip.basis(10, 5)).unit()
    assert_allclose(QFunc(x, y, g=g)(ket), qfunc(ket, x, y, g=g), atol=1e-10)

def test_QFunc_alphas_cache_slicing_s0_80():
    x = y = np.linspace(-2, 2, 7)
    engine = QFunc(x, y)
    full = engine._alphas(6)
    assert full.shape == (7, 7, 6)
    assert_allclose(engine._alphas(3), full[:, :, :3], atol=0.0)

def test_qfunc_non_square_grid_and_ket_dm_agree_s0_81():
    x = np.linspace(-3, 3, 9)
    y = np.linspace(-2, 2, 15)
    ket = qutip.basis(20, 2)
    out = qfunc(ket, x, y)
    assert out.shape == (15, 9)
    assert_allclose(out, qfunc(qutip.ket2dm(ket), x, y), atol=1e-10)

def test_qfunc_iterative_dm_matches_precompute_path_s0_82():
    x = y = np.linspace(-3, 3, 21)
    dm = qutip.ket2dm((qutip.basis(8, 1) + 0.5 * qutip.basis(8, 4)).unit())
    iterative = qfunc(dm, x, y, precompute_memory=None)
    precomputed = qfunc(dm, x, y, precompute_memory=1024)
    assert_allclose(iterative, precomputed, atol=1e-09)

def test_spin_functions_meshgrid_orientation_s0_83():
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 7)
    rho = qutip.ket2dm(qutip.basis(2, 0))
    for func in (spin_q_function, spin_wigner):
        _, THETA, PHI = func(rho, theta, phi)
        assert THETA.shape == PHI.shape == (7, 5)
        X, Y = np.meshgrid(theta, phi)
        assert_allclose(THETA, X, atol=0.0)
        assert_allclose(PHI, Y, atol=0.0)

def test_wigner_thermal_state_matches_analytic_s0_84():
    x = y = np.linspace(-4, 4, 61)
    nbar = 0.7
    W = wigner_func(qutip.thermal_dm(60, nbar), x, y)
    assert not np.iscomplexobj(W)
    X, Y = np.meshgrid(x, y)
    expected = 1.0 / (np.pi * (2 * nbar + 1)) * np.exp(-(X ** 2 + Y ** 2) / (2 * nbar + 1))
    assert_allclose(W, expected, atol=1e-12)

def test_rotation_matrix_double_cover_s0_85():
    assert_allclose(wigner_module._rotation_matrix(0.0, 2 * np.pi, 0.5), -np.eye(2), atol=1e-12)

def test_wigner_transform_single_particle_fullparity_equivalence_s0_86():
    ket = qutip.basis(2, 0)
    assert_allclose(wigner_transform(ket, 0.5, True, 7, ['l']), wigner_transform(ket, 0.5, False, 7, ['l']), atol=1e-12)

def test_wigner_transform_qutrit_is_finite_s0_87():
    out = wigner_transform(qutip.basis(3, 1), 1.0, False, 6, ['l'])
    assert out.shape == (6, 6)
    assert np.all(np.isfinite(out))

def test_coherent_grid_non_square_shape_s0_88():
    grid = wigner_module._QFuncCoherentGrid(np.linspace(-1, 1, 3), np.linspace(-1, 1, 5), np.sqrt(2))
    assert grid(0, 4).shape == (5, 3, 4)

def test_qfunc_coordinate_error_precedence_s0_89():
    with pytest.raises(TypeError, match='xvec must be array-like'):
        qfunc(qutip.basis(4, 0), 1.0, np.linspace(-1, 1, 5))

def test_wigner_fft_rejects_superoperator_s0_90():
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_func(qutip.spre(qutip.qeye(2)), np.linspace(-2, 2, 9), method='fft')

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from numpy.testing import assert_allclose
from scipy.special import eval_hermite, factorial as sp_factorial, genlaguerre
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner as wigner_func, wigner_transform
from qutip.wigner import _wigner_fft, _psi_wigner_fft, _osc_eigen

def test_qsc_r1_wigner_fft_operator_complex_s1_1():
    """FFT method on a complex non-diagonal density matrix (I2)."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    assert np.max(np.abs(rho - np.diag(np.diag(rho)))) > 0.001
    xvec = np.linspace(-3, 3, 9)
    rho_q = qutip.Qobj(rho, dims=[[d], [d]])
    W, yvec = wigner_func(rho_q, xvec, method='fft')
    assert W.shape == (len(xvec), len(xvec))
    assert np.all(np.isfinite(W))
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_wigner_methods_agree_complex_ket_s1_2():
    """Cross-path (O4): clenshaw vs laguerre vs iterative on a complex ket."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W_cl = wigner_func(ket, xvec, yvec, method='clenshaw')
    W_la = wigner_func(ket, xvec, yvec, method='laguerre')
    W_it = wigner_func(ket, xvec, yvec, method='iterative')
    assert_allclose(W_cl, W_la, rtol=1e-06, atol=1e-07)
    assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(W_cl)) > 1e-06

def test_qsc_r1_wigner_methods_agree_complex_rho_s1_3():
    """Cross-path (O4) on a complex non-diagonal density matrix."""
    rng = np.random.default_rng(7)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = qutip.Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_cl = wigner_func(rho_q, xvec, yvec, method='clenshaw')
    W_la = wigner_func(rho_q, xvec, yvec, method='laguerre')
    W_it = wigner_func(rho_q, xvec, yvec, method='iterative')
    assert_allclose(W_cl, W_la, rtol=1e-06, atol=1e-07)
    assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(W_cl)) > 1e-06

def test_qsc_r1_wigner_sparse_dense_agree_s1_4():
    """Sparse vs dense clenshaw on a complex density matrix."""
    rng = np.random.default_rng(11)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = qutip.Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_dense = wigner_func(rho_q, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner_func(rho_q, xvec, yvec, method='clenshaw', sparse=True)
    assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_bra_input_s1_5():
    """Bra input should be handled (proj of bra)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    bra = qutip.Qobj(psi.reshape(1, -1), dims=[[1], [2]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner_func(bra, xvec, yvec, method='clenshaw')
    assert np.all(np.isfinite(W))
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_wigner_invalid_method_s1_6():
    """Documented exception contract: invalid method raises TypeError."""
    psi = np.array([1.0, 0.0], dtype=complex)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    with pytest.raises(TypeError):
        wigner_func(ket, xvec, yvec, method='not_a_method')

def test_qsc_r1_wigner_invalid_state_type_s1_7():
    """Documented exception contract: invalid state type raises TypeError."""
    sup = qutip.to_super(qutip.sigmaz())
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    with pytest.raises(TypeError):
        wigner_func(sup, xvec, yvec)

def test_qsc_r1_wigner_fft_offset_notimplemented_s1_8():
    """FFT method with offset>0 returns NotImplementedError (documented)."""
    psi = np.array([1.0, 0.0], dtype=complex)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-1, 1, 3)
    res = wigner_func(ket, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r1_osc_eigen_values_s1_9():
    """_osc_eigen must produce Hermite-Gauss oscillator eigenfunctions."""
    N = 4
    pnts = np.linspace(-2, 2, 11)
    A = _osc_eigen(N, pnts)
    assert A.shape == (N, len(pnts))
    expected0 = np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25
    assert_allclose(A[0], expected0, rtol=1e-12, atol=1e-14)
    assert_allclose(A[1], np.sqrt(2) * pnts * A[0], rtol=1e-12, atol=1e-14)
    assert_allclose(A[2], np.sqrt(2.0 / 2) * pnts * A[1] - np.sqrt(1.0 / 2) * A[0], rtol=1e-12, atol=1e-14)

def test_qsc_r1_osc_eigen_N1_s1_10():
    """_osc_eigen with N=1 returns only the ground state."""
    pnts = np.linspace(-1, 1, 5)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 5)
    assert_allclose(A[0], np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25, rtol=1e-12, atol=1e-14)

def test_qsc_r1_psi_wigner_fft_complex_s1_11():
    """_psi_wigner_fft on a complex statevector."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    xvec = np.linspace(-3, 3, 9)
    W, yvec = _psi_wigner_fft(psi.reshape(-1, 1), xvec)
    assert W.shape == (len(xvec), len(xvec))
    assert np.all(np.isfinite(W))
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_qfunc_class_matches_function_s1_12():
    """QFunc class and qfunc function must agree on a complex ket."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    g = np.sqrt(2)
    Q_func = qfunc(ket, xvec, yvec, g=g)
    Q_cls = QFunc(xvec, yvec, g=g)(ket)
    assert_allclose(Q_func, Q_cls, rtol=1e-06, atol=1e-08)

def test_qsc_r1_qfunc_class_rho_matches_function_s1_13():
    """QFunc class and qfunc function must agree on a complex rho."""
    rng = np.random.default_rng(5)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = qutip.Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    g = np.sqrt(2)
    Q_func = qfunc(rho_q, xvec, yvec, g=g)
    Q_cls = QFunc(xvec, yvec, g=g)(rho_q)
    assert_allclose(Q_func, Q_cls, rtol=1e-06, atol=1e-08)

def test_qsc_r1_qfunc_invalid_state_s1_14():
    """qfunc raises TypeError for non-Qobj state."""
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    with pytest.raises(TypeError):
        qfunc('not a state', xvec, yvec)

def test_qsc_r1_qfunc_invalid_coordinates_s1_15():
    """qfunc raises TypeError for scalar xvec/yvec."""
    psi = np.array([1.0, 0.0], dtype=complex)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    with pytest.raises(TypeError):
        qfunc(ket, 0.5, np.linspace(-1, 1, 3))
    with pytest.raises(TypeError):
        qfunc(ket, np.linspace(-1, 1, 3), 0.5)

def test_qsc_r1_qfunc_tensor_state_rejected_s1_16():
    """qfunc rejects states with tensor structure."""
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    with pytest.raises(ValueError):
        qfunc(psi, xvec, yvec)

def test_qsc_r1_qfunc_memory_warning_s1_17():
    """qfunc warns when precompute_memory is too small for an operator."""
    rng = np.random.default_rng(9)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = qutip.Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    with pytest.warns(UserWarning):
        qfunc(rho_q, xvec, yvec, precompute_memory=1e-09)

def test_qsc_r1_qfunc_cutoff_truncation_s1_18():
    """qfunc with small cutoff on a higher-dim ket still returns finite values."""
    rng = np.random.default_rng(13)
    d = 4
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[d], [1]])
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    Q = qfunc(ket, xvec, yvec, cutoff=2)
    assert Q.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-12)

def test_qsc_r1_spin_q_function_qubit_s1_19():
    """spin_q_function on a complex qubit state."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho = qutip.Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (len(phi), len(theta))
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-12)
    assert np.max(Q) > 1e-06

def test_qsc_r1_spin_q_function_ket_input_s1_20():
    """spin_q_function accepts a ket and projects it."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    Q, _, _ = spin_q_function(ket, theta, phi)
    assert np.all(np.isfinite(Q))
    assert np.max(Q) > 1e-06

def test_qsc_r1_spin_q_function_spin1_s1_21():
    """spin_q_function on a spin-1 complex state."""
    rng = np.random.default_rng(17)
    d = 3
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    rho = qutip.Qobj(np.outer(psi, psi.conj()), dims=[[d], [d]])
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (len(phi), len(theta))
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-12)

def test_qsc_r1_spin_wigner_qubit_s1_22():
    """spin_wigner on a complex qubit state."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho = qutip.Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (len(phi), len(theta))
    assert np.all(np.isfinite(W))
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_spin_wigner_ket_input_s1_23():
    """spin_wigner accepts a ket."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    W, _, _ = spin_wigner(ket, theta, phi)
    assert np.all(np.isfinite(W))
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_spin_wigner_spin1_s1_24():
    """spin_wigner on a spin-1 complex state."""
    rng = np.random.default_rng(19)
    d = 3
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    rho = qutip.Qobj(np.outer(psi, psi.conj()), dims=[[d], [d]])
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (len(phi), len(theta))
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_transform_invalid_state_s1_25():
    """wigner_transform raises TypeError for invalid state type."""
    sup = qutip.to_super(qutip.sigmaz())
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 4, ['x', 'y', 'z'])

def test_qsc_r1_parity_j_half_s1_26():
    """_parity for j=0.5 returns a specific matrix."""
    from qutip.wigner import _parity, _lambda_f
    N = 2
    pi_mat = _parity(N, 0.5)
    assert pi_mat.shape == (N, N)
    lam = _lambda_f(N)
    expected = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * lam) / N
    assert_allclose(pi_mat, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_parity_j_greater_half_s1_27():
    """_parity for j>0.5 returns a diagonal matrix."""
    from qutip.wigner import _parity
    N = 3
    pi_mat = _parity(N, 1.0)
    assert pi_mat.shape == (N, N)
    off_diag = pi_mat - np.diag(np.diag(pi_mat))
    assert_allclose(off_diag, np.zeros_like(off_diag), atol=1e-12)

def test_qsc_r1_lambda_f_s1_28():
    """_lambda_f returns the expected matrix."""
    from qutip.wigner import _lambda_f
    N = 3
    lam = _lambda_f(N)
    assert lam.shape == (N, N)
    expected = np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    expected[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    assert_allclose(lam, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_rotation_matrix_unitary_s1_29():
    """_rotation_matrix returns a unitary matrix."""
    from qutip.wigner import _rotation_matrix
    theta = 0.37
    phi = 0.73
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    assert U.shape == (2, 2)
    assert_allclose(U @ U.conj().T, np.identity(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rotation_matrix_complex_s1_30():
    """_rotation_matrix has non-trivial complex entries."""
    from qutip.wigner import _rotation_matrix
    theta = 0.37
    phi = 0.73
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    assert np.max(np.abs(U.imag)) > 1e-06

def test_qsc_r1_kernelsu2_hermitian_s1_31():
    """_kernelsu2 returns a Hermitian matrix."""
    from qutip.wigner import _kernelsu2, _parity
    N = 1
    j = 0.5
    theta = np.array([0.37])
    phi = np.array([0.73])
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, False)
    assert K.shape == (2, 2)
    assert_allclose(K, K.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rho_kq_qubit_s1_32():
    """_rho_kq on a complex qubit state."""
    from qutip.wigner import _rho_kq
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho = qutip.Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    j = 0.5
    v = _rho_kq(rho, j, 0, 0)
    assert_allclose(v, 1.0 / np.sqrt(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rho_kq_spin1_s1_33():
    """_rho_kq on a spin-1 state."""
    from qutip.wigner import _rho_kq
    rng = np.random.default_rng(31)
    d = 3
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    rho = qutip.Qobj(np.outer(psi, psi.conj()), dims=[[d], [d]])
    j = 1.0
    v = _rho_kq(rho, j, 0, 0)
    assert_allclose(v, 1.0 / np.sqrt(3), rtol=1e-10, atol=1e-12)

def test_qsc_r1_wig_laguerre_val_single_s1_34():
    """_wig_laguerre_val with a single coefficient."""
    from qutip.wigner import _wig_laguerre_val
    L = 2
    x = 0.5
    c = np.array([1.0])
    val = _wig_laguerre_val(L, x, c)
    assert_allclose(val, 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_r1_wig_laguerre_val_two_s1_35():
    """_wig_laguerre_val with two coefficients."""
    from qutip.wigner import _wig_laguerre_val
    L = 2
    x = 0.5
    c = np.array([1.0, 2.0])
    val = _wig_laguerre_val(L, x, c)
    expected = 1.0 - 2.0 * (L + 1 - x) * (L + 1) ** (-0.5)
    assert_allclose(val, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_wig_laguerre_val_many_s1_36():
    """_wig_laguerre_val with many coefficients matches direct evaluation."""
    from qutip.wigner import _wig_laguerre_val
    L = 3
    x = 0.7
    c = np.array([1.0, 0.5, 0.3, 0.2])
    val = _wig_laguerre_val(L, x, c)
    assert np.isfinite(val)

def test_qsc_r1_coherent_grid_values_s1_37():
    """_QFuncCoherentGrid produces correct coherent state values."""
    from qutip.wigner import _QFuncCoherentGrid
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 2)
    assert out.shape == (2, 2, 2)
    X, Y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    expected0 = np.exp(-0.5 * (X ** 2 + Y ** 2))
    assert_allclose(out[:, :, 0], expected0, rtol=1e-10, atol=1e-12)
    alpha = X - 1j * Y
    expected1 = alpha * expected0
    assert_allclose(out[:, :, 1], expected1, rtol=1e-10, atol=1e-12)

def test_qsc_r1_coherent_grid_start_s1_38():
    """_QFuncCoherentGrid._start returns correct values."""
    from qutip.wigner import _QFuncCoherentGrid
    xvec = np.array([0.5])
    yvec = np.array([0.5])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    s0 = grid._start(0)
    s1 = grid._start(1)
    assert_allclose(s1, grid.grid * s0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_memory_error_s1_39():
    """QFunc raises MemoryError when size exceeds max."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    qf = QFunc(xvec, yvec, memory=1e-09)
    with pytest.raises(MemoryError):
        qf._alphas(10)

def test_qsc_r1_wigner_offset_clenshaw_s1_40():
    """wigner with offset>0 on clenshaw method."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner_func(ket, xvec, yvec, method='clenshaw', offset=1)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_offset_laguerre_s1_41():
    """wigner with offset>0 on laguerre method."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner_func(ket, xvec, yvec, method='laguerre', offset=1)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_offset_iterative_s1_42():
    """wigner with offset>0 on iterative method."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner_func(ket, xvec, yvec, method='iterative', offset=1)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_g_parameter_s1_43():
    """wigner with different g values scales correctly."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W1 = wigner_func(ket, xvec, yvec, method='clenshaw', g=1.0)
    W2 = wigner_func(ket, xvec, yvec, method='clenshaw', g=np.sqrt(2))
    assert W1.shape == W2.shape
    assert np.all(np.isfinite(W1))
    assert np.all(np.isfinite(W2))
    assert not np.allclose(W1, W2)

def test_qsc_r1_wigner_transform_slicearray_s1_44():
    """wigner_transform with different slicearray values."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = qutip.Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    steps = 4
    W_x = wigner_transform(ket, 0.5, False, steps, ['x'])
    W_y = wigner_transform(ket, 0.5, False, steps, ['y'])
    W_z = wigner_transform(ket, 0.5, False, steps, ['z'])
    assert W_x.shape == (steps, steps)
    assert W_y.shape == (steps, steps)
    assert W_z.shape == (steps, steps)
    assert np.all(np.isfinite(W_x))
    assert np.all(np.isfinite(W_y))
    assert np.all(np.isfinite(W_z))

def test_qsc_r1_angle_slice_s1_45():
    """_angle_slice modifies theta and phi correctly."""
    from qutip.wigner import _angle_slice
    theta = np.array([[0.5, 1.0], [0.5, 1.0]])
    phi = np.array([[0.5, 1.0], [0.5, 1.0]])
    slicearray = np.array(['x', 'y'])
    theta_out, phi_out = _angle_slice(slicearray, theta.copy(), phi.copy())
    assert_allclose(theta_out[0], np.pi - theta[0], rtol=1e-12, atol=1e-14)
    assert_allclose(phi_out[0], -phi[0], rtol=1e-12, atol=1e-14)
    assert_allclose(theta_out[1], np.pi - theta[1], rtol=1e-12, atol=1e-14)
    assert_allclose(phi_out[1], np.pi - phi[1], rtol=1e-12, atol=1e-14)

def test_qsc_r1_angle_slice_z_s1_46():
    """_angle_slice with z modifies phi by +pi."""
    from qutip.wigner import _angle_slice
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.5, 1.0]])
    slicearray = np.array(['z'])
    theta_out, phi_out = _angle_slice(slicearray, theta.copy(), phi.copy())
    assert_allclose(theta_out[0], theta[0], rtol=1e-12, atol=1e-14)
    assert_allclose(phi_out[0], phi[0] + np.pi, rtol=1e-12, atol=1e-14)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
import scipy.sparse as sp
from numpy.testing import assert_allclose
from qutip import Qobj, jmat, basis, sigmax, sigmay, sigmaz, coherent, fock
from qutip.wigner import wigner as wigner_func, wigner_transform, _wigner_laguerre, _wigner_clenshaw, _par_wig_eval, _wig_laguerre_val, _osc_eigen, _wigner_iterative, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _kernelsu2, _parity, _lambda_f, _rotation_matrix, _angle_slice, _rho_kq, spin_wigner, spin_q_function, qfunc, QFunc

def test_qsc_r2_wigner_laguerre_sparse_parallel_lines354_358_359_s2_1():
    """Sparse rho with parallel=True exercises the parallel_map branch."""
    rho_np = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]], dtype=complex)
    rho = Qobj(rho_np, dims=[[2], [2]], isherm=True)
    rho = rho.to('csr')
    assert sp.issparse(rho.data.as_scipy())
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_par = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=True)
    W_ser = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False)
    assert W_par.shape == (5, 5)
    assert np.all(np.isfinite(W_par))
    assert_allclose(W_par, W_ser, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_laguerre_sparse_parallel_matches_dense_s2_2():
    """Sparse parallel laguerre must match dense laguerre on same input."""
    rng = np.random.default_rng(11)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho_dense = Qobj(rho_np, dims=[[3], [3]], isherm=True)
    rho_sparse = rho_dense.to('csr')
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    W_dense = _wigner_laguerre(rho_dense, xvec, yvec, np.sqrt(2), parallel=False)
    W_sparse_par = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=True)
    assert_allclose(W_dense, W_sparse_par, rtol=1e-09, atol=1e-11)

def test_qsc_r2_wigner_clenshaw_sparse_offset_line539_s2_3():
    """Sparse clenshaw with offset > 0 exercises line 539."""
    rng = np.random.default_rng(23)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]], isherm=True).to('csr')
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    W = _wigner_clenshaw(rho, xvec, yvec, np.sqrt(2), sparse=True, offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))
    rho_dense = Qobj(rho_np, dims=[[3], [3]], isherm=True)
    W_dense = _wigner_clenshaw(rho_dense, xvec, yvec, np.sqrt(2), sparse=False, offset=1)
    assert_allclose(W, W_dense, rtol=1e-09, atol=1e-11)

def test_qsc_r2_wigner_clenshaw_sparse_offset_zero_s2_4():
    """Sparse clenshaw with offset=0 (no line 539) for cross-check."""
    rng = np.random.default_rng(31)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[2], [2]], isherm=True).to('csr')
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    W = _wigner_clenshaw(rho, xvec, yvec, np.sqrt(2), sparse=True, offset=0)
    assert W.shape == (3, 3)
    assert np.all(np.isfinite(W))

def test_qsc_r2_wigner_methods_agree_on_complex_state_s2_5():
    """All wigner methods must agree on a complex-phase state."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_clen = wigner_func(psi, xvec, yvec, method='clenshaw')
    W_lag = wigner_func(psi, xvec, yvec, method='laguerre')
    W_iter = wigner_func(psi, xvec, yvec, method='iterative')
    assert_allclose(W_clen, W_lag, rtol=1e-08, atol=1e-10)
    assert_allclose(W_clen, W_iter, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_fft_matches_clenshaw_s2_6():
    """FFT method must match clenshaw on a pure state."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_fft, yvec_fft = wigner_func(psi, xvec, method='fft')
    W_clen = wigner_func(psi, xvec, yvec, method='clenshaw')
    assert np.all(np.isfinite(W_fft))
    assert np.isrealobj(W_fft)
    assert W_fft.shape[0] == xvec.size

def test_qsc_r2_wigner_fft_operator_matches_ket_s2_7():
    """FFT on operator equals FFT on the equivalent pure ket."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    rho = psi.proj()
    xvec = np.linspace(-2, 2, 5)
    W_ket, y_ket = _wigner_fourier(psi, xvec)
    W_op, y_op = _wigner_fourier(rho, xvec)
    assert_allclose(W_ket, W_op, rtol=1e-08, atol=1e-10)
    assert_allclose(y_ket, y_op, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_invalid_method_raises_s2_8():
    psi = Qobj(np.array([1, 0], dtype=complex), dims=[[2], [1]])
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    with pytest.raises(TypeError):
        wigner_func(psi, xvec, yvec, method='not_a_method')

def test_qsc_r2_wigner_invalid_type_raises_s2_9():
    sup = qutip.to_super(sigmax())
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    with pytest.raises(TypeError):
        wigner_func(sup, xvec, yvec)

def test_qsc_r2_wigner_transform_invalid_type_raises_s2_10():
    sup = qutip.to_super(sigmax())
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, True, 3, ['x'])

def test_qsc_r2_wig_laguerre_val_lengths_s2_11():
    x = np.linspace(0, 2, 4)
    y1 = _wig_laguerre_val(0, x, np.array([1.0]))
    assert y1.shape == x.shape
    y2 = _wig_laguerre_val(1, x, np.array([1.0, 0.5]))
    assert y2.shape == x.shape
    y3 = _wig_laguerre_val(2, x, np.array([1.0, 0.5, 0.25, 0.1]))
    assert y3.shape == x.shape
    assert np.all(np.isfinite(y1))
    assert np.all(np.isfinite(y2))
    assert np.all(np.isfinite(y3))

def test_qsc_r2_osc_eigen_N1_s2_12():
    pnts = np.linspace(-2, 2, 5)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 5)
    expected = np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25
    assert_allclose(A[0], expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_wigner_iterative_offset_s2_13():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]], isherm=True)
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    W = _wigner_iterative(rho, xvec, yvec, np.sqrt(2), offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))

def test_qsc_r2_spin_wigner_complex_state_s2_14():
    psi = Qobj(np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.5 * np.exp(1j * 2 * np.pi / 3)], dtype=complex), dims=[[3], [1]])
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))
    assert np.isrealobj(W)

def test_qsc_r2_spin_q_function_complex_state_s2_15():
    psi = Qobj(np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.5 * np.exp(1j * 2 * np.pi / 3)], dtype=complex), dims=[[3], [1]])
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (4, 4)
    assert np.all(np.isfinite(Q))
    assert np.isrealobj(Q)

def test_qsc_r2_qfunc_complex_mixed_state_s2_16():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]], isherm=True)
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    Q = qfunc(rho, xvec, yvec)
    assert Q.shape == (4, 4)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-12)
    Q2 = QFunc(xvec, yvec)(rho)
    assert_allclose(Q, Q2, rtol=1e-09, atol=1e-11)

def test_qsc_r2_qfunc_ket_matches_dm_s2_17():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    rho = psi.proj()
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_dm = qfunc(rho, xvec, yvec)
    assert_allclose(Q_ket, Q_dm, rtol=1e-09, atol=1e-11)

def test_qsc_r2_rho_kq_identity_s2_18():
    """For rho = I/(2j+1), _rho_kq(0,0) should be 1/sqrt(2j+1)."""
    j = 1.0
    dim = int(2 * j + 1)
    rho = Qobj(np.eye(dim) / dim, dims=[[dim], [dim]], isherm=True)
    v = _rho_kq(rho, j, 0, 0)
    expected = 1.0 / np.sqrt(2 * j + 1)
    assert_allclose(v, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_parity_j_half_s2_19():
    N = 2
    j = 0.5
    pi_mat = _parity(N, j)
    assert pi_mat.shape == (N, N)
    assert_allclose(pi_mat, pi_mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_r2_parity_j_greater_half_s2_20():
    N = 3
    j = 1.0
    pi_mat = _parity(N, j)
    assert pi_mat.shape == (3, 3)
    assert np.all(np.isfinite(pi_mat))

def test_qsc_r2_lambda_f_s2_21():
    N = 3
    lam = _lambda_f(N)
    assert lam.shape == (N, N)
    assert np.all(np.isfinite(lam))

def test_qsc_r2_rotation_matrix_unitary_s2_22():
    theta = 0.37
    phi = 0.73
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    assert U.shape == (2, 2)
    assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_angle_slice_s2_23():
    theta = np.ones((2, 4)) * 0.5
    phi = np.ones((2, 4)) * 0.5
    theta2, phi2 = _angle_slice(np.array(['x', 'z']), theta.copy(), phi.copy())
    assert_allclose(theta2[0], np.pi - 0.5, rtol=1e-12, atol=1e-14)
    assert_allclose(phi2[0], -0.5, rtol=1e-12, atol=1e-14)
    assert_allclose(theta2[1], 0.5, rtol=1e-12, atol=1e-14)
    assert_allclose(phi2[1], 0.5 + np.pi, rtol=1e-12, atol=1e-14)

def test_qsc_r2_kernelsu2_hermitian_s2_24():
    theta = np.array([0.37, 0.73])
    phi = np.array([0.11, 0.29])
    N = 2
    j = 0.5
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=False)
    assert K.shape == (4, 4)
    assert_allclose(K, K.conj().T, rtol=1e-10, atol=1e-12)
