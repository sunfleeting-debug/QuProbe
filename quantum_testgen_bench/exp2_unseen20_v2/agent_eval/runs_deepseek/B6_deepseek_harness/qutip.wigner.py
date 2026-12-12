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

from qutip.wigner import (
    QFunc,
    qfunc,
    spin_q_function,
    spin_wigner,
    wigner as wigner_func,
    wigner_transform,
)

# Reference to the module itself, for the private helpers.
wigner_module = importlib.import_module("qutip.wigner")


# ---------------------------------------------------------------------------
# helpers / fixtures
# ---------------------------------------------------------------------------
def _grid(n=31, span=3.0):
    return np.linspace(-span, span, n)


@pytest.fixture(scope="module")
def coords2d():
    return _grid(31, 3.0), _grid(31, 3.0)


@pytest.fixture(scope="module")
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


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------
def test_module_all_exports():
    assert set(wigner_module.__all__) == {
        "wigner", "qfunc", "QFunc", "spin_q_function", "spin_wigner",
        "wigner_transform",
    }
    for name in wigner_module.__all__:
        assert hasattr(wigner_module, name)


# ---------------------------------------------------------------------------
# public ``wigner``
# ---------------------------------------------------------------------------
def test_wigner_default_method_is_clenshaw(coords2d, superposition):
    x, y = coords2d
    assert_allclose(
        wigner_func(superposition, x, y),
        wigner_func(superposition, x, y, method="clenshaw"),
    )


def test_wigner_vacuum_matches_analytic_gaussian():
    x = _grid(41, 4.0)
    y = _grid(41, 4.0)
    W = wigner_func(qutip.basis(40, 0), x, y)
    X, Y = np.meshgrid(x, y)
    assert_allclose(W, np.exp(-(X ** 2 + Y ** 2)) / np.pi, atol=1e-8)


def test_wigner_coherent_state_matches_displaced_gaussian():
    x = _grid(51, 4.0)
    y = _grid(51, 4.0)
    alpha = 0.8 + 0.5j
    W = wigner_func(qutip.coherent(40, alpha), x, y)
    X, Y = np.meshgrid(x, y)
    x0 = np.sqrt(2.0) * alpha.real
    y0 = np.sqrt(2.0) * alpha.imag
    expected = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2)) / np.pi
    assert_allclose(W, expected, atol=1e-6)


@pytest.mark.parametrize("kind", ["ket", "dm"])
@pytest.mark.parametrize("method", ["iterative", "laguerre"])
def test_wigner_methods_agree(coords2d, superposition, kind, method):
    x, y = coords2d
    state = superposition if kind == "ket" else qutip.ket2dm(superposition)
    reference = wigner_func(state, x, y, method="clenshaw")
    assert_allclose(
        wigner_func(state, x, y, method=method), reference, atol=1e-8
    )


def test_wigner_bra_matches_ket(coords2d, superposition):
    x, y = coords2d
    assert_allclose(
        wigner_func(superposition.dag(), x, y),
        wigner_func(superposition, x, y),
        atol=1e-12,
    )


def test_wigner_normalisation(coords2d, superposition):
    x = _grid(81, 5.0)
    y = _grid(81, 5.0)
    dx, dy = x[1] - x[0], y[1] - y[0]
    for method in ("clenshaw", "iterative", "laguerre"):
        W = wigner_func(superposition, x, y, method=method)
        assert_allclose(np.sum(W) * dx * dy, 1.0, rtol=1e-3)


def test_wigner_sparse_flag_matches_dense(coords2d, superposition):
    x, y = coords2d
    rho = qutip.ket2dm(superposition)
    assert_allclose(
        wigner_func(rho, x, y, method="clenshaw", sparse=True),
        wigner_func(rho, x, y, method="clenshaw", sparse=False),
        atol=1e-12,
    )


def test_wigner_parfor_laguerre_matches_serial(coords2d, superposition):
    x, y = coords2d
    rho = qutip.ket2dm(superposition)
    assert_allclose(
        wigner_func(rho, x, y, method="laguerre", parfor=True),
        wigner_func(rho, x, y, method="laguerre", parfor=False),
        atol=1e-12,
    )


def test_wigner_offset_consistent_across_methods(coords2d):
    x, y = coords2d
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = qutip.Qobj(matrix)
    for offset in (1, 2):
        reference = wigner_module._wigner_iterative(
            matrix, x, y, offset=offset
        )
        assert_allclose(
            wigner_module._wigner_laguerre(
                rho, x, y, np.sqrt(2), False, offset=offset
            ),
            reference,
            atol=1e-10,
        )
        assert_allclose(
            wigner_module._wigner_clenshaw(rho, x, y, offset=offset),
            reference,
            atol=1e-9,
        )


def test_wigner_fft_ket_matches_gaussian():
    # An even-length grid puts y = 0 exactly on the Fourier grid.
    x = _grid(100, 4.0)
    W, yvec = wigner_func(qutip.basis(50, 0), x, method="fft")
    assert W.shape == (x.size, x.size)
    assert yvec.shape == (x.size,)
    X, Y = np.meshgrid(x, yvec)
    assert_allclose(W, np.exp(-(X ** 2 + Y ** 2)) / np.pi, atol=1e-4)


def test_wigner_fft_odd_grid_half_cell_offset():
    # On an odd-length grid the returned yvec is displaced by half a cell
    # from the sample points actually used by the FFT.
    x = _grid(101, 4.0)
    W, yvec = wigner_func(qutip.basis(50, 0), x, method="fft")
    assert W.shape == (x.size, x.size)
    dy = yvec[1] - yvec[0]
    X, Y = np.meshgrid(x, yvec - dy / 2.0)
    assert_allclose(W, np.exp(-(X ** 2 + Y ** 2)) / np.pi, atol=1e-4)


def test_wigner_fft_density_matrix():
    x = _grid(81, 4.0)
    rho = qutip.thermal_dm(40, 0.5)
    W, yvec = wigner_func(rho, x, method="fft")
    assert W.shape == (x.size, x.size)
    assert yvec.shape == (x.size,)
    assert np.all(np.isfinite(W))
    dx, dy = x[1] - x[0], yvec[1] - yvec[0]
    assert_allclose(np.sum(W) * dx * dy, 1.0, rtol=2e-2)


def test_wigner_fft_offset_returns_notimplemented(coords2d):
    # The module *returns* (does not raise) the exception object.
    result = wigner_func(
        qutip.basis(10, 0), _grid(11, 2.0), method="fft", offset=1
    )
    assert isinstance(result, NotImplementedError)
    assert "offset" in str(result)


def test_wigner_invalid_method_raises(coords2d, superposition):
    x, y = coords2d
    with pytest.raises(TypeError, match="method must be"):
        wigner_func(superposition, x, y, method="not-a-method")


def test_wigner_invalid_state_type_raises(coords2d):
    x, y = coords2d
    superop = qutip.spre(qutip.qeye(2))
    with pytest.raises(TypeError, match="not a valid operator"):
        wigner_func(superop, x, y)


# ---------------------------------------------------------------------------
# private wigner helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_wigner_iterative_offset_is_fock_state(coords2d, k):
    x, y = coords2d
    reference = wigner_func(qutip.basis(6, k), x, y, method="clenshaw")
    assert_allclose(
        wigner_module._wigner_iterative(
            np.array([[1.0]]), x, y, offset=k
        ),
        reference,
        atol=1e-12,
    )


@pytest.mark.parametrize("k", [1, 2, 3])
def test_wigner_laguerre_offset_is_fock_state(coords2d, k):
    x, y = coords2d
    reference = wigner_func(qutip.basis(6, k), x, y, method="clenshaw")
    assert_allclose(
        wigner_module._wigner_laguerre(
            qutip.Qobj(np.array([[1.0]])), x, y, np.sqrt(2), False, offset=k
        ),
        reference,
        atol=1e-12,
    )


def test_wigner_laguerre_sparse_branch_matches_dense(coords2d):
    x, y = coords2d
    matrix = np.array([[0.6, 0.2], [0.2, 0.4]])
    sparse_result = wigner_module._wigner_laguerre(
        _ScipySparseShim(matrix), x, y, np.sqrt(2), False
    )
    dense_result = wigner_module._wigner_laguerre(
        qutip.Qobj(matrix), x, y, np.sqrt(2), False
    )
    assert_allclose(sparse_result, dense_result, atol=1e-12)


def test_par_wig_eval_matches_laguerre(coords2d):
    x, y = coords2d
    matrix = np.array([[0.6, 0.2], [0.2, 0.4]])
    shim = _ScipySparseShim(matrix)
    g = np.sqrt(2)
    X, Y = np.meshgrid(x, y)
    A = 0.5 * g * (X + 1j * Y)
    B = 4 * np.abs(A) ** 2
    total = sum(
        wigner_module._par_wig_eval((m, shim, A, B, 0)) for m in range(2)
    )
    expected = total * 0.5 * g ** 2 * np.exp(-B / 2) / np.pi
    reference = wigner_module._wigner_laguerre(
        qutip.Qobj(matrix), x, y, g, False
    )
    assert_allclose(expected, reference, atol=1e-12)


def test_wigner_fourier_bra_equals_ket():
    x = _grid(51, 4.0)
    ket = qutip.basis(30, 0)
    W_ket, y_ket = wigner_module._wigner_fourier(ket, x)
    W_bra, y_bra = wigner_module._wigner_fourier(ket.dag(), x)
    assert_allclose(W_ket, W_bra, atol=1e-12)
    assert_allclose(y_ket, y_bra, atol=1e-12)


def test_psi_wigner_fft_matches_gaussian():
    x = _grid(100, 4.0)
    W, yvec = wigner_module._psi_wigner_fft(qutip.basis(30, 0).full(), x)
    assert W.shape == (x.size, x.size)
    X, Y = np.meshgrid(x, yvec)
    assert_allclose(W, np.exp(-(X ** 2 + Y ** 2)) / np.pi, atol=1e-4)


def test_osc_eigen_matches_hermite_functions():
    points = np.linspace(-4.0, 4.0, 101)
    n_max = 6
    A = wigner_module._osc_eigen(n_max, points)
    assert A.shape == (n_max, points.size)
    for n in range(n_max):
        expected = (
            np.exp(-points ** 2 / 2.0)
            / np.pi ** 0.25
            * eval_hermite(n, points)
            / np.sqrt(2.0 ** n * sp_factorial(n))
        )
        assert_allclose(A[n], expected, atol=1e-12)


def test_osc_eigen_single_level():
    A = wigner_module._osc_eigen(1, np.array([0.0, 1.0]))
    assert A.shape == (1, 2)
    assert_allclose(A[0], np.exp(-np.array([0.0, 1.0]) ** 2 / 2) / np.pi ** 0.25)


@pytest.mark.parametrize("L", [0, 1, 2, 5])
@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_wig_laguerre_val_matches_direct_sum(L, n):
    c = np.linspace(0.3, 1.7, n)
    x = 0.7
    direct = sum(
        c[k]
        * (-1) ** k
        * np.sqrt(sp_factorial(L) * sp_factorial(k) / sp_factorial(L + k))
        * genlaguerre(k, L)(x)
        for k in range(n)
    )
    assert_allclose(wigner_module._wig_laguerre_val(L, x, c), direct, atol=1e-10)


def test_wig_laguerre_val_single_coefficient():
    assert wigner_module._wig_laguerre_val(3, 1.2, [2.5]) == 2.5


def test_lambda_f_values():
    assert_allclose(
        wigner_module._lambda_f(2),
        np.array([[1.0, 0.0], [0.0, -1.0]]),
        atol=1e-12,
    )
    lam3 = wigner_module._lambda_f(3)
    assert_allclose(np.diag(lam3), [1 / np.sqrt(3), 1 / np.sqrt(3), -2 / np.sqrt(3)])


def test_parity_j_half_closed_form():
    parity = wigner_module._parity(2, 0.5)
    assert parity.shape == (2, 2)
    assert_allclose(
        np.diag(parity),
        [(1 - np.sqrt(3)) / 2, (1 + np.sqrt(3)) / 2],
        atol=1e-12,
    )
    assert_allclose(np.trace(parity), 1.0, atol=1e-12)


def test_parity_larger_j_diagonal_and_trace():
    for j in (1.0, 1.5, 2.0):
        parity = wigner_module._parity(2, j)
        size = int(2 * j + 1)
        assert parity.shape == (size, size)
        assert_allclose(parity, np.diag(np.diag(parity)), atol=1e-12)
        assert_allclose(np.trace(parity), 1.0, atol=1e-10)


def test_parity_returns_none_below_one_half():
    assert wigner_module._parity(2, 0.2) is None


def test_rotation_matrix_is_unitary_and_identity_at_zero():
    for j in (0.5, 1.0, 1.5):
        size = int(2 * j + 1)
        assert_allclose(
            wigner_module._rotation_matrix(0.0, 0.0, j),
            np.eye(size),
            atol=1e-12,
        )
        U = wigner_module._rotation_matrix(0.7, 1.1, j)
        assert_allclose(U @ U.conj().T, np.eye(size), atol=1e-12)


def test_rotation_matrix_pure_z_rotation():
    phi = 0.9
    U = wigner_module._rotation_matrix(0.0, phi, 0.5)
    assert_allclose(
        U, np.diag([np.exp(0.5j * phi), np.exp(-0.5j * phi)]), atol=1e-12
    )


def test_kernelsu2_is_hermitian_with_unit_trace():
    theta = np.array([0.5])
    phi = np.array([0.3])
    parity = wigner_module._parity(2, 0.5)
    kernel = wigner_module._kernelsu2(theta, phi, 1, 0.5, parity, False)
    assert_allclose(kernel, kernel.conj().T, atol=1e-12)
    assert_allclose(np.trace(kernel).real, 1.0, atol=1e-12)


def test_kernelsu2_tensor_product_shapes():
    theta = np.array([0.4, 0.9])
    phi = np.array([1.1, 2.3])
    parity_full = wigner_module._parity(4, 0.5)
    kernel = wigner_module._kernelsu2(theta, phi, 2, 0.5, parity_full, True)
    assert kernel.shape == (4, 4)
    assert_allclose(kernel, kernel.conj().T, atol=1e-12)


def test_angle_slice_x_y_z_and_identity():
    theta = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    phi = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    t, p = wigner_module._angle_slice(np.array(["x", "l"]), theta.copy(), phi.copy())
    assert_allclose(t[0], np.pi - theta[0])
    assert_allclose(p[0], -phi[0])
    assert_allclose(t[1], theta[1])
    assert_allclose(p[1], phi[1])

    t, p = wigner_module._angle_slice(np.array(["y", "l"]), theta.copy(), phi.copy())
    assert_allclose(t[0], np.pi - theta[0])
    assert_allclose(p[0], np.pi - phi[0])

    t, p = wigner_module._angle_slice(np.array(["z", "l"]), theta.copy(), phi.copy())
    assert_allclose(t[0], theta[0])
    assert_allclose(p[0], phi[0] + np.pi)

    t, p = wigner_module._angle_slice(np.array(["l", "l"]), theta.copy(), phi.copy())
    assert_allclose(t, theta)
    assert_allclose(p, phi)


# ---------------------------------------------------------------------------
# ``wigner_transform``
# ---------------------------------------------------------------------------
def test_wigner_transform_ket_shape_and_dtype():
    steps = 9
    out = wigner_transform(qutip.basis(2, 0), 0.5, False, steps, ["l"])
    assert out.shape == (steps, steps)
    assert out.dtype == np.float64
    assert np.all(np.isfinite(out))


def test_wigner_transform_bra_equals_ket():
    ket = qutip.basis(2, 0)
    assert_allclose(
        wigner_transform(ket.dag(), 0.5, False, 7, ["l"]),
        wigner_transform(ket, 0.5, False, 7, ["l"]),
        atol=1e-12,
    )


def test_wigner_transform_spin_half_affine_relation():
    steps = 11
    ket = (qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit()
    out = wigner_transform(ket, 0.5, False, steps, ["l"])
    theta = np.linspace(0, np.pi, steps)
    phi = np.linspace(0, 2 * np.pi, steps)
    W, _, _ = spin_wigner(qutip.ket2dm(ket), theta, phi)
    assert_allclose(out, 1.0 - np.sqrt(2 * np.pi) * W.T, atol=1e-10)


def test_wigner_transform_fullparity_two_particles():
    ket = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    reduced = wigner_transform(ket, 0.5, False, 7, ["l", "l"])
    full = wigner_transform(ket, 0.5, True, 7, ["l", "l"])
    assert reduced.shape == full.shape == (7, 7)
    assert not np.allclose(reduced, full)


def test_wigner_transform_slicing_changes_result():
    ket = qutip.tensor(
        (qutip.basis(2, 0) + qutip.basis(2, 1)).unit(), qutip.basis(2, 1)
    )
    equal_angle = wigner_transform(ket, 0.5, False, 7, ["l", "l"])
    mixed = wigner_transform(ket, 0.5, False, 7, ["x", "y"])
    assert not np.allclose(equal_angle, mixed)


def test_wigner_transform_invalid_states_raise():
    with pytest.raises(TypeError, match="not a valid operator"):
        wigner_transform(qutip.ket2dm(qutip.basis(2, 0)), 0.5, False, 5, ["l"])
    with pytest.raises(TypeError, match="not a valid operator"):
        wigner_transform(qutip.spre(qutip.qeye(2)), 0.5, False, 5, ["l"])


# ---------------------------------------------------------------------------
# Q function -- validation helpers
# ---------------------------------------------------------------------------
def test_qfunc_check_state_errors():
    with pytest.raises(TypeError, match="must be Qobj"):
        wigner_module._qfunc_check_state(3)
    with pytest.raises(ValueError, match="ket or density matrix"):
        wigner_module._qfunc_check_state(qutip.Qobj([[0, 1], [0, 0]]))
    with pytest.raises(ValueError, match="ket or density matrix"):
        wigner_module._qfunc_check_state(qutip.qeye(2))
    with pytest.raises(ValueError, match="tensor structure"):
        wigner_module._qfunc_check_state(
            qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
        )
    with pytest.raises(ValueError, match="ket or density matrix"):
        wigner_module._qfunc_check_state(qutip.basis(2, 0).dag())


def test_qfunc_check_state_accepts_ket_and_dm():
    ket = qutip.basis(3, 1)
    dm = qutip.ket2dm(ket)
    assert wigner_module._qfunc_check_state(ket) is ket
    assert wigner_module._qfunc_check_state(dm) is dm


def test_qfunc_check_coordinates_errors():
    vec = np.array([1.0, 2.0])
    with pytest.raises(TypeError, match="xvec must be array-like"):
        wigner_module._qfunc_check_coordinates(1.0, vec)
    with pytest.raises(TypeError, match="xvec must be array-like"):
        wigner_module._qfunc_check_coordinates(None, vec)
    with pytest.raises(TypeError, match="yvec must be array-like"):
        wigner_module._qfunc_check_coordinates(vec, 2.0)
    with pytest.raises(TypeError, match="yvec must be array-like"):
        wigner_module._qfunc_check_coordinates(vec, None)
    with pytest.raises(ValueError, match="must be 1D"):
        wigner_module._qfunc_check_coordinates(np.ones((2, 2)), vec)
    with pytest.raises(ValueError, match="must be 1D"):
        wigner_module._qfunc_check_coordinates(vec, np.ones((2, 2)))


def test_qfunc_check_coordinates_returns_float_arrays():
    x, y = wigner_module._qfunc_check_coordinates([1, 2, 3], [4, 5, 6])
    assert x.dtype == np.float64
    assert y.dtype == np.float64
    assert x.ndim == y.ndim == 1


# ---------------------------------------------------------------------------
# Q function -- coherent grid
# ---------------------------------------------------------------------------
def test_coherent_grid_matches_naive_construction():
    xvec = yvec = np.linspace(-1, 1, 5)
    g = np.sqrt(0.5)
    max_ns = 8
    grid = wigner_module._QFuncCoherentGrid(xvec, yvec, g)
    xs, ys = np.meshgrid(xvec, yvec)
    all_alphas = 0.5 * g * (xs + 1j * ys)
    naive = np.array(
        [
            [
                qutip.coherent(max_ns, alpha, method="analytic")
                .dag()
                .full()
                .ravel()
                for alpha in row
            ]
            for row in all_alphas
        ]
    )
    assert naive.shape == (5, 5, max_ns)
    assert_allclose(naive, grid(max_ns), atol=1e-12)
    assert_allclose(naive[:, :, 4:7], grid(4, 7), atol=1e-12)


def test_coherent_grid_start_helper():
    xvec = yvec = np.linspace(-1, 1, 3)
    grid = wigner_module._QFuncCoherentGrid(xvec, yvec, 1.0)
    assert_allclose(grid._start(0), grid.prefactor, atol=1e-14)
    assert_allclose(
        grid._start(3), grid.prefactor * grid.grid ** 3, atol=1e-14
    )


def test_coherent_grid_cutoff_switch():
    xv = np.linspace(-1, 1, 5)
    yv = np.linspace(-1, 1, 5)
    grid = wigner_module._QFuncCoherentGrid(xv, yv, np.sqrt(2))
    exact = grid(0, 6)
    # cutoff beyond the requested range changes nothing.
    assert_allclose(grid(0, 6, cutoff=6), exact, atol=0.0)
    # Stirling approximation used above the cutoff stays close.
    assert_allclose(grid(0, 6, cutoff=3), exact, rtol=1e-2)


# ---------------------------------------------------------------------------
# Q function -- QFunc class and qfunc()
# ---------------------------------------------------------------------------
def test_QFunc_matches_qfunc_for_ket_and_dm():
    x = y = np.linspace(-3, 3, 41)
    ket = (qutip.basis(20, 3) + 0.5 * qutip.basis(20, 7)).unit()
    engine = QFunc(x, y)
    assert_allclose(engine(ket), qfunc(ket, x, y), atol=1e-10)
    assert_allclose(
        engine(qutip.ket2dm(ket)), qfunc(qutip.ket2dm(ket), x, y), atol=1e-10
    )


def test_QFunc_single_at_origin():
    x = np.array([0.0])
    y = np.array([0.0])
    engine = QFunc(x, y)
    vector = np.zeros(4, dtype=complex)
    vector[0] = 1.0
    alphas = engine._alphas(4)
    # |<0|alpha=0>|^2 * (g/2)^2 = g**2/4, before the 1/pi division.
    assert_allclose(engine._single(vector, alphas)[0, 0], engine._g ** 2 / 4)


def test_QFunc_cache_grows_and_is_reusable():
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


def test_QFunc_memory_limit_raises():
    x = y = np.linspace(-3, 3, 11)
    engine = QFunc(x, y, memory=0)
    with pytest.raises(MemoryError, match="Refusing to precompute"):
        engine(qutip.basis(5, 0))


def test_QFunc_check_state_rejects_tensor():
    x = y = np.linspace(-3, 3, 11)
    engine = QFunc(x, y)
    with pytest.raises(ValueError, match="tensor structure"):
        engine(qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)))


def test_qfunc_vacuum_matches_analytic():
    x = y = np.linspace(-3, 3, 41)
    g = np.sqrt(2)
    Q = qfunc(qutip.basis(30, 0), x, y, g=g)
    X, Y = np.meshgrid(x, y)
    expected = g ** 2 / (4 * np.pi) * np.exp(-(g ** 2 / 4) * (X ** 2 + Y ** 2))
    assert_allclose(Q, expected, atol=1e-10)


def test_qfunc_normalisation():
    x = y = np.linspace(-6, 6, 241)
    Q = qfunc(qutip.basis(40, 0), x, y)
    dx = x[1] - x[0]
    assert_allclose(np.sum(Q) * dx * dx, 1.0, rtol=1e-2)


def test_qfunc_ket_equals_dm_for_pure_state():
    x = y = np.linspace(-3, 3, 31)
    ket = (qutip.basis(12, 1) + 0.3 * qutip.basis(12, 6)).unit()
    assert_allclose(
        qfunc(ket, x, y), qfunc(qutip.ket2dm(ket), x, y), atol=1e-9
    )


def test_qfunc_insufficient_memory_warns_and_falls_back():
    x = y = np.linspace(-3, 3, 31)
    dm = qutip.ket2dm(qutip.basis(10, 4))
    with pytest.warns(UserWarning, match="Falling back"):
        fallback = qfunc(dm, x, y, precompute_memory=1e-9)
    assert_allclose(
        fallback, qfunc(dm, x, y, precompute_memory=None), atol=1e-9
    )


def test_qfunc_rejects_bra_and_tensor_state():
    x = y = np.linspace(-3, 3, 11)
    with pytest.raises(ValueError):
        qfunc(qutip.basis(2, 0).dag(), x, y)
    with pytest.raises(ValueError):
        qfunc(qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)), x, y)
    with pytest.raises(TypeError):
        qfunc("not a state", x, y)


def test_qfunc_iterative_single_matches_direct_polynomial():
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


def test_qfunc_iterative_single_cutoff_approximation():
    x = y = np.linspace(-2, 2, 15)
    g = np.sqrt(2)
    vector = np.array([0.6, 0.8, 0.1, 0.05, 0.02, 0.0], dtype=complex)
    grid = wigner_module._QFuncCoherentGrid(x, y, g)
    exact = wigner_module._qfunc_iterative_single(vector, grid, g, cutoff=170)
    approx = wigner_module._qfunc_iterative_single(vector, grid, g, cutoff=2)
    assert_allclose(approx, exact, rtol=5e-2, atol=1e-6)


# ---------------------------------------------------------------------------
# spin pseudo-distributions
# ---------------------------------------------------------------------------
def test_spin_q_function_matches_spin_coherent_definition():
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


def test_spin_q_function_ket_equals_dm():
    theta = np.linspace(0, np.pi, 9)
    phi = np.linspace(0, 2 * np.pi, 9)
    ket = qutip.basis(3, 0)
    assert_allclose(
        spin_q_function(ket, theta, phi)[0],
        spin_q_function(qutip.ket2dm(ket), theta, phi)[0],
        atol=1e-12,
    )


@pytest.mark.parametrize("j", [0.5, 1.0])
def test_spin_q_function_normalisation(j):
    theta = np.linspace(0, np.pi, 241)
    phi = np.linspace(0, 2 * np.pi, 241)
    rho = qutip.ket2dm(qutip.basis(int(2 * j + 1), 0))
    Q, THETA, _ = spin_q_function(rho, theta, phi)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    norm = (2 * j + 1) / (4 * np.pi) * np.sum(Q * np.sin(THETA)) * dtheta * dphi
    assert_allclose(norm, 1.0, rtol=2e-2)


def test_spin_wigner_matches_bloch_formula_spin_half():
    j = 0.5
    theta = np.linspace(0.0, np.pi, 9)
    phi = np.linspace(0, 2 * np.pi, 11)
    ket = (qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit()
    rho = qutip.ket2dm(ket)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    rx = np.real(qutip.expect(2 * qutip.jmat(j, "x"), rho))
    ry = np.real(qutip.expect(2 * qutip.jmat(j, "y"), rho))
    rz = np.real(qutip.expect(2 * qutip.jmat(j, "z"), rho))
    expected = (1.0 / (2 * np.sqrt(2 * np.pi))) * (
        1
        + np.sqrt(3)
        * (
            rx * np.sin(THETA) * np.cos(PHI)
            + ry * np.sin(THETA) * np.sin(PHI)
            + rz * np.cos(THETA)
        )
    )
    assert_allclose(W, expected, atol=1e-12)


@pytest.mark.parametrize("j", [0.5, 1.0, 1.5])
def test_spin_wigner_maximally_mixed_is_constant(j):
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    size = int(2 * j + 1)
    rho = qutip.qeye(size) / size
    W, THETA, _ = spin_wigner(rho, theta, phi)
    constant = 1.0 / np.sqrt((2 * j + 1) * 4 * np.pi)
    assert_allclose(W, constant * np.ones_like(THETA), atol=1e-12)


@pytest.mark.parametrize("j", [0.5, 1.0, 1.5])
def test_spin_wigner_normalisation(j):
    theta = np.linspace(0, np.pi, 241)
    phi = np.linspace(0, 2 * np.pi, 241)
    rho = qutip.ket2dm(qutip.basis(int(2 * j + 1), 0))
    W, THETA, _ = spin_wigner(rho, theta, phi)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    norm = np.sqrt((2 * j + 1) / (4 * np.pi)) * np.sum(W * np.sin(THETA)) * dtheta * dphi
    assert_allclose(norm, 1.0, rtol=2e-2)


def test_spin_wigner_bra_equals_ket():
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    ket = (qutip.basis(3, 0) + 0.5 * qutip.basis(3, 2)).unit()
    assert_allclose(
        spin_wigner(ket, theta, phi)[0],
        spin_wigner(ket.dag(), theta, phi)[0],
        atol=1e-12,
    )


@pytest.mark.parametrize("j", [0.5, 1.0, 1.5])
def test_rho_kq_zeroth_order_is_trace_over_sqrt_dim(j):
    size = int(2 * j + 1)
    rho = qutip.ket2dm(qutip.basis(size, 0))
    assert_allclose(
        wigner_module._rho_kq(rho, j, 0, 0),
        rho.tr() / np.sqrt(2 * j + 1),
        atol=1e-12,
    )


def test_rho_kq_conjugate_symmetry():
    j = 1.0
    rho = qutip.ket2dm((qutip.basis(3, 0) + 1j * qutip.basis(3, 2)).unit())
    for k in (1, 2):
        for q in range(0, k + 1):
            assert_allclose(
                wigner_module._rho_kq(rho, j, k, q),
                (-1) ** q * np.conj(wigner_module._rho_kq(rho, j, k, -q)),
                atol=1e-12,
            )


def test_rho_kq_spin_half_known_values():
    rho = qutip.ket2dm(qutip.basis(2, 0))
    assert_allclose(wigner_module._rho_kq(rho, 0.5, 1, 0), 1 / np.sqrt(2), atol=1e-12)
    assert_allclose(np.abs(wigner_module._rho_kq(rho, 0.5, 1, 1)), 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# refinement: scaling, offsets, grid shapes and extra branches
# ---------------------------------------------------------------------------
def test_wigner_g_scaling_relation():
    x = y = np.linspace(-3, 3, 21)
    psi = (qutip.basis(15, 1) + 0.5 * qutip.basis(15, 4)).unit()
    for g in (1.0, 1.5, 2.0):
        scaled = wigner_func(psi, x * g / np.sqrt(2), y * g / np.sqrt(2))
        assert_allclose(
            wigner_func(psi, x, y, g=g), 0.5 * g ** 2 * scaled, atol=1e-10
        )


def test_wigner_public_offset_equals_fock_state():
    x = y = np.linspace(-3, 3, 21)
    rho = qutip.Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))
    reference = wigner_func(qutip.basis(6, 1), x, y)
    for method in ("clenshaw", "iterative", "laguerre"):
        assert_allclose(
            wigner_func(rho, x, y, method=method, offset=1),
            reference,
            atol=1e-10,
        )


def test_wigner_accepts_list_coordinates():
    x = list(np.linspace(-3, 3, 11))
    y = list(np.linspace(-3, 3, 11))
    out = wigner_func(qutip.basis(10, 0), x, y)
    assert out.shape == (11, 11)


def test_wigner_non_square_grid_shape():
    x = np.linspace(-3, 3, 9)
    y = np.linspace(-2, 2, 15)
    assert wigner_func(qutip.basis(20, 2), x, y).shape == (15, 9)


def test_wigner_scalar_state_rejected():
    with pytest.raises(TypeError, match="not a valid operator"):
        wigner_func(qutip.Qobj(np.array([[1.0]])), np.linspace(-1, 1, 5))


def test_wigner_fft_yvec_scales_as_two_over_g_squared():
    x = np.linspace(-4, 4, 41)
    _, y_default = wigner_func(qutip.basis(30, 0), x, method="fft")
    for g in (1.0, 2.0):
        _, y_g = wigner_func(qutip.basis(30, 0), x, method="fft", g=g)
        assert_allclose(y_g, y_default * 2 / g ** 2, atol=1e-12)


def test_wigner_transform_single_step_value():
    out = wigner_transform(qutip.basis(2, 0), 0.5, False, 1, ["l"])
    assert out.shape == (1, 1)
    assert_allclose(out[0, 0], (1 - np.sqrt(3)) / 2, atol=1e-12)


def test_kernelsu2_partial_parity_manual():
    theta = np.array([0.3, 0.7])
    phi = np.array([1.2, 2.1])
    j = 0.5
    parity = wigner_module._parity(2, j)
    U = np.kron(
        wigner_module._rotation_matrix(theta[0], phi[0], j),
        wigner_module._rotation_matrix(theta[1], phi[1], j),
    )
    expected = U @ np.kron(parity, parity) @ U.conj().T
    assert_allclose(
        wigner_module._kernelsu2(theta, phi, 2, j, parity, False),
        expected,
        atol=1e-12,
    )


def test_QFunc_g_matches_qfunc_g():
    x = y = np.linspace(-3, 3, 21)
    g = 1.3
    ket = (qutip.basis(10, 2) + 0.4 * qutip.basis(10, 5)).unit()
    assert_allclose(QFunc(x, y, g=g)(ket), qfunc(ket, x, y, g=g), atol=1e-10)


def test_QFunc_alphas_cache_slicing():
    x = y = np.linspace(-2, 2, 7)
    engine = QFunc(x, y)
    full = engine._alphas(6)
    assert full.shape == (7, 7, 6)
    assert_allclose(engine._alphas(3), full[:, :, :3], atol=0.0)


def test_qfunc_non_square_grid_and_ket_dm_agree():
    x = np.linspace(-3, 3, 9)
    y = np.linspace(-2, 2, 15)
    ket = qutip.basis(20, 2)
    out = qfunc(ket, x, y)
    assert out.shape == (15, 9)
    assert_allclose(out, qfunc(qutip.ket2dm(ket), x, y), atol=1e-10)


def test_qfunc_iterative_dm_matches_precompute_path():
    x = y = np.linspace(-3, 3, 21)
    dm = qutip.ket2dm((qutip.basis(8, 1) + 0.5 * qutip.basis(8, 4)).unit())
    iterative = qfunc(dm, x, y, precompute_memory=None)
    precomputed = qfunc(dm, x, y, precompute_memory=1024)
    assert_allclose(iterative, precomputed, atol=1e-9)


def test_spin_functions_meshgrid_orientation():
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 7)
    rho = qutip.ket2dm(qutip.basis(2, 0))
    for func in (spin_q_function, spin_wigner):
        _, THETA, PHI = func(rho, theta, phi)
        assert THETA.shape == PHI.shape == (7, 5)
        X, Y = np.meshgrid(theta, phi)
        assert_allclose(THETA, X, atol=0.0)
        assert_allclose(PHI, Y, atol=0.0)


def test_wigner_thermal_state_matches_analytic():
    x = y = np.linspace(-4, 4, 61)
    nbar = 0.7
    W = wigner_func(qutip.thermal_dm(60, nbar), x, y)
    assert not np.iscomplexobj(W)
    X, Y = np.meshgrid(x, y)
    expected = (
        1.0
        / (np.pi * (2 * nbar + 1))
        * np.exp(-(X ** 2 + Y ** 2) / (2 * nbar + 1))
    )
    assert_allclose(W, expected, atol=1e-12)


def test_rotation_matrix_double_cover():
    # A full 2*pi rotation acts as -1 on a spin-1/2 spinor.
    assert_allclose(
        wigner_module._rotation_matrix(0.0, 2 * np.pi, 0.5),
        -np.eye(2),
        atol=1e-12,
    )


def test_wigner_transform_single_particle_fullparity_equivalence():
    ket = qutip.basis(2, 0)
    assert_allclose(
        wigner_transform(ket, 0.5, True, 7, ["l"]),
        wigner_transform(ket, 0.5, False, 7, ["l"]),
        atol=1e-12,
    )


def test_wigner_transform_qutrit_is_finite():
    out = wigner_transform(qutip.basis(3, 1), 1.0, False, 6, ["l"])
    assert out.shape == (6, 6)
    assert np.all(np.isfinite(out))


def test_coherent_grid_non_square_shape():
    grid = wigner_module._QFuncCoherentGrid(
        np.linspace(-1, 1, 3), np.linspace(-1, 1, 5), np.sqrt(2)
    )
    assert grid(0, 4).shape == (5, 3, 4)


def test_qfunc_coordinate_error_precedence():
    # The state is valid here, so the coordinate check is what must fire.
    with pytest.raises(TypeError, match="xvec must be array-like"):
        qfunc(qutip.basis(4, 0), 1.0, np.linspace(-1, 1, 5))


def test_wigner_fft_rejects_superoperator():
    with pytest.raises(TypeError, match="not a valid operator"):
        wigner_func(
            qutip.spre(qutip.qeye(2)),
            np.linspace(-2, 2, 9),
            method="fft",
        )
