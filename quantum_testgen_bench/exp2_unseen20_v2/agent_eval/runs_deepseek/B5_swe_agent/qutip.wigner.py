"""Deterministic pytest suite for the installed ``qutip.wigner`` module."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import qutip
from qutip import Qobj, basis, coherent, ket2dm, sigmaz, spin_Jz, spre
from qutip.wigner import (
    QFunc,
    _angle_slice,
    _kernelsu2,
    _lambda_f,
    _osc_eigen,
    _par_wig_eval,
    _parity,
    _psi_wigner_fft,
    _qfunc_check_coordinates,
    _qfunc_check_state,
    _QFuncCoherentGrid,
    _qfunc_iterative_single,
    _rho_kq,
    _rotation_matrix,
    _wig_laguerre_val,
    _wigner_clenshaw,
    _wigner_fft,
    _wigner_fourier,
    _wigner_iterative,
    _wigner_laguerre,
    qfunc,
    spin_q_function,
    spin_wigner,
    wigner,
    wigner_transform,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture
def grid():
    xvec = np.linspace(-3.0, 3.0, 41)
    return xvec, xvec.copy()


@pytest.fixture
def fock0():
    return basis(20, 0)


# ---------------------------------------------------------------------------
# wigner: public API
# ---------------------------------------------------------------------------
def test_wigner_methods_agree_for_fock_state(grid):
    xvec, yvec = grid
    psi = basis(20, 0)
    ref = wigner(psi, xvec, yvec, method="clenshaw")
    for method in ("iterative", "laguerre"):
        out = wigner(psi, xvec, yvec, method=method)
        assert out.shape == (yvec.size, xvec.size)
        assert np.allclose(out, ref, atol=1e-8)


def test_wigner_accepts_ket_bra_and_dm(grid):
    xvec, yvec = grid
    psi = basis(15, 3)
    ref = wigner(psi, xvec, yvec)
    assert np.allclose(wigner(psi.dag(), xvec, yvec), ref)
    assert np.allclose(wigner(ket2dm(psi), xvec, yvec), ref)


def test_wigner_fock0_is_gaussian(grid):
    xvec, yvec = grid
    psi = basis(20, 0)
    W = wigner(psi, xvec, yvec)
    X, Y = np.meshgrid(xvec, yvec)
    expected = np.exp(-2.0 * (X ** 2 + Y ** 2)) / np.pi
    assert np.allclose(W, expected, atol=1e-8)


def test_wigner_normalisation(grid):
    xvec, yvec = grid
    psi = basis(20, 0)
    W = wigner(psi, xvec, yvec)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    assert np.isclose(W.sum() * dx * dy, 1.0, atol=1e-3)


def test_wigner_fft_returns_tuple(grid):
    xvec, _ = grid
    psi = basis(20, 0)
    W, yvec = wigner(psi, xvec, method="fft")
    assert W.shape == (xvec.size, xvec.size)
    assert yvec.shape == (xvec.size,)
    assert np.isrealobj(W)


def test_wigner_fft_matches_clenshaw(grid):
    xvec, yvec = grid
    psi = basis(20, 0)
    W_fft, y_fft = wigner(psi, xvec, method="fft")
    W_cl = wigner(psi, xvec, yvec, method="clenshaw")
    # fft uses its own internally computed yvec; compare on the shared grid
    assert np.allclose(y_fft, yvec, atol=1e-8)
    assert np.allclose(W_fft, W_cl, atol=1e-6)


def test_wigner_fft_density_matrix(grid):
    xvec, _ = grid
    rho = ket2dm(basis(20, 1))
    W, yvec = wigner(rho, xvec, method="fft")
    assert W.shape == (xvec.size, xvec.size)
    assert np.isrealobj(W)


def test_wigner_fft_bra(grid):
    xvec, _ = grid
    psi = basis(20, 0)
    W_ket, y1 = wigner(psi, xvec, method="fft")
    W_bra, y2 = wigner(psi.dag(), xvec, method="fft")
    assert np.allclose(W_ket, W_bra)
    assert np.allclose(y1, y2)


def test_wigner_fft_offset_returns_notimplemented(grid):
    xvec, _ = grid
    psi = basis(20, 0)
    result = wigner(psi, xvec, method="fft", offset=1)
    assert isinstance(result, NotImplementedError)


def test_wigner_invalid_method_raises(grid):
    xvec, yvec = grid
    with pytest.raises(TypeError):
        wigner(basis(5, 0), xvec, yvec, method="not-a-method")


def test_wigner_invalid_state_type_raises(grid):
    xvec, yvec = grid
    with pytest.raises(TypeError):
        wigner(spre(sigmaz()), xvec, yvec)


def test_wigner_offset_equivalence(grid):
    xvec, yvec = grid
    psi = basis(20, 5)
    ref = wigner(psi, xvec, yvec, method="clenshaw")
    psi_trunc = basis(15, 0)
    for method in ("clenshaw", "iterative", "laguerre"):
        out = wigner(psi_trunc, xvec, yvec, method=method, offset=5)
        assert np.allclose(out, ref, atol=1e-8)


def test_wigner_sparse_matches_dense(grid):
    xvec, yvec = grid
    psi = basis(20, 4)
    dense = wigner(psi, xvec, yvec, method="clenshaw", sparse=False)
    sparse = wigner(psi, xvec, yvec, method="clenshaw", sparse=True)
    assert np.allclose(dense, sparse, atol=1e-8)


def test_wigner_laguerre_parfor(grid):
    xvec, yvec = grid
    psi = basis(20, 2)
    serial = wigner(psi, xvec, yvec, method="laguerre", parfor=False)
    parallel = wigner(psi, xvec, yvec, method="laguerre", parfor=True)
    assert np.allclose(serial, parallel, atol=1e-8)


def test_wigner_g_scaling(grid):
    xvec, yvec = grid
    psi = basis(20, 0)
    W1 = wigner(psi, xvec, yvec, g=np.sqrt(2))
    W2 = wigner(psi, xvec, yvec, g=1.0)
    assert not np.allclose(W1, W2)
    # g=1 should give a wider gaussian
    assert W2.max() < W1.max()


# ---------------------------------------------------------------------------
# private wigner helpers
# ---------------------------------------------------------------------------
def test_wigner_iterative_matches_clenshaw(grid):
    xvec, yvec = grid
    rho = ket2dm(basis(20, 3))
    a = _wigner_iterative(rho, xvec, yvec)
    b = _wigner_clenshaw(rho, xvec, yvec)
    assert np.allclose(a, b, atol=1e-8)


def test_wigner_laguerre_dense_and_sparse(grid):
    xvec, yvec = grid
    rho = ket2dm(basis(20, 3))
    dense = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), False)
    rho_sp = Qobj(sp.csr_matrix(rho.full()), dims=rho.dims)
    sparse = _wigner_laguerre(rho_sp, xvec, yvec, np.sqrt(2), False)
    assert np.allclose(dense, sparse, atol=1e-8)


def test_wigner_laguerre_parallel_sparse(grid):
    xvec, yvec = grid
    rho = ket2dm(basis(20, 3))
    rho_sp = Qobj(sp.csr_matrix(rho.full()), dims=rho.dims)
    serial = _wigner_laguerre(rho_sp, xvec, yvec, np.sqrt(2), False)
    parallel = _wigner_laguerre(rho_sp, xvec, yvec, np.sqrt(2), True)
    assert np.allclose(serial, parallel, atol=1e-8)


def test_par_wig_eval_returns_array(grid):
    xvec, yvec = grid
    rho = Qobj(sp.csr_matrix(ket2dm(basis(10, 2)).full()), dims=[[10], [10]])
    X, Y = np.meshgrid(xvec, yvec)
    A = 0.5 * np.sqrt(2) * (X + 1j * Y)
    B = 4 * np.abs(A) ** 2
    out = _par_wig_eval((0, rho, A, B, 0))
    assert out.shape == A.shape


def test_osc_eigen_shapes_and_orthonormality():
    pnts = np.linspace(-5, 5, 201)
    A = _osc_eigen(5, pnts)
    assert A.shape == (5, pnts.size)
    # eigenfunctions are orthonormal under trapezoidal integration
    dx = pnts[1] - pnts[0]
    gram = A @ A.T * dx
    assert np.allclose(gram, np.eye(5), atol=1e-6)


def test_osc_eigen_single_state():
    pnts = np.linspace(-3, 3, 11)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, pnts.size)
    expected = np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25
    assert np.allclose(A[0], expected)


def test_psi_wigner_fft_shapes():
    xvec = np.linspace(-3, 3, 41)
    psi = np.zeros((20, 1), dtype=complex)
    psi[0, 0] = 1.0
    W, yvec = _psi_wigner_fft(psi, xvec)
    assert W.shape == (xvec.size, xvec.size)
    assert yvec.shape == (xvec.size,)


def test_wigner_fft_helper_shapes():
    xvec = np.linspace(-3, 3, 41)
    psi = np.zeros((20, 1), dtype=complex)
    psi[0, 0] = 1.0
    w, p = _wigner_fft(psi, xvec)
    assert w.shape[0] == xvec.size
    assert p.shape[0] == xvec.size


def test_wigner_fourier_ket_and_oper(grid):
    xvec, _ = grid
    psi = basis(20, 0)
    W_ket, y1 = _wigner_fourier(psi, xvec)
    W_op, y2 = _wigner_fourier(ket2dm(psi), xvec)
    assert np.allclose(W_ket, W_op, atol=1e-6)
    assert np.allclose(y1, y2)


def test_wig_laguerre_val_single_and_pair():
    # len(c) == 1 branch
    assert np.isclose(_wig_laguerre_val(0, 0.5, np.array([2.0])), 2.0)
    # len(c) == 2 branch
    out2 = _wig_laguerre_val(0, 0.5, np.array([1.0, 2.0]))
    assert np.isfinite(out2)
    # general branch
    out3 = _wig_laguerre_val(1, 0.5, np.array([1.0, 2.0, 3.0]))
    assert np.isfinite(out3)


# ---------------------------------------------------------------------------
# wigner_transform and SU2 helpers
# ---------------------------------------------------------------------------
def test_wigner_transform_ket_and_dm():
    psi = basis(2, 0)
    w_ket = wigner_transform(psi, 0.5, False, 5, ["l"])
    w_dm = wigner_transform(ket2dm(psi), 0.5, False, 5, ["l"])
    assert w_ket.shape == (5, 5)
    assert np.allclose(w_ket, w_dm)


def test_wigner_transform_fullparity():
    psi = basis(2, 0)
    w = wigner_transform(psi, 0.5, True, 4, ["l"])
    assert w.shape == (4, 4)
    assert np.isrealobj(w)


def test_wigner_transform_bra():
    psi = basis(2, 0)
    w_bra = wigner_transform(psi.dag(), 0.5, False, 4, ["l"])
    w_ket = wigner_transform(psi, 0.5, False, 4, ["l"])
    assert np.allclose(w_bra, w_ket)


def test_wigner_transform_invalid_state():
    with pytest.raises(TypeError):
        wigner_transform(spre(sigmaz()), 0.5, False, 4, ["l"])


def test_wigner_transform_slices():
    psi = basis(2, 0)
    for slice_ in ("l", "x", "y", "z"):
        w = wigner_transform(psi, 0.5, False, 4, [slice_])
        assert w.shape == (4, 4)


def test_parity_j_half():
    p = _parity(2, 0.5)
    assert p.shape == (2, 2)
    assert np.isclose(np.trace(p), 1.0)


def test_parity_j_greater_half():
    p = _parity(3, 1.0)
    assert p.shape == (3, 3)
    assert np.isclose(np.trace(p), 1.0)


def test_lambda_f_properties():
    m = _lambda_f(4)
    assert m.shape == (4, 4)
    assert np.isclose(m[-1, -1], -np.sqrt(2 * 3 / 4))


def test_rotation_matrix_unitary():
    R = _rotation_matrix(0.3, 0.7, 1.0)
    assert R.shape == (3, 3)
    assert np.allclose(R @ R.conj().T, np.eye(3), atol=1e-10)


def test_kernelsu2_shape_and_hermitian():
    theta = np.array([0.3])
    phi = np.array([0.7])
    parity = _parity(2, 0.5)
    K = _kernelsu2(theta, phi, 1, 0.5, parity, False)
    assert K.shape == (2, 2)
    assert np.allclose(K, K.conj().T, atol=1e-10)


def test_angle_slice_x():
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.2, 0.4]])
    t, p = _angle_slice(np.array(["x"]), theta.copy(), phi.copy())
    assert np.allclose(t, np.pi - theta)
    assert np.allclose(p, -phi)


def test_angle_slice_y():
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.2, 0.4]])
    t, p = _angle_slice(np.array(["y"]), theta.copy(), phi.copy())
    assert np.allclose(t, np.pi - theta)
    assert np.allclose(p, np.pi - phi)


def test_angle_slice_z():
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.2, 0.4]])
    t, p = _angle_slice(np.array(["z"]), theta.copy(), phi.copy())
    assert np.allclose(t, theta)
    assert np.allclose(p, phi + np.pi)


def test_angle_slice_l_noop():
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.2, 0.4]])
    t, p = _angle_slice(np.array(["l"]), theta.copy(), phi.copy())
    assert np.allclose(t, theta)
    assert np.allclose(p, phi)


# ---------------------------------------------------------------------------
# qfunc / QFunc
# ---------------------------------------------------------------------------
def test_qfunc_ket_and_dm_agree():
    xvec = np.linspace(-2, 2, 21)
    yvec = xvec.copy()
    psi = basis(10, 0)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_dm = qfunc(ket2dm(psi), xvec, yvec)
    assert Q_ket.shape == (yvec.size, xvec.size)
    assert np.allclose(Q_ket, Q_dm, atol=1e-8)


def test_qfunc_iterative_fallback_matches():
    xvec = np.linspace(-2, 2, 21)
    yvec = xvec.copy()
    rho = ket2dm(basis(10, 1))
    Q_pre = qfunc(rho, xvec, yvec)
    Q_iter = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert np.allclose(Q_pre, Q_iter, atol=1e-8)


def test_qfunc_memory_warning():
    xvec = np.linspace(-2, 2, 21)
    yvec = xvec.copy()
    rho = ket2dm(basis(10, 1))
    with pytest.warns(UserWarning):
        qfunc(rho, xvec, yvec, precompute_memory=1e-9)


def test_qfunc_coherent_state_peak():
    xvec = np.linspace(-3, 3, 41)
    yvec = xvec.copy()
    alpha = 1.0 + 0.5j
    psi = coherent(20, alpha)
    Q = qfunc(psi, xvec, yvec)
    # peak should be near the coherent state centre
    j, k = np.unravel_index(np.argmax(Q), Q.shape)
    assert np.isclose(xvec[k], 2 * alpha.real / np.sqrt(2), atol=0.3)
    assert np.isclose(yvec[j], 2 * alpha.imag / np.sqrt(2), atol=0.3)


def test_qfunc_bra_input():
    xvec = np.linspace(-2, 2, 11)
    yvec = xvec.copy()
    psi = basis(8, 0)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_bra = qfunc(psi.dag(), xvec, yvec)
    assert np.allclose(Q_ket, Q_bra)


def test_qfunc_invalid_state_type():
    xvec = np.linspace(-2, 2, 11)
    with pytest.raises(TypeError):
        qfunc("not a state", xvec, xvec)


def test_qfunc_invalid_state_value():
    xvec = np.linspace(-2, 2, 11)
    with pytest.raises(ValueError):
        qfunc(Qobj(np.eye(3)), xvec, xvec)


def test_qfunc_tensor_structure_rejected():
    xvec = np.linspace(-2, 2, 11)
    psi = qutip.tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError):
        qfunc(psi, xvec, xvec)


def test_qfunc_check_coordinates_errors():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.zeros((2, 2)), np.zeros(2))


def test_qfunc_check_coordinates_ok():
    x, y = _qfunc_check_coordinates([1, 2, 3], (4, 5, 6))
    assert x.dtype == np.float64
    assert y.dtype == np.float64
    assert x.shape == (3,)


def test_qfunc_check_state_ok():
    psi = basis(5, 0)
    assert _qfunc_check_state(psi) is psi
    rho = ket2dm(psi)
    assert _qfunc_check_state(rho) is rho


def test_qfunc_check_state_not_qobj():
    with pytest.raises(TypeError):
        _qfunc_check_state(np.eye(2))


def test_qfunc_check_state_bad_value():
    with pytest.raises(ValueError):
        _qfunc_check_state(Qobj(np.eye(3)))


def test_qfunc_check_state_tensor():
    psi = qutip.tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError):
        _qfunc_check_state(psi)


def test_qfunc_coherent_grid_matches_naive():
    xvec = np.linspace(-1, 1, 5)
    yvec = np.linspace(-1, 1, 5)
    g = np.sqrt(0.5)
    max_ns = 6
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    xs, ys = np.meshgrid(xvec, yvec)
    all_alphas = 0.5 * g * (xs + 1j * ys)
    naive = np.array([
        [
            coherent(max_ns, alpha, method="analytic").dag().full().ravel()
            for alpha in x_alphas
        ]
        for y_alphas in all_alphas
    ])
    assert np.allclose(naive, grid(max_ns))
    assert np.allclose(naive[:, :, 2:5], grid(2, 5))


def test_qfunc_coherent_grid_start_zero():
    xvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, xvec, np.sqrt(2))
    out = grid._start(0)
    assert np.allclose(out, grid.prefactor)


def test_qfunc_coherent_grid_cutoff_branch():
    xvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, xvec, np.sqrt(2))
    # cutoff below the requested range exercises the Stirling branch
    out = grid(0, 5, cutoff=2)
    assert out.shape == (3, 3, 5)
    assert np.all(np.isfinite(out))


def test_qfunc_iterative_single_large_cutoff():
    xvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, xvec, np.sqrt(2))
    vector = np.zeros(200, dtype=complex)
    vector[0] = 1.0
    out = _qfunc_iterative_single(vector, grid, np.sqrt(2), cutoff=170)
    assert out.shape == (3, 3)
    assert np.all(np.isfinite(out))


def test_qfunc_class_matches_function():
    xvec = np.linspace(-2, 2, 15)
    yvec = xvec.copy()
    psi = basis(10, 2)
    qf = QFunc(xvec, yvec)
    assert np.allclose(qf(psi), qfunc(psi, xvec, yvec), atol=1e-8)
    assert np.allclose(qf(ket2dm(psi)), qfunc(ket2dm(psi), xvec, yvec), atol=1e-8)


def test_qfunc_class_reuse_different_sizes():
    xvec = np.linspace(-2, 2, 11)
    yvec = xvec.copy()
    qf = QFunc(xvec, yvec)
    q1 = qf(basis(5, 0))
    q2 = qf(basis(10, 0))
    assert q1.shape == (11, 11)
    assert q2.shape == (11, 11)


def test_qfunc_class_memory_error():
    xvec = np.linspace(-2, 2, 11)
    yvec = xvec.copy()
    qf = QFunc(xvec, yvec, memory=1e-9)
    with pytest.raises(MemoryError):
        qf(basis(50, 0))


def test_qfunc_class_cutoff_parameter():
    xvec = np.linspace(-2, 2, 11)
    yvec = xvec.copy()
    psi = basis(10, 0)
    q1 = QFunc(xvec, yvec, cutoff=170)(psi)
    q2 = QFunc(xvec, yvec, cutoff=5)(psi)
    assert np.allclose(q1, q2, atol=1e-6)


# ---------------------------------------------------------------------------
# spin functions
# ---------------------------------------------------------------------------
def test_spin_q_function_shapes():
    j = 1.0
    rho = spin_Jz(j).eigenstates()[1][0]
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (phi.size, theta.size)
    assert THETA.shape == Q.shape
    assert PHI.shape == Q.shape
    assert np.isrealobj(Q)


def test_spin_q_function_ket_and_dm_agree():
    j = 1.0
    psi = spin_Jz(j).eigenstates()[1][0]
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_dm, _, _ = spin_q_function(ket2dm(psi), theta, phi)
    assert np.allclose(Q_ket, Q_dm)


def test_spin_q_function_normalisation():
    j = 1.0
    rho = ket2dm(spin_Jz(j).eigenstates()[1][0])
    theta = np.linspace(0, np.pi, 200)
    phi = np.linspace(0, 2 * np.pi, 200)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    integrand = Q * np.sin(THETA)
    norm = 4 * np.pi / (2 * j + 1) * integrand.sum() * dtheta * dphi
    assert np.isclose(norm, 1.0, atol=1e-2)


def test_spin_wigner_shapes():
    j = 1.0
    rho = spin_Jz(j).eigenstates()[1][0]
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (phi.size, theta.size)
    assert np.isrealobj(W)


def test_spin_wigner_ket_and_dm_agree():
    j = 1.0
    psi = spin_Jz(j).eigenstates()[1][0]
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_dm, _, _ = spin_wigner(ket2dm(psi), theta, phi)
    assert np.allclose(W_ket, W_dm)


def test_spin_wigner_normalisation():
    j = 1.0
    rho = ket2dm(spin_Jz(j).eigenstates()[1][0])
    theta = np.linspace(0, np.pi, 200)
    phi = np.linspace(0, 2 * np.pi, 200)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    integrand = W * np.sin(THETA)
    norm = np.sqrt(4 * np.pi / (2 * j + 1)) * integrand.sum() * dtheta * dphi
    assert np.isclose(norm, 1.0, atol=1e-2)


def test_rho_kq_identity():
    j = 1.0
    rho = ket2dm(spin_Jz(j).eigenstates()[1][0])
    # k=0, q=0 multipole is proportional to the trace
    v = _rho_kq(rho, j, 0, 0)
    assert np.isclose(v.real, np.sqrt(1 / (2 * j + 1)), atol=1e-8)
    assert np.isclose(v.imag, 0.0, atol=1e-8)


def test_spin_wigner_j_half():
    j = 0.5
    rho = ket2dm(spin_Jz(j).eigenstates()[1][0])
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    W, _, _ = spin_wigner(rho, theta, phi)
    assert np.all(np.isfinite(W))
