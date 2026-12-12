"""Deterministic, self-contained pytest suite for the installed ``qutip.wigner``.

All symbols are imported from the real installed package.  Randomness (where
used) is seeded for reproducibility.
"""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.linalg as sla
import scipy.special

import qutip
from qutip.wigner import (
    wigner,
    qfunc,
    QFunc,
    spin_q_function,
    spin_wigner,
    wigner_transform,
    _parity,
    _lambda_f,
    _kernelsu2,
    _rotation_matrix,
    _angle_slice,
    _wigner_iterative,
    _wigner_laguerre,
    _wigner_clenshaw,
    _wigner_fourier,
    _psi_wigner_fft,
    _wigner_fft,
    _osc_eigen,
    _wig_laguerre_val,
    _qfunc_check_state,
    _qfunc_check_coordinates,
    _QFuncCoherentGrid,
    _qfunc_iterative_single,
    _rho_kq,
    _par_wig_eval,
)

np.random.seed(1234)

XVEC = np.linspace(-2.0, 2.0, 9)
YVEC = np.linspace(-2.0, 2.0, 9)
G = np.sqrt(2)


def dm(n, k):
    return qutip.ket2dm(qutip.basis(n, k))


def superop():
    return qutip.Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])


# ---------------------------------------------------------------------------
# wigner()
# ---------------------------------------------------------------------------
def test_wigner_all_methods_agree_on_density_matrix():
    rho = dm(6, 2)
    ref = wigner(rho, XVEC, YVEC, method="clenshaw")
    for method in ("iterative", "laguerre"):
        got = wigner(rho, XVEC, YVEC, method=method)
        assert got.shape == (YVEC.size, XVEC.size)
        assert np.allclose(got, ref, atol=1e-10)


def test_wigner_ket_and_density_matrix_agree():
    psi = qutip.basis(5, 3)
    a = wigner(psi, XVEC, YVEC, method="clenshaw")
    b = wigner(qutip.ket2dm(psi), XVEC, YVEC, method="clenshaw")
    assert np.allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("method", ["clenshaw", "iterative", "laguerre"])
def test_wigner_bra_matches_ket(method):
    psi = qutip.basis(5, 2)
    bra = psi.dag()
    assert bra.type == "bra"
    a = wigner(psi, XVEC, YVEC, method=method)
    b = wigner(bra, XVEC, YVEC, method=method)
    assert np.allclose(a, b, atol=1e-12)


def test_wigner_vacuum_analytic_gaussian():
    X, Y = np.meshgrid(XVEC, YVEC)
    expected = np.exp(-(X ** 2 + Y ** 2)) / np.pi
    for method in ("clenshaw", "iterative", "laguerre"):
        got = wigner(dm(8, 0), XVEC, YVEC, method=method)
        assert np.allclose(got, expected, atol=1e-10)


def test_wigner_fock_one_analytic():
    X, Y = np.meshgrid(XVEC, YVEC)
    r2 = X ** 2 + Y ** 2
    expected = (2 * r2 - 1) * np.exp(-r2) / np.pi
    for method in ("clenshaw", "iterative", "laguerre"):
        got = wigner(dm(6, 1), XVEC, YVEC, method=method)
        assert np.allclose(got, expected, atol=1e-9)


def test_wigner_sparse_matches_dense():
    rho = dm(7, 4) + 0.2 * dm(7, 2)
    dense = wigner(rho, XVEC, YVEC, method="clenshaw", sparse=False)
    sparse = wigner(rho, XVEC, YVEC, method="clenshaw", sparse=True)
    assert np.allclose(dense, sparse, atol=1e-12)


@pytest.mark.parametrize("method", ["clenshaw", "iterative", "laguerre"])
def test_wigner_offset_matches_explicit_fock_state(method):
    # rho = |0><0| in a truncated space with offset=1 must describe |1><1|.
    truncated = dm(3, 0)
    a = wigner(truncated, XVEC, YVEC, method=method, offset=1)
    b = wigner(dm(3, 1), XVEC, YVEC, method=method)
    assert np.allclose(a, b, atol=1e-9)


def test_wigner_laguerre_parfor_dense_matches_serial():
    rho = dm(5, 1)
    a = wigner(rho, XVEC, YVEC, method="laguerre", parfor=True)
    b = wigner(rho, XVEC, YVEC, method="laguerre", parfor=False)
    assert np.allclose(a, b, atol=1e-12)


def test_wigner_g_parameter_changes_scale():
    rho = dm(6, 1)
    a = wigner(rho, XVEC, YVEC, g=G, method="clenshaw")
    b = wigner(rho, XVEC, YVEC, g=1.0, method="clenshaw")
    assert not np.allclose(a, b)


def test_wigner_invalid_state_type_raises():
    with pytest.raises(TypeError):
        wigner(superop(), XVEC, YVEC)


def test_wigner_invalid_method_raises_type_error():
    with pytest.raises(TypeError):
        wigner(dm(4, 0), XVEC, YVEC, method="not-a-method")


def test_wigner_fft_ket_returns_values_and_yvec():
    psi = qutip.basis(8, 1)
    out = wigner(psi, XVEC, method="fft")
    assert isinstance(out, tuple) and len(out) == 2
    W, yvec = out
    assert W.shape == (XVEC.size, XVEC.size)
    assert yvec.shape == (XVEC.size,)
    assert np.isrealobj(W)


def test_wigner_fft_density_matrix_returns_values_and_yvec():
    rho = dm(6, 2)
    W, yvec = wigner(rho, XVEC, method="fft")
    assert W.shape == (XVEC.size, XVEC.size)
    assert yvec.shape == (XVEC.size,)
    assert np.all(np.isfinite(W))


def test_wigner_fft_bra_matches_ket():
    psi = qutip.basis(6, 1)
    Wk, yk = wigner(psi, XVEC, method="fft")
    Wb, yb = wigner(psi.dag(), XVEC, method="fft")
    assert np.allclose(Wk, Wb, atol=1e-12)
    assert np.allclose(yk, yb, atol=1e-12)


def test_wigner_fft_with_offset_returns_notimplemented():
    # Quirk: the implementation *returns* (not raises) NotImplementedError.
    result = wigner(dm(4, 0), XVEC, method="fft", offset=1)
    assert isinstance(result, NotImplementedError)


# ---------------------------------------------------------------------------
# Private continuous-variable helpers
# ---------------------------------------------------------------------------
def test_wigner_iterative_laguerre_clenshaw_private_agree():
    rho = dm(6, 2)
    a = _wigner_iterative(rho, XVEC, YVEC, G)
    b = _wigner_laguerre(rho, XVEC, YVEC, G, False)
    c = _wigner_clenshaw(rho, XVEC, YVEC, G)
    assert np.allclose(a, b, atol=1e-10)
    assert np.allclose(a, c, atol=1e-10)


def test_wigner_fourier_on_operator_matches_psi_path():
    # A pure-state density matrix must reduce to the single-vector path.
    rho = dm(6, 1)
    W, yvec = _wigner_fourier(rho, XVEC)
    single, y2 = _psi_wigner_fft(qutip.basis(6, 1).full(), XVEC)
    assert np.allclose(W, single, atol=1e-10)
    assert np.allclose(yvec, y2, atol=1e-12)


def test_wigner_fft_helper_shapes():
    psi = np.random.rand(1, XVEC.size) + 1j * np.random.rand(1, XVEC.size)
    w, p = _wigner_fft(psi, XVEC)
    assert w.shape == (XVEC.size, XVEC.size)
    assert p.shape == (XVEC.size,)


def test_osc_eigen_matches_hermite_functions():
    pnts = np.linspace(-2.0, 2.0, 11)
    for n in (1, 2, 5):
        A = _osc_eigen(n, pnts)
        assert A.shape == (n, pnts.size)
        for k in range(n):
            expected = (
                scipy.special.eval_hermite(k, pnts)
                * np.exp(-pnts ** 2 / 2.0)
                / np.sqrt(2 ** k * scipy.special.factorial(k) * np.sqrt(np.pi))
            )
            assert np.allclose(A[k], expected, atol=1e-12)


def test_wig_laguerre_val_matches_direct_series():
    x = np.array([0.3, 0.9])
    for L in (0, 1, 3):
        for size in (1, 2, 5):
            c = np.random.randn(size)
            got = _wig_laguerre_val(L, x, c)
            expected = np.zeros_like(x)
            for n in range(size):
                ll = (
                    (-1) ** n
                    * np.sqrt(
                        scipy.special.factorial(L)
                        * scipy.special.factorial(n)
                        / scipy.special.factorial(L + n)
                    )
                    * scipy.special.genlaguerre(n, L)(x)
                )
                expected += c[n] * ll
            assert np.allclose(got, expected, atol=1e-12)


def test_osc_eigen_n_equals_one():
    pnts = np.array([0.0, 1.0])
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 2)
    assert np.allclose(A[0], np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25)


class _FakeCSRRho:
    """Minimal stand-in exposing a scipy CSR ``data`` attribute."""

    def __init__(self, dense):
        self._dense = np.asarray(dense, dtype=complex)
        self.data = sp.csr_matrix(self._dense)
        self.shape = self._dense.shape

    def __getitem__(self, idx):
        return self._dense[idx]


def test_laguerre_sparse_branch_matches_dense_branch():
    dense = np.array([[0.6, 0.2], [0.2, 0.4]], dtype=complex)
    fake = _FakeCSRRho(dense)
    A = 0.5 * G * (np.meshgrid(XVEC[:4], YVEC[:4])[0]
                  + 1j * np.meshgrid(XVEC[:4], YVEC[:4])[1])
    B = 4 * np.abs(A) ** 2
    direct = _par_wig_eval((0, fake, A, B, 0))
    assert direct.shape == A.shape
    assert np.all(np.isfinite(direct.real))
    got = _wigner_laguerre(fake, XVEC[:4], YVEC[:4], G, False)
    rho = qutip.Qobj(dense)
    expected = _wigner_laguerre(rho, XVEC[:4], YVEC[:4], G, False)
    assert np.allclose(got, expected, atol=1e-10)


# ---------------------------------------------------------------------------
# SU(2) / spin Wigner transform helpers
# ---------------------------------------------------------------------------
def test_parity_spin_half_exact():
    expected = np.array([[(1 - np.sqrt(3)) / 2, 0.0], [0.0, 0.5]])
    assert np.allclose(_parity(2, 0.5), expected)


def test_parity_higher_spin_is_diagonal():
    for j in (1.0, 1.5, 2.0):
        mult = int(2 * j + 1)
        parity = _parity(mult, j)
        assert parity.shape == (mult, mult)
        assert np.allclose(parity, np.diag(np.diag(parity)))
        assert np.all(np.isfinite(parity))


def test_lambda_f_values():
    assert np.allclose(_lambda_f(2), np.diag([1.0, 0.0]))
    m = _lambda_f(5)
    assert np.allclose(m, np.diag(np.diag(m)))


def test_rotation_matrix_unitary_and_identity():
    for j in (0.5, 1.0, 1.5):
        R = _rotation_matrix(0.0, 0.0, j)
        assert np.allclose(R, np.eye(int(2 * j + 1)), atol=1e-12)
        R = _rotation_matrix(0.7, -0.4, j)
        assert np.allclose(R @ R.conj().T, np.eye(R.shape[0]), atol=1e-12)


def test_kernelsu2_is_hermitian():
    j = 0.5
    N = 2
    theta = np.array([0.3, 1.1])
    phi = np.array([0.2, 2.0])
    parity = _parity(2 ** N, j) if False else _parity(2, j)
    kernel = _kernelsu2(theta, phi, N, j, parity, fullparity=False)
    assert kernel.shape == (4, 4)
    assert np.allclose(kernel, kernel.conj().T, atol=1e-10)


def test_angle_slice_mappings():
    theta = np.tile(np.linspace(0, np.pi, 4), (3, 1))
    phi = np.tile(np.linspace(0, 2 * np.pi, 4), (3, 1))
    t, p = _angle_slice(np.array(["x", "y", "z"]), theta.copy(), phi.copy())
    assert np.allclose(t[0], np.pi - theta[0])
    assert np.allclose(p[0], -phi[0])
    assert np.allclose(t[1], np.pi - theta[1])
    assert np.allclose(p[1], np.pi - phi[1])
    assert np.allclose(t[2], theta[2])
    assert np.allclose(p[2], phi[2] + np.pi)


def test_wigner_transform_shapes_and_finiteness():
    psi = qutip.basis(2, 0)
    W = wigner_transform(psi, 0.5, False, 5, ["l"])
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))
    W_full = wigner_transform(psi, 0.5, True, 4, ["l"])
    assert W_full.shape == (4, 4)


def test_wigner_transform_two_qubits_with_slices():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    W = wigner_transform(psi, 0.5, False, 4, ["x", "z"])
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))


def test_wigner_transform_bra_and_invalid_type():
    W = wigner_transform(qutip.basis(2, 1).dag(), 0.5, False, 3, ["l"])
    assert W.shape == (3, 3)
    with pytest.raises(TypeError):
        wigner_transform(superop(), 0.5, False, 3, ["l"])


# ---------------------------------------------------------------------------
# qfunc / QFunc
# ---------------------------------------------------------------------------
def test_qfunc_vacuum_analytic():
    X, Y = np.meshgrid(XVEC, YVEC)
    expected = np.exp(-(X ** 2 + Y ** 2) / 2.0) / (2 * np.pi)
    got = qfunc(dm(10, 0), XVEC, YVEC)
    assert got.shape == (YVEC.size, XVEC.size)
    assert np.allclose(got, expected, atol=1e-10)


def test_qfunc_ket_matches_density_matrix():
    psi = qutip.basis(8, 3)
    a = qfunc(psi, XVEC, YVEC)
    b = qfunc(qutip.ket2dm(psi), XVEC, YVEC)
    assert np.allclose(a, b, atol=1e-10)


def test_qfunc_matches_QFunc_class():
    psi = qutip.basis(8, 2)
    a = qfunc(psi, XVEC, YVEC)
    b = QFunc(XVEC, YVEC)(psi)
    assert np.allclose(a, b, atol=1e-10)


def test_qfunc_memory_fallback_warns_and_matches_none():
    rho = dm(20, 3)
    with pytest.warns(UserWarning, match="iterative algorithm"):
        fallback = qfunc(rho, XVEC, YVEC, precompute_memory=1e-6)
    direct = qfunc(rho, XVEC, YVEC, precompute_memory=None)
    assert np.allclose(fallback, direct, atol=1e-10)


def test_qfunc_custom_g_and_cutoff_run():
    out = qfunc(qutip.basis(6, 1), XVEC, YVEC, g=1.0, cutoff=4)
    assert out.shape == (YVEC.size, XVEC.size)
    assert np.all(np.isfinite(out))


def test_qfunc_invalid_state_raises():
    with pytest.raises(TypeError):
        qfunc("not a state", XVEC, YVEC)
    with pytest.raises(ValueError):
        qfunc(qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)), XVEC, YVEC)
    with pytest.raises(ValueError):
        qfunc(2 * dm(3, 0), XVEC, YVEC)
    non_herm = qutip.Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError):
        qfunc(non_herm, XVEC, YVEC)


def test_qfunc_invalid_coordinates_raise():
    with pytest.raises(TypeError):
        qfunc(dm(3, 0), 1.0, YVEC)
    with pytest.raises(TypeError):
        qfunc(dm(3, 0), XVEC, None)
    with pytest.raises(ValueError):
        qfunc(dm(3, 0), np.ones((2, 2)), YVEC)
    with pytest.raises(ValueError):
        qfunc(dm(3, 0), XVEC, np.ones((2, 2)))


def test_qfunc_check_state_and_coordinates_direct():
    state = dm(3, 0)
    assert _qfunc_check_state(state) is state
    x, y = _qfunc_check_coordinates([0, 1], [2, 3])
    assert x.dtype == np.float64 and y.dtype == np.float64
    assert x.shape == (2,) and y.shape == (2,)


def test_QFunc_memoryerror_when_state_too_large():
    with pytest.raises(MemoryError):
        QFunc(XVEC, YVEC, memory=1e-9)(dm(4, 0))


def test_QFunc_reuses_cache_across_sizes():
    small = qutip.basis(4, 1)
    large = qutip.basis(6, 2)
    qf = QFunc(XVEC[:5], YVEC[:5])
    a = qf(small)
    b = qf(large)
    assert a.shape == (5, 5)
    assert b.shape == (5, 5)
    assert np.allclose(qf(small), a, atol=1e-12)


def test_coherent_grid_matches_naive_coherent_states():
    xvec = np.linspace(-0.5, 0.5, 4)
    yvec = np.linspace(-0.5, 0.5, 3)
    g = np.sqrt(0.5)
    max_ns = 6
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    xs, ys = np.meshgrid(xvec, yvec)
    all_alphas = 0.5 * g * (xs + 1j * ys)
    naive = np.array([
        [
            qutip.coherent(max_ns, alpha, method="analytic").dag().full().ravel()
            for alpha in row
        ]
        for row in all_alphas
    ])
    assert np.allclose(naive, grid(max_ns), atol=1e-12)
    assert np.allclose(grid(max_ns)[:, :, :4], grid(0, 4), atol=1e-12)


def test_coherent_grid_stirling_and_factorial_agree_at_boundary():
    xvec = np.linspace(-0.4, 0.4, 3)
    yvec = np.linspace(-0.4, 0.4, 3)
    g = np.sqrt(0.5)
    full = _QFuncCoherentGrid(xvec, yvec, g)(0, 170)
    with_stirling = _QFuncCoherentGrid(xvec, yvec, g)(0, 200, cutoff=170)
    assert with_stirling.shape == (3, 3, 200)
    assert np.allclose(with_stirling[:, :, :170], full, atol=1e-12)
    assert np.all(np.isfinite(with_stirling[:, :, 170:]))


def test_qfunc_iterative_single_stirling_large_branch():
    xvec = np.linspace(-0.5, 0.5, 3)
    yvec = np.linspace(-0.5, 0.5, 3)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    vector = np.ones(10) / np.sqrt(10)
    small_cutoff = _qfunc_iterative_single(vector, grid, g, cutoff=4)
    assert small_cutoff.shape == (3, 3)
    assert np.all(np.isfinite(small_cutoff))
    assert np.all(small_cutoff >= 0)


# ---------------------------------------------------------------------------
# spin_q_function / spin_wigner / _rho_kq
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("j", [0.5, 1.0, 1.5])
def test_spin_q_function_maximally_mixed_is_constant(j):
    J = int(2 * j + 1)
    rho = qutip.qeye(J) / J
    theta = np.linspace(0.0, np.pi, 7)
    phi = np.linspace(0.0, 2 * np.pi, 6)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (phi.size, theta.size)
    T, P = np.meshgrid(theta, phi)
    assert np.allclose(THETA, T)
    assert np.allclose(PHI, P)
    assert np.ptp(Q.real) < 1e-10
    assert np.allclose(Q.real, 1.0 / J, atol=1e-10)


def test_spin_q_function_ket_matches_density_matrix():
    psi = qutip.basis(3, 1)
    theta = np.linspace(0.1, np.pi - 0.1, 6)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    a = spin_q_function(psi, theta, phi)[0]
    b = spin_q_function(qutip.ket2dm(psi), theta, phi)[0]
    assert np.allclose(a, b, atol=1e-10)


def test_spin_q_function_j0():
    rho = qutip.Qobj(np.array([[1.0]]))
    theta = np.array([0.0, 1.0])
    phi = np.array([0.0, 2.0])
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (2, 2)
    assert np.allclose(Q, 1.0)


@pytest.mark.parametrize("j", [0.5, 1.0, 1.5])
def test_spin_wigner_maximally_mixed_is_constant(j):
    J = int(2 * j + 1)
    rho = qutip.qeye(J) / J
    theta = np.linspace(0.0, np.pi, 7)
    phi = np.linspace(0.0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (phi.size, theta.size)
    assert np.ptp(W) < 1e-8
    assert np.all(np.isfinite(W))


def test_spin_wigner_j0_value():
    rho = qutip.Qobj(np.array([[1.0]]))
    theta = np.array([0.0, 1.0, 2.0])
    phi = np.array([0.0, 1.0])
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (2, 3)
    assert np.allclose(W, 1.0 / np.sqrt(4 * np.pi), atol=1e-12)
    T, P = np.meshgrid(theta, phi)
    assert np.allclose(THETA, T)
    assert np.allclose(PHI, P)


def test_spin_wigner_ket_matches_density_matrix():
    psi = qutip.basis(4, 2)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    a = spin_wigner(psi, theta, phi)[0]
    b = spin_wigner(qutip.ket2dm(psi), theta, phi)[0]
    assert np.allclose(a, b, atol=1e-10)


def test_rho_kq_maximally_mixed():
    j = 0.5
    rho = qutip.qeye(2) / 2
    assert np.isclose(_rho_kq(rho, j, 0, 0), 1 / np.sqrt(2))
    for k in (1, 2):
        for q in range(-k, k + 1):
            assert abs(_rho_kq(rho, j, k, q)) < 1e-12
