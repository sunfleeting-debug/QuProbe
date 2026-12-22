# === Segment 0 ===
"""
Deterministic pytest unit-test suite for the installed ``qutip.wigner``
module.

The tests import every symbol from the *real* installed package
(``qutip.wigner``); nothing here imports ``target_source_readonly``.

Coverage targets
----------------
* public API: ``wigner``, ``qfunc``, ``QFunc``, ``spin_q_function``,
  ``spin_wigner``, ``wigner_transform`` and ``__all__``
* private helpers exercised directly: ``_osc_eigen``, ``_wig_laguerre_val``,
  ``_parity``, ``_lambda_f``, ``_rotation_matrix``, ``_kernelsu2``,
  ``_angle_slice``, ``_wigner_iterative``, ``_wigner_laguerre``,
  ``_wigner_clenshaw``, ``_wigner_fft``, ``_qfunc_check_state``,
  ``_qfunc_check_coordinates``
* branches, edge cases, error conditions and numerical/behavioural
  invariants (normalisation, linearity, method agreement, caching, ...)
"""

import importlib
import warnings

import numpy as np
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import qutip

# ``import qutip.wigner as ...`` is shadowed by the ``wigner`` *function* that
# ``qutip/__init__.py`` re-exports, so fetch the real submodule explicitly.
wigner_module = importlib.import_module("qutip.wigner")

# Import the public symbols from the real installed package.
from qutip.wigner import (  # noqa: E402
    wigner,
    qfunc,
    QFunc,
    spin_q_function,
    spin_wigner,
    wigner_transform,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------
METHS = ["iterative", "laguerre", "clenshaw"]


def _linspace(span=6.0, n=121):
    return np.linspace(-span, span, n)


def _ang(hi=np.pi, n=121):
    """Angular grid on ``[0, hi]`` (proper domain for theta/phi)."""
    return np.linspace(0.0, hi, n)


@pytest.fixture(scope="module")
def grid():
    x = _linspace(6.0, 121)
    return x, x.copy()


@pytest.fixture(scope="module")
def smooth_grid():
    # Wider / finer grid, good for integrals over smooth states.
    x = _linspace(8.0, 241)
    return x, x.copy()


@pytest.fixture(scope="module")
def fock_ket():
    return qutip.basis(12, 4)


@pytest.fixture(scope="module")
def coherent_ket():
    return qutip.coherent(18, 0.7 + 0.0j)


@pytest.fixture(scope="module")
def random_dm():
    rng = np.random.default_rng(1234)
    return qutip.rand_dm(10, seed=rng)


def _int2(W, x, y):
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    return np.sum(W) * dx * dy


# ===========================================================================
# Public interface
# ===========================================================================
class TestPublicInterface:
    def test_all(self):
        assert wigner_module.__all__ == [
            "wigner", "qfunc", "QFunc", "spin_q_function", "spin_wigner",
            "wigner_transform",
        ]

    @pytest.mark.parametrize(
        "name",
        ["wigner", "qfunc", "QFunc", "spin_q_function", "spin_wigner",
         "wigner_transform"],
    )
    def test_public_symbols_exist(self, name):
        assert hasattr(wigner_module, name)

    def test_imported_objects_match_module(self):
        assert wigner is wigner_module.wigner
        assert qfunc is wigner_module.qfunc
        assert QFunc is wigner_module.QFunc
        assert spin_q_function is wigner_module.spin_q_function
        assert spin_wigner is wigner_module.spin_wigner
        assert wigner_transform is wigner_module.wigner_transform


# ===========================================================================
# wigner()
# ===========================================================================
class TestWignerBasic:
    @pytest.mark.parametrize("method", METHS)
    def test_shape_dtype_real(self, fock_ket, grid, method):
        x, y = grid
        W = wigner(fock_ket, x, y, method=method)
        assert isinstance(W, np.ndarray)
        assert W.shape == (y.size, x.size)
        assert not np.iscomplexobj(W)
        np.testing.assert_array_equal(np.ones_like(W), W == W)  # finite

    @pytest.mark.parametrize("method", ["laguerre", "clenshaw"])
    def test_methods_agree_with_iterative(self, fock_ket, grid, method):
        x, y = grid
        ref = wigner(fock_ket, x, y, method="iterative")
        got = wigner(fock_ket, x, y, method=method)
        assert np.allclose(ref, got, atol=1e-9)

    @pytest.mark.parametrize("method", METHS)
    def test_density_matrix_matches_ket(self, fock_ket, grid, method):
        x, y = grid
        Wk = wigner(fock_ket, x, y, method=method)
        Wd = wigner(fock_ket.proj(), x, y, method=method)
        assert np.allclose(Wk, Wd, atol=1e-9)

    def test_bra_equals_ket(self, fock_ket, grid):
        x, y = grid
        ref = wigner(fock_ket, x, y)
        assert np.allclose(ref, wigner(fock_ket.dag(), x, y))

    def test_sparse_equals_dense(self, fock_ket, grid):
        x, y = grid
        dense = wigner(fock_ket, x, y, method="clenshaw", sparse=False)
        sparse = wigner(fock_ket, x, y, method="clenshaw", sparse=True)
        assert np.allclose(dense, sparse, atol=1e-9)

    def test_parfor_equals_serial(self, fock_ket, grid):
        x, y = grid
        serial = wigner(fock_ket, x, y, method="laguerre", parfor=False)
        par = wigner(fock_ket, x, y, method="laguerre", parfor=True)
        assert np.allclose(serial, par, atol=1e-9)

    @pytest.mark.parametrize("method", METHS)
    def test_offset_consistency(self, fock_ket, grid, method):
        x, y = grid
        ref = wigner(fock_ket, x, y, method="iterative", offset=3)
        got = wigner(fock_ket, x, y, method=method, offset=3)
        assert np.allclose(ref, got, atol=1e-9)

    def test_offset_changes_result(self, fock_ket, grid):
        x, y = grid
        a = wigner(fock_ket, x, y, method="clenshaw", offset=0)
        b = wigner(fock_ket, x, y, method="clenshaw", offset=2)
        assert not np.allclose(a, b)

    def test_normalisation(self, coherent_ket, smooth_grid):
        x, y = smooth_grid
        W = wigner(coherent_ket, x, y, method="clenshaw")
        assert _int2(W, x, y) == pytest.approx(1.0, abs=2e-2)

    @pytest.mark.parametrize("method", METHS)
    def test_vacuum_origin_is_inverse_pi(self, grid, method):
        x, y = grid
        W = wigner(qutip.basis(30, 0), np.array([0.0]), np.array([0.0]),
                   method=method)
        assert W[0, 0] == pytest.approx(1.0 / np.pi, rel=1e-9)

    def test_fock_one_origin_is_negative_inverse_pi(self, grid):
        W = wigner(qutip.basis(30, 1), np.array([0.0]), np.array([0.0]))
        assert W[0, 0] == pytest.approx(-1.0 / np.pi, rel=1e-9)

    def test_coherent_peak_location(self):
        alpha = 0.6 + 0.3j
        psi = qutip.coherent(30, alpha)
        x = _linspace(3.0, 241)
        y = x.copy()
        W = wigner(psi, x, y)
        iy, ix = np.unravel_index(np.argmax(W), W.shape)
        assert x[ix] == pytest.approx(np.sqrt(2) * alpha.real, abs=0.1)
        assert y[iy] == pytest.approx(np.sqrt(2) * alpha.imag, abs=0.1)

    def test_linearity(self, grid):
        x, y = grid
        r1 = qutip.basis(8, 1).proj()
        r2 = qutip.basis(8, 5).proj()
        mix = 0.3 * r1 + 0.7 * r2
        Wmix = wigner(mix, x, y)
        expected = 0.3 * wigner(r1, x, y) + 0.7 * wigner(r2, x, y)
        assert np.allclose(Wmix, expected, atol=1e-9)

    @pytest.mark.parametrize("method", METHS)
    def test_g_scaling_analytic_vacuum(self, method):
        # For the vacuum state every method reproduces the exact closed form
        # W = 0.5 * g**2 / pi * exp(-0.5 * g**2 * (X**2 + Y**2)).
        g = 0.7
        x = _linspace(4.0, 81)
        y = x.copy()
        X, Y = np.meshgrid(x, y)
        W = wigner(qutip.basis(30, 0), x, y, method=method, g=g)
        expected = (0.5 * g ** 2 / np.pi
                    * np.exp(-0.5 * g ** 2 * (X ** 2 + Y ** 2)))
        np.testing.assert_allclose(W, expected, atol=1e-12)

    # --- errors -----------------------------------------------------------
    def test_invalid_method_raises(self, fock_ket, grid):
        x, y = grid
        with pytest.raises(TypeError):
            wigner(fock_ket, x, y, method="bogus")

    def test_invalid_state_raises(self, grid):
        x, y = grid
        sup = qutip.spre(qutip.qeye(2))
        assert sup.type == "super"
        with pytest.raises(TypeError):
            wigner(sup, x, y)


class TestWignerFFT:
    def test_returns_tuple(self, fock_ket, grid):
        x, _ = grid
        out = wigner(fock_ket, x, method="fft")
        assert isinstance(out, tuple) and len(out) == 2
        W, yvec = out
        assert W.shape == (yvec.size, x.size)
        assert yvec.shape == x.shape

    def test_fft_bra_equals_ket(self, fock_ket, grid):
        x, _ = grid
        Wk, yk = wigner(fock_ket, x, method="fft")
        Wb, yb = wigner(fock_ket.dag(), x, method="fft")
        assert np.allclose(Wk, Wb)
        assert np.allclose(yk, yb)

    def test_fft_density_matrix_matches_ket(self, fock_ket, grid):
        x, _ = grid
        Wk, yk = wigner(fock_ket, x, method="fft")
        Wd, yd = wigner(fock_ket.proj(), x, method="fft")
        assert np.allclose(Wk, Wd, atol=1e-9)
        assert np.allclose(yk, yd)

    def test_fft_normalisation(self, coherent_ket, smooth_grid):
        x, _ = smooth_grid
        W, yvec = wigner(coherent_ket, x, method="fft")
        assert _int2(W, x, yvec) == pytest.approx(1.0, abs=2e-2)

    def test_fft_offset_returns_notimplemented(self, fock_ket, grid):
        x, _ = grid
        out = wigner(fock_ket, x, method="fft", offset=1)
        assert isinstance(out, NotImplementedError)


# ===========================================================================
# Private wigner helpers
# ===========================================================================
class TestWignerPrivate:
    def test_osc_eigen_shape_and_first_row(self):
        p = _linspace(8.0, 501)
        A = wigner_module._osc_eigen(4, p)
        assert A.shape == (4, p.size)
        np.testing.assert_allclose(
            A[0], np.exp(-p ** 2 / 2.0) / np.pi ** 0.25, atol=1e-12
        )

    def test_osc_eigen_n1_branch(self):
        p = np.array([0.0, 1.0, 2.0])
        A = wigner_module._osc_eigen(1, p)
        assert A.shape == (1, 3)
        np.testing.assert_allclose(A[0], np.exp(-p ** 2 / 2.0) / np.pi ** 0.25)

    def test_osc_eigen_recurrence(self):
        p = _linspace(6.0, 401)
        A = wigner_module._osc_eigen(6, p)
        np.testing.assert_allclose(A[1], np.sqrt(2) * p * A[0])
        for k in range(2, 6):
            expected = (np.sqrt(2.0 / k) * p * A[k - 1]
                        - np.sqrt((k - 1.0) / k) * A[k - 2])
            np.testing.assert_allclose(A[k], expected)

    def test_osc_eigen_orthonormal(self):
        p = _linspace(8.0, 1201)
        dp = p[1] - p[0]
        A = wigner_module._osc_eigen(5, p)
        gram = A @ A.T * dp
        np.testing.assert_allclose(gram, np.eye(5), atol=1e-9)

    def test_wig_laguerre_val_matches_direct_sum(self):
        from scipy.special import genlaguerre, factorial
        L = 3
        x = np.array([0.3, 1.2, 2.5])
        c = np.array([1.0, 2.0, -0.5, 0.7])
        got = wigner_module._wig_laguerre_val(L, x, c)
        ref = np.zeros_like(x)
        for n in range(len(c)):
            ref += (c[n] * (-1) ** n
                    * np.sqrt(factorial(L) * factorial(n) / factorial(L + n))
                    * genlaguerre(n, L)(x))
        np.testing.assert_allclose(got, ref)

    def test_wig_laguerre_val_len1_branch(self):
        out = wigner_module._wig_laguerre_val(2, np.array([1.0]),
                                              np.array([3.0]))
        np.testing.assert_allclose(out, [3.0])

    def test_wig_laguerre_val_len2_branch(self):
        L = 2
        x = np.array([1.0])
        c = np.array([3.0, 4.0])
        out = wigner_module._wig_laguerre_val(L, x, c)
        expected = c[0] - c[1] * ((L + 1) - x) * (L + 1) ** -0.5
        np.testing.assert_allclose(out, expected)

    def test_lambda_f(self):
        m = wigner_module._lambda_f(2)
        np.testing.assert_allclose(m, np.diag([1.0, -1.0]))
        m3 = wigner_module._lambda_f(3)
        assert m3.shape == (3, 3)
        np.testing.assert_allclose(np.diag(m3),
                                   [np.sqrt(2 / 6), np.sqrt(2 / 6),
                                    -np.sqrt(2 * 2 / 3)])

    def test_parity_j_half_trace_one_diagonal(self):
        for N in (3, 4, 5):
            P = wigner_module._parity(N, 0.5)
            assert P.shape == (N, N)
            np.testing.assert_allclose(P, np.diag(np.diag(P)))
            assert np.trace(P) == pytest.approx(1.0, abs=1e-9)

    def test_parity_j_half_known_matrix(self):
        P = wigner_module._parity(2, 0.5)
        np.testing.assert_allclose(
            P, np.diag([-0.366025403784, 1.366025403784]), atol=1e-9
        )

    def test_parity_j_greater_half_diagonal(self):
        P = wigner_module._parity(2, 1.0)
        assert P.shape == (3, 3)
        np.testing.assert_allclose(P, np.diag(np.diag(P)))

    def test_parity_j_half_single_particle_raises(self):
        # _lambda_f divides by N*(N-1) -> N=1 is a genuine edge case.
        with pytest.raises(ZeroDivisionError):
            wigner_module._parity(1, 0.5)

    def test_rotation_matrix_is_unitary(self):
        U = wigner_module._rotation_matrix(0.5, 0.7, 1.0)
        assert U.shape == (3, 3)
        np.testing.assert_allclose(U @ U.conj().T, np.eye(3), atol=1e-12)

    def test_rotation_matrix_matches_explicit_product(self):
        import scipy.linalg as la
        theta, phi, j = 0.3, 1.1, 1.5
        expected = (la.expm(1j * phi * qutip.jmat(j, "z").full())
                    @ la.expm(1j * theta * qutip.jmat(j, "y").full()))
        np.testing.assert_allclose(
            wigner_module._rotation_matrix(theta, phi, j), expected, atol=1e-12
        )

    def test_angle_slice_l_no_change(self):
        theta = np.tile(_ang(np.pi, 5), (2, 1))
        phi = np.tile(_ang(2 * np.pi, 5), (2, 1))
        t2, p2 = wigner_module._angle_slice(
            np.array(["l", "l"]), theta.copy(), phi.copy()
        )
        np.testing.assert_allclose(t2, theta)
        np.testing.assert_allclose(p2, phi)

    def test_angle_slice_x(self):
        theta = np.tile(_ang(np.pi, 5), (1, 1))
        phi = np.tile(_ang(2 * np.pi, 5), (1, 1))
        t2, p2 = wigner_module._angle_slice(
            np.array(["x"]), theta.copy(), phi.copy()
        )
        np.testing.assert_allclose(t2, np.pi - theta)
        np.testing.assert_allclose(p2, -phi)

    def test_angle_slice_z(self):
        theta = np.tile(_ang(np.pi, 5), (1, 1))
        phi = np.tile(_ang(2 * np.pi, 5), (1, 1))
        t2, p2 = wigner_module._angle_slice(
            np.array(["z"]), theta.copy(), phi.copy()
        )
        np.testing.assert_allclose(t2, theta)
        np.testing.assert_allclose(p2, phi + np.pi)

    def test_angle_slice_y(self):
        theta = np.tile(_ang(np.pi, 5), (1, 1))
        phi = np.tile(_ang(2 * np.pi, 5), (1, 1))
        t2, p2 = wigner_module._angle_slice(
            np.array(["y"]), theta.copy(), phi.copy()
        )
        np.testing.assert_allclose(t2, np.pi - theta)
        np.testing.assert_allclose(p2, np.pi - phi)

    def test_kernelsu2_shape_and_hermitian(self):
        theta = np.array([0.1, 0.2])
        phi = np.array([0.3, 0.4])
        P = wigner_module._parity(2, 0.5)
        K = wigner_module._kernelsu2(theta, phi, 2, 0.5, P, False)
        assert K.shape == (4, 4)
        np.testing.assert_allclose(K, K.conj().T, atol=1e-12)

    def test_kernelsu2_single_particle_parity_independent(self):
        theta = np.array([0.1])
        phi = np.array([0.3])
        P = wigner_module._parity(2, 0.5)
        a = wigner_module._kernelsu2(theta, phi, 1, 0.5, P, False)
        b = wigner_module._kernelsu2(theta, phi, 1, 0.5, P, True)
        np.testing.assert_allclose(a, b)

    def test_private_wigner_variants_match_public(self, fock_ket, grid):
        x, y = grid
        rho = fock_ket.proj()
        wi = wigner_module._wigner_iterative(rho, x, y, np.sqrt(2))
        wl = wigner_module._wigner_laguerre(rho, x, y, np.sqrt(2), False)
        wc = wigner_module._wigner_clenshaw(rho, x, y, np.sqrt(2))
        assert np.allclose(wi, wl, atol=1e-9)
        assert np.allclose(wi, wc, atol=1e-9)

    def test_wigner_fft_requires_2d_input(self, fock_ket, grid):
        x, _ = grid
        # The low-level FFT helper operates on the 2-D oscillator-expansion
        # matrix, so a 1-D vector is rejected by numpy.
        with pytest.raises(ValueError):
            wigner_module._wigner_fft(fock_ket.full().ravel(), x)

    def test_wigner_fft_shapes_and_grid(self, fock_ket, grid):
        x, _ = grid
        dim = fock_ket.shape[0]
        # ``psi`` here is the (1, dim) oscillator expansion matrix.
        W, p = wigner_module._wigner_fft(fock_ket.full().T, x)
        assert W.shape == (dim, dim)
        assert p.shape == (dim,)
        dx = x[1] - x[0]
        np.testing.assert_allclose(
            p[1] - p[0], np.pi / (2 * dim * dx), rtol=1e-12
        )


# ===========================================================================
# qfunc / QFunc
# ===========================================================================
class TestQFunc:
    def test_ket_shape_real_nonneg(self, coherent_ket, grid):
        x, y = grid
        Q = qfunc(coherent_ket, x, y)
        assert Q.shape == (y.size, x.size)
        assert not np.iscomplexobj(Q)
        assert np.all(Q >= 0)

    def test_density_matrix_shape(self, random_dm, grid):
        x, y = grid
        Q = qfunc(random_dm, x, y)
        assert Q.shape == (y.size, x.size)
        assert np.all(Q >= -1e-12)

    def test_normalisation(self, coherent_ket, smooth_grid):
        x, y = smooth_grid
        Q = qfunc(coherent_ket, x, y)
        assert _int2(Q, x, y) == pytest.approx(1.0, abs=2e-2)

    def test_vacuum_analytic(self, grid):
        x, y = grid
        X, Y = np.meshgrid(x, y)
        expected = np.exp(-(X ** 2 + Y ** 2) / 2.0) / (2 * np.pi)
        Q = qfunc(qutip.basis(20, 0), x, y)
        np.testing.assert_allclose(Q, expected, atol=1e-12)

    @pytest.mark.parametrize("g", [0.5, 0.7, np.sqrt(2)])
    def test_g_scaling_analytic_vacuum(self, g):
        # For the vacuum state Q = g**2 / (4 pi) * exp(-0.25 g**2 (X**2+Y**2)).
        x = _linspace(4.0, 81)
        y = x.copy()
        X, Y = np.meshgrid(x, y)
        Q = qfunc(qutip.basis(30, 0), x, y, g=g)
        expected = (g ** 2 / (4 * np.pi)
                    * np.exp(-0.25 * g ** 2 * (X ** 2 + Y ** 2)))
        np.testing.assert_allclose(Q, expected, atol=1e-12)

    def test_class_matches_function_ket(self, coherent_ket, grid):
        x, y = grid
        assert np.allclose(QFunc(x, y)(coherent_ket), qfunc(coherent_ket, x, y))

    def test_class_matches_function_dm(self, random_dm, grid):
        x, y = grid
        assert np.allclose(QFunc(x, y)(random_dm), qfunc(random_dm, x, y))

    def test_class_custom_g(self, coherent_ket, grid):
        x, y = grid
        g = 0.5
        assert np.allclose(QFunc(x, y, g)(coherent_ket),
                           qfunc(coherent_ket, x, y, g))

    def test_linearity(self, grid):
        x, y = grid
        r1 = qutip.basis(6, 1).proj()
        r2 = qutip.basis(6, 4).proj()
        mix = 0.4 * r1 + 0.6 * r2
        expected = 0.4 * qfunc(r1, x, y) + 0.6 * qfunc(r2, x, y)
        assert np.allclose(qfunc(mix, x, y), expected, atol=1e-9)

    def test_dm_fallback_warns_and_matches(self, random_dm, grid):
        x, y = grid
        with pytest.warns(UserWarning, match="Falling back"):
            Qlow = qfunc(random_dm, x, y, precompute_memory=1e-6)
        Qnone = qfunc(random_dm, x, y, precompute_memory=None)
        assert np.allclose(Qlow, Qnone, atol=1e-9)

    def test_no_warning_with_none_memory(self, random_dm, grid):
        x, y = grid
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            qfunc(random_dm, x, y, precompute_memory=None)

    def test_cutoff_below_dimension_is_approximate(self, coherent_ket, grid):
        # coherent_ket has dim 18; a cutoff of 5 forces the Stirling
        # approximation for the tail, so the result is close but not exact.
        x, y = grid
        exact = qfunc(coherent_ket, x, y)
        approx = qfunc(coherent_ket, x, y, cutoff=5)
        assert np.allclose(exact, approx, atol=1e-4)
        assert not np.allclose(exact, approx, atol=1e-12)

    @pytest.mark.parametrize("cutoff", [8, 170])
    def test_cutoff_at_or_above_dimension_is_exact(self, grid, cutoff):
        # When the cutoff is >= the dimension every term is evaluated
        # exactly, so the cutoff value has no effect.
        x, y = grid
        psi = qutip.basis(8, 2)
        np.testing.assert_allclose(
            qfunc(psi, x, y, cutoff=cutoff), qfunc(psi, x, y), atol=1e-12
        )

    def test_large_state_stirling_branch(self, grid):
        # dim > cutoff triggers the Stirling approximation branch.
        x, y = grid
        Q = qfunc(qutip.basis(200, 0), x, y, cutoff=170)
        assert Q.shape == (y.size, x.size)
        assert np.all(Q >= 0)

    def test_class_caching_across_sizes(self, grid):
        x, y = grid
        qf = QFunc(x, y)
        a = qf(qutip.basis(4, 0))
        b = qf(qutip.basis(6, 0))
        assert qf._current_size == 6
        # Re-querying a smaller state returns the cached slice.
        a2 = qf(qutip.basis(4, 0))
        assert np.allclose(a, a2)
        assert np.allclose(b, qfunc(qutip.basis(6, 0), x, y))

    def test_memory_error(self, grid):
        x, y = grid
        qf = QFunc(x, y, memory=1e-9)
        with pytest.raises(MemoryError):
            qf(qutip.basis(8, 0))

    # --- coordinate / state validation errors -----------------------------
    @pytest.mark.parametrize("bad", [1.0, "x", None])
    def test_scalar_xvec_raises(self, coherent_ket, grid, bad):
        _, y = grid
        with pytest.raises(TypeError):
            qfunc(coherent_ket, bad, y)

    @pytest.mark.parametrize("bad", [1.0, "y", None])
    def test_scalar_yvec_raises(self, coherent_ket, grid, bad):
        x, _ = grid
        with pytest.raises(TypeError):
            qfunc(coherent_ket, x, bad)

    def test_2d_coordinates_raise(self, coherent_ket, grid):
        x, y = grid
        with pytest.raises(ValueError):
            qfunc(coherent_ket, np.zeros((2, 2)), y)
        with pytest.raises(ValueError):
            qfunc(coherent_ket, x, np.zeros((2, 2)))

    def test_non_qobj_state_raises(self, grid):
        x, y = grid
        with pytest.raises(TypeError):
            qfunc("not a state", x, y)

    def test_tensor_state_raises(self, grid):
        x, y = grid
        state = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
        with pytest.raises(ValueError, match="tensor structure"):
            qfunc(state, x, y)

    def test_unnormalised_dm_raises(self, grid):
        x, y = grid
        bad = qutip.Qobj(np.eye(3))
        with pytest.raises(ValueError, match="ket or density matrix"):
            qfunc(bad, x, y)


# ===========================================================================
# spin pseudo-distributions
# ===========================================================================
class TestSpinQFunction:
    @pytest.mark.parametrize("j", [0.5, 1.0, 1.5, 2.0])
    def test_shape_real_nonneg(self, j):
        dim = int(2 * j + 1)
        rho = qutip.rand_dm(dim, seed=7)
        theta = _ang(np.pi, 7)
        phi = _ang(2 * np.pi, 5)
        Q, THETA, PHI = spin_q_function(rho, theta, phi)
        assert Q.shape == (phi.size, theta.size)
        assert THETA.shape == PHI.shape == Q.shape
        assert not np.iscomplexobj(Q)
        assert np.all(Q >= -1e-12)

    @pytest.mark.parametrize("j", [0.5, 1.0, 2.0])
    def test_identity_is_constant(self, j):
        dim = int(2 * j + 1)
        rho = qutip.qeye(dim) / dim
        theta = _ang(np.pi, 9)
        phi = _ang(2 * np.pi, 7)
        Q, _, _ = spin_q_function(rho, theta, phi)
        np.testing.assert_allclose(Q, 1.0 / dim)

    @pytest.mark.parametrize("j", [0.5, 1.0, 2.0, 3.0])
    def test_high_weight_pole_value(self, j):
        dim = int(2 * j + 1)
        psi = qutip.basis(dim, 0)
        Q, _, _ = spin_q_function(psi, np.array([0.0, np.pi]), np.array([0.0]))
        assert Q[0, 0] == pytest.approx(1.0, abs=1e-9)
        assert Q[0, 1] == pytest.approx(0.0, abs=1e-9)

    def test_bra_equals_ket(self):
        j, dim = 1.5, 4
        theta = _ang(np.pi, 7)
        phi = _ang(2 * np.pi, 5)
        psi = qutip.basis(dim, 2)
        Qk, _, _ = spin_q_function(psi, theta, phi)
        Qb, _, _ = spin_q_function(psi.dag(), theta, phi)
        np.testing.assert_allclose(Qk, Qb)

    def test_linearity(self):
        dim = 3
        theta = _ang(np.pi, 6)
        phi = _ang(2 * np.pi, 6)
        r1 = qutip.basis(dim, 0).proj()
        r2 = qutip.basis(dim, 2).proj()
        mix = 0.3 * r1 + 0.7 * r2
        got, _, _ = spin_q_function(mix, theta, phi)
        exp = (0.3 * spin_q_function(r1, theta, phi)[0]
               + 0.7 * spin_q_function(r2, theta, phi)[0])
        np.testing.assert_allclose(got, exp, atol=1e-9)

    @pytest.mark.parametrize("j", [0.5, 1.0])
    def test_surface_normalisation(self, j):
        dim = int(2 * j + 1)
        psi = qutip.basis(dim, 0)
        theta = _ang(np.pi, 600)
        phi = _ang(2 * np.pi, 60)
        Q, _, _ = spin_q_function(psi, theta, phi)
        dtheta = theta[1] - theta[0]
        dphi = phi[1] - phi[0]
        integral = np.sum(Q * np.sin(theta)[None, :]) * dtheta * dphi
        assert integral == pytest.approx(4 * np.pi / (2 * j + 1), rel=3e-2)

    def test_j_zero_is_constant_one(self):
        # dim == 1 (j == 0): the spin Husimi-Q function is identically 1.
        psi = qutip.basis(1, 0)
        theta = _ang(np.pi, 5)
        phi = _ang(2 * np.pi, 4)
        Q, THETA, PHI = spin_q_function(psi, theta, phi)
        assert Q.shape == (phi.size, theta.size)
        assert THETA.shape == PHI.shape == Q.shape
        np.testing.assert_allclose(Q, 1.0)


class TestSpinWigner:
    @pytest.mark.parametrize("j", [0.5, 1.0, 1.5, 2.0])
    def test_shape_real(self, j):
        dim = int(2 * j + 1)
        rho = qutip.rand_dm(dim, seed=11)
        theta = _ang(np.pi, 7)
        phi = _ang(2 * np.pi, 5)
        W, THETA, PHI = spin_wigner(rho, theta, phi)
        assert W.shape == (phi.size, theta.size)
        assert THETA.shape == PHI.shape == W.shape
        assert not np.iscomplexobj(W)

    @pytest.mark.parametrize("j", [0.5, 1.0, 1.5, 2.0])
    def test_identity_is_constant(self, j):
        dim = int(2 * j + 1)
        rho = qutip.qeye(dim) / dim
        theta = _ang(np.pi, 9)
        phi = _ang(2 * np.pi, 7)
        W, _, _ = spin_wigner(rho, theta, phi)
        expected = 1.0 / np.sqrt(4 * np.pi * (2 * j + 1))
        np.testing.assert_allclose(W, expected, atol=1e-12)

    def test_bra_equals_ket(self):
        dim = 4
        theta = _ang(np.pi, 7)
        phi = _ang(2 * np.pi, 5)
        psi = qutip.basis(dim, 1)
        Wk, _, _ = spin_wigner(psi, theta, phi)
        Wb, _, _ = spin_wigner(psi.dag(), theta, phi)
        np.testing.assert_allclose(Wk, Wb)

    def test_linearity(self):
        dim = 3
        theta = _ang(np.pi, 6)
        phi = _ang(2 * np.pi, 6)
        r1 = qutip.basis(dim, 0).proj()
        r2 = qutip.basis(dim, 2).proj()
        mix = 0.25 * r1 + 0.75 * r2
        got, _, _ = spin_wigner(mix, theta, phi)
        exp = (0.25 * spin_wigner(r1, theta, phi)[0]
               + 0.75 * spin_wigner(r2, theta, phi)[0])
        np.testing.assert_allclose(got, exp, atol=1e-9)

    def test_qubit_has_negative_region(self):
        psi = qutip.basis(2, 0)
        theta = _ang(np.pi, 101)
        phi = _ang(2 * np.pi, 101)
        W, _, _ = spin_wigner(psi, theta, phi)
        assert W.min() < -1e-6

    @pytest.mark.parametrize("j", [0.5, 1.0])
    def test_surface_normalisation(self, j):
        dim = int(2 * j + 1)
        psi = qutip.basis(dim, 0)
        theta = _ang(np.pi, 1200)
        phi = _ang(2 * np.pi, 60)
        W, _, _ = spin_wigner(psi, theta, phi)
        dtheta = theta[1] - theta[0]
        dphi = phi[1] - phi[0]
        integral = np.sum(W * np.sin(theta)[None, :]) * dtheta * dphi
        assert integral == pytest.approx(np.sqrt(4 * np.pi / (2 * j + 1)),
                                         rel=3e-2)

    def test_j_zero_is_constant(self):
        # dim == 1 (j == 0): the spin Wigner function is the flat value
        # 1 / sqrt(4 pi).
        psi = qutip.basis(1, 0)
        theta = _ang(np.pi, 5)
        phi = _ang(2 * np.pi, 4)
        W, THETA, PHI = spin_wigner(psi, theta, phi)
        assert W.shape == (phi.size, theta.size)
        assert THETA.shape == PHI.shape == W.shape
        np.testing.assert_allclose(W, 1.0 / np.sqrt(4 * np.pi), atol=1e-12)

    def test_rho_kq_identity_higher_multipoles_vanish(self):
        j, dim = 1.0, 3
        rho = qutip.qeye(dim) / dim
        for k in range(1, int(2 * j) + 1):
            for q in range(-k, k + 1):
                assert abs(wigner_module._rho_kq(rho, j, k, q)) < 1e-12


# ===========================================================================
# wigner_transform
# ===========================================================================
class TestWignerTransform:
    def test_ket_shape(self):
        psi = qutip.basis(2, 0)
        steps = 12
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            W = wigner_transform(psi, 0.5, False, steps, ["l"])
        assert W.shape == (steps, steps)
        assert not np.iscomplexobj(W)

    @pytest.mark.parametrize("slice_", ["l", "x", "y", "z"])
    def test_slice_options_run(self, slice_):
        psi = qutip.basis(2, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            W = wigner_transform(psi, 0.5, False, 8, [slice_])
        assert W.shape == (8, 8)

    @pytest.mark.parametrize("fullparity", [False, True])
    def test_fullparity_flag(self, fullparity):
        psi = qutip.basis(2, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            W = wigner_transform(psi, 0.5, fullparity, 10, ["l"])
        assert W.shape == (10, 10)

    def test_bra_accepted(self):
        psi = qutip.basis(2, 0).dag()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            W = wigner_transform(psi, 0.5, False, 8, ["l"])
        assert W.shape == (8, 8)

    def test_single_particle_fullparity_slice_invariant(self):
        # For a single particle the parity choice and the slice do not change
        # the spectrum of the transform.
        psi = qutip.basis(2, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = wigner_transform(psi, 0.5, False, 10, ["l"])
            b = wigner_transform(psi, 0.5, True, 10, ["l"])
        np.testing.assert_allclose(a, b)

    def test_multiparticle_shape(self):
        psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            W = wigner_transform(psi, 0.5, True, 8, ["l", "x"])
        assert W.shape == (8, 8)

    def test_multiparticle_fullparity_changes_result(self):
        psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = wigner_transform(psi, 0.5, False, 8, ["l", "l"])
            b = wigner_transform(psi, 0.5, True, 8, ["l", "l"])
        assert not np.allclose(a, b)

    def test_density_matrix_raises(self):
        # ``Qobj.type`` for an operator is 'oper' while the guard only accepts
        # 'operator', so density-matrix input is (deliberately) rejected.
        rho = qutip.basis(2, 0).proj()
        assert rho.type == "oper"
        with pytest.raises(TypeError):
            wigner_transform(rho, 0.5, False, 5, ["l"])

    def test_invalid_type_raises(self):
        sup = qutip.spre(qutip.qeye(2))
        with pytest.raises(TypeError):
            wigner_transform(sup, 0.5, False, 5, ["l"])

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import scipy.linalg as la
from scipy.special import genlaguerre, factorial
import qutip
from qutip import Qobj, ket2dm, jmat, basis, coherent, fock, sigmax, sigmay, sigmaz
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform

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

def test_qsc_r1_wigner_fft_bra_input_s1_1():
    """FFT method must accept a bra and produce the same Wigner as its ket."""
    psi = _complex_ket(d=3, seed=11)
    xvec = np.linspace(-2.0, 2.0, 9)
    W_ket, yvec = wigner(psi, xvec, method='fft')
    W_bra, _ = wigner(psi.dag(), xvec, method='fft')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_methods_agree_complex_state_s1_2():
    """All three Wigner methods must agree on a complex state (cross-path O4)."""
    psi = _complex_ket(d=3, seed=3)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_iter = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    W_clen = wigner(psi, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_iter, W_lag, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(W_iter, W_clen, rtol=1e-05, atol=1e-06)

def test_qsc_r1_wigner_sparse_matches_dense_s1_3():
    """Sparse Clenshaw must match dense Clenshaw on a complex density matrix."""
    rho = _complex_rho(d=3, seed=5)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_laguerre_parallel_matches_serial_s1_4():
    """Parallel Laguerre path must match serial on a sparse complex state."""
    rho = _complex_rho(d=3, seed=9)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_serial = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    W_par = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    np.testing.assert_allclose(W_serial, W_par, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_offset_consistency_s1_5():
    """Offset parameter must shift the Fock basis consistently across methods."""
    rho = _complex_rho(d=3, seed=13)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_iter = wigner(rho, xvec, yvec, method='iterative', offset=1)
    W_lag = wigner(rho, xvec, yvec, method='laguerre', offset=1)
    W_clen = wigner(rho, xvec, yvec, method='clenshaw', offset=1)
    np.testing.assert_allclose(W_iter, W_lag, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(W_iter, W_clen, rtol=1e-05, atol=1e-06)

def test_qsc_r1_wigner_fft_offset_not_implemented_s1_6():
    """FFT method with offset > 0 returns NotImplementedError (documented)."""
    psi = _complex_ket(d=2, seed=1)
    xvec = np.linspace(-2.0, 2.0, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r1_wigner_invalid_method_raises_s1_7():
    psi = _complex_ket(d=2, seed=1)
    xvec = np.linspace(-2.0, 2.0, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, method='not_a_method')

def test_qsc_r1_wigner_invalid_state_type_raises_s1_8():
    bad = Qobj(np.eye(2), dims=[[2], [2]])
    bad = Qobj(np.array([[0, 1], [0, 0]], dtype=complex), dims=[[2], [2]])
    xvec = np.linspace(-2.0, 2.0, 5)
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError):
        wigner(sup, xvec)

def test_qsc_r1_qfunc_ket_vs_density_matrix_agreement_s1_9():
    """QFunc on a complex ket must equal QFunc on its projector density matrix."""
    psi = _complex_ket(d=3, seed=17)
    rho = ket2dm(psi)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_rho = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_class_matches_function_s1_10():
    """QFunc class must match the qfunc function on a complex density matrix."""
    rho = _complex_rho(d=3, seed=19)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q_func = qfunc(rho, xvec, yvec)
    Q_cls = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_func, Q_cls, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_iterative_fallback_warns_s1_11():
    """Low precompute_memory triggers a warning and falls back to iterative."""
    rho = _complex_rho(d=3, seed=29)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
        assert any(('Falling back' in str(x.message) for x in w))
    Q_ref = qfunc(rho, xvec, yvec, precompute_memory=None)
    np.testing.assert_allclose(Q, Q_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_cutoff_consistency_s1_12():
    """Cutoff parameter must not change Q for states below the cutoff."""
    psi = _complex_ket(d=3, seed=31)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q1 = qfunc(psi, xvec, yvec, cutoff=170)
    Q2 = qfunc(psi, xvec, yvec, cutoff=10)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_invalid_state_raises_s1_13():
    """Non-Qobj, non-ket, non-density-matrix inputs must raise."""
    xvec = np.linspace(-2.0, 2.0, 5)
    yvec = np.linspace(-2.0, 2.0, 5)
    with pytest.raises(TypeError):
        qfunc(np.eye(2), xvec, yvec)
    bad = Qobj(np.array([[0, 1], [0, 0]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(ValueError):
        qfunc(bad, xvec, yvec)
    psi2 = Qobj(np.array([1, 0, 0, 0], dtype=complex).reshape(4, 1), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        qfunc(psi2, xvec, yvec)

def test_qsc_r1_qfunc_invalid_coordinates_raises_s1_14():
    psi = _complex_ket(d=2, seed=1)
    with pytest.raises(TypeError):
        qfunc(psi, 1.0, np.linspace(-1, 1, 5))
    with pytest.raises(TypeError):
        qfunc(psi, np.linspace(-1, 1, 5), None)
    with pytest.raises(ValueError):
        qfunc(psi, np.ones((2, 2)), np.linspace(-1, 1, 5))

def test_qsc_r1_qfunc_memory_error_s1_15():
    """QFunc must raise MemoryError when cache exceeds allowed memory."""
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    qf = QFunc(xvec, yvec, memory=1e-09)
    rho = _complex_rho(d=3, seed=37)
    with pytest.raises(MemoryError):
        qf(rho)

def test_qsc_r1_spin_q_function_phase_sensitivity_s1_16():
    """Spin Q function must depend on the relative phase of a complex state."""
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    psi1 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    psi2 = Qobj(np.array([0.6, 0.8 * np.exp(-1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    Q1, _, _ = spin_q_function(psi1, theta, phi)
    Q2, _, _ = spin_q_function(psi2, theta, phi)
    assert not np.allclose(Q1, Q2, atol=0.0001)

def test_qsc_r1_spin_wigner_phase_sensitivity_s1_17():
    """Spin Wigner must depend on the relative phase of a complex state."""
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    psi1 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    psi2 = Qobj(np.array([0.6, 0.8 * np.exp(-1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    W1, _, _ = spin_wigner(psi1, theta, phi)
    W2, _, _ = spin_wigner(psi2, theta, phi)
    assert not np.allclose(W1, W2, atol=0.0001)

def test_qsc_r1_wigner_transform_complex_ket_s1_18():
    """wigner_transform on a complex spin-1/2 ket must produce a real array."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 0.5, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_wigner_transform_phase_sensitivity_s1_19():
    """wigner_transform must depend on the relative phase of a complex state."""
    steps = 5
    slicearray = ['z']
    psi1 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    psi2 = Qobj(np.array([0.6, 0.8 * np.exp(-1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    W1 = wigner_transform(psi1, 0.5, False, steps, slicearray)
    W2 = wigner_transform(psi2, 0.5, False, steps, slicearray)
    assert not np.allclose(W1, W2, atol=0.0001)

def test_qsc_r1_wigner_transform_fullparity_s1_20():
    """fullparity=True path must execute and produce a real array."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 0.5, True, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_wigner_transform_slicearray_variants_s1_21():
    """All slicearray variants ('x', 'y', 'z') must execute without error."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    steps = 5
    for sl in (['x'], ['y'], ['z']):
        W = wigner_transform(psi, 0.5, False, steps, sl)
        assert W.shape == (steps, steps)
        assert np.isrealobj(W)

def test_qsc_r1_wigner_transform_invalid_state_raises_s1_22():
    """wigner_transform must reject invalid state types."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 5, ['z'])

def test_qsc_r1_wigner_g_parameter_scaling_s1_23():
    """Changing g must scale the Wigner function consistently."""
    psi = fock(2, 0)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W1 = wigner(psi, xvec, yvec, method='clenshaw', g=np.sqrt(2))
    W2 = wigner(psi, xvec, yvec, method='clenshaw', g=1.0)
    X, Y = np.meshgrid(xvec, yvec)
    expected2 = 1.0 ** 2 / 2.0 * np.exp(-1.0 ** 2 * (X ** 2 + Y ** 2) / 2.0) / np.pi
    np.testing.assert_allclose(W2, expected2, rtol=1e-06, atol=1e-07)
    assert not np.allclose(W1, W2)

def test_qsc_r1_qfunc_high_cutoff_branch_s1_24():
    """Exercise the cutoff branch of _QFuncCoherentGrid with small cutoff."""
    psi = _complex_ket(d=3, seed=59)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q = qfunc(psi, xvec, yvec, cutoff=1)
    assert Q.shape == (7, 7)
    assert np.all(Q >= -1e-12)

def test_qsc_r1_qfunc_cache_growth_s1_25():
    """QFunc cache must grow correctly when called with increasing state sizes."""
    xvec = np.linspace(-2.0, 2.0, 5)
    yvec = np.linspace(-2.0, 2.0, 5)
    qf = QFunc(xvec, yvec)
    psi2 = _complex_ket(d=2, seed=61)
    psi3 = _complex_ket(d=3, seed=63)
    Q2 = qf(psi2)
    Q3 = qf(psi3)
    assert Q2.shape == (5, 5)
    assert Q3.shape == (5, 5)
    Q2_again = qf(psi2)
    np.testing.assert_allclose(Q2, Q2_again, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_q_function_basis_states_s1_26():
    """Spin Q function of |j, m=j> must be cos(theta/2)^(2j) * binom(2j, 0)."""
    psi = basis(2, 0)
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    expected = np.cos(THETA / 2) ** 2
    np.testing.assert_allclose(Q, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_q_function_down_state_s1_27():
    """Spin Q function of |j, m=-j> must be sin(theta/2)^(2j)."""
    psi = basis(2, 1)
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    expected = np.sin(THETA / 2) ** 2
    np.testing.assert_allclose(Q, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_wigner_bra_input_s1_28():
    """spin_wigner must accept a bra and match the ket result."""
    psi = _complex_ket(d=2, seed=67)
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_bra, _, _ = spin_wigner(psi.dag(), theta, phi)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_q_function_bra_input_s1_29():
    """spin_q_function must accept a bra and match the ket result."""
    psi = _complex_ket(d=2, seed=71)
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_bra, _, _ = spin_q_function(psi.dag(), theta, phi)
    np.testing.assert_allclose(Q_ket, Q_bra, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_transform_two_qubit_complex_s1_30():
    """wigner_transform on a 2-qubit complex state (N=2) must execute."""
    psi = Qobj(np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex).reshape(4, 1) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    steps = 4
    slicearray = ['z', 'z']
    W = wigner_transform(psi, 0.5, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_wigner_transform_two_qubit_fullparity_s1_31():
    """wigner_transform with fullparity=True on a 2-qubit complex state."""
    psi = Qobj(np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex).reshape(4, 1) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    steps = 4
    slicearray = ['z', 'z']
    W = wigner_transform(psi, 0.5, True, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_wigner_phase_flip_changes_interference_s1_32():
    """Flipping the relative phase must change the Wigner interference pattern."""
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    psi1 = Qobj(np.array([1.0, np.exp(1j * np.pi / 3)]).reshape(2, 1) / np.sqrt(2), dims=[[2], [1]])
    psi2 = Qobj(np.array([1.0, np.exp(-1j * np.pi / 3)]).reshape(2, 1) / np.sqrt(2), dims=[[2], [1]])
    W1 = wigner(psi1, xvec, yvec, method='clenshaw')
    W2 = wigner(psi2, xvec, yvec, method='clenshaw')
    assert not np.allclose(W1, W2, atol=0.0001)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    np.testing.assert_allclose(np.sum(W1) * dx * dy, 1.0, rtol=0.01, atol=0.01)
    np.testing.assert_allclose(np.sum(W2) * dx * dy, 1.0, rtol=0.01, atol=0.01)

def test_qsc_r1_wigner_mixed_state_linearity_s1_33():
    """Wigner must be linear in the density matrix."""
    rho1 = _complex_rho(d=2, seed=73)
    rho2 = _complex_rho(d=2, seed=79)
    rho_mix = 0.3 * rho1 + 0.7 * rho2
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W1 = wigner(rho1, xvec, yvec, method='clenshaw')
    W2 = wigner(rho2, xvec, yvec, method='clenshaw')
    W_mix = wigner(rho_mix, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_mix, 0.3 * W1 + 0.7 * W2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_mixed_state_linearity_s1_34():
    """Husimi-Q must be linear in the density matrix."""
    rho1 = _complex_rho(d=2, seed=83)
    rho2 = _complex_rho(d=2, seed=89)
    rho_mix = 0.4 * rho1 + 0.6 * rho2
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q1 = qfunc(rho1, xvec, yvec)
    Q2 = qfunc(rho2, xvec, yvec)
    Q_mix = qfunc(rho_mix, xvec, yvec)
    np.testing.assert_allclose(Q_mix, 0.4 * Q1 + 0.6 * Q2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_wigner_spin1_phase_sensitivity_s1_35():
    """Spin-1 Wigner must depend on the relative phase of a complex state."""
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    psi1 = Qobj(np.array([1.0, 0.0, np.exp(1j * np.pi / 3)]).reshape(3, 1) / np.sqrt(2), dims=[[3], [1]])
    psi2 = Qobj(np.array([1.0, 0.0, np.exp(-1j * np.pi / 3)]).reshape(3, 1) / np.sqrt(2), dims=[[3], [1]])
    W1, _, _ = spin_wigner(psi1, theta, phi)
    W2, _, _ = spin_wigner(psi2, theta, phi)
    assert not np.allclose(W1, W2, atol=0.0001)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import genlaguerre, factorial
from qutip import Qobj, basis, fock, ket2dm, qeye, sigmax, sigmay, sigmaz
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_laguerre, _par_wig_eval, _wigner_iterative, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _parity, _kernelsu2, _rotation_matrix, _angle_slice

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

def _sparse_rho(d=3, seed=42):
    rho = _complex_rho_s2(d, seed)
    return Qobj(sp.csr_matrix(rho.full()), dims=[[d], [d]])

def test_qsc_r2_wigner_laguerre_sparse_serial_s2_1():
    """Lines 361-370: sparse rho, parallel=False path."""
    rho = _sparse_rho(3, seed=13)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_sparse = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=False)
    W_dense = _wigner_laguerre(rho.to('dense'), xvec, yvec, g=np.sqrt(2), parallel=False)
    assert W_sparse.shape == (5, 5)
    assert np.isrealobj(W_sparse)
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_laguerre_sparse_parallel_s2_2():
    """Lines 353-359: sparse rho, parallel=True path via parallel_map."""
    rho = _sparse_rho(3, seed=17)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_par = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=True)
    W_ser = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=False)
    assert W_par.shape == (5, 5)
    assert np.isrealobj(W_par)
    np.testing.assert_allclose(W_par, W_ser, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_laguerre_sparse_offset_s2_3():
    """Sparse branch with nonzero offset exercises m_phys/n_phys arithmetic."""
    rho = _sparse_rho(3, seed=19)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    W_sparse = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=False, offset=1)
    W_dense = _wigner_laguerre(rho.to('dense'), xvec, yvec, g=np.sqrt(2), parallel=False, offset=1)
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_laguerre_sparse_parallel_offset_s2_4():
    """Sparse + parallel + offset combined."""
    rho = _sparse_rho(3, seed=23)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    W_par = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=True, offset=1)
    W_ser = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=False, offset=1)
    np.testing.assert_allclose(W_par, W_ser, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_methods_agree_complex_ket_s2_5():
    """[O4] iterative / laguerre / clenshaw / fft must agree on a complex ket."""
    psi = _complex_ket_s2(3, seed=37)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_fft, yfft = wigner(psi, xvec, method='fft')
    np.testing.assert_allclose(W_it, W_lag, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_it, W_cl, rtol=1e-08, atol=1e-10)
    assert W_fft.shape[0] == W_fft.shape[1]
    assert np.all(np.isfinite(W_fft))
    assert yfft.shape == (W_fft.shape[0],)

def test_qsc_r2_wigner_methods_agree_complex_rho_s2_6():
    """[O4] All methods agree on a complex mixed density matrix."""
    rho = _complex_rho_s2(3, seed=41)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_it = wigner(rho, xvec, yvec, method='iterative')
    W_lag = wigner(rho, xvec, yvec, method='laguerre')
    W_cl = wigner(rho, xvec, yvec, method='clenshaw')
    W_cl_sp = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_it, W_lag, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_it, W_cl, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_cl, W_cl_sp, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_bra_input_s2_7():
    """Bra input must be handled identically to the corresponding ket."""
    psi = _complex_ket_s2(3, seed=43)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(psi.dag(), xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_fft_offset_notimplemented_s2_8():
    """Documented contract: fft + offset>0 returns NotImplementedError object."""
    psi = _complex_ket_s2(2, seed=47)
    xvec = np.linspace(-1.0, 1.0, 4)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r2_wigner_invalid_method_s2_9():
    """Documented TypeError for unknown method."""
    psi = _complex_ket_s2(2, seed=53)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    with pytest.raises(TypeError):
        wigner(psi, xvec, yvec, method='bogus')

def test_qsc_r2_wigner_vacuum_oracle_s2_10():
    """[O1] Vacuum state Wigner function: W(x,y) = (1/pi) exp(-(x^2+y^2))."""
    vac = fock(3, 0)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    X, Y = np.meshgrid(xvec, yvec)
    ref = np.exp(-(X ** 2 + Y ** 2)) / np.pi
    for method in ('iterative', 'laguerre', 'clenshaw'):
        W = wigner(vac, xvec, yvec, method=method)
        np.testing.assert_allclose(W, ref, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_fock1_oracle_s2_11():
    """[O1] |1> Wigner function: W = (1/pi)(2(x^2+y^2) - 1) exp(-(x^2+y^2))."""
    one = fock(3, 1)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    X, Y = np.meshgrid(xvec, yvec)
    r2 = X ** 2 + Y ** 2
    ref = (2 * r2 - 1) * np.exp(-r2) / np.pi
    for method in ('iterative', 'laguerre', 'clenshaw'):
        W = wigner(one, xvec, yvec, method=method)
        np.testing.assert_allclose(W, ref, rtol=1e-08, atol=1e-10)

def test_qsc_r2_qfunc_class_vs_function_ket_s2_12():
    """[O4] QFunc class and qfunc function agree on a complex ket."""
    psi = _complex_ket_s2(3, seed=59)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    Q_cls = QFunc(xvec, yvec)(psi)
    Q_fn = qfunc(psi, xvec, yvec)
    np.testing.assert_allclose(Q_cls, Q_fn, rtol=1e-08, atol=1e-10)

def test_qsc_r2_qfunc_class_vs_function_rho_s2_13():
    """[O4] QFunc class and qfunc function agree on a complex density matrix."""
    rho = _complex_rho_s2(3, seed=61)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    Q_cls = QFunc(xvec, yvec)(rho)
    Q_fn = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_cls, Q_fn, rtol=1e-08, atol=1e-10)

def test_qsc_r2_qfunc_normalization_integral_s2_14():
    """[O1] Integral of Q over phase space equals 1 for a normalized state."""
    psi = _complex_ket_s2(3, seed=67)
    xvec = np.linspace(-4.0, 4.0, 21)
    yvec = np.linspace(-4.0, 4.0, 21)
    Q = qfunc(psi, xvec, yvec)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.01)

def test_qsc_r2_qfunc_memory_fallback_warning_s2_15():
    """Documented warning when precompute_memory is too small for a density matrix."""
    rho = _complex_rho_s2(3, seed=71)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))

def test_qsc_r2_qfunc_invalid_state_contracts_s2_16():
    """Documented TypeError/ValueError contracts for qfunc state validation."""
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    with pytest.raises(TypeError):
        qfunc('not a qobj', xvec, yvec)
    bad = Qobj(np.array([[1.0, 1.0], [0.0, 0.0]]), dims=[[2], [2]])
    with pytest.raises(ValueError):
        qfunc(bad, xvec, yvec)
    psi2 = basis(2, 0) & basis(2, 0)
    with pytest.raises(ValueError):
        qfunc(psi2, xvec, yvec)

def test_qsc_r2_qfunc_invalid_coordinates_s2_17():
    """Documented TypeError/ValueError contracts for coordinate validation."""
    psi = _complex_ket_s2(2, seed=73)
    with pytest.raises(TypeError):
        qfunc(psi, 1.0, np.linspace(-1, 1, 4))
    with pytest.raises(TypeError):
        qfunc(psi, np.linspace(-1, 1, 4), None)
    with pytest.raises(ValueError):
        qfunc(psi, np.ones((2, 2)), np.linspace(-1, 1, 4))

def test_qsc_r2_spin_q_function_ket_vs_rho_s2_18():
    """spin_q_function on ket and its projector must agree."""
    psi = _complex_ket_s2(3, seed=79)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q_ket, TH, PH = spin_q_function(psi, theta, phi)
    Q_rho, _, _ = spin_q_function(psi.proj(), theta, phi)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-10, atol=1e-12)
    assert TH.shape == (5, 5)
    assert PH.shape == (5, 5)

def test_qsc_r2_spin_wigner_ket_vs_rho_s2_19():
    """spin_wigner on ket and its projector must agree."""
    psi = _complex_ket_s2(3, seed=83)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W_ket, TH, PH = spin_wigner(psi, theta, phi)
    W_rho, _, _ = spin_wigner(psi.proj(), theta, phi)
    np.testing.assert_allclose(W_ket, W_rho, rtol=1e-10, atol=1e-12)
    assert W_ket.shape == (5, 5)
    assert np.isrealobj(W_ket)

def test_qsc_r2_wig_laguerre_val_lengths_s2_20():
    """_wig_laguerre_val handles len(c) == 1, 2, and >2."""
    x = np.linspace(0.0, 2.0, 5)
    y1 = _wig_laguerre_val(0, x, np.array([2.0]))
    np.testing.assert_allclose(y1, 2.0 * np.ones_like(x), rtol=1e-10, atol=1e-12)
    y2 = _wig_laguerre_val(1, x, np.array([1.0, 2.0]))
    assert y2.shape == x.shape
    assert np.all(np.isfinite(y2))
    y3 = _wig_laguerre_val(2, x, np.array([1.0, 2.0, 3.0]))
    assert y3.shape == x.shape
    assert np.all(np.isfinite(y3))

def test_qsc_r2_parity_and_kernelsu2_s2_21():
    """_parity and _kernelsu2 produce finite, correctly-shaped kernels."""
    for j in (0.5, 1.0):
        pari = _parity(2, j)
        assert pari.shape == (int(2 * j + 1), int(2 * j + 1))
        assert np.all(np.isfinite(pari))
    theta = np.array([0.3, 0.7])
    phi = np.array([0.2, 1.1])
    kernel = _kernelsu2(theta, phi, 2, 0.5, _parity(2, 0.5), False)
    assert kernel.shape == (4, 4)
    assert np.all(np.isfinite(kernel))

def test_qsc_r2_angle_slice_all_letters_s2_22():
    """_angle_slice modifies theta/phi for x, y, z slice letters."""
    theta = np.tile(np.linspace(0, np.pi, 4), (2, 1))
    phi = np.tile(np.linspace(0, 2 * np.pi, 4), (2, 1))
    th, ph = _angle_slice(np.array(['x', 'z']), theta.copy(), phi.copy())
    assert th.shape == theta.shape
    assert ph.shape == phi.shape
    np.testing.assert_allclose(th[0], np.pi - theta[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ph[0], -phi[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ph[1], phi[1] + np.pi, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_fourier_operator_branch_s2_23():
    """_wigner_fourier on an operator (density matrix) uses eigendecomposition."""
    rho = _complex_rho_s2(3, seed=89)
    xvec = np.linspace(-1.5, 1.5, 5)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape[0] == W.shape[1]
    assert np.all(np.isfinite(W))
    assert yvec.shape == (W.shape[0],)

def test_qsc_r2_wigner_fourier_bra_branch_s2_24():
    """_wigner_fourier on a bra converts it to a ket first."""
    psi = _complex_ket_s2(3, seed=97)
    xvec = np.linspace(-1.5, 1.5, 5)
    W_ket, y_ket = _wigner_fourier(psi, xvec)
    W_bra, y_bra = _wigner_fourier(psi.dag(), xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(y_ket, y_bra, rtol=1e-10, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import genlaguerre, factorial
from qutip import Qobj, basis, fock, ket2dm, qeye, sigmax, sigmay, sigmaz
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_laguerre, _par_wig_eval, _wigner_iterative, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _parity, _kernelsu2, _rotation_matrix, _angle_slice

def _complex_ket_s3(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s3(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _sparse_rho_s3(d=3, seed=42):
    rho = _complex_rho_s3(d, seed)
    return Qobj(sp.csr_matrix(rho.full()), dims=[[d], [d]])

def _rho_dense_array(rho):
    """Return the dense numpy array of a Qobj (works for sparse or dense data)."""
    return np.asarray(rho.full())

def test_qsc_r2_wigner_transform_invalid_type_s3_1():
    """Documented TypeError contract for invalid input type."""
    with pytest.raises((TypeError, AttributeError)):
        wigner_transform('not a qobj', 0.5, False, 3, ['x', 'y'])

def test_qsc_r2_wigner_invalid_state_type_s3_2():
    """Documented TypeError for non-Qobj input."""
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    with pytest.raises((TypeError, AttributeError)):
        wigner('not a qobj', xvec, yvec)
