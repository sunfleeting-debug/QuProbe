"""Deterministic pytest suite for the installed ``qutip.solver.steadystate`` module.

The module is imported through ``importlib`` because ``qutip.solver.steadystate``
resolves to the *function* of the same name exported by ``qutip.solver`` (the
submodule attribute is shadowed).  We never import from ``target_source_readonly``.
"""
import importlib
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import qutip as qt
from qutip import (
    Qobj,
    liouvillian,
    lindblad_dissipator,
    operator_to_vector,
    qeye_like,
    qzero_like,
    vector_to_operator,
)
import qutip.core.data as _data

ss = importlib.import_module("qutip.solver.steadystate")

PURE = np.array([[0.0, 0.0], [0.0, 1.0]])


# --------------------------------------------------------------------------- #
# helpers / fixtures
# --------------------------------------------------------------------------- #
def assert_valid_dm(rho, atol=1e-8):
    """Strong structural + physical invariants of a steady-state density matrix."""
    assert isinstance(rho, Qobj)
    assert rho.type == "oper"
    assert rho.shape == (rho.shape[0], rho.shape[0])
    assert abs(complex(rho.tr()) - 1.0) < 1e-7
    assert rho.isherm
    ev = np.linalg.eigvalsh(rho.full())
    assert ev.min() > -atol
    assert abs(ev.sum() - 1.0) < 1e-7


def assert_steady_of(rho, L, atol=1e-7):
    """``L @ vec(rho) == 0`` for the supplied Liouvillian."""
    vec = operator_to_vector(rho)
    residual = L @ vec
    assert np.max(np.abs(residual.full())) < atol


@pytest.fixture
def two_level():
    H = Qobj([[0.0, 0.0], [0.0, 1.0]])
    c_ops = [qt.sigmam()]
    return H, c_ops


@pytest.fixture
def two_level_L(two_level):
    H, c_ops = two_level
    return liouvillian(H, c_ops)


def thermal_ops(N, nbar=0.3, gamma=1.0):
    a = qt.destroy(N)
    return [np.sqrt(gamma * (nbar + 1)) * a, np.sqrt(gamma * nbar) * a.dag()]


# --------------------------------------------------------------------------- #
# module surface
# --------------------------------------------------------------------------- #
def test_all_exports_public_names():
    assert set(ss.__all__) == {
        "steadystate",
        "steadystate_fourier",
        "steadystate_floquet",
        "pseudo_inverse",
    }
    for name in ss.__all__:
        assert callable(getattr(ss, name))


def test_public_functions_are_callable_and_documented():
    for name in ss.__all__:
        fn = getattr(ss, name)
        assert fn.__doc__ is not None
        assert fn.__doc__.strip()


# --------------------------------------------------------------------------- #
# steadystate: input validation / dispatch
# --------------------------------------------------------------------------- #
def test_steadystate_requires_dissipation(two_level):
    H, _ = two_level
    with pytest.raises(TypeError, match="non-dissipative"):
        ss.steadystate(H)


def test_steadystate_accepts_hamiltonian_with_collapse_ops(two_level):
    H, c_ops = two_level
    rho = ss.steadystate(H, c_ops)
    assert_valid_dm(rho)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-8)


def test_steadystate_accepts_liouvillian_input(two_level_L):
    rho = ss.steadystate(two_level_L)
    assert_valid_dm(rho)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-8)


def test_hamiltonian_and_liouvillian_inputs_agree(two_level, two_level_L):
    H, c_ops = two_level
    r1 = ss.steadystate(H, c_ops)
    r2 = ss.steadystate(two_level_L)
    assert (r1 - r2).norm() < 1e-9


def test_super_input_with_cops_equals_explicit_dissipator(two_level):
    H, c_ops = two_level
    L = liouvillian(H, [])
    op = c_ops[0]
    r_implicit = ss.steadystate(L, [op])
    r_explicit = ss.steadystate(L + lindblad_dissipator(op))
    assert (r_implicit - r_explicit).norm() < 1e-9
    assert_valid_dm(r_implicit)


def test_invalid_method_raises_valueerror(two_level):
    H, c_ops = two_level
    with pytest.raises(ValueError, match="not supported"):
        ss.steadystate(H, c_ops, method="does-not-exist")


def test_method_underscore_split_selects_solver(two_level):
    H, c_ops = two_level
    r_dense = ss.steadystate(H, c_ops, method="direct-solve")
    r_sparse = ss.steadystate(H, c_ops, method="direct-spsolve")
    assert_valid_dm(r_dense)
    assert_valid_dm(r_sparse)
    np.testing.assert_allclose(r_dense.full(), PURE, atol=1e-8)
    np.testing.assert_allclose(r_sparse.full(), PURE, atol=1e-8)


def test_iterative_method_alias_of_direct(two_level):
    H, c_ops = two_level
    rho = ss.steadystate(H, c_ops, method="iterative")
    assert_valid_dm(rho)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-8)


@pytest.mark.parametrize("method", ["direct", "eigen", "svd", "power", "propagator"])
def test_all_methods_agree(method, two_level):
    H, c_ops = two_level
    np.random.seed(1234)
    rho = ss.steadystate(H, c_ops, method=method)
    assert_valid_dm(rho, atol=1e-6)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-5)


def test_sparse_flag_true_and_false(two_level):
    H, c_ops = two_level
    for sparse in (True, False):
        rho = ss.steadystate(H, c_ops, sparse=sparse)
        assert_valid_dm(rho)
        np.testing.assert_allclose(rho.full(), PURE, atol=1e-8)


def test_return_info_deprecation_warning(two_level):
    H, c_ops = two_level
    with pytest.warns(DeprecationWarning, match="return_info"):
        ss.steadystate(H, c_ops, return_info=True)


def test_mtol_maps_to_power_tol(two_level):
    H, c_ops = two_level
    rho = ss.steadystate(H, c_ops, method="power", mtol=1e-8)
    assert_valid_dm(rho, atol=1e-6)


def test_weight_kwarg_is_accepted(two_level):
    H, c_ops = two_level
    rho = ss.steadystate(H, c_ops, weight=1.234)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-8)


def test_thermal_oscillator_matches_analytic():
    nbar = 0.25
    N = 6
    rho = ss.steadystate(qt.qzero(N), thermal_ops(N, nbar))
    diag = np.real(np.diag(rho.full()))
    analytic = np.array([(nbar / (1 + nbar)) ** k / (1 + nbar) for k in range(N)])
    np.testing.assert_allclose(diag, analytic, atol=5e-3)


def test_steady_state_annihilates_liouvillian():
    N = 4
    H = 0.3 * (qt.destroy(N) + qt.destroy(N).dag())
    L = liouvillian(H, thermal_ops(N))
    rho = ss.steadystate(L)
    assert_valid_dm(rho)
    assert_steady_of(rho, L, atol=1e-7)


def test_dims_preserved(two_level):
    H, c_ops = two_level
    rho = ss.steadystate(H, c_ops)
    assert rho.dims == [[2], [2]]


# --------------------------------------------------------------------------- #
# steadystate: failure modes
# --------------------------------------------------------------------------- #
def test_power_method_convergence_failure(two_level):
    H, c_ops = two_level
    with pytest.raises(Exception, match="Failed to find steady state"):
        ss.steadystate(H, c_ops, method="power", power_maxiter=1)


def test_propagator_max_iter_zero_raises(two_level):
    H, c_ops = two_level
    with pytest.raises(RuntimeError, match="Did not converge"):
        ss.steadystate(H, c_ops, method="propagator", propagator_max_iter=0)


def test_propagator_convergence_failure_raises(two_level):
    H, c_ops = two_level
    with pytest.raises(RuntimeError, match="Did not converge"):
        ss.steadystate(
            H, c_ops, method="propagator", propagator_max_iter=1, propagator_T=10
        )


def test_propagator_accepts_initial_rho(two_level):
    H, c_ops = two_level
    rho0 = qt.ket2dm(qt.basis(2, 0))
    rho = ss.steadystate(H, c_ops, method="propagator", rho=rho0, propagator_max_iter=50)
    assert_valid_dm(rho, atol=1e-6)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-4)


# --------------------------------------------------------------------------- #
# permutation / sparsity helpers
# --------------------------------------------------------------------------- #
def test_use_rcm_wbm_warn_on_dense(two_level):
    H, c_ops = two_level
    with pytest.warns(RuntimeWarning, match="Only CSR matrices can be permuted"):
        ss.steadystate(H, c_ops, use_rcm=True)
    with pytest.warns(RuntimeWarning, match="Only CSR matrices can be permuted"):
        ss.steadystate(H, c_ops, use_wbm=True)


def test_use_rcm_wbm_on_csr_system():
    N = 4
    rho = ss.steadystate(qt.qzero(N), [qt.destroy(N)], use_rcm=True, use_wbm=True)
    assert_valid_dm(rho, atol=1e-7)
    np.testing.assert_allclose(
        np.real(np.diag(rho.full())), [1.0, 0, 0, 0], atol=1e-6
    )


def test_permute_wbm_preserves_shapes():
    L = liouvillian(qt.qzero(3), [qt.destroy(3)]).to("csr").data
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp = ss._permute_wbm(L.copy(), b.copy())
    assert Lp.shape == L.shape
    assert bp.shape == b.shape


def test_permute_rcm_and_reverse_roundtrip():
    L = liouvillian(qt.qzero(3), [qt.destroy(3)]).to("csr").data
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp, perm = ss._permute_rcm(L.copy(), b.copy())
    assert Lp.shape == L.shape
    assert bp.shape == b.shape
    assert perm.shape == (L.shape[0],)
    rev = ss._reverse_rcm(bp.copy(), perm)
    assert rev.shape == b.shape
    np.testing.assert_allclose(rev.to_array().ravel(), b.to_array().ravel())


def test_compute_precond_consumes_spilu_keys():
    dense = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
    L = _data.CSR(sp.csr_matrix(dense))
    args = {"drop_tol": 1e-4, "fill_factor": 10.0, "unused": 5}
    P = ss._compute_precond(L, args)
    assert isinstance(P, sp.linalg.LinearOperator)
    assert P.shape == L.shape
    assert "drop_tol" not in args and "fill_factor" not in args
    assert args["unused"] == 5


# --------------------------------------------------------------------------- #
# private steadystate implementations
# --------------------------------------------------------------------------- #
def test_steadystate_direct_explicit_weight(two_level_L):
    rho = ss._steadystate_direct(two_level_L, 1.0)
    assert_valid_dm(rho)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-8)


def test_steadystate_direct_zero_weight_autocomputes(two_level_L):
    rho = ss._steadystate_direct(two_level_L, 0)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-8)


def test_steadystate_direct_from_dia_data():
    H = 0.1 * (qt.destroy(4) + qt.destroy(4).dag())
    L = liouvillian(H, thermal_ops(4)).to("dia")
    rho = ss._steadystate_direct(L, 0)
    assert_valid_dm(rho)


@pytest.mark.parametrize("sparse", [True, False])
def test_steadystate_eigen_sparse_flag(sparse, two_level_L):
    rho = ss._steadystate_eigen(two_level_L.copy(), sparse=sparse)
    assert_valid_dm(rho)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-8)


def test_steadystate_svd(two_level_L):
    rho = ss._steadystate_svd(two_level_L.copy())
    assert_valid_dm(rho)
    np.testing.assert_allclose(rho.full(), PURE, atol=1e-8)


def test_steadystate_power(two_level_L):
    rho = ss._steadystate_power(two_level_L.copy())
    assert_valid_dm(rho, atol=1e-6)
    assert rho.isherm


def test_steadystate_expm_with_explicit_rho(two_level_L):
    rho0 = qt.ket2dm(qt.basis(2, 0))
    rho = ss._steadystate_expm(two_level_L, rho=rho0, propagator_max_iter=40)
    assert_valid_dm(rho, atol=1e-6)


# --------------------------------------------------------------------------- #
# pseudo_inverse
# --------------------------------------------------------------------------- #
def _pseudo_inverse_projector(L, rhoss):
    tr_op_vec = operator_to_vector(qeye_like(rhoss))
    rhoss_vec = operator_to_vector(rhoss)
    N = L.shape[0]
    P = np.outer(rhoss_vec.full().ravel(), tr_op_vec.full().ravel())
    return np.eye(N) - P


def test_pseudo_inverse_pinv_invariants(two_level_L):
    rho_ss = ss.steadystate(two_level_L)
    R = ss.pseudo_inverse(two_level_L, rhoss=rho_ss, method="pinv")
    assert isinstance(R, Qobj)
    assert R.dims == two_level_L.dims
    Q = _pseudo_inverse_projector(two_level_L, rho_ss)
    Lm, Rm = two_level_L.full(), R.full()
    np.testing.assert_allclose(Lm @ Rm, Q, atol=1e-9)
    np.testing.assert_allclose(Rm @ Lm, Q, atol=1e-9)


@pytest.mark.parametrize("method", ["pinv", "solve", "lstsq", "numpy", "scipy"])
def test_pseudo_inverse_solver_variants(method, two_level_L):
    R = ss.pseudo_inverse(two_level_L, method=method)
    assert R.dims == two_level_L.dims
    assert np.all(np.isfinite(R.full()))


def test_pseudo_inverse_direct_method_dense(two_level_L):
    R = ss.pseudo_inverse(two_level_L, method="direct")
    assert R.dims == two_level_L.dims


def test_pseudo_inverse_rhoss_parameter_equivalence(two_level_L):
    rho_ss = ss.steadystate(two_level_L)
    R_given = ss.pseudo_inverse(two_level_L, rhoss=rho_ss, method="pinv")
    R_computed = ss.pseudo_inverse(two_level_L, method="pinv")
    assert (R_given - R_computed).norm() < 1e-9


def test_pseudo_inverse_frequency_shift_changes_result(two_level_L):
    R0 = ss.pseudo_inverse(two_level_L, method="pinv")
    Rw = ss.pseudo_inverse(two_level_L, w=0.75, method="pinv")
    assert (R0 - Rw).norm() > 1e-6


def test_pseudo_inverse_spilu_warns_on_dense(two_level_L):
    with pytest.warns(UserWarning, match="spilu method can only be used with sparse"):
        R = ss.pseudo_inverse(two_level_L, method="spilu")
    assert R.dims == two_level_L.dims


def test_pseudo_inverse_use_rcm_on_sparse():
    N = 4
    L = liouvillian(qt.qzero(N), [qt.destroy(N)])
    R = ss.pseudo_inverse(L, method="pinv", use_rcm=True)
    assert R.dims == L.dims


def test_pseudo_inverse_default_method_runs_or_promotes():
    # ``splu`` triggers a scipy SparseEfficiencyWarning which qutip's solver
    # dispatch promotes to an error; accept either outcome.
    L = liouvillian(qt.qzero(2), [qt.sigmam()])
    try:
        R = ss.pseudo_inverse(L)
    except Exception as exc:  # pragma: no cover - environment dependent
        assert type(exc).__name__ == "SparseEfficiencyWarning"
    else:
        assert R.dims == L.dims


# --------------------------------------------------------------------------- #
# steadystate_fourier / steadystate_floquet
# --------------------------------------------------------------------------- #
def test_steadystate_fourier_returns_valid_dm(two_level):
    H, c_ops = two_level
    Op = qt.sigmaz()
    rho = ss.steadystate_fourier(H, c_ops, Op)
    assert_valid_dm(rho)
    assert rho.dims == [[2], [2]]


def test_steadystate_fourier_sparse_path(two_level):
    H, c_ops = two_level
    Op = qt.sigmaz()
    rho = ss.steadystate_fourier(H, c_ops, Op, sparse=True)
    assert_valid_dm(rho)


def test_steadystate_fourier_iterations(two_level):
    H, c_ops = two_level
    Op = qt.sigmaz()
    r = ss.steadystate_fourier(H, c_ops, Op, n_it=1)
    assert_valid_dm(r)
    np.testing.assert_allclose(
        r.full(), ss.steadystate_fourier(H, c_ops, Op, n_it=1).full(), atol=1e-10
    )


def test_steadystate_floquet_is_deprecated_alias(two_level):
    H, c_ops = two_level
    Op = qt.sigmaz()
    with pytest.warns(FutureWarning, match="deprecated"):
        r_dep = ss.steadystate_floquet(H, c_ops, Op)
    r_new = ss.steadystate_fourier(H, c_ops, Op)
    assert (r_dep - r_new).norm() < 1e-9
