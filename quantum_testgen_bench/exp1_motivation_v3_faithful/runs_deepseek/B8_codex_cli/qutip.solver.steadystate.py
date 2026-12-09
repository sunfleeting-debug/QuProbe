"""Auto-generated pytest suite for the installed ``qutip.solver.steadystate`` module.

The tests import from the real installed package (never from the read-only
snapshot in ``target_source_readonly.py``) and exercise functions, branches,
edge cases and error paths in a fast, deterministic way.
"""

import importlib
import warnings

import numpy as np
import pytest
import scipy.sparse.linalg

import qutip as qt
from qutip import Qobj, liouvillian, operator_to_vector

# Import the real module object.  Note: ``from qutip.solver import steadystate``
# would yield the *function* re-exported by ``qutip.solver``; the module itself is
# obtained through importlib.
ss = importlib.import_module("qutip.solver.steadystate")
_data = importlib.import_module("qutip.core.data")


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _seed_random():
    """Keep any internal randomness deterministic."""
    np.random.seed(1234)
    yield


SIGMA_M = qt.sigmam()
SIGMA_P = qt.sigmap()
SIGMA_X = qt.sigmax()
SIGMA_Z = qt.sigmaz()


def reference_system():
    """A simple two-level system with a known steady state."""
    H = 0.5 * SIGMA_X
    c_ops = [SIGMA_M]
    return H, c_ops


def reference_liouvillian():
    H, c_ops = reference_system()
    return liouvillian(H, c_ops)


def reference_rho():
    """Analytic steady state of ``0.5*sigmax`` with a single ``sigmam`` decay."""
    return Qobj(np.array([[1 / 3, -1j / 3], [1j / 3, 2 / 3]]), dims=[[2], [2]])


def assert_density_matrix(rho, dims=[[2], [2]], atol=1e-8):
    assert isinstance(rho, Qobj)
    assert rho.dims == dims
    assert abs(complex(rho.tr()) - 1.0) < atol
    assert rho.isherm
    ev = np.linalg.eigvalsh(rho.full())
    assert ev.min() > -1e-9


def assert_is_steady_state(rho, L, atol=1e-6):
    assert_density_matrix(rho)
    residual = (L @ operator_to_vector(rho)).norm()
    assert residual < atol


def vec_column(matrix):
    return matrix.reshape(-1, order="F")


# --------------------------------------------------------------------------- #
# Module surface
# --------------------------------------------------------------------------- #
def test_module_all_exports():
    assert set(ss.__all__) == {
        "steadystate",
        "steadystate_fourier",
        "steadystate_floquet",
        "pseudo_inverse",
    }


def test_public_symbols_are_callable():
    for name in ss.__all__:
        assert callable(getattr(ss, name))


def test_private_helpers_present():
    for name in (
        "_permute_wbm",
        "_permute_rcm",
        "_reverse_rcm",
        "_steadystate_direct",
        "_steadystate_eigen",
        "_steadystate_svd",
        "_steadystate_expm",
        "_steadystate_power",
        "_compute_precond",
    ):
        assert callable(getattr(ss, name))


# --------------------------------------------------------------------------- #
# Input handling / error paths
# --------------------------------------------------------------------------- #
def test_non_dissipative_hamiltonian_raises_type_error():
    with pytest.raises(TypeError, match="non-dissipative"):
        ss.steadystate(qt.qzero(2))


def test_non_dissipative_hamiltonian_with_empty_c_ops_raises():
    with pytest.raises(TypeError, match="non-dissipative"):
        ss.steadystate(0.5 * SIGMA_X, [])


def test_unknown_method_raises_value_error():
    H, c_ops = reference_system()
    with pytest.raises(ValueError, match="not supported"):
        ss.steadystate(H, c_ops, method="banana")


def test_method_with_multiple_dashes_raises_unpack_error():
    # The method string is parsed with method, solver = method.split("-"),
    # so more than one dash cannot be unpacked.
    H, c_ops = reference_system()
    with pytest.raises(ValueError, match="too many values to unpack"):
        ss.steadystate(H, c_ops, method="power-gmres-extra")


def test_solver_mkl_alias_raises_without_mkl():
    if qt.settings.has_mkl:
        pytest.skip("MKL is available in this environment.")
    H, c_ops = reference_system()
    with pytest.raises(ValueError):
        # solver == "mkl" is rewritten to "mkl_spsolve", then reported missing.
        ss.steadystate(H, c_ops, solver="mkl")


def test_return_info_emits_deprecation_warning():
    H, c_ops = reference_system()
    with pytest.warns(DeprecationWarning, match="return_info"):
        ss.steadystate(H, c_ops, return_info=True)


def test_mtol_is_accepted_and_mapped_to_power_tol():
    H, c_ops = reference_system()
    # ``mtol`` is a v4 keyword that must be silently consumed.
    rho = ss.steadystate(H, c_ops, method="power", mtol=1e-10)
    assert_is_steady_state(rho, reference_liouvillian())


def test_method_with_dash_splits_into_method_and_solver():
    H, c_ops = reference_system()
    rho = ss.steadystate(H, c_ops, method="power-spsolve")
    assert_is_steady_state(rho, reference_liouvillian())


# --------------------------------------------------------------------------- #
# Steady-state methods
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "method", ["direct", "eigen", "svd", "power", "propagator", "iterative"]
)
def test_methods_produce_valid_steady_state(method):
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops)
    rho = ss.steadystate(H, c_ops, method=method)
    assert_is_steady_state(rho, L)


def test_methods_agree_with_each_other():
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops)
    reference = ss.steadystate(H, c_ops, method="direct")
    for method in ["eigen", "svd", "power", "propagator", "iterative"]:
        rho = ss.steadystate(H, c_ops, method=method)
        assert np.allclose(rho.full(), reference.full(), atol=1e-6)


def test_reference_value_matches_analytic():
    H, c_ops = reference_system()
    rho = ss.steadystate(H, c_ops)
    assert np.allclose(rho.full(), reference_rho().full(), atol=1e-8)


def test_iterative_is_alias_for_direct():
    H, c_ops = reference_system()
    a = ss.steadystate(H, c_ops, method="iterative")
    b = ss.steadystate(H, c_ops, method="direct")
    assert np.allclose(a.full(), b.full())


def test_eigen_dense_solver():
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops)
    rho = ss.steadystate(H, c_ops, method="eigen", sparse=False)
    assert_is_steady_state(rho, L)


def test_superoperator_input_matches_hamiltonian_input():
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops)
    rho_super = ss.steadystate(L)
    rho_ham = ss.steadystate(H, c_ops)
    assert np.allclose(rho_super.full(), rho_ham.full())


def test_superoperator_input_with_extra_collapse_operator():
    H, c_ops = reference_system()
    L = liouvillian(H)
    rho = ss.steadystate(L, c_ops)
    assert_is_steady_state(rho, liouvillian(H, c_ops))


def test_multiple_collapse_operators():
    H = 0.5 * SIGMA_X
    c_ops = [SIGMA_M, 0.3 * SIGMA_Z]
    rho = ss.steadystate(H, c_ops)
    assert_is_steady_state(rho, liouvillian(H, c_ops))


def test_pure_decay_populates_sigmam_target_state():
    # With qutip's convention sigmam = |1><0|, so decay drives population to |1>.
    rho = ss.steadystate(qt.qzero(2), [SIGMA_M])
    expected = (qt.basis(2, 1) * qt.basis(2, 1).dag()).full()
    assert np.allclose(rho.full(), expected, atol=1e-8)


@pytest.mark.parametrize("n", [0.0, 0.25, 1.0, 3.0])
def test_thermal_state_population_ratio(n):
    g = 1.0
    c_ops = [np.sqrt(g * (n + 1)) * SIGMA_M, np.sqrt(g * n) * SIGMA_P]
    rho = ss.steadystate(qt.qzero(2), c_ops)
    diag = np.real(np.diag(rho.full()))
    assert abs(diag.sum() - 1.0) < 1e-8
    # Detailed balance: (n+1) p0 = n p1  =>  p1 / p0 = (n+1) / n.
    if n == 0.0:
        # Decay only: population ends up in sigmam target state |1>.
        assert np.allclose(diag, [0.0, 1.0], atol=1e-8)
    else:
        assert abs(diag[1] / diag[0] - (n + 1) / n) < 1e-7


# --------------------------------------------------------------------------- #
# Direct solver options
# --------------------------------------------------------------------------- #
def test_direct_explicit_weight_matches_default():
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops)
    default = ss.steadystate(H, c_ops)
    weighted = ss.steadystate(H, c_ops, weight=1.0)
    assert np.allclose(default.full(), weighted.full(), atol=1e-8)
    assert_is_steady_state(weighted, L)


def test_direct_use_rcm_on_sparse():
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops)
    rho = ss.steadystate(H, c_ops, method="direct", use_rcm=True)
    assert_is_steady_state(rho, L)


def test_direct_use_wbm_on_sparse():
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops)
    rho = ss.steadystate(H, c_ops, method="direct", use_wbm=True)
    assert_is_steady_state(rho, L)


def test_direct_use_rcm_on_dense_warns():
    H, c_ops = reference_system()
    with pytest.warns(RuntimeWarning, match="Only CSR"):
        rho = ss.steadystate(H, c_ops, method="direct", sparse=False, use_rcm=True)
    assert_is_steady_state(rho, reference_liouvillian())


def test_direct_use_wbm_on_dense_warns():
    H, c_ops = reference_system()
    with pytest.warns(RuntimeWarning, match="Only CSR"):
        ss.steadystate(H, c_ops, method="direct", sparse=False, use_wbm=True)


def test_direct_use_precond_on_dense_warns():
    H, c_ops = reference_system()
    with pytest.warns(RuntimeWarning, match="preconditioner"):
        ss.steadystate(H, c_ops, method="direct", sparse=False, use_precond=True)


def test_direct_sparse_and_dense_default_solvers_agree():
    H, c_ops = reference_system()
    sparse = ss.steadystate(H, c_ops, sparse=True)
    dense = ss.steadystate(H, c_ops, sparse=False)
    assert np.allclose(sparse.full(), dense.full(), atol=1e-8)


@pytest.mark.parametrize("solver", ["solve", "lstsq", "spsolve"])
def test_direct_named_solvers(solver):
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops)
    rho = ss.steadystate(H, c_ops, solver=solver)
    assert_is_steady_state(rho, L)


def test_direct_dia_input_is_converted():
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops).to("dia")
    rho = ss.steadystate(L, method="direct")
    assert_is_steady_state(rho, liouvillian(H, c_ops))


# --------------------------------------------------------------------------- #
# Power method
# --------------------------------------------------------------------------- #
def test_power_matches_direct():
    H, c_ops = reference_system()
    power = ss.steadystate(H, c_ops, method="power")
    direct = ss.steadystate(H, c_ops, method="direct")
    assert np.allclose(power.full(), direct.full(), atol=1e-6)


def test_power_maxiter_zero_raises():
    H, c_ops = reference_system()
    with pytest.raises(Exception, match="Failed to find steady state"):
        ss.steadystate(H, c_ops, method="power", power_maxiter=0)


def test_power_with_use_rcm():
    H, c_ops = reference_system()
    rho = ss.steadystate(H, c_ops, method="power", use_rcm=True)
    assert_is_steady_state(rho, reference_liouvillian())


def test_power_with_use_wbm():
    H, c_ops = reference_system()
    rho = ss.steadystate(H, c_ops, method="power", use_wbm=True)
    assert_is_steady_state(rho, reference_liouvillian())


def test_power_eps_option():
    H, c_ops = reference_system()
    rho = ss.steadystate(H, c_ops, method="power", power_eps=1e-14)
    assert_is_steady_state(rho, reference_liouvillian())


# --------------------------------------------------------------------------- #
# Propagator method
# --------------------------------------------------------------------------- #
def test_propagator_with_explicit_initial_state():
    H, c_ops = reference_system()
    rho0 = qt.rand_dm(2, seed=7)
    rho = ss.steadystate(H, c_ops, method="propagator", rho=rho0)
    assert_is_steady_state(rho, reference_liouvillian())


def test_propagator_max_iter_zero_raises():
    H, c_ops = reference_system()
    with pytest.raises(RuntimeError, match="Did not converge"):
        ss.steadystate(H, c_ops, method="propagator", propagator_max_iter=0)


def test_propagator_tolerance_option():
    H, c_ops = reference_system()
    rho0 = qt.rand_dm(2, seed=3)
    rho = ss.steadystate(
        H, c_ops, method="propagator", rho=rho0, propagator_tol=1e-3
    )
    assert_is_steady_state(rho, reference_liouvillian())


# --------------------------------------------------------------------------- #
# steadystate_fourier / steadystate_floquet
# --------------------------------------------------------------------------- #
def test_fourier_returns_valid_state():
    H = 0.5 * SIGMA_X
    rho = ss.steadystate_fourier(H, [SIGMA_M], SIGMA_X, w_d=1.0, n_it=3)
    assert_density_matrix(rho)


def test_fourier_sparse_matches_dense():
    H = 0.5 * SIGMA_X
    dense = ss.steadystate_fourier(H, [SIGMA_M], SIGMA_X, w_d=1.0, n_it=2, sparse=False)
    sparse = ss.steadystate_fourier(H, [SIGMA_M], SIGMA_X, w_d=1.0, n_it=2, sparse=True)
    assert np.allclose(dense.full(), sparse.full(), atol=1e-8)


def test_fourier_solver_option():
    H = 0.5 * SIGMA_X
    rho = ss.steadystate_fourier(
        H, [SIGMA_M], SIGMA_X, w_d=1.0, n_it=2, solver="solve"
    )
    assert_density_matrix(rho)


def test_fourier_drive_frequency_changes_state():
    H = 0.5 * SIGMA_X
    slow = ss.steadystate_fourier(H, [SIGMA_M], SIGMA_X, w_d=1.0, n_it=3)
    fast = ss.steadystate_fourier(H, [SIGMA_M], SIGMA_X, w_d=5.0, n_it=3)
    assert not np.allclose(slow.full(), fast.full(), atol=1e-6)


def test_floquet_is_deprecated_and_matches_fourier():
    H = 0.5 * SIGMA_X
    with pytest.warns(FutureWarning, match="deprecated"):
        legacy = ss.steadystate_floquet(H, [SIGMA_M], SIGMA_X, w_d=1.0, n_it=2)
    modern = ss.steadystate_fourier(H, [SIGMA_M], SIGMA_X, w_d=1.0, n_it=2)
    assert np.allclose(legacy.full(), modern.full())


# --------------------------------------------------------------------------- #
# pseudo_inverse
# --------------------------------------------------------------------------- #
def _pinv_projectors(L):
    rhoss = ss.steadystate(L)
    n = rhoss.shape[0]
    rhovec = vec_column(rhoss.full())
    ivec = vec_column(np.eye(n))
    P = np.outer(rhovec, ivec)
    return rhoss, np.eye(n * n) - P


def test_pseudo_inverse_shape_and_dims():
    L = reference_liouvillian()
    R = ss.pseudo_inverse(L, method="pinv")
    assert isinstance(R, Qobj)
    assert R.type == "super"
    assert R.shape == (4, 4)
    assert R.dims == L.dims


def test_pseudo_inverse_defining_property():
    L = reference_liouvillian()
    rhoss, Q = _pinv_projectors(L)
    R = ss.pseudo_inverse(L, rhoss=rhoss, method="pinv")
    assert np.allclose(R.full() @ L.full(), Q, atol=1e-6)
    assert np.allclose(L.full() @ R.full(), Q, atol=1e-6)
    assert np.allclose(Q @ R.full() @ Q, R.full(), atol=1e-6)


def test_pseudo_inverse_rhoss_optional():
    L1 = reference_liouvillian()
    L2 = reference_liouvillian()
    rhoss = ss.steadystate(L1)
    with_rhoss = ss.pseudo_inverse(L2, rhoss=rhoss, method="pinv")
    without = ss.pseudo_inverse(reference_liouvillian(), method="pinv")
    assert np.allclose(with_rhoss.full(), without.full(), atol=1e-8)


def test_pseudo_inverse_w_zero_equals_default():
    a = ss.pseudo_inverse(reference_liouvillian(), method="pinv")
    b = ss.pseudo_inverse(reference_liouvillian(), method="pinv", w=0.0)
    assert np.allclose(a.full(), b.full())


def test_pseudo_inverse_nonzero_frequency_differs():
    a = ss.pseudo_inverse(reference_liouvillian(), method="pinv")
    b = ss.pseudo_inverse(reference_liouvillian(), method="pinv", w=0.3)
    assert not np.allclose(a.full(), b.full(), atol=1e-6)


def test_pseudo_inverse_direct_dense_maps_to_pinv():
    a = ss.pseudo_inverse(reference_liouvillian(), method="pinv")
    b = ss.pseudo_inverse(reference_liouvillian(), method="direct", sparse=False)
    assert np.allclose(a.full(), b.full(), atol=1e-8)


def test_pseudo_inverse_rcm_disabled_for_dense_method():
    plain = ss.pseudo_inverse(reference_liouvillian(), method="pinv")
    with_rcm = ss.pseudo_inverse(reference_liouvillian(), method="pinv", use_rcm=True)
    assert np.allclose(plain.full(), with_rcm.full())


def test_pseudo_inverse_spilu_and_rcm_match():
    plain = ss.pseudo_inverse(reference_liouvillian(), method="spilu", w=0.5)
    with_rcm = ss.pseudo_inverse(
        reference_liouvillian(), method="spilu", w=0.5, use_rcm=True
    )
    assert plain.dims == with_rcm.dims
    assert np.allclose(plain.full(), with_rcm.full(), atol=1e-6)


def test_pseudo_inverse_splu_on_dia():
    L = reference_liouvillian().to("dia")
    R = ss.pseudo_inverse(L, method="splu", w=0.5)
    assert R.shape == (4, 4)
    assert R.type == "super"


def test_pseudo_inverse_sparse_false_returns_super():
    R = ss.pseudo_inverse(reference_liouvillian(), method="spilu", w=0.5)
    assert R.shape == (4, 4)


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def test_permute_wbm_shapes_preserved():
    L = reference_liouvillian()
    b = _data.one_element[_data.CSR]((4, 1), (0, 0), 1.0)
    Lp, bp = ss._permute_wbm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == (4, 1)
    assert type(Lp) is type(L.data)


def test_permute_rcm_returns_permutation():
    L = reference_liouvillian()
    b = _data.one_element[_data.CSR]((4, 1), (0, 0), 1.0)
    Lp, bp, perm = ss._permute_rcm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == (4, 1)
    assert sorted(int(p) for p in perm) == [0, 1, 2, 3]


def test_reverse_rcm_roundtrip():
    v = _data.Dense(np.array([[1.0], [2.0], [3.0], [4.0]]))
    perm = np.array([2, 0, 3, 1])
    permuted = _data.permute.indices(v, perm, None)
    restored = ss._reverse_rcm(permuted, perm)
    assert np.allclose(restored.to_array(), v.to_array())


def test_compute_precond_returns_linear_operator():
    A = _data.to(_data.CSR, _data.Dense(np.diag([1.0, 2.0, 3.0, 4.0]) + 0.05))
    P = ss._compute_precond(A, {"fill_factor": 1.2})
    assert isinstance(P, scipy.sparse.linalg.LinearOperator)
    assert P.shape == A.shape
    out = P.matvec(np.ones(4))
    assert out.shape == (4,)


def test_compute_precond_pops_only_spilu_keys():
    A = _data.to(_data.CSR, _data.Dense(np.diag([1.0, 2.0, 3.0, 4.0]) + 0.05))
    args = {"fill_factor": 1.2, "power_tol": 1e-9, "drop_tol": 1e-4}
    ss._compute_precond(A, args)
    # spilu-specific keys are consumed; unrelated keys are left untouched.
    assert "fill_factor" not in args
    assert "drop_tol" not in args
    assert args["power_tol"] == 1e-9

# --------------------------------------------------------------------------- #
# Refinements: multi-level systems and additional edge cases
# --------------------------------------------------------------------------- #
def _three_level_system():
    a = qt.destroy(3)
    H = 0.5 * (a + a.dag())
    c_ops = [np.sqrt(0.5) * a]
    return H, c_ops


@pytest.mark.parametrize("method", ["direct", "eigen", "svd", "power", "propagator"])
def test_three_level_system_matches_across_methods(method):
    H, c_ops = _three_level_system()
    L = liouvillian(H, c_ops)
    rho = ss.steadystate(H, c_ops, method=method)
    assert rho.dims == [[3], [3]]
    assert abs(complex(rho.tr()) - 1.0) < 1e-8
    assert np.linalg.eigvalsh(rho.full()).min() > -1e-9
    assert (L @ operator_to_vector(rho)).norm() < 1e-6
    reference = ss.steadystate(H, c_ops, method="direct")
    assert np.allclose(rho.full(), reference.full(), atol=1e-6)


def test_steady_state_result_is_operator_qobj():
    H, c_ops = reference_system()
    rho = ss.steadystate(H, c_ops)
    assert rho.type == "oper"
    assert rho.dims == [[2], [2]]


def test_method_with_dash_and_unknown_method_raises():
    H, c_ops = reference_system()
    with pytest.raises(ValueError, match="not supported"):
        ss.steadystate(H, c_ops, method="banana-solve")


def test_power_result_is_hermitian_and_traced():
    H, c_ops = reference_system()
    rho = ss.steadystate(H, c_ops, method="power")
    assert rho.isherm
    assert abs(complex(rho.tr()) - 1.0) < 1e-8


def test_default_pseudo_inverse_splu_on_csr_raises_sparse_efficiency_warning():
    # qutip's data dispatcher promotes backend warnings to exceptions, and
    # scipy's ``splu`` warns when handed a CSR matrix.  This documents the
    # behaviour of the default ``method="splu"`` on a sparse Liouvillian.
    from scipy.sparse import SparseEfficiencyWarning

    with pytest.raises(SparseEfficiencyWarning):
        ss.pseudo_inverse(reference_liouvillian())

@pytest.mark.parametrize("solver", ["bicgstab", "lgmres", "gmres"])
def test_direct_iterative_solvers(solver):
    H, c_ops = reference_system()
    rho = ss.steadystate(H, c_ops, solver=solver)
    assert_is_steady_state(rho, reference_liouvillian(), atol=1e-4)
    assert np.allclose(rho.full(), reference_rho().full(), atol=1e-5)


@pytest.mark.parametrize("solver", ["bicgstab", "lgmres"])
def test_direct_use_precond_with_iterative_solver(solver):
    H, c_ops = reference_system()
    L = liouvillian(H, c_ops)
    rho = ss.steadystate(H, c_ops, sparse=True, use_precond=True, solver=solver)
    assert_density_matrix(rho)
    assert (L @ operator_to_vector(rho)).norm() < 1e-4


@pytest.mark.parametrize("alias", ["numpy", "scipy", "scipy2"])
def test_pseudo_inverse_pinv_aliases(alias):
    R = ss.pseudo_inverse(reference_liouvillian(), method=alias)
    ref = ss.pseudo_inverse(reference_liouvillian(), method="pinv")
    assert np.allclose(R.full(), ref.full(), atol=1e-8)


def test_fourier_rejects_non_hamiltonian_input():
    H, c_ops = reference_system()
    with pytest.raises(TypeError, match="Invalid type for Hamiltonian"):
        ss.steadystate_fourier(liouvillian(H, c_ops), [], SIGMA_X, n_it=1)
