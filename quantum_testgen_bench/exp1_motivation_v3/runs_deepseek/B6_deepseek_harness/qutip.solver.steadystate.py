"""Deterministic pytest unit tests for the installed ``qutip.solver.steadystate``.

The tests intentionally exercise the public API (``steadystate``,
``steadystate_fourier``, ``steadystate_floquet`` and ``pseudo_inverse``) as well
as the small module-private helpers that implement the numerical tricks
(permutations and preconditioners).

Every symbol is imported from the *installed* package, never from the read-only
source dump in this directory.
"""

import warnings

import numpy as np
import pytest
import scipy.sparse

import qutip
from qutip import (
    Qobj,
    destroy,
    fock_dm,
    hilbert_dist,
    lindblad_dissipator,
    liouvillian,
    operator_to_vector,
    qeye,
    qeye_like,
    qzero_like,
    sigmam,
    sigmax,
    sigmay,
    sigmaz,
    steadystate as _qutip_steadystate,  # noqa: F401  (namespace sanity check)
)
from qutip.solver.steadystate import (
    _compute_precond,
    _permute_rcm,
    _permute_wbm,
    _reverse_rcm,
    pseudo_inverse,
    steadystate,
    steadystate_floquet,
    steadystate_fourier,
)
import qutip.core.data as _data


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

ATOL = 1e-7


def assert_steady_state(rho, L, atol=ATOL):
    """Assert the physical and defining invariants of a steady state."""
    assert isinstance(rho, Qobj)
    assert rho.type == "oper"
    assert rho.dims == L.dims[0]
    assert rho.isherm
    assert abs(complex(rho.tr()) - 1.0) < atol

    # L(rho) == 0
    vec = operator_to_vector(rho)
    residual = (L @ vec).full()
    assert np.max(np.abs(residual)) < atol

    # Hermitian part must be positive semi-definite.
    arr = rho.full()
    arr = 0.5 * (arr + arr.conj().T)
    assert np.min(np.linalg.eigvalsh(arr)) > -atol


@pytest.fixture
def two_level():
    """Damped two-level atom: H = sz/2, collapse sqrt(0.1) * sigma_minus."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    L = liouvillian(H, c_ops)
    # sigma_minus lowers |0> -> |1>, so the ground state |1><1| is reached.
    expected = Qobj([[0.0, 0.0], [0.0, 1.0]], dims=[[2], [2]])
    return H, c_ops, L, expected


@pytest.fixture
def three_level():
    """Damped harmonic mode truncated to three levels."""
    a = destroy(3)
    H = a.dag() * a
    c_ops = [0.1 * a]
    L = liouvillian(H, c_ops)
    expected = Qobj(np.diag([1.0, 0.0, 0.0]), dims=[[3], [3]])
    return H, c_ops, L, expected


# ---------------------------------------------------------------------------
# steadystate: basic contract
# ---------------------------------------------------------------------------

class TestSteadystateBasics:
    def test_non_dissipative_hamiltonian_rejected(self):
        with pytest.raises(TypeError, match="non-dissipative"):
            steadystate(sigmaz())

    def test_non_dissipative_empty_c_ops_rejected(self):
        with pytest.raises(TypeError, match="Cannot calculate the steady state"):
            steadystate(0.5 * sigmaz(), c_ops=[])

    def test_hamiltonian_plus_c_ops(self, two_level):
        H, c_ops, L, expected = two_level
        rho = steadystate(H, c_ops)
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_liouvillian_input(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L)
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_superoperator_with_c_ops_matches_explicit_dissipator(self, two_level):
        _, _, L, _ = two_level
        extra = 0.05 * sigmam()
        a = steadystate(L, c_ops=[extra])
        b = steadystate(L + lindblad_dissipator(extra))
        assert np.allclose(a.full(), b.full(), atol=1e-8)

    def test_dephasing_gives_maximally_mixed_state(self):
        L = liouvillian(0 * sigmaz(), [sigmaz()])
        rho = steadystate(L)
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), 0.5 * np.eye(2), atol=1e-6)

    def test_three_level_ground_state(self, three_level):
        _, _, L, expected = three_level
        rho = steadystate(L)
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_result_is_qobj_with_operator_dims(self, two_level):
        _, _, L, _ = two_level
        rho = steadystate(L)
        assert isinstance(rho, Qobj)
        assert rho.dims == [[2], [2]]
        assert rho.shape == (2, 2)

    def test_methods_agree_on_same_problem(self, two_level):
        _, _, L, _ = two_level
        reference = steadystate(L, method="direct").full()
        for method, kwargs in [
            ("eigen", {}),
            ("svd", {}),
            ("power", {"sparse": False}),
            ("iterative", {}),
            ("propagator", {"rho": fock_dm(2, 0)}),
        ]:
            rho = steadystate(L, method=method, **kwargs)
            assert_steady_state(rho, L)
            assert np.allclose(rho.full(), reference, atol=1e-6), method


# ---------------------------------------------------------------------------
# steadystate: method selection
# ---------------------------------------------------------------------------

class TestSteadystateMethods:
    def test_direct_default(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_eigen(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L, method="eigen")
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    @pytest.mark.parametrize("sparse", [True, False])
    def test_eigen_sparse_flag(self, two_level, sparse):
        _, _, L, expected = two_level
        rho = steadystate(L, method="eigen", sparse=sparse)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_svd(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L, method="svd")
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_svd_dims_are_operator_dims(self, three_level):
        _, _, L, _ = three_level
        rho = steadystate(L, method="svd")
        assert rho.dims == [[3], [3]]

    @pytest.mark.parametrize("kwargs", [{"sparse": False}, {"solver": "solve"}])
    def test_power_converges(self, two_level, kwargs):
        _, _, L, expected = two_level
        rho = steadystate(L, method="power", **kwargs)
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_power_iteration_limit_raises(self, two_level):
        _, _, L, _ = two_level
        with pytest.raises(Exception, match="Failed to find steady state after 1"):
            steadystate(L, method="power", sparse=False, power_maxiter=1)

    def test_power_tolerance_accepted(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L, method="power", sparse=False, power_tol=1e-3)
        assert np.allclose(rho.full(), expected.full(), atol=1e-4)

    def test_iterative_is_direct_alias(self, two_level):
        _, _, L, _ = two_level
        a = steadystate(L, method="direct").full()
        b = steadystate(L, method="iterative").full()
        assert np.allclose(a, b, atol=1e-10)

    def test_hyphenated_method_splits_solver(self, two_level):
        _, _, L, expected = two_level
        for name in ("direct-lstsq", "power-solve"):
            rho = steadystate(L, method=name)
            assert np.allclose(rho.full(), expected.full(), atol=1e-6), name

    def test_unknown_method_raises_value_error(self, two_level):
        _, _, L, _ = two_level
        with pytest.raises(ValueError, match="method nope not supported"):
            steadystate(L, method="nope")

    def test_propagator_with_explicit_rho(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L, method="propagator", rho=fock_dm(2, 0))
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-5)

    def test_propagator_default_rho_is_valid(self, two_level):
        _, _, L, _ = two_level
        np.random.seed(1234)
        rho = steadystate(L, method="propagator", rho=fock_dm(2, 1))
        assert_steady_state(rho, L, atol=1e-5)

    def test_propagator_non_convergence_raises(self, two_level):
        _, _, L, _ = two_level
        with pytest.raises(RuntimeError, match="Did not converge"):
            steadystate(
                L, method="propagator", rho=fock_dm(2, 0), propagator_max_iter=0
            )

    def test_propagator_loose_tolerance_converges(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(
            L,
            method="propagator",
            rho=fock_dm(2, 0),
            propagator_T=20,
            propagator_tol=1e-2,
        )
        assert np.allclose(rho.full(), expected.full(), atol=1e-2)


# ---------------------------------------------------------------------------
# steadystate: solvers and data-type juggling
# ---------------------------------------------------------------------------

class TestSteadystateSolvers:
    @pytest.mark.parametrize("solver", ["solve", "lstsq"])
    def test_dense_solvers(self, two_level, solver):
        _, _, L, expected = two_level
        rho = steadystate(L, solver=solver)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    @pytest.mark.parametrize("solver", ["spsolve", "gmres"])
    def test_sparse_solvers(self, two_level, solver):
        _, _, L, expected = two_level
        rho = steadystate(L, solver=solver)
        assert np.allclose(rho.full(), expected.full(), atol=1e-5)

    def test_dense_solver_on_csr_input_is_converted(self, two_level):
        _, _, L, expected = two_level
        assert isinstance(L.data, _data.CSR)
        rho = steadystate(L, solver="solve")
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_sparse_solver_on_dense_input_is_converted(self, two_level):
        _, _, L, expected = two_level
        Ld = L.to("dense")
        assert isinstance(Ld.data, _data.Dense)
        rho = steadystate(Ld, solver="spsolve")
        assert np.allclose(rho.full(), expected.full(), atol=1e-5)

    @pytest.mark.parametrize("sparse", [True, False])
    def test_sparse_keyword(self, two_level, sparse):
        _, _, L, expected = two_level
        rho = steadystate(L, sparse=sparse)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_dia_input_is_supported(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L.to("dia"))
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_mkl_alias(self, two_level):
        _, _, L, expected = two_level
        if not qutip.settings.has_mkl:
            with pytest.raises(ValueError, match="mkl is not available"):
                steadystate(L, solver="mkl")
        else:  # pragma: no cover - depends on the install
            rho = steadystate(L, solver="mkl")
            assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_return_info_deprecation(self, two_level):
        _, _, L, expected = two_level
        with pytest.warns(DeprecationWarning, match="return_info"):
            rho = steadystate(L, return_info=True)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_mtol_maps_onto_power_tol(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L, method="power", sparse=False, mtol=1e-3)
        assert np.allclose(rho.full(), expected.full(), atol=1e-4)

    def test_power_tol_takes_precedence_over_mtol(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(
            L, method="power", sparse=False, mtol=1e-1, power_tol=1e-12
        )
        assert np.allclose(rho.full(), expected.full(), atol=1e-8)


# ---------------------------------------------------------------------------
# steadystate: permutations / preconditioners
# ---------------------------------------------------------------------------

class TestSteadystatePermutations:
    def test_use_rcm(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L, use_rcm=True)
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_use_wbm(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L, use_wbm=True)
        assert_steady_state(rho, L)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_use_precond_with_iterative_solver(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L.to("csr"), solver="gmres", use_precond=True)
        assert np.allclose(rho.full(), expected.full(), atol=1e-5)

    def test_rcm_on_non_csr_warns(self, two_level):
        _, _, L, _ = two_level
        with pytest.warns(RuntimeWarning, match="Only CSR matrices can be permuted"):
            rho = steadystate(L.to("dense"), use_rcm=True)
        assert abs(rho.tr() - 1) < ATOL

    def test_wbm_on_non_csr_warns(self, two_level):
        _, _, L, _ = two_level
        with pytest.warns(RuntimeWarning, match="Only CSR matrices can be permuted"):
            rho = steadystate(L.to("dense"), use_wbm=True)
        assert abs(rho.tr() - 1) < ATOL

    def test_precond_on_non_sparse_warns(self, two_level):
        _, _, L, _ = two_level
        with pytest.warns(
            RuntimeWarning, match="Only sparse solver use preconditioners"
        ):
            rho = steadystate(L.to("dense"), use_precond=True)
        assert abs(rho.tr() - 1) < ATOL

    def test_custom_weight(self, two_level):
        _, _, L, expected = two_level
        rho = steadystate(L, weight=1.0)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_rcm_and_wbm_power_method(self, two_level):
        _, _, L, expected = two_level
        for kwargs in ({"use_rcm": True}, {"use_wbm": True}):
            rho = steadystate(L, method="power", sparse=False, **kwargs)
            assert np.allclose(rho.full(), expected.full(), atol=1e-5), kwargs


# ---------------------------------------------------------------------------
# steadystate_fourier / steadystate_floquet
# ---------------------------------------------------------------------------

class TestSteadystateFourier:
    def test_fourier_returns_valid_state(self, two_level):
        H, c_ops, L, _ = two_level
        rho = steadystate_fourier(H, c_ops, sigmax(), w_d=1.0, n_it=2)
        assert_steady_state(rho, L, atol=1e-6)

    def test_fourier_known_value(self, two_level):
        H, c_ops, _, _ = two_level
        rho = steadystate_fourier(H, c_ops, sigmax(), w_d=1.0, n_it=2)
        assert np.isclose(rho.full()[0, 0].real, 0.45253062, atol=1e-6)
        assert np.isclose(rho.full()[1, 1].real, 0.54746938, atol=1e-6)

    def test_fourier_zero_iterations_matches_bare_steady_state(self, two_level):
        H, c_ops, L, expected = two_level
        rho = steadystate_fourier(H, c_ops, sigmax(), n_it=0)
        assert np.allclose(rho.full(), steadystate(L).full(), atol=1e-8)
        assert np.allclose(rho.full(), expected.full(), atol=1e-6)

    def test_fourier_drive_changes_state(self, two_level):
        H, c_ops, L, _ = two_level
        bare = steadystate(L)
        driven = steadystate_fourier(H, c_ops, sigmax(), w_d=1.0, n_it=2)
        assert hilbert_dist(bare, driven) > 1e-3

    @pytest.mark.parametrize("sparse", [True, False])
    def test_fourier_sparse_flag(self, two_level, sparse):
        H, c_ops, _, _ = two_level
        a = steadystate_fourier(H, c_ops, sigmax(), w_d=1.0, n_it=2, sparse=sparse)
        b = steadystate_fourier(H, c_ops, sigmax(), w_d=1.0, n_it=2)
        assert np.allclose(a.full(), b.full(), atol=1e-8)

    def test_fourier_explicit_solver(self, two_level):
        H, c_ops, _, _ = two_level
        rho = steadystate_fourier(H, c_ops, sigmax(), n_it=1, solver="solve")
        assert_steady_state(rho, liouvillian(H, c_ops), atol=1e-6)

    def test_fourier_dense_inputs(self, two_level):
        H, c_ops, _, _ = two_level
        rho = steadystate_fourier(
            H.to("dense"), c_ops, sigmax().to("dense"), n_it=2
        )
        assert_steady_state(rho, liouvillian(H, c_ops), atol=1e-6)

    def test_fourier_more_iterations_are_stable(self, two_level):
        H, c_ops, _, _ = two_level
        n2 = steadystate_fourier(H, c_ops, sigmax(), w_d=1.0, n_it=2)
        n4 = steadystate_fourier(H, c_ops, sigmax(), w_d=1.0, n_it=4)
        assert np.allclose(n2.full(), n4.full(), atol=1e-6)


class TestSteadystateFloquet:
    def test_floquet_is_deprecated(self, two_level):
        H, c_ops, _, _ = two_level
        with pytest.warns(FutureWarning, match="steadystate_floquet is deprecated"):
            steadystate_floquet(H, c_ops, sigmax(), n_it=1)

    def test_floquet_matches_fourier(self, two_level):
        H, c_ops, _, _ = two_level
        with pytest.warns(FutureWarning):
            floquet = steadystate_floquet(H, c_ops, sigmax(), w_d=1.0, n_it=2)
        fourier = steadystate_fourier(H, c_ops, sigmax(), w_d=1.0, n_it=2)
        assert np.allclose(floquet.full(), fourier.full(), atol=1e-8)


# ---------------------------------------------------------------------------
# pseudo_inverse
# ---------------------------------------------------------------------------

def _projector(rhoss, L):
    """Reproduce Q = I - kron(|rhoss>>, <<I|) from the module's definition."""
    tr_op = qeye_like(rhoss)
    rv = operator_to_vector(rhoss).full()
    tv = operator_to_vector(tr_op).full()
    P = np.kron(rv, tv.T)
    return np.eye(L.shape[0]) - P


class TestPseudoInverse:
    def test_pinv_satisfies_defining_properties(self, two_level):
        _, _, L, _ = two_level
        R = pseudo_inverse(L, method="pinv")
        assert R.dims == L.dims
        assert R.shape == L.shape
        rhoss = steadystate(L)
        Q = _projector(rhoss, L)
        A = L.full() + 1e-15j * np.eye(L.shape[0])
        assert np.max(np.abs(A @ R.full() - Q)) < 1e-8
        assert np.max(np.abs(A @ R.full() @ A - A)) < 1e-8

    @pytest.mark.parametrize("method", ["solve", "lstsq", "numpy", "scipy", "scipy2"])
    def test_alternative_methods_match_pinv(self, two_level, method):
        _, _, L, _ = two_level
        R = pseudo_inverse(L, method=method)
        assert np.allclose(R.full(), pseudo_inverse(L, method="pinv").full(), atol=1e-8)

    def test_direct_method_dense_uses_pinv(self, two_level):
        _, _, L, _ = two_level
        R = pseudo_inverse(L, method="direct", sparse=False)
        assert np.allclose(R.full(), pseudo_inverse(L, method="pinv").full(), atol=1e-8)

    def test_default_splu_on_csr_raises_sparse_efficiency_warning(self, two_level):
        # In this environment qutip's solver dispatch promotes scipy's
        # SparseEfficiencyWarning (splu on a CSR matrix) to an exception.
        _, _, L, _ = two_level
        with pytest.raises(scipy.sparse.SparseEfficiencyWarning):
            pseudo_inverse(L, method="splu")

    def test_direct_method_sparse_true_uses_splu(self, two_level):
        _, _, L, _ = two_level
        with pytest.raises(scipy.sparse.SparseEfficiencyWarning):
            pseudo_inverse(L, method="direct", sparse=True)

    def test_spilu_method_with_nonzero_frequency(self, two_level):
        _, _, L, _ = two_level
        R = pseudo_inverse(L, method="spilu", w=1.0)
        assert R.dims == L.dims
        rhoss = steadystate(L)
        Q = _projector(rhoss, L)
        A = L.full() + 1.0j * np.eye(L.shape[0])
        assert np.max(np.abs(A @ R.full() - Q)) < 1e-6

    def test_spilu_method_zero_frequency_is_singular(self, two_level):
        _, _, L, _ = two_level
        with pytest.raises(RuntimeError, match="matrix is singular"):
            pseudo_inverse(L, method="spilu")

    def test_provided_rhoss_is_used(self, two_level):
        _, _, L, _ = two_level
        rhoss = steadystate(L)
        a = pseudo_inverse(L, rhoss=rhoss, method="pinv")
        b = pseudo_inverse(L, method="pinv")
        assert np.allclose(a.full(), b.full(), atol=1e-10)

    def test_nonzero_frequency_property(self, two_level):
        _, _, L, _ = two_level
        w = 2.5
        R = pseudo_inverse(L, w=w, method="pinv")
        rhoss = steadystate(L)
        Q = _projector(rhoss, L)
        A = L.full() + 1.0j * w * np.eye(L.shape[0])
        assert np.max(np.abs(A @ R.full() - Q)) < 1e-8

    def test_nonzero_frequency_differs_from_zero(self, two_level):
        _, _, L, _ = two_level
        a = pseudo_inverse(L, w=0.0, method="pinv").full()
        b = pseudo_inverse(L, w=1.0, method="pinv").full()
        assert not np.allclose(a, b, atol=1e-6)

    def test_use_rcm_sparse_method(self, two_level):
        _, _, L, _ = two_level
        a = pseudo_inverse(L, method="spilu", w=1.0, use_rcm=True)
        b = pseudo_inverse(L, method="spilu", w=1.0)
        assert np.allclose(a.full(), b.full(), atol=1e-6)

    def test_use_rcm_ignored_for_dense_method(self, two_level):
        _, _, L, _ = two_level
        a = pseudo_inverse(L.to("csr"), method="solve", use_rcm=True)
        b = pseudo_inverse(L, method="solve")
        assert np.allclose(a.full(), b.full(), atol=1e-8)

    def test_dense_input_with_sparse_solver_conversion(self, two_level):
        _, _, L, _ = two_level
        R = pseudo_inverse(L.to("dense"), method="spilu", w=1.0)
        assert R.shape == L.shape

    def test_unknown_method_raises(self, two_level):
        _, _, L, _ = two_level
        with pytest.raises(ValueError, match="Unknown sparse solver"):
            pseudo_inverse(L, method="bogus")

    def test_three_level(self, three_level):
        _, _, L, _ = three_level
        R = pseudo_inverse(L, method="pinv")
        rhoss = steadystate(L)
        Q = _projector(rhoss, L)
        A = L.full() + 1e-15j * np.eye(L.shape[0])
        assert np.max(np.abs(A @ R.full() - Q)) < 1e-7


# ---------------------------------------------------------------------------
# module-private helpers
# ---------------------------------------------------------------------------

class TestPrivateHelpers:
    def _csr_b(self, N=4, weight=0.25):
        return _data.one_element[_data.CSR]((N, 1), (0, 0), weight)

    def test_permute_wbm_shapes_and_definition(self, two_level):
        _, _, L, _ = two_level
        Lc = L.to("csr")
        b = self._csr_b()
        Lout, bout = _permute_wbm(Lc.data, b)
        assert Lout.shape == Lc.data.shape
        assert bout.shape == b.shape

        perm = np.argsort(
            scipy.sparse.csgraph.maximum_bipartite_matching(Lc.data.as_scipy())
        )
        expected = _data.permute.indices(Lc.data, perm, None, dtype=_data.CSR)
        assert np.allclose(Lout.to_array(), expected.to_array(), atol=1e-12)

    def test_permute_rcm_roundtrip(self, two_level):
        _, _, L, _ = two_level
        Lc = L.to("csr")
        b = self._csr_b()
        Lout, bout, perm = _permute_rcm(Lc.data, b)
        assert Lout.shape == Lc.data.shape
        assert bout.shape == b.shape
        assert perm.shape == (Lc.shape[0],)

        back = _reverse_rcm(bout, perm)
        assert np.allclose(back.to_array(), b.to_array(), atol=1e-12)

        rev = np.argsort(perm)
        Lback = _data.permute.indices(Lout, rev, rev)
        assert np.allclose(Lback.to_array(), Lc.data.to_array(), atol=1e-12)

    def test_reverse_rcm_is_inverse_of_permutation(self):
        N = 5
        perm = np.array([3, 0, 4, 1, 2])
        b = _data.Dense(np.arange(N, dtype=complex).reshape(N, 1))
        permuted = _data.permute.indices(b, perm, None)
        restored = _reverse_rcm(permuted, perm)
        assert np.allclose(restored.to_array(), b.to_array(), atol=1e-12)

    def test_compute_precond_returns_linear_operator(self):
        L = qeye(4).to("csr")
        M = _compute_precond(L.data, {})
        assert M.shape == (4, 4)
        x = np.arange(4, dtype=complex)
        assert np.allclose(M.matvec(x), x, atol=1e-8)

    def test_compute_precond_accepts_spilu_options(self):
        L = qeye(4).to("csr")
        M = _compute_precond(L.data, {"fill_factor": 2.0})
        assert M.shape == (4, 4)

    def test_compute_precond_consumes_spilu_keys(self):
        L = qeye(4).to("csr")
        args = {"drop_tol": 1e-6, "fill_factor": 2.0, "unrelated": 1}
        _compute_precond(L.data, args)
        assert "drop_tol" not in args
        assert "fill_factor" not in args
        assert args == {"unrelated": 1}
