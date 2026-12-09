import importlib
import warnings

import numpy as np
import pytest
import qutip
from qutip import (
    Qobj, qeye, sigmam, sigmaz, sigmax, liouvillian,
    operator_to_vector, vector_to_operator,
)

ss = importlib.import_module("qutip.solver.steadystate")

# The default 'splu' pseudo-inverse path emits a scipy SparseEfficiencyWarning
# because qutip passes a CSR matrix to scipy's splu.  Filter it globally so
# tests are deterministic and don't fail on warning-as-error configs.
pytestmark = pytest.mark.filterwarnings(
    "ignore::scipy.sparse.SparseEfficiencyWarning"
)


def _two_level():
    """Two-level system: H = 0.5 sigmaz, decay via sigmam.

    qutip's sigmam = |1><0|, so the collapse operator drives |0> -> |1| and
    the unique steady state is the excited state |1><1|.
    """
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    return H, c_ops


def _three_level():
    """Three-level system with a unique ground steady state."""
    H = Qobj(np.diag([0.0, 1.0, 2.0]))
    # |0> -> |1> and |1> -> |2> pumping (sigmam = |1><0| style)
    a = Qobj(np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=complex))
    b = Qobj(np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=complex))
    c_ops = [np.sqrt(0.1) * a, np.sqrt(0.2) * b]
    return H, c_ops


def _assert_steady(rho, expected_diag, tol=1e-6):
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert abs(rho.tr() - 1) < tol
    diag = np.real(np.diag(rho.full()))
    assert np.allclose(diag, expected_diag, atol=tol)


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------

def test_all_exports():
    assert set(ss.__all__) == {
        "steadystate", "steadystate_fourier",
        "steadystate_floquet", "pseudo_inverse",
    }


def test_public_callables():
    for name in ss.__all__:
        assert callable(getattr(ss, name))


# ---------------------------------------------------------------------------
# steadystate: input handling
# ---------------------------------------------------------------------------

def test_steadystate_hamiltonian_direct():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops)
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_liouvillian_input():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    rho = ss.steadystate(L)
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_liouvillian_with_c_ops():
    H, c_ops = _two_level()
    L = liouvillian(H)
    rho = ss.steadystate(L, c_ops)
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_non_dissipative_raises():
    with pytest.raises(TypeError):
        ss.steadystate(sigmaz())


def test_steadystate_non_dissipative_raises_no_cops():
    # A Hamiltonian with an empty c_ops list is non-dissipative.
    with pytest.raises(TypeError):
        ss.steadystate(sigmaz(), [])


def test_steadystate_invalid_method():
    H, c_ops = _two_level()
    with pytest.raises(ValueError):
        ss.steadystate(H, c_ops, method="not-a-method")


def test_steadystate_return_info_deprecated():
    H, c_ops = _two_level()
    with pytest.warns(DeprecationWarning):
        ss.steadystate(H, c_ops, return_info=True)


def test_steadystate_mtol_alias():
    H, c_ops = _three_level()
    rho = ss.steadystate(H, c_ops, method="power", mtol=1e-10)
    _assert_steady(rho, [1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# steadystate: methods
# ---------------------------------------------------------------------------

def test_steadystate_eigen():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, method="eigen")
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_eigen_dense():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, method="eigen", sparse=False)
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_svd():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, method="svd")
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_power():
    H, c_ops = _three_level()
    rho = ss.steadystate(H, c_ops, method="power")
    _assert_steady(rho, [1.0, 0.0, 0.0])


def test_steadystate_power_maxiter_failure():
    H, c_ops = _three_level()
    with pytest.raises(Exception):
        ss.steadystate(H, c_ops, method="power", power_maxiter=1)


def test_steadystate_propagator():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, method="propagator")
    _assert_steady(rho, [0.0, 1.0], tol=1e-4)


def test_steadystate_propagator_with_rho():
    H, c_ops = _two_level()
    rho0 = qutip.basis(2, 0).proj()
    rho = ss.steadystate(H, c_ops, method="propagator", rho=rho0)
    _assert_steady(rho, [0.0, 1.0], tol=1e-4)


def test_steadystate_propagator_no_convergence():
    H, c_ops = _two_level()
    with pytest.raises(RuntimeError):
        ss.steadystate(H, c_ops, method="propagator",
                       propagator_max_iter=0)


def test_steadystate_method_solver_split():
    # v4 style "power-gmres" splits into method="power", solver="gmres".
    H, c_ops = _three_level()
    rho = ss.steadystate(H, c_ops, method="power-spsolve")
    _assert_steady(rho, [1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# steadystate: solver / sparse / reordering options
# ---------------------------------------------------------------------------

def test_steadystate_sparse_false():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, sparse=False)
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_sparse_true():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, sparse=True)
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_use_rcm():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, use_rcm=True)
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_use_wbm():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, use_wbm=True)
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_weight():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, weight=1.0)
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_solver_solve():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, solver="solve")
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_solver_spsolve():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, solver="spsolve")
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_solver_lstsq():
    H, c_ops = _two_level()
    rho = ss.steadystate(H, c_ops, solver="lstsq")
    _assert_steady(rho, [0.0, 1.0])


def test_steadystate_solver_mkl_alias():
    H, c_ops = _two_level()
    try:
        rho = ss.steadystate(H, c_ops, solver="mkl")
    except Exception:
        pytest.skip("mkl solver not available")
    else:
        _assert_steady(rho, [0.0, 1.0])


def test_steadystate_use_precond_dense_warns():
    # use_precond on a dense matrix should warn (only sparse solvers).
    H, c_ops = _two_level()
    with pytest.warns(RuntimeWarning):
        ss.steadystate(H, c_ops, solver="solve", use_precond=True)


# ---------------------------------------------------------------------------
# pseudo_inverse
# ---------------------------------------------------------------------------

def test_pseudo_inverse_basic():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = ss.pseudo_inverse(L)
    assert isinstance(R, Qobj)
    assert R.shape == L.shape


def test_pseudo_inverse_with_rhoss():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    rhoss = ss.steadystate(L)
    R = ss.pseudo_inverse(L, rhoss=rhoss)
    assert R.shape == L.shape


def test_pseudo_inverse_w():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = ss.pseudo_inverse(L, w=0.5)
    assert R.shape == L.shape


def test_pseudo_inverse_method_pinv():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = ss.pseudo_inverse(L, method="pinv")
    assert R.shape == L.shape


def test_pseudo_inverse_method_splu():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = ss.pseudo_inverse(L, method="splu")
    assert R.shape == L.shape


def test_pseudo_inverse_method_direct_sparse():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = ss.pseudo_inverse(L, method="direct", sparse=True)
    assert R.shape == L.shape


def test_pseudo_inverse_method_direct_dense():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = ss.pseudo_inverse(L, method="direct", sparse=False)
    assert R.shape == L.shape


def test_pseudo_inverse_use_rcm():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = ss.pseudo_inverse(L, use_rcm=True)
    assert R.shape == L.shape


def test_pseudo_inverse_use_rcm_dense_ignored():
    # use_rcm only applies to CSR data; dense should be a no-op.
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to("dense")
    R = ss.pseudo_inverse(L, method="pinv", use_rcm=True)
    assert R.shape == L.shape


def test_pseudo_inverse_projects_steady_state():
    # The pseudo-inverse should annihilate the steady state projector:
    # Q @ R @ Q == R (R already lives in the Q subspace).
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = ss.pseudo_inverse(L, method="pinv")
    # R should be orthogonal to the steady state: R @ vec(rhoss) ~ 0
    rhoss = ss.steadystate(L)
    vec = operator_to_vector(rhoss)
    out = R * vec
    assert out.norm() < 1e-6


# ---------------------------------------------------------------------------
# steadystate_fourier / steadystate_floquet
# ---------------------------------------------------------------------------

def test_steadystate_fourier():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = ss.steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1) < 1e-6


def test_steadystate_fourier_sparse():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = ss.steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2,
                                 sparse=True)
    assert abs(rho.tr() - 1) < 1e-6


def test_steadystate_fourier_zero_drive_matches_steadystate():
    # With Op_t = 0 the Fourier result should match the plain steady state.
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = 0 * sigmax()
    rho = ss.steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    ref = ss.steadystate(H_0, c_ops)
    assert (rho - ref).norm() < 1e-6


def test_steadystate_floquet_deprecated():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    with pytest.warns(FutureWarning):
        rho = ss.steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert abs(rho.tr() - 1) < 1e-6


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------

def test_permute_rcm_roundtrip():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to("csr")
    b = qutip.core.data.one_element[qutip.core.data.CSR](
        (L.shape[0], 1), (0, 0), 1.0
    )
    Lp, bp, perm = ss._permute_rcm(L.data, b)
    # reverse permutation restores the vector
    rev = ss._reverse_rcm(bp, perm)
    assert rev.shape == b.shape


def test_compute_precond_returns_linear_operator():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to("csr")
    P = ss._compute_precond(L.data, {})
    assert P.shape == L.shape
