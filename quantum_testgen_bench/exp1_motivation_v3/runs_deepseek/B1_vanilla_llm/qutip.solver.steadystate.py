import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, destroy, liouvillian
from qutip.solver.steadystate import (
    steadystate,
    steadystate_fourier,
    steadystate_floquet,
    pseudo_inverse,
)


def _simple_system():
    """Two-level system with decay: H = 0, c_ops = [sqrt(gamma) sigma-]."""
    gamma = 0.1
    c_ops = [np.sqrt(gamma) * destroy(2)]
    H = 0 * qeye(2)
    return H, c_ops


def _driven_system():
    """Coherently driven two-level system with decay."""
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    return H, c_ops


def test_steadystate_direct_returns_qobj():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops)
    assert isinstance(rho, Qobj)
    assert rho.dims == [[2], [2]]
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-8


def test_steadystate_direct_ground_state():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops)
    expected = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert (rho - expected).norm() < 1e-6


def test_steadystate_svd_method():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, method="svd")
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6
    expected = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert (rho - expected).norm() < 1e-6


def test_steadystate_power_method():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, method="power")
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6
    expected = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert (rho - expected).norm() < 1e-6


def test_steadystate_propagator_method():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, method="propagator")
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6
    expected = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert (rho - expected).norm() < 1e-4


def test_steadystate_accepts_liouvillian():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    rho = steadystate(L)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-8


def test_steadystate_liouvillian_with_c_ops():
    H, c_ops = _simple_system()
    L = liouvillian(H)
    rho = steadystate(L, c_ops)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-8


def test_steadystate_non_dissipative_raises():
    H = sigmaz()
    with pytest.raises(TypeError):
        steadystate(H)


def test_steadystate_invalid_method_raises():
    H, c_ops = _simple_system()
    with pytest.raises(ValueError):
        steadystate(H, c_ops, method="not_a_method")


def test_steadystate_method_with_solver_suffix():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, method="direct-spsolve")
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6


def test_steadystate_return_info_deprecation():
    H, c_ops = _simple_system()
    with pytest.warns(DeprecationWarning):
        steadystate(H, c_ops, return_info=True)


def test_steadystate_mtol_maps_to_power_tol():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, method="power", mtol=1e-10)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6


def test_steadystate_sparse_true():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, sparse=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6


def test_steadystate_sparse_false():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, sparse=False)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6


def test_steadystate_use_wbm():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, method="direct", use_wbm=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6


def test_steadystate_use_rcm():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, method="direct", use_rcm=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6


def test_steadystate_use_precond():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, method="direct", use_precond=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6


def test_steadystate_weight_argument():
    H, c_ops = _simple_system()
    rho = steadystate(H, c_ops, method="direct", weight=1.0)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6


def test_steadystate_fourier_basic():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-4


def test_steadystate_fourier_sparse():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-4


def test_steadystate_floquet_deprecated():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    Op_t = sigmax()
    with pytest.warns(FutureWarning):
        rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-4


def test_pseudo_inverse_basic():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L)
    assert isinstance(R, Qobj)
    assert R.dims == L.dims


def test_pseudo_inverse_with_rhoss():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    rhoss = steadystate(L)
    R = pseudo_inverse(L, rhoss=rhoss)
    assert isinstance(R, Qobj)
    assert R.dims == L.dims


def test_pseudo_inverse_with_w():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, w=0.5)
    assert isinstance(R, Qobj)
    assert R.dims == L.dims


def test_pseudo_inverse_method_pinv():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method="pinv")
    assert isinstance(R, Qobj)
    assert R.dims == L.dims


def test_pseudo_inverse_method_splu():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method="splu")
    assert isinstance(R, Qobj)
    assert R.dims == L.dims


def test_pseudo_inverse_method_spilu():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method="spilu")
    assert isinstance(R, Qobj)
    assert R.dims == L.dims


def test_pseudo_inverse_use_rcm():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method="splu", use_rcm=True)
    assert isinstance(R, Qobj)
    assert R.dims == L.dims


def test_pseudo_inverse_direct_method():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method="direct")
    assert isinstance(R, Qobj)
    assert R.dims == L.dims


def test_pseudo_inverse_sparse_kwarg():
    H, c_ops = _simple_system()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method="direct", sparse=True)
    assert isinstance(R, Qobj)
    assert R.dims == L.dims


def test_steadystate_three_level():
    gamma1 = 0.1
    c_ops = [np.sqrt(gamma1) * destroy(3)]
    H = 0 * qeye(3)
    rho = steadystate(H, c_ops)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6
    expected = Qobj(np.diag([1.0, 0.0, 0.0]))
    assert (rho - expected).norm() < 1e-6


def test_steadystate_hamiltonian_nonzero():
    H, c_ops = _driven_system()
    rho = steadystate(H, c_ops)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-6
    assert rho.isherm


def test_steadystate_consistency_across_methods():
    H, c_ops = _driven_system()
    rho_direct = steadystate(H, c_ops, method="direct")
    rho_svd = steadystate(H, c_ops, method="svd")
    assert (rho_direct - rho_svd).norm() < 1e-5


def test_steadystate_power_maxiter_failure():
    H, c_ops = _driven_system()
    with pytest.raises(Exception):
        steadystate(H, c_ops, method="power", power_maxiter=1, power_tol=1e-30)


def test_steadystate_propagator_max_iter_failure():
    H, c_ops = _driven_system()
    with pytest.raises(RuntimeError):
        steadystate(
            H, c_ops, method="propagator",
            propagator_max_iter=1, propagator_tol=1e-30,
        )


def test_steadystate_fourier_returns_hermitian():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-4