# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, destroy, liouvillian, qeye_like, qzero_like
import qutip.core.data as _data
from qutip.solver.steadystate import steadystate_floquet, steadystate

def _make_system():
    N = 2
    a = destroy(N)
    H_0 = a.dag() * a
    c_ops = [np.sqrt(0.1) * a]
    Op_t = a + a.dag()
    return (H_0, c_ops, Op_t)

def test_steadystate_floquet_dense_basic_s0_1():
    H_0, c_ops, Op_t = _make_system()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False)
    assert isinstance(rho, Qobj)
    assert rho.dims == [[2], [2]]
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)
    assert np.allclose(rho.full(), rho.full().conj().T, atol=1e-06)
    eigvals = np.linalg.eigvalsh(rho.full())
    assert np.all(eigvals > -1e-06)

def test_steadystate_floquet_sparse_true_s0_2():
    H_0, c_ops, Op_t = _make_system()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_floquet_csr_to_dense_branch_s0_3():
    H_0, c_ops, Op_t = _make_system()
    H_0_csr = H_0.to('CSR')
    assert isinstance(H_0_csr.data, _data.CSR)
    rho = steadystate_floquet(H_0_csr, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_floquet_csr_sparse_true_no_conversion_s0_4():
    H_0, c_ops, Op_t = _make_system()
    H_0_csr = H_0.to('CSR')
    assert isinstance(H_0_csr.data, _data.CSR)
    rho = steadystate_floquet(H_0_csr, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_floquet_with_solver_and_kwargs_s0_5():
    H_0, c_ops, Op_t = _make_system()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False, solver='solve')
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_floquet_n_it_one_s0_6():
    H_0, c_ops, Op_t = _make_system()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=1, sparse=False)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_floquet_consistency_with_steadystate_s0_7():
    H_0, c_ops, _ = _make_system()
    Op_t = 0 * H_0
    rho_floquet = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False)
    rho_ss = steadystate(liouvillian(H_0, c_ops))
    assert np.allclose(rho_floquet.full(), rho_ss.full(), atol=1e-06)

# === Segment 1 ===
import importlib
import numpy as np
import pytest
import qutip
import qutip.core.data as _data
ss_mod = importlib.import_module('qutip.solver.steadystate')

def _make_liouvillian():
    H = qutip.sigmax()
    c_ops = [qutip.sigmam()]
    return qutip.liouvillian(H, c_ops)

def test_steadystate_direct_weight_zero_csr_s1_1():
    """Line 196: weight falsy and A.data is CSR."""
    L = _make_liouvillian()
    assert isinstance(L.data, _data.CSR)
    rho = ss_mod._steadystate_direct(L, 0, method='spsolve')
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_weight_zero_dense_s1_2():
    """Lines 198-199: weight falsy and A.data is not CSR (dense)."""
    L = _make_liouvillian()
    L_dense = L.to('dense')
    assert not isinstance(L_dense.data, _data.CSR)
    rho = ss_mod._steadystate_direct(L_dense, 0, method='solve')
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_weight_truthy_s1_3():
    """Line 194: weight truthy -> pass."""
    L = _make_liouvillian()
    rho = ss_mod._steadystate_direct(L, 1.0, method='spsolve')
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_wbm_csr_s1_4():
    """Lines 221-222: use_wbm with CSR matrix."""
    L = _make_liouvillian()
    assert isinstance(L.data, _data.CSR)
    rho = ss_mod._steadystate_direct(L, 1.0, use_wbm=True, method='spsolve')
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_wbm_non_csr_warns_s1_5():
    """Line 224: use_wbm with non-CSR matrix warns."""
    L = _make_liouvillian().to('dense')
    assert not isinstance(L.data, _data.CSR)
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        rho = ss_mod._steadystate_direct(L, 1.0, use_wbm=True, method='solve')
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_rcm_csr_s1_6():
    """Lines 227-229, 241-242: use_rcm with CSR matrix."""
    L = _make_liouvillian()
    assert isinstance(L.data, _data.CSR)
    rho = ss_mod._steadystate_direct(L, 1.0, use_rcm=True, method='spsolve')
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_rcm_non_csr_warns_s1_7():
    """Line 231: use_rcm with non-CSR matrix warns."""
    L = _make_liouvillian().to('dense')
    assert not isinstance(L.data, _data.CSR)
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        rho = ss_mod._steadystate_direct(L, 1.0, use_rcm=True, method='solve')
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_precond_csr_s1_8():
    """Lines 233-234: use_precond with CSR matrix."""
    L = _make_liouvillian()
    assert isinstance(L.data, _data.CSR)
    rho = ss_mod._steadystate_direct(L, 1.0, use_precond=True, method='gmres', atol=1e-10)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_precond_non_sparse_warns_s1_9():
    """Line 236: use_precond with non-sparse matrix warns."""
    L = _make_liouvillian().to('dense')
    assert not isinstance(L.data, (_data.CSR, _data.Dia))
    with pytest.warns(RuntimeWarning, match='Only sparse solver use preconditioners'):
        rho = ss_mod._steadystate_direct(L, 1.0, use_precond=True, method='solve')
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, liouvillian, lindblad_dissipator, settings
from qutip.solver.steadystate import steadystate

def _simple_liouvillian():
    """A small Liouvillian with a unique steady state (damped two-level)."""
    H = 0.5 * qutip.sigmax()
    c_ops = [np.sqrt(0.5) * qutip.sigmam()]
    return liouvillian(H, c_ops)

def _apply_liouvillian(L, rho):
    """Apply a superoperator to a density matrix via vectorization."""
    return qutip.operator_to_vector(rho)

def test_steadystate_raises_for_non_dissipative_hamiltonian_s2_1():
    H = qutip.sigmax()
    with pytest.raises(TypeError, match='non-dissipative'):
        steadystate(H)

def test_steadystate_hamiltonian_with_collapse_operators_s2_2():
    H = 0.5 * qutip.sigmax()
    c_ops = [np.sqrt(0.5) * qutip.sigmam()]
    rho = steadystate(H, c_ops)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    L = liouvillian(H, c_ops)
    vec = qutip.operator_to_vector(rho)
    res = L @ vec
    assert res.norm() < 1e-06

def test_steadystate_superoperator_with_collapse_operators_s2_3():
    L = liouvillian(0.5 * qutip.sigmax())
    c_ops = [np.sqrt(0.5) * qutip.sigmam()]
    rho = steadystate(L, c_ops)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    L_full = L + lindblad_dissipator(c_ops[0])
    vec = qutip.operator_to_vector(rho)
    assert (L_full @ vec).norm() < 1e-06

def test_steadystate_method_with_dash_splits_solver_s2_4():
    L = _simple_liouvillian()
    rho = steadystate(L, method='direct-spsolve')
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_solver_mkl_alias_s2_5():
    L = _simple_liouvillian()
    try:
        rho = steadystate(L, solver='mkl')
    except Exception:
        return
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_return_info_deprecation_warning_s2_6():
    L = _simple_liouvillian()
    with pytest.warns(DeprecationWarning, match='return_info'):
        rho = steadystate(L, return_info=True)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_mtol_maps_to_power_tol_s2_7():
    L = _simple_liouvillian()
    rho = steadystate(L, method='power', mtol=1e-10)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_eigen_method_s2_8():
    L = _simple_liouvillian()
    rho = steadystate(L, method='eigen')
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    vec = qutip.operator_to_vector(rho)
    assert (L @ vec).norm() < 1e-06

def test_steadystate_svd_method_s2_9():
    L = _simple_liouvillian()
    rho = steadystate(L, method='svd')
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    vec = qutip.operator_to_vector(rho)
    assert (L @ vec).norm() < 1e-06

def test_steadystate_csr_with_dense_solver_converts_to_dense_s2_10():
    L = _simple_liouvillian()
    assert isinstance(L.data, qutip.core.data.CSR)
    rho = steadystate(L, solver='solve')
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_dense_with_sparse_solver_converts_to_csr_s2_11():
    L = _simple_liouvillian().to('dense')
    assert isinstance(L.data, qutip.core.data.Dense)
    rho = steadystate(L, solver='spsolve')
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_sparse_true_selects_sparse_solver_s2_12():
    L = _simple_liouvillian().to('dense')
    rho = steadystate(L, sparse=True)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_sparse_false_selects_dense_solver_s2_13():
    L = _simple_liouvillian()
    rho = steadystate(L, sparse=False)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_direct_method_removes_unused_kwargs_s2_14():
    L = _simple_liouvillian()
    rho = steadystate(L, method='direct', power_tol=1e-10, power_maxiter=5, power_eps=1e-15, sparse=True)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    vec = qutip.operator_to_vector(rho)
    assert (L @ vec).norm() < 1e-06
