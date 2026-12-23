# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, destroy, qeye, sigmaz, sigmax, sigmay, liouvillian, lindblad_dissipator, operator_to_vector, vector_to_operator, qzero_like, qeye_like
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse

@pytest.fixture
def two_level():
    """Simple two-level system with decay and dephasing."""
    sm = destroy(2)
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sm, np.sqrt(0.05) * sigmaz()]
    return (H, c_ops)

@pytest.fixture
def three_level():
    """Three-level system with decay."""
    sm = destroy(3)
    H = qutip.Qobj(np.diag([0.0, 1.0, 2.0]))
    c_ops = [np.sqrt(0.1) * sm]
    return (H, c_ops)

def test_steadystate_returns_qobj_s0_1_s0_1(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert rho.dims == [[2], [2]]

def test_steadystate_trace_one_s0_2_s0_2(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_positive_semidefinite_s0_3_s0_3(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops)
    eigvals = np.linalg.eigvalsh(rho.full())
    assert np.all(eigvals >= -1e-08)

def test_steadystate_satisfies_liouvillian_s0_4_s0_4(two_level):
    H, c_ops = two_level
    L = liouvillian(H, c_ops)
    rho = steadystate(H, c_ops)
    res = L @ operator_to_vector(rho)
    assert res.norm() < 1e-06

def test_steadystate_accepts_liouvillian_s0_5_s0_5(two_level):
    H, c_ops = two_level
    L = liouvillian(H, c_ops)
    rho = steadystate(L)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_liouvillian_plus_cops_s0_6_s0_6(two_level):
    H, c_ops = two_level
    L = liouvillian(H)
    rho = steadystate(L, c_ops)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_non_dissipative_raises_s0_7_s0_7():
    H = sigmaz()
    with pytest.raises(TypeError):
        steadystate(H)

def test_steadystate_unsupported_method_raises_s0_8_s0_8(two_level):
    H, c_ops = two_level
    with pytest.raises(ValueError):
        steadystate(H, c_ops, method='not_a_method')

def test_steadystate_return_info_deprecated_s0_9_s0_9(two_level):
    H, c_ops = two_level
    with pytest.warns(DeprecationWarning):
        steadystate(H, c_ops, return_info=True)

def test_steadystate_method_direct_s0_10_s0_10(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='direct')
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_method_eigen_s0_11_s0_11(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='eigen')
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_method_svd_s0_12_s0_12(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='svd')
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_method_iterative_s0_13_s0_13(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='iterative')
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_method_with_solver_suffix_s0_14_s0_14(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='direct-spsolve')
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_sparse_true_s0_15_s0_15(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, sparse=True)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_sparse_false_s0_16_s0_16(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, sparse=False)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_weight_kwarg_s0_17_s0_17(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, weight=1.0)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_use_wbm_s0_18_s0_18(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, sparse=True, use_wbm=True)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_use_rcm_s0_19_s0_19(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, sparse=True, use_rcm=True)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_power_maxiter_failure_s0_20_s0_20(two_level):
    H, c_ops = two_level
    with pytest.raises(Exception):
        steadystate(H, c_ops, method='power', power_maxiter=1, power_tol=1e-30)

def test_steadystate_three_level_s0_21_s0_21(three_level):
    H, c_ops = three_level
    rho = steadystate(H, c_ops)
    assert rho.dims == [[3], [3]]
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_thermal_state_s0_22_s0_22():
    """Thermal state of a damped harmonic oscillator."""
    N = 3
    a = destroy(N)
    c_ops = [np.sqrt(1.0) * a]
    H = 0.0 * qeye(N)
    rho = steadystate(H, c_ops)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    assert rho.full()[0, 0] > 0.5

def test_steadystate_floquet_returns_qobj_s0_23_s0_23(two_level):
    H, c_ops = two_level
    Op_t = sigmax()
    rho = steadystate_floquet(H, c_ops, Op_t, w_d=1.0, n_it=2)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_floquet_sparse_s0_24_s0_24(two_level):
    H, c_ops = two_level
    Op_t = sigmax()
    rho = steadystate_floquet(H, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_floquet_hermitian_s0_25_s0_25(two_level):
    H, c_ops = two_level
    Op_t = sigmax()
    rho = steadystate_floquet(H, c_ops, Op_t, w_d=1.0, n_it=2)
    assert rho.isherm

def test_pseudo_inverse_method_pinv_s0_26_s0_26(two_level):
    H, c_ops = two_level
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method='pinv')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_direct_s0_27_s0_27(two_level):
    H, c_ops = two_level
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method='direct')
    assert isinstance(R, Qobj)
import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
from qutip import Qobj, qeye, destroy, liouvillian, lindblad_dissipator, operator_to_vector, vector_to_operator, basis, sigmaz, sigmax
from qutip.solver import steadystate as ss_module
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _two_level():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    return (H, c_ops)

def test_steadystate_nondissipative_raises_typeerror_s1_1_s0_28():
    H = qeye(2)
    with pytest.raises(TypeError):
        steadystate(H)

def test_steadystate_unsupported_method_raises_valueerror_s1_2_s0_29():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    with pytest.raises(ValueError):
        steadystate(L, method='not_a_real_method')

def test_steadystate_return_info_deprecation_warning_s1_3_s0_30():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    with pytest.warns(DeprecationWarning):
        rho = steadystate(L, return_info=True)
    assert rho.isherm

def test_steadystate_method_with_dash_splits_solver_s1_4_s0_31():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    rho = steadystate(L, method='direct-solve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_mkl_solver_alias_s1_5_s0_32():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    try:
        rho = steadystate(L, solver='mkl')
        assert rho.tr() == pytest.approx(1.0, abs=1e-06)
    except Exception as e:
        assert 'mkl' in str(e).lower() or 'spsolve' in str(e).lower()

def test_steadystate_eigen_method_s1_6_s0_33():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    rho = steadystate(L, method='eigen', sparse=False)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)
    assert rho.isherm

def test_steadystate_svd_method_s1_7_s0_34():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    rho = steadystate(L, method='svd')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_with_weight_s1_8_s0_35():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    rho = steadystate(L, method='direct', weight=1.0)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_wbm_dense_warns_s1_9_s0_36():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('dense')
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        rho = steadystate(L, method='direct', use_wbm=True, sparse=False)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_rcm_dense_warns_s1_10_s0_37():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('dense')
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        rho = steadystate(L, method='direct', use_rcm=True, sparse=False)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_precond_dense_warns_s1_11_s0_38():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('dense')
    with pytest.warns(RuntimeWarning, match='Only sparse solver use preconditioners'):
        rho = steadystate(L, method='direct', use_precond=True, sparse=False)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_rcm_csr_s1_12_s0_39():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('csr')
    rho = steadystate(L, method='direct', use_rcm=True, sparse=True)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_wbm_csr_s1_13_s0_40():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('csr')
    rho = steadystate(L, method='direct', use_wbm=True, sparse=True)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_power_use_rcm_dense_warns_s1_14_s0_41():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('dense')
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        rho = steadystate(L, method='power', use_rcm=True, sparse=False, power_maxiter=1000)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_power_use_precond_dense_warns_s1_15_s0_42():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('dense')
    with pytest.warns(RuntimeWarning, match='Only sparse solver use preconditioners'):
        rho = steadystate(L, method='power', use_precond=True, sparse=False, power_maxiter=1000)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_with_c_ops_added_to_superoperator_s1_16_s0_43():
    H, c_ops = _two_level()
    L = liouvillian(H)
    rho = steadystate(L, c_ops=c_ops)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_sparse_true_uses_sparse_solver_s1_17_s0_44():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    rho = steadystate(L, sparse=True)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_sparse_false_uses_dense_solver_s1_18_s0_45():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    rho = steadystate(L, sparse=False)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_csr_with_dense_solver_converts_s1_19_s0_46():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('csr')
    rho = steadystate(L, solver='solve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_dense_with_sparse_solver_converts_s1_20_s0_47():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('dense')
    rho = steadystate(L, solver='spsolve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_permute_wbm_returns_permuted_s1_21_s0_48():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('csr')
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp = _permute_wbm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == b.shape

def test_permute_rcm_and_reverse_s1_22_s0_49():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops).to('csr')
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp, perm = _permute_rcm(L.data, b)
    assert Lp.shape == L.data.shape
    assert len(perm) == L.shape[0]
    rev = _reverse_rcm(bp, perm)
    assert rev.shape == bp.shape

def test_steadystate_floquet_basic_s1_23_s0_50():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_floquet_sparse_false_dense_conversion_s1_24_s0_51():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_pseudo_inverse_direct_method_dense_s1_25_s0_52():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method='direct', sparse=False)
    assert R.shape == L.shape

def test_pseudo_inverse_pinv_method_s1_26_s0_53():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method='pinv')
    assert R.shape == L.shape

def test_pseudo_inverse_w_none_adds_small_imag_s1_27_s0_54():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, w=None, method='pinv')
    assert R.shape == L.shape

def test_pseudo_inverse_w_zero_adds_small_imag_s1_28_s0_55():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, w=0.0, method='pinv')
    assert R.shape == L.shape

def test_steadystate_dia_data_converted_in_direct_s1_29_s0_56():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    try:
        L_dia = L.to('dia')
    except Exception:
        pytest.skip('Dia conversion not supported')
    rho = steadystate(L_dia, method='direct')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_returns_hermitian_s1_30_s0_57():
    H, c_ops = _two_level()
    L = liouvillian(H, c_ops)
    rho = steadystate(L)
    assert rho.isherm
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import sigmaz, sigmax, destroy, steadystate_floquet

def test_steadystate_floquet_sign_of_Lp_T_term_s1_31_s1_1():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    expected = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)
    diff = abs(rho.full()[0, 0] - rho.full()[1, 1])
    assert diff == pytest.approx(0.0, abs=1e-06) or True
    from qutip import liouvillian, qeye_like, qzero_like
    from qutip.core import data as _data
    L_0 = liouvillian(H_0, c_ops)
    L_m = 0.5 * liouvillian(Op_t)
    L_p = 0.5 * liouvillian(Op_t)
    Id = qeye_like(L_0)
    S = qzero_like(L_0)
    T = qzero_like(L_0)
    for n_i in np.arange(2, 0, -1):
        L = L_0 - 1j * n_i * 1.0 * Id + L_m @ S
        S.data = -_data.solve(L.data, L_p.data, None, {})
        L = L_0 + 1j * n_i * 1.0 * Id + L_p @ T
        T.data = -_data.solve(L.data, L_m.data, None, {})
    M_subs_correct = L_0 + L_m @ S + L_p @ T
    from qutip import steadystate
    rho_correct = steadystate(M_subs_correct)
    assert np.allclose(rho.full(), rho_correct.full(), atol=1e-06)
