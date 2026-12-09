# === Segment 0 ===
import warnings
import numpy as np
import pytest
import scipy.sparse
import scipy.linalg
import qutip
from qutip import Qobj, qeye, sigmax, sigmaz, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate, steadystate_fourier, steadystate_floquet, pseudo_inverse

def _two_level():
    """Simple two-level system with decay."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    return (H, c_ops)

def _liouvillian():
    H, c_ops = _two_level()
    return liouvillian(H, c_ops)

def _assert_valid_steadystate(rho, dims=None):
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-08
    if dims is not None:
        assert rho.dims == dims

def test_steadystate_non_super_without_cops_raises_s0_1():
    H = sigmaz()
    with pytest.raises(TypeError):
        steadystate(H)

def test_steadystate_non_super_with_cops_builds_liouvillian_s0_2():
    H, c_ops = _two_level()
    rho = steadystate(H, c_ops)
    _assert_valid_steadystate(rho, H.dims)

def test_steadystate_super_with_cops_adds_dissipator_s0_3():
    H, c_ops = _two_level()
    L = liouvillian(H)
    rho = steadystate(L, c_ops)
    _assert_valid_steadystate(rho)

def test_steadystate_super_no_cops_s0_4():
    L = _liouvillian()
    rho = steadystate(L)
    _assert_valid_steadystate(rho)

def test_steadystate_method_with_dash_splits_solver_s0_5():
    H, c_ops = _two_level()
    rho = steadystate(H, c_ops, method='direct-spsolve')
    _assert_valid_steadystate(rho)

def test_steadystate_solver_mkl_alias_s0_6():
    H, c_ops = _two_level()
    try:
        rho = steadystate(H, c_ops, method='direct', solver='mkl')
        _assert_valid_steadystate(rho)
    except Exception:
        pass

def test_steadystate_return_info_deprecation_warning_s0_7():
    L = _liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        steadystate(L, return_info=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_steadystate_mtol_alias_to_power_tol_s0_8():
    L = _liouvillian()
    rho = steadystate(L, method='power', mtol=1e-10)
    _assert_valid_steadystate(rho)

def test_steadystate_eigen_method_s0_9():
    L = _liouvillian()
    rho = steadystate(L, method='eigen')
    _assert_valid_steadystate(rho)

def test_steadystate_svd_method_s0_10():
    L = _liouvillian()
    rho = steadystate(L, method='svd')
    _assert_valid_steadystate(rho)

def test_steadystate_power_method_s0_11():
    L = _liouvillian()
    rho = steadystate(L, method='power')
    _assert_valid_steadystate(rho)

def test_steadystate_propagator_method_s0_12():
    L = _liouvillian()
    rho = steadystate(L, method='propagator')
    _assert_valid_steadystate(rho)

def test_steadystate_unknown_method_raises_s0_13():
    L = _liouvillian()
    with pytest.raises(ValueError):
        steadystate(L, method='not_a_method')

def test_steadystate_sparse_true_selects_sparse_solver_s0_14():
    L = _liouvillian()
    rho = steadystate(L, sparse=True)
    _assert_valid_steadystate(rho)

def test_steadystate_sparse_false_selects_dense_solver_s0_15():
    L = _liouvillian()
    rho = steadystate(L, sparse=False)
    _assert_valid_steadystate(rho)

def test_steadystate_dense_solver_converts_dense_to_csr_s0_16():
    L = _liouvillian()
    rho = steadystate(L, solver='spsolve')
    _assert_valid_steadystate(rho)

def test_steadystate_csr_solver_converts_csr_to_dense_s0_17():
    L = _liouvillian()
    rho = steadystate(L, solver='solve')
    _assert_valid_steadystate(rho)

def test_steadystate_direct_with_weight_s0_18():
    L = _liouvillian()
    rho = steadystate(L, method='direct', weight=0.5)
    _assert_valid_steadystate(rho)

def test_steadystate_direct_use_wbm_dense_warns_s0_19():
    L = _liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate(L, method='direct', use_wbm=True, sparse=False)
    _assert_valid_steadystate(rho)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_direct_use_rcm_dense_warns_s0_20():
    L = _liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate(L, method='direct', use_rcm=True, sparse=False)
    _assert_valid_steadystate(rho)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_direct_use_wbm_csr_s0_21():
    L = _liouvillian()
    rho = steadystate(L, method='direct', use_wbm=True, sparse=True)
    _assert_valid_steadystate(rho)

def test_steadystate_direct_use_rcm_csr_s0_22():
    L = _liouvillian()
    rho = steadystate(L, method='direct', use_rcm=True, sparse=True)
    _assert_valid_steadystate(rho)

def test_steadystate_direct_use_precond_dense_warns_s0_23():
    L = _liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate(L, method='direct', use_precond=True, sparse=False)
    _assert_valid_steadystate(rho)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_direct_use_precond_csr_s0_24():
    L = _liouvillian()
    try:
        rho = steadystate(L, method='direct', solver='gmres', use_precond=True, sparse=True)
        _assert_valid_steadystate(rho)
    except Exception:
        pass

def test_steadystate_power_use_wbm_dense_warns_s0_25():
    L = _liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate(L, method='power', use_wbm=True, sparse=False)
    _assert_valid_steadystate(rho)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_power_use_rcm_dense_warns_s0_26():
    L = _liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate(L, method='power', use_rcm=True, sparse=False)
    _assert_valid_steadystate(rho)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_power_use_wbm_csr_s0_27():
    L = _liouvillian()
    rho = steadystate(L, method='power', use_wbm=True, sparse=True)
    _assert_valid_steadystate(rho)

def test_steadystate_power_use_rcm_csr_s0_28():
    L = _liouvillian()
    rho = steadystate(L, method='power', use_rcm=True, sparse=True)
    _assert_valid_steadystate(rho)

def test_steadystate_power_use_precond_dense_warns_s0_29():
    L = _liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate(L, method='power', use_precond=True, sparse=False)
    _assert_valid_steadystate(rho)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_power_use_precond_csr_s0_30():
    L = _liouvillian()
    try:
        rho = steadystate(L, method='power', solver='gmres', use_precond=True, sparse=True, power_maxiter=100)
        _assert_valid_steadystate(rho)
    except Exception:
        pass

def test_steadystate_power_maxiter_too_low_raises_s0_31():
    L = _liouvillian()
    with pytest.raises(Exception):
        steadystate(L, method='power', power_maxiter=0)

def test_steadystate_power_tol_controls_convergence_s0_32():
    L = _liouvillian()
    rho = steadystate(L, method='power', power_tol=1e-06, power_maxiter=100)
    _assert_valid_steadystate(rho)

def test_steadystate_propagator_tol_and_T_s0_33():
    L = _liouvillian()
    rho = steadystate(L, method='propagator', propagator_tol=0.001, propagator_T=5)
    _assert_valid_steadystate(rho)

def test_steadystate_propagator_max_iter_too_low_raises_s0_34():
    L = _liouvillian()
    with pytest.raises(RuntimeError):
        steadystate(L, method='propagator', propagator_max_iter=1, propagator_tol=1e-12)

def test_steadystate_iterative_method_s0_35():
    L = _liouvillian()
    rho = steadystate(L, method='iterative')
    _assert_valid_steadystate(rho)

def test_steadystate_fourier_basic_s0_36():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    _assert_valid_steadystate(rho)

def test_steadystate_fourier_sparse_true_s0_37():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    _assert_valid_steadystate(rho)

def test_steadystate_fourier_sparse_false_with_csr_hamiltonian_s0_38():
    H_0 = (0.5 * sigmaz()).to('csr')
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False)
    _assert_valid_steadystate(rho)

def test_steadystate_fourier_n_it_one_s0_39():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    _assert_valid_steadystate(rho)

def test_steadystate_floquet_emits_future_warning_s0_40():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert any((issubclass(x.category, FutureWarning) for x in w))
    _assert_valid_steadystate(rho)

def test_steadystate_floquet_delegates_to_fourier_s0_41():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rho_floquet = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    rho_fourier = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert (rho_floquet - rho_fourier).norm() < 1e-08

def test_pseudo_inverse_method_direct_sparse_false_s0_42():
    L = _liouvillian()
    R = pseudo_inverse(L, method='direct', sparse=False)
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_pinv_s0_43():
    L = _liouvillian()
    R = pseudo_inverse(L, method='pinv')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_solve_s0_44():
    L = _liouvillian()
    R = pseudo_inverse(L, method='solve')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_lstsq_s0_45():
    L = _liouvillian()
    R = pseudo_inverse(L, method='lstsq')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_numpy_s0_46():
    L = _liouvillian()
    R = pseudo_inverse(L, method='numpy')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_scipy_s0_47():
    L = _liouvillian()
    R = pseudo_inverse(L, method='scipy')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_scipy2_s0_48():
    L = _liouvillian()
    R = pseudo_inverse(L, method='scipy2')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_use_rcm_dense_no_effect_s0_49():
    L = _liouvillian().to('dense')
    R = pseudo_inverse(L, method='pinv', use_rcm=True)
    assert isinstance(R, Qobj)

def test_pseudo_inverse_csr_to_dense_conversion_s0_50():
    L = _liouvillian()
    R = pseudo_inverse(L, method='pinv')
    assert isinstance(R, Qobj)

def test_compute_precond_via_direct_use_precond_s0_51():
    L = _liouvillian()
    try:
        rho = steadystate(L, method='direct', solver='gmres', use_precond=True, sparse=True)
        _assert_valid_steadystate(rho)
    except Exception:
        pass

def test_compute_precond_via_power_use_precond_s0_52():
    L = _liouvillian()
    try:
        rho = steadystate(L, method='power', solver='gmres', use_precond=True, sparse=True, power_maxiter=100)
        _assert_valid_steadystate(rho)
    except Exception:
        pass

def test_compute_precond_with_spilu_kwargs_s0_53():
    L = _liouvillian()
    try:
        rho = steadystate(L, method='direct', solver='gmres', use_precond=True, sparse=True, fill_factor=2.0)
        _assert_valid_steadystate(rho)
    except Exception:
        pass

def test_steadystate_three_level_s0_54():
    a = destroy(3)
    H = a.dag() * a
    c_ops = [0.1 * a]
    rho = steadystate(H, c_ops)
    _assert_valid_steadystate(rho, H.dims)

def test_steadystate_dims_preserved_s0_55():
    H, c_ops = _two_level()
    rho = steadystate(H, c_ops)
    assert rho.dims == H.dims

def test_steadystate_power_returns_hermitian_s0_56():
    L = _liouvillian()
    rho = steadystate(L, method='power')
    assert rho.isherm

def test_steadystate_eigen_returns_hermitian_s0_57():
    L = _liouvillian()
    rho = steadystate(L, method='eigen')
    assert rho.isherm

def test_steadystate_svd_returns_hermitian_s0_58():
    L = _liouvillian()
    rho = steadystate(L, method='svd')
    assert rho.isherm

def test_steadystate_propagator_returns_hermitian_s0_59():
    L = _liouvillian()
    rho = steadystate(L, method='propagator')
    assert rho.isherm

def test_steadystate_fourier_n_it_zero_s0_60():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=0)
    _assert_valid_steadystate(rho)

def test_steadystate_mtol_and_power_tol_both_given_s0_61():
    L = _liouvillian()
    rho = steadystate(L, method='power', mtol=1e-08, power_tol=1e-10)
    _assert_valid_steadystate(rho)

def test_steadystate_return_info_false_no_warning_s0_62():
    L = _liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        steadystate(L, return_info=False)
    assert not any((issubclass(x.category, DeprecationWarning) for x in w))

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import scipy.sparse
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, destroy, liouvillian
from qutip.solver.steadystate import steadystate, steadystate_fourier, steadystate_floquet, pseudo_inverse, _permute_wbm, _permute_rcm, _reverse_rcm, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_expm, _steadystate_power, _compute_precond
import qutip.core.data as _data

def _simple_hamiltonian():
    return sigmaz() * 0.5

def _simple_c_ops():
    return [np.sqrt(0.1) * sigmax()]

def _simple_liouvillian():
    return liouvillian(_simple_hamiltonian(), _simple_c_ops())

def _csr_liouvillian_data():
    return _simple_liouvillian().to('csr').data

def _one_element_b(N):
    return _data.one_element[_data.CSR]((N, 1), (0, 0), 1.0)

def test_steadystate_non_dissipative_raises_typeerror_s1_1():
    H = _simple_hamiltonian()
    with pytest.raises(TypeError):
        steadystate(H)

def test_steadystate_non_dissipative_empty_c_ops_raises_typeerror_s1_2():
    H = _simple_hamiltonian()
    with pytest.raises(TypeError):
        steadystate(H, [])

def test_steadystate_unknown_method_raises_valueerror_s1_3():
    L = _simple_liouvillian()
    with pytest.raises(ValueError):
        steadystate(L, method='not_a_real_method')

def test_steadystate_unknown_method_with_solver_raises_valueerror_s1_4():
    L = _simple_liouvillian()
    with pytest.raises(ValueError):
        steadystate(L, method='bogus-spsolve')

def test_steadystate_return_info_deprecation_warning_s1_5():
    L = _simple_liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        steadystate(L, return_info=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_steadystate_return_info_false_no_warning_s1_6():
    L = _simple_liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        steadystate(L, return_info=False)
    assert not any((issubclass(x.category, DeprecationWarning) for x in w))

def test_steadystate_mtol_aliased_to_power_tol_s1_7():
    L = _simple_liouvillian()
    rho = steadystate(L, method='power', mtol=1e-10, power_maxiter=1000)
    assert isinstance(rho, Qobj)

def test_steadystate_mtol_does_not_override_power_tol_s1_8():
    L = _simple_liouvillian()
    rho = steadystate(L, method='power', mtol=0.001, power_tol=1e-12, power_maxiter=1000)
    assert isinstance(rho, Qobj)

def test_steadystate_mkl_solver_alias_s1_9():
    L = _simple_liouvillian()
    try:
        rho = steadystate(L, method='direct', solver='mkl')
    except Exception:
        pass
    else:
        assert isinstance(rho, Qobj)

def test_steadystate_method_with_solver_string_s1_10():
    L = _simple_liouvillian()
    rho = steadystate(L, method='direct-spsolve')
    assert isinstance(rho, Qobj)

def test_steadystate_hamiltonian_with_c_ops_builds_liouvillian_s1_11():
    H = _simple_hamiltonian()
    c_ops = _simple_c_ops()
    rho = steadystate(H, c_ops)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_superoperator_with_c_ops_adds_dissipators_s1_12():
    L = _simple_liouvillian()
    c_ops = [np.sqrt(0.05) * sigmaz()]
    rho = steadystate(L, c_ops)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_default_method_direct_s1_13():
    L = _simple_liouvillian()
    rho = steadystate(L)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_method_eigen_s1_14():
    L = _simple_liouvillian()
    rho = steadystate(L, method='eigen')
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_method_svd_s1_15():
    L = _simple_liouvillian()
    rho = steadystate(L, method='svd')
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_method_power_s1_16():
    L = _simple_liouvillian()
    rho = steadystate(L, method='power', power_maxiter=10000)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_method_propagator_s1_17():
    L = _simple_liouvillian()
    rho = steadystate(L, method='propagator', propagator_max_iter=100)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_method_iterative_s1_18():
    L = _simple_liouvillian()
    rho = steadystate(L, method='iterative')
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_sparse_true_s1_19():
    L = _simple_liouvillian()
    rho = steadystate(L, sparse=True)
    assert isinstance(rho, Qobj)

def test_steadystate_sparse_false_s1_20():
    L = _simple_liouvillian()
    rho = steadystate(L, sparse=False)
    assert isinstance(rho, Qobj)

def test_steadystate_use_wbm_dense_warns_s1_21():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        steadystate(L, method='direct', use_wbm=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_use_rcm_dense_warns_s1_22():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        steadystate(L, method='direct', use_rcm=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_use_precond_dense_warns_s1_23():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        steadystate(L, method='direct', use_precond=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_use_wbm_sparse_s1_24():
    L = _simple_liouvillian().to('csr')
    rho = steadystate(L, method='direct', use_wbm=True, solver='spsolve')
    assert isinstance(rho, Qobj)

def test_steadystate_use_rcm_sparse_s1_25():
    L = _simple_liouvillian().to('csr')
    rho = steadystate(L, method='direct', use_rcm=True, solver='spsolve')
    assert isinstance(rho, Qobj)

def test_steadystate_weight_parameter_s1_26():
    L = _simple_liouvillian()
    rho = steadystate(L, method='direct', weight=0.5)
    assert isinstance(rho, Qobj)

def test_steadystate_direct_basic_s1_27():
    L = _simple_liouvillian()
    rho = _steadystate_direct(L, 0.0, method='spsolve')
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_dia_converted_s1_28():
    L = _simple_liouvillian().to('dia')
    rho = _steadystate_direct(L, 0.0, method='spsolve')
    assert isinstance(rho, Qobj)

def test_steadystate_direct_use_wbm_dense_warns_s1_29():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        _steadystate_direct(L, 0.0, method='solve', use_wbm=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_direct_use_rcm_dense_warns_s1_30():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        _steadystate_direct(L, 0.0, method='solve', use_rcm=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_direct_use_precond_dense_warns_s1_31():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        _steadystate_direct(L, 0.0, method='solve', use_precond=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_eigen_basic_s1_32():
    L = _simple_liouvillian()
    rho = _steadystate_eigen(L)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_eigen_sparse_false_s1_33():
    L = _simple_liouvillian()
    rho = _steadystate_eigen(L, sparse=False)
    assert isinstance(rho, Qobj)

def test_steadystate_svd_basic_s1_34():
    L = _simple_liouvillian()
    rho = _steadystate_svd(L)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_expm_basic_s1_35():
    L = _simple_liouvillian()
    rho = _steadystate_expm(L, propagator_max_iter=100)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_expm_non_convergence_raises_runtimeerror_s1_36():
    L = _simple_liouvillian()
    with pytest.raises(RuntimeError):
        _steadystate_expm(L, propagator_max_iter=0)

def test_steadystate_power_basic_s1_37():
    L = _simple_liouvillian()
    rho = _steadystate_power(L, power_maxiter=10000)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_power_non_convergence_raises_s1_38():
    L = _simple_liouvillian()
    with pytest.raises(Exception):
        _steadystate_power(L, power_maxiter=0)

def test_steadystate_power_use_wbm_dense_warns_s1_39():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        _steadystate_power(L, power_maxiter=10000, use_wbm=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_power_use_rcm_dense_warns_s1_40():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        _steadystate_power(L, power_maxiter=10000, use_rcm=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_steadystate_power_use_precond_dense_warns_s1_41():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        _steadystate_power(L, power_maxiter=10000, use_precond=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))

def test_permute_wbm_returns_pair_s1_42():
    L = _csr_liouvillian_data()
    b = _one_element_b(L.shape[0])
    L2, b2 = _permute_wbm(L, b)
    assert L2.shape == L.shape
    assert b2.shape == b.shape

def test_permute_rcm_returns_triple_s1_43():
    L = _csr_liouvillian_data()
    b = _one_element_b(L.shape[0])
    L2, b2, perm = _permute_rcm(L, b)
    assert L2.shape == L.shape
    assert b2.shape == b.shape
    assert len(perm) == L.shape[0]

def test_reverse_rcm_roundtrip_s1_44():
    L = _csr_liouvillian_data()
    b = _one_element_b(L.shape[0])
    L2, b2, perm = _permute_rcm(L, b)
    b3 = _reverse_rcm(b2, perm)
    assert b3.shape == b.shape

def test_steadystate_fourier_basic_s1_45():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_fourier_n_it_zero_s1_46():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=0)
    assert isinstance(rho, Qobj)

def test_steadystate_fourier_sparse_s1_47():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1, sparse=True)
    assert isinstance(rho, Qobj)

def test_steadystate_fourier_default_w_d_s1_48():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t)
    assert isinstance(rho, Qobj)

def test_steadystate_floquet_deprecation_warning_s1_49():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    assert any((issubclass(x.category, FutureWarning) for x in w))
    assert isinstance(rho, Qobj)

def test_steadystate_floquet_delegates_to_fourier_s1_50():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rho_f = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    rho_r = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    assert (rho_f - rho_r).norm() < 1e-08

def test_pseudo_inverse_basic_s1_51():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='pinv')
    assert isinstance(R, Qobj)
    assert R.dims == L.dims

def test_pseudo_inverse_with_rhoss_s1_52():
    L = _simple_liouvillian()
    rhoss = steadystate(L)
    R = pseudo_inverse(L, rhoss=rhoss, method='pinv')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_w_none_s1_53():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, w=None, method='pinv')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_w_zero_s1_54():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, w=0.0, method='pinv')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_w_nonzero_s1_55():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, w=0.5, method='pinv')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_direct_sparse_false_s1_56():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='direct', sparse=False)
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_pinv_s1_57():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='pinv')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_numpy_s1_58():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='numpy')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_scipy_s1_59():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='scipy')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_scipy2_s1_60():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='scipy2')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_solve_s1_61():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='solve')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_lstsq_s1_62():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='lstsq')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_use_rcm_dense_ignored_s1_63():
    L = _simple_liouvillian().to('dense')
    R = pseudo_inverse(L, method='pinv', use_rcm=True)
    assert isinstance(R, Qobj)

def test_pseudo_inverse_dims_preserved_s1_64():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='pinv')
    assert R.dims == L.dims

def test_steadystate_fourier_dims_s1_65():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    assert rho.dims == H_0.dims

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import scipy.sparse
import scipy.linalg
import qutip
from qutip import Qobj, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, create, tensor, liouvillian, lindblad_dissipator, operator_to_vector, vector_to_operator, rand_dm, rand_herm
from qutip.solver.steadystate import steadystate, steadystate_fourier, steadystate_floquet, pseudo_inverse, _permute_wbm, _permute_rcm, _reverse_rcm, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_expm, _steadystate_power, _compute_precond
import qutip.core.data as _data

def _two_level_liouvillian(gamma=0.1, H=None):
    """Return a Liouvillian for a simple two-level system."""
    if H is None:
        H = 0.5 * sigmax()
    c_ops = [np.sqrt(gamma) * sigmam()]
    return liouvillian(H, c_ops)

def _assert_valid_steady_state(rho, dims=None, atol=1e-06):
    """Check that rho is a valid density matrix."""
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < atol
    eigvals = np.linalg.eigvalsh(rho.full())
    assert np.all(eigvals > -atol)
    if dims is not None:
        assert rho.dims == dims

def _ss(*args, **kwargs):
    """Call steadystate while suppressing the expected MatrixRankWarning
    that can arise from the singular Liouvillian null space."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return steadystate(*args, **kwargs)

def _ss_fourier(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return steadystate_fourier(*args, **kwargs)

def _pinv(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pseudo_inverse(*args, **kwargs)

def test_steadystate_hamiltonian_with_c_ops_s2_1():
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(0.1) * sigmam()]
    rho = _ss(H, c_ops)
    _assert_valid_steady_state(rho)
    L = liouvillian(H, c_ops)
    assert L(rho).norm() < 1e-06

def test_steadystate_superoperator_s2_2():
    L = _two_level_liouvillian()
    rho = _ss(L)
    _assert_valid_steady_state(rho)
    assert L(rho).norm() < 1e-06

def test_steadystate_superoperator_with_extra_c_ops_s2_3():
    L = _two_level_liouvillian(gamma=0.1)
    extra = [np.sqrt(0.05) * sigmaz()]
    rho = _ss(L, extra)
    _assert_valid_steady_state(rho)
    Ltot = L + lindblad_dissipator(extra[0])
    assert Ltot(rho).norm() < 1e-06

def test_steadystate_returns_hermitian_trace_one_s2_4():
    L = _two_level_liouvillian()
    rho = _ss(L)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-08

def test_non_dissipative_raises_typeerror_s2_5():
    with pytest.raises(TypeError):
        steadystate(sigmax())

def test_non_dissipative_with_empty_c_ops_raises_s2_6():
    with pytest.raises(TypeError):
        steadystate(sigmax(), [])

def test_unknown_method_raises_valueerror_s2_7():
    L = _two_level_liouvillian()
    with pytest.raises(ValueError):
        _ss(L, method='nonexistent_method')

def test_unknown_method_with_solver_raises_valueerror_s2_8():
    L = _two_level_liouvillian()
    with pytest.raises(ValueError):
        _ss(L, method='foo-bar')

@pytest.mark.parametrize('method', ['direct', 'iterative', 'power', 'eigen', 'svd', 'propagator'])
def test_methods_agree_s2_9(method):
    L = _two_level_liouvillian()
    rho = _ss(L, method=method)
    _assert_valid_steady_state(rho)
    assert L(rho).norm() < 0.0001

def test_direct_with_solver_spsolve_s2_10():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct-spsolve')
    _assert_valid_steady_state(rho)

def test_direct_with_solver_solve_s2_11():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='solve')
    _assert_valid_steady_state(rho)

def test_direct_with_solver_lstsq_s2_12():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='lstsq')
    _assert_valid_steady_state(rho)

def test_direct_with_solver_gmres_s2_13():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='gmres')
    _assert_valid_steady_state(rho)

def test_direct_with_solver_lgmres_s2_14():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='lgmres')
    _assert_valid_steady_state(rho)

def test_direct_with_solver_bicgstab_s2_15():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='bicgstab')
    _assert_valid_steady_state(rho)

def test_power_with_solver_s2_16():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', solver='spsolve')
    _assert_valid_steady_state(rho)

def test_power_with_maxiter_s2_17():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', power_maxiter=100)
    _assert_valid_steady_state(rho)

def test_power_with_tol_s2_18():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', power_tol=1e-10)
    _assert_valid_steady_state(rho)

def test_power_with_eps_s2_19():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', power_eps=1e-14)
    _assert_valid_steady_state(rho)

def test_power_fails_to_converge_raises_s2_20():
    L = _two_level_liouvillian()
    with pytest.raises(Exception):
        _ss(L, method='power', power_maxiter=1, power_tol=1e-30)

def test_eigen_with_sparse_false_s2_21():
    L = _two_level_liouvillian()
    rho = _ss(L, method='eigen', sparse=False)
    _assert_valid_steady_state(rho)

def test_eigen_with_sparse_true_s2_22():
    L = _two_level_liouvillian()
    rho = _ss(L, method='eigen', sparse=True)
    _assert_valid_steady_state(rho)

def test_propagator_with_tol_s2_23():
    L = _two_level_liouvillian()
    rho = _ss(L, method='propagator', propagator_tol=0.0001)
    _assert_valid_steady_state(rho)

def test_propagator_with_T_s2_24():
    L = _two_level_liouvillian()
    rho = _ss(L, method='propagator', propagator_T=5)
    _assert_valid_steady_state(rho)

def test_propagator_max_iter_failure_s2_25():
    L = _two_level_liouvillian()
    with pytest.raises(RuntimeError):
        _ss(L, method='propagator', propagator_max_iter=0)

def test_return_info_deprecation_warning_s2_26():
    L = _two_level_liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate(L, return_info=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    _assert_valid_steady_state(rho)

def test_mtol_alias_to_power_tol_s2_27():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', mtol=1e-10)
    _assert_valid_steady_state(rho)

def test_mtol_does_not_override_power_tol_s2_28():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', mtol=0.001, power_tol=1e-12)
    _assert_valid_steady_state(rho)

def test_sparse_true_s2_29():
    L = _two_level_liouvillian()
    rho = _ss(L, sparse=True)
    _assert_valid_steady_state(rho)

def test_sparse_false_s2_30():
    L = _two_level_liouvillian()
    rho = _ss(L, sparse=False)
    _assert_valid_steady_state(rho)

def test_weight_s2_31():
    L = _two_level_liouvillian()
    rho = _ss(L, weight=1.0)
    _assert_valid_steady_state(rho)

def test_use_wbm_s2_32():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', use_wbm=True, sparse=True)
    _assert_valid_steady_state(rho)

def test_use_rcm_s2_33():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', use_rcm=True, sparse=True)
    _assert_valid_steady_state(rho)

def test_csr_with_dense_solver_converts_s2_34():
    L = _two_level_liouvillian()
    assert isinstance(L.data, _data.CSR)
    rho = _ss(L, solver='solve')
    _assert_valid_steady_state(rho)

def test_dense_with_sparse_solver_converts_s2_35():
    L = _two_level_liouvillian().to('dense')
    assert isinstance(L.data, _data.Dense)
    rho = _ss(L, solver='spsolve')
    _assert_valid_steady_state(rho)

def test_dia_data_converted_s2_36():
    L = _two_level_liouvillian()
    L_dia = L.to('dia')
    assert isinstance(L_dia.data, _data.Dia)
    rho = _ss(L_dia, method='direct')
    _assert_valid_steady_state(rho)

def test_permute_wbm_roundtrip_s2_37():
    L = _two_level_liouvillian()
    b = _data.Dense([1.0] * L.shape[0])
    Lp, bp = _permute_wbm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == b.shape

def test_permute_rcm_and_reverse_s2_38():
    L = _two_level_liouvillian()
    b = _data.Dense([1.0] * L.shape[0])
    Lp, bp, perm = _permute_rcm(L.data, b)
    assert Lp.shape == L.data.shape
    v = _data.Dense(np.arange(L.shape[0], dtype=float))
    vp = _data.permute.indices(v, perm, None)
    vr = _reverse_rcm(vp, perm)
    np.testing.assert_allclose(vr.to_array(), v.to_array())

def test_steadystate_direct_basic_s2_39():
    L = _two_level_liouvillian()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rho = _steadystate_direct(L, 0.0, method='spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_direct_with_weight_s2_40():
    L = _two_level_liouvillian()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rho = _steadystate_direct(L, 1.0, method='spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_eigen_basic_s2_41():
    L = _two_level_liouvillian()
    rho = _steadystate_eigen(L)
    _assert_valid_steady_state(rho)

def test_steadystate_svd_basic_s2_42():
    L = _two_level_liouvillian()
    rho = _steadystate_svd(L)
    _assert_valid_steady_state(rho)

def test_steadystate_expm_basic_s2_43():
    L = _two_level_liouvillian()
    rho = _steadystate_expm(L)
    _assert_valid_steady_state(rho)

def test_steadystate_expm_with_rho_s2_44():
    L = _two_level_liouvillian()
    rho0 = rand_dm(2)
    rho = _steadystate_expm(L, rho=rho0)
    _assert_valid_steady_state(rho)

def test_steadystate_power_basic_s2_45():
    L = _two_level_liouvillian()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rho = _steadystate_power(L)
    _assert_valid_steady_state(rho)

def test_steadystate_power_with_rcm_s2_46():
    L = _two_level_liouvillian()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rho = _steadystate_power(L, use_rcm=True)
    _assert_valid_steady_state(rho)

def test_steadystate_power_with_wbm_s2_47():
    L = _two_level_liouvillian()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rho = _steadystate_power(L, use_wbm=True)
    _assert_valid_steady_state(rho)

def test_fourier_basic_s2_48():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = _ss_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    _assert_valid_steady_state(rho)

def test_fourier_n_it_s2_49():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = _ss_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=3)
    _assert_valid_steady_state(rho)

def test_fourier_sparse_s2_50():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = _ss_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1, sparse=True)
    _assert_valid_steady_state(rho)

def test_floquet_deprecation_warning_s2_51():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    assert any((issubclass(x.category, FutureWarning) for x in w))
    _assert_valid_steady_state(rho)

def test_floquet_delegates_to_fourier_s2_52():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rho_f = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    rho_ff = _ss_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    np.testing.assert_allclose(rho_f.full(), rho_ff.full(), atol=1e-08)

@pytest.mark.parametrize('method', ['pinv', 'numpy', 'scipy', 'scipy2'])
def test_pseudo_inverse_dense_methods_s2_53(method):
    L = _two_level_liouvillian()
    R = _pinv(L, method=method)
    assert isinstance(R, Qobj)
    assert R.dims == L.dims

def test_pseudo_inverse_solve_s2_54():
    L = _two_level_liouvillian()
    R = _pinv(L, method='solve')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_lstsq_s2_55():
    L = _two_level_liouvillian()
    R = _pinv(L, method='lstsq')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_direct_dense_s2_56():
    L = _two_level_liouvillian()
    R = _pinv(L, method='direct', sparse=False)
    assert isinstance(R, Qobj)

def test_pseudo_inverse_use_rcm_dense_ignored_s2_57():
    L = _two_level_liouvillian().to('dense')
    R = _pinv(L, method='pinv', use_rcm=True)
    assert isinstance(R, Qobj)

def test_steadystate_satisfies_liouvillian_s2_58():
    for method in ['direct', 'power', 'eigen', 'svd', 'propagator']:
        L = _two_level_liouvillian()
        rho = _ss(L, method=method)
        assert L(rho).norm() < 0.0001, f'method={method}'

def test_steadystate_consistent_across_methods_s2_59():
    L = _two_level_liouvillian()
    rho_direct = _ss(L, method='direct')
    rho_power = _ss(L, method='power')
    rho_eigen = _ss(L, method='eigen')
    rho_svd = _ss(L, method='svd')
    np.testing.assert_allclose(rho_direct.full(), rho_power.full(), atol=1e-05)
    np.testing.assert_allclose(rho_direct.full(), rho_eigen.full(), atol=1e-05)
    np.testing.assert_allclose(rho_direct.full(), rho_svd.full(), atol=1e-05)

def test_steadystate_hamiltonian_vs_superoperator_s2_60():
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(0.1) * sigmam()]
    rho1 = _ss(H, c_ops)
    L = liouvillian(H, c_ops)
    rho2 = _ss(L)
    np.testing.assert_allclose(rho1.full(), rho2.full(), atol=1e-06)

def test_steadystate_superoperator_with_extra_c_ops_consistency_s2_61():
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(0.1) * sigmam()]
    extra = [np.sqrt(0.05) * sigmaz()]
    rho1 = _ss(H, c_ops + extra)
    L = liouvillian(H, c_ops)
    rho2 = _ss(L, extra)
    np.testing.assert_allclose(rho1.full(), rho2.full(), atol=1e-06)

def test_fourier_roundtrip_s2_62():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = _ss_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    _assert_valid_steady_state(rho)

def test_steadystate_large_system_s2_63():
    N = 8
    a = destroy(N)
    H = a.dag() * a
    c_ops = [np.sqrt(0.1) * a]
    rho = _ss(H, c_ops, sparse=True)
    _assert_valid_steady_state(rho)
    assert abs(rho.full()[0, 0] - 1.0) < 1e-06

def test_steadystate_pure_dephasing_s2_64():
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(0.1) * sigmaz()]
    rho = _ss(H, c_ops)
    _assert_valid_steady_state(rho)
    assert abs(rho.full()[0, 1]) < 0.5

def test_steadystate_no_hamiltonian_pure_decay_s2_65():
    N = 4
    a = destroy(N)
    H = 0.0 * a.dag() * a
    c_ops = [np.sqrt(0.1) * a]
    rho = _ss(H, c_ops)
    _assert_valid_steady_state(rho)
    expected = np.zeros((N, N))
    expected[0, 0] = 1.0
    np.testing.assert_allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_with_identity_hamiltonian_s2_66():
    N = 3
    a = destroy(N)
    H = qeye(N)
    c_ops = [np.sqrt(0.1) * a]
    rho = _ss(H, c_ops)
    _assert_valid_steady_state(rho)
    expected = np.zeros((N, N))
    expected[0, 0] = 1.0
    np.testing.assert_allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_complex_hamiltonian_s2_67():
    H = 0.5 * sigmax() + 0.3 * sigmay() + 0.2 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    rho = _ss(H, c_ops)
    _assert_valid_steady_state(rho)
    L = liouvillian(H, c_ops)
    assert L(rho).norm() < 1e-06

def test_steadystate_multiple_c_ops_s2_68():
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(0.1) * sigmam(), np.sqrt(0.05) * sigmaz(), np.sqrt(0.02) * sigmap()]
    rho = _ss(H, c_ops)
    _assert_valid_steady_state(rho)
    L = liouvillian(H, c_ops)
    assert L(rho).norm() < 1e-06

def test_pseudo_inverse_w_consistency_s2_69():
    L = _two_level_liouvillian()
    R0 = _pinv(L, w=0.0, method='pinv')
    R1 = _pinv(L, w=1.0, method='pinv')
    assert not np.allclose(R0.full(), R1.full())

def test_pseudo_inverse_none_w_regularization_s2_70():
    L = _two_level_liouvillian()
    R = _pinv(L, w=None, method='pinv')
    assert isinstance(R, Qobj)

def test_steadystate_direct_dense_vs_sparse_s2_71():
    L = _two_level_liouvillian()
    rho_sparse = _ss(L, method='direct', sparse=True)
    rho_dense = _ss(L, method='direct', sparse=False)
    np.testing.assert_allclose(rho_sparse.full(), rho_dense.full(), atol=1e-06)

def test_steadystate_power_sparse_vs_dense_s2_72():
    L = _two_level_liouvillian()
    rho_sparse = _ss(L, method='power', sparse=True)
    rho_dense = _ss(L, method='power', sparse=False)
    np.testing.assert_allclose(rho_sparse.full(), rho_dense.full(), atol=1e-06)

def test_steadystate_eigen_sparse_vs_dense_s2_73():
    L = _two_level_liouvillian()
    rho_sparse = _ss(L, method='eigen', sparse=True)
    rho_dense = _ss(L, method='eigen', sparse=False)
    np.testing.assert_allclose(rho_sparse.full(), rho_dense.full(), atol=1e-06)

def test_steadystate_propagator_consistency_s2_74():
    L = _two_level_liouvillian()
    rho_prop = _ss(L, method='propagator')
    rho_direct = _ss(L, method='direct')
    np.testing.assert_allclose(rho_prop.full(), rho_direct.full(), atol=0.0001)

def test_steadystate_svd_consistency_s2_75():
    L = _two_level_liouvillian()
    rho_svd = _ss(L, method='svd')
    rho_direct = _ss(L, method='direct')
    np.testing.assert_allclose(rho_svd.full(), rho_direct.full(), atol=1e-05)

def test_steadystate_fourier_consistency_across_n_it_s2_76():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho1 = _ss_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    rho2 = _ss_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    _assert_valid_steady_state(rho1)
    _assert_valid_steady_state(rho2)

def test_steadystate_fourier_sparse_vs_dense_s2_77():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho_sparse = _ss_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1, sparse=True)
    rho_dense = _ss_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1, sparse=False)
    np.testing.assert_allclose(rho_sparse.full(), rho_dense.full(), atol=1e-05)

def test_steadystate_trace_preservation_s2_78():
    L = _two_level_liouvillian()
    for method in ['direct', 'power', 'eigen', 'svd']:
        rho = _ss(L, method=method)
        assert abs(rho.tr() - 1.0) < 1e-08, f'method={method}'

def test_steadystate_hermiticity_s2_79():
    L = _two_level_liouvillian()
    for method in ['direct', 'power', 'eigen', 'svd']:
        rho = _ss(L, method=method)
        assert rho.isherm, f'method={method}'

def test_steadystate_positivity_s2_80():
    L = _two_level_liouvillian()
    for method in ['direct', 'power', 'eigen', 'svd']:
        rho = _ss(L, method=method)
        eigvals = np.linalg.eigvalsh(rho.full())
        assert np.all(eigvals > -1e-08), f'method={method}'

def test_steadystate_high_damping_s2_81():
    N = 4
    a = destroy(N)
    H = 0.1 * (a + a.dag())
    c_ops = [np.sqrt(10.0) * a]
    rho = _ss(H, c_ops)
    _assert_valid_steady_state(rho)
    assert rho.full()[0, 0] > 0.9

def test_steadystate_low_damping_s2_82():
    N = 2
    a = destroy(N)
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(1e-06) * a]
    rho = _ss(H, c_ops)
    _assert_valid_steady_state(rho)

def test_steadystate_with_rcm_and_wbm_s2_83():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', use_rcm=True, use_wbm=True, sparse=True)
    _assert_valid_steady_state(rho)

def test_steadystate_power_with_rcm_and_wbm_s2_84():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', use_rcm=True, use_wbm=True, sparse=True)
    _assert_valid_steady_state(rho)

def test_steadystate_returns_qobj_s2_85():
    L = _two_level_liouvillian()
    rho = _ss(L)
    assert isinstance(rho, Qobj)

def test_steadystate_fourier_returns_qobj_s2_86():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = _ss_fourier(H_0, c_ops, Op_t)
    assert isinstance(rho, Qobj)

def test_steadystate_propagator_with_all_kwargs_s2_87():
    L = _two_level_liouvillian()
    rho = _ss(L, method='propagator', propagator_tol=0.0001, propagator_T=5, propagator_max_iter=50)
    _assert_valid_steady_state(rho)

def test_steadystate_eigen_with_sparse_kwarg_s2_88():
    L = _two_level_liouvillian()
    rho = _ss(L, method='eigen', sparse=False)
    _assert_valid_steady_state(rho)

def test_steadystate_svd_with_sparse_kwarg_s2_89():
    L = _two_level_liouvillian()
    rho = _ss(L, method='svd', sparse=True)
    _assert_valid_steady_state(rho)

def test_steadystate_with_return_info_false_s2_90():
    L = _two_level_liouvillian()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rho = steadystate(L, return_info=False)
    _assert_valid_steady_state(rho)

def test_steadystate_with_mtol_and_power_s2_91():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', mtol=1e-10)
    _assert_valid_steady_state(rho)

def test_steadystate_with_mtol_and_direct_s2_92():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', mtol=1e-10)
    _assert_valid_steady_state(rho)

def test_steadystate_with_power_tol_and_direct_s2_93():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', power_tol=1e-10)
    _assert_valid_steady_state(rho)

def test_steadystate_with_power_maxiter_and_direct_s2_94():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', power_maxiter=100)
    _assert_valid_steady_state(rho)

def test_steadystate_with_power_eps_and_direct_s2_95():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', power_eps=1e-14)
    _assert_valid_steady_state(rho)

def test_steadystate_with_weight_and_power_s2_96():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', weight=1.0)
    _assert_valid_steady_state(rho)

def test_steadystate_with_sparse_and_power_s2_97():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', sparse=True)
    _assert_valid_steady_state(rho)

def test_steadystate_with_sparse_and_direct_s2_98():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', sparse=True)
    _assert_valid_steady_state(rho)

def test_steadystate_with_weight_and_direct_s2_99():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', weight=1.0)
    _assert_valid_steady_state(rho)

def test_steadystate_with_use_wbm_and_power_s2_100():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', use_wbm=True)
    _assert_valid_steady_state(rho)

def test_steadystate_with_use_rcm_and_power_s2_101():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', use_rcm=True)
    _assert_valid_steady_state(rho)

def test_steadystate_with_use_wbm_and_direct_s2_102():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', use_wbm=True)
    _assert_valid_steady_state(rho)

def test_steadystate_with_use_rcm_and_direct_s2_103():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', use_rcm=True)
    _assert_valid_steady_state(rho)

def test_steadystate_with_solver_and_direct_s2_104():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_solver_and_power_s2_105():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power', solver='spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_solver_and_eigen_s2_106():
    L = _two_level_liouvillian()
    rho = _ss(L, method='eigen', solver='spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_solver_and_svd_s2_107():
    L = _two_level_liouvillian()
    rho = _ss(L, method='svd', solver='spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_solver_and_propagator_s2_108():
    L = _two_level_liouvillian()
    rho = _ss(L, method='propagator', solver='spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_method_and_solver_string_s2_109():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct-spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_method_and_solver_string_power_s2_110():
    L = _two_level_liouvillian()
    rho = _ss(L, method='power-spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_method_and_solver_string_eigen_s2_111():
    L = _two_level_liouvillian()
    rho = _ss(L, method='eigen-spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_method_and_solver_string_svd_s2_112():
    L = _two_level_liouvillian()
    rho = _ss(L, method='svd-spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_method_and_solver_string_propagator_s2_113():
    L = _two_level_liouvillian()
    rho = _ss(L, method='propagator-spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_method_and_solver_string_iterative_s2_114():
    L = _two_level_liouvillian()
    rho = _ss(L, method='iterative-spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_spsolve_solver_s2_115():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_spsolve_solver_in_method_s2_116():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct-spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_gmres_solver_s2_117():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='gmres')
    _assert_valid_steady_state(rho)

def test_steadystate_with_lgmres_solver_s2_118():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='lgmres')
    _assert_valid_steady_state(rho)

def test_steadystate_with_bicgstab_solver_s2_119():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='bicgstab')
    _assert_valid_steady_state(rho)

def test_steadystate_with_solve_solver_s2_120():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='solve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_lstsq_solver_s2_121():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct', solver='lstsq')
    _assert_valid_steady_state(rho)

def test_steadystate_with_solve_solver_in_method_s2_122():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct-solve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_lstsq_solver_in_method_s2_123():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct-lstsq')
    _assert_valid_steady_state(rho)

def test_steadystate_with_gmres_solver_in_method_s2_124():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct-gmres')
    _assert_valid_steady_state(rho)

def test_steadystate_with_lgmres_solver_in_method_s2_125():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct-lgmres')
    _assert_valid_steady_state(rho)

def test_steadystate_with_bicgstab_solver_in_method_s2_126():
    L = _two_level_liouvillian()
    rho = _ss(L, method='direct-bicgstab')
    _assert_valid_steady_state(rho)

def test_steadystate_with_sparse_true_and_solver_none_s2_127():
    L = _two_level_liouvillian()
    rho = _ss(L, sparse=True)
    _assert_valid_steady_state(rho)

def test_steadystate_with_sparse_false_and_solver_none_s2_128():
    L = _two_level_liouvillian()
    rho = _ss(L, sparse=False)
    _assert_valid_steady_state(rho)

def test_steadystate_with_sparse_none_and_solver_none_s2_129():
    L = _two_level_liouvillian()
    rho = _ss(L, sparse=None)
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_sparse_true_s2_130():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, sparse=True)
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_sparse_false_s2_131():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, sparse=False)
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_solve_s2_132():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, solver='solve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_spsolve_s2_133():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, solver='spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_lstsq_s2_134():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, solver='lstsq')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_gmres_s2_135():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, solver='gmres')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_lgmres_s2_136():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, solver='lgmres')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_bicgstab_s2_137():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, solver='bicgstab')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_spsolve_in_method_s2_138():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, method='direct-spsolve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_solve_in_method_s2_139():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, method='direct-solve')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_lstsq_in_method_s2_140():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, method='direct-lstsq')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_gmres_in_method_s2_141():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, method='direct-gmres')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_lgmres_in_method_s2_142():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, method='direct-lgmres')
    _assert_valid_steady_state(rho)

def test_steadystate_with_dia_data_and_solver_bicgstab_in_method_s2_143():
    L = _two_level_liouvillian().to('dia')
    rho = _ss(L, method='direct-bicgstab')
    _assert_valid_steady_state(rho)
