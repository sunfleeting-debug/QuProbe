# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmam, sigmax, sigmaz, destroy, liouvillian, lindblad_dissipator, operator_to_vector, vector_to_operator
from qutip.solver.steadystate import steadystate, steadystate_fourier, steadystate_floquet, pseudo_inverse

@pytest.fixture
def two_level():
    """Simple two-level system: H = sigmaz, c_ops = [sigmam]."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    return (H, c_ops)

@pytest.fixture
def three_level():
    """Three-level system with decay."""
    H = qutip.Qobj(np.diag([0.0, 1.0, 2.0]))
    c_ops = [np.sqrt(0.1) * qutip.Qobj(np.diag([0.0, 1.0, 0.0]))]
    return (H, c_ops)

@pytest.fixture
def damped_cavity():
    """Damped harmonic oscillator truncated to 5 levels."""
    N = 5
    a = destroy(N)
    H = 2 * np.pi * a.dag() * a
    c_ops = [np.sqrt(0.1) * a]
    return (H, c_ops)

def test_steadystate_returns_qobj_s0_1_s0_1(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert rho.dims == H.dims

def test_steadystate_trace_one_s0_2_s0_2(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_positive_semidefinite_s0_3_s0_3(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops)
    evals = np.linalg.eigvalsh(rho.full())
    assert np.all(evals > -1e-10)

def test_steadystate_is_fixed_point_s0_4_s0_4(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops)
    L = liouvillian(H, c_ops)
    residual = L(rho)
    assert residual.norm() < 1e-06

def test_steadystate_accepts_liouvillian_s0_5_s0_5(two_level):
    H, c_ops = two_level
    L = liouvillian(H, c_ops)
    rho = steadystate(L)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_liouvillian_plus_cops_s0_6_s0_6(two_level):
    H, c_ops = two_level
    L = liouvillian(H)
    rho = steadystate(L, c_ops)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_non_dissipative_raises_s0_7_s0_7():
    H = sigmaz()
    with pytest.raises(TypeError):
        steadystate(H)

def test_steadystate_unknown_method_raises_s0_8_s0_8(two_level):
    H, c_ops = two_level
    with pytest.raises(ValueError):
        steadystate(H, c_ops, method='not_a_method')

@pytest.mark.parametrize('solver', ['solve', 'lstsq'])
def test_steadystate_direct_solvers_s0_9_s0_9(two_level, solver):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='direct', solver=solver)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_sparse_s0_10_s0_10(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='direct', sparse=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_dense_s0_11_s0_11(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='direct', sparse=False)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_method_with_solver_string_s0_12_s0_12(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='direct-solve')
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_power_eps_s0_13_s0_13(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='power', power_eps=1e-12)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_eigen_sparse_s0_14_s0_14(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='eigen', sparse=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_eigen_dense_s0_15_s0_15(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='eigen', sparse=False)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_propagator_s0_16_s0_16(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='propagator')
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_propagator_max_iter_s0_17_s0_17(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='propagator', propagator_max_iter=50)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_direct_weight_s0_18_s0_18(two_level):
    H, c_ops = two_level
    rho = steadystate(H, c_ops, method='direct', weight=0.001)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_wbm_s0_19_s0_19(damped_cavity):
    """WBM permutation requires a larger sparse system with an iterative
    solver to avoid the singular-matrix warning on tiny systems."""
    H, c_ops = damped_cavity
    rho = steadystate(H, c_ops, method='direct', solver='gmres', sparse=True, use_wbm=True)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_direct_use_rcm_s0_20_s0_20(damped_cavity):
    """RCM permutation requires a larger sparse system with an iterative
    solver to avoid the singular-matrix warning on tiny systems."""
    H, c_ops = damped_cavity
    rho = steadystate(H, c_ops, method='direct', solver='gmres', sparse=True, use_rcm=True)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_direct_use_precond_s0_21_s0_21(damped_cavity):
    """Preconditioner path requires a non-singular sparse matrix; use a
    larger system and the iterative gmres solver."""
    H, c_ops = damped_cavity
    rho = steadystate(H, c_ops, method='direct', solver='gmres', sparse=True, use_precond=True)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_mtol_deprecated_s0_22_s0_22(two_level):
    H, c_ops = two_level
    with pytest.warns(DeprecationWarning):
        steadystate(H, c_ops, return_info=True)

def test_steadystate_fourier_basic_s0_23_s0_23(two_level):
    H, c_ops = two_level
    Op_t = sigmax()
    rho = steadystate_fourier(H, c_ops, Op_t, w_d=1.0, n_it=2)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_fourier_sparse_s0_24_s0_24(two_level):
    H, c_ops = two_level
    Op_t = sigmax()
    rho = steadystate_fourier(H, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_fourier_n_it_s0_25_s0_25(two_level):
    H, c_ops = two_level
    Op_t = sigmax()
    rho = steadystate_fourier(H, c_ops, Op_t, w_d=1.0, n_it=1)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_floquet_deprecated_s0_26_s0_26(two_level):
    H, c_ops = two_level
    Op_t = sigmax()
    with pytest.warns(FutureWarning):
        rho = steadystate_floquet(H, c_ops, Op_t, w_d=1.0, n_it=2)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_pseudo_inverse_method_pinv_s0_27_s0_27(two_level):
    H, c_ops = two_level
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method='pinv')
    assert isinstance(R, Qobj)

def test_pseudo_inverse_method_direct_dense_s0_28_s0_28(two_level):
    H, c_ops = two_level
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method='direct', sparse=False)
    assert isinstance(R, Qobj)

def test_steadystate_methods_agree_s0_29_s0_29(two_level):
    H, c_ops = two_level
    rho_direct = steadystate(H, c_ops, method='direct')
    rho_eigen = steadystate(H, c_ops, method='eigen')
    rho_svd = steadystate(H, c_ops, method='svd')
    assert (rho_direct - rho_eigen).norm() < 1e-06
    assert (rho_direct - rho_svd).norm() < 1e-06

def test_steadystate_liouvillian_vs_h_cops_s0_30_s0_30(two_level):
    H, c_ops = two_level
    rho1 = steadystate(H, c_ops)
    L = liouvillian(H, c_ops)
    rho2 = steadystate(L)
    assert (rho1 - rho2).norm() < 1e-08
import numpy as np
import pytest
import warnings
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, destroy, liouvillian, lindblad_dissipator, steadystate, steadystate_fourier, steadystate_floquet, pseudo_inverse, settings
from qutip.solver.steadystate import _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _steadystate_expm, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _simple_liouvillian():
    H = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    return liouvillian(H, c_ops)

def _nonsingular_csr(n=4):
    """A well-conditioned, non-singular CSR matrix for preconditioner tests."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((n, n)) + n * np.eye(n)
    return _data.CSR(A)

def test_steadystate_non_dissipative_raises_s1_1_s0_31():
    with pytest.raises(TypeError):
        steadystate(sigmaz())

def test_steadystate_unknown_method_raises_s1_2_s0_32():
    L = _simple_liouvillian()
    with pytest.raises(ValueError):
        steadystate(L, method='not_a_method')

def test_steadystate_return_info_deprecation_warning_s1_3_s0_33():
    L = _simple_liouvillian()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        steadystate(L, return_info=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_steadystate_mtol_maps_to_power_tol_s1_4_s0_34():
    L = _simple_liouvillian()
    rho = steadystate(L, method='power', mtol=1e-10, power_maxiter=1000)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_eigen_method_s1_5_s0_35():
    L = _simple_liouvillian()
    rho = steadystate(L, method='eigen')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)
    assert rho.isherm

def test_steadystate_svd_method_s1_6_s0_36():
    L = _simple_liouvillian()
    rho = steadystate(L, method='svd')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_power_method_s1_7_s0_37():
    L = _simple_liouvillian()
    rho = steadystate(L, method='power', power_maxiter=10000)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_with_solver_suffix_s1_8_s0_38():
    L = _simple_liouvillian()
    rho = steadystate(L, method='direct-spsolve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_sparse_flag_true_s1_9_s0_39():
    L = _simple_liouvillian()
    rho = steadystate(L, sparse=True)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_sparse_flag_false_s1_10_s0_40():
    L = _simple_liouvillian()
    rho = steadystate(L, sparse=False)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_with_c_ops_on_hamiltonian_s1_11_s0_41():
    H = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    rho = steadystate(H, c_ops)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_with_c_ops_on_liouvillian_s1_12_s0_42():
    H = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H)
    rho = steadystate(L, c_ops)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_wbm_warns_on_dense_s1_13_s0_43():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = _steadystate_direct(L, 0, use_wbm=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_rcm_warns_on_dense_s1_14_s0_44():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = _steadystate_direct(L, 0, use_rcm=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_precond_warns_on_dense_s1_15_s0_45():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = _steadystate_direct(L, 0, use_precond=True)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_rcm_csr_s1_16_s0_46():
    L = _simple_liouvillian().to('csr')
    rho = _steadystate_direct(L, 0, use_rcm=True)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_use_wbm_csr_s1_17_s0_47():
    L = _simple_liouvillian().to('csr')
    rho = _steadystate_direct(L, 0, use_wbm=True)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_explicit_weight_s1_18_s0_48():
    L = _simple_liouvillian()
    rho = _steadystate_direct(L, 1.0)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_power_use_wbm_warns_on_dense_s1_19_s0_49():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = _steadystate_power(L, use_wbm=True, power_maxiter=10000)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_power_use_rcm_warns_on_dense_s1_20_s0_50():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = _steadystate_power(L, use_rcm=True, power_maxiter=10000)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_power_use_precond_warns_on_dense_s1_21_s0_51():
    L = _simple_liouvillian().to('dense')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = _steadystate_power(L, use_precond=True, power_maxiter=10000)
    assert any((issubclass(x.category, RuntimeWarning) for x in w))
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_power_maxiter_failure_s1_22_s0_52():
    L = _simple_liouvillian()
    with pytest.raises(Exception):
        _steadystate_power(L, power_maxiter=0)

def test_steadystate_power_use_rcm_csr_s1_23_s0_53():
    L = _simple_liouvillian().to('csr')
    rho = _steadystate_power(L, use_rcm=True, power_maxiter=10000)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_expm_convergence_failure_s1_24_s0_54():
    L = _simple_liouvillian()
    with pytest.raises(RuntimeError):
        _steadystate_expm(L, propagator_max_iter=0)

def test_steadystate_expm_with_rho_s1_25_s0_55():
    L = _simple_liouvillian()
    rho0 = qutip.rand_dm(2)
    rho = _steadystate_expm(L, rho=rho0, propagator_max_iter=50)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_permute_wbm_roundtrip_shape_s1_26_s0_56():
    L = _simple_liouvillian().to('csr')
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp = _permute_wbm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == b.shape

def test_permute_rcm_roundtrip_s1_27_s0_57():
    L = _simple_liouvillian().to('csr')
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp, perm = _permute_rcm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == b.shape
    assert len(perm) == L.shape[0]

def test_reverse_rcm_identity_perm_s1_28_s0_58():
    L = _simple_liouvillian().to('csr')
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    perm = np.arange(L.shape[0])
    rev = _reverse_rcm(b, perm)
    assert rev.shape == b.shape

def test_steadystate_fourier_basic_s1_29_s0_59():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_fourier_sparse_flag_s1_30_s0_60():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_floquet_deprecation_warning_s1_31_s0_61():
    H_0 = sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert any((issubclass(x.category, FutureWarning) for x in w))
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_pseudo_inverse_method_direct_dense_s1_32_s0_62():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='direct', sparse=False)
    assert R.shape == L.shape

def test_pseudo_inverse_method_pinv_s1_33_s0_63():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='pinv')
    assert R.shape == L.shape

def test_pseudo_inverse_use_rcm_dense_ignored_s1_34_s0_64():
    L = _simple_liouvillian().to('dense')
    R = pseudo_inverse(L, method='pinv', use_rcm=True)
    assert R.shape == L.shape

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip.solver.steadystate import _steadystate_expm

def _simple_liouvillian_s1():
    H = qutip.sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * qutip.sigmax()]
    return qutip.liouvillian(H, c_ops)

def test_steadystate_expm_convergence_at_exact_tol_s1_1():
    """
    The original uses `<=` for the convergence check, the mutant uses `<`.
    We construct a scenario where the hilbert distance between successive
    iterates is exactly equal to propagator_tol, so the original converges
    (returns rho_next) while the mutant does not (raises RuntimeError after
    exhausting iterations).
    """
    L = _simple_liouvillian_s1()
    rho0 = qutip.rand_dm(2, seed=1234)
    prop = (10 * L).expm()
    rho_next = prop(rho0)
    rho_next = (rho_next + rho_next.dag()) / (2 * rho_next.tr())
    from qutip.solver.steadystate import hilbert_dist
    d = np.real(hilbert_dist(rho_next, rho0))
    rho = _steadystate_expm(L, rho=rho0, propagator_tol=d, propagator_max_iter=1)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)
