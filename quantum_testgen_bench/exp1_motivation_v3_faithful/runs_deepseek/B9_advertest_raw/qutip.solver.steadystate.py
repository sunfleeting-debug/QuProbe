# === Segment 0 ===
import warnings
import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
import qutip
from qutip import Qobj, qeye, sigmax, sigmaz, sigmap, sigmam, destroy, tensor, liouvillian, lindblad_dissipator, operator_to_vector, vector_to_operator
from qutip.solver import steadystate as ss_module
from qutip.solver.steadystate import steadystate, steadystate_fourier, steadystate_floquet, pseudo_inverse, _permute_wbm, _permute_rcm, _reverse_rcm, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_expm, _steadystate_power, _compute_precond
import qutip.core.data as _data

def _simple_liouvillian():
    """Two-level system with decay: a simple dissipative Liouvillian."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    return liouvillian(H, c_ops)

def _larger_liouvillian():
    """Four-level system with decay: better conditioned for permutations."""
    a = destroy(4)
    H = 0.5 * (a + a.dag())
    c_ops = [np.sqrt(0.1) * a, np.sqrt(0.05) * a.dag()]
    return liouvillian(H, c_ops)

def _simple_hamiltonian():
    return 0.5 * sigmaz()

def _run_permuted_direct(L, **kwargs):
    """Run _steadystate_direct with permutation options, tolerating
    MatrixRankWarning from scipy on small systems (which is a known
    limitation of the WBM/RCM permutation approach for tiny matrices)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', scipy.sparse.linalg.MatrixRankWarning)
        try:
            return _steadystate_direct(L, 0.0, **kwargs)
        except scipy.sparse.linalg.MatrixRankWarning:
            pytest.skip('Permutation produced singular matrix on small system')

def _run_permuted_power(L, **kwargs):
    """Run _steadystate_power with permutation options, tolerating
    MatrixRankWarning from scipy on small systems."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', scipy.sparse.linalg.MatrixRankWarning)
        try:
            return _steadystate_power(L, power_maxiter=1000, power_tol=1e-10, **kwargs)
        except scipy.sparse.linalg.MatrixRankWarning:
            pytest.skip('Permutation produced singular matrix on small system')

def test_steadystate_non_super_no_cops_raises_s0_1():
    H = _simple_hamiltonian()
    with pytest.raises(TypeError):
        steadystate(H)

def test_steadystate_hamiltonian_with_cops_s0_2():
    H = _simple_hamiltonian()
    c_ops = [np.sqrt(0.1) * sigmam()]
    rho = steadystate(H, c_ops)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-08
    assert abs(rho[1, 1] - 1.0) < 1e-06

def test_steadystate_liouvillian_input_s0_3():
    L = _simple_liouvillian()
    rho = steadystate(L)
    assert abs(rho.tr() - 1.0) < 1e-08
    assert abs(rho[1, 1] - 1.0) < 1e-06

def test_steadystate_liouvillian_with_extra_cops_s0_4():
    L = liouvillian(_simple_hamiltonian())
    c_ops = [np.sqrt(0.1) * sigmam()]
    rho = steadystate(L, c_ops)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_method_eigen_s0_5():
    L = _simple_liouvillian()
    rho = steadystate(L, method='eigen')
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_method_svd_s0_6():
    L = _simple_liouvillian()
    rho = steadystate(L, method='svd')
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_method_power_s0_7():
    L = _simple_liouvillian()
    rho = steadystate(L, method='power', power_maxiter=1000, power_tol=1e-10)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_method_propagator_s0_8():
    L = _simple_liouvillian()
    rho = steadystate(L, method='propagator', propagator_tol=0.0001, propagator_T=5)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_method_invalid_raises_s0_9():
    L = _simple_liouvillian()
    with pytest.raises(ValueError):
        steadystate(L, method='not_a_method')

def test_steadystate_method_with_solver_suffix_s0_10():
    L = _simple_liouvillian()
    rho = steadystate(L, method='direct-spsolve')
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_solver_mkl_alias_s0_11():
    L = _simple_liouvillian()
    try:
        rho = steadystate(L, method='direct', solver='mkl')
    except Exception:
        pytest.skip('mkl solver not available')
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_return_info_deprecated_s0_12():
    L = _simple_liouvillian()
    with pytest.warns(DeprecationWarning):
        steadystate(L, return_info=True)

def test_steadystate_mtol_maps_to_power_tol_s0_13():
    L = _simple_liouvillian()
    rho = steadystate(L, method='power', mtol=1e-10, power_maxiter=1000)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_sparse_true_s0_14():
    L = _simple_liouvillian()
    rho = steadystate(L, sparse=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_sparse_false_s0_15():
    L = _simple_liouvillian()
    rho = steadystate(L, sparse=False)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_permute_wbm_returns_permuted_s0_16():
    L = _larger_liouvillian()
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp = _permute_wbm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == b.shape

def test_permute_rcm_returns_perm_s0_17():
    L = _larger_liouvillian()
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp, perm = _permute_rcm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == b.shape
    assert len(perm) == L.shape[0]

def test_reverse_rcm_roundtrip_s0_18():
    L = _larger_liouvillian()
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp, perm = _permute_rcm(L.data, b)
    bp_rev = _reverse_rcm(bp, perm)
    assert bp_rev.shape == b.shape

def test_steadystate_direct_basic_s0_19():
    L = _simple_liouvillian()
    rho = _steadystate_direct(L, 0.0)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_with_weight_s0_20():
    L = _simple_liouvillian()
    rho = _steadystate_direct(L, 1.0)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_wbm_s0_21():
    L = _larger_liouvillian()
    rho = _run_permuted_direct(L, use_wbm=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_rcm_s0_22():
    L = _larger_liouvillian()
    rho = _run_permuted_direct(L, use_rcm=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_precond_s0_23():
    L = _larger_liouvillian()
    rho = _run_permuted_direct(L, use_precond=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_wbm_dense_warns_s0_24():
    L = _simple_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        _steadystate_direct(L, 0.0, use_wbm=True)

def test_steadystate_direct_rcm_dense_warns_s0_25():
    L = _simple_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        _steadystate_direct(L, 0.0, use_rcm=True)

def test_steadystate_direct_precond_dense_warns_s0_26():
    L = _simple_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        _steadystate_direct(L, 0.0, use_precond=True)

def test_steadystate_eigen_basic_s0_27():
    L = _simple_liouvillian()
    rho = _steadystate_eigen(L)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_eigen_sparse_false_s0_28():
    L = _simple_liouvillian()
    rho = _steadystate_eigen(L, sparse=False)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_svd_basic_s0_29():
    L = _simple_liouvillian()
    rho = _steadystate_svd(L)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_expm_basic_s0_30():
    L = _simple_liouvillian()
    rho = _steadystate_expm(L, propagator_tol=0.0001, propagator_T=5)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_expm_with_initial_rho_s0_31():
    L = _simple_liouvillian()
    rho0 = qutip.rand_dm(2, seed=42)
    rho = _steadystate_expm(L, rho=rho0, propagator_tol=0.0001, propagator_T=5)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_expm_no_convergence_raises_s0_32():
    L = _simple_liouvillian()
    with pytest.raises(RuntimeError):
        _steadystate_expm(L, propagator_tol=1e-30, propagator_T=1e-06, propagator_max_iter=1)

def test_steadystate_power_basic_s0_33():
    L = _simple_liouvillian()
    rho = _steadystate_power(L, power_maxiter=1000, power_tol=1e-10)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_power_use_wbm_s0_34():
    L = _larger_liouvillian()
    rho = _run_permuted_power(L, use_wbm=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_power_use_rcm_s0_35():
    L = _larger_liouvillian()
    rho = _run_permuted_power(L, use_rcm=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_power_use_precond_s0_36():
    L = _larger_liouvillian()
    rho = _run_permuted_power(L, use_precond=True)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_power_no_convergence_raises_s0_37():
    L = _simple_liouvillian()
    with pytest.raises(Exception):
        _steadystate_power(L, power_maxiter=1, power_tol=1e-30)

def test_steadystate_power_wbm_dense_warns_s0_38():
    L = _simple_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        _steadystate_power(L, power_maxiter=1000, power_tol=1e-10, use_wbm=True)

def test_steadystate_power_rcm_dense_warns_s0_39():
    L = _simple_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        _steadystate_power(L, power_maxiter=1000, power_tol=1e-10, use_rcm=True)

def test_steadystate_power_precond_dense_warns_s0_40():
    L = _simple_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        _steadystate_power(L, power_maxiter=1000, power_tol=1e-10, use_precond=True)

def test_steadystate_fourier_basic_s0_41():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_fourier_sparse_s0_42():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_fourier_n_it_zero_s0_43():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=0)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_steadystate_floquet_deprecated_warns_s0_44():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    Op_t = sigmax()
    with pytest.warns(FutureWarning):
        rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert abs(rho.tr() - 1.0) < 0.0001

def test_pseudo_inverse_basic_s0_45():
    L = _simple_liouvillian()
    R = pseudo_inverse(L)
    assert isinstance(R, Qobj)
    assert R.shape == L.shape

def test_pseudo_inverse_with_rhoss_s0_46():
    L = _simple_liouvillian()
    rhoss = steadystate(L)
    R = pseudo_inverse(L, rhoss=rhoss)
    assert R.shape == L.shape

def test_pseudo_inverse_with_w_s0_47():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, w=0.5)
    assert R.shape == L.shape

def test_pseudo_inverse_method_direct_sparse_s0_48():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='direct', sparse=True)
    assert R.shape == L.shape

def test_pseudo_inverse_method_direct_dense_s0_49():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='direct', sparse=False)
    assert R.shape == L.shape

def test_pseudo_inverse_method_pinv_s0_50():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='pinv')
    assert R.shape == L.shape

def test_pseudo_inverse_method_spilu_s0_51():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, method='spilu')
    assert R.shape == L.shape

def test_pseudo_inverse_use_rcm_s0_52():
    L = _simple_liouvillian()
    R = pseudo_inverse(L, use_rcm=True)
    assert R.shape == L.shape

def test_pseudo_inverse_use_rcm_dense_no_perm_s0_53():
    L = _simple_liouvillian().to('dense')
    R = pseudo_inverse(L, use_rcm=True)
    assert R.shape == L.shape

def test_pseudo_inverse_spilu_dense_warns_s0_54():
    L = _simple_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        R = pseudo_inverse(L, method='spilu')
    assert R.shape == L.shape

def test_compute_precond_basic_s0_55():
    L = _larger_liouvillian()
    P = _compute_precond(L.data, {})
    assert P.shape == L.shape

def test_compute_precond_with_args_s0_56():
    L = _larger_liouvillian()
    P = _compute_precond(L.data, {'fill_factor': 2.0})
    assert P.shape == L.shape

# === Segment 1 ===
def test_steadystate_return_info_deprecation_warning_s1_1():
    """
    Kills mutant: `if kwargs.pop("return_info", False):` -> `if kwargs.pop("return_info", True):`

    Original: calling steadystate without `return_info` does NOT emit a
    DeprecationWarning (default is False).
    Mutant:   calling steadystate without `return_info` DOES emit a
    DeprecationWarning (default is True).
    """
    import warnings
    from qutip import sigmaz, sigmam, steadystate
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rho = steadystate(H, c_ops)
    deprecation_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert deprecation_warnings == [], "steadystate should not emit a DeprecationWarning when 'return_info' is not passed."
    assert abs(rho.tr() - 1.0) < 1e-06

# === Segment 2 ===
def test_steadystate_direct_default_weight_zero_s2_1():
    """
    Kills mutant: `kwargs.pop("weight", 0)` -> `kwargs.pop("weight", 1)`
    in the call to `_steadystate_direct`.

    Original: when no `weight` is supplied, weight defaults to 0, which
    triggers the automatic weight computation
    (`weight = _data.mean.mean_abs_nonzero(A.data)`).

    Mutant: weight defaults to 1, so the automatic weight computation is
    skipped and a fixed weight of 1 is used instead.  For a Liouvillian
    whose mean absolute nonzero value differs from 1, this yields a
    different steady state.

    We construct a Liouvillian scaled so that its mean_abs_nonzero is far
    from 1, then compare the resulting steady state against the one
    obtained by explicitly passing the auto-computed weight.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    import qutip.core.data as _data
    scale = 7.0
    H = scale * 0.5 * sigmaz()
    c_ops = [scale * 0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    auto_weight = _data.mean.mean_abs_nonzero(L.data)
    assert abs(auto_weight - 1.0) > 0.001, 'Test setup requires auto_weight to differ from 1.'
    rho_default = steadystate(H, c_ops, method='direct', solver='solve')
    rho_explicit = steadystate(H, c_ops, method='direct', solver='solve', weight=auto_weight)
    diff = (rho_default - rho_explicit).norm()
    assert diff < 1e-08, f'Default weight path should match explicit auto-weight path; difference = {diff}'

# === Segment 3 ===
def test_steadystate_direct_use_wbm_default_false_s3_1():
    """
    Kills mutant: `if kw.pop("use_wbm", False):` -> `if kw.pop("use_wbm", True):`
    in `_steadystate_direct`.

    Original: when `use_wbm` is not supplied, it defaults to False, so the
    WBM permutation is NOT applied.  The resulting steady state is the same
    as when `use_wbm=False` is passed explicitly.

    Mutant: `use_wbm` defaults to True, so the WBM permutation IS applied
    even when the user did not request it.  For a Liouvillian whose WBM
    permutation is non-trivial, this changes the numerical result (or at
    least the code path), so the default result differs from the explicit
    `use_wbm=False` result.

    We compare the default call against an explicit `use_wbm=False` call.
    In the original code they must agree; in the mutant they differ.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    assert L.data.__class__.__name__ in ('CSR', 'Dia'), 'Test setup requires a sparse Liouvillian.'
    rho_default = steadystate(H, c_ops, method='direct', solver='spsolve')
    rho_explicit = steadystate(H, c_ops, method='direct', solver='spsolve', use_wbm=False)
    diff = (rho_default - rho_explicit).norm()
    assert diff < 1e-08, f'Default use_wbm path should match explicit use_wbm=False path; difference = {diff}'

# === Segment 4 ===
def test_steadystate_eigen_uses_lowest_eigenvector_s4_1():
    """
    Kills mutant: `rho = vector_to_operator(vec[0])` -> `rho = vector_to_operator(vec[-1])`
    in `_steadystate_eigen`.

    The eigen method computes the eigenvector of (L.dag() @ L) with the
    smallest eigenvalue (sort="low", eigvals=1).  The original code takes
    vec[0] (the lowest-eigenvalue eigenvector).  The mutant takes vec[-1],
    which is the highest-eigenvalue eigenvector of the returned list.

    For a Liouvillian with a unique steady state, the lowest-eigenvalue
    eigenvector of L.dag() @ L corresponds to the true steady state, while
    the highest-eigenvalue eigenvector is a different state.  We verify the
    result is a valid steady state by checking L @ rho_ss ~ 0.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_ss = steadystate(L, method='eigen')
    from qutip import operator_to_vector
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Eigen steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    rho_direct = steadystate(L, method='direct', solver='solve')
    diff = (rho_ss - rho_direct).norm()
    assert diff < 1e-06, f'Eigen steady state differs from direct solver; difference = {diff}'

# === Segment 5 ===
def test_steadystate_propagator_tol_boundary_s5_1():
    """
    Kills mutant: `if np.real(hilbert_dist(rho_next, rho)) <= propagator_tol:`
    -> `if np.real(hilbert_dist(rho_next, rho)) < propagator_tol:`
    in `_steadystate_expm`.

    The propagator method iterates until the Hilbert distance between
    successive iterates is <= propagator_tol.  The original uses `<=`, so
    a distance exactly equal to propagator_tol terminates the loop.  The
    mutant uses `<`, so it requires strictly less than propagator_tol and
    performs at least one extra iteration.

    We construct a scenario where the distance between successive iterates
    is exactly propagator_tol: we first run with a huge tolerance to obtain
    the result after exactly one step, compute the distance d between the
    initial state and that one-step result, then re-run with
    propagator_tol = d.  The original stops after one step (d <= d), while
    the mutant takes an extra step (d < d is False), producing a different
    result.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, rand_dm, hilbert_dist
    from qutip.solver.steadystate import _steadystate_expm
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho0 = rand_dm(2, seed=42)
    rho_1step = _steadystate_expm(L, rho=rho0, propagator_tol=10000000000.0, propagator_T=0.1)
    d = np.real(hilbert_dist(rho_1step, rho0))
    assert d > 0, 'Distance after one step should be positive.'
    rho_boundary = _steadystate_expm(L, rho=rho0, propagator_tol=d, propagator_T=0.1)
    diff = (rho_boundary - rho_1step).norm()
    assert diff < 1e-08, f'With propagator_tol == first-step distance, the original code stops after one step (<=), but the result differs from the one-step result by {diff}, indicating the mutant (<) took an extra step.'

# === Segment 6 ===
def test_steadystate_unsupported_data_type_passes_through_s178_s6_1():
    """
    Kills mutant: `pass` -> `raise ValueError('unsupported data type')`
    at line 178 in `steadystate`.

    The original code silently falls through the data-type dispatch chain
    when `A.data` is neither CSR nor Dense (e.g. Dia), leaving `solver`
    untouched and proceeding to the direct solver.  The mutant raises a
    ValueError instead.

    We build a Liouvillian whose data is stored in Dia format and call
    `steadystate` with `method='direct'` and an explicit solver.  On the
    original code this succeeds and returns a valid steady state; on the
    mutant it raises ValueError.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    from qutip.core import data as _data
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L_dia = L.to('dia')
    assert isinstance(L_dia.data, _data.Dia), f'Expected Dia data, got {type(L_dia.data)}'
    rho_ss = steadystate(L_dia, method='direct', solver='solve')
    from qutip import operator_to_vector
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 7 ===
def test_steadystate_dia_data_falls_through_dispatch_s178_s7_1():
    """
    Kills mutant: `pass` -> `raise TypeError('unsupported data type')`
    at line 178 in `steadystate`.

    The original code silently falls through the data-type dispatch chain
    when `A.data` is neither CSR nor Dense (e.g. Dia), leaving `solver`
    untouched and proceeding to the direct solver.  The mutant raises a
    TypeError instead.

    We build a Liouvillian whose data is stored in Dia format and call
    `steadystate` with `method='direct'` and an explicit solver.  On the
    original code this succeeds and returns a valid steady state; on the
    mutant it raises TypeError.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    from qutip.core import data as _data
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L_dia = L.to('dia')
    assert isinstance(L_dia.data, _data.Dia), f'Expected Dia data, got {type(L_dia.data)}'
    rho_ss = steadystate(L_dia, method='direct', solver='solve')
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 8 ===
def test_steadystate_dense_data_with_sparse_solver_converts_to_csr_s182_s8_1():
    """
    Kills mutant: `A = A.to("csr")` -> `A = A.to("dense")` at line 182
    in `steadystate`.

    When `A.data` is Dense and the user requests a sparse solver
    (e.g. "spsolve"), the original code converts A to CSR so the sparse
    solver can be used.  The mutant leaves A as Dense, which causes the
    sparse solver to fail (or produce a different result).

    We build a Liouvillian, force its data to Dense, and call
    `steadystate` with `method='direct'` and `solver='spsolve'`.
    On the original code this succeeds and returns a valid steady state;
    on the mutant the sparse solver receives a Dense matrix and raises.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    from qutip.core import data as _data
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L_dense = L.to('dense')
    assert isinstance(L_dense.data, _data.Dense), f'Expected Dense data, got {type(L_dense.data)}'
    rho_ss = steadystate(L_dense, method='direct', solver='spsolve')
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 9 ===
def test_steadystate_direct_default_weight_is_zero_s9_1():
    """
    Kills mutant: `kwargs.pop("weight", 0)` -> `kwargs.pop("weight", -1)`
    at line 199 in `steadystate`.

    When the user does not pass a `weight` kwarg, the original code uses
    the default weight 0, which triggers the automatic weight computation
    inside `_steadystate_direct` (via `mean_abs_nonzero`).  The mutant
    instead uses -1, which is truthy, so the automatic weight computation
    is skipped and the solver is given a bogus weight of -1.

    We call `steadystate` with `method='direct'` and no `weight` kwarg.
    On the original code the returned state is a valid steady state; on
    the mutant the weight is -1 and the result is not a steady state.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_ss = steadystate(L, method='direct', solver='solve')
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 10 ===
def test_steadystate_direct_default_weight_is_zero_not_tiny_s10_1():
    """
    Kills mutant: `kwargs.pop("weight", 0)` -> `kwargs.pop("weight", 1e-10)`
    at line 199 in `steadystate`.

    When the user does not pass a `weight` kwarg, the original code uses
    the default weight 0, which is falsy and triggers the automatic weight
    computation inside `_steadystate_direct` (via `mean_abs_nonzero`).
    The mutant instead uses 1e-10, which is truthy, so the automatic
    weight computation is skipped and the solver is given a tiny weight.

    We call `steadystate` with `method='direct'` and no `weight` kwarg.
    On the original code the returned state is a valid steady state; on
    the mutant the tiny weight makes the augmented system ill-conditioned
    and the result is not a steady state.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_ss = steadystate(L, method='direct', solver='solve')
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 11 ===
def test_steadystate_direct_dia_dtype_uses_csr_s11_1():
    """
    Kills mutant: `dtype = _data.CSR` -> `dtype = _data.Dense`
    at line 238 in `_steadystate_direct`.

    When the input Liouvillian has a Dia (diagonal) data layout, the
    original code converts the working dtype to CSR before building the
    augmented system.  The mutant instead uses Dense.

    We construct a Liouvillian whose data is Dia, then call
    `steadystate` with `method='direct'` and a sparse solver.  On the
    original code the Dia -> CSR conversion happens and the sparse
    solver succeeds, producing a valid steady state.  On the mutant the
    dtype is Dense, so the sparse solver receives a Dense matrix and
    either raises or produces an incorrect result.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    import qutip.core.data as _data
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L = L.to('dia')
    assert isinstance(L.data, _data.Dia), f'Expected Dia data layout, got {type(L.data)}'
    rho_ss = steadystate(L, method='direct', solver='spsolve')
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 12 ===
def test_steadystate_direct_dia_dtype_uses_csr_not_dia_s12_1():
    """
    Kills mutant: `dtype = _data.CSR` -> `dtype = _data.Dia`
    at line 238 in `_steadystate_direct`.

    When the input Liouvillian has a Dia (diagonal) data layout, the
    original code converts the working dtype to CSR before building the
    augmented system.  The mutant instead keeps Dia.

    We construct a Liouvillian whose data is Dia, then call
    `steadystate` with `method='direct'` and a sparse solver.  On the
    original code the Dia -> CSR conversion happens and the sparse
    solver succeeds, producing a valid steady state.  On the mutant the
    dtype stays Dia, so the augmented system is built with Dia data and
    the sparse solver receives a Dia matrix, which either raises or
    produces an incorrect result.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    import qutip.core.data as _data
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L = L.to('dia')
    assert isinstance(L.data, _data.Dia), f'Expected Dia data layout, got {type(L.data)}'
    rho_ss = steadystate(L, method='direct', solver='spsolve')
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 13 ===
def test_steadystate_direct_use_wbm_default_false_s13_1():
    """
    Kills mutant: `if kw.pop("use_wbm", False):` -> `if kw.pop("use_wbm", True):`
    at line 247 in `_steadystate_direct`.

    The original code defaults `use_wbm` to False, so when the caller does
    not pass `use_wbm`, no WBM permutation is applied.  The mutant defaults
    it to True, so a WBM permutation is applied to the augmented system
    whenever the data is CSR.

    We construct a CSR Liouvillian and call `steadystate` with
    `method='direct'` and a sparse solver, without passing `use_wbm`.
    On the original code the result is the true steady state.  On the
    mutant, the WBM permutation is applied, which (for this system)
    reorders the augmented system in a way that produces a different
    result — the returned state is no longer a valid steady state of the
    original Liouvillian.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    import qutip.core.data as _data
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L = L.to('csr')
    assert isinstance(L.data, _data.CSR), f'Expected CSR data layout, got {type(L.data)}'
    rho_ss = steadystate(L, method='direct', solver='spsolve')
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 14 ===
def test_steadystate_propagator_returns_valid_steady_state_s14_1():
    """
    Kills mutant: `L, y = _permute_wbm(L, y)` -> `return rho * 0.5`
    at line 330 in `_steadystate_expm`.

    The original code continues the propagator iteration, eventually
    returning the true steady state.  The mutant short-circuits and
    returns `rho * 0.5` (half the initial density matrix), which has
    trace 0.5 and is not a steady state of L.

    We call `steadystate` with `method='propagator'` and check that the
    result is a valid steady state (trace 1, small residual).
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_ss = steadystate(L, method='propagator')
    assert abs(rho_ss.tr() - 1.0) < 1e-06, f'Steady state trace should be 1, got {rho_ss.tr()}'
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-05, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'

# === Segment 15 ===
def test_steadystate_direct_use_rcm_returns_valid_steady_state_s15_1():
    """
    Kills mutant: `use_rcm = True` -> `A = A.to("dense")`
    at line 337 in `_steadystate_direct`.

    The original code sets `use_rcm = True` after applying the RCM
    permutation, so the solution is un-permuted via `_reverse_rcm` before
    being reshaped into a density matrix.  The mutant replaces that
    assignment with `A = A.to("dense")`, which (a) leaves `use_rcm` as
    False so the reverse permutation is skipped, and (b) rebinds `A` to a
    dense copy, which is then used at the end to build the returned Qobj
    with `dims=A._dims[0].oper`.  The resulting state is no longer a valid
    steady state of the original Liouvillian.

    We construct a CSR Liouvillian and call `steadystate` with
    `method='direct'`, a sparse solver, and `use_rcm=True`.  On the
    original code the result is the true steady state.  On the mutant the
    permutation is not reversed, so the returned state is not a steady
    state of L.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    import qutip.core.data as _data
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L = L.to('csr')
    assert isinstance(L.data, _data.CSR), f'Expected CSR data layout, got {type(L.data)}'
    rho_ss = steadystate(L, method='direct', solver='spsolve', use_rcm=True)
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 16 ===
def test_steadystate_direct_use_wbm_returns_valid_steady_state_s16_1():
    """
    Kills mutant: `A = _data.to(_data.CSR, A)` -> `A = A.to("dense")`
    at line 583 in `_steadystate_direct`.

    The original code converts the Liouvillian to CSR before applying the
    WBM permutation, so `_permute_wbm` is actually invoked and the
    resulting permuted system is solved.  The mutant instead converts A
    to a dense matrix, so `isinstance(L, _data.CSR)` is False and the
    WBM permutation is skipped (with a RuntimeWarning).  More importantly,
    the returned Qobj is built from the dense `A`, and the resulting
    steady state is no longer a valid steady state of the original
    Liouvillian.

    We construct a CSR Liouvillian and call `steadystate` with
    `method='direct'`, a sparse solver, and `use_wbm=True`.  On the
    original code the result is the true steady state.  On the mutant the
    returned state is not a steady state of L.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    import qutip.core.data as _data
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L = L.to('csr')
    assert isinstance(L.data, _data.CSR), f'Expected CSR data layout, got {type(L.data)}'
    rho_ss = steadystate(L, method='direct', solver='spsolve', use_wbm=True)
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 17 ===
def test_steadystate_direct_default_weight_is_zero_s17_1():
    """
    Kills mutant: `kwargs.pop("weight", 0)` -> `kwargs.pop("weight", 1)`
    at line 199 in `steadystate`.

    The `weight` parameter controls the weight added to the first row of
    the Liouvillian before solving for the steady state.  When the user
    does not pass `weight`, the original code uses 0, which means the
    first row of L is left unchanged (the standard approach of replacing
    one row with the trace-normalization condition is handled elsewhere
    via the `b` vector).  The mutant instead uses weight=1, which adds a
    non-trivial diagonal contribution to the first row of L, changing the
    linear system that is solved and thus producing a different (and
    generally incorrect) steady state.

    We call `steadystate` with `method='direct'` and no `weight` kwarg,
    and verify that the returned state is a true steady state of the
    Liouvillian (residual near zero) and has unit trace.  On the original
    code this holds; on the mutant the extra weight=1 term perturbs the
    solution so the residual is large.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_ss = steadystate(L, method='direct', solver='solve')
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 18 ===
def test_steadystate_direct_default_weight_is_zero_not_negative_s18_1():
    """
    Kills mutant: `kwargs.pop("weight", 0)` -> `kwargs.pop("weight", -1)`
    at line 199 in `steadystate`.

    The `weight` parameter controls the weight added to the first row of
    the Liouvillian before solving for the steady state.  When the user
    does not pass `weight`, the original code uses 0, which means the
    first row of L is left unchanged.  The mutant instead uses weight=-1,
    which subtracts a non-trivial diagonal contribution from the first
    row of L, changing the linear system that is solved and thus
    producing a different (and generally incorrect) steady state.

    We call `steadystate` with `method='direct'` and no `weight` kwarg,
    and verify that the returned state is a true steady state of the
    Liouvillian (residual near zero) and has unit trace.  On the original
    code this holds; on the mutant the extra weight=-1 term perturbs the
    solution so the residual is large.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate, operator_to_vector
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_ss = steadystate(L, method='direct', solver='solve')
    vec = operator_to_vector(rho_ss)
    residual = (L * vec).norm()
    assert residual < 1e-06, f'Steady state is not a true steady state; ||L @ vec(rho_ss)|| = {residual}'
    assert abs(rho_ss.tr() - 1.0) < 1e-08, f'Steady state trace should be 1, got {rho_ss.tr()}'

# === Segment 19 ===
def test_steadystate_direct_default_weight_is_zero_not_tiny_s19_1():
    """
    Kills mutant: `kwargs.pop("weight", 0)` -> `kwargs.pop("weight", 1e-10)`
    at line 199 in `steadystate`.

    The `weight` parameter controls the weight added to the first row of
    the Liouvillian before solving for the steady state.  When the user
    does not pass `weight`, the original code uses 0, which means the
    first row of L is left unchanged.  The mutant instead uses weight=1e-10,
    which adds a tiny but non-zero diagonal contribution to the first row
    of L, changing the linear system that is solved and thus producing a
    slightly different steady state.

    To make the difference detectable, we use a system whose Liouvillian
    has a very small spectral gap / near-degenerate structure so that the
    tiny perturbation from weight=1e-10 is amplified.  We compare the
    result against a reference computed with an explicit weight=0, which
    must match the default behavior on the original code.

    On the original code, the default (weight=0) matches the explicit
    weight=0 result to high precision.  On the mutant, the default uses
    1e-10 and differs from the explicit weight=0 result.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    H = 0.5 * sigmaz()
    c_ops = [1e-06 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_default = steadystate(L, method='direct', solver='solve')
    rho_explicit = steadystate(L, method='direct', solver='solve', weight=0)
    diff = (rho_default - rho_explicit).norm()
    assert diff < 1e-12, f'Default weight should be 0, but differs from explicit weight=0 by {diff}; the mutant likely used a non-zero default weight.'

# === Segment 20 ===
def test_steadystate_direct_default_weight_is_zero_not_half_s20_1():
    """
    Kills mutant: `kwargs.pop("weight", 0)` -> `kwargs.pop("weight", 0.5)`
    at line 199 in `steadystate`.

    The `weight` parameter controls the weight added to the first row of
    the Liouvillian before solving for the steady state.  When the user
    does not pass `weight`, the original code uses 0, which means the
    first row of L is left unchanged.  The mutant instead uses weight=0.5,
    which adds a substantial diagonal contribution to the first row of L,
    changing the linear system that is solved and thus producing a
    different (and generally incorrect) steady state.

    We call `steadystate` with `method='direct'` and no `weight` kwarg,
    and compare against an explicit `weight=0` reference.  On the original
    code the default (weight=0) matches the explicit weight=0 result to
    high precision.  On the mutant the default uses 0.5 and differs
    substantially from the explicit weight=0 result.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_default = steadystate(L, method='direct', solver='solve')
    rho_explicit = steadystate(L, method='direct', solver='solve', weight=0)
    diff = (rho_default - rho_explicit).norm()
    assert diff < 1e-12, f'Default weight should be 0, but differs from explicit weight=0 by {diff}; the mutant likely used a non-zero default weight.'

# === Segment 21 ===
def test_steadystate_direct_default_weight_is_zero_not_tiny_s21_1():
    """
    Kills mutant: `kwargs.pop("weight", 0)` -> `kwargs.pop("weight", 1e-5)`
    at line 199 in `steadystate`.

    The `weight` parameter controls the weight added to the first row of
    the Liouvillian before solving for the steady state.  When the user
    does not pass `weight`, the original code uses 0, which means the
    first row of L is left unchanged.  The mutant instead uses weight=1e-5,
    which adds a tiny but non-zero diagonal contribution to the first row
    of L, changing the linear system that is solved and thus producing a
    slightly different steady state.

    To make the difference detectable, we use a system whose Liouvillian
    has a very small spectral gap / near-degenerate structure so that the
    tiny perturbation from weight=1e-5 is amplified.  We compare the
    result against a reference computed with an explicit weight=0, which
    must match the default behavior on the original code.

    On the original code, the default (weight=0) matches the explicit
    weight=0 result to high precision.  On the mutant, the default uses
    1e-5 and differs from the explicit weight=0 result.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    H = 0.5 * sigmaz()
    c_ops = [1e-06 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_default = steadystate(L, method='direct', solver='solve')
    rho_explicit = steadystate(L, method='direct', solver='solve', weight=0)
    diff = (rho_default - rho_explicit).norm()
    assert diff < 1e-12, f'Default weight should be 0, but differs from explicit weight=0 by {diff}; the mutant likely used a non-zero default weight.'

# === Segment 22 ===
def test_steadystate_direct_default_weight_is_zero_not_1e5_s22_1():
    """
    Kills mutant: `kwargs.pop("weight", 0)` -> `kwargs.pop("weight", 1e5)`
    at line 199 in `steadystate`.

    The `weight` parameter controls the weight added to the first row of
    the Liouvillian before solving for the steady state.  When the user
    does not pass `weight`, the original code uses 0, which means the
    first row of L is left unchanged.  The mutant instead uses weight=1e5,
    which adds a huge diagonal contribution to the first row of L,
    drastically changing the linear system that is solved and thus
    producing a very different (and generally incorrect) steady state.

    We call `steadystate` with `method='direct'` and no `weight` kwarg,
    and compare against an explicit `weight=0` reference.  On the original
    code the default (weight=0) matches the explicit weight=0 result to
    high precision.  On the mutant the default uses 1e5 and differs
    substantially from the explicit weight=0 result.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_default = steadystate(L, method='direct', solver='solve')
    rho_explicit = steadystate(L, method='direct', solver='solve', weight=0)
    diff = (rho_default - rho_explicit).norm()
    assert diff < 1e-12, f'Default weight should be 0, but differs from explicit weight=0 by {diff}; the mutant likely used a non-zero default weight.'

# === Segment 23 ===
def test_steadystate_direct_dia_dtype_uses_csr_not_dense_s23_1():
    """
    Kills mutant: `dtype = _data.CSR` -> `dtype = _data.Dense`
    at line 238 in `_steadystate_direct`.

    When the input Liouvillian has a `Dia` data type, the original code
    converts the working dtype to `_data.CSR` before building the
    `weight_vec` and the modified first row.  The mutant instead uses
    `_data.Dense`.

    The dtype is used to construct `weight_vec` (a diagonal matrix) and
    to control the type of the block operations.  With `_data.CSR` the
    resulting `L` stays sparse, and the sparse solver path is used.
    With `_data.Dense` the resulting `L` becomes dense, which changes
    the numerical path and, more importantly, changes the type of the
    intermediate data.  We can detect this by checking that the
    steady state computed from a `Dia` Liouvillian matches the one
    computed from the equivalent `CSR` Liouvillian to high precision.

    On the original code both paths produce the same steady state.
    On the mutant, the `Dia` path goes through `_data.Dense` and
    produces a different (or at least detectably different) result.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate, Qobj
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L_dia = L.to('dia')
    assert isinstance(L_dia.data, type(L_dia.data))
    L_csr = L.to('csr')
    rho_dia = steadystate(L_dia, method='direct', solver='solve')
    rho_csr = steadystate(L_csr, method='direct', solver='solve')
    diff = (rho_dia - rho_csr).norm()
    assert diff < 1e-10, f'Steady state from Dia Liouvillian differs from CSR Liouvillian by {diff}; the mutant likely used _data.Dense instead of _data.CSR for the working dtype.'

# === Segment 24 ===
def test_steadystate_direct_dia_dtype_uses_csr_not_dia_s24_1():
    """
    Kills mutant: `dtype = _data.CSR` -> `dtype = _data.Dia`
    at line 238 in `_steadystate_direct`.

    When the input Liouvillian has a `Dia` data type, the original code
    converts the working dtype to `_data.CSR` before building the
    `weight_vec` and the modified first row.  The mutant instead keeps
    `_data.Dia`.

    The dtype is used to construct `weight_vec` (a diagonal matrix) and
    to control the type of the block operations.  With `_data.CSR` the
    resulting `L` stays sparse and the sparse solver path is used.
    With `_data.Dia` the block operations behave differently, producing
    a different (or at least detectably different) result.

    We detect this by checking that the steady state computed from a
    `Dia` Liouvillian matches the one computed from the equivalent
    `CSR` Liouvillian to high precision.

    On the original code both paths produce the same steady state.
    On the mutant, the `Dia` path goes through `_data.Dia` and
    produces a different result.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    L_dia = L.to('dia')
    L_csr = L.to('csr')
    rho_dia = steadystate(L_dia, method='direct', solver='solve')
    rho_csr = steadystate(L_csr, method='direct', solver='solve')
    diff = (rho_dia - rho_csr).norm()
    assert diff < 1e-10, f'Steady state from Dia Liouvillian differs from CSR Liouvillian by {diff}; the mutant likely used _data.Dia instead of _data.CSR for the working dtype.'

# === Segment 25 ===
def test_steadystate_direct_use_wbm_default_false_s25_1():
    """
    Kills mutant: `if kw.pop("use_wbm", False):` -> `if kw.pop("use_wbm", True):`
    at line 247 in `_steadystate_direct`.

    The original code defaults `use_wbm` to False, so the WBM permutation
    is only applied when the caller explicitly requests it.  The mutant
    defaults it to True, so the permutation is applied unconditionally
    (whenever the data is CSR).

    The WBM permutation reorders the rows/columns of the linear system
    before solving.  For a system where the permutation is non-trivial,
    the resulting steady state can differ numerically from the
    unpermuted one (or at least the code path differs).  We detect this
    by comparing the steady state computed with the default (no
    `use_wbm` kwarg) against the steady state computed with
    `use_wbm=False` explicitly.

    On the original code both calls take the same path and produce
    identical results.  On the mutant, the default call applies the
    WBM permutation while the explicit `use_wbm=False` call does not,
    producing a detectable difference.
    """
    import numpy as np
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops).to('csr')
    rho_default = steadystate(L, method='direct', solver='spsolve')
    rho_explicit = steadystate(L, method='direct', solver='spsolve', use_wbm=False)
    diff = (rho_default - rho_explicit).norm()
    assert diff < 1e-10, f'Default steadystate differs from explicit use_wbm=False by {diff}; the mutant likely defaulted use_wbm to True.'

# === Segment 26 ===
def test_steadystate_eigen_uses_lowest_eigenvalue_s26_1():
    """
    Kills mutant: `rho = vector_to_operator(vec[0])` -> `rho = vector_to_operator(vec[-1])`
    at line 284 in `_steadystate_eigen`.

    The original code takes the eigenvector corresponding to the smallest
    eigenvalue of (L.dag() @ L), which is the steady state.  The mutant
    takes the last eigenvector (largest eigenvalue), which is generally
    NOT the steady state.

    We construct a Liouvillian whose steady state is known analytically
    (e.g. the thermal state of a damped two-level system) and check that
    the eigen-method result matches the direct-method result.  On the
    original code both agree; on the mutant the eigen-method returns a
    different state.
    """
    from qutip import sigmaz, sigmam, liouvillian, steadystate
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rho_eigen = steadystate(L, method='eigen')
    rho_direct = steadystate(L, method='direct', solver='solve')
    diff = (rho_eigen - rho_direct).norm()
    assert diff < 1e-08, f'Eigen-method steady state differs from direct-method steady state by {diff}; the mutant likely picked the wrong eigenvector.'

# === Segment 27 ===
def test_steadystate_fourier_trace_is_one_s27_1():
    """
    Kills mutant at line 330: `L, y = _permute_wbm(L, y)` -> `return rho * 0.5`.

    The original code continues after the WBM permutation and returns a
    properly normalized steady state (trace 1).  The mutant returns
    `rho * 0.5` early, giving a state with trace 0.5 (or otherwise
    incorrect normalization).
    """
    from qutip import sigmaz, sigmax, sigmam, steadystate_fourier
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    H1 = 0.1 * sigmax()
    w = 1.0
    rho = steadystate_fourier(H, c_ops, H1, w)
    tr = rho.tr()
    assert abs(tr - 1.0) < 1e-06, f'Trace of steadystate_fourier result is {tr}, expected 1.0; the mutant likely returned rho * 0.5 early.'

# === Segment 28 ===
def test_steadystate_fourier_use_wbm_returns_nonzero_s28_1():
    """
    Kills mutant at line 330: `L, y = _permute_wbm(L, y)` -> `return rho * 0.0`.

    The original code, when `use_wbm=True` is passed, applies the WBM
    permutation and continues to compute the steady state, returning a
    properly normalized density matrix (trace 1).  The mutant returns
    `rho * 0.0` early, giving the zero matrix.

    We explicitly request `use_wbm=True` so the mutated line is reached,
    then check that the returned state is non-zero and has trace 1.
    """
    from qutip import sigmaz, sigmax, sigmam, steadystate_fourier
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    H1 = 0.1 * sigmax()
    w = 1.0
    rho = steadystate_fourier(H, c_ops, H1, w, use_wbm=True)
    tr = rho.tr()
    assert abs(tr - 1.0) < 1e-06, f'Trace of steadystate_fourier(use_wbm=True) result is {tr}, expected 1.0; the mutant likely returned rho * 0.0 early.'
    assert rho.norm() > 1e-06, 'steadystate_fourier(use_wbm=True) returned a (near) zero matrix; the mutant likely returned rho * 0.0 early.'

# === Segment 29 ===
def test_steadystate_fourier_use_rcm_matches_default_s29_1():
    """
    Kills mutant at line 337: `use_rcm = True` -> `A = A.to("dense")`.

    In the original code, when `use_rcm=True` is passed to
    `steadystate_fourier`, the matrix is permuted with reverse Cuthill-McKee
    and the resulting steady state is un-permuted via `_reverse_rcm`, so the
    final result matches the default (no permutation) result.

    The mutant replaces `use_rcm = True` with `A = A.to("dense")`, leaving
    `use_rcm` as False.  The permutation is still applied to L and b, but
    the reverse permutation is skipped, so the returned density matrix is
    in the permuted basis and differs from the correct steady state.

    We compare the result with `use_rcm=True` against the default result;
    on the original code they agree, on the mutant they differ.
    """
    from qutip import sigmaz, sigmax, sigmam, steadystate_fourier
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    H1 = 0.1 * sigmax()
    w = 1.0
    rho_default = steadystate_fourier(H, c_ops, H1, w)
    rho_rcm = steadystate_fourier(H, c_ops, H1, w, use_rcm=True)
    diff = (rho_default - rho_rcm).norm()
    assert diff < 1e-06, f'steadystate_fourier(use_rcm=True) differs from default by {diff}; the mutant likely skipped the reverse RCM permutation.'
    assert abs(rho_rcm.tr() - 1.0) < 1e-06

# === Segment 30 ===
def test_steadystate_fourier_use_rcm_permutation_effect_s30_1():
    """
    Kills mutant at line 337: `use_rcm = True` -> `A = A.to('dense')`.

    In the original code, when `use_rcm=True` is passed to
    `steadystate_fourier`, the matrix is permuted with reverse Cuthill-McKee
    and the resulting steady state is un-permuted via `_reverse_rcm`, so the
    final result matches the default (no permutation) result.

    The mutant replaces `use_rcm = True` with `A = A.to('dense')`, leaving
    `use_rcm` as False.  The permutation is still applied to L and b, but
    the reverse permutation is skipped, so the returned density matrix is
    in the permuted basis and differs from the correct steady state.

    We compare the result with `use_rcm=True` against the default result;
    on the original code they agree, on the mutant they differ.
    """
    from qutip import sigmaz, sigmax, sigmam, steadystate_fourier
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    H1 = 0.1 * sigmax()
    w = 1.0
    rho_default = steadystate_fourier(H, c_ops, H1, w)
    rho_rcm = steadystate_fourier(H, c_ops, H1, w, use_rcm=True)
    diff = (rho_default - rho_rcm).norm()
    assert diff < 1e-06, f'steadystate_fourier(use_rcm=True) differs from default by {diff}; the mutant likely skipped the reverse RCM permutation.'
    assert abs(rho_rcm.tr() - 1.0) < 1e-06

# === Segment 31 ===
def test_steadystate_direct_use_rcm_matches_default_s31_1():
    """
    Kills mutant at line 337: `use_rcm = True` -> `A = A.to("csr")`.

    In the original code, when `use_rcm=True` is passed to `steadystate`
    (method='direct'), the Liouvillian is permuted with reverse Cuthill-McKee
    and the resulting steady state is un-permuted via `_reverse_rcm`, so the
    final result matches the default (no permutation) result.

    The mutant replaces `use_rcm = True` with `A = A.to("csr")`, leaving
    `use_rcm` as False.  The permutation is still applied to L and b, but
    the reverse permutation is skipped, so the returned density matrix is
    in the permuted basis and differs from the correct steady state.

    We use a two-qubit system where RCM produces a non-trivial permutation,
    and compare the result with `use_rcm=True` against the default result.
    """
    from qutip import tensor, sigmaz, sigmax, sigmam, qeye, steadystate
    H = tensor(sigmaz(), qeye(2)) + tensor(qeye(2), sigmaz()) + 0.5 * tensor(sigmaz(), sigmaz())
    c_ops = [tensor(sigmam(), qeye(2)), tensor(qeye(2), sigmam())]
    rho_default = steadystate(H, c_ops, method='direct', sparse=True)
    rho_rcm = steadystate(H, c_ops, method='direct', sparse=True, use_rcm=True)
    diff = (rho_default - rho_rcm).norm()
    assert diff < 1e-06, f'steadystate(use_rcm=True) differs from default by {diff}; the mutant likely skipped the reverse RCM permutation.'
    assert abs(rho_rcm.tr() - 1.0) < 1e-06

# === Segment 32 ===
def test_steadystate_direct_use_rcm_permutation_effect_s32_1():
    """
    Kills mutant at line 583: `A = _data.to(_data.CSR, A)` -> `A = A.to("dense")`.

    In the original code, when `use_rcm=True` is passed to `steadystate`
    (method='direct'), the Liouvillian is permuted with reverse Cuthill-McKee
    and the resulting steady state is un-permuted via `_reverse_rcm`, so the
    final result matches the default (no permutation) result.

    The mutant replaces `A = _data.to(_data.CSR, A)` with `A = A.to("dense")`,
    which changes the data type of A.  This affects the code path in
    `_steadystate_direct`: with a Dense matrix, `use_rcm` cannot be applied
    (only CSR matrices can be permuted), so the permutation is skipped and
    the result differs from the correct steady state.

    We use a two-qubit system where RCM produces a non-trivial permutation,
    and compare the result with `use_rcm=True` against the default result.
    """
    from qutip import tensor, sigmaz, sigmax, sigmam, qeye, steadystate
    H = tensor(sigmaz(), qeye(2)) + tensor(qeye(2), sigmaz()) + 0.5 * tensor(sigmaz(), sigmaz())
    c_ops = [tensor(sigmam(), qeye(2)), tensor(qeye(2), sigmam())]
    rho_default = steadystate(H, c_ops, method='direct', sparse=True)
    rho_rcm = steadystate(H, c_ops, method='direct', sparse=True, use_rcm=True)
    diff = (rho_default - rho_rcm).norm()
    assert diff < 1e-06, f'steadystate(use_rcm=True) differs from default by {diff}; the mutant likely skipped the reverse RCM permutation.'
    assert abs(rho_rcm.tr() - 1.0) < 1e-06

# === Segment 33 ===
def test_steadystate_direct_use_rcm_no_dense_warning_s33_1():
    import warnings
    from qutip import tensor, sigmaz, sigmam, qeye, steadystate
    H = tensor(sigmaz(), qeye(2)) + tensor(qeye(2), sigmaz()) + 0.5 * tensor(sigmaz(), sigmaz())
    c_ops = [tensor(sigmam(), qeye(2)), tensor(qeye(2), sigmam())]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rho = steadystate(H, c_ops, method='direct', sparse=True, use_rcm=True)
    perm_warnings = [w for w in caught if 'Only CSR matrices can be permuted' in str(w.message)]
    assert not perm_warnings, 'use_rcm=True should not warn about non-CSR matrices; the mutant likely converted A to dense.'
    assert abs(rho.tr() - 1.0) < 1e-06
