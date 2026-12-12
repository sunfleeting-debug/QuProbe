# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _amplitude_damping_liouvillian(gamma=1.0):
    """Two-level amplitude damping Liouvillian; unique steady state |0><0|."""
    sm = destroy(2)
    H = qzero = 0 * qeye(2)
    return liouvillian(H, [np.sqrt(gamma) * sm])

def _thermal_liouvillian(nth=0.5, gamma=1.0):
    """Two-level thermal bath; steady state is thermal Gibbs state."""
    sm = destroy(2)
    H = 0 * qeye(2)
    c_ops = [np.sqrt(gamma * (nth + 1)) * sm, np.sqrt(gamma * nth) * sm.dag()]
    return liouvillian(H, c_ops)

def _assert_valid_density_matrix(rho, dim=2, tol=1e-06):
    arr = rho.full()
    assert arr.shape == (dim, dim)
    assert np.allclose(arr, arr.conj().T, atol=tol)
    assert abs(np.trace(arr) - 1.0) < tol
    evals = np.linalg.eigvalsh(arr)
    assert evals.min() > -tol

def test_steadystate_amplitude_damping_direct_s0_1():
    L = _amplitude_damping_liouvillian()
    rho = steadystate(L, method='direct')
    _assert_valid_density_matrix(rho)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_thermal_state_s0_2():
    nth = 0.3
    L = _thermal_liouvillian(nth=nth)
    rho = steadystate(L, method='direct')
    _assert_valid_density_matrix(rho)
    p_exc = nth / (2 * nth + 1)
    expected = np.diag([1 - p_exc, p_exc])
    assert np.allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_eigen_method_s0_3():
    L = _amplitude_damping_liouvillian()
    rho = steadystate(L, method='eigen')
    _assert_valid_density_matrix(rho)
    assert np.allclose(rho.full(), np.diag([1.0, 0.0]), atol=1e-06)

def test_steadystate_svd_method_s0_4():
    L = _amplitude_damping_liouvillian()
    rho = steadystate(L, method='svd')
    _assert_valid_density_matrix(rho)
    assert np.allclose(rho.full(), np.diag([1.0, 0.0]), atol=1e-06)

def test_steadystate_hamiltonian_with_c_ops_s0_5():
    """Passing a Hamiltonian + c_ops should build the Liouvillian internally."""
    sm = destroy(2)
    H = 0.5 * sigmaz()
    rho = steadystate(H, [np.sqrt(1.0) * sm], method='direct')
    _assert_valid_density_matrix(rho)
    assert np.allclose(rho.full(), np.diag([1.0, 0.0]), atol=1e-06)

def test_steadystate_hamiltonian_no_c_ops_raises_s0_6():
    H = 0.5 * sigmaz()
    with pytest.raises(TypeError):
        steadystate(H, [], method='direct')

def test_steadystate_invalid_method_raises_s0_7():
    L = _amplitude_damping_liouvillian()
    with pytest.raises(ValueError):
        steadystate(L, method='not_a_method')

def test_steadystate_return_info_deprecation_s0_8():
    L = _amplitude_damping_liouvillian()
    with pytest.warns(DeprecationWarning):
        rho = steadystate(L, method='direct', return_info=True)
    _assert_valid_density_matrix(rho)

def test_steadystate_method_with_solver_suffix_s0_9():
    L = _amplitude_damping_liouvillian()
    rho = steadystate(L, method='direct-solve')
    _assert_valid_density_matrix(rho)

def test_steadystate_sparse_kwarg_s0_10():
    L = _amplitude_damping_liouvillian()
    rho = steadystate(L, method='direct', sparse=True)
    _assert_valid_density_matrix(rho)

def test_steadystate_dense_kwarg_s0_11():
    L = _amplitude_damping_liouvillian()
    rho = steadystate(L, method='direct', sparse=False)
    _assert_valid_density_matrix(rho)

def test_steadystate_weight_kwarg_s0_12():
    L = _amplitude_damping_liouvillian()
    rho = steadystate(L, method='direct', weight=1.0)
    _assert_valid_density_matrix(rho)

def test_steadystate_use_wbm_dense_warns_s0_13():
    L = _amplitude_damping_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        rho = steadystate(L, method='direct', use_wbm=True)
    _assert_valid_density_matrix(rho)

def test_steadystate_use_rcm_dense_warns_s0_14():
    L = _amplitude_damping_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        rho = steadystate(L, method='direct', use_rcm=True)
    _assert_valid_density_matrix(rho)

def test_steadystate_use_precond_dense_warns_s0_15():
    L = _amplitude_damping_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        rho = steadystate(L, method='direct', use_precond=True)
    _assert_valid_density_matrix(rho)

def test_steadystate_use_rcm_csr_s0_16():
    L = _amplitude_damping_liouvillian().to('csr')
    rho = steadystate(L, method='direct', use_rcm=True)
    _assert_valid_density_matrix(rho)
    assert np.allclose(rho.full(), np.diag([1.0, 0.0]), atol=1e-06)

def test_steadystate_use_wbm_csr_s0_17():
    L = _amplitude_damping_liouvillian().to('csr')
    rho = steadystate(L, method='direct', use_wbm=True)
    _assert_valid_density_matrix(rho)

def test_steadystate_power_use_wbm_dense_warns_s0_18():
    L = _amplitude_damping_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        rho = steadystate(L, method='power', use_wbm=True, power_maxiter=200, power_tol=1e-10)
    _assert_valid_density_matrix(rho)

def test_steadystate_power_use_precond_dense_warns_s0_19():
    L = _amplitude_damping_liouvillian().to('dense')
    with pytest.warns(RuntimeWarning):
        rho = steadystate(L, method='power', use_precond=True, power_maxiter=200, power_tol=1e-10)
    _assert_valid_density_matrix(rho)

def test_steadystate_power_maxiter_exceeded_raises_s0_20():
    L = _amplitude_damping_liouvillian()
    with pytest.raises(Exception):
        steadystate(L, method='power', power_maxiter=1, power_tol=1e-30)

def test_steadystate_three_level_system_s0_21():
    """Three-level system with decay from |2> -> |1> -> |0>."""
    a = destroy(3)
    H = 0 * qeye(3)
    c_ops = [np.sqrt(1.0) * a, np.sqrt(0.5) * a]
    L = liouvillian(H, c_ops)
    rho = steadystate(L, method='direct')
    _assert_valid_density_matrix(rho, dim=3)
    expected = np.zeros((3, 3))
    expected[0, 0] = 1.0
    assert np.allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_composite_two_qubit_s0_22():
    """Two-qubit system: local amplitude damping on each qubit."""
    sm = destroy(2)
    I = qeye(2)
    c_ops = [np.sqrt(1.0) * qutip.tensor(sm, I), np.sqrt(1.0) * qutip.tensor(I, sm)]
    H = 0 * qutip.tensor(I, I)
    L = liouvillian(H, c_ops)
    rho = steadystate(L, method='direct')
    _assert_valid_density_matrix(rho, dim=4)
    expected = np.zeros((4, 4))
    expected[0, 0] = 1.0
    assert np.allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_direct_internal_s0_23():
    L = _amplitude_damping_liouvillian()
    rho = _steadystate_direct(L, weight=0, method='solve')
    _assert_valid_density_matrix(rho)

def test_steadystate_eigen_internal_s0_24():
    L = _amplitude_damping_liouvillian()
    rho = _steadystate_eigen(L)
    _assert_valid_density_matrix(rho)

def test_steadystate_svd_internal_s0_25():
    L = _amplitude_damping_liouvillian()
    rho = _steadystate_svd(L)
    _assert_valid_density_matrix(rho)

def test_permute_wbm_roundtrip_s0_26():
    L = _amplitude_damping_liouvillian().to('csr')
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp = _permute_wbm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == b.shape

def test_permute_rcm_roundtrip_s0_27():
    L = _amplitude_damping_liouvillian().to('csr')
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp, perm = _permute_rcm(L.data, b)
    assert Lp.shape == L.data.shape
    assert bp.shape == b.shape
    assert len(perm) == L.shape[0]

def test_reverse_rcm_identity_s0_28():
    L = _amplitude_damping_liouvillian().to('csr')
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp, perm = _permute_rcm(L.data, b)
    rev = _reverse_rcm(bp, perm)
    assert rev.shape == b.shape

def test_steadystate_floquet_basic_s0_29():
    """Floquet steady state for a driven two-level system."""
    sm = destroy(2)
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sm]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    _assert_valid_density_matrix(rho)

def test_steadystate_floquet_sparse_s0_30():
    sm = destroy(2)
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sm]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    _assert_valid_density_matrix(rho)

def test_steadystate_floquet_zero_drive_s0_31():
    """With zero drive, Floquet steady state should match the undriven one."""
    sm = destroy(2)
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(1.0) * sm]
    Op_t = 0 * sigmax()
    rho_floquet = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    rho_direct = steadystate(liouvillian(H_0, c_ops), method='direct')
    assert np.allclose(rho_floquet.full(), rho_direct.full(), atol=1e-05)

def test_pseudo_inverse_with_w_s0_32():
    L = _amplitude_damping_liouvillian()
    R = pseudo_inverse(L, w=0.5)
    assert R.shape == L.shape

def test_pseudo_inverse_method_pinv_s0_33():
    L = _amplitude_damping_liouvillian()
    R = pseudo_inverse(L, method='pinv')
    assert R.shape == L.shape

def test_pseudo_inverse_method_direct_dense_s0_34():
    L = _amplitude_damping_liouvillian()
    R = pseudo_inverse(L, method='direct', sparse=False)
    assert R.shape == L.shape

def test_pseudo_inverse_quantitative_s0_35():
    """Verify pseudo-inverse satisfies the defining relation.

    For a Liouvillian L with steady state rho_ss, the pseudo-inverse R
    should satisfy: R = Q (L + eps)^-1 Q where Q = I - |rho_ss><I|.
    We check that R @ L @ R ≈ R (idempotent-like property on the
    projected subspace).
    """
    L = _amplitude_damping_liouvillian()
    rhoss = steadystate(L, method='direct')
    R = pseudo_inverse(L, rhoss=rhoss, method='pinv')
    RLR = R * L * R
    assert np.allclose(RLR.full(), R.full(), atol=1e-05)

def test_pseudo_inverse_three_level_s0_36():
    a = destroy(3)
    H = 0 * qeye(3)
    c_ops = [np.sqrt(1.0) * a]
    L = liouvillian(H, c_ops)
    R = pseudo_inverse(L, method='pinv')
    assert R.shape == L.shape
    assert R.dims == L.dims

# === Segment 1 ===
import numpy as np
import pytest
import warnings
import qutip
from qutip import Qobj, qeye, destroy, liouvillian, sigmaz, sigmax
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _amplitude_damping_liouvillian_s1(gamma=1.0):
    sm = destroy(2)
    H = 0 * qeye(2)
    return liouvillian(H, [np.sqrt(gamma) * sm])

def _thermal_liouvillian_s1(nth=0.5, gamma=1.0):
    sm = destroy(2)
    H = 0 * qeye(2)
    c_ops = [np.sqrt(gamma * (nth + 1)) * sm, np.sqrt(gamma * nth) * sm.dag()]
    return liouvillian(H, c_ops)

def _assert_valid_density_matrix_s1(rho, dim=2, tol=1e-06):
    arr = rho.full()
    assert arr.shape == (dim, dim)
    assert np.allclose(arr, arr.conj().T, atol=tol)
    assert abs(np.trace(arr) - 1.0) < tol
    eigvals = np.linalg.eigvalsh(arr)
    assert np.all(eigvals > -tol)

def test_pseudo_inverse_pinv_method_s1_1():
    """pseudo_inverse with method='pinv' (line 489)."""
    L = _amplitude_damping_liouvillian_s1()
    R = pseudo_inverse(L, method='pinv')
    assert isinstance(R, Qobj)
    assert R.shape == L.shape
    Larr = L.full()
    Rarr = R.full()
    assert np.allclose(Larr @ Rarr @ Larr, Larr, atol=1e-06)

def test_pseudo_inverse_with_w_frequency_s1_2():
    """pseudo_inverse with nonzero w."""
    L = _amplitude_damping_liouvillian_s1()
    rhoss = steadystate(L)
    R = pseudo_inverse(L, rhoss=rhoss, w=0.5, method='splu')
    assert isinstance(R, Qobj)
    assert R.shape == L.shape

def test_steadystate_hamiltonian_with_c_ops_s1_3():
    """steadystate given a Hamiltonian + c_ops (line 133)."""
    H = 0.5 * sigmaz()
    sm = destroy(2)
    rho = steadystate(H, [np.sqrt(1.0) * sm])
    _assert_valid_density_matrix_s1(rho)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_invalid_method_raises_s1_4():
    """steadystate with invalid method raises ValueError (line 140)."""
    L = _amplitude_damping_liouvillian_s1()
    with pytest.raises(ValueError):
        steadystate(L, method='not_a_method')

def test_steadystate_invalid_solver_raises_s1_5():
    """steadystate with invalid solver raises ValueError (line 146)."""
    L = _amplitude_damping_liouvillian_s1()
    with pytest.raises(ValueError):
        steadystate(L, method='direct', solver='not_a_solver')

def test_steadystate_power_wbm_non_csr_warns_s1_6():
    """_steadystate_power use_wbm non-CSR warns (line 282)."""
    L = _amplitude_damping_liouvillian_s1()
    Ld = Qobj(L.full(), dims=L.dims, isherm=False)
    assert isinstance(Ld.data, _data.Dense)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = _steadystate_power(Ld, use_wbm=True, power_maxiter=100, power_tol=1e-12)
        assert any(('Only CSR matrices can be permuted' in str(wi.message) for wi in w))
    _assert_valid_density_matrix_s1(rho)

def test_steadystate_power_rcm_non_csr_warns_s1_7():
    """_steadystate_power use_rcm non-CSR warns (line 289)."""
    L = _amplitude_damping_liouvillian_s1()
    Ld = Qobj(L.full(), dims=L.dims, isherm=False)
    assert isinstance(Ld.data, _data.Dense)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = _steadystate_power(Ld, use_rcm=True, power_maxiter=100, power_tol=1e-12)
        assert any(('Only CSR matrices can be permuted' in str(wi.message) for wi in w))
    _assert_valid_density_matrix_s1(rho)

def test_steadystate_power_precond_non_sparse_warns_s1_8():
    """_steadystate_power use_precond non-sparse warns (line 294)."""
    L = _amplitude_damping_liouvillian_s1()
    Ld = Qobj(L.full(), dims=L.dims, isherm=False)
    assert isinstance(Ld.data, _data.Dense)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rho = _steadystate_power(Ld, use_precond=True, power_maxiter=100, power_tol=1e-12)
        assert any(('Only sparse solver use preconditioners' in str(wi.message) for wi in w))
    _assert_valid_density_matrix_s1(rho)

def test_steadystate_power_maxiter_exceeded_raises_s1_9():
    """_steadystate_power raises when maxiter exceeded (lines 306-307)."""
    L = _amplitude_damping_liouvillian_s1()
    with pytest.raises(Exception, match='Failed to find steady state'):
        _steadystate_power(L.copy(), power_maxiter=0, power_tol=1e-12)

def test_steadystate_floquet_basic_s1_10():
    """steadystate_floquet returns a valid density matrix."""
    H_0 = 0.5 * sigmaz()
    sm = destroy(2)
    c_ops = [np.sqrt(1.0) * sm]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    _assert_valid_density_matrix_s1(rho)

def test_steadystate_floquet_sparse_s1_11():
    """steadystate_floquet with sparse=True."""
    H_0 = 0.5 * sigmaz()
    sm = destroy(2)
    c_ops = [np.sqrt(1.0) * sm]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    _assert_valid_density_matrix_s1(rho)

def test_steadystate_direct_returns_valid_s1_12():
    L = _amplitude_damping_liouvillian_s1()
    rho = _steadystate_direct(L, 0)
    _assert_valid_density_matrix_s1(rho)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_eigen_returns_valid_s1_13():
    L = _amplitude_damping_liouvillian_s1()
    rho = _steadystate_eigen(L)
    _assert_valid_density_matrix_s1(rho)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_svd_returns_valid_s1_14():
    L = _amplitude_damping_liouvillian_s1()
    rho = _steadystate_svd(L)
    _assert_valid_density_matrix_s1(rho)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(rho.full(), expected, atol=1e-06)

def test_steadystate_thermal_steady_state_s1_15():
    """Thermal Liouvillian steady state matches Gibbs state."""
    nth = 0.5
    L = _thermal_liouvillian_s1(nth=nth)
    rho = steadystate(L)
    _assert_valid_density_matrix_s1(rho)
    p0 = (nth + 1) / (2 * nth + 1)
    p1 = nth / (2 * nth + 1)
    expected = np.diag([p0, p1])
    assert np.allclose(rho.full(), expected, atol=1e-06)
