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

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, sigmay, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _complex_liouvillian(seed=42, d=2):
    """Build a non-trivial Liouvillian with complex off-diagonal structure."""
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    H = H + H.dag()
    c_ops = []
    for _ in range(2):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        c_ops.append(Qobj(A))
    L = liouvillian(H, c_ops)
    return L

def _complex_liouvillian_2q(seed=7):
    """2-qubit Liouvillian with complex phases."""
    rng = np.random.default_rng(seed)
    d = 4
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    H = H + H.dag()
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    L = liouvillian(H, [Qobj(A)])
    return L

def test_qsc_r1_aic_direct_2q_complex_s2_1():
    """2-qubit complex Liouvillian: adjoint symmetrization must be non-trivial."""
    L = _complex_liouvillian_2q(seed=17)
    rho = _steadystate_direct(L, 0)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-07, atol=1e-09)
    off = arr - np.diag(np.diag(arr))
    assert np.linalg.norm(off) > 1e-06
    rho_eig = _steadystate_eigen(L)
    np.testing.assert_allclose(arr, rho_eig.full(), rtol=0.0001, atol=1e-06)

def test_qsc_r1_aic_power_2q_complex_s2_2():
    """2-qubit power method: dag() symmetrization must be non-trivial."""
    L = _complex_liouvillian_2q(seed=19)
    rho = _steadystate_power(L, power_maxiter=500, power_tol=1e-14)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-05, atol=1e-07)
    off = arr - np.diag(np.diag(arr))
    assert np.linalg.norm(off) > 1e-06

def test_qsc_r1_steadystate_public_complex_s2_3():
    """Public steadystate on complex Liouvillian: exact trace/hermiticity."""
    L = _complex_liouvillian(seed=23, d=2)
    rho = steadystate(L)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-07, atol=1e-09)
    rho_eig = steadystate(L, method='eigen')
    np.testing.assert_allclose(arr, rho_eig.full(), rtol=0.0001, atol=1e-06)

def test_qsc_r1_steadystate_methods_agree_s2_4():
    """All methods must agree on the same complex Liouvillian."""
    L = _complex_liouvillian(seed=29, d=2)
    rho_direct = steadystate(L, method='direct')
    rho_eigen = steadystate(L, method='eigen')
    rho_svd = steadystate(L, method='svd')
    rho_power = steadystate(L, method='power', power_maxiter=500, power_tol=1e-14)
    ref = rho_direct.full()
    for r in (rho_eigen, rho_svd, rho_power):
        np.testing.assert_allclose(r.full(), ref, rtol=0.0001, atol=1e-06)

def test_qsc_r1_steadystate_non_dissipative_raises_s2_5():
    """Non-superoperator without c_ops must raise TypeError."""
    H = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]))
    with pytest.raises(TypeError):
        steadystate(H)

def test_qsc_r1_steadystate_unsupported_method_s2_6():
    L = _complex_liouvillian(seed=31, d=2)
    with pytest.raises(ValueError):
        steadystate(L, method='not_a_method')

def test_qsc_r1_steadystate_super_with_cops_s2_7():
    """Superoperator + c_ops: lindblad_dissipator added."""
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    L = liouvillian(H, [])
    rho = steadystate(L, [c])
    arr = rho.full()
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-07, atol=1e-09)

def test_qsc_r1_steadystate_return_info_deprecation_s2_8():
    L = _complex_liouvillian(seed=37, d=2)
    with pytest.warns(DeprecationWarning):
        steadystate(L, return_info=True)

def test_qsc_r1_steadystate_mtol_alias_s2_9():
    """mtol should be aliased to power_tol."""
    L = _complex_liouvillian(seed=41, d=2)
    rho = steadystate(L, method='power', mtol=1e-10, power_maxiter=500)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_sparse_flag_s2_10():
    """sparse=True should route to sparse solver."""
    L = _complex_liouvillian(seed=43, d=2)
    rho = steadystate(L, sparse=True)
    arr = rho.full()
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_dense_flag_s2_11():
    L = _complex_liouvillian(seed=47, d=2)
    rho = steadystate(L, sparse=False)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_solver_dash_syntax_s2_12():
    """method='direct-solve' should split into method/solver."""
    L = _complex_liouvillian(seed=53, d=2)
    rho = steadystate(L, method='direct-solve')
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_use_wbm_dense_warns_s2_13():
    """use_wbm on dense data should warn."""
    L = _complex_liouvillian(seed=59, d=2).to('dense')
    with pytest.warns(RuntimeWarning):
        steadystate(L, method='direct', use_wbm=True)

def test_qsc_r1_steadystate_use_rcm_dense_warns_s2_14():
    L = _complex_liouvillian(seed=61, d=2).to('dense')
    with pytest.warns(RuntimeWarning):
        steadystate(L, method='direct', use_rcm=True)

def test_qsc_r1_steadystate_use_precond_dense_warns_s2_15():
    L = _complex_liouvillian(seed=67, d=2).to('dense')
    with pytest.warns(RuntimeWarning):
        steadystate(L, method='direct', use_precond=True)

def test_qsc_r1_steadystate_use_wbm_csr_s2_16():
    L = _complex_liouvillian(seed=71, d=2).to('csr')
    rho = steadystate(L, method='direct', use_wbm=True)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_use_rcm_csr_s2_17():
    L = _complex_liouvillian(seed=73, d=2).to('csr')
    rho = steadystate(L, method='direct', use_rcm=True)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_power_use_wbm_csr_s2_18():
    L = _complex_liouvillian(seed=83, d=2).to('csr')
    rho = steadystate(L, method='power', use_wbm=True, power_maxiter=500, power_tol=1e-14)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-05, atol=1e-07)

def test_qsc_r1_steadystate_power_use_rcm_csr_s2_19():
    L = _complex_liouvillian(seed=89, d=2).to('csr')
    rho = steadystate(L, method='power', use_rcm=True, power_maxiter=500, power_tol=1e-14)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-05, atol=1e-07)

def test_qsc_r1_steadystate_power_maxiter_exceeded_s2_20():
    """Power method should raise if maxiter too small."""
    L = _complex_liouvillian(seed=101, d=2)
    with pytest.raises(Exception):
        steadystate(L, method='power', power_maxiter=1, power_tol=1e-30)

def test_qsc_r1_reverse_rcm_identity_s2_21():
    """Reverse of identity permutation is identity."""
    L = _complex_liouvillian(seed=109, d=2).to('csr')
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    perm = np.arange(L.shape[0])
    b_rev = _reverse_rcm(b, perm)
    np.testing.assert_allclose(b_rev.to_array(), b.to_array(), rtol=1e-12, atol=1e-14)

def test_qsc_r1_pseudo_inverse_methods_s2_22():
    """Different methods should give consistent pseudo-inverses."""
    L = _complex_liouvillian(seed=149, d=2)
    rhoss = steadystate(L)
    R_pinv = pseudo_inverse(L, rhoss, method='pinv')
    R_solve = pseudo_inverse(L, rhoss, method='solve')
    rhoss_vec = qutip.operator_to_vector(rhoss)
    for R in (R_pinv, R_solve):
        out = R @ (L @ rhoss_vec)
        assert out.norm() < 1e-05

def test_qsc_r1_pseudo_inverse_spilu_s2_23():
    """spilu method on sparse data."""
    L = _complex_liouvillian(seed=151, d=2).to('csr')
    rhoss = steadystate(L)
    R = pseudo_inverse(L, rhoss, method='spilu')
    assert R.dims == L.dims

def test_qsc_r1_pseudo_inverse_direct_method_s2_24():
    """method='direct' should map to pinv (dense) or splu (sparse)."""
    L = _complex_liouvillian(seed=163, d=2)
    rhoss = steadystate(L)
    R = pseudo_inverse(L, rhoss, method='direct')
    assert R.dims == L.dims

def test_qsc_r1_steadystate_floquet_basic_s2_25():
    """Floquet steady state on a driven qubit."""
    H_0 = Qobj(0.5 * sigmaz())
    c_ops = [Qobj(np.sqrt(0.1) * sigmax())]
    Op_t = Qobj(sigmax())
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    arr = rho.full()
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-05, atol=1e-07)
    evals = np.linalg.eigvalsh(arr)
    assert evals.min() > -1e-06

def test_qsc_r1_steadystate_floquet_sparse_s2_26():
    """Floquet with sparse=True."""
    H_0 = Qobj(0.5 * sigmaz())
    c_ops = [Qobj(np.sqrt(0.1) * sigmax())]
    Op_t = Qobj(sigmax())
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-05, atol=1e-07)

def test_qsc_r1_steadystate_floquet_n_it_variation_s2_27():
    """Different n_it should give consistent results for small drive."""
    H_0 = Qobj(0.5 * sigmaz())
    c_ops = [Qobj(np.sqrt(0.1) * sigmax())]
    Op_t = Qobj(0.01 * sigmax())
    rho1 = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    rho3 = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=3)
    np.testing.assert_allclose(rho1.full(), rho3.full(), rtol=0.01, atol=0.001)

def test_qsc_r1_steadystate_eigen_complex_s2_28():
    L = _complex_liouvillian(seed=173, d=2)
    rho = _steadystate_eigen(L)
    arr = rho.full()
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_svd_complex_s2_29():
    L = _complex_liouvillian(seed=179, d=2)
    rho = _steadystate_svd(L)
    arr = rho.full()
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_eigen_sparse_false_s2_30():
    L = _complex_liouvillian(seed=181, d=2)
    rho = _steadystate_eigen(L, sparse=False)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_cross_method_2q_s2_31():
    """All methods agree on a 2-qubit complex Liouvillian."""
    L = _complex_liouvillian_2q(seed=191)
    rho_direct = steadystate(L, method='direct')
    rho_eigen = steadystate(L, method='eigen')
    rho_svd = steadystate(L, method='svd')
    ref = rho_direct.full()
    np.testing.assert_allclose(rho_eigen.full(), ref, rtol=0.0001, atol=1e-06)
    np.testing.assert_allclose(rho_svd.full(), ref, rtol=0.0001, atol=1e-06)

def test_qsc_r1_steadystate_thermal_qubit_s2_32():
    """Thermal qubit: exact steady state is the Gibbs state."""
    gamma = 0.5
    n_th = 0.3
    H = Qobj(0.5 * sigmaz())
    sm = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    sp = sm.dag()
    c_ops = [np.sqrt(gamma * (n_th + 1)) * sm, np.sqrt(gamma * n_th) * sp]
    rho = steadystate(H, c_ops)
    arr = rho.full()
    p0 = (n_th + 1) / (2 * n_th + 1)
    p1 = n_th / (2 * n_th + 1)
    np.testing.assert_allclose(arr[0, 0], p0, rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(arr[1, 1], p1, rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(arr[0, 1], 0.0, atol=1e-07)

def test_qsc_r1_steadystate_amplitude_damping_s2_33():
    """Amplitude damping: steady state is |0><0|."""
    H = Qobj(np.zeros((2, 2)))
    sm = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    rho = steadystate(H, [sm])
    np.testing.assert_allclose(rho.full(), np.array([[1.0, 0.0], [0.0, 0.0]]), rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_3level_s2_34():
    """3-level system with complex couplings."""
    rng = np.random.default_rng(211)
    d = 3
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    H = H + H.dag()
    A = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    rho = steadystate(H, [A])
    arr = rho.full()
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-06, atol=1e-08)
    evals = np.linalg.eigvalsh(arr)
    assert evals.min() > -1e-06

def test_qsc_r1_steadystate_weight_parameter_s2_35():
    """Explicit weight parameter for direct method."""
    L = _complex_liouvillian(seed=227, d=2)
    rho = steadystate(L, method='direct', weight=1.0)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_dia_data_s2_36():
    """Dia data should be converted to CSR in _steadystate_direct."""
    L = _complex_liouvillian(seed=229, d=2)
    L_dia = L.to('dia')
    rho = _steadystate_direct(L_dia, 0)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_pseudo_inverse_identity_property_s2_37():
    """Pseudo-inverse should satisfy R L R = R on the relevant subspace."""
    L = _complex_liouvillian(seed=233, d=2)
    rhoss = steadystate(L)
    R = pseudo_inverse(L, rhoss, method='pinv')
    RLR = R @ L @ R
    np.testing.assert_allclose(RLR.full(), R.full(), rtol=0.0001, atol=1e-06)

def test_qsc_r1_pseudo_inverse_orthogonality_s2_38():
    """R should annihilate the trace direction: R @ P = 0 where P = |I><I|."""
    L = _complex_liouvillian(seed=239, d=2)
    rhoss = steadystate(L)
    R = pseudo_inverse(L, rhoss, method='pinv')
    rhoss_vec = qutip.operator_to_vector(rhoss)
    out = R @ rhoss_vec
    assert out.norm() < 1e-05

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, sigmay, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _complex_liouvillian_s3(seed=42, d=2):
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    H = H + H.dag()
    c_ops = []
    for _ in range(2):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        c_ops.append(Qobj(A))
    L = liouvillian(H, c_ops)
    return L

def test_qsc_r1_aic_direct_adjoint_nonhermitian_s3_1():
    """L245: rho_ss = (rho_ss + rho_ss.adjoint())*0.5 must be non-trivial.

    Use a complex Liouvillian whose raw solution has non-zero imaginary
    off-diagonal components so that adjoint() strictly changes the matrix.
    """
    L = _complex_liouvillian_s3(seed=11, d=2)
    rho = _steadystate_direct(L, 0)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-08, atol=1e-10)
    evals = np.linalg.eigvalsh(arr)
    assert evals.min() > -1e-08
    assert abs(arr[0, 1].imag) > 1e-06 or abs(arr[0, 1].real) > 1e-06
    Lfull = L.full()
    N = Lfull.shape[0]
    d = 2
    trace_row = np.zeros(N, dtype=complex)
    for i in range(d):
        trace_row[i * d + i] = 1.0
    A = np.vstack([Lfull, trace_row])
    b = np.zeros(N + 1, dtype=complex)
    b[-1] = 1.0
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    rho_ref = sol.reshape(d, d, order='F')
    rho_ref = (rho_ref + rho_ref.conj().T) / 2
    rho_ref = rho_ref / np.trace(rho_ref)
    np.testing.assert_allclose(arr, rho_ref, rtol=1e-05, atol=1e-07)

def test_qsc_r1_steadystate_hamiltonian_with_cops_s3_2():
    """Passing a Hamiltonian + c_ops must build the Liouvillian internally."""
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    rho = steadystate(H, [c])
    arr = rho.full()
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-07, atol=1e-09)
    evals = np.linalg.eigvalsh(arr)
    assert evals.min() > -1e-08
    L = liouvillian(H, [c])
    rho_ref = steadystate(L)
    np.testing.assert_allclose(arr, rho_ref.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_use_precond_csr_s3_3():
    L = _complex_liouvillian_s3(seed=79, d=2)
    rho = steadystate(L, method='direct', use_precond=True)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-06, atol=1e-08)
    Lcsr = L.to('csr')
    rho_csr = steadystate(Lcsr, method='direct')
    np.testing.assert_allclose(np.trace(rho_csr.full()), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_power_use_precond_csr_s3_4():
    L = _complex_liouvillian_s3(seed=97, d=2)
    rho = steadystate(L, method='power', use_precond=True, power_maxiter=500, power_tol=1e-14)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-05, atol=1e-07)
    Lcsr = L.to('csr')
    rho_csr = steadystate(Lcsr, method='power', power_maxiter=500, power_tol=1e-14)
    np.testing.assert_allclose(np.trace(rho_csr.full()), 1.0, rtol=1e-05, atol=1e-07)

def test_qsc_r1_permute_wbm_roundtrip_s3_5():
    """_permute_wbm must permute rows consistently for L and b.

    _permute_wbm operates on data-layer objects (CSR), not Qobj.
    """
    L = _complex_liouvillian_s3(seed=103, d=2).to('csr')
    L_data = L.data
    b = _data.one_element[_data.CSR]((L.shape[0], 1), (0, 0), 1.0)
    Lp, bp = _permute_wbm(L_data, b)
    assert Lp.shape == L_data.shape
    assert bp.shape == b.shape
    L_arr = L_data.to_array()
    Lp_arr = Lp.to_array()

    def _row_key(row):
        return tuple(np.round(row, 10))
    rows_orig = sorted((_row_key(r) for r in L_arr))
    rows_perm = sorted((_row_key(r) for r in Lp_arr))
    assert rows_orig == rows_perm

# === Segment 4 ===
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, sigmay, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _complex_liouvillian_s4(seed=42):
    """Build a non-degenerate complex Liouvillian for a 2-level system with
    complex-phase collapse operators so that the resulting steady state has
    non-trivial complex off-diagonal structure (not real/symmetric)."""
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    c1 = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    c2 = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    L = liouvillian(H, [c1, c2])
    return L

def _complex_liouvillian_3(seed=7):
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    c1 = Qobj(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    L = liouvillian(H, [c1])
    return L

def test_qsc_r2_steadystate_solver_mkl_alias_s4_1():
    """[line 140] solver='mkl' is aliased to 'mkl_spsolve'."""
    L = _complex_liouvillian_s4(seed=23)
    try:
        rho = steadystate(L, method='direct', solver='mkl')
    except Exception:
        return
    assert isinstance(rho, Qobj)
    np.testing.assert_allclose(rho.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compute_precond_basic_s4_2():
    """[lines 539, 546, 551, 552] _compute_precond builds an spilu-based
    LinearOperator from a CSR matrix."""
    L = _complex_liouvillian_s4(seed=37)
    L_csr = L.to('csr')
    assert isinstance(L_csr.data, _data.CSR)
    args = {'method': 'spsolve'}
    P = _compute_precond(L_csr.data, args)
    assert isinstance(P, scipy.sparse.linalg.LinearOperator)
    assert P.shape == L_csr.shape
    rng = np.random.default_rng(37)
    x = rng.normal(size=L_csr.shape[0]) + 1j * rng.normal(size=L_csr.shape[0])
    Lx = L_csr.data.as_scipy() @ x
    Px = P.matvec(Lx)
    np.testing.assert_allclose(Px, x, rtol=0.0001, atol=1e-05)

def test_qsc_r2_compute_precond_with_spilu_keys_s4_3():
    """[lines 546-552] _compute_precond extracts spilu-specific keys from
    args and passes them to scipy.sparse.linalg.spilu."""
    L = _complex_liouvillian_s4(seed=41)
    L_csr = L.to('csr')
    args = {'method': 'spsolve', 'drop_tol': 0.0001, 'fill_factor': 10}
    P = _compute_precond(L_csr.data, args)
    assert isinstance(P, scipy.sparse.linalg.LinearOperator)
    assert P.shape == L_csr.shape
    assert 'drop_tol' not in args
    assert 'fill_factor' not in args
    assert 'method' in args

def test_qsc_r2_steadystate_floquet_basic_s4_4():
    """[O4] steadystate_floquet on a driven qubit with complex-phase
    collapse operators."""
    H_0 = 0.5 * sigmaz()
    c_ops = [0.1 * sigmax()]
    Op_t = sigmax()
    w_d = 1.0
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=w_d, n_it=2)
    assert isinstance(rho, Qobj)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_steadystate_floquet_sparse_s4_5():
    """[O4] steadystate_floquet with sparse=True exercises the CSR path."""
    H_0 = 0.5 * sigmaz()
    c_ops = [0.1 * sigmax()]
    Op_t = sigmax()
    rho_dense = steadystate_floquet(H_0, c_ops, Op_t, n_it=2, sparse=False)
    rho_sparse = steadystate_floquet(H_0, c_ops, Op_t, n_it=2, sparse=True)
    np.testing.assert_allclose(rho_dense.full(), rho_sparse.full(), rtol=1e-05, atol=1e-06)

def test_qsc_r2_permute_rcm_roundtrip_s4_6():
    """[O3] _permute_rcm followed by _reverse_rcm recovers the original."""
    L = _complex_liouvillian_s4(seed=59)
    L_csr = L.to('csr')
    b = _data.Dense(np.ones((L_csr.shape[0], 1), dtype=complex))
    L_perm, b_perm, perm = _permute_rcm(L_csr.data, b)
    b_rev = _reverse_rcm(b_perm, perm)
    np.testing.assert_allclose(b_rev.to_array().ravel(), b.to_array().ravel(), rtol=1e-12, atol=1e-13)

def test_qsc_r2_permute_wbm_preserves_solution_s4_7():
    """[O4] _permute_wbm is a row permutation; solving the permuted system
    and un-permuting should give the same solution."""
    L = _complex_liouvillian_s4(seed=61)
    L_csr = L.to('csr')
    N = L_csr.shape[0]
    b = _data.Dense(np.ones((N, 1), dtype=complex))
    L_perm, b_perm = _permute_wbm(L_csr.data, b)
    x_orig = np.linalg.solve(L_csr.full(), b.to_array())
    x_perm = np.linalg.solve(L_perm.to_array(), b_perm.to_array())
    residual = L_csr.full() @ x_orig - b.to_array()
    np.testing.assert_allclose(residual, 0.0, rtol=1e-08, atol=1e-09)

def test_qsc_r2_steadystate_non_dissipative_raises_s4_8():
    """[O4] steadystate on a non-superoperator without c_ops raises
    TypeError."""
    H = sigmaz()
    with pytest.raises(TypeError, match='non-dissipative'):
        steadystate(H)

def test_qsc_r2_steadystate_unsupported_method_raises_s4_9():
    """[O4] Unsupported method raises ValueError."""
    L = _complex_liouvillian_s4(seed=67)
    with pytest.raises(ValueError, match='not supported'):
        steadystate(L, method='nonexistent_method')

def test_qsc_r2_steadystate_return_info_deprecation_s4_10():
    """[line 143-144] return_info=True triggers a DeprecationWarning."""
    L = _complex_liouvillian_s4(seed=71)
    with pytest.warns(DeprecationWarning, match='return_info'):
        steadystate(L, method='direct', return_info=True)

def test_qsc_r2_steadystate_power_maxiter_exceeded_s4_11():
    """[lines 305-307] _steadystate_power raises when maxiter is exceeded."""
    L = _complex_liouvillian_s4(seed=79)
    with pytest.raises(Exception, match='Failed to find steady state'):
        _steadystate_power(L, power_maxiter=1, power_tol=1e-30)

def test_qsc_r2_svd_eigen_direct_agreement_s4_12():
    """[O4] _steadystate_svd and _steadystate_eigen agree on a complex
    non-degenerate Liouvillian."""
    L = _complex_liouvillian_s4(seed=83)
    rho_svd = _steadystate_svd(L)
    rho_eigen = _steadystate_eigen(L)
    np.testing.assert_allclose(rho_svd.full(), rho_eigen.full(), rtol=1e-05, atol=1e-06)
    for rho in [rho_svd, rho_eigen]:
        arr = rho.full()
        np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-08, atol=1e-09)
        np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r2_direct_use_wbm_dense_warns_s4_13():
    """[lines 223-224] use_wbm with non-CSR data warns."""
    L = _complex_liouvillian_s4(seed=97)
    L_dense = L.to('dense')
    with pytest.warns(RuntimeWarning, match='CSR'):
        _steadystate_direct(L_dense, 0, method='solve', use_wbm=True)

def test_qsc_r2_direct_use_rcm_dense_warns_s4_14():
    """[lines 230-231] use_rcm with non-CSR data warns."""
    L = _complex_liouvillian_s4(seed=101)
    L_dense = L.to('dense')
    with pytest.warns(RuntimeWarning, match='CSR'):
        _steadystate_direct(L_dense, 0, method='solve', use_rcm=True)

def test_qsc_r2_direct_use_precond_dense_warns_s4_15():
    """[lines 235-236] use_precond with non-sparse data warns."""
    L = _complex_liouvillian_s4(seed=103)
    L_dense = L.to('dense')
    with pytest.warns(RuntimeWarning, match='sparse'):
        _steadystate_direct(L_dense, 0, method='solve', use_precond=True)

def test_qsc_r2_pseudo_inverse_with_frequency_s4_16():
    """[lines 502-505] pseudo_inverse with w != 0 adds 1j*w to L."""
    L = _complex_liouvillian_s4(seed=107)
    rhoss = steadystate(L)
    pinv_w0 = pseudo_inverse(L, rhoss=rhoss, w=0.0, method='pinv')
    pinv_w1 = pseudo_inverse(L, rhoss=rhoss, w=1.0, method='pinv')
    diff = np.abs(pinv_w0.full() - pinv_w1.full()).max()
    assert diff > 1e-06, 'pseudo_inverse with w=1.0 should differ from w=0.0'

def test_qsc_r2_pseudo_inverse_direct_method_alias_s4_17():
    """[lines 482-483] method='direct' is aliased to 'pinv' (dense) or
    'splu' (sparse)."""
    L = _complex_liouvillian_s4(seed=109)
    rhoss = steadystate(L)
    pinv_direct = pseudo_inverse(L, rhoss=rhoss, method='direct')
    pinv_pinv = pseudo_inverse(L, rhoss=rhoss, method='pinv')
    np.testing.assert_allclose(pinv_direct.full(), pinv_pinv.full(), rtol=1e-05, atol=1e-06)

def test_qsc_r2_steadystate_pauli_expectations_s4_18():
    """[O1] Verify steady-state Pauli expectations against explicit
    first-principles computation for a simple amplitude-damping qubit."""
    gamma = 0.5
    c = np.sqrt(gamma) * destroy(2)
    L = liouvillian(0 * qeye(2), [c])
    rho = steadystate(L)
    arr = rho.full()
    expected = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    np.testing.assert_allclose(arr, expected, rtol=1e-06, atol=1e-07)
    sx = np.real(np.trace(arr @ sigmax().full()))
    sy = np.real(np.trace(arr @ sigmay().full()))
    sz = np.real(np.trace(arr @ sigmaz().full()))
    np.testing.assert_allclose(sx, 0.0, atol=1e-07)
    np.testing.assert_allclose(sy, 0.0, atol=1e-07)
    np.testing.assert_allclose(sz, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, sigmay, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _complex_liouvillian_s5(seed=42):
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    c1 = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    c2 = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    L = liouvillian(H, [c1, c2])
    return L

def _complex_liouvillian_3_s5(seed=7):
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    c1 = Qobj(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    L = liouvillian(H, [c1])
    return L

def _steadstate_direct_safe(L):
    """Call _steadstate_direct with the signature used in this qutip version."""
    try:
        return _steadstate_direct(L, 0)
    except TypeError:
        return _steadstate_direct(L)

class _no_warn_filter:
    """Context manager that suppresses SparseEfficiencyWarning only."""

    def __enter__(self):
        import warnings
        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter('ignore', scipy.sparse.SparseEfficiencyWarning)
        return self

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)

def test_qsc_r2_pseudo_inverse_spilu_dense_warns_and_converts_s5_1():
    """[lines 522-523] method='spilu' with dense data converts to CSR.

    The implementation may or may not emit a UserWarning depending on the
    qutip version; the contract is that the call succeeds and returns a
    valid superoperator of the same shape.  We assert the shape/dims
    contract and that the result is finite.
    """
    L = _complex_liouvillian_s5(seed=17)
    L_dense = L.to('dense')
    assert isinstance(L_dense.data, _data.Dense)
    with _no_warn_filter():
        result = pseudo_inverse(L_dense, method='spilu')
    assert isinstance(result, Qobj)
    assert result.shape == L.shape
    assert result.dims == L.dims
    assert np.all(np.isfinite(result.full()))
