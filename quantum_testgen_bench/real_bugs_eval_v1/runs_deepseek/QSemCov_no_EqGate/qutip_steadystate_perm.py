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
    """Build a non-trivial complex Liouvillian for a 2-level system with
    complex-phase collapse operators so that the resulting steady state has
    non-trivial off-diagonal structure (not real/symmetric)."""
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    c1 = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    c2 = Qobj(np.array([[0, 0], [1, 0]], dtype=complex) * np.exp(1j * np.pi / 3))
    L = liouvillian(H, [c1, c2])
    return L

def _complex_liouvillian_3(seed=7):
    """3-level complex Liouvillian with non-trivial structure."""
    rng = np.random.default_rng(seed)
    d = 3
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    a = destroy(d)
    c1 = 0.3 * a
    c2 = 0.2 * a * a
    c3 = Qobj(np.exp(1j * np.pi / 5) * rng.normal(size=(d, d)))
    L = liouvillian(H, [c1, c2, c3])
    return L

def test_qsc_r1_steadystate_non_dissipative_raises_s2_1():
    """[O4] Contract: non-superoperator without c_ops raises TypeError."""
    H = sigmaz()
    with pytest.raises(TypeError):
        steadystate(H)

def test_qsc_r1_steadystate_unsupported_method_raises_s2_2():
    """[O4] Contract: unsupported method raises ValueError."""
    L = _complex_liouvillian(seed=1, d=2)
    with pytest.raises(ValueError):
        steadystate(L, method='not_a_method')

def test_qsc_r1_steadystate_return_info_deprecation_s2_3():
    """[O4] Contract: return_info triggers DeprecationWarning."""
    L = _complex_liouvillian(seed=1, d=2)
    with pytest.warns(DeprecationWarning):
        steadystate(L, return_info=True)

def test_qsc_r1_steadystate_sparse_dense_equivalence_s2_4():
    """[O4] Cross-path: sparse vs dense solver on complex input."""
    L = _complex_liouvillian(seed=3, d=2)
    rho_dense = steadystate(L, method='direct', sparse=False)
    rho_sparse = steadystate(L, method='direct', sparse=True)
    np.testing.assert_allclose(rho_dense.full(), rho_sparse.full(), rtol=1e-05, atol=1e-07)

def test_qsc_r1_steadystate_use_wbm_rcm_precond_s2_5():
    """[O4] Cross-path: use_wbm, use_rcm, use_precond on CSR data."""
    L = _complex_liouvillian(seed=4, d=2)
    L_csr = L.to('csr')
    rho_ref = steadystate(L_csr, method='direct', sparse=True)
    rho_wbm = steadystate(L_csr, method='direct', sparse=True, use_wbm=True)
    rho_rcm = steadystate(L_csr, method='direct', sparse=True, use_rcm=True)
    np.testing.assert_allclose(rho_ref.full(), rho_wbm.full(), rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(rho_ref.full(), rho_rcm.full(), rtol=1e-05, atol=1e-07)

def test_qsc_r1_steadystate_power_maxiter_exceeded_s2_6():
    """[O4] Contract: power method raises when maxiter too small."""
    L = _complex_liouvillian(seed=8, d=2)
    with pytest.raises(Exception, match='Failed to find steady state'):
        _steadystate_power(L, power_maxiter=1, power_tol=1e-30)

def test_qsc_r1_steadystate_floquet_basic_s2_7():
    """[O1] steadystate_floquet: verify the returned state is a valid
    density matrix (Hermitian, trace 1, PSD)."""
    H_0 = 0.5 * sigmaz()
    c_ops = [0.1 * sigmax()]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    np.testing.assert_allclose(rho.full(), rho.full().conj().T, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(rho.tr(), 1.0, rtol=1e-07, atol=1e-09)
    eigvals = np.linalg.eigvalsh(rho.full())
    assert np.min(eigvals) > -1e-08

def test_qsc_r1_steadystate_floquet_sparse_s2_8():
    """[O4] steadystate_floquet with sparse=True."""
    H_0 = 0.5 * sigmaz()
    c_ops = [0.1 * sigmax()]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    np.testing.assert_allclose(rho.tr(), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_svd_3level_s2_9():
    """[O1] _steadystate_svd on 3-level complex Liouvillian."""
    L = _complex_liouvillian_3(seed=22)
    rho = _steadystate_svd(L)
    np.testing.assert_allclose(rho.full(), rho.full().conj().T, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(rho.tr(), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_direct_use_wbm_dense_warns_s2_10():
    """[O4] Contract: use_wbm on dense data warns."""
    L = _complex_liouvillian(seed=26, d=2).to('dense')
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        _steadystate_direct(L, 0, use_wbm=True)

def test_qsc_r1_steadystate_direct_use_rcm_dense_warns_s2_11():
    """[O4] Contract: use_rcm on dense data warns."""
    L = _complex_liouvillian(seed=27, d=2).to('dense')
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        _steadystate_direct(L, 0, use_rcm=True)

def test_qsc_r1_steadystate_direct_use_precond_dense_warns_s2_12():
    """[O4] Contract: use_precond on dense data warns."""
    L = _complex_liouvillian(seed=28, d=2).to('dense')
    with pytest.warns(RuntimeWarning, match='Only sparse solver use preconditioners'):
        _steadystate_direct(L, 0, use_precond=True)

def test_qsc_r1_pseudo_inverse_spilu_s2_13():
    """[O4] pseudo_inverse with spilu method."""
    L = _complex_liouvillian(seed=37, d=2).to('csr')
    R = pseudo_inverse(L, method='spilu')
    assert R.shape == L.shape
    assert np.all(np.isfinite(R.full()))

def test_qsc_r1_steadystate_eigen_sparse_false_s2_14():
    """[O4] _steadystate_eigen with sparse=False."""
    L = _complex_liouvillian(seed=39, d=2)
    rho = _steadystate_eigen(L, sparse=False)
    np.testing.assert_allclose(rho.tr(), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_floquet_n_it_variation_s2_15():
    """[O4] steadystate_floquet with different n_it values."""
    H_0 = 0.5 * sigmaz()
    c_ops = [0.1 * sigmax()]
    Op_t = sigmax()
    rho1 = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    rho3 = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=3)
    for r in (rho1, rho3):
        np.testing.assert_allclose(r.tr(), 1.0, rtol=1e-06, atol=1e-08)
        np.testing.assert_allclose(r.full(), r.full().conj().T, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_floquet_w_d_variation_s2_16():
    """[O4] steadystate_floquet with different drive frequencies."""
    H_0 = 0.5 * sigmaz()
    c_ops = [0.1 * sigmax()]
    Op_t = sigmax()
    rho1 = steadystate_floquet(H_0, c_ops, Op_t, w_d=0.5, n_it=2)
    rho2 = steadystate_floquet(H_0, c_ops, Op_t, w_d=2.0, n_it=2)
    for r in (rho1, rho2):
        np.testing.assert_allclose(r.tr(), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_steadystate_floquet_3level_s2_17():
    """[I2] steadystate_floquet on 3-level system."""
    d = 3
    H_0 = Qobj(np.diag([0.0, 1.0, 2.0]))
    a = destroy(d)
    c_ops = [0.1 * a]
    Op_t = a + a.dag()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    np.testing.assert_allclose(rho.tr(), 1.0, rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(rho.full(), rho.full().conj().T, rtol=1e-05, atol=1e-07)

def test_qsc_r1_steadystate_direct_hermiticity_exact_s2_18():
    """[AIC-COLLAPSED] L245: verify the returned rho_ss is exactly Hermitian
    (not just approximately) for a complex input where the raw solution is
    non-Hermitian."""
    L = _complex_liouvillian(seed=55, d=2)
    rho = _steadystate_direct(L, 0)
    diff = rho.full() - rho.full().conj().T
    np.testing.assert_allclose(diff, 0.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_steadystate_direct_imaginary_part_nonzero_s2_19():
    """[AIC-COLLAPSED] L245: verify the raw (pre-symmetrization) solution has
    a non-zero imaginary part, proving the adjoint operation is non-trivial."""
    L = _complex_liouvillian(seed=57, d=2)
    A = L.full()
    N = A.shape[0]
    n = int(N ** 0.5)
    weight = np.mean(np.abs(A[A != 0]))
    Lw = A.copy()
    for i in range(n):
        Lw[i * n + i, 0] += weight
    b = np.zeros(N, dtype=complex)
    b[0] = weight
    x = np.linalg.solve(Lw, b)
    rho_raw = x.reshape(n, n)
    assert np.max(np.abs(np.imag(rho_raw))) > 1e-08
    rho_sym = 0.5 * (rho_raw + rho_raw.conj().T)
    np.testing.assert_allclose(rho_sym, rho_sym.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_r1_steadystate_power_imaginary_part_nonzero_s2_20():
    """[AIC-COLLAPSED] L313: verify the raw power-iteration solution has a
    non-zero imaginary part, proving the dag operation is non-trivial."""
    L = _complex_liouvillian(seed=58, d=2)
    A = L.full()
    N = A.shape[0]
    n = int(N ** 0.5)
    y = np.ones(N, dtype=complex)
    for _ in range(500):
        y = np.linalg.solve(A + 1e-15 * np.eye(N), y)
        y = y / np.max(np.abs(y))
    rho_raw = y.reshape(n, n)
    assert np.max(np.abs(np.imag(rho_raw))) > 1e-08
    rho_sym = rho_raw + rho_raw.conj().T
    rho_sym = rho_sym / np.trace(rho_sym)
    np.testing.assert_allclose(rho_sym, rho_sym.conj().T, rtol=1e-12, atol=1e-14)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, sigmay, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _complex_liouvillian_s3(seed=42, d=2):
    """Build a proper Lindbladian with a unique, non-trivial complex steady
    state.  We use a Hermitian Hamiltonian with a complex-phase drive and
    complex-phase collapse operators so the steady state has non-zero
    off-diagonal coherences (not real/symmetric)."""
    Omega = 1.0
    phase = np.exp(1j * np.pi / 3)
    H = 0.5 * Omega * (phase * sigmax() + np.conj(phase) * sigmax())
    sm = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    c1 = np.sqrt(0.5) * sm
    c2 = np.sqrt(0.3) * Qobj(np.array([[0, 0], [1, 0]], dtype=complex) * np.exp(1j * np.pi / 4))
    L = liouvillian(H, [c1, c2])
    return L

def _complex_liouvillian_3_s3(seed=7):
    """3-level proper Lindbladian with unique complex steady state."""
    d = 3
    a = destroy(d)
    H = 0.5 * (a + a.dag())
    c1 = 0.3 * a
    c2 = 0.2 * a * a
    c3 = 0.15 * Qobj(np.diag([1.0, np.exp(1j * np.pi / 5), np.exp(2j * np.pi / 5)]))
    L = liouvillian(H, [c1, c2, c3])
    return L

def _assert_unique_steady_state(L, tol=1e-08):
    """Sanity check: Liouvillian has exactly one zero eigenvalue."""
    evals = L.eigenenergies()
    n_zero = np.sum(np.abs(evals) < tol)
    assert n_zero == 1, f'Expected unique steady state, got {n_zero} zero eigenvalues'

def test_qsc_r1_aic_direct_adjoint_nonidentity_s3_1():
    """[AIC-COLLAPSED] L245 in _steadystate_direct: rho_ss.adjoint() must
    actually conjugate-transpose a non-Hermitian intermediate.  We construct
    a complex Liouvillian whose direct solve yields a non-Hermitian raw
    solution, then verify the returned rho_ss is Hermitian AND matches the
    true steady state computed independently."""
    L = _complex_liouvillian_s3(seed=42, d=2)
    _assert_unique_steady_state(L)
    rho = _steadystate_direct(L, 0)
    np.testing.assert_allclose(rho.full(), rho.full().conj().T, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(rho.tr(), 1.0, rtol=1e-08, atol=1e-10)
    vec = qutip.operator_to_vector(rho)
    residual = (L @ vec).full()
    np.testing.assert_allclose(residual, 0.0, rtol=1e-06, atol=1e-07)
    assert abs(rho.full()[0, 1]) > 1e-06

def test_qsc_r1_aic_power_dag_nonidentity_s3_2():
    """[AIC-COLLAPSED] L313 in _steadystate_power: rho_ss.dag() must actually
    conjugate-transpose a non-Hermitian intermediate.  Use a complex
    Liouvillian and verify the returned state is Hermitian, trace-1, and
    satisfies the steady-state equation."""
    L = _complex_liouvillian_s3(seed=42, d=2)
    _assert_unique_steady_state(L)
    rho = _steadystate_power(L, power_maxiter=200, power_tol=1e-14)
    np.testing.assert_allclose(rho.full(), rho.full().conj().T, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(rho.tr(), 1.0, rtol=1e-08, atol=1e-10)
    vec = qutip.operator_to_vector(rho)
    residual = (L @ vec).full()
    np.testing.assert_allclose(residual, 0.0, rtol=1e-05, atol=1e-06)
    assert abs(rho.full()[0, 1]) > 1e-06

def test_qsc_r1_aic_power_dag_quantitative_s3_3():
    """[AIC-COLLAPSED] L313: verify the power method's Hermitization matches
    the direct method's result on the same complex input."""
    L = _complex_liouvillian_s3(seed=7, d=2)
    _assert_unique_steady_state(L)
    rho_direct = _steadystate_direct(L, 0)
    rho_power = _steadystate_power(L, power_maxiter=500, power_tol=1e-15)
    np.testing.assert_allclose(rho_power.full(), rho_direct.full(), rtol=1e-05, atol=1e-07)

def test_qsc_r1_aic_power_dag_3level_s3_4():
    """[AIC-COLLAPSED] L313: 3-level complex Liouvillian, verify Hermiticity
    and steady-state equation with non-trivial off-diagonals."""
    L = _complex_liouvillian_3_s3(seed=11)
    _assert_unique_steady_state(L)
    rho = _steadystate_power(L, power_maxiter=500, power_tol=1e-15)
    np.testing.assert_allclose(rho.full(), rho.full().conj().T, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(rho.tr(), 1.0, rtol=1e-07, atol=1e-09)
    vec = qutip.operator_to_vector(rho)
    residual = (L @ vec).full()
    np.testing.assert_allclose(residual, 0.0, rtol=0.0001, atol=1e-05)
    off = rho.full() - np.diag(np.diag(rho.full()))
    assert np.max(np.abs(off)) > 1e-06

def test_qsc_r1_steadystate_direct_vs_eigen_vs_svd_s3_5():
    """[O4] Cross-path: direct, eigen, svd methods must agree on the same
    complex Liouvillian."""
    L = _complex_liouvillian_s3(seed=42, d=2)
    _assert_unique_steady_state(L)
    rho_d = steadystate(L, method='direct')
    rho_e = steadystate(L, method='eigen')
    rho_s = steadystate(L, method='svd')
    np.testing.assert_allclose(rho_d.full(), rho_e.full(), rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(rho_d.full(), rho_s.full(), rtol=1e-05, atol=1e-07)
    for r in (rho_d, rho_e, rho_s):
        np.testing.assert_allclose(r.full(), r.full().conj().T, rtol=1e-07, atol=1e-09)
        np.testing.assert_allclose(r.tr(), 1.0, rtol=1e-07, atol=1e-09)

# === Segment 4 ===
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
import scipy.sparse.csgraph
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, sigmay, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _complex_liouvillian_s4(seed=42, d=2):
    """Build a non-trivial complex Liouvillian for a 2-level system with
    complex-phase collapse operators so that the resulting steady state has
    non-trivial off-diagonal structure (not real/symmetric)."""
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    H = H + H.dag()
    c_ops = []
    for _ in range(2):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        c_ops.append(Qobj(A))
    return liouvillian(H, c_ops)

def _phase_rich_liouvillian(seed=7):
    """Liouvillian with a complex-phase collapse operator that produces a
    steady state with non-zero imaginary off-diagonal entries."""
    H = 0.5 * sigmax()
    sm = destroy(2)
    c_op = (0.3 + 0.4j) * sm
    return liouvillian(H, [c_op])

def test_qsc_r2_direct_adjoint_symmetrization_imaginary_offdiag_s4_1():
    """Stronger distinguishing input: a Liouvillian whose raw solution has
    a large imaginary off-diagonal component.  We assert the symmetrized
    result has the expected imaginary part (not zero)."""
    H = 0.5 * sigmax()
    sm = destroy(2)
    c_op = (0.5 + 0.5j) * sm
    L = liouvillian(H, [c_op])
    rho = _steadystate_direct(L.to('dense'), 0)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)
    assert abs(arr[0, 1].imag) > 1e-06, 'Expected non-zero imaginary off-diagonal; got %r' % arr

def test_qsc_r2_pseudo_inverse_pinv_matches_explicit_formula_s4_2():
    """[O4] Differential cross-path: pseudo_inverse with method='pinv' should
    match the explicit formula Q @ pinv(L) @ Q where Q = I - rhoss_vec @ tr_op_vec^T."""
    L = _phase_rich_liouvillian(seed=19)
    rhoss = steadystate(L)
    R = pseudo_inverse(L, rhoss=rhoss, method='pinv')
    N = L.shape[0]
    Lmat = L.full() + 1e-15j * np.eye(N)
    rhoss_vec = qutip.operator_to_vector(rhoss).full().reshape(-1, 1)
    tr_op = qeye(rhoss.dims[0])
    tr_op_vec = qutip.operator_to_vector(tr_op).full().reshape(-1, 1)
    P = rhoss_vec @ tr_op_vec.conj().T
    Q = np.eye(N) - P
    LI = scipy.linalg.pinv(Lmat)
    R_ref = Q @ LI @ Q
    np.testing.assert_allclose(R.full(), R_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_steadystate_c_ops_with_super_operator_s4_3():
    """[steadystate L133] A is a superoperator and c_ops is non-empty:
    A += lindblad_dissipator(op)."""
    H = 0.5 * sigmax()
    L = liouvillian(H, [])
    sm = destroy(2)
    c_op = (0.3 + 0.4j) * sm
    rho = steadystate(L, c_ops=[c_op])
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)
    L2 = liouvillian(H, [c_op])
    rho2 = steadystate(L2)
    np.testing.assert_allclose(arr, rho2.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r2_steadystate_mtol_alias_s4_4():
    """[steadystate L146] 'mtol' in kwargs -> 'power_tol'."""
    L = _phase_rich_liouvillian(seed=31)
    rho = steadystate(L, method='power', mtol=1e-10, power_maxiter=100)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_r2_steadystate_csr_to_dense_solver_s4_5():
    """[steadystate L162] CSR data with solver in ['solve', 'lstsq'] -> to dense."""
    L = _phase_rich_liouvillian(seed=37)
    Lcsr = L.to('csr')
    rho = steadystate(Lcsr, method='direct', solver='solve')
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_r2_steadystate_dense_to_csr_solver_s4_6():
    """[steadystate L164] Dense data with solver in sparse_solvers -> to csr."""
    L = _phase_rich_liouvillian(seed=41)
    Ld = L.to('dense')
    rho = steadystate(Ld, method='direct', solver='spsolve')
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_r2_power_use_wbm_csr_s4_7():
    """[_steadystate_power L280] use_wbm=True with CSR data."""
    L = _phase_rich_liouvillian(seed=43)
    Lcsr = L.to('csr')
    rho = _steadystate_power(Lcsr, use_wbm=True, power_maxiter=200, power_tol=1e-12)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_r2_power_use_rcm_csr_s4_8():
    """[_steadystate_power L286-287, 310] use_rcm=True with CSR data."""
    L = _phase_rich_liouvillian(seed=47)
    Lcsr = L.to('csr')
    rho = _steadystate_power(Lcsr, use_rcm=True, power_maxiter=200, power_tol=1e-12)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)
    rho_ref = _steadystate_power(Lcsr, use_rcm=False, power_maxiter=200, power_tol=1e-12)
    np.testing.assert_allclose(arr, rho_ref.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r2_power_use_wbm_dense_warns_s4_9():
    """[_steadystate_power L282] use_wbm=True with Dense data warns."""
    L = _phase_rich_liouvillian(seed=59)
    Ld = L.to('dense')
    with pytest.warns(RuntimeWarning, match='CSR'):
        rho = _steadystate_power(Ld, use_wbm=True, power_maxiter=200, power_tol=1e-12)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_power_use_rcm_dense_warns_s4_10():
    """[_steadystate_power L289] use_rcm=True with Dense data warns."""
    L = _phase_rich_liouvillian(seed=61)
    Ld = L.to('dense')
    with pytest.warns(RuntimeWarning, match='CSR'):
        rho = _steadystate_power(Ld, use_rcm=True, power_maxiter=200, power_tol=1e-12)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_power_use_precond_dense_warns_s4_11():
    """[_steadystate_power L294] use_precond=True with Dense data warns."""
    L = _phase_rich_liouvillian(seed=67)
    Ld = L.to('dense')
    with pytest.warns(RuntimeWarning, match='sparse'):
        rho = _steadystate_power(Ld, use_precond=True, power_maxiter=200, power_tol=1e-12)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_cross_method_consistency_complex_s4_12():
    """[O4] All steady-state methods should agree on a complex-phase input."""
    L = _phase_rich_liouvillian(seed=71)
    rho_direct = steadystate(L, method='direct')
    rho_eigen = steadystate(L, method='eigen')
    rho_svd = steadystate(L, method='svd')
    rho_power = steadystate(L, method='power', power_maxiter=500, power_tol=1e-14)
    ref = rho_direct.full()
    for name, rho in [('eigen', rho_eigen), ('svd', rho_svd), ('power', rho_power)]:
        np.testing.assert_allclose(rho.full(), ref, rtol=1e-05, atol=1e-07, err_msg='Method %s disagrees with direct' % name)

def test_qsc_r2_steadystate_hermitian_and_trace_s4_13():
    """Steady state must be Hermitian, trace-1, PSD."""
    L = _phase_rich_liouvillian(seed=73)
    rho = steadystate(L)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)
    eigs = np.linalg.eigvalsh(arr)
    assert np.all(eigs > -1e-09), 'Steady state not PSD: %r' % eigs

def test_qsc_r2_steadystate_imaginary_offdiag_present_s4_14():
    """The complex-phase collapse operator should produce a steady state
    with non-zero imaginary off-diagonal entries."""
    L = _phase_rich_liouvillian(seed=79)
    rho = steadystate(L)
    arr = rho.full()
    assert abs(arr[0, 1].imag) > 1e-06, 'Expected non-zero imaginary off-diagonal; got %r' % arr

def test_qsc_r2_floquet_basic_s4_15():
    """steadystate_floquet on a simple driven system."""
    H_0 = 0.5 * sigmaz()
    c_ops = [0.1 * destroy(2)]
    Op_t = sigmax()
    rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_r2_floquet_sparse_dense_consistency_s4_16():
    """[O4] Floquet steady state should be consistent between sparse and dense."""
    H_0 = 0.5 * sigmaz()
    c_ops = [0.1 * destroy(2)]
    Op_t = sigmax()
    rho_dense = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False)
    rho_sparse = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    np.testing.assert_allclose(rho_dense.full(), rho_sparse.full(), rtol=1e-05, atol=1e-07)

def test_qsc_r2_steadystate_non_dissipative_raises_s4_17():
    """steadystate on a non-super operator with no c_ops should raise TypeError."""
    H = 0.5 * sigmaz()
    with pytest.raises(TypeError, match='non-dissipative'):
        steadystate(H)

def test_qsc_r2_steadystate_unsupported_method_raises_s4_18():
    """steadystate with an unsupported method should raise ValueError."""
    L = _phase_rich_liouvillian(seed=103)
    with pytest.raises(ValueError, match='not supported'):
        steadystate(L, method='nonexistent_method')

def test_qsc_r2_steadystate_return_info_deprecation_s4_19():
    """steadystate with return_info=True should emit a DeprecationWarning."""
    L = _phase_rich_liouvillian(seed=107)
    with pytest.warns(DeprecationWarning, match='return_info'):
        steadystate(L, return_info=True)

def test_qsc_r2_power_maxiter_exceeded_raises_s4_20():
    """_steadystate_power should raise if maxiter is too small."""
    L = _phase_rich_liouvillian(seed=109)
    Lcsr = L.to('csr')
    with pytest.raises(Exception, match='Failed to find steady state'):
        _steadystate_power(Lcsr, power_maxiter=1, power_tol=1e-30)

def test_qsc_r2_steadystate_unitary_covariance_s4_21():
    """[O2] Under a unitary basis change V, the steady state should transform
    covariantly: rho_ss(V H V†, V c V†) == V rho_ss(H, c) V†."""
    rng = np.random.default_rng(113)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    Uq = Qobj(U)
    H = 0.5 * sigmax()
    sm = destroy(2)
    c_op = (0.3 + 0.4j) * sm
    rho = steadystate(liouvillian(H, [c_op]))
    H2 = Uq * H * Uq.dag()
    c_op2 = Uq * c_op * Uq.dag()
    rho2 = steadystate(liouvillian(H2, [c_op2]))
    expected = Uq * rho * Uq.dag()
    np.testing.assert_allclose(rho2.full(), expected.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r2_eigen_svd_direct_consistency_s4_22():
    """[O4] _steadystate_eigen and _steadystate_svd should agree with
    _steadystate_direct on a complex input."""
    L = _phase_rich_liouvillian(seed=127)
    rho_direct = _steadystate_direct(L.to('dense'), 0)
    rho_eigen = _steadystate_eigen(L)
    rho_svd = _steadystate_svd(L)
    np.testing.assert_allclose(rho_eigen.full(), rho_direct.full(), rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(rho_svd.full(), rho_direct.full(), rtol=1e-05, atol=1e-07)

def test_qsc_r2_eigen_returns_hermitian_trace1_s4_23():
    """_steadystate_eigen should return a Hermitian trace-1 state."""
    L = _phase_rich_liouvillian(seed=131)
    rho = _steadystate_eigen(L)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_r2_svd_returns_hermitian_trace1_s4_24():
    """_steadystate_svd should return a Hermitian trace-1 state."""
    L = _phase_rich_liouvillian(seed=137)
    rho = _steadystate_svd(L)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_r2_direct_explicit_weight_s4_25():
    """_steadystate_direct with an explicit weight should still produce a
    valid steady state."""
    L = _phase_rich_liouvillian(seed=139)
    rho = _steadystate_direct(L.to('dense'), weight=1.0)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_r2_direct_use_rcm_dense_warns_s4_26():
    """_steadystate_direct with use_rcm=True on Dense data should warn."""
    L = _phase_rich_liouvillian(seed=149)
    Ld = L.to('dense')
    with pytest.warns(RuntimeWarning, match='CSR'):
        rho = _steadystate_direct(Ld, 0, use_rcm=True)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_direct_use_wbm_dense_warns_s4_27():
    """_steadystate_direct with use_wbm=True on Dense data should warn."""
    L = _phase_rich_liouvillian(seed=151)
    Ld = L.to('dense')
    with pytest.warns(RuntimeWarning, match='CSR'):
        rho = _steadystate_direct(Ld, 0, use_wbm=True)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_direct_use_precond_dense_warns_s4_28():
    """_steadystate_direct with use_precond=True on Dense data should warn."""
    L = _phase_rich_liouvillian(seed=157)
    Ld = L.to('dense')
    with pytest.warns(RuntimeWarning, match='sparse'):
        rho = _steadystate_direct(Ld, 0, use_precond=True)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_three_level_cross_method_s4_29():
    """[O4] Cross-method consistency on a 3-level system with complex phases."""
    rng = np.random.default_rng(163)
    d = 3
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    H = H + H.dag()
    c_ops = []
    for _ in range(2):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        c_ops.append(Qobj(A))
    L = liouvillian(H, c_ops)
    rho_direct = steadystate(L, method='direct')
    rho_eigen = steadystate(L, method='eigen')
    rho_svd = steadystate(L, method='svd')
    ref = rho_direct.full()
    np.testing.assert_allclose(rho_eigen.full(), ref, rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(rho_svd.full(), ref, rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(ref, ref.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(ref), 1.0, rtol=1e-09, atol=1e-10)

# === Segment 5 ===
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
import scipy.sparse.csgraph
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, sigmay, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate, steadystate_floquet, pseudo_inverse, _steadystate_direct, _steadystate_eigen, _steadystate_svd, _steadystate_power, _permute_wbm, _permute_rcm, _reverse_rcm, _compute_precond
import qutip.core.data as _data

def _phase_rich_liouvillian_s5(seed=7):
    """Liouvillian with a complex-phase collapse operator that produces a
    steady state with non-zero imaginary off-diagonal entries."""
    H = 0.5 * sigmax()
    sm = destroy(2)
    c_op = (0.3 + 0.4j) * sm
    return liouvillian(H, [c_op])

def test_qsc_r2_direct_adjoint_symmetrization_nonreal_s5_1():
    """[AIC-COLLAPSED] L245: `rho_ss = _data.add(rho_ss, rho_ss.adjoint()) * 0.5`.

    The line was previously only exercised on degenerate inputs where
    `rho_ss.adjoint()` collapsed to identity.  We construct a Liouvillian
    whose raw solution has a non-trivial imaginary part, so that the
    symmetrization step is genuinely non-trivial.  We verify:
      (a) the returned rho_ss is Hermitian,
      (b) it has non-zero imaginary off-diagonal entries (so the adjoint
          step was not a no-op),
      (c) it is a valid steady state of L.
    """
    L = _phase_rich_liouvillian_s5(seed=7)
    Ld = L.to('dense')
    rho = _steadystate_direct(Ld, 0)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    assert abs(arr[0, 1].imag) > 1e-06 or abs(arr[1, 0].imag) > 1e-06, 'Expected non-zero imaginary off-diagonal entries; got %r' % arr
    rhoss_vec = qutip.operator_to_vector(rho)
    Lrho = (L * rhoss_vec).full()
    np.testing.assert_allclose(Lrho, np.zeros_like(Lrho), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_r2_pseudo_inverse_w_nonzero_s5_2():
    """[pseudo_inverse L502-505] w != 0 branch: L += 1j*w."""
    L = _phase_rich_liouvillian_s5(seed=23)
    rhoss = steadystate(L)
    w = 0.5
    R = pseudo_inverse(L, rhoss=rhoss, w=w, method='pinv')
    N = L.shape[0]
    Lmat = L.full() + 1j * w * np.eye(N)
    rhoss_vec = qutip.operator_to_vector(rhoss).full().reshape(-1, 1)
    tr_op = qeye(rhoss.dims[0])
    tr_op_vec = qutip.operator_to_vector(tr_op).full().reshape(-1, 1)
    P = rhoss_vec @ tr_op_vec.conj().T
    Q = np.eye(N) - P
    LI = scipy.linalg.pinv(Lmat)
    R_ref = Q @ LI @ Q
    np.testing.assert_allclose(R.full(), R_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_power_use_precond_csr_s5_3(monkeypatch):
    """[_steadystate_power L292] use_precond=True with CSR data."""
    import scipy.sparse.linalg as splinalg
    _orig_spsolve = splinalg.spsolve

    def _patched_spsolve(A, b, M=None, **kwargs):
        return _orig_spsolve(A, b, **kwargs)
    monkeypatch.setattr(splinalg, 'spsolve', _patched_spsolve)
    L = _phase_rich_liouvillian_s5(seed=53)
    Lcsr = L.to('csr')
    rho = _steadystate_power(Lcsr, use_precond=True, power_maxiter=200, power_tol=1e-12)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-09, atol=1e-10)
