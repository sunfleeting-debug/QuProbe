# === Segment 0 ===
import numpy as np
import pytest
import scipy.special
from scipy.special import genlaguerre, factorial
import qutip
from qutip import Qobj, basis, coherent, fock, thermal_dm, jmat, sigmax, sigmay, sigmaz, qeye
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _grid(n=9, lim=2.5):
    x = np.linspace(-lim, lim, n)
    return (x, x.copy())

def _integrate_2d(W, xvec, yvec):
    """Trapezoidal 2D integral of W over the grid."""
    return np.trapezoid(np.trapezoid(W, xvec, axis=1), yvec, axis=0)

def test_wigner_vacuum_value_and_normalization_s0_1():
    xvec, yvec = _grid(11, 3.0)
    psi = fock(4, 0)
    W = wigner(psi, xvec, yvec)
    assert W.shape == (11, 11)
    X, Y = np.meshgrid(xvec, yvec)
    expected = np.exp(-(X ** 2 + Y ** 2)) / np.pi
    np.testing.assert_allclose(W, expected, atol=1e-10)
    assert _integrate_2d(W, xvec, yvec) == pytest.approx(1.0, abs=0.001)

def test_wigner_methods_agree_s0_2():
    xvec, yvec = _grid(9, 2.5)
    rng = np.random.default_rng(42)
    psi = Qobj(rng.normal(size=(4, 1)) + 1j * rng.normal(size=(4, 1)))
    psi = psi / psi.norm()
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lg = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, atol=1e-10)
    np.testing.assert_allclose(W_cl, W_lg, atol=1e-10)

def test_wigner_sparse_matches_dense_s0_3():
    xvec, yvec = _grid(9, 2.5)
    rho = thermal_dm(4, 1.0)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, atol=1e-10)

def test_wigner_bra_input_equals_ket_s0_4():
    xvec, yvec = _grid(7, 2.0)
    psi = coherent(4, 0.4 - 0.2j)
    W_ket = wigner(psi, xvec, yvec)
    W_bra = wigner(psi.dag(), xvec, yvec)
    np.testing.assert_allclose(W_ket, W_bra, atol=1e-10)

def test_wigner_fft_operator_matches_ket_s0_5():
    xvec, _ = _grid(9, 2.5)
    psi = coherent(4, 0.2 + 0.1j)
    rho = psi.proj()
    W_ket, yfft = wigner(psi, xvec, method='fft')
    W_op, yfft2 = wigner(rho, xvec, method='fft')
    np.testing.assert_allclose(yfft, yfft2, atol=1e-12)
    np.testing.assert_allclose(W_ket, W_op, atol=1e-08)

def test_wigner_fft_offset_raises_s0_6():
    xvec, _ = _grid(5, 1.0)
    psi = fock(3, 0)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_wigner_invalid_method_raises_s0_7():
    xvec, yvec = _grid(5, 1.0)
    with pytest.raises(TypeError):
        wigner(fock(3, 0), xvec, yvec, method='bogus')

def test_wigner_invalid_state_type_raises_s0_8():
    xvec, yvec = _grid(5, 1.0)
    bad = Qobj(np.eye(3))
    sup = qutip.spre(qeye(2))
    with pytest.raises(TypeError):
        wigner(sup, xvec, yvec)

def test_wigner_offset_shifts_origin_s0_9():
    xvec, yvec = _grid(9, 3.0)
    W_offset = wigner(fock(4, 0), xvec, yvec, offset=1)
    W_fock1 = wigner(fock(4, 1), xvec, yvec)
    np.testing.assert_allclose(W_offset, W_fock1, atol=1e-10)

def test_wigner_g_parameter_scaling_s0_10():
    xvec, yvec = _grid(9, 3.0)
    psi = fock(4, 0)
    W1 = wigner(psi, xvec, yvec, g=np.sqrt(2))
    W2 = wigner(psi, xvec, yvec, g=1.0)
    X, Y = np.meshgrid(xvec, yvec)
    expected = 1.0 ** 2 / (2 * np.pi) * np.exp(-1.0 ** 2 * (X ** 2 + Y ** 2) / 2)
    np.testing.assert_allclose(W2, expected, atol=1e-10)

def test_osc_eigen_orthonormality_s0_11():
    pnts = np.linspace(-5, 5, 2001)
    A = _osc_eigen(4, pnts)
    assert A.shape == (4, 2001)
    for i in range(4):
        for j in range(4):
            val = np.trapezoid(A[i] * A[j], pnts)
            expected = 1.0 if i == j else 0.0
            assert val == pytest.approx(expected, abs=0.001)

def test_osc_eigen_single_level_s0_12():
    pnts = np.linspace(-2, 2, 11)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 11)
    expected = np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25
    np.testing.assert_allclose(A[0], expected, atol=1e-12)

def test_wig_laguerre_val_single_and_two_s0_13():
    x = np.array([0.0, 1.0, 2.0])
    res1 = _wig_laguerre_val(0, x, np.array([3.0]))
    np.testing.assert_allclose(res1, 3.0, atol=1e-12)
    L = 1
    c = np.array([2.0, 5.0])
    res2 = _wig_laguerre_val(L, x, c)
    expected = c[0] - c[1] * (L + 1 - x) / np.sqrt(L + 1)
    np.testing.assert_allclose(res2, expected, atol=1e-12)

def test_wig_laguerre_val_matches_laguerre_polynomial_s0_14():
    x = np.linspace(0, 3, 7)
    c = np.array([1.0, 0.0, 0.0])
    res = _wig_laguerre_val(0, x, c)
    np.testing.assert_allclose(res, np.ones_like(x), atol=1e-10)

def test_qfunc_normalization_s0_15():
    xvec, yvec = _grid(11, 3.5)
    psi = coherent(4, 0.3 + 0.2j)
    Q = qfunc(psi, xvec, yvec)
    assert _integrate_2d(Q, xvec, yvec) == pytest.approx(1.0, abs=0.01)

def test_qfunc_ket_vs_dm_agree_s0_16():
    xvec, yvec = _grid(9, 2.5)
    psi = coherent(4, 0.2 - 0.3j)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_dm = qfunc(psi.proj(), xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_dm, atol=1e-10)

def test_qfunc_memory_fallback_warns_s0_17():
    xvec, yvec = _grid(9, 2.5)
    rho = thermal_dm(4, 1.0)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-06)
    assert Q.shape == (9, 9)

def test_qfunc_no_warning_when_memory_none_s0_18():
    xvec, yvec = _grid(9, 2.5)
    rho = thermal_dm(4, 1.0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        Q = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert Q.shape == (9, 9)

def test_qfunc_invalid_state_raises_s0_19():
    xvec, yvec = _grid(5, 1.0)
    with pytest.raises(TypeError):
        qfunc('not a state', xvec, yvec)

def test_qfunc_invalid_coordinates_raises_s0_20():
    psi = fock(3, 0)
    with pytest.raises(TypeError):
        qfunc(psi, 1.0, np.linspace(-1, 1, 5))
    with pytest.raises(TypeError):
        qfunc(psi, np.linspace(-1, 1, 5), None)
    with pytest.raises(ValueError):
        qfunc(psi, np.ones((2, 2)), np.linspace(-1, 1, 5))

def test_qfunc_check_state_rejects_tensor_structure_s0_21():
    psi = qutip.tensor(fock(2, 0), fock(2, 0))
    with pytest.raises(ValueError, match='tensor structure'):
        _qfunc_check_state(psi)

def test_qfunc_check_state_rejects_non_hermitian_s0_22():
    rho = Qobj(np.array([[0, 1], [0, 0]]))
    with pytest.raises(ValueError):
        _qfunc_check_state(rho)

def test_qfunc_check_state_rejects_non_unit_trace_s0_23():
    rho = Qobj(np.eye(2) * 2.0)
    with pytest.raises(ValueError):
        _qfunc_check_state(rho)

def test_qfunc_class_matches_function_s0_24():
    xvec, yvec = _grid(9, 2.5)
    psi = coherent(4, 0.2 + 0.1j)
    Q1 = qfunc(psi, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(psi)
    np.testing.assert_allclose(Q1, Q2, atol=1e-10)

def test_qfunc_class_caches_and_reuses_s0_25():
    xvec, yvec = _grid(7, 2.0)
    qf = QFunc(xvec, yvec)
    psi1 = fock(4, 0)
    psi2 = fock(4, 1)
    Q1 = qf(psi1)
    Q2 = qf(psi2)
    assert Q1.shape == (7, 7)
    assert Q2.shape == (7, 7)
    assert qf._current_size == 4
    assert qf._cache is not None

def test_qfunc_class_memory_error_s0_26():
    xvec, yvec = _grid(9, 2.5)
    qf = QFunc(xvec, yvec, memory=1e-06)
    with pytest.raises(MemoryError):
        qf(fock(4, 0))

def test_qfunc_class_dm_matches_ket_s0_27():
    xvec, yvec = _grid(7, 2.0)
    psi = coherent(4, 0.1 + 0.2j)
    qf = QFunc(xvec, yvec)
    Q_ket = qf(psi)
    Q_dm = qf(psi.proj())
    np.testing.assert_allclose(Q_ket, Q_dm, atol=1e-10)

def test_coherent_grid_values_s0_28():
    xvec, yvec = _grid(5, 1.5)
    g = np.sqrt(2)
    cg = _QFuncCoherentGrid(xvec, yvec, g)
    out = cg(0, 3)
    assert out.shape == (5, 5, 3)
    np.testing.assert_allclose(out[:, :, 0], cg.prefactor, atol=1e-12)
    np.testing.assert_allclose(out[:, :, 1], cg.grid * cg.prefactor, atol=1e-12)
    np.testing.assert_allclose(out[:, :, 2], cg.grid ** 2 * cg.prefactor / np.sqrt(2), atol=1e-12)

def test_coherent_grid_cutoff_branch_s0_29():
    xvec, yvec = _grid(5, 1.5)
    g = np.sqrt(2)
    cg = _QFuncCoherentGrid(xvec, yvec, g)
    out = cg(0, 4, cutoff=2)
    assert out.shape == (5, 5, 4)
    np.testing.assert_allclose(out[:, :, 0], cg.prefactor, atol=1e-12)
    np.testing.assert_allclose(out[:, :, 1], cg.grid * cg.prefactor, atol=1e-12)
    assert np.all(np.isfinite(out[:, :, 2:]))

def test_coherent_grid_start_nonzero_s0_30():
    xvec, yvec = _grid(5, 1.5)
    g = np.sqrt(2)
    cg = _QFuncCoherentGrid(xvec, yvec, g)
    out = cg(2, 4)
    assert out.shape == (5, 5, 2)
    np.testing.assert_allclose(out[:, :, 0], cg.grid ** 2 * cg.prefactor / np.sqrt(2), atol=1e-12)

def test_qfunc_iterative_single_matches_grid_s0_31():
    xvec, yvec = _grid(7, 2.0)
    g = np.sqrt(2)
    cg = _QFuncCoherentGrid(xvec, yvec, g)
    psi = coherent(4, 0.2 + 0.1j).full().ravel()
    out = _qfunc_iterative_single(psi, cg, g)
    alphas = cg(0, 4)
    direct = np.abs(np.dot(alphas, g * 0.5 * psi)) ** 2
    np.testing.assert_allclose(out, direct, atol=1e-10)

def test_qfunc_iterative_single_cutoff_branch_s0_32():
    xvec, yvec = _grid(5, 1.5)
    g = np.sqrt(2)
    cg = _QFuncCoherentGrid(xvec, yvec, g)
    psi = coherent(4, 0.1).full().ravel()
    out = _qfunc_iterative_single(psi, cg, g, cutoff=2)
    assert out.shape == (5, 5)
    assert np.all(np.isfinite(out))

def test_spin_q_function_spin_half_s0_33():
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    rho = basis(2, 0).proj()
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (7, 7)
    np.testing.assert_allclose(Q[:, 0], 1.0, atol=1e-10)
    np.testing.assert_allclose(Q[:, -1], 0.0, atol=1e-10)

def test_spin_q_function_spin_half_down_s0_34():
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    rho = basis(2, 1).proj()
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(Q[:, 0], 0.0, atol=1e-10)
    np.testing.assert_allclose(Q[:, -1], 1.0, atol=1e-10)

def test_spin_q_function_ket_input_s0_35():
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    psi = basis(2, 0)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_dm, _, _ = spin_q_function(psi.proj(), theta, phi)
    np.testing.assert_allclose(Q_ket, Q_dm, atol=1e-10)

def test_spin_wigner_spin_half_up_s0_36():
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    rho = basis(2, 0).proj()
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (7, 7)
    assert np.all(np.isfinite(W))
    assert W[0, 0] > 0
    assert W[0, -1] < 0

def test_spin_wigner_spin_half_down_s0_37():
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    rho = basis(2, 1).proj()
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W[0, 0] < 0
    assert W[0, -1] > 0

def test_spin_wigner_ket_input_s0_38():
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    psi = basis(2, 0)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_dm, _, _ = spin_wigner(psi.proj(), theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, atol=1e-10)

def test_rho_kq_spin_half_s0_39():
    rho = basis(2, 0).proj()
    j = 0.5
    val = _rho_kq(rho, j, 0, 0)
    assert val == pytest.approx(1.0 / np.sqrt(2), abs=1e-10)

def test_rho_kq_spin_one_s0_40():
    rho = basis(3, 1).proj()
    j = 1.0
    val = _rho_kq(rho, j, 0, 0)
    assert val == pytest.approx(1.0 / np.sqrt(3), abs=1e-10)

def test_wigner_transform_spin_half_s0_41():
    psi = basis(2, 0)
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 0.5, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))

def test_wigner_transform_invalid_state_raises_s0_42():
    sup = qutip.spre(qeye(2))
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 5, ['z'])

def test_wigner_transform_fullparity_s0_43():
    psi = basis(2, 0)
    steps = 5
    W = wigner_transform(psi, 0.5, True, steps, ['z'])
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))

def test_wigner_transform_angle_slices_s0_44():
    psi = basis(2, 0)
    steps = 5
    for sl in ['x', 'y', 'z']:
        W = wigner_transform(psi, 0.5, False, steps, [sl])
        assert W.shape == (steps, steps)
        assert np.all(np.isfinite(W))

def test_lambda_f_s0_45():
    N = 3
    lam = _lambda_f(N)
    assert lam.shape == (N, N)
    assert np.allclose(lam, np.diag(np.diag(lam)))
    assert lam[-1, -1] == pytest.approx(-np.sqrt(2 * (N - 1) / N), abs=1e-10)

def test_rotation_matrix_unitary_s0_46():
    theta, phi = (0.7, 1.2)
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    assert U.shape == (2, 2)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), atol=1e-10)

def test_rotation_matrix_spin_one_unitary_s0_47():
    theta, phi = (0.3, 2.1)
    j = 1.0
    U = _rotation_matrix(theta, phi, j)
    assert U.shape == (3, 3)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(3), atol=1e-10)

def test_kernelsu2_hermitian_s0_48():
    theta = np.array([0.5])
    phi = np.array([1.0])
    N = 1
    j = 0.5
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, False)
    assert K.shape == (2, 2)
    np.testing.assert_allclose(K, K.conj().T, atol=1e-10)

def test_angle_slice_x_s0_49():
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.3, 0.7]])
    sl = np.array(['x'])
    t2, p2 = _angle_slice(sl, theta.copy(), phi.copy())
    np.testing.assert_allclose(t2, np.pi - theta, atol=1e-12)
    np.testing.assert_allclose(p2, -phi, atol=1e-12)

def test_angle_slice_y_s0_50():
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.3, 0.7]])
    sl = np.array(['y'])
    t2, p2 = _angle_slice(sl, theta.copy(), phi.copy())
    np.testing.assert_allclose(t2, np.pi - theta, atol=1e-12)
    np.testing.assert_allclose(p2, np.pi - phi, atol=1e-12)

def test_angle_slice_z_s0_51():
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.3, 0.7]])
    sl = np.array(['z'])
    t2, p2 = _angle_slice(sl, theta.copy(), phi.copy())
    np.testing.assert_allclose(t2, theta, atol=1e-12)
    np.testing.assert_allclose(p2, phi + np.pi, atol=1e-12)

def test_wigner_iterative_direct_s0_52():
    xvec, yvec = _grid(7, 2.0)
    rho = fock(4, 0).proj()
    W = _wigner_iterative(rho, xvec, yvec)
    X, Y = np.meshgrid(xvec, yvec)
    expected = np.exp(-(X ** 2 + Y ** 2)) / np.pi
    np.testing.assert_allclose(W, expected, atol=1e-10)

def test_wigner_laguerre_direct_s0_53():
    xvec, yvec = _grid(7, 2.0)
    rho = fock(4, 0).proj()
    W = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), False)
    X, Y = np.meshgrid(xvec, yvec)
    expected = np.exp(-(X ** 2 + Y ** 2)) / np.pi
    np.testing.assert_allclose(W, expected, atol=1e-10)

def test_wigner_clenshaw_direct_s0_54():
    xvec, yvec = _grid(7, 2.0)
    rho = fock(4, 0).proj()
    W = _wigner_clenshaw(rho, xvec, yvec)
    X, Y = np.meshgrid(xvec, yvec)
    expected = np.exp(-(X ** 2 + Y ** 2)) / np.pi
    np.testing.assert_allclose(W, expected, atol=1e-10)

def test_wigner_laguerre_sparse_s0_55():
    xvec, yvec = _grid(7, 2.0)
    rho = thermal_dm(4, 1.0)
    W_dense = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), False)
    rho_sp = Qobj(rho.full(), dims=rho.dims)
    rho_sp.data = qutip.core.data.to(qutip.core.data.CSR, rho_sp.data)
    W_sparse = _wigner_laguerre(rho_sp, xvec, yvec, np.sqrt(2), False)
    np.testing.assert_allclose(W_dense, W_sparse, atol=1e-10)

def test_wigner_single_point_grid_s0_56():
    xvec = np.array([0.0])
    yvec = np.array([0.0])
    W = wigner(fock(3, 0), xvec, yvec)
    assert W.shape == (1, 1)
    assert W[0, 0] == pytest.approx(1.0 / np.pi, abs=1e-10)

def test_wigner_parfor_laguerre_s0_57():
    xvec, yvec = _grid(7, 2.0)
    rho = thermal_dm(4, 1.0)
    W1 = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    W2 = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    np.testing.assert_allclose(W1, W2, atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator
from qutip import coherent, fock
from qutip.wigner import wigner, _wigner_fft, _psi_wigner_fft

def _grid_s1(n=9, lim=2.5):
    x = np.linspace(-lim, lim, n)
    return (x, x.copy())

def _integrate_2d_s1(W, xvec, yvec):
    """Trapezoidal 2D integral of W over the grid."""
    return np.trapezoid(np.trapezoid(W, xvec, axis=1), yvec, axis=0)

def test_wigner_fock_one_negative_at_origin_s1_1():
    xvec, yvec = _grid_s1(9, 3.0)
    W = wigner(fock(4, 1), xvec, yvec)
    mid = len(xvec) // 2
    assert W[mid, mid] == pytest.approx(-1.0 / np.pi, abs=1e-10)
    assert _integrate_2d_s1(W, xvec, yvec) == pytest.approx(1.0, abs=0.005)

def test_wigner_coherent_state_is_gaussian_s1_2():
    xvec, yvec = _grid_s1(11, 3.0)
    alpha = 0.5 + 0.3j
    psi = coherent(4, alpha)
    W = wigner(psi, xvec, yvec)
    X, Y = np.meshgrid(xvec, yvec)
    x0 = np.sqrt(2) * alpha.real
    y0 = np.sqrt(2) * alpha.imag
    expected = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2)) / np.pi
    np.testing.assert_allclose(W, expected, atol=0.01)

def test_wigner_fft_matches_clenshaw_for_ket_s1_3():
    xvec, yvec = _grid_s1(9, 2.5)
    psi = coherent(4, 0.3 + 0.2j)
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_fft, yfft = wigner(psi, xvec, method='fft')
    assert W_fft.shape[0] == len(yfft)
    assert W_fft.shape[1] == len(xvec)
    interp = RegularGridInterpolator((yvec, xvec), W_cl)
    Yf, Xf = np.meshgrid(yfft, xvec, indexing='ij')
    pts = np.stack([Yf.ravel(), Xf.ravel()], axis=-1)
    W_cl_interp = interp(pts).reshape(W_fft.shape)
    mask = (np.abs(Yf) < 1.5) & (np.abs(Xf) < 1.5)
    np.testing.assert_allclose(W_fft[mask], W_cl_interp[mask], atol=0.05)

def test_psi_wigner_fft_vacuum_s1_4():
    xvec = np.linspace(-2, 2, 9)
    psi = fock(4, 0).full()
    W, yvec = _psi_wigner_fft(psi, xvec)
    mid_y = len(yvec) // 2
    mid_x = len(xvec) // 2
    assert W[mid_y, mid_x] == pytest.approx(1.0 / np.pi, abs=0.05)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.special
import qutip
from qutip import Qobj, basis, coherent, fock, thermal_dm, jmat, sigmax, sigmay, sigmaz, qeye
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _grid_s2(n=9, lim=2.5):
    x = np.linspace(-lim, lim, n)
    return (x, x.copy())

def _integrate_2d_s2(W, xvec, yvec):
    return np.trapezoid(np.trapezoid(W, xvec, axis=1), yvec, axis=0)

def test_parity_higher_spin_diagonal_and_trace_s2_1():
    j = 1.0
    pi = _parity(3, j)
    mult = int(2 * j + 1)
    assert pi.shape == (mult, mult)
    off = pi - np.diag(np.diag(pi))
    np.testing.assert_allclose(off, 0.0, atol=1e-12)
    assert np.isclose(np.trace(pi), 1.0, atol=1e-12)
    assert np.all(np.isreal(np.diag(pi)))

def test_parity_higher_spin_entries_match_clebsch_sum_s2_2():
    j = 1.5
    mult = int(2 * j + 1)
    pi = _parity(mult, j)
    assert pi.shape == (mult, mult)
    for n in np.arange(-j, j + 1, 1):
        foo = np.array([(2 * l + 1) * qutip.utilities.clebsch(j, l, j, n, 0, n) for l in range(mult)])
        idx = int(n + j)
        assert np.isclose(pi[idx, idx], np.sum(foo) / mult, atol=1e-12)

def test_parity_higher_spin_is_hermitian_s2_3():
    pi = _parity(4, 1.5)
    np.testing.assert_allclose(pi, pi.conj().T, atol=1e-12)

def test_kernelsu2_single_particle_fullparity_s2_4():
    theta = np.array([0.3])
    phi = np.array([0.7])
    N = 1
    j = 0.5
    parity = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, parity, fullparity=True)
    U = _rotation_matrix(theta[0], phi[0], j)
    expected = U @ parity @ U.conj().T
    np.testing.assert_allclose(K, expected, atol=1e-12)
    assert K.shape == (2, 2)

def test_kernelsu2_multi_particle_kron_parity_s2_5():
    theta = np.array([0.2, 0.5])
    phi = np.array([0.4, 0.9])
    N = 2
    j = 0.5
    parity = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, parity, fullparity=False)
    expected_parity = np.kron(parity, parity)
    U = np.kron(_rotation_matrix(theta[0], phi[0], j), _rotation_matrix(theta[1], phi[1], j))
    expected = U @ expected_parity @ U.conj().T
    np.testing.assert_allclose(K, expected, atol=1e-12)
    assert K.shape == (4, 4)

def test_kernelsu2_multi_particle_fullparity_uses_given_parity_s2_6():
    theta = np.array([0.1, 0.3])
    phi = np.array([0.2, 0.6])
    N = 2
    j = 0.5
    full_parity = np.eye(4)
    K = _kernelsu2(theta, phi, N, j, full_parity, fullparity=True)
    U = np.kron(_rotation_matrix(theta[0], phi[0], j), _rotation_matrix(theta[1], phi[1], j))
    expected = U @ full_parity @ U.conj().T
    np.testing.assert_allclose(K, expected, atol=1e-12)

def test_wigner_fourier_bra_is_converted_to_ket_s2_7():
    xvec = np.linspace(-2.0, 2.0, 9)
    ket = basis(4, 1)
    bra = ket.dag()
    W_ket, y_ket = _wigner_fourier(ket, xvec)
    W_bra, y_bra = _wigner_fourier(bra, xvec)
    np.testing.assert_allclose(W_bra, W_ket, atol=1e-12)
    np.testing.assert_allclose(y_bra, y_ket, atol=1e-12)

def test_wigner_fourier_ket_matches_psi_wigner_fft_s2_8():
    xvec = np.linspace(-2.0, 2.0, 9)
    ket = (basis(4, 0) + 1j * basis(4, 2)).unit()
    W, yvec = _wigner_fourier(ket, xvec)
    W_ref, y_ref = _psi_wigner_fft(ket.full(), xvec)
    np.testing.assert_allclose(W, W_ref, atol=1e-12)
    np.testing.assert_allclose(yvec, y_ref, atol=1e-12)

def test_wigner_fourier_operator_matches_eigen_decomposition_s2_9():
    xvec = np.linspace(-2.0, 2.0, 9)
    rho = thermal_dm(4, 0.5)
    W, yvec = _wigner_fourier(rho, xvec)
    eig_vals, eig_vecs = np.linalg.eigh(rho.full())
    W_expected = np.zeros_like(W)
    for ii in range(rho.shape[0]):
        W1, y1 = _psi_wigner_fft(np.reshape(eig_vecs[:, ii], (rho.shape[0], 1)), xvec)
        W_expected += eig_vals[ii] * W1
    np.testing.assert_allclose(W, W_expected, atol=1e-10)
    np.testing.assert_allclose(yvec, y1, atol=1e-12)

def test_wigner_fourier_bra_operator_raises_or_handles_s2_10():
    xvec = np.linspace(-2.0, 2.0, 9)
    ket = basis(4, 0)
    bra = ket.dag()
    W, yvec = _wigner_fourier(bra, xvec)
    assert W.shape == (9, 9)
    assert yvec.shape == (9,)
    mid = len(xvec) // 2
    assert W[mid, mid] > 0

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, coherent, fock, thermal_dm, jmat, sigmax, sigmay, sigmaz, qeye
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _grid_s3(n=9, lim=2.5):
    x = np.linspace(-lim, lim, n)
    return (x, x.copy())

def _integrate_2d_s3(W, xvec, yvec):
    return np.trapezoid(np.trapezoid(W, xvec, axis=1), yvec, axis=0)

def test_wigner_clenshaw_sparse_offset_matches_dense_s3_1():
    """Sparse Clenshaw with offset>0 must match the dense implementation."""
    N = 4
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec, yvec = _grid_s3(7, 2.0)
    offset = 1
    W_dense = _wigner_clenshaw(rho_q, xvec, yvec, g=np.sqrt(2), sparse=False, offset=offset)
    W_sparse = _wigner_clenshaw(rho_q, xvec, yvec, g=np.sqrt(2), sparse=True, offset=offset)
    assert W_dense.shape == (7, 7)
    assert W_sparse.shape == (7, 7)
    np.testing.assert_allclose(W_sparse, W_dense, atol=1e-12, rtol=1e-12)

def test_wigner_clenshaw_sparse_offset_zero_matches_dense_s3_2():
    """Sparse Clenshaw with offset==0 must match dense as well."""
    N = 4
    rng = np.random.default_rng(7)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec, yvec = _grid_s3(6, 1.8)
    W_dense = _wigner_clenshaw(rho_q, xvec, yvec, sparse=False, offset=0)
    W_sparse = _wigner_clenshaw(rho_q, xvec, yvec, sparse=True, offset=0)
    np.testing.assert_allclose(W_sparse, W_dense, atol=1e-12, rtol=1e-12)

def test_wigner_clenshaw_sparse_offset_returns_real_s3_3():
    """Sparse Clenshaw with offset>0 must return a real-valued array."""
    rho = qutip.ket2dm(fock(4, 1))
    xvec, yvec = _grid_s3(5, 1.5)
    W = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=1)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qfunc_alphas_cache_extension_s3_4():
    """Calling _alphas with increasing sizes must extend the cache and
    return consistent slices."""
    xvec, yvec = _grid_s3(5, 1.5)
    qf = QFunc(xvec, yvec, g=np.sqrt(2), memory=1024, cutoff=20)
    a1 = qf._alphas(2)
    assert a1.shape == (5, 5, 2)
    assert qf._current_size == 2
    a2 = qf._alphas(4)
    assert a2.shape == (5, 5, 4)
    assert qf._current_size == 4
    np.testing.assert_allclose(a2[:, :, :2], a1, atol=1e-14, rtol=1e-14)
    a3 = qf._alphas(3)
    assert a3.shape == (5, 5, 3)
    np.testing.assert_allclose(a3, a2[:, :, :3], atol=1e-14, rtol=1e-14)

def test_qfunc_alphas_memory_error_s3_5():
    """Requesting more basis states than allowed must raise MemoryError."""
    xvec, yvec = _grid_s3(5, 1.5)
    qf = QFunc(xvec, yvec, g=np.sqrt(2), memory=0.0001, cutoff=20)
    with pytest.raises(MemoryError):
        qf._alphas(4)

def test_qfunc_alphas_extension_matches_fresh_instance_s3_6():
    """Cache extension must produce the same alphas as a fresh instance
    built directly at the larger size."""
    xvec, yvec = _grid_s3(4, 1.2)
    qf_ext = QFunc(xvec, yvec, g=np.sqrt(2), memory=1024, cutoff=15)
    qf_ext._alphas(1)
    a_ext = qf_ext._alphas(3)
    qf_fresh = QFunc(xvec, yvec, g=np.sqrt(2), memory=1024, cutoff=15)
    a_fresh = qf_fresh._alphas(3)
    np.testing.assert_allclose(a_ext, a_fresh, atol=1e-14, rtol=1e-14)
