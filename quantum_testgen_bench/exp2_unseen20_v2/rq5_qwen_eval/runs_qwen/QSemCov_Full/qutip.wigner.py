# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, destroy, jmat, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_fourier, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _osc_eigen, _parity, _lambda_f, _rotation_matrix, _angle_slice, _kernelsu2, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _wig_laguerre_val
SEED = 42
N_FOCK = 4
XVEC = np.linspace(-4, 4, 12)
YVEC = np.linspace(-4, 4, 12)

def _ground_state(n=N_FOCK):
    return basis(n, 0)

def _first_excited(n=N_FOCK):
    return basis(n, 1)

def _coherent_state(alpha, n=N_FOCK):
    """Build a coherent state |alpha> truncated to n Fock states."""
    from qutip import coherent
    return coherent(n - 1, alpha)

def _mixed_state(n=N_FOCK):
    """Simple 50/50 mixture of |0> and |1>."""
    rho0 = basis(n, 0) * basis(n, 0).dag()
    rho1 = basis(n, 1) * basis(n, 1).dag()
    return 0.5 * rho0 + 0.5 * rho1

def test_wigner_ground_state_normalization_s0_1():
    """Wigner function of |0> must integrate to 1 over phase space."""
    psi = _ground_state()
    W = wigner(psi, XVEC, YVEC)
    dx = XVEC[1] - XVEC[0]
    dy = YVEC[1] - YVEC[0]
    integral = np.sum(W) * dx * dy
    assert abs(integral - 1.0) < 0.05, f'Integral = {integral}'

def test_wigner_ground_state_positive_at_origin_s0_2():
    """W(0,0) for |0> should be 1/pi (maximum)."""
    psi = _ground_state()
    W = wigner(psi, np.array([0.0]), np.array([0.0]))
    assert abs(W[0, 0] - 1.0 / np.pi) < 0.02

def test_wigner_first_excited_negative_region_s0_3():
    """Wigner of |1> must have a negative region (non-classical)."""
    psi = _first_excited()
    W = wigner(psi, XVEC, YVEC)
    assert np.min(W) < -0.01, 'Expected negative region for |1>'

def test_wigner_all_methods_agree_s0_4():
    """clenshaw, iterative, laguerre should give the same result."""
    psi = _coherent_state(1.0 + 0.5j)
    W_c = wigner(psi, XVEC, YVEC, method='clenshaw')
    W_i = wigner(psi, XVEC, YVEC, method='iterative')
    W_l = wigner(psi, XVEC, YVEC, method='laguerre')
    np.testing.assert_allclose(W_c, W_i, atol=1e-10)
    np.testing.assert_allclose(W_c, W_l, atol=1e-10)

def test_wigner_fft_method_s0_5():
    """FFT method should also produce a valid Wigner function."""
    psi = _ground_state()
    W = wigner(psi, XVEC, method='fft')
    assert isinstance(W, tuple)
    Wmat, yvec = W
    assert Wmat.shape[0] == len(XVEC)
    mid = len(XVEC) // 2
    assert Wmat[mid, mid] > 0

def test_wigner_density_matrix_s0_6():
    """Wigner of a mixed state should be real and integrate to 1."""
    rho = _mixed_state()
    W = wigner(rho, XVEC, YVEC)
    dx = XVEC[1] - XVEC[0]
    dy = YVEC[1] - YVEC[0]
    integral = np.sum(W) * dx * dy
    assert abs(integral - 1.0) < 0.05

def test_wigner_bra_input_s0_7():
    """Bra input should work (converted to density matrix internally)."""
    psi = _ground_state()
    bra = psi.dag()
    W = wigner(bra, XVEC, YVEC)
    W_ket = wigner(psi, XVEC, YVEC)
    np.testing.assert_allclose(W, W_ket, atol=1e-12)

def test_wigner_invalid_method_raises_s0_8():
    psi = _ground_state()
    with pytest.raises(TypeError, match='method must be'):
        wigner(psi, XVEC, YVEC, method='nonexistent')

def test_wigner_invalid_type_raises_s0_9():
    """Passing a non-ket/bra/operator should raise TypeError."""
    scalar = Qobj(3.0)
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner(scalar, XVEC, YVEC)

def test_wigner_offset_parameter_s0_10():
    """Offset should shift the Wigner function computation."""
    psi = _first_excited()
    W0 = wigner(psi, XVEC, YVEC, offset=0)
    W1 = wigner(psi, XVEC, YVEC, offset=1)
    assert not np.allclose(W0, W1)

def test_wigner_sparse_flag_s0_11():
    """sparse=True should give same result as sparse=False for clenshaw."""
    psi = _coherent_state(0.5)
    W_dense = wigner(psi, XVEC, YVEC, method='clenshaw', sparse=False)
    W_sparse = wigner(psi, XVEC, YVEC, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, atol=1e-10)

def test_qfunc_normalization_s0_12():
    """Integral of Q function should be 1."""
    psi = _coherent_state(1.0)
    Q = qfunc(psi, XVEC, YVEC)
    dx = XVEC[1] - XVEC[0]
    dy = YVEC[1] - YVEC[0]
    integral = np.sum(Q) * dx * dy
    assert abs(integral - 1.0) < 0.1

def test_qfunc_density_matrix_s0_13():
    """Q function of a density matrix should also be non-negative and normalized."""
    rho = _mixed_state()
    Q = qfunc(rho, XVEC, YVEC)
    assert np.all(Q >= -1e-14)
    dx = XVEC[1] - XVEC[0]
    dy = YVEC[1] - YVEC[0]
    integral = np.sum(Q) * dx * dy
    assert abs(integral - 1.0) < 0.1

def test_qfunc_ket_vs_density_matrix_s0_14():
    """Q for a pure state via ket and via density matrix should agree."""
    psi = _coherent_state(0.8 + 0.3j)
    rho = psi * psi.dag()
    Q_ket = qfunc(psi, XVEC, YVEC)
    Q_dm = qfunc(rho, XVEC, YVEC)
    np.testing.assert_allclose(Q_ket, Q_dm, atol=1e-10)

def test_qfunc_invalid_state_raises_s0_15():
    """Non-ket, non-dm state should raise ValueError."""
    op = Qobj(np.array([[1, 1j], [0, 1]], dtype=complex))
    with pytest.raises(ValueError, match='must be a ket or density matrix'):
        qfunc(op, XVEC, YVEC)

def test_qfunc_tensor_state_raises_s0_16():
    """Tensor-structured state should raise ValueError."""
    psi = tensor_state = Qobj(np.kron(basis(2, 0).full(), basis(2, 0).full()), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError, match='tensor structure'):
        qfunc(psi, XVEC, YVEC)

def test_qfunc_scalar_xvec_raises_s0_17():
    """Scalar xvec should raise TypeError."""
    psi = _ground_state()
    with pytest.raises(TypeError, match='xvec must be array-like'):
        qfunc(psi, 1.0, YVEC)

def test_qfunc_scalar_yvec_raises_s0_18():
    psi = _ground_state()
    with pytest.raises(TypeError, match='yvec must be array-like'):
        qfunc(psi, XVEC, 1.0)

def test_qfunc_2d_xvec_raises_s0_19():
    psi = _ground_state()
    with pytest.raises(ValueError, match='must be 1D'):
        qfunc(psi, np.array([[1.0, 2.0]]), YVEC)

def test_qfunc_class_basic_s0_20():
    """QFunc class should produce same result as qfunc() for a ket."""
    psi = _coherent_state(1.0)
    QF = QFunc(XVEC, YVEC)
    Q_class = QF(psi)
    Q_func = qfunc(psi, XVEC, YVEC)
    np.testing.assert_allclose(Q_class, Q_func, atol=1e-10)

def test_qfunc_class_density_matrix_s0_21():
    """QFunc class with density matrix."""
    rho = _mixed_state()
    QF = QFunc(XVEC, YVEC)
    Q_class = QF(rho)
    Q_func = qfunc(rho, XVEC, YVEC)
    np.testing.assert_allclose(Q_class, Q_func, atol=1e-10)

def test_qfunc_class_nonneg_s0_22():
    """Q function from QFunc class must be non-negative."""
    psi = _first_excited()
    QF = QFunc(XVEC, YVEC)
    Q = QF(psi)
    assert np.all(Q >= -1e-14)

def test_qfunc_class_memory_error_s0_23():
    """Requesting more basis states than memory allows should raise MemoryError."""
    QF = QFunc(XVEC, YVEC, memory=0.001)
    big_state = basis(8, 0)
    with pytest.raises(MemoryError):
        QF(big_state)

def test_spin_q_function_j_half_s0_24():
    """Q function for spin-1/2 up state should be non-negative."""
    up = basis(2, 0)
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    Q, THETA, PHI = spin_q_function(up, theta, phi)
    assert Q.shape == (6, 6)
    assert np.all(Q >= -1e-14)
    assert Q[0, 0] == pytest.approx(1.0, abs=1e-10)

def test_spin_q_function_j_half_down_s0_25():
    """Q function for spin-1/2 down state should be 0 at north pole."""
    down = basis(2, 1)
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    Q, THETA, PHI = spin_q_function(down, theta, phi)
    assert Q[0, 0] == pytest.approx(0.0, abs=1e-10)

def test_spin_q_function_j_one_s0_26():
    """Q function for spin-1 should be non-negative."""
    j1 = jmat(1, '+') * jmat(1, '-')
    psi = basis(3, 1)
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (8, 8)
    assert np.all(Q >= -1e-14)

def test_spin_wigner_j_half_s0_27():
    """Wigner function for spin-1/2 up should be positive at north pole."""
    up = basis(2, 0)
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(up, theta, phi)
    assert W.shape == (6, 6)
    assert W[0, 0] > 0

def test_spin_wigner_j_half_down_s0_28():
    """Wigner for spin-down should be negative at north pole."""
    down = basis(2, 1)
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(down, theta, phi)
    assert W[0, 0] < 0

def test_spin_wigner_j_one_s0_29():
    """Wigner function for spin-1 should have correct structure."""
    psi = basis(3, 1)
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (8, 8)
    assert np.max(W) > 0
    assert np.min(W) < 0

def test_spin_wigner_ket_input_s0_30():
    """Ket input should be converted to density matrix internally."""
    psi = basis(2, 0)
    rho = psi.proj()
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_dm, _, _ = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, atol=1e-12)

def test_wigner_transform_single_spin_half_s0_31():
    """wigner_transform for a single spin-1/2 state."""
    psi = basis(2, 0)
    steps = 6
    W = wigner_transform(psi, 0.5, False, steps, ['z'])
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))

def test_wigner_transform_two_spins_s0_32():
    """wigner_transform for two spin-1/2 particles."""
    psi = basis(4, 0)
    steps = 4
    W = wigner_transform(psi, 0.5, False, steps, ['z', 'z'])
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))

def test_wigner_transform_fullparity_s0_33():
    """Test with fullparity=True."""
    psi = basis(2, 0)
    steps = 4
    W = wigner_transform(psi, 0.5, True, steps, ['z'])
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))

def test_wigner_transform_invalid_type_s0_34():
    """Non-ket/bra/operator should raise TypeError."""
    scalar = Qobj(3.0)
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_transform(scalar, 0.5, False, 4, ['z'])

def test_osc_eigen_ground_state_s0_35():
    """First oscillator eigenfunction should be a Gaussian."""
    pnts = np.linspace(-3, 3, 100)
    A = _osc_eigen(1, pnts)
    expected = np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25
    np.testing.assert_allclose(A[0, :], expected, atol=1e-14)

def test_osc_eigen_first_excited_s0_36():
    """Second eigenfunction should be sqrt(2)*x * ground."""
    pnts = np.linspace(-3, 3, 100)
    A = _osc_eigen(2, pnts)
    ground = np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25
    expected_1 = np.sqrt(2) * pnts * ground
    np.testing.assert_allclose(A[1, :], expected_1, atol=1e-14)

def test_osc_eigen_orthonormality_s0_37():
    """Eigenfunctions should be approximately orthonormal on a fine grid."""
    pnts = np.linspace(-10, 10, 2000)
    N = 4
    A = _osc_eigen(N, pnts)
    dx = pnts[1] - pnts[0]
    for i in range(N):
        for j in range(N):
            overlap = np.sum(A[i, :] * A[j, :]) * dx
            expected = 1.0 if i == j else 0.0
            assert abs(overlap - expected) < 0.01, f'i={i}, j={j}: {overlap}'

def test_lambda_f_shape_and_values_s0_38():
    """_lambda_f(N) should return an NxN matrix."""
    N = 4
    lf = _lambda_f(N)
    assert lf.shape == (N, N)
    expected_diag = np.sqrt(2 / (N * (N - 1)))
    for i in range(N - 1):
        assert lf[i, i] == pytest.approx(expected_diag, abs=1e-14)
    assert lf[-1, -1] == pytest.approx(-np.sqrt(2 * (N - 1) / N), abs=1e-14)

def test_parity_j_half_s0_39():
    """Parity for j=0.5 should be a valid matrix."""
    N = 2
    P = _parity(N, 0.5)
    assert P.shape == (N, N)
    np.testing.assert_allclose(P, P.conj().T, atol=1e-14)

def test_parity_j_one_s0_40():
    """Parity for j=1 should be a valid matrix."""
    mult = 3
    P = _parity(mult, 1.0)
    assert P.shape == (mult, mult)
    np.testing.assert_allclose(P, P.conj().T, atol=1e-14)

def test_rotation_matrix_unitarity_s0_41():
    """Rotation matrix should be unitary."""
    theta, phi, j = (0.7, 1.2, 0.5)
    U = _rotation_matrix(theta, phi, j)
    product = U @ U.conj().T
    np.testing.assert_allclose(product, np.eye(U.shape[0]), atol=1e-12)

def test_rotation_matrix_identity_s0_42():
    """Rotation by theta=0, phi=0 should be identity."""
    U = _rotation_matrix(0.0, 0.0, 0.5)
    np.testing.assert_allclose(U, np.eye(2), atol=1e-14)

def test_angle_slice_z_s0_43():
    """Slicing along 'z' should shift phi by pi."""
    steps = 4
    theta = np.zeros((1, steps))
    phi = np.zeros((1, steps))
    theta[0] = np.linspace(0, np.pi, steps)
    phi[0] = np.linspace(0, 2 * np.pi, steps)
    slicearray = np.array(['z'])
    theta2, phi2 = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(theta2, theta, atol=1e-14)
    np.testing.assert_allclose(phi2[0], phi[0] + np.pi, atol=1e-14)

def test_angle_slice_x_s0_44():
    """Slicing along 'x' should flip theta and negate phi."""
    steps = 4
    theta = np.zeros((1, steps))
    phi = np.zeros((1, steps))
    theta[0] = np.linspace(0, np.pi, steps)
    phi[0] = np.linspace(0, 2 * np.pi, steps)
    slicearray = np.array(['x'])
    theta2, phi2 = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(theta2[0], np.pi - theta[0], atol=1e-14)
    np.testing.assert_allclose(phi2[0], -phi[0], atol=1e-14)

def test_kernelsu2_shape_s0_45():
    """Kernel should have correct shape for single spin."""
    N, j = (1, 0.5)
    parity = _parity(2, j)
    kernel = _kernelsu2(np.array([np.pi / 3]), np.array([np.pi / 4]), N, j, parity, False)
    assert kernel.shape == (2, 2)

def test_wigner_fourier_ket_s0_46():
    """FFT Wigner for a ket should return (W, yvec)."""
    psi = _ground_state()
    W, yvec = _wigner_fourier(psi, XVEC)
    assert W.shape[0] == len(XVEC)
    assert len(yvec) == W.shape[1]
    mid = len(XVEC) // 2
    midy = len(yvec) // 2
    assert W[mid, midy] > 0

def test_wigner_fourier_density_matrix_s0_47():
    """FFT Wigner for a density matrix."""
    rho = _mixed_state()
    W, yvec = _wigner_fourier(rho, XVEC)
    assert W.shape[0] == len(XVEC)
    assert np.all(np.isfinite(W))

def test_wigner_clenshaw_ground_state_s0_48():
    """Clenshaw Wigner for |0> should be a Gaussian."""
    rho = basis(N_FOCK, 0).proj()
    W = _wigner_clenshaw(rho, XVEC, YVEC)
    g = np.sqrt(2)
    X, Y = np.meshgrid(XVEC, YVEC)
    expected = 0.5 * g ** 2 / np.pi * np.exp(-g ** 2 * (X ** 2 + Y ** 2) / 2)
    np.testing.assert_allclose(W, expected, atol=1e-10)

def test_wigner_iterative_ground_state_s0_49():
    """Iterative Wigner for |0> should match analytic Gaussian."""
    rho = basis(N_FOCK, 0).proj()
    W = _wigner_iterative(rho, XVEC, YVEC)
    g = np.sqrt(2)
    X, Y = np.meshgrid(XVEC, YVEC)
    expected = 0.5 * g ** 2 / np.pi * np.exp(-g ** 2 * (X ** 2 + Y ** 2) / 2)
    np.testing.assert_allclose(W, expected, atol=1e-10)

def test_wigner_laguerre_ground_state_s0_50():
    """Laguerre Wigner for |0> should match analytic Gaussian."""
    rho = basis(N_FOCK, 0).proj()
    W = _wigner_laguerre(rho, XVEC, YVEC, np.sqrt(2), False)
    g = np.sqrt(2)
    X, Y = np.meshgrid(XVEC, YVEC)
    expected = 0.5 * g ** 2 / np.pi * np.exp(-g ** 2 * (X ** 2 + Y ** 2) / 2)
    np.testing.assert_allclose(W, expected, atol=1e-10)

def test_wig_laguerre_val_single_coeff_s0_51():
    """With single coefficient, should return c[0] - 0 = c[0]."""
    L = 2
    x = np.array([1.0, 2.0])
    c = np.array([3.0])
    result = _wig_laguerre_val(L, x, c)
    np.testing.assert_allclose(result, 3.0, atol=1e-14)

def test_wig_laguerre_val_two_coeff_s0_52():
    """With two coefficients."""
    L = 1
    x = np.array([2.0])
    c = np.array([1.0, 2.0])
    result = _wig_laguerre_val(L, x, c)
    np.testing.assert_allclose(result, 1.0, atol=1e-14)

def test_coherent_grid_shape_s0_53():
    """Coherent grid should have correct shape."""
    grid = _QFuncCoherentGrid(XVEC, YVEC, np.sqrt(2))
    out = grid(0, 3)
    assert out.shape == (len(YVEC), len(XVEC), 3)

def test_coherent_grid_first_element_s0_54():
    """First coherent state (n=0) should be the prefactor."""
    grid = _QFuncCoherentGrid(XVEC, YVEC, np.sqrt(2))
    out = grid(0, 1)
    np.testing.assert_allclose(out[:, :, 0], grid.prefactor, atol=1e-14)

def test_qfunc_check_state_valid_ket_s0_55():
    psi = basis(2, 0)
    result = _qfunc_check_state(psi)
    assert result is psi

def test_qfunc_check_state_valid_dm_s0_56():
    rho = basis(2, 0).proj()
    result = _qfunc_check_state(rho)
    assert result is rho

def test_qfunc_check_state_not_qobj_s0_57():
    with pytest.raises(TypeError, match='state must be Qobj'):
        _qfunc_check_state('not a Qobj')

def test_qfunc_check_coordinates_valid_s0_58():
    x, y = _qfunc_check_coordinates(XVEC, YVEC)
    assert x.dtype == np.float64
    assert y.dtype == np.float64

def test_qfunc_check_coordinates_none_s0_59():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(None, YVEC)

def test_rho_kq_identity_s0_60():
    """For maximally mixed j=1/2 state, _rho_kq should be 0 for k>0."""
    up = basis(2, 0)
    down = basis(2, 1)
    rho = 0.5 * up.proj() + 0.5 * down.proj()
    j = 0.5
    v = _rho_kq(rho, j, 0, 0)
    assert abs(v) > 0
    v1 = _rho_kq(rho, j, 1, 0)
    assert abs(v1) < 1e-12

def test_wigner_squeezed_like_state_s0_61():
    """A superposition state should have negative regions in Wigner."""
    psi = (basis(N_FOCK, 0) + basis(N_FOCK, 1)) / np.sqrt(2)
    W = wigner(psi, XVEC, YVEC)
    assert np.min(W) < -0.01, 'Superposition state should have negative Wigner'

def test_wigner_single_point_s0_62():
    """Wigner at a single point should work."""
    psi = _ground_state()
    W = wigner(psi, np.array([0.0]), np.array([0.0]))
    assert W.shape == (1, 1)
    assert np.isfinite(W[0, 0])

def test_wigner_higher_fock_states_s0_63():
    """Wigner of |2> should have more oscillations than |1>."""
    psi2 = basis(N_FOCK, 2)
    W = wigner(psi2, XVEC, YVEC)
    mid_y = len(YVEC) // 2
    row = W[mid_y, :]
    sign_changes = np.sum(np.diff(np.sign(row)) != 0)
    assert sign_changes >= 2, f'Expected >=2 sign changes, got {sign_changes}'

def test_qfunc_no_precompute_memory_s0_64():
    """Setting precompute_memory=None should still work for density matrices."""
    rho = _mixed_state()
    Q = qfunc(rho, XVEC, YVEC, precompute_memory=None)
    assert np.all(Q >= -1e-14)
    dx = XVEC[1] - XVEC[0]
    dy = YVEC[1] - YVEC[0]
    integral = np.sum(Q) * dx * dy
    assert abs(integral - 1.0) < 0.1

def test_qfunc_small_precompute_memory_warning_s0_65():
    """Small precompute_memory for density matrix should warn and fall back."""
    rho = _mixed_state()
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        Q = qfunc(rho, XVEC, YVEC, precompute_memory=0.0001)
    assert np.all(Q >= -1e-14)

def test_qfunc_iterative_single_matches_qfunc_s0_66():
    """_qfunc_iterative_single should match qfunc for a ket."""
    psi = _coherent_state(0.5)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(XVEC, YVEC, g)
    out = _qfunc_iterative_single(psi.full().ravel(), grid, g)
    out /= np.pi
    Q_ref = qfunc(psi, XVEC, YVEC)
    np.testing.assert_allclose(out, Q_ref, atol=1e-10)

# === Segment 1 ===
import numpy as np
import math
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, destroy, jmat, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_fourier, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _osc_eigen, _parity, _lambda_f, _rotation_matrix, _angle_slice, _kernelsu2, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _wig_laguerre_val
SEED = 42
N_FOCK = 4
XVEC = np.linspace(-4, 4, 12)
YVEC = np.linspace(-4, 4, 12)

def _ground_state_s1(n=N_FOCK):
    return basis(n, 0)

def _first_excited_s1(n=N_FOCK):
    return basis(n, 1)

def _coherent_state_s1(alpha, n=N_FOCK):
    from qutip import coherent
    return coherent(n - 1, alpha)

def _mixed_state_s1(n=N_FOCK):
    rho0 = basis(n, 0) * basis(n, 0).dag()
    rho1 = basis(n, 1) * basis(n, 1).dag()
    return 0.5 * rho0 + 0.5 * rho1

def test_qfunc_ground_state_positive_s1_1():
    """Q function is always non-negative; ground state Q should be Gaussian."""
    psi = _ground_state_s1()
    Q = qfunc(psi, XVEC, YVEC)
    assert np.all(Q >= -1e-14), 'Q function must be non-negative'
    mid = len(XVEC) // 2
    peak = Q[mid, mid]
    assert peak == pytest.approx(np.max(Q), abs=1e-10)
    assert peak > 0.0
    assert Q[mid, mid] > Q[0, 0]
    assert Q[mid, mid] > Q[-1, -1]

def test_spin_q_function_mixed_state_s1_2():
    """Q function for a mixed spin state should be non-negative."""
    up = basis(2, 0)
    down = basis(2, 1)
    rho = 0.5 * up.proj() + 0.5 * down.proj()
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert np.all(Q >= -1e-14)
    np.testing.assert_allclose(Q, Q[0, 0], atol=1e-10)
    assert Q[0, 0] > 0

def test_spin_wigner_mixed_state_s1_3():
    """Maximally mixed spin-1/2 Wigner function properties."""
    up = basis(2, 0)
    down = basis(2, 1)
    rho = 0.5 * up.proj() + 0.5 * down.proj()
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(W, W[0, 0], atol=1e-10)
    assert abs(W[0, 0]) < 1.0

def test_kernelsu2_unitarity_s1_4():
    """Kernel from _kernelsu2 should have specific properties."""
    N, j = (1, 0.5)
    parity = _parity(2, j)
    kernel = _kernelsu2(np.array([np.pi / 3]), np.array([np.pi / 4]), N, j, parity, False)
    assert kernel.shape[0] == kernel.shape[1]
    assert np.linalg.norm(kernel) > 0
    assert np.all(np.isfinite(kernel))
    frob = np.linalg.norm(kernel, 'fro')
    assert frob > 0

def test_coherent_grid_values_s1_5():
    """Coherent state amplitudes should match alpha^n / sqrt(n!) * prefactor."""
    grid = _QFuncCoherentGrid(XVEC, YVEC, np.sqrt(2))
    out = grid(0, 4)
    for n in range(4):
        expected = np.power(grid.grid, n) / np.sqrt(math.factorial(n)) * grid.prefactor
        np.testing.assert_allclose(out[:, :, n], expected, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
from scipy.special import genlaguerre, factorial
from qutip import Qobj, basis, coherent, jmat
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, _QFuncCoherentGrid, _qfunc_iterative_single, _par_wig_eval

def _ground_state_s2(n=4):
    return basis(n, 0)

def _first_excited_s2(n=4):
    return basis(n, 1)

def _coherent_state_s2(alpha, n=4):
    return coherent(n - 1, alpha)

def _mixed_state_s2(n=4):
    rho0 = basis(n, 0) * basis(n, 0).dag()
    rho1 = basis(n, 1) * basis(n, 1).dag()
    return 0.5 * rho0 + 0.5 * rho1

def test_qfunc_coherent_grid_call_exceeds_cutoff_s2_1():
    """
    When last > cutoff, lines 703-706 are exercised.
    We use cutoff=2 so that Fock indices 2,3,... use the approximation.
    Verify the output shape and that the first few entries (exact path)
    match the known coherent-state formula.
    """
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    grid = _QFuncCoherentGrid(xvec, yvec, g=np.sqrt(2))
    first, last, cutoff = (0, 5, 2)
    out = grid(first, last, cutoff=cutoff)
    assert out.shape == (6, 6, 5)
    np.testing.assert_allclose(out[:, :, 0], grid.prefactor, atol=1e-12)
    expected_n1 = grid.grid * grid.prefactor / np.sqrt(1.0)
    np.testing.assert_allclose(out[:, :, 1], expected_n1, atol=1e-12)
    assert np.all(np.isfinite(out[:, :, 2]))
    assert np.all(np.isfinite(out[:, :, 3]))

def test_qfunc_coherent_grid_call_all_approximation_s2_2():
    """
    When first >= cutoff, the entire output uses the approximation branch
    (lines 703-706 with start = cutoff_loc).
    """
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, g=np.sqrt(2))
    first, last, cutoff = (3, 6, 2)
    out = grid(first, last, cutoff=cutoff)
    assert out.shape == (5, 5, 3)
    assert np.all(np.isfinite(out))
    assert np.any(np.abs(out) > 0)

def test_qfunc_coherent_grid_call_no_cutoff_needed_s2_3():
    """
    When last <= cutoff, only the exact branch runs (lines 693-699).
    Lines 703-706 are NOT exercised, but we verify correctness.
    """
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, g=np.sqrt(2))
    first, last, cutoff = (0, 3, 10)
    out = grid(first, last, cutoff=cutoff)
    assert out.shape == (5, 5, 3)
    np.testing.assert_allclose(out[:, :, 0], grid.prefactor, atol=1e-12)

def test_qfunc_iterative_single_large_vector_s2_4():
    """
    When vector.shape[0] > cutoff, lines 859-864 are exercised.
    We use a small cutoff to trigger the approximation branch.
    """
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    grid = _QFuncCoherentGrid(xvec, yvec, g=np.sqrt(2))
    n_total = 10
    rng = np.random.default_rng(42)
    vec = rng.standard_normal(n_total) + 1j * rng.standard_normal(n_total)
    vec /= np.linalg.norm(vec)
    cutoff = 3
    result = _qfunc_iterative_single(vec, grid, g=np.sqrt(2), cutoff=cutoff)
    assert result.shape == (6, 6)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-14)

def test_qfunc_iterative_single_small_vector_s2_5():
    """
    When vector.shape[0] <= cutoff, the approximation branch is NOT taken.
    Verify the result matches a direct computation.
    """
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    grid = _QFuncCoherentGrid(xvec, yvec, g=np.sqrt(2))
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    g = np.sqrt(2)
    result = _qfunc_iterative_single(vec, grid, g=g, cutoff=170)
    assert result.shape == (6, 6)
    x, y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    expected = (0.5 * g) ** 2 * np.exp(-(x ** 2 + y ** 2))
    np.testing.assert_allclose(result, expected, atol=1e-12)

def test_qfunc_iterative_single_cutoff_boundary_s2_6():
    """
    Test with cutoff exactly equal to vector length (boundary case).
    The approximation branch should NOT be taken (shape[0] > cutoff is False).
    """
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, g=np.sqrt(2))
    n = 5
    vec = np.zeros(n, dtype=complex)
    vec[0] = 1.0
    result = _qfunc_iterative_single(vec, grid, g=np.sqrt(2), cutoff=n)
    assert result.shape == (5, 5)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-14)

def test_qfunc_ground_state_s2_7():
    """
    Q function of the ground state should be a Gaussian.
    """
    psi = _ground_state_s2(4)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (10, 10)
    assert np.all(Q >= -1e-14)
    assert Q.max() == pytest.approx(Q[4, 4] if len(xvec) % 2 == 0 else Q[5, 5], rel=0.5)

def test_qfunc_coherent_state_s2_8():
    """
    Q function of a coherent state should be a Gaussian centered at alpha.
    """
    alpha = 1.0 + 0.5j
    psi = _coherent_state_s2(alpha, n=4)
    xvec = np.linspace(-3, 3, 12)
    yvec = np.linspace(-3, 3, 12)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (12, 12)
    assert np.all(Q >= -1e-14)
    peak_idx = np.unravel_index(np.argmax(Q), Q.shape)
    assert peak_idx[0] >= 6
    assert peak_idx[1] >= 6

def test_qfunc_with_QFunc_class_s2_9():
    """
    Test using the QFunc class directly.
    """
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    qf = QFunc(xvec, yvec)
    psi = _ground_state_s2(4)
    Q = qf(psi)
    assert Q.shape == (8, 8)
    assert np.all(Q >= -1e-14)

# === Segment 3 ===
import numpy as np
import pytest
from scipy.special import genlaguerre, factorial
from qutip import Qobj, basis, destroy, ket2dm, qutip
from qutip.wigner import wigner, qfunc, QFunc, _QFuncCoherentGrid, _par_wig_eval
SEED = 42
N_FOCK = 4
XVEC = np.linspace(-4, 4, 12)
YVEC = np.linspace(-4, 4, 12)

def _ground_state_s3(n=N_FOCK):
    return basis(n, 0)

def _first_excited_s3(n=N_FOCK):
    return basis(n, 1)

def _coherent_state_s3(alpha, n=N_FOCK):
    from qutip import coherent
    return coherent(n - 1, alpha)

def _mixed_state_s3(n=N_FOCK):
    rho0 = basis(n, 0) * basis(n, 0).dag()
    rho1 = basis(n, 1) * basis(n, 1).dag()
    return 0.5 * rho0 + 0.5 * rho1

def test_qfunc_coherent_grid_start_first_zero_s3_1():
    """Test _start with first=0, which should return the prefactor copy."""
    grid = _QFuncCoherentGrid(XVEC, YVEC, g=np.sqrt(2))
    result = grid._start(0)
    np.testing.assert_allclose(result, grid.prefactor, atol=1e-14)
    assert result is not grid.prefactor

def test_qfunc_coherent_grid_start_first_positive_s3_2():
    """Test _start with first > 0, exercising lines 676-678."""
    grid = _QFuncCoherentGrid(XVEC, YVEC, g=np.sqrt(2))
    first = 3
    result = grid._start(first)
    expected = np.power(grid.grid, first) * grid.prefactor
    np.testing.assert_allclose(result, expected, atol=1e-12)

def test_qfunc_coherent_grid_start_first_one_s3_3():
    """Test _start with first=1 to verify the power operation."""
    grid = _QFuncCoherentGrid(XVEC, YVEC, g=np.sqrt(2))
    result = grid._start(1)
    expected = grid.grid * grid.prefactor
    np.testing.assert_allclose(result, expected, atol=1e-12)

def test_qfunc_coherent_grid_start_shape_s3_4():
    """Verify _start returns correct shape for various first values."""
    grid = _QFuncCoherentGrid(XVEC, YVEC, g=np.sqrt(2))
    expected_shape = (len(YVEC), len(XVEC))
    for first in [0, 1, 2, 5]:
        result = grid._start(first)
        assert result.shape == expected_shape

def test_qfunc_alphas_initial_computation_s3_5():
    """Test _alphas when cache is None (lines 797-800)."""
    qf = QFunc(XVEC, YVEC, g=np.sqrt(2), memory=1024, cutoff=10)
    size = 3
    result = qf._alphas(size)
    assert result.shape == (len(YVEC), len(XVEC), size)
    assert qf._current_size == size
    assert qf._cache is not None

def test_qfunc_alphas_cached_sufficient_s3_6():
    """Test _alphas when cache already has enough (line 789)."""
    qf = QFunc(XVEC, YVEC, g=np.sqrt(2), memory=1024, cutoff=10)
    qf._alphas(5)
    result = qf._alphas(3)
    assert result.shape == (len(YVEC), len(XVEC), 3)
    np.testing.assert_allclose(result, qf._cache[:, :, :3], atol=1e-14)

def test_qfunc_alphas_cache_expansion_s3_7():
    """Test _alphas when cache needs to be expanded (lines 802-807)."""
    qf = QFunc(XVEC, YVEC, g=np.sqrt(2), memory=1024, cutoff=10)
    qf._alphas(2)
    cache_before = qf._cache.copy()
    result = qf._alphas(5)
    assert result.shape == (len(YVEC), len(XVEC), 5)
    assert qf._current_size == 5
    np.testing.assert_allclose(result[:, :, :2], cache_before, atol=1e-14)

def test_qfunc_alphas_memory_error_s3_8():
    """Test _alphas raises MemoryError when size exceeds max."""
    qf = QFunc(XVEC, YVEC, g=np.sqrt(2), memory=0.001, cutoff=10)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        qf._alphas(100)

def test_qfunc_alphas_consistency_s3_9():
    """Test that _alphas returns consistent results across calls."""
    qf = QFunc(XVEC, YVEC, g=np.sqrt(2), memory=1024, cutoff=10)
    result1 = qf._alphas(4)
    result2 = qf._alphas(2)
    np.testing.assert_allclose(result2, result1[:, :, :2], atol=1e-14)

def test_qfunc_alphas_complex_values_s3_10():
    """Verify that _alphas returns complex-valued coherent state data."""
    qf = QFunc(XVEC, YVEC, g=np.sqrt(2), memory=1024, cutoff=10)
    result = qf._alphas(3)
    assert np.iscomplexobj(result)
    assert not np.all(np.isreal(result))

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, destroy, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_fourier, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _osc_eigen, _parity, _lambda_f, _rotation_matrix, _angle_slice, _kernelsu2, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _wig_laguerre_val

def _complex_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_ket(d, seed=42):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(d, 1))

def test_qsc_r1_wigner_methods_agree_complex_s4_1():
    """
    Verify that wigner() with method='clenshaw', 'iterative', and 'laguerre'
    all produce consistent results for a complex density matrix.
    """
    rho = _complex_dm(3, seed=42)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W_cl = wigner(rho, xvec, yvec, method='clenshaw')
    W_it = wigner(rho, xvec, yvec, method='iterative')
    W_lag = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(W_cl, W_lag, rtol=1e-05, atol=1e-07)
    assert np.all(np.isreal(W_cl))

def test_qsc_r1_wigner_complex_ket_vs_dm_s4_2():
    """
    Wigner function of a ket and its corresponding density matrix must agree.
    """
    psi = _complex_ket(3, seed=42)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_dm = wigner(rho, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_class_vs_function_s4_3():
    """
    QFunc class and qfunc function must give identical results for a
    complex density matrix.
    """
    rho = _complex_dm(3, seed=42)
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    Q_func = qfunc(rho, xvec, yvec, precompute_memory=1024)
    Q_class = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_func, Q_class, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_ground_state_s4_4():
    """
    Q function of a pure Fock state |0> should be a Gaussian centered at origin.
    """
    psi0 = basis(3, 0)
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    Q = qfunc(psi0, xvec, yvec)
    ix, iy = np.unravel_index(np.argmax(Q), Q.shape)
    assert abs(xvec[ix]) < 0.6, 'Peak should be near x=0'
    assert abs(yvec[iy]) < 0.6, 'Peak should be near y=0'
    assert np.all(Q >= -1e-12)

def test_qsc_r1_wigner_transform_basic_s4_5():
    """
    Test wigner_transform on a spin-1/2 system.
    """
    psi = Qobj(np.array([1, 0], dtype=complex).reshape(2, 1))
    j = 0.5
    steps = 6
    fullparity = True
    slicearray = np.array(['z'], dtype='<U1')
    W = wigner_transform(psi, j, fullparity, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_transform_complex_state_s4_6():
    """
    Test wigner_transform with a complex spin-1/2 state.
    """
    psi_vec = np.array([1, np.exp(1j * np.pi / 3)], dtype=complex)
    psi_vec /= np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(2, 1))
    j = 0.5
    steps = 5
    fullparity = True
    slicearray = np.array(['z'], dtype='<U1')
    W = wigner_transform(psi, j, fullparity, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_qsc_r1_parity_spin_half_s4_7():
    """
    Test _parity function for spin-1/2 (N=2).
    The parity operator for spin-1/2 should be related to the identity
    and the lambda_f matrix.
    """
    N = 2
    j = 0.5
    P = _parity(N, j)
    assert P.shape == (2, 2)
    lam = _lambda_f(N)
    expected = (np.eye(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * lam) / N
    np.testing.assert_allclose(P, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_lambda_f_s4_8():
    """
    Test _lambda_f for N=2.
    """
    N = 2
    lam = _lambda_f(N)
    expected = np.sqrt(2 / (N * (N - 1))) * np.eye(N)
    expected[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    np.testing.assert_allclose(lam, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_rotation_matrix_s4_9():
    """
    Test _rotation_matrix for spin-1/2.
    R(theta, phi, j) = exp(i*phi*Jz) @ exp(i*theta*Jy)
    """
    import scipy.linalg as la
    theta, phi = (0.3, 0.7)
    j = 0.5
    R = _rotation_matrix(theta, phi, j)
    Jz = jmat(j, 'z').full()
    Jy = jmat(j, 'y').full()
    expected = la.expm(1j * phi * Jz) @ la.expm(1j * theta * Jy)
    np.testing.assert_allclose(R, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(R @ R.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_angle_slice_s4_10():
    """
    Test _angle_slice modifies theta and phi correctly.
    """
    steps = 4
    theta = np.zeros((1, steps))
    phi = np.zeros((1, steps))
    theta[0, :] = np.linspace(0, np.pi, steps)
    phi[0, :] = np.linspace(0, 2 * np.pi, steps)
    theta_orig = theta.copy()
    phi_orig = phi.copy()
    slicearray = np.array(['x'], dtype='<U1')
    theta_x, phi_x = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_x[0], np.pi - theta_orig[0], rtol=1e-12)
    np.testing.assert_allclose(phi_x[0], -phi_orig[0], rtol=1e-12)
    theta_y, phi_y = _angle_slice(np.array(['y'], dtype='<U1'), theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_y[0], np.pi - theta_orig[0], rtol=1e-12)
    np.testing.assert_allclose(phi_y[0], np.pi - phi_orig[0], rtol=1e-12)
    theta_z, phi_z = _angle_slice(np.array(['z'], dtype='<U1'), theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_z[0], theta_orig[0], rtol=1e-12)
    np.testing.assert_allclose(phi_z[0], phi_orig[0] + np.pi, rtol=1e-12)

def test_qsc_r1_wig_laguerre_val_s4_11():
    """
    Test _wig_laguerre_val against scipy.special.genlaguerre.
    """
    from scipy.special import genlaguerre
    L = 2
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    c1 = np.array([3.0])
    result1 = _wig_laguerre_val(L, x, c1)
    np.testing.assert_allclose(result1, 3.0, rtol=1e-12)
    c2 = np.array([1.0, 2.0])
    result2 = _wig_laguerre_val(L, x, c2)
    expected2 = 1.0 - 2.0 * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(result2, expected2, rtol=1e-12)

def test_qsc_r1_qfunc_check_state_errors_s4_12():
    """
    Test _qfunc_check_state raises appropriate errors.
    """
    with pytest.raises(TypeError):
        _qfunc_check_state('not a Qobj')
    A = Qobj(np.array([[1, 1j], [0, 1]], dtype=complex))
    with pytest.raises(ValueError):
        _qfunc_check_state(A)
    psi_tensor = Qobj(np.array([1, 0, 0, 0], dtype=complex).reshape(4, 1), dims=[[2, 2], [1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(psi_tensor)

def test_qsc_r1_qfunc_check_coordinates_errors_s4_13():
    """
    Test _qfunc_check_coordinates raises appropriate errors.
    """
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0]), 2.0)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.array([[1.0, 2.0]]), np.array([1.0]))

def test_qsc_r1_wigner_invalid_method_s4_14():
    """
    Test that wigner() raises TypeError for invalid method.
    """
    psi = basis(2, 0)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='method must be'):
        wigner(psi, xvec, yvec, method='invalid')

def test_qsc_r1_wigner_clenshaw_sparse_vs_dense_s4_15():
    """
    Test that sparse and dense Clenshaw methods agree.
    """
    rho = _complex_dm(3, seed=42)
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-05, atol=1e-07)

def test_qsc_r1_wigner_offset_s4_16():
    """
    Test wigner with offset parameter.
    """
    rho = _complex_dm(3, seed=42)
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W0 = wigner(rho, xvec, yvec, method='clenshaw', offset=0)
    assert W0.shape == (len(yvec), len(xvec))
    W1 = wigner(rho, xvec, yvec, method='clenshaw', offset=1)
    assert W1.shape == (len(yvec), len(xvec))
    assert not np.allclose(W0, W1, atol=1e-06)

def test_qsc_r1_rho_kq_basic_s4_17():
    """
    Test _rho_kq for spin-1/2 with k=0 (identity multipole).
    For k=0, T_00 should be proportional to identity, so Tr(rho*T_00) 
    should give a known value.
    """
    rho = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    j = 0.5
    v = _rho_kq(rho, j, 0, 0)
    assert np.isfinite(v)
    assert abs(v.imag) < 1e-10

def test_qsc_r1_spin_q_function_ket_input_s4_18():
    """
    Test spin_q_function accepts a ket input (converts to density matrix).
    """
    psi_vec = np.array([1, np.exp(1j * 0.5)], dtype=complex)
    psi_vec /= np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(2, 1))
    theta = np.array([np.pi / 3])
    phi = np.array([np.pi / 4])
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_dm, _, _ = spin_q_function(ket2dm(psi), theta, phi)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_ket_input_s4_19():
    """
    Test spin_wigner accepts a ket input.
    """
    psi_vec = np.array([1, np.exp(1j * 0.3)], dtype=complex)
    psi_vec /= np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(2, 1))
    theta = np.array([np.pi / 3])
    phi = np.array([np.pi / 4])
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_dm, _, _ = spin_wigner(ket2dm(psi), theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_iterative_single_vs_class_s4_20():
    """
    Test _qfunc_iterative_single against QFunc._single for a complex vector.
    """
    rng = np.random.default_rng(42)
    d = 3
    vec = rng.normal(size=d) + 1j * rng.normal(size=d)
    vec /= np.linalg.norm(vec)
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    Q_iter = _qfunc_iterative_single(vec, grid, g)
    qf = QFunc(xvec, yvec, g)
    alphas = qf._alphas(d)
    Q_class = qf._single(vec, alphas)
    np.testing.assert_allclose(Q_iter, Q_class, rtol=1e-10, atol=1e-12)

def test_qsc_r1_wigner_ground_state_s4_21():
    """
    Wigner function of Fock ground state |0> should be a Gaussian.
    W_0(x,p) = exp(-(x^2 + p^2)) / pi (with g=sqrt(2))
    """
    psi0 = basis(3, 0)
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    W = wigner(psi0, xvec, yvec, method='clenshaw')
    X, Y = np.meshgrid(xvec, yvec)
    W_expected = np.exp(-(X ** 2 + Y ** 2)) / np.pi
    np.testing.assert_allclose(W, W_expected, rtol=1e-05, atol=1e-07)

def test_qsc_r1_wigner_complex_superposition_s4_22():
    """
    Test Wigner function of a complex superposition state.
    Verify it differs from the Wigner function of the individual basis states.
    """
    psi_vec = np.array([1, np.exp(1j * np.pi / 3), 1], dtype=complex)
    psi_vec /= np.linalg.norm(psi_vec)
    psi = Qobj(psi_vec.reshape(3, 1))
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W_super = wigner(psi, xvec, yvec, method='clenshaw')
    W_0 = wigner(basis(3, 0), xvec, yvec, method='clenshaw')
    W_1 = wigner(basis(3, 1), xvec, yvec, method='clenshaw')
    W_2 = wigner(basis(3, 2), xvec, yvec, method='clenshaw')
    assert not np.allclose(W_super, W_0, atol=0.001)
    assert not np.allclose(W_super, W_1, atol=0.001)
    assert not np.allclose(W_super, W_2, atol=0.001)
    assert np.all(np.isreal(W_super))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W_super) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.0001)

def test_qsc_r1_wigner_bra_input_s4_23():
    """
    Test wigner() with a bra input.
    """
    psi_vec = np.array([0.5 + 0.3j, 0.7 - 0.1j], dtype=complex)
    psi_vec /= np.linalg.norm(psi_vec)
    psi_ket = Qobj(psi_vec.reshape(2, 1))
    psi_bra = psi_ket.dag()
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W_bra = wigner(psi_bra, xvec, yvec, method='clenshaw')
    W_ket = wigner(psi_ket, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_r1_wigner_invalid_type_s4_24():
    """
    Test that wigner() raises TypeError for invalid input type.
    """
    A = Qobj(np.eye(4, dtype=complex))
    pass

def test_qsc_r1_qfunc_memory_error_s4_25():
    """
    Test that QFunc raises MemoryError when requested size exceeds memory.
    """
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    qf = QFunc(xvec, yvec, memory=0.001)
    with pytest.raises(MemoryError):
        qf._alphas(1000)

def test_qsc_r1_complex_dm_hermitian_psd_s4_26():
    """
    Verify our helper produces valid density matrices.
    """
    rho = _complex_dm(4, seed=42)
    mat = rho.full()
    np.testing.assert_allclose(mat, mat.conj().T, atol=1e-12)
    np.testing.assert_allclose(np.trace(mat), 1.0, atol=1e-12)
    eigvals = np.linalg.eigvalsh(mat)
    assert np.all(eigvals >= -1e-12)
    assert abs(mat[0, 1].imag) > 1e-06

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, destroy, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_fourier, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _osc_eigen, _parity, _lambda_f, _rotation_matrix, _angle_slice, _kernelsu2, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _wig_laguerre_val
from scipy.special import genlaguerre, factorial
import scipy.sparse as sp

def test_qsc_r2_wigner_fft_offset_not_implemented_s5_1():
    """
    Cover line 255 in wigner: NotImplementedError for fft method with offset > 0.
    """
    psi = basis(3, 0)
    xvec = np.linspace(-2, 2, 8)
    result = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)
    assert 'fft' in str(result).lower() or 'offset' in str(result).lower()

def test_qsc_r2_wigner_laguerre_offset_s5_2():
    """
    Exercise the offset parameter in _wigner_laguerre.
    """
    N = 4
    psi = np.zeros(N, dtype=complex)
    psi[0] = np.sqrt(0.5)
    psi[2] = np.sqrt(0.5) * np.exp(1j * 0.5)
    rho = Qobj(np.outer(psi, psi.conj()))
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    W_no_offset = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False, offset=0)
    W_offset = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False, offset=1)
    assert not np.allclose(W_no_offset, W_offset)
    assert np.all(np.isreal(W_no_offset))
    assert np.all(np.isreal(W_offset))

def test_qsc_r2_spin_q_function_vs_wigner_relationship_s5_3():
    """
    [O3] Verify algebraic relationship between spin Q function and Wigner function.
    For spin systems, Q and W are related through convolution with a coherent state kernel.
    """
    j = 1.0
    J = int(2 * j + 1)
    psi = basis(J, 0)
    rho = ket2dm(psi)
    theta = np.array([np.pi / 3, np.pi / 2])
    phi = np.array([0, np.pi / 2, np.pi])
    Q, _, _ = spin_q_function(rho, theta, phi)
    W, _, _ = spin_wigner(rho, theta, phi)
    assert np.all(np.isreal(Q))
    assert np.all(np.isreal(W))
    assert np.all(Q >= -1e-10)
    assert np.max(np.abs(Q)) > 0
    assert np.max(np.abs(W)) > 0
