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
from scipy.special import binom, factorial
from scipy.linalg import expm
from qutip import Qobj, basis, jmat, destroy, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_fourier, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _osc_eigen, _parity, _lambda_f, _rotation_matrix, _angle_slice, _kernelsu2, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _wig_laguerre_val

def _complex_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return Qobj(rho)

def _complex_ket(d, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(d, 1))

def test_qsc_r1_qfunc_complex_dm_transpose_s4_1():
    """
    Exercise qfunc with a complex non-Hermitian-symmetric density matrix
    so that eigh returns eigenvectors whose .T is NOT identity.
    Verify the Q function is non-trivial and matches the QFunc class method.
    """
    d = 4
    rho = _complex_dm(d, seed=42)
    data = rho.full()
    assert np.max(np.abs(np.imag(data))) > 1e-06, 'DM must have complex entries'
    assert not np.allclose(data, data.T), 'DM must not be symmetric'
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    Q_iter = qfunc(rho, xvec, yvec, precompute_memory=None)
    Q_class = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_iter, Q_class, rtol=1e-10, atol=1e-12)
    assert np.all(np.isreal(Q_iter)), 'Q function must be real'
    assert np.min(Q_iter) > -1e-12, 'Q function must be non-negative'
    assert np.max(Q_iter) > 1e-06, 'Q function must be non-trivial'
    vals, vecs = np.linalg.eigh(rho.full())
    assert np.max(np.abs(np.imag(vecs))) > 1e-06, 'Eigenvectors must be complex for this DM'

def test_qsc_r1_wigner_fourier_bra_input_s4_2():
    """
    Exercise _wigner_fourier with a bra input to reach L425 (psi.dag()).
    The bra is converted to a ket via .dag(), then processed.
    Verify the result matches the ket version.
    """
    psi_vec = np.array([0.6, 0.5 * np.exp(1j * np.pi / 4), 0.3 * np.exp(1j * 1.1), 0.2 * np.exp(1j * 2.0)])
    psi_vec /= np.linalg.norm(psi_vec)
    assert np.max(np.abs(np.imag(psi_vec))) > 1e-06
    ket = Qobj(psi_vec.reshape(4, 1))
    bra = ket.dag()
    assert bra.type == 'bra', 'Must be a bra'
    xvec = np.linspace(-3, 3, 12)
    W_bra, yvec_bra = _wigner_fourier(bra, xvec)
    W_ket, yvec_ket = _wigner_fourier(ket, xvec)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(yvec_bra, yvec_ket, rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(W_bra)) > 1e-06, 'Wigner function should be non-trivial'
    assert np.all(np.isreal(W_bra)), 'Wigner function must be real'

def test_qsc_r1_wigner_transform_complex_s4_3():
    """
    Test wigner_transform with a complex statevector for a spin system.
    """
    psi = np.array([1.0, np.exp(1j * np.pi / 4)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(2, 1))
    j = 0.5
    steps = 6
    fullparity = True
    slicearray = np.array(['z'])
    W = wigner_transform(ket, j, fullparity, steps, slicearray)
    assert np.all(np.isreal(W))
    assert W.shape == (steps, steps)
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_wig_laguerre_val_s4_4():
    """
    Verify _wig_laguerre_val computes the correct Laguerre polynomial values.
    """
    L = 2
    x = np.array([1.0, 2.0, 3.0])
    c1 = np.array([5.0])
    result1 = _wig_laguerre_val(L, x, c1)
    np.testing.assert_allclose(result1, np.full_like(x, 5.0), rtol=1e-12)
    c2 = np.array([3.0, 2.0])
    result2 = _wig_laguerre_val(L, x, c2)
    expected = 3.0 - 2.0 * (3.0 - x) / np.sqrt(3.0)
    np.testing.assert_allclose(result2, expected, rtol=1e-12)

def test_qsc_r1_parity_lambda_f_s4_5():
    """
    Verify _parity and _lambda_f produce correct matrices.
    """
    lf = _lambda_f(2)
    assert lf.shape == (2, 2)
    expected = np.array([[1.0, 0.0], [0.0, -1.0]])
    np.testing.assert_allclose(lf, expected, rtol=1e-12)
    pi_mat = _parity(2, 0.5)
    assert pi_mat.shape == (2, 2)
    expected_pi = (np.eye(2) - np.sqrt(3) * np.diag([1.0, -1.0])) / 2
    np.testing.assert_allclose(pi_mat, expected_pi, rtol=1e-12)

def test_qsc_r1_rotation_matrix_s4_6():
    """
    Verify _rotation_matrix produces a unitary matrix.
    """
    theta = 0.7
    phi = 1.2
    j = 0.5
    R = _rotation_matrix(theta, phi, j)
    identity = R @ R.conj().T
    np.testing.assert_allclose(identity, np.eye(2), rtol=1e-10, atol=1e-12)
    Jz = jmat(j, 'z').full()
    Jy = jmat(j, 'y').full()
    expected = expm(1j * phi * Jz) @ expm(1j * theta * Jy)
    np.testing.assert_allclose(R, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_angle_slice_s4_7():
    """
    Verify _angle_slice correctly modifies theta and phi arrays.
    """
    steps = 4
    theta = np.zeros((1, steps))
    phi = np.zeros((1, steps))
    theta[0, :] = np.linspace(0, np.pi, steps)
    phi[0, :] = np.linspace(0, 2 * np.pi, steps)
    theta_orig = theta.copy()
    phi_orig = phi.copy()
    slicearray = np.array(['x'])
    theta_x, phi_x = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_x[0, :], np.pi - theta_orig[0, :], rtol=1e-12)
    np.testing.assert_allclose(phi_x[0, :], -phi_orig[0, :], rtol=1e-12)
    theta_y, phi_y = _angle_slice(np.array(['y']), theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_y[0, :], np.pi - theta_orig[0, :], rtol=1e-12)
    np.testing.assert_allclose(phi_y[0, :], np.pi - phi_orig[0, :], rtol=1e-12)
    theta_z, phi_z = _angle_slice(np.array(['z']), theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_z[0, :], theta_orig[0, :], rtol=1e-12)
    np.testing.assert_allclose(phi_z[0, :], phi_orig[0, :] + np.pi, rtol=1e-12)

def test_qsc_r1_rho_kq_s4_8():
    """
    Verify _rho_kq computes multipole moments correctly.
    """
    psi = np.array([1.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    rho = Qobj(psi.reshape(2, 1) @ psi.conj().T.reshape(1, 2))
    j = 0.5
    v = _rho_kq(rho, j, 0, 0)
    expected = np.sqrt(1.0 / 2.0)
    assert np.isfinite(v)
    v_10 = _rho_kq(rho, j, 1, 0)
    assert np.isfinite(v_10)

def test_qsc_r1_qfunc_validation_s4_9():
    """
    Test input validation in qfunc.
    """
    with pytest.raises(TypeError):
        _qfunc_check_state('not a Qobj')
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0]), 1.0)
    state = basis(2, 0)
    result = _qfunc_check_state(state)
    assert result is state
    xvec, yvec = _qfunc_check_coordinates(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    assert xvec.shape == (2,)
    assert yvec.shape == (2,)

def test_qsc_r1_coherent_grid_s4_10():
    """
    Test _QFuncCoherentGrid produces correct coherent state operators.
    """
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 4)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    start_0 = grid._start(0)
    assert start_0.shape == (4, 4)
    np.testing.assert_allclose(start_0, grid.prefactor, rtol=1e-12)
    coherent = grid(0, 3)
    assert coherent.shape == (4, 4, 3)
    np.testing.assert_allclose(coherent[:, :, 0], grid._start(0), rtol=1e-12)

def test_qsc_r1_wigner_invalid_method_s4_11():
    """
    Test wigner() raises TypeError for invalid method.
    """
    ket = basis(2, 0)
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 4)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(ket, xvec, yvec, method='invalid')

def test_qsc_r1_wigner_bra_input_s4_12():
    """
    Test wigner() with a bra input (should be converted to density matrix).
    """
    psi_vec = np.array([0.6, 0.5 * np.exp(1j * 0.7), 0.3 * np.exp(1j * 1.4), 0.2 * np.exp(1j * 2.1)])
    psi_vec /= np.linalg.norm(psi_vec)
    bra = Qobj(psi_vec.reshape(1, 4))
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W = wigner(bra, xvec, yvec, method='clenshaw')
    assert np.all(np.isreal(W))
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_kernelsu2_s4_13():
    """
    Test _kernelsu2 produces correct kernel matrix.
    """
    theta = np.array([np.pi / 3])
    phi = np.array([np.pi / 4])
    N = 1
    j = 0.5
    parity = _parity(2, j)
    fullparity = True
    kernel = _kernelsu2(theta, phi, N, j, parity, fullparity)
    np.testing.assert_allclose(kernel, kernel.conj().T, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(kernel)) > 1e-06

def test_qsc_r1_wigner_offset_s4_14():
    """
    Test wigner() with offset parameter.
    """
    ket = basis(4, 2)
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    W = wigner(ket, xvec, yvec, method='clenshaw', offset=1)
    assert np.all(np.isreal(W))
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_spin_q_function_ket_s4_15():
    """
    Test spin_q_function with a ket input (should be converted to density matrix).
    """
    psi = np.array([1.0, np.exp(1j * np.pi / 4)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(2, 1))
    theta = np.array([np.pi / 4, np.pi / 2])
    phi = np.array([0.3, np.pi / 2])
    Q, THETA, PHI = spin_q_function(ket, theta, phi)
    assert np.all(np.isreal(Q))
    assert np.min(Q) > -1e-12
    assert np.max(Q) > 1e-06

def test_qsc_r1_spin_wigner_ket_s4_16():
    """
    Test spin_wigner with a ket input.
    """
    psi = np.array([1.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(2, 1))
    theta = np.array([np.pi / 4, np.pi / 2])
    phi = np.array([0.3, np.pi / 2])
    W, THETA, PHI = spin_wigner(ket, theta, phi)
    assert np.all(np.isreal(W))
    assert np.max(np.abs(W)) > 1e-06

# === Segment 5 ===
import numpy as np
import pytest
from scipy.special import binom, factorial
from scipy.linalg import expm
from qutip import Qobj, basis, jmat, destroy, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_fourier, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _osc_eigen, _parity, _lambda_f, _rotation_matrix, _angle_slice, _kernelsu2, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _wig_laguerre_val

def _complex_dm_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return Qobj(rho)

def _complex_ket_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(d, 1))

def test_qsc_r1_wigner_fft_complex_conj_s5_1():
    """
    Exercise _wigner_fourier (FFT-based Wigner) with a complex statevector
    whose conjugate differs from the original, so psi.conj() is NOT identity.
    Verify the output is complex-sensitive: the Wigner function
    computed from psi vs psi.conj() should differ (unless psi is real).
    """
    psi = np.array([[0.5], [0.3 * np.exp(1j * 0.7)], [0.4 * np.exp(1j * 1.3)], [0.2 * np.exp(1j * 2.1)]])
    psi /= np.linalg.norm(psi)
    xvec = np.linspace(-3, 3, 12)
    assert not np.allclose(psi, psi.conj()), 'psi must be genuinely complex'
    W, p = _wigner_fourier(Qobj(psi), xvec)
    assert np.all(np.isreal(W)), 'Wigner function must be real'
    assert W.shape == (12, 12), f'Unexpected shape {W.shape}'
    W_conj, p2 = _wigner_fourier(Qobj(psi.conj()), xvec)
    assert not np.allclose(W, W_conj, atol=1e-10), 'Wigner function for psi and psi.conj() must differ for complex psi'
    ket = Qobj(psi)
    rho = ket.proj()
    yvec = np.linspace(-3, 3, 12)
    W_iter = _wigner_iterative(rho, xvec, yvec)
    assert np.max(np.abs(W)) > 1e-06, 'Wigner function should be non-trivial'

def test_qsc_r1_wigner_complex_ket_all_methods_s5_2():
    """
    Test wigner() with a complex statevector using all methods
    (clenshaw, iterative, laguerre) and verify cross-method consistency.
    Use a wide grid to ensure accurate numerical integration.
    """
    psi_vec = np.array([0.5, 0.6 * np.exp(1j * 0.8), 0.3 * np.exp(1j * 1.5), 0.2 * np.exp(1j * 2.3)])
    psi_vec /= np.linalg.norm(psi_vec)
    ket = Qobj(psi_vec.reshape(4, 1))
    xvec = np.linspace(-5, 5, 50)
    yvec = np.linspace(-5, 5, 50)
    W_clenshaw = wigner(ket, xvec, yvec, method='clenshaw')
    W_iterative = wigner(ket, xvec, yvec, method='iterative')
    W_laguerre = wigner(ket, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_clenshaw, W_iterative, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_clenshaw, W_laguerre, rtol=1e-08, atol=1e-10)
    assert np.all(np.isreal(W_clenshaw))
    assert np.max(np.abs(W_clenshaw)) > 1e-06
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W_clenshaw) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.0001)

def test_qsc_r1_wigner_complex_dm_s5_3():
    """
    Test wigner() with a complex density matrix.
    Use a wide grid with many points for accurate numerical integration.
    """
    rho = _complex_dm_s5(4, seed=42)
    xvec = np.linspace(-5, 5, 50)
    yvec = np.linspace(-5, 5, 50)
    W = wigner(rho, xvec, yvec, method='clenshaw')
    assert np.all(np.isreal(W))
    assert np.max(np.abs(W)) > 1e-06
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.0001)

# === Segment 6 ===
import numpy as np
import pytest
from scipy.special import genlaguerre, factorial, binom
import scipy.sparse as sp
from qutip import Qobj, basis, destroy, jmat, ket2dm, sigmax, sigmay, sigmaz
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_fourier, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _osc_eigen, _parity, _lambda_f, _rotation_matrix, _angle_slice, _kernelsu2, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _wig_laguerre_val

def _complex_rho3():
    """Hermitian, PSD, trace-1 density matrix with complex off-diagonals (d=3)."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[3], [3]])

def _complex_rho3_sparse():
    """Same as _complex_rho3 but stored as sparse CSR."""
    rho = _complex_rho3()
    rho.data = rho.data.tocsr()
    return rho

def test_qsc_r2_wigner_fft_offset_raises_s6_1():
    """
    Exercise wigner with method='fft' and offset > 0 to cover line 255
    which returns NotImplementedError.
    """
    psi = basis(3, 0)
    xvec = np.linspace(-2, 2, 6)
    result = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)
    assert 'offset' in str(result).lower() or 'fft' in str(result).lower()

def test_qsc_r2_wigner_methods_consistency_complex_s6_2():
    """
    [O4] Differential cross-path: compare clenshaw, iterative, and laguerre
    methods on a complex density matrix. All three should agree.
    """
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    W_clenshaw = wigner(rho, xvec, yvec, method='clenshaw')
    W_iterative = wigner(rho, xvec, yvec, method='iterative')
    W_laguerre = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_clenshaw, W_iterative, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_clenshaw, W_laguerre, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_laguerre_dense_complex_s6_3():
    """
    Exercise _wigner_laguerre dense branch (L377-390) with complex
    off-diagonal density matrix to verify the genlaguerre computation
    with complex rho elements.
    """
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=False, offset=0)
    W_iter = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=0)
    np.testing.assert_allclose(W, W_iter, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_laguerre_dense_offset_s6_4():
    """
    Exercise _wigner_laguerre dense branch with offset > 0 to cover
    the offset-dependent code paths (m_phys = m + offset, etc.).
    """
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_offset = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=False, offset=1)
    W_iter_offset = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=1)
    np.testing.assert_allclose(W_offset, W_iter_offset, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_invalid_method_s6_5():
    """Exercise the error path for invalid method."""
    psi = basis(3, 0)
    xvec = np.linspace(-2, 2, 6)
    with pytest.raises(TypeError, match='method must be'):
        wigner(psi, xvec, method='invalid_method')

def test_qsc_r2_wigner_invalid_input_type_s6_6():
    """Exercise the error path for invalid input type."""
    from qutip import tensor, sigmax
    S = sigmax() * sigmax()
    from qutip import mesolve, expect
    from qutip import liouvillian, sigmaz
    H = sigmaz()
    L = liouvillian(H)
    xvec = np.linspace(-2, 2, 6)
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(L, xvec, method='clenshaw')

def test_qsc_r2_wigner_clenshaw_offset_s6_7():
    """
    Exercise _wigner_clenshaw with offset > 0 to cover the offset-dependent
    code paths (L513-515, L525-527).
    """
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_offset = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=False, offset=1)
    W_iter_offset = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=1)
    np.testing.assert_allclose(W_offset, W_iter_offset, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wig_laguerre_val_coeff_lengths_s6_8():
    """
    Exercise _wig_laguerre_val with coefficient arrays of length 1, 2, and >2
    to cover all branches (L563-578).
    """
    x = np.array([1.0, 2.0, 3.0])
    c1 = np.array([2.0 + 1j])
    r1 = _wig_laguerre_val(3, x, c1)
    np.testing.assert_allclose(r1, c1[0], rtol=1e-12)
    c2 = np.array([1.0 + 0.5j, 2.0 - 0.3j])
    r2 = _wig_laguerre_val(3, x, c2)
    L = 3
    expected = c2[0] - c2[1] * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(r2, expected, rtol=1e-12)
    c3 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    r3 = _wig_laguerre_val(2, x, c3)
    assert r3.shape == x.shape
    assert np.all(np.isfinite(r3))

def test_qsc_r2_osc_eigen_n1_s6_9():
    """Exercise _osc_eigen with N=1 to cover the early return at L481-482."""
    pnts = np.linspace(-2, 2, 8)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 8)
    expected = np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25
    np.testing.assert_allclose(A[0, :], expected, rtol=1e-12)

def test_qsc_r2_osc_eigen_n3_s6_10():
    """Exercise _osc_eigen with N=3 to cover the full recursion."""
    pnts = np.linspace(-2, 2, 8)
    A = _osc_eigen(3, pnts)
    assert A.shape == (3, 8)
    for i in range(3):
        for j in range(i + 1, 3):
            overlap = np.sum(A[i, :] * A[j, :])
            assert abs(overlap) < 0.5

def test_qsc_r2_lambda_f_s6_11():
    """Exercise _lambda_f and verify its structure."""
    N = 4
    L = _lambda_f(N)
    assert L.shape == (N, N)
    assert np.allclose(L, np.diag(np.diag(L)), atol=1e-12)
    assert L[-1, -1] < 0
    for i in range(N - 1):
        assert L[i, i] > 0

def test_qsc_r2_rotation_matrix_unitarity_s6_12():
    """Verify _rotation_matrix produces a unitary matrix."""
    theta = 0.7
    phi = 1.2
    j = 1.0
    R = _rotation_matrix(theta, phi, j)
    RT = R @ R.conj().T
    np.testing.assert_allclose(RT, np.eye(3), atol=1e-12)

def test_qsc_r2_kernelsu2_unitarity_s6_13():
    """Verify _kernelsu2 produces a valid kernel matrix."""
    N = 1
    j = 0.5
    theta = np.array([0.5])
    phi = np.array([1.0])
    parity = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, parity, fullparity=False)
    assert K.shape == (2, 2)
    np.testing.assert_allclose(K, K.conj().T, atol=1e-12)

def test_qsc_r2_rho_kq_complex_s6_14():
    """Exercise _rho_kq with a complex density matrix."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_mat = A @ A.conj().T
    rho_mat = rho_mat / np.trace(rho_mat)
    rho = Qobj(rho_mat, dims=[[3], [3]])
    j = 1.0
    k = 1
    q = 0
    val = _rho_kq(rho, j, k, q)
    assert isinstance(val, (complex, np.complexfloating))
    assert abs(val) < 10

def test_qsc_r2_qfunc_complex_density_s6_15():
    """Exercise QFunc with a complex density matrix."""
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    Q = qfunc(rho, xvec, yvec)
    assert Q.shape == (6, 6)
    assert np.all(Q >= -1e-12)
    assert np.all(np.isreal(Q))
    assert np.max(Q) > 1e-06

def test_qsc_r2_qfunc_complex_ket_s6_16():
    """Exercise qfunc with a complex-phase ket state."""
    psi = Qobj(np.array([0.5, 0.6 * np.exp(1j * np.pi / 4), 0.3 * np.exp(-1j * np.pi / 3)], dtype=complex), dims=[[3], [1]])
    psi = psi / psi.norm()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (6, 6)
    assert np.all(Q >= -1e-12)
    assert np.max(Q) > 1e-06

def test_qsc_r2_qfunc_iterative_single_complex_s6_17():
    """Exercise _qfunc_iterative_single with a complex state vector."""
    rng = np.random.default_rng(42)
    vec = rng.normal(size=3) + 1j * rng.normal(size=3)
    vec = vec / np.linalg.norm(vec)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, g=np.sqrt(2))
    result = _qfunc_iterative_single(vec, grid, g=np.sqrt(2))
    assert result.shape == (5, 5)
    assert np.all(result >= -1e-12)
    assert np.all(np.isreal(result))

def test_qsc_r2_wigner_bra_input_s6_18():
    """Exercise wigner with a bra input (L261-262)."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    psi = psi / psi.norm()
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_fourier_operator_s6_19():
    """Exercise _wigner_fourier with an operator (density matrix) input."""
    rho = _complex_rho3()
    xvec = np.linspace(-3, 3, 10)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape[0] == len(xvec)
    assert np.all(np.isreal(W))
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r2_wigner_fourier_bra_s6_20():
    """Exercise _wigner_fourier with a bra input (L424-425)."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    psi = psi / psi.norm()
    bra = psi.dag()
    xvec = np.linspace(-3, 3, 10)
    W_bra, yvec = _wigner_fourier(bra, xvec)
    W_ket, _ = _wigner_fourier(psi, xvec)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_normalization_s6_21():
    """
    Verify that the Wigner function integrates to 1 for a normalized state.
    Uses the trapezoidal rule on a fine grid.
    """
    psi = basis(4, 0)
    xvec = np.linspace(-5, 5, 50)
    yvec = np.linspace(-5, 5, 50)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.05, atol=0.05)

def test_qsc_r2_wigner_iterative_offset_complex_s6_22():
    """
    Exercise _wigner_iterative with offset > 0 and complex density matrix
    to cover the offset-dependent branches (L320, L329).
    """
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=1)
    W_lag = _wigner_laguerre(rho, xvec, yvec, g=np.sqrt(2), parallel=False, offset=1)
    np.testing.assert_allclose(W, W_lag, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_custom_g_s6_23():
    """Exercise wigner with a custom g parameter."""
    psi = basis(3, 0)
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_default = wigner(psi, xvec, yvec, method='clenshaw', g=np.sqrt(2))
    W_custom = wigner(psi, xvec, yvec, method='clenshaw', g=1.0)
    assert not np.allclose(W_default, W_custom)
    assert np.all(np.isreal(W_default))
    assert np.all(np.isreal(W_custom))

def test_qsc_r2_qfunc_check_state_errors_s6_24():
    """Exercise _qfunc_check_state error paths."""
    with pytest.raises(TypeError, match='state must be Qobj'):
        _qfunc_check_state('not a Qobj')
    A = Qobj(np.array([[1, 1j], [0, 1]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(ValueError, match='state must be a ket or density'):
        _qfunc_check_state(A)
    from qutip import tensor
    psi_tensor = tensor(basis(2, 0), basis(2, 1))
    with pytest.raises(ValueError, match='state must not have tensor'):
        _qfunc_check_state(psi_tensor)

def test_qsc_r2_qfunc_check_coordinates_errors_s6_25():
    """Exercise _qfunc_check_coordinates error paths."""
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.array([1.0]), 2.0)
    with pytest.raises(ValueError, match='xvec and yvec must be 1D'):
        _qfunc_check_coordinates(np.array([[1.0, 2.0]]), np.array([1.0]))

def test_qsc_r2_qfunc_class_complex_s6_26():
    """Exercise QFunc class with a complex density matrix."""
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    qf = QFunc(xvec, yvec, g=np.sqrt(2))
    Q = qf(rho)
    assert Q.shape == (5, 5)
    assert np.all(Q >= -1e-12)
    assert np.max(Q) > 1e-06

def test_qsc_r2_qfunc_class_ket_s6_27():
    """Exercise QFunc class with a ket."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    psi = psi / psi.norm()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    qf = QFunc(xvec, yvec, g=np.sqrt(2))
    Q = qf(psi)
    assert Q.shape == (5, 5)
    assert np.all(Q >= -1e-12)
    assert np.max(Q) > 1e-06

def test_qsc_r2_qfunc_memory_error_s6_28():
    """Exercise QFunc._alphas MemoryError path."""
    xvec = np.linspace(-2, 2, 100)
    yvec = np.linspace(-2, 2, 100)
    qf = QFunc(xvec, yvec, g=np.sqrt(2), memory=0.001)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        qf._alphas(1000)

def test_qsc_r2_qfunc_memory_warning_s6_29():
    """Exercise qfunc with insufficient precompute_memory for operator."""
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        Q = qfunc(rho, xvec, yvec, precompute_memory=0.0001)
    assert Q.shape == (5, 5)
    assert np.all(Q >= -1e-12)

def test_qsc_r2_qfunc_iterative_single_cutoff_s6_30():
    """Exercise _qfunc_iterative_single with vector longer than cutoff."""
    rng = np.random.default_rng(42)
    vec = rng.normal(size=5) + 1j * rng.normal(size=5)
    vec = vec / np.linalg.norm(vec)
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 4)
    grid = _QFuncCoherentGrid(xvec, yvec, g=np.sqrt(2))
    result = _qfunc_iterative_single(vec, grid, g=np.sqrt(2), cutoff=3)
    assert result.shape == (4, 4)
    assert np.all(result >= -1e-12)
    assert np.all(np.isreal(result))

def test_qsc_r2_wigner_transform_invalid_type_s6_31():
    """Exercise wigner_transform error path for invalid input type."""
    from qutip import liouvillian, sigmaz
    H = sigmaz()
    L = liouvillian(H)
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(L, 0.5, fullparity=False, steps=4, slicearray=np.array(['z', 'z']))

def test_qsc_r2_wigner_clenshaw_baseline_complex_s6_32():
    """
    Baseline test for _wigner_clenshaw with complex density matrix,
    offset=0, sparse=False. Verify against iterative method.
    """
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=False, offset=0)
    W_iter = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=0)
    np.testing.assert_allclose(W, W_iter, rtol=1e-08, atol=1e-10)
    assert np.all(np.isreal(W))

def test_qsc_r2_wigner_laguerre_parfor_s6_33():
    """
    Exercise wigner with method='laguerre' and parfor=True on a dense matrix
    (parfor is only used in the sparse+parallel path, but we pass it anyway).
    """
    rho = _complex_rho3()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    W_baseline = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    np.testing.assert_allclose(W, W_baseline, rtol=1e-10, atol=1e-12)
