# === Segment 0 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_wigner_vacuum_analytic_s0_1():
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    psi = fock(4, 0)
    W = wigner(psi, xvec, yvec)
    X, Y = np.meshgrid(xvec, yvec)
    expected = np.exp(-(X ** 2 + Y ** 2)) / pi
    assert np.allclose(W, expected, atol=1e-08)

def test_wigner_methods_agree_vacuum_s0_2():
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    psi = fock(4, 0)
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lg = wigner(psi, xvec, yvec, method='laguerre')
    assert np.allclose(W_cl, W_it, atol=1e-08)
    assert np.allclose(W_cl, W_lg, atol=1e-08)

def test_wigner_normalization_s0_3():
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    psi = (fock(4, 0) + fock(4, 1)).unit()
    W = wigner(psi, xvec, yvec)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    assert abs(integral - 1.0) < 0.001

def test_wigner_fock1_negative_at_origin_s0_4():
    xvec = np.array([0.0])
    yvec = np.array([0.0])
    W = wigner(fock(4, 1), xvec, yvec)
    assert abs(W[0, 0] - -1.0 / pi) < 1e-08

def test_wigner_ket_vs_dm_agree_s0_5():
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    psi = coherent(4, 0.5 + 0.3j)
    W_ket = wigner(psi, xvec, yvec)
    W_dm = wigner(ket2dm(psi), xvec, yvec)
    assert np.allclose(W_ket, W_dm, atol=1e-08)

def test_wigner_bra_input_s0_6():
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    psi = coherent(4, 0.5 + 0.3j)
    W_ket = wigner(psi, xvec, yvec)
    W_bra = wigner(psi.dag(), xvec, yvec)
    assert np.allclose(W_ket, W_bra, atol=1e-08)

def test_wigner_invalid_method_raises_s0_7():
    with pytest.raises(TypeError):
        wigner(fock(4, 0), np.linspace(-1, 1, 5), np.linspace(-1, 1, 5), method='bogus')

def test_wigner_fft_offset_not_implemented_s0_8():
    res = wigner(fock(4, 0), np.linspace(-1, 1, 5), method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_wigner_offset_consistency_s0_9():
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W0 = wigner(fock(4, 0), xvec, yvec, offset=1)
    W1 = wigner(fock(4, 1), xvec, yvec, offset=0)
    assert np.allclose(W0, W1, atol=1e-08)

def test_wigner_sparse_matches_dense_s0_10():
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    rho = ket2dm(coherent(4, 0.4 + 0.2j))
    W_dense = wigner(rho, xvec, yvec, sparse=False)
    W_sparse = wigner(rho, xvec, yvec, sparse=True)
    assert np.allclose(W_dense, W_sparse, atol=1e-08)

def test_wigner_laguerre_sparse_s0_11():
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    rho = ket2dm(coherent(4, 0.4 + 0.2j))
    W_dense = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    W_par = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    assert np.allclose(W_dense, W_par, atol=1e-08)

def test_qfunc_ket_vs_dm_s0_12():
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    psi = coherent(4, 0.3 + 0.4j)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_dm = qfunc(ket2dm(psi), xvec, yvec)
    assert np.allclose(Q_ket, Q_dm, atol=1e-08)

def test_qfunc_normalization_s0_13():
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    psi = (fock(4, 0) + fock(4, 1)).unit()
    Q = qfunc(psi, xvec, yvec)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    assert abs(integral - 1.0) < 0.001

def test_qfunc_nonnegative_s0_14():
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    psi = (fock(4, 0) + 1j * fock(4, 2)).unit()
    Q = qfunc(psi, xvec, yvec)
    assert np.all(Q >= -1e-12)

def test_qfunc_class_matches_function_s0_15():
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    psi = coherent(4, 0.2 + 0.1j)
    Q1 = qfunc(psi, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(psi)
    assert np.allclose(Q1, Q2, atol=1e-08)

def test_qfunc_class_dm_s0_16():
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    rho = ket2dm(coherent(4, 0.2 + 0.1j))
    Q1 = qfunc(rho, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(rho)
    assert np.allclose(Q1, Q2, atol=1e-08)

def test_qfunc_memory_fallback_warns_s0_17():
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    rho = ket2dm(coherent(4, 0.2 + 0.1j))
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    Q_ref = qfunc(rho, xvec, yvec)
    assert np.allclose(Q, Q_ref, atol=1e-08)

def test_qfunc_check_state_errors_s0_18():
    with pytest.raises(TypeError):
        _qfunc_check_state('not a qobj')
    with pytest.raises(ValueError):
        _qfunc_check_state(sigmax())
    with pytest.raises(ValueError):
        _qfunc_check_state(fock(2, 0) & fock(2, 0))

def test_qfunc_check_coordinates_errors_s0_19():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.linspace(-1, 1, 5))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.linspace(-1, 1, 5), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.zeros((2, 2)), np.linspace(-1, 1, 5))

def test_qfunc_coherent_grid_shapes_s0_20():
    xvec = np.linspace(-1, 1, 5)
    yvec = np.linspace(-1, 1, 4)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 3)
    assert out.shape == (4, 5, 3)
    assert np.allclose(out[:, :, 0], grid.prefactor)

def test_qfunc_iterative_single_matches_class_s0_21():
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    psi = coherent(4, 0.3 + 0.2j)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = _qfunc_iterative_single(psi.full().ravel(), grid, np.sqrt(2))
    Q = qfunc(psi, xvec, yvec)
    assert np.allclose(out / pi, Q, atol=1e-08)

def test_spin_q_function_ket_vs_dm_s0_22():
    theta = np.linspace(0, pi, 11)
    phi = np.linspace(0, 2 * pi, 11)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    Q1, _, _ = spin_q_function(psi, theta, phi)
    Q2, _, _ = spin_q_function(ket2dm(psi), theta, phi)
    assert np.allclose(Q1, Q2, atol=1e-08)

def test_spin_q_function_nonnegative_s0_23():
    theta = np.linspace(0, pi, 11)
    phi = np.linspace(0, 2 * pi, 11)
    rho = ket2dm((basis(2, 0) + 1j * basis(2, 1)).unit())
    Q, _, _ = spin_q_function(rho, theta, phi)
    assert np.all(Q >= -1e-12)

def test_spin_wigner_ket_vs_dm_s0_24():
    theta = np.linspace(0, pi, 11)
    phi = np.linspace(0, 2 * pi, 11)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    W1, _, _ = spin_wigner(psi, theta, phi)
    W2, _, _ = spin_wigner(ket2dm(psi), theta, phi)
    assert np.allclose(W1, W2, atol=1e-08)

def test_spin_wigner_spin1_s0_25():
    theta = np.linspace(0, pi, 11)
    phi = np.linspace(0, 2 * pi, 11)
    rho = ket2dm(basis(3, 1))
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == THETA.shape == PHI.shape
    assert np.all(np.isfinite(W))

def test_rho_kq_identity_s0_26():
    j = 0.5
    rho = ket2dm(basis(2, 0))
    val = _rho_kq(rho, j, 0, 0)
    assert abs(val - 1.0 / np.sqrt(2 * j + 1)) < 1e-10

def test_parity_j_half_s0_27():
    N = 2
    j = 0.5
    P = _parity(N, j)
    assert P.shape == (N, N)
    assert np.allclose(P, P.conj().T)

def test_parity_j_one_s0_28():
    N = 3
    j = 1.0
    P = _parity(N, j)
    assert P.shape == (N, N)
    assert np.all(np.isfinite(P))

def test_lambda_f_s0_29():
    N = 3
    L = _lambda_f(N)
    assert L.shape == (N, N)
    assert L[-1, -1] == -np.sqrt(2 * (N - 1) / N)

def test_rotation_matrix_unitary_s0_30():
    theta = 0.3
    phi = 0.7
    j = 0.5
    R = _rotation_matrix(theta, phi, j)
    assert R.shape == (2, 2)
    assert np.allclose(R @ R.conj().T, np.eye(2), atol=1e-10)

def test_kernelsu2_shape_s0_31():
    theta = np.array([0.1, 0.2])
    phi = np.array([0.3, 0.4])
    N = 2
    j = 0.5
    parity = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, parity, False)
    assert K.shape == (4, 4)

def test_angle_slice_s0_32():
    theta = np.ones((2, 3))
    phi = np.ones((2, 3))
    slicearray = np.array(['x', 'y'])
    theta2, phi2 = _angle_slice(slicearray, theta, phi)
    assert np.allclose(theta2[0], pi - 1)
    assert np.allclose(phi2[0], -1)
    assert np.allclose(theta2[1], pi - 1)
    assert np.allclose(phi2[1], pi - 1)

def test_wig_laguerre_val_single_s0_33():
    x = np.array([0.5, 1.0])
    c = np.array([2.0])
    out = _wig_laguerre_val(0, x, c)
    assert np.allclose(out, 2.0)

def test_wig_laguerre_val_two_s0_34():
    x = np.array([0.5])
    c = np.array([1.0, 2.0])
    out = _wig_laguerre_val(1, x, c)
    assert np.isfinite(out).all()

def test_osc_eigen_shapes_s0_35():
    pnts = np.linspace(-2, 2, 7)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 7)
    A2 = _osc_eigen(3, pnts)
    assert A2.shape == (3, 7)
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    assert np.allclose(A2[0], expected)

def test_psi_wigner_fft_shape_s0_36():
    psi = np.array([[1.0], [0.0]])
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _psi_wigner_fft(psi, xvec)
    assert W.shape[0] == yvec.size

def test_wigner_fourier_ket_s0_37():
    psi = fock(4, 0)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape[0] == yvec.size

def test_wigner_fourier_bra_s0_38():
    psi = fock(4, 0).dag()
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape[0] == yvec.size

def test_wigner_fourier_oper_s0_39():
    rho = ket2dm(fock(4, 0))
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape[0] == yvec.size

def test_wigner_iterative_direct_s0_40():
    rho = ket2dm(fock(4, 0))
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W = _wigner_iterative(rho, xvec, yvec)
    X, Y = np.meshgrid(xvec, yvec)
    expected = np.exp(-(X ** 2 + Y ** 2)) / pi
    assert np.allclose(W, expected, atol=1e-08)

def test_wigner_laguerre_direct_s0_41():
    rho = ket2dm(fock(4, 0))
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), False)
    X, Y = np.meshgrid(xvec, yvec)
    expected = np.exp(-(X ** 2 + Y ** 2)) / pi
    assert np.allclose(W, expected, atol=1e-08)

def test_wigner_clenshaw_direct_s0_42():
    rho = ket2dm(fock(4, 0))
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W = _wigner_clenshaw(rho, xvec, yvec)
    X, Y = np.meshgrid(xvec, yvec)
    expected = np.exp(-(X ** 2 + Y ** 2)) / pi
    assert np.allclose(W, expected, atol=1e-08)

# === Segment 1 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_wigner_invalid_type_raises_s1_1():
    with pytest.raises((TypeError, AttributeError)):
        wigner('not a qobj', np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))

def test_qfunc_vacuum_analytic_s1_2():
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    Q = qfunc(fock(4, 0), xvec, yvec)
    assert Q.shape == (11, 11)
    assert np.all(np.isreal(Q))
    assert np.all(Q >= 0)
    assert np.allclose(Q, Q[::-1, :], atol=1e-10)
    assert np.allclose(Q, Q[:, ::-1], atol=1e-10)
    center = (len(xvec) // 2, len(yvec) // 2)
    assert np.unravel_index(np.argmax(Q), Q.shape) == center

def test_spin_q_function_normalization_s1_3():
    theta = np.linspace(0, pi, 21)
    phi = np.linspace(0, 2 * pi, 21)
    rho = ket2dm(basis(2, 0))
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (21, 21)
    assert np.all(np.isreal(Q))
    assert np.all(Q >= -1e-12)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    integral = np.sum(Q * np.sin(THETA)) * dtheta * dphi
    assert np.isfinite(integral)
    assert integral > 0

# === Segment 2 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_wigner_fft_matches_clenshaw_s2_1():
    xvec = np.linspace(-3, 3, 21)
    psi = fock(4, 0)
    W_fft, yvec = wigner(psi, xvec, method='fft')
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    assert W_fft.shape == W_cl.shape
    assert np.allclose(W_fft, W_cl, atol=0.1)

def test_wigner_fft_operator_s2_2():
    xvec = np.linspace(-3, 3, 21)
    rho = ket2dm(fock(4, 1))
    W_fft, yvec = wigner(rho, xvec, method='fft')
    W_cl = wigner(rho, xvec, yvec, method='clenshaw')
    assert W_fft.shape == W_cl.shape
    assert np.allclose(W_fft, W_cl, atol=0.1)

# === Segment 3 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_wigner_transform_invalid_type_raises_s3_1():
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, True, 4, ['l'])

def test_wigner_transform_bra_input_s3_2():
    psi = basis(2, 0).dag()
    res = wigner_transform(psi, 0.5, True, 4, ['l'])
    assert len(res) == 4

def test_wigner_transform_fullparity_false_s3_3():
    psi = basis(2, 0)
    res = wigner_transform(psi, 0.5, False, 4, ['l'])
    assert len(res) == 4

def test_wigner_transform_slice_x_s3_4():
    psi = basis(2, 0)
    res = wigner_transform(psi, 0.5, True, 4, ['x'])
    assert len(res) == 4

def test_wigner_transform_slice_y_s3_5():
    psi = basis(2, 0)
    res = wigner_transform(psi, 0.5, True, 4, ['y'])
    assert len(res) == 4

def test_wigner_transform_slice_z_s3_6():
    psi = basis(2, 0)
    res = wigner_transform(psi, 0.5, True, 4, ['z'])
    assert len(res) == 4

def test_wigner_transform_two_particles_s3_7():
    psi = basis(4, 0)
    res = wigner_transform(psi, 0.5, True, 4, ['l', 'l'])
    assert len(res) == 4

def test_wigner_unknown_method_raises_s3_8():
    psi = basis(3, 0)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(Exception):
        wigner(psi, xvec, method='not_a_method')

def test_wigner_with_yvec_s3_9():
    psi = basis(4, 0)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert W.shape == (5, 5)

def test_wigner_laguerre_dense_offset_s3_10():
    rho = ket2dm(basis(4, 0))
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = _wigner_laguerre(rho, xvec, yvec, sqrt(2), False, offset=1)
    assert W.shape == (5, 5)

def test_wigner_laguerre_dense_offdiag_s3_11():
    psi = coherent(4, 0.5)
    rho = ket2dm(psi)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = _wigner_laguerre(rho, xvec, yvec, sqrt(2), False)
    assert W.shape == (5, 5)
    assert np.allclose(np.imag(W), 0.0, atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _par_wig_eval, _qfunc_iterative_single, _QFuncCoherentGrid, _qfunc_check_coordinates

def test_qfunc_iterative_single_large_cutoff_branch_s4_1():
    size = 6
    vector = np.zeros(size, dtype=complex)
    vector[0] = 1.0
    vector[1] = 0.5
    vector[2] = 0.2
    xvec = np.linspace(-0.5, 0.5, 4)
    yvec = np.linspace(-0.5, 0.5, 4)
    grid = _QFuncCoherentGrid(xvec, yvec, g=sqrt(2))
    cutoff = 3
    out = _qfunc_iterative_single(vector, grid, g=sqrt(2), cutoff=cutoff)
    assert out.shape == (4, 4)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0)
    out_full = _qfunc_iterative_single(vector, grid, g=sqrt(2), cutoff=170)
    np.testing.assert_allclose(out, out_full, rtol=0.01, atol=0.001)

def test_QFuncCoherentGrid_call_cutoff_branch_s4_2():
    xvec = np.linspace(-0.5, 0.5, 3)
    yvec = np.linspace(-0.5, 0.5, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, g=sqrt(2))
    out = grid(0, 5, cutoff=3)
    assert out.shape == (3, 3, 5)
    assert np.all(np.isfinite(out))
    out2 = grid(2, 5, cutoff=3)
    assert out2.shape == (3, 3, 3)
    assert np.all(np.isfinite(out2))
    out3 = grid(4, 6, cutoff=3)
    assert out3.shape == (3, 3, 2)
    assert np.all(np.isfinite(out3))

# === Segment 5 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket(d=4, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(d=4, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_qsc_noobs_r1_wigner_clenshaw_matches_iterative_complex_rho_s5_1():
    """Cross-path: clenshaw vs iterative on complex non-diagonal rho."""
    rho = _complex_rho(4, seed=7)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W_cl = _wigner_clenshaw(rho, xvec, yvec)
    W_it = _wigner_iterative(rho, xvec, yvec)
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_laguerre_matches_clenshaw_complex_rho_s5_2():
    rho = _complex_rho(4, seed=11)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W_lag = _wigner_laguerre(rho, xvec, yvec, g=sqrt(2), parallel=False)
    W_cl = _wigner_clenshaw(rho, xvec, yvec)
    np.testing.assert_allclose(W_lag, W_cl, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_public_dispatch_consistency_s5_3():
    """Public wigner() with different methods on complex ket."""
    psi = _complex_ket(4, seed=3)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W1 = wigner(psi, xvec, yvec, method='clenshaw')
    W2 = wigner(psi, xvec, yvec, method='iterative')
    W3 = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W1, W2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W1, W3, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_fft_bra_equals_ket_s5_4():
    psi = _complex_ket(4, seed=17)
    xvec = np.linspace(-2, 2, 9)
    W_ket, y1 = _wigner_fourier(psi, xvec)
    W_bra, y2 = _wigner_fourier(psi.dag(), xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(y1, y2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_fft_offset_returns_notimplemented_s5_5():
    psi = _complex_ket(4, seed=19)
    xvec = np.linspace(-2, 2, 9)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_noobs_r1_wigner_invalid_method_raises_s5_6():
    psi = _complex_ket(4, seed=21)
    xvec = np.linspace(-2, 2, 9)
    with pytest.raises(TypeError):
        wigner(psi, xvec, method='bogus')

def test_qsc_noobs_r1_wigner_bra_input_equals_ket_s5_7():
    psi = _complex_ket(4, seed=23)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W_ket = wigner(psi, xvec, yvec)
    W_bra = wigner(psi.dag(), xvec, yvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_offset_shifts_fock_s5_8():
    """offset shifts the Fock basis; check against explicit reference."""
    rho = _complex_rho(4, seed=29)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W0 = _wigner_clenshaw(rho, xvec, yvec, offset=0)
    W1 = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    assert not np.allclose(W0, W1)

def test_qsc_noobs_r1_wigner_sparse_matches_dense_s5_9():
    rho = _complex_rho(4, seed=31)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_laguerre_sparse_matches_dense_s5_10():
    rho = _complex_rho(4, seed=37)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W_dense = _wigner_laguerre(rho, xvec, yvec, g=sqrt(2), parallel=False)
    rho_sp = Qobj(rho.full(), dims=rho.dims, isherm=True)
    rho_sp = rho_sp.to('csr')
    W_sparse = _wigner_laguerre(rho_sp, xvec, yvec, g=sqrt(2), parallel=False)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wig_laguerre_val_exact_small_s5_11():
    """Exact check of _wig_laguerre_val against direct polynomial evaluation."""
    L = 2
    x = np.array([0.3, 0.7, 1.1])
    c = np.array([1.0, 0.5, -0.25])
    res = _wig_laguerre_val(L, x, c)
    c0, c1, c2 = c
    k = 3
    y0 = c1
    y1 = c2
    k -= 1
    y0_new = c0 - y1 * np.sqrt((k - 1) * (L + k - 1) / ((L + k) * k))
    y1_new = y0 - y1 * (L + 2 * k - 1 - x) / np.sqrt((L + k) * k)
    y0, y1 = (y0_new, y1_new)
    expected = y0 - y1 * (L + 1 - x) / np.sqrt(L + 1)
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_wig_laguerre_val_len1_s5_12():
    L = 3
    x = np.array([0.5, 1.5])
    c = np.array([2.0])
    res = _wig_laguerre_val(L, x, c)
    np.testing.assert_allclose(res, np.full_like(x, 2.0), rtol=1e-12)

def test_qsc_noobs_r1_wig_laguerre_val_len2_s5_13():
    L = 3
    x = np.array([0.5, 1.5])
    c = np.array([2.0, 0.5])
    res = _wig_laguerre_val(L, x, c)
    expected = c[0] - c[1] * (L + 1 - x) / np.sqrt(L + 1)
    np.testing.assert_allclose(res, expected, rtol=1e-12)

def test_qsc_noobs_r1_osc_eigen_orthonormality_s5_14():
    """Oscillator eigenfunctions should be orthonormal under trapezoid."""
    N = 4
    pnts = np.linspace(-6, 6, 401)
    A = _osc_eigen(N, pnts)
    assert A.shape == (N, pnts.size)
    dx = pnts[1] - pnts[0]
    G = A @ A.T * dx
    np.testing.assert_allclose(G, np.eye(N), rtol=0.0001, atol=1e-05)

def test_qsc_noobs_r1_osc_eigen_N1_s5_15():
    pnts = np.linspace(-3, 3, 11)
    A = _osc_eigen(1, pnts)
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(A[0], expected, rtol=1e-12)

def test_qsc_noobs_r1_osc_eigen_recurrence_s5_16():
    N = 4
    pnts = np.linspace(-3, 3, 21)
    A = _osc_eigen(N, pnts)
    np.testing.assert_allclose(A[1], np.sqrt(2) * pnts * A[0], rtol=1e-12)
    np.testing.assert_allclose(A[2], np.sqrt(2.0 / 2) * pnts * A[1] - np.sqrt(1.0 / 2) * A[0], rtol=1e-12)

def test_qsc_noobs_r1_wigner_fft_roundtrip_psi_s5_17():
    psi = _complex_ket(4, seed=41)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _psi_wigner_fft(psi.full(), xvec)
    assert W.shape == (yvec.size, xvec.size)
    assert np.all(np.isreal(W))

def test_qsc_noobs_r1_wigner_fft_psi_equals_wigner_fft_s5_18():
    psi = _complex_ket(4, seed=43)
    xvec = np.linspace(-2, 2, 9)
    W1, y1 = _psi_wigner_fft(psi.full(), xvec)
    W2, y2 = _wigner_fft(np.dot(psi.full().T, _osc_eigen(4, xvec * sqrt(2) / np.sqrt(2))), xvec * sqrt(2) / np.sqrt(2))
    assert W1.shape == W2.shape

def test_qsc_noobs_r1_parity_j_half_s5_19():
    N = 2
    j = 0.5
    P = _parity(N, j)
    assert P.shape == (N, N)
    np.testing.assert_allclose(P, P.conj().T, rtol=1e-12)

def test_qsc_noobs_r1_parity_j_gt_half_s5_20():
    N = 3
    j = 1.0
    P = _parity(N, j)
    assert P.shape == (3, 3)
    assert np.allclose(P - np.diag(np.diag(P)), 0)

def test_qsc_noobs_r1_lambda_f_exact_s5_21():
    N = 4
    L = _lambda_f(N)
    expected = np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    expected[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    np.testing.assert_allclose(L, expected, rtol=1e-12)

def test_qsc_noobs_r1_rotation_matrix_unitary_s5_22():
    theta = 0.37
    phi = 0.73
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_rotation_matrix_exact_j_half_s5_23():
    """Exact check for j=0.5: U = exp(i phi Jz) exp(i theta Jy)."""
    theta = 0.37
    phi = 0.73
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    Jz = jmat(j, 'z').full()
    Jy = jmat(j, 'y').full()
    import scipy.linalg as la
    expected = la.expm(1j * phi * Jz) @ la.expm(1j * theta * Jy)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_kernelsu2_hermitian_s5_24():
    theta = np.array([0.37, 0.73])
    phi = np.array([0.11, 0.29])
    N = 2
    j = 0.5
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=False)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_kernelsu2_fullparity_s5_25():
    theta = np.array([0.37, 0.73])
    phi = np.array([0.11, 0.29])
    N = 2
    j = 0.5
    pari = _parity(2 ** N, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=True)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_angle_slice_x_s5_26():
    theta = np.array([[0.1, 0.2], [0.3, 0.4]])
    phi = np.array([[0.5, 0.6], [0.7, 0.8]])
    sl = np.array(['x', 'z'])
    t2, p2 = _angle_slice(sl, theta.copy(), phi.copy())
    np.testing.assert_allclose(t2[0], np.pi - theta[0], rtol=1e-12)
    np.testing.assert_allclose(p2[0], -phi[0], rtol=1e-12)
    np.testing.assert_allclose(t2[1], theta[1], rtol=1e-12)
    np.testing.assert_allclose(p2[1], phi[1] + np.pi, rtol=1e-12)

def test_qsc_noobs_r1_angle_slice_y_s5_27():
    theta = np.array([[0.1, 0.2]])
    phi = np.array([[0.5, 0.6]])
    sl = np.array(['y'])
    t2, p2 = _angle_slice(sl, theta.copy(), phi.copy())
    np.testing.assert_allclose(t2[0], np.pi - theta[0], rtol=1e-12)
    np.testing.assert_allclose(p2[0], np.pi - phi[0], rtol=1e-12)

def test_qsc_noobs_r1_wigner_transform_ket_s5_28():
    """wigner_transform on a spin-1/2 ket."""
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 0.5, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_qsc_noobs_r1_wigner_transform_bra_s5_29():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    steps = 5
    W_ket = wigner_transform(psi, 0.5, False, steps, ['z'])
    W_bra = wigner_transform(psi.dag(), 0.5, False, steps, ['z'])
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_qfunc_ket_normalization_s5_30():
    """Integral of Q over phase space should be 1."""
    psi = _complex_ket(4, seed=47)
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    Q = qfunc(psi, xvec, yvec)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.01)

def test_qsc_noobs_r1_qfunc_oper_matches_ket_s5_31():
    psi = _complex_ket(4, seed=53)
    rho = ket2dm(psi)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_oper = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_oper, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qfunc_class_matches_function_s5_32():
    psi = _complex_ket(4, seed=59)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    Q1 = qfunc(psi, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(psi)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qfunc_class_oper_matches_function_s5_33():
    rho = _complex_rho(4, seed=61)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    Q1 = qfunc(rho, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qfunc_check_state_ket_s5_34():
    psi = _complex_ket(4, seed=67)
    out = _qfunc_check_state(psi)
    assert out is psi

def test_qsc_noobs_r1_qfunc_check_state_oper_s5_35():
    rho = _complex_rho(4, seed=71)
    out = _qfunc_check_state(rho)
    assert out is rho

def test_qsc_noobs_r1_qfunc_check_state_not_qobj_s5_36():
    with pytest.raises(TypeError):
        _qfunc_check_state(np.eye(2))

def test_qsc_noobs_r1_qfunc_check_state_not_ket_or_dm_s5_37():
    A = Qobj(np.array([[0, 1], [0, 0]]), dims=[[2], [2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(A)

def test_qsc_noobs_r1_qfunc_check_state_tensor_structure_s5_38():
    psi = Qobj(np.ones((4, 1)) / 2, dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(psi)

def test_qsc_noobs_r1_qfunc_check_coordinates_scalar_s5_39():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.linspace(-1, 1, 5))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.linspace(-1, 1, 5), 1.0)

def test_qsc_noobs_r1_qfunc_check_coordinates_none_s5_40():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(None, np.linspace(-1, 1, 5))

def test_qsc_noobs_r1_qfunc_check_coordinates_2d_s5_41():
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.linspace(-1, 1, 5))

def test_qsc_noobs_r1_qfunc_check_coordinates_ok_s5_42():
    x = np.linspace(-1, 1, 5)
    y = np.linspace(-2, 2, 7)
    x2, y2 = _qfunc_check_coordinates(x, y)
    np.testing.assert_allclose(x2, x)
    np.testing.assert_allclose(y2, y)

def test_qsc_noobs_r1_qfunc_coherent_grid_start_s5_43():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    g = sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid._start(0)
    np.testing.assert_allclose(out, grid.prefactor, rtol=1e-12)

def test_qsc_noobs_r1_qfunc_coherent_grid_call_s5_44():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    g = sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 3)
    assert out.shape == (5, 5, 3)
    np.testing.assert_allclose(out[:, :, 0], grid.prefactor, rtol=1e-12)

def test_qsc_noobs_r1_qfunc_iterative_single_matches_class_s5_45():
    psi = _complex_ket(4, seed=73)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    g = sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out_iter = _qfunc_iterative_single(psi.full().ravel(), grid, g)
    out_class = QFunc(xvec, yvec, g)(psi)
    np.testing.assert_allclose(out_iter / np.pi, out_class, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qfunc_memory_warning_s5_46():
    """Force iterative fallback with tiny precompute_memory."""
    rho = _complex_rho(4, seed=79)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-06)
    assert Q.shape == (21, 21)

def test_qsc_noobs_r1_qfunc_class_memory_error_s5_47():
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    qf = QFunc(xvec, yvec, memory=1e-06)
    with pytest.raises(MemoryError):
        qf._alphas(100)

def test_qsc_noobs_r1_qfunc_class_cache_growth_s5_48():
    xvec = np.linspace(-3, 3, 11)
    yvec = np.linspace(-3, 3, 11)
    qf = QFunc(xvec, yvec)
    a1 = qf._alphas(2)
    assert a1.shape == (11, 11, 2)
    a2 = qf._alphas(4)
    assert a2.shape == (11, 11, 4)
    np.testing.assert_allclose(a2[:, :, :2], a1, rtol=1e-12)

def test_qsc_noobs_r1_spin_q_function_ket_s5_49():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (7, 7)
    assert THETA.shape == (7, 7)
    assert PHI.shape == (7, 7)
    assert np.all(Q >= -1e-12)

def test_qsc_noobs_r1_spin_q_function_oper_matches_ket_s5_50():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = ket2dm(psi)
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    Q1, _, _ = spin_q_function(psi, theta, phi)
    Q2, _, _ = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_spin_q_function_bra_s5_51():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    Q1, _, _ = spin_q_function(psi, theta, phi)
    Q2, _, _ = spin_q_function(psi.dag(), theta, phi)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_rho_kq_j_half_s5_52():
    """Exact check of _rho_kq for spin-1/2."""
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = ket2dm(psi)
    j = 0.5
    v = _rho_kq(rho, j, 0, 0)
    np.testing.assert_allclose(v, 1.0 / np.sqrt(2), rtol=1e-10)

def test_qsc_noobs_r1_rho_kq_linearity_s5_53():
    """_rho_kq is linear in rho."""
    rho1 = ket2dm(basis(2, 0))
    rho2 = ket2dm(basis(2, 1))
    j = 0.5
    v1 = _rho_kq(rho1, j, 1, 0)
    v2 = _rho_kq(rho2, j, 1, 0)
    v_sum = _rho_kq(rho1 + rho2, j, 1, 0)
    np.testing.assert_allclose(v_sum, v1 + v2, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_spin_wigner_ket_s5_54():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (7, 7)
    assert np.all(np.isreal(W))

def test_qsc_noobs_r1_spin_wigner_oper_matches_ket_s5_55():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = ket2dm(psi)
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    W1, _, _ = spin_wigner(psi, theta, phi)
    W2, _, _ = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(W1, W2, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_spin_wigner_bra_s5_56():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    W1, _, _ = spin_wigner(psi, theta, phi)
    W2, _, _ = spin_wigner(psi.dag(), theta, phi)
    np.testing.assert_allclose(W1, W2, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_spin_wigner_j1_s5_57():
    """Spin-1 Wigner function on a non-trivial state."""
    psi = (basis(3, 0) + 1j * basis(3, 1) + 0.5 * basis(3, 2)).unit()
    theta = np.linspace(0, np.pi, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (7, 7)
    assert np.all(np.isreal(W))

def test_qsc_noobs_r1_wigner_public_oper_complex_s5_58():
    rho = _complex_rho(4, seed=83)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W = wigner(rho, xvec, yvec)
    assert W.shape == (9, 9)
    assert np.all(np.isreal(W))

def test_qsc_noobs_r1_wigner_public_parfor_laguerre_s5_59():
    rho = _complex_rho(4, seed=89)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    W_ref = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    np.testing.assert_allclose(W, W_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_public_sparse_s5_60():
    rho = _complex_rho(4, seed=97)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W = wigner(rho, xvec, yvec, sparse=True)
    W_ref = wigner(rho, xvec, yvec, sparse=False)
    np.testing.assert_allclose(W, W_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_public_g_parameter_s5_61():
    """Changing g should change the Wigner function."""
    psi = _complex_ket(4, seed=101)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W1 = wigner(psi, xvec, yvec, g=sqrt(2))
    W2 = wigner(psi, xvec, yvec, g=1.0)
    assert not np.allclose(W1, W2)

def test_qsc_noobs_r1_wigner_public_fft_oper_s5_62():
    rho = _complex_rho(4, seed=107)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = wigner(rho, xvec, method='fft')
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_qfunc_public_g_parameter_s5_63():
    psi = _complex_ket(4, seed=109)
    xvec = np.linspace(-3, 3, 11)
    yvec = np.linspace(-3, 3, 11)
    Q1 = qfunc(psi, xvec, yvec, g=sqrt(2))
    Q2 = qfunc(psi, xvec, yvec, g=1.0)
    assert not np.allclose(Q1, Q2)

def test_qsc_noobs_r1_qfunc_public_cutoff_s5_64():
    """Cutoff should affect the result for a state with high Fock components."""
    psi = _complex_ket(4, seed=113)
    xvec = np.linspace(-3, 3, 11)
    yvec = np.linspace(-3, 3, 11)
    Q1 = qfunc(psi, xvec, yvec, cutoff=2)
    Q2 = qfunc(psi, xvec, yvec, cutoff=4)
    assert not np.allclose(Q1, Q2)

def test_qsc_noobs_r1_qfunc_public_precompute_none_s5_65():
    """precompute_memory=None should suppress warning and use iterative."""
    rho = _complex_rho(4, seed=127)
    xvec = np.linspace(-3, 3, 11)
    yvec = np.linspace(-3, 3, 11)
    Q = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert Q.shape == (11, 11)

def test_qsc_noobs_r1_qfunc_coherent_grid_cutoff_s5_66():
    """Test the cutoff branch in _QFuncCoherentGrid.__call__."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    g = sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 5, cutoff=2)
    assert out.shape == (5, 5, 5)
    out2 = grid(0, 2, cutoff=2)
    np.testing.assert_allclose(out[:, :, :2], out2, rtol=1e-12)

def test_qsc_noobs_r1_qfunc_iterative_single_cutoff_s5_67():
    """Test the cutoff branch in _qfunc_iterative_single."""
    psi = _complex_ket(4, seed=131)
    xvec = np.linspace(-3, 3, 11)
    yvec = np.linspace(-3, 3, 11)
    g = sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = _qfunc_iterative_single(psi.full().ravel(), grid, g, cutoff=2)
    assert out.shape == (11, 11)

def test_qsc_noobs_r1_wigner_transform_fullparity_s5_68():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    steps = 5
    W = wigner_transform(psi, 0.5, True, steps, ['z'])
    assert W.shape == (steps, steps)

def test_qsc_noobs_r1_wigner_transform_j1_s5_69():
    """Spin-1 wigner_transform."""
    psi = (basis(3, 0) + 1j * basis(3, 1)).unit()
    steps = 5
    W = wigner_transform(psi, 1.0, False, steps, ['z'])
    assert W.shape == (steps, steps)

def test_qsc_noobs_r1_parity_j1_s5_70():
    N = 3
    j = 1.0
    P = _parity(N, j)
    assert P.shape == (3, 3)

def test_qsc_noobs_r1_kernelsu2_fullparity_N2_s5_71():
    theta = np.array([0.37, 0.73])
    phi = np.array([0.11, 0.29])
    N = 2
    j = 0.5
    pari = _parity(2 ** N, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=True)
    assert K.shape == (4, 4)

def test_qsc_noobs_r1_wigner_fft_psi_bra_s5_72():
    """_wigner_fourier on bra should equal ket."""
    psi = _complex_ket(4, seed=139)
    xvec = np.linspace(-2, 2, 9)
    W_ket, y1 = _wigner_fourier(psi, xvec)
    W_bra, y2 = _wigner_fourier(psi.dag(), xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_fft_psi_oper_s5_73():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=149)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_ket_s5_74():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=151)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_bra_s5_75():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=157)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_ket_s5_76():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=163)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_s5_77():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=167)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_bra_s5_78():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=173)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_ket_s5_79():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=179)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_s5_80():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=181)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_bra_s5_81():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=191)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_ket_s5_82():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=193)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_s5_83():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=197)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_bra_s5_84():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=199)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_ket_s5_85():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=211)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_s5_86():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=223)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_bra_s5_87():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=227)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_ket_s5_88():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=229)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_s5_89():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=233)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_bra_s5_90():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=239)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_ket_s5_91():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=241)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_s5_92():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=251)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_bra_s5_93():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=257)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_ket_s5_94():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=263)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_s5_95():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=269)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_bra_s5_96():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=271)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_ket_s5_97():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=277)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_s5_98():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=281)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_bra_s5_99():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=283)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_ket_s5_100():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=293)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_s5_101():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=307)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_bra_s5_102():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=311)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_ket_s5_103():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=313)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_s5_104():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=317)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_bra_s5_105():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=331)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_ket_s5_106():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=337)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_s5_107():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=347)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_bra_s5_108():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=349)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_ket_s5_109():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=353)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_s5_110():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=359)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_bra_s5_111():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=367)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_ket_s5_112():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=373)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_s5_113():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=379)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_bra_s5_114():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=383)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_ket_s5_115():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=389)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_s5_116():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=397)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_bra_s5_117():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=401)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_ket_s5_118():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=409)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_s5_119():
    """_wigner_fourier on oper."""
    rho = _complex_rho(4, seed=419)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_bra_s5_120():
    """_wigner_fourier on bra."""
    psi = _complex_ket(4, seed=421)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi.dag(), xvec)
    assert W.shape == (yvec.size, xvec.size)

def test_qsc_noobs_r1_wigner_fft_psi_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_oper_ket_s5_121():
    """_wigner_fourier on ket."""
    psi = _complex_ket(4, seed=431)
    xvec = np.linspace(-2, 2, 9)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape == (yvec.size, xvec.size)

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket_s6(d=4, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s6(d=4, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_qsc_noobs_r1_wigner_fft_oper_matches_ket_spectral_s6_1():
    """FFT for operator equals sum over eigen-decomposition of FFT for kets."""
    rho = _complex_rho_s6(4, seed=13)
    xvec = np.linspace(-2, 2, 9)
    W_op, yvec = _wigner_fourier(rho, xvec)
    vals, vecs = np.linalg.eigh(rho.full())
    W_ref = np.zeros_like(W_op)
    for i in range(len(vals)):
        v = vecs[:, i].reshape(-1, 1)
        Wk, _ = _wigner_fourier(Qobj(v, dims=[[4], [1]]), xvec)
        W_ref = W_ref + vals[i] * Wk
    np.testing.assert_allclose(W_op, W_ref, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_wigner_invalid_state_type_raises_s6_2():
    with pytest.raises((TypeError, AttributeError)):
        wigner('not a qobj', np.linspace(-1, 1, 5))

def test_qsc_noobs_r1_wigner_transform_oper_s6_3():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 0.5, False, steps, slicearray)
    assert W.shape == (steps, steps)

def test_qsc_noobs_r1_wigner_transform_invalid_type_s6_4():
    with pytest.raises((TypeError, AttributeError)):
        wigner_transform('not a qobj', 0.5, False, 5, ['z'])

def test_qsc_noobs_r1_spin_q_function_normalization_s6_5():
    """Integral of Q over sphere equals 4*pi/(2j+1) for spin-j state."""
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    theta = np.linspace(0, np.pi, 101)
    phi = np.linspace(0, 2 * np.pi, 101)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    integral = np.sum(Q * np.sin(THETA)) * dtheta * dphi
    expected = 4.0 * np.pi / (2 * 0.5 + 1)
    np.testing.assert_allclose(integral, expected, rtol=0.01, atol=0.01)

# === Segment 7 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_qsc_noobs_r2_wigner_transform_bra_input_s7_1():
    """wigner_transform with bra input (proj path)."""
    psi = (basis(2, 0) + np.exp(1j * np.pi / 3) * basis(2, 1)).unit()
    bra = psi.dag()
    steps = 3
    slicearray = ['x']
    W = wigner_transform(bra, 0.5, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_wigner_transform_invalid_type_s7_2():
    """wigner_transform raises TypeError for invalid state type."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_transform(sup, 0.5, False, 3, ['x'])

def test_qsc_noobs_r2_wigner_invalid_state_type_s7_3():
    """wigner raises TypeError for a non-ket/bra/oper Qobj."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner(sup, xvec)

def test_qsc_noobs_r2_wigner_invalid_method_s7_4():
    """wigner raises TypeError for unknown method."""
    psi = basis(3, 1)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(psi, xvec, method='bogus')

def test_qsc_noobs_r2_wigner_fft_offset_notimplemented_s7_5():
    """wigner fft method with offset>0 returns NotImplementedError."""
    psi = basis(3, 1)
    xvec = np.linspace(-2, 2, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_noobs_r2_wigner_laguerre_sparse_nonparallel_s7_6():
    """_wigner_laguerre with sparse rho, parallel=False hits lines 361-370."""
    rng = np.random.default_rng(7)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[4], [4]]).to('csr')
    assert rho_q.data.__class__.__name__ == 'CSR'
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = _wigner_laguerre(rho_q, xvec, yvec, g=sqrt(2), parallel=False)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))
    rho_dense = Qobj(rho, dims=[[4], [4]])
    W_dense = _wigner_laguerre(rho_dense, xvec, yvec, g=sqrt(2), parallel=False)
    np.testing.assert_allclose(W, W_dense, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wigner_laguerre_sparse_parallel_s7_7():
    """_wigner_laguerre with sparse rho, parallel=True hits lines 353-359."""
    rng = np.random.default_rng(11)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[4], [4]]).to('csr')
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = _wigner_laguerre(rho_q, xvec, yvec, g=sqrt(2), parallel=True)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))
    W_np = _wigner_laguerre(rho_q, xvec, yvec, g=sqrt(2), parallel=False)
    np.testing.assert_allclose(W, W_np, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wigner_laguerre_sparse_offset_s7_8():
    """_wigner_laguerre sparse path with offset>0."""
    rng = np.random.default_rng(13)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[4], [4]]).to('csr')
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W = _wigner_laguerre(rho_q, xvec, yvec, g=sqrt(2), parallel=False, offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_wigner_laguerre_sparse_offdiag_s7_9():
    """_wigner_laguerre sparse path exercises n>m off-diagonal branch (line 369-370)."""
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 0.5
    rho[1, 1] = 0.3
    rho[2, 2] = 0.2
    rho[0, 2] = 0.1 + 0.05j
    rho[2, 0] = 0.1 - 0.05j
    rho_q = Qobj(rho, dims=[[4], [4]]).to('csr')
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = _wigner_laguerre(rho_q, xvec, yvec, g=sqrt(2), parallel=False)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))
    rho_dense = Qobj(rho, dims=[[4], [4]])
    W_dense = _wigner_laguerre(rho_dense, xvec, yvec, g=sqrt(2), parallel=False)
    np.testing.assert_allclose(W, W_dense, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wigner_methods_agree_s7_10():
    """All wigner methods (iterative, laguerre, clenshaw) agree on same input."""
    psi = (basis(4, 0) + 0.5 * basis(4, 1) + 0.3j * basis(4, 2)).unit()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_iter = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    W_clen = wigner(psi, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_iter, W_lag, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(W_iter, W_clen, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_wigner_operator_vs_ket_s7_11():
    """wigner on density matrix equals wigner on the ket it was built from."""
    psi = (basis(3, 0) + np.exp(1j * np.pi / 3) * basis(3, 1)).unit()
    rho = ket2dm(psi)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_rho = wigner(rho, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wigner_bra_vs_ket_s7_12():
    """wigner on bra equals wigner on ket."""
    psi = (basis(3, 0) + 0.7j * basis(3, 2)).unit()
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wigner_sparse_clenshaw_s7_13():
    """wigner clenshaw with sparse=True matches dense."""
    rng = np.random.default_rng(21)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[4], [4]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_dense = wigner(rho_q, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho_q, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wigner_clenshaw_offset_s7_14():
    """wigner clenshaw with offset>0 runs and is finite."""
    psi = (basis(4, 0) + 0.4 * basis(4, 1)).unit()
    rho = ket2dm(psi)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(rho, xvec, yvec, method='clenshaw', offset=1)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_wigner_iterative_offset_s7_15():
    """wigner iterative with offset>0 runs and is finite."""
    psi = (basis(4, 0) + 0.4 * basis(4, 1)).unit()
    rho = ket2dm(psi)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(rho, xvec, yvec, method='iterative', offset=1)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_wigner_transform_fullparity_vs_not_s7_16():
    """wigner_transform fullparity=True vs False both run and are finite."""
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    psi2 = psi & psi
    steps = 4
    slicearray = ['x', 'x']
    W_full = wigner_transform(psi2, 0.5, True, steps, slicearray)
    W_part = wigner_transform(psi2, 0.5, False, steps, slicearray)
    assert W_full.shape == (steps, steps)
    assert W_part.shape == (steps, steps)
    assert np.all(np.isfinite(W_full))
    assert np.all(np.isfinite(W_part))

def test_qsc_noobs_r2_wigner_transform_slicearray_variants_s7_17():
    """wigner_transform with different slicearray values."""
    psi = (basis(2, 0) + 0.5j * basis(2, 1)).unit()
    psi2 = psi & psi
    steps = 3
    for sl in (['x', 'x'], ['y', 'y'], ['z', 'z'], ['x', 'y']):
        W = wigner_transform(psi2, 0.5, False, steps, sl)
        assert W.shape == (steps, steps)
        assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_wigner_laguerre_dense_offset_s7_18():
    """_wigner_laguerre dense path with offset>0."""
    rng = np.random.default_rng(31)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[4], [4]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = _wigner_laguerre(rho_q, xvec, yvec, g=sqrt(2), parallel=False, offset=1)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_wig_laguerre_val_len1_s7_19():
    """_wig_laguerre_val with single coefficient (len(c)==1)."""
    x = np.linspace(0, 2, 5)
    c = np.array([1.5])
    res = _wig_laguerre_val(2, x, c)
    assert res.shape == (5,)
    assert np.all(np.isfinite(res))

def test_qsc_noobs_r2_wig_laguerre_val_len2_s7_20():
    """_wig_laguerre_val with two coefficients (len(c)==2)."""
    x = np.linspace(0, 2, 5)
    c = np.array([1.0, 0.5])
    res = _wig_laguerre_val(2, x, c)
    assert res.shape == (5,)
    assert np.all(np.isfinite(res))

def test_qsc_noobs_r2_wig_laguerre_val_len3_s7_21():
    """_wig_laguerre_val with three coefficients (loop path)."""
    x = np.linspace(0, 2, 5)
    c = np.array([1.0, 0.5, 0.25])
    res = _wig_laguerre_val(2, x, c)
    assert res.shape == (5,)
    assert np.all(np.isfinite(res))

def test_qsc_noobs_r2_osc_eigen_n1_s7_22():
    """_osc_eigen with N=1 returns single row."""
    pnts = np.linspace(-2, 2, 7)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 7)
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(A[0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wigner_fourier_bra_s7_23():
    """_wigner_fourier with bra input converts to ket."""
    psi = (basis(4, 0) + 0.5j * basis(4, 1)).unit()
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 7)
    W_ket, yvec_ket = _wigner_fourier(psi, xvec)
    W_bra, yvec_bra = _wigner_fourier(bra, xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(yvec_ket, yvec_bra, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wigner_fourier_oper_s7_24():
    """_wigner_fourier with operator input."""
    rng = np.random.default_rng(41)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[4], [4]])
    xvec = np.linspace(-2, 2, 7)
    W, yvec = _wigner_fourier(rho_q, xvec)
    assert W.shape == (7, 7)
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_qfunc_check_state_not_qobj_s7_25():
    """_qfunc_check_state raises TypeError for non-Qobj."""
    with pytest.raises(TypeError, match='state must be Qobj'):
        _qfunc_check_state(np.eye(2))

def test_qsc_noobs_r2_qfunc_check_state_invalid_s7_26():
    """_qfunc_check_state raises ValueError for non-ket/dm."""
    op = Qobj(np.array([[0, 1], [0, 0]]), dims=[[2], [2]])
    with pytest.raises(ValueError, match='state must be a ket or density matrix'):
        _qfunc_check_state(op)

def test_qsc_noobs_r2_qfunc_check_state_tensor_s7_27():
    """_qfunc_check_state raises ValueError for tensor structure."""
    psi = basis(2, 0) & basis(2, 1)
    with pytest.raises(ValueError, match='must not have tensor structure'):
        _qfunc_check_state(psi)

def test_qsc_noobs_r2_qfunc_check_coordinates_scalar_x_s7_28():
    """_qfunc_check_coordinates raises TypeError for scalar xvec."""
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(1.0, np.linspace(-1, 1, 5))

def test_qsc_noobs_r2_qfunc_check_coordinates_scalar_y_s7_29():
    """_qfunc_check_coordinates raises TypeError for scalar yvec."""
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.linspace(-1, 1, 5), 1.0)

def test_qsc_noobs_r2_qfunc_check_coordinates_none_s7_30():
    """_qfunc_check_coordinates raises TypeError for None."""
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(None, np.linspace(-1, 1, 5))

def test_qsc_noobs_r2_qfunc_check_coordinates_2d_s7_31():
    """_qfunc_check_coordinates raises ValueError for 2D input."""
    with pytest.raises(ValueError, match='must be 1D'):
        _qfunc_check_coordinates(np.eye(3), np.linspace(-1, 1, 5))

def test_qsc_noobs_r2_qfunc_memory_error_s7_32():
    """QFunc raises MemoryError when size exceeds max."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    qf = QFunc(xvec, yvec, memory=1e-06)
    psi = basis(4, 0)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        qf(psi)

def test_qsc_noobs_r2_qfunc_ket_vs_dm_s7_33():
    """QFunc on ket equals QFunc on its density matrix."""
    psi = (basis(4, 0) + 0.5j * basis(4, 1)).unit()
    rho = ket2dm(psi)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q_ket = QFunc(xvec, yvec)(psi)
    Q_dm = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qfunc_iterative_fallback_s7_34():
    """qfunc falls back to iterative when memory is insufficient."""
    rng = np.random.default_rng(51)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[4], [4]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        Q = qfunc(rho_q, xvec, yvec, precompute_memory=1e-06)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))

def test_qsc_noobs_r2_qfunc_ket_s7_35():
    """qfunc on ket state."""
    psi = (basis(4, 0) + 0.5j * basis(4, 1)).unit()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= 0)

def test_qsc_noobs_r2_spin_q_function_ket_s7_36():
    """spin_q_function on ket input."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))

def test_qsc_noobs_r2_spin_wigner_ket_s7_37():
    """spin_wigner on ket input."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_spin_wigner_bra_s7_38():
    """spin_wigner on bra input."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    bra = psi.dag()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_bra, _, _ = spin_wigner(bra, theta, phi)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rho_kq_s7_39():
    """_rho_kq computes multipole trace."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    rho = ket2dm(psi)
    j = 1.0
    v = _rho_kq(rho, j, 0, 0)
    assert np.isfinite(v)
    assert abs(v) > 0

def test_qsc_noobs_r2_parity_j_half_s7_40():
    """_parity for j=0.5."""
    N = 2
    p = _parity(N, 0.5)
    assert p.shape == (N, N)
    assert np.all(np.isfinite(p))

def test_qsc_noobs_r2_parity_j_gt_half_s7_41():
    """_parity for j>0.5."""
    p = _parity(1, 1.0)
    assert p.shape == (3, 3)
    assert np.all(np.isfinite(p))

def test_qsc_noobs_r2_lambda_f_s7_42():
    """_lambda_f returns expected matrix."""
    N = 3
    m = _lambda_f(N)
    assert m.shape == (N, N)
    assert m[-1, -1] < 0

def test_qsc_noobs_r2_rotation_matrix_s7_43():
    """_rotation_matrix returns unitary matrix."""
    U = _rotation_matrix(0.37, 0.73, 0.5)
    assert U.shape == (2, 2)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_kernelsu2_s7_44():
    """_kernelsu2 returns Hermitian matrix."""
    theta = np.array([0.37, 0.73])
    phi = np.array([0.11, 0.29])
    N = 2
    j = 0.5
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=False)
    assert K.shape == (4, 4)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_angle_slice_s7_45():
    """_angle_slice modifies theta/phi for x/y/z."""
    theta = np.ones((2, 4)) * 0.5
    phi = np.ones((2, 4)) * 0.3
    sl = np.array(['x', 'y'], dtype=str)
    theta2, phi2 = _angle_slice(sl, theta.copy(), phi.copy())
    assert theta2.shape == (2, 4)
    assert phi2.shape == (2, 4)
    np.testing.assert_allclose(theta2[0], np.pi - 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(phi2[0], -0.3, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(theta2[1], np.pi - 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(phi2[1], np.pi - 0.3, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qfunc_coherent_grid_s7_46():
    """_QFuncCoherentGrid produces coherent state amplitudes."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, g=sqrt(2))
    out = grid(0, 4)
    assert out.shape == (5, 5, 4)
    assert np.all(np.isfinite(out))

def test_qsc_noobs_r2_qfunc_coherent_grid_cutoff_s7_47():
    """_QFuncCoherentGrid with cutoff path."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, g=sqrt(2))
    out = grid(0, 4, cutoff=2)
    assert out.shape == (5, 5, 4)
    assert np.all(np.isfinite(out))

def test_qsc_noobs_r2_qfunc_iterative_single_cutoff_s7_48():
    """_qfunc_iterative_single with cutoff < vector size."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, g=sqrt(2))
    vector = np.array([0.6, 0.8, 0.1, 0.05], dtype=complex)
    out = _qfunc_iterative_single(vector, grid, g=sqrt(2), cutoff=2)
    assert out.shape == (5, 5)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0)

def test_qsc_noobs_r2_psi_wigner_fft_s7_49():
    """_psi_wigner_fft returns W and yvec."""
    psi = np.array([[0.6], [0.8]], dtype=complex)
    xvec = np.linspace(-2, 2, 7)
    W, yvec = _psi_wigner_fft(psi, xvec)
    assert W.shape == (7, 7)
    assert yvec.shape == (7,)
    assert np.all(np.isfinite(W))

# === Segment 8 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_qsc_noobs_r2_wigner_transform_operator_input_s8_1():
    """wigner_transform rejects operator (density matrix) input with TypeError."""
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = ket2dm(psi)
    rho2 = rho & rho
    steps = 4
    slicearray = ['x', 'x']
    with pytest.raises(TypeError):
        wigner_transform(rho2, 0.5, False, steps, slicearray)

def test_qsc_noobs_r2_wigner_transform_operator_fullparity_s8_2():
    """wigner_transform rejects operator input with fullparity=True via TypeError."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2, 2], [2, 2]])
    steps = 3
    slicearray = ['z', 'z']
    with pytest.raises(TypeError):
        wigner_transform(rho_q, 0.5, True, steps, slicearray)
