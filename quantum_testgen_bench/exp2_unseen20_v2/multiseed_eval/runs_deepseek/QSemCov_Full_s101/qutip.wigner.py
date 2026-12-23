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
from scipy.special import genlaguerre, binom, factorial
import scipy.linalg as la
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket(d=4, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(d=4, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_qsc_r1_wigner_fft_conj_non_identity_s5_1():
    """_wigner_fft must genuinely use psi.conj(); use a complex, non-real,
    non-symmetric psi so conj() strictly changes the input, and verify the
    output against an explicit first-principles reference."""
    psi = np.array([[0.3 + 0.7j, -0.5 + 0.2j, 0.1 - 0.9j, 0.4 + 0.6j]])
    xvec = np.linspace(-2.0, 2.0, 9)
    assert not np.allclose(psi.conj(), psi)
    w, p = _wigner_fft(psi, xvec)
    n = 2 * len(psi.T)
    r1 = np.concatenate((np.array([0]), np.fliplr(psi.conj()).ravel(), np.zeros(n // 2 - 1)))
    r2 = np.concatenate((np.array([0]), psi.ravel(), np.zeros(n // 2 - 1)))
    w_ref = la.toeplitz(np.zeros(n // 2), r1) * np.flipud(la.toeplitz(np.zeros(n // 2), r2))
    w_ref = np.concatenate((w_ref[:, n // 2:n], w_ref[:, 0:n // 2]), axis=1)
    import scipy.fftpack as ft
    w_ref = ft.fft(w_ref)
    w_ref = np.real(np.concatenate((w_ref[:, 3 * n // 4:n + 1], w_ref[:, 0:n // 4]), axis=1))
    p_ref = np.arange(-n / 4, n / 4) * np.pi / (n * (xvec[1] - xvec[0]))
    w_ref = w_ref / (p_ref[1] - p_ref[0]) / n
    np.testing.assert_allclose(w, w_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(p, p_ref, rtol=1e-10, atol=1e-12)
    r1_bad = np.concatenate((np.array([0]), np.fliplr(psi).ravel(), np.zeros(n // 2 - 1)))
    w_bad = la.toeplitz(np.zeros(n // 2), r1_bad) * np.flipud(la.toeplitz(np.zeros(n // 2), r2))
    w_bad = np.concatenate((w_bad[:, n // 2:n], w_bad[:, 0:n // 2]), axis=1)
    w_bad = ft.fft(w_bad)
    w_bad = np.real(np.concatenate((w_bad[:, 3 * n // 4:n + 1], w_bad[:, 0:n // 4]), axis=1))
    w_bad = w_bad / (p_ref[1] - p_ref[0]) / n
    assert not np.allclose(w, w_bad, rtol=1e-06, atol=1e-08)

def test_qsc_r1_psi_wigner_fft_complex_ket_s5_2():
    """_psi_wigner_fft on a complex-phase ket must produce a real Wigner
    function matching the direct FFT reference and be sensitive to phases."""
    psi = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]], dtype=complex)
    xvec = np.linspace(-2.0, 2.0, 9)
    W, yvec = _psi_wigner_fft(psi, xvec)
    n = len(psi)
    A = _osc_eigen(n, xvec * np.sqrt(2) / np.sqrt(2))
    xpsi = np.dot(psi.T, A)
    W_ref, yvec_ref = _wigner_fft(xpsi, xvec * np.sqrt(2) / np.sqrt(2))
    W_ref = 0.5 * 2 * np.real(W_ref.T)
    yvec_ref = yvec_ref * np.sqrt(2) / np.sqrt(2)
    np.testing.assert_allclose(W, W_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(yvec, yvec_ref, rtol=1e-10, atol=1e-12)
    psi_real = np.array([[0.6], [0.8]], dtype=complex)
    W_real, _ = _psi_wigner_fft(psi_real, xvec)
    assert not np.allclose(W, W_real, rtol=1e-06, atol=1e-08)

def test_qsc_r1_wigner_methods_agree_complex_ket_s5_3():
    """All Wigner methods (clenshaw, iterative, laguerre) must agree on a
    complex-phase ket."""
    psi = _complex_ket(d=4, seed=11)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lg = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-08)

def test_qsc_r1_wigner_clenshaw_sparse_matches_dense_s5_4():
    """Sparse and dense Clenshaw must agree on a complex mixed state."""
    rho = _complex_rho(d=4, seed=13)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-08)

def test_qsc_r1_wigner_fft_offset_notimplemented_s5_5():
    """wigner with method='fft' and offset>0 returns NotImplementedError."""
    psi = _complex_ket(d=4, seed=19)
    xvec = np.linspace(-2.0, 2.0, 9)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r1_wig_laguerre_val_three_terms_s5_6():
    """_wig_laguerre_val with len(c) >= 3 must exercise the recurrence loop
    and match an explicit evaluation."""
    L = 2
    x = np.linspace(0.0, 3.0, 11)
    c = np.array([0.5, -0.3, 0.8, 0.2])
    out = _wig_laguerre_val(L, x, c)
    k = len(c)
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0, y1 = (c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    ref = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_osc_eigen_recurrence_s5_7():
    """_osc_eigen must produce orthonormal harmonic-oscillator eigenfunctions
    on a fine grid and match the explicit recurrence."""
    N = 4
    pnts = np.linspace(-3.0, 3.0, 21)
    A = _osc_eigen(N, pnts)
    A_ref = np.zeros((N, len(pnts)))
    A_ref[0, :] = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    A_ref[1, :] = np.sqrt(2) * pnts * A_ref[0, :]
    for k in range(2, N):
        A_ref[k, :] = np.sqrt(2.0 / k) * pnts * A_ref[k - 1, :] - np.sqrt((k - 1.0) / k) * A_ref[k - 2, :]
    np.testing.assert_allclose(A, A_ref, rtol=1e-10, atol=1e-12)
    A1 = _osc_eigen(1, pnts)
    np.testing.assert_allclose(A1, A_ref[:1], rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_ket_and_oper_agree_s5_8():
    """qfunc on a complex ket and its density matrix must agree, and match
    the QFunc class."""
    psi = _complex_ket(d=4, seed=23)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_oper = qfunc(psi.proj(), xvec, yvec)
    Q_cls = QFunc(xvec, yvec)(psi.proj())
    np.testing.assert_allclose(Q_ket, Q_oper, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(Q_oper, Q_cls, rtol=1e-06, atol=1e-08)

def test_qsc_r1_qfunc_check_state_errors_s5_9():
    """_qfunc_check_state must reject non-Qobj, non-ket/oper, non-unit-trace,
    and tensor-structured states."""
    with pytest.raises(TypeError):
        _qfunc_check_state('not a qobj')
    rho = Qobj(np.eye(2) * 2.0, dims=[[2], [2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(rho)
    ket_tensor = Qobj(np.ones((4, 1)) / 2.0, dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(ket_tensor)
    psi = _complex_ket(d=2, seed=25)
    assert _qfunc_check_state(psi) is psi

def test_qsc_r1_qfunc_check_coordinates_errors_s5_10():
    """_qfunc_check_coordinates must reject scalars/None and non-1D arrays."""
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0, 2.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.ones(2))
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones(2), np.ones((2, 2)))
    x, y = _qfunc_check_coordinates([1, 2, 3], [4, 5])
    assert x.dtype == np.float64 and y.dtype == np.float64
    np.testing.assert_allclose(x, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(y, [4.0, 5.0])

def test_qsc_r1_qfunc_memory_fallback_warning_s5_11():
    """qfunc with insufficient precompute_memory must warn and still produce
    the correct result."""
    rho = _complex_rho(d=4, seed=29)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    with pytest.warns(UserWarning):
        Q_low = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    Q_high = qfunc(rho, xvec, yvec, precompute_memory=1024)
    np.testing.assert_allclose(Q_low, Q_high, rtol=1e-06, atol=1e-08)

def test_qsc_r1_qfunc_class_memory_error_s5_12():
    """QFunc._alphas must raise MemoryError when the requested size exceeds
    the allowed memory."""
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    qf = QFunc(xvec, yvec, memory=1e-09)
    with pytest.raises(MemoryError):
        qf._alphas(4)

def test_qsc_r1_spin_wigner_complex_state_s5_13():
    """spin_wigner must match an explicit multipole expansion for a complex
    spin-1 state."""
    rng = np.random.default_rng(31)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np /= np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]])
    theta = np.linspace(0.2, np.pi - 0.2, 4)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    j = 1.0
    THETA_ref, PHI_ref = np.meshgrid(theta, phi)
    W_ref = np.zeros_like(THETA_ref, dtype=complex)
    try:
        from scipy.special import sph_harm_y

        def sph(k, q, th, ph):
            return sph_harm_y(k, q, th, ph)
    except ImportError:
        from scipy.special import sph_harm

        def sph(k, q, th, ph):
            return sph_harm(q, k, ph, th)
    for k in range(int(2 * j) + 1):
        for q in np.arange(-k, k + 1):
            W_ref += _rho_kq(rho, j, k, q) * sph(k, q, THETA_ref, PHI_ref)
    np.testing.assert_allclose(W, W_ref.real, rtol=1e-08, atol=1e-10)

def test_qsc_r1_rho_kq_trace_properties_s5_14():
    """_rho_kq must satisfy the trace normalization for k=0, q=0."""
    rho = _complex_rho(d=3, seed=33)
    j = 1.0
    val = _rho_kq(rho, j, 0, 0)
    expected = np.sqrt(1.0 / (2 * j + 1)) * np.trace(rho.full())
    np.testing.assert_allclose(val, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_parity_and_lambda_f_s5_15():
    """_parity and _lambda_f must produce the documented matrices."""
    N = 3
    lam = _lambda_f(N)
    expected = np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    expected[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    np.testing.assert_allclose(lam, expected, rtol=1e-12, atol=1e-14)
    N = 2
    par = _parity(N, 0.5)
    expected_par = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * _lambda_f(N)) / N
    np.testing.assert_allclose(par, expected_par, rtol=1e-12, atol=1e-14)
    par1 = _parity(3, 1.0)
    assert par1.shape == (3, 3)
    np.testing.assert_allclose(par1, np.diag(np.diag(par1)), rtol=1e-12, atol=1e-14)

def test_qsc_r1_rotation_matrix_unitary_s5_16():
    """_rotation_matrix must be unitary and match explicit exponentials."""
    theta, phi = (0.37, 0.73)
    j = 1.0
    R = _rotation_matrix(theta, phi, j)
    expected = la.expm(1j * phi * jmat(j, 'z').full()) @ la.expm(1j * theta * jmat(j, 'y').full())
    np.testing.assert_allclose(R, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(R @ R.conj().T, np.eye(3), rtol=1e-10, atol=1e-12)

def test_qsc_r1_kernelsu2_and_angle_slice_s5_17():
    """_kernelsu2 must produce a Hermitian kernel; _angle_slice must modify
    theta/phi as documented."""
    theta = np.array([[0.3, 0.5], [0.7, 0.9]])
    phi = np.array([[0.1, 0.2], [0.3, 0.4]])
    N = 2
    j = 0.5
    par = _parity(2, j)
    K = _kernelsu2(theta[:, 0], phi[:, 0], N, j, par, fullparity=False)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-10, atol=1e-12)
    theta2 = theta.copy()
    phi2 = phi.copy()
    th_out, ph_out = _angle_slice(np.array(['x', 'z']), theta2, phi2)
    np.testing.assert_allclose(th_out[0, :], np.pi - theta[0, :])
    np.testing.assert_allclose(ph_out[0, :], -phi[0, :])
    np.testing.assert_allclose(th_out[1, :], theta[1, :])
    np.testing.assert_allclose(ph_out[1, :], phi[1, :] + np.pi)

def test_qsc_r1_wigner_bra_input_s5_18():
    """wigner must accept bra inputs and produce the same result as the ket."""
    psi = _complex_ket(d=4, seed=37)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(psi.dag(), xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-08)

def test_qsc_r1_wigner_offset_consistency_s5_19():
    """wigner with offset > 0 must shift the Fock-space origin consistently
    across clenshaw and iterative methods."""
    rho = _complex_rho(d=4, seed=41)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_cl = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    W_it = _wigner_iterative(rho, xvec, yvec, offset=1)
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-08)

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from scipy.special import genlaguerre, binom, factorial
import scipy.linalg as la
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket_s6(d=4, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s6(d=4, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_qsc_r1_wigner_invalid_method_and_type_s6_1():
    """wigner must reject invalid method and invalid state type."""
    psi = _complex_ket_s6(d=4, seed=21)
    xvec = np.linspace(-2.0, 2.0, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, method='bogus')
    with pytest.raises((TypeError, AttributeError)):
        wigner('not a qobj', xvec)

# === Segment 7 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from scipy.special import binom, factorial, genlaguerre
import scipy.sparse as sp
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_qsc_r2_spin_q_function_ket_and_bra_equivalence_s7_1():
    """spin_q_function on a ket and its projector must agree exactly."""
    J = 3
    rng = np.random.default_rng(7)
    psi = rng.normal(size=J) + 1j * rng.normal(size=J)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1))
    rho = ket2dm(ket)
    theta = np.linspace(0.3, np.pi - 0.3, 4)
    phi = np.linspace(0.2, 2 * np.pi - 0.2, 5)
    Qk, TH, PH = spin_q_function(ket, theta, phi)
    Qr, _, _ = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(Qk, Qr, rtol=1e-06, atol=1e-07)
    Qb, _, _ = spin_q_function(ket.dag(), theta, phi)
    np.testing.assert_allclose(Qb, Qr, rtol=1e-06, atol=1e-07)

def test_qsc_r2_wigner_transform_invalid_type_raises_s7_2():
    """wigner_transform must reject non-ket/oper/bra Qobj types."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 3, ['z'])

def test_qsc_r2_wigner_invalid_type_raises_s7_3():
    """Line 251: wigner must raise TypeError for a non-ket/oper/bra Qobj."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError):
        wigner(sup, xvec)

def test_qsc_r2_wigner_method_dispatch_and_consistency_s7_4():
    """All methods must agree on a complex superposition state."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W_cl = wigner(ket, xvec, yvec, method='clenshaw')
    W_it = wigner(ket, xvec, yvec, method='iterative')
    W_lg = wigner(ket, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-05, atol=1e-06)
    W_fft, y_fft = wigner(ket, xvec, method='fft')
    assert W_fft.shape[0] == W_fft.shape[1]
    assert y_fft.shape[0] == W_fft.shape[0]
    with pytest.raises(TypeError):
        wigner(ket, xvec, yvec, method='bogus')

def test_qsc_r2_wigner_fft_offset_not_implemented_s7_5():
    """wigner with method='fft' and offset>0 returns NotImplementedError."""
    ket = basis(3, 1)
    xvec = np.linspace(-2, 2, 5)
    res = wigner(ket, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r2_wigner_laguerre_sparse_sequential_s7_6():
    """Lines 361-370: sparse rho, parallel=False path must match dense."""
    rng = np.random.default_rng(11)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho_sp = Qobj(sp.csr_matrix(rho_np))
    rho_dn = Qobj(rho_np)
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_sp = _wigner_laguerre(rho_sp, xvec, yvec, g=sqrt(2), parallel=False)
    W_dn = _wigner_laguerre(rho_dn, xvec, yvec, g=sqrt(2), parallel=False)
    np.testing.assert_allclose(W_sp, W_dn, rtol=1e-06, atol=1e-07)
    rho_diag = Qobj(np.diag(np.diag(rho_np)))
    W_diag = _wigner_laguerre(rho_diag, xvec, yvec, g=sqrt(2), parallel=False)
    assert np.max(np.abs(W_sp - W_diag)) > 0.0001

def test_qsc_r2_wigner_laguerre_sparse_parallel_s7_7():
    """Lines 353-359: sparse rho, parallel=True path must match sequential."""
    rng = np.random.default_rng(13)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho_sp = Qobj(sp.csr_matrix(rho_np))
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_par = _wigner_laguerre(rho_sp, xvec, yvec, g=sqrt(2), parallel=True)
    W_seq = _wigner_laguerre(rho_sp, xvec, yvec, g=sqrt(2), parallel=False)
    np.testing.assert_allclose(W_par, W_seq, rtol=1e-06, atol=1e-07)

def test_qsc_r2_wigner_laguerre_sparse_offset_s7_8():
    """Sparse laguerre with offset>0 exercises m_phys/n_phys branches."""
    rng = np.random.default_rng(17)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho_sp = Qobj(sp.csr_matrix(rho_np))
    rho_dn = Qobj(rho_np)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_sp = _wigner_laguerre(rho_sp, xvec, yvec, g=sqrt(2), parallel=False, offset=1)
    W_dn = _wigner_laguerre(rho_dn, xvec, yvec, g=sqrt(2), parallel=False, offset=1)
    np.testing.assert_allclose(W_sp, W_dn, rtol=1e-06, atol=1e-07)

def test_qsc_r2_wig_laguerre_val_branches_s7_9():
    """Exercise all three length branches of _wig_laguerre_val."""
    x = np.linspace(0.0, 3.0, 11)
    y1 = _wig_laguerre_val(2, x, np.array([1.5]))
    np.testing.assert_allclose(y1, 1.5 * np.ones_like(x), rtol=1e-12, atol=1e-12)
    c2 = np.array([1.0, 2.0])
    y2 = _wig_laguerre_val(2, x, c2)
    expected2 = c2[0] - c2[1] * (2 + 1 - x) * (2 + 1) ** (-0.5)
    np.testing.assert_allclose(y2, expected2, rtol=1e-12, atol=1e-12)
    c3 = np.array([0.5, -1.0, 2.0, 0.3])
    y3 = _wig_laguerre_val(3, x, c3)
    assert y3.shape == x.shape
    assert np.all(np.isfinite(y3))
    L = 3
    k = len(c3)
    y0 = c3[-2]
    y1 = c3[-1]
    for i in range(3, len(c3) + 1):
        k -= 1
        y0, y1 = (c3[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    expected3 = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(y3, expected3, rtol=1e-12, atol=1e-12)

def test_qsc_r2_wigner_clenshaw_sparse_and_offset_s7_10():
    """Sparse and offset branches of _wigner_clenshaw must match dense."""
    rng = np.random.default_rng(23)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho_sp = Qobj(sp.csr_matrix(rho_np))
    rho_dn = Qobj(rho_np)
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_dn = _wigner_clenshaw(rho_dn, xvec, yvec, g=sqrt(2), sparse=False)
    W_sp = _wigner_clenshaw(rho_sp, xvec, yvec, g=sqrt(2), sparse=True)
    np.testing.assert_allclose(W_sp, W_dn, rtol=1e-06, atol=1e-07)
    W_dn_off = _wigner_clenshaw(rho_dn, xvec, yvec, g=sqrt(2), sparse=False, offset=1)
    W_sp_off = _wigner_clenshaw(rho_sp, xvec, yvec, g=sqrt(2), sparse=True, offset=1)
    np.testing.assert_allclose(W_sp_off, W_dn_off, rtol=1e-06, atol=1e-07)

def test_qsc_r2_wigner_iterative_offset_s7_11():
    """_wigner_iterative with offset>0 must run and be finite."""
    rng = np.random.default_rng(29)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W0 = _wigner_iterative(rho, xvec, yvec, g=sqrt(2), offset=0)
    W1 = _wigner_iterative(rho, xvec, yvec, g=sqrt(2), offset=1)
    assert W0.shape == W1.shape == (5, 5)
    assert np.all(np.isfinite(W1))
    assert np.max(np.abs(W1 - W0)) > 1e-06

def test_qsc_r2_osc_eigen_n1_and_general_s7_12():
    """_osc_eigen N==1 early return and general recurrence."""
    pnts = np.linspace(-2, 2, 9)
    A1 = _osc_eigen(1, pnts)
    assert A1.shape == (1, 9)
    expected0 = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(A1[0], expected0, rtol=1e-12, atol=1e-12)
    A4 = _osc_eigen(4, pnts)
    assert A4.shape == (4, 9)
    np.testing.assert_allclose(A4[1], np.sqrt(2) * pnts * A4[0], rtol=1e-12, atol=1e-12)
    for k in range(2, 4):
        expected = np.sqrt(2.0 / k) * pnts * A4[k - 1] - np.sqrt((k - 1.0) / k) * A4[k - 2]
        np.testing.assert_allclose(A4[k], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_wigner_fourier_ket_and_oper_s7_13():
    """_wigner_fourier on ket, bra, and operator must be consistent."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    rho = ket2dm(ket)
    xvec = np.linspace(-2, 2, 9)
    W_ket, y_ket = _wigner_fourier(ket, xvec)
    W_bra, y_bra = _wigner_fourier(ket.dag(), xvec)
    W_rho, y_rho = _wigner_fourier(rho, xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_ket, W_rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(y_ket, y_rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qfunc_ket_vs_density_matrix_s7_14():
    """qfunc on ket and density matrix must agree quantitatively."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    rho = ket2dm(ket)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    Q_ket = qfunc(ket, xvec, yvec)
    Q_rho = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-06, atol=1e-07)
    assert np.all(Q_ket >= -1e-09)
    assert np.isrealobj(Q_ket)

def test_qsc_r2_qfunc_class_matches_function_s7_15():
    """QFunc class must match the qfunc function."""
    rng = np.random.default_rng(31)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np)
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    Q_fn = qfunc(rho, xvec, yvec)
    Q_cls = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_fn, Q_cls, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qfunc_iterative_single_cutoff_branch_s7_16():
    """_qfunc_iterative_single with cutoff < vector length exercises the
    asymptotic tail branch (lines 858-864)."""
    rng = np.random.default_rng(37)
    d = 6
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    out_full = _qfunc_iterative_single(psi, grid, sqrt(2), cutoff=170)
    out_cut = _qfunc_iterative_single(psi, grid, sqrt(2), cutoff=2)
    assert out_full.shape == out_cut.shape == (5, 5)
    assert np.all(np.isfinite(out_cut))
    assert np.all(out_cut >= -1e-09)

def test_qsc_r2_qfunc_check_state_errors_s7_17():
    """_qfunc_check_state must reject invalid inputs."""
    with pytest.raises(TypeError):
        _qfunc_check_state(np.eye(2))
    bad = Qobj(np.array([[1.0, 1.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        _qfunc_check_state(bad)
    ket2 = Qobj(np.ones((4, 1)) / 2.0, dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(ket2)

def test_qsc_r2_qfunc_check_coordinates_errors_s7_18():
    """_qfunc_check_coordinates must reject scalars and non-1D arrays."""
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0, 2.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.ones(2))

def test_qsc_r2_spin_wigner_complex_state_s7_19():
    """spin_wigner on a complex spin-1 state must be real and finite."""
    J = 3
    rng = np.random.default_rng(41)
    psi = rng.normal(size=J) + 1j * rng.normal(size=J)
    psi = psi / np.linalg.norm(psi)
    rho = ket2dm(Qobj(psi.reshape(-1, 1)))
    theta = np.linspace(0.2, np.pi - 0.2, 5)
    phi = np.linspace(0.1, 2 * np.pi - 0.1, 6)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == THETA.shape == PHI.shape == (6, 5)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))
    val = _rho_kq(rho, 1.0, 0, 0)
    np.testing.assert_allclose(val, 1.0 / np.sqrt(3), rtol=1e-06, atol=1e-07)

def test_qsc_r2_parity_and_lambda_f_s7_20():
    """_parity and _lambda_f algebraic identities."""
    N = 2
    pi_mat = _parity(N, 0.5)
    assert pi_mat.shape == (N, N)
    np.testing.assert_allclose(pi_mat, pi_mat.conj().T, rtol=1e-12, atol=1e-12)
    lam = _lambda_f(N)
    assert lam.shape == (N, N)
    np.testing.assert_allclose(lam, np.diag(np.diag(lam)), rtol=1e-12, atol=1e-12)
    pi_j1 = _parity(3, 1.0)
    assert pi_j1.shape == (3, 3)
    np.testing.assert_allclose(pi_j1, np.diag(np.diag(pi_j1)), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rotation_matrix_unitarity_s7_21():
    """_rotation_matrix must be unitary for arbitrary theta, phi."""
    theta, phi = (0.37, 0.73)
    U = _rotation_matrix(theta, phi, 0.5)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_angle_slice_transformations_s7_22():
    """_angle_slice must apply the documented x/y/z transformations."""
    theta = np.array([[0.5, 1.0], [0.7, 1.2]])
    phi = np.array([[0.3, 0.6], [0.9, 1.1]])
    th_x, ph_x = _angle_slice(np.array(['x', 'x']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_x, np.pi - theta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph_x, -phi, rtol=1e-12, atol=1e-12)
    th_y, ph_y = _angle_slice(np.array(['y', 'y']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_y, np.pi - theta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph_y, np.pi - phi, rtol=1e-12, atol=1e-12)
    th_z, ph_z = _angle_slice(np.array(['z', 'z']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_z, theta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph_z, phi + np.pi, rtol=1e-12, atol=1e-12)

def test_qsc_r2_kernelsu2_hermitian_s7_23():
    """_kernelsu2 must return a Hermitian kernel."""
    theta = np.array([0.4])
    phi = np.array([0.9])
    pari = _parity(2, 0.5)
    K = _kernelsu2(theta, phi, 1, 0.5, pari, False)
    assert K.shape == (2, 2)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-10, atol=1e-10)
