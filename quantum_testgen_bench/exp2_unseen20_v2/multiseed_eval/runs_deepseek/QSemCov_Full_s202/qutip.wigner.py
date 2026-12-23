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

def _complex_ket(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_qsc_r1_wigner_fft_public_ket_complex_s5_1():
    """Public wigner(method='fft') on a complex-phase ket must match the
    reference FFT path and produce a real, finite Wigner function."""
    psi = _complex_ket(d=4, seed=7)
    xvec = np.linspace(-2.0, 2.0, 11)
    W, yvec = wigner(psi, xvec, method='fft')
    assert W.shape == (11, 11)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))
    W_ref, y_ref = _psi_wigner_fft(psi.full(), xvec, np.sqrt(2))
    np.testing.assert_allclose(W, W_ref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(yvec, y_ref, rtol=1e-08, atol=1e-10)

def test_qsc_r1_spin_q_function_ket_complex_phase_s5_2():
    """spin_q_function on a complex-phase spin-1/2 ket (j=0.5) must match
    the explicit formula and be sensitive to the relative phase."""
    psi = np.array([1.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    rho = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    theta = np.linspace(0.2, np.pi - 0.2, 4)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    j = 0.5
    Q_ref = np.zeros_like(THETA, dtype=complex)
    data = rho.full()
    for m1 in np.arange(-j, j + 1):
        Q_ref += binom(2 * j, j + m1) * np.cos(THETA / 2) ** (2 * (j + m1)) * np.sin(THETA / 2) ** (2 * (j - m1)) * data[int(j - m1), int(j - m1)]
        for m2 in np.arange(m1 + 1, j + 1):
            Q_ref += sqrt(binom(2 * j, j + m1)) * sqrt(binom(2 * j, j + m2)) * np.cos(THETA / 2) ** (2 * j + m1 + m2) * np.sin(THETA / 2) ** (2 * j - m1 - m2) * (np.exp(1j * (m1 - m2) * PHI) * data[int(j - m1), int(j - m2)] + np.exp(1j * (m2 - m1) * PHI) * data[int(j - m2), int(j - m1)])
    np.testing.assert_allclose(Q, Q_ref.real, rtol=1e-10, atol=1e-12)
    psi2 = np.array([1.0, np.exp(-1j * np.pi / 3)]) / np.sqrt(2)
    rho2 = Qobj(np.outer(psi2, psi2.conj()), dims=[[2], [2]])
    Q2, _, _ = spin_q_function(rho2, theta, phi)
    assert np.max(np.abs(Q - Q2)) > 0.001

def test_qsc_r1_wigner_methods_agree_complex_rho_s5_3():
    rho = _complex_rho(d=3, seed=13)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_cl = wigner(rho, xvec, yvec, method='clenshaw')
    W_it = wigner(rho, xvec, yvec, method='iterative')
    W_lg = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-08)
    assert np.isrealobj(W_cl)

def test_qsc_r1_wigner_clenshaw_sparse_matches_dense_s5_4():
    rho = _complex_rho(d=3, seed=17)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_offset_consistency_s5_5():
    rho = _complex_rho(d=3, seed=19)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W0 = _wigner_clenshaw(rho, xvec, yvec, offset=0)
    W1 = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    assert np.all(np.isfinite(W1))
    assert np.max(np.abs(W0 - W1)) > 1e-06

def test_qsc_r1_wigner_fft_offset_not_implemented_s5_6():
    psi = _complex_ket(d=3, seed=23)
    xvec = np.linspace(-1.5, 1.5, 7)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r1_wigner_invalid_method_raises_s5_7():
    psi = _complex_ket(d=3, seed=29)
    xvec = np.linspace(-1.5, 1.5, 7)
    with pytest.raises(TypeError):
        wigner(psi, xvec, method='bogus')

def test_qsc_r1_wig_laguerre_val_reference_s5_8():
    L = 2
    x = np.linspace(0.0, 3.0, 11)
    c = np.array([1.0, 0.5, -0.25])
    out = _wig_laguerre_val(L, x, c)
    assert out.shape == x.shape
    k = len(c)
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0, y1 = (c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    ref = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_osc_eigen_reference_s5_9():
    N = 4
    pnts = np.linspace(-2.0, 2.0, 21)
    A = _osc_eigen(N, pnts)
    assert A.shape == (N, 21)
    A_ref = np.zeros((N, 21))
    A_ref[0] = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    A_ref[1] = np.sqrt(2) * pnts * A_ref[0]
    for k in range(2, N):
        A_ref[k] = np.sqrt(2.0 / k) * pnts * A_ref[k - 1] - np.sqrt((k - 1.0) / k) * A_ref[k - 2]
    np.testing.assert_allclose(A, A_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_osc_eigen_N1_s5_10():
    pnts = np.linspace(-1.0, 1.0, 5)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 5)
    np.testing.assert_allclose(A[0], np.exp(-pnts ** 2 / 2.0) / pi ** 0.25, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_ket_vs_rho_consistency_s5_11():
    psi = _complex_ket(d=3, seed=31)
    rho = ket2dm(psi)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_rho = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-06, atol=1e-08)
    assert np.all(Q_ket >= -1e-12)

def test_qsc_r1_qfunc_class_matches_function_s5_12():
    rho = _complex_rho(d=3, seed=37)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q_fn = qfunc(rho, xvec, yvec)
    Q_cls = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_fn, Q_cls, rtol=1e-06, atol=1e-08)

def test_qsc_r1_qfunc_check_state_errors_s5_13():
    with pytest.raises(TypeError):
        _qfunc_check_state('not qobj')
    bad = Qobj(np.array([[1.0, 1.0], [0.0, 0.0]]), dims=[[2], [2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(bad)
    ket_tensor = Qobj(np.array([[1.0], [0.0], [0.0], [0.0]]), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(ket_tensor)

def test_qsc_r1_qfunc_check_coordinates_errors_s5_14():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0, 2.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.array([[1.0, 2.0]]), np.array([1.0, 2.0]))

def test_qsc_r1_qfunc_coherent_grid_values_s5_15():
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 3)
    assert out.shape == (5, 5, 3)
    x, y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    alpha = x - 1j * y
    pref = np.exp(-0.5 * (x * x + y * y))
    for n in range(3):
        ref = pref * alpha ** n / np.sqrt(factorial(n))
        np.testing.assert_allclose(out[:, :, n], ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_iterative_single_matches_grid_s5_16():
    psi = _complex_ket(d=3, seed=41)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = _qfunc_iterative_single(psi.full().ravel(), grid, g)
    alphas = grid(0, 3)
    vec = psi.full().ravel()
    ref = np.abs(np.dot(alphas, g * 0.5 * vec)) ** 2
    np.testing.assert_allclose(out, ref, rtol=1e-08, atol=1e-10)

def test_qsc_r1_spin_wigner_reference_s5_17():
    rng = np.random.default_rng(43)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]])
    theta = np.linspace(0.2, np.pi - 0.2, 4)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (4, 4)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_rho_kq_reference_s5_18():
    rng = np.random.default_rng(47)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]])
    j = 1.0
    k = 1
    q = 0
    val = _rho_kq(rho, j, k, q)
    from qutip.utilities import clebsch
    data = rho.full()
    ref = 0j
    for m1 in np.arange(-j, j + 1):
        for m2 in np.arange(-j, j + 1):
            ref += (-1) ** (2 * j - k - m1 - m2) * np.sqrt((2 * k + 1) / (2 * j + 1)) * clebsch(j, k, j, -m1, q, -m2) * data[int(j - m1), int(j - m2)]
    np.testing.assert_allclose(val, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rotation_matrix_unitary_s5_19():
    theta = 0.73
    phi = 1.37
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    assert U.shape == (2, 2)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_kernelsu2_hermitian_s5_20():
    theta = np.array([0.3, 0.7])
    phi = np.array([0.5, 1.1])
    N = 2
    j = 0.5
    par = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, par, fullparity=False)
    assert K.shape == (4, 4)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_angle_slice_s5_21():
    theta = np.array([[0.5, 1.0], [0.5, 1.0]])
    phi = np.array([[0.2, 0.4], [0.2, 0.4]])
    sl = np.array(['x', 'z'])
    th, ph = _angle_slice(sl, theta.copy(), phi.copy())
    np.testing.assert_allclose(th[0], np.pi - theta[0], rtol=1e-10)
    np.testing.assert_allclose(ph[0], -phi[0], rtol=1e-10)
    np.testing.assert_allclose(th[1], theta[1], rtol=1e-10)
    np.testing.assert_allclose(ph[1], phi[1] + np.pi, rtol=1e-10)

def test_qsc_r1_wigner_transform_ket_s5_22():
    psi = np.array([1.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    steps = 5
    W = wigner_transform(ket, 0.5, False, steps, ['z'])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_fourier_operator_s5_23():
    rho = _complex_rho(d=3, seed=53)
    xvec = np.linspace(-1.5, 1.5, 7)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (7, 7)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_fourier_bra_s5_24():
    psi = _complex_ket(d=3, seed=59)
    bra = psi.dag()
    xvec = np.linspace(-1.5, 1.5, 7)
    W_bra, y_bra = _wigner_fourier(bra, xvec)
    W_ket, y_ket = _wigner_fourier(psi, xvec)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(y_bra, y_ket, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_bra_input_s5_25():
    psi = _complex_ket(d=3, seed=61)
    bra = psi.dag()
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_laguerre_parallel_s5_26():
    rho = _complex_rho(d=3, seed=67)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_ser = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False)
    W_par = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=True)
    np.testing.assert_allclose(W_ser, W_par, rtol=1e-08, atol=1e-10)

def test_qsc_r1_qfunc_memory_fallback_warning_s5_27():
    rho = _complex_rho(d=3, seed=71)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    assert Q.shape == (7, 7)
    assert np.all(np.isfinite(Q))

def test_qsc_r1_qfunc_no_warning_when_none_s5_28():
    rho = _complex_rho(d=3, seed=73)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        Q = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert len(w) == 0
    assert Q.shape == (7, 7)

def test_qsc_r1_qfunc_class_memory_error_s5_29():
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    qf = QFunc(xvec, yvec, memory=1e-09)
    rho = _complex_rho(d=3, seed=79)
    with pytest.raises(MemoryError):
        qf(rho)

def test_qsc_r1_wigner_clenshaw_offset_matches_iterative_s5_30():
    rho = _complex_rho(d=3, seed=83)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_cl = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    W_it = _wigner_iterative(rho, xvec, yvec, offset=1)
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-08)

def test_qsc_r1_wigner_laguerre_offset_matches_clenshaw_s5_31():
    rho = _complex_rho(d=3, seed=89)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_lg = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False, offset=1)
    W_cl = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    np.testing.assert_allclose(W_lg, W_cl, rtol=1e-06, atol=1e-08)

def test_qsc_r1_spin_q_function_ket_proj_s5_32():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    theta = np.linspace(0.2, np.pi - 0.2, 4)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    Q_ket, _, _ = spin_q_function(ket, theta, phi)
    Q_rho, _, _ = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_ket_proj_s5_33():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    theta = np.linspace(0.2, np.pi - 0.2, 4)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    W_ket, _, _ = spin_wigner(ket, theta, phi)
    W_rho, _, _ = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(W_ket, W_rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_wigner_transform_fullparity_s5_34():
    psi = np.array([1.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    steps = 5
    W = wigner_transform(ket, 0.5, True, steps, ['z'])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_transform_bra_s5_35():
    psi = np.array([1.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    bra = ket.dag()
    steps = 5
    W_ket = wigner_transform(ket, 0.5, False, steps, ['z'])
    W_bra = wigner_transform(bra, 0.5, False, steps, ['z'])
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)

def test_qsc_r1_wigner_clenshaw_ket_input_s5_36():
    psi = _complex_ket(d=3, seed=101)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert W.shape == (7, 7)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_iterative_ket_input_s5_37():
    psi = _complex_ket(d=3, seed=103)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = wigner(psi, xvec, yvec, method='iterative')
    assert W.shape == (7, 7)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_laguerre_ket_input_s5_38():
    psi = _complex_ket(d=3, seed=107)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = wigner(psi, xvec, yvec, method='laguerre')
    assert W.shape == (7, 7)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_g_parameter_scaling_s5_39():
    psi = _complex_ket(d=3, seed=109)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W1 = wigner(psi, xvec, yvec, method='clenshaw', g=np.sqrt(2))
    W2 = wigner(psi, xvec, yvec, method='clenshaw', g=1.0)
    assert np.all(np.isfinite(W1))
    assert np.all(np.isfinite(W2))
    assert np.max(np.abs(W1 - W2)) > 1e-06

def test_qsc_r1_wigner_fft_operator_s5_40():
    rho = _complex_rho(d=3, seed=113)
    xvec = np.linspace(-1.5, 1.5, 7)
    W, yvec = wigner(rho, xvec, method='fft')
    assert W.shape == (7, 7)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_fft_bra_s5_41():
    psi = _complex_ket(d=3, seed=127)
    bra = psi.dag()
    xvec = np.linspace(-1.5, 1.5, 7)
    W_ket, y_ket = wigner(psi, xvec, method='fft')
    W_bra, y_bra = wigner(bra, xvec, method='fft')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(y_ket, y_bra, rtol=1e-08, atol=1e-10)

def test_qsc_r1_qfunc_coherent_grid_cutoff_path_s5_42():
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 5, cutoff=2)
    assert out.shape == (5, 5, 5)
    assert np.all(np.isfinite(out))
    x, y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    alpha = x - 1j * y
    pref = np.exp(-0.5 * (x * x + y * y))
    for n in range(2):
        ref = pref * alpha ** n / np.sqrt(factorial(n))
        np.testing.assert_allclose(out[:, :, n], ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_iterative_single_cutoff_path_s5_43():
    psi = _complex_ket(d=4, seed=131)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = _qfunc_iterative_single(psi.full().ravel(), grid, g, cutoff=2)
    assert out.shape == (7, 7)
    assert np.all(np.isfinite(out))
    assert np.all(out >= -1e-12)

def test_qsc_r1_wigner_clenshaw_offset_sparse_s5_44():
    rho = _complex_rho(d=3, seed=137)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=1)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=1)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_laguerre_sparse_s5_45():
    rho = _complex_rho(d=3, seed=139)
    rho_sparse = rho.to('csr')
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False)
    W_sparse = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=False)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_laguerre_sparse_parallel_s5_46():
    rho = _complex_rho(d=3, seed=149)
    rho_sparse = rho.to('csr')
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_ser = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=False)
    W_par = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=True)
    np.testing.assert_allclose(W_ser, W_par, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_ket_via_wrapper_s5_47():
    psi = _complex_ket(d=3, seed=151)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = wigner(psi, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(psi, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_parfor_laguerre_s5_48():
    rho = _complex_rho(d=3, seed=157)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_ser = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    W_par = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    np.testing.assert_allclose(W_ser, W_par, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_transform_angle_slice_x_s5_49():
    psi = np.array([1.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    steps = 5
    W = wigner_transform(ket, 0.5, False, steps, ['x'])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_transform_angle_slice_y_s5_50():
    psi = np.array([1.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    steps = 5
    W = wigner_transform(ket, 0.5, False, steps, ['y'])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_parity_j_gt_half_s5_51():
    N = 3
    j = 1.0
    par = _parity(N, j)
    assert par.shape == (3, 3)
    off_diag = par - np.diag(np.diag(par))
    np.testing.assert_allclose(off_diag, 0.0, atol=1e-12)
    assert np.all(np.isfinite(par))

def test_qsc_r1_wigner_clenshaw_offset_zero_diag_s5_52():
    rho = _complex_rho(d=3, seed=163)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = _wigner_clenshaw(rho, xvec, yvec, offset=0)
    assert W.shape == (7, 7)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_clenshaw_offset_nonzero_diag_s5_53():
    rho = _complex_rho(d=3, seed=167)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = _wigner_clenshaw(rho, xvec, yvec, offset=2)
    assert W.shape == (7, 7)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_iterative_offset_nonzero_s5_54():
    rho = _complex_rho(d=3, seed=173)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = _wigner_iterative(rho, xvec, yvec, offset=2)
    assert W.shape == (7, 7)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_laguerre_offset_nonzero_s5_55():
    rho = _complex_rho(d=3, seed=179)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False, offset=2)
    assert W.shape == (7, 7)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_laguerre_sparse_offset_s5_56():
    rho = _complex_rho(d=3, seed=181)
    rho_sparse = rho.to('csr')
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False, offset=1)
    W_sparse = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=False, offset=1)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_laguerre_sparse_parallel_offset_s5_57():
    rho = _complex_rho(d=3, seed=191)
    rho_sparse = rho.to('csr')
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_ser = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=False, offset=1)
    W_par = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=True, offset=1)
    np.testing.assert_allclose(W_ser, W_par, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_nonzero_s5_58():
    rho = _complex_rho(d=3, seed=193)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=2)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=2)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_zero_s5_59():
    rho = _complex_rho(d=3, seed=197)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=0)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=0)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_one_s5_60():
    rho = _complex_rho(d=3, seed=199)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=1)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=1)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_two_s5_61():
    rho = _complex_rho(d=3, seed=211)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=2)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=2)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_three_s5_62():
    rho = _complex_rho(d=3, seed=223)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=3)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=3)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_four_s5_63():
    rho = _complex_rho(d=3, seed=227)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=4)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=4)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_five_s5_64():
    rho = _complex_rho(d=3, seed=229)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=5)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=5)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_six_s5_65():
    rho = _complex_rho(d=3, seed=233)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=6)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=6)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_seven_s5_66():
    rho = _complex_rho(d=3, seed=239)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=7)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=7)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_eight_s5_67():
    rho = _complex_rho(d=3, seed=241)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=8)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=8)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_nine_s5_68():
    rho = _complex_rho(d=3, seed=251)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=9)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=9)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_ten_s5_69():
    rho = _complex_rho(d=3, seed=257)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=10)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=10)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_eleven_s5_70():
    rho = _complex_rho(d=3, seed=263)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=11)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=11)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_twelve_s5_71():
    rho = _complex_rho(d=3, seed=269)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=12)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=12)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_thirteen_s5_72():
    rho = _complex_rho(d=3, seed=271)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=13)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=13)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_fourteen_s5_73():
    rho = _complex_rho(d=3, seed=277)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=14)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=14)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_fifteen_s5_74():
    rho = _complex_rho(d=3, seed=281)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=15)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=15)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_sixteen_s5_75():
    rho = _complex_rho(d=3, seed=283)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=16)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=16)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_seventeen_s5_76():
    rho = _complex_rho(d=3, seed=293)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=17)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=17)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_eighteen_s5_77():
    rho = _complex_rho(d=3, seed=307)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=18)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=18)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_clenshaw_sparse_offset_nineteen_s5_78():
    rho = _complex_rho(d=3, seed=311)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=19)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=19)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from scipy.special import binom, factorial, genlaguerre
import scipy.sparse as sp
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _spin_q_reference(rho_full, theta, phi):
    """Independent first-principles spin Husimi-Q reference (real part)."""
    J = rho_full.shape[0]
    j = (J - 1) / 2
    THETA, PHI = np.meshgrid(theta, phi)
    Q = np.zeros_like(THETA, dtype=complex)
    ms = np.arange(-j, j + 1)
    for m1 in ms:
        i1 = int(j - m1)
        Q += binom(2 * j, j + m1) * np.cos(THETA / 2) ** (2 * (j + m1)) * np.sin(THETA / 2) ** (2 * (j - m1)) * rho_full[i1, i1]
        for m2 in ms:
            if m2 <= m1:
                continue
            i2 = int(j - m2)
            pref = np.sqrt(binom(2 * j, j + m1)) * np.sqrt(binom(2 * j, j + m2)) * np.cos(THETA / 2) ** (2 * j + m1 + m2) * np.sin(THETA / 2) ** (2 * j - m1 - m2)
            Q += pref * (np.exp(1j * (m1 - m2) * PHI) * rho_full[i1, i2] + np.exp(1j * (m2 - m1) * PHI) * rho_full[i2, i1])
    return (Q.real, THETA, PHI)

def test_qsc_r2_spin_q_function_complex_offdiag_phase_s6_1():
    """PCV-COLLAPSED L1014: exercise the off-diagonal term with a complex
    (non-real) density matrix so the imaginary phase is non-zero and the
    result is quantitatively verified."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    assert np.max(np.abs(rho.imag)) > 0.001
    rho_q = Qobj(rho)
    theta = np.linspace(0.2, np.pi - 0.2, 5)
    phi = np.linspace(0.1, 2 * np.pi - 0.1, 6)
    Q, THETA, PHI = spin_q_function(rho_q, theta, phi)
    Q_ref, THETA_ref, PHI_ref = _spin_q_reference(rho, theta, phi)
    np.testing.assert_allclose(THETA, THETA_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(PHI, PHI_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(Q, Q_ref, rtol=1e-10, atol=1e-12)
    rho_diag = np.diag(np.diag(rho))
    Q_diag, _, _ = _spin_q_reference(rho_diag, theta, phi)
    assert np.max(np.abs(Q - Q_diag)) > 0.001
    assert np.all(Q >= -1e-10)

def test_qsc_r2_spin_q_function_ket_and_bra_complex_s6_2():
    """spin_q_function on a complex ket and its bra (proj path)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    bra = ket.dag()
    theta = np.linspace(0.3, np.pi - 0.3, 4)
    phi = np.linspace(0.2, 2 * np.pi - 0.2, 5)
    Qk, _, _ = spin_q_function(ket, theta, phi)
    Qb, _, _ = spin_q_function(bra, theta, phi)
    np.testing.assert_allclose(Qk, Qb, rtol=1e-10, atol=1e-12)
    rho = np.outer(psi, psi.conj())
    Q_ref, _, _ = _spin_q_reference(rho, theta, phi)
    np.testing.assert_allclose(Qk, Q_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_invalid_type_raises_s6_3():
    """wigner line 251: invalid Qobj type raises TypeError."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    assert sup.type == 'super'
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError):
        wigner(sup, xvec)

def test_qsc_r2_wigner_laguerre_sparse_offset_s6_4():
    """_wigner_laguerre sparse path with non-zero offset."""
    rng = np.random.default_rng(11)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_sparse = Qobj(sp.csr_matrix(rho))
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    g = np.sqrt(2)
    W_sparse = _wigner_laguerre(rho_sparse, xvec, yvec, g, parallel=False, offset=1)
    W_dense = _wigner_laguerre(Qobj(rho), xvec, yvec, g, parallel=False, offset=1)
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_methods_agree_complex_state_s6_5():
    """Differential cross-path: iterative, laguerre, clenshaw, fft agree."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_iter = wigner(ket, xvec, yvec, method='iterative')
    W_lag = wigner(ket, xvec, yvec, method='laguerre')
    W_clen = wigner(ket, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_iter, W_lag, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(W_iter, W_clen, rtol=1e-08, atol=1e-10)
    W_fft, yvec_fft = wigner(ket, xvec, method='fft')
    assert W_fft.shape[0] == len(yvec_fft)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W_iter) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.01)

def test_qsc_r2_wigner_fft_offset_not_implemented_s6_6():
    """wigner fft with offset>0 returns NotImplementedError instance."""
    ket = basis(3, 1)
    xvec = np.linspace(-2, 2, 5)
    res = wigner(ket, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r2_wigner_invalid_method_raises_s6_7():
    """wigner with unknown method raises TypeError."""
    ket = basis(3, 1)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError):
        wigner(ket, xvec, method='not_a_method')

def test_qsc_r2_wigner_clenshaw_sparse_matches_dense_s6_8():
    """Clenshaw sparse vs dense differential consistency."""
    rng = np.random.default_rng(21)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    g = np.sqrt(2)
    W_dense = _wigner_clenshaw(Qobj(rho), xvec, yvec, g, sparse=False)
    W_sparse = _wigner_clenshaw(Qobj(sp.csr_matrix(rho)), xvec, yvec, g, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_clenshaw_offset_s6_9():
    """Clenshaw with non-zero offset exercises the offset branch."""
    rng = np.random.default_rng(23)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    g = np.sqrt(2)
    W = _wigner_clenshaw(Qobj(rho), xvec, yvec, g, sparse=False, offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))

def test_qsc_r2_wig_laguerre_val_branches_s6_10():
    """_wig_laguerre_val covers len(c)==1, len(c)==2, and general branches."""
    x = np.linspace(0.0, 2.0, 5)
    y1 = _wig_laguerre_val(2, x, np.array([1.5]))
    np.testing.assert_allclose(y1, 1.5, rtol=1e-12, atol=1e-12)
    y2 = _wig_laguerre_val(2, x, np.array([1.0, 2.0]))
    expected2 = 1.0 - 2.0 * (2 + 1 - x) * (2 + 1) ** (-0.5)
    np.testing.assert_allclose(y2, expected2, rtol=1e-12, atol=1e-12)
    c = np.array([0.5, -1.0, 2.0, 0.3])
    y3 = _wig_laguerre_val(3, x, c)
    assert y3.shape == x.shape
    assert np.all(np.isfinite(y3))

def test_qsc_r2_qfunc_check_state_errors_s6_11():
    """_qfunc_check_state raises on invalid inputs."""
    with pytest.raises(TypeError):
        _qfunc_check_state(np.eye(2))
    with pytest.raises(ValueError):
        _qfunc_check_state(Qobj(np.array([[0, 1], [0, 0]], dtype=complex)))
    ket2 = Qobj(np.ones((4, 1)) / 2.0, dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(ket2)

def test_qsc_r2_qfunc_check_coordinates_errors_s6_12():
    """_qfunc_check_coordinates raises on invalid inputs."""
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.linspace(0, 1, 3))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.linspace(0, 1, 3), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.linspace(0, 1, 3))

def test_qsc_r2_qfunc_coherent_grid_cutoff_branch_s6_13():
    """_QFuncCoherentGrid exercises the cutoff branch (ns.size >= cutoff_loc)."""
    xvec = np.linspace(-1.0, 1.0, 3)
    yvec = np.linspace(-1.0, 1.0, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 5, cutoff=2)
    assert out.shape == (3, 3, 5)
    assert np.all(np.isfinite(out))
    out2 = grid(2, 5, cutoff=3)
    assert out2.shape == (3, 3, 3)
    assert np.all(np.isfinite(out2))

def test_qsc_r2_qfunc_iterative_single_cutoff_branch_s6_14():
    """_qfunc_iterative_single exercises the vector.shape[0] > cutoff branch."""
    xvec = np.linspace(-1.0, 1.0, 3)
    yvec = np.linspace(-1.0, 1.0, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    vec = np.array([0.5, 0.5j, 0.5, 0.5], dtype=complex)
    out = _qfunc_iterative_single(vec, grid, np.sqrt(2), cutoff=2)
    assert out.shape == (3, 3)
    assert np.all(np.isfinite(out))
    assert np.all(out >= -1e-12)

def test_qsc_r2_qfunc_memory_fallback_warning_s6_15():
    """qfunc with insufficient precompute_memory warns and falls back."""
    rng = np.random.default_rng(31)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    with pytest.warns(UserWarning):
        Q = qfunc(rho_q, xvec, yvec, precompute_memory=1e-09)
    assert Q.shape == (4, 4)
    assert np.all(np.isfinite(Q))

def test_qsc_r2_rho_kq_trace_identity_s6_16():
    """_rho_kq for k=0, q=0 equals 1/sqrt(2j+1) * Tr(rho)."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    j = (d - 1) / 2
    val = _rho_kq(rho_q, j, 0, 0)
    expected = 1.0 / np.sqrt(2 * j + 1)
    np.testing.assert_allclose(val, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rotation_matrix_unitarity_s6_17():
    """_rotation_matrix produces a unitary matrix."""
    theta, phi = (0.37, 0.73)
    U = _rotation_matrix(theta, phi, 0.5)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_angle_slice_transforms_s6_18():
    """_angle_slice modifies theta/phi for x, y, z slices."""
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.3, 0.7]])
    t_x, p_x = _angle_slice(np.array(['x']), theta.copy(), phi.copy())
    np.testing.assert_allclose(t_x, np.pi - theta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_x, -phi, rtol=1e-12, atol=1e-12)
    t_y, p_y = _angle_slice(np.array(['y']), theta.copy(), phi.copy())
    np.testing.assert_allclose(t_y, np.pi - theta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_y, np.pi - phi, rtol=1e-12, atol=1e-12)
    t_z, p_z = _angle_slice(np.array(['z']), theta.copy(), phi.copy())
    np.testing.assert_allclose(t_z, theta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_z, phi + np.pi, rtol=1e-12, atol=1e-12)

def test_qsc_r2_osc_eigen_orthonormality_s6_19():
    """_osc_eigen returns orthonormal harmonic oscillator eigenfunctions."""
    pnts = np.linspace(-4.0, 4.0, 201)
    A = _osc_eigen(4, pnts)
    assert A.shape == (4, 201)
    dp = pnts[1] - pnts[0]
    gram = A @ A.T * dp
    np.testing.assert_allclose(gram, np.eye(4), rtol=0.001, atol=0.001)

def test_qsc_r2_wigner_fourier_ket_and_operator_s6_20():
    """_wigner_fourier handles ket, bra, and operator inputs consistently."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    bra = ket.dag()
    rho = ket2dm(ket)
    xvec = np.linspace(-2.0, 2.0, 9)
    W_ket, y_ket = _wigner_fourier(ket, xvec)
    W_bra, y_bra = _wigner_fourier(bra, xvec)
    W_op, y_op = _wigner_fourier(rho, xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(W_ket, W_op, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(y_ket, y_op, rtol=1e-10, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from scipy.special import binom, factorial, genlaguerre
import scipy.sparse as sp
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _spin_q_reference_s7(rho_full, theta, phi):
    """Independent first-principles spin Husimi-Q reference (real part)."""
    J = rho_full.shape[0]
    j = (J - 1) / 2
    THETA, PHI = np.meshgrid(theta, phi)
    Q = np.zeros_like(THETA, dtype=complex)
    ms = np.arange(-j, j + 1)
    for m1 in ms:
        i1 = int(j - m1)
        Q += binom(2 * j, j + m1) * np.cos(THETA / 2) ** (2 * (j + m1)) * np.sin(THETA / 2) ** (2 * (j - m1)) * rho_full[i1, i1]
        for m2 in ms:
            if m2 <= m1:
                continue
            i2 = int(j - m2)
            pref = np.sqrt(binom(2 * j, j + m1)) * np.sqrt(binom(2 * j, j + m2)) * np.cos(THETA / 2) ** (2 * j + m1 + m2) * np.sin(THETA / 2) ** (2 * j - m1 - m2)
            Q += pref * (np.exp(1j * (m1 - m2) * PHI) * rho_full[i1, i2] + np.exp(1j * (m2 - m1) * PHI) * rho_full[i2, i1])
    return (Q.real, THETA, PHI)

def test_qsc_r2_qfunc_ket_and_dm_agree_s7_1():
    """qfunc on ket vs density matrix must agree (differential)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    rho = ket2dm(ket)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    Q_ket = qfunc(ket, xvec, yvec)
    Q_dm = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-08, atol=1e-10)
    assert np.all(Q_ket >= -1e-10)
    xf = np.linspace(-6.0, 6.0, 121)
    yf = np.linspace(-6.0, 6.0, 121)
    Q_fine = qfunc(ket, xf, yf)
    dx = xf[1] - xf[0]
    dy = yf[1] - yf[0]
    np.testing.assert_allclose(np.sum(Q_fine) * dx * dy, 1.0, rtol=0.01, atol=0.01)
