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
from scipy.special import genlaguerre, factorial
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

def _complex_unitary(d=3, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_lambda_f_exact_entries_s5_1():
    for N in (2, 3, 4):
        lam = _lambda_f(N)
        expected = np.sqrt(2.0 / (N * (N - 1))) * np.identity(N)
        expected[-1, -1] = -np.sqrt(2.0 * (N - 1) / N)
        np.testing.assert_allclose(lam, expected, rtol=1e-12, atol=1e-12)
        assert np.allclose(lam - np.diag(np.diag(lam)), 0)
        assert lam[0, 0] != lam[-1, -1]

def test_qsc_noobs_r1_parity_spin_half_exact_s5_2():
    for N in (2, 3, 4):
        got = _parity(N, 0.5)
        expected = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2.0) * _lambda_f(N)) / N
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.trace(got), 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_parity_higher_spin_diagonal_and_trace_s5_3():
    for j in (1.0, 1.5):
        mult = int(2 * j + 1)
        got = _parity(mult, j)
        assert got.shape == (mult, mult)
        np.testing.assert_allclose(got - np.diag(np.diag(got)), 0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.trace(got), 1.0, rtol=1e-10, atol=1e-10)
        assert np.isrealobj(got)

def test_qsc_noobs_r1_rotation_matrix_exact_expm_s5_4():
    theta, phi = (0.37, 0.73)
    for j in (0.5, 1.0):
        got = _rotation_matrix(theta, phi, j)
        expected = la.expm(1j * phi * jmat(j, 'z').full()) @ la.expm(1j * theta * jmat(j, 'y').full())
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(got @ got.conj().T, np.identity(got.shape[0]), rtol=1e-10, atol=1e-10)
        assert np.max(np.abs(got.imag)) > 0.001

def test_qsc_noobs_r1_kernelsu2_fullparity_and_product_parity_s5_5():
    theta = np.array([0.37, 0.73])
    phi = np.array([0.11, 0.29])
    j = 0.5
    N = 2
    pari_full = _parity(2 ** N, j)
    K_full = _kernelsu2(theta, phi, N, j, pari_full, True)
    U = np.kron(_rotation_matrix(theta[0], phi[0], j), _rotation_matrix(theta[1], phi[1], j))
    expected_full = U @ pari_full @ U.conj().T
    np.testing.assert_allclose(K_full, expected_full, rtol=1e-10, atol=1e-10)
    pari_one = _parity(2, j)
    K_prod = _kernelsu2(theta, phi, N, j, pari_one, False)
    expected_prod = U @ np.kron(pari_one, pari_one) @ U.conj().T
    np.testing.assert_allclose(K_prod, expected_prod, rtol=1e-10, atol=1e-10)
    assert not np.allclose(K_full, K_prod)

def test_qsc_noobs_r1_angle_slice_exact_transforms_s5_6():
    theta0 = np.array([[0.3, 0.7], [1.1, 1.9]])
    phi0 = np.array([[0.2, 0.5], [0.9, 1.4]])
    theta, phi = _angle_slice(np.array(['x', 'y'], dtype=str), theta0.copy(), phi0.copy())
    np.testing.assert_allclose(theta[0], np.pi - theta0[0], rtol=1e-12)
    np.testing.assert_allclose(phi[0], -phi0[0], rtol=1e-12)
    np.testing.assert_allclose(theta[1], np.pi - theta0[1], rtol=1e-12)
    np.testing.assert_allclose(phi[1], np.pi - phi0[1], rtol=1e-12)
    theta, phi = _angle_slice(np.array(['z', 'z'], dtype=str), theta0.copy(), phi0.copy())
    np.testing.assert_allclose(theta, theta0, rtol=1e-12)
    np.testing.assert_allclose(phi, phi0 + np.pi, rtol=1e-12)

def test_qsc_noobs_r1_wigner_transform_bra_and_fullparity_s5_7():
    psi = _complex_ket(2, seed=11)
    bra = psi.dag()
    steps = 3
    W_bra = wigner_transform(bra, 0.5, True, steps, ['x'])
    W_ket = wigner_transform(psi, 0.5, True, steps, ['x'])
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-10)
    assert W_ket.shape == (steps, steps)

def test_qsc_noobs_r1_wigner_methods_agree_complex_ket_s5_8():
    psi = _complex_ket(3, seed=3)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lg = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-07)
    assert W_cl.shape == (7, 7)
    assert np.isrealobj(W_cl)

def test_qsc_noobs_r1_wigner_methods_agree_complex_rho_s5_9():
    rho = _complex_rho(3, seed=5)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    W_cl = wigner(rho, xvec, yvec, method='clenshaw')
    W_it = wigner(rho, xvec, yvec, method='iterative')
    W_lg = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_bra_equals_ket_s5_10():
    psi = _complex_ket(3, seed=13)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(psi.dag(), xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_wigner_sparse_matches_dense_s5_11():
    rho = _complex_rho(3, seed=17)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_laguerre_parallel_matches_serial_s5_12():
    rho = _complex_rho(3, seed=19)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_serial = wigner(rho, xvec, yvec, method='laguerre', parfor=False)
    W_par = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    np.testing.assert_allclose(W_serial, W_par, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_fft_ket_and_rho_s5_13():
    psi = _complex_ket(3, seed=23)
    xvec = np.linspace(-2.0, 2.0, 9)
    W_ket, yvec = wigner(psi, xvec, method='fft')
    assert W_ket.shape == (9, 9)
    assert yvec.shape == (9,)
    W_rho, yvec2 = wigner(psi.proj(), xvec, method='fft')
    np.testing.assert_allclose(W_ket, W_rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(yvec, yvec2, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_wigner_fft_offset_not_implemented_s5_14():
    psi = _complex_ket(3, seed=29)
    xvec = np.linspace(-1.0, 1.0, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_noobs_r1_wigner_iterative_direct_matches_wigner_s5_15():
    rho = _complex_rho(3, seed=41)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_direct = _wigner_iterative(rho, xvec, yvec)
    W_pub = wigner(rho, xvec, yvec, method='iterative')
    np.testing.assert_allclose(W_direct, W_pub, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_wigner_laguerre_direct_matches_wigner_s5_16():
    rho = _complex_rho(3, seed=43)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_direct = _wigner_laguerre(rho, xvec, yvec, sqrt(2), False)
    W_pub = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_direct, W_pub, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_wigner_clenshaw_direct_matches_wigner_s5_17():
    rho = _complex_rho(3, seed=47)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_direct = _wigner_clenshaw(rho, xvec, yvec)
    W_pub = wigner(rho, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_direct, W_pub, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_wig_laguerre_val_small_lengths_s5_18():
    x = np.linspace(0.0, 3.0, 7)
    out1 = _wig_laguerre_val(2, x, np.array([1.5]))
    np.testing.assert_allclose(out1, 1.5, rtol=1e-12, atol=1e-12)
    out2 = _wig_laguerre_val(2, x, np.array([1.0, 2.0]))
    expected2 = 1.0 - 2.0 * (2 + 1 - x) * (2 + 1) ** (-0.5)
    np.testing.assert_allclose(out2, expected2, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_osc_eigen_exact_harmonic_oscillator_s5_19():
    N = 4
    pnts = np.linspace(-2.0, 2.0, 11)
    A = _osc_eigen(N, pnts)
    assert A.shape == (N, 11)
    np.testing.assert_allclose(A[0], np.exp(-pnts ** 2 / 2.0) / pi ** 0.25, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(A[1], np.sqrt(2) * pnts * A[0], rtol=1e-12, atol=1e-12)
    fine = np.linspace(-6.0, 6.0, 4001)
    Af = _osc_eigen(N, fine)
    gram = np.trapezoid(Af[:, None, :] * Af[None, :, :], fine, axis=2)
    np.testing.assert_allclose(gram, np.identity(N), rtol=0.0001, atol=0.0001)

def test_qsc_noobs_r1_osc_eigen_N1_s5_20():
    pnts = np.linspace(-1.0, 1.0, 5)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 5)
    np.testing.assert_allclose(A[0], np.exp(-pnts ** 2 / 2.0) / pi ** 0.25, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_wigner_fft_direct_matches_psi_wigner_fft_s5_21():
    psi = _complex_ket(3, seed=53)
    xvec = np.linspace(-2.0, 2.0, 9)
    W_psi, yvec = _psi_wigner_fft(psi.full(), xvec)
    W_fourier, yvec2 = _wigner_fourier(psi, xvec)
    np.testing.assert_allclose(W_psi, W_fourier, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(yvec, yvec2, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_wigner_fourier_bra_equals_ket_s5_22():
    psi = _complex_ket(3, seed=59)
    xvec = np.linspace(-2.0, 2.0, 9)
    W_ket, y1 = _wigner_fourier(psi, xvec)
    W_bra, y2 = _wigner_fourier(psi.dag(), xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(y1, y2, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_qfunc_check_state_accepts_ket_and_dm_s5_23():
    psi = _complex_ket(3, seed=67)
    rho = _complex_rho(3, seed=67)
    assert _qfunc_check_state(psi) is psi
    assert _qfunc_check_state(rho) is rho

def test_qsc_noobs_r1_qfunc_check_coordinates_valid_and_invalid_s5_24():
    x = np.linspace(-1.0, 1.0, 5)
    y = np.linspace(-1.0, 1.0, 5)
    xo, yo = _qfunc_check_coordinates(x, y)
    np.testing.assert_allclose(xo, x, rtol=1e-12)
    np.testing.assert_allclose(yo, y, rtol=1e-12)
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, y)
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(x, None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.zeros((2, 2)), y)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(x, np.zeros((2, 2)))

def test_qsc_noobs_r1_coherent_grid_values_match_coherent_states_s5_25():
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    g = sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 4)
    assert out.shape == (5, 5, 4)
    for iy, y in enumerate(yvec):
        for ix, x in enumerate(xvec):
            alpha = 0.5 * g * (x - 1j * y)
            for n in range(4):
                expected = np.exp(-0.5 * abs(alpha) ** 2) * alpha ** n / np.sqrt(factorial(n))
                np.testing.assert_allclose(out[iy, ix, n], expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_coherent_grid_start_and_cutoff_branch_s5_26():
    xvec = np.linspace(-1.0, 1.0, 3)
    yvec = np.linspace(-1.0, 1.0, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    start0 = grid._start(0)
    np.testing.assert_allclose(start0, grid.prefactor, rtol=1e-12)
    start2 = grid._start(2)
    np.testing.assert_allclose(start2, grid.prefactor * grid.grid ** 2, rtol=1e-12)
    out = grid(0, 4, cutoff=2)
    assert out.shape == (3, 3, 4)
    for iy, y in enumerate(yvec):
        for ix, x in enumerate(xvec):
            alpha = 0.5 * sqrt(2) * (x - 1j * y)
            for n in range(2):
                expected = np.exp(-0.5 * abs(alpha) ** 2) * alpha ** n / np.sqrt(factorial(n))
                np.testing.assert_allclose(out[iy, ix, n], expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_qfunc_class_ket_matches_qfunc_function_s5_27():
    psi = _complex_ket(3, seed=79)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    Q_class = QFunc(xvec, yvec)(psi)
    Q_func = qfunc(psi, xvec, yvec)
    np.testing.assert_allclose(Q_class, Q_func, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_qfunc_class_rho_matches_qfunc_function_s5_28():
    rho = _complex_rho(3, seed=83)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    Q_class = QFunc(xvec, yvec)(rho)
    Q_func = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_class, Q_func, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_qfunc_class_cache_growth_s5_29():
    psi = _complex_ket(3, seed=89)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    qf = QFunc(xvec, yvec)
    Q1 = qf(psi)
    assert qf._current_size == 3
    psi2 = _complex_ket(2, seed=89)
    Q2 = qf(psi2)
    assert qf._current_size == 3
    assert Q1.shape == (4, 4)
    assert Q2.shape == (4, 4)

def test_qsc_noobs_r1_qfunc_class_memory_error_s5_30():
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    qf = QFunc(xvec, yvec, memory=1e-06)
    psi = _complex_ket(3, seed=97)
    with pytest.raises(MemoryError):
        qf(psi)

def test_qsc_noobs_r1_qfunc_ket_vs_rho_equivalence_s5_31():
    psi = _complex_ket(3, seed=101)
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_rho = qfunc(psi.proj(), xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_qfunc_iterative_fallback_warns_s5_32():
    rho = _complex_rho(3, seed=103)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    with pytest.warns(UserWarning):
        Q_iter = qfunc(rho, xvec, yvec, precompute_memory=1e-06)
    Q_pre = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_iter, Q_pre, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_qfunc_no_warning_when_memory_none_s5_33():
    rho = _complex_rho(3, seed=107)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        Q = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert Q.shape == (5, 5)

def test_qsc_noobs_r1_qfunc_iterative_single_matches_grid_s5_34():
    psi = _complex_ket(3, seed=109)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    g = sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = _qfunc_iterative_single(psi.full().ravel(), grid, g)
    Q = qfunc(psi, xvec, yvec)
    np.testing.assert_allclose(out / np.pi, Q, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_spin_q_function_ket_vs_dm_and_normalization_s5_35():
    psi = _complex_ket(3, seed=113)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q_ket, TH, PH = spin_q_function(psi, theta, phi)
    Q_dm, TH2, PH2 = spin_q_function(psi.proj(), theta, phi)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(TH, TH2, rtol=1e-12)
    np.testing.assert_allclose(PH, PH2, rtol=1e-12)
    assert Q_ket.shape == (5, 5)
    assert np.isrealobj(Q_ket)
    assert np.all(Q_ket >= -1e-12)

def test_qsc_noobs_r1_spin_q_function_bra_equals_ket_s5_36():
    psi = _complex_ket(2, seed=127)
    theta = np.linspace(0.2, np.pi - 0.2, 4)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_bra, _, _ = spin_q_function(psi.dag(), theta, phi)
    np.testing.assert_allclose(Q_ket, Q_bra, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_spin_q_function_spin_half_exact_s5_37():
    psi = _complex_ket(2, seed=131)
    rho = psi.proj().full()
    theta = np.array([0.37, 1.23])
    phi = np.array([0.73, 2.11])
    Q, TH, PH = spin_q_function(psi, theta, phi)
    for iy in range(len(phi)):
        for ix in range(len(theta)):
            t = TH[iy, ix]
            p = PH[iy, ix]
            n = np.array([np.cos(t / 2), np.exp(1j * p) * np.sin(t / 2)])
            expected = np.real(n.conj() @ rho @ n)
            np.testing.assert_allclose(Q[iy, ix], expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_rho_kq_spin_half_exact_s5_38():
    psi = _complex_ket(2, seed=137)
    rho = psi.proj()
    j = 0.5
    val = _rho_kq(rho, j, 0, 0)
    np.testing.assert_allclose(val, 1.0 / np.sqrt(2), rtol=1e-10, atol=1e-10)
    val_z = _rho_kq(rho, j, 1, 0)
    Jz = jmat(j, 'z').full()
    expected_z = np.trace(rho.full() @ Jz) / np.sqrt(2 * j + 1) * np.sqrt(3)
    data = rho.full()
    ref = 0j
    for m1 in np.arange(-j, j + 1):
        for m2 in np.arange(-j, j + 1):
            from qutip.utilities import clebsch
            ref += (-1) ** (2 * j - 1 - m1 - m2) * np.sqrt(3 / (2 * j + 1)) * clebsch(j, 1, j, -m1, 0, -m2) * data[int(j - m1), int(j - m2)]
    np.testing.assert_allclose(val_z, ref, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_spin_wigner_ket_vs_dm_and_real_s5_39():
    psi = _complex_ket(3, seed=139)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W_ket, TH, PH = spin_wigner(psi, theta, phi)
    W_dm, _, _ = spin_wigner(psi.proj(), theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-10, atol=1e-10)
    assert W_ket.shape == (5, 5)
    assert np.isrealobj(W_ket)

def test_qsc_noobs_r1_spin_wigner_bra_equals_ket_s5_40():
    psi = _complex_ket(2, seed=149)
    theta = np.linspace(0.2, np.pi - 0.2, 4)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_bra, _, _ = spin_wigner(psi.dag(), theta, phi)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_spin_wigner_spin_half_exact_s5_41():
    psi = _complex_ket(2, seed=151)
    rho = psi.proj()
    theta = np.array([0.37, 1.23])
    phi = np.array([0.73, 2.11])
    W, TH, PH = spin_wigner(psi, theta, phi)
    j = 0.5
    for iy in range(len(phi)):
        for ix in range(len(theta)):
            t = TH[iy, ix]
            p = PH[iy, ix]
            ref = 0j
            for k in range(int(2 * j) + 1):
                for q in np.arange(-k, k + 1):
                    from scipy.special import sph_harm_y
                    ref += _rho_kq(rho, j, k, q) * sph_harm_y(k, q, t, p)
            np.testing.assert_allclose(W[iy, ix], ref.real, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_wigner_phase_sensitive_offdiagonal_s5_42():
    psi_a = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    psi_b = Qobj(np.array([0.6, 0.8]).reshape(2, 1), dims=[[2], [1]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_a = wigner(psi_a, xvec, yvec, method='clenshaw')
    W_b = wigner(psi_b, xvec, yvec, method='clenshaw')
    assert not np.allclose(W_a, W_b)
    assert np.isrealobj(W_a)
    assert np.all(np.isfinite(W_a))

def test_qsc_noobs_r1_qfunc_phase_sensitive_offdiagonal_s5_43():
    psi_a = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    psi_b = Qobj(np.array([0.6, 0.8]).reshape(2, 1), dims=[[2], [1]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q_a = qfunc(psi_a, xvec, yvec)
    Q_b = qfunc(psi_b, xvec, yvec)
    assert not np.allclose(Q_a, Q_b)
    assert np.all(Q_a >= -1e-12)

def test_qsc_noobs_r1_spin_wigner_phase_sensitive_s5_44():
    psi_a = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    psi_b = Qobj(np.array([0.6, 0.8]).reshape(2, 1), dims=[[2], [1]])
    theta = np.linspace(0.2, np.pi - 0.2, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W_a, _, _ = spin_wigner(psi_a, theta, phi)
    W_b, _, _ = spin_wigner(psi_b, theta, phi)
    assert not np.allclose(W_a, W_b)

def test_qsc_noobs_r1_wigner_transform_phase_sensitive_s5_45():
    psi_a = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    psi_b = Qobj(np.array([0.6, 0.8]).reshape(2, 1), dims=[[2], [1]])
    W_a = wigner_transform(psi_a, 0.5, False, 4, ['z'])
    W_b = wigner_transform(psi_b, 0.5, False, 4, ['z'])
    assert not np.allclose(W_a, W_b)

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from scipy.special import genlaguerre, factorial
import scipy.linalg as la
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket_s6(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s6(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s6(d=3, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_wigner_transform_invalid_type_s6_1():
    with pytest.raises((TypeError, AttributeError)):
        wigner_transform('not a qobj', 0.5, False, 3, ['z'])

def test_qsc_noobs_r1_wigner_invalid_method_and_type_s6_2():
    psi = _complex_ket_s6(2, seed=31)
    xvec = np.linspace(-1.0, 1.0, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, method='bogus')
    with pytest.raises((TypeError, AttributeError)):
        wigner('not a qobj', xvec)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sp
from numpy import sqrt, pi
from scipy.special import genlaguerre, factorial
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket_s7(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s7(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _sparse_rho(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(sp.csr_matrix(rho), dims=[[d], [d]])

def test_qsc_noobs_r2_wigner_transform_invalid_type_s7_1():
    """wigner_transform rejects non-state Qobj types."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    assert sup.type == 'super'
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 3, ['z'])

def test_qsc_noobs_r2_wigner_invalid_type_raises_s7_2():
    """wigner must raise TypeError for a Qobj that is not ket/bra/oper (line 251)."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    assert sup.type == 'super'
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError):
        wigner(sup, xvec)

def test_qsc_noobs_r2_wigner_invalid_method_raises_s7_3():
    """wigner raises TypeError for an unknown method name."""
    ket = _complex_ket_s7(3)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError):
        wigner(ket, xvec, method='not-a-method')

def test_qsc_noobs_r2_wigner_fft_offset_not_implemented_s7_4():
    """wigner with method='fft' and offset>0 returns NotImplementedError object."""
    ket = _complex_ket_s7(3)
    xvec = np.linspace(-2, 2, 5)
    res = wigner(ket, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_noobs_r2_wigner_laguerre_sparse_offset_s7_5():
    """Sparse Laguerre branch with nonzero offset shifts physical indices."""
    rho = _sparse_rho(3, seed=13)
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W_off = _wigner_laguerre(rho, xvec, yvec, sqrt(2), parallel=False, offset=1)
    W_off_par = _wigner_laguerre(rho, xvec, yvec, sqrt(2), parallel=True, offset=1)
    assert W_off.shape == (4, 4)
    np.testing.assert_allclose(W_off, W_off_par, rtol=1e-10, atol=1e-12)
    W_dense_off = _wigner_laguerre(rho.to('dense'), xvec, yvec, sqrt(2), parallel=False, offset=1)
    np.testing.assert_allclose(W_off, W_dense_off, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_laguerre_sparse_via_public_wigner_s7_6():
    """Public wigner(method='laguerre') on a sparse density matrix matches dense."""
    rho = _sparse_rho(3, seed=17)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_sparse = wigner(rho, xvec, yvec, method='laguerre')
    W_dense = wigner(rho.to('dense'), xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-10, atol=1e-12)
    W_iter = wigner(rho, xvec, yvec, method='iterative')
    np.testing.assert_allclose(W_sparse, W_iter, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_wigner_clenshaw_sparse_vs_dense_s7_7():
    """Clenshaw sparse and dense paths must agree for a complex density matrix."""
    rho = _complex_rho_s7(4, seed=29)
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-10, atol=1e-12)
    W_dense_off = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=1)
    W_sparse_off = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=1)
    np.testing.assert_allclose(W_dense_off, W_sparse_off, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_bra_matches_ket_s7_8():
    """wigner on a bra must equal wigner on the corresponding ket."""
    ket = _complex_ket_s7(3, seed=31)
    bra = ket.dag()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_ket = wigner(ket, xvec, yvec, method='clenshaw')
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_fourier_operator_and_bra_s7_9():
    """_wigner_fourier handles operator and bra inputs consistently."""
    ket = _complex_ket_s7(3, seed=37)
    rho = ket2dm(ket)
    xvec = np.linspace(-2, 2, 7)
    W_ket, y_ket = _wigner_fourier(ket, xvec)
    W_bra, y_bra = _wigner_fourier(ket.dag(), xvec)
    W_op, y_op = _wigner_fourier(rho, xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(W_ket, W_op, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(y_ket, y_bra, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(y_ket, y_op, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wig_laguerre_val_lengths_s7_10():
    """_wig_laguerre_val must handle coefficient arrays of length 1, 2 and >2."""
    x = np.linspace(0, 4, 9)
    c1 = np.array([2.5])
    out1 = _wig_laguerre_val(0, x, c1)
    np.testing.assert_allclose(out1, 2.5 * np.ones_like(x), rtol=1e-12, atol=1e-14)
    c2 = np.array([1.0, 2.0])
    out2 = _wig_laguerre_val(0, x, c2)
    expected2 = 1.0 - 2.0 * (1.0 - x) / np.sqrt(1.0)
    np.testing.assert_allclose(out2, expected2, rtol=1e-12, atol=1e-14)
    c3 = np.array([0.5, 1.0, 1.5])
    out3 = _wig_laguerre_val(2, x, c3)
    assert out3.shape == x.shape
    assert np.all(np.isfinite(out3))
    c4 = np.array([0.1, 0.2, 0.3, 0.4])
    out4 = _wig_laguerre_val(3, x, c4)
    assert out4.shape == x.shape
    assert np.all(np.isfinite(out4))

def test_qsc_noobs_r2_osc_eigen_single_level_s7_11():
    """_osc_eigen with N=1 returns the ground-state Gaussian only."""
    pnts = np.linspace(-2, 2, 11)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 11)
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(A[0], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_qfunc_class_vs_function_ket_and_rho_s7_12():
    """QFunc class and qfunc function must agree for ket and density matrix."""
    ket = _complex_ket_s7(3, seed=43)
    rho = ket2dm(ket)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q_ket_func = qfunc(ket, xvec, yvec)
    Q_ket_cls = QFunc(xvec, yvec)(ket)
    np.testing.assert_allclose(Q_ket_func, Q_ket_cls, rtol=1e-10, atol=1e-12)
    Q_rho_func = qfunc(rho, xvec, yvec)
    Q_rho_cls = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_rho_func, Q_rho_cls, rtol=1e-10, atol=1e-12)
    assert np.all(Q_ket_func >= -1e-12)

def test_qsc_noobs_r2_qfunc_memory_fallback_warns_s7_13():
    """qfunc warns and falls back to iterative when memory is insufficient."""
    rho = _complex_rho_s7(3, seed=47)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    with pytest.warns(UserWarning):
        Q_low = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    Q_high = qfunc(rho, xvec, yvec, precompute_memory=1024)
    np.testing.assert_allclose(Q_low, Q_high, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_qfunc_check_state_errors_s7_14():
    """_qfunc_check_state rejects invalid inputs with documented exceptions."""
    with pytest.raises(TypeError):
        _qfunc_check_state(np.eye(2))
    bad = Qobj(np.array([[1.0, 1.0], [0.0, 0.0]]), dims=[[2], [2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(bad)
    ket2 = Qobj(np.ones((4, 1)) / 2.0, dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(ket2)

def test_qsc_noobs_r2_qfunc_check_coordinates_errors_s7_15():
    """_qfunc_check_coordinates rejects scalar/None and non-1D inputs."""
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0, 2.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.ones(2))
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones(2), np.ones((2, 2)))

def test_qsc_noobs_r2_spin_q_function_and_wigner_consistency_s7_16():
    """spin_q_function and spin_wigner agree with direct formulas for a spin-1/2."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (5, 5)
    assert np.all(Q >= -1e-12)
    W, THETA_w, PHI_w = spin_wigner(rho, theta, phi)
    assert W.shape == (5, 5)
    np.testing.assert_allclose(THETA, THETA_w, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(PHI, PHI_w, rtol=1e-12, atol=1e-14)
    ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    Q_ket, _, _ = spin_q_function(ket, theta, phi)
    np.testing.assert_allclose(Q, Q_ket, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_rho_kq_trace_identity_s7_17():
    """_rho_kq for k=0, q=0 equals Tr(rho)/sqrt(2j+1)."""
    rho = _complex_rho_s7(3, seed=53)
    j = 1.0
    val = _rho_kq(rho, j, 0, 0)
    expected = np.trace(rho.full()) / np.sqrt(2 * j + 1)
    np.testing.assert_allclose(val, expected, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_rotation_matrix_unitarity_s7_18():
    """_rotation_matrix produces a unitary operator for generic angles."""
    theta, phi = (0.37, 0.73)
    U = _rotation_matrix(theta, phi, 0.5)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(abs(np.linalg.det(U)), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_angle_slice_transformations_s7_19():
    """_angle_slice applies the documented x/y/z angle transformations."""
    theta = np.array([[0.5, 1.0]])
    phi = np.array([[0.2, 0.4]])
    t_x, p_x = _angle_slice(np.array(['x']), theta.copy(), phi.copy())
    np.testing.assert_allclose(t_x, np.pi - theta, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(p_x, -phi, rtol=1e-12, atol=1e-14)
    t_y, p_y = _angle_slice(np.array(['y']), theta.copy(), phi.copy())
    np.testing.assert_allclose(t_y, np.pi - theta, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(p_y, np.pi - phi, rtol=1e-12, atol=1e-14)
    t_z, p_z = _angle_slice(np.array(['z']), theta.copy(), phi.copy())
    np.testing.assert_allclose(t_z, theta, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(p_z, phi + np.pi, rtol=1e-12, atol=1e-14)
