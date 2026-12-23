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
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(d=3, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_osc_eigen_matches_analytic_harmonic_oscillator_s5_1():
    N = 4
    x = np.linspace(-2.0, 2.0, 9)
    A = _osc_eigen(N, x)
    assert A.shape == (N, x.size)
    ref0 = np.exp(-x ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(A[0], ref0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(A[1], np.sqrt(2) * x * ref0, rtol=1e-12, atol=1e-12)
    ref2 = (2 * x ** 2 - 1) / np.sqrt(2) * ref0
    np.testing.assert_allclose(A[2], ref2, rtol=1e-12, atol=1e-12)
    ref3 = (2 * x ** 3 - 3 * x) / np.sqrt(3) * ref0
    np.testing.assert_allclose(A[3], ref3, rtol=1e-12, atol=1e-12)
    A1 = _osc_eigen(1, x)
    assert A1.shape == (1, x.size)
    np.testing.assert_allclose(A1[0], ref0, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_wig_laguerre_val_matches_genlaguerre_s5_2():
    x = np.linspace(0.0, 3.0, 7)
    L = 2
    c = np.array([1.0, 0.5, -0.25])
    out = _wig_laguerre_val(L, x, c)
    y0 = c[-2]
    y1 = c[-1]
    k = 3
    k -= 1
    y0_new = c[-3] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5
    y1_new = y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5)
    ref = y0_new - y1_new * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)
    out1 = _wig_laguerre_val(2, x, np.array([3.0]))
    np.testing.assert_allclose(out1, 3.0 - 0.0, rtol=1e-12, atol=1e-12)
    out2 = _wig_laguerre_val(2, x, np.array([1.0, 2.0]))
    ref2 = 1.0 - 2.0 * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(out2, ref2, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_wigner_methods_agree_on_complex_mixed_state_s5_3():
    rho = _complex_rho(d=3, seed=7)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_cl = _wigner_clenshaw(rho, xvec, yvec)
    W_it = _wigner_iterative(rho, xvec, yvec)
    W_lag = _wigner_laguerre(rho, xvec, yvec, sqrt(2), False)
    assert W_cl.shape == (7, 7)
    assert W_it.shape == (7, 7)
    assert W_lag.shape == (7, 7)
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_cl, W_lag, rtol=1e-06, atol=1e-07)
    assert np.isrealobj(W_cl)

def test_qsc_noobs_r1_wigner_clenshaw_sparse_matches_dense_s5_4():
    rho = _complex_rho(d=3, seed=11)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_laguerre_sparse_and_parallel_s5_5():
    rho = _complex_rho(d=3, seed=13)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_dense = _wigner_laguerre(rho, xvec, yvec, sqrt(2), False)
    W_sparse = _wigner_laguerre(rho.to('csr'), xvec, yvec, sqrt(2), False)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)
    W_par = _wigner_laguerre(rho.to('csr'), xvec, yvec, sqrt(2), True)
    np.testing.assert_allclose(W_dense, W_par, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_offset_shifts_fock_index_s5_6():
    rho = _complex_rho(d=3, seed=17)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W_off = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    rho_full = rho.full()
    shifted = np.zeros((4, 4), dtype=complex)
    shifted[1:, 1:] = rho_full
    rho_shifted = Qobj(shifted, dims=[[4], [4]])
    W_ref = _wigner_clenshaw(rho_shifted, xvec, yvec, offset=0)
    np.testing.assert_allclose(W_off, W_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_public_ket_and_bra_and_oper_agree_s5_7():
    psi = _complex_ket(d=3, seed=21)
    rho = psi.proj()
    xvec = np.linspace(-1.2, 1.2, 5)
    yvec = np.linspace(-1.2, 1.2, 5)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(psi.dag(), xvec, yvec, method='clenshaw')
    W_oper = wigner(rho, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_oper, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_bra, W_oper, rtol=1e-06, atol=1e-07)
    W_it = wigner(rho, xvec, yvec, method='iterative')
    W_lag = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_ket, W_it, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_ket, W_lag, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_public_fft_ket_and_oper_s5_8():
    psi = _complex_ket(d=3, seed=23)
    rho = psi.proj()
    xvec = np.linspace(-1.2, 1.2, 9)
    W_ket, yvec = wigner(psi, xvec, method='fft')
    W_oper, yvec2 = wigner(rho, xvec, method='fft')
    assert W_ket.shape == (xvec.size, xvec.size)
    np.testing.assert_allclose(yvec, yvec2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(W_ket, W_oper, rtol=1e-06, atol=1e-07)
    W_bra, _ = wigner(psi.dag(), xvec, method='fft')
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_fourier_ket_matches_psi_wigner_fft_s5_9():
    psi = _complex_ket(d=3, seed=27)
    xvec = np.linspace(-1.2, 1.2, 9)
    W1, y1 = _wigner_fourier(psi, xvec)
    W2, y2 = _psi_wigner_fft(psi.full(), xvec)
    np.testing.assert_allclose(W1, W2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y1, y2, rtol=1e-12, atol=1e-12)
    assert W1.shape == (9, 9)

def test_qsc_noobs_r1_qfunc_check_state_accepts_ket_and_dm_s5_10():
    psi = _complex_ket(d=3, seed=31)
    rho = _complex_rho(d=3, seed=31)
    assert _qfunc_check_state(psi) is psi
    assert _qfunc_check_state(rho) is rho

def test_qsc_noobs_r1_qfunc_check_state_rejects_bad_inputs_s5_11():
    with pytest.raises(TypeError):
        _qfunc_check_state(np.eye(3))
    A = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex)
    with pytest.raises(ValueError):
        _qfunc_check_state(Qobj(A, dims=[[2], [2]]))
    with pytest.raises(ValueError):
        _qfunc_check_state(Qobj(np.eye(2) * 2.0, dims=[[2], [2]]))
    psi_t = Qobj(np.array([1, 0, 0, 0], dtype=complex).reshape(4, 1), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(psi_t)

def test_qsc_noobs_r1_qfunc_check_coordinates_contract_s5_12():
    x = np.linspace(-1, 1, 5)
    y = np.linspace(-1, 1, 5)
    xo, yo = _qfunc_check_coordinates(x, y)
    assert xo.dtype == np.float64 and yo.dtype == np.float64
    np.testing.assert_allclose(xo, x)
    np.testing.assert_allclose(yo, y)
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, y)
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(x, None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), y)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(x, np.ones((2, 2)))

def test_qsc_noobs_r1_qfunc_coherent_grid_matches_explicit_coherent_states_s5_13():
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    g = sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 4)
    assert out.shape == (4, 4, 4)
    for iy, y in enumerate(yvec):
        for ix, x in enumerate(xvec):
            alpha = 0.5 * g * (x - 1j * y)
            pref = np.exp(-0.5 * abs(alpha) ** 2)
            ref = np.array([pref * alpha ** n / np.sqrt(factorial(n)) for n in range(4)])
            np.testing.assert_allclose(out[iy, ix], ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_qfunc_coherent_grid_start_and_cutoff_branch_s5_14():
    xvec = np.linspace(-0.5, 0.5, 3)
    yvec = np.linspace(-0.5, 0.5, 3)
    g = sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    s0 = grid._start(0)
    np.testing.assert_allclose(s0, grid.prefactor, rtol=1e-12, atol=1e-12)
    s2 = grid._start(2)
    np.testing.assert_allclose(s2, grid.grid ** 2 * grid.prefactor, rtol=1e-12, atol=1e-12)
    out = grid(0, 5, cutoff=2)
    assert out.shape == (3, 3, 5)
    for iy, y in enumerate(yvec):
        for ix, x in enumerate(xvec):
            alpha = 0.5 * g * (x - 1j * y)
            pref = np.exp(-0.5 * abs(alpha) ** 2)
            for n in range(2):
                ref = pref * alpha ** n / np.sqrt(factorial(n))
                np.testing.assert_allclose(out[iy, ix, n], ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_qfunc_class_ket_and_dm_agree_s5_15():
    psi = _complex_ket(d=3, seed=37)
    rho = psi.proj()
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    qf = QFunc(xvec, yvec)
    Q_ket = qf(psi)
    Q_dm = qf(rho)
    assert Q_ket.shape == (5, 5)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-06, atol=1e-07)
    assert np.all(Q_ket >= -1e-12)

def test_qsc_noobs_r1_qfunc_function_matches_class_and_iterative_s5_16():
    psi = _complex_ket(d=3, seed=41)
    rho = _complex_rho(d=3, seed=41)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_dm = qfunc(rho, xvec, yvec)
    Q_class = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_dm, Q_class, rtol=1e-06, atol=1e-07)
    Q_iter = qfunc(rho, xvec, yvec, precompute_memory=None)
    np.testing.assert_allclose(Q_dm, Q_iter, rtol=1e-06, atol=1e-07)
    Q_ket_iter = qfunc(psi, xvec, yvec, precompute_memory=None)
    np.testing.assert_allclose(Q_ket, Q_ket_iter, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qfunc_memory_warning_and_error_s5_17():
    rho = _complex_rho(d=3, seed=43)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    assert Q.shape == (5, 5)
    qf = QFunc(xvec, yvec, memory=1e-09)
    with pytest.raises(MemoryError):
        qf(rho)

def test_qsc_noobs_r1_spin_q_function_complex_ket_and_dm_s5_18():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    rho = psi.proj()
    theta = np.linspace(0.1, pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * pi, 5)
    Q_ket, TH, PH = spin_q_function(psi, theta, phi)
    Q_dm, TH2, PH2 = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(TH, TH2)
    np.testing.assert_allclose(PH, PH2)
    assert Q_ket.shape == (5, 5)
    assert np.all(Q_ket >= -1e-12)
    Q_bra, _, _ = spin_q_function(psi.dag(), theta, phi)
    np.testing.assert_allclose(Q_bra, Q_ket, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_spin_q_function_spin1_matches_explicit_s5_19():
    rho = Qobj(np.diag([0.0, 1.0, 0.0]), dims=[[3], [3]])
    theta = np.array([0.3, 1.2])
    phi = np.array([0.4, 2.1])
    Q, TH, PH = spin_q_function(rho, theta, phi)
    ref = 2 * np.cos(TH / 2) ** 2 * np.sin(TH / 2) ** 2
    np.testing.assert_allclose(Q, ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_spin_wigner_complex_state_real_and_ket_dm_agree_s5_20():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    rho = psi.proj()
    theta = np.linspace(0.1, pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * pi, 5)
    W_ket, TH, PH = spin_wigner(psi, theta, phi)
    W_dm, TH2, PH2 = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(TH, TH2)
    np.testing.assert_allclose(PH, PH2)
    assert W_ket.shape == (5, 5)
    assert np.isrealobj(W_ket)
    W_bra, _, _ = spin_wigner(psi.dag(), theta, phi)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_spin_wigner_spin1_matches_explicit_multipole_s5_21():
    rho = _complex_rho(d=3, seed=59)
    theta = np.linspace(0.2, pi - 0.2, 4)
    phi = np.linspace(0.0, 2 * pi, 4)
    W, TH, PH = spin_wigner(rho, theta, phi)
    j = 1.0
    from scipy.special import sph_harm_y
    W_ref = np.zeros_like(TH, dtype=complex)
    for k in range(3):
        for q in range(-k, k + 1):
            W_ref += _rho_kq(rho, j, k, q) * sph_harm_y(k, q, TH, PH)
    np.testing.assert_allclose(W, W_ref.real, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_rotation_matrix_is_unitary_and_complex_s5_22():
    theta = 0.37
    phi = 0.73
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    assert U.shape == (2, 2)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(U.imag)) > 0.001
    ref = la.expm(1j * phi * jmat(j, 'z').full()) @ la.expm(1j * theta * jmat(j, 'y').full())
    np.testing.assert_allclose(U, ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_angle_slice_modifies_theta_phi_s5_23():
    theta = np.array([[0.5, 1.0], [0.5, 1.0]])
    phi = np.array([[0.2, 0.4], [0.2, 0.4]])
    sl = np.array(['x', 'z'], dtype=str)
    th, ph = _angle_slice(sl, theta.copy(), phi.copy())
    np.testing.assert_allclose(th[0], pi - theta[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph[0], -phi[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(th[1], theta[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph[1], phi[1] + pi, rtol=1e-12, atol=1e-12)
    theta2 = np.array([[0.5, 1.0]])
    phi2 = np.array([[0.2, 0.4]])
    th2, ph2 = _angle_slice(np.array(['y'], dtype=str), theta2.copy(), phi2.copy())
    np.testing.assert_allclose(th2[0], pi - theta2[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph2[0], pi - phi2[0], rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_kernelsu2_fullparity_and_partial_s5_24():
    theta = np.array([0.37, 0.73])
    phi = np.array([0.11, 0.29])
    j = 0.5
    N = 2
    pari_full = _parity(2 ** N, j)
    K_full = _kernelsu2(theta, phi, N, j, pari_full, fullparity=True)
    assert K_full.shape == (4, 4)
    np.testing.assert_allclose(K_full, K_full.conj().T, rtol=1e-10, atol=1e-12)
    pari_single = _parity(2, j)
    K_part = _kernelsu2(theta, phi, N, j, pari_single, fullparity=False)
    assert K_part.shape == (4, 4)
    np.testing.assert_allclose(K_part, K_part.conj().T, rtol=1e-10, atol=1e-12)
    U = np.kron(_rotation_matrix(theta[0], phi[0], j), _rotation_matrix(theta[1], phi[1], j))
    ref = U @ np.kron(pari_single, pari_single) @ U.conj().T
    np.testing.assert_allclose(K_part, ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_wigner_transform_fullparity_two_spins_s5_25():
    psi1 = np.array([0.6, 0.8 * np.exp(1j * pi / 3)])
    psi2 = np.array([0.8, 0.6 * np.exp(1j * pi / 5)])
    psi = Qobj(np.kron(psi1, psi2).reshape(4, 1), dims=[[4], [1]])
    steps = 3
    slicearray = ['z', 'z']
    W = wigner_transform(psi, 0.5, True, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from scipy.special import genlaguerre, factorial
import scipy.sparse as sp
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket_s6(d=4, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s6(d=4, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s6(d=4, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_wigner_transform_bra_branch_and_fullparity_s6_1():
    """Bra input goes through proj() as well; fullparity=True exercises the
    sun**N parity path."""
    psi = _complex_ket_s6(d=2, seed=7)
    bra = psi.dag()
    steps = 3
    W_bra = wigner_transform(bra, 0.5, True, steps, ['x'])
    W_ket = wigner_transform(psi, 0.5, True, steps, ['x'])
    assert W_bra.shape == (steps, steps)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_transform_invalid_type_raises_s6_2():
    """Line 78-79: non ket/oper/bra Qobj must raise TypeError."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    assert sup.type == 'super'
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_transform(sup, 0.5, False, 2, ['z'])

def test_qsc_noobs_r2_wigner_invalid_type_raises_s6_3():
    """Line 250-251: wigner must reject a superoperator Qobj with TypeError."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    assert sup.type == 'super'
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner(sup, xvec)

def test_qsc_noobs_r2_wigner_invalid_method_raises_s6_4():
    """Line 277-279: unknown method raises TypeError."""
    psi = _complex_ket_s6(d=3, seed=11)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(psi, xvec, method='not-a-method')

def test_qsc_noobs_r2_wigner_fft_offset_not_implemented_s6_5():
    """Line 254-258: fft method with offset > 0 returns NotImplementedError."""
    psi = _complex_ket_s6(d=3, seed=13)
    xvec = np.linspace(-2, 2, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_noobs_r2_wigner_laguerre_sparse_serial_s6_6():
    """Lines 361-370: sparse density matrix, serial (parallel=False) path.
    Must match the dense Laguerre evaluation exactly."""
    rho = _complex_rho_s6(d=4, seed=21)
    rho_sparse = rho.to('csr')
    assert sp.issparse(rho_sparse.data.as_scipy())
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_dense = _wigner_laguerre(rho, xvec, yvec, g=sqrt(2), parallel=False)
    W_sparse = _wigner_laguerre(rho_sparse, xvec, yvec, g=sqrt(2), parallel=False)
    assert W_sparse.shape == (5, 5)
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-10, atol=1e-12)
    W_iter = _wigner_iterative(rho, xvec, yvec, g=sqrt(2))
    np.testing.assert_allclose(W_sparse, W_iter, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_wigner_laguerre_sparse_parallel_s6_7():
    """Lines 353-359: sparse density matrix, parallel=True path."""
    rho = _complex_rho_s6(d=4, seed=23)
    rho_sparse = rho.to('csr')
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W_serial = _wigner_laguerre(rho_sparse, xvec, yvec, g=sqrt(2), parallel=False)
    W_par = _wigner_laguerre(rho_sparse, xvec, yvec, g=sqrt(2), parallel=True)
    assert W_par.shape == (4, 4)
    np.testing.assert_allclose(W_par, W_serial, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_laguerre_sparse_offset_s6_8():
    """Sparse Laguerre with offset > 0 exercises the m_phys/n_phys shift."""
    rho = _complex_rho_s6(d=4, seed=27)
    rho_sparse = rho.to('csr')
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W_dense = _wigner_laguerre(rho, xvec, yvec, g=sqrt(2), parallel=False, offset=1)
    W_sparse = _wigner_laguerre(rho_sparse, xvec, yvec, g=sqrt(2), parallel=False, offset=1)
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_laguerre_sparse_diagonal_only_s6_9():
    """Sparse matrix with only diagonal entries exercises the m == n branch
    (line 366-368) without off-diagonal terms."""
    diag = np.array([0.2, 0.3, 0.25, 0.25], dtype=complex)
    rho = Qobj(np.diag(diag), dims=[[4], [4]]).to('csr')
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W_sparse = _wigner_laguerre(rho, xvec, yvec, g=sqrt(2), parallel=False)
    W_dense = _wigner_laguerre(Qobj(np.diag(diag), dims=[[4], [4]]), xvec, yvec, g=sqrt(2), parallel=False)
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_clenshaw_sparse_matches_dense_s6_10():
    """Clenshaw sparse path must match dense path for a complex density matrix."""
    rho = _complex_rho_s6(d=4, seed=37)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_clenshaw_offset_matches_iterative_s6_11():
    """Clenshaw with offset > 0 must match iterative with the same offset."""
    rho = _complex_rho_s6(d=4, seed=41)
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W_clen = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    W_iter = _wigner_iterative(rho, xvec, yvec, offset=1)
    np.testing.assert_allclose(W_clen, W_iter, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_wigner_bra_input_matches_ket_s6_12():
    """A bra input must produce the same Wigner function as its ket."""
    psi = _complex_ket_s6(d=3, seed=43)
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_fourier_operator_branch_s6_13():
    """_wigner_fourier on an operator (density matrix) must match the ket
    result for a pure state."""
    psi = _complex_ket_s6(d=3, seed=47)
    rho = psi.proj()
    xvec = np.linspace(-2, 2, 5)
    W_ket, yvec = _wigner_fourier(psi, xvec)
    W_rho, yvec2 = _wigner_fourier(rho, xvec)
    np.testing.assert_allclose(yvec, yvec2, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(W_rho, W_ket, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_wigner_fourier_bra_branch_s6_14():
    """_wigner_fourier on a bra must dag() it and match the ket result."""
    psi = _complex_ket_s6(d=3, seed=53)
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 5)
    W_ket, yvec = _wigner_fourier(psi, xvec)
    W_bra, yvec2 = _wigner_fourier(bra, xvec)
    np.testing.assert_allclose(yvec, yvec2, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_wig_laguerre_val_length_branches_s6_15():
    """Exercise all three length branches of _wig_laguerre_val."""
    x = np.linspace(0, 4, 11)
    y1 = _wig_laguerre_val(2, x, np.array([1.5]))
    np.testing.assert_allclose(y1, 1.5 * np.ones_like(x), rtol=1e-12, atol=1e-14)
    c2 = np.array([1.0, 2.0])
    y2 = _wig_laguerre_val(2, x, c2)
    expected2 = c2[0] - c2[1] * (2 + 1 - x) * (2 + 1) ** (-0.5)
    np.testing.assert_allclose(y2, expected2, rtol=1e-12, atol=1e-14)
    c3 = np.array([0.5, 1.0, 2.0, 0.3])
    y3 = _wig_laguerre_val(2, x, c3)
    assert y3.shape == x.shape
    assert np.all(np.isfinite(y3))

def test_qsc_noobs_r2_osc_eigen_single_mode_s6_16():
    """_osc_eigen with N == 1 returns the ground-state Gaussian only."""
    pnts = np.linspace(-2, 2, 7)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 7)
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(A[0], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_qfunc_ket_vs_density_matrix_s6_17():
    """qfunc on a ket and on its density matrix must agree."""
    psi = _complex_ket_s6(d=4, seed=59)
    rho = psi.proj()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_rho = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_qfunc_memory_fallback_warns_s6_18():
    """When precompute_memory is too small for a density matrix, qfunc must
    warn and fall back to the iterative algorithm, matching the QFunc result."""
    rho = _complex_rho_s6(d=4, seed=61)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q_ref = QFunc(xvec, yvec)(rho)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        Q_iter = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    np.testing.assert_allclose(Q_iter, Q_ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_qfunc_check_state_errors_s6_19():
    """_qfunc_check_state must reject non-Qobj, non-ket/dm, and tensor states."""
    with pytest.raises(TypeError, match='state must be Qobj'):
        _qfunc_check_state(np.eye(2))
    A = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='ket or density matrix'):
        _qfunc_check_state(A)
    psi = Qobj(np.array([1, 0, 0, 0], dtype=complex).reshape(4, 1), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError, match='must not have tensor structure'):
        _qfunc_check_state(psi)

def test_qsc_noobs_r2_qfunc_check_coordinates_errors_s6_20():
    """_qfunc_check_coordinates must reject scalars, None, and non-1D arrays."""
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.array([1.0]), None)
    with pytest.raises(ValueError, match='must be 1D'):
        _qfunc_check_coordinates(np.ones((2, 2)), np.ones(2))

def test_qsc_noobs_r2_qfunc_coherent_grid_cutoff_branch_s6_21():
    """_QFuncCoherentGrid with cutoff smaller than the requested range exercises
    the asymptotic branch (lines 701-709)."""
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, g=sqrt(2))
    out = grid(0, 6, cutoff=3)
    assert out.shape == (3, 3, 6)
    assert np.all(np.isfinite(out))
    alpha = grid.grid
    for n in range(3):
        expected = alpha ** n * grid.prefactor / np.sqrt(factorial(n))
        np.testing.assert_allclose(out[:, :, n], expected, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_qfunc_iterative_single_cutoff_branch_s6_22():
    """_qfunc_iterative_single with cutoff < vector length exercises the
    asymptotic tail branch (lines 857-864)."""
    psi = _complex_ket_s6(d=6, seed=67)
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, g=sqrt(2))
    out = _qfunc_iterative_single(psi.full().ravel(), grid, g=sqrt(2), cutoff=3)
    assert out.shape == (3, 3)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0)

def test_qsc_noobs_r2_spin_q_function_ket_and_dm_agree_s6_23():
    """spin_q_function on a ket and its density matrix must agree."""
    psi = _complex_ket_s6(d=3, seed=71)
    rho = psi.proj()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q_ket, TH, PH = spin_q_function(psi, theta, phi)
    Q_rho, TH2, PH2 = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(TH, TH2, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(PH, PH2, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_spin_wigner_ket_and_dm_agree_s6_24():
    """spin_wigner on a ket and its density matrix must agree."""
    psi = _complex_ket_s6(d=3, seed=73)
    rho = psi.proj()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W_ket, TH, PH = spin_wigner(psi, theta, phi)
    W_rho, TH2, PH2 = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(TH, TH2, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(PH, PH2, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(W_ket, W_rho, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_rho_kq_trace_identity_s6_25():
    """For k=0, q=0, _rho_kq must equal Tr(rho)/sqrt(2j+1)."""
    rho = _complex_rho_s6(d=3, seed=79)
    j = 1.0
    val = _rho_kq(rho, j, 0, 0)
    expected = np.trace(rho.full()) / np.sqrt(2 * j + 1)
    np.testing.assert_allclose(val, expected, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_angle_slice_all_axes_s6_26():
    """_angle_slice must handle x, y, z slices correctly."""
    theta = np.linspace(0, np.pi, 4)[None, :]
    phi = np.linspace(0, 2 * np.pi, 4)[None, :]
    th_x, ph_x = _angle_slice(np.array(['x']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_x, np.pi - theta, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ph_x, -phi, rtol=1e-12, atol=1e-14)
    th_y, ph_y = _angle_slice(np.array(['y']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_y, np.pi - theta, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ph_y, np.pi - phi, rtol=1e-12, atol=1e-14)
    th_z, ph_z = _angle_slice(np.array(['z']), theta.copy(), phi.copy())
    np.testing.assert_allclose(th_z, theta, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ph_z, phi + np.pi, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_wigner_transform_multi_particle_s6_27():
    """wigner_transform on a 2-qubit (N=2) state exercises the kron loop."""
    psi = Qobj(np.array([1, 0, 0, np.exp(1j * np.pi / 3)]).reshape(4, 1) / sqrt(2), dims=[[2, 2], [1, 1]])
    steps = 3
    W = wigner_transform(psi, 0.5, False, steps, ['z', 'z'])
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))
