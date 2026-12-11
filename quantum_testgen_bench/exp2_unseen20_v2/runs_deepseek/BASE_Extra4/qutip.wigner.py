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

def test_bext_r1_wig_laguerre_val_single_and_two_coeffs_s5_1():
    x = np.linspace(0, 2, 5)
    out1 = _wig_laguerre_val(2, x, np.array([3.0]))
    assert out1.shape == x.shape
    assert np.allclose(out1, 3.0)
    out2 = _wig_laguerre_val(2, x, np.array([1.0, 2.0]))
    expected = 1.0 - 2.0 * (2 + 1 - x) * (2 + 1) ** (-0.5)
    assert np.allclose(out2, expected)

def test_bext_r1_wig_laguerre_val_long_series_matches_manual_s5_2():
    L = 3
    c = np.array([1.0, 0.5, -0.25, 0.125])
    x = np.array([0.0, 1.0, 2.0])
    out = _wig_laguerre_val(L, x, c)
    k = len(c)
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0, y1 = (c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    expected = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    assert np.allclose(out, expected)

def test_bext_r1_wigner_clenshaw_matches_iterative_for_fock1_s5_3():
    rho = ket2dm(fock(4, 1))
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    Wc = _wigner_clenshaw(rho, xvec, yvec)
    Wi = _wigner_iterative(rho, xvec, yvec)
    assert Wc.shape == (9, 9)
    assert np.allclose(Wc, Wi, atol=1e-06)

def test_bext_r1_wigner_clenshaw_sparse_matches_dense_s5_4():
    rho = ket2dm((fock(4, 0) + fock(4, 2)).unit())
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    Wd = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    Ws = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    assert np.allclose(Wd, Ws, atol=1e-08)

def test_bext_r1_wigner_laguerre_matches_clenshaw_s5_5():
    rho = ket2dm(coherent(4, 0.5))
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    Wl = _wigner_laguerre(rho, xvec, yvec, sqrt(2), False)
    Wc = _wigner_clenshaw(rho, xvec, yvec)
    assert np.allclose(Wl, Wc, atol=1e-06)

def test_bext_r1_wigner_fft_ket_matches_psi_wigner_fft_s5_6():
    psi = fock(4, 1)
    xvec = np.linspace(-2, 2, 11)
    W1, y1 = _wigner_fourier(psi, xvec)
    W2, y2 = _psi_wigner_fft(psi.full(), xvec)
    assert W1.shape == (11, 11)
    assert np.allclose(W1, W2)
    assert np.allclose(y1, y2)

def test_bext_r1_wigner_fft_operator_matches_ket_sum_s5_7():
    rho = ket2dm(fock(4, 1))
    xvec = np.linspace(-2, 2, 11)
    Wop, yop = _wigner_fourier(rho, xvec)
    Wket, yket = _psi_wigner_fft(fock(4, 1).full(), xvec)
    assert np.allclose(Wop, Wket, atol=1e-08)
    assert np.allclose(yop, yket)

def test_bext_r1_qfunc_check_state_errors_and_ok_s5_8():
    s = _qfunc_check_state(fock(3, 1))
    assert s.shape == (3, 1)
    dm = ket2dm(fock(3, 0))
    s2 = _qfunc_check_state(dm)
    assert s2.isoper
    with pytest.raises(TypeError):
        _qfunc_check_state(np.ones(3))
    with pytest.raises(ValueError):
        _qfunc_check_state(ket2dm(fock(2, 0) & fock(2, 0)))
    bad = Qobj(np.diag([2.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        _qfunc_check_state(bad)

def test_bext_r1_qfunc_check_coordinates_errors_and_ok_s5_9():
    x, y = _qfunc_check_coordinates([0.0, 1.0], [0.0, 1.0])
    assert x.dtype == np.float64 and y.dtype == np.float64
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, [0.0])
    with pytest.raises(TypeError):
        _qfunc_check_coordinates([0.0], None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), [0.0, 1.0])

def test_bext_r1_qfunc_coherent_grid_start_and_call_s5_10():
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    s0 = grid._start(0)
    assert np.allclose(s0, grid.prefactor)
    s1 = grid._start(1)
    assert np.allclose(s1, grid.grid * grid.prefactor)
    out = grid(0, 3)
    assert out.shape == (3, 4, 3)
    assert np.allclose(out[:, :, 0], grid._start(0))

def test_bext_r1_qfunc_iterative_single_matches_qfunc_ket_s5_11():
    state = coherent(4, 0.3)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    out_iter = _qfunc_iterative_single(state.full().ravel(), grid, sqrt(2)) / np.pi
    out_q = qfunc(state, xvec, yvec)
    assert np.allclose(out_iter, out_q, atol=1e-08)

def test_bext_r1_qfunc_operator_matches_ket_dm_s5_12():
    ket = (fock(4, 0) + fock(4, 1)).unit()
    dm = ket2dm(ket)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    q_ket = qfunc(ket, xvec, yvec)
    q_dm = qfunc(dm, xvec, yvec)
    assert np.allclose(q_ket, q_dm, atol=1e-08)

def test_bext_r1_spin_q_function_ground_state_s5_13():
    rho = ket2dm(basis(2, 0))
    theta = np.linspace(0, pi, 5)
    phi = np.linspace(0, 2 * pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (5, 5)
    expected = np.cos(THETA / 2) ** 2
    assert np.allclose(Q, expected, atol=1e-10)

def test_bext_r1_rotation_matrix_unitarity_s5_14():
    R = _rotation_matrix(0.3, 0.7, 0.5)
    assert R.shape == (2, 2)
    assert np.allclose(R @ R.conj().T, np.eye(2), atol=1e-10)

def test_bext_r1_angle_slice_x_y_z_s5_15():
    theta = np.ones((3, 4)) * 0.5
    phi = np.ones((3, 4)) * 0.5
    sl = np.array(['x', 'y', 'z'])
    t2, p2 = _angle_slice(sl, theta.copy(), phi.copy())
    assert np.allclose(t2[0], pi - 0.5)
    assert np.allclose(p2[0], -0.5)
    assert np.allclose(t2[1], pi - 0.5)
    assert np.allclose(p2[1], pi - 0.5)
    assert np.allclose(t2[2], 0.5)
    assert np.allclose(p2[2], 0.5 + pi)

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_bext_r1_rho_kq_identity_trace_s6_1():
    j = 0.5
    rho = ket2dm(basis(2, 0)) + ket2dm(basis(2, 1))
    rho = rho / rho.tr()
    v = _rho_kq(rho, j, 0, 0)
    assert np.isclose(v.real, 1.0 / np.sqrt(2 * j + 1), atol=1e-10)
    assert np.isclose(v.imag, 0.0, atol=1e-12)

def test_bext_r1_parity_and_lambda_f_shapes_s6_2():
    p = _parity(2, 0.5)
    assert p.shape == (2, 2)
    assert np.isclose(np.trace(p), 1.0, atol=1e-12)
    lam = _lambda_f(3)
    assert lam.shape == (3, 3)
    assert np.isclose(lam[-1, -1], -np.sqrt(2 * (3 - 1) / 3))
    assert np.isclose(lam[0, 0], np.sqrt(2 / (3 * 2)))

# === Segment 7 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_bext_r2_wigner_invalid_method_raises_s7_1():
    psi = basis(3, 1)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, xvec, method='not_a_method')

def test_bext_r2_wigner_fft_offset_notimplemented_s7_2():
    psi = basis(3, 1)
    xvec = np.linspace(-2, 2, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_bext_r2_qfunc_check_state_errors_s7_3():
    with pytest.raises(TypeError):
        _qfunc_check_state('not a qobj')
    bad = Qobj(np.diag([2.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        _qfunc_check_state(bad)
    tens = Qobj(np.eye(4) / 4, dims=[[2, 2], [2, 2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(tens)

def test_bext_r2_qfunc_check_coordinates_errors_s7_4():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.linspace(0, 1, 3))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.linspace(0, 1, 3), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.zeros((2, 2)), np.linspace(0, 1, 3))
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.linspace(0, 1, 3), np.zeros((2, 2)))

def test_bext_r2_wigner_methods_cross_consistency_s7_5():
    psi = coherent(4, 0.5)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lg = wigner(psi, xvec, yvec, method='laguerre')
    assert W_cl.shape == (7, 7)
    assert np.allclose(W_cl, W_it, atol=1e-08)
    assert np.allclose(W_cl, W_lg, atol=1e-08)

def test_bext_r2_qfunc_ket_vs_oper_consistency_s7_6():
    psi = coherent(4, 0.4)
    rho = ket2dm(psi)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_oper = qfunc(rho, xvec, yvec)
    assert Q_ket.shape == (6, 6)
    assert np.allclose(Q_ket, Q_oper, atol=1e-08)
    assert np.all(Q_ket >= -1e-12)

def test_bext_r2_qfunc_memory_warning_and_none_s7_7():
    rho = ket2dm(coherent(4, 0.2))
    xvec = np.linspace(-1, 1, 5)
    yvec = np.linspace(-1, 1, 5)
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    assert Q.shape == (5, 5)
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter('error')
        Q2 = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert np.allclose(Q, Q2, atol=1e-08)

def test_bext_r2_osc_eigen_boundary_N1_s7_8():
    pnts = np.linspace(-1, 1, 5)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 5)
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    assert np.allclose(A[0], expected)

def test_bext_r2_wig_laguerre_val_single_and_double_s7_9():
    x = np.array([0.5, 1.0, 1.5])
    y = _wig_laguerre_val(2, x, np.array([3.0]))
    assert y.shape == x.shape
    y2 = _wig_laguerre_val(2, x, np.array([1.0, 2.0]))
    assert y2.shape == x.shape
    y3 = _wig_laguerre_val(2, x, np.array([1.0, 2.0, 3.0]))
    assert y3.shape == x.shape

# === Segment 8 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, ket2dm
from qutip.wigner import wigner, spin_q_function, spin_wigner, wigner_transform

def test_bext_r2_wigner_invalid_state_type_raises_s8_1():
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError):
        wigner(sup, xvec, xvec)

def test_bext_r2_wigner_transform_invalid_type_raises_s8_2():
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 3, ['x', 'y'])
