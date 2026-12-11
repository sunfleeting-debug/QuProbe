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

def test_fceg_r1_wigner_methods_agree_complex_ket_s5_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W_cl = wigner(ket, xvec, yvec, method='clenshaw')
    W_it = wigner(ket, xvec, yvec, method='iterative')
    W_lg = wigner(ket, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(W_cl.imag)) < 1e-10

def test_fceg_r1_wigner_dm_matches_pure_ket_s5_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W_ket = wigner(ket, xvec, yvec, method='clenshaw')
    W_dm = wigner(rho, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-06, atol=1e-07)

def test_fceg_r1_wigner_random_mixed_cross_method_s5_3():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_cl = wigner(rho_q, xvec, yvec, method='clenshaw')
    W_lg = wigner(rho_q, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-07)

def test_fceg_r1_wigner_normalization_pure_state_s5_4():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    W = wigner(ket, xvec, yvec, method='clenshaw')
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.001)

def test_fceg_r1_qfunc_mixed_vs_pure_sum_s5_5():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q_ket = qfunc(ket, xvec, yvec)
    Q_dm = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-06, atol=1e-07)

def test_fceg_r1_spin_qfunc_analytic_s5_6():
    rho = ket2dm(basis(2, 0))
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    Q_ref = np.cos(THETA / 2) ** 2
    np.testing.assert_allclose(Q, Q_ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_osc_eigen_orthonormal_s5_7():
    N = 4
    pnts = np.linspace(-8, 8, 2001)
    A = _osc_eigen(N, pnts)
    dp = pnts[1] - pnts[0]
    gram = A @ A.T * dp
    np.testing.assert_allclose(gram, np.eye(N), rtol=0.0001, atol=0.0001)

def test_fceg_r1_wig_laguerre_val_direct_s5_8():
    L = 0
    x = np.array([0.5, 1.0, 2.0])
    c = np.array([1.0, 0.5])
    val = _wig_laguerre_val(L, x, c)
    ref = c[0] - c[1] * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(val, ref, rtol=1e-10, atol=1e-12)

def test_fceg_r1_qfunc_check_state_contract_s5_9():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    assert _qfunc_check_state(ket) is ket
    assert _qfunc_check_state(rho) is rho
    with pytest.raises(TypeError):
        _qfunc_check_state(np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        bad = Qobj(np.eye(2) * 2.0, dims=[[2], [2]])
        _qfunc_check_state(bad)
    with pytest.raises(ValueError):
        tket = Qobj(np.kron(psi, psi).reshape(-1, 1), dims=[[2, 2], [1, 1]])
        _qfunc_check_state(tket)

def test_fceg_r1_qfunc_check_coordinates_contract_s5_10():
    x = np.linspace(-1, 1, 5)
    y = np.linspace(-1, 1, 5)
    xo, yo = _qfunc_check_coordinates(x, y)
    np.testing.assert_allclose(xo, x)
    np.testing.assert_allclose(yo, y)
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(0.5, y)
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(x, None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), y)

def test_fceg_r1_qfunc_coherent_grid_values_s5_11():
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 2)
    alpha = 0.5 * g * (xvec + 1j * yvec)
    a0 = np.exp(-0.5 * np.abs(alpha) ** 2)
    a1 = a0 * alpha
    np.testing.assert_allclose(out[0, :, 0], a0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[0, :, 1], a1, rtol=1e-06, atol=1e-07)

def test_fceg_r1_rho_kq_analytic_s5_12():
    rho = ket2dm(basis(2, 0))
    j = 0.5
    val = _rho_kq(rho, j, 0, 0)
    np.testing.assert_allclose(val, 1.0 / np.sqrt(2), rtol=1e-06, atol=1e-07)

def test_fceg_r1_parity_jhalf_s5_13():
    N = 2
    j = 0.5
    P = _parity(N, j)
    lam = _lambda_f(N)
    ref = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * lam) / N
    np.testing.assert_allclose(P, ref, rtol=1e-10, atol=1e-12)

def test_fceg_r1_rotation_matrix_unitary_s5_14():
    theta = 0.37
    phi = 0.73
    j = 1.0
    U = _rotation_matrix(theta, phi, j)
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_fceg_r1_kernelsu2_hermitian_s5_15():
    N = 1
    j = 0.5
    theta = np.array([0.37])
    phi = np.array([0.73])
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=False)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-06, atol=1e-07)

def test_fceg_r1_wigner_transform_spin_half_s5_16():
    psi = basis(2, 0)
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 0.5, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.max(np.abs(W.imag)) < 1e-10

def test_fceg_r1_wigner_transform_invalid_type_s5_17():
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 3, ['z'])

def test_fceg_r1_wigner_invalid_method_s5_18():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-1, 1, 5)
    yvec = np.linspace(-1, 1, 5)
    with pytest.raises(TypeError):
        wigner(ket, xvec, yvec, method='nonexistent')

def test_fceg_r1_wigner_invalid_state_type_s5_19():
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    xvec = np.linspace(-1, 1, 5)
    yvec = np.linspace(-1, 1, 5)
    with pytest.raises(TypeError):
        wigner(sup, xvec, yvec)

def test_fceg_r1_wigner_fft_offset_not_implemented_s5_20():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-1, 1, 5)
    res = wigner(ket, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_fceg_r1_wigner_iterative_offset_s5_21():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W0 = _wigner_iterative(rho_q, xvec, yvec, offset=0)
    W1 = _wigner_iterative(rho_q, xvec, yvec, offset=1)
    assert np.max(np.abs(W0.imag)) < 1e-10
    assert np.max(np.abs(W1.imag)) < 1e-10
    assert not np.allclose(W0, W1)

def test_fceg_r1_wigner_clenshaw_sparse_dense_s5_22():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho_q, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho_q, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_fceg_r1_psi_wigner_fft_vs_wigner_fourier_s5_23():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2, 2, 11)
    W1, y1 = _psi_wigner_fft(psi.reshape(-1, 1), xvec)
    W2, y2 = _wigner_fourier(ket, xvec)
    np.testing.assert_allclose(W1, W2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(y1, y2, rtol=1e-06, atol=1e-07)

def test_fceg_r1_wigner_fft_shape_s5_24():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    xvec = np.linspace(-2, 2, 11)
    A = _osc_eigen(2, xvec * np.sqrt(2) / np.sqrt(2))
    xpsi = np.dot(psi.reshape(1, -1), A)
    W, p = _wigner_fft(xpsi, xvec)
    assert W.shape[0] == W.shape[1]
    assert p.shape[0] == W.shape[1]

def test_fceg_r1_qfunc_class_vs_function_s5_25():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q1 = qfunc(rho, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)

def test_fceg_r1_qfunc_memory_error_s5_26():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    qf = QFunc(xvec, yvec, memory=1e-10)
    with pytest.raises(MemoryError):
        qf(rho)

def test_fceg_r1_qfunc_no_precompute_s5_27():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q1 = qfunc(rho, xvec, yvec, precompute_memory=None)
    Q2 = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)

def test_fceg_r1_qfunc_small_memory_warns_s5_28():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-10)
    Q_ref = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q, Q_ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_qfunc_check_state_non_herm_s5_29():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    op = Qobj(A, dims=[[2], [2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(op)

def test_fceg_r1_qfunc_check_coordinates_2d_s5_30():
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.ones(2))
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones(2), np.ones((2, 2)))

def test_fceg_r1_qfunc_coherent_grid_cutoff_s5_31():
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 3, cutoff=1)
    assert out.shape == (1, 2, 3)
    alpha = 0.5 * g * (xvec + 1j * yvec)
    a0 = np.exp(-0.5 * np.abs(alpha) ** 2)
    np.testing.assert_allclose(out[0, :, 0], a0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_qfunc_iterative_single_cutoff_s5_32():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out_full = _qfunc_iterative_single(psi, grid, g, cutoff=170)
    out_cut = _qfunc_iterative_single(psi, grid, g, cutoff=2)
    np.testing.assert_allclose(out_full, out_cut, rtol=1e-06, atol=1e-07)

def test_fceg_r1_rho_kq_j1_s5_33():
    rho = ket2dm(basis(3, 1))
    j = 1.0
    val = _rho_kq(rho, j, 1, 0)
    np.testing.assert_allclose(val, 0.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_parity_j1_s5_34():
    N = 3
    j = 1.0
    P = _parity(N, j)
    assert P.shape == (3, 3)
    assert np.max(np.abs(P.imag)) < 1e-10
    off_diag = P - np.diag(np.diag(P))
    np.testing.assert_allclose(off_diag, 0.0, rtol=1e-10, atol=1e-12)

def test_fceg_r1_lambda_f_s5_35():
    N = 2
    lam = _lambda_f(N)
    ref = np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    ref[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    np.testing.assert_allclose(lam, ref, rtol=1e-10, atol=1e-12)

def test_fceg_r1_kernelsu2_fullparity_hermitian_s5_36():
    N = 1
    j = 0.5
    theta = np.array([0.37])
    phi = np.array([0.73])
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=True)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-06, atol=1e-07)

def test_fceg_r1_wigner_transform_fullparity_s5_37():
    psi = basis(2, 0)
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 0.5, True, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.max(np.abs(W.imag)) < 1e-10

def test_fceg_r1_wigner_bra_input_s5_38():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    bra = ket.dag()
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W_ket = wigner(ket, xvec, yvec, method='clenshaw')
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_fceg_r1_wigner_fft_bra_input_s5_39():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    bra = ket.dag()
    xvec = np.linspace(-2, 2, 11)
    W_ket, y_ket = _wigner_fourier(ket, xvec)
    W_bra, y_bra = _wigner_fourier(bra, xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(y_ket, y_bra, rtol=1e-06, atol=1e-07)

def test_fceg_r1_wigner_fft_operator_input_s5_40():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = ket2dm(ket)
    xvec = np.linspace(-2, 2, 11)
    W_ket, y_ket = _wigner_fourier(ket, xvec)
    W_rho, y_rho = _wigner_fourier(rho, xvec)
    np.testing.assert_allclose(W_ket, W_rho, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(y_ket, y_rho, rtol=1e-06, atol=1e-07)

def test_fceg_r1_osc_eigen_n1_s5_41():
    pnts = np.linspace(-2, 2, 11)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 11)
    ref = np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25
    np.testing.assert_allclose(A[0], ref, rtol=1e-10, atol=1e-12)

def test_fceg_r1_wig_laguerre_val_single_s5_42():
    L = 0
    x = np.array([0.5, 1.0])
    c = np.array([2.0])
    val = _wig_laguerre_val(L, x, c)
    np.testing.assert_allclose(val, 2.0, rtol=1e-10, atol=1e-12)

def test_fceg_r1_wig_laguerre_val_two_s5_43():
    L = 0
    x = np.array([0.5, 1.0])
    c = np.array([1.0, 0.5])
    val = _wig_laguerre_val(L, x, c)
    ref = c[0] - c[1] * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(val, ref, rtol=1e-10, atol=1e-12)

def test_fceg_r1_wig_laguerre_val_three_s5_44():
    L = 1
    x = np.array([0.5, 1.0])
    c = np.array([1.0, 0.5, 0.25])
    val = _wig_laguerre_val(L, x, c)
    assert np.all(np.isfinite(val))
    assert np.max(np.abs(val.imag)) < 1e-10

def test_fceg_r1_wigner_clenshaw_offset_s5_45():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W0 = _wigner_clenshaw(rho_q, xvec, yvec, offset=0)
    W1 = _wigner_clenshaw(rho_q, xvec, yvec, offset=1)
    assert W0.shape == W1.shape
    assert not np.allclose(W0, W1)

def test_fceg_r1_wigner_laguerre_offset_s5_46():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W0 = _wigner_laguerre(rho_q, xvec, yvec, g=np.sqrt(2), parallel=False, offset=0)
    W1 = _wigner_laguerre(rho_q, xvec, yvec, g=np.sqrt(2), parallel=False, offset=1)
    assert W0.shape == W1.shape
    assert not np.allclose(W0, W1)

def test_fceg_r1_wigner_laguerre_parallel_s5_47():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_serial = _wigner_laguerre(rho_q, xvec, yvec, g=np.sqrt(2), parallel=False)
    W_par = _wigner_laguerre(rho_q, xvec, yvec, g=np.sqrt(2), parallel=True)
    np.testing.assert_allclose(W_serial, W_par, rtol=1e-06, atol=1e-07)

def test_fceg_r1_wigner_iterative_offset1_s5_48():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = _wigner_iterative(rho_q, xvec, yvec, offset=1)
    assert W.shape == (7, 7)
    assert np.max(np.abs(W.imag)) < 1e-10

def test_fceg_r1_wigner_iterative_offset2_s5_49():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = _wigner_iterative(rho_q, xvec, yvec, offset=2)
    assert W.shape == (7, 7)
    assert np.max(np.abs(W.imag)) < 1e-10

def test_fceg_r1_wigner_clenshaw_offset2_s5_50():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = _wigner_clenshaw(rho_q, xvec, yvec, offset=2)
    assert W.shape == (7, 7)
    assert np.max(np.abs(W.imag)) < 1e-10

def test_fceg_r1_wigner_laguerre_offset2_s5_51():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = _wigner_laguerre(rho_q, xvec, yvec, g=np.sqrt(2), parallel=False, offset=2)
    assert W.shape == (7, 7)
    assert np.max(np.abs(W.imag)) < 1e-10

def test_fceg_r1_wigner_clenshaw_sparse_offset_s5_52():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_dense = _wigner_clenshaw(rho_q, xvec, yvec, sparse=False, offset=1)
    W_sparse = _wigner_clenshaw(rho_q, xvec, yvec, sparse=True, offset=1)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_fceg_r1_qfunc_check_state_bra_s5_53():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    bra = ket.dag()
    with pytest.raises(ValueError):
        _qfunc_check_state(bra)

def test_fceg_r1_qfunc_check_state_non_qobj_s5_54():
    with pytest.raises(TypeError):
        _qfunc_check_state([1.0, 0.0])

def test_fceg_r1_qfunc_check_coordinates_scalar_s5_55():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(0.5, np.ones(5))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.ones(5), 0.5)

def test_fceg_r1_qfunc_check_coordinates_none_s5_56():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(None, np.ones(5))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.ones(5), None)

def test_fceg_r1_qfunc_coherent_grid_first_s5_57():
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(1, 3)
    assert out.shape == (1, 2, 2)
    alpha = 0.5 * g * (xvec + 1j * yvec)
    a0 = np.exp(-0.5 * np.abs(alpha) ** 2)
    a1 = a0 * alpha
    np.testing.assert_allclose(out[0, :, 0], a1, rtol=1e-06, atol=1e-07)

def test_fceg_r1_qfunc_iterative_single_cutoff_large_s5_58():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = _qfunc_iterative_single(psi, grid, g, cutoff=100)
    out_full = _qfunc_iterative_single(psi, grid, g, cutoff=170)
    np.testing.assert_allclose(out, out_full, rtol=1e-06, atol=1e-07)

def test_fceg_r1_rho_kq_j1_k2_s5_59():
    rho = ket2dm(basis(3, 1))
    j = 1.0
    val = _rho_kq(rho, j, 2, 0)
    assert np.abs(val.imag) < 1e-10

def test_fceg_r1_rho_kq_j1_k1_q1_s5_60():
    rho = ket2dm(basis(3, 1))
    j = 1.0
    val = _rho_kq(rho, j, 1, 1)
    np.testing.assert_allclose(val, 0.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_parity_j1p5_s5_61():
    N = 4
    j = 1.5
    P = _parity(N, j)
    assert P.shape == (4, 4)
    assert np.max(np.abs(P.imag)) < 1e-10

def test_fceg_r1_lambda_f_n3_s5_62():
    N = 3
    lam = _lambda_f(N)
    ref = np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    ref[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    np.testing.assert_allclose(lam, ref, rtol=1e-10, atol=1e-12)

def test_fceg_r1_kernelsu2_n2_s5_63():
    N = 2
    j = 0.5
    theta = np.array([0.37, 0.73])
    phi = np.array([0.37, 0.73])
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=False)
    assert K.shape == (4, 4)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-06, atol=1e-07)

def test_fceg_r1_rotation_matrix_j1_s5_64():
    theta = 0.37
    phi = 0.73
    j = 1.0
    U = _rotation_matrix(theta, phi, j)
    assert U.shape == (3, 3)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(3), rtol=1e-06, atol=1e-07)

def test_fceg_r1_wigner_transform_j1_s5_65():
    psi = basis(3, 1)
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 1.0, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.max(np.abs(W.imag)) < 1e-10

def test_fceg_r1_wigner_transform_j1_fullparity_s5_66():
    psi = basis(3, 1)
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 1.0, True, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.max(np.abs(W.imag)) < 1e-10

def test_fceg_r1_wigner_transform_j1p5_s5_67():
    psi = basis(4, 1)
    steps = 5
    slicearray = ['z']
    W = wigner_transform(psi, 1.5, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.max(np.abs(W.imag)) < 1e-10

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket(d=4, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(d=4, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_fceg_r2_wigner_methods_agree_complex_ket_s6_1():
    psi = _complex_ket(4, seed=1)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lg = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(W_cl.imag)) < 1e-10

def test_fceg_r2_wigner_methods_agree_complex_rho_s6_2():
    rho = _complex_rho(4, seed=2)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W_cl = wigner(rho, xvec, yvec, method='clenshaw')
    W_it = wigner(rho, xvec, yvec, method='iterative')
    W_lg = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-07)

def test_fceg_r2_wigner_sparse_dense_agree_s6_3():
    rho = _complex_rho(4, seed=3)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_fceg_r2_wigner_fft_offset_returns_notimplemented_s6_4():
    psi = _complex_ket(4, seed=5)
    xvec = np.linspace(-2, 2, 9)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_fceg_r2_wigner_invalid_method_raises_s6_5():
    psi = _complex_ket(4, seed=6)
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    with pytest.raises(TypeError):
        wigner(psi, xvec, yvec, method='not-a-method')

def test_fceg_r2_wigner_invalid_state_type_raises_s6_6():
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    with pytest.raises(TypeError):
        wigner(sup, xvec, yvec)

def test_fceg_r2_qfunc_class_matches_functional_ket_s6_7():
    psi = _complex_ket(4, seed=7)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    Q1 = qfunc(psi, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(psi)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)

def test_fceg_r2_qfunc_class_matches_functional_rho_s6_8():
    rho = _complex_rho(4, seed=8)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    Q1 = qfunc(rho, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)

def test_fceg_r2_qfunc_check_state_errors_s6_9():
    with pytest.raises(TypeError):
        _qfunc_check_state(np.eye(2))
    ket2 = Qobj(np.array([[1.0], [0.0], [0.0], [0.0]]), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(ket2)
    bad = Qobj(2 * np.eye(2) / 2, dims=[[2], [2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(bad)

def test_fceg_r2_qfunc_check_coordinates_errors_s6_10():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.linspace(0, 1, 3))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.linspace(0, 1, 3), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.zeros((2, 2)), np.linspace(0, 1, 3))

def test_fceg_r2_spin_wigner_qfunc_consistency_s6_11():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(rho_q, theta, phi)
    Q, THETA2, PHI2 = spin_q_function(rho_q, theta, phi)
    assert W.shape == (6, 6)
    assert Q.shape == (6, 6)
    np.testing.assert_allclose(THETA, THETA2)
    np.testing.assert_allclose(PHI, PHI2)
    assert np.all(np.isfinite(W))
    assert np.all(np.isfinite(Q))

def test_fceg_r2_spin_wigner_ket_vs_dm_s6_12():
    rng = np.random.default_rng(12)
    v = rng.normal(size=2) + 1j * rng.normal(size=2)
    v /= np.linalg.norm(v)
    ket = Qobj(v.reshape(-1, 1), dims=[[2], [1]])
    dm = ket2dm(ket)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W_ket, _, _ = spin_wigner(ket, theta, phi)
    W_dm, _, _ = spin_wigner(dm, theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-06, atol=1e-07)

def test_fceg_r2_wigner_transform_invalid_state_raises_s6_13():
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 4, ['x'])

def test_fceg_r2_wig_laguerre_val_length_one_and_two_s6_14():
    x = np.linspace(0, 1, 5)
    y1 = _wig_laguerre_val(2, x, np.array([3.0]))
    np.testing.assert_allclose(y1, 3.0 * np.ones_like(x))
    y2 = _wig_laguerre_val(2, x, np.array([1.0, 2.0]))
    expected = 1.0 - 2.0 * (2 + 1 - x) * (2 + 1) ** (-0.5)
    np.testing.assert_allclose(y2, expected, rtol=1e-10, atol=1e-12)

def test_fceg_r2_osc_eigen_boundary_s6_15():
    pnts = np.linspace(-1, 1, 5)
    A1 = _osc_eigen(1, pnts)
    assert A1.shape == (1, 5)
    np.testing.assert_allclose(A1[0], np.exp(-pnts ** 2 / 2.0) / pi ** 0.25, rtol=1e-12, atol=1e-14)
    A2 = _osc_eigen(2, pnts)
    assert A2.shape == (2, 5)
    np.testing.assert_allclose(A2[1], np.sqrt(2) * pnts * A2[0], rtol=1e-12, atol=1e-14)

def test_fceg_r2_psi_wigner_fft_matches_wigner_fft_s6_16():
    psi = _complex_ket(4, seed=14)
    xvec = np.linspace(-2, 2, 9)
    W1, y1 = _psi_wigner_fft(psi.full(), xvec)
    W2, y2 = _wigner_fourier(psi, xvec)
    np.testing.assert_allclose(W1, W2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(y1, y2, rtol=1e-06, atol=1e-07)

def test_fceg_r2_wigner_fourier_bra_equals_ket_s6_17():
    psi = _complex_ket(4, seed=15)
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 9)
    W_ket, y_ket = _wigner_fourier(psi, xvec)
    W_bra, y_bra = _wigner_fourier(bra, xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(y_ket, y_bra, rtol=1e-06, atol=1e-07)

def test_fceg_r2_rho_kq_trace_normalization_s6_18():
    rng = np.random.default_rng(16)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    j = 1.0
    val = _rho_kq(rho_q, j, 0, 0)
    expected = np.trace(rho) / np.sqrt(2 * j + 1)
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket_s7(d=4, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s7(d=4, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_fceg_r2_wig_laguerre_val_matches_direct_poly_s7_1():
    x = np.linspace(0, 2, 6)
    c = np.array([1.0, 0.5, 0.25])
    y = _wig_laguerre_val(0, x, c)
    y0 = c[-2]
    y1 = c[-1]
    expected = y0 + y1 + y1 / 2.0 * x ** 2
    np.testing.assert_allclose(y, expected, rtol=1e-10, atol=1e-12)

def test_fceg_r2_spin_wigner_normalization_s7_2():
    rng = np.random.default_rng(17)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    theta = np.linspace(0, np.pi, 40)
    phi = np.linspace(0, 2 * np.pi, 40)
    W, THETA, PHI = spin_wigner(rho_q, theta, phi)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    integrand = W * np.sin(THETA)
    integral = np.sum(integrand) * dtheta * dphi
    expected = np.sqrt(4 * np.pi / (2 * 0.5 + 1))
    np.testing.assert_allclose(integral, expected, rtol=0.05, atol=0.05)
