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

def _complex_ket(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(d=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_g2_r1_wigner_methods_agree_complex_ket_s5_1():
    psi = _complex_ket(d=3, seed=7)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lg = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-07)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W_cl) * dx * dy
    assert abs(integral - 1.0) < 0.15

def test_g2_r1_wigner_linearity_mixed_state_s5_2():
    rho = _complex_rho(d=3, seed=13)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_rho = wigner(rho, xvec, yvec, method='clenshaw')
    evals, evecs = np.linalg.eigh(rho.full())
    W_sum = np.zeros_like(W_rho)
    for val, vec in zip(evals, evecs.T):
        if abs(val) < 1e-12:
            continue
        psi = Qobj(vec.reshape(-1, 1), dims=[[3], [1]])
        W_sum += val * wigner(psi, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_rho, W_sum, rtol=1e-06, atol=1e-07)

def test_g2_r1_wigner_bra_ket_adjoint_equivariance_s5_3():
    psi = _complex_ket(d=3, seed=17)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(psi.dag(), xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_g2_r1_wigner_offset_consistency_s5_4():
    rho = _complex_rho(d=3, seed=19)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W0 = wigner(rho, xvec, yvec, method='clenshaw', offset=0)
    W1 = wigner(rho, xvec, yvec, method='clenshaw', offset=1)
    assert not np.allclose(W0, W1, atol=1e-06)
    assert np.isrealobj(W0) and np.isrealobj(W1)

def test_g2_r1_qfunc_complex_ket_matches_direct_s5_5():
    psi = _complex_ket(d=3, seed=23)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q1 = qfunc(psi, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(psi)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)
    assert np.all(Q1 >= -1e-12)

def test_g2_r1_qfunc_mixed_state_linearity_s5_6():
    rho = _complex_rho(d=3, seed=29)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q_rho = qfunc(rho, xvec, yvec)
    evals, evecs = np.linalg.eigh(rho.full())
    Q_sum = np.zeros_like(Q_rho)
    for val, vec in zip(evals, evecs.T):
        if abs(val) < 1e-12:
            continue
        psi = Qobj(vec.reshape(-1, 1), dims=[[3], [1]])
        Q_sum += val * qfunc(psi, xvec, yvec)
    np.testing.assert_allclose(Q_rho, Q_sum, rtol=1e-06, atol=1e-07)

def test_g2_r1_spin_qfunc_complex_rho_normalization_s5_7():
    rng = np.random.default_rng(37)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[d], [d]])
    theta = np.linspace(0, np.pi, 21)
    phi = np.linspace(0, 2 * np.pi, 21)
    Q, THETA, PHI = spin_q_function(rho_q, theta, phi)
    assert np.isrealobj(Q)
    assert np.all(Q >= -1e-12)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    integrand = Q * np.sin(THETA)
    integral = np.sum(integrand) * dtheta * dphi
    expected = 4 * np.pi / (2 * 0.5 + 1)
    assert abs(integral - expected) / expected < 0.05

def test_g2_r1_wigner_transform_complex_ket_s5_8():
    rng = np.random.default_rng(41)
    d = 4
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    psi = Qobj(v.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    steps = 5
    W = wigner_transform(psi, 0.5, False, steps, [0, 0])
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)
    assert np.all(np.abs(W) < 10.0)

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket_s6(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s6(d=3, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_g2_r2_wigner_methods_agree_complex_ket_s6_1():
    psi = _complex_ket_s6(d=4, seed=11)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_it, W_lag, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_it, W_cl, rtol=1e-06, atol=1e-07)

def test_g2_r2_wigner_methods_agree_complex_rho_s6_2():
    rho = _complex_rho_s6(d=3, seed=13)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W_it = wigner(rho, xvec, yvec, method='iterative')
    W_lag = wigner(rho, xvec, yvec, method='laguerre')
    W_cl = wigner(rho, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_it, W_lag, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_it, W_cl, rtol=1e-06, atol=1e-07)

def test_g2_r2_wigner_fft_offset_returns_notimplemented_s6_3():
    psi = _complex_ket_s6(d=3, seed=19)
    xvec = np.linspace(-1.0, 1.0, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_g2_r2_wigner_invalid_method_raises_s6_4():
    psi = _complex_ket_s6(d=3, seed=23)
    xvec = np.linspace(-1.0, 1.0, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, method='not-a-method')

def test_g2_r2_wigner_invalid_state_type_raises_s6_5():
    xvec = np.linspace(-1.0, 1.0, 5)
    with pytest.raises((TypeError, AttributeError)):
        wigner('not-a-qobj', xvec)

def test_g2_r2_wigner_offset_consistency_s6_6():
    rho = _complex_rho_s6(d=3, seed=29)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W0 = wigner(rho, xvec, yvec, method='clenshaw', offset=0)
    W1 = wigner(rho, xvec, yvec, method='clenshaw', offset=1)
    assert not np.allclose(W0, W1, atol=1e-06)

def test_g2_r2_qfunc_ket_vs_rho_consistency_s6_7():
    psi = _complex_ket_s6(d=3, seed=31)
    rho = ket2dm(psi)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_rho = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-06, atol=1e-07)

def test_g2_r2_qfunc_class_matches_function_s6_8():
    rho = _complex_rho_s6(d=3, seed=37)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    Q_fn = qfunc(rho, xvec, yvec)
    Q_cls = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_fn, Q_cls, rtol=1e-06, atol=1e-07)

def test_g2_r2_qfunc_check_state_exceptions_s6_9():
    with pytest.raises(TypeError):
        _qfunc_check_state('not-a-qobj')
    bad = Qobj(np.eye(3) * 2.0, dims=[[3], [3]])
    with pytest.raises(ValueError):
        _qfunc_check_state(bad)
    tket = Qobj(np.ones((4, 1)) / 2.0, dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(tket)

def test_g2_r2_qfunc_check_coordinates_exceptions_s6_10():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.linspace(-1, 1, 5))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.linspace(-1, 1, 5), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.linspace(-1, 1, 5))

def test_g2_r2_rho_kq_trace_identity_s6_11():
    rho = _complex_rho_s6(d=3, seed=41)
    j = 1.0
    val = _rho_kq(rho, j, 0, 0)
    expected = np.trace(rho.full()) / np.sqrt(2 * j + 1)
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

def test_g2_r2_rotation_matrix_unitary_s6_12():
    theta = 0.37
    phi = 0.73
    U = _rotation_matrix(theta, phi, 0.5)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-10, atol=1e-12)

def test_g2_r2_angle_slice_involution_s6_13():
    theta = np.linspace(0.1, pi - 0.1, 4).reshape(1, 4)
    phi = np.linspace(0.0, 2 * pi, 4).reshape(1, 4)
    theta0 = theta.copy()
    phi0 = phi.copy()
    theta1, phi1 = _angle_slice(np.array(['x']), theta.copy(), phi.copy())
    theta2, phi2 = _angle_slice(np.array(['x']), theta1, phi1)
    np.testing.assert_allclose(theta2, theta0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(phi2, phi0, rtol=1e-12, atol=1e-12)

def test_g2_r2_osc_eigen_orthonormality_s6_14():
    x = np.linspace(-6.0, 6.0, 2001)
    A = _osc_eigen(4, x)
    dx = x[1] - x[0]
    gram = A @ A.T * dx
    np.testing.assert_allclose(gram, np.eye(4), rtol=0.0001, atol=0.0001)

def test_g2_r2_wig_laguerre_val_linear_in_c_s6_15():
    x = np.linspace(0.0, 3.0, 5)
    c1 = np.array([1.0, 0.5, 0.25])
    c2 = np.array([0.3, -0.2, 0.7])
    L = 2
    v1 = _wig_laguerre_val(L, x, c1)
    v2 = _wig_laguerre_val(L, x, c2)
    v12 = _wig_laguerre_val(L, x, c1 + c2)
    np.testing.assert_allclose(v12, v1 + v2, rtol=1e-10, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def _complex_ket_s7(d=3, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s7(d=3, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_g2_r2_wigner_transform_parity_hermitian_s7_1():
    for N in (2, 4):
        P = _parity(N, 0.5)
        np.testing.assert_allclose(P, P.conj().T, rtol=1e-10, atol=1e-12)
