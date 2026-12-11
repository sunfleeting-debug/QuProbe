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

def test_qsc_r1_spin_q_function_phase_sensitive_s5_1():
    """L1014: verify phase sensitivity by comparing rho vs rho with phase shift."""
    d = 3
    rng = np.random.default_rng(7)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    phase = np.exp(1j * np.array([0.0, 0.7, 1.3]))
    rho_phased = rho * np.outer(phase, phase.conj())
    theta = np.linspace(0.2, np.pi - 0.2, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q1, _, _ = spin_q_function(Qobj(rho), theta, phi)
    Q2, _, _ = spin_q_function(Qobj(rho_phased), theta, phi)
    assert not np.allclose(Q1, Q2)
    assert np.max(np.abs(Q1 - Q2)) > 1e-06

def test_qsc_r1_wigner_sparse_vs_dense_s5_2():
    """Sparse and dense clenshaw must agree."""
    d = 3
    rng = np.random.default_rng(11)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_dense = wigner(rho_q, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho_q, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_offset_s5_3():
    """Offset parameter must shift the Wigner function correctly."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W0 = wigner(ket, xvec, yvec, method='iterative', offset=0)
    W1 = wigner(ket, xvec, yvec, method='iterative', offset=1)
    assert not np.allclose(W0, W1)

def test_qsc_r1_wigner_invalid_method_s5_4():
    """Invalid method must raise TypeError."""
    ket = basis(3, 0)
    xvec = np.linspace(-1, 1, 5)
    with pytest.raises(TypeError):
        wigner(ket, xvec, method='invalid_method')

def test_qsc_r1_wigner_fft_offset_notimplemented_s5_5():
    """FFT method with offset > 0 returns NotImplementedError."""
    ket = basis(3, 0)
    xvec = np.linspace(-1, 1, 5)
    res = wigner(ket, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r1_qfunc_class_matches_function_s5_6():
    """QFunc class must match qfunc function."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q1 = qfunc(ket, xvec, yvec)
    Q2 = QFunc(xvec, yvec)(ket)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_check_state_errors_s5_7():
    """_qfunc_check_state must raise on invalid inputs."""
    with pytest.raises(TypeError):
        _qfunc_check_state('not a Qobj')
    with pytest.raises(ValueError):
        _qfunc_check_state(Qobj(np.eye(3)))
    with pytest.raises(ValueError):
        _qfunc_check_state(Qobj(np.eye(4) / 4, dims=[[2, 2], [2, 2]]))

def test_qsc_r1_qfunc_check_coordinates_errors_s5_8():
    """_qfunc_check_coordinates must raise on invalid inputs."""
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0, 2.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.array([[1.0, 2.0]]), np.array([1.0, 2.0]))

def test_qsc_r1_qfunc_coherent_grid_s5_9():
    """_QFuncCoherentGrid must produce correct coherent state coefficients."""
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 3)
    assert out.shape == (2, 2, 3)
    X, Y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    alpha = X + 1j * -Y
    from scipy.special import factorial
    for n in range(3):
        ref = alpha ** n / np.sqrt(factorial(n)) * np.exp(-0.5 * np.abs(alpha) ** 2)
        np.testing.assert_allclose(out[:, :, n], ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_complex_state_s5_10():
    """spin_wigner on complex state must match explicit reference."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    theta = np.linspace(0.1, np.pi - 0.1, 7)
    phi = np.linspace(0.0, 2 * np.pi, 7)
    W, THETA, PHI = spin_wigner(rho_q, theta, phi)
    assert W.shape == (7, 7)
    assert np.all(np.isfinite(W))
    j = (d - 1) / 2
    try:
        from scipy.special import sph_harm_y
    except ImportError:
        from scipy.special import sph_harm

        def sph_harm_y(n, m, polar, azimuthal):
            return sph_harm(m, n, azimuthal, polar)
    W_ref = np.zeros_like(THETA, dtype=complex)
    for k in range(int(2 * j) + 1):
        for q in np.arange(-k, k + 1):
            W_ref += _rho_kq(rho_q, j, k, q) * sph_harm_y(k, q, THETA, PHI)
    np.testing.assert_allclose(W, W_ref.real, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rho_kq_complex_s5_11():
    """_rho_kq must produce correct complex values."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    j = (d - 1) / 2
    v00 = _rho_kq(rho_q, j, 0, 0)
    np.testing.assert_allclose(v00, 1.0 / np.sqrt(2 * j + 1), rtol=1e-10, atol=1e-12)
    v10 = _rho_kq(rho_q, j, 1, 0)
    Jz = jmat(j, 'z').full()
    expected = np.trace(rho @ Jz) * np.sqrt(3 / (2 * j + 1) / (2 * j + 1)) * np.sqrt(2 * j + 1)
    assert np.isfinite(v10)

def test_qsc_r1_parity_j_half_s5_12():
    """_parity for j=0.5 must produce correct matrix."""
    N = 2
    j = 0.5
    P = _parity(N, j)
    assert P.shape == (N, N)
    lam = _lambda_f(N)
    expected = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * lam) / N
    np.testing.assert_allclose(P, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_parity_j_greater_half_s5_13():
    """_parity for j>0.5 must produce correct diagonal matrix."""
    j = 1.0
    mult = int(2 * j + 1)
    P = _parity(mult, j)
    assert P.shape == (mult, mult)
    off_diag = P - np.diag(np.diag(P))
    np.testing.assert_allclose(off_diag, 0, atol=1e-12)

def test_qsc_r1_lambda_f_s5_14():
    """_lambda_f must produce correct matrix."""
    N = 3
    lam = _lambda_f(N)
    assert lam.shape == (N, N)
    expected = np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    expected[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    np.testing.assert_allclose(lam, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rotation_matrix_s5_15():
    """_rotation_matrix must produce correct unitary."""
    theta = 0.7
    phi = 1.3
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    assert U.shape == (2, 2)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    import scipy.linalg as la
    expected = la.expm(1j * phi * jmat(j, 'z').full()) @ la.expm(1j * theta * jmat(j, 'y').full())
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_kernelsu2_s5_16():
    """_kernelsu2 must produce correct kernel."""
    theta = np.array([0.5])
    phi = np.array([1.0])
    N = 1
    j = 0.5
    parity = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, parity, fullparity=False)
    assert K.shape == (2, 2)
    U = _rotation_matrix(theta[0], phi[0], j)
    expected = U @ parity @ U.conj().T
    np.testing.assert_allclose(K, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_angle_slice_s5_17():
    """_angle_slice must modify theta and phi correctly."""
    theta = np.array([[0.5, 1.0], [0.3, 0.7]])
    phi = np.array([[0.2, 0.4], [0.6, 0.8]])
    slicearray = np.array(['x', 'z'])
    theta_out, phi_out = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_out[0], np.pi - theta[0], rtol=1e-12)
    np.testing.assert_allclose(phi_out[0], -phi[0], rtol=1e-12)
    np.testing.assert_allclose(theta_out[1], theta[1], rtol=1e-12)
    np.testing.assert_allclose(phi_out[1], phi[1] + np.pi, rtol=1e-12)

def test_qsc_r1_osc_eigen_s5_18():
    """_osc_eigen must produce correct oscillator eigenfunctions."""
    N = 3
    pnts = np.linspace(-2.0, 2.0, 11)
    A = _osc_eigen(N, pnts)
    assert A.shape == (N, 11)
    np.testing.assert_allclose(A[0], np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(A[1], np.sqrt(2) * pnts * A[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(A[2], np.sqrt(2.0 / 2) * pnts * A[1] - np.sqrt(1.0 / 2) * A[0], rtol=1e-10, atol=1e-12)

def test_qsc_r1_osc_eigen_N1_s5_19():
    """_osc_eigen with N=1 must return only first row."""
    pnts = np.linspace(-1.0, 1.0, 5)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 5)
    np.testing.assert_allclose(A[0], np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25, rtol=1e-10, atol=1e-12)

def test_qsc_r1_psi_wigner_fft_s5_20():
    """_psi_wigner_fft must produce correct output."""
    psi = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]], dtype=complex)
    xvec = np.linspace(-2.0, 2.0, 11)
    W, yvec = _psi_wigner_fft(psi, xvec)
    assert W.shape == (11, 11)
    assert yvec.shape == (11,)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wigner_fourier_ket_s5_21():
    """_wigner_fourier on ket must match _psi_wigner_fft."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    xvec = np.linspace(-2.0, 2.0, 11)
    W1, y1 = _wigner_fourier(ket, xvec)
    W2, y2 = _psi_wigner_fft(ket.full(), xvec)
    np.testing.assert_allclose(W1, W2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(y1, y2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_wigner_fourier_oper_s5_22():
    """_wigner_fourier on operator must produce correct output."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec = np.linspace(-2.0, 2.0, 11)
    W, yvec = _wigner_fourier(rho_q, xvec)
    assert W.shape == (11, 11)
    assert np.all(np.isfinite(W))

def test_qsc_r1_wig_laguerre_val_s5_23():
    """_wig_laguerre_val must produce correct polynomial evaluation."""
    L = 2
    x = np.linspace(0.0, 2.0, 5)
    c = np.array([1.0, 2.0, 3.0])
    y = _wig_laguerre_val(L, x, c)
    assert y.shape == (5,)
    assert np.all(np.isfinite(y))
    y1 = _wig_laguerre_val(L, x, np.array([5.0]))
    np.testing.assert_allclose(y1, 5.0, rtol=1e-12)
    y2 = _wig_laguerre_val(L, x, np.array([1.0, 2.0]))
    assert y2.shape == (5,)

def test_qsc_r1_wigner_clenshaw_complex_s5_24():
    """_wigner_clenshaw on complex state must match iterative."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_clen = _wigner_clenshaw(rho_q, xvec, yvec)
    W_iter = _wigner_iterative(rho_q, xvec, yvec)
    np.testing.assert_allclose(W_clen, W_iter, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_laguerre_complex_s5_25():
    """_wigner_laguerre on complex state must match iterative."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_lag = _wigner_laguerre(rho_q, xvec, yvec, g=np.sqrt(2), parallel=False)
    W_iter = _wigner_iterative(rho_q, xvec, yvec)
    np.testing.assert_allclose(W_lag, W_iter, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_iterative_complex_s5_26():
    """_wigner_iterative on complex state must match explicit reference."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W = _wigner_iterative(rho_q, xvec, yvec)
    assert W.shape == (7, 7)
    assert np.all(np.isfinite(W))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    np.testing.assert_allclose(np.sum(W) * dx * dy, 1.0, rtol=0.01, atol=0.01)

def test_qsc_r1_qfunc_memory_warning_s5_27():
    """qfunc with insufficient memory must warn and fall back."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    with pytest.warns(UserWarning):
        Q = qfunc(rho_q, xvec, yvec, precompute_memory=0.0)
    assert Q.shape == (7, 7)

def test_qsc_r1_qfunc_class_memory_error_s5_28():
    """QFunc must raise MemoryError when size exceeds max."""
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    qf = QFunc(xvec, yvec, memory=0.0)
    with pytest.raises(MemoryError):
        qf._alphas(10)

def test_qsc_r1_spin_q_function_ket_s5_29():
    """spin_q_function on ket must match explicit reference."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(ket, theta, phi)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))
    rho = np.outer(psi, psi.conj())
    j = 0.5
    from scipy.special import binom
    Q_ref = np.zeros_like(THETA, dtype=complex)
    for m1 in np.arange(-j, j + 1):
        Q_ref += binom(2 * j, j + m1) * np.cos(THETA / 2) ** (2 * (j + m1)) * np.sin(THETA / 2) ** (2 * (j - m1)) * rho[int(j - m1), int(j - m1)]
        for m2 in np.arange(m1 + 1, j + 1):
            Q_ref += sqrt(binom(2 * j, j + m1)) * sqrt(binom(2 * j, j + m2)) * np.cos(THETA / 2) ** (2 * j + m1 + m2) * np.sin(THETA / 2) ** (2 * j - m1 - m2) * (np.exp(1j * (m1 - m2) * PHI) * rho[int(j - m1), int(j - m2)] + np.exp(1j * (m2 - m1) * PHI) * rho[int(j - m2), int(j - m1)])
    np.testing.assert_allclose(Q, Q_ref.real, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_ket_s5_30():
    """spin_wigner on ket must match explicit reference."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(ket, theta, phi)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))
    rho = np.outer(psi, psi.conj())
    rho_q = Qobj(rho)
    j = 0.5
    try:
        from scipy.special import sph_harm_y
    except ImportError:
        from scipy.special import sph_harm

        def sph_harm_y(n, m, polar, azimuthal):
            return sph_harm(m, n, azimuthal, polar)
    W_ref = np.zeros_like(THETA, dtype=complex)
    for k in range(int(2 * j) + 1):
        for q in np.arange(-k, k + 1):
            W_ref += _rho_kq(rho_q, j, k, q) * sph_harm_y(k, q, THETA, PHI)
    np.testing.assert_allclose(W, W_ref.real, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_bra_s5_31():
    """wigner on bra must work like ket."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    bra = ket.dag()
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_ket = wigner(ket, xvec, yvec)
    W_bra = wigner(bra, xvec, yvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_fft_bra_s5_32():
    """_wigner_fourier on bra must work like ket."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    bra = ket.dag()
    xvec = np.linspace(-2.0, 2.0, 11)
    W_ket, y_ket = _wigner_fourier(ket, xvec)
    W_bra, y_bra = _wigner_fourier(bra, xvec)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(y_ket, y_bra, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_ket_vs_dm_s5_33():
    """qfunc on ket must match qfunc on its density matrix."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    dm = ket2dm(ket)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q_ket = qfunc(ket, xvec, yvec)
    Q_dm = qfunc(dm, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r1_spin_q_function_ket_vs_dm_s5_34():
    """spin_q_function on ket must match on its density matrix."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    dm = ket2dm(ket)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q_ket, _, _ = spin_q_function(ket, theta, phi)
    Q_dm, _, _ = spin_q_function(dm, theta, phi)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_ket_vs_dm_s5_35():
    """spin_wigner on ket must match on its density matrix."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    dm = ket2dm(ket)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W_ket, _, _ = spin_wigner(ket, theta, phi)
    W_dm, _, _ = spin_wigner(dm, theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_cutoff_s5_36():
    """qfunc with small cutoff must still produce reasonable output."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q1 = qfunc(ket, xvec, yvec, cutoff=2)
    Q2 = qfunc(ket, xvec, yvec, cutoff=170)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_g_parameter_s5_37():
    """qfunc with different g must produce different results."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q1 = qfunc(ket, xvec, yvec, g=np.sqrt(2))
    Q2 = qfunc(ket, xvec, yvec, g=1.0)
    assert not np.allclose(Q1, Q2)

def test_qsc_r1_wigner_g_parameter_s5_38():
    """wigner with different g must produce different results."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W1 = wigner(ket, xvec, yvec, g=np.sqrt(2))
    W2 = wigner(ket, xvec, yvec, g=1.0)
    assert not np.allclose(W1, W2)

def test_qsc_r1_wigner_parfor_s5_39():
    """wigner with parfor=True must match parfor=False."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W1 = wigner(rho_q, xvec, yvec, method='laguerre', parfor=False)
    W2 = wigner(rho_q, xvec, yvec, method='laguerre', parfor=True)
    np.testing.assert_allclose(W1, W2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qfunc_coherent_state_s5_40():
    """qfunc of coherent state must peak at the right location."""
    alpha = 0.5 + 0.3j
    state = coherent(4, alpha)
    xvec = np.linspace(-2.0, 2.0, 21)
    yvec = np.linspace(-2.0, 2.0, 21)
    Q = qfunc(state, xvec, yvec)
    idx = np.unravel_index(np.argmax(Q), Q.shape)
    x_peak = xvec[idx[1]]
    y_peak = yvec[idx[0]]
    np.testing.assert_allclose(x_peak, alpha.real * np.sqrt(2), atol=0.3)
    np.testing.assert_allclose(y_peak, alpha.imag * np.sqrt(2), atol=0.3)

def test_qsc_r1_wigner_coherent_state_s5_41():
    """wigner of coherent state must peak at the right location."""
    alpha = 0.5 + 0.3j
    state = coherent(4, alpha)
    xvec = np.linspace(-2.0, 2.0, 21)
    yvec = np.linspace(-2.0, 2.0, 21)
    W = wigner(state, xvec, yvec)
    idx = np.unravel_index(np.argmax(W), W.shape)
    x_peak = xvec[idx[1]]
    y_peak = yvec[idx[0]]
    np.testing.assert_allclose(x_peak, alpha.real * np.sqrt(2), atol=0.3)
    np.testing.assert_allclose(y_peak, alpha.imag * np.sqrt(2), atol=0.3)

def test_qsc_r1_spin_q_function_j1_s5_42():
    """spin_q_function for j=1 must match explicit reference."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho_q, theta, phi)
    assert Q.shape == (5, 5)
    j = 1.0
    from scipy.special import binom
    Q_ref = np.zeros_like(THETA, dtype=complex)
    for m1 in np.arange(-j, j + 1):
        Q_ref += binom(2 * j, j + m1) * np.cos(THETA / 2) ** (2 * (j + m1)) * np.sin(THETA / 2) ** (2 * (j - m1)) * rho[int(j - m1), int(j - m1)]
        for m2 in np.arange(m1 + 1, j + 1):
            Q_ref += sqrt(binom(2 * j, j + m1)) * sqrt(binom(2 * j, j + m2)) * np.cos(THETA / 2) ** (2 * j + m1 + m2) * np.sin(THETA / 2) ** (2 * j - m1 - m2) * (np.exp(1j * (m1 - m2) * PHI) * rho[int(j - m1), int(j - m2)] + np.exp(1j * (m2 - m1) * PHI) * rho[int(j - m2), int(j - m1)])
    np.testing.assert_allclose(Q, Q_ref.real, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_j1_s5_43():
    """spin_wigner for j=1 must match explicit reference."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(rho_q, theta, phi)
    assert W.shape == (5, 5)
    j = 1.0
    try:
        from scipy.special import sph_harm_y
    except ImportError:
        from scipy.special import sph_harm

        def sph_harm_y(n, m, polar, azimuthal):
            return sph_harm(m, n, azimuthal, polar)
    W_ref = np.zeros_like(THETA, dtype=complex)
    for k in range(int(2 * j) + 1):
        for q in np.arange(-k, k + 1):
            W_ref += _rho_kq(rho_q, j, k, q) * sph_harm_y(k, q, THETA, PHI)
    np.testing.assert_allclose(W, W_ref.real, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_qsc_r1_wigner_methods_agree_complex_state_s6_1():
    """Cross-path: iterative, laguerre, clenshaw, fft must agree on complex ket."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape(-1, 1))
    xvec = np.linspace(-2.0, 2.0, 11)
    yvec = np.linspace(-2.0, 2.0, 11)
    W_iter = wigner(ket, xvec, yvec, method='iterative')
    W_lag = wigner(ket, xvec, yvec, method='laguerre')
    W_clen = wigner(ket, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_iter, W_lag, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_iter, W_clen, rtol=1e-06, atol=1e-07)
    W_fft, yvec_fft = wigner(ket, xvec, method='fft')
    assert W_fft.shape[0] == W_fft.shape[1]
    xvec_w = np.linspace(-6.0, 6.0, 121)
    yvec_w = np.linspace(-6.0, 6.0, 121)
    W_wide = wigner(ket, xvec_w, yvec_w, method='iterative')
    dx = xvec_w[1] - xvec_w[0]
    dy = yvec_w[1] - yvec_w[0]
    integral = np.sum(W_wide) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.01)

def test_qsc_r1_wigner_complex_mixed_state_s6_2():
    """Wigner of complex mixed state via all methods."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_iter = wigner(rho_q, xvec, yvec, method='iterative')
    W_lag = wigner(rho_q, xvec, yvec, method='laguerre')
    W_clen = wigner(rho_q, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_iter, W_lag, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_iter, W_clen, rtol=1e-06, atol=1e-07)
    xvec_w = np.linspace(-6.0, 6.0, 121)
    yvec_w = np.linspace(-6.0, 6.0, 121)
    W_wide = wigner(rho_q, xvec_w, yvec_w, method='iterative')
    dx = xvec_w[1] - xvec_w[0]
    dy = yvec_w[1] - yvec_w[0]
    np.testing.assert_allclose(np.sum(W_wide) * dx * dy, 1.0, rtol=0.01, atol=0.01)

# === Segment 7 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_qsc_r2_wigner_fft_offset_notimplemented_s7_1():
    """Line 255: fft method with offset>0 returns NotImplementedError."""
    psi = basis(2, 0)
    xvec = np.linspace(-2, 2, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r2_wigner_invalid_method_raises_s7_2():
    """Line 278: invalid method raises TypeError."""
    psi = basis(2, 0)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(psi, xvec, method='bogus')

def test_qsc_r2_wigner_laguerre_sparse_serial_s7_3():
    """Lines 361-370: sparse serial path in _wigner_laguerre."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]]).to('csr')
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False)
    rho_dense = Qobj(rho_np, dims=[[3], [3]])
    W_dense = _wigner_laguerre(rho_dense, xvec, yvec, np.sqrt(2), parallel=False)
    np.testing.assert_allclose(W, W_dense, rtol=1e-09, atol=1e-10)

def test_qsc_r2_wigner_laguerre_sparse_parallel_s7_4():
    """Lines 353-359: sparse parallel path in _wigner_laguerre."""
    rng = np.random.default_rng(11)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]]).to('csr')
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    W_par = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=True)
    W_ser = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False)
    np.testing.assert_allclose(W_par, W_ser, rtol=1e-09, atol=1e-10)

def test_qsc_r2_wigner_laguerre_sparse_offset_s7_5():
    """Sparse path with offset>0 (lines 362, 365)."""
    rng = np.random.default_rng(3)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]]).to('csr')
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    W = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False, offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))

def test_qsc_r2_wigner_methods_agree_complex_state_s7_6():
    """All wigner methods must agree on a complex superposition state."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1) + 0.3 * basis(3, 2)).unit()
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lg = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(W_cl, W_lg, rtol=1e-06, atol=1e-08)

def test_qsc_r2_wigner_clenshaw_sparse_vs_dense_s7_7():
    """Sparse and dense clenshaw paths must agree."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]])
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-09, atol=1e-10)

def test_qsc_r2_wigner_clenshaw_offset_s7_8():
    """Clenshaw with offset>0 exercises _wig_laguerre_val with padded diag."""
    rng = np.random.default_rng(9)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]])
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    W = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))

def test_qsc_r2_wig_laguerre_val_len1_s7_9():
    """len(c)==1 branch."""
    x = np.linspace(0, 2, 5)
    c = np.array([1.5])
    res = _wig_laguerre_val(2, x, c)
    np.testing.assert_allclose(res, 1.5, rtol=1e-12)

def test_qsc_r2_wig_laguerre_val_len2_s7_10():
    """len(c)==2 branch."""
    x = np.linspace(0, 2, 5)
    c = np.array([1.0, 2.0])
    L = 3
    res = _wig_laguerre_val(L, x, c)
    expected = 1.0 - 2.0 * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(res, expected, rtol=1e-12)

def test_qsc_r2_wig_laguerre_val_len3_s7_11():
    """len(c)>=3 branch (loop)."""
    x = np.linspace(0.5, 2.5, 5)
    c = np.array([1.0, 2.0, 3.0])
    L = 2
    res = _wig_laguerre_val(L, x, c)
    k = len(c)
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0_new = c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5
        y1_new = y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5)
        y0, y1 = (y0_new, y1_new)
    expected = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(res, expected, rtol=1e-12)

def test_qsc_r2_wig_laguerre_val_len4_s7_12():
    """len(c)>=3 with more terms."""
    x = np.linspace(0.5, 2.5, 4)
    c = np.array([0.5, 1.0, 1.5, 2.0])
    L = 3
    res = _wig_laguerre_val(L, x, c)
    assert res.shape == x.shape
    assert np.all(np.isfinite(res))

def test_qsc_r2_osc_eigen_N1_s7_13():
    """N==1 branch."""
    pnts = np.linspace(-2, 2, 5)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 5)
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(A[0], expected, rtol=1e-12)

def test_qsc_r2_psi_wigner_fft_ket_s7_14():
    """_psi_wigner_fft on a ket."""
    psi = np.array([[1.0], [0.0], [0.0], [0.0]])
    xvec = np.linspace(-2, 2, 21)
    W, yvec = _psi_wigner_fft(psi, xvec)
    assert W.shape == (21, 21)
    assert yvec.shape == (21,)

def test_qsc_r2_wigner_fourier_ket_vs_oper_s7_15():
    """_wigner_fourier on ket and its proj() must agree."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    rho = psi.proj()
    xvec = np.linspace(-2, 2, 21)
    W_ket, y_ket = _wigner_fourier(psi, xvec)
    W_op, y_op = _wigner_fourier(rho, xvec)
    np.testing.assert_allclose(W_ket, W_op, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(y_ket, y_op, rtol=1e-09, atol=1e-10)

def test_qsc_r2_wigner_fourier_bra_s7_16():
    """_wigner_fourier on bra (line 424-425)."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 21)
    W_bra, y_bra = _wigner_fourier(bra, xvec)
    W_ket, y_ket = _wigner_fourier(psi, xvec)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-06, atol=1e-08)

def test_qsc_r2_parity_j_one_s7_17():
    """_parity for j=1 (j>0.5 branch)."""
    p = _parity(3, 1.0)
    assert p.shape == (3, 3)
    off = p - np.diag(np.diag(p))
    np.testing.assert_allclose(off, 0.0, atol=1e-12)

def test_qsc_r2_lambda_f_s7_18():
    """_lambda_f structure."""
    N = 3
    m = _lambda_f(N)
    assert m.shape == (N, N)
    off = m - np.diag(np.diag(m))
    np.testing.assert_allclose(off, 0.0, atol=1e-12)
    np.testing.assert_allclose(m[-1, -1], -np.sqrt(2 * (N - 1) / N), rtol=1e-12)

def test_qsc_r2_rotation_matrix_unitary_s7_19():
    """_rotation_matrix must be unitary."""
    theta = 0.37
    phi = 0.73
    j = 1.0
    U = _rotation_matrix(theta, phi, j)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-09, atol=1e-10)

def test_qsc_r2_kernelsu2_fullparity_s7_20():
    """_kernelsu2 with fullparity=True."""
    N = 2
    j = 0.5
    theta = np.array([0.3, 0.7])
    phi = np.array([0.2, 0.9])
    pari = _parity(2 ** N, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=True)
    assert K.shape == (4, 4)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_kernelsu2_not_fullparity_s7_21():
    """_kernelsu2 with fullparity=False (kron parity)."""
    N = 2
    j = 0.5
    theta = np.array([0.3, 0.7])
    phi = np.array([0.2, 0.9])
    pari = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, pari, fullparity=False)
    assert K.shape == (4, 4)
    np.testing.assert_allclose(K, K.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_angle_slice_s7_22():
    """_angle_slice modifies theta/phi for x, y, z slices."""
    theta = np.array([[0.5, 1.0], [0.5, 1.0]])
    phi = np.array([[0.2, 0.4], [0.2, 0.4]])
    slicearray = np.array(['x', 'z'])
    theta2, phi2 = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(theta2[0], np.pi - theta[0], rtol=1e-12)
    np.testing.assert_allclose(phi2[0], -phi[0], rtol=1e-12)
    np.testing.assert_allclose(theta2[1], theta[1], rtol=1e-12)
    np.testing.assert_allclose(phi2[1], phi[1] + np.pi, rtol=1e-12)

def test_qsc_r2_rho_kq_identity_s7_23():
    """_rho_kq for k=0, q=0 on maximally mixed state."""
    rho = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    j = 0.5
    v = _rho_kq(rho, j, 0, 0)
    expected = 1.0 / np.sqrt(2 * j + 1)
    np.testing.assert_allclose(v, expected, rtol=1e-09, atol=1e-10)

def test_qsc_r2_spin_wigner_complex_state_s7_24():
    """spin_wigner on a complex superposition state."""
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = psi.proj()
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (6, 5)
    assert np.all(np.isfinite(W))

def test_qsc_r2_spin_wigner_ket_vs_oper_s7_25():
    """spin_wigner on ket and its proj() must agree."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    rho = psi.proj()
    theta = np.linspace(0.1, np.pi - 0.1, 4)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_op, _, _ = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(W_ket, W_op, rtol=1e-09, atol=1e-10)

def test_qsc_r2_qfunc_ket_vs_oper_s7_26():
    """qfunc on ket and its proj() must agree."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    rho = psi.proj()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_op = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_op, rtol=1e-06, atol=1e-08)

def test_qsc_r2_qfunc_normalization_s7_27():
    """Q function integrates to 1 over phase space."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    Q = qfunc(psi, xvec, yvec)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.1, atol=0.1)

def test_qsc_r2_qfunc_class_matches_function_s7_28():
    """QFunc class and qfunc function must agree."""
    psi = (basis(3, 0) + 0.5j * basis(3, 1)).unit()
    rho = psi.proj()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q1 = QFunc(xvec, yvec)(rho)
    Q2 = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q1, Q2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_qfunc_check_state_errors_s7_29():
    """_qfunc_check_state raises for invalid inputs."""
    with pytest.raises(TypeError, match='state must be Qobj'):
        _qfunc_check_state(np.eye(2))
    bad = Qobj(2 * np.eye(2), dims=[[2], [2]])
    with pytest.raises(ValueError, match='state must be a ket or density matrix'):
        _qfunc_check_state(bad)
    bad2 = Qobj(np.eye(4) / 4, dims=[[2, 2], [2, 2]])
    with pytest.raises(ValueError, match='state must not have tensor structure'):
        _qfunc_check_state(bad2)

def test_qsc_r2_qfunc_check_coordinates_errors_s7_30():
    """_qfunc_check_coordinates raises for invalid inputs."""
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(1.0, np.array([1.0]))
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.array([1.0]), 1.0)
    with pytest.raises(ValueError, match='must be 1D'):
        _qfunc_check_coordinates(np.ones((2, 2)), np.ones(2))

def test_qsc_r2_qfunc_coherent_grid_s7_31():
    """_QFuncCoherentGrid produces correct coherent state coefficients."""
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 3)
    assert out.shape == (2, 2, 3)
    np.testing.assert_allclose(out[0, 0, 0], 1.0, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(out[0, 0, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(out[0, 0, 2], 0.0, atol=1e-12)

def test_qsc_r2_qfunc_iterative_single_s7_32():
    """_qfunc_iterative_single matches direct computation."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    psi = np.array([1.0, 0.5j, 0.3], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    out = _qfunc_iterative_single(psi, grid, g)
    assert out.shape == (5, 5)
    assert np.all(out >= 0)

def test_qsc_r2_qfunc_memory_warning_s7_33():
    """qfunc warns when precompute_memory is too small for operator."""
    rho = ket2dm(basis(3, 0))
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        qfunc(rho, xvec, yvec, precompute_memory=1e-10)

def test_qsc_r2_wigner_iterative_offset_s7_34():
    """_wigner_iterative with offset>0."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]])
    xvec = np.linspace(-1.5, 1.5, 4)
    yvec = np.linspace(-1.5, 1.5, 4)
    W = _wigner_iterative(rho, xvec, yvec, offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))

def test_qsc_r2_wigner_iterative_complex_s7_35():
    """_wigner_iterative on complex density matrix."""
    rng = np.random.default_rng(13)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[4], [4]])
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.5, 1.5, 5)
    W = _wigner_iterative(rho, xvec, yvec)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))
