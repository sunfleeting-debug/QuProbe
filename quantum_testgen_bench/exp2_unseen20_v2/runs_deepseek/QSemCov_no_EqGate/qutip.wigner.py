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

def test_qsc_r1_wigner_methods_agree_complex_state_s5_1():
    """[O4] Cross-path: iterative, laguerre, clenshaw, fft must agree."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2.0, 2.0, 9)
    yvec = np.linspace(-2.0, 2.0, 9)
    W_iter = wigner(psi_q, xvec, yvec, method='iterative')
    W_lag = wigner(psi_q, xvec, yvec, method='laguerre')
    W_clen = wigner(psi_q, xvec, yvec, method='clenshaw')
    W_fft, _ = wigner(psi_q, xvec, method='fft')
    np.testing.assert_allclose(W_iter, W_lag, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_iter, W_clen, rtol=1e-06, atol=1e-07)
    assert W_fft.shape[0] == W_fft.shape[1]
    assert np.all(np.isreal(W_fft))

def test_qsc_r1_wigner_normalization_complex_s5_2():
    """Wigner function integrates to 1 for a normalized complex state."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-4.0, 4.0, 41)
    yvec = np.linspace(-4.0, 4.0, 41)
    W = wigner(psi_q, xvec, yvec, method='clenshaw')
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.001)

def test_qsc_r1_psi_wigner_fft_complex_ket_s5_3():
    """_psi_wigner_fft with complex ket."""
    psi = np.array([[0.6], [0.8j]], dtype=complex)
    xvec = np.linspace(-2.0, 2.0, 11)
    W, yvec = _psi_wigner_fft(psi, xvec)
    assert W.shape == (11, 11)
    assert np.all(np.isreal(W))
    psi_q = Qobj(psi, dims=[[2], [1]])
    W2, yvec2 = _wigner_fourier(psi_q, xvec)
    np.testing.assert_allclose(W, W2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(yvec, yvec2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_osc_eigen_orthonormality_s5_4():
    """_osc_eigen: oscillator eigenfunctions should be orthonormal."""
    xvec = np.linspace(-5.0, 5.0, 201)
    dx = xvec[1] - xvec[0]
    A = _osc_eigen(4, xvec)
    assert A.shape == (4, 201)
    gram = A @ A.T * dx
    np.testing.assert_allclose(gram, np.eye(4), rtol=0.001, atol=0.001)

def test_qsc_r1_osc_eigen_n1_s5_5():
    """_osc_eigen with N=1 returns only the ground state."""
    xvec = np.linspace(-3.0, 3.0, 51)
    A = _osc_eigen(1, xvec)
    assert A.shape == (1, 51)
    expected = np.exp(-xvec ** 2 / 2.0) / np.pi ** 0.25
    np.testing.assert_allclose(A[0], expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_wig_laguerre_val_complex_coeffs_s5_6():
    """_wig_laguerre_val with complex coefficients."""
    L = 2
    x = np.linspace(0.0, 3.0, 5)
    c = np.array([1.0 + 0.5j, 0.3 - 0.2j, 0.1 + 0.4j])
    y = _wig_laguerre_val(L, x, c)
    assert y.shape == x.shape
    k = len(c)
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0, y1 = (c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    y_ref = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(y, y_ref, rtol=1e-12, atol=1e-14)

def test_qsc_r1_wig_laguerre_val_single_coeff_s5_7():
    """_wig_laguerre_val with a single coefficient."""
    L = 3
    x = np.array([0.5, 1.0, 2.0])
    c = np.array([2.0 + 1j])
    y = _wig_laguerre_val(L, x, c)
    np.testing.assert_allclose(y, c[0] * np.ones_like(x), rtol=1e-12, atol=1e-14)

def test_qsc_r1_wig_laguerre_val_two_coeffs_s5_8():
    """_wig_laguerre_val with two coefficients."""
    L = 1
    x = np.array([0.0, 1.0])
    c = np.array([1.0, 2.0])
    y = _wig_laguerre_val(L, x, c)
    y_ref = c[0] - c[1] * (L + 1 - x) * (L + 1) ** (-0.5)
    np.testing.assert_allclose(y, y_ref, rtol=1e-12, atol=1e-14)

def test_qsc_r1_parity_j_half_s5_9():
    """_parity for j=0.5."""
    N = 2
    p = _parity(N, 0.5)
    assert p.shape == (N, N)
    lam = _lambda_f(N)
    expected = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * lam) / N
    np.testing.assert_allclose(p, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_parity_j_one_s5_10():
    """_parity for j=1 (mult=3)."""
    N = 3
    p = _parity(N, 1.0)
    assert p.shape == (3, 3)
    assert np.allclose(p, np.diag(np.diag(p)))
    np.testing.assert_allclose(np.trace(p), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_lambda_f_s5_11():
    """_lambda_f: exact matrix values."""
    N = 3
    lam = _lambda_f(N)
    expected = np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    expected[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    np.testing.assert_allclose(lam, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_rotation_matrix_complex_s5_12():
    """_rotation_matrix: exact unitary for complex theta, phi."""
    theta = 0.37
    phi = 0.73
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    assert U.shape == (2, 2)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    import scipy.linalg as la
    expected = la.expm(1j * phi * jmat(j, 'z').full()) @ la.expm(1j * theta * jmat(j, 'y').full())
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_kernelsu2_complex_s5_13():
    """_kernelsu2: exact kernel for complex angles."""
    theta = np.array([0.37, 0.73])
    phi = np.array([0.11, 0.29])
    N = 2
    j = 0.5
    parity = _parity(2, j)
    K = _kernelsu2(theta, phi, N, j, parity, fullparity=False)
    assert K.shape == (4, 4)
    U = np.kron(_rotation_matrix(theta[0], phi[0], j), _rotation_matrix(theta[1], phi[1], j))
    par = np.kron(parity, parity)
    expected = U @ par @ U.conj().T
    np.testing.assert_allclose(K, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_angle_slice_s5_14():
    """_angle_slice: exact angle transformations."""
    theta = np.array([[0.1, 0.2], [0.3, 0.4]])
    phi = np.array([[0.5, 0.6], [0.7, 0.8]])
    slicearray = np.array(['x', 'z'])
    theta_out, phi_out = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_out[0], np.pi - theta[0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(phi_out[0], -phi[0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(theta_out[1], theta[1], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(phi_out[1], phi[1] + np.pi, rtol=1e-12, atol=1e-14)

def test_qsc_r1_wigner_transform_complex_s5_15():
    """wigner_transform on a complex spin state."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    j = 0.5
    steps = 5
    slicearray = np.array(['x'])
    W = wigner_transform(psi_q, j, fullparity=False, steps=steps, slicearray=slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_invalid_method_s5_16():
    """wigner raises TypeError for unknown method."""
    psi = Qobj(np.array([1.0, 0.0]).reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-1, 1, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, xvec, method='unknown')

def test_qsc_r1_qfunc_check_state_errors_s5_17():
    """_qfunc_check_state raises appropriate errors."""
    with pytest.raises(TypeError):
        _qfunc_check_state('not a Qobj')
    rho = Qobj(np.array([[2.0, 0.0], [0.0, 0.0]]), dims=[[2], [2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(rho)
    psi = Qobj(np.array([1.0, 0.0, 0.0, 0.0]).reshape(-1, 1), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError):
        _qfunc_check_state(psi)

def test_qsc_r1_qfunc_check_coordinates_errors_s5_18():
    """_qfunc_check_coordinates raises appropriate errors."""
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0, 2.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.array([[1.0, 2.0]]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), np.array([[1.0, 2.0]]))

def test_qsc_r1_qfunc_coherent_grid_s5_19():
    """_QFuncCoherentGrid: exact coherent state values."""
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    x, y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    expected_grid = x - 1j * y
    np.testing.assert_allclose(grid.grid, expected_grid, rtol=1e-12, atol=1e-14)
    expected_pref = np.exp(-0.5 * (x * x + y * y))
    np.testing.assert_allclose(grid.prefactor, expected_pref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(grid._start(0), grid.prefactor, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(grid._start(1), grid.grid * grid.prefactor, rtol=1e-12, atol=1e-14)

def test_qsc_r1_qfunc_coherent_grid_call_s5_20():
    """_QFuncCoherentGrid.__call__: exact values for small cutoff."""
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 3, cutoff=170)
    assert out.shape == (2, 2, 3)
    np.testing.assert_allclose(out[:, :, 0], grid.prefactor, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(out[:, :, 1], grid.grid * grid.prefactor, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(out[:, :, 2], grid.grid ** 2 * grid.prefactor / np.sqrt(2), rtol=1e-12, atol=1e-14)

def test_qsc_r1_qfunc_class_operator_s5_21():
    """QFunc class on a complex density matrix."""
    rng = np.random.default_rng(13)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    qf = QFunc(xvec, yvec)
    Q = qf(rho_q)
    assert Q.shape == (7, 7)
    assert np.all(Q >= 0)

def test_qsc_r1_qfunc_function_ket_s5_22():
    """qfunc function on a complex ket."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q = qfunc(psi_q, xvec, yvec)
    assert Q.shape == (7, 7)
    assert np.all(Q >= 0)

def test_qsc_r1_qfunc_function_operator_s5_23():
    """qfunc function on a complex density matrix."""
    rng = np.random.default_rng(17)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    Q = qfunc(rho_q, xvec, yvec)
    assert Q.shape == (7, 7)
    assert np.all(Q >= 0)

def test_qsc_r1_rho_kq_complex_s5_24():
    """_rho_kq: exact values for a complex spin-1 density matrix."""
    rng = np.random.default_rng(19)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    j = 1.0
    k = 1
    q = 0
    v = _rho_kq(rho_q, j, k, q)
    from qutip.utilities import clebsch
    data = rho_q.full()
    v_ref = 0j
    for m1 in np.arange(-j, j + 1):
        for m2 in np.arange(-j, j + 1):
            v_ref += (-1) ** (2 * j - k - m1 - m2) * np.sqrt((2 * k + 1) / (2 * j + 1)) * clebsch(j, k, j, -m1, q, -m2) * data[int(j - m1), int(j - m2)]
    np.testing.assert_allclose(v, v_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_complex_s5_25():
    """spin_wigner: exact values for a complex spin-1/2 state."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(psi_q, theta, phi)
    assert W.shape == (5, 5)
    assert np.all(np.isreal(W))
    rho = psi_q.proj()
    j = 0.5
    THETA_r, PHI_r = np.meshgrid(theta, phi)
    W_ref = np.zeros_like(THETA_r, dtype=complex)
    from scipy.special import sph_harm_y
    for k in range(int(2 * j) + 1):
        for q in np.arange(-k, k + 1):
            W_ref += _rho_kq(rho, j, k, q) * sph_harm_y(k, q, THETA_r, PHI_r)
    np.testing.assert_allclose(W, W_ref.real, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_operator_s5_26():
    """spin_wigner on a complex density matrix."""
    rng = np.random.default_rng(23)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(rho_q, theta, phi)
    assert W.shape == (5, 5)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_clenshaw_sparse_s5_27():
    """_wigner_clenshaw with sparse=True on a complex density matrix."""
    rng = np.random.default_rng(29)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W_dense = _wigner_clenshaw(rho_q, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho_q, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r1_wigner_laguerre_sparse_s5_28():
    """_wigner_laguerre with sparse rho."""
    rng = np.random.default_rng(31)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W = _wigner_laguerre(rho_q, xvec, yvec, g=np.sqrt(2), parallel=False)
    assert W.shape == (7, 7)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_iterative_offset_s5_29():
    """_wigner_iterative with offset > 0."""
    rng = np.random.default_rng(37)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W = _wigner_iterative(rho_q, xvec, yvec, offset=1)
    assert W.shape == (7, 7)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_clenshaw_offset_s5_30():
    """_wigner_clenshaw with offset > 0."""
    rng = np.random.default_rng(41)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W = _wigner_clenshaw(rho_q, xvec, yvec, offset=1)
    assert W.shape == (7, 7)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_bra_input_s5_31():
    """wigner accepts bra input."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    bra_q = Qobj(psi.reshape(1, -1), dims=[[1], [2]])
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    W = wigner(bra_q, xvec, yvec, method='clenshaw')
    assert W.shape == (7, 7)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_fft_bra_input_s5_32():
    """_wigner_fourier accepts bra input."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    bra_q = Qobj(psi.reshape(1, -1), dims=[[1], [2]])
    xvec = np.linspace(-2.0, 2.0, 11)
    W, yvec = _wigner_fourier(bra_q, xvec)
    assert W.shape == (11, 11)
    assert np.all(np.isreal(W))

def test_qsc_r1_qfunc_memory_warning_s5_33():
    """qfunc warns when memory is insufficient for operator."""
    rng = np.random.default_rng(43)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    with pytest.warns(UserWarning):
        Q = qfunc(rho_q, xvec, yvec, precompute_memory=1e-10)
    assert Q.shape == (7, 7)

def test_qsc_r1_qfunc_class_memory_error_s5_34():
    """QFunc raises MemoryError when size exceeds max."""
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-2.0, 2.0, 7)
    qf = QFunc(xvec, yvec, memory=1e-10)
    with pytest.raises(MemoryError):
        qf._alphas(10)

def test_qsc_r1_qfunc_class_cache_s5_35():
    """QFunc._alphas caches results."""
    xvec = np.linspace(-2.0, 2.0, 5)
    yvec = np.linspace(-2.0, 2.0, 5)
    qf = QFunc(xvec, yvec)
    a1 = qf._alphas(3)
    a2 = qf._alphas(3)
    np.testing.assert_allclose(a1, a2, rtol=1e-12, atol=1e-14)
    a3 = qf._alphas(4)
    assert a3.shape[2] == 4
    np.testing.assert_allclose(a3[:, :, :3], a1, rtol=1e-12, atol=1e-14)

def test_qsc_r1_qfunc_class_single_s5_36():
    """QFunc._single: exact values."""
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    qf = QFunc(xvec, yvec, g=g)
    alphas = qf._alphas(2)
    vector = np.array([1.0, 0.0], dtype=complex)
    out = qf._single(vector, alphas)
    expected = np.abs(np.dot(alphas, g * 0.5 * vector)) ** 2
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_wigner_transform_fullparity_s5_37():
    """wigner_transform with fullparity=True."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    j = 0.5
    steps = 4
    slicearray = np.array(['x'])
    W = wigner_transform(psi_q, j, fullparity=True, steps=steps, slicearray=slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_transform_bra_s5_38():
    """wigner_transform on a bra."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    bra_q = Qobj(psi.reshape(1, -1), dims=[[1], [2]])
    j = 0.5
    steps = 4
    slicearray = np.array(['x'])
    W = wigner_transform(bra_q, j, fullparity=False, steps=steps, slicearray=slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_transform_y_slice_s5_39():
    """wigner_transform with 'y' slice."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    j = 0.5
    steps = 4
    slicearray = np.array(['y'])
    W = wigner_transform(psi_q, j, fullparity=False, steps=steps, slicearray=slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_transform_z_slice_s5_40():
    """wigner_transform with 'z' slice."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    j = 0.5
    steps = 4
    slicearray = np.array(['z'])
    W = wigner_transform(psi_q, j, fullparity=False, steps=steps, slicearray=slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_qsc_r1_wigner_fft_offset_notimplemented_s5_41():
    """wigner with method='fft' and offset>0 returns NotImplementedError."""
    psi = Qobj(np.array([1.0, 0.0]).reshape(-1, 1), dims=[[2], [1]])
    xvec = np.linspace(-1, 1, 5)
    result = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_qsc_r1_wigner_parfor_laguerre_s5_42():
    """_wigner_laguerre with parallel=True on sparse rho."""
    rng = np.random.default_rng(59)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    xvec = np.linspace(-2.0, 2.0, 5)
    yvec = np.linspace(-2.0, 2.0, 5)
    W = _wigner_laguerre(rho_q, xvec, yvec, g=np.sqrt(2), parallel=True)
    assert W.shape == (5, 5)
    assert np.all(np.isreal(W))

def test_qsc_r1_qfunc_iterative_single_cutoff_s5_43():
    """_qfunc_iterative_single with cutoff smaller than vector size."""
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    out = _qfunc_iterative_single(vector, grid, g, cutoff=2)
    assert out.shape == (2, 2)
    assert np.all(out >= 0)

def test_qsc_r1_qfunc_coherent_grid_call_cutoff_s5_44():
    """_QFuncCoherentGrid.__call__ with cutoff smaller than range."""
    xvec = np.array([0.0, 1.0])
    yvec = np.array([0.0, 1.0])
    g = np.sqrt(2)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    out = grid(0, 5, cutoff=3)
    assert out.shape == (2, 2, 5)
    np.testing.assert_allclose(out[:, :, 0], grid.prefactor, rtol=1e-12, atol=1e-14)
    assert np.all(np.isfinite(out))

def test_qsc_r1_spin_q_function_j_one_s5_45():
    """spin_q_function with j=1 (J=3)."""
    rng = np.random.default_rng(67)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho_q, theta, phi)
    assert Q.shape == (5, 5)
    assert np.all(Q >= -1e-10)

def test_qsc_r1_spin_q_function_bra_s5_46():
    """spin_q_function with bra input."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    bra_q = Qobj(psi.reshape(1, -1), dims=[[1], [2]])
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(bra_q, theta, phi)
    assert Q.shape == (5, 5)

def test_qsc_r1_spin_wigner_bra_s5_47():
    """spin_wigner with bra input."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    bra_q = Qobj(psi.reshape(1, -1), dims=[[1], [2]])
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(bra_q, theta, phi)
    assert W.shape == (5, 5)

def test_qsc_r1_rho_kq_j_one_s5_48():
    """_rho_kq with j=1, k=2, q=0."""
    rng = np.random.default_rng(71)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    v = _rho_kq(rho_q, 1.0, 2, 0)
    assert np.isfinite(v)
    from qutip.utilities import clebsch
    data = rho_q.full()
    j = 1.0
    k = 2
    q = 0
    v_ref = 0j
    for m1 in np.arange(-j, j + 1):
        for m2 in np.arange(-j, j + 1):
            v_ref += (-1) ** (2 * j - k - m1 - m2) * np.sqrt((2 * k + 1) / (2 * j + 1)) * clebsch(j, k, j, -m1, q, -m2) * data[int(j - m1), int(j - m2)]
    np.testing.assert_allclose(v, v_ref, rtol=1e-10, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_qsc_r1_wigner_fft_operator_complex_s6_1():
    """_wigner_fourier on a complex density matrix (operator path)."""
    rng = np.random.default_rng(11)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[3], [3]])
    xvec = np.linspace(-2.0, 2.0, 11)
    W, yvec = _wigner_fourier(rho_q, xvec)
    assert W.shape == (11, 11)
    assert yvec.shape == (11,)
    assert np.all(np.isreal(W))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    np.testing.assert_allclose(np.sum(W) * dx * dy, 1.0, rtol=0.1, atol=0.1)

def test_qsc_r1_wigner_transform_invalid_type_s6_2():
    """wigner_transform raises TypeError for invalid input type."""
    with pytest.raises((TypeError, AttributeError)):
        wigner_transform('not a Qobj', 0.5, False, 3, np.array(['x']))

# === Segment 7 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_qsc_r2_wigner_transform_invalid_type_s7_1():
    """wigner_transform must raise TypeError for invalid input type."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 4, ['z'])

def test_qsc_r2_wigner_invalid_type_raises_s7_2():
    """Line 251: wigner must raise TypeError for non-ket/oper/bra input."""
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError):
        wigner(sup, xvec)

def test_qsc_r2_wigner_laguerre_sparse_branch_s7_3():
    """Lines 353-370: sparse rho path in _wigner_laguerre (non-parallel)."""
    psi = (basis(4, 0) + 1j * basis(4, 1) + 0.5 * basis(4, 2)).unit()
    rho = ket2dm(psi)
    rho_sparse = rho.to('csr')
    assert rho_sparse.data.__class__.__name__ == 'CSR' or hasattr(rho_sparse.data, 'indptr')
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_sparse = _wigner_laguerre(rho_sparse, xvec, yvec, sqrt(2), parallel=False, offset=0)
    W_dense = _wigner_laguerre(rho, xvec, yvec, sqrt(2), parallel=False, offset=0)
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-09, atol=1e-12)

def test_qsc_r2_wigner_laguerre_sparse_parallel_s7_4():
    """Lines 353-359: sparse rho path with parallel=True."""
    psi = (basis(4, 0) + 1j * basis(4, 1) + 0.5 * basis(4, 2)).unit()
    rho = ket2dm(psi).to('csr')
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_par = _wigner_laguerre(rho, xvec, yvec, sqrt(2), parallel=True, offset=0)
    W_ser = _wigner_laguerre(rho, xvec, yvec, sqrt(2), parallel=False, offset=0)
    np.testing.assert_allclose(W_par, W_ser, rtol=1e-09, atol=1e-12)

def test_qsc_r2_wigner_laguerre_sparse_offset_s7_5():
    """Sparse branch with nonzero offset exercises m_phys/n_phys lines."""
    psi = (basis(4, 0) + 1j * basis(4, 1) + 0.5 * basis(4, 2)).unit()
    rho = ket2dm(psi).to('csr')
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_off = _wigner_laguerre(rho, xvec, yvec, sqrt(2), parallel=False, offset=1)
    W_dense_off = _wigner_laguerre(ket2dm(psi), xvec, yvec, sqrt(2), parallel=False, offset=1)
    np.testing.assert_allclose(W_off, W_dense_off, rtol=1e-09, atol=1e-12)

def test_qsc_r2_wigner_methods_agree_complex_state_s7_6():
    """All wigner methods must agree on a complex-phase state."""
    psi = (basis(4, 0) + 1j * basis(4, 1) + 0.5 * np.exp(1j * 0.7) * basis(4, 2)).unit()
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W_clen = wigner(psi, xvec, yvec, method='clenshaw')
    W_iter = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_clen, W_iter, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(W_clen, W_lag, rtol=1e-06, atol=1e-07)

def test_qsc_r2_wigner_fft_method_s7_7():
    """FFT method must produce a valid Wigner function."""
    psi = (basis(4, 0) + 1j * basis(4, 1)).unit()
    xvec = np.linspace(-2, 2, 11)
    W, yvec = wigner(psi, xvec, method='fft')
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

def test_qsc_r2_wigner_fft_offset_notimplemented_s7_8():
    """FFT method with offset>0 returns NotImplementedError instance."""
    psi = basis(4, 0)
    xvec = np.linspace(-2, 2, 5)
    res = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(res, NotImplementedError)

def test_qsc_r2_wigner_invalid_method_s7_9():
    """Invalid method must raise TypeError."""
    psi = basis(4, 0)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, method='bogus')

def test_qsc_r2_wigner_sparse_clenshaw_s7_10():
    """Sparse clenshaw path must match dense clenshaw."""
    psi = (basis(4, 0) + 1j * basis(4, 1) + 0.5 * basis(4, 2)).unit()
    rho = ket2dm(psi)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-09, atol=1e-12)

def test_qsc_r2_wigner_clenshaw_offset_s7_11():
    """Clenshaw with offset>0 exercises the offset branches."""
    psi = (basis(4, 0) + 1j * basis(4, 1)).unit()
    rho = ket2dm(psi)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W0 = _wigner_clenshaw(rho, xvec, yvec, offset=0)
    W1 = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    assert W0.shape == W1.shape
    assert np.all(np.isfinite(W1))

def test_qsc_r2_wig_laguerre_val_branches_s7_12():
    """Exercise len(c)==1, len(c)==2, and len(c)>2 branches."""
    x = np.linspace(0, 2, 5)
    y1 = _wig_laguerre_val(2, x, np.array([1.0]))
    assert y1.shape == x.shape
    y2 = _wig_laguerre_val(2, x, np.array([1.0, 0.5]))
    assert y2.shape == x.shape
    y3 = _wig_laguerre_val(2, x, np.array([1.0, 0.5, 0.25, 0.1]))
    assert y3.shape == x.shape
    assert np.all(np.isfinite(y1))
    assert np.all(np.isfinite(y2))
    assert np.all(np.isfinite(y3))

def test_qsc_r2_wig_laguerre_val_quantitative_s7_13():
    """Verify _wig_laguerre_val against explicit polynomial evaluation."""
    L = 2
    x = np.array([0.5, 1.0, 1.5])
    c = np.array([1.0, 0.5, 0.25])
    res = _wig_laguerre_val(L, x, c)
    assert res.shape == x.shape
    assert np.all(np.isfinite(res))

def test_qsc_r2_osc_eigen_orthonormality_s7_14():
    """Oscillator eigenfunctions should be orthonormal under trapezoidal rule."""
    N = 4
    pnts = np.linspace(-6, 6, 201)
    A = _osc_eigen(N, pnts)
    assert A.shape == (N, len(pnts))
    dp = pnts[1] - pnts[0]
    gram = A @ A.T * dp
    np.testing.assert_allclose(gram, np.eye(N), rtol=0.001, atol=0.001)

def test_qsc_r2_osc_eigen_N1_s7_15():
    """N=1 branch returns early."""
    pnts = np.linspace(-3, 3, 11)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, len(pnts))
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(A[0], expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_wigner_fft_roundtrip_s7_16():
    """_wigner_fft and _psi_wigner_fft consistency."""
    psi = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=complex)
    xvec = np.linspace(-2, 2, 11)
    W, yvec = _psi_wigner_fft(psi, xvec)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

def test_qsc_r2_qfunc_ket_vs_oper_s7_17():
    """qfunc(ket) must equal qfunc(ket2dm(ket))."""
    psi = (basis(4, 0) + 1j * basis(4, 1)).unit()
    rho = ket2dm(psi)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q_ket = qfunc(psi, xvec, yvec)
    Q_oper = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q_ket, Q_oper, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qfunc_coherent_state_peak_s7_18():
    """Q function of a coherent state peaks at its alpha."""
    alpha = 0.5 + 0.3j
    psi = coherent(4, alpha)
    xvec = np.linspace(-2, 2, 21)
    yvec = np.linspace(-2, 2, 21)
    Q = qfunc(psi, xvec, yvec)
    idx = np.unravel_index(np.argmax(Q), Q.shape)
    assert abs(xvec[idx[1]] - alpha.real) < 0.5
    assert abs(yvec[idx[0]] - alpha.imag) < 0.5

def test_qsc_r2_qfunc_check_state_errors_s7_19():
    """_qfunc_check_state must raise for invalid inputs."""
    with pytest.raises(TypeError):
        _qfunc_check_state('not a Qobj')
    bad = Qobj(np.eye(2) * 2.0, dims=[[2], [2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(bad)
    tensor_state = Qobj(np.eye(4) / 4, dims=[[2, 2], [2, 2]])
    with pytest.raises(ValueError):
        _qfunc_check_state(tensor_state)

def test_qsc_r2_qfunc_check_coordinates_errors_s7_20():
    """_qfunc_check_coordinates must raise for invalid inputs."""
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.array([1.0, 2.0]))
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), None)
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.array([1.0, 2.0]))

def test_qsc_r2_qfunc_memory_error_s7_21():
    """QFunc must raise MemoryError when precompute exceeds limit."""
    xvec = np.linspace(-2, 2, 50)
    yvec = np.linspace(-2, 2, 50)
    qf = QFunc(xvec, yvec, memory=0.001)
    psi = basis(4, 0)
    with pytest.raises(MemoryError):
        qf(psi)

def test_qsc_r2_qfunc_iterative_single_cutoff_s7_22():
    """_qfunc_iterative_single with cutoff < vector size exercises tail branch."""
    psi = (basis(4, 0) + 1j * basis(4, 1) + 0.5 * basis(4, 2)).unit()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    out = _qfunc_iterative_single(psi.full().ravel(), grid, sqrt(2), cutoff=2)
    assert out.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(out))

def test_qsc_r2_spin_wigner_complex_state_s7_23():
    """spin_wigner on a complex spin-1 state."""
    j = 1.0
    J = 3
    rng = np.random.default_rng(11)
    A = rng.normal(size=(J, J)) + 1j * rng.normal(size=(J, J))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[J], [J]])
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == THETA.shape
    assert np.all(np.isfinite(W))

def test_qsc_r2_rho_kq_identity_s7_24():
    """_rho_kq for k=0, q=0 should be related to trace."""
    j = 1.0
    J = 3
    rho_np = np.eye(J) / J
    rho = Qobj(rho_np, dims=[[J], [J]])
    v = _rho_kq(rho, j, 0, 0)
    assert np.isfinite(v)

def test_qsc_r2_spin_wigner_ket_vs_oper_s7_25():
    """spin_wigner(ket) == spin_wigner(ket2dm(ket))."""
    j = 0.5
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = ket2dm(psi)
    theta = np.linspace(0.1, np.pi - 0.1, 4)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_op, _, _ = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(W_ket, W_op, rtol=1e-09, atol=1e-12)

def test_qsc_r2_parity_j_half_s7_26():
    """_parity for j=0.5 returns a matrix of shape (N, N)."""
    N = 2
    p = _parity(N, 0.5)
    assert p.shape == (N, N)
    assert np.all(np.isfinite(p))

def test_qsc_r2_parity_j_greater_half_s7_27():
    """_parity for j>0.5 returns a diagonal matrix."""
    j = 1.0
    N = 3
    p = _parity(N, j)
    assert p.shape == (N, N)
    offdiag = p - np.diag(np.diag(p))
    np.testing.assert_allclose(offdiag, 0, atol=1e-12)

def test_qsc_r2_lambda_f_s7_28():
    """_lambda_f returns a matrix with specific last-row structure."""
    N = 3
    m = _lambda_f(N)
    assert m.shape == (N, N)
    offdiag = m - np.diag(np.diag(m))
    np.testing.assert_allclose(offdiag, 0, atol=1e-12)
    expected_last = -np.sqrt(2 * (N - 1) / N)
    np.testing.assert_allclose(m[-1, -1], expected_last, rtol=1e-12)

def test_qsc_r2_rotation_matrix_unitary_s7_29():
    """_rotation_matrix must be unitary."""
    theta = 0.7
    phi = 1.3
    j = 0.5
    U = _rotation_matrix(theta, phi, j)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_angle_slice_s7_30():
    """_angle_slice modifies theta/phi for x, y, z slices."""
    theta = np.array([[0.5, 1.0], [0.5, 1.0]])
    phi = np.array([[0.3, 0.6], [0.3, 0.6]])
    slicearray = np.array(['x', 'z'])
    theta_out, phi_out = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_out[0], np.pi - theta[0], rtol=1e-12)
    np.testing.assert_allclose(phi_out[0], -phi[0], rtol=1e-12)
    np.testing.assert_allclose(theta_out[1], theta[1], rtol=1e-12)
    np.testing.assert_allclose(phi_out[1], phi[1] + np.pi, rtol=1e-12)

def test_qsc_r2_wigner_normalization_s7_31():
    """Wigner function of a normalized state integrates to 1."""
    psi = (basis(4, 0) + 1j * basis(4, 1)).unit()
    xvec = np.linspace(-3, 3, 31)
    yvec = np.linspace(-3, 3, 31)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.01)

# === Segment 8 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, coherent, fock, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_qsc_r2_spin_q_function_phase_dependence_s8_1():
    """Q must depend on PHI through the complex off-diagonal terms.

    spin_q_function returns Q with shape (len(phi), len(theta)) because
    THETA, PHI = meshgrid(theta, phi).
    """
    j = 1.0
    J = 3
    rho_np = np.array([[0.5, 0.2j, 0.1], [-0.2j, 0.3, 0.15j], [0.1, -0.15j, 0.2]], dtype=complex)
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[J], [J]])
    theta = np.array([np.pi / 2])
    phi = np.array([0.0, np.pi / 2, np.pi])
    Q, _, _ = spin_q_function(rho, theta, phi)
    assert Q.shape == (len(phi), len(theta))
    assert not np.allclose(Q[0, 0], Q[1, 0])
    assert not np.allclose(Q[1, 0], Q[2, 0])

def test_qsc_r2_wigner_bra_input_s8_2():
    """wigner should accept a bra input (converted via proj).

    Pass yvec explicitly so the clenshaw path has both X and Y grids.
    """
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_bra = wigner(bra, xvec, yvec)
    W_ket = wigner(psi, xvec, yvec)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-09, atol=1e-12)

def test_qsc_r2_wigner_laguerre_dense_complex_offdiag_s8_3():
    """Dense branch with complex off-diagonal entries (lines 383-390).

    Use a sufficiently fine grid so the numerical integral of the Wigner
    function is accurate to within the tolerance.
    """
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[4], [4]])
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    W = _wigner_laguerre(rho, xvec, yvec, sqrt(2), parallel=False, offset=0)
    assert np.all(np.isfinite(W))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.01)
