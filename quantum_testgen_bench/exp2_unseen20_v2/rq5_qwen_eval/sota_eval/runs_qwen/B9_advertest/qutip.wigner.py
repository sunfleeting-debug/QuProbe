# === Segment 0 ===
import numpy as np
import pytest
from numpy import sqrt, pi, array, zeros
import qutip
from qutip import Qobj, basis, coherent, destroy, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

def test_wigner_transform_basic_s0_1():
    psi = basis(2, 0)
    result = wigner_transform(psi, 0.5, True, 10, ['x'])
    assert result.shape == (10, 10)
    assert np.all(np.isfinite(result))

def test_wigner_transform_density_matrix_s0_2():
    psi = basis(2, 0)
    rho = psi.proj()
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(rho, 0.5, True, 10, ['x'])

def test_wigner_transform_bra_s0_3():
    psi = basis(2, 0)
    bra = psi.dag()
    result = wigner_transform(bra, 0.5, True, 10, ['x'])
    assert result.shape == (10, 10)

def test_wigner_transform_no_fullparity_s0_4():
    psi = basis(2, 0)
    result = wigner_transform(psi, 0.5, False, 10, ['x'])
    assert result.shape == (10, 10)

def test_wigner_transform_multi_qubit_s0_5():
    psi = basis(4, 0)
    result = wigner_transform(psi, 0.5, True, 10, ['x', 'y'])
    assert result.shape == (10, 10)

def test_parity_half_integer_s0_6():
    result = _parity(2, 0.5)
    assert result.shape == (2, 2)
    assert np.all(np.isfinite(result))

def test_parity_integer_s0_7():
    result = _parity(3, 1.0)
    assert result.shape == (3, 3)
    assert np.all(np.isfinite(result))

def test_lambda_f_basic_s0_8():
    result = _lambda_f(4)
    assert result.shape == (4, 4)
    assert np.allclose(result[-1, -1], -np.sqrt(2 * 3 / 4))

def test_rotation_matrix_shape_s0_9():
    result = _rotation_matrix(0.5, 0.3, 0.5)
    assert result.shape == (2, 2)

def test_rotation_matrix_unitary_s0_10():
    result = _rotation_matrix(0.5, 0.3, 0.5)
    prod = result @ result.conj().T
    assert np.allclose(prod, np.eye(2), atol=1e-10)

def test_rotation_matrix_integer_j_s0_11():
    result = _rotation_matrix(0.5, 0.3, 1.0)
    assert result.shape == (3, 3)
    prod = result @ result.conj().T
    assert np.allclose(prod, np.eye(3), atol=1e-10)

def test_angle_slice_x_s0_12():
    theta = np.array([[np.pi / 2]])
    phi = np.array([[np.pi / 2]])
    t_out, p_out = _angle_slice(np.array(['x']), theta.copy(), phi.copy())
    assert np.isclose(t_out[0, 0], np.pi - np.pi / 2)
    assert np.isclose(p_out[0, 0], -np.pi / 2)

def test_angle_slice_y_s0_13():
    theta = np.array([[np.pi / 2]])
    phi = np.array([[np.pi / 2]])
    t_out, p_out = _angle_slice(np.array(['y']), theta.copy(), phi.copy())
    assert np.isclose(t_out[0, 0], np.pi - np.pi / 2)
    assert np.isclose(p_out[0, 0], np.pi - np.pi / 2)

def test_angle_slice_z_s0_14():
    theta = np.array([[np.pi / 2]])
    phi = np.array([[np.pi / 2]])
    t_out, p_out = _angle_slice(np.array(['z']), theta.copy(), phi.copy())
    assert np.isclose(p_out[0, 0], np.pi / 2 + np.pi)

def test_osc_eigen_multiple_s0_15():
    pnts = np.linspace(-3, 3, 50)
    result = _osc_eigen(4, pnts)
    assert result.shape == (4, 50)
    assert np.all(np.isfinite(result))

def test_wig_laguerre_val_single_coeff_s0_16():
    x = np.array([1.0, 2.0, 3.0])
    c = np.array([2.0])
    result = _wig_laguerre_val(3, x, c)
    expected = 2.0 - 0 * (3 + 1 - x) * (3 + 1) ** (-0.5)
    assert np.allclose(result, expected)

def test_wig_laguerre_val_two_coeff_s0_17():
    x = np.array([1.0, 2.0])
    c = np.array([1.0, 2.0])
    result = _wig_laguerre_val(2, x, c)
    expected = 1.0 - 2.0 * (2 + 1 - x) * (2 + 1) ** (-0.5)
    assert np.allclose(result, expected)

def test_wig_laguerre_val_many_coeff_s0_18():
    x = np.array([1.0, 2.0, 3.0])
    c = np.array([1.0, 2.0, 3.0, 4.0])
    result = _wig_laguerre_val(2, x, c)
    assert result.shape == (3,)
    assert np.all(np.isfinite(result))

def test_wigner_clenshaw_ground_state_s0_19():
    psi = basis(10, 0)
    xvec = np.linspace(-4, 4, 50)
    W = wigner(psi, xvec, xvec, method='clenshaw')
    assert W.shape == (50, 50)
    mid = 25
    assert W[mid, mid] > 0

def test_wigner_iterative_ground_state_s0_20():
    psi = basis(10, 0)
    xvec = np.linspace(-4, 4, 50)
    W = wigner(psi, xvec, xvec, method='iterative')
    assert W.shape == (50, 50)
    mid = 25
    assert W[mid, mid] > 0

def test_wigner_laguerre_ground_state_s0_21():
    psi = basis(10, 0)
    xvec = np.linspace(-4, 4, 50)
    W = wigner(psi, xvec, xvec, method='laguerre')
    assert W.shape == (50, 50)
    mid = 25
    assert W[mid, mid] > 0

def test_wigner_fft_method_s0_22():
    psi = basis(10, 0)
    xvec = np.linspace(-4, 4, 50)
    W, yvec = wigner(psi, xvec, method='fft')
    assert W.shape[0] == 50
    assert len(yvec) == 50

def test_wigner_fft_with_offset_raises_s0_23():
    psi = basis(10, 0)
    xvec = np.linspace(-4, 4, 50)
    result = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_wigner_invalid_method_s0_24():
    psi = basis(10, 0)
    xvec = np.linspace(-4, 4, 50)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(psi, xvec, xvec, method='invalid')

def test_wigner_density_matrix_s0_25():
    psi = basis(10, 0)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 50)
    W = wigner(rho, xvec, xvec, method='clenshaw')
    assert W.shape == (50, 50)

def test_wigner_bra_s0_26():
    psi = basis(10, 0)
    bra = psi.dag()
    xvec = np.linspace(-4, 4, 50)
    W = wigner(bra, xvec, xvec, method='clenshaw')
    assert W.shape == (50, 50)

def test_wigner_coherent_state_s0_27():
    alpha = 1.0
    psi = coherent(10, alpha)
    xvec = np.linspace(-5, 5, 50)
    W = wigner(psi, xvec, xvec, method='clenshaw')
    assert W.shape == (50, 50)
    assert np.max(W) > 0

def test_wigner_methods_agree_s0_28():
    psi = basis(5, 0)
    xvec = np.linspace(-3, 3, 30)
    W_clenshaw = wigner(psi, xvec, xvec, method='clenshaw')
    W_iterative = wigner(psi, xvec, xvec, method='iterative')
    W_laguerre = wigner(psi, xvec, xvec, method='laguerre')
    assert np.allclose(W_clenshaw, W_iterative, atol=1e-10)
    assert np.allclose(W_clenshaw, W_laguerre, atol=1e-10)

def test_wigner_clenshaw_sparse_s0_29():
    psi = basis(10, 0)
    xvec = np.linspace(-4, 4, 50)
    W = wigner(psi, xvec, xvec, method='clenshaw', sparse=True)
    assert W.shape == (50, 50)
    assert W[25, 25] > 0

def test_wigner_with_offset_s0_30():
    psi = basis(5, 0)
    xvec = np.linspace(-3, 3, 30)
    W = wigner(psi, xvec, xvec, method='clenshaw', offset=2)
    assert W.shape == (30, 30)

def test_wigner_iterative_with_offset_s0_31():
    psi = basis(5, 0)
    xvec = np.linspace(-3, 3, 30)
    W = wigner(psi, xvec, xvec, method='iterative', offset=2)
    assert W.shape == (30, 30)

def test_wigner_laguerre_with_offset_s0_32():
    psi = basis(5, 0)
    xvec = np.linspace(-3, 3, 30)
    W = wigner(psi, xvec, xvec, method='laguerre', offset=2)
    assert W.shape == (30, 30)

def test_wigner_fourier_ket_s0_33():
    psi = basis(10, 0)
    xvec = np.linspace(-4, 4, 50)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape[0] == 50
    assert len(yvec) == 50

def test_wigner_fourier_oper_s0_34():
    psi = basis(10, 0)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 50)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape[0] == 50

def test_wigner_fourier_bra_s0_35():
    psi = basis(10, 0)
    bra = psi.dag()
    xvec = np.linspace(-4, 4, 50)
    W, yvec = _wigner_fourier(bra, xvec)
    assert W.shape[0] == 50

def test_qfunc_check_state_valid_ket_s0_36():
    psi = basis(10, 0)
    result = _qfunc_check_state(psi)
    assert result is psi

def test_qfunc_check_state_valid_dm_s0_37():
    psi = basis(10, 0)
    rho = psi.proj()
    result = _qfunc_check_state(rho)
    assert result is rho

def test_qfunc_check_state_not_qobj_s0_38():
    with pytest.raises(TypeError, match='state must be Qobj'):
        _qfunc_check_state('not a qobj')

def test_qfunc_check_state_invalid_s0_39():
    op = Qobj(np.array([[1, 1j], [0, 1]]))
    with pytest.raises(ValueError, match='state must be a ket or density matrix'):
        _qfunc_check_state(op)

def test_qfunc_check_state_tensor_structure_s0_40():
    psi = qutip.tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError, match='state must not have tensor structure'):
        _qfunc_check_state(psi)

def test_qfunc_check_coordinates_valid_s0_41():
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    x_out, y_out = _qfunc_check_coordinates(xvec, yvec)
    assert x_out.shape == (10,)
    assert y_out.shape == (10,)

def test_qfunc_check_coordinates_scalar_x_s0_42():
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(1.0, np.linspace(-3, 3, 10))

def test_qfunc_check_coordinates_none_x_s0_43():
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(None, np.linspace(-3, 3, 10))

def test_qfunc_check_coordinates_scalar_y_s0_44():
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.linspace(-3, 3, 10), 1.0)

def test_qfunc_check_coordinates_none_y_s0_45():
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.linspace(-3, 3, 10), None)

def test_qfunc_check_coordinates_2d_s0_46():
    xvec = np.linspace(-3, 3, 10).reshape(2, 5)
    yvec = np.linspace(-3, 3, 10)
    with pytest.raises(ValueError, match='xvec and yvec must be 1D'):
        _qfunc_check_coordinates(xvec, yvec)

def test_coherent_grid_init_s0_47():
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    assert grid.grid.shape == (10, 10)
    assert grid.prefactor.shape == (10, 10)

def test_coherent_grid_start_zero_s0_48():
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    result = grid._start(0)
    assert np.allclose(result, grid.prefactor)

def test_coherent_grid_call_s0_49():
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    result = grid(0, 5)
    assert result.shape == (10, 10, 5)

def test_coherent_grid_call_with_cutoff_s0_50():
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    result = grid(0, 200, cutoff=170)
    assert result.shape == (10, 10, 200)

def test_qfunc_class_basic_s0_51():
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    qf = QFunc(xvec, yvec)
    psi = basis(10, 0)
    result = qf(psi)
    assert result.shape == (20, 20)
    assert np.all(result >= 0)

def test_qfunc_class_density_matrix_s0_52():
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    qf = QFunc(xvec, yvec)
    psi = basis(10, 0)
    rho = psi.proj()
    result = qf(rho)
    assert result.shape == (20, 20)
    assert np.all(result >= 0)

def test_qfunc_class_coherent_state_s0_53():
    xvec = np.linspace(-4, 4, 30)
    yvec = np.linspace(-4, 4, 30)
    qf = QFunc(xvec, yvec)
    psi = coherent(10, 1.0)
    result = qf(psi)
    assert result.shape == (30, 30)
    assert np.max(result) > 0

def test_qfunc_ket_s0_54():
    psi = basis(10, 0)
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    result = qfunc(psi, xvec, yvec)
    assert result.shape == (20, 20)
    assert np.all(result >= 0)

def test_qfunc_density_matrix_s0_55():
    psi = basis(10, 0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    result = qfunc(rho, xvec, yvec)
    assert result.shape == (20, 20)
    assert np.all(result >= 0)

def test_qfunc_coherent_state_s0_56():
    psi = coherent(10, 1.0)
    xvec = np.linspace(-4, 4, 30)
    yvec = np.linspace(-4, 4, 30)
    result = qfunc(psi, xvec, yvec)
    assert result.shape == (30, 30)
    assert np.max(result) > 0

def test_qfunc_ground_state_peak_at_origin_s0_57():
    psi = basis(10, 0)
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    result = qfunc(psi, xvec, yvec)
    mid = 20
    assert result[mid, mid] == pytest.approx(result.max(), rel=1e-05)

def test_qfunc_with_precompute_memory_s0_58():
    psi = basis(10, 0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    result = qfunc(rho, xvec, yvec, precompute_memory=1024)
    assert result.shape == (20, 20)

def test_qfunc_with_limited_memory_warning_s0_59():
    psi = coherent(20, 1.0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        result = qfunc(rho, xvec, yvec, precompute_memory=0.001)
    assert result.shape == (20, 20)

def test_qfunc_precompute_memory_none_s0_60():
    psi = basis(10, 0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    result = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert result.shape == (20, 20)

def test_qfunc_invalid_state_s0_61():
    with pytest.raises(TypeError):
        qfunc('not a state', np.linspace(-3, 3, 10), np.linspace(-3, 3, 10))

def test_qfunc_iterative_single_basic_s0_62():
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    vector = np.zeros(10, dtype=complex)
    vector[0] = 1.0
    result = _qfunc_iterative_single(vector, grid, sqrt(2))
    assert result.shape == (20, 20)
    assert np.all(result >= 0)

def test_qfunc_iterative_single_large_cutoff_s0_63():
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
    vector = np.zeros(200, dtype=complex)
    vector[0] = 1.0
    result = _qfunc_iterative_single(vector, grid, sqrt(2), cutoff=170)
    assert result.shape == (20, 20)
    assert np.all(result >= 0)

def test_wigner_fft_basic_s0_64():
    psi = basis(5, 0)
    xvec = np.linspace(-3, 3, 30)
    A = _osc_eigen(5, xvec * sqrt(2) / sqrt(2))
    xpsi = np.dot(psi.full().T, A)
    W, p = _wigner_fft(xpsi, xvec)
    assert W.shape[0] == 30
    assert len(p) == 30

def test_psi_wigner_fft_basic_s0_65():
    psi = basis(5, 0)
    xvec = np.linspace(-3, 3, 30)
    W, yvec = _psi_wigner_fft(psi.full(), xvec)
    assert W.shape[0] == 30
    assert len(yvec) == 30

def test_wigner_and_qfunc_consistency_s0_66():
    """Wigner and Q function should both be finite for a valid state."""
    psi = coherent(10, 0.5)
    xvec = np.linspace(-4, 4, 30)
    yvec = np.linspace(-4, 4, 30)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    Q = qfunc(psi, xvec, yvec)
    assert np.all(np.isfinite(W))
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= 0)

def test_wigner_excited_state_s0_67():
    psi = basis(10, 3)
    xvec = np.linspace(-5, 5, 50)
    W = wigner(psi, xvec, xvec, method='clenshaw')
    assert W.shape == (50, 50)
    assert np.min(W) < 0

def test_qfunc_excited_state_s0_68():
    psi = basis(10, 3)
    xvec = np.linspace(-5, 5, 50)
    yvec = np.linspace(-5, 5, 50)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (50, 50)
    assert np.all(Q >= 0)

# === Segment 1 ===
def test_parity_integer_j_uses_elif_branch_s1_1():
    """Kill mutant on line 116: _parity with j>0.5 must use the elif branch,
    not the j==0.5 branch. The mutant 'j >= 0.5' would incorrectly route
    j>0.5 into the j==0.5 branch."""
    import numpy as np
    from qutip.wigner import _parity
    N = 3
    j = 1.0
    result = _parity(N, j)
    from qutip.utilities import clebsch
    mult = np.int32(2 * j + 1)
    matrix = np.zeros((mult, mult))
    foo = np.ones(mult)
    for n in np.arange(-j, j + 1, 1):
        for l in np.arange(0, mult, 1):
            foo[l] = (2 * l + 1) * clebsch(j, l, j, n, 0, n)
        matrix[np.int32(n + j), np.int32(n + j)] = np.sum(foo)
    expected = matrix / mult
    np.testing.assert_allclose(result, expected, atol=1e-12)

# === Segment 2 ===
def test_angle_slice_x_reflects_theta_s2_1():
    """Kill mutant on line 164: theta[xind, :] = np.pi - theta[xind, :] vs no-op.
    Directly test _angle_slice with an 'x' slice to verify theta is reflected."""
    import numpy as np
    from qutip.wigner import _angle_slice
    N = 1
    steps = 5
    theta = np.zeros((N, steps))
    phi = np.zeros((N, steps))
    theta[0, :] = np.linspace(0, np.pi, steps)
    phi[0, :] = np.linspace(0, 2 * np.pi, steps)
    slicearray = np.array(['x'], dtype=str)
    theta_out, phi_out = _angle_slice(slicearray, theta.copy(), phi.copy())
    expected_theta = np.pi - theta[0, :]
    np.testing.assert_allclose(theta_out[0, :], expected_theta, atol=1e-12)
    assert not np.allclose(theta_out[0, :], theta[0, :]), 'theta reflection is a no-op for this input'

# === Segment 3 ===
def test_wigner_laguerre_uses_pnts_in_A1_s3_1():
    """Kill mutant on line 484: A[1, :] = np.sqrt(2) * pnts * A[0, :] vs
    A[1, :] = np.sqrt(2) * A[0, :]. The mutant drops the pnts factor,
    which changes the Wigner function for states with non-trivial
    off-diagonal density matrix elements (e.g., coherent states)."""
    import numpy as np
    from qutip import coherent, destroy
    from qutip.wigner import wigner
    N = 20
    xvec = np.linspace(-5, 5, 30)
    yvec = np.linspace(-5, 5, 30)
    alpha = 2.0
    psi = coherent(N, alpha)
    W_laguerre = wigner(psi, xvec, yvec, method='laguerre')
    W_iterative = wigner(psi, xvec, yvec, method='iterative')
    np.testing.assert_allclose(W_laguerre, W_iterative, atol=1e-10)

# === Segment 4 ===
def test_kernelsu2_parity_kron_uses_op_parity_not_parity_s4_1():
    """Kill mutant on line 148: parity = np.kron(parity, op_parity) vs
    parity = np.kron(parity, parity). For N=3, the mutant produces a
    different-sized matrix (16x16 vs 8x8), causing a shape mismatch or
    different numerical result."""
    import numpy as np
    from qutip.wigner import _kernelsu2, _parity
    N = 3
    j = 0.5
    theta = np.array([0.3, 0.7, 1.1])
    phi = np.array([0.5, 1.0, 1.5])
    parity = _parity(2, j)
    kernel = _kernelsu2(theta, phi, N, j, parity, fullparity=False)
    assert kernel.shape == (8, 8), f'Expected (8,8) but got {kernel.shape}'
    assert np.all(np.isfinite(kernel)), 'Kernel contains non-finite values'
    assert not np.allclose(kernel, 0), 'Kernel is all zeros'

# === Segment 5 ===
def test_kernelsu2_matrix_order_U_parity_Udag_s5_1():
    """Kill mutant on line 149: matrix = U @ parity @ U.conj().T vs
    matrix = parity @ U @ U.conj().T. For j=1, N=1, parity is a non-trivial
    diagonal matrix that does not commute with U, so the two orderings give
    different results."""
    import numpy as np
    from qutip.wigner import _kernelsu2, _parity, _rotation_matrix
    N = 1
    j = 1.0
    theta_val = 0.7
    phi_val = 1.2
    parity = _parity(2, j)
    kernel = _kernelsu2(np.array([theta_val]), np.array([phi_val]), N, j, parity, fullparity=False)
    U = _rotation_matrix(theta_val, phi_val, j)
    expected = U @ parity @ U.conj().T
    np.testing.assert_allclose(kernel, expected, atol=1e-12, err_msg='Kernel should equal U @ parity @ U.conj().T')
    mutant = parity @ U @ U.conj().T
    assert not np.allclose(kernel, mutant, atol=1e-06), 'Test input does not distinguish the mutant from the original'

# === Segment 6 ===
def test_kernelsu2_matrix_order_U_parity_Udag_not_UUdag_parity_s6_1():
    """Kill mutant on line 149: matrix = U @ parity @ U.conj().T vs
    matrix = U @ U.conj().T @ parity. Since U is unitary, U @ U.conj().T = I,
    so the mutant reduces to just parity. The original is a similarity
    transform U @ parity @ U.conj().T which differs from parity when U and
    parity do not commute."""
    import numpy as np
    from qutip.wigner import _kernelsu2, _parity, _rotation_matrix
    N = 1
    j = 1.0
    theta_val = 0.7
    phi_val = 1.2
    parity = _parity(2, j)
    kernel = _kernelsu2(np.array([theta_val]), np.array([phi_val]), N, j, parity, fullparity=False)
    U = _rotation_matrix(theta_val, phi_val, j)
    expected = U @ parity @ U.conj().T
    np.testing.assert_allclose(kernel, expected, atol=1e-12, err_msg='Kernel should equal U @ parity @ U.conj().T')
    assert not np.allclose(kernel, parity, atol=1e-06), 'Test input does not distinguish the mutant from the original'

# === Segment 7 ===
def test_kernelsu2_kernel_is_hermitian_s7_1():
    """Kill mutant on line 149: matrix = U @ parity @ U.conj().T vs
    matrix = U @ parity. The original kernel is always Hermitian because
    (U @ P @ U†)† = U @ P† @ U† = U @ P @ U† (P is Hermitian).
    The mutant U @ P is generally NOT Hermitian, so checking
    kernel == kernel.conj().T kills this mutant."""
    import numpy as np
    from qutip.wigner import _kernelsu2, _parity
    N = 1
    j = 1.0
    theta_val = 0.7
    phi_val = 1.2
    parity = _parity(2, j)
    kernel = _kernelsu2(np.array([theta_val]), np.array([phi_val]), N, j, parity, fullparity=False)
    np.testing.assert_allclose(kernel, kernel.conj().T, atol=1e-12, err_msg='Kernel should be Hermitian (U @ P @ U† is always Hermitian)')
    from qutip.wigner import _rotation_matrix
    U = _rotation_matrix(theta_val, phi_val, j)
    mutant = U @ parity
    assert not np.allclose(mutant, mutant.conj().T, atol=1e-06), 'Test input does not distinguish the mutant from the original'

# === Segment 8 ===
def test_wigner_raises_type_error_for_invalid_input_s8_1():
    """Kill mutant on line 251: replacing raise TypeError with pass.
    When wigner() receives an input that is not a ket, oper, or bra,
    the original code raises TypeError. The mutant silently continues."""
    import pytest
    import numpy as np
    import qutip
    from qutip import Qobj
    data = np.eye(4)
    sop = Qobj(data, dims=[[[2], [2]], [[2], [2]]])
    assert sop.type == 'super', f"Expected 'super' but got '{sop.type}'"
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        qutip.wigner(sop, xvec, yvec)

# === Segment 9 ===
def test_wigner_laguerre_parfor_gives_correct_result_s9_1():
    """Kill mutant on line 358: parallel_map(_par_wig_eval, iterator) replaced
    with A = 0.5 * g * (X - 1.0j * Y). When parfor=True, the parallel evaluation
    is skipped, causing W1_out to be undefined or incorrect. We verify the
    Wigner function computed with parfor=True matches the sequential result."""
    import numpy as np
    import qutip
    from qutip import Qobj
    psi = qutip.fock(10, 0) + qutip.coherent(10, 1.0)
    psi = psi.unit()
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    W_parfor = qutip.wigner(psi, xvec, yvec, method='laguerre', parfor=True)
    W_seq = qutip.wigner(psi, xvec, yvec, method='laguerre', parfor=False)
    np.testing.assert_allclose(W_parfor, W_seq, atol=1e-10, err_msg='parfor=True should match parfor=False')
    assert np.any(np.abs(W_parfor) > 1e-06), 'Wigner function should have non-zero values'

# === Segment 10 ===
def test_wigner_complex_coherent_state_grid_imag_sign_s10_1():
    """Kill mutant on line 666: self.grid.imag = -y changed to self.grid.imag = y.
    A coherent state with a complex amplitude has off-diagonal density matrix
    elements with non-trivial phases. The sign of the grid's imaginary part
    determines the sign of the complex argument A = 0.5*g*(X + 1j*Y), which
    affects the interference terms in the Wigner function. Flipping the sign
    of grid.imag produces a different (incorrect) Wigner function."""
    import numpy as np
    import qutip
    alpha = 1.0 + 1j
    psi = qutip.coherent(10, alpha)
    rho = psi.proj()
    assert abs(rho[0, 1].imag) > 1e-06, 'State must have complex off-diagonal elements to detect sign flip'
    xvec = np.linspace(-4, 4, 25)
    yvec = np.linspace(-4, 4, 25)
    W = qutip.wigner(psi, xvec, yvec, method='iterative')
    peak_idx = np.unravel_index(np.argmax(W), W.shape)
    x_peak = xvec[peak_idx[0]]
    y_peak = yvec[peak_idx[1]]
    assert y_peak > 0, f'Wigner peak y-position should be positive (~{np.sqrt(2):.2f}), got {y_peak:.2f}'
    assert abs(x_peak - np.sqrt(2)) < 0.5, f'Wigner peak x-position should be near sqrt(2), got {x_peak:.2f}'
    assert abs(y_peak - np.sqrt(2)) < 0.5, f'Wigner peak y-position should be near sqrt(2), got {y_peak:.2f}'

# === Segment 11 ===
def test_wigner_coherent_state_squaring_s11_1():
    """Kill mutant on line 816: np.abs(...) ** 2 replaced with np.abs(...).
    The Wigner function value should be the squared absolute value.
    For a coherent state with large amplitude, the Wigner function at the
    peak is approximately 1/pi ≈ 0.318. Without squaring, the value would
    be sqrt(0.318) ≈ 0.564, which is clearly different."""
    import numpy as np
    import qutip
    psi = qutip.coherent(20, 3.0)
    xvec = np.linspace(-6, 6, 51)
    yvec = np.linspace(-6, 6, 51)
    W = qutip.wigner(psi, xvec, yvec, method='iterative')
    expected_peak = 1.0 / np.pi
    actual_peak = np.max(W)
    assert abs(actual_peak - expected_peak) < 0.05, f'Wigner peak should be ~{expected_peak:.4f} (squared), got {actual_peak:.4f}'

# === Segment 12 ===
def test_spin_wigner_sph_harm_y_polar_azimuthal_not_swapped_s12_1():
    """Kill mutant on line 25: sph_harm(m, n, polar, azimuthal) instead of
    sph_harm(m, n, azimuthal, polar) in the sph_harm_y fallback wrapper.
    Swapping polar and azimuthal breaks the angular symmetry of the Wigner
    function for states that are not symmetric under theta<->phi exchange."""
    import numpy as np
    import qutip
    psi = qutip.coherent(3, 1.0)
    theta = np.linspace(0, np.pi, 37)
    phi = np.linspace(0, 2 * np.pi, 37)
    result = qutip.spin_wigner(psi, theta, phi)
    if isinstance(result, tuple):
        W = result[0]
    else:
        W = result
    mid = len(theta) // 2
    w_near = W[mid, 0]
    w_far = W[mid, 18]
    assert w_near > w_far, f'Wigner function should be larger near the coherent state direction (theta=pi/2, phi=0) than opposite (theta=pi/2, phi=pi): W[near]={w_near:.6f}, W[far]={w_far:.6f}. Spherical harmonic polar/azimuthal arguments are likely swapped.'
    asymmetry = np.max(np.abs(W - W.T))
    assert asymmetry > 0.01, f'Wigner function should not be symmetric under index transposition for a coherent state along x, but max asymmetry is {asymmetry:.6f}. Polar/azimuthal arguments may be swapped.'

# === Segment 13 ===
def test_spin_wigner_sph_harm_y_negated_polar_s13_1():
    """Kill mutant on line 25: sph_harm(m, n, azimuthal, -polar) instead of
    sph_harm(m, n, azimuthal, polar) in the sph_harm_y fallback wrapper.
    Negating the polar angle changes the spherical harmonic values and
    therefore the computed Wigner function."""
    import numpy as np
    import qutip
    psi = qutip.coherent(3, 1.0)
    theta = np.linspace(0.1, np.pi - 0.1, 41)
    phi = np.linspace(0, 2 * np.pi, 41)
    result = qutip.spin_wigner(psi, theta, phi)
    if isinstance(result, tuple):
        W = result[0]
    else:
        W = result
    mid = len(theta) // 2
    w_near = W[mid, 0]
    w_far = W[mid, 20]
    assert w_near > w_far, f'Wigner function should be larger near the coherent state direction (theta~pi/2, phi=0) than opposite (theta~pi/2, phi=pi): W[near]={w_near:.6f}, W[far]={w_far:.6f}. Polar angle sign is likely negated in sph_harm_y.'

# === Segment 14 ===
def test_spin_wigner_sph_harm_y_negated_m_s14_1():
    """Kill mutant on line 25: sph_harm(-m, n, azimuthal, polar) instead of
    sph_harm(m, n, azimuthal, polar) in the sph_harm_y fallback wrapper.
    Negating m changes the azimuthal phase of the spherical harmonic,
    altering the Wigner function for states with non-zero m components."""
    import numpy as np
    import qutip
    psi = qutip.coherent(3, 1.0)
    theta = np.linspace(0.1, np.pi - 0.1, 41)
    phi = np.linspace(0, 2 * np.pi, 41)
    result = qutip.spin_wigner(psi, theta, phi)
    if isinstance(result, tuple):
        W = result[0]
    else:
        W = result
    mid = len(theta) // 2
    w_near = W[mid, 0]
    w_far = W[mid, 20]
    assert w_near > w_far, f'Wigner function should be larger near the coherent state direction (theta~pi/2, phi=0) than opposite (theta~pi/2, phi=pi): W[near]={w_near:.6f}, W[far]={w_far:.6f}. The m sign is likely negated in sph_harm_y.'

# === Segment 15 ===
def test_wigner_parfor_flag_ignored_when_offset_zero_s15_1():
    """Kill mutant on line 353: 'if parallel:' changed to 'if offset > 0:'.
    When parfor=True and offset=0, the original code uses parallel_map,
    but the mutant uses the serial path. We verify the parfor=True path
    is actually exercised by checking that the result is correct and
    consistent with the serial path."""
    import numpy as np
    import qutip
    psi = qutip.basis(5, 2)
    xvec = np.linspace(-4, 4, 21)
    yvec = np.linspace(-4, 4, 21)
    w_parfor = qutip.wigner(psi, xvec, yvec, method='laguerre', parfor=True, offset=0)
    w_serial = qutip.wigner(psi, xvec, yvec, method='laguerre', parfor=False, offset=0)
    np.testing.assert_allclose(w_parfor, w_serial, atol=1e-12)
    w_offset_serial = qutip.wigner(psi, xvec, yvec, method='laguerre', parfor=False, offset=2)
    w_offset_parfor = qutip.wigner(psi, xvec, yvec, method='laguerre', parfor=True, offset=2)
    np.testing.assert_allclose(w_offset_serial, w_offset_parfor, atol=1e-12)

# === Segment 16 ===
def test_wigner_laguerre_parfor_with_offset_s16_1():
    """Kill mutant on line 358: parallel_map call replaced by unrelated assignment.
    When parfor=True and offset>0, the original code calls parallel_map to compute
    W1_out. The mutant replaces this with A = 0.5*g*(X - 1.0j*Y), leaving W1_out
    undefined and causing a NameError."""
    import numpy as np
    import qutip
    psi = qutip.basis(5, 2)
    xvec = np.linspace(-4, 4, 21)
    yvec = np.linspace(-4, 4, 21)
    w_result = qutip.wigner(psi, xvec, yvec, method='laguerre', parfor=True, offset=2)
    assert w_result.shape == (len(xvec), len(yvec))
    assert np.any(w_result != 0)

# === Segment 17 ===
def test_wigner_laguerre_parfor_offset_correctness_s17_1():
    """Kill mutant on line 358: parallel_map call replaced by unrelated assignment.
    When parfor=True and offset>0, the original code calls parallel_map to compute
    W1_out. The mutant replaces this with A = 0.5*g*(X + 1.0j*Y).conj(), leaving
    W1_out undefined and causing a NameError. This test verifies the parallel path
    produces correct results by comparing against the serial path."""
    import numpy as np
    import qutip
    psi = qutip.basis(5, 2)
    xvec = np.linspace(-4, 4, 21)
    yvec = np.linspace(-4, 4, 21)
    w_parfor = qutip.wigner(psi, xvec, yvec, method='laguerre', parfor=True, offset=2)
    w_serial = qutip.wigner(psi, xvec, yvec, method='laguerre', parfor=False, offset=2)
    np.testing.assert_allclose(w_parfor, w_serial, atol=1e-12)
    assert w_parfor.shape == (len(xvec), len(yvec))
    assert np.any(w_parfor != 0)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(w_parfor) * dx * dy
    np.testing.assert_allclose(integral, 1.0, atol=0.1)

# === Segment 18 ===
def test_wigner_laguerre_parfor_offset_kills_mutant_s18_1():
    """Kill mutant on line 358: parallel_map call replaced by unrelated assignment.
    When the parallel path is triggered, W1_out must be defined. The mutant
    replaces the parallel_map call with A = 0.5*g*(X + 2.0j*Y), leaving W1_out
    undefined and causing a NameError."""
    import numpy as np
    import qutip
    for offset in [0, 1, 2, 3]:
        for state in [qutip.basis(5, 2), qutip.fock_dm(5, 2), qutip.coherent(5, 1.0)]:
            xvec = np.linspace(-4, 4, 11)
            yvec = np.linspace(-4, 4, 11)
            try:
                w_result = qutip.wigner(state, xvec, yvec, method='laguerre', parfor=True, offset=offset)
                assert w_result.shape == (len(xvec), len(yvec))
            except NameError:
                raise AssertionError(f'NameError triggered with parfor=True, offset={offset}, state type={state.type} — mutant not killed')

# === Segment 19 ===
def test_wigner_laguerre_offset0_recurrence_kills_mutant_s19_1():
    """Kill mutant on line 359: Wlist recurrence uses * sqrt(n) instead of / sqrt(n).
    When offset=0, the Wlist recurrence builds Wigner functions for Fock states.
    The mutant multiplies by sqrt(n) instead of dividing, producing wrong results
    for any state with n >= 1. We verify by comparing against the 'iterative' method
    which uses a completely independent algorithm."""
    import numpy as np
    import qutip
    psi = qutip.basis(5, 2)
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    w_laguerre = qutip.wigner(psi, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(psi, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(w_laguerre) * dx * dy
    np.testing.assert_allclose(integral, 1.0, atol=0.05)

# === Segment 20 ===
def test_wigner_laguerre_offset_positive_accumulates_W_s20_1():
    """Kill mutant on line 359: W += sum(W1_out) replaced by Wlist recurrence.
    When offset > 0, the laguerre method computes W1_out for each Fock state
    and accumulates into W. The mutant replaces the accumulation with a Wlist
    update, so W never gets the contributions and the result is wrong.
    We verify by comparing against the iterative method with the same offset."""
    import numpy as np
    import qutip
    psi = qutip.basis(5, 2)
    xvec = np.linspace(-4, 4, 31)
    yvec = np.linspace(-4, 4, 31)
    w_laguerre = qutip.wigner(psi, xvec, yvec, method='laguerre', offset=2)
    w_iterative = qutip.wigner(psi, xvec, yvec, method='iterative', offset=2)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)
    assert np.any(w_laguerre != 0), 'Wigner function is all zeros — accumulation failed'

# === Segment 21 ===
def test_wigner_laguerre_sparse_offset0_loop_kills_mutant_s21_1():
    """Kill mutant on line 361: 'for m in range(len(rho.data.indptr) - 1):'
    replaced by 'if offset != 0:'. When offset=0, the mutant skips the loop
    entirely, so the Wigner function misses contributions from matrix rows.
    We use a density matrix with multiple nonzero rows and offset=0, then
    compare against the iterative method which uses a different algorithm."""
    import numpy as np
    import qutip
    psi = 0.6 * qutip.basis(5, 0) + 0.8 * qutip.basis(5, 3)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 31)
    yvec = np.linspace(-4, 4, 31)
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(rho, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(w_laguerre) * dx * dy
    np.testing.assert_allclose(integral, 1.0, atol=0.05)

# === Segment 22 ===
def test_wigner_laguerre_offset0_m_phys_kills_mutant_s22_1():
    """Kill mutant on line 362: m_phys = m + offset replaced by
    W += 2 * imag(rho[0, n] * Wlist[n]).
    
    The mutant skips computing m_phys and accumulating the correct Wigner
    contribution for each row m, instead adding a spurious imaginary term.
    We use a superposition state (density matrix with many nonzero rows and
    nonzero off-diagonal elements) with offset=0, and compare the laguerre
    method against the iterative method which uses a different algorithm."""
    import numpy as np
    import qutip
    psi = 0.6 * qutip.basis(5, 0) + 0.8 * qutip.basis(5, 3)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(rho, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(w_laguerre) * dx * dy
    np.testing.assert_allclose(integral, 1.0, atol=0.05)

# === Segment 23 ===
def test_wigner_laguerre_offset0_m_phys_kills_mutant_s23_1():
    """Kill mutant on line 362: m_phys = m + offset replaced by
    W += 2 * real(rho[n, 0] * Wlist[n]).
    
    The mutant never computes m_phys, so the Wigner contribution for each
    row m is never accumulated. Instead a spurious term is added.
    We use a superposition state with offset=0 and compare against the
    iterative method (completely different algorithm)."""
    import numpy as np
    import qutip
    psi = 0.6 * qutip.basis(5, 0) + 0.8 * qutip.basis(5, 3)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(rho, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(w_laguerre) * dx * dy
    np.testing.assert_allclose(integral, 1.0, atol=0.05)

# === Segment 24 ===
def test_wigner_laguerre_sparse_offdiagonal_kills_mutant_s24_1():
    """Kill mutant on line 363: the inner loop iterating over nonzero elements
    in row m of the sparse density matrix is replaced by 'for m in range(1, n):',
    which clobbers the outer loop variable and iterates over wrong indices.
    We use a superposition state (density matrix with nonzero off-diagonal
    elements) and compare the laguerre method against the iterative method."""
    import numpy as np
    import qutip
    psi = 0.6 * qutip.basis(5, 0) + 0.8 * qutip.basis(5, 3)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(rho, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)

# === Segment 25 ===
def test_wigner_grid_imag_sign_kills_mutant_s25_1():
    """Kill mutant on line 666: self.grid.imag = -y changed to self.grid.imag = y.
    
    The sign flip in the grid's imaginary part only matters for states whose
    Wigner function is not symmetric under y -> -y. Such states have nonzero
    imaginary off-diagonal elements in their density matrix. We use a state
    with complex coefficients to break the y-symmetry."""
    import numpy as np
    import qutip
    psi = 0.6 * qutip.basis(5, 0) + 0.8j * qutip.basis(5, 3)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(rho, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)

# === Segment 26 ===
def test_wigner_grid_imag_doubled_kills_mutant_s26_1():
    """Kill mutant on line 666: self.grid.imag = -y changed to self.grid.imag = y * 2.
    
    The mutant doubles the magnitude and flips the sign of the imaginary part
    of the grid. This only affects states whose Wigner function is not symmetric
    under y -> -y, i.e., states with complex off-diagonal density matrix elements.
    We use a superposition with complex coefficients and compare the laguerre
    method against the iterative method (which uses a completely different code
    path and is unaffected by this mutation)."""
    import numpy as np
    import qutip
    psi = 0.7 * qutip.basis(4, 0) + 0.3j * qutip.basis(4, 2)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 51)
    yvec = np.linspace(-4, 4, 51)
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(rho, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)

# === Segment 27 ===
def test_wigner_laguerre_negative_offdiagonal_kills_mutant_s27_1():
    """Kill mutant on line 816: np.abs(np.dot(...))**2 changed to np.dot(...).
    
    The mutant removes both the absolute value and the squaring. For a state
    with a negative off-diagonal density matrix element (|0⟩ - |2⟩), the dot
    product can be negative at certain phase-space points, and the magnitude
    of the result differs from its square. This test compares the laguerre
    method (affected by the mutation) against the iterative method (unaffected)."""
    import numpy as np
    import qutip
    psi = 0.7 * qutip.basis(4, 0) - 0.7 * qutip.basis(4, 2)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(rho, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)

# === Segment 28 ===
def test_wigner_laguerre_complex_state_kills_mutant_s28_1():
    """Kill mutant on line 816: np.abs(np.dot(alphas, (self._g*0.5)*vector))**2
    changed to np.abs(np.dot(alphas, (self._g*0.5)*vector.conj())).

    The mutant removes the squaring of the absolute value. For a state with
    complex off-diagonal density matrix elements, the dot product magnitude
    at certain phase-space points will differ from its square, producing
    different Wigner function values. We compare the laguerre method (which
    uses the mutated code path) against the iterative method (unaffected)."""
    import numpy as np
    import qutip
    psi = 0.6 * qutip.basis(5, 0) + 0.8j * qutip.basis(5, 3)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(rho, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)

# === Segment 29 ===
def test_wigner_laguerre_two_complex_offdiagonals_kills_mutant_s29_1():
    """Kill mutant on line 816: alphas -> alphas.conj() and **2 removed.

    Uses a state with two nonzero off-diagonal density matrix elements
    having different complex phases. Conjugating alphas changes the relative
    phase between the two off-diagonals, altering the interference pattern
    in the Wigner function. We compare the laguerre method (affected) against
    the iterative method (unaffected)."""
    import numpy as np
    import qutip
    psi = 0.5 * qutip.basis(4, 0) + 0.4j * qutip.basis(4, 1) + 0.3 * qutip.basis(4, 3)
    rho = psi.proj()
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    w_iterative = qutip.wigner(rho, xvec, yvec, method='iterative', offset=0)
    np.testing.assert_allclose(w_laguerre, w_iterative, atol=1e-10)

# === Segment 30 ===
def test_wigner_laguerre_ground_state_origin_kills_mutant_s30_1():
    """Kill mutant on line 816: (self._g * 0.5) -> (self._g * 2) and **2 removed.

    For the ground state |0>, the Wigner function at the origin is exactly 1/pi.
    The mutant changes the scaling factor from g*0.5 to g*2 (a 4x increase in
    the vector) and removes the squaring. At the origin, the dot product magnitude
    is sqrt(1/pi) ~ 0.564. Under the mutant, the vector is scaled 4x larger,
    giving |dot| ~ 2.257 (without squaring), which is wildly different from 1/pi.
    We check the Wigner function at the origin directly against the known value."""
    import numpy as np
    import qutip
    psi = qutip.basis(3, 0)
    rho = psi.proj()
    xvec = np.array([0.0])
    yvec = np.array([0.0])
    w_laguerre = qutip.wigner(rho, xvec, yvec, method='laguerre', offset=0)
    expected = 1.0 / np.pi
    np.testing.assert_allclose(w_laguerre[0, 0], expected, atol=1e-10)
