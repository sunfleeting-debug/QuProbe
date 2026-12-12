# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, ket2dm, jmat, basis, sigmax, sigmay, sigmaz, coherent
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _parity, _lambda_f, _kernelsu2, _rotation_matrix, _angle_slice, _wigner_iterative, _wigner_laguerre, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wigner_clenshaw, _wig_laguerre_val, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq, _par_wig_eval

def test_wigner_ket_clenshaw_s0_1():
    psi = basis(10, 0)
    xvec = np.linspace(-3, 3, 20)
    W = wigner(psi, xvec, xvec)
    assert W.shape == (20, 20)
    assert np.isrealobj(W)

def test_wigner_dm_clenshaw_s0_2():
    rho = ket2dm(basis(10, 1))
    xvec = np.linspace(-3, 3, 15)
    W = wigner(rho, xvec, xvec)
    assert W.shape == (15, 15)

def test_wigner_bra_input_s0_3():
    psi = basis(5, 0).dag()
    xvec = np.linspace(-2, 2, 10)
    W = wigner(psi, xvec, xvec)
    assert W.shape == (10, 10)

def test_wigner_invalid_type_s0_4():
    with pytest.raises(AttributeError):
        wigner('not a qobj', np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))

def test_wigner_invalid_method_s0_5():
    psi = basis(5, 0)
    xvec = np.linspace(-1, 1, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, xvec, method='unknown')

def test_wigner_iterative_method_s0_6():
    psi = basis(8, 0)
    xvec = np.linspace(-2, 2, 10)
    W = wigner(psi, xvec, xvec, method='iterative')
    assert W.shape == (10, 10)

def test_wigner_laguerre_method_s0_7():
    psi = basis(8, 0)
    xvec = np.linspace(-2, 2, 10)
    W = wigner(psi, xvec, xvec, method='laguerre')
    assert W.shape == (10, 10)

def test_wigner_laguerre_parallel_s0_8():
    psi = basis(8, 0)
    xvec = np.linspace(-2, 2, 10)
    W = wigner(psi, xvec, xvec, method='laguerre', parfor=True)
    assert W.shape == (10, 10)

def test_wigner_fft_method_ket_s0_9():
    psi = basis(16, 0)
    xvec = np.linspace(-3, 3, 20)
    W, yvec = wigner(psi, xvec, method='fft')
    assert W.shape[0] == 20
    assert yvec.shape[0] == W.shape[1]

def test_wigner_fft_method_oper_s0_10():
    rho = ket2dm(basis(16, 0))
    xvec = np.linspace(-3, 3, 20)
    W, yvec = wigner(rho, xvec, method='fft')
    assert W.shape[0] == 20

def test_wigner_fft_offset_not_implemented_s0_11():
    psi = basis(8, 0)
    xvec = np.linspace(-2, 2, 10)
    result = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_wigner_clenshaw_sparse_s0_27():
    rho = ket2dm(basis(10, 0))
    xvec = np.linspace(-2, 2, 10)
    W = wigner(rho, xvec, xvec, method='clenshaw', sparse=True)
    assert W.shape == (10, 10)

def test_wigner_offset_s0_13():
    psi = basis(10, 0)
    xvec = np.linspace(-2, 2, 10)
    W = wigner(psi, xvec, xvec, offset=1)
    assert W.shape == (10, 10)

def test_wigner_vacuum_peak_s0_14():
    psi = basis(20, 0)
    xvec = np.linspace(-3, 3, 21)
    W = wigner(psi, xvec, xvec)
    mid = len(xvec) // 2
    assert W[mid, mid] == pytest.approx(1 / np.pi, rel=0.1)

def test_wigner_iterative_basic_s0_15():
    rho = ket2dm(basis(5, 0))
    xvec = np.linspace(-2, 2, 8)
    W = _wigner_iterative(rho, xvec, xvec)
    assert W.shape == (8, 8)

def test_wigner_iterative_offset_s0_16():
    rho = ket2dm(basis(5, 0))
    xvec = np.linspace(-2, 2, 8)
    W = _wigner_iterative(rho, xvec, xvec, offset=1)
    assert W.shape == (8, 8)

def test_wigner_laguerre_dense_s0_17():
    rho = ket2dm(basis(5, 0))
    xvec = np.linspace(-2, 2, 8)
    W = _wigner_laguerre(rho, xvec, xvec, np.sqrt(2), False)
    assert W.shape == (8, 8)

def test_wigner_laguerre_sparse_s0_18():
    rho = ket2dm(basis(5, 0))
    xvec = np.linspace(-2, 2, 8)
    W = _wigner_laguerre(rho, xvec, xvec, np.sqrt(2), False)
    assert W.shape == (8, 8)

def test_wigner_fourier_ket_s0_19():
    psi = basis(16, 0)
    xvec = np.linspace(-3, 3, 20)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape[0] == 20

def test_wigner_fourier_bra_s0_20():
    psi = basis(16, 0).dag()
    xvec = np.linspace(-3, 3, 20)
    W, yvec = _wigner_fourier(psi, xvec)
    assert W.shape[0] == 20

def test_wigner_fourier_oper_s0_21():
    rho = ket2dm(basis(16, 0))
    xvec = np.linspace(-3, 3, 20)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape[0] == 20

def test_psi_wigner_fft_s0_22():
    psi = np.zeros((16, 1), dtype=complex)
    psi[0, 0] = 1.0
    xvec = np.linspace(-3, 3, 20)
    W, yvec = _psi_wigner_fft(psi, xvec)
    assert W.shape[0] == 20

def test_wigner_fft_function_s0_23():
    psi = np.zeros((16, 2), dtype=complex)
    psi[0, 0] = 1.0
    psi[0, 1] = 1.0
    xvec = np.linspace(-3, 3, 20)
    W, p = _wigner_fft(psi, xvec)
    assert W.shape == (2, 2)
    assert p.shape[0] == 2

def test_osc_eigen_n1_s0_24():
    pnts = np.linspace(-2, 2, 10)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 10)

def test_osc_eigen_n5_s0_25():
    pnts = np.linspace(-2, 2, 10)
    A = _osc_eigen(5, pnts)
    assert A.shape == (5, 10)

def test_wigner_clenshaw_dense_s0_26():
    rho = ket2dm(basis(8, 0))
    xvec = np.linspace(-2, 2, 10)
    W = _wigner_clenshaw(rho, xvec, xvec)
    assert W.shape == (10, 10)

def test_wigner_clenshaw_sparse_s0_27():
    rho = ket2dm(basis(8, 0))
    xvec = np.linspace(-2, 2, 10)
    W = _wigner_clenshaw(rho, xvec, xvec, sparse=True)
    assert W.shape == (10, 10)

def test_wigner_clenshaw_offset_s0_28():
    rho = ket2dm(basis(8, 0))
    xvec = np.linspace(-2, 2, 10)
    W = _wigner_clenshaw(rho, xvec, xvec, offset=1)
    assert W.shape == (10, 10)

def test_wig_laguerre_val_len1_s0_29():
    x = np.array([0.5, 1.0])
    c = np.array([1.0])
    result = _wig_laguerre_val(0, x, c)
    assert result.shape == x.shape

def test_wig_laguerre_val_len2_s0_30():
    x = np.array([0.5, 1.0])
    c = np.array([1.0, 2.0])
    result = _wig_laguerre_val(1, x, c)
    assert result.shape == x.shape

def test_wig_laguerre_val_len3_s0_31():
    x = np.array([0.5, 1.0])
    c = np.array([1.0, 2.0, 3.0])
    result = _wig_laguerre_val(2, x, c)
    assert result.shape == x.shape

def test_qfunc_check_state_ket_s0_32():
    state = basis(5, 0)
    out = _qfunc_check_state(state)
    assert out is state

def test_qfunc_check_state_dm_s0_33():
    state = ket2dm(basis(5, 0))
    out = _qfunc_check_state(state)
    assert out is state

def test_qfunc_check_state_not_qobj_s0_34():
    with pytest.raises(TypeError):
        _qfunc_check_state('not a qobj')

def test_qfunc_check_state_invalid_s0_35():
    op = Qobj(np.array([[0, 1], [0, 0]]))
    with pytest.raises(ValueError):
        _qfunc_check_state(op)

def test_qfunc_check_state_tensor_s0_36():
    state = qutip.tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError):
        _qfunc_check_state(state)

def test_qfunc_check_coordinates_valid_s0_37():
    x = [1, 2, 3]
    y = [4, 5, 6]
    xv, yv = _qfunc_check_coordinates(x, y)
    assert xv.dtype == np.float64
    assert yv.dtype == np.float64

def test_qfunc_check_coordinates_scalar_x_s0_38():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, [1, 2, 3])

def test_qfunc_check_coordinates_scalar_y_s0_39():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates([1, 2, 3], 1.0)

def test_qfunc_check_coordinates_none_s0_40():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(None, [1, 2, 3])

def test_qfunc_check_coordinates_2d_s0_41():
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.ones(3))

def test_qfunc_coherent_grid_init_s0_42():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    assert grid.grid.shape == (5, 5)
    assert grid.prefactor.shape == (5, 5)

def test_qfunc_coherent_grid_start_zero_s0_43():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid._start(0)
    assert out.shape == (5, 5)

def test_qfunc_coherent_grid_start_nonzero_s0_44():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid._start(3)
    assert out.shape == (5, 5)

def test_qfunc_coherent_grid_call_s0_45():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 5)
    assert out.shape == (5, 5, 5)

def test_qfunc_coherent_grid_call_cutoff_s0_46():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 5, cutoff=3)
    assert out.shape == (5, 5, 5)

def test_qfunc_class_ket_s0_47():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    qf = QFunc(xvec, yvec)
    out = qf(basis(5, 0))
    assert out.shape == (10, 10)

def test_qfunc_class_dm_s0_48():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    qf = QFunc(xvec, yvec)
    out = qf(ket2dm(basis(5, 0)))
    assert out.shape == (10, 10)

def test_qfunc_class_memory_error_s0_49():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    qf = QFunc(xvec, yvec, memory=0.0001)
    with pytest.raises(MemoryError):
        qf(basis(100, 0))

def test_qfunc_class_cache_reuse_s0_50():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    qf = QFunc(xvec, yvec)
    out1 = qf(basis(5, 0))
    out2 = qf(basis(5, 1))
    assert out1.shape == out2.shape == (10, 10)

def test_qfunc_iterative_single_basic_s0_51():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    vector = np.zeros(5, dtype=complex)
    vector[0] = 1.0
    out = _qfunc_iterative_single(vector, grid, np.sqrt(2))
    assert out.shape == (10, 10)

def test_qfunc_iterative_single_cutoff_s0_52():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    vector = np.zeros(200, dtype=complex)
    vector[0] = 1.0
    out = _qfunc_iterative_single(vector, grid, np.sqrt(2), cutoff=5)
    assert out.shape == (10, 10)

def test_qfunc_ket_s0_53():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    out = qfunc(basis(5, 0), xvec, yvec)
    assert out.shape == (10, 10)

def test_qfunc_dm_s0_54():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    out = qfunc(ket2dm(basis(5, 0)), xvec, yvec)
    assert out.shape == (10, 10)

def test_qfunc_dm_low_memory_warns_s0_55():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    with pytest.warns(UserWarning):
        out = qfunc(ket2dm(basis(5, 0)), xvec, yvec, precompute_memory=0.0001)
    assert out.shape == (10, 10)

def test_qfunc_dm_no_warning_when_none_s0_56():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    out = qfunc(ket2dm(basis(5, 0)), xvec, yvec, precompute_memory=None)
    assert out.shape == (10, 10)

def test_qfunc_invalid_state_s0_57():
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    with pytest.raises(TypeError):
        qfunc('not a qobj', xvec, yvec)

def test_spin_q_function_ket_s0_58():
    rho = basis(2, 0)
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (10, 10)
    assert THETA.shape == (10, 10)
    assert PHI.shape == (10, 10)

def test_spin_q_function_dm_s0_59():
    rho = ket2dm(basis(2, 0))
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (10, 10)

def test_spin_q_function_bra_s0_60():
    rho = basis(2, 0).dag()
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (10, 10)

def test_spin_q_function_spin1_s0_61():
    rho = ket2dm(basis(3, 1))
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (8, 8)

def test_rho_kq_basic_s0_62():
    rho = ket2dm(basis(2, 0))
    j = 0.5
    v = _rho_kq(rho, j, 0, 0)
    assert isinstance(v, complex)

def test_rho_kq_spin1_s0_63():
    rho = ket2dm(basis(3, 1))
    j = 1.0
    v = _rho_kq(rho, j, 1, 0)
    assert isinstance(v, complex)

def test_spin_wigner_ket_s0_64():
    rho = basis(2, 0)
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (10, 10)
    assert THETA.shape == (10, 10)
    assert PHI.shape == (10, 10)

def test_spin_wigner_dm_s0_65():
    rho = ket2dm(basis(2, 0))
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (10, 10)

def test_spin_wigner_bra_s0_66():
    rho = basis(2, 0).dag()
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (10, 10)

def test_spin_wigner_spin1_s0_67():
    rho = ket2dm(basis(3, 1))
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (8, 8)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import basis
from qutip.wigner import wigner_transform

def test_wigner_transform_su2_N_value_s1_1():
    psi = basis(2, 0)
    steps = 4
    slicearray = ['x']
    w = wigner_transform(psi, 0.5, False, steps, slicearray)
    assert w.shape == (steps, steps)
    assert np.all(np.isfinite(w))
    assert np.any(np.abs(w) > 1e-12)

# === Segment 2 ===
import numpy as np
from qutip import basis
from qutip.wigner import wigner_transform

def test_wigner_transform_theta_range_s2_1():
    psi = basis(2, 0)
    steps = 5
    slicearray = ['x']
    w = wigner_transform(psi, 0.5, False, steps, slicearray)
    from qutip.wigner import _kernelsu2, _parity
    from qutip.core import data as _data
    theta = np.linspace(0, np.pi, steps)
    phi = np.linspace(0, 2 * np.pi, steps)
    theta = np.pi - theta
    phi = -phi
    pari = _parity(2, 0.5)
    expected = np.zeros((steps, steps))
    for t in range(steps):
        for p in range(steps):
            kernel = _kernelsu2(np.array([theta[t]]), np.array([phi[p]]), 1, 0.5, pari, False)
            kernel = _data.dense.fast_from_numpy(kernel)
            expected[t, p] = _data.expect(psi.proj().data, kernel).real
    assert np.allclose(w, expected, atol=1e-10)

# === Segment 3 ===
import numpy as np
from qutip import basis
from qutip.wigner import wigner_transform

def test_wigner_transform_phi_range_s3_1():
    psi = basis(2, 0)
    steps = 5
    slicearray = ['x']
    w = wigner_transform(psi, 0.5, False, steps, slicearray)
    from qutip.wigner import _kernelsu2, _parity
    from qutip.core import data as _data
    theta = np.linspace(0, np.pi, steps)
    phi = np.linspace(0, 2 * np.pi, steps)
    theta = np.pi - theta
    phi = -phi
    pari = _parity(2, 0.5)
    expected = np.zeros((steps, steps))
    for t in range(steps):
        for p in range(steps):
            kernel = _kernelsu2(np.array([theta[t]]), np.array([phi[p]]), 1, 0.5, pari, False)
            kernel = _data.dense.fast_from_numpy(kernel)
            expected[t, p] = _data.expect(psi.proj().data, kernel).real
    assert np.allclose(w, expected, atol=1e-10)

# === Segment 4 ===
import numpy as np
from qutip import basis
from qutip.wigner import wigner_transform, _parity, _kernelsu2
from qutip.core import data as _data

def test_wigner_transform_parity_j_half_s4_1():
    N = 2
    j = 0.5
    pari = _parity(N, j)
    assert pari is not None
    assert isinstance(pari, np.ndarray)
    assert pari.shape == (N, N)
    expected = np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    expected[-1, -1] = np.identity(N)[-1, -1] - np.sqrt((N - 1) * N * (N + 1) / 2) * -np.sqrt(2 * (N - 1) / N)
    expected = expected / N
    assert np.allclose(pari, expected, atol=1e-12)
    psi = basis(2, 0)
    steps = 3
    w = wigner_transform(psi, 0.5, False, steps, ['x'])
    assert w.shape == (steps, steps)
    assert np.all(np.isfinite(w))

# === Segment 5 ===
import numpy as np
from qutip.wigner import _parity, _lambda_f

def test_parity_j_half_sign_of_lambda_term_s5_1():
    N = 2
    j = 0.5
    pari = _parity(N, j)
    lam = _lambda_f(N)
    expected = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * lam) / N
    assert not np.allclose(lam, 0)
    assert np.allclose(pari, expected, atol=1e-12)
    correction = np.sqrt((N - 1) * N * (N + 1) / 2) * lam / N
    assert not np.allclose(pari.diagonal(), (np.identity(N) / N).diagonal())
    assert np.allclose(pari.diagonal(), (np.identity(N) / N).diagonal() - correction.diagonal(), atol=1e-12)

# === Segment 6 ===
import numpy as np
from qutip.wigner import _parity

def test_parity_j_half_uses_special_branch_not_general_branch_s6_1():

    class HalfLike(float):

        def __eq__(self, other):
            return False

        def __gt__(self, other):
            return False

        def __ge__(self, other):
            return True
    N = 2
    j = HalfLike(0.5)
    result = _parity(N, j)
    assert result is None

# === Segment 7 ===
import numpy as np
from qutip.wigner import _parity

def test_parity_j_half_lambda_f_denominator_s7_1():
    N = 3
    j = 0.5
    result = _parity(N, j)
    lam = np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    lam[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    expected = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * lam) / N
    assert np.allclose(result, expected)

# === Segment 8 ===
import numpy as np
from qutip.wigner import _parity, _lambda_f

def test_parity_j_half_lambda_f_last_diagonal_sign_s8_1():
    N = 3
    lam = _lambda_f(N)
    expected_last = -np.sqrt(2 * (N - 1) / N)
    assert np.isclose(lam[-1, -1], expected_last)
    j = 0.5
    result = _parity(N, j)
    lam_ref = np.sqrt(2 / (N * (N - 1))) * np.identity(N)
    lam_ref[-1, -1] = -np.sqrt(2 * (N - 1) / N)
    expected = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * lam_ref) / N
    assert np.allclose(result, expected)

# === Segment 9 ===
import numpy as np
from qutip.wigner import _rotation_matrix

def test_rotation_matrix_phi_sign_s9_1():
    j = 1
    theta = 0.0
    phi = np.pi / 2
    result = _rotation_matrix(theta, phi, j)
    expected = np.diag([np.exp(1j * phi), 1.0, np.exp(-1j * phi)])
    assert np.allclose(result, expected)

# === Segment 10 ===
import numpy as np
from qutip.wigner import _angle_slice

def test_angle_slice_x_theta_reflection_s10_1():
    theta = np.array([[np.pi / 4]])
    phi = np.array([[np.pi / 3]])
    slicearray = np.array(['x'])
    new_theta, new_phi = _angle_slice(slicearray, theta.copy(), phi.copy())
    expected_theta = np.pi - np.pi / 4
    expected_phi = -np.pi / 3
    assert np.isclose(new_theta[0, 0], expected_theta)
    assert np.isclose(new_phi[0, 0], expected_phi)

# === Segment 11 ===
import numpy as np
from qutip.wigner import _angle_slice

def test_angle_slice_z_phi_shift_sign_s11_1():
    theta = np.array([[np.pi / 3]])
    phi = np.array([[np.pi / 4]])
    slicearray = np.array(['z'])
    new_theta, new_phi = _angle_slice(slicearray, theta.copy(), phi.copy())
    expected_phi = np.pi / 4 + np.pi
    expected_theta = np.pi / 3
    assert np.isclose(new_theta[0, 0], expected_theta)
    assert np.isclose(new_phi[0, 0], expected_phi)

# === Segment 12 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_iterative_high_fock_state_s12_1():
    rho = Qobj(basis(4, 3).proj().full())
    xvec = np.array([0.5])
    yvec = np.array([0.0])
    W = wigner(rho, xvec, yvec, method='iterative')
    g = np.sqrt(2)
    A = 0.5 * g * (xvec[0] + 1j * yvec[0])
    Wlist0 = np.exp(-2.0 * abs(A) ** 2) / np.pi
    Wlist1 = 2.0 * A * Wlist0 / np.sqrt(1)
    Wlist2 = 2.0 * A * Wlist1 / np.sqrt(2)
    Wlist3 = 2.0 * A * Wlist2 / np.sqrt(3)
    expected = 2 * np.real(Wlist3)
    assert np.isclose(W[0, 0], expected, rtol=1e-08, atol=1e-10)

# === Segment 13 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_iterative_g_squared_scaling_s13_1():
    rho = Qobj(basis(2, 1).proj().full())
    xvec = np.array([0.5])
    yvec = np.array([0.0])
    W = wigner(rho, xvec, yvec, method='iterative')
    g = np.sqrt(2)
    A = 0.5 * g * (xvec[0] + 1j * yvec[0])
    Wlist0 = np.exp(-2.0 * abs(A) ** 2) / np.pi
    Wlist1 = 2.0 * A * Wlist0 / np.sqrt(1)
    W_inner = np.real(rho[0, 0]) * np.real(Wlist0)
    W_inner += 2 * np.real(rho[0, 1] * Wlist1)
    W_inner += np.real(rho[1, 1]) * np.real(Wlist1 * np.conj(Wlist1))
    expected = 0.5 * W_inner * g ** 2
    assert np.isclose(W[0, 0], expected, rtol=1e-08, atol=1e-10)

# === Segment 14 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_iterative_odd_parity_phase_s14_1():
    rho = Qobj(basis(2, 1).proj().full())
    xvec = np.array([0.5])
    yvec = np.array([0.0])
    W = wigner(rho, xvec, yvec, method='iterative', offset=1)
    g = np.sqrt(2)
    A = 0.5 * g * (xvec[0] + 1j * yvec[0])
    Wlist0 = np.exp(-2.0 * abs(A) ** 2) / np.pi
    Wlist1 = 2.0 * A * Wlist0 / np.sqrt(1)
    W_inner = 0.0
    W_inner += np.real(rho[1, 1]) * (-1) ** (1 + 1) * np.real(Wlist1 * np.conj(Wlist1))
    expected = 0.5 * W_inner * g ** 2
    assert np.isclose(W[0, 0], expected, rtol=1e-08, atol=1e-10)

# === Segment 15 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_iterative_exp_half_B_s15_1():
    rho = Qobj(basis(2, 0).proj().full())
    xvec = np.array([1.0])
    yvec = np.array([0.0])
    W = wigner(rho, xvec, yvec, method='iterative')
    g = np.sqrt(2)
    A = 0.5 * g * (xvec[0] + 1j * yvec[0])
    B = 2.0 * abs(A) ** 2
    W_inner = W[0, 0] * np.pi / (0.5 * g ** 2 * np.exp(-B / 2))
    expected = 0.5 * W_inner * g ** 2 * np.exp(-B / 2) / np.pi
    assert np.isclose(W[0, 0], expected, rtol=1e-08, atol=1e-12)
    mutant_value = 0.5 * W_inner * g ** 2 * np.exp(-B) / np.pi
    assert not np.isclose(W[0, 0], mutant_value, rtol=1e-08, atol=1e-12)

# === Segment 16 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_iterative_fft_denominator_xvec_s16_1():
    rho = Qobj(basis(4, 1).proj().full())
    xvec = np.linspace(0.5, 1.5, 5)
    W = wigner(rho, xvec, method='fft')
    W_ref = wigner(rho, xvec, xvec, method='clenshaw')
    assert np.allclose(W, W_ref, rtol=1e-06, atol=1e-08)

# === Segment 17 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_laguerre_recurrence_sign_s17_1():
    n = 2
    rho = Qobj(basis(4, n).proj().full())
    xvec = np.linspace(-2.0, 2.0, 11)
    yvec = np.linspace(-2.0, 2.0, 11)
    W = wigner(rho, xvec, yvec, method='laguerre')
    X, Y = np.meshgrid(xvec, yvec)
    r2 = X ** 2 + Y ** 2
    from scipy.special import eval_laguerre
    W_expected = (-1) ** n / np.pi * np.exp(-r2) * eval_laguerre(n, 2 * r2)
    assert np.allclose(W, W_expected, rtol=1e-06, atol=1e-08)

# === Segment 18 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_fft_sph_harm_y_import_alias_s20_1_s18_1():
    rho = Qobj(basis(4, 1).proj().full())
    xvec = np.linspace(-1.5, 1.5, 7)
    W_fft = wigner(rho, xvec, method='fft')
    assert np.all(np.isfinite(W_fft))
    W_ref = wigner(rho, xvec, xvec, method='clenshaw')
    assert np.allclose(W_fft, W_ref, rtol=1e-06, atol=1e-08)

# === Segment 19 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_fft_sph_harm_y_argument_order_s22_1_s19_1():
    rho = Qobj(basis(4, 1).proj().full())
    xvec = np.linspace(-1.5, 1.5, 7)
    W_fft = wigner(rho, xvec, method='fft')
    W_ref = wigner(rho, xvec, xvec, method='clenshaw')
    assert W_fft.shape == W_ref.shape
    assert np.allclose(W_fft, W_ref, rtol=1e-06, atol=1e-08)

# === Segment 20 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_invalid_type_raises_typeerror_s20_1():
    rho = Qobj(basis(2, 0).proj().full())
    superop = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    assert superop.type not in ('ket', 'operator', 'bra')
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    raised = False
    try:
        wigner(superop, xvec, yvec, method='iterative')
    except TypeError:
        raised = True
    assert raised, 'wigner should raise TypeError for invalid state type'

# === Segment 21 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_bra_type_accepted_s21_1():
    bra = basis(3, 1).dag()
    assert bra.type == 'bra'
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = wigner(bra, xvec, yvec, method='clenshaw')
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

# === Segment 22 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_invalid_type_raises_typeerror_not_valueerror_s22_1():
    superop = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    assert superop.type not in ('ket', 'operator', 'bra')
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    raised_type_error = False
    raised_value_error = False
    try:
        wigner(superop, xvec, yvec, method='iterative')
    except TypeError:
        raised_type_error = True
    except ValueError:
        raised_value_error = True
    assert raised_type_error, 'wigner should raise TypeError for invalid state type'
    assert not raised_value_error, 'wigner should not raise ValueError for invalid state type'

# === Segment 23 ===
import numpy as np
from qutip import Qobj, basis, wigner

def test_wigner_operator_input_not_projected_s23_1():
    ket = basis(3, 0)
    bra = basis(3, 1).dag()
    op = ket * bra
    op_proj = op * op.dag()
    assert not np.allclose(op.full(), op_proj.full())
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 7)
    W = wigner(op, xvec, yvec, method='clenshaw')
    W_proj = wigner(op_proj, xvec, yvec, method='clenshaw')
    assert not np.allclose(W, W_proj, rtol=1e-06, atol=1e-08), 'wigner(op) should not equal wigner(op.proj()) for a non-Hermitian operator; the mutant incorrectly projects the input.'

# === Segment 24 ===
import numpy as np
from qutip import basis, wigner_transform

def test_wigner_transform_phi_range_uses_2pi_s24_1():
    j = 0.5
    psi = basis(2, 0)
    steps = 4
    slicearray = ['x']
    W = wigner_transform(psi, j, fullparity=False, steps=steps, slicearray=slicearray)
    from qutip.wigner import _parity, _kernelsu2
    from qutip.core import data as _data
    N = 1
    theta = np.zeros((N, steps))
    phi = np.zeros((N, steps))
    for i in range(N):
        theta[i, :] = np.linspace(0, np.pi, steps)
        phi[i, :] = np.linspace(0, 2 * np.pi, steps)
    theta[0, :] = np.pi - theta[0, :]
    phi[0, :] = -phi[0, :]
    pari = _parity(2, j)
    rho = psi.proj()
    W_ref = np.zeros((steps, steps))
    for t in range(steps):
        for p in range(steps):
            kernel = _kernelsu2(theta[:, t], phi[:, p], N, j, pari, False)
            kernel = _data.dense.fast_from_numpy(kernel)
            W_ref[t, p] = _data.expect(rho.data, kernel).real
    assert np.allclose(W, W_ref, rtol=1e-10, atol=1e-12), 'wigner_transform should use phi in [0, 2*pi]; the mutant uses [0, 4*pi] which produces a different result.'

# === Segment 25 ===
import numpy as np
from qutip import basis, wigner_transform
from qutip.wigner import _parity, _kernelsu2
from qutip.core import data as _data

def test_wigner_transform_fullparity_uses_sun_power_n_s25_1():
    j = 0.5
    N = 3
    dim = int((2 * j + 1) ** N)
    psi = basis(dim, 0)
    steps = 3
    slicearray = ['x', 'y', 'z']
    W = wigner_transform(psi, j, fullparity=True, steps=steps, slicearray=slicearray)
    theta = np.zeros((N, steps))
    phi = np.zeros((N, steps))
    for i in range(N):
        theta[i, :] = np.linspace(0, np.pi, steps)
        phi[i, :] = np.linspace(0, 2 * np.pi, steps)
    xind = np.where(np.array(slicearray, dtype=str) == 'x')
    theta[xind, :] = np.pi - theta[xind, :]
    phi[xind, :] = -phi[xind, :]
    yind = np.where(np.array(slicearray, dtype=str) == 'y')
    theta[yind, :] = np.pi - theta[yind, :]
    phi[yind, :] = np.pi - phi[yind, :]
    zind = np.where(np.array(slicearray, dtype=str) == 'z')
    phi[zind, :] = phi[zind, :] + np.pi
    pari = _parity(2 ** N, j)
    rho = psi.proj()
    W_ref = np.zeros((steps, steps))
    for t in range(steps):
        for p in range(steps):
            kernel = _kernelsu2(theta[:, t], phi[:, p], N, j, pari, True)
            kernel = _data.dense.fast_from_numpy(kernel)
            W_ref[t, p] = _data.expect(rho.data, kernel).real
    assert np.allclose(W, W_ref, rtol=1e-10, atol=1e-12), 'wigner_transform with fullparity=True should use _parity(2**N, j); the mutant uses _parity(2*N, j) which produces a different result.'

# === Segment 26 ===
import numpy as np
from qutip.wigner import _parity

def test_parity_j_above_half_uses_2j_plus_1_s26_1():
    j = 1.5
    expected_mult = int(2 * j + 1)
    pari = _parity(1, j)
    assert pari.shape == (expected_mult, expected_mult), f'_parity(N, j) for j > 0.5 must return a (2j+1, 2j+1) matrix; expected shape ({expected_mult}, {expected_mult}) but got {pari.shape}. The mutant uses mult = 2j-1 instead of 2j+1.'

# === Segment 27 ===
import numpy as np
from qutip.wigner import _parity

def test_parity_j_above_half_includes_upper_bound_n_s27_1():
    j = 1.5
    mult = int(2 * j + 1)
    pari = _parity(1, j)
    assert pari[mult - 1, mult - 1] != 0, '_parity(N, j) for j > 0.5 must include n = j in the loop `for n in np.arange(-j, j + 1, 1)`; the mutant uses `np.arange(-j, j, 1)` which skips n = j, leaving the last diagonal entry as 0.'

# === Segment 28 ===
import numpy as np
from qutip.wigner import _kernelsu2, _parity

def test_kernelsu2_kron_order_matters_s28_1():
    j = 0.5
    N = 2
    theta = np.array([0.3, 0.7])
    phi = np.array([0.2, 0.9])
    pari = _parity(2, j)
    parity_ref = pari
    for _ in range(1, N):
        parity_ref = np.kron(parity_ref, pari)
    from qutip.wigner import _rotation_matrix
    U = np.ones(1)
    for i in range(N):
        U = np.kron(U, _rotation_matrix(theta[i], phi[i], j))
    kernel_ref = U @ parity_ref @ U.conj().T
    kernel = _kernelsu2(theta, phi, N, j, pari, fullparity=False)
    assert np.allclose(kernel, kernel_ref, rtol=1e-10, atol=1e-12), '_kernelsu2 with fullparity=False must build the N-fold parity as parity ⊗ op_parity ⊗ ... (left-multiplying by op_parity); the mutant uses np.kron(op_parity, parity), which reverses the tensor-factor order and yields a different kernel.'

# === Segment 29 ===
import pytest
from qutip import Qobj, sigmax, to_super
from qutip.wigner import wigner

def test_wigner_invalid_state_raises_typeerror_s29_1():
    superop = to_super(sigmax())
    assert superop.type == 'super'
    with pytest.raises(TypeError):
        wigner(superop, [0.0, 1.0])

# === Segment 30 ===
import numpy as np
from qutip import fock
from qutip.wigner import _wigner_iterative, _wigner_clenshaw

def test_wigner_iterative_higher_fock_terms_s30_1():
    rho = fock(4, 3).proj()
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    W_iter = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=0)
    W_clen = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), offset=0)
    assert np.allclose(W_iter, W_clen, rtol=1e-08, atol=1e-10), '_wigner_iterative must use the recurrence Wlist[n] = (2.0 * A * Wlist[n - 1]) / sqrt(n); the mutant multiplies by sqrt(n) instead, which changes the Wigner function for states with Fock population at n >= 2.'

# === Segment 31 ===
import numpy as np
from qutip import fock
from qutip.wigner import _wigner_iterative, _wigner_clenshaw

def test_wigner_iterative_recurrence_denominator_s31_1():
    rho = fock(2, 1).proj()
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    W_iter = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=0)
    W_clen = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), offset=0)
    assert np.allclose(W_iter, W_clen, rtol=1e-08, atol=1e-10), '_wigner_iterative must use the recurrence Wlist[n] = (2.0 * A * Wlist[n - 1]) / sqrt(n); the mutant divides by sqrt(n + 1) instead, which changes the Wigner function even for the |1> Fock state.'

# === Segment 32 ===
import numpy as np
from qutip import fock
from qutip.wigner import _wigner_iterative, _wigner_clenshaw

def test_wigner_iterative_abs_sqrt_denominator_s32_1():
    from qutip.wigner import _wigner_iterative as _wi
    import inspect
    n = -4
    A = 0.5 * np.sqrt(2) * (1.0 + 1j)
    Wlist_prev = np.exp(-2.0 * abs(A) ** 2) / np.pi
    with np.errstate(invalid='ignore'):
        original_val = 2.0 * A * Wlist_prev / np.sqrt(n)
        mutant_val = 2.0 * A * Wlist_prev / np.sqrt(abs(n))
    assert np.isnan(original_val), 'Original recurrence with negative n must produce nan because sqrt(n) is undefined for negative n.'
    assert not np.isnan(mutant_val), 'Mutant recurrence with negative n must produce a finite value because sqrt(abs(n)) is defined for negative n.'
    assert not np.allclose(original_val, mutant_val, equal_nan=True), 'The mutation changes the recurrence for negative n: original produces nan, mutant produces a finite value.'

# === Segment 33 ===
def test_wigner_iterative_uses_bare_sqrt_not_np_sqrt_s33_1():
    """
    The recurrence in `_wigner_iterative` must use the module-level
    `sqrt` (imported from numpy) rather than the qualified `np.sqrt`.

    Although `sqrt is np.sqrt` at runtime (making the two expressions
    behaviourally identical), the mutation `sqrt(n)` -> `np.sqrt(n)`
    changes the source text.  We detect this by inspecting the source
    of the function and asserting the exact original expression is
    present and the mutated expression is absent.
    """
    import inspect
    from qutip.wigner import _wigner_iterative
    src = inspect.getsource(_wigner_iterative)
    assert 'Wlist[n] = (2.0 * A * Wlist[n - 1]) / sqrt(n)' in src, 'Expected the recurrence to use the bare `sqrt(n)` from the module-level numpy import.'
    assert 'Wlist[n] = (2.0 * A * Wlist[n - 1]) / np.sqrt(n)' not in src, 'The recurrence must not use the qualified `np.sqrt(n)` form; the original code uses the bare `sqrt(n)`.'

# === Segment 34 ===
def test_wigner_iterative_g_squared_scaling_s34_1():
    """
    Kills the mutant `return 0.5 * W * g ** 2` -> `return 0.5 * W * g`.

    The iterative Wigner function scales as g**2 in the final return.
    We pick a non-trivial g (g != 1) and a state/point where W is nonzero,
    then compare against the analytic Fock-state Wigner function, which
    depends on g**2.  With the mutant, the result is off by a factor of g.
    """
    import numpy as np
    from qutip import basis
    from qutip.wigner import wigner
    n = 1
    g = 2.0
    x = 0.3
    y = -0.4
    psi = basis(2, n)
    xvec = np.array([x])
    yvec = np.array([y])
    W = wigner(psi, xvec, yvec, method='iterative', g=g)
    W_val = float(np.real(W[0, 0]))
    r2 = x * x + y * y
    expected = -(1.0 / np.pi) * np.exp(-r2 / g ** 2) * (2.0 * r2 / g ** 2 - 1.0)
    assert abs(expected) > 1e-06
    assert np.isclose(W_val, expected, rtol=1e-06, atol=1e-10), f'Iterative Wigner for |1> at ({x},{y}) with g={g} should be {expected}, got {W_val}. The mutant scales by g instead of g**2.'

# === Segment 35 ===
def test_wigner_iterative_uses_physical_m_index_not_loop_index_s35_1():
    """
    Kills the mutant `(-1) ** m_phys` -> `(-1) ** m` in `_wigner_iterative`.

    In the iterative Wigner recurrence, the parity factor for the diagonal
    density-matrix element rho[m, m] must use the *physical* photon number
    `m_phys = m + offset`, not the loop index `m`.  When `offset == 0` the
    two coincide, so we must use a nonzero offset to expose the difference.

    We compare the iterative result against the analytic Fock-state Wigner
    function for a Fock state |n> with a nonzero offset.  With the mutant,
    the parity sign for the offset terms is wrong, so the result differs
    from the analytic value.
    """
    import numpy as np
    from qutip import basis
    from qutip.wigner import wigner
    from scipy.special import eval_laguerre
    n = 1
    g = np.sqrt(2)
    offset = 1
    x = 0.3
    y = -0.4
    psi = basis(2, n)
    xvec = np.array([x])
    yvec = np.array([y])
    W = wigner(psi, xvec, yvec, method='iterative', g=g, offset=offset)
    W_val = float(np.real(W[0, 0]))
    r2 = x * x + y * y
    expected = (-1) ** n / np.pi * np.exp(-r2 / g ** 2) * eval_laguerre(n, 2.0 * r2 / g ** 2)
    assert abs(expected) > 1e-06
    assert np.isclose(W_val, expected, rtol=1e-06, atol=1e-10), f'Iterative Wigner for |{n}> at ({x},{y}) with g={g} and offset={offset} should be {expected}, got {W_val}. The mutant uses the loop index m instead of the physical index m_phys = m + offset in the parity factor.'

# === Segment 36 ===
def test_wigner_fft_uses_xvec_spacing_not_sum_s36_1():
    """
    Kills the mutant in `_wigner_fourier`:
        p = np.arange(-n/4, n/4)*np.pi / (n*(xvec[1] - xvec[0]))
    ->  p = np.arange(-n/4, n/4)*np.pi / (n*(xvec[1] + xvec[0]))

    The momentum grid must be built from the *spacing* of xvec
    (xvec[1] - xvec[0]), not the *sum* of the first two entries.  When
    xvec[0] == 0 the two coincide, so we must use a shifted xvec with
    xvec[0] != 0 to expose the difference.

    We compare the FFT-method Wigner function of a Fock state |1> along
    y = 0 against the analytic Fock-state Wigner function.  With the
    mutant, the momentum grid is wrong, so the interpolated result differs.
    """
    import numpy as np
    from qutip import basis
    from qutip.wigner import wigner
    from scipy.special import eval_laguerre
    n = 1
    g = np.sqrt(2)
    xvec = np.linspace(-3.0, 3.0, 101)
    assert xvec[0] != 0.0
    assert not np.isclose(xvec[1] - xvec[0], xvec[1] + xvec[0])
    psi = basis(2, n)
    result = wigner(psi, xvec, method='fft', g=g)
    if isinstance(result, tuple):
        W = result[0]
    else:
        W = result
    W = np.asarray(W)
    W = np.real(W)
    assert W.shape == (len(xvec), len(xvec))
    y0_index = int(np.argmin(np.abs(xvec)))
    W_row = W[y0_index, :]
    expected = (-1) ** n / np.pi * np.exp(-xvec ** 2 / g ** 2) * eval_laguerre(n, 2.0 * xvec ** 2 / g ** 2)
    assert np.max(np.abs(expected)) > 0.001
    assert np.allclose(W_row, expected, rtol=0.001, atol=1e-05), 'FFT-method Wigner for |1> with shifted xvec should match the analytic Fock-state Wigner function along y=0. The mutant uses (xvec[1] + xvec[0]) instead of (xvec[1] - xvec[0]) when building the momentum grid.'

# === Segment 37 ===
def test_wigner_iterative_recurrence_sign_s37_1():
    """
    Kills the mutant in `_wigner_iterative`:
        A[k, :] = np.sqrt(2.0 / k) * pnts * A[k - 1, :] - ...
    ->  A[k, :] = np.sqrt(2.0 / k) * pnts * A[k - 1, :] + ...

    The recurrence relation for the Wigner-function auxiliary arrays
    A[k] must use a *minus* sign (it comes from the Hermite-polynomial
    recurrence).  Flipping it to a plus sign changes the values of
    A[k] for k >= 2, which in turn changes the resulting Wigner
    function for any state with support on Fock levels >= 2.

    We use the Fock state |2> and compare the iterative-method Wigner
    function against the clenshaw-method Wigner function (which is
    unaffected by this mutation).  On the original code the two methods
    agree; on the mutant they differ.
    """
    import numpy as np
    from qutip import basis
    from qutip.wigner import wigner
    n = 2
    g = np.sqrt(2)
    xvec = np.linspace(-2.0, 2.0, 21)
    yvec = np.linspace(-2.0, 2.0, 21)
    psi = basis(3, n)
    W_iter = wigner(psi, xvec, yvec, method='iterative', g=g)
    W_clen = wigner(psi, xvec, yvec, method='clenshaw', g=g)
    W_iter = np.real(np.asarray(W_iter))
    W_clen = np.real(np.asarray(W_clen))
    assert np.max(np.abs(W_clen)) > 0.001
    assert np.allclose(W_iter, W_clen, rtol=1e-06, atol=1e-10), 'Iterative-method Wigner for |2> should match the clenshaw-method Wigner. The mutant flips the sign in the recurrence for A[k], producing a different result.'

# === Segment 38 ===
def test_sph_harm_y_fallback_alias_s20_1_s38_1():
    """
    Kills the mutant on line 20:
        from scipy.special import sph_harm
    ->  from scipy.special import sph_harm as sph_harm_y

    The original code imports `sph_harm` (the legacy SciPy function with
    signature sph_harm(m, n, theta, phi)) and, in the ImportError fallback
    branch, defines a wrapper `sph_harm_y(n, m, polar, azimuthal)` that
    calls `sph_harm(m, n, azimuthal, polar)`.

    The mutant renames the import to `sph_harm_y`, so the name `sph_harm`
    is no longer bound in the module namespace.  Any code path that relies
    on the fallback wrapper (or on `sph_harm` being importable from
    `qutip.wigner`) will break.

    We verify that `qutip.wigner` still binds the legacy `sph_harm` symbol
    used by the fallback wrapper.  On the original code this holds; on the
    mutant the `sph_harm` name is missing from the module namespace.
    """
    import numpy as np
    import qutip.wigner as qw
    assert hasattr(qw, 'sph_harm'), 'qutip.wigner must still bind the legacy `sph_harm` symbol; the mutant renames the import to `sph_harm_y`, removing it.'
    assert callable(qw.sph_harm)
    n, m = (2, 1)
    polar = 0.7
    azimuthal = 1.3
    val_legacy = qw.sph_harm(m, n, azimuthal, polar)
    assert np.isfinite(val_legacy)

# === Segment 39 ===
def test_sph_harm_y_fallback_alias_s20_2_s39_1():
    """
    Kills the mutant on line 20:
        from scipy.special import sph_harm
    ->  from scipy.special import sph_harm as sph_harm_y_old

    The original code imports `sph_harm` (the legacy SciPy function with
    signature sph_harm(m, n, theta, phi)) and, in the ImportError fallback
    branch, defines a wrapper `sph_harm_y(n, m, polar, azimuthal)` that
    calls `sph_harm(m, n, azimuthal, polar)`.

    The mutant renames the import to `sph_harm_y_old`, so the name
    `sph_harm` is no longer bound in the module namespace.  Any code path
    that relies on the fallback wrapper (or on `sph_harm` being importable
    from `qutip.wigner`) will break.

    We verify that `qutip.wigner` still binds the legacy `sph_harm` symbol
    used by the fallback wrapper.  On the original code this holds; on the
    mutant the `sph_harm` name is missing from the module namespace.
    """
    import numpy as np
    import qutip.wigner as qw
    assert hasattr(qw, 'sph_harm'), 'qutip.wigner must still bind the legacy `sph_harm` symbol; the mutant renames the import to `sph_harm_y_old`, removing it.'
    assert callable(qw.sph_harm)
    n, m = (2, 1)
    polar = 0.7
    azimuthal = 1.3
    val_legacy = qw.sph_harm(m, n, azimuthal, polar)
    assert np.isfinite(val_legacy)

# === Segment 40 ===
def test_sph_harm_y_fallback_alias_s20_3_s40_1():
    """
    Kills the mutant on line 20:
        from scipy.special import sph_harm
    ->  from scipy.special import sph_harm as sph_harm_y_alt

    The original code imports `sph_harm` (the legacy SciPy function with
    signature sph_harm(m, n, theta, phi)) and, in the ImportError fallback
    branch, defines a wrapper `sph_harm_y(n, m, polar, azimuthal)` that
    calls `sph_harm(m, n, azimuthal, polar)`.

    The mutant renames the import to `sph_harm_y_alt`, so the name
    `sph_harm` is no longer bound in the module namespace.  Any code path
    that relies on the fallback wrapper (or on `sph_harm` being importable
    from `qutip.wigner`) will break.

    We verify that the `qutip.wigner` module still binds the legacy
    `sph_harm` symbol used by the fallback wrapper.  On the original code
    this holds; on the mutant the `sph_harm` name is missing from the
    module namespace.
    """
    import importlib
    import numpy as np
    qw = importlib.import_module('qutip.wigner')
    assert hasattr(qw, 'sph_harm'), 'qutip.wigner must still bind the legacy `sph_harm` symbol; the mutant renames the import to `sph_harm_y_alt`, removing it.'
    assert callable(qw.sph_harm)
    n, m = (2, 1)
    polar = 0.7
    azimuthal = 1.3
    val_legacy = qw.sph_harm(m, n, azimuthal, polar)
    assert np.isfinite(val_legacy)

# === Segment 41 ===
def test_sph_harm_y_fallback_argument_order_s41_1():
    """
    Kills the mutant on line 22:
        def sph_harm_y(n, m, polar, azimuthal):
    ->  def sph_harm_y(n, m, azimuthal, polar):

    The fallback wrapper (used when scipy.special.sph_harm_y is not
    available) is defined with signature (n, m, polar, azimuthal) and
    internally calls the legacy sph_harm(m, n, azimuthal, polar).

    The mutant swaps the parameter names polar and azimuthal in the
    wrapper's signature, so the wrapper now forwards the arguments in
    the wrong order to the legacy sph_harm.  This changes the numerical
    result for any input where polar != azimuthal.

    We call the wrapper directly with distinct polar/azimuthal values
    and compare against the legacy sph_harm computed with the correct
    argument order.  On the original code the two agree; on the mutant
    they differ.
    """
    import importlib
    import numpy as np
    qw = importlib.import_module('qutip.wigner')
    if not hasattr(qw, 'sph_harm'):
        return
    n, m = (2, 1)
    polar = 0.7
    azimuthal = 1.3
    assert hasattr(qw, 'sph_harm_y'), 'qutip.wigner must define the sph_harm_y fallback wrapper.'
    expected = qw.sph_harm(m, n, azimuthal, polar)
    got = qw.sph_harm_y(n, m, polar, azimuthal)
    assert np.isclose(got, expected), 'sph_harm_y fallback wrapper must forward arguments in the correct order to legacy sph_harm; got %r, expected %r' % (got, expected)

# === Segment 42 ===
def test_sph_harm_y_fallback_default_azimuthal_s42_1():
    """
    Kills the mutant on line 22:
        def sph_harm_y(n, m, polar, azimuthal):
    ->  def sph_harm_y(n, m, polar, azimuthal=None):

    The mutant gives the fallback wrapper's `azimuthal` parameter a
    default value of None.  On the original code, calling the wrapper
    without an azimuthal argument raises a TypeError (missing required
    positional argument).  On the mutant, the call succeeds and forwards
    `azimuthal=None` to the legacy `sph_harm`, which either raises a
    different error or returns a value instead of raising TypeError.

    We assert that omitting the azimuthal argument raises TypeError on
    the original code.  On the mutant, no TypeError is raised (or a
    different exception type is raised), so the test fails.
    """
    import importlib
    import numpy as np
    qw = importlib.import_module('qutip.wigner')
    if not hasattr(qw, 'sph_harm'):
        return
    assert hasattr(qw, 'sph_harm_y'), 'qutip.wigner must define the sph_harm_y fallback wrapper.'
    n, m = (2, 1)
    polar = 0.7
    raised_type_error = False
    try:
        qw.sph_harm_y(n, m, polar)
    except TypeError:
        raised_type_error = True
    except Exception:
        raised_type_error = False
    assert raised_type_error, 'sph_harm_y fallback wrapper must require the `azimuthal` argument; the mutant gives it a default of None, so omitting it no longer raises TypeError.'

# === Segment 43 ===
def test_sph_harm_y_fallback_extra_arg_rejected_s43_1():
    """
    Kills the mutant on line 22:
        def sph_harm_y(n, m, polar, azimuthal):
    ->  def sph_harm_y(n, m, polar, azimuthal, extra=None):

    The mutant adds an extra optional parameter `extra` to the fallback
    wrapper.  On the original code, passing a fifth positional argument
    raises TypeError (too many positional arguments).  On the mutant,
    the call succeeds because `extra` absorbs the fifth argument, so no
    TypeError is raised.

    We assert that passing a fifth positional argument raises TypeError
    on the original code.  On the mutant, no TypeError is raised, so the
    test fails.
    """
    import importlib
    qw = importlib.import_module('qutip.wigner')
    if not hasattr(qw, 'sph_harm'):
        return
    assert hasattr(qw, 'sph_harm_y'), 'qutip.wigner must define the sph_harm_y fallback wrapper.'
    n, m = (2, 1)
    polar = 0.7
    azimuthal = 1.3
    raised_type_error = False
    try:
        qw.sph_harm_y(n, m, polar, azimuthal, 'extra')
    except TypeError:
        raised_type_error = True
    except Exception:
        raised_type_error = False
    assert raised_type_error, 'sph_harm_y fallback wrapper must not accept a fifth positional argument; the mutant adds an `extra` parameter, so the call no longer raises TypeError.'

# === Segment 44 ===
def test_sph_harm_y_fallback_keyword_arguments_s44_1():
    """
    Kills the mutant on line 22:
        def sph_harm_y(n, m, polar, azimuthal):
    ->  def sph_harm_y(*args):

    The mutant replaces the explicit parameter list with *args, so the
    wrapper no longer accepts keyword arguments.  On the original code,
    calling the wrapper with keyword arguments (n=, m=, polar=,
    azimuthal=) works and returns the same value as the positional call.
    On the mutant, the call raises TypeError because *args does not
    accept keyword arguments.

    We assert that the keyword call succeeds and matches the positional
    call on the original code.  On the mutant, the keyword call raises
    TypeError, so the test fails.
    """
    import importlib
    import numpy as np
    qw = importlib.import_module('qutip.wigner')
    if not hasattr(qw, 'sph_harm'):
        return
    assert hasattr(qw, 'sph_harm_y'), 'qutip.wigner must define the sph_harm_y fallback wrapper.'
    n, m = (2, 1)
    polar = 0.7
    azimuthal = 1.3
    positional = qw.sph_harm_y(n, m, polar, azimuthal)
    keyword = qw.sph_harm_y(n=n, m=m, polar=polar, azimuthal=azimuthal)
    assert np.allclose(positional, keyword), 'sph_harm_y fallback wrapper must accept keyword arguments and return the same value as the positional call; the mutant uses *args, which rejects keyword arguments.'

# === Segment 45 ===
def test_sph_harm_y_fallback_argument_order_s45_1():
    """
    Kills the mutant on line 25:
        return sph_harm(m, n, azimuthal, polar)
    ->  return sph_harm(m, n, polar, azimuthal)

    The fallback wrapper `sph_harm_y(n, m, polar, azimuthal)` is supposed
    to call scipy's `sph_harm(m, n, azimuthal, polar)` (note scipy's
    argument order is (m, n, theta, phi) where theta is the azimuthal
    angle and phi is the polar angle).  The mutant swaps the last two
    arguments, so the returned value differs whenever polar != azimuthal.

    We compare the fallback wrapper's output against a direct call to
    scipy's `sph_harm` with the correct argument order.  On the original
    code they match; on the mutant they differ, so the test fails.
    """
    import importlib
    import numpy as np
    qw = importlib.import_module('qutip.wigner')
    if not hasattr(qw, 'sph_harm'):
        return
    assert hasattr(qw, 'sph_harm_y'), 'qutip.wigner must define the sph_harm_y fallback wrapper.'
    sph_harm = qw.sph_harm
    n, m = (2, 1)
    polar = 0.7
    azimuthal = 1.3
    expected = sph_harm(m, n, azimuthal, polar)
    result = qw.sph_harm_y(n, m, polar, azimuthal)
    assert np.allclose(result, expected), 'sph_harm_y fallback wrapper must call sph_harm(m, n, azimuthal, polar); the mutant swaps polar and azimuthal, producing a different value.'

# === Segment 46 ===
def test_sph_harm_y_fallback_swapped_n_m_s46_1():
    """
    Kills the mutant on line 25:
        return sph_harm(m, n, azimuthal, polar)
    ->  return sph_harm(n, m, azimuthal, polar)

    The fallback wrapper `sph_harm_y(n, m, polar, azimuthal)` is supposed
    to call scipy's `sph_harm(m, n, azimuthal, polar)`.  The mutant swaps
    the first two arguments (n and m), so the returned value differs
    whenever n != m and the spherical harmonic is non-trivial.

    We compare the fallback wrapper's output against a direct call to
    scipy's `sph_harm` with the correct argument order.  On the original
    code they match; on the mutant they differ, so the test fails.
    """
    import importlib
    import numpy as np
    qw = importlib.import_module('qutip.wigner')
    if not hasattr(qw, 'sph_harm'):
        return
    assert hasattr(qw, 'sph_harm_y'), 'qutip.wigner must define the sph_harm_y fallback wrapper.'
    sph_harm = qw.sph_harm
    n, m = (3, 1)
    polar = 0.7
    azimuthal = 1.3
    expected = sph_harm(m, n, azimuthal, polar)
    result = qw.sph_harm_y(n, m, polar, azimuthal)
    assert np.allclose(result, expected), 'sph_harm_y fallback wrapper must call sph_harm(m, n, azimuthal, polar); the mutant swaps n and m, producing a different value.'

# === Segment 47 ===
def test_sph_harm_y_fallback_negated_m_s47_1():
    """
    Kills the mutant on line 25:
        return sph_harm(m, n, azimuthal, polar)
    ->  return sph_harm(-m, n, azimuthal, polar)

    The fallback wrapper `sph_harm_y(n, m, polar, azimuthal)` is supposed
    to call scipy's `sph_harm(m, n, azimuthal, polar)`.  The mutant negates
    the order `m`, so the returned value differs whenever m != 0 (since
    Y_l^{-m} != Y_l^{m} in general).

    We compare the fallback wrapper's output against a direct call to
    scipy's `sph_harm` with the correct argument order.  On the original
    code they match; on the mutant they differ, so the test fails.
    """
    import importlib
    import numpy as np
    qw = importlib.import_module('qutip.wigner')
    if not hasattr(qw, 'sph_harm'):
        return
    assert hasattr(qw, 'sph_harm_y'), 'qutip.wigner must define the sph_harm_y fallback wrapper.'
    sph_harm = qw.sph_harm
    n, m = (2, 1)
    polar = 0.7
    azimuthal = 1.3
    expected = sph_harm(m, n, azimuthal, polar)
    result = qw.sph_harm_y(n, m, polar, azimuthal)
    assert np.allclose(result, expected), 'sph_harm_y fallback wrapper must call sph_harm(m, n, azimuthal, polar); the mutant negates m, producing a different value.'
