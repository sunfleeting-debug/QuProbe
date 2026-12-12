# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, coherent, fock, sigmax, sigmaz, jmat, destroy
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform

def test_wigner_ket_returns_2d_array_s0_1_s0_1_s0_1_s0_1_s0_1():
    psi = coherent(20, 0.5)
    xvec = np.linspace(-3, 3, 21)
    W = wigner(psi, xvec, xvec)
    assert W.shape == (21, 21)
    assert np.isrealobj(W)

def test_wigner_density_matrix_matches_ket_s0_2_s0_2_s0_2_s0_2_s0_2():
    psi = coherent(20, 0.5)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 21)
    W_ket = wigner(psi, xvec, xvec)
    W_dm = wigner(rho, xvec, xvec)
    assert np.allclose(W_ket, W_dm, atol=1e-08)

def test_wigner_vacuum_peak_at_origin_s0_3_s0_3_s0_3_s0_3_s0_3():
    psi = fock(20, 0)
    xvec = np.linspace(-3, 3, 41)
    W = wigner(psi, xvec, xvec)
    iy, ix = np.unravel_index(np.argmax(W), W.shape)
    assert abs(xvec[ix]) < 0.2
    assert abs(xvec[iy]) < 0.2
    assert np.isclose(W.max(), 1 / np.pi, atol=0.001)

def test_wigner_normalization_s0_4_s0_4_s0_4_s0_4_s0_4():
    psi = coherent(20, 0.5)
    xvec = np.linspace(-5, 5, 101)
    W = wigner(psi, xvec, xvec)
    dx = xvec[1] - xvec[0]
    integral = np.sum(W) * dx * dx
    assert np.isclose(integral, 1.0, atol=0.01)

def test_wigner_methods_agree_s0_5_s0_5_s0_5_s0_5_s0_5():
    psi = coherent(15, 0.3 + 0.2j)
    xvec = np.linspace(-3, 3, 21)
    W_clenshaw = wigner(psi, xvec, xvec, method='clenshaw')
    W_laguerre = wigner(psi, xvec, xvec, method='laguerre')
    W_iterative = wigner(psi, xvec, xvec, method='iterative')
    assert np.allclose(W_clenshaw, W_laguerre, atol=1e-06)
    assert np.allclose(W_clenshaw, W_iterative, atol=1e-06)

def test_wigner_fft_method_s0_6_s0_6_s0_6_s0_6_s0_6():
    psi = coherent(20, 0.5)
    xvec = np.linspace(-3, 3, 21)
    W, yvec = wigner(psi, xvec, method='fft')
    assert W.shape[0] == 21
    assert W.shape[1] == yvec.size

def test_wigner_bra_input_s0_7_s0_7_s0_7_s0_7_s0_7():
    psi = coherent(20, 0.5)
    bra = psi.dag()
    xvec = np.linspace(-3, 3, 21)
    W_ket = wigner(psi, xvec, xvec)
    W_bra = wigner(bra, xvec, xvec)
    assert np.allclose(W_ket, W_bra, atol=1e-08)

def test_wigner_invalid_state_type_raises_s0_8_s0_8_s0_8_s0_8_s0_8():
    sup = qutip.spre(sigmaz())
    xvec = np.linspace(-3, 3, 11)
    with pytest.raises(TypeError):
        wigner(sup, xvec, xvec)

def test_wigner_invalid_method_raises_s0_9_s0_9_s0_9_s0_9_s0_9():
    psi = coherent(10, 0.5)
    xvec = np.linspace(-3, 3, 11)
    with pytest.raises(TypeError):
        wigner(psi, xvec, xvec, method='not-a-method')

def test_wigner_sparse_option_s0_10_s0_10_s0_10_s0_10_s0_10():
    psi = coherent(15, 0.5)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 21)
    W_dense = wigner(rho, xvec, xvec, sparse=False)
    W_sparse = wigner(rho, xvec, xvec, sparse=True)
    assert np.allclose(W_dense, W_sparse, atol=1e-08)

def test_wigner_offset_s0_11_s0_11_s0_11_s0_11_s0_11():
    psi = fock(20, 2)
    xvec = np.linspace(-3, 3, 21)
    W = wigner(psi, xvec, xvec, offset=1)
    assert W.shape == (21, 21)

def test_qfunc_ket_returns_2d_array_s0_12_s0_12_s0_12_s0_12_s0_12():
    psi = coherent(20, 0.5)
    xvec = np.linspace(-3, 3, 21)
    Q = qfunc(psi, xvec, xvec)
    assert Q.shape == (21, 21)
    assert np.isrealobj(Q)

def test_qfunc_density_matrix_matches_ket_s0_13_s0_13_s0_13_s0_13_s0_13():
    psi = coherent(20, 0.5)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 21)
    Q_ket = qfunc(psi, xvec, xvec)
    Q_dm = qfunc(rho, xvec, xvec)
    assert np.allclose(Q_ket, Q_dm, atol=1e-08)

def test_qfunc_vacuum_peak_at_origin_s0_14_s0_14_s0_14_s0_14_s0_14():
    psi = fock(20, 0)
    xvec = np.linspace(-3, 3, 41)
    Q = qfunc(psi, xvec, xvec)
    iy, ix = np.unravel_index(np.argmax(Q), Q.shape)
    assert abs(xvec[ix]) < 0.2
    assert abs(xvec[iy]) < 0.2
    assert np.isclose(Q.max(), 1 / (2 * np.pi), atol=0.001)

def test_qfunc_normalization_s0_15_s0_15_s0_15_s0_15_s0_15():
    psi = coherent(20, 0.5)
    xvec = np.linspace(-5, 5, 101)
    Q = qfunc(psi, xvec, xvec)
    dx = xvec[1] - xvec[0]
    integral = np.sum(Q) * dx * dx
    assert np.isclose(integral, 1.0, atol=0.01)

def test_qfunc_invalid_state_raises_s0_16_s0_16_s0_16_s0_16_s0_16():
    with pytest.raises(TypeError):
        qfunc('not a state', np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))

def test_qfunc_invalid_coordinates_raises_s0_17_s0_17_s0_17_s0_17_s0_17():
    psi = coherent(10, 0.5)
    with pytest.raises(TypeError):
        qfunc(psi, 0.5, np.linspace(-1, 1, 5))
    with pytest.raises(TypeError):
        qfunc(psi, np.linspace(-1, 1, 5), None)

def test_qfunc_2d_coordinates_raises_s0_18_s0_18_s0_18_s0_18_s0_18():
    psi = coherent(10, 0.5)
    with pytest.raises(ValueError):
        qfunc(psi, np.zeros((2, 2)), np.linspace(-1, 1, 5))

def test_qfunc_tensor_state_raises_s0_19_s0_19_s0_19_s0_19_s0_19():
    psi = qutip.tensor(coherent(5, 0.5), coherent(5, 0.5))
    xvec = np.linspace(-1, 1, 5)
    with pytest.raises(ValueError):
        qfunc(psi, xvec, xvec)

def test_qfunc_class_matches_function_s0_20_s0_20_s0_20_s0_20_s0_20():
    psi = coherent(20, 0.5)
    xvec = np.linspace(-3, 3, 21)
    Q_class = QFunc(xvec, xvec)(psi)
    Q_func = qfunc(psi, xvec, xvec)
    assert np.allclose(Q_class, Q_func, atol=1e-08)

def test_qfunc_class_density_matrix_s0_21_s0_21_s0_21_s0_21_s0_21():
    psi = coherent(20, 0.5)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 21)
    Q_class = QFunc(xvec, xvec)(rho)
    Q_func = qfunc(rho, xvec, xvec)
    assert np.allclose(Q_class, Q_func, atol=1e-08)

def test_qfunc_class_memory_error_s0_22_s0_22_s0_22_s0_22_s0_22():
    psi = coherent(200, 0.5)
    xvec = np.linspace(-3, 3, 21)
    qf = QFunc(xvec, xvec, memory=0.0001)
    with pytest.raises(MemoryError):
        qf(psi)

def test_spin_q_function_returns_arrays_s0_23_s0_23_s0_23_s0_23_s0_23():
    rho = qutip.spin_state(1, 0)
    theta = np.linspace(0, np.pi, 11)
    phi = np.linspace(0, 2 * np.pi, 11)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (11, 11)
    assert THETA.shape == (11, 11)
    assert PHI.shape == (11, 11)
    assert np.isrealobj(Q)

def test_spin_q_function_ket_input_s0_24_s0_24_s0_24_s0_24_s0_24():
    psi = qutip.spin_state(1, 0)
    theta = np.linspace(0, np.pi, 11)
    phi = np.linspace(0, 2 * np.pi, 11)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_dm, _, _ = spin_q_function(psi.proj(), theta, phi)
    assert np.allclose(Q_ket, Q_dm, atol=1e-08)

def test_spin_wigner_returns_arrays_s0_25_s0_25_s0_25_s0_25_s0_25():
    rho = qutip.spin_state(1, 0)
    theta = np.linspace(0, np.pi, 11)
    phi = np.linspace(0, 2 * np.pi, 11)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (11, 11)
    assert THETA.shape == (11, 11)
    assert PHI.shape == (11, 11)
    assert np.isrealobj(W)

def test_spin_wigner_ket_input_s0_26_s0_26_s0_26_s0_26_s0_26():
    psi = qutip.spin_state(1, 0)
    theta = np.linspace(0, np.pi, 11)
    phi = np.linspace(0, 2 * np.pi, 11)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_dm, _, _ = spin_wigner(psi.proj(), theta, phi)
    assert np.allclose(W_ket, W_dm, atol=1e-08)

def test_spin_wigner_spin_half_s0_27_s0_27_s0_27_s0_27_s0_27():
    rho = qutip.spin_state(0.5, 0.5)
    theta = np.linspace(0, np.pi, 11)
    phi = np.linspace(0, 2 * np.pi, 11)
    W, _, _ = spin_wigner(rho, theta, phi)
    assert W.shape == (11, 11)
    assert np.all(np.isfinite(W))

def test_wigner_transform_invalid_state_raises_s0_28_s0_28_s0_28_s0_28_s0_28():
    sup = qutip.spre(sigmaz())
    with pytest.raises(TypeError):
        wigner_transform(sup, 0.5, False, 5, ['x', 'y', 'z'])
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, coherent, sigmax, sigmay, sigmaz, jmat, destroy
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wig_laguerre_val, _parity, _lambda_f, _rotation_matrix, _angle_slice, _osc_eigen

def test_wigner_invalid_state_type_raises_s1_1_s0_29_s0_29_s0_29_s0_29():
    with pytest.raises(AttributeError):
        wigner('not a qobj', np.linspace(-3, 3, 5))

def test_wigner_invalid_method_raises_s1_2_s0_30_s0_30_s0_30_s0_30():
    psi = basis(4, 0)
    with pytest.raises(TypeError):
        wigner(psi, np.linspace(-3, 3, 5), np.linspace(-3, 3, 5), method='not-a-method')

def test_wigner_fft_with_offset_returns_notimplemented_s1_3_s0_31_s0_31_s0_31_s0_31():
    psi = basis(4, 0)
    result = wigner(psi, np.linspace(-3, 3, 5), method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_wigner_fft_ket_returns_tuple_s1_4_s0_32_s0_32_s0_32_s0_32():
    psi = basis(4, 0)
    W, yvec = wigner(psi, np.linspace(-3, 3, 5), method='fft')
    assert W.shape[0] == 5
    assert yvec.shape[0] == W.shape[1]

def test_wigner_fft_operator_returns_tuple_s1_5_s0_33_s0_33_s0_33_s0_33():
    rho = qutip.thermal_dm(4, 0.5)
    W, yvec = wigner(rho, np.linspace(-3, 3, 5), method='fft')
    assert W.shape[0] == 5

def test_wigner_fft_bra_input_s1_6_s0_34_s0_34_s0_34_s0_34():
    psi = basis(4, 0)
    bra = psi.dag()
    W, yvec = wigner(bra, np.linspace(-3, 3, 5), method='fft')
    assert W.shape[0] == 5

def test_wigner_bra_input_other_methods_s1_7_s0_35_s0_35_s0_35_s0_35():
    bra = basis(4, 0).dag()
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    W = wigner(bra, xvec, yvec, method='clenshaw')
    assert W.shape == (5, 5)

def test_wigner_iterative_matches_clenshaw_vacuum_s1_8_s0_36_s0_36_s0_36_s0_36():
    psi = basis(4, 0)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    W_iter = wigner(psi, xvec, yvec, method='iterative')
    W_clen = wigner(psi, xvec, yvec, method='clenshaw')
    assert np.allclose(W_iter, W_clen, atol=1e-08)

def test_wigner_laguerre_matches_clenshaw_s1_9_s0_37_s0_37_s0_37_s0_37():
    psi = (basis(4, 0) + basis(4, 1)).unit()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    W_clen = wigner(psi, xvec, yvec, method='clenshaw')
    assert np.allclose(W_lag, W_clen, atol=1e-08)

def test_wigner_laguerre_sparse_parfor_s1_10_s0_38_s0_38_s0_38_s0_38():
    rho = qutip.thermal_dm(4, 0.3)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    assert W.shape == (5, 5)

def test_wigner_clenshaw_sparse_flag_s1_11_s0_39_s0_39_s0_39_s0_39():
    rho = qutip.thermal_dm(4, 0.3)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    assert np.allclose(W_dense, W_sparse, atol=1e-08)

def test_wigner_offset_iterative_s1_12_s0_40_s0_40_s0_40_s0_40():
    psi = basis(6, 2)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(psi, xvec, yvec, method='iterative', offset=1)
    assert W.shape == (5, 5)

def test_wigner_offset_clenshaw_s1_13_s0_41_s0_41_s0_41_s0_41():
    psi = basis(6, 2)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(psi, xvec, yvec, method='clenshaw', offset=1)
    assert W.shape == (5, 5)

def test_wigner_offset_laguerre_s1_14_s0_42_s0_42_s0_42_s0_42():
    psi = basis(6, 2)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(psi, xvec, yvec, method='laguerre', offset=1)
    assert W.shape == (5, 5)

def test_wigner_g_parameter_s1_15_s0_43_s0_43_s0_43_s0_43():
    psi = basis(4, 0)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W1 = wigner(psi, xvec, yvec, g=np.sqrt(2))
    W2 = wigner(psi, xvec, yvec, g=1.0)
    assert not np.allclose(W1, W2)

def test_qfunc_check_state_non_qobj_raises_s1_16_s0_44_s0_44_s0_44_s0_44():
    with pytest.raises(TypeError):
        _qfunc_check_state(np.array([1, 0]))

def test_qfunc_check_state_ket_ok_s1_17_s0_45_s0_45_s0_45_s0_45():
    psi = basis(3, 0)
    assert _qfunc_check_state(psi) is psi

def test_qfunc_check_state_dm_ok_s1_18_s0_46_s0_46_s0_46_s0_46():
    rho = qutip.thermal_dm(3, 0.5)
    assert _qfunc_check_state(rho) is rho

def test_qfunc_check_state_non_hermitian_raises_s1_19_s0_47_s0_47_s0_47_s0_47():
    rho = Qobj(np.array([[0, 1], [0, 0]]))
    with pytest.raises(ValueError):
        _qfunc_check_state(rho)

def test_qfunc_check_state_tensor_structure_raises_s1_20_s0_48_s0_48_s0_48_s0_48():
    psi = qutip.tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError):
        _qfunc_check_state(psi)

def test_qfunc_check_state_unnormalized_dm_raises_s1_21_s0_49_s0_49_s0_49_s0_49():
    rho = Qobj(np.array([[2.0, 0], [0, 0]]))
    with pytest.raises(ValueError):
        _qfunc_check_state(rho)

def test_qfunc_check_coordinates_scalar_x_raises_s1_22_s0_50_s0_50_s0_50_s0_50():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(1.0, np.linspace(-1, 1, 3))

def test_qfunc_check_coordinates_none_y_raises_s1_23_s0_51_s0_51_s0_51_s0_51():
    with pytest.raises(TypeError):
        _qfunc_check_coordinates(np.linspace(-1, 1, 3), None)

def test_qfunc_check_coordinates_2d_raises_s1_24_s0_52_s0_52_s0_52_s0_52():
    with pytest.raises(ValueError):
        _qfunc_check_coordinates(np.ones((2, 2)), np.linspace(-1, 1, 3))

def test_qfunc_check_coordinates_ok_s1_25_s0_53_s0_53_s0_53_s0_53():
    x = [0, 1, 2]
    y = [0, 1, 2]
    xv, yv = _qfunc_check_coordinates(x, y)
    assert xv.dtype == np.float64
    assert yv.dtype == np.float64

def test_qfunc_ket_returns_array_s1_26_s0_54_s0_54_s0_54_s0_54():
    psi = coherent(10, 0.5)
    xvec = np.linspace(-3, 3, 7)
    yvec = np.linspace(-3, 3, 7)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (7, 7)
    assert np.all(Q >= 0)

def test_qfunc_dm_returns_array_s1_27_s0_55_s0_55_s0_55_s0_55():
    rho = qutip.thermal_dm(10, 0.5)
    xvec = np.linspace(-3, 3, 7)
    yvec = np.linspace(-3, 3, 7)
    Q = qfunc(rho, xvec, yvec)
    assert Q.shape == (7, 7)

def test_qfunc_dm_low_memory_warns_s1_28_s0_56_s0_56_s0_56_s0_56():
    rho = qutip.thermal_dm(10, 0.5)
    xvec = np.linspace(-3, 3, 7)
    yvec = np.linspace(-3, 3, 7)
    with pytest.warns(UserWarning):
        Q = qfunc(rho, xvec, yvec, precompute_memory=1e-09)
    assert Q.shape == (7, 7)

def test_qfunc_dm_no_warning_when_memory_none_s1_29_s0_57_s0_57_s0_57_s0_57():
    rho = qutip.thermal_dm(10, 0.5)
    xvec = np.linspace(-3, 3, 7)
    yvec = np.linspace(-3, 3, 7)
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter('error')
        Q = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert Q.shape == (7, 7)

def test_qfunc_invalid_state_raises_s1_30_s0_58_s0_58_s0_58_s0_58():
    with pytest.raises(TypeError):
        qfunc('bad', np.linspace(-1, 1, 3), np.linspace(-1, 1, 3))

def test_qfunc_cutoff_parameter_s1_31_s0_59_s0_59_s0_59_s0_59():
    psi = coherent(20, 0.5)
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    Q1 = qfunc(psi, xvec, yvec, cutoff=5)
    Q2 = qfunc(psi, xvec, yvec, cutoff=170)
    assert Q1.shape == Q2.shape

def test_qfunc_class_ket_s1_32_s0_60_s0_60_s0_60_s0_60():
    psi = coherent(10, 0.5)
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    qf = QFunc(xvec, yvec)
    Q = qf(psi)
    assert Q.shape == (5, 5)

def test_qfunc_class_dm_s1_33_s0_61_s0_61_s0_61_s0_61():
    rho = qutip.thermal_dm(10, 0.5)
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    qf = QFunc(xvec, yvec)
    Q = qf(rho)
    assert Q.shape == (5, 5)

def test_qfunc_class_memory_error_s1_34_s0_62_s0_62_s0_62_s0_62():
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    qf = QFunc(xvec, yvec, memory=1e-09)
    psi = coherent(10, 0.5)
    with pytest.raises(MemoryError):
        qf(psi)

def test_qfunc_class_reuses_cache_s1_35_s0_63_s0_63_s0_63_s0_63():
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    qf = QFunc(xvec, yvec)
    psi = coherent(10, 0.5)
    Q1 = qf(psi)
    Q2 = qf(psi)
    assert np.allclose(Q1, Q2)

def test_coherent_grid_start_zero_s1_36_s0_64_s0_64_s0_64_s0_64():
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid._start(0)
    assert out.shape == (3, 3)

def test_coherent_grid_start_nonzero_s1_37_s0_65_s0_65_s0_65_s0_65():
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid._start(2)
    assert out.shape == (3, 3)

def test_coherent_grid_call_basic_s1_38_s0_66_s0_66_s0_66_s0_66():
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 4)
    assert out.shape == (3, 3, 4)

def test_coherent_grid_call_with_cutoff_s1_39_s0_67_s0_67_s0_67_s0_67():
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 10, cutoff=3)
    assert out.shape == (3, 3, 10)

def test_spin_q_function_ket_s1_40_s0_68_s0_68_s0_68_s0_68():
    psi = basis(2, 0)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (5, 5)
    assert THETA.shape == (5, 5)
    assert PHI.shape == (5, 5)

def test_spin_q_function_bra_s1_41_s0_69_s0_69_s0_69_s0_69():
    bra = basis(2, 0).dag()
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    Q, THETA, PHI = spin_q_function(bra, theta, phi)
    assert Q.shape == (4, 4)

def test_spin_q_function_dm_s1_42_s0_70_s0_70_s0_70_s0_70():
    rho = qutip.thermal_dm(3, 0.5)
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (4, 4)

def test_spin_q_function_higher_spin_s1_43_s0_71_s0_71_s0_71_s0_71():
    psi = basis(5, 2)
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (4, 4)

def test_spin_wigner_ket_s1_44_s0_72_s0_72_s0_72_s0_72():
    psi = basis(2, 0)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (5, 5)

def test_spin_wigner_bra_s1_45_s0_73_s0_73_s0_73_s0_73():
    bra = basis(2, 0).dag()
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    W, THETA, PHI = spin_wigner(bra, theta, phi)
    assert W.shape == (4, 4)

def test_spin_wigner_dm_s1_46_s0_74_s0_74_s0_74_s0_74():
    rho = qutip.thermal_dm(3, 0.5)
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (4, 4)

def test_spin_wigner_higher_spin_s1_47_s0_75_s0_75_s0_75_s0_75():
    psi = basis(5, 2)
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (4, 4)

def test_wigner_transform_invalid_type_raises_s1_48_s0_76_s0_76_s0_76_s0_76():
    with pytest.raises(AttributeError):
        wigner_transform('bad', 0.5, False, 4, ['x'])

def test_wigner_transform_ket_s1_49_s0_77_s0_77_s0_77_s0_77():
    psi = basis(2, 0)
    W = wigner_transform(psi, 0.5, False, 4, ['x'])
    assert W.shape == (4, 4)

def test_wigner_transform_bra_s1_50_s0_78_s0_78_s0_78_s0_78():
    bra = basis(2, 0).dag()
    W = wigner_transform(bra, 0.5, False, 4, ['x'])
    assert W.shape == (4, 4)

def test_wigner_transform_dm_raises_s1_51_s0_79_s0_79_s0_79_s0_79():
    rho = qutip.thermal_dm(2, 0.5)
    try:
        W = wigner_transform(rho, 0.5, False, 4, ['x'])
        assert W.shape == (4, 4)
    except TypeError:
        pass

def test_wigner_transform_fullparity_s1_52_s0_80_s0_80_s0_80_s0_80():
    psi = basis(2, 0)
    W = wigner_transform(psi, 0.5, True, 4, ['x'])
    assert W.shape == (4, 4)

def test_wigner_transform_slice_y_s1_53_s0_81_s0_81_s0_81_s0_81():
    psi = basis(2, 0)
    W = wigner_transform(psi, 0.5, False, 4, ['y'])
    assert W.shape == (4, 4)

def test_wigner_transform_slice_z_s1_54_s0_82_s0_82_s0_82_s0_82():
    psi = basis(2, 0)
    W = wigner_transform(psi, 0.5, False, 4, ['z'])
    assert W.shape == (4, 4)

def test_parity_j_half_s1_55_s0_83_s0_83_s0_83_s0_83():
    pi = _parity(2, 0.5)
    assert pi.shape == (2, 2)

def test_parity_j_greater_half_s1_56_s0_84_s0_84_s0_84_s0_84():
    pi = _parity(3, 1.0)
    assert pi.shape == (3, 3)

def test_lambda_f_shape_s1_57_s0_85_s0_85_s0_85_s0_85():
    lam = _lambda_f(3)
    assert lam.shape == (3, 3)

def test_rotation_matrix_shape_s1_58_s0_86_s0_86_s0_86_s0_86():
    R = _rotation_matrix(0.5, 0.5, 0.5)
    assert R.shape == (2, 2)

def test_angle_slice_x_s1_59_s0_87_s0_87_s0_87_s0_87():
    theta = np.ones((1, 4))
    phi = np.ones((1, 4))
    theta2, phi2 = _angle_slice(np.array(['x']), theta, phi)
    assert np.allclose(theta2, np.pi - 1)
    assert np.allclose(phi2, -1)

def test_angle_slice_y_s1_60_s0_88_s0_88_s0_88_s0_88():
    theta = np.ones((1, 4))
    phi = np.ones((1, 4))
    theta2, phi2 = _angle_slice(np.array(['y']), theta, phi)
    assert np.allclose(theta2, np.pi - 1)
    assert np.allclose(phi2, np.pi - 1)

def test_angle_slice_z_s1_61_s0_89_s0_89_s0_89_s0_89():
    theta = np.ones((1, 4))
    phi = np.ones((1, 4))
    theta2, phi2 = _angle_slice(np.array(['z']), theta, phi)
    assert np.allclose(theta2, 1)
    assert np.allclose(phi2, 1 + np.pi)

def test_osc_eigen_n1_s1_62_s0_90_s0_90_s0_90_s0_90():
    A = _osc_eigen(1, np.linspace(-1, 1, 5))
    assert A.shape == (1, 5)

def test_osc_eigen_n3_s1_63_s0_91_s0_91_s0_91_s0_91():
    A = _osc_eigen(3, np.linspace(-1, 1, 5))
    assert A.shape == (3, 5)

def test_wig_laguerre_val_len1_s1_64_s0_92_s0_92_s0_92_s0_92():
    x = np.linspace(0, 1, 4)
    c = np.array([1.0])
    out = _wig_laguerre_val(2, x, c)
    assert out.shape == (4,)

def test_wig_laguerre_val_len2_s1_65_s0_93_s0_93_s0_93_s0_93():
    x = np.linspace(0, 1, 4)
    c = np.array([1.0, 0.5])
    out = _wig_laguerre_val(2, x, c)
    assert out.shape == (4,)

def test_wig_laguerre_val_len3_s1_66_s0_94_s0_94_s0_94_s0_94():
    x = np.linspace(0, 1, 4)
    c = np.array([1.0, 0.5, 0.25])
    out = _wig_laguerre_val(2, x, c)
    assert out.shape == (4,)

def test_wigner_iterative_direct_s1_67_s0_95_s0_95_s0_95_s0_95():
    rho = qutip.thermal_dm(4, 0.5)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = _wigner_iterative(rho, xvec, yvec)
    assert W.shape == (5, 5)

def test_wigner_laguerre_direct_s1_68_s0_96_s0_96_s0_96_s0_96():
    rho = qutip.thermal_dm(4, 0.5)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), False)
    assert W.shape == (5, 5)

def test_wigner_clenshaw_direct_s1_69_s0_97_s0_97_s0_97_s0_97():
    rho = qutip.thermal_dm(4, 0.5)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = _wigner_clenshaw(rho, xvec, yvec)
    assert W.shape == (5, 5)
import numpy as np
import qutip
from qutip.wigner import wigner_transform

def test_wigner_transform_theta_phi_indexing_s1_1_s0_98_s0_98_s0_98():
    psi = (qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    W = wigner_transform(psi, 0.5, False, 5, ['x'])
    expected = np.array([[0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5]])
    psi2 = qutip.basis(2, 0)
    W2 = wigner_transform(psi2, 0.5, False, 5, ['x'])
    from qutip.wigner import _kernelsu2, _parity, _angle_slice
    from qutip import data as _data
    rho = psi2.proj()
    N = 1
    steps = 5
    theta = np.zeros((N, steps))
    phi = np.zeros((N, steps))
    theta[0, :] = np.linspace(0, np.pi, steps)
    phi[0, :] = np.linspace(0, 2 * np.pi, steps)
    theta, phi = _angle_slice(np.array(['x'], dtype=str), theta, phi)
    pari = _parity(2, 0.5)
    ref = np.zeros((steps, steps))
    for t in range(steps):
        for p in range(steps):
            kernel = _kernelsu2(theta[:, t], phi[:, p], N, 0.5, pari, False)
            kernel = _data.dense.fast_from_numpy(kernel)
            ref[t, p] = _data.expect(rho.data, kernel).real
    assert np.allclose(W2, ref), f'wigner_transform theta/phi indexing is incorrect: got\n{W2}\nexpected\n{ref}'
import numpy as np
import qutip
from qutip.wigner import spin_wigner

def test_spin_wigner_theta_phi_argument_order_s1_1_s0_99_s0_99():
    psi = (qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit()
    theta = np.array([0.3, 1.1, 2.4])
    phi = np.array([0.2, 1.7, 4.1])
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    from qutip.wigner import _rho_kq
    from scipy.special import sph_harm_y
    rho = psi.proj()
    J = rho.shape[0]
    j = (J - 1) / 2
    expected = np.zeros_like(THETA, dtype=complex)
    for k in range(int(2 * j) + 1):
        for q in range(-k, k + 1):
            expected += _rho_kq(rho, j, k, q) * sph_harm_y(k, q, THETA, PHI)
    assert np.allclose(W, expected.real), 'spin_wigner must call sph_harm_y(k, q, THETA, PHI), not sph_harm_y(k, q, PHI, THETA)'
    W_swapped, _, _ = spin_wigner(psi, phi, theta)
    assert not np.allclose(W, W_swapped), 'Test setup is degenerate: theta/phi swap does not change output'
import numpy as np
import qutip
from qutip.wigner import QFunc

def test_qfunc_size_mb_uses_16_bytes_per_complex_s1_1_s0_100():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    qf = QFunc(xvec, yvec)
    expected_size_mb = qf._coherent_grid.grid.size * 16 / 1024 ** 2
    assert qf._size_mb == expected_size_mb, f'QFunc._size_mb should use 16 bytes per complex element: got {qf._size_mb}, expected {expected_size_mb}'
    assert qf._max_size == int(qf._memory_mb // expected_size_mb)

# === Segment 1 ===
import numpy as np
import qutip
from qutip.wigner import _rho_kq, clebsch

def test_rho_kq_uses_correct_density_matrix_indexing_s1_1_s1_1():
    psi = (qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit()
    rho = psi.proj()
    j = 0.5
    data = rho.full()

    def ref_rho_kq(k, q):
        v = 0j
        for m1 in np.arange(-j, j + 1):
            for m2 in np.arange(-j, j + 1):
                v += (-1) ** (2 * j - k - m1 - m2) * np.sqrt((2 * k + 1) / (2 * j + 1)) * clebsch(j, k, j, -m1, q, -m2) * data[int(j - m1), int(j - m2)]
        return v

    def swapped_rho_kq(k, q):
        v = 0j
        for m1 in np.arange(-j, j + 1):
            for m2 in np.arange(-j, j + 1):
                v += (-1) ** (2 * j - k - m1 - m2) * np.sqrt((2 * k + 1) / (2 * j + 1)) * clebsch(j, k, j, -m1, q, -m2) * data[int(j - m2), int(j - m1)]
        return v
    found_distinguishing = False
    for k in range(int(2 * j) + 1):
        for q in range(-k, k + 1):
            correct = ref_rho_kq(k, q)
            swapped = swapped_rho_kq(k, q)
            got = _rho_kq(rho, j, k, q)
            assert np.isclose(got, correct), f'_rho_kq indexing is incorrect for k={k}, q={q}: got {got}, expected {correct}'
            if not np.isclose(correct, swapped):
                found_distinguishing = True
    assert found_distinguishing, 'Test setup is degenerate: no (k, q) distinguishes correct from swapped indexing for this rho'
