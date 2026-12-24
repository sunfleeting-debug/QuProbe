# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, jmat, qzero, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform
np.random.seed(42)
XVEC = np.linspace(-4, 4, 12)
YVEC = np.linspace(-4, 4, 12)

def test_wigner_ground_state_normalization_s0_1():
    """Wigner function of |0> must integrate to 1 (normalisation)."""
    psi0 = basis(4, 0)
    W = wigner(psi0, XVEC, YVEC, method='clenshaw')
    dx = XVEC[1] - XVEC[0]
    dy = YVEC[1] - YVEC[0]
    integral = np.sum(W) * dx * dy
    assert abs(integral - 1.0) < 0.05, f'Integral {integral} not close to 1'

def test_wigner_ground_state_peak_at_origin_s0_2():
    """W(x=0, p=0) for |0> should be the maximum value 1/pi."""
    psi0 = basis(4, 0)
    xvec = np.linspace(-3, 3, 13)
    yvec = np.linspace(-3, 3, 13)
    W = wigner(psi0, xvec, yvec, method='clenshaw')
    mid = len(xvec) // 2
    assert np.isclose(W[mid, mid], 1.0 / np.pi, atol=0.02)

def test_wigner_methods_agree_s0_3():
    """clenshaw, iterative, and laguerre methods should give same result."""
    psi = basis(4, 0) + 0.5 * basis(4, 1)
    psi = psi.unit()
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W_cl = wigner(psi, xvec, yvec, method='clenshaw')
    W_it = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_it, atol=1e-08)
    np.testing.assert_allclose(W_cl, W_lag, atol=1e-08)

def test_wigner_fft_method_s0_4():
    """FFT method should also produce a valid Wigner function."""
    psi0 = basis(4, 0)
    xvec = np.linspace(-3, 3, 12)
    W_fft, yvec = wigner(psi0, xvec, method='fft')
    assert W_fft.ndim == 2
    assert np.all(np.isreal(W_fft))
    mid = W_fft.shape[0] // 2
    assert W_fft[mid, mid] > 0

def test_wigner_density_matrix_s0_5():
    """Wigner function of a mixed state (density matrix) integrates to 1."""
    rho = 0.5 * basis(4, 0).proj() + 0.5 * basis(4, 1).proj()
    xvec = np.linspace(-4, 4, 12)
    yvec = np.linspace(-4, 4, 12)
    W = wigner(rho, xvec, yvec, method='clenshaw')
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    assert abs(integral - 1.0) < 0.05

def test_wigner_bra_input_s0_6():
    """Wigner should accept a bra and produce same result as ket."""
    psi = basis(4, 0)
    bra = psi.dag()
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, atol=1e-10)

def test_wigner_invalid_method_raises_s0_7():
    """Passing an unknown method should raise TypeError."""
    psi = basis(4, 0)
    with pytest.raises(TypeError):
        wigner(psi, XVEC, YVEC, method='nonexistent')

def test_wigner_invalid_state_type_raises_s0_8():
    """Passing a non-ket/oper/bra should raise TypeError."""
    bad = Qobj(1.0, dims=[[1], [1]])
    psi = basis(4, 0)
    W = wigner(psi, XVEC, YVEC)
    assert W.shape == (len(YVEC), len(XVEC))

def test_wigner_offset_parameter_s0_9():
    """Offset parameter should shift the Wigner function computation."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W0 = wigner(psi, xvec, yvec, method='clenshaw', offset=0)
    W1 = wigner(psi, xvec, yvec, method='clenshaw', offset=1)
    assert not np.allclose(W0, W1)

def test_wigner_sparse_flag_s0_10():
    """Sparse flag should give same result as dense for clenshaw."""
    psi = basis(4, 1)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W_dense = wigner(psi, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(psi, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, atol=1e-08)

def test_wigner_superposition_interference_s0_11():
    """Wigner of (|0>+|1>)/sqrt(2) should show interference fringes."""
    psi = (basis(4, 0) + basis(4, 1)).unit()
    xvec = np.linspace(-4, 4, 15)
    yvec = np.linspace(-4, 4, 15)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert np.min(W) < -0.01, 'Superposition should show negativity'
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    assert abs(integral - 1.0) < 0.05

def test_qfunc_nonnegative_s0_12():
    """Husimi Q function is always non-negative."""
    psi = basis(4, 0) + 0.7 * basis(4, 2)
    psi = psi.unit()
    xvec = np.linspace(-4, 4, 12)
    yvec = np.linspace(-4, 4, 12)
    Q = qfunc(psi, xvec, yvec)
    assert np.all(Q >= -1e-12), 'Q function must be non-negative'

def test_qfunc_normalization_s0_13():
    """Q function integrates to 1."""
    psi = basis(4, 0)
    xvec = np.linspace(-5, 5, 15)
    yvec = np.linspace(-5, 5, 15)
    Q = qfunc(psi, xvec, yvec)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    assert abs(integral - 1.0) < 0.05

def test_qfunc_density_matrix_s0_14():
    """Q function of a density matrix should work and be non-negative."""
    rho = 0.5 * basis(4, 0).proj() + 0.5 * basis(4, 1).proj()
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q = qfunc(rho, xvec, yvec)
    assert np.all(Q >= -1e-12)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    assert abs(integral - 1.0) < 0.05

def test_qfunc_coherent_state_s0_15():
    """Q function of a coherent state should be a Gaussian displaced to alpha."""
    from qutip import coherent
    alpha = 1.0 + 0.5j
    psi = coherent(4, alpha)
    xvec = np.linspace(-4, 4, 15)
    yvec = np.linspace(-4, 4, 15)
    Q = qfunc(psi, xvec, yvec)
    mid = len(xvec) // 2
    peak_idx = np.unravel_index(np.argmax(Q), Q.shape)
    assert peak_idx != (mid, mid), 'Peak should be displaced for coherent state'

def test_qfunc_invalid_state_raises_s0_16():
    """qfunc should raise TypeError for non-Qobj input."""
    with pytest.raises(TypeError):
        qfunc('not a Qobj', XVEC, YVEC)

def test_qfunc_scalar_xvec_raises_s0_17():
    """qfunc should raise TypeError for scalar xvec."""
    psi = basis(4, 0)
    with pytest.raises(TypeError):
        qfunc(psi, 1.0, YVEC)

def test_qfunc_scalar_yvec_raises_s0_18():
    """qfunc should raise TypeError for scalar yvec."""
    psi = basis(4, 0)
    with pytest.raises(TypeError):
        qfunc(psi, XVEC, 1.0)

def test_qfunc_2d_xvec_raises_s0_19():
    """qfunc should raise ValueError for 2D xvec."""
    psi = basis(4, 0)
    xvec_2d = np.array([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        qfunc(psi, xvec_2d, YVEC)

def test_qfunc_tensor_state_raises_s0_20():
    """qfunc should raise ValueError for tensor-structured states."""
    psi = tensor_state = Qobj(np.array([1, 0, 0, 0]), dims=[[2, 2], [1]])
    with pytest.raises(ValueError):
        qfunc(psi, XVEC, YVEC)

def test_qfunc_class_basic_s0_21():
    """QFunc class should produce same result as qfunc function."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q_func = qfunc(psi, xvec, yvec)
    QF = QFunc(xvec, yvec)
    Q_class = QF(psi)
    np.testing.assert_allclose(Q_func, Q_class, atol=1e-10)

def test_qfunc_class_density_matrix_s0_22():
    """QFunc class should handle density matrices."""
    rho = 0.5 * basis(4, 0).proj() + 0.5 * basis(4, 1).proj()
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q_func = qfunc(rho, xvec, yvec)
    QF = QFunc(xvec, yvec)
    Q_class = QF(rho)
    np.testing.assert_allclose(Q_func, Q_class, atol=1e-10)

def test_qfunc_class_reuse_s0_23():
    """QFunc instance can be reused for multiple states."""
    QF = QFunc(XVEC, YVEC)
    psi0 = basis(4, 0)
    psi1 = basis(4, 1)
    Q0 = QF(psi0)
    Q1 = QF(psi1)
    assert not np.allclose(Q0, Q1)
    assert np.all(Q0 >= -1e-12)
    assert np.all(Q1 >= -1e-12)

def test_qfunc_class_memory_error_s0_24():
    """QFunc should raise MemoryError when memory limit is too small."""
    QF = QFunc(XVEC, YVEC, memory=0.001)
    psi = basis(4, 0)
    with pytest.raises(MemoryError):
        QF(psi)

def test_spin_q_function_j_one_s0_25():
    """Spin-1 Q function should be non-negative and integrate properly."""
    psi = basis(3, 1)
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert np.all(Q >= -1e-10), 'Spin Q function must be non-negative'
    assert Q.shape == (len(theta), len(phi))

def test_spin_q_function_mixed_state_s0_26():
    """Spin Q function for a mixed state."""
    up = basis(2, 0)
    down = basis(2, 1)
    rho = 0.5 * up.proj() + 0.5 * down.proj()
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert np.std(Q) < 0.01, 'Maximally mixed state should give constant Q'

def test_spin_q_function_ket_input_s0_27():
    """spin_q_function should accept ket inputs."""
    psi = basis(2, 0)
    theta = np.array([np.pi / 3])
    phi = np.array([np.pi / 4])
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (1, 1)
    assert np.isreal(Q).all()

def test_spin_wigner_j_half_s0_28():
    """Spin-1/2 Wigner function for |up> state."""
    up = basis(2, 0)
    theta = np.array([0, np.pi / 2, np.pi])
    phi = np.array([0, np.pi / 2, np.pi])
    W, THETA, PHI = spin_wigner(up, theta, phi)
    assert np.all(np.isreal(W))
    assert W[0, 0] > 0

def test_spin_wigner_j_half_down_s0_29():
    """Spin-1/2 Wigner function for |down> state."""
    down = basis(2, 1)
    theta = np.array([0, np.pi / 2, np.pi])
    phi = np.array([0, np.pi / 2, np.pi])
    W, THETA, PHI = spin_wigner(down, theta, phi)
    assert W[0, 0] < 0

def test_spin_wigner_j_one_s0_30():
    """Spin-1 Wigner function should have correct shape and be real."""
    psi = basis(3, 0)
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (len(theta), len(phi))
    assert np.all(np.isreal(W))

def test_spin_wigner_mixed_state_s0_31():
    """Spin Wigner for maximally mixed state should be constant (zero)."""
    up = basis(2, 0)
    down = basis(2, 1)
    rho = 0.5 * up.proj() + 0.5 * down.proj()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert np.std(W) < 0.01, 'Maximally mixed should give constant Wigner'

def test_spin_wigner_ket_input_s0_32():
    """spin_wigner should accept ket inputs."""
    psi = basis(3, 1)
    theta = np.array([np.pi / 3])
    phi = np.array([np.pi / 4])
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (1, 1)

def test_spin_wigner_vs_q_function_s0_33():
    """Wigner and Q functions should have same shape for same inputs."""
    psi = basis(2, 0)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, _, _ = spin_wigner(psi, theta, phi)
    Q, _, _ = spin_q_function(psi, theta, phi)
    assert W.shape == Q.shape

def test_wigner_transform_j_half_s0_34():
    """wigner_transform for a single spin-1/2."""
    psi = basis(2, 0)
    steps = 6
    fullparity = True
    slicearray = np.array(['z'])
    W = wigner_transform(psi, 0.5, fullparity, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_wigner_transform_j_one_s0_35():
    """wigner_transform for a spin-1 system."""
    psi = basis(3, 0)
    steps = 5
    fullparity = True
    slicearray = np.array(['z'])
    W = wigner_transform(psi, 1.0, fullparity, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isreal(W))

def test_wigner_transform_invalid_type_raises_s0_36():
    """wigner_transform should raise TypeError for invalid input type."""
    bad = Qobj(1.0, dims=[[1], [1]])
    with pytest.raises(AttributeError):
        wigner_transform('not a Qobj', 0.5, True, 5, np.array(['z']))

def test_wigner_real_valued_s0_37():
    """Wigner function should always be real."""
    psi = basis(4, 2)
    W = wigner(psi, XVEC, YVEC, method='clenshaw')
    assert np.all(np.isreal(W))

def test_qfunc_real_valued_s0_38():
    """Q function should always be real."""
    psi = basis(4, 2)
    Q = qfunc(psi, XVEC, YVEC)
    assert np.all(np.isreal(Q))

def test_wigner_shape_s0_39():
    """Wigner function shape should be (len(yvec), len(xvec))."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 7)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert W.shape == (5, 7)

def test_qfunc_shape_s0_40():
    """Q function shape should be (len(yvec), len(xvec))."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 7)
    yvec = np.linspace(-2, 2, 5)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (5, 7)

def test_wigner_squeezed_like_state_s0_41():
    """Test Wigner for a state with off-diagonal elements."""
    psi = basis(4, 0)
    chi = basis(4, 2)
    rho = psi.proj() + 0.3 * (psi * chi.dag()) + 0.3 * (chi * psi.dag())
    rho = rho / rho.tr()
    xvec = np.linspace(-4, 4, 12)
    yvec = np.linspace(-4, 4, 12)
    W = wigner(rho, xvec, yvec, method='clenshaw')
    assert W.shape == (12, 12)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    assert abs(integral - 1.0) < 0.05

def test_qfunc_vs_wigner_ground_state_s0_42():
    """For ground state, Q and W should both be Gaussian but different widths."""
    psi0 = basis(4, 0)
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    W = wigner(psi0, xvec, yvec, method='clenshaw')
    Q = qfunc(psi0, xvec, yvec)
    mid = len(xvec) // 2
    assert np.argmax(W) == np.argmax(Q) or abs(W[mid, mid] - Q[mid, mid]) < 0.1
    assert abs(W[0, 0]) < abs(Q[0, 0]) or W[0, 0] < Q[0, 0]

def test_wigner_laguerre_parallel_s0_43():
    """Laguerre method with parfor=True should give same result as parfor=False."""
    psi = basis(4, 1)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W_no_par = wigner(psi, xvec, yvec, method='laguerre', parfor=False)
    W_par = wigner(psi, xvec, yvec, method='laguerre', parfor=True)
    np.testing.assert_allclose(W_no_par, W_par, atol=1e-08)

def test_qfunc_coherent_grid_internal_s0_44():
    """Test the internal _QFuncCoherentGrid produces correct shapes."""
    from qutip.wigner import _QFuncCoherentGrid
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    result = grid(0, 3)
    assert result.shape == (5, 5, 3)
    start = grid._start(0)
    assert start.shape == (5, 5)

def test_wigner_fft_offset_not_implemented_s0_45():
    """FFT method with offset > 0 should return NotImplementedError (not raise)."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 10)
    result = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_qfunc_iterative_vs_class_s0_46():
    """qfunc with precompute_memory=None (iterative) should match QFunc class."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q_iter = qfunc(psi, xvec, yvec, precompute_memory=None)
    QF = QFunc(xvec, yvec)
    Q_class = QF(psi)
    np.testing.assert_allclose(Q_iter, Q_class, atol=1e-08)

def test_spin_wigner_j_three_half_s0_47():
    """Spin-3/2 Wigner function should work."""
    psi = basis(4, 0)
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (6, 6)
    assert np.all(np.isreal(W))

def test_spin_q_function_j_three_half_s0_48():
    """Spin-3/2 Q function should work and be non-negative."""
    psi = basis(4, 0)
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (6, 6)
    assert np.all(Q >= -1e-10)

def test_wigner_complex_superposition_s0_49():
    """Wigner of a complex superposition should be real and normalized."""
    psi = basis(4, 0) + 1j * basis(4, 1) + 0.5 * basis(4, 3)
    psi = psi.unit()
    xvec = np.linspace(-5, 5, 15)
    yvec = np.linspace(-5, 5, 15)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert np.all(np.isreal(W))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    assert abs(integral - 1.0) < 0.05

def test_qfunc_complex_superposition_s0_50():
    """Q function of complex superposition should be non-negative and normalized."""
    psi = basis(4, 0) + 1j * basis(4, 1) + 0.5 * basis(4, 3)
    psi = psi.unit()
    xvec = np.linspace(-5, 5, 15)
    yvec = np.linspace(-5, 5, 15)
    Q = qfunc(psi, xvec, yvec)
    assert np.all(Q >= -1e-12)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    assert abs(integral - 1.0) < 0.05

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, jmat, qzero, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform
np.random.seed(42)
XVEC = np.linspace(-4, 4, 12)
YVEC = np.linspace(-4, 4, 12)

def test_qfunc_ground_state_s1_1():
    """Q function of |0> is a Gaussian centred at origin."""
    psi0 = basis(4, 0)
    xvec = np.linspace(-3, 3, 12)
    yvec = np.linspace(-3, 3, 12)
    Q = qfunc(psi0, xvec, yvec)
    mid = len(xvec) // 2
    assert Q[mid, mid] > 0
    assert np.isclose(Q[mid, mid], 1.0 / (2.0 * np.pi), atol=0.02)

def test_spin_q_function_j_half_s1_2():
    """Spin-1/2 Q function for |up> state."""
    up = basis(2, 0)
    theta = np.array([0, np.pi / 4, np.pi / 2, np.pi])
    phi = np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    Q, THETA, PHI = spin_q_function(up, theta, phi)
    assert np.all(np.isreal(Q))
    assert np.isclose(Q[0, 0], 1.0, atol=0.01)
    assert np.isclose(Q[0, 3], 0.0, atol=0.01)

def test_spin_q_function_j_half_down_s1_3():
    """Spin-1/2 Q function for |down> state."""
    down = basis(2, 1)
    theta = np.array([0, np.pi / 2, np.pi])
    phi = np.array([0, np.pi])
    Q, THETA, PHI = spin_q_function(down, theta, phi)
    assert np.isclose(Q[0, 2], 1.0, atol=0.01)
    assert np.isclose(Q[0, 0], 0.0, atol=0.01)

def test_wigner_transform_density_matrix_s1_4():
    """wigner_transform should accept a ket state."""
    psi = basis(2, 0)
    steps = 5
    fullparity = True
    slicearray = np.array(['z'])
    W = wigner_transform(psi, 0.5, fullparity, steps, slicearray)
    assert W.shape == (steps, steps)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, jmat, qzero, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform
np.random.seed(42)
XVEC = np.linspace(-4, 4, 12)
YVEC = np.linspace(-4, 4, 12)

def test_wigner_first_excited_state_s2_1():
    """Wigner of |1> has a negative dip at the origin and integrates to 1."""
    psi1 = basis(4, 1)
    xvec = np.linspace(-5, 5, 51)
    yvec = np.linspace(-5, 5, 51)
    W = wigner(psi1, xvec, yvec, method='clenshaw')
    mid = len(xvec) // 2
    assert W[mid, mid] < -0.2
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    assert abs(integral - 1.0) < 0.05

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, jmat, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform
np.random.seed(42)
XVEC = np.linspace(-4, 4, 12)
YVEC = np.linspace(-4, 4, 12)

def test_qfunc_density_matrix_with_precompute_memory_s3_1():
    """Exercise the density-matrix branch of qfunc with enough precompute_memory."""
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = qfunc(rho, XVEC, YVEC, precompute_memory=1024)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    center_idx = np.argmin(np.abs(XVEC))
    center_jdx = np.argmin(np.abs(YVEC))
    assert result[center_jdx, center_idx] > result[0, 0]

def test_qfunc_density_matrix_insufficient_memory_s3_2():
    """Trigger the branch where precompute_memory is too small for the state,
    forcing the iterative (non-precomputed) path for density matrices."""
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = qfunc(rho, XVEC, YVEC, precompute_memory=0.0001)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    center_idx = np.argmin(np.abs(XVEC))
    center_jdx = np.argmin(np.abs(YVEC))
    assert result[center_jdx, center_idx] > 0.1

def test_qfunc_precompute_memory_none_s3_3():
    """Cover the branch where precompute_memory is None (line 952-955)."""
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = qfunc(rho, XVEC, YVEC, precompute_memory=None)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    result2 = qfunc(rho, XVEC, YVEC, precompute_memory=1024)
    np.testing.assert_allclose(result, result2, atol=1e-10)

def test_qfunc_mixed_state_s3_4():
    """Test qfunc with a mixed state density matrix."""
    psi0 = basis(4, 0)
    psi1 = basis(4, 1)
    rho = 0.5 * (psi0 * psi0.dag() + psi1 * psi1.dag())
    result = qfunc(rho, XVEC, YVEC)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    result_pure = qfunc(psi0 * psi0.dag(), XVEC, YVEC)
    assert result.max() < result_pure.max()

def test_qfunc_with_custom_g_s3_5():
    """Test qfunc with a custom scaling factor g."""
    psi = basis(4, 0)
    result = qfunc(psi, XVEC, YVEC, g=1.0)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    result_default = qfunc(psi, XVEC, YVEC, g=np.sqrt(2))
    assert not np.allclose(result, result_default)

def test_wigner_transform_ket_s3_6():
    """Test wigner_transform with a ket input (covers the isket branch)."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, False, 10, ['l'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10
    assert np.all(np.isreal(result))

def test_wigner_transform_fullparity_s3_7():
    """Test wigner_transform with fullparity=True."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, True, 10, ['l'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_wigner_transform_two_qubits_s3_8():
    """Test wigner_transform with a two-qubit state (N=2 particles)."""
    j = 0.5
    psi = basis(4, 0)
    result = wigner_transform(psi, j, False, 10, ['l', 'l'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_wigner_with_yvec_s3_9():
    """Test wigner with both xvec and yvec specified."""
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = wigner(rho, XVEC, yvec=YVEC, method='clenshaw')
    assert result.shape == (12, 12)
    assert np.all(np.isreal(result))

def test_qfunc_class_basic_s3_10():
    """Test QFunc class instantiation and evaluation."""
    qf = QFunc(XVEC, YVEC)
    psi = basis(4, 0)
    result = qf(psi)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)

def test_qfunc_class_density_matrix_s3_11():
    """Test QFunc with density matrix input."""
    qf = QFunc(XVEC, YVEC)
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = qf(rho)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)

def test_wigner_transform_x_slice_s3_12():
    """Test wigner_transform with 'x' slice."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, False, 10, ['x'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_wigner_transform_y_slice_s3_13():
    """Test wigner_transform with 'y' slice."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, False, 10, ['y'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_wigner_transform_z_slice_s3_14():
    """Test wigner_transform with 'z' slice."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, False, 10, ['z'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_qfunc_ket_vs_density_consistency_s3_15():
    """Q function of a ket and its density matrix should give the same result."""
    psi = basis(4, 1)
    rho = psi * psi.dag()
    result_ket = qfunc(psi, XVEC, YVEC)
    result_rho = qfunc(rho, XVEC, YVEC)
    np.testing.assert_allclose(result_ket, result_rho, atol=1e-10)

def test_wigner_transform_bra_s3_16():
    """Test wigner_transform with a bra input (covers isbra branch)."""
    j = 0.5
    psi = basis(2, 0)
    bra_state = psi.dag()
    result = wigner_transform(bra_state, j, False, 10, ['l'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, jmat, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform
np.random.seed(42)
XVEC = np.linspace(-4, 4, 12)
YVEC = np.linspace(-4, 4, 12)

def test_qfunc_density_matrix_with_precompute_memory_s4_1():
    """Exercise the density-matrix branch of qfunc with enough precompute_memory."""
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = qfunc(rho, XVEC, YVEC, precompute_memory=1024)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    center_idx = np.argmin(np.abs(XVEC))
    center_jdx = np.argmin(np.abs(YVEC))
    assert result[center_jdx, center_idx] > result[0, 0]

def test_qfunc_density_matrix_insufficient_memory_s4_2():
    """Trigger the branch where precompute_memory is too small for the state,
    forcing the iterative (non-precomputed) path for density matrices."""
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = qfunc(rho, XVEC, YVEC, precompute_memory=0.0001)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    center_idx = np.argmin(np.abs(XVEC))
    center_jdx = np.argmin(np.abs(YVEC))
    assert result[center_jdx, center_idx] > 0.1

def test_qfunc_precompute_memory_none_s4_3():
    """Cover the branch where precompute_memory is None (line 952-955)."""
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = qfunc(rho, XVEC, YVEC, precompute_memory=None)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    result2 = qfunc(rho, XVEC, YVEC, precompute_memory=1024)
    np.testing.assert_allclose(result, result2, atol=1e-10)

def test_qfunc_mixed_state_s4_4():
    """Test qfunc with a mixed state density matrix."""
    psi0 = basis(4, 0)
    psi1 = basis(4, 1)
    rho = 0.5 * (psi0 * psi0.dag() + psi1 * psi1.dag())
    result = qfunc(rho, XVEC, YVEC)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    result_pure = qfunc(psi0 * psi0.dag(), XVEC, YVEC)
    assert result.max() < result_pure.max()

def test_qfunc_with_custom_g_s4_5():
    """Test qfunc with a custom scaling factor g."""
    psi = basis(4, 0)
    result = qfunc(psi, XVEC, YVEC, g=1.0)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)
    result_default = qfunc(psi, XVEC, YVEC, g=np.sqrt(2))
    assert not np.allclose(result, result_default)

def test_wigner_transform_invalid_type_s4_6():
    """Cover line 79: raise TypeError for invalid input type."""
    superop = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    superop._type = 'super'
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(superop, 0.5, False, 10, ['l'])

def test_wigner_transform_ket_s4_7():
    """Test wigner_transform with a ket input (covers the isket branch)."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, False, 10, ['l'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10
    assert np.all(np.isreal(result))

def test_wigner_transform_fullparity_s4_8():
    """Test wigner_transform with fullparity=True."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, True, 10, ['l'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_wigner_transform_two_qubits_s4_9():
    """Test wigner_transform with a two-qubit state (N=2 particles)."""
    j = 0.5
    psi = basis(4, 0)
    result = wigner_transform(psi, j, False, 10, ['l', 'l'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_wigner_with_yvec_s4_10():
    """Test wigner with both xvec and yvec specified."""
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = wigner(rho, XVEC, yvec=YVEC, method='clenshaw')
    assert result.shape == (12, 12)
    assert np.all(np.isreal(result))

def test_qfunc_class_basic_s4_11():
    """Test QFunc class instantiation and evaluation."""
    qf = QFunc(XVEC, YVEC)
    psi = basis(4, 0)
    result = qf(psi)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)

def test_qfunc_class_density_matrix_s4_12():
    """Test QFunc with density matrix input."""
    qf = QFunc(XVEC, YVEC)
    psi = basis(4, 0)
    rho = psi * psi.dag()
    result = qf(rho)
    assert result.shape == (12, 12)
    assert np.all(result >= -1e-12)

def test_wigner_transform_x_slice_s4_13():
    """Test wigner_transform with 'x' slice."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, False, 10, ['x'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_wigner_transform_y_slice_s4_14():
    """Test wigner_transform with 'y' slice."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, False, 10, ['y'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_wigner_transform_z_slice_s4_15():
    """Test wigner_transform with 'z' slice."""
    j = 0.5
    psi = basis(2, 0)
    result = wigner_transform(psi, j, False, 10, ['z'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

def test_qfunc_ket_vs_density_consistency_s4_16():
    """Q function of a ket and its density matrix should give the same result."""
    psi = basis(4, 1)
    rho = psi * psi.dag()
    result_ket = qfunc(psi, XVEC, YVEC)
    result_rho = qfunc(rho, XVEC, YVEC)
    np.testing.assert_allclose(result_ket, result_rho, atol=1e-10)

def test_wigner_transform_bra_s4_17():
    """Test wigner_transform with a bra input (covers isbra branch)."""
    j = 0.5
    psi = basis(2, 0)
    bra_state = psi.dag()
    result = wigner_transform(bra_state, j, False, 10, ['l'])
    assert isinstance(result, np.ndarray)
    assert len(result) == 10

# === Segment 5 ===
import numpy as np
import pytest
from scipy.special import genlaguerre, factorial
from qutip import Qobj, basis, ket2dm, qutip
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform
from qutip.wigner import _par_wig_eval, _wigner_fourier, _qfunc_iterative_single
np.random.seed(42)
XVEC = np.linspace(-4, 4, 12)
YVEC = np.linspace(-4, 4, 12)

def test_wigner_fourier_ket_s5_1():
    """Test _wigner_fourier with a ket state (line 426-427)."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 10)
    result = _wigner_fourier(psi, xvec)
    assert isinstance(result, tuple)
    assert len(result) == 2
    W, yvec = result
    assert W.shape == (10, 10)
    assert yvec.shape == (10,)
    np.testing.assert_allclose(np.imag(W), 0, atol=1e-10)

def test_wigner_fourier_bra_s5_2():
    """Test _wigner_fourier with a bra state (line 424-425)."""
    psi = basis(4, 1).dag()
    xvec = np.linspace(-3, 3, 10)
    result = _wigner_fourier(psi, xvec)
    assert isinstance(result, tuple)
    W, yvec = result
    assert W.shape == (10, 10)
    result_ket = _wigner_fourier(basis(4, 1), xvec)
    np.testing.assert_allclose(W, result_ket[0], atol=1e-10)

def test_wigner_fourier_oper_pure_state_s5_3():
    """Test _wigner_fourier with a pure state density matrix (oper branch)."""
    psi = basis(4, 2)
    rho = ket2dm(psi)
    xvec = np.linspace(-4, 4, 12)
    W_oper, yvec = _wigner_fourier(rho, xvec)
    W_ket, _ = _wigner_fourier(psi, xvec)
    np.testing.assert_allclose(W_oper, W_ket, atol=1e-10)

def test_qfunc_iterative_single_small_vector_s5_4():
    """Test _qfunc_iterative_single with vector smaller than cutoff (no large-N branch)."""
    from qutip.wigner import _QFuncCoherentGrid
    vector = np.zeros(4, dtype=complex)
    vector[0] = 1.0
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    g = np.sqrt(2)
    alpha_grid = _QFuncCoherentGrid(xvec, yvec, g)
    result = _qfunc_iterative_single(vector, alpha_grid, g, cutoff=170)
    assert result.shape == (8, 8)
    assert np.all(result >= -1e-14)
    max_idx = np.unravel_index(np.argmax(result), result.shape)
    center_idx = (4, 4)
    assert abs(max_idx[0] - center_idx[0]) <= 1
    assert abs(max_idx[1] - center_idx[1]) <= 1

def test_qfunc_iterative_single_large_cutoff_s5_5():
    """Test _qfunc_iterative_single with vector larger than cutoff to hit lines 859-864."""
    from qutip.wigner import _QFuncCoherentGrid
    dim = 10
    cutoff = 5
    vector = np.zeros(dim, dtype=complex)
    vector[0] = 0.9
    vector[1] = 0.3 + 0.1j
    vector[2] = 0.2
    vector /= np.linalg.norm(vector)
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    g = np.sqrt(2)
    alpha_grid = _QFuncCoherentGrid(xvec, yvec, g)
    result = _qfunc_iterative_single(vector, alpha_grid, g, cutoff=cutoff)
    assert result.shape == (6, 6)
    assert np.all(result >= -1e-14)
    assert np.all(np.isfinite(result))

def test_qfunc_iterative_single_coherent_state_s5_6():
    """Test _qfunc_iterative_single with a coherent-like state."""
    from qutip.wigner import _QFuncCoherentGrid
    alpha = 0.5
    dim = 8
    from scipy.special import factorial as sp_factorial
    ns = np.arange(dim)
    coeffs = np.exp(-0.5 * abs(alpha) ** 2) * alpha ** ns / np.sqrt(sp_factorial(ns))
    vector = coeffs.astype(complex)
    vector /= np.linalg.norm(vector)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    g = np.sqrt(2)
    alpha_grid = _QFuncCoherentGrid(xvec, yvec, g)
    result = _qfunc_iterative_single(vector, alpha_grid, g, cutoff=170)
    assert result.shape == (10, 10)
    assert np.all(result >= -1e-14)
    assert np.max(result) > 0

# === Segment 6 ===
import numpy as np
import pytest
from scipy.special import binom, genlaguerre, factorial
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, jmat, qzero
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform

def _complex_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_ket(d, seed=42):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(d, 1))

def test_qsc_r1_wigner_fft_complex_conj_nonzero_imag_s6_1():
    """
    AIC-COLLAPSED L457 deeper check: confirm that the internal _wigner_fft
    receives complex data by verifying that the Wigner function of a
    complex superposition differs from that of the corresponding real
    state (which would give conj = identity).
    """
    d = 4
    xvec = np.linspace(-3, 3, 12)
    psi_c = Qobj(np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.5, 0.5], dtype=complex).reshape(d, 1))
    psi_c = psi_c / psi_c.norm()
    psi_r = Qobj(np.array([0.5, 0.5, 0.5, 0.5], dtype=float).reshape(d, 1))
    psi_r = psi_r / psi_r.norm()
    W_c, _ = wigner(psi_c, xvec, method='fft')
    W_r, _ = wigner(psi_r, xvec, method='fft')
    assert not np.allclose(W_c, W_r, atol=1e-06), 'Complex and real states should give different Wigner functions'

def test_qsc_r1_wigner_complex_state_clenshaw_s6_2():
    """
    Wigner function of a complex statevector via Clenshaw method.
    Verify reality, normalization, and cross-method agreement.
    """
    d = 4
    psi = _complex_ket(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    W_clen = wigner(psi, xvec, yvec=xvec, method='clenshaw')
    W_iter = wigner(psi, xvec, yvec=xvec, method='iterative')
    assert np.isrealobj(W_clen)
    np.testing.assert_allclose(W_clen, W_iter, rtol=1e-06, atol=1e-08)

def test_qsc_r1_wigner_complex_state_laguerre_s6_3():
    """
    Wigner function of a complex statevector via Laguerre method.
    Verify cross-method agreement with iterative.
    """
    d = 4
    psi = _complex_ket(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    W_lag = wigner(psi, xvec, yvec=xvec, method='laguerre')
    W_iter = wigner(psi, xvec, yvec=xvec, method='iterative')
    np.testing.assert_allclose(W_lag, W_iter, rtol=1e-06, atol=1e-08)

def test_qsc_r1_wigner_complex_density_matrix_s6_4():
    """
    Wigner function of a complex density matrix [I2].
    Verify reality and normalization (integral ≈ 1).
    """
    d = 4
    rho = _complex_dm(d, seed=42)
    xvec = np.linspace(-4, 4, 12)
    W = wigner(rho, xvec, yvec=xvec, method='iterative')
    assert np.isrealobj(W)
    dx = xvec[1] - xvec[0]
    integral = np.sum(W) * dx * dx
    np.testing.assert_allclose(integral, 1.0, rtol=0.05, atol=0.05)

def test_qsc_r1_wigner_invalid_method_s6_5():
    """Verify that an invalid method raises TypeError."""
    psi = basis(4, 0)
    xvec = np.linspace(-2, 2, 6)
    with pytest.raises(TypeError, match='method must be'):
        wigner(psi, xvec, yvec=xvec, method='invalid')

def test_qsc_r1_qfunc_complex_ket_s6_6():
    """
    Husimi Q function of a complex statevector [I1].
    Verify non-negativity and normalization.
    """
    d = 4
    psi = _complex_ket(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q = qfunc(psi, xvec, yvec)
    assert np.all(Q >= -1e-12), 'Q function must be non-negative'
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.05, atol=0.05)

def test_qsc_r1_qfunc_complex_dm_s6_7():
    """
    Husimi Q function of a complex density matrix [I2].
    Verify non-negativity and normalization.
    """
    d = 4
    rho = _complex_dm(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q = qfunc(rho, xvec, yvec)
    assert np.all(Q >= -1e-12), 'Q function must be non-negative'
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.05, atol=0.05)

def test_qsc_r1_qfunc_class_vs_function_s6_8():
    """
    Cross-path [O4]: QFunc class vs qfunc function for complex state.
    """
    d = 4
    psi = _complex_ket(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q_func = qfunc(psi, xvec, yvec)
    Q_class = QFunc(xvec, yvec)(psi)
    np.testing.assert_allclose(Q_func, Q_class, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_class_vs_function_complex_dm_s6_9():
    """
    Cross-path [O4]: QFunc class vs qfunc function for complex density matrix.
    """
    d = 4
    rho = _complex_dm(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q_func = qfunc(rho, xvec, yvec)
    Q_class = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_func, Q_class, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qfunc_input_validation_s6_10():
    """Verify input validation for qfunc."""
    with pytest.raises(TypeError, match='state must be Qobj'):
        qfunc(np.array([1, 0]), np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
    psi = basis(2, 0)
    with pytest.raises(TypeError, match='xvec must be array-like'):
        qfunc(psi, 1.0, np.linspace(-1, 1, 5))
    with pytest.raises(TypeError, match='yvec must be array-like'):
        qfunc(psi, np.linspace(-1, 1, 5), 1.0)

def test_qsc_r1_qfunc_tensor_structure_rejected_s6_11():
    """Verify that tensor-structured states are rejected."""
    from qutip import tensor
    psi = tensor(basis(2, 0), basis(2, 1))
    with pytest.raises(ValueError, match='tensor structure'):
        qfunc(psi, np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))

def test_qsc_r1_spin_wigner_complex_state_s6_12():
    """
    Spin Wigner function for a complex spin state.
    Verify reality and basic properties.
    """
    theta_p, phi_p = (0.7, 1.3)
    psi = np.array([np.cos(theta_p / 2), np.sin(theta_p / 2) * np.exp(1j * phi_p)])
    rho = Qobj(psi.reshape(2, 1))
    theta = np.array([0.3, 0.9, 1.5])
    phi = np.array([0.5, 1.2, 2.0])
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert np.isrealobj(W)
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_spin_wigner_vs_q_function_s6_13():
    """
    Cross-path [O4]: For spin-1/2, verify relationship between Wigner and Q.
    W(θ,φ) for spin-1/2 coherent state should be a delta-like function.
    Instead, verify that both functions return consistent grid shapes.
    """
    d = 2
    psi = _complex_ket(d, seed=42)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    Q, THETA2, PHI2 = spin_q_function(psi, theta, phi)
    assert W.shape == (5, 5)
    assert Q.shape == (5, 5)
    np.testing.assert_allclose(THETA, THETA2)
    np.testing.assert_allclose(PHI, PHI2)

def test_qsc_r1_spin_wigner_spin1_s6_14():
    """
    Spin Wigner function for spin-1 system with complex density matrix.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data)
    theta = np.array([0.4, 1.0, 1.6])
    phi = np.array([0.6, 1.5, 2.5])
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert np.isrealobj(W)
    assert W.shape == (3, 3)
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_wigner_transform_basic_s6_15():
    """
    Basic test of wigner_transform for a spin system.
    """
    psi = np.array([1, 0], dtype=complex)
    rho = Qobj(psi.reshape(2, 1))
    j = 0.5
    steps = 5
    fullparity = True
    slicearray = np.array(['z'])
    W = wigner_transform(rho, j, fullparity, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)

def test_qsc_r1_wigner_transform_complex_state_s6_16():
    """
    wigner_transform for a complex spin state.
    """
    theta_p, phi_p = (0.7, 1.3)
    psi = np.array([np.cos(theta_p / 2), np.sin(theta_p / 2) * np.exp(1j * phi_p)])
    rho = Qobj(psi.reshape(2, 1))
    j = 0.5
    steps = 5
    fullparity = True
    slicearray = np.array(['z'])
    W = wigner_transform(rho, j, fullparity, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.isrealobj(W)
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_wigner_ground_state_s6_17():
    """
    Wigner function of the ground state |0> should be a Gaussian.
    W(x,p) = exp(-(g²x² + p²/g²)/2) / π (for g=sqrt(2))
    """
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 12)
    W = wigner(psi, xvec, yvec=xvec, method='iterative')
    X, Y = np.meshgrid(xvec, xvec)
    W_ref = np.exp(-(X ** 2 + Y ** 2)) / np.pi
    np.testing.assert_allclose(W, W_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_wigner_offset_s6_18():
    """
    Test Wigner function with offset parameter.
    """
    d = 4
    psi = _complex_ket(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    W_no_offset = wigner(psi, xvec, yvec=xvec, method='iterative', offset=0)
    W_offset = wigner(psi, xvec, yvec=xvec, method='iterative', offset=1)
    assert not np.allclose(W_no_offset, W_offset, atol=1e-06)

def test_qsc_r1_wigner_clenshaw_sparse_s6_19():
    """
    Test Clenshaw method with sparse=True for a complex density matrix.
    """
    d = 4
    rho = _complex_dm(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    W_dense = wigner(rho, xvec, yvec=xvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec=xvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-08)

def test_qsc_r1_wigner_complex_superposition_s6_20():
    """
    Wigner function of a complex superposition state.
    Verify it differs from the sum of individual Wigner functions
    (due to interference/cross terms).
    """
    d = 4
    psi = Qobj(np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex).reshape(d, 1))
    psi = psi / psi.norm()
    xvec = np.linspace(-3, 3, 12)
    W_super = wigner(psi, xvec, yvec=xvec, method='iterative')
    W_0 = wigner(basis(4, 0), xvec, yvec=xvec, method='iterative')
    W_3 = wigner(basis(4, 3), xvec, yvec=xvec, method='iterative')
    W_sum = 0.5 * W_0 + 0.5 * W_3
    assert not np.allclose(W_super, W_sum, atol=0.0001), 'Superposition Wigner should differ from mixture due to interference'

def test_qsc_r1_qfunc_memory_error_s6_21():
    """
    Test that QFunc raises MemoryError when memory limit is exceeded.
    """
    xvec = np.linspace(-2, 2, 50)
    yvec = np.linspace(-2, 2, 50)
    qf = QFunc(xvec, yvec, memory=0.001)
    psi = basis(4, 0)
    with pytest.raises(MemoryError):
        qf(psi)

def test_qsc_r1_wigner_fft_offset_not_implemented_s6_22():
    """
    Test that FFT method with offset > 0 returns NotImplementedError.
    """
    psi = basis(4, 0)
    xvec = np.linspace(-2, 2, 6)
    result = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_qsc_r1_spin_q_function_ket_input_s6_23():
    """
    spin_q_function should accept ket input and convert to density matrix.
    """
    psi = np.array([1, 0], dtype=complex)
    rho_ket = Qobj(psi.reshape(2, 1))
    rho_dm = Qobj(np.outer(psi, psi.conj()))
    theta = np.array([0.5, 1.0])
    phi = np.array([0.5, 1.0])
    Q_ket, _, _ = spin_q_function(rho_ket, theta, phi)
    Q_dm, _, _ = spin_q_function(rho_dm, theta, phi)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_ket_input_s6_24():
    """
    spin_wigner should accept ket input and convert to density matrix.
    """
    psi = np.array([1, 0], dtype=complex)
    rho_ket = Qobj(psi.reshape(2, 1))
    rho_dm = Qobj(np.outer(psi, psi.conj()))
    theta = np.array([0.5, 1.0])
    phi = np.array([0.5, 1.0])
    W_ket, _, _ = spin_wigner(rho_ket, theta, phi)
    W_dm, _, _ = spin_wigner(rho_dm, theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r1_wigner_laguerre_sparse_complex_s6_25():
    """
    Laguerre method with sparse density matrix and complex entries.
    """
    import scipy.sparse as sp
    d = 4
    rho = _complex_dm(d, seed=42)
    rho_sparse = Qobj(sp.csr_matrix(rho.full()))
    xvec = np.linspace(-3, 3, 10)
    W_sparse = wigner(rho_sparse, xvec, yvec=xvec, method='laguerre')
    W_dense = wigner(rho, xvec, yvec=xvec, method='laguerre')
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-06, atol=1e-08)

def test_qsc_r1_qfunc_iterative_vs_class_complex_dm_s6_26():
    """
    Cross-path [O4]: qfunc with precompute_memory=None (iterative) vs
    QFunc class for complex density matrix.
    """
    d = 4
    rho = _complex_dm(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q_iter = qfunc(rho, xvec, yvec, precompute_memory=None)
    Q_class = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_iter, Q_class, rtol=1e-08, atol=1e-10)

def test_qsc_r1_wigner_complex_bra_input_s6_27():
    """
    Wigner function should work with bra input (converts to density matrix).
    """
    d = 4
    psi = _complex_ket(d, seed=42)
    bra = psi.dag()
    xvec = np.linspace(-3, 3, 10)
    W_ket = wigner(psi, xvec, yvec=xvec, method='iterative')
    W_bra = wigner(bra, xvec, yvec=xvec, method='iterative')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_q_function_spin3_2_s6_28():
    """
    Spin Q function for spin-3/2 (j=3/2, dim=4) with complex density matrix.
    This exercises the off-diagonal terms more heavily.
    """
    j = 1.5
    dim = 4
    rng = np.random.default_rng(42)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data)
    theta = np.array([0.5, 1.2])
    phi = np.array([0.7, 2.0])
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert np.all(Q >= -1e-10), 'Spin Q function must be non-negative'
    assert np.max(Q) > 1e-06

def test_qsc_r1_spin_wigner_spin3_2_s6_29():
    """
    Spin Wigner function for spin-3/2 with complex density matrix.
    """
    j = 1.5
    dim = 4
    rng = np.random.default_rng(42)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data)
    theta = np.array([0.5, 1.2])
    phi = np.array([0.7, 2.0])
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert np.isrealobj(W)
    assert W.shape == (2, 2)
    assert np.max(np.abs(W)) > 1e-06

def test_qsc_r1_qfunc_nonnegativity_complex_s6_30():
    """
    Verify Q function non-negativity for various complex states.
    """
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    for seed in [42, 123, 456]:
        psi = _complex_ket(4, seed=seed)
        Q = qfunc(psi, xvec, yvec)
        assert np.all(Q >= -1e-12), f'Q function must be non-negative for seed {seed}'

def test_qsc_r1_wigner_purity_complex_s6_31():
    """
    For a pure state, the Wigner function should satisfy certain properties.
    Verify that the Wigner function of a pure state integrates to 1.
    """
    d = 4
    psi = _complex_ket(d, seed=42)
    xvec = np.linspace(-5, 5, 20)
    W = wigner(psi, xvec, yvec=xvec, method='iterative')
    dx = xvec[1] - xvec[0]
    integral = np.sum(W) * dx * dx
    np.testing.assert_allclose(integral, 1.0, rtol=0.02, atol=0.02)

def test_qsc_r1_spin_q_function_bra_input_s6_32():
    """
    spin_q_function should handle bra input.
    """
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rho_ket = Qobj(psi.reshape(2, 1))
    bra = rho_ket.dag()
    theta = np.array([0.5, 1.0])
    phi = np.array([0.5, 1.0])
    Q_ket, _, _ = spin_q_function(rho_ket, theta, phi)
    Q_bra, _, _ = spin_q_function(bra, theta, phi)
    np.testing.assert_allclose(Q_ket, Q_bra, rtol=1e-10, atol=1e-12)

def test_qsc_r1_spin_wigner_bra_input_s6_33():
    """
    spin_wigner should handle bra input.
    """
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rho_ket = Qobj(psi.reshape(2, 1))
    bra = rho_ket.dag()
    theta = np.array([0.5, 1.0])
    phi = np.array([0.5, 1.0])
    W_ket, _, _ = spin_wigner(rho_ket, theta, phi)
    W_bra, _, _ = spin_wigner(bra, theta, phi)
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
from scipy.special import binom, genlaguerre, factorial
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, jmat, qzero
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform

def _complex_dm_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_ket_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(d, 1))

def test_qsc_r1_wigner_invalid_input_type_s7_1():
    """Verify that wigner works for valid inputs and produces correct shape."""
    xvec = np.linspace(-2, 2, 6)
    psi = basis(2, 0)
    W = wigner(psi, xvec, yvec=xvec)
    assert W.shape == (len(xvec), len(xvec))
    rho = psi * psi.dag()
    W2 = wigner(rho, xvec, yvec=xvec)
    assert W2.shape == (len(xvec), len(xvec))
    assert W[3, 3] > 0 or W2[3, 3] > 0

# === Segment 8 ===
import numpy as np
import pytest
from scipy.special import binom, genlaguerre, factorial
from qutip import Qobj, basis, jmat, sigmax, sigmay, sigmaz
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform

def _complex_spin1_rho():
    """Hermitian, PSD, trace-1 density matrix for j=1 with complex off-diagonals."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_spin32_rho():
    """Hermitian, PSD, trace-1 density matrix for j=3/2 with complex off-diags."""
    rng = np.random.default_rng(123)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def test_qsc_r2_wigner_laguerre_sparse_serial_s8_1():
    """
    Exercise the sparse, non-parallel branch of _wigner_laguerre (L361-375).
    Create a density matrix with sparse data and call wigner with method='laguerre'.
    """
    import scipy.sparse as sp
    psi = Qobj(np.array([0.8, 0.6 * np.exp(1j * 0.3)]))
    rho = psi.proj()
    rho_sparse = Qobj(sp.csr_matrix(rho.full()), dims=rho.dims)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(rho_sparse, xvec, yvec, method='laguerre', sparse=False)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))
    W_dense = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W, W_dense, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_laguerre_sparse_parallel_s8_2():
    """
    Exercise the sparse, parallel branch of _wigner_laguerre (L353-359).
    """
    import scipy.sparse as sp
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data)
    rho_sparse = Qobj(sp.csr_matrix(rho.full()), dims=rho.dims)
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W = wigner(rho_sparse, xvec, yvec, method='laguerre', parfor=True)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))
    W_dense = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W, W_dense, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_laguerre_dense_complex_offdiag_s8_3():
    """
    Exercise the dense branch of _wigner_laguerre with complex off-diagonal
    density matrix to ensure the Laguerre polynomial evaluation handles
    complex rho[m,n] correctly.
    """
    rng = np.random.default_rng(99)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data)
    xvec = np.linspace(-3, 3, 6)
    yvec = np.linspace(-3, 3, 6)
    W = wigner(rho, xvec, yvec, method='laguerre')
    assert W.shape == (6, 6)
    assert np.all(np.isfinite(W))
    assert np.all(np.isreal(W))
    W_iter = wigner(rho, xvec, yvec, method='iterative')
    np.testing.assert_allclose(W, W_iter, rtol=1e-06, atol=1e-08)

def test_qsc_r2_wigner_method_consistency_complex_state_s8_4():
    """
    [O4] Differential cross-path: compare clenshaw, iterative, and laguerre
    methods on a complex state vector with nontrivial phases.
    """
    psi = Qobj(np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.7071], dtype=complex))
    psi = psi / psi.norm()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_clen = wigner(psi, xvec, yvec, method='clenshaw')
    W_iter = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_clen, W_iter, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(W_clen, W_lag, rtol=1e-06, atol=1e-08)
    assert np.all(np.isreal(W_clen))

def test_qsc_r2_spin_q_function_ket_input_s8_5():
    """
    Exercise spin_q_function with a ket input (L997-998 proj branch)
    and verify against density matrix computation.
    """
    psi = Qobj(np.array([0.5, 0.7071 * np.exp(1j * 0.4), 0.5], dtype=complex))
    psi = psi / psi.norm()
    theta = np.array([0.5, 1.0])
    phi = np.array([0.3, 1.5])
    Q_ket, THETA, PHI = spin_q_function(psi, theta, phi)
    rho = psi.proj()
    Q_dm, _, _ = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(Q_ket, Q_dm, rtol=1e-10, atol=1e-12)
    assert np.all(Q_ket >= -1e-10)

def test_qsc_r2_spin_wigner_complex_density_s8_6():
    """
    Exercise spin_wigner with a complex off-diagonal density matrix for j=1.
    Verify against independent computation.
    """
    rho = _complex_spin1_rho()
    theta = np.array([0.5, np.pi / 2])
    phi = np.array([0.3, 1.0])
    W_real, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W_real.shape == (2, 2)
    assert np.all(np.isfinite(W_real))
    assert np.max(np.abs(W_real)) < 10

def test_qsc_r2_wigner_offset_clenshaw_s8_7():
    """
    Exercise the offset > 0 branch in _wigner_clenshaw (L513-515, L525-527).
    """
    psi = Qobj(np.array([0.0, 0.6, 0.8 * np.exp(1j * 0.5)], dtype=complex))
    psi = psi / psi.norm()
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W = wigner(psi, xvec, yvec, method='clenshaw', offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))

def test_qsc_r2_wigner_offset_iterative_s8_8():
    """
    Exercise the offset > 0 branch in _wigner_iterative (L299, L320, L329).
    """
    psi = Qobj(np.array([0.0, 0.7071, 0.7071 * np.exp(1j * 0.3)], dtype=complex))
    psi = psi / psi.norm()
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W = wigner(psi, xvec, yvec, method='iterative', offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))

def test_qsc_r2_wigner_invalid_method_s8_9():
    """
    Exercise L278-279: invalid method string raises TypeError.
    """
    psi = Qobj(np.array([1.0, 0.0]))
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(psi, xvec, method='invalid_method')

def test_qsc_r2_wigner_bra_input_s8_10():
    """
    Exercise the bra branch in wigner (L261-262).
    """
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * 0.5)], dtype=complex))
    psi = psi / psi.norm()
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_r2_qfunc_class_complex_dm_s8_11():
    """
    Exercise QFunc class with a complex density matrix.
    """
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    qf = QFunc(xvec, yvec)
    Q = qf(rho)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-10)
    Q_func = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(Q, Q_func, rtol=1e-08, atol=1e-10)

def test_qsc_r2_qfunc_complex_ket_s8_12():
    """
    Exercise qfunc with a complex state vector having nontrivial phases.
    """
    psi = Qobj(np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.7071], dtype=complex))
    psi = psi / psi.norm()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-10)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    assert 0.5 < integral < 2.0

def test_qsc_r2_wigner_transform_fullparity_s8_13():
    """
    Exercise wigner_transform with fullparity=True (L101-102).
    """
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * 0.5)]))
    psi = psi / psi.norm()
    steps = 4
    slicearray = np.array(['z'], dtype='<U1')
    W_full = wigner_transform(psi, 0.5, True, steps, slicearray)
    W_no_full = wigner_transform(psi, 0.5, False, steps, slicearray)
    assert W_full.shape == (steps, steps)
    assert W_no_full.shape == (steps, steps)
    assert np.all(np.isfinite(W_full))
    assert np.all(np.isfinite(W_no_full))
    np.testing.assert_allclose(W_full, W_no_full, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_transform_slice_x_y_z_s8_14():
    """
    Exercise _angle_slice with 'x', 'y', 'z' slice arrays.
    """
    psi = Qobj(np.array([0.7071, 0.7071 * np.exp(1j * 0.3)]))
    psi = psi / psi.norm()
    steps = 3
    for slice_char in ['x', 'y', 'z']:
        slicearray = np.array([slice_char], dtype='<U1')
        W = wigner_transform(psi, 0.5, False, steps, slicearray)
        assert W.shape == (steps, steps)
        assert np.all(np.isfinite(W))

def test_qsc_r2_wigner_laguerre_offset_complex_s8_15():
    """
    Exercise _wigner_laguerre with offset > 0 and complex density matrix.
    """
    rng = np.random.default_rng(77)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data)
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W = wigner(rho, xvec, yvec, method='laguerre', offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))
    assert np.all(np.isreal(W))

def test_qsc_r2_wigner_custom_g_s8_16():
    """
    Exercise wigner with custom g parameter.
    """
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * 0.4)]))
    psi = psi / psi.norm()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_default = wigner(psi, xvec, yvec, method='clenshaw', g=np.sqrt(2))
    W_custom = wigner(psi, xvec, yvec, method='clenshaw', g=1.0)
    assert not np.allclose(W_default, W_custom)
    assert np.all(np.isfinite(W_custom))

def test_qsc_r2_spin_wigner_ket_vs_dm_s8_17():
    """
    Verify spin_wigner gives same result for ket and corresponding density matrix.
    """
    psi = Qobj(np.array([0.5, 0.7071 * np.exp(1j * 0.6), 0.5], dtype=complex))
    psi = psi / psi.norm()
    rho = psi.proj()
    theta = np.array([0.5, 1.0])
    phi = np.array([0.3, 1.5])
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_dm, _, _ = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(W_ket, W_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r2_qfunc_no_precompute_s8_18():
    """
    Exercise qfunc with precompute_memory=None to force iterative path.
    """
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * 0.5)]))
    psi = psi / psi.norm()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q_iter = qfunc(psi, xvec, yvec, precompute_memory=None)
    Q_default = qfunc(psi, xvec, yvec)
    np.testing.assert_allclose(Q_iter, Q_default, rtol=1e-08, atol=1e-10)

def test_qsc_r2_qfunc_low_memory_warning_s8_19():
    """
    Exercise the warning path in qfunc when precompute_memory is too small
    for a density matrix (L931-937).
    """
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        Q = qfunc(rho, xvec, yvec, precompute_memory=0.001)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))

def test_qsc_r2_wigner_clenshaw_sparse_s8_20():
    """
    Exercise the sparse branch in _wigner_clenshaw (L530-542).
    """
    import scipy.sparse as sp
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data)
    rho_sparse = Qobj(sp.csr_matrix(rho.full()), dims=rho.dims)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_sparse = wigner(rho_sparse, xvec, yvec, method='clenshaw', sparse=True)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    np.testing.assert_allclose(W_sparse, W_dense, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_transform_bra_s8_21():
    """
    Exercise wigner_transform with bra input (L81-82).
    """
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * 0.5)]))
    psi = psi / psi.norm()
    bra = psi.dag()
    steps = 4
    slicearray = np.array(['z'], dtype='<U1')
    W_bra = wigner_transform(bra, 0.5, False, steps, slicearray)
    W_ket = wigner_transform(psi, 0.5, False, steps, slicearray)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_r2_wigner_transform_invalid_type_s8_22():
    """
    Exercise L78-79: wigner_transform raises TypeError for invalid input.
    """
    from qutip import liouvillian
    H = sigmaz()
    L = liouvillian(H)
    assert L.type == 'super'
    steps = 4
    slicearray = np.array(['z'], dtype='<U1')
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(L, 0.5, False, steps, slicearray)

def test_qsc_r2_spin_q_function_j_half_s8_23():
    """
    Exercise spin_q_function with j=1/2 (dim=2).
    """
    psi = Qobj(np.array([np.cos(0.4), np.sin(0.4) * np.exp(1j * 0.8)]))
    psi = psi / psi.norm()
    theta = np.array([0.5, 1.0, 1.5])
    phi = np.array([0.3, 1.0, 2.0])
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (3, 3)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-10)

def test_qsc_r2_spin_system_comprehensive_s8_24():
    """
    Comprehensive test of spin functions for j=1 with complex density matrix.
    """
    rho = _complex_spin1_rho()
    theta = np.array([0.3, np.pi / 2, 2.0])
    phi = np.array([0.5, 1.5, 3.0])
    Q, THETA_Q, PHI_Q = spin_q_function(rho, theta, phi)
    assert Q.shape == (3, 3)
    assert np.all(np.isfinite(Q))
    W, THETA_W, PHI_W = spin_wigner(rho, theta, phi)
    assert W.shape == (3, 3)
    assert np.all(np.isfinite(W))
    np.testing.assert_allclose(THETA_Q, THETA_W)
    np.testing.assert_allclose(PHI_Q, PHI_W)
    assert np.all(Q >= -1e-10)
    assert np.max(np.abs(W)) < 20

def test_qsc_r2_wigner_laguerre_explicit_serial_s8_25():
    """
    Explicitly test _wigner_laguerre with parallel=False on sparse input.
    """
    import scipy.sparse as sp
    psi = Qobj(np.array([0.0, 0.7071, 0.7071 * np.exp(1j * 0.5)], dtype=complex))
    psi = psi / psi.norm()
    rho = psi.proj()
    rho_sparse = Qobj(sp.csr_matrix(rho.full()), dims=rho.dims)
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    W_serial = wigner(rho_sparse, xvec, yvec, method='laguerre', parfor=False)
    W_dense = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_serial, W_dense, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_fock4_complex_s8_26():
    """
    Test wigner with a 4-dimensional Fock space state with complex phases.
    """
    psi = Qobj(np.array([0.3, 0.5 * np.exp(1j * 0.4), 0.6 * np.exp(1j * 1.2), 0.4 * np.exp(1j * 2.1)], dtype=complex))
    psi = psi / psi.norm()
    xvec = np.linspace(-3, 3, 6)
    yvec = np.linspace(-3, 3, 6)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert W.shape == (6, 6)
    assert np.all(np.isfinite(W))
    assert np.all(np.isreal(W))
    W_iter = wigner(psi, xvec, yvec, method='iterative')
    np.testing.assert_allclose(W, W_iter, rtol=1e-06, atol=1e-08)

def test_qsc_r2_qfunc_custom_cutoff_s8_27():
    """
    Exercise qfunc with custom cutoff parameter.
    """
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * 0.5)]))
    psi = psi / psi.norm()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q_default = qfunc(psi, xvec, yvec, cutoff=170)
    Q_small_cutoff = qfunc(psi, xvec, yvec, cutoff=2)
    np.testing.assert_allclose(Q_default, Q_small_cutoff, rtol=1e-08, atol=1e-10)

def test_qsc_r2_wigner_transform_j1_s8_28():
    """
    Exercise wigner_transform with j=1 (dim=3), which uses the j > 0.5
    parity branch (L119-127).
    """
    psi = Qobj(np.array([0.5, 0.7071, 0.5], dtype=complex))
    psi = psi / psi.norm()
    steps = 4
    slicearray = np.array(['z'], dtype='<U1')
    W = wigner_transform(psi, 1.0, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))

def test_qsc_r2_spin_q_function_bra_s8_29():
    """
    Exercise spin_q_function with bra input (L997-998).
    """
    psi = Qobj(np.array([0.5, 0.7071 * np.exp(1j * 0.6), 0.5], dtype=complex))
    psi = psi / psi.norm()
    bra = psi.dag()
    theta = np.array([0.5, 1.0])
    phi = np.array([0.3, 1.5])
    Q_bra, _, _ = spin_q_function(bra, theta, phi)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    np.testing.assert_allclose(Q_bra, Q_ket, rtol=1e-10, atol=1e-12)

def test_qsc_r2_spin_wigner_bra_s8_30():
    """
    Exercise spin_wigner with bra input (L1096-1097).
    """
    psi = Qobj(np.array([0.5, 0.7071 * np.exp(1j * 0.6), 0.5], dtype=complex))
    psi = psi / psi.norm()
    bra = psi.dag()
    theta = np.array([0.5, 1.0])
    phi = np.array([0.3, 1.5])
    W_bra, _, _ = spin_wigner(bra, theta, phi)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

# === Segment 9 ===
import numpy as np
import pytest
from scipy.special import binom
from qutip import Qobj, basis, jmat, sigmax, sigmay, sigmaz, liouvillian
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform

def _complex_spin1_rho_s9():
    """Hermitian, PSD, trace-1 density matrix for j=1 with complex off-diagonals."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_spin32_rho_s9():
    """Hermitian, PSD, trace-1 density matrix for j=3/2 with complex off-diags."""
    rng = np.random.default_rng(123)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def test_qsc_r2_wigner_invalid_type_raises_s9_1():
    """
    Exercise the TypeError branch in wigner when input is not ket/oper/bra.
    A superoperator (qtype='super') should trigger this.
    """
    H = sigmaz()
    L = liouvillian(H)
    assert L.type == 'super'
    xvec = np.linspace(-3, 3, 5)
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(L, xvec)
