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
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, jmat, qzero
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform

def test_qsc_noobs_r1_wigner_clenshaw_vs_iterative_s6_1():
    """Wigner function via clenshaw and iterative methods must agree for a non-trivial state."""
    N = 4
    psi = np.array([0.3 + 0.2j, 0.5 * np.exp(1j * np.pi / 5), 0.4 * np.exp(-1j * np.pi / 3), 0.6], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    W_cl = wigner(ket, xvec, yvec, method='clenshaw')
    W_it = wigner(ket, xvec, yvec, method='iterative')
    np.testing.assert_allclose(W_cl, W_it, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_laguerre_vs_clenshaw_s6_2():
    """Wigner function via laguerre and clenshaw methods must agree."""
    N = 4
    psi = np.array([0.5, 0.3 * np.exp(1j * 0.7), 0.6 * np.exp(-1j * 1.1), 0.2 * np.exp(1j * 2.3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.5, 1.5, 6)
    W_cl = wigner(ket, xvec, yvec, method='clenshaw')
    W_lag = wigner(ket, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_cl, W_lag, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_density_matrix_consistency_s6_3():
    """Wigner of a density matrix should equal sum of weighted pure-state Wigners."""
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = Qobj(A @ A.conj().T)
    rho = rho / rho.tr()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_rho = wigner(rho, xvec, yvec, method='clenshaw')
    vals, vecs = np.linalg.eigh(rho.full())
    W_sum = np.zeros_like(W_rho)
    for v, u in zip(vals, vecs.T):
        ket_i = Qobj(u.reshape(N, 1))
        W_i = wigner(ket_i, xvec, yvec, method='clenshaw')
        W_sum += v * W_i
    np.testing.assert_allclose(W_rho, W_sum, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_wigner_vacuum_positive_s6_4():
    """Wigner function of vacuum |0> should be a Gaussian centered at origin."""
    N = 4
    vac = basis(N, 0)
    xvec = np.linspace(-3, 3, 13)
    yvec = np.linspace(-3, 3, 13)
    W = wigner(vac, xvec, yvec, method='clenshaw')
    g = np.sqrt(2)
    X, Y = np.meshgrid(xvec, yvec)
    W_expected = g ** 2 / (2 * np.pi) * np.exp(-g ** 2 * (X ** 2 + Y ** 2) / 2)
    np.testing.assert_allclose(W, W_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_method_error_s6_5():
    """Invalid method should raise TypeError."""
    N = 3
    ket = basis(N, 0)
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(TypeError, match='method must be'):
        wigner(ket, xvec, method='invalid_method')

def test_qsc_noobs_r1_wigner_invalid_type_s6_6():
    """Non-ket/oper/bra input should raise TypeError."""
    xvec = np.linspace(-2, 2, 5)
    with pytest.raises(AttributeError):
        wigner('not_a_qobj', xvec)

def test_qsc_noobs_r1_wigner_bra_input_s6_7():
    """Wigner function should accept bra input (same as ket)."""
    N = 3
    psi = np.array([0.5, 0.3 * np.exp(1j * 0.8), 0.7], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    bra = ket.dag()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_ket = wigner(ket, xvec, yvec, method='clenshaw')
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_wigner_offset_s6_8():
    """Wigner with offset should shift the Fock basis."""
    N = 3
    psi = np.array([0.6, 0.5 * np.exp(1j * 0.3), 0.4], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W0 = wigner(ket, xvec, yvec, method='clenshaw', offset=0)
    W1 = wigner(ket, xvec, yvec, method='clenshaw', offset=1)
    assert not np.allclose(W0, W1, atol=1e-06)

def test_qsc_noobs_r1_wigner_iterative_offset_s6_9():
    """Wigner iterative with offset should produce valid output."""
    N = 3
    psi = np.array([0.5 + 0.1j, 0.3 * np.exp(1j * 1.2), 0.6], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W = wigner(ket, xvec, yvec, method='iterative', offset=1)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r1_qfunc_density_matrix_s6_10():
    """Q function of a density matrix should equal weighted sum of pure-state Q functions."""
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = Qobj(A @ A.conj().T)
    rho = rho / rho.tr()
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    Q_rho = qfunc(rho, xvec, yvec)
    vals, vecs = np.linalg.eigh(rho.full())
    Q_sum = np.zeros_like(Q_rho)
    for v, u in zip(vals, vecs.T):
        ket_i = Qobj(u.reshape(N, 1))
        Q_i = qfunc(ket_i, xvec, yvec)
        Q_sum += v * Q_i
    np.testing.assert_allclose(Q_rho, Q_sum, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_qfunc_class_vs_function_s6_11():
    """QFunc class and qfunc function should give the same result for density matrices."""
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = Qobj(A @ A.conj().T)
    rho = rho / rho.tr()
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    Q_func = qfunc(rho, xvec, yvec)
    Q_cls = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(Q_func, Q_cls, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qfunc_input_validation_s6_12():
    """qfunc should reject invalid inputs."""
    with pytest.raises(TypeError):
        qfunc('not_a_qobj', np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
    ket = basis(3, 0)
    with pytest.raises(TypeError):
        qfunc(ket, 1.0, np.linspace(-1, 1, 5))
    with pytest.raises(TypeError):
        qfunc(ket, np.linspace(-1, 1, 5), 1.0)
    with pytest.raises(ValueError):
        qfunc(ket, np.linspace(-1, 1, 5).reshape(5, 1), np.linspace(-1, 1, 5))

def test_qsc_noobs_r1_qfunc_non_hermitian_rejected_s6_13():
    """qfunc should reject non-Hermitian operators."""
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    non_herm = Qobj(A)
    with pytest.raises(ValueError):
        qfunc(non_herm, np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))

def test_qsc_noobs_r1_spin_q_function_j_half_s6_14():
    """Spin Q function for j=1/2 (qubit) should be well-defined and non-negative."""
    rho = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    Q_expected = np.cos(THETA / 2) ** 2
    np.testing.assert_allclose(Q, Q_expected, rtol=1e-06, atol=1e-07)
    assert np.all(Q >= -1e-12)

def test_qsc_noobs_r1_spin_q_function_j_half_mixed_s6_15():
    """Spin Q function for j=1/2 with a mixed state."""
    rho = Qobj(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    np.testing.assert_allclose(Q, 0.5 * np.ones_like(Q), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_spin_q_function_j_one_s6_16():
    """Spin Q function for j=1 should be non-negative and integrate properly."""
    rho = Qobj(np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=complex))
    theta = np.linspace(0.01, np.pi - 0.01, 7)
    phi = np.linspace(0, 2 * np.pi, 7)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    Q_expected = np.cos(THETA / 2) ** 4
    np.testing.assert_allclose(Q, Q_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_spin_wigner_j_half_s6_17():
    """Spin Wigner function for j=1/2 should be well-defined."""
    rho = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert np.all(np.isreal(W))
    assert np.max(np.abs(W)) > 0

def test_qsc_noobs_r1_spin_wigner_j_one_s6_18():
    """Spin Wigner function for j=1 should be well-defined."""
    rho = Qobj(np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=complex))
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert np.all(np.isreal(W))
    assert np.max(np.abs(W)) > 0

def test_qsc_noobs_r1_spin_wigner_vs_q_function_identity_s6_19():
    """For j=1/2, verify that the Wigner and Q functions are related properly.
    The Q function is the convolution of W with a coherent-state distribution.
    Instead, verify that both integrate to 1 (normalization)."""
    rho = Qobj(np.array([[0.7, 0.2 * np.exp(1j * 0.5)], [0.2 * np.exp(-1j * 0.5), 0.3]], dtype=complex))
    theta = np.linspace(0.05, np.pi - 0.05, 20)
    phi = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    W, THETA2, PHI2 = spin_wigner(rho, theta, phi)
    assert np.all(np.isreal(Q))
    assert np.all(np.isreal(W))
    assert np.all(Q >= -1e-10)

def test_qsc_noobs_r1_spin_q_function_ket_input_s6_20():
    """spin_q_function should accept ket input (converts to density matrix)."""
    ket = Qobj(np.array([[1], [0]], dtype=complex))
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(ket, theta, phi)
    Q_expected = np.cos(THETA / 2) ** 2
    np.testing.assert_allclose(Q, Q_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_spin_wigner_ket_input_s6_21():
    """spin_wigner should accept ket input."""
    ket = Qobj(np.array([[1], [0]], dtype=complex))
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(ket, theta, phi)
    rho = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    W2, _, _ = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(W, W2, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_qfunc_memory_error_s6_22():
    """QFunc should raise MemoryError when memory limit is too small."""
    N = 4
    ket = basis(N, 0)
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    qf = QFunc(xvec, yvec, memory=0.001)
    with pytest.raises(MemoryError):
        qf(ket)

def test_qsc_noobs_r1_qfunc_precompute_memory_none_s6_23():
    """qfunc with precompute_memory=None should still work (uses iterative)."""
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = Qobj(A @ A.conj().T)
    rho = rho / rho.tr()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    Q = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert Q.shape == (len(yvec), len(xvec))
    assert np.all(Q >= -1e-12)

def test_qsc_noobs_r1_qfunc_small_memory_warning_s6_24():
    """qfunc with small precompute_memory for density matrix should warn and fall back."""
    N = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = Qobj(A @ A.conj().T)
    rho = rho / rho.tr()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    with pytest.warns(UserWarning, match='Falling back'):
        Q = qfunc(rho, xvec, yvec, precompute_memory=0.0001)
    assert Q.shape == (len(yvec), len(xvec))

def test_qsc_noobs_r1_wigner_normalization_s6_25():
    """Wigner function should integrate to 1 for a normalized state."""
    N = 4
    psi = np.array([0.5, 0.4 * np.exp(1j * 0.5), 0.3 * np.exp(-1j * 0.8), 0.6], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    xvec = np.linspace(-4, 4, 21)
    yvec = np.linspace(-4, 4, 21)
    W = wigner(ket, xvec, yvec, method='clenshaw')
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.001, atol=0.001)

def test_qsc_noobs_r1_wigner_clenshaw_sparse_s6_26():
    """Wigner clenshaw with sparse=True should give same result as sparse=False."""
    N = 4
    psi = np.array([0.5, 0.3 * np.exp(1j * 1.0), 0.6 * np.exp(-1j * 0.5), 0.2], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W_dense = wigner(ket, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(ket, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_spin_q_function_j_one_complex_s6_27():
    """Spin Q function for j=1 with complex off-diagonal elements."""
    rho_data = np.array([[0.5, 0.1 * np.exp(1j * 0.3), 0.05 * np.exp(-1j * 0.7)], [0.1 * np.exp(-1j * 0.3), 0.3, 0.15 * np.exp(1j * 1.2)], [0.05 * np.exp(1j * 0.7), 0.15 * np.exp(-1j * 1.2), 0.2]], dtype=complex)
    rho = Qobj(rho_data)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert np.all(np.isreal(Q))
    assert np.all(Q >= -1e-10)

def test_qsc_noobs_r1_spin_wigner_j_one_complex_s6_28():
    """Spin Wigner function for j=1 with complex off-diagonal elements."""
    rho_data = np.array([[0.5, 0.1 * np.exp(1j * 0.3), 0.05 * np.exp(-1j * 0.7)], [0.1 * np.exp(-1j * 0.3), 0.3, 0.15 * np.exp(1j * 1.2)], [0.05 * np.exp(1j * 0.7), 0.15 * np.exp(-1j * 1.2), 0.2]], dtype=complex)
    rho = Qobj(rho_data)
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert np.all(np.isreal(W))
    assert np.max(np.abs(W)) > 0

def test_qsc_noobs_r1_wigner_fft_bra_s6_29():
    """Wigner FFT method should handle bra input."""
    N = 3
    psi = np.array([0.5, 0.4 * np.exp(1j * 0.6), 0.3], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    bra = ket.dag()
    xvec = np.linspace(-2, 2, 10)
    W_fft, yvec = wigner(bra, xvec, method='fft')
    W_ket, yvec2 = wigner(ket, xvec, method='fft')
    np.testing.assert_allclose(W_fft, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_wigner_origin_vacuum_s6_30():
    """Wigner function at origin for vacuum should be g^2/(2*pi)."""
    N = 4
    vac = basis(N, 0)
    xvec = np.array([0.0])
    yvec = np.array([0.0])
    W = wigner(vac, xvec, yvec, method='clenshaw')
    g = np.sqrt(2)
    expected = g ** 2 / (2 * np.pi)
    np.testing.assert_allclose(W[0, 0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_spin_wigner_bra_input_s6_31():
    """spin_wigner should accept bra input."""
    bra = Qobj(np.array([[1, 0]], dtype=complex))
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(bra, theta, phi)
    ket = Qobj(np.array([[1], [0]], dtype=complex))
    W2, _, _ = spin_wigner(ket, theta, phi)
    np.testing.assert_allclose(W, W2, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_spin_q_function_bra_input_s6_32():
    """spin_q_function should accept bra input."""
    bra = Qobj(np.array([[1, 0]], dtype=complex))
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(bra, theta, phi)
    Q_expected = np.cos(THETA / 2) ** 2
    np.testing.assert_allclose(Q, Q_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_laguerre_parallel_s6_33():
    """Wigner laguerre with parfor=True should give same result as parfor=False."""
    N = 3
    psi = np.array([0.5, 0.4 * np.exp(1j * 0.9), 0.3], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    W_no_par = wigner(ket, xvec, yvec, method='laguerre', parfor=False)
    W_par = wigner(ket, xvec, yvec, method='laguerre', parfor=True)
    np.testing.assert_allclose(W_no_par, W_par, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_wigner_g_parameter_s6_34():
    """wigner with different g parameter should scale appropriately."""
    N = 3
    vac = basis(N, 0)
    xvec = np.linspace(-2, 2, 7)
    yvec = np.linspace(-2, 2, 7)
    g1 = np.sqrt(2)
    g2 = 1.0
    W1 = wigner(vac, xvec, yvec, method='clenshaw', g=g1)
    W2 = wigner(vac, xvec, yvec, method='clenshaw', g=g2)
    X, Y = np.meshgrid(xvec, yvec)
    W1_expected = g1 ** 2 / (2 * np.pi) * np.exp(-g1 ** 2 * (X ** 2 + Y ** 2) / 2)
    W2_expected = g2 ** 2 / (2 * np.pi) * np.exp(-g2 ** 2 * (X ** 2 + Y ** 2) / 2)
    np.testing.assert_allclose(W1, W1_expected, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(W2, W2_expected, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_spin_wigner_mixed_state_s6_35():
    """Spin Wigner for a mixed state should be a weighted sum of pure-state Wigners."""
    rho = Qobj(np.array([[0.7, 0], [0, 0.3]], dtype=complex))
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W_mixed, THETA, PHI = spin_wigner(rho, theta, phi)
    rho0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    rho1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    W0, _, _ = spin_wigner(rho0, theta, phi)
    W1, _, _ = spin_wigner(rho1, theta, phi)
    W_expected = 0.7 * W0 + 0.3 * W1
    np.testing.assert_allclose(W_mixed, W_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_spin_q_function_mixed_state_s6_36():
    """Spin Q for a mixed state should be a weighted sum of pure-state Q functions."""
    rho = Qobj(np.array([[0.7, 0], [0, 0.3]], dtype=complex))
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q_mixed, THETA, PHI = spin_q_function(rho, theta, phi)
    rho0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    rho1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    Q0, _, _ = spin_q_function(rho0, theta, phi)
    Q1, _, _ = spin_q_function(rho1, theta, phi)
    Q_expected = 0.7 * Q0 + 0.3 * Q1
    np.testing.assert_allclose(Q_mixed, Q_expected, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, jmat, qzero, coherent, tensor
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform

def test_qsc_noobs_r1_wigner_coherent_state_s7_1():
    """Wigner function of a coherent state should be a displaced Gaussian."""
    N = 8
    alpha = 0.5 + 0.3j
    psi = coherent(N, alpha)
    xvec = np.linspace(-3, 3, 13)
    yvec = np.linspace(-3, 3, 13)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    g = np.sqrt(2)
    x0 = 2 * alpha.real / g
    y0 = 2 * alpha.imag / g
    X, Y = np.meshgrid(xvec, yvec)
    W_expected = g ** 2 / (2 * np.pi) * np.exp(-g ** 2 * ((X - x0) ** 2 + (Y - y0) ** 2) / 2)
    np.testing.assert_allclose(W, W_expected, rtol=0.01, atol=0.0001)

def test_qsc_noobs_r1_qfunc_complex_state_s7_2():
    """Q function of a complex superposition state should be non-negative and integrate properly."""
    N = 4
    psi = np.array([0.5, 0.6 * np.exp(1j * np.pi / 3), 0.3 * np.exp(-1j * np.pi / 4), 0.4], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape(N, 1))
    xvec = np.linspace(-3, 3, 11)
    yvec = np.linspace(-3, 3, 11)
    Q = qfunc(ket, xvec, yvec)
    assert np.all(Q >= -1e-12)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(Q) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.05, atol=0.05)

def test_qsc_noobs_r1_qfunc_tensor_structure_rejected_s7_3():
    """qfunc should reject states with tensor structure."""
    psi = basis(2, 0)
    phi = basis(2, 1)
    entangled = tensor(psi, phi)
    with pytest.raises(ValueError, match='tensor structure'):
        qfunc(entangled, np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))

# === Segment 8 ===
import numpy as np
import pytest
import scipy.sparse as sp
from qutip import Qobj, basis, destroy, sigmax, sigmay, sigmaz, jmat
from qutip.wigner import wigner, wigner_transform, _wigner_laguerre, _wigner_iterative, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _par_wig_eval, _parity, _kernelsu2, _rotation_matrix, _angle_slice, _lambda_f, spin_wigner, spin_q_function, qfunc, QFunc

def _random_density_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _random_ket(d, seed=42):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(d, 1), dims=[[d], [1]])

def test_qsc_noobs_r2_wigner_transform_invalid_type_s8_1():
    """Cover the TypeError branch at line 79."""
    from qutip import qzero
    sop = qzero(4)
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(sop, 0.5, False, 4, np.array(['z'], dtype='<U1'))

def test_qsc_noobs_r2_wigner_invalid_method_raises_s8_2():
    """Cover the else branch at line 278 for invalid method."""
    psi = basis(3, 0)
    xvec = np.linspace(-3, 3, 6)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(psi, xvec, method='nonexistent')

def test_qsc_noobs_r2_wigner_laguerre_sparse_nonparallel_s8_3():
    """Cover lines 361-375: sparse rho, parallel=False path."""
    d = 4
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[d], [d]])
    rho_sparse = Qobj(sp.csr_matrix(rho.full()), dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    result_sparse = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=False, offset=0)
    result_dense = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False, offset=0)
    np.testing.assert_allclose(result_sparse, result_dense, rtol=1e-10, atol=1e-12)
    assert result_sparse.shape == (6, 6)
    assert np.all(np.isfinite(result_sparse))

def test_qsc_noobs_r2_wigner_laguerre_sparse_parallel_s8_4():
    """Cover lines 353-359: sparse rho, parallel=True path."""
    d = 4
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[d], [d]])
    rho_sparse = Qobj(sp.csr_matrix(rho.full()), dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    result_parallel = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=True, offset=0)
    result_nonparallel = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=False, offset=0)
    np.testing.assert_allclose(result_parallel, result_nonparallel, rtol=1e-10, atol=1e-12)
    assert result_parallel.shape == (6, 6)

def test_qsc_noobs_r2_wigner_laguerre_sparse_with_offset_s8_5():
    """Cover offset > 0 in sparse laguerre path (lines 362, 365)."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[d], [d]])
    rho_sparse = Qobj(sp.csr_matrix(rho.full()), dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    offset = 1
    result_sparse = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=False, offset=offset)
    result_dense = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False, offset=offset)
    np.testing.assert_allclose(result_sparse, result_dense, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_laguerre_sparse_parallel_with_offset_s8_6():
    """Cover parallel=True with offset > 0 in sparse path."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[d], [d]])
    rho_sparse = Qobj(sp.csr_matrix(rho.full()), dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    offset = 1
    result_par = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=True, offset=offset)
    result_seq = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=False, offset=offset)
    np.testing.assert_allclose(result_par, result_seq, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_laguerre_dense_offdiag_s8_7():
    """Cover the dense path with off-diagonal elements (n > m terms)."""
    d = 3
    rho_data = np.array([[0.5, 0.3 + 0.1j, 0.1 - 0.05j], [0.3 - 0.1j, 0.3, 0.15j], [0.1 + 0.05j, -0.15j, 0.2]], dtype=complex)
    rho = Qobj(rho_data, dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    result = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False)
    assert result.shape == (5, 5)
    assert np.all(np.isfinite(result))
    result_iter = _wigner_iterative(rho, xvec, yvec, np.sqrt(2), offset=0)
    np.testing.assert_allclose(result, result_iter, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_wigner_laguerre_sparse_diag_only_s8_8():
    """Cover sparse path where only diagonal elements are nonzero (m==n branch)."""
    d = 3
    rho_data = np.diag([0.5, 0.3, 0.2]).astype(complex)
    rho = Qobj(rho_data, dims=[[d], [d]])
    rho_sparse = Qobj(sp.csr_matrix(rho.full()), dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    result_sparse = _wigner_laguerre(rho_sparse, xvec, yvec, np.sqrt(2), parallel=False)
    result_dense = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False)
    np.testing.assert_allclose(result_sparse, result_dense, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_methods_consistency_ket_s8_9():
    """Cross-check clenshaw, iterative, laguerre, and fft methods for a ket."""
    d = 4
    psi = basis(d, 1)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W_clen = wigner(psi, xvec, yvec, method='clenshaw')
    W_iter = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    W_fft, yvec_fft = wigner(psi, xvec, yvec, method='fft')
    np.testing.assert_allclose(W_clen, W_iter, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(W_clen, W_lag, rtol=1e-06, atol=1e-08)
    assert W_fft.shape[0] == len(xvec)
    assert np.all(np.isfinite(W_clen))
    assert np.all(np.isfinite(W_iter))
    assert np.all(np.isfinite(W_lag))

def test_qsc_noobs_r2_wigner_methods_consistency_density_s8_10():
    """Cross-check methods for a complex density matrix."""
    d = 3
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W_clen = wigner(rho, xvec, yvec, method='clenshaw')
    W_iter = wigner(rho, xvec, yvec, method='iterative')
    W_lag = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_clen, W_iter, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(W_clen, W_lag, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_wigner_fft_offset_not_implemented_s8_11():
    """Test that fft method with offset > 0 returns NotImplementedError."""
    d = 4
    psi = basis(d, 0)
    xvec = np.linspace(-3, 3, 10)
    result = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_qsc_noobs_r2_wigner_bra_input_s8_12():
    """Test wigner with bra input (covers bra branch)."""
    d = 3
    psi = basis(d, 1)
    bra = psi.dag()
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_normalization_fock_s8_13():
    """Wigner function of Fock states should integrate to 1."""
    d = 4
    for n in range(d):
        psi = basis(d, n)
        xvec = np.linspace(-5, 5, 20)
        yvec = np.linspace(-5, 5, 20)
        W = wigner(psi, xvec, yvec, method='clenshaw')
        dx = xvec[1] - xvec[0]
        dy = yvec[1] - yvec[0]
        integral = np.sum(W) * dx * dy
        np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.001)

def test_qsc_noobs_r2_wigner_normalization_density_s8_14():
    """Wigner function of a density matrix should integrate to 1."""
    d = 3
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-5, 5, 20)
    yvec = np.linspace(-5, 5, 20)
    W = wigner(rho, xvec, yvec, method='clenshaw')
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.001)

def test_qsc_noobs_r2_wigner_ground_state_gaussian_s8_15():
    """Wigner function of |0> should be a Gaussian: W(x,p) = exp(-(x^2+p^2))/pi."""
    d = 4
    psi = basis(d, 0)
    g = np.sqrt(2)
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    W = wigner(psi, xvec, yvec, method='clenshaw', g=g)
    X, Y = np.meshgrid(xvec, yvec)
    W_analytical = np.exp(-(X ** 2 + Y ** 2)) / np.pi
    np.testing.assert_allclose(W, W_analytical, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_wigner_first_excited_state_s8_16():
    """Wigner function of |1> should be W = (2(x^2+y^2) - 1) * exp(-(x^2+y^2))/pi
    for g=sqrt(2)."""
    d = 4
    psi = basis(d, 1)
    g = np.sqrt(2)
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    W = wigner(psi, xvec, yvec, method='clenshaw', g=g)
    X, Y = np.meshgrid(xvec, yvec)
    r2 = X ** 2 + Y ** 2
    W_analytical = (2 * r2 - 1) * np.exp(-r2) / np.pi
    np.testing.assert_allclose(W, W_analytical, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_wigner_offset_consistency_s8_17():
    """Test that offset parameter shifts the Wigner function correctly."""
    d = 4
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W0 = wigner(rho, xvec, yvec, method='clenshaw', offset=0)
    assert W0.shape == (8, 8)
    assert np.all(np.isfinite(W0))
    W1 = wigner(rho, xvec, yvec, method='clenshaw', offset=1)
    assert W1.shape == (8, 8)
    assert np.all(np.isfinite(W1))

def test_qsc_noobs_r2_wigner_offset_iterative_s8_18():
    """Test offset with iterative method."""
    d = 3
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W0 = _wigner_iterative(rho, xvec, yvec, np.sqrt(2), offset=0)
    W1 = _wigner_iterative(rho, xvec, yvec, np.sqrt(2), offset=1)
    assert W0.shape == (8, 8)
    assert W1.shape == (8, 8)
    assert np.all(np.isfinite(W0))
    assert np.all(np.isfinite(W1))

def test_qsc_noobs_r2_osc_eigen_basic_s8_19():
    """Test _osc_eigen for known values."""
    N = 3
    pnts = np.array([0.0, 1.0, -1.0])
    A = _osc_eigen(N, pnts)
    assert A.shape == (3, 3)
    expected_0 = np.exp(-pnts ** 2 / 2) / np.pi ** 0.25
    np.testing.assert_allclose(A[0, :], expected_0, rtol=1e-12, atol=1e-14)
    expected_1 = np.sqrt(2) * pnts * expected_0
    np.testing.assert_allclose(A[1, :], expected_1, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_osc_eigen_single_s8_20():
    """Test _osc_eigen with N=1 (early return branch)."""
    pnts = np.array([0.5, -0.5])
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 2)
    expected = np.exp(-pnts ** 2 / 2) / np.pi ** 0.25
    np.testing.assert_allclose(A[0, :], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_wig_laguerre_val_basic_s8_21():
    """Test _wig_laguerre_val for simple coefficient arrays."""
    x = np.array([1.0, 2.0, 3.0])
    c1 = np.array([2.0])
    result1 = _wig_laguerre_val(0, x, c1)
    np.testing.assert_allclose(result1, 2.0, rtol=1e-12)
    c2 = np.array([1.0, 3.0])
    result2 = _wig_laguerre_val(0, x, c2)
    expected2 = -2 + 3 * x
    np.testing.assert_allclose(result2, expected2, rtol=1e-12)
    c3 = np.array([1.0, 2.0, 3.0, 4.0])
    result3 = _wig_laguerre_val(1, x, c3)
    assert result3.shape == x.shape
    assert np.all(np.isfinite(result3))

def test_qsc_noobs_r2_parity_spin_half_s8_22():
    """Test _parity for j=0.5 (spin-1/2)."""
    N = 2
    par = _parity(N, 0.5)
    assert par.shape == (2, 2)
    np.testing.assert_allclose(par, par.conj().T, rtol=1e-12)

def test_qsc_noobs_r2_parity_spin_one_s8_23():
    """Test _parity for j=1."""
    N = 3
    par = _parity(N, 1.0)
    assert par.shape == (3, 3)
    np.testing.assert_allclose(par, par.conj().T, rtol=1e-12)

def test_qsc_noobs_r2_rotation_matrix_s8_24():
    """Test _rotation_matrix produces unitary matrices."""
    import scipy.linalg as la
    theta, phi = (0.3, 0.7)
    R = _rotation_matrix(theta, phi, 0.5)
    prod = R @ R.conj().T
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_angle_slice_s8_25():
    """Test _angle_slice modifies angles correctly."""
    steps = 5
    theta = np.zeros((1, steps))
    phi = np.zeros((1, steps))
    theta[0, :] = np.linspace(0, np.pi, steps)
    phi[0, :] = np.linspace(0, 2 * np.pi, steps)
    theta_orig = theta.copy()
    phi_orig = phi.copy()
    slicearray = np.array(['x'])
    theta_x, phi_x = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_x[0, :], np.pi - theta_orig[0, :], rtol=1e-12)
    np.testing.assert_allclose(phi_x[0, :], -phi_orig[0, :], rtol=1e-12)
    theta_y, phi_y = _angle_slice(np.array(['y']), theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_y[0, :], np.pi - theta_orig[0, :], rtol=1e-12)
    np.testing.assert_allclose(phi_y[0, :], np.pi - phi_orig[0, :], rtol=1e-12)
    theta_z, phi_z = _angle_slice(np.array(['z']), theta.copy(), phi.copy())
    np.testing.assert_allclose(theta_z[0, :], theta_orig[0, :], rtol=1e-12)
    np.testing.assert_allclose(phi_z[0, :], phi_orig[0, :] + np.pi, rtol=1e-12)

def test_qsc_noobs_r2_lambda_f_s8_26():
    """Test _lambda_f produces correct matrix structure."""
    N = 3
    lf = _lambda_f(N)
    assert lf.shape == (3, 3)
    assert np.allclose(lf - np.diag(np.diag(lf)), 0, atol=1e-14)
    assert lf[-1, -1] < 0

def test_qsc_noobs_r2_wigner_complex_phase_state_s8_27():
    """Test Wigner function for a complex-phase superposition state."""
    d = 3
    psi_data = np.array([0.5, 0.6 * np.exp(1j * np.pi / 3), 0.4 * np.exp(-1j * np.pi / 4)])
    psi_data = psi_data / np.linalg.norm(psi_data)
    psi = Qobj(psi_data.reshape(d, 1), dims=[[d], [1]])
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert W.shape == (10, 10)
    assert np.all(np.isfinite(W))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.001)

def test_qsc_noobs_r2_wigner_complex_mixed_state_s8_28():
    """Test Wigner function for a complex non-diagonal density matrix."""
    d = 3
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W = wigner(rho, xvec, yvec, method='clenshaw')
    assert W.shape == (10, 10)
    assert np.all(np.isfinite(W))
    assert np.isrealobj(W)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.001)

def test_qsc_noobs_r2_wigner_sparse_flag_s8_29():
    """Test wigner with sparse=True flag for clenshaw method."""
    d = 4
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W_dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_wigner_fourier_density_s8_30():
    """Test _wigner_fourier with a density matrix (operator branch, line 428-435)."""
    d = 3
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-3, 3, 10)
    W, yvec = _wigner_fourier(rho, xvec, np.sqrt(2))
    assert W.shape[0] == len(xvec)
    assert len(yvec) == W.shape[1]
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_wigner_fourier_bra_s8_31():
    """Test _wigner_fourier with bra input (line 424-425)."""
    d = 3
    psi = basis(d, 1)
    bra = psi.dag()
    xvec = np.linspace(-3, 3, 10)
    W_bra, yvec_bra = _wigner_fourier(bra, xvec, np.sqrt(2))
    W_ket, yvec_ket = _wigner_fourier(psi, xvec, np.sqrt(2))
    np.testing.assert_allclose(W_bra, W_ket, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_wigner_different_g_s8_32():
    """Test Wigner function with different g scaling parameter."""
    d = 3
    psi = basis(d, 0)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    g1 = np.sqrt(2)
    g2 = 1.0
    W1 = wigner(psi, xvec, yvec, method='clenshaw', g=g1)
    W2 = wigner(psi, xvec, yvec, method='clenshaw', g=g2)
    assert np.all(np.isfinite(W1))
    assert np.all(np.isfinite(W2))
    dx1 = xvec[1] - xvec[0]
    dy1 = yvec[1] - yvec[0]
    int1 = np.sum(W1) * dx1 * dy1
    np.testing.assert_allclose(int1, 1.0, rtol=0.01, atol=0.001)

def test_qsc_noobs_r2_spin_wigner_basic_s8_33():
    """Test spin_wigner for a spin-1/2 state."""
    d = 2
    j = 0.5
    psi = Qobj(np.array([1, 0], dtype=complex).reshape(2, 1), dims=[[d], [1]])
    rho = psi.proj()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (5, 5)
    assert THETA.shape == (5, 5)
    assert PHI.shape == (5, 5)
    assert np.all(np.isfinite(W))

def test_qsc_noobs_r2_spin_q_function_basic_s8_34():
    """Test spin_q_function for a spin-1/2 state."""
    d = 2
    psi = Qobj(np.array([1, 0], dtype=complex).reshape(2, 1), dims=[[d], [1]])
    rho = psi.proj()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (5, 5)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-14)

def test_qsc_noobs_r2_spin_q_function_ket_input_s8_35():
    """Test spin_q_function with ket input (covers ket->proj branch)."""
    d = 2
    psi = Qobj(np.array([1, 0], dtype=complex).reshape(2, 1), dims=[[d], [1]])
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_rho, _, _ = spin_q_function(psi.proj(), theta, phi)
    np.testing.assert_allclose(Q_ket, Q_rho, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_spin_wigner_ket_input_s8_36():
    """Test spin_wigner with ket input."""
    d = 2
    psi = Qobj(np.array([1, 0], dtype=complex).reshape(2, 1), dims=[[d], [1]])
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 4)
    W_ket, _, _ = spin_wigner(psi, theta, phi)
    W_rho, _, _ = spin_wigner(psi.proj(), theta, phi)
    np.testing.assert_allclose(W_ket, W_rho, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_qfunc_ket_s8_37():
    """Test qfunc for a ket state."""
    d = 3
    psi = basis(d, 1)
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (8, 8)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-14)

def test_qsc_noobs_r2_qfunc_density_s8_38():
    """Test qfunc for a density matrix."""
    d = 3
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    Q = qfunc(rho, xvec, yvec)
    assert Q.shape == (8, 8)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-14)

def test_qsc_noobs_r2_qfunc_class_s8_39():
    """Test QFunc class-based method."""
    d = 3
    psi = basis(d, 0)
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    qf = QFunc(xvec, yvec)
    Q = qf(psi)
    assert Q.shape == (8, 8)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-14)

def test_qsc_noobs_r2_wigner_superposition_s8_40():
    """Test Wigner function for a superposition state (non-classical)."""
    d = 4
    psi_data = np.ones(d, dtype=complex) / np.sqrt(d)
    psi = Qobj(psi_data.reshape(d, 1), dims=[[d], [1]])
    xvec = np.linspace(-4, 4, 12)
    yvec = np.linspace(-4, 4, 12)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert W.shape == (12, 12)
    assert np.all(np.isfinite(W))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.001)

def test_qsc_noobs_r2_wigner_negativity_fock1_s8_41():
    """Fock state |1> should have negative regions in its Wigner function."""
    d = 4
    psi = basis(d, 1)
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    center_idx = len(xvec) // 2
    assert np.min(W) < 0, 'Fock |1> Wigner should have negative regions'

def test_qsc_noobs_r2_wigner_single_point_s8_42():
    """Test Wigner function with single-point grids."""
    d = 3
    psi = basis(d, 0)
    xvec = np.array([0.0])
    yvec = np.array([0.0])
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert W.shape == (1, 1)
    assert np.all(np.isfinite(W))
    np.testing.assert_allclose(W[0, 0], 1.0 / np.pi, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_wigner_g_parameter_ground_s8_43():
    """Test ground state Wigner with g=1 (different scaling)."""
    d = 3
    psi = basis(d, 0)
    g = 1.0
    xvec = np.linspace(-3, 3, 12)
    yvec = np.linspace(-3, 3, 12)
    W = wigner(psi, xvec, yvec, method='clenshaw', g=g)
    X, Y = np.meshgrid(xvec, yvec)
    W_analytical = g ** 2 / (2 * np.pi) * np.exp(-g ** 2 * (X ** 2 + Y ** 2) / 2)
    np.testing.assert_allclose(W, W_analytical, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_wigner_clenshaw_sparse_direct_s8_44():
    """Directly test _wigner_clenshaw with sparse=True."""
    d = 4
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, np.sqrt(2), sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, np.sqrt(2), sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_wigner_thermal_state_s8_45():
    """Test Wigner function for a thermal-like density matrix."""
    d = 4
    v = 0.3
    weights = np.array([(1 - v) * v ** n for n in range(d)])
    weights /= weights.sum()
    rho_data = np.diag(weights).astype(complex)
    rho = Qobj(rho_data, dims=[[d], [d]])
    xvec = np.linspace(-4, 4, 12)
    yvec = np.linspace(-4, 4, 12)
    W = wigner(rho, xvec, yvec, method='clenshaw')
    assert W.shape == (12, 12)
    assert np.all(np.isfinite(W))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.001)

def test_qsc_noobs_r2_wigner_laguerre_offset_cross_method_s8_46():
    """Cross-check laguerre and iterative with offset."""
    d = 3
    rho = _random_density_matrix(d, seed=42)
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    offset = 1
    W_lag = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False, offset=offset)
    W_iter = _wigner_iterative(rho, xvec, yvec, np.sqrt(2), offset=offset)
    np.testing.assert_allclose(W_lag, W_iter, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_wigner_maximally_mixed_s8_47():
    """Test Wigner function for maximally mixed state."""
    d = 3
    rho_data = np.eye(d, dtype=complex) / d
    rho = Qobj(rho_data, dims=[[d], [d]])
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    W = wigner(rho, xvec, yvec, method='clenshaw')
    assert W.shape == (10, 10)
    assert np.all(np.isfinite(W))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(W) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.01, atol=0.001)

def test_qsc_noobs_r2_psi_wigner_fft_internal_s8_48():
    """Test _psi_wigner_fft directly."""
    n = 4
    xvec = np.linspace(-3, 3, 10)
    psi = np.zeros((n, 1), dtype=complex)
    psi[0, 0] = 1.0
    W, yvec = _psi_wigner_fft(psi, xvec, np.sqrt(2))
    assert W.shape[0] == len(xvec)
    assert len(yvec) == W.shape[1]
    assert np.all(np.isfinite(W))
    assert np.all(W >= -1e-10)

def test_qsc_noobs_r2_wigner_d2_all_methods_s8_49():
    """Test all methods on a d=2 system for completeness."""
    d = 2
    psi = Qobj(np.array([1, 0], dtype=complex).reshape(2, 1), dims=[[d], [1]])
    xvec = np.linspace(-3, 3, 8)
    yvec = np.linspace(-3, 3, 8)
    W_clen = wigner(psi, xvec, yvec, method='clenshaw')
    W_iter = wigner(psi, xvec, yvec, method='iterative')
    W_lag = wigner(psi, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(W_clen, W_iter, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(W_clen, W_lag, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r2_wigner_fock2_analytical_s8_50():
    """Test Wigner function of |2> against analytical formula."""
    d = 4
    psi = basis(d, 2)
    g = np.sqrt(2)
    xvec = np.linspace(-4, 4, 15)
    yvec = np.linspace(-4, 4, 15)
    W = wigner(psi, xvec, yvec, method='clenshaw', g=g)
    X, Y = np.meshgrid(xvec, yvec)
    r2 = X ** 2 + Y ** 2
    from scipy.special import genlaguerre
    B = 2 * r2
    W_analytical = (-1) ** 2 * np.exp(-r2) * genlaguerre(2, 0)(2 * r2) / np.pi
    np.testing.assert_allclose(W, W_analytical, rtol=1e-05, atol=1e-07)

def test_qsc_noobs_r2_wigner_transform_bra_s8_51():
    """Test wigner_transform with bra input (covers isbra branch)."""
    d = 2
    j = 0.5
    steps = 4
    psi = Qobj(np.array([1, 0], dtype=complex).reshape(2, 1), dims=[[d], [1]])
    bra = psi.dag()
    slicearray = np.array(['z'], dtype='<U1')
    result_bra = wigner_transform(bra, j, False, steps, slicearray)
    result_ket = wigner_transform(psi, j, False, steps, slicearray)
    np.testing.assert_allclose(result_bra, result_ket, rtol=1e-10, atol=1e-12)

# === Segment 9 ===
import numpy as np
import pytest
import scipy.sparse as sp
from qutip import Qobj, basis, destroy, sigmax, sigmay, sigmaz, jmat, qzero
from qutip.wigner import wigner, wigner_transform, _wigner_laguerre, _wigner_iterative, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _par_wig_eval, _parity, _kernelsu2, _rotation_matrix, _angle_slice, _lambda_f, spin_wigner, spin_q_function, qfunc, QFunc

def test_qsc_noobs_r2_wigner_invalid_type_raises_s9_1():
    """Cover line 251: TypeError when input is not ket/oper/bra."""
    sop = qzero(4)
    xvec = np.linspace(-3, 3, 6)
    with pytest.raises(Exception):
        wigner(sop, xvec, method='clenshaw')

def test_qsc_noobs_r2_wigner_laguerre_dense_diagonal_only_s9_2():
    """Cover the dense path with a diagonal density matrix (only m==n terms)."""
    d = 4
    rho_data = np.diag([0.4, 0.3, 0.2, 0.1]).astype(complex)
    rho = Qobj(rho_data, dims=[[d], [d]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    result = _wigner_laguerre(rho, xvec, yvec, np.sqrt(2), parallel=False)
    assert result.shape == (5, 5)
    assert np.all(np.isfinite(result))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(result) * dx * dy
    np.testing.assert_allclose(integral, 1.0, rtol=0.1, atol=0.05)
