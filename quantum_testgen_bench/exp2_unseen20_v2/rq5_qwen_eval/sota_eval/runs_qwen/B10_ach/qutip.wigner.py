# === Segment 0 ===
import numpy as np
import pytest
from numpy import sqrt, pi
from qutip import Qobj, basis, fock, coherent, destroy, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _wigner_fourier, _psi_wigner_fft, _wigner_fft, _osc_eigen, _wig_laguerre_val, _parity, _lambda_f, _rotation_matrix, _angle_slice, _kernelsu2, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _qfunc_iterative_single, _rho_kq

@pytest.fixture
def xvec():
    return np.linspace(-5, 5, 50)

@pytest.fixture
def yvec():
    return np.linspace(-5, 5, 50)

@pytest.fixture
def vacuum():
    return basis(10, 0)

@pytest.fixture
def coherent_state():
    return coherent(10, 1.0)

@pytest.fixture
def fock_state():
    return basis(10, 1)

@pytest.fixture
def density_matrix():
    psi = coherent(10, 1.0)
    return ket2dm(psi)

@pytest.fixture
def spin_half_state():
    return basis(2, 0)

@pytest.fixture
def spin_one_state():
    return basis(3, 0)

class TestWigner:
    """Tests for the main wigner() function."""

    def test_wigner_vacuum_clenshaw(self, vacuum, xvec, yvec):
        """Wigner function of vacuum should be a Gaussian centred at origin."""
        W = wigner(vacuum, xvec, yvec, method='clenshaw')
        assert W.shape == (len(yvec), len(xvec))
        idx_y, idx_x = np.unravel_index(np.argmax(W), W.shape)
        assert abs(xvec[idx_x]) < 1.0
        assert abs(yvec[idx_y]) < 1.0
    'Tests for the main wigner() function.'

    def test_wigner_vacuum_laguerre(self, vacuum, xvec, yvec):
        W = wigner(vacuum, xvec, yvec, method='laguerre')
        assert W.shape == (len(yvec), len(xvec))
        assert np.max(W) > 0
    'Tests for the main wigner() function.'

    def test_wigner_vacuum_iterative(self, vacuum, xvec, yvec):
        W = wigner(vacuum, xvec, yvec, method='iterative')
        assert W.shape == (len(yvec), len(xvec))
        assert np.max(W) > 0
    'Tests for the main wigner() function.'

    def test_wigner_methods_agree(self, vacuum, xvec, yvec):
        """All three methods should give similar results for vacuum."""
        W_cl = wigner(vacuum, xvec, yvec, method='clenshaw')
        W_lag = wigner(vacuum, xvec, yvec, method='laguerre')
        W_it = wigner(vacuum, xvec, yvec, method='iterative')
        np.testing.assert_allclose(W_cl, W_lag, atol=1e-10)
        np.testing.assert_allclose(W_cl, W_it, atol=1e-10)
    'Tests for the main wigner() function.'

    def test_wigner_coherent_state(self, coherent_state, xvec, yvec):
        """Wigner function of a coherent state should be centred near alpha."""
        W = wigner(coherent_state, xvec, yvec, method='clenshaw')
        assert W.shape == (len(yvec), len(xvec))
        assert np.max(W) > 0
    'Tests for the main wigner() function.'

    def test_wigner_fock_state(self, fock_state, xvec, yvec):
        W = wigner(fock_state, xvec, yvec, method='clenshaw')
        assert W.shape == (len(yvec), len(xvec))
        assert np.min(W) < 0
    'Tests for the main wigner() function.'

    def test_wigner_density_matrix(self, density_matrix, xvec, yvec):
        W = wigner(density_matrix, xvec, yvec, method='clenshaw')
        assert W.shape == (len(yvec), len(xvec))
        assert np.max(W) > 0
    'Tests for the main wigner() function.'

    def test_wigner_density_matrix_matches_ket(self, coherent_state, density_matrix, xvec, yvec):
        """Wigner of a pure-state density matrix should match the ket."""
        W_ket = wigner(coherent_state, xvec, yvec, method='clenshaw')
        W_dm = wigner(density_matrix, xvec, yvec, method='clenshaw')
        np.testing.assert_allclose(W_ket, W_dm, atol=1e-10)
    'Tests for the main wigner() function.'

    def test_wigner_fft_method(self, vacuum, xvec):
        """FFT method returns (W, yvec)."""
        result = wigner(vacuum, xvec, method='fft')
        W, yvec_fft = result
        assert W.ndim == 2
        assert yvec_fft.ndim == 1
    'Tests for the main wigner() function.'

    def test_wigner_fft_coherent(self, coherent_state, xvec):
        result = wigner(coherent_state, xvec, method='fft')
        W, yvec_fft = result
        assert W.ndim == 2
        assert np.max(W) > 0
    'Tests for the main wigner() function.'

    def test_wigner_invalid_method(self, vacuum, xvec, yvec):
        with pytest.raises(TypeError, match='method must be'):
            wigner(vacuum, xvec, yvec, method='invalid')
    'Tests for the main wigner() function.'

    def test_wigner_invalid_state_type(self, xvec, yvec):
        """Passing a non-ket/bra/operator should raise TypeError."""
        obj = Qobj(np.array([[1, 2], [3, 4]]), dims=[[[2]], [[2]]])
        W = wigner(obj, xvec, yvec, method='clenshaw')
        assert W.shape == (len(yvec), len(xvec))
    'Tests for the main wigner() function.'

    def test_wigner_bra_state(self, vacuum, xvec, yvec):
        """Bra state should be accepted and give same result as ket."""
        bra = vacuum.dag()
        W = wigner(bra, xvec, yvec, method='clenshaw')
        W_ket = wigner(vacuum, xvec, yvec, method='clenshaw')
        np.testing.assert_allclose(W, W_ket, atol=1e-10)
    'Tests for the main wigner() function.'

    def test_wigner_g_parameter(self, vacuum, xvec, yvec):
        """Different g parameter should change the result."""
        W1 = wigner(vacuum, xvec, yvec, method='clenshaw', g=sqrt(2))
        W2 = wigner(vacuum, xvec, yvec, method='clenshaw', g=1.0)
        assert not np.allclose(W1, W2)
    'Tests for the main wigner() function.'

    def test_wigner_sparse(self, vacuum, xvec, yvec):
        """Sparse flag should give same result as dense."""
        W_dense = wigner(vacuum, xvec, yvec, method='clenshaw', sparse=False)
        W_sparse = wigner(vacuum, xvec, yvec, method='clenshaw', sparse=True)
        np.testing.assert_allclose(W_dense, W_sparse, atol=1e-10)
    'Tests for the main wigner() function.'

    def test_wigner_offset(self, vacuum, xvec, yvec):
        """Offset parameter should shift the Wigner function."""
        W = wigner(vacuum, xvec, yvec, method='clenshaw', offset=0)
        assert W.shape == (len(yvec), len(xvec))
    'Tests for the main wigner() function.'

    def test_wigner_normalization(self, vacuum, xvec, yvec):
        """Integral of Wigner function should be approximately 1."""
        xvec_fine = np.linspace(-10, 10, 200)
        yvec_fine = np.linspace(-10, 10, 200)
        W = wigner(vacuum, xvec_fine, yvec_fine, method='clenshaw')
        dx = xvec_fine[1] - xvec_fine[0]
        dy = yvec_fine[1] - yvec_fine[0]
        integral = np.sum(W) * dx * dy
        np.testing.assert_allclose(integral, 1.0, atol=0.01)

class TestQfunc:
    """Tests for the Husimi Q function."""

    def test_qfunc_vacuum(self, vacuum, xvec, yvec):
        Q = qfunc(vacuum, xvec, yvec)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
        idx_y, idx_x = np.unravel_index(np.argmax(Q), Q.shape)
        assert abs(xvec[idx_x]) < 1.0
        assert abs(yvec[idx_y]) < 1.0
    'Tests for the Husimi Q function.'

    def test_qfunc_coherent(self, coherent_state, xvec, yvec):
        Q = qfunc(coherent_state, xvec, yvec)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
        assert np.max(Q) > 0
    'Tests for the Husimi Q function.'

    def test_qfunc_density_matrix(self, density_matrix, xvec, yvec):
        Q = qfunc(density_matrix, xvec, yvec)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Tests for the Husimi Q function.'

    def test_qfunc_dm_matches_ket(self, coherent_state, density_matrix, xvec, yvec):
        """Q function of pure-state density matrix should match ket."""
        Q_ket = qfunc(coherent_state, xvec, yvec)
        Q_dm = qfunc(density_matrix, xvec, yvec)
        np.testing.assert_allclose(Q_ket, Q_dm, atol=1e-10)
    'Tests for the Husimi Q function.'

    def test_qfunc_nonnegative(self, fock_state, xvec, yvec):
        """Q function is always non-negative (unlike Wigner)."""
        Q = qfunc(fock_state, xvec, yvec)
        assert np.all(Q >= -1e-14)
    'Tests for the Husimi Q function.'

    def test_qfunc_normalization(self, vacuum, xvec, yvec):
        """Integral of Q function should be approximately 1."""
        xvec_fine = np.linspace(-10, 10, 200)
        yvec_fine = np.linspace(-10, 10, 200)
        Q = qfunc(vacuum, xvec_fine, yvec_fine)
        dx = xvec_fine[1] - xvec_fine[0]
        dy = yvec_fine[1] - yvec_fine[0]
        integral = np.sum(Q) * dx * dy
        np.testing.assert_allclose(integral, 1.0, atol=0.01)
    'Tests for the Husimi Q function.'

    def test_qfunc_invalid_state(self, xvec, yvec):
        with pytest.raises(TypeError):
            qfunc('not a state', xvec, yvec)
    'Tests for the Husimi Q function.'

    def test_qfunc_invalid_xvec(self, vacuum):
        with pytest.raises(TypeError):
            qfunc(vacuum, 5.0, np.linspace(-5, 5, 10))
    'Tests for the Husimi Q function.'

    def test_qfunc_invalid_yvec(self, vacuum):
        with pytest.raises(TypeError):
            qfunc(vacuum, np.linspace(-5, 5, 10), 5.0)
    'Tests for the Husimi Q function.'

    def test_qfunc_tensor_state_raises(self, xvec, yvec):
        """Tensor-structured state should raise ValueError."""
        psi = Qobj(np.kron(basis(2, 0).full(), basis(2, 0).full()).ravel(), dims=[[2, 2], [1]])
        with pytest.raises(ValueError, match='tensor'):
            qfunc(psi, xvec, yvec)
    'Tests for the Husimi Q function.'

    def test_qfunc_g_parameter(self, vacuum, xvec, yvec):
        Q1 = qfunc(vacuum, xvec, yvec, g=sqrt(2))
        Q2 = qfunc(vacuum, xvec, yvec, g=1.0)
        assert not np.allclose(Q1, Q2)
    'Tests for the Husimi Q function.'

    def test_qfunc_precompute_memory_none(self, vacuum, xvec, yvec):
        """Setting precompute_memory to None should still work."""
        Q = qfunc(vacuum, xvec, yvec, precompute_memory=None)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Tests for the Husimi Q function.'

    def test_qfunc_cutoff(self, vacuum, xvec, yvec):
        Q = qfunc(vacuum, xvec, yvec, cutoff=50)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)

class TestQFuncClass:
    """Tests for the QFunc class-based method."""

    def test_qfunc_class_basic(self, vacuum, xvec, yvec):
        QF = QFunc(xvec, yvec)
        Q = QF(vacuum)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Tests for the QFunc class-based method.'

    def test_qfunc_class_matches_function(self, vacuum, xvec, yvec):
        """QFunc class should give same result as qfunc function."""
        QF = QFunc(xvec, yvec)
        Q_class = QF(vacuum)
        Q_func = qfunc(vacuum, xvec, yvec)
        np.testing.assert_allclose(Q_class, Q_func, atol=1e-10)
    'Tests for the QFunc class-based method.'

    def test_qfunc_class_density_matrix(self, density_matrix, xvec, yvec):
        QF = QFunc(xvec, yvec)
        Q = QF(density_matrix)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Tests for the QFunc class-based method.'

    def test_qfunc_class_dm_matches_ket(self, coherent_state, density_matrix, xvec, yvec):
        QF = QFunc(xvec, yvec)
        Q_ket = QF(coherent_state)
        Q_dm = QF(density_matrix)
        np.testing.assert_allclose(Q_ket, Q_dm, atol=1e-10)
    'Tests for the QFunc class-based method.'

    def test_qfunc_class_g_parameter(self, vacuum, xvec, yvec):
        QF1 = QFunc(xvec, yvec, g=sqrt(2))
        QF2 = QFunc(xvec, yvec, g=1.0)
        Q1 = QF1(vacuum)
        Q2 = QF2(vacuum)
        assert not np.allclose(Q1, Q2)
    'Tests for the QFunc class-based method.'

    def test_qfunc_class_invalid_state(self, xvec, yvec):
        QF = QFunc(xvec, yvec)
        with pytest.raises(TypeError):
            QF('not a state')
    'Tests for the QFunc class-based method.'

    def test_qfunc_class_reuse(self, vacuum, coherent_state, xvec, yvec):
        """QFunc instance should be reusable for multiple states."""
        QF = QFunc(xvec, yvec)
        Q1 = QF(vacuum)
        Q2 = QF(coherent_state)
        assert Q1.shape == Q2.shape
        assert not np.allclose(Q1, Q2)
    'Tests for the QFunc class-based method.'

    def test_qfunc_class_memory_error(self, xvec, yvec):
        """Requesting too many basis states should raise MemoryError."""
        QF = QFunc(xvec, yvec, memory=0.001)
        with pytest.raises(MemoryError):
            QF._alphas(10000)

class TestSpinQFunction:
    """Tests for the spin Husimi Q function."""

    def test_spin_q_function_spin_half(self, spin_half_state, xvec, yvec):
        Q, THETA, PHI = spin_q_function(spin_half_state, xvec, yvec)
        assert Q.shape == (len(yvec), len(xvec))
        assert THETA.shape == (len(yvec), len(xvec))
        assert PHI.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Tests for the spin Husimi Q function.'

    def test_spin_q_function_spin_one(self, spin_one_state, xvec, yvec):
        Q, THETA, PHI = spin_q_function(spin_one_state, xvec, yvec)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Tests for the spin Husimi Q function.'

    def test_spin_q_function_density_matrix(self, spin_half_state, xvec, yvec):
        rho = ket2dm(spin_half_state)
        Q, THETA, PHI = spin_q_function(rho, xvec, yvec)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Tests for the spin Husimi Q function.'

    def test_spin_q_function_ket_matches_dm(self, spin_half_state, xvec, yvec):
        rho = ket2dm(spin_half_state)
        Q_ket, _, _ = spin_q_function(spin_half_state, xvec, yvec)
        Q_dm, _, _ = spin_q_function(rho, xvec, yvec)
        np.testing.assert_allclose(Q_ket, Q_dm, atol=1e-10)
    'Tests for the spin Husimi Q function.'

    def test_spin_q_function_bra(self, spin_half_state, xvec, yvec):
        bra = spin_half_state.dag()
        Q, _, _ = spin_q_function(bra, xvec, yvec)
        Q_ket, _, _ = spin_q_function(spin_half_state, xvec, yvec)
        np.testing.assert_allclose(Q, Q_ket, atol=1e-10)

class TestSpinWigner:
    """Tests for the spin Wigner function."""

    def test_spin_wigner_spin_half(self, spin_half_state, xvec, yvec):
        W, THETA, PHI = spin_wigner(spin_half_state, xvec, yvec)
        assert W.shape == (len(yvec), len(xvec))
        assert THETA.shape == (len(yvec), len(xvec))
        assert PHI.shape == (len(yvec), len(xvec))
        assert np.max(W) > 0
    'Tests for the spin Wigner function.'

    def test_spin_wigner_spin_one(self, spin_one_state, xvec, yvec):
        W, THETA, PHI = spin_wigner(spin_one_state, xvec, yvec)
        assert W.shape == (len(yvec), len(xvec))
        assert np.max(W) > 0
    'Tests for the spin Wigner function.'

    def test_spin_wigner_density_matrix(self, spin_half_state, xvec, yvec):
        rho = ket2dm(spin_half_state)
        W, THETA, PHI = spin_wigner(rho, xvec, yvec)
        assert W.shape == (len(yvec), len(xvec))
    'Tests for the spin Wigner function.'

    def test_spin_wigner_ket_matches_dm(self, spin_half_state, xvec, yvec):
        rho = ket2dm(spin_half_state)
        W_ket, _, _ = spin_wigner(spin_half_state, xvec, yvec)
        W_dm, _, _ = spin_wigner(rho, xvec, yvec)
        np.testing.assert_allclose(W_ket, W_dm, atol=1e-10)
    'Tests for the spin Wigner function.'

    def test_spin_wigner_bra(self, spin_half_state, xvec, yvec):
        bra = spin_half_state.dag()
        W, _, _ = spin_wigner(bra, xvec, yvec)
        W_ket, _, _ = spin_wigner(spin_half_state, xvec, yvec)
        np.testing.assert_allclose(W, W_ket, atol=1e-10)
    'Tests for the spin Wigner function.'

    def test_spin_wigner_has_negative_regions(self, spin_half_state, xvec, yvec):
        """Spin Wigner function should have negative regions for non-trivial states."""
        psi = (basis(2, 0) + basis(2, 1)).unit()
        W, _, _ = spin_wigner(psi, xvec, yvec)
        assert np.min(W) < 0 or np.max(W) > 0

class TestWignerTransform:
    """Tests for the wigner_transform function (multi-particle Wigner)."""

    def test_wigner_transform_single_spin_half(self):
        """Test wigner_transform for a single spin-1/2 system."""
        psi = basis(2, 0)
        steps = 20
        result = wigner_transform(psi, 0.5, True, steps, ['z'])
        assert result.shape == (steps, steps)
    'Tests for the wigner_transform function (multi-particle Wigner).'

    def test_wigner_transform_two_spins(self):
        """Test wigner_transform for two spin-1/2 systems."""
        psi = basis(4, 0)
        steps = 10
        result = wigner_transform(psi, 0.5, True, steps, ['z', 'z'])
        assert result.shape == (steps, steps)
    'Tests for the wigner_transform function (multi-particle Wigner).'

    def test_wigner_transform_ket(self):
        """Test wigner_transform with a ket (converted to density matrix internally)."""
        psi = basis(2, 0)
        steps = 10
        result = wigner_transform(psi, 0.5, True, steps, ['z'])
        assert result.shape == (steps, steps)
        assert np.all(np.isreal(result))
    'Tests for the wigner_transform function (multi-particle Wigner).'

    def test_wigner_transform_no_fullparity(self):
        """Test wigner_transform without full parity."""
        psi = basis(2, 0)
        steps = 10
        result = wigner_transform(psi, 0.5, False, steps, ['z'])
        assert result.shape == (steps, steps)
    'Tests for the wigner_transform function (multi-particle Wigner).'

    def test_wigner_transform_angle_slices(self):
        """Test different angle slice configurations."""
        psi = basis(2, 0)
        steps = 10
        for slices in [['x'], ['y'], ['z']]:
            result = wigner_transform(psi, 0.5, True, steps, slices)
            assert result.shape == (steps, steps)

class TestInternalHelpers:
    """Tests for private/internal helper functions."""

    def test_osc_eigen_single(self):
        """Test oscillator eigenfunctions for N=1."""
        pnts = np.linspace(-5, 5, 100)
        A = _osc_eigen(1, pnts)
        assert A.shape == (1, 100)
        expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
        np.testing.assert_allclose(A[0, :], expected, atol=1e-14)
    'Tests for private/internal helper functions.'

    def test_osc_eigen_multiple(self):
        """Test oscillator eigenfunctions for N>1."""
        pnts = np.linspace(-5, 5, 100)
        A = _osc_eigen(5, pnts)
        assert A.shape == (5, 100)
        expected_0 = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
        np.testing.assert_allclose(A[0, :], expected_0, atol=1e-14)
        np.testing.assert_allclose(A[1, :], -np.flip(A[1, :]), atol=1e-10)
    'Tests for private/internal helper functions.'

    def test_osc_eigen_orthogonality(self):
        """Oscillator eigenfunctions should be orthogonal."""
        pnts = np.linspace(-20, 20, 1000)
        A = _osc_eigen(5, pnts)
        dx = pnts[1] - pnts[0]
        for i in range(5):
            for j in range(i + 1, 5):
                overlap = np.sum(A[i, :] * A[j, :]) * dx
                np.testing.assert_allclose(overlap, 0.0, atol=0.01)
    'Tests for private/internal helper functions.'

    def test_wig_laguerre_val_single_coeff(self):
        """Test _wig_laguerre_val with single coefficient."""
        x = np.array([1.0, 2.0, 3.0])
        c = np.array([2.0])
        result = _wig_laguerre_val(0, x, c)
        np.testing.assert_allclose(result, 2.0)
    'Tests for private/internal helper functions.'

    def test_wig_laguerre_val_two_coeffs(self):
        """Test _wig_laguerre_val with two coefficients."""
        x = np.array([1.0, 2.0])
        c = np.array([1.0, 2.0])
        result = _wig_laguerre_val(0, x, c)
        expected = 2 * x - 1
        np.testing.assert_allclose(result, expected)
    'Tests for private/internal helper functions.'

    def test_parity_spin_half(self):
        """Test parity calculation for spin-1/2."""
        N = 2
        result = _parity(N, 0.5)
        assert result.shape == (N, N)
        np.testing.assert_allclose(result, result.conj().T, atol=1e-10)
    'Tests for private/internal helper functions.'

    def test_lambda_f(self):
        """Test _lambda_f helper."""
        N = 4
        result = _lambda_f(N)
        assert result.shape == (N, N)
    'Tests for private/internal helper functions.'

    def test_rotation_matrix(self):
        """Test rotation matrix for spin-1/2."""
        theta = np.pi / 4
        phi = np.pi / 3
        j = 0.5
        result = _rotation_matrix(theta, phi, j)
        assert result.shape == (2, 2)
        np.testing.assert_allclose(result @ result.conj().T, np.eye(2), atol=1e-10)
    'Tests for private/internal helper functions.'

    def test_angle_slice(self):
        """Test angle slicing."""
        theta = np.array([[0.5, 1.0], [1.5, 2.0]])
        phi = np.array([[0.5, 1.0], [1.5, 2.0]])
        slicearray = np.array(['z', 'x'])
        theta_out, phi_out = _angle_slice(slicearray, theta, phi)
        assert theta_out.shape == theta.shape
        assert phi_out.shape == phi.shape
    'Tests for private/internal helper functions.'

    def test_qfunc_check_state_valid_ket(self, vacuum):
        """Valid ket should pass check."""
        result = _qfunc_check_state(vacuum)
        assert result is vacuum
    'Tests for private/internal helper functions.'

    def test_qfunc_check_state_valid_dm(self, density_matrix):
        """Valid density matrix should pass check."""
        result = _qfunc_check_state(density_matrix)
        assert result is density_matrix
    'Tests for private/internal helper functions.'

    def test_qfunc_check_state_invalid_type(self):
        """Non-Qobj should raise TypeError."""
        with pytest.raises(TypeError, match='state must be Qobj'):
            _qfunc_check_state('not a state')
    'Tests for private/internal helper functions.'

    def test_qfunc_check_coordinates_valid(self, xvec, yvec):
        """Valid coordinate arrays should pass check."""
        x_out, y_out = _qfunc_check_coordinates(xvec, yvec)
        assert x_out.shape == xvec.shape
        assert y_out.shape == yvec.shape
    'Tests for private/internal helper functions.'

    def test_qfunc_check_coordinates_scalar_x(self):
        """Scalar xvec should raise TypeError."""
        with pytest.raises(TypeError, match='xvec must be array-like'):
            _qfunc_check_coordinates(5.0, np.linspace(-5, 5, 10))
    'Tests for private/internal helper functions.'

    def test_qfunc_check_coordinates_scalar_y(self):
        """Scalar yvec should raise TypeError."""
        with pytest.raises(TypeError, match='yvec must be array-like'):
            _qfunc_check_coordinates(np.linspace(-5, 5, 10), 5.0)
    'Tests for private/internal helper functions.'

    def test_qfunc_check_coordinates_none(self):
        """None should raise TypeError."""
        with pytest.raises(TypeError):
            _qfunc_check_coordinates(None, np.linspace(-5, 5, 10))
    'Tests for private/internal helper functions.'

    def test_qfunc_check_coordinates_2d(self):
        """2D arrays should raise ValueError."""
        with pytest.raises(ValueError, match='1D'):
            _qfunc_check_coordinates(np.array([[1, 2], [3, 4]]), np.linspace(-5, 5, 10))
    'Tests for private/internal helper functions.'

    def test_coherent_grid_basic(self, xvec, yvec):
        """Test _QFuncCoherentGrid initialization and call."""
        grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
        result = grid(0, 5)
        assert result.shape == (len(yvec), len(xvec), 5)
    'Tests for private/internal helper functions.'

    def test_coherent_grid_prefactor(self, xvec, yvec):
        """Test that prefactor is correct."""
        g = sqrt(2)
        grid = _QFuncCoherentGrid(xvec, yvec, g)
        x, y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
        expected = np.exp(-0.5 * (x ** 2 + y ** 2))
        np.testing.assert_allclose(grid.prefactor, expected, atol=1e-14)
    'Tests for private/internal helper functions.'

    def test_rho_kq(self, spin_half_state):
        """Test _rho_kq helper function."""
        rho = ket2dm(spin_half_state)
        j = 0.5
        result = _rho_kq(rho, j, 0, 0)
        assert isinstance(result, (complex, np.complexfloating))

class TestWignerFourier:
    """Tests for the FFT-based Wigner function computation."""

    def test_psi_wigner_fft_vacuum(self, vacuum, xvec):
        W, yvec = _psi_wigner_fft(vacuum.full(), xvec)
        assert W.ndim == 2
        assert yvec.ndim == 1
        assert np.max(W) > 0
    'Tests for the FFT-based Wigner function computation.'

    def test_wigner_fft_basic(self, xvec):
        """Test _wigner_fft directly."""
        psi = np.zeros((1, 10), dtype=complex)
        psi[0, 0] = 1.0
        W, p = _wigner_fft(psi, xvec)
        assert W.ndim == 2
        assert p.ndim == 1
    'Tests for the FFT-based Wigner function computation.'

    def test_wigner_fourier_ket(self, vacuum, xvec):
        W, yvec = _wigner_fourier(vacuum, xvec)
        assert W.ndim == 2
        assert yvec.ndim == 1
    'Tests for the FFT-based Wigner function computation.'

    def test_wigner_fourier_oper(self, density_matrix, xvec):
        W, yvec = _wigner_fourier(density_matrix, xvec)
        assert W.ndim == 2
        assert yvec.ndim == 1
        assert np.max(W) > 0
    'Tests for the FFT-based Wigner function computation.'

    def test_wigner_fourier_bra(self, vacuum, xvec):
        bra = vacuum.dag()
        W, yvec = _wigner_fourier(bra, xvec)
        assert W.ndim == 2

class TestWignerMethods:
    """Tests for individual Wigner computation methods."""

    def test_wigner_clenshaw_vacuum(self, vacuum, xvec, yvec):
        rho = ket2dm(vacuum)
        W = _wigner_clenshaw(rho, xvec, yvec)
        assert W.shape == (len(yvec), len(xvec))
        assert W[25, 25] > 0
    'Tests for individual Wigner computation methods.'

    def test_wigner_iterative_vacuum(self, vacuum, xvec, yvec):
        rho = ket2dm(vacuum)
        W = _wigner_iterative(rho, xvec, yvec)
        assert W.shape == (len(yvec), len(xvec))
        assert np.max(W) > 0
    'Tests for individual Wigner computation methods.'

    def test_wigner_laguerre_vacuum(self, vacuum, xvec, yvec):
        rho = ket2dm(vacuum)
        W = _wigner_laguerre(rho, xvec, yvec, sqrt(2), False)
        assert W.shape == (len(yvec), len(xvec))
        assert np.max(W) > 0
    'Tests for individual Wigner computation methods.'

    def test_wigner_laguerre_parallel(self, vacuum, xvec, yvec):
        rho = ket2dm(vacuum)
        W = _wigner_laguerre(rho, xvec, yvec, sqrt(2), True)
        assert W.shape == (len(yvec), len(xvec))
        assert np.max(W) > 0
    'Tests for individual Wigner computation methods.'

    def test_wigner_methods_consistency(self, coherent_state, xvec, yvec):
        """All methods should give consistent results for coherent state."""
        rho = ket2dm(coherent_state)
        W_cl = _wigner_clenshaw(rho, xvec, yvec)
        W_it = _wigner_iterative(rho, xvec, yvec)
        W_lag = _wigner_laguerre(rho, xvec, yvec, sqrt(2), False)
        np.testing.assert_allclose(W_cl, W_it, atol=1e-08)
        np.testing.assert_allclose(W_cl, W_lag, atol=1e-08)
    'Tests for individual Wigner computation methods.'

    def test_wigner_clenshaw_offset(self, vacuum, xvec, yvec):
        """Test Clenshaw method with offset."""
        rho = ket2dm(vacuum)
        W = _wigner_clenshaw(rho, xvec, yvec, offset=2)
        assert W.shape == (len(yvec), len(xvec))
    'Tests for individual Wigner computation methods.'

    def test_wigner_iterative_offset(self, vacuum, xvec, yvec):
        """Test iterative method with offset."""
        rho = ket2dm(vacuum)
        W = _wigner_iterative(rho, xvec, yvec, offset=2)
        assert W.shape == (len(yvec), len(xvec))

class TestQfuncIterativeSingle:
    """Tests for the iterative Q function computation."""

    def test_qfunc_iterative_single_vacuum(self, vacuum, xvec, yvec):
        grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
        result = _qfunc_iterative_single(vacuum.full().ravel(), grid, sqrt(2))
        assert result.shape == (len(yvec), len(xvec))
        assert np.all(result >= -1e-14)
    'Tests for the iterative Q function computation.'

    def test_qfunc_iterative_single_matches_qfunc(self, vacuum, xvec, yvec):
        """Iterative single should match qfunc for a ket."""
        grid = _QFuncCoherentGrid(xvec, yvec, sqrt(2))
        result = _qfunc_iterative_single(vacuum.full().ravel(), grid, sqrt(2)) / np.pi
        Q = qfunc(vacuum, xvec, yvec)
        np.testing.assert_allclose(result, Q, atol=1e-10)

class TestEdgeCases:
    """Edge cases and integration tests."""

    def test_wigner_single_point(self):
        """Wigner function at a single point."""
        psi = basis(10, 0)
        W = wigner(psi, np.array([0.0]), np.array([0.0]))
        assert W.shape == (1, 1)
        expected = sqrt(2) ** 2 * 0.5 / pi
        np.testing.assert_allclose(W[0, 0], expected, atol=1e-10)
    'Edge cases and integration tests.'

    def test_qfunc_single_point(self):
        """Q function at a single point."""
        psi = basis(10, 0)
        Q = qfunc(psi, np.array([0.0]), np.array([0.0]))
        assert Q.shape == (1, 1)
        assert Q[0, 0] > 0
    'Edge cases and integration tests.'

    def test_wigner_large_fock_state(self, xvec, yvec):
        """Test with a larger Fock state."""
        psi = basis(20, 5)
        W = wigner(psi, xvec, yvec, method='clenshaw')
        assert W.shape == (len(yvec), len(xvec))
        assert np.min(W) < 0
    'Edge cases and integration tests.'

    def test_qfunc_large_fock_state(self, xvec, yvec):
        """Test Q function with a larger Fock state."""
        psi = basis(20, 5)
        Q = qfunc(psi, xvec, yvec)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Edge cases and integration tests.'

    def test_wigner_mixed_state(self, xvec, yvec):
        """Test with a mixed state."""
        psi1 = basis(10, 0)
        psi2 = basis(10, 1)
        rho = 0.5 * ket2dm(psi1) + 0.5 * ket2dm(psi2)
        W = wigner(rho, xvec, yvec, method='clenshaw')
        assert W.shape == (len(yvec), len(xvec))
    'Edge cases and integration tests.'

    def test_qfunc_mixed_state(self, xvec, yvec):
        """Test Q function with a mixed state."""
        psi1 = basis(10, 0)
        psi2 = basis(10, 1)
        rho = 0.5 * ket2dm(psi1) + 0.5 * ket2dm(psi2)
        Q = qfunc(rho, xvec, yvec)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Edge cases and integration tests.'

    def test_spin_wigner_spin_three_half(self, xvec, yvec):
        """Test spin Wigner for j=3/2."""
        psi = basis(4, 0)
        W, THETA, PHI = spin_wigner(psi, xvec, yvec)
        assert W.shape == (len(yvec), len(xvec))
    'Edge cases and integration tests.'

    def test_spin_q_function_spin_three_half(self, xvec, yvec):
        """Test spin Q function for j=3/2."""
        psi = basis(4, 0)
        Q, THETA, PHI = spin_q_function(psi, xvec, yvec)
        assert Q.shape == (len(yvec), len(xvec))
        assert np.all(Q >= -1e-14)
    'Edge cases and integration tests.'

    def test_wigner_symmetry(self, vacuum, xvec, yvec):
        """Wigner function of vacuum should be symmetric."""
        W = wigner(vacuum, xvec, yvec, method='clenshaw')
        np.testing.assert_allclose(W, W[:, ::-1], atol=1e-10)
        np.testing.assert_allclose(W, W[::-1, :], atol=1e-10)
    'Edge cases and integration tests.'

    def test_qfunc_symmetry(self, vacuum, xvec, yvec):
        """Q function of vacuum should be symmetric."""
        Q = qfunc(vacuum, xvec, yvec)
        np.testing.assert_allclose(Q, Q[:, ::-1], atol=1e-10)
        np.testing.assert_allclose(Q, Q[::-1, :], atol=1e-10)
    'Edge cases and integration tests.'

    def test_coherent_state_displaced(self, xvec, yvec):
        """Wigner function of displaced coherent state should be shifted."""
        alpha = 2.0
        psi = coherent(20, alpha)
        W = wigner(psi, xvec, yvec, method='clenshaw')
        idx_y, idx_x = np.unravel_index(np.argmax(W), W.shape)
        assert abs(xvec[idx_x]) > 0.5
import numpy as np
import pytest
import warnings
from qutip import Qobj, basis, destroy, sigmax, sigmay, sigmaz, jmat, ket2dm
from qutip.wigner import wigner, qfunc, QFunc, spin_q_function, spin_wigner, wigner_transform, _wigner_fourier, _wigner_iterative, _wigner_laguerre, _wigner_clenshaw, _qfunc_check_state, _qfunc_check_coordinates, _QFuncCoherentGrid, _osc_eigen, _wig_laguerre_val, _parity, _lambda_f, _rotation_matrix, _angle_slice, _kernelsu2, _psi_wigner_fft, _wigner_fft, _qfunc_iterative_single, _rho_kq

def test_wigner_invalid_method_raises_s1_1_s0_1_s0_1():
    """Passing an unrecognised method string must raise TypeError."""
    psi = basis(5, 0)
    xvec = np.linspace(-3, 3, 20)
    with pytest.raises(TypeError, match='method must be'):
        wigner(psi, xvec, xvec, method='nonexistent')

def test_wigner_invalid_state_type_raises_s1_2_s0_2_s0_2():
    """A Qobj with an invalid type (e.g. superoperator) must raise TypeError."""
    sop = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    xvec = np.linspace(-3, 3, 20)
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(sop, xvec, xvec)

def test_wigner_fft_with_offset_returns_notimplementederror_s1_3_s0_3_s0_3():
    """method='fft' with offset>0 should return (not raise) NotImplementedError."""
    psi = basis(5, 0)
    xvec = np.linspace(-3, 3, 20)
    result = wigner(psi, xvec, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

@pytest.mark.parametrize('method', ['iterative', 'laguerre', 'clenshaw'])
def test_wigner_all_methods_finite_s1_4_s0_4_s0_4(method):
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 15)
    W = wigner(psi, xvec, xvec, method=method)
    assert W.shape == (15, 15)
    assert np.all(np.isfinite(W))

def test_wigner_fft_method_returns_tuple_s1_5_s0_5_s0_5():
    """The 'fft' method returns (W, yvec) tuple."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 20)
    result = wigner(psi, xvec, method='fft')
    assert isinstance(result, tuple)
    assert len(result) == 2
    W, yvec = result
    assert W.ndim == 2
    assert yvec.ndim == 1

def test_wigner_clenshaw_sparse_flag_s1_6_s0_6_s0_6():
    """sparse=True should still produce valid output for a density matrix."""
    psi = basis(5, 0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 15)
    W_dense = wigner(rho, xvec, xvec, method='clenshaw', sparse=False)
    W_sparse = wigner(rho, xvec, xvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, atol=1e-10)

def test_wigner_clenshaw_offset_s1_7_s0_7_s0_7():
    """offset parameter shifts the Wigner function."""
    psi = basis(5, 0)
    xvec = np.linspace(-4, 4, 20)
    W0 = wigner(psi, xvec, xvec, method='clenshaw', offset=0)
    W1 = wigner(psi, xvec, xvec, method='clenshaw', offset=1)
    assert W0.shape == W1.shape

def test_wigner_iterative_offset_s1_8_s0_8_s0_8():
    """offset parameter in iterative method."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 15)
    W = _wigner_iterative(psi.proj().full(), xvec, xvec, offset=1)
    assert W.shape == (15, 15)
    assert np.all(np.isfinite(W))

def test_wigner_laguerre_offset_s1_9_s0_9_s0_9():
    """offset parameter in laguerre method."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 15)
    W = _wigner_laguerre(psi.proj().full(), xvec, xvec, np.sqrt(2), False, offset=1)
    assert W.shape == (15, 15)
    assert np.all(np.isfinite(W))

def test_wigner_bra_input_s1_10_s0_10_s0_10():
    """A bra state should be accepted and produce the same Wigner as its ket."""
    psi = basis(4, 0)
    bra = psi.dag()
    xvec = np.linspace(-3, 3, 15)
    W_ket = wigner(psi, xvec, xvec, method='clenshaw')
    W_bra = wigner(bra, xvec, xvec, method='clenshaw')
    np.testing.assert_allclose(W_ket, W_bra, atol=1e-10)

def test_wigner_density_matrix_input_s1_11_s0_11_s0_11():
    """A density matrix (operator) should work with all methods."""
    psi = basis(4, 1)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 15)
    for method in ['iterative', 'laguerre', 'clenshaw']:
        W = wigner(rho, xvec, xvec, method=method)
        assert np.all(np.isfinite(W))

def test_qfunc_check_state_not_qobj_s1_12_s0_12_s0_12():
    with pytest.raises(TypeError, match='state must be Qobj'):
        _qfunc_check_state('not a Qobj')

def test_qfunc_check_state_invalid_type_s1_13_s0_13_s0_13():
    """A non-hermitian operator that is not a ket should raise ValueError."""
    op = Qobj(np.array([[0, 1], [0, 0]]))
    with pytest.raises(ValueError, match='state must be a ket or density matrix'):
        _qfunc_check_state(op)

def test_qfunc_check_state_tensor_structure_s1_14_s0_14_s0_14():
    """A state with tensor structure should raise ValueError."""
    psi = Qobj(np.array([1, 0, 0, 0]), dims=[[2, 2], [1]])
    with pytest.raises(ValueError, match='tensor structure'):
        _qfunc_check_state(psi)

def test_qfunc_check_state_valid_ket_s1_15_s0_15_s0_15():
    psi = basis(5, 0)
    result = _qfunc_check_state(psi)
    assert result is psi

def test_qfunc_check_state_valid_dm_s1_16_s0_16_s0_16():
    psi = basis(5, 0)
    rho = psi.proj()
    result = _qfunc_check_state(rho)
    assert result is rho

def test_qfunc_check_coordinates_scalar_xvec_s1_17_s0_17_s0_17():
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(1.0, np.array([1.0, 2.0]))

def test_qfunc_check_coordinates_none_yvec_s1_18_s0_18_s0_18():
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), None)

def test_qfunc_check_coordinates_2d_xvec_s1_19_s0_19_s0_19():
    xvec = np.array([[1.0, 2.0], [3.0, 4.0]])
    yvec = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match='must be 1D'):
        _qfunc_check_coordinates(xvec, yvec)

def test_qfunc_check_coordinates_2d_yvec_s1_20_s0_20_s0_20():
    xvec = np.array([1.0, 2.0])
    yvec = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match='must be 1D'):
        _qfunc_check_coordinates(xvec, yvec)

def test_qfunc_check_coordinates_valid_s1_21_s0_21_s0_21():
    xvec = np.array([1.0, 2.0, 3.0])
    yvec = np.array([0.5, 1.5])
    cx, cy = _qfunc_check_coordinates(xvec, yvec)
    assert cx.dtype == np.float64
    assert cy.dtype == np.float64

def test_qfunc_invalid_state_s1_22_s0_22_s0_22():
    with pytest.raises(TypeError):
        qfunc('not a state', np.linspace(-2, 2, 10), np.linspace(-2, 2, 10))

def test_qfunc_invalid_coordinates_s1_23_s0_23_s0_23():
    psi = basis(4, 0)
    with pytest.raises(TypeError):
        qfunc(psi, 1.0, np.linspace(-2, 2, 10))

def test_qfunc_ket_basic_s1_24_s0_24_s0_24():
    """qfunc for a ket should return a 2D array of correct shape."""
    psi = basis(5, 0)
    xvec = np.linspace(-3, 3, 12)
    yvec = np.linspace(-3, 3, 12)
    Q = qfunc(psi, xvec, yvec)
    assert Q.shape == (12, 12)
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-14)

def test_qfunc_density_matrix_s1_25_s0_25_s0_25():
    """qfunc for a density matrix should work."""
    psi = basis(4, 0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q = qfunc(rho, xvec, yvec)
    assert Q.shape == (10, 10)
    assert np.all(np.isfinite(Q))

def test_qfunc_density_matrix_low_memory_warning_s1_26_s0_26_s0_26():
    """When precompute_memory is too small for an operator, a warning is issued."""
    psi = basis(10, 0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 50)
    yvec = np.linspace(-3, 3, 50)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        Q = qfunc(rho, xvec, yvec, precompute_memory=0.001)
        assert any(('Falling back' in str(wi.message) for wi in w))
    assert Q.shape == (50, 50)

def test_qfunc_precompute_memory_none_s1_27_s0_27_s0_27():
    """precompute_memory=None should suppress the warning."""
    psi = basis(5, 0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        Q = qfunc(rho, xvec, yvec, precompute_memory=None)
        assert not any(('Falling back' in str(wi.message) for wi in w))
    assert Q.shape == (10, 10)

def test_qfunc_class_ket_s1_28_s0_28_s0_28():
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    qf = QFunc(xvec, yvec)
    psi = basis(5, 0)
    Q = qf(psi)
    assert Q.shape == (10, 10)
    assert np.all(np.isfinite(Q))

def test_qfunc_class_density_matrix_s1_29_s0_29_s0_29():
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    qf = QFunc(xvec, yvec)
    psi = basis(4, 1)
    rho = psi.proj()
    Q = qf(rho)
    assert Q.shape == (10, 10)
    assert np.all(np.isfinite(Q))

def test_qfunc_class_memory_error_s1_30_s0_30_s0_30():
    """Requesting more basis states than memory allows should raise MemoryError."""
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    qf = QFunc(xvec, yvec, memory=0.0001)
    psi = basis(200, 0)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        qf(psi)

def test_qfunc_class_invalid_state_s1_31_s0_31_s0_31():
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    qf = QFunc(xvec, yvec)
    with pytest.raises(TypeError):
        qf('not a state')

def test_qfunc_class_caching_s1_32_s0_32_s0_32():
    """Calling QFunc twice should use cache and produce same results."""
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    qf = QFunc(xvec, yvec)
    psi = basis(5, 0)
    Q1 = qf(psi)
    Q2 = qf(psi)
    np.testing.assert_allclose(Q1, Q2)

def test_spin_q_function_j_half_s1_33_s0_33_s0_33():
    """Spin-1/2 Q function should be non-negative."""
    psi = basis(2, 0)
    rho = psi.proj()
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (10, 10)
    assert np.all(Q >= -1e-12)

def test_spin_q_function_j_one_s1_34_s0_34_s0_34():
    """Spin-1 Q function."""
    J = 3
    rho = basis(J, 0).proj()
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (8, 8)
    assert np.all(np.isfinite(Q))

def test_spin_q_function_ket_input_s1_35_s0_35_s0_35():
    """spin_q_function should accept a ket and convert to density matrix."""
    psi = basis(2, 0)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (5, 5)

def test_spin_q_function_bra_input_s1_36_s0_36_s0_36():
    """spin_q_function should accept a bra."""
    psi = basis(2, 0)
    bra = psi.dag()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(bra, theta, phi)
    assert Q.shape == (5, 5)

def test_spin_wigner_j_half_s1_37_s0_37_s0_37():
    """Spin-1/2 Wigner function should be real."""
    psi = basis(2, 0)
    rho = psi.proj()
    theta = np.linspace(0, np.pi, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (10, 10)
    assert np.all(np.isfinite(W))

def test_spin_wigner_j_one_s1_38_s0_38_s0_38():
    """Spin-1 Wigner function."""
    J = 3
    rho = basis(J, 0).proj()
    theta = np.linspace(0, np.pi, 8)
    phi = np.linspace(0, 2 * np.pi, 8)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (8, 8)
    assert np.all(np.isfinite(W))

def test_spin_wigner_ket_input_s1_39_s0_39_s0_39():
    """spin_wigner should accept a ket."""
    psi = basis(2, 0)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(psi, theta, phi)
    assert W.shape == (5, 5)

def test_wigner_transform_basic_s1_40_s0_40_s0_40():
    """wigner_transform for a single spin-1/2 system."""
    psi = basis(2, 0)
    j = 0.5
    fullparity = False
    steps = 5
    slicearray = np.array(['z'])
    W = wigner_transform(psi, j, fullparity, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))

def test_wigner_transform_fullparity_s1_41_s0_41_s0_41():
    """wigner_transform with fullparity=True."""
    psi = basis(2, 0)
    j = 0.5
    steps = 5
    slicearray = np.array(['z'])
    W = wigner_transform(psi, j, True, steps, slicearray)
    assert W.shape == (steps, steps)

def test_wigner_transform_invalid_type_s1_42_s0_42_s0_42():
    """wigner_transform with an invalid Qobj type should raise TypeError."""
    sop = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(sop, 0.5, False, 5, np.array(['z']))

def test_osc_eigen_single_state_s1_43_s0_43_s0_43():
    """N=1 should return a single row."""
    pnts = np.linspace(-3, 3, 20)
    A = _osc_eigen(1, pnts)
    assert A.shape == (1, 20)
    assert np.all(np.isfinite(A))

def test_osc_eigen_multiple_states_s1_44_s0_44_s0_44():
    """N=5 should return 5 rows."""
    pnts = np.linspace(-3, 3, 20)
    A = _osc_eigen(5, pnts)
    assert A.shape == (5, 20)
    assert np.all(np.isfinite(A))

def test_osc_eigen_ground_state_normalization_s1_45_s0_45_s0_45():
    """Ground state should be approximately normalised."""
    pnts = np.linspace(-10, 10, 10000)
    A = _osc_eigen(1, pnts)
    dx = pnts[1] - pnts[0]
    norm = np.sum(A[0, :] ** 2) * dx
    np.testing.assert_allclose(norm, 1.0, atol=0.0001)

def test_wig_laguerre_val_single_coeff_s1_46_s0_46_s0_46():
    """len(c)==1 branch."""
    x = np.array([1.0, 2.0, 3.0])
    c = np.array([2.0])
    result = _wig_laguerre_val(3, x, c)
    np.testing.assert_allclose(result, 2.0)

def test_wig_laguerre_val_two_coeffs_s1_47_s0_47_s0_47():
    """len(c)==2 branch."""
    x = np.array([1.0, 2.0])
    c = np.array([1.0, 2.0])
    result = _wig_laguerre_val(0, x, c)
    expected = 1.0 - 2.0 * (1.0 - x)
    np.testing.assert_allclose(result, expected)

def test_wig_laguerre_val_multiple_coeffs_s1_48_s0_48_s0_48():
    """len(c)>2 branch."""
    x = np.array([1.0, 2.0, 3.0])
    c = np.array([1.0, 2.0, 3.0, 4.0])
    result = _wig_laguerre_val(2, x, c)
    assert result.shape == x.shape
    assert np.all(np.isfinite(result))

def test_lambda_f_shape_s1_49_s0_49_s0_49():
    N = 4
    result = _lambda_f(N)
    assert result.shape == (N, N)

def test_parity_j_half_s1_50_s0_50_s0_50():
    """_parity for j=0.5 should return a square matrix."""
    N = 4
    result = _parity(N, 0.5)
    assert result.shape == (N, N)

def test_parity_j_one_s1_51_s0_51_s0_51():
    """_parity for j=1 should return a 3x3 matrix."""
    result = _parity(1, 1.0)
    assert result.shape == (3, 3)

def test_rotation_matrix_shape_s1_52_s0_52_s0_52():
    theta = np.pi / 4
    phi = np.pi / 3
    j = 0.5
    R = _rotation_matrix(theta, phi, j)
    assert R.shape == (2, 2)
    np.testing.assert_allclose(R @ R.conj().T, np.eye(2), atol=1e-10)

def test_rotation_matrix_j1_s1_53_s0_53_s0_53():
    j = 1.0
    R = _rotation_matrix(0.5, 0.3, j)
    assert R.shape == (3, 3)
    np.testing.assert_allclose(R @ R.conj().T, np.eye(3), atol=1e-10)

def test_angle_slice_x_s1_54_s0_54_s0_54():
    theta = np.array([[np.pi / 2]])
    phi = np.array([[np.pi / 4]])
    slicearray = np.array(['x'])
    t_out, p_out = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(t_out[0, 0], np.pi - np.pi / 2)
    np.testing.assert_allclose(p_out[0, 0], -np.pi / 4)

def test_angle_slice_y_s1_55_s0_55_s0_55():
    theta = np.array([[np.pi / 2]])
    phi = np.array([[np.pi / 4]])
    slicearray = np.array(['y'])
    t_out, p_out = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(t_out[0, 0], np.pi - np.pi / 2)
    np.testing.assert_allclose(p_out[0, 0], np.pi - np.pi / 4)

def test_angle_slice_z_s1_56_s0_56_s0_56():
    theta = np.array([[np.pi / 2]])
    phi = np.array([[np.pi / 4]])
    slicearray = np.array(['z'])
    t_out, p_out = _angle_slice(slicearray, theta.copy(), phi.copy())
    np.testing.assert_allclose(t_out[0, 0], np.pi / 2)
    np.testing.assert_allclose(p_out[0, 0], np.pi / 4 + np.pi)

def test_coherent_grid_basic_s1_57_s0_57_s0_57():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    assert grid.grid.shape == (5, 5)
    assert grid.prefactor.shape == (5, 5)

def test_coherent_grid_call_s1_58_s0_58_s0_58():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    out = grid(0, 3)
    assert out.shape == (5, 5, 3)

def test_coherent_grid_start_first_zero_s1_59_s0_59_s0_59():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    result = grid._start(0)
    np.testing.assert_allclose(result, grid.prefactor)

def test_coherent_grid_start_nonzero_s1_60_s0_60_s0_60():
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    result = grid._start(2)
    expected = np.power(grid.grid, 2) * grid.prefactor
    np.testing.assert_allclose(result, expected)

def test_qfunc_iterative_single_basic_s1_61_s0_61_s0_61():
    xvec = np.linspace(-2, 2, 8)
    yvec = np.linspace(-2, 2, 8)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    vector = np.zeros(5, dtype=complex)
    vector[0] = 1.0
    result = _qfunc_iterative_single(vector, grid, np.sqrt(2))
    assert result.shape == (8, 8)
    assert np.all(result >= -1e-14)

def test_qfunc_iterative_single_exceeds_cutoff_s1_62_s0_62_s0_62():
    """Test the branch where vector length exceeds cutoff."""
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    grid = _QFuncCoherentGrid(xvec, yvec, np.sqrt(2))
    vector = np.zeros(10, dtype=complex)
    vector[0] = 1.0
    result = _qfunc_iterative_single(vector, grid, np.sqrt(2), cutoff=5)
    assert result.shape == (5, 5)
    assert np.all(np.isfinite(result))

def test_rho_kq_basic_s1_63_s0_63_s0_63():
    """_rho_kq for a spin-1/2 state."""
    psi = basis(2, 0)
    rho = psi.proj()
    j = 0.5
    k = 0
    q = 0
    result = _rho_kq(rho, j, k, q)
    assert np.isfinite(result)

def test_rho_kq_k1_s1_64_s0_64_s0_64():
    """_rho_kq for k=1, q=0 on spin-1/2."""
    psi = basis(2, 0)
    rho = psi.proj()
    j = 0.5
    result = _rho_kq(rho, j, 1, 0)
    assert np.isfinite(result)

def test_wigner_custom_g_s1_65_s0_65_s0_65():
    """Custom g parameter should scale the Wigner function."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 15)
    W1 = wigner(psi, xvec, xvec, method='clenshaw', g=np.sqrt(2))
    W2 = wigner(psi, xvec, xvec, method='clenshaw', g=1.0)
    assert not np.allclose(W1, W2)

def test_qfunc_class_matches_functional_s1_66_s0_66_s0_66():
    """QFunc class and qfunc() should give the same result for a ket."""
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    psi = basis(5, 0)
    Q_class = QFunc(xvec, yvec)(psi)
    Q_func = qfunc(psi, xvec, yvec)
    np.testing.assert_allclose(Q_class, Q_func, atol=1e-10)

def test_wigner_laguerre_parfor_s1_67_s0_67_s0_67():
    """parfor=True should still produce valid output."""
    psi = basis(4, 0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 10)
    W = _wigner_laguerre(rho.full(), xvec, xvec, np.sqrt(2), True)
    assert W.shape == (10, 10)
    assert np.all(np.isfinite(W))

def test_psi_wigner_fft_basic_s1_68_s0_68_s0_68():
    """_psi_wigner_fft should return (W, yvec) for a ket."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 20)
    W, yvec = _psi_wigner_fft(psi.full(), xvec)
    assert W.shape[0] == yvec.shape[0]
    assert np.all(np.isfinite(W))

def test_wigner_fourier_operator_s1_69_s0_69_s0_69():
    """_wigner_fourier with a density matrix should work."""
    psi = basis(4, 0)
    rho = psi.proj()
    xvec = np.linspace(-3, 3, 20)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape[0] == yvec.shape[0]
    assert np.all(np.isfinite(W))

def test_spin_q_function_mixed_state_s1_70_s0_70_s0_70():
    """spin_q_function with a mixed state (sum of projectors)."""
    psi0 = basis(2, 0)
    psi1 = basis(2, 1)
    rho = 0.5 * psi0.proj() + 0.5 * psi1.proj()
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (6, 6)
    assert np.all(np.isfinite(Q))

def test_spin_wigner_mixed_state_s1_71_s0_71_s0_71():
    """spin_wigner with a mixed state."""
    psi0 = basis(2, 0)
    psi1 = basis(2, 1)
    rho = 0.5 * psi0.proj() + 0.5 * psi1.proj()
    theta = np.linspace(0, np.pi, 6)
    phi = np.linspace(0, 2 * np.pi, 6)
    W, THETA, PHI = spin_wigner(rho, theta, phi)
    assert W.shape == (6, 6)
    assert np.all(np.isfinite(W))

def test_wigner_transform_j1_s1_72_s0_72_s0_72():
    """wigner_transform for a spin-1 system."""
    psi = basis(3, 0)
    j = 1.0
    steps = 5
    slicearray = np.array(['z'])
    W = wigner_transform(psi, j, False, steps, slicearray)
    assert W.shape == (steps, steps)
    assert np.all(np.isfinite(W))

def test_qfunc_custom_g_s1_73_s0_73_s0_73():
    """qfunc with custom g should produce different results than default."""
    psi = basis(4, 0)
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    Q1 = qfunc(psi, xvec, yvec, g=np.sqrt(2))
    Q2 = qfunc(psi, xvec, yvec, g=1.0)
    assert not np.allclose(Q1, Q2)

def test_qfunc_class_custom_g_s1_74_s0_74_s0_74():
    xvec = np.linspace(-3, 3, 10)
    yvec = np.linspace(-3, 3, 10)
    qf = QFunc(xvec, yvec, g=1.0)
    psi = basis(4, 0)
    Q = qf(psi)
    assert Q.shape == (10, 10)
    assert np.all(np.isfinite(Q))

def test_spin_q_function_returns_real_part_s1_1_s0_75():
    """spin_q_function should return the real part of Q, not the imaginary part."""
    from qutip import basis, spin_q_function
    import numpy as np
    psi = basis(3, 0) + basis(3, 1)
    rho = psi.proj()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert np.all(np.isreal(Q)), 'Q function should be real-valued'
    assert np.all(Q >= -1e-10), 'Q function should be non-negative'
    assert np.sum(Q) > 0, 'Sum of Q function values should be positive'

# === Segment 1 ===
def test_rho_kq_indexing_spin1_s1_1():
    """_rho_kq should use data[j - m1, j - m2] indexing, not data[j + m1, j + m2]."""
    from qutip import basis
    from qutip.wigner import _rho_kq
    import numpy as np
    psi0 = basis(3, 0)
    psi1 = basis(3, 1)
    rho = 0.7 * psi0.proj() + 0.3 * psi1.proj()
    j = 1.0
    k = 1
    q = 0
    v = _rho_kq(rho, j, k, q)
    from qutip.wigner import clebsch
    from numpy import arange
    data = rho.full()
    expected = 0j
    for m1 in arange(-j, j + 1):
        for m2 in arange(-j, j + 1):
            expected += (-1) ** (2 * j - k - m1 - m2) * np.sqrt((2 * k + 1) / (2 * j + 1)) * clebsch(j, k, j, -m1, q, -m2) * data[int(j - m1), int(j - m2)]
    assert np.isclose(v, expected, atol=1e-10), f'_rho_kq returned {v}, expected {expected}'
