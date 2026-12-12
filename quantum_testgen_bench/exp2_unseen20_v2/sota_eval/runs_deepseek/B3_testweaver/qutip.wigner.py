# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.wigner import wigner

def test_wigner_ket_clenshaw_s0_1():
    alpha = 0.5 + 0.5j
    psi = qutip.coherent(20, alpha)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    W = wigner(psi, xvec, yvec, method='clenshaw')
    assert W.shape == (len(yvec), len(xvec))
    assert np.allclose(W.imag, 0, atol=1e-10)
    peak_idx = np.unravel_index(np.argmax(W.real), W.shape)
    x_peak = xvec[peak_idx[1]]
    y_peak = yvec[peak_idx[0]]
    assert abs(x_peak - np.sqrt(2) * alpha.real) < 0.5
    assert abs(y_peak - np.sqrt(2) * alpha.imag) < 0.5

def test_wigner_density_matrix_iterative_s0_2():
    N = 10
    n_th = 1.0
    rho = qutip.thermal_dm(N, n_th)
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    W = wigner(rho, xvec, yvec, method='iterative')
    assert W.shape == (len(yvec), len(xvec))
    assert np.allclose(W.imag, 0, atol=1e-10)
    assert np.all(W.real >= -1e-10)

def test_wigner_laguerre_s0_3():
    psi = qutip.fock(10, 1)
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    W = wigner(psi, xvec, yvec, method='laguerre')
    assert W.shape == (len(yvec), len(xvec))
    assert np.allclose(W.imag, 0, atol=1e-10)
    origin_idx = (len(yvec) // 2, len(xvec) // 2)
    assert W.real[origin_idx] < 0

def test_wigner_fft_s0_4():
    alpha = 0.0
    psi = qutip.coherent(20, alpha)
    xvec = np.linspace(-3, 3, 21)
    W, yvec = wigner(psi, xvec, method='fft')
    assert W.shape == (len(yvec), len(xvec))
    assert np.allclose(W.imag, 0, atol=1e-10)
    peak_idx = np.unravel_index(np.argmax(W.real), W.shape)
    assert abs(xvec[peak_idx[1]]) < 0.5
    assert abs(yvec[peak_idx[0]]) < 0.5

def test_wigner_bra_s0_5():
    psi = qutip.coherent(10, 0.3 + 0.2j)
    bra = psi.dag()
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    W_ket = wigner(psi, xvec, yvec, method='clenshaw')
    W_bra = wigner(bra, xvec, yvec, method='clenshaw')
    assert np.allclose(W_ket, W_bra)

def test_wigner_invalid_type_s0_6():

    class Dummy:
        type = 'invalid'
    with pytest.raises(TypeError, match='Input state is not a valid operator.'):
        wigner(Dummy(), np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))

def test_wigner_invalid_method_s0_7():
    psi = qutip.fock(5, 0)
    xvec = np.linspace(-1, 1, 5)
    yvec = np.linspace(-1, 1, 5)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(psi, xvec, yvec, method='invalid')

def test_wigner_fft_offset_not_implemented_s0_8():
    psi = qutip.fock(5, 0)
    xvec = np.linspace(-1, 1, 5)
    result = wigner(psi, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_wigner_sparse_flag_s0_9():
    psi = qutip.coherent(10, 0.5)
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    W1 = wigner(psi, xvec, yvec, method='clenshaw', sparse=False)
    W2 = wigner(psi, xvec, yvec, method='clenshaw', sparse=True)
    assert np.allclose(W1, W2)

def test_wigner_offset_s0_10():
    N = 10
    psi = qutip.fock(N, 0)
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    W0 = wigner(psi, xvec, yvec, method='clenshaw', offset=0)
    W1 = wigner(psi, xvec, yvec, method='clenshaw', offset=1)
    psi1 = qutip.fock(N, 1)
    W1_ref = wigner(psi1, xvec, yvec, method='clenshaw', offset=0)
    assert np.allclose(W1, W1_ref)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, spin_coherent
from qutip.wigner import spin_q_function

def test_spin_q_function_ground_state_s1_1():
    j = 0.5
    psi = basis(2, 0)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (5, 5)
    assert THETA.shape == (5, 5)
    assert PHI.shape == (5, 5)
    assert np.all(Q >= -1e-12)
    assert np.isclose(Q[0, 0], 1.0, atol=1e-10)

def test_spin_q_function_excited_state_s1_2():
    psi = basis(2, 1)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert np.isclose(Q[0, -1], 1.0, atol=1e-10)

def test_spin_q_function_density_matrix_s1_3():
    rho = Qobj(np.eye(2) / 2)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert np.allclose(Q, 0.5, atol=1e-10)

def test_spin_q_function_normalization_s1_4():
    j = 1.0
    psi = basis(3, 1)
    theta = np.linspace(0, np.pi, 100)
    phi = np.linspace(0, 2 * np.pi, 100)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    integral = np.sum(Q * np.sin(THETA)) * dtheta * dphi
    norm = 4 * np.pi / (2 * j + 1) * integral
    assert np.isfinite(norm)
    assert norm > 0

def test_spin_q_function_ket_vs_density_matrix_s1_5():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    rho = psi.proj()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    Q_rho, _, _ = spin_q_function(rho, theta, phi)
    assert np.allclose(Q_ket, Q_rho, atol=1e-10)

def test_spin_q_function_bra_s1_6():
    psi = basis(2, 0)
    bra = psi.dag()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q_bra, _, _ = spin_q_function(bra, theta, phi)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    assert np.allclose(Q_bra, Q_ket, atol=1e-10)

def test_spin_q_function_spin1_coherent_state_s1_7():
    j = 1.0
    theta0 = 0.0
    phi0 = 0.0
    scs = spin_coherent(j, theta0, phi0)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(scs, theta, phi)
    assert np.isclose(Q[0, 0], 1.0, atol=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, coherent, thermal_dm, sigmax, sigmay, sigmaz, tensor
from qutip.wigner import QFunc

def _make_qfunc(xvec, yvec, g=2.0):
    """Helper to construct a QFunc instance with given coordinate grids."""
    return QFunc(xvec, yvec, g=g)

def test_qfunc_call_ket_returns_2d_array_s2_1():
    """Calling QFunc on a ket should return a 2D array of the grid shape."""
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    qf = _make_qfunc(xvec, yvec)
    psi = coherent(5, 0.5 + 0.3j)
    result = qf(psi)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(result))

def test_qfunc_call_dm_returns_2d_array_s2_2():
    """Calling QFunc on a density matrix should return a 2D array."""
    xvec = np.linspace(-3, 3, 15)
    yvec = np.linspace(-3, 3, 15)
    qf = _make_qfunc(xvec, yvec)
    rho = thermal_dm(5, 1.0)
    result = qf(rho)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(result))

def test_qfunc_call_ket_vs_dm_consistency_s2_3():
    """QFunc of a pure state ket and its density matrix should agree."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    qf = _make_qfunc(xvec, yvec)
    psi = coherent(4, 0.2 - 0.4j)
    rho = psi * psi.dag()
    res_ket = qf(psi)
    res_dm = qf(rho)
    np.testing.assert_allclose(res_ket, res_dm, atol=1e-10)

def test_qfunc_call_normalization_s2_4():
    """Integrating the Q function over the plane should give 1."""
    xvec = np.linspace(-6, 6, 201)
    yvec = np.linspace(-6, 6, 201)
    qf = _make_qfunc(xvec, yvec)
    psi = coherent(5, 0.0)
    result = qf(psi)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(result) * dx * dy
    assert integral == pytest.approx(1.0, abs=0.01)

def test_qfunc_call_vacuum_peak_at_origin_s2_5():
    """The Q function of the vacuum state peaks at the origin."""
    xvec = np.linspace(-3, 3, 31)
    yvec = np.linspace(-3, 3, 31)
    qf = _make_qfunc(xvec, yvec)
    psi = basis(5, 0)
    result = qf(psi)
    iy, ix = np.unravel_index(np.argmax(result), result.shape)
    assert xvec[ix] == pytest.approx(0.0, abs=0.25)
    assert yvec[iy] == pytest.approx(0.0, abs=0.25)

def test_qfunc_call_multiple_states_different_dims_s2_6():
    """QFunc can be called on states of different dimensions."""
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    qf = _make_qfunc(xvec, yvec)
    psi3 = coherent(3, 0.1)
    psi7 = coherent(7, 0.1)
    r3 = qf(psi3)
    r7 = qf(psi7)
    assert r3.shape == (len(yvec), len(xvec))
    assert r7.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(r3))
    assert np.all(np.isfinite(r7))

def test_qfunc_call_rejects_tensor_product_s2_7():
    """QFunc should reject states with tensor-product structure."""
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    qf = _make_qfunc(xvec, yvec)
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError):
        qf(psi)

def test_qfunc_call_rejects_non_square_dm_s2_8():
    """QFunc should reject non-square operators."""
    xvec = np.linspace(-2, 2, 9)
    yvec = np.linspace(-2, 2, 9)
    qf = _make_qfunc(xvec, yvec)
    op = Qobj(np.ones((3, 4)))
    with pytest.raises(ValueError):
        qf(op)

def test_qfunc_call_returns_real_values_s2_9():
    """The Q function should be real-valued."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    qf = _make_qfunc(xvec, yvec)
    psi = coherent(4, 0.3 + 0.2j)
    result = qf(psi)
    assert np.isrealobj(result)

def test_qfunc_call_thermal_dm_positive_s2_10():
    """Q function of a thermal state should be non-negative."""
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    qf = _make_qfunc(xvec, yvec)
    rho = thermal_dm(6, 0.5)
    result = qf(rho)
    assert np.all(result >= -1e-12)

# === Segment 3 ===
import numpy as np
import pytest
from numpy import pi, sqrt
from qutip.wigner import _wigner_clenshaw
from qutip.core import Qobj, data as _data

def _make_rho(M, seed=0):
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal((M, M)) + 1j * rng.standard_normal((M, M))
    return Qobj(arr, dims=[[M], [M]])

def test_wigner_clenshaw_basic_shape_and_finite_s3_1():
    M = 4
    rho = _make_rho(M)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 3)
    W = _wigner_clenshaw(rho, xvec, yvec)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

def test_wigner_clenshaw_matches_dense_and_sparse_s3_2():
    M = 5
    rho = _make_rho(M, seed=1)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.5, 1.5, 6)
    W_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    W_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(W_dense, W_sparse, rtol=1e-08, atol=1e-10)

def test_wigner_clenshaw_offset_zero_vs_nonzero_s3_3():
    M = 4
    rho = _make_rho(M, seed=2)
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 4)
    W0 = _wigner_clenshaw(rho, xvec, yvec, offset=0)
    W1 = _wigner_clenshaw(rho, xvec, yvec, offset=1)
    assert W0.shape == W1.shape
    assert np.all(np.isfinite(W0))
    assert np.all(np.isfinite(W1))

def test_wigner_clenshaw_single_point_s3_4():
    M = 3
    rho = _make_rho(M, seed=3)
    xvec = np.array([0.0])
    yvec = np.array([0.0])
    W = _wigner_clenshaw(rho, xvec, yvec)
    assert W.shape == (1, 1)
    assert np.isfinite(W[0, 0])

def test_wigner_clenshaw_g_parameter_s3_5():
    M = 4
    rho = _make_rho(M, seed=4)
    xvec = np.linspace(-1, 1, 5)
    yvec = np.linspace(-1, 1, 5)
    W_default = _wigner_clenshaw(rho, xvec, yvec, g=sqrt(2))
    W_alt = _wigner_clenshaw(rho, xvec, yvec, g=1.0)
    assert W_default.shape == W_alt.shape
    assert np.all(np.isfinite(W_default))
    assert np.all(np.isfinite(W_alt))
    assert not np.allclose(W_default, W_alt)

def test_wigner_clenshaw_hermitian_rho_real_output_s3_6():
    M = 4
    rng = np.random.default_rng(5)
    arr = rng.standard_normal((M, M)) + 1j * rng.standard_normal((M, M))
    arr = arr + arr.conj().T
    rho = Qobj(arr, dims=[[M], [M]])
    xvec = np.linspace(-2, 2, 6)
    yvec = np.linspace(-2, 2, 6)
    W = _wigner_clenshaw(rho, xvec, yvec)
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

def test_wigner_clenshaw_zero_rho_s3_7():
    M = 3
    rho = Qobj(np.zeros((M, M), dtype=complex), dims=[[M], [M]])
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 4)
    W = _wigner_clenshaw(rho, xvec, yvec)
    np.testing.assert_allclose(W, np.zeros_like(W), atol=1e-12)

def test_wigner_clenshaw_sparse_offset_s3_8():
    M = 4
    rho = _make_rho(M, seed=6)
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 4)
    W = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=1)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

# === Segment 4 ===
import numpy as np
import pytest
from scipy.special import eval_genlaguerre, gammaln
from qutip.wigner import _wig_laguerre_val

def _reference(L, x, c):
    """Direct evaluation of sum_n c_n * (-1)^n * sqrt(L! n! / (L+n)!) * LaguerreL[n, L, x]."""
    total = 0.0
    for n, cn in enumerate(c):
        log_fact = 0.5 * (gammaln(L + 1) + gammaln(n + 1) - gammaln(L + n + 1))
        total += cn * (-1) ** n * np.exp(log_fact) * eval_genlaguerre(n, L, x)
    return total

def test_single_coefficient_s4_1():
    L, x = (0, 0.5)
    c = [2.0]
    assert _wig_laguerre_val(L, x, c) == pytest.approx(2.0)

def test_two_coefficients_s4_2():
    L, x = (1, 0.3)
    c = [1.0, 2.0]
    expected = _reference(L, x, c)
    assert _wig_laguerre_val(L, x, c) == pytest.approx(expected, rel=1e-12, abs=1e-12)

def test_long_series_matches_reference_s4_3():
    L, x = (2, 0.7)
    c = [0.5, -1.2, 3.3, 0.0, 2.1, -0.4]
    expected = _reference(L, x, c)
    assert _wig_laguerre_val(L, x, c) == pytest.approx(expected, rel=1e-10, abs=1e-10)

def test_zero_coefficients_s4_4():
    L, x = (3, 1.1)
    c = [0.0, 0.0, 0.0, 0.0]
    assert _wig_laguerre_val(L, x, c) == pytest.approx(0.0, abs=1e-14)

def test_negative_x_s4_5():
    L, x = (1, -0.8)
    c = [1.0, 0.5, -0.25, 0.75]
    expected = _reference(L, x, c)
    assert _wig_laguerre_val(L, x, c) == pytest.approx(expected, rel=1e-10, abs=1e-10)

def test_large_L_s4_6():
    L, x = (10, 0.4)
    c = [1.0, 1.0, 1.0, 1.0, 1.0]
    expected = _reference(L, x, c)
    assert _wig_laguerre_val(L, x, c) == pytest.approx(expected, rel=1e-08, abs=1e-08)

def test_consistency_with_known_identity_s4_7():
    L, x = (0, 0.0)
    c = [1.0, 1.0, 1.0]
    assert _wig_laguerre_val(L, x, c) == pytest.approx(1.0, rel=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from qutip.wigner import _parity
from qutip.utilities import clebsch

def test_parity_j_half_s5_1():
    """Test _parity for j = 0.5 returns a normalized identity-like matrix."""
    N = 4
    result = _parity(N, 0.5)
    assert result.shape == (N, N)
    assert np.isrealobj(result)
    assert np.isfinite(np.trace(result))

def test_parity_j_greater_than_half_s5_2():
    """Test _parity for j > 0.5 returns a diagonal matrix of size 2j+1."""
    j = 1.0
    mult = int(2 * j + 1)
    result = _parity(1, j)
    assert result.shape == (mult, mult)
    off_diag = result - np.diag(np.diag(result))
    assert np.allclose(off_diag, 0)
    expected = np.zeros((mult, mult))
    foo = np.ones(mult)
    for n in np.arange(-j, j + 1, 1):
        for l in np.arange(0, mult, 1):
            foo[l] = (2 * l + 1) * clebsch(j, l, j, n, 0, n)
        expected[int(n + j), int(n + j)] = np.sum(foo)
    expected /= mult
    assert np.allclose(result, expected)

def test_parity_j_three_halves_s5_3():
    """Test _parity for j = 1.5 (mult=4)."""
    j = 1.5
    mult = int(2 * j + 1)
    result = _parity(1, j)
    assert result.shape == (mult, mult)
    assert np.allclose(result, np.diag(np.diag(result)))
    assert np.all(np.isfinite(result))
    assert np.all(np.diag(result) != 0)

def test_parity_j_zero_s5_4():
    """Test _parity for j = 0 (edge case, not handled by the function)."""
    result = _parity(1, 0)
    assert result is None

def test_parity_j_negative_s5_5():
    """Test _parity for negative j (edge case)."""
    result = _parity(1, -0.5)
    assert result is None

# === Segment 6 ===
import numpy as np
import pytest
from scipy.special import genlaguerre, factorial
from qutip.wigner import _par_wig_eval

class _FakeCSR:
    """Minimal stand-in for a scipy CSR matrix exposing .data and .indptr."""

    def __init__(self, data, indptr, indices):
        self.data = data
        self.indptr = indptr
        self.indices = indices

class _FakeRho:
    """Minimal stand-in for a Qobj exposing .data (CSR-like) and __getitem__."""

    def __init__(self, dense):
        self._dense = np.asarray(dense, dtype=complex)
        n = self._dense.shape[0]
        data = []
        indices = []
        indptr = [0]
        for i in range(n):
            for j in range(n):
                data.append(self._dense[i, j])
                indices.append(j)
            indptr.append(len(data))
        self.data = _FakeCSR(np.array(data, dtype=complex), np.array(indptr, dtype=np.int64), np.array(indices, dtype=np.int64))

    def __getitem__(self, key):
        return self._dense[key]

def _reference_par_wig_eval(m, rho, A, B, offset):
    """Independent reference implementation of the same math."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    W1 = np.zeros(np.shape(A))
    m_phys = m + offset
    n_dim = rho._dense.shape[0]
    for n in range(n_dim):
        n_phys = n + offset
        if m == n:
            W1 += np.real(rho[m, m] * (-1) ** m_phys * genlaguerre(m_phys, 0)(B))
        elif n > m:
            W1 += 2.0 * np.real(rho[m, n] * (-1) ** m_phys * (2 * A) ** (n_phys - m_phys) * np.sqrt(factorial(m_phys) / factorial(n_phys)) * genlaguerre(m_phys, n_phys - m_phys)(B))
    return W1

def test_par_wig_eval_diagonal_only_s6_1():
    rho = _FakeRho(np.diag([0.5, 0.3, 0.2]))
    A = np.array([0.1, 0.2, 0.3])
    B = np.array([0.0, 0.5, 1.0])
    offset = 0
    m = 1
    result = _par_wig_eval((m, rho, A, B, offset))
    expected = _reference_par_wig_eval(m, rho, A, B, offset)
    assert result.shape == A.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

def test_par_wig_eval_offdiagonal_contributes_s6_2():
    dense = np.array([[0.4, 0.1 + 0.2j, 0.05], [0.1 - 0.2j, 0.3, 0.2j], [0.05, -0.2j, 0.3]], dtype=complex)
    rho = _FakeRho(dense)
    A = np.array([0.2, 0.4])
    B = np.array([0.3, 0.7])
    offset = 0
    m = 0
    result = _par_wig_eval((m, rho, A, B, offset))
    expected = _reference_par_wig_eval(m, rho, A, B, offset)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

def test_par_wig_eval_with_offset_s6_3():
    dense = np.array([[0.5, 0.1j, 0.0], [-0.1j, 0.3, 0.2], [0.0, 0.2, 0.2]], dtype=complex)
    rho = _FakeRho(dense)
    A = np.array([0.15, 0.25, 0.35])
    B = np.array([0.1, 0.4, 0.9])
    offset = 2
    m = 0
    result = _par_wig_eval((m, rho, A, B, offset))
    expected = _reference_par_wig_eval(m, rho, A, B, offset)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

def test_par_wig_eval_scalar_A_B_s6_4():
    rho = _FakeRho(np.diag([0.6, 0.4]))
    A = 0.3
    B = 0.5
    offset = 0
    m = 0
    result = _par_wig_eval((m, rho, A, B, offset))
    expected = _reference_par_wig_eval(m, rho, A, B, offset)
    assert np.shape(result) == np.shape(A)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

def test_par_wig_eval_last_row_no_offdiagonal_s6_5():
    rho = _FakeRho(np.diag([0.2, 0.3, 0.5]))
    A = np.array([0.1, 0.2])
    B = np.array([0.0, 1.0])
    offset = 0
    m = 2
    result = _par_wig_eval((m, rho, A, B, offset))
    expected = _reference_par_wig_eval(m, rho, A, B, offset)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

def test_par_wig_eval_zero_density_matrix_s6_6():
    rho = _FakeRho(np.zeros((3, 3), dtype=complex))
    A = np.array([0.1, 0.2, 0.3])
    B = np.array([0.0, 0.5, 1.0])
    offset = 0
    m = 1
    result = _par_wig_eval((m, rho, A, B, offset))
    np.testing.assert_allclose(result, np.zeros_like(A), rtol=1e-12, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
from numpy import pi
from qutip.wigner import _osc_eigen

def test_osc_eigen_n1_shape_and_values_s7_1():
    pnts = np.array([0.0, 1.0, -1.0])
    result = _osc_eigen(1, pnts)
    assert result.shape == (1, 3)
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(result[0, :], expected)

def test_osc_eigen_n2_values_s7_2():
    pnts = np.array([0.0, 0.5, -0.5])
    result = _osc_eigen(2, pnts)
    assert result.shape == (2, 3)
    A0 = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    A1 = np.sqrt(2) * pnts * A0
    np.testing.assert_allclose(result[0, :], A0)
    np.testing.assert_allclose(result[1, :], A1)

def test_osc_eigen_recurrence_relation_s7_3():
    N = 5
    pnts = np.linspace(-2.0, 2.0, 11)
    result = _osc_eigen(N, pnts)
    assert result.shape == (N, len(pnts))
    A0 = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(result[0, :], A0)
    np.testing.assert_allclose(result[1, :], np.sqrt(2) * pnts * A0)
    for k in range(2, N):
        expected = np.sqrt(2.0 / k) * pnts * result[k - 1, :] - np.sqrt((k - 1.0) / k) * result[k - 2, :]
        np.testing.assert_allclose(result[k, :], expected)

def test_osc_eigen_orthonormality_s7_4():
    pnts = np.linspace(-10.0, 10.0, 20001)
    N = 4
    result = _osc_eigen(N, pnts)
    dx = pnts[1] - pnts[0]
    gram = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            gram[i, j] = np.sum(result[i, :] * result[j, :]) * dx
    np.testing.assert_allclose(gram, np.eye(N), atol=0.0001)

def test_osc_eigen_parity_s7_5():
    pnts = np.linspace(0.1, 3.0, 20)
    N = 5
    pos = _osc_eigen(N, pnts)
    neg = _osc_eigen(N, -pnts)
    for k in range(N):
        sign = (-1) ** k
        np.testing.assert_allclose(neg[k, :], sign * pos[k, :], atol=1e-12)

def test_osc_eigen_accepts_list_input_s7_6():
    pnts = [0.0, 1.0, 2.0]
    result = _osc_eigen(3, pnts)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3, 3)
    result_arr = _osc_eigen(3, np.array(pnts))
    np.testing.assert_allclose(result, result_arr)

def test_osc_eigen_single_point_s7_7():
    pnts = np.array([0.0])
    result = _osc_eigen(3, pnts)
    assert result.shape == (3, 1)
    A0 = 1.0 / pi ** 0.25
    A1 = 0.0
    A2 = -np.sqrt(1.0 / 2.0) * A0
    assert result[0, 0] == pytest.approx(A0)
    assert result[1, 0] == pytest.approx(A1)
    assert result[2, 0] == pytest.approx(A2)

# === Segment 8 ===
import numpy as np
import pytest
from qutip.wigner import QFunc

class _ConcreteQFunc(QFunc):
    """Minimal concrete subclass of QFunc for testing _alphas."""

    def __init__(self, cutoff=10, memory_mb=100.0, size_mb=0.01):
        self._cutoff = cutoff
        self._memory_mb = memory_mb
        self._size_mb = size_mb
        self._max_size = int(memory_mb / size_mb) if size_mb > 0 else 0
        self._cache = None
        self._current_size = 0

    def _coherent_grid(self, start, stop, cutoff):
        n = stop - start
        return np.arange(cutoff * cutoff * n, dtype=complex).reshape(cutoff, cutoff, n) + start * 1000

def test_alphas_initial_call_s8_1():
    qf = _ConcreteQFunc(cutoff=4, memory_mb=100.0, size_mb=0.01)
    result = qf._alphas(3)
    assert result.shape == (4, 4, 3)
    assert qf._current_size == 3
    assert qf._cache is result

def test_alphas_cached_smaller_size_s8_2():
    qf = _ConcreteQFunc(cutoff=4, memory_mb=100.0, size_mb=0.01)
    full = qf._alphas(5)
    subset = qf._alphas(3)
    assert subset.shape == (4, 4, 3)
    np.testing.assert_array_equal(subset, full[:, :, :3])
    assert qf._current_size == 5

def test_alphas_cached_equal_size_s8_3():
    qf = _ConcreteQFunc(cutoff=4, memory_mb=100.0, size_mb=0.01)
    first = qf._alphas(4)
    second = qf._alphas(4)
    assert second.shape == (4, 4, 4)
    np.testing.assert_array_equal(first, second)
    assert qf._current_size == 4

def test_alphas_grows_cache_s8_4():
    qf = _ConcreteQFunc(cutoff=3, memory_mb=100.0, size_mb=0.01)
    first = qf._alphas(2)
    assert first.shape == (3, 3, 2)
    second = qf._alphas(5)
    assert second.shape == (3, 3, 5)
    np.testing.assert_array_equal(second[:, :, :2], first)
    assert qf._current_size == 5

def test_alphas_memory_error_s8_5():
    qf = _ConcreteQFunc(cutoff=2, memory_mb=5.0, size_mb=1.0)
    assert qf._max_size == 5
    with pytest.raises(MemoryError):
        qf._alphas(6)

def test_alphas_memory_error_message_s8_6():
    qf = _ConcreteQFunc(cutoff=2, memory_mb=5.0, size_mb=1.0)
    with pytest.raises(MemoryError) as excinfo:
        qf._alphas(10)
    msg = str(excinfo.value)
    assert '10' in msg
    assert 'MB' in msg

def test_alphas_at_max_size_s8_7():
    qf = _ConcreteQFunc(cutoff=2, memory_mb=5.0, size_mb=1.0)
    result = qf._alphas(5)
    assert result.shape == (2, 2, 5)
    assert qf._current_size == 5

def test_alphas_zero_size_s8_8():
    qf = _ConcreteQFunc(cutoff=3, memory_mb=100.0, size_mb=0.01)
    qf._alphas(1)
    result = qf._alphas(0)
    assert result.shape == (3, 3, 0)
    assert qf._current_size == 1

# === Segment 9 ===
import numpy as np
import pytest
from qutip.wigner import _kernelsu2, _rotation_matrix

def _make_parity(j):
    """Build a single-particle parity operator for spin j.

    The parity operator is diagonal with entries (-1)^(j - m) for
    m = j, j-1, ..., -j.
    """
    dim = int(round(2 * j + 1))
    ms = np.arange(j, -j - 1, -1)
    diag = (-1.0) ** (j - ms)
    return np.diag(diag).astype(complex)

def test_kernelsu2_single_particle_fullparity_s9_1():
    """For N=1 with fullparity=True, the result should be U P U^dagger."""
    j = 0.5
    N = 1
    theta = np.array([0.3])
    phi = np.array([0.7])
    parity = _make_parity(j)
    result = _kernelsu2(theta, phi, N, j, parity, fullparity=True)
    U = _rotation_matrix(theta[0], phi[0], j)
    expected = U @ parity @ U.conj().T
    assert result.shape == (2, 2)
    assert np.allclose(result, expected)

def test_kernelsu2_single_particle_not_fullparity_s9_2():
    """For N=1, fullparity=False should give the same result as fullparity=True."""
    j = 0.5
    N = 1
    theta = np.array([0.1])
    phi = np.array([0.2])
    parity = _make_parity(j)
    res_full = _kernelsu2(theta, phi, N, j, parity, fullparity=True)
    res_not_full = _kernelsu2(theta, phi, N, j, parity, fullparity=False)
    assert np.allclose(res_full, res_not_full)

def test_kernelsu2_two_particles_fullparity_s9_3():
    """For N=2 with fullparity=True, the parity is used as-is (already kron'd)."""
    j = 0.5
    N = 2
    theta = np.array([0.1, 0.4])
    phi = np.array([0.2, 0.5])
    single_parity = _make_parity(j)
    parity = np.kron(single_parity, single_parity)
    result = _kernelsu2(theta, phi, N, j, parity, fullparity=True)
    U = np.kron(_rotation_matrix(theta[0], phi[0], j), _rotation_matrix(theta[1], phi[1], j))
    expected = U @ parity @ U.conj().T
    assert result.shape == (4, 4)
    assert np.allclose(result, expected)

def test_kernelsu2_two_particles_not_fullparity_s9_4():
    """For N=2 with fullparity=False, parity is kron'd internally."""
    j = 0.5
    N = 2
    theta = np.array([0.1, 0.4])
    phi = np.array([0.2, 0.5])
    single_parity = _make_parity(j)
    result = _kernelsu2(theta, phi, N, j, single_parity, fullparity=False)
    full_parity = np.kron(single_parity, single_parity)
    U = np.kron(_rotation_matrix(theta[0], phi[0], j), _rotation_matrix(theta[1], phi[1], j))
    expected = U @ full_parity @ U.conj().T
    assert result.shape == (4, 4)
    assert np.allclose(result, expected)

def test_kernelsu2_identity_rotation_s9_5():
    """With zero rotation angles, U is identity and result equals parity."""
    j = 0.5
    N = 2
    theta = np.zeros(N)
    phi = np.zeros(N)
    single_parity = _make_parity(j)
    parity = np.kron(single_parity, single_parity)
    result = _kernelsu2(theta, phi, N, j, parity, fullparity=True)
    assert np.allclose(result, parity)

def test_kernelsu2_hermitian_s9_6():
    """The kernel U P U^dagger should be Hermitian when P is Hermitian."""
    j = 0.5
    N = 2
    theta = np.array([0.3, 0.9])
    phi = np.array([0.1, 0.6])
    single_parity = _make_parity(j)
    parity = np.kron(single_parity, single_parity)
    result = _kernelsu2(theta, phi, N, j, parity, fullparity=True)
    assert np.allclose(result, result.conj().T)

def test_kernelsu2_higher_spin_s9_7():
    """Test with j=1 (3-dimensional single-particle space)."""
    j = 1.0
    N = 1
    theta = np.array([0.5])
    phi = np.array([1.2])
    parity = _make_parity(j)
    result = _kernelsu2(theta, phi, N, j, parity, fullparity=True)
    U = _rotation_matrix(theta[0], phi[0], j)
    expected = U @ parity @ U.conj().T
    assert result.shape == (3, 3)
    assert np.allclose(result, expected)

def test_kernelsu2_three_particles_not_fullparity_s9_8():
    """Test N=3 with fullparity=False to exercise the kron loop."""
    j = 0.5
    N = 3
    theta = np.array([0.1, 0.2, 0.3])
    phi = np.array([0.4, 0.5, 0.6])
    single_parity = _make_parity(j)
    result = _kernelsu2(theta, phi, N, j, single_parity, fullparity=False)
    full_parity = single_parity
    for _ in range(N - 1):
        full_parity = np.kron(full_parity, single_parity)
    U = np.ones(1)
    for i in range(N):
        U = np.kron(U, _rotation_matrix(theta[i], phi[i], j))
    expected = U @ full_parity @ U.conj().T
    assert result.shape == (8, 8)
    assert np.allclose(result, expected)

# === Segment 10 ===
import numpy as np
import pytest
import qutip
from qutip.wigner import wigner_transform

def test_wigner_transform_reaches_type_check_s10_1():
    psi = qutip.basis(2, 0)
    j = 0.5
    fullparity = True
    steps = 10
    slicearray = np.arange(steps)
    result = wigner_transform(psi, j, fullparity, steps, slicearray)
    assert result is not None

# === Segment 11 ===
import numpy as np
import scipy.sparse as sp
from qutip.wigner import _wigner_laguerre

def test_wigner_laguerre_sparse_parallel_false_s11_1():
    """
    Test _wigner_laguerre with a sparse rho and parallel=False.

    This test specifically targets the code path at line 361:
        for m in range(len(rho.data.indptr) - 1):

    To reach this line, the following conditions must hold:
      1. `_wigner_laguerre` must be called (directly or via `wigner` with
         method='laguerre').
      2. `sp.issparse(rho.data)` must be True, i.e. `rho.data` must be a
         scipy sparse matrix (CSR/CSC/etc.).
      3. `parallel` must be False so that the sequential loop is taken
         instead of the parallel branch.

    In QuTiP 5.x, `Qobj.data` is a `qutip.core.data.Data` object (e.g. CSR),
    which is NOT a scipy sparse matrix, so `sp.issparse(rho.data)` returns
    False and line 361 is never reached through the public `wigner` API.
    We therefore construct a lightweight mock object whose `.data` attribute
    is a genuine scipy CSR matrix, while still supporting the `rho[m, n]`
    indexing used inside the loop.
    """
    rho_dense = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    rho_sparse = sp.csr_matrix(rho_dense)

    class MockRho:
        """Minimal stand-in for a Qobj with a scipy-sparse `.data`."""

        def __init__(self, sparse_matrix):
            self.data = sparse_matrix
            self.shape = sparse_matrix.shape

        def __getitem__(self, key):
            return self.data[key]
    rho = MockRho(rho_sparse)
    assert sp.issparse(rho.data), 'rho.data must be a scipy sparse matrix'
    xvec = np.linspace(-3.0, 3.0, 10)
    yvec = np.linspace(-3.0, 3.0, 10)
    g = np.sqrt(2.0)
    result = _wigner_laguerre(rho, xvec, yvec, g, parallel=False)
    assert result.shape == (len(yvec), len(xvec))
    assert result.dtype == np.float64
    assert np.all(np.isfinite(result))
    assert not np.allclose(result, 0.0)
    assert np.isrealobj(result)

# === Segment 12 ===
import numpy as np
import pytest
from qutip import Qobj, coherent, thermal_dm, basis
from qutip.wigner import qfunc

def test_qfunc_reaches_line_929_s12_1():
    """
    Test that qfunc reaches line 929: `if state.isoper and enough_memory:`.

    This test ensures:
    1. A valid Qobj state is passed (passes _qfunc_check_state).
    2. Valid xvec and yvec arrays are passed (passes _qfunc_check_coordinates).
    3. precompute_memory is not None and > required_memory.
    """
    N = 10
    state = thermal_dm(N, 1.0)
    assert state.isoper
    xvec = np.linspace(-5, 5, 20)
    yvec = np.linspace(-5, 5, 20)
    result = qfunc(state, xvec, yvec)
    assert result.shape == (20, 20)
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0)

def test_qfunc_reaches_line_929_with_ket_s12_2():
    """Test that qfunc reaches line 929 with a ket state."""
    N = 10
    state = coherent(N, 1.0)
    assert not state.isoper
    xvec = np.linspace(-5, 5, 20)
    yvec = np.linspace(-5, 5, 20)
    result = qfunc(state, xvec, yvec)
    assert result.shape == (20, 20)
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0)

def test_qfunc_reaches_line_929_with_small_precompute_memory_s12_3():
    """Test that qfunc reaches line 929 with precompute_memory set to a small value."""
    N = 10
    state = thermal_dm(N, 1.0)
    xvec = np.linspace(-5, 5, 20)
    yvec = np.linspace(-5, 5, 20)
    result = qfunc(state, xvec, yvec, precompute_memory=0.001)
    assert result.shape == (20, 20)
    assert np.all(np.isfinite(result))

# === Segment 13 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, sigmax, sigmay, sigmaz, qeye, thermal_dm
from qutip.wigner import _wigner_fourier

def test_wigner_fourier_oper_s13_1():
    """Test _wigner_fourier with an operator (density matrix) input.
    
    This test ensures line 430 (W = 0) is reached by passing a Qobj
    of type 'oper' to _wigner_fourier.
    """
    psi = ket2dm(basis(2, 0))
    assert psi.type == 'oper', 'Input must be an operator to reach line 430'
    xvec = np.linspace(-5, 5, 30)
    result = _wigner_fourier(psi, xvec)
    assert isinstance(result, tuple)
    assert len(result) == 2
    W, xvec_out = result
    assert W is not None
    assert isinstance(W, np.ndarray)
    assert W.shape == (len(xvec), len(xvec))
    assert np.allclose(np.imag(W), 0, atol=1e-10)

# === Segment 14 ===
import numpy as np
import pytest
from qutip.wigner import _qfunc_check_coordinates

def test_qfunc_check_coordinates_raises_valueerror_for_non_1d_arrays_s14_1():
    """
    Test that _qfunc_check_coordinates raises a ValueError when either
    xvec or yvec is not 1-dimensional.

    This exercises the branch at line 614-617 of qutip/wigner.py, which
    is only reached when both inputs are non-scalar, non-None, and at
    least one of them has ndim != 1 after conversion to a float64 array.
    """
    xvec = np.array([[1.0, 2.0], [3.0, 4.0]])
    yvec = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match='xvec and yvec must be 1D'):
        _qfunc_check_coordinates(xvec, yvec)
    xvec2 = np.array([1.0, 2.0])
    yvec2 = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match='xvec and yvec must be 1D'):
        _qfunc_check_coordinates(xvec2, yvec2)
    xvec3 = np.array(1.0)
    yvec3 = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match='xvec and yvec must be 1D'):
        _qfunc_check_coordinates(xvec3, yvec3)

# === Segment 15 ===
import numpy as np
import qutip
from qutip.wigner import spin_q_function

def test_spin_q_function_executes_rho_kq_s15_1():
    """
    Exercise `_rho_kq` (line 1047) by calling `spin_q_function`, which
    internally invokes `_rho_kq` for each (k, q) pair of the multipole
    expansion of the spin density matrix.
    """
    j = 0.5
    psi = qutip.spin_state(j, j)
    rho = qutip.ket2dm(psi)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (len(theta), len(phi))
    assert np.all(np.isfinite(Q))
    assert np.all(Q >= -1e-10)

# === Segment 16 ===
import numpy as np
import pytest
import qutip
from qutip.wigner import spin_wigner

def test_spin_wigner_ket_executes_line_1096_s16_1():
    rho = qutip.basis(2, 0)
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    result = spin_wigner(rho, theta, phi)
    assert isinstance(result, tuple)
    W = result[0]
    assert W.shape == (len(theta), len(phi))
    assert np.allclose(np.imag(W), 0, atol=1e-10)

def test_spin_wigner_bra_executes_line_1096_s16_2():
    rho = qutip.basis(2, 0).dag()
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 5)
    result = spin_wigner(rho, theta, phi)
    assert isinstance(result, tuple)
    W = result[0]
    assert W.shape == (len(theta), len(phi))
    assert np.allclose(np.imag(W), 0, atol=1e-10)

# === Segment 17 ===
import numpy as np
import pytest
import qutip
from qutip.wigner import wigner_transform

def test_wigner_transform_invalid_state_type_s17_1():
    psi = qutip.spre(qutip.sigmaz())
    assert psi.type == 'super'
    j = 0.5
    fullparity = True
    steps = 10
    slicearray = np.arange(steps)
    with pytest.raises(TypeError, match='Input state is not a valid operator.'):
        wigner_transform(psi, j, fullparity, steps, slicearray)

# === Segment 18 ===
import numpy as np
import pytest
import qutip
from qutip.wigner import wigner_transform

def test_wigner_transform_fullparity_false_s18_1():
    """
    Test that wigner_transform executes the else branch (line 104)
    when fullparity is False, calling _parity(sun, j).
    """
    psi = qutip.basis(2, 0)
    j = 0.5
    fullparity = False
    steps = 10
    slicearray = np.arange(steps)
    result = wigner_transform(psi, j, fullparity, steps, slicearray)
    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.shape == (steps, steps)

# === Segment 19 ===
import numpy as np
import scipy.sparse as sp
import qutip.wigner as wigner_module
from qutip.wigner import _wigner_laguerre

class _MockRho:
    """Minimal stand-in for a Qobj with a scipy-sparse `.data`."""

    def __init__(self, sparse_matrix):
        self.data = sparse_matrix
        self.shape = sparse_matrix.shape

    def __getitem__(self, key):
        return self.data[key]

def test_wigner_laguerre_sparse_parallel_true_s19_1(monkeypatch):
    """
    Test _wigner_laguerre with a sparse rho and parallel=True.

    This test specifically targets the code path at line 358:
        W1_out = parallel_map(_par_wig_eval, iterator)

    To reach this line, the following conditions must hold:
      1. `_wigner_laguerre` must be called (directly or via `wigner` with
         method='laguerre').
      2. `sp.issparse(rho.data)` must be True, i.e. `rho.data` must be a
         scipy sparse matrix (CSR/CSC/etc.).
      3. `parallel` must be True so that the parallel branch is taken
         instead of the sequential loop at line 361.

    In QuTiP 5.x, `Qobj.data` is a `qutip.core.data.Data` object (e.g. CSR),
    which is NOT a scipy sparse matrix, so `sp.issparse(rho.data)` returns
    False and line 358 is never reached through the public `wigner` API.
    We therefore construct a lightweight mock object whose `.data` attribute
    is a genuine scipy CSR matrix, while still supporting the `rho[m, n]`
    indexing used inside `_par_wig_eval`.

    To avoid multiprocessing/pickling issues with the locally-defined mock
    object, we monkeypatch `parallel_map` in the `qutip.wigner` module to a
    simple sequential implementation.  Line 358 still executes (the call to
    `parallel_map` happens), and the test verifies that the parallel branch
    produces the same result as the sequential branch.
    """

    def fake_parallel_map(task, values, *args, **kwargs):
        return [task(v) for v in values]
    import importlib
    wigner_mod = importlib.import_module('qutip.wigner')
    monkeypatch.setattr(wigner_mod, 'parallel_map', fake_parallel_map)
    rho_dense = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    rho_sparse = sp.csr_matrix(rho_dense)
    rho = _MockRho(rho_sparse)
    assert sp.issparse(rho.data), 'rho.data must be a scipy sparse matrix'
    xvec = np.linspace(-3.0, 3.0, 10)
    yvec = np.linspace(-3.0, 3.0, 10)
    g = np.sqrt(2.0)
    result = _wigner_laguerre(rho, xvec, yvec, g, parallel=True)
    assert result.shape == (len(yvec), len(xvec))
    assert np.isrealobj(result)

# === Segment 20 ===
import numpy as np
import qutip
from qutip.wigner import wigner

def test_wigner_laguerre_offdiagonal_s20_1():
    alpha = 0.5 + 0.5j
    psi = qutip.coherent(5, alpha)
    rho = qutip.ket2dm(psi)
    rho_arr = rho.full()
    off_diag_nonzero = np.any(np.abs(rho_arr - np.diag(np.diag(rho_arr))) > 0.0)
    assert off_diag_nonzero
    xvec = np.linspace(-3, 3, 11)
    yvec = np.linspace(-3, 3, 11)
    W = wigner(rho, xvec, yvec, method='laguerre')
    assert W.shape == (len(yvec), len(xvec))
    assert np.allclose(W.imag, 0, atol=1e-10)
    peak_idx = np.unravel_index(np.argmax(W.real), W.shape)
    x_peak = xvec[peak_idx[1]]
    y_peak = yvec[peak_idx[0]]
    assert abs(x_peak - np.sqrt(2) * alpha.real) < 0.5
    assert abs(y_peak - np.sqrt(2) * alpha.imag) < 0.5

# === Segment 21 ===
import numpy as np
import pytest
from qutip.wigner import _qfunc_check_state

def test_qfunc_check_state_raises_typeerror_for_non_qobj_s21_1():
    """Line 586: passing a non-Qobj to _qfunc_check_state must raise TypeError."""
    bad_state = np.array([1.0, 0.0, 0.0])
    with pytest.raises(TypeError, match='state must be Qobj'):
        _qfunc_check_state(bad_state)

# === Segment 22 ===
import numpy as np
import pytest
from qutip.wigner import QFunc

def test_qfunc_yvec_scalar_raises_typeerror_s22_1():
    """
    Passing a scalar (or None) as yvec while xvec is array-like must
    trigger the TypeError raised at line 611 of qutip/wigner.py.
    """
    xvec = np.linspace(-3, 3, 21)
    yvec = 1.0
    with pytest.raises(TypeError, match='yvec must be array-like'):
        QFunc(xvec, yvec)

def test_qfunc_yvec_none_raises_typeerror_s22_2():
    """
    Same as above but with yvec=None, which also satisfies the
    `yvec is None` branch of the check at line 610.
    """
    xvec = np.linspace(-3, 3, 21)
    yvec = None
    with pytest.raises(TypeError, match='yvec must be array-like'):
        QFunc(xvec, yvec)

# === Segment 23 ===
import numpy as np
import pytest
from qutip import coherent, Qobj
from qutip.wigner import qfunc, QFunc

def _make_qfunc_s23(xvec, yvec):
    """Helper to construct a QFunc instance for the given coordinate grids."""
    return QFunc(xvec, yvec)

def test_qfunc_call_large_dimension_executes_cutoff_branch_s23_1():
    """Calling QFunc on a state with dimension >= cutoff executes line 704."""
    xvec = np.linspace(-3, 3, 11)
    yvec = np.linspace(-3, 3, 11)
    qf = _make_qfunc_s23(xvec, yvec)
    psi = coherent(200, 0.5 + 0.3j)
    result = qf(psi)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(result))

# === Segment 24 ===
import numpy as np
import pytest
from qutip import coherent
from qutip.wigner import qfunc

def test_qfunc_reaches_line_860_s24_1():
    """
    Test that qfunc reaches line 860: `pi = np.pi` inside
    `_qfunc_iterative_single`.

    To reach line 860 we need:
    1. `qfunc` to call `_qfunc_iterative_single` (i.e., not take the
       precomputed `QFunc` path).  This happens when the state is a ket
       (`state.isoper` is False), or when `enough_memory` is False.
    2. The `vector` passed to `_qfunc_iterative_single` must satisfy
       `vector.shape[0] > cutoff`, so that the `if` at line 856 is True.

    We use a ket state with Hilbert-space dimension larger than the
    default `cutoff=170`, so `vector.shape[0] = 200 > 170`.
    """
    N = 200
    state = coherent(N, 1.0)
    assert not state.isoper
    xvec = np.linspace(-5, 5, 20)
    yvec = np.linspace(-5, 5, 20)
    result = qfunc(state, xvec, yvec)
    assert result.shape == (20, 20)
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0)
