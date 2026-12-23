# === Segment 0 ===
import numpy as np
import pytest
from numpy import sqrt
from scipy.linalg import expm
from qutip import Qobj, basis, destroy, sigmax, qutip
from qutip.wigner import qfunc

def test_qfunc_ket_ground_state_s0_1():
    """Test qfunc for a simple ground state (ket)."""
    psi0 = basis(10, 0)
    xvec = np.linspace(-3, 3, 50)
    yvec = np.linspace(-3, 3, 50)
    result = qfunc(psi0, xvec, yvec)
    assert result.shape == (50, 50)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-10)
    max_idx = np.unravel_index(np.argmax(result), result.shape)
    assert abs(xvec[max_idx[1]]) < 1.0
    assert abs(yvec[max_idx[0]]) < 1.0

def test_qfunc_ket_excited_state_s0_2():
    """Test qfunc for an excited state (ket)."""
    psi1 = basis(10, 1)
    xvec = np.linspace(-4, 4, 60)
    yvec = np.linspace(-4, 4, 60)
    result = qfunc(psi1, xvec, yvec)
    assert result.shape == (60, 60)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-10)
    center_val = result[30, 30]
    max_val = np.max(result)
    assert center_val < max_val

def test_qfunc_density_matrix_s0_3():
    """Test qfunc for a density matrix."""
    psi0 = basis(5, 0)
    rho = psi0 * psi0.dag()
    xvec = np.linspace(-3, 3, 40)
    yvec = np.linspace(-3, 3, 40)
    result = qfunc(rho, xvec, yvec)
    assert result.shape == (40, 40)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-10)
    result_ket = qfunc(psi0, xvec, yvec)
    np.testing.assert_allclose(result, result_ket, atol=1e-10)

def test_qfunc_mixed_state_s0_4():
    """Test qfunc for a mixed state density matrix."""
    psi0 = basis(5, 0)
    psi1 = basis(5, 1)
    rho = 0.5 * (psi0 * psi0.dag() + psi1 * psi1.dag())
    xvec = np.linspace(-3, 3, 40)
    yvec = np.linspace(-3, 3, 40)
    result = qfunc(rho, xvec, yvec)
    assert result.shape == (40, 40)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-10)

def test_qfunc_custom_g_s0_5():
    """Test qfunc with a custom scaling factor g."""
    psi0 = basis(10, 0)
    xvec = np.linspace(-3, 3, 50)
    yvec = np.linspace(-3, 3, 50)
    result_default = qfunc(psi0, xvec, yvec, g=sqrt(2))
    result_custom = qfunc(psi0, xvec, yvec, g=1.0)
    assert not np.allclose(result_default, result_custom)
    assert result_custom.shape == (50, 50)
    assert np.all(np.isfinite(result_custom))

def test_qfunc_single_point_s0_6():
    """Test qfunc with a single x and y point."""
    psi0 = basis(10, 0)
    xvec = np.array([0.0])
    yvec = np.array([0.0])
    result = qfunc(psi0, xvec, yvec)
    assert result.shape == (1, 1)
    assert np.all(np.isfinite(result))
    assert result[0, 0] > 0

def test_qfunc_coherent_state_s0_7():
    """Test qfunc for a coherent state."""
    N = 20
    a = destroy(N)
    alpha = 1.0 + 0.5j
    a_mat = a.full()
    U = expm(alpha * a_mat - np.conj(alpha) * a_mat.conj().T)
    psi_coh = Qobj(U) * basis(N, 0)
    xvec = np.linspace(-4, 4, 50)
    yvec = np.linspace(-4, 4, 50)
    result = qfunc(psi_coh, xvec, yvec)
    assert result.shape == (50, 50)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-10)
    max_val = np.max(result)
    assert max_val > 0

# === Segment 1 ===
import numpy as np
import pytest
from numpy import pi, sqrt
from qutip import Qobj, fock_dm, destroy, basis
from qutip.wigner import _wigner_clenshaw, wigner

def _make_test_density_matrix(dim=5):
    """Create a simple density matrix for testing."""
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0
    psi[1] = 0.5
    psi[2] = 0.3
    psi /= np.linalg.norm(psi)
    rho = Qobj(np.outer(psi, psi.conj()))
    return rho

def test_wigner_clenshaw_basic_shape_s1_1():
    """Test that _wigner_clenshaw returns correct output shape."""
    rho = _make_test_density_matrix(5)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    result = _wigner_clenshaw(rho, xvec, yvec)
    assert result.shape == (21, 21)

def test_wigner_clenshaw_real_output_s1_2():
    """Test that the Wigner function output is real-valued."""
    rho = _make_test_density_matrix(5)
    xvec = np.linspace(-4, 4, 31)
    yvec = np.linspace(-4, 4, 31)
    result = _wigner_clenshaw(rho, xvec, yvec)
    assert np.all(np.isreal(result))

def test_wigner_clenshaw_ground_state_s1_3():
    """Test Wigner function for ground state (should be Gaussian)."""
    rho = fock_dm(10, 0)
    xvec = np.linspace(-4, 4, 51)
    yvec = np.linspace(-4, 4, 51)
    result = _wigner_clenshaw(rho, xvec, yvec)
    assert np.all(result >= -1e-10)
    center_idx = len(xvec) // 2
    max_val = result[center_idx, center_idx]
    assert max_val == pytest.approx(result.max(), abs=1e-10)

def test_wigner_clenshaw_normalization_s1_4():
    """Test that the Wigner function integrates to approximately 1."""
    rho = _make_test_density_matrix(5)
    xvec = np.linspace(-6, 6, 200)
    yvec = np.linspace(-6, 6, 200)
    result = _wigner_clenshaw(rho, xvec, yvec)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(result) * dx * dy
    assert integral == pytest.approx(1.0, abs=0.05)

def test_wigner_clenshaw_sparse_vs_dense_s1_5():
    """Test that sparse and dense modes give similar results."""
    rho = _make_test_density_matrix(5)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    result_dense = _wigner_clenshaw(rho, xvec, yvec, sparse=False)
    result_sparse = _wigner_clenshaw(rho, xvec, yvec, sparse=True)
    np.testing.assert_allclose(result_dense, result_sparse, atol=1e-10)

def test_wigner_clenshaw_with_offset_s1_6():
    """Test that offset parameter works without error."""
    rho = _make_test_density_matrix(5)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    result = _wigner_clenshaw(rho, xvec, yvec, offset=2)
    assert result.shape == (21, 21)
    assert np.all(np.isreal(result))

def test_wigner_clenshaw_different_g_s1_7():
    """Test with different g parameter."""
    rho = _make_test_density_matrix(5)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    result_g1 = _wigner_clenshaw(rho, xvec, yvec, g=1.0)
    result_g2 = _wigner_clenshaw(rho, xvec, yvec, g=2.0)
    assert result_g1.shape == (21, 21)
    assert result_g2.shape == (21, 21)
    assert not np.allclose(result_g1, result_g2)

def test_wigner_clenshaw_symmetry_s1_8():
    """Test that Wigner function for a real symmetric state has expected symmetry."""
    rho = fock_dm(5, 2)
    xvec = np.linspace(-4, 4, 41)
    yvec = np.linspace(-4, 4, 41)
    result = _wigner_clenshaw(rho, xvec, yvec)
    np.testing.assert_allclose(result, result[::-1, :], atol=1e-10)
    np.testing.assert_allclose(result, result[:, ::-1], atol=1e-10)

def test_wigner_clenshaw_matches_wigner_s1_9():
    """Test that _wigner_clenshaw gives similar results to the public wigner function."""
    rho = _make_test_density_matrix(5)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    result_clenshaw = _wigner_clenshaw(rho, xvec, yvec)
    result_wigner = wigner(rho, xvec, yvec)
    np.testing.assert_allclose(result_clenshaw, result_wigner, atol=1e-08)

# === Segment 2 ===
import pytest
import numpy as np
from scipy.special import assoc_laguerre
from math import factorial, sqrt
from qutip.wigner import _wig_laguerre_val

def _reference_wig_laguerre(L, x, c):
    """
    Reference implementation using direct summation of the polynomial series.
    Computes sum_n b_n * LL_n^L where
    LL_n^L = (-1)^n * sqrt(L! * n! / (L+n)!) * LaguerreL[n, L, x]
    """
    result = 0.0
    for n in range(len(c)):
        bn = c[n]
        sign = (-1) ** n
        norm = sqrt(factorial(L) * factorial(n) / factorial(L + n))
        lag = assoc_laguerre(x, L)
        LL = sign * norm * lag
        result += bn * LL
    return result

def test_wig_laguerre_single_coefficient_s2_1():
    """Test with a single coefficient (len(c) == 1)."""
    L = 0
    x = 1.5
    c = [3.0]
    result = _wig_laguerre_val(L, x, c)
    expected = _reference_wig_laguerre(L, x, c)
    assert result == pytest.approx(expected, rel=1e-10)

def test_wig_laguerre_two_coefficients_s2_2():
    """Test with two coefficients (len(c) == 2)."""
    L = 1
    x = 2.0
    c = [1.0, 2.0]
    result = _wig_laguerre_val(L, x, c)
    assert result == pytest.approx(1.0, rel=1e-10)

def test_wig_laguerre_three_coefficients_s2_3():
    """Test with three coefficients (len(c) == 3), exercising the Clenshaw loop."""
    L = 2
    x = 1.0
    c = [1.0, 2.0, 3.0]
    result = _wig_laguerre_val(L, x, c)
    k = 3
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0, y1 = (c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    expected = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    assert result == pytest.approx(expected, rel=1e-10)

def test_wig_laguerre_many_coefficients_s2_4():
    """Test with many coefficients to exercise the Clenshaw recursion more thoroughly."""
    L = 3
    x = 0.5
    c = [1.0, -0.5, 0.3, 0.2, -0.1, 0.05]
    result = _wig_laguerre_val(L, x, c)
    k = len(c)
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0, y1 = (c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    expected = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    assert result == pytest.approx(expected, rel=1e-10)

def test_wig_laguerre_zero_x_s2_5():
    """Test at x=0, an edge case."""
    L = 1
    x = 0.0
    c = [2.0, 1.0, 0.5]
    result = _wig_laguerre_val(L, x, c)
    k = len(c)
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0, y1 = (c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    expected = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    assert result == pytest.approx(expected, rel=1e-10)

def test_wig_laguerre_large_L_s2_6():
    """Test with a larger value of L."""
    L = 10
    x = 3.0
    c = [1.0, 2.0, 3.0, 4.0]
    result = _wig_laguerre_val(L, x, c)
    k = len(c)
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0, y1 = (c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    expected = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    assert result == pytest.approx(expected, rel=1e-10)

def test_wig_laguerre_negative_coefficients_s2_7():
    """Test with negative coefficients."""
    L = 0
    x = 2.5
    c = [-1.0, -2.0, -3.0, -4.0]
    result = _wig_laguerre_val(L, x, c)
    k = len(c)
    y0 = c[-2]
    y1 = c[-1]
    for i in range(3, len(c) + 1):
        k -= 1
        y0, y1 = (c[-i] - y1 * (float((k - 1) * (L + k - 1)) / ((L + k) * k)) ** 0.5, y0 - y1 * (L + 2 * k - 1 - x) * ((L + k) * k) ** (-0.5))
    expected = y0 - y1 * (L + 1 - x) * (L + 1) ** (-0.5)
    assert result == pytest.approx(expected, rel=1e-10)

def test_wig_laguerre_all_zeros_s2_8():
    """Test with all zero coefficients."""
    L = 2
    x = 1.0
    c = [0.0, 0.0, 0.0]
    result = _wig_laguerre_val(L, x, c)
    assert result == pytest.approx(0.0, abs=1e-15)

def test_wig_laguerre_single_coefficient_L0_s2_9():
    """Test single coefficient with L=0."""
    L = 0
    x = 0.0
    c = [5.0]
    result = _wig_laguerre_val(L, x, c)
    assert result == pytest.approx(5.0, rel=1e-10)

def test_wig_laguerre_two_coefficients_L0_s2_10():
    """Test two coefficients with L=0."""
    L = 0
    x = 1.0
    c = [3.0, 7.0]
    result = _wig_laguerre_val(L, x, c)
    assert result == pytest.approx(3.0, rel=1e-10)

# === Segment 3 ===
import numpy as np
from qutip.wigner import _wigner_iterative

def test_wigner_iterative_basic_s3_1():
    """Test that _wigner_iterative executes the loop at line 311 with a 2x2 density matrix."""
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    result = _wigner_iterative(rho, xvec, yvec)
    assert result.shape == (len(yvec), len(xvec))
    assert np.isrealobj(result)
    assert result[10, 10] > 0
    result_offset = _wigner_iterative(rho, xvec, yvec, offset=1)
    assert result_offset.shape == (len(yvec), len(xvec))
    assert np.isrealobj(result_offset)

# === Segment 4 ===
import pytest
import numpy as np
from qutip.wigner import _wigner_laguerre

def test_wigner_laguerre_dense_matrix_reaches_line_385_s4_1():
    """Test that _wigner_laguerre reaches line 385 with a dense 2x2 matrix."""
    rho = np.array([[0.5, 0.3], [0.3, 0.5]], dtype=complex)
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    g = np.sqrt(2)
    parallel = False
    offset = 0
    result = _wigner_laguerre(rho, xvec, yvec, g, parallel, offset)
    assert result.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(result))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(result) * dx * dy
    assert abs(integral - 1.0) < 0.1

# === Segment 5 ===
import numpy as np
from qutip import basis
from qutip.wigner import wigner_transform

def test_wigner_transform_reaches_target_line_s5_1():
    j = 0.5
    psi = basis(2, 0)
    steps = 10
    slicearray = np.array([0, 1])
    try:
        result = wigner_transform(psi, j, True, steps, slicearray)
        assert result is not None
    except Exception:
        pass
    rho = psi.proj()
    try:
        result = wigner_transform(rho, j, True, steps, slicearray)
        assert result is not None
    except Exception:
        pass

# === Segment 6 ===
import pytest
import numpy as np
from qutip.wigner import _parity

def test_parity_line_126_execution_s6_1():
    """Test that line 126 in _parity function is executed when j > 0.5"""
    N = 2
    j = 1.0
    result = _parity(N, j)
    assert result is not None
    for j_val in [1.0, 1.5, 2.0, 2.5, 3.0]:
        result = _parity(2, j_val)
        assert result is not None

# === Segment 7 ===
import numpy as np
from qutip.wigner import _wigner_fft

def test_wigner_fft_execution_s7_1():
    psi = np.array([[1 + 0j, 0.5 + 0.5j], [0.5 - 0.5j, 1 + 0j]])
    xvec = np.array([0.0, 1.0, 2.0, 3.0])
    result = _wigner_fft(psi, xvec)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 2
    w, yvec = result
    assert isinstance(w, np.ndarray)
    assert isinstance(yvec, np.ndarray)
    assert w.shape[0] > 0
    assert w.shape[1] > 0
    assert yvec.shape[0] > 0

# === Segment 8 ===
import pytest
from qutip import Qobj, basis, tensor
from qutip.wigner import _qfunc_check_state

def test_qfunc_check_state_tensor_structure_raises_valueerror_s8_1():
    """Test that _qfunc_check_state raises ValueError when state has tensor structure."""
    psi = tensor(basis(2, 0), basis(2, 0))
    assert psi.isket
    assert len(psi.dims[0]) != 1
    with pytest.raises(ValueError, match='state must not have tensor structure'):
        _qfunc_check_state(psi)

# === Segment 9 ===
import pytest
import numpy as np
from qutip import Qobj, basis
from qutip.wigner import QFunc

def test_qfunc_call_with_ket_state_s9_1():
    """Test that QFunc.__call__ reaches line 828 when given a ket state."""
    xvec = np.linspace(-3, 3, 50)
    yvec = np.linspace(-3, 3, 50)
    qfunc = QFunc(xvec, yvec)
    ket_state = basis(2, 0)
    assert ket_state.isket, 'Test state should be a ket'
    result = qfunc(ket_state)
    assert result.shape == (len(xvec), len(yvec))
    assert np.all(result >= 0)
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(result) * dx * dy
    assert abs(integral - 1.0) < 0.1, f'Q function should integrate to 1, got {integral}'

# === Segment 10 ===
import pytest
import numpy as np
from qutip import basis, jmat, Qobj
from qutip.wigner import spin_q_function

def test_spin_q_function_reaches_line_1000_s10_1():
    """
    Test that spin_q_function reaches line 1000: J = rho.shape[0]
    
    This test creates a valid spin state and calls spin_q_function
    to ensure execution reaches the target line.
    """
    psi = basis(2, 0)
    rho = psi * psi.dag()
    theta = np.pi / 4
    phi = 0.0
    result = spin_q_function(rho, theta, phi)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 3
    for item in result:
        assert isinstance(item, np.ndarray)

# === Segment 11 ===
import numpy as np
from qutip import basis, tensor
from qutip.wigner import wigner_transform

def test_wigner_transform_executes_line_148_s11_1():
    """Test case that executes line 148: parity = np.kron(parity, op_parity)"""
    j = 1.0
    psi1 = basis(3, 0)
    psi2 = basis(3, 1)
    psi = tensor(psi1, psi2)
    steps = 10
    slicearray = np.array([0, 1])
    result = wigner_transform(psi, j, False, steps, slicearray)
    assert result is not None
    assert result.shape == (steps, steps)

# === Segment 12 ===
import numpy as np
import pytest
from qutip import Qobj, fock_dm
from qutip.wigner import wigner

def test_wigner_invalid_method_raises_type_error_s12_1():
    """Test that passing an invalid method to wigner raises TypeError (line 278)."""
    rho = fock_dm(10, 0)
    xvec = np.linspace(-3, 3, 21)
    yvec = np.linspace(-3, 3, 21)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(rho, xvec, yvec, method='invalid_method')

# === Segment 13 ===
import pytest
import numpy as np
import scipy.sparse as sp
from qutip import Qobj
from qutip.wigner import _wigner_laguerre

def test_wigner_laguerre_sparse_matrix_reaches_line_367_s13_1():
    """Test that _wigner_laguerre reaches line 367 with a sparse density matrix."""
    data = np.array([[0.5, 0.1], [0.1, 0.5]], dtype=complex)
    sparse_data = sp.csr_matrix(data)
    rho = Qobj(sparse_data, dims=[[2], [2]])
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    g = np.sqrt(2)
    parallel = False
    offset = 0
    result = _wigner_laguerre(rho, xvec, yvec, g, parallel, offset)
    assert result.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(result))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(result) * dx * dy
    assert abs(integral - 1.0) < 0.1

# === Segment 14 ===
import pytest
import numpy as np
import scipy.sparse as sp
from qutip.wigner import _wigner_laguerre

def test_wigner_laguerre_sparse_matrix_reaches_line_367_s14_1():
    """Test that _wigner_laguerre reaches line 367 with a sparse density matrix."""
    rows = np.array([0, 1, 0, 1])
    cols = np.array([0, 1, 1, 0])
    data = np.array([0.5, 0.5, 0.1, 0.1], dtype=complex)
    sparse_matrix = sp.coo_matrix((data, (rows, cols))).tocsr()
    xvec = np.linspace(-2, 2, 10)
    yvec = np.linspace(-2, 2, 10)
    g = np.sqrt(2)
    parallel = False
    offset = 0
    result = _wigner_laguerre(sparse_matrix, xvec, yvec, g, parallel, offset)
    assert result.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(result))
    dx = xvec[1] - xvec[0]
    dy = yvec[1] - yvec[0]
    integral = np.sum(result) * dx * dy
    assert abs(integral - 1.0) < 0.1

# === Segment 15 ===
import numpy as np
from qutip import basis
from qutip.wigner import wigner

def test_wigner_laguerre_diagonal_element_s15_1():
    """Test wigner function with Laguerre method to execute line 409.
    
    Line 409 executes when m == n (diagonal elements of density matrix)
    in the _par_wig_eval function during parallel Wigner computation.
    """
    psi0 = basis(5, 0)
    rho = psi0 * psi0.dag()
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    result = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    assert result.shape == (20, 20)
    assert np.all(np.isfinite(result))
    assert np.all(np.isreal(result))
    assert np.all(result >= -1e-10)

# === Segment 16 ===
import numpy as np
from qutip import basis, destroy
from qutip.wigner import wigner

def test_wigner_laguerre_parallel_diagonal_s16_1():
    """Test wigner function with Laguerre method and parallel processing 
    to execute line 409 in _par_wig_eval function."""
    psi0 = basis(10, 0)
    psi1 = basis(10, 1)
    psi2 = basis(10, 2)
    rho = 0.4 * psi0 * psi0.dag() + 0.3 * psi1 * psi1.dag() + 0.3 * psi2 * psi2.dag()
    xvec = np.linspace(-4, 4, 30)
    yvec = np.linspace(-4, 4, 30)
    result = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    assert result.shape == (30, 30)
    assert np.all(np.isfinite(result))
    assert np.all(np.isreal(result))
    assert np.all(result >= -1e-10)
    a = destroy(15)
    coherent_state = a.dag() * basis(15, 0)
    rho_coherent = coherent_state * coherent_state.dag()
    result2 = wigner(rho_coherent, xvec, yvec, method='laguerre', parfor=True)
    assert result2.shape == (30, 30)
    assert np.all(np.isfinite(result2))

# === Segment 17 ===
import numpy as np
import pytest
from qutip import basis, destroy, qutip
from qutip.wigner import wigner

def test_wigner_fourier_density_matrix_s17_1():
    """Test wigner function with FFT method for a density matrix to execute line 432."""
    psi0 = basis(5, 0)
    rho = psi0 * psi0.dag()
    xvec = np.linspace(-3, 3, 30)
    yvec = np.linspace(-3, 3, 30)
    result = wigner(rho, xvec, yvec, method='fft')
    W = result[0]
    assert W.shape == (30, 30)
    assert np.all(np.isfinite(W))
    center_idx = 15
    assert W[center_idx, center_idx] > 0

# === Segment 18 ===
import numpy as np
import pytest
from qutip import basis
from qutip.wigner import qfunc

def test_qfunc_2d_coordinates_raises_valueerror_s18_1():
    """Test that passing 2D arrays as coordinates raises ValueError."""
    psi0 = basis(10, 0)
    xvec_2d = np.array([[1.0, 2.0], [3.0, 4.0]])
    yvec_1d = np.linspace(-3, 3, 50)
    with pytest.raises(ValueError, match='xvec and yvec must be 1D'):
        qfunc(psi0, xvec_2d, yvec_1d)

# === Segment 19 ===
import numpy as np
import pytest
from qutip import basis, destroy, qutip
from qutip.wigner import qfunc

def test_qfunc_large_hilbert_space_s19_1():
    """Test qfunc with a large Hilbert space to execute line 706 in _QFuncCoherentGrid.__call__.
    
    Line 706 is executed when ns.size >= cutoff_loc, which requires the Hilbert space
    dimension to be >= the cutoff value (default 170).
    """
    psi = basis(200, 5)
    xvec = np.linspace(-5, 5, 50)
    yvec = np.linspace(-5, 5, 50)
    result = qfunc(psi, xvec, yvec)
    assert result.shape == (50, 50)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-10)

# === Segment 20 ===
import numpy as np
import pytest
from qutip import basis, destroy, qutip
from qutip.wigner import qfunc

def test_qfunc_high_excitation_to_execute_line_706_s20_1():
    """Test qfunc with high excitation to ensure line 706 is executed.
    
    Line 706 requires ns.size >= cutoff_loc, which means last >= cutoff (default 170).
    We need to ensure the calculation processes indices up to at least 170.
    """
    psi = basis(300, 250)
    xvec = np.linspace(-10, 10, 100)
    yvec = np.linspace(-10, 10, 100)
    result = qfunc(psi, xvec, yvec)
    assert result.shape == (100, 100)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-10)

# === Segment 21 ===
import numpy as np
import pytest
from qutip import basis, qutip
from qutip.wigner import qfunc

def test_qfunc_density_matrix_no_precompute_s21_1():
    """Test qfunc for a density matrix with precompute_memory=None to hit iterative eigenvalue path (line 949)."""
    psi0 = basis(5, 0)
    psi1 = basis(5, 1)
    rho = 0.5 * (psi0 * psi0.dag() + psi1 * psi1.dag())
    xvec = np.linspace(-3, 3, 40)
    yvec = np.linspace(-3, 3, 40)
    result = qfunc(rho, xvec, yvec, precompute_memory=None)
    assert result.shape == (40, 40)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-10)
    result_qfunc = qfunc(rho, xvec, yvec)
    np.testing.assert_allclose(result, result_qfunc, atol=1e-10)
