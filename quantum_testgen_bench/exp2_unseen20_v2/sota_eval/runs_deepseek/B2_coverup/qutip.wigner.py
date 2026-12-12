# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, wigner

def test_wigner_invalid_state_type_s0_1():

    class FakeState:
        type = 'invalid'
    with pytest.raises(TypeError):
        wigner(FakeState(), np.array([0.0]))

def test_wigner_fft_with_offset_returns_notimplemented_s0_2():
    psi = basis(2, 0)
    result = wigner(psi, np.linspace(-3, 3, 5), method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_wigner_fft_method_s0_3():
    psi = basis(2, 0)
    xvec = np.linspace(-3, 3, 5)
    W, yvec = wigner(psi, xvec, method='fft')
    assert W.shape == (len(xvec), len(xvec))
    assert len(yvec) == len(xvec)

def test_wigner_ket_iterative_s0_4():
    psi = basis(2, 0)
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    W = wigner(psi, xvec, yvec, method='iterative')
    assert W.shape == (len(yvec), len(xvec))

def test_wigner_bra_iterative_s0_5():
    psi = basis(2, 0).dag()
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    W = wigner(psi, xvec, yvec, method='iterative')
    assert W.shape == (len(yvec), len(xvec))

def test_wigner_oper_laguerre_s0_6():
    rho = sigmax()
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    W = wigner(rho, xvec, yvec, method='laguerre')
    assert W.shape == (len(yvec), len(xvec))

def test_wigner_oper_laguerre_parfor_s0_7():
    rho = sigmax()
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    W = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    assert W.shape == (len(yvec), len(xvec))

def test_wigner_clenshaw_sparse_s0_8():
    rho = sigmax()
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    W = wigner(rho, xvec, yvec, method='clenshaw', sparse=True)
    assert W.shape == (len(yvec), len(xvec))

def test_wigner_invalid_method_s0_9():
    psi = basis(2, 0)
    xvec = np.linspace(-3, 3, 5)
    yvec = np.linspace(-3, 3, 5)
    with pytest.raises(TypeError):
        wigner(psi, xvec, yvec, method='not_a_method')

# === Segment 1 ===
import numpy as np
import pytest
import warnings
import qutip
from qutip.wigner import qfunc

def test_qfunc_ket_path_s1_1():
    """Cover lines 922-924, 938-944: ket input uses iterative single algorithm."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    state = qutip.basis(10, 0)
    out = qfunc(state, xvec, yvec)
    assert out.shape == (yvec.size, xvec.size)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0)

def test_qfunc_density_matrix_enough_memory_s1_2():
    """Cover lines 929-930: density matrix with enough memory uses QFunc class."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    state = qutip.rand_dm(10, seed=1)
    out = qfunc(state, xvec, yvec, precompute_memory=1024)
    assert out.shape == (yvec.size, xvec.size)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0)

def test_qfunc_density_matrix_insufficient_memory_warns_s1_3():
    """Cover lines 931-937, 947-955: density matrix with insufficient memory
    warns and falls back to the iterative eigh-based algorithm."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    state = qutip.rand_dm(10, seed=2)
    with pytest.warns(UserWarning, match='Falling back to iterative algorithm'):
        out = qfunc(state, xvec, yvec, precompute_memory=1e-09)
    assert out.shape == (yvec.size, xvec.size)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0)

def test_qfunc_density_matrix_precompute_memory_none_s1_4():
    """Cover lines 947-955 without warning: precompute_memory=None forces the
    iterative algorithm and suppresses the warning."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    state = qutip.rand_dm(10, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out = qfunc(state, xvec, yvec, precompute_memory=None)
    assert out.shape == (yvec.size, xvec.size)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0)

def test_qfunc_density_matrix_iterative_matches_qfunc_class_s1_5():
    """Verify the iterative density-matrix path (lines 947-955) agrees with the
    QFunc class-based path (lines 929-930)."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    state = qutip.rand_dm(10, seed=4)
    out_iter = qfunc(state, xvec, yvec, precompute_memory=None)
    out_class = qfunc(state, xvec, yvec, precompute_memory=1024)
    assert np.allclose(out_iter, out_class, atol=1e-08)

def test_qfunc_ket_with_cutoff_branch_s1_6():
    """Cover the cutoff branch in _qfunc_iterative_single via the ket path."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    state = qutip.basis(200, 0)
    out = qfunc(state, xvec, yvec, cutoff=170)
    assert out.shape == (yvec.size, xvec.size)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip.wigner import spin_q_function

def test_spin_q_function_ket_branch_s2_1():
    j = 1
    psi = qutip.spin_coherent(j, 0.3, 0.7)
    assert psi.isket
    theta = np.linspace(0.1, np.pi - 0.1, 5)
    phi = np.linspace(0.0, 2 * np.pi, 4)
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (len(phi), len(theta))
    assert THETA.shape == (len(phi), len(theta))
    assert PHI.shape == (len(phi), len(theta))
    assert np.isrealobj(Q)
    assert np.all(Q >= -1e-12)
    theta_f = np.linspace(0.0, np.pi, 200)
    phi_f = np.linspace(0.0, 2 * np.pi, 200)
    Q_f, THETA_f, _ = spin_q_function(psi, theta_f, phi_f)
    dtheta = theta_f[1] - theta_f[0]
    dphi = phi_f[1] - phi_f[0]
    integrand = Q_f * np.sin(THETA_f)
    norm = (2 * j + 1) / (4 * np.pi) * integrand.sum() * dtheta * dphi
    assert norm == pytest.approx(1.0, abs=0.01)

def test_spin_q_function_bra_branch_s2_2():
    j = 1
    psi = qutip.spin_coherent(j, 0.4, 1.1)
    bra = psi.dag()
    assert bra.isbra
    theta = np.linspace(0.2, np.pi - 0.2, 4)
    phi = np.linspace(0.0, 2 * np.pi, 3)
    Q_bra, THETA, PHI = spin_q_function(bra, theta, phi)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    assert np.allclose(Q_bra, Q_ket)

def test_spin_q_function_density_matrix_branch_s2_3():
    j = 1
    psi = qutip.spin_coherent(j, 0.5, 0.2)
    rho = psi.proj()
    assert not rho.isket and (not rho.isbra)
    theta = np.linspace(0.1, np.pi - 0.1, 6)
    phi = np.linspace(0.0, 2 * np.pi, 5)
    Q, THETA, PHI = spin_q_function(rho, theta, phi)
    assert Q.shape == (len(phi), len(theta))
    assert np.isrealobj(Q)
    assert np.all(Q >= -1e-12)
    Q_ket, _, _ = spin_q_function(psi, theta, phi)
    assert np.allclose(Q, Q_ket)

def test_spin_q_function_j_zero_s2_4():
    j = 0
    psi = qutip.basis(1, 0)
    theta = np.array([0.3, 1.0])
    phi = np.array([0.0, 1.5, 3.0])
    Q, THETA, PHI = spin_q_function(psi, theta, phi)
    assert Q.shape == (len(phi), len(theta))
    assert np.isrealobj(Q)
    assert np.allclose(Q, 1.0)

# === Segment 3 ===
import numpy as np
import pytest
qutip = pytest.importorskip('qutip')
from qutip.wigner import spin_wigner

def _make_ket(j):
    """Return a normalized spin-j ket Qobj (m = j state)."""
    dim = int(2 * j + 1)
    vec = np.zeros(dim, dtype=complex)
    vec[0] = 1.0
    return qutip.Qobj(vec.reshape(dim, 1), dims=[[dim], [1]])

def _make_bra(j):
    """Return a normalized spin-j bra Qobj (m = j state)."""
    dim = int(2 * j + 1)
    vec = np.zeros(dim, dtype=complex)
    vec[0] = 1.0
    return qutip.Qobj(vec.reshape(1, dim), dims=[[1], [dim]])

def _make_dm(j):
    """Return a spin-j density matrix Qobj (pure m = j state)."""
    dim = int(2 * j + 1)
    mat = np.zeros((dim, dim), dtype=complex)
    mat[0, 0] = 1.0
    return qutip.Qobj(mat, dims=[[dim], [dim]])

def test_spin_wigner_ket_branch_s3_1():
    """Exercise the rho.isket branch (line 1096-1097) and full body."""
    j = 1.0
    ket = _make_ket(j)
    assert ket.isket
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 4)
    W, THETA, PHI = spin_wigner(ket, theta, phi)
    assert W.shape == (len(phi), len(theta))
    assert THETA.shape == (len(phi), len(theta))
    assert PHI.shape == (len(phi), len(theta))
    assert np.isrealobj(W)
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    np.testing.assert_allclose(THETA, expected_theta)
    np.testing.assert_allclose(PHI, expected_phi)
    dm = _make_dm(j)
    W_dm, _, _ = spin_wigner(dm, theta, phi)
    np.testing.assert_allclose(W, W_dm)

def test_spin_wigner_bra_branch_s3_2():
    """Exercise the rho.isbra branch (line 1096-1097)."""
    j = 1.0
    bra = _make_bra(j)
    assert bra.isbra
    theta = np.linspace(0, np.pi, 3)
    phi = np.linspace(0, 2 * np.pi, 3)
    W, THETA, PHI = spin_wigner(bra, theta, phi)
    assert W.shape == (len(phi), len(theta))
    assert np.isrealobj(W)
    ket = _make_ket(j)
    W_ket, _, _ = spin_wigner(ket, theta, phi)
    np.testing.assert_allclose(W, W_ket)

def test_spin_wigner_density_matrix_branch_s3_3():
    """Exercise the branch where rho is neither ket nor bra (skip proj)."""
    j = 1.0
    dm = _make_dm(j)
    assert not dm.isket
    assert not dm.isbra
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 5)
    W, THETA, PHI = spin_wigner(dm, theta, phi)
    assert W.shape == (len(phi), len(theta))
    assert THETA.shape == (len(phi), len(theta))
    assert PHI.shape == (len(phi), len(theta))
    assert np.isrealobj(W)
    ket = _make_ket(j)
    W_ket, _, _ = spin_wigner(ket, theta, phi)
    np.testing.assert_allclose(W, W_ket)
    assert np.all(np.isfinite(W))

def test_spin_wigner_higher_spin_loop_s3_4():
    """Exercise the k/q loops (lines 1106-1108) for a larger spin."""
    j = 1.5
    dm = _make_dm(j)
    theta = np.array([0.0, np.pi / 2, np.pi])
    phi = np.array([0.0, np.pi, 2 * np.pi])
    W, THETA, PHI = spin_wigner(dm, theta, phi)
    assert W.shape == (len(phi), len(theta))
    assert np.isrealobj(W)
    assert np.all(np.isfinite(W))

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, coherent, sigmax
from qutip.wigner import QFunc

def test_qfunc_ket_branch_s4_1():
    """Line 828: QFunc.__call__ with a ket state."""
    xvec = np.linspace(-5, 5, 50)
    yvec = np.linspace(-5, 5, 50)
    qfunc = QFunc(xvec, yvec)
    state = coherent(2, 0.5)
    assert state.isket
    result = qfunc(state)
    assert result.shape == (50, 50)
    assert np.all(np.isfinite(result))
    assert np.all(result >= -1e-12)

def test_qfunc_ket_matches_density_matrix_s4_2():
    """Ket branch should agree with the density-matrix branch for a pure state."""
    xvec = np.linspace(-4, 4, 30)
    yvec = np.linspace(-4, 4, 30)
    qfunc = QFunc(xvec, yvec)
    ket = coherent(2, 0.3 + 0.2j)
    dm = ket * ket.dag()
    res_ket = qfunc(ket)
    res_dm = qfunc(dm)
    assert np.allclose(res_ket, res_dm, atol=1e-10)

def test_qfunc_ket_single_qubit_s4_3():
    """Ket branch with a simple basis ket."""
    xvec = np.linspace(-3, 3, 20)
    yvec = np.linspace(-3, 3, 20)
    qfunc = QFunc(xvec, yvec)
    state = basis(2, 0)
    assert state.isket
    result = qfunc(state)
    assert result.shape == (20, 20)
    assert np.all(np.isfinite(result))

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.wigner import _wigner_clenshaw

def _make_rho(dim):
    """Build a small random-ish density matrix Qobj of given dimension."""
    data = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        data[i, i] = 1.0 / dim
    for i in range(dim - 1):
        data[i, i + 1] = 0.1
        data[i + 1, i] = 0.1
    return qutip.Qobj(data)

def test_wigner_clenshaw_dense_offset_s5_1():
    """Cover lines 513-515 (offset != 0 initial w0) and 521-529 (dense loop
    with offset > 0)."""
    dim = 4
    rho = _make_rho(dim)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    offset = 2
    result = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=False, offset=offset)
    assert result.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(result))
    result0 = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=False, offset=0)
    assert not np.allclose(result, result0)

def test_wigner_clenshaw_sparse_offset_s5_2():
    """Cover lines 537 (L != 0 diag scaling) and 539 (offset > 0 in sparse
    loop), plus 513-515 for the sparse path."""
    dim = 5
    rho = _make_rho(dim)
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    offset = 1
    result = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=True, offset=offset)
    assert result.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(result))
    dense = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=False, offset=offset)
    assert np.allclose(result, dense, atol=1e-10)

def test_wigner_clenshaw_sparse_no_offset_s5_3():
    """Cover line 537 (L != 0 diag scaling) in the sparse branch without
    offset, ensuring the L != 0 branch executes."""
    dim = 6
    rho = _make_rho(dim)
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    result = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=True, offset=0)
    assert result.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(result))
    dense = _wigner_clenshaw(rho, xvec, yvec, g=np.sqrt(2), sparse=False, offset=0)
    assert np.allclose(result, dense, atol=1e-10)

# === Segment 6 ===
import numpy as np
import pytest
from qutip.wigner import _wigner_iterative

def test_wigner_iterative_offset_zero_full_loop_s6_1():
    rho = np.array([[0.5, 0.1, 0.05], [0.1, 0.3, 0.02], [0.05, 0.02, 0.2]], dtype=complex)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    W = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=0)
    assert W.shape == (5, 5)
    assert np.all(np.isfinite(W))
    assert np.isrealobj(W)

def test_wigner_iterative_offset_nonzero_s6_2():
    rho = np.array([[0.5, 0.1, 0.05], [0.1, 0.3, 0.02], [0.05, 0.02, 0.2]], dtype=complex)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    W = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=1)
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))
    assert np.isrealobj(W)

def test_wigner_iterative_offset_zero_single_element_s6_3():
    rho = np.array([[1.0]], dtype=complex)
    xvec = np.linspace(-1.0, 1.0, 3)
    yvec = np.linspace(-1.0, 1.0, 3)
    W = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=0)
    assert W.shape == (3, 3)
    assert np.all(np.isfinite(W))
    assert np.isrealobj(W)

def test_wigner_iterative_offset_nonzero_single_element_s6_4():
    rho = np.array([[1.0]], dtype=complex)
    xvec = np.linspace(-1.0, 1.0, 3)
    yvec = np.linspace(-1.0, 1.0, 3)
    W = _wigner_iterative(rho, xvec, yvec, g=np.sqrt(2), offset=1)
    assert W.shape == (3, 3)
    assert np.all(np.isfinite(W))
    assert np.isrealobj(W)

# === Segment 7 ===
import importlib
import sys
import numpy as np
import pytest
wigner_module = importlib.import_module('qutip.wigner')
_QFuncCoherentGrid = wigner_module._QFuncCoherentGrid

def _make_grid_obj(xvec, yvec, grid, prefactor):
    obj = _QFuncCoherentGrid.__new__(_QFuncCoherentGrid)
    obj.xvec = np.asarray(xvec)
    obj.yvec = np.asarray(yvec)
    obj.grid = grid
    obj.prefactor = prefactor
    obj._start = lambda n: np.full(grid.shape, 1.0 + 0j, dtype=np.complex128)
    return obj

def test_qfunc_coherent_grid_cutoff_branch_s7_1():
    """Exercise the branch where ns.size >= cutoff_loc (lines 703-706)."""
    xvec = np.linspace(-1.0, 1.0, 3)
    yvec = np.linspace(-1.0, 1.0, 2)
    grid = np.empty((yvec.size, xvec.size), dtype=np.complex128)
    grid.real = np.linspace(-0.5, 0.5, yvec.size * xvec.size).reshape(yvec.size, xvec.size)
    grid.imag = np.linspace(0.5, -0.5, yvec.size * xvec.size).reshape(yvec.size, xvec.size)
    prefactor = np.ones((yvec.size, xvec.size), dtype=np.complex128)
    obj = _make_grid_obj(xvec, yvec, grid, prefactor)
    out = obj(0, 5, cutoff=2)
    assert out.shape == (yvec.size, xvec.size, 5)
    assert np.all(np.isfinite(out))
    ns = np.arange(0, 5).reshape(1, 1, -1)
    cutoff_loc = 2
    e_sqrt = np.e ** 0.5
    start = max(cutoff_loc, 0)
    idx = ns[:, :, start:]
    expected_tail = (grid[:, :, None] * e_sqrt * idx ** (-0.5)) ** idx * ((2 * idx + 1.0 / 3.0) * np.pi) ** (-0.25) * prefactor[:, :, None]
    np.testing.assert_allclose(out[:, :, start:], expected_tail)

def test_qfunc_coherent_grid_negative_cutoff_loc_s7_2():
    """Exercise the branch where cutoff_loc < 0 (skip line 693 block)."""
    xvec = np.linspace(-1.0, 1.0, 2)
    yvec = np.linspace(-1.0, 1.0, 2)
    grid = np.ones((yvec.size, xvec.size), dtype=np.complex128) * 0.5
    prefactor = np.ones((yvec.size, xvec.size), dtype=np.complex128)
    obj = _make_grid_obj(xvec, yvec, grid, prefactor)
    out = obj(5, 8, cutoff=2)
    assert out.shape == (yvec.size, xvec.size, 3)
    assert np.all(np.isfinite(out))
    ns = np.arange(5, 8).reshape(1, 1, -1)
    cutoff_loc = -3
    e_sqrt = np.e ** 0.5
    start = max(cutoff_loc, 0)
    idx = ns[:, :, start:]
    expected = (grid[:, :, None] * e_sqrt * idx ** (-0.5)) ** idx * ((2 * idx + 1.0 / 3.0) * np.pi) ** (-0.25) * prefactor[:, :, None]
    np.testing.assert_allclose(out, expected)

# === Segment 8 ===
import numpy as np
import pytest
from qutip.wigner import _parity, _lambda_f

def test_parity_j_half_s8_1():
    """Exercise the j == 0.5 branch (lines 116-118)."""
    N = 4
    result = _parity(N, 0.5)
    expected = (np.identity(N) - np.sqrt((N - 1) * N * (N + 1) / 2) * _lambda_f(N)) / N
    assert result.shape == (N, N)
    np.testing.assert_allclose(result, expected)

def test_parity_j_greater_than_half_s8_2():
    """Exercise the j > 0.5 branch (lines 119-127)."""
    N = 4
    j = 1.0
    result = _parity(N, j)
    mult = np.int32(2 * j + 1)
    assert result.shape == (mult, mult)
    expected = np.zeros((mult, mult))
    foo = np.ones(mult)
    for n in np.arange(-j, j + 1, 1):
        for l in np.arange(0, mult, 1):
            foo[l] = (2 * l + 1) * _clebsch(j, l, j, n, 0, n)
        expected[np.int32(n + j), np.int32(n + j)] = np.sum(foo)
    expected = expected / mult
    np.testing.assert_allclose(result, expected)

def test_parity_j_greater_than_half_offdiagonal_zero_s8_3():
    """The j > 0.5 branch produces a diagonal matrix."""
    result = _parity(4, 1.5)
    off_diag = result - np.diag(np.diag(result))
    np.testing.assert_allclose(off_diag, np.zeros_like(result))

def _clebsch(j1, j2, j3, m1, m2, m3):
    """Local reference implementation of the Clebsch-Gordan coefficient
    used by _parity, to avoid depending on qutip internals in the test."""
    from qutip.utilities import clebsch
    return clebsch(j1, j2, j3, m1, m2, m3)

# === Segment 9 ===
import numpy as np
import pytest
from qutip import Qobj, basis, coherent, sigmax, destroy, qeye
from qutip.wigner import _wigner_fourier

def test_wigner_fourier_bra_s9_1():
    ket = basis(2, 0)
    bra = ket.dag()
    assert bra.type == 'bra'
    W_bra, yvec_bra = _wigner_fourier(bra, np.linspace(-3, 3, 20))
    W_ket, yvec_ket = _wigner_fourier(ket, np.linspace(-3, 3, 20))
    assert np.allclose(W_bra, W_ket)
    assert np.allclose(yvec_bra, yvec_ket)

def test_wigner_fourier_ket_s9_2():
    ket = basis(2, 0)
    assert ket.type == 'ket'
    W, yvec = _wigner_fourier(ket, np.linspace(-3, 3, 20))
    assert W.shape == (20, 20)
    assert yvec.shape == (20,)

def test_wigner_fourier_oper_s9_3():
    oper = sigmax()
    assert oper.type == 'oper'
    xvec = np.linspace(-3, 3, 20)
    W, yvec = _wigner_fourier(oper, xvec)
    assert W.shape == (20, 20)
    assert yvec.shape == (20,)
    assert np.allclose(W.imag, 0, atol=1e-10)
    eig_vals, eig_vecs = np.linalg.eigh(oper.full())
    W_expected = 0
    for ii in range(oper.shape[0]):
        W1, _ = _wigner_fourier(Qobj(np.reshape(eig_vecs[:, ii], (oper.shape[0], 1))), xvec)
        W_expected = W_expected + eig_vals[ii] * W1
    assert np.allclose(W, W_expected)

def test_wigner_fourier_oper_mixed_s9_4():
    rho = 0.5 * qeye(2) + 0.5 * basis(2, 0).proj()
    assert rho.type == 'oper'
    xvec = np.linspace(-3, 3, 20)
    W, yvec = _wigner_fourier(rho, xvec)
    assert W.shape == (20, 20)
    assert yvec.shape == (20,)
    assert np.allclose(W.imag, 0, atol=1e-10)

# === Segment 10 ===
import numpy as np
import pytest
import qutip
from qutip.wigner import wigner, _wig_laguerre_val

def test_wig_laguerre_val_single_coefficient_s10_1():
    """Exercise the len(c) == 1 branch (lines 564-565) directly."""
    L = 2
    x = 0.5
    c = np.array([3.0])
    result = _wig_laguerre_val(L, x, c)
    expected = c[0] - 0 * (L + 1 - x) * (L + 1) ** (-0.5)
    assert result == pytest.approx(expected)
    assert result == pytest.approx(3.0)

def test_wig_laguerre_val_two_coefficients_s10_2():
    """Exercise the len(c) == 2 branch for completeness."""
    L = 1
    x = 0.3
    c = np.array([2.0, 4.0])
    result = _wig_laguerre_val(L, x, c)
    expected = c[0] - c[1] * (L + 1 - x) * (L + 1) ** (-0.5)
    assert result == pytest.approx(expected)

def test_wig_laguerre_val_many_coefficients_s10_3():
    """Exercise the general recursion branch."""
    L = 0
    x = 0.7
    c = np.array([1.0, 2.0, 3.0, 4.0])
    result = _wig_laguerre_val(L, x, c)
    assert np.isfinite(result)

def test_wigner_single_fock_state_covers_single_coefficient_s10_4():
    """Drive the real nested helper through wigner() with len(c)==1."""
    rho = qutip.ket2dm(qutip.basis(2, 0))
    xvec = np.linspace(-1, 1, 5)
    yvec = np.linspace(-1, 1, 5)
    W = wigner(rho, xvec, yvec, method='clenshaw')
    assert W.shape == (len(xvec), len(yvec))
    assert np.all(np.isfinite(W))
    mid = len(xvec) // 2
    assert W[mid, mid] > 0

# === Segment 11 ===
import numpy as np
import pytest
import qutip
import scipy.sparse as sp
from qutip.wigner import _par_wig_eval

class _SparseRhoShim:
    """Minimal shim exposing a scipy CSR matrix as ``.data`` and supporting
    ``rho[m, n]`` indexing, matching what ``_par_wig_eval`` expects."""

    def __init__(self, csr):
        self.data = csr

    def __getitem__(self, key):
        return self.data[key]

def _make_sparse_rho(data):
    """Build a shim whose underlying data is a scipy CSR sparse matrix."""
    csr = sp.csr_matrix(data)
    return _SparseRhoShim(csr)

def test_par_wig_eval_diagonal_and_offdiagonal_s11_1():
    """Exercise _par_wig_eval covering m==n and n>m branches."""
    N = 4
    data = np.zeros((N, N), dtype=complex)
    data[0, 0] = 0.5
    data[1, 1] = 0.3
    data[0, 1] = 0.2
    data[1, 2] = 0.1
    rho = _make_sparse_rho(data)
    assert hasattr(rho.data, 'indptr')
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-1.0, 1.0, 5)
    X, Y = np.meshgrid(xvec, yvec)
    g = np.sqrt(2)
    A = 0.5 * g * (X + 1j * Y)
    B = 4 * np.abs(A) ** 2
    offset = 0
    W0 = _par_wig_eval((0, rho, A, B, offset))
    assert W0.shape == A.shape
    assert np.all(np.isfinite(W0))
    W1 = _par_wig_eval((1, rho, A, B, offset))
    assert W1.shape == A.shape
    assert np.all(np.isfinite(W1))
    W2 = _par_wig_eval((2, rho, A, B, offset))
    assert W2.shape == A.shape
    assert np.allclose(W2, 0.0)
    from scipy.special import genlaguerre, factorial
    m = 0
    m_phys = m + offset
    expected = np.zeros_like(A)
    expected += np.real(rho[0, 0] * (-1) ** m_phys * genlaguerre(m_phys, 0)(B))
    n = 1
    n_phys = n + offset
    expected += 2.0 * np.real(rho[0, 1] * (-1) ** m_phys * (2 * A) ** (n_phys - m_phys) * np.sqrt(factorial(m_phys) / factorial(n_phys)) * genlaguerre(m_phys, n_phys - m_phys)(B))
    assert np.allclose(W0, expected)

def test_par_wig_eval_with_offset_s11_2():
    """Exercise _par_wig_eval with a nonzero offset."""
    N = 4
    data = np.zeros((N, N), dtype=complex)
    data[0, 0] = 0.4
    data[0, 1] = 0.3
    data[1, 1] = 0.2
    data[1, 2] = 0.1
    rho = _make_sparse_rho(data)
    xvec = np.linspace(-0.5, 0.5, 3)
    yvec = np.linspace(-0.5, 0.5, 3)
    X, Y = np.meshgrid(xvec, yvec)
    g = np.sqrt(2)
    A = 0.5 * g * (X + 1j * Y)
    B = 4 * np.abs(A) ** 2
    offset = 2
    W0 = _par_wig_eval((0, rho, A, B, offset))
    assert W0.shape == A.shape
    assert np.all(np.isfinite(W0))
    W1 = _par_wig_eval((1, rho, A, B, offset))
    assert W1.shape == A.shape
    assert np.all(np.isfinite(W1))

# === Segment 12 ===
import numpy as np
import pytest
from qutip.wigner import QFunc

def test_qfunc_alphas_memory_error_s12_1():
    """Cover lines 791-792: MemoryError when size exceeds _max_size."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    qfunc = QFunc(xvec, yvec, memory=1e-06)
    assert qfunc._max_size < 1000
    too_big = qfunc._max_size + 1
    with pytest.raises(MemoryError) as excinfo:
        qfunc._alphas(too_big)
    msg = str(excinfo.value)
    assert 'Refusing to precompute' in msg
    assert f'{too_big} basis states' in msg
    assert qfunc._cache is None
    assert qfunc._current_size == 0

def test_qfunc_alphas_dstack_branch_s12_2():
    """Cover line 802: the np.dstack branch when cache already exists."""
    xvec = np.linspace(-2, 2, 11)
    yvec = np.linspace(-2, 2, 11)
    qfunc = QFunc(xvec, yvec)
    first = qfunc._alphas(3)
    assert qfunc._cache is not None
    assert qfunc._current_size == 3
    assert first.shape[2] == 3
    second = qfunc._alphas(5)
    assert qfunc._current_size == 5
    assert second.shape[2] == 5
    assert np.allclose(second[:, :, :3], first[:, :, :3])
    third = qfunc._alphas(2)
    assert third.shape[2] == 2
    assert np.allclose(third, second[:, :, :2])
    assert qfunc._current_size == 5
    assert qfunc._cache.shape[2] == 5

# === Segment 13 ===
import numpy as np
import pytest
from qutip.wigner import _kernelsu2, _rotation_matrix

def test_kernelsu2_fullparity_true_s13_1():
    """fullparity=True skips the parity kron loop (branch not taken).

    When fullparity is True, the caller is expected to pass a parity
    operator already matching the full Hilbert space dimension.
    """
    N = 2
    j = 0.5
    theta = [0.1, 0.2]
    phi = [0.3, 0.4]
    parity = np.eye(4)
    result = _kernelsu2(theta, phi, N, j, parity, fullparity=True)
    U = np.ones(1)
    for i in range(N):
        U = np.kron(U, _rotation_matrix(theta[i], phi[i], j))
    expected = U @ parity @ U.conj().T
    assert result.shape == (4, 4)
    assert np.allclose(result, expected)

def test_kernelsu2_fullparity_false_multi_particle_s13_2():
    """fullparity=False executes the parity kron loop for N>1."""
    N = 3
    j = 0.5
    theta = [0.1, 0.2, 0.3]
    phi = [0.4, 0.5, 0.6]
    op_parity = np.eye(2)
    result = _kernelsu2(theta, phi, N, j, op_parity, fullparity=False)
    U = np.ones(1)
    for i in range(N):
        U = np.kron(U, _rotation_matrix(theta[i], phi[i], j))
    parity = op_parity
    for i in range(1, N):
        parity = np.kron(parity, op_parity)
    expected = U @ parity @ U.conj().T
    assert result.shape == (8, 8)
    assert np.allclose(result, expected)

def test_kernelsu2_fullparity_false_single_particle_s13_3():
    """fullparity=False with N=1: the kron loop body does not execute."""
    N = 1
    j = 0.5
    theta = [0.7]
    phi = [0.8]
    parity = np.eye(2)
    result = _kernelsu2(theta, phi, N, j, parity, fullparity=False)
    U = _rotation_matrix(theta[0], phi[0], j)
    expected = U @ parity @ U.conj().T
    assert result.shape == (2, 2)
    assert np.allclose(result, expected)

def test_kernelsu2_hermitian_when_parity_identity_s13_4():
    """With identity parity the result is U U^dagger = identity."""
    N = 2
    j = 0.5
    theta = [0.3, 0.9]
    phi = [0.2, 0.5]
    parity = np.eye(4)
    result = _kernelsu2(theta, phi, N, j, parity, fullparity=True)
    assert np.allclose(result, np.eye(4))

# === Segment 14 ===
import numpy as np
import pytest
from qutip.wigner import _qfunc_check_coordinates

def test_qfunc_check_coordinates_scalar_xvec_raises_s14_1():
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(1.0, np.array([1.0, 2.0]))

def test_qfunc_check_coordinates_none_xvec_raises_s14_2():
    with pytest.raises(TypeError, match='xvec must be array-like'):
        _qfunc_check_coordinates(None, np.array([1.0, 2.0]))

def test_qfunc_check_coordinates_scalar_yvec_raises_s14_3():
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), 1.0)

def test_qfunc_check_coordinates_none_yvec_raises_s14_4():
    with pytest.raises(TypeError, match='yvec must be array-like'):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), None)

def test_qfunc_check_coordinates_non_1d_raises_s14_5():
    with pytest.raises(ValueError, match='must be 1D'):
        _qfunc_check_coordinates(np.array([[1.0, 2.0]]), np.array([1.0, 2.0]))

def test_qfunc_check_coordinates_non_1d_yvec_raises_s14_6():
    with pytest.raises(ValueError, match='must be 1D'):
        _qfunc_check_coordinates(np.array([1.0, 2.0]), np.array([[1.0, 2.0]]))

def test_qfunc_check_coordinates_valid_returns_arrays_s14_7():
    xvec, yvec = _qfunc_check_coordinates([1, 2, 3], [4, 5, 6])
    assert isinstance(xvec, np.ndarray)
    assert isinstance(yvec, np.ndarray)
    assert xvec.dtype == np.float64
    assert yvec.dtype == np.float64
    np.testing.assert_array_equal(xvec, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(yvec, np.array([4.0, 5.0, 6.0]))

# === Segment 15 ===
import numpy as np
from numpy import pi
import pytest
from qutip.wigner import _osc_eigen

def test_osc_eigen_n1_returns_single_row_s15_1():
    pnts = np.array([0.0, 1.0, -2.0, 3.5])
    result = _osc_eigen(1, pnts)
    assert result.shape == (1, len(pnts))
    expected = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(result[0, :], expected)

def test_osc_eigen_n_greater_than_one_loop_s15_2():
    pnts = np.array([0.0, 0.5, -1.0, 2.0])
    N = 5
    result = _osc_eigen(N, pnts)
    assert result.shape == (N, len(pnts))
    A = np.zeros((N, len(pnts)))
    A[0, :] = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    A[1, :] = np.sqrt(2) * pnts * A[0, :]
    for k in range(2, N):
        A[k, :] = np.sqrt(2.0 / k) * pnts * A[k - 1, :] - np.sqrt((k - 1.0) / k) * A[k - 2, :]
    np.testing.assert_allclose(result, A)

def test_osc_eigen_n2_no_loop_iteration_s15_3():
    pnts = np.array([0.0, 1.0, -1.5])
    result = _osc_eigen(2, pnts)
    assert result.shape == (2, len(pnts))
    A0 = np.exp(-pnts ** 2 / 2.0) / pi ** 0.25
    np.testing.assert_allclose(result[0, :], A0)
    np.testing.assert_allclose(result[1, :], np.sqrt(2) * pnts * A0)

# === Segment 16 ===
import pytest
import qutip
from qutip import Qobj
from qutip.wigner import _qfunc_check_state

def test_qfunc_check_state_type_error_s16_1():
    with pytest.raises(TypeError):
        _qfunc_check_state('not a qobj')

def test_qfunc_check_state_value_error_not_ket_or_dm_s16_2():
    op = qutip.sigmaz()
    with pytest.raises(ValueError):
        _qfunc_check_state(op)

def test_qfunc_check_state_value_error_tensor_structure_s16_3():
    ket = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    with pytest.raises(ValueError):
        _qfunc_check_state(ket)

def test_qfunc_check_state_valid_ket_s16_4():
    ket = qutip.basis(2, 0)
    assert _qfunc_check_state(ket) is ket

def test_qfunc_check_state_valid_dm_s16_5():
    dm = qutip.ket2dm(qutip.basis(2, 0))
    assert _qfunc_check_state(dm) is dm

# === Segment 17 ===
import numpy as np
import pytest
from qutip.wigner import _angle_slice

def test_angle_slice_x_s17_1():
    """Test _angle_slice with 'x' entries: theta -> pi - theta, phi -> -phi."""
    slicearray = np.array(['x', 'x'])
    theta = np.array([[0.1, 0.2], [0.3, 0.4]])
    phi = np.array([[0.5, 0.6], [0.7, 0.8]])
    theta_orig = theta.copy()
    phi_orig = phi.copy()
    new_theta, new_phi = _angle_slice(slicearray, theta, phi)
    np.testing.assert_allclose(new_theta[0, :], np.pi - theta_orig[0, :])
    np.testing.assert_allclose(new_theta[1, :], np.pi - theta_orig[1, :])
    np.testing.assert_allclose(new_phi[0, :], -phi_orig[0, :])
    np.testing.assert_allclose(new_phi[1, :], -phi_orig[1, :])
    assert new_theta is theta
    assert new_phi is phi

def test_angle_slice_y_s17_2():
    """Test _angle_slice with 'y' entries: theta -> pi - theta, phi -> pi - phi."""
    slicearray = np.array(['y', 'y'])
    theta = np.array([[0.1, 0.2], [0.3, 0.4]])
    phi = np.array([[0.5, 0.6], [0.7, 0.8]])
    theta_orig = theta.copy()
    phi_orig = phi.copy()
    new_theta, new_phi = _angle_slice(slicearray, theta, phi)
    np.testing.assert_allclose(new_theta[0, :], np.pi - theta_orig[0, :])
    np.testing.assert_allclose(new_theta[1, :], np.pi - theta_orig[1, :])
    np.testing.assert_allclose(new_phi[0, :], np.pi - phi_orig[0, :])
    np.testing.assert_allclose(new_phi[1, :], np.pi - phi_orig[1, :])
    assert new_theta is theta
    assert new_phi is phi

def test_angle_slice_z_s17_3():
    """Test _angle_slice with 'z' entries: only phi -> phi + pi."""
    slicearray = np.array(['z', 'z'])
    theta = np.array([[0.1, 0.2], [0.3, 0.4]])
    phi = np.array([[0.5, 0.6], [0.7, 0.8]])
    theta_orig = theta.copy()
    phi_orig = phi.copy()
    new_theta, new_phi = _angle_slice(slicearray, theta, phi)
    np.testing.assert_allclose(new_theta, theta_orig)
    np.testing.assert_allclose(new_phi[0, :], phi_orig[0, :] + np.pi)
    np.testing.assert_allclose(new_phi[1, :], phi_orig[1, :] + np.pi)
    assert new_theta is theta
    assert new_phi is phi

def test_angle_slice_mixed_s17_4():
    """Test _angle_slice with a mix of 'x', 'y', 'z' entries."""
    slicearray = np.array(['x', 'y', 'z'])
    theta = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    phi = np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]])
    theta_orig = theta.copy()
    phi_orig = phi.copy()
    new_theta, new_phi = _angle_slice(slicearray, theta, phi)
    np.testing.assert_allclose(new_theta[0, :], np.pi - theta_orig[0, :])
    np.testing.assert_allclose(new_phi[0, :], -phi_orig[0, :])
    np.testing.assert_allclose(new_theta[1, :], np.pi - theta_orig[1, :])
    np.testing.assert_allclose(new_phi[1, :], np.pi - phi_orig[1, :])
    np.testing.assert_allclose(new_theta[2, :], theta_orig[2, :])
    np.testing.assert_allclose(new_phi[2, :], phi_orig[2, :] + np.pi)
    assert new_theta is theta
    assert new_phi is phi

# === Segment 18 ===
import numpy as np
import scipy.sparse as sp
import pytest
from qutip import Qobj, wigner
from qutip.wigner import _wigner_laguerre

def _make_sparse_rho_s18():
    data = np.array([[0.5, 0.3, 0.0], [0.3, 0.4, 0.2], [0.0, 0.2, 0.1]], dtype=complex)
    return Qobj(sp.csr_matrix(data))

def _make_dense_rho():
    data = np.array([[0.5, 0.3, 0.0], [0.3, 0.4, 0.2], [0.0, 0.2, 0.1]], dtype=complex)
    return Qobj(data)

def test_wigner_laguerre_sparse_serial_s18_1():
    rho = _make_sparse_rho_s18()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    g = 1.0
    W = _wigner_laguerre(rho, xvec, yvec, g, parallel=False)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))
    W_pub = wigner(rho, xvec, yvec, g=g, method='laguerre')
    assert np.allclose(W, W_pub)

def test_wigner_laguerre_sparse_parallel_s18_2(monkeypatch):
    rho = _make_sparse_rho_s18()
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    g = 1.0
    import importlib
    import qutip.wigner as wigner_mod
    wigner_mod = importlib.import_module('qutip.wigner')

    def fake_parallel_map(func, iterator, *args, **kwargs):
        return [func(item) for item in iterator]
    monkeypatch.setattr(wigner_mod, 'parallel_map', fake_parallel_map, raising=False)
    W = _wigner_laguerre(rho, xvec, yvec, g, parallel=True)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))
    W_serial = _wigner_laguerre(rho, xvec, yvec, g, parallel=False)
    assert np.allclose(W, W_serial)

def test_wigner_laguerre_dense_branches_s18_3():
    data = np.array([[0.0, 0.0, 0.4], [0.0, 0.6, 0.0], [0.4, 0.0, 0.4]], dtype=complex)
    rho = Qobj(data)
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    g = 1.0
    W = _wigner_laguerre(rho, xvec, yvec, g, parallel=False)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))
    W_pub = wigner(rho, xvec, yvec, g=g, method='laguerre')
    assert np.allclose(W, W_pub)

def test_wigner_laguerre_dense_with_offset_s18_4():
    data = np.array([[0.5, 0.3], [0.3, 0.5]], dtype=complex)
    rho = Qobj(data)
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    g = 1.0
    W = _wigner_laguerre(rho, xvec, yvec, g, parallel=False, offset=1)
    assert W.shape == (len(yvec), len(xvec))
    assert np.all(np.isfinite(W))

# === Segment 19 ===
import numpy as np
import pytest
from qutip.wigner import _wigner_iterative

def test_wigner_iterative_offset_nonzero_s19_1():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]])
    xvec = np.linspace(-2, 2, 5)
    yvec = np.linspace(-2, 2, 5)
    result = _wigner_iterative(rho, xvec, yvec, offset=1)
    assert result.shape == (5, 5)
    assert np.all(np.isfinite(result))

def test_wigner_iterative_offset_zero_s19_2():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]])
    xvec = np.linspace(-2, 2, 4)
    yvec = np.linspace(-2, 2, 4)
    result = _wigner_iterative(rho, xvec, yvec, offset=0)
    assert result.shape == (4, 4)
    assert np.all(np.isfinite(result))

def test_wigner_iterative_larger_offset_s19_3():
    rho = np.eye(3)
    xvec = np.linspace(-1, 1, 3)
    yvec = np.linspace(-1, 1, 3)
    result = _wigner_iterative(rho, xvec, yvec, offset=2)
    assert result.shape == (3, 3)
    assert np.all(np.isfinite(result))

# === Segment 20 ===
import numpy as np
import pytest
from qutip.wigner import _parity

def test_parity_j_greater_than_half_s20_1():
    j = 1.0
    N = 3
    result = _parity(N, j)
    mult = np.int32(2 * j + 1)
    assert result.shape == (mult, mult)
    off_diag = result - np.diag(np.diag(result))
    assert np.allclose(off_diag, 0)
    from qutip.utilities import clebsch
    for n in np.arange(-j, j + 1, 1):
        foo = np.ones(mult)
        for l in np.arange(0, mult, 1):
            foo[l] = (2 * l + 1) * clebsch(j, l, j, n, 0, n)
        expected = np.sum(foo) / mult
        assert np.isclose(result[np.int32(n + j), np.int32(n + j)], expected)

def test_parity_j_half_s20_2():
    N = 4
    result = _parity(N, 0.5)
    assert result.shape == (N, N)
    assert np.allclose(result, result.T)

def test_parity_j_less_than_half_returns_none_s20_3():
    assert _parity(3, 0.0) is None
