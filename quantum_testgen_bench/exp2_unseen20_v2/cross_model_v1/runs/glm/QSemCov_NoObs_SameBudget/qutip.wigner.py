# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, coherent, tensor
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform
import qutip.wigner as wigner_module

def _random_density_matrix(dim=3, seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def test_wigner_invalid_inputs_and_parameters_s0_1():

    class InvalidState:
        type = 'invalid'
        isket = False
        isbra = False
    grid = np.linspace(-1.0, 1.0, 3)
    with pytest.raises(TypeError, match='valid operator'):
        wigner(InvalidState(), grid)
    with pytest.raises(TypeError, match='method must be'):
        wigner(basis(2, 0), grid, method='unsupported')
    result = wigner(basis(2, 0), grid, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)

def test_qfunc_ket_density_matrix_and_class_implementation_agree_s0_2():
    psi = coherent(2, 0.2 + 0.1j)
    rho = psi.proj()
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-1.5, 1.5, 6)
    ket_result = qfunc(psi, xvec, yvec)
    density_result = qfunc(rho, xvec, yvec, precompute_memory=64)
    class_ket = QFunc(xvec, yvec)(psi)
    class_density = QFunc(xvec, yvec)(rho)
    np.testing.assert_allclose(density_result, ket_result, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(class_ket, ket_result, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(class_density, density_result, atol=2e-12, rtol=2e-12)

def test_qfunc_mixed_operator_is_linear_in_its_spectral_components_s0_3():
    grid = np.linspace(-1.5, 1.5, 5)
    psi0 = basis(2, 0)
    psi1 = basis(2, 1)
    rho = 0.3 * psi0.proj() + 0.7 * psi1.proj()
    actual = qfunc(rho, grid, grid)
    expected = 0.3 * qfunc(psi0, grid, grid) + 0.7 * qfunc(psi1, grid, grid)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)

def test_qfunc_cutoff_branch_reproduces_exact_vacuum_value_s0_4():
    grid = np.linspace(-1.0, 1.0, 5)
    exact = qfunc(basis(2, 0), grid, grid, cutoff=170)
    truncated = qfunc(basis(2, 0), grid, grid, cutoff=1)
    class_truncated = QFunc(grid, grid, cutoff=1)(basis(2, 0))
    np.testing.assert_allclose(truncated, exact, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(class_truncated, exact, atol=2e-13, rtol=2e-13)

def test_qfunc_warns_and_falls_back_when_precompute_memory_is_insufficient_s0_5():
    rho = (basis(2, 0).proj() + basis(2, 1).proj()) / 2
    grid = np.linspace(-1.0, 1.0, 4)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        fallback = qfunc(rho, grid, grid, precompute_memory=0)
    expected = 0.5 * qfunc(basis(2, 0), grid, grid) + 0.5 * qfunc(basis(2, 1), grid, grid)
    np.testing.assert_allclose(fallback, expected, atol=2e-13, rtol=2e-13)

def test_qfunc_class_enforces_memory_limit_s0_6():
    grid = np.linspace(-1.0, 1.0, 4)
    calculator = QFunc(grid, grid, memory=0.0)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        calculator(basis(2, 0))

def test_spin_q_function_known_pure_state_values_s0_7():
    theta = np.linspace(0.0, np.pi, 7)
    phi = np.linspace(0.0, 2.0 * np.pi, 7)
    q_up, theta_grid, phi_grid = spin_q_function(basis(2, 0), theta, phi)
    q_down, _, _ = spin_q_function(basis(2, 1), theta, phi)
    np.testing.assert_allclose(q_up, np.cos(theta_grid / 2.0) ** 2, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(q_down, np.sin(theta_grid / 2.0) ** 2, atol=2e-13, rtol=2e-13)
    q_density, _, _ = spin_q_function(basis(2, 0).proj(), theta, phi)
    np.testing.assert_allclose(q_density, q_up, atol=2e-13, rtol=2e-13)

def test_spin_q_function_superposition_has_expected_phase_dependence_s0_8():
    plus_x = (basis(2, 0) + basis(2, 1)).unit()
    theta = np.linspace(0.0, np.pi, 9)
    phi = np.linspace(0.0, 2.0 * np.pi, 9)
    q, theta_grid, phi_grid = spin_q_function(plus_x, theta, phi)
    expected = 0.5 * (1.0 + np.sin(theta_grid) * np.cos(phi_grid))
    np.testing.assert_allclose(q, expected, atol=3e-13, rtol=3e-13)

def test_spin_wigner_is_linear_in_density_matrix_s0_9():
    psi0 = basis(2, 0)
    psi1 = (basis(2, 0) + basis(2, 1)).unit()
    rho = 0.4 * psi0.proj() + 0.6 * psi1.proj()
    theta = np.linspace(0.0, np.pi, 8)
    phi = np.linspace(0.0, 2.0 * np.pi, 8)
    actual, _, _ = spin_wigner(rho, theta, phi)
    part0, _, _ = spin_wigner(psi0, theta, phi)
    part1, _, _ = spin_wigner(psi1, theta, phi)
    expected = 0.4 * part0 + 0.6 * part1
    np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=3e-13)

def test_spin_wigner_ket_and_density_matrix_agree_s0_10():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    theta = np.linspace(0.0, np.pi, 7)
    phi = np.linspace(0.0, 2.0 * np.pi, 7)
    ket_value, _, _ = spin_wigner(psi, theta, phi)
    density_value, _, _ = spin_wigner(psi.proj(), theta, phi)
    np.testing.assert_allclose(density_value, ket_value, atol=2e-13, rtol=2e-13)

def test_wigner_transform_rejects_invalid_state_type_s0_11():

    class InvalidState:
        type = 'invalid'
        isket = False
        isbra = False
    with pytest.raises(TypeError, match='valid operator'):
        wigner_transform(InvalidState(), 0.5, False, 4, [])

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, coherent, tensor
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform
import qutip.wigner as wigner_module

def _random_density_matrix_s1(dim=3, seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def test_wigner_vacuum_is_normalized_gaussian_s1_1():
    grid = np.linspace(-4.0, 4.0, 11)
    result = wigner(basis(2, 0), grid, grid)
    x, y = np.meshgrid(grid, grid)
    expected = np.exp(-(x ** 2 + y ** 2)) / np.pi
    np.testing.assert_allclose(result, expected, atol=2e-12, rtol=2e-12)
    dx = grid[1] - grid[0]
    integral = np.sum(result) * dx * dx
    assert abs(integral - 1.0) < 2e-05

def test_wigner_methods_agree_for_complex_density_matrix_s1_2():
    rho = Qobj(_random_density_matrix_s1(3))
    xvec = np.linspace(-1.5, 1.5, 5)
    yvec = np.linspace(-1.2, 1.2, 4)
    clenshaw = wigner(rho, xvec, yvec, method='clenshaw')
    laguerre = wigner(rho, xvec, yvec, method='laguerre')
    np.testing.assert_allclose(laguerre, clenshaw, atol=2e-11, rtol=2e-11)
    assert np.max(np.abs(clenshaw)) > 0.1

def test_wigner_methods_agree_for_nonunit_g_s1_3():
    rho = Qobj(_random_density_matrix_s1(3, seed=7))
    xvec = np.linspace(-1.4, 1.4, 5)
    yvec = np.linspace(-1.0, 1.0, 4)
    g = 1.3
    dense = wigner(rho, xvec, yvec, method='clenshaw', g=g)
    sparse_input = rho.to('csr')
    sparse = wigner(sparse_input, xvec, yvec, method='clenshaw', g=g, sparse=True)
    laguerre = wigner(rho, xvec, yvec, method='laguerre', g=g)
    np.testing.assert_allclose(sparse, dense, atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(laguerre, dense, atol=2e-11, rtol=2e-11)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, coherent, ket2dm, tensor
import qutip.wigner as wigner_module
from qutip.wigner import qfunc, spin_q_function, spin_wigner, wigner, wigner_transform

def _dense(rho):
    """Return the dense matrix representation of a Qobj."""
    try:
        return rho.full()
    except AttributeError:
        return np.asarray(rho)

def test_wigner_transform_handles_bra_and_multi_particle_state_s2_1():
    """The bra branch and the multi-particle angle-slice branch are exercised."""
    bra = basis(2, 0).dag()
    w_bra = np.asarray(wigner_transform(bra, 0.5, False, 4, ['l']))
    assert w_bra.shape == (4, 4)
    assert np.all(np.isfinite(w_bra))
    assert np.isrealobj(w_bra)
    two_qubit = tensor(coherent(2, 0.1), coherent(2, -0.2))
    w_two = np.asarray(wigner_transform(two_qubit, 0.5, True, 3, ['l', 'l']))
    assert w_two.size > 0
    assert np.all(np.isfinite(w_two))
    assert np.isrealobj(w_two)

def test_wigner_methods_agree_for_compact_complex_density_matrix_s2_2():
    """The four Wigner backends must describe the same state consistently."""
    rng = np.random.default_rng(42)
    dim = 3
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho_matrix = a @ a.conj().T
    rho_matrix /= np.trace(rho_matrix)
    rho = Qobj(rho_matrix)
    xvec = np.linspace(-1.2, 1.2, 7)
    yvec = np.linspace(-0.8, 0.8, 5)
    w_iterative = wigner(rho, xvec, yvec, method='iterative')
    w_clenshaw = wigner(rho, xvec, yvec, method='clenshaw')
    w_laguerre = wigner(rho, xvec, yvec, method='laguerre')
    assert w_iterative.shape == (len(yvec), len(xvec))
    assert w_clenshaw.shape == w_iterative.shape
    assert w_laguerre.shape == w_iterative.shape
    assert np.all(np.isfinite(w_iterative))
    assert np.all(np.isfinite(w_clenshaw))
    assert np.all(np.isfinite(w_laguerre))
    assert np.allclose(w_iterative, w_clenshaw, atol=2e-06, rtol=2e-06)
    assert np.allclose(w_iterative, w_laguerre, atol=2e-06, rtol=2e-06)
    assert np.allclose(np.imag(w_iterative), 0.0, atol=1e-12)
    assert np.max(np.abs(w_iterative)) < 10.0

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sp
from qutip import Qobj, basis, coherent, tensor
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform
import qutip.wigner as wigner_module

def _density_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    gram = a @ a.conj().T
    return Qobj(gram / np.trace(gram), dims=[[d], [d]], isherm=True)

def _state(d, seed=42):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    return Qobj(psi, dims=[[d], [1]])

def _coherent_state(alpha, d=8):
    values = np.array([alpha ** n / np.sqrt(np.math.factorial(n)) for n in range(d)], dtype=complex)
    return values

def _laguerre_wigner_oracle(rho, xvec, yvec, g=np.sqrt(2.0)):
    x, y = np.meshgrid(xvec, yvec)
    a = 0.5 * g * (x + 1j * y)
    b = 4.0 * np.abs(a) ** 2
    dim = rho.shape[0]
    out = np.zeros(a.shape, dtype=float)
    for m in range(dim):
        out += np.real(rho.full()[m, m] * (-1) ** m * np.polynomial.laguerre.lagval(b, [1.0])[0] * 0)
        out += np.real(rho.full()[m, m] * (-1) ** m * np.polynomial.laguerre.lagval(b, np.r_[np.ones(m + 1), [0.0]])[0]) * 0
        out += 0.0
    for m in range(dim):
        diagonal = (-1) ** m
        out += np.real(rho.full()[m, m] * diagonal) * np.ones(a.shape)
        for n in range(m + 1, dim):
            laguerre = np.polynomial.laguerre.lagval(b, np.r_[np.ones(m + 1), [0.0]])
            factor = 2.0 * (-1) ** m * (2.0 * a) ** (n - m) * np.sqrt(np.math.factorial(m) / np.math.factorial(n))
            out += np.real(rho.full()[m, n] * factor * laguerre)
    return 0.5 * g ** 2 * out * np.exp(-b / 2.0) / np.pi

def test_qsc_noobs_r1_wigner_sparse_and_dense_paths_are_identical_s3_1():
    rho = _density_matrix(3, seed=7)
    sparse_rho = Qobj(sp.csr_matrix(rho.full()), dims=[[3], [3]], isherm=True)
    xvec = np.linspace(-1.5, 1.5, 6)
    yvec = np.linspace(-1.2, 1.2, 5)
    dense = wigner(rho, xvec, yvec, method='clenshaw', sparse=False)
    sparse = wigner(sparse_rho, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(sparse, dense, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_wigner_fft_pure_and_density_paths_agree_s3_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3.0)], dtype=complex)
    state = Qobj(psi, dims=[[2], [1]])
    rho = state.proj()
    xvec = np.linspace(-3.0, 3.0, 9)
    ket_result = wigner(state, xvec, method='fft')
    rho_result = wigner(rho, xvec, method='fft')
    bra_result = wigner(state.dag(), xvec, method='fft')
    assert isinstance(ket_result, tuple)
    assert len(ket_result) == 2
    np.testing.assert_allclose(rho_result[0], ket_result[0], rtol=2e-07, atol=2e-08)
    np.testing.assert_allclose(bra_result[0], ket_result[0], rtol=2e-07, atol=2e-08)
    np.testing.assert_allclose(ket_result[1], rho_result[1], rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_wigner_fft_offset_and_invalid_method_contracts_s3_3():
    state = _state(2)
    result = wigner(state, np.linspace(-2, 2, 9), method='fft', offset=1)
    assert isinstance(result, NotImplementedError)
    assert 'does not currently' in str(result)
    with pytest.raises(TypeError, match='method must be'):
        wigner(state, np.linspace(-2, 2, 5), method='not-a-method')

def test_qsc_noobs_r1_qfunc_class_and_functional_paths_match_for_complex_ket_s3_4():
    xvec = np.linspace(-1.2, 1.2, 5)
    yvec = np.linspace(-0.9, 0.9, 4)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3.0)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    class_result = QFunc(xvec, yvec)(state)
    functional_result = qfunc(state, xvec, yvec, precompute_memory=None, cutoff=170)
    np.testing.assert_allclose(class_result, functional_result, rtol=2e-06, atol=2e-07)
    assert np.all(class_result >= -1e-12)

def test_qsc_noobs_r1_qfunc_complex_mixed_state_paths_match_and_remain_positive_s3_5():
    rho = _density_matrix(3, seed=11)
    xvec = np.linspace(-1.4, 1.4, 5)
    yvec = np.linspace(-1.1, 1.1, 4)
    class_result = QFunc(xvec, yvec)(rho)
    functional_result = qfunc(rho, xvec, yvec, precompute_memory=None, cutoff=170)
    np.testing.assert_allclose(class_result, functional_result, rtol=2e-06, atol=2e-07)
    assert np.min(class_result) >= -1e-12

def test_qsc_noobs_r1_qfunc_memory_fallback_warns_and_matches_iterative_path_s3_6():
    rho = _density_matrix(3, seed=5)
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-0.8, 0.8, 3)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        fallback = qfunc(rho, xvec, yvec, precompute_memory=0.0)
    direct = qfunc(rho, xvec, yvec, precompute_memory=None)
    np.testing.assert_allclose(fallback, direct, rtol=2e-06, atol=2e-07)

def test_qsc_noobs_r1_qfunc_memory_limit_raises_exact_error_s3_7():
    xvec = np.linspace(-1.0, 1.0, 4)
    yvec = np.linspace(-1.0, 1.0, 4)
    state = _state(2)
    calculator = QFunc(xvec, yvec, memory=0.0)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        calculator(state)

def test_qsc_noobs_r1_qfunc_rejects_invalid_state_types_and_dimensions_s3_8():
    xvec = np.linspace(-1.0, 1.0, 3)
    yvec = np.linspace(-1.0, 1.0, 3)
    with pytest.raises(TypeError, match='state must be Qobj'):
        qfunc(np.array([1.0, 0.0]), xvec, yvec)
    with pytest.raises(ValueError, match='ket or density matrix'):
        qfunc(basis(2, 0).dag(), xvec, yvec)
    with pytest.raises(ValueError, match='must not have tensor structure'):
        qfunc(tensor(basis(2, 0), basis(2, 0)), xvec, yvec)
    unnormalized = Qobj(np.array([[1.0, 0.0], [0.0, 2.0]]), dims=[[2], [2]], isherm=True)
    with pytest.raises(ValueError, match='ket or density matrix'):
        qfunc(unnormalized, xvec, yvec)

def test_qsc_noobs_r1_spin_wigner_is_phase_sensitive_for_complex_qubit_s3_9():
    psi_x = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2.0)
    psi_y = np.array([1.0, 1j], dtype=complex) / np.sqrt(2.0)
    rho_x = Qobj(psi_x, dims=[[2], [1]]).proj()
    rho_y = Qobj(psi_y, dims=[[2], [1]]).proj()
    theta = np.linspace(0.2, np.pi - 0.2, 7)
    phi = np.linspace(-np.pi, np.pi, 8)
    w_x = spin_wigner(rho_x, theta, phi)[0]
    w_y = spin_wigner(rho_y, theta, phi)[0]
    assert np.max(np.abs(w_x - w_y)) > 0.001
    assert np.max(np.abs(w_x)) > 1.0 / np.pi
    assert np.max(np.abs(w_y)) > 1.0 / np.pi

def test_qsc_noobs_r1_wigner_transform_rejects_non_state_operators_s3_10():
    operator = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(TypeError, match='not a valid operator'):
        wigner_transform(operator, j=0.5, fullparity=False, steps=3, slicearray=['z'])

# === Segment 4 ===
import importlib
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import factorial, genlaguerre
from qutip import Qobj
wigner_module = importlib.import_module('qutip.wigner')

class _SparseDensityWrapper:
    """Minimal rho-like object retaining a SciPy CSR matrix in ``.data``."""

    def __init__(self, matrix):
        self.data = sp.csr_matrix(matrix)
        self.shape = self.data.shape

    def __getitem__(self, key):
        return self.data[key]

def _laguerre_textbook_reference(matrix, xvec, yvec, g, offset=0):
    """Independent evaluation of the Laguerre Wigner-function formula."""
    X, Y = np.meshgrid(xvec, yvec)
    A = 0.5 * g * (X + 1j * Y)
    B = 4.0 * np.abs(A) ** 2
    result = np.zeros(np.shape(A), dtype=complex)
    for m in range(matrix.shape[0]):
        m_phys = m + offset
        result += np.real(matrix[m, m]) * (-1) ** m_phys * genlaguerre(m_phys, 0)(B)
        for n in range(m + 1, matrix.shape[0]):
            n_phys = n + offset
            result += 2.0 * np.real(matrix[m, n]) * (-1) ** m_phys * (2.0 * A) ** (n_phys - m_phys) * np.sqrt(factorial(m_phys) / factorial(n_phys)) * genlaguerre(m_phys, n_phys - m_phys)(B)
    return 0.5 * result * g ** 2 * np.exp(-B / 2.0) / np.pi

def test_qsc_noobs_r2_laguerre_sparse_parallel_matches_sum_of_row_evaluations_s4_1():
    """Parallel reduction must equal the explicit sum of row evaluations."""
    rng = np.random.default_rng(42)
    generator = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    matrix = generator @ generator.conj().T
    matrix /= np.trace(matrix)
    rho = _SparseDensityWrapper(matrix)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-0.8, 0.8, 4)
    g = np.sqrt(2.0)
    X, Y = np.meshgrid(xvec, yvec)
    A = 0.5 * g * (X + 1j * Y)
    B = 4.0 * np.abs(A) ** 2
    offset = 2
    rows = [wigner_module._par_wig_eval((m, rho, A, B, offset)) for m in range(rho.data.shape[0])]
    expected = np.sum(rows, axis=0) * 0.5 * g ** 2 * np.exp(-B / 2.0) / np.pi
    actual = wigner_module._wigner_laguerre(rho, xvec, yvec, g, False, offset=offset)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
