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
import scipy.special as sps
from qutip import Qobj, basis, coherent, tensor
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform
import qutip.wigner as wigner_module

def _complex_mixed_state(dim=4, seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    gram = a @ a.conj().T
    rho = gram / np.trace(gram)
    return Qobj(rho, dims=[[dim], [dim]])

def _complex_phase_state(dim=4, seed=17):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    return Qobj(psi.reshape(-1, 1), dims=[[dim], [1]])

def _qfunc_reference(state, xvec, yvec, g=np.sqrt(2)):
    """Direct coherent-state projection oracle for the documented Q function."""
    xx, yy = np.meshgrid(xvec, yvec)
    alpha = 0.5 * g * (xx + 1j * yy)
    alpha_grid = alpha.conj()
    dim = state.shape[0]
    if state.isket:
        vectors = state.full().ravel().reshape(1, dim)
        eigenvalues = np.ones(1)
    else:
        eigenvalues, vectors = np.linalg.eigh(state.full())
        vectors = vectors.T
    result = np.zeros(alpha.shape, dtype=float)
    for value, vector in zip(eigenvalues, vectors):
        coherent_overlap = np.zeros(alpha.shape, dtype=complex)
        for n in range(dim):
            coherent_overlap += alpha_grid ** n * vector[n] / np.sqrt(sps.factorial(n))
        coherent_overlap *= np.exp(-0.5 * np.abs(alpha) ** 2)
        result += value * np.abs(coherent_overlap) ** 2
    return result / np.pi

def _spin_q_reference(rho, theta, phi):
    """Textbook spin-Husimi expression, retaining the complex phase before real part."""
    dim = rho.shape[0]
    j = (dim - 1) / 2
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    data = rho.full()
    result = np.zeros(theta_grid.shape, dtype=complex)
    integer_m = range(-int(j), int(j) + 1)
    for m1 in integer_m:
        result += sps.binom(2 * j, j + m1) * np.cos(theta_grid / 2) ** (2 * (j + m1)) * np.sin(theta_grid / 2) ** (2 * (j - m1)) * data[int(j - m1), int(j - m1)]
        for m2 in range(m1 + 1, int(j) + 1):
            coefficient = np.sqrt(sps.binom(2 * j, j + m1)) * np.sqrt(sps.binom(2 * j, j + m2)) * np.cos(theta_grid / 2) ** (2 * j + m1 + m2) * np.sin(theta_grid / 2) ** (2 * j - m1 - m2)
            result += coefficient * (np.exp(1j * (m1 - m2) * phi_grid) * data[int(j - m1), int(j - m2)] + np.exp(1j * (m2 - m1) * phi_grid) * data[int(j - m2), int(j - m1)])
    return (result, theta_grid, phi_grid)

def test_qsc_r1_qfunc_rejects_invalid_states_and_coordinates_s3_1():
    with pytest.raises(TypeError, match='state must be Qobj'):
        qfunc(np.array([1.0, 0.0]), np.linspace(-1, 1, 3), np.linspace(-1, 1, 3))
    with pytest.raises(ValueError, match='ket or density matrix'):
        qfunc(Qobj(np.eye(4)), np.linspace(-1, 1, 3), np.linspace(-1, 1, 3))
    with pytest.raises(ValueError, match='must not have tensor structure'):
        qfunc(tensor(basis(2, 0), basis(2, 0)), np.linspace(-1, 1, 3), np.linspace(-1, 1, 3))
    with pytest.raises(TypeError, match='xvec must be array-like'):
        qfunc(basis(2, 0), 1.0, np.linspace(-1, 1, 3))
    with pytest.raises(ValueError, match='must be 1D'):
        qfunc(basis(2, 0), np.ones((2, 2)), np.linspace(-1, 1, 3))

def test_qsc_r1_wigner_complex_density_methods_agree_s3_2():
    state = _complex_mixed_state(dim=3, seed=71)
    xvec = np.linspace(-2.0, 2.0, 7)
    yvec = np.linspace(-1.5, 1.5, 6)
    iterative = wigner(state, xvec, yvec, method='iterative')
    laguerre = wigner(state, xvec, yvec, method='laguerre')
    clenshaw = wigner(state, xvec, yvec, method='clenshaw')
    sparse = wigner(state, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(laguerre, iterative, rtol=2e-05, atol=2e-06)
    np.testing.assert_allclose(clenshaw, iterative, rtol=2e-05, atol=2e-06)
    np.testing.assert_allclose(sparse, clenshaw, rtol=2e-06, atol=2e-07)
    assert np.max(np.abs(clenshaw)) > 0.0001

def test_qsc_r1_spin_wigner_complex_phase_is_not_phase_degenerate_s3_3():
    psi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    rho = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    theta = np.array([0.73, 1.21])
    phi = np.array([0.37, 1.83])
    values, _, _ = spin_wigner(rho, theta, phi)
    rotated_values, _, _ = spin_wigner(rho, theta, phi + np.pi / 2)
    assert np.max(np.abs(values - rotated_values)) > 1e-07
    assert np.max(np.abs(values)) > 1e-07

# === Segment 4 ===
import importlib
import math
import numpy as np
import pytest
from scipy import sparse as sp
from qutip import Qobj
wigner_module = importlib.import_module('qutip.wigner')

def _complex_density(dimension, seed=42):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    gram = matrix @ matrix.conj().T
    return gram / np.trace(gram)

class _SparseRhoProxy:
    """Small proxy exposing exactly the sparse interface used by Laguerre Wigner."""

    def __init__(self, matrix):
        self.data = sp.csr_matrix(matrix)

    def __getitem__(self, key):
        value = self.data[key]
        if hasattr(value, 'item'):
            return value.item()
        return value

def test_qsc_r2_fft_complex_ket_exercises_transpose_and_fourier_paths_s4_1():
    psi = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3.0)]], dtype=complex)
    xvec = np.linspace(-2.0, 2.0, 9)
    g = np.sqrt(2.0)
    calls = []
    original_dot = np.dot

    def tracking_dot(left, right, *args, **kwargs):
        calls.append((left, right))
        return original_dot(left, right, *args, **kwargs)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(wigner_module.np, 'dot', tracking_dot)
    try:
        value, yvec = wigner_module._psi_wigner_fft(psi, xvec, g)
    finally:
        monkeypatch.undo()
    assert calls
    transposed_operand = calls[0][0]
    np.testing.assert_allclose(transposed_operand, psi.T, rtol=0, atol=0)
    assert transposed_operand.shape == (1, 2)
    assert not np.array_equal(transposed_operand, psi)
    oscillator = wigner_module._osc_eigen(2, xvec * g / np.sqrt(2.0))
    expected_xpsi = original_dot(psi.T, oscillator)
    fourier_value, fourier_p = wigner_module._wigner_fft(expected_xpsi, xvec * g / np.sqrt(2.0))
    expected_value = 0.5 * g ** 2 * np.real(fourier_value.T)
    expected_yvec = fourier_p * np.sqrt(2.0) / g
    np.testing.assert_allclose(value, expected_value, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(yvec, expected_yvec, rtol=1e-12, atol=1e-13)
    assert value.shape == (xvec.size, xvec.size)
    assert np.all(np.isfinite(value))
    public_value, public_yvec = wigner_module.wigner(Qobj(psi, dims=[[2], [1]]), xvec, method='fft', g=g)
    np.testing.assert_allclose(public_value, expected_value, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(public_yvec, expected_yvec, rtol=1e-12, atol=1e-13)

def test_qsc_r2_fft_bra_dag_path_matches_ket_and_does_not_change_s4_2():
    psi = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3.0)]], dtype=complex)
    xvec = np.linspace(-2.0, 2.0, 9)
    ket = Qobj(psi, dims=[[2], [1]])
    bra = ket.dag()
    ket_value, ket_yvec = wigner_module.wigner(ket, xvec, method='fft')
    bra_value, bra_yvec = wigner_module.wigner(bra, xvec, method='fft')
    np.testing.assert_allclose(bra_value, ket_value, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(bra_yvec, ket_yvec, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(bra_value - ket_value)) < 1e-12

def test_qsc_r2_inner_fourier_transpose_uses_actual_vector_length_s4_3():
    transformed = np.array([[1.0, 0.3 + 0.4j, -0.2 + 0.1j, 0.5 - 0.6j]], dtype=complex)
    xvec = np.linspace(-1.0, 1.0, 4)
    value, momentum = wigner_module._wigner_fft(transformed, xvec)
    n = 2 * len(transformed.T)
    expected_momentum = np.arange(-n / 4.0, n / 4.0) * np.pi / (n * (xvec[1] - xvec[0]))
    assert value.shape == (xvec.size, xvec.size)
    np.testing.assert_allclose(momentum, expected_momentum, rtol=1e-13, atol=1e-14)
    assert np.all(np.isfinite(value))
