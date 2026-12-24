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
import importlib
import numpy as np
import pytest
from scipy import sparse
from scipy.special import gammaln
import qutip
from qutip import Qobj, basis, coherent, ket2dm, tensor
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform
wigner_module = importlib.import_module('qutip.wigner')

class _SparseRhoProxy:
    """Minimal density-matrix proxy accepted by the private Laguerre evaluator."""

    def __init__(self, matrix):
        self.data = matrix

    def __getitem__(self, index):
        return self.data[index]

def _coherent_q_reference(rho, xvec, yvec, g=np.sqrt(2)):
    """Direct <alpha|rho|alpha> reference using coherent-state coefficients."""
    x, y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    alpha = x + 1j * y
    dimension = rho.shape[0]
    n = np.arange(dimension)
    coefficients = np.exp(-0.5 * (x * x + y * y)) * alpha[..., np.newaxis] ** n / np.sqrt(np.exp(gammaln(n + 1)))
    matrix = rho.full() if isinstance(rho, Qobj) else np.asarray(rho)
    return np.real(np.einsum('yxm,mn,yxn->yx', coefficients.conj(), matrix, coefficients, optimize=True))

def _spin_coherent_ket(j, theta, phi):
    """Return the spin coherent ket used by the spin-Q convention."""
    return qutip.spin_coherent(j, theta, phi).full().reshape(-1)

def test_qsc_r2_wigner_fft_bra_and_complex_ket_paths_s3_1():
    """Exercise the bra-dagger and complex-vector FFT paths."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi)
    bra = ket.dag()
    xvec = np.linspace(-4.5, 4.5, 9)
    ket_result = wigner(ket, xvec, method='fft')
    bra_result = wigner(bra, xvec, method='fft')
    assert isinstance(ket_result, tuple) and isinstance(bra_result, tuple)
    assert len(ket_result) == 2 and len(bra_result) == 2
    np.testing.assert_allclose(ket_result[0], bra_result[0], rtol=3e-06, atol=3e-07)
    np.testing.assert_allclose(ket_result[1], bra_result[1], rtol=3e-06, atol=3e-07)
    assert np.max(np.abs(ket_result[0])) > 0.001
    real_psi = np.array([0.6, 0.8], dtype=complex)
    real_result = wigner(Qobj(real_psi), xvec, method='fft')
    assert np.max(np.abs(ket_result[0] - real_result[0])) > 0.0001
    direct = wigner_module._psi_wigner_fft(ket.full(), xvec, np.sqrt(2))
    np.testing.assert_allclose(direct[0], ket_result[0], rtol=3e-06, atol=3e-07)
    np.testing.assert_allclose(direct[1], ket_result[1], rtol=3e-06, atol=3e-07)

def test_qsc_r2_wigner_fft_operator_and_public_dispatch_s3_2():
    """The public FFT dispatch and complex operator decomposition agree with a ket."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi)
    density = ket2dm(ket)
    xvec = np.linspace(-4.5, 4.5, 9)
    ket_values, ket_axis = wigner(ket, xvec, method='fft')
    operator_values, operator_axis = wigner(density, xvec, method='fft')
    np.testing.assert_allclose(operator_values, ket_values, rtol=4e-06, atol=4e-07)
    np.testing.assert_allclose(operator_axis, ket_axis, rtol=3e-06, atol=3e-07)
    direct = wigner_module._wigner_fourier(density, xvec, np.sqrt(2))
    np.testing.assert_allclose(direct[0], operator_values, rtol=0, atol=0)
    np.testing.assert_allclose(direct[1], operator_axis, rtol=0, atol=0)
