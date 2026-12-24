# === Segment 0 ===
import importlib
import math
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, basis, ket2dm, spre, tensor
_wigner = importlib.import_module('qutip.wigner')

def _q_reference(rho, xvec, yvec, g):
    """Direct coherent-state overlap, independent of qfunc's algorithms."""
    alpha = 0.5 * g * (np.asarray(xvec)[None, :] + 1j * np.asarray(yvec)[:, None])
    n = np.arange(rho.shape[0])
    coefficients = np.stack([alpha.conj() ** k / math.sqrt(math.factorial(k)) for k in n], axis=-1)
    overlap = np.einsum('...i,ij,...j->...', coefficients, rho.full(), coefficients.conj())
    return g ** 2 / (4 * np.pi) * np.exp(-abs(alpha) ** 2) * overlap.real

@pytest.mark.parametrize('g', [np.sqrt(2), 1.3])
@pytest.mark.parametrize('method', ['clenshaw', 'iterative', 'laguerre'])
@pytest.mark.parametrize('occupation', [0, 1])
def test_wigner_fock_states_match_analytic_gaussians_s0_1(g, method, occupation):
    x = np.array([-1.2, -0.3, 0.0, 0.4, 1.1])
    y = np.array([-0.8, 0.0, 0.7])
    radius_squared = x[None, :] ** 2 + y[:, None] ** 2
    expected = g ** 2 / (2 * np.pi) * np.exp(-g ** 2 * radius_squared / 2)
    if occupation == 1:
        expected *= g ** 2 * radius_squared - 1
    actual = _wigner.wigner(basis(4, occupation), x, y, method=method, g=g)
    assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)

@pytest.mark.parametrize('sparse', [False, True])
def test_wigner_complex_density_matrix_algorithms_and_parity_s0_2(sparse):
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    matrix = vectors @ vectors.conj().T
    matrix /= np.trace(matrix)
    rho = Qobj(matrix).to('csr' if sparse else 'dense')
    x = np.array([-0.9, 0.0, 0.35, 1.2])
    y = np.array([-0.6, 0.0, 0.8])
    reference = _wigner.wigner(rho, x, y, method='iterative')
    for method in ('clenshaw', 'laguerre'):
        actual = _wigner.wigner(rho, x, y, method=method, sparse=sparse)
        assert_allclose(actual, reference, rtol=2e-12, atol=2e-14)
    expected_origin = np.dot(np.diag(matrix).real, [1, -1, 1, -1]) / np.pi
    assert_allclose(reference[1, 1], expected_origin, atol=2e-14)

def test_wigner_bra_and_ket_produce_the_same_distribution_s0_3():
    ket = Qobj([1, 1j, -0.4 + 0.2j, 0.3j]).unit()
    x = np.linspace(-1, 1, 5)
    y = np.linspace(-0.7, 0.9, 4)
    expected = _wigner.wigner(ket2dm(ket), x, y)
    assert_allclose(_wigner.wigner(ket, x, y), expected, atol=2e-14)
    assert_allclose(_wigner.wigner(ket.dag(), x, y), expected, atol=2e-14)

def test_wigner_fft_density_matrix_linearity_and_generated_coordinates_s0_4():
    x = np.linspace(-5, 5, 12)
    first = Qobj([1, 0.3j, -0.2, 0.1j]).unit()
    second = Qobj([0.2j, 1, 0.1j, -0.4]).unit()
    rho = 0.35 * ket2dm(first) + 0.65 * ket2dm(second)
    w_first, y_first = _wigner.wigner(first, x, method='fft')
    w_second, y_second = _wigner.wigner(second, x, method='fft')
    actual, y_actual = _wigner.wigner(rho, x, method='fft')
    w_projector, y_projector = _wigner.wigner(ket2dm(first), x, method='fft')
    assert_allclose(y_actual, y_first, atol=0)
    assert_allclose(y_second, y_first, atol=0)
    assert_allclose(y_projector, y_first, atol=0)
    assert np.all(np.diff(y_actual) > 0)
    assert_allclose(actual, 0.35 * w_first + 0.65 * w_second, atol=2e-13)
    assert_allclose(w_projector, w_first, atol=2e-13)
    assert np.max(np.abs(w_first - w_second)) > 0.001

def test_wigner_rejects_superoperators_and_unknown_methods_s0_5():
    with pytest.raises(TypeError):
        _wigner.wigner(spre(Qobj(np.eye(2))), [0.0], [0.0])
    with pytest.raises(TypeError):
        _wigner.wigner(basis(2, 0), [0.0], [0.0], method='unknown')

@pytest.mark.parametrize('g', [np.sqrt(2), 1.7])
def test_qfunc_complex_ket_matches_direct_coherent_overlap_s0_6(g):
    ket = Qobj([1, 0.4 + 0.7j, -0.3j, -0.2 + 0.1j]).unit()
    x = [-1.1, -0.2, 0.0, 0.8]
    y = [-0.7, 0.0, 0.5]
    expected = _q_reference(ket2dm(ket), x, y, g)
    actual = _wigner.qfunc(ket, x, y, g=g, precompute_memory=None)
    assert_allclose(actual, expected, rtol=2e-13, atol=2e-15)
    assert np.all(actual >= 0)
    assert_allclose(actual[1, 2], g ** 2 / (4 * np.pi) * abs(ket.full()[0, 0]) ** 2, atol=2e-15)

@pytest.mark.parametrize('memory', [None, 1.0])
def test_qfunc_mixed_state_precomputed_and_iterative_paths_s0_7(memory):
    first = Qobj([1, 1j, -0.5, 0.2j]).unit()
    second = Qobj([0.3j, 0.2, 1, -0.4j]).unit()
    rho = 0.37 * ket2dm(first) + 0.63 * ket2dm(second)
    x = np.array([-1.0, -0.1, 0.4, 1.2])
    y = np.array([-0.8, 0.0, 0.6])
    g = 1.25
    actual = _wigner.qfunc(rho, x, y, g=g, precompute_memory=memory)
    assert_allclose(actual, _q_reference(rho, x, y, g), atol=3e-15, rtol=3e-13)
    assert np.min(actual) >= -1e-15

def test_qfunc_insufficient_memory_warns_and_preserves_values_s0_8():
    ket = Qobj([1, 0.2j, -0.7, 0.1 + 0.3j]).unit()
    rho = 0.8 * ket2dm(ket) + 0.2 * ket2dm(basis(4, 2))
    x = np.linspace(-1, 1, 4)
    y = np.linspace(-0.7, 0.7, 3)
    with pytest.warns(UserWarning, match='memory'):
        actual = _wigner.qfunc(rho, x, y, precompute_memory=0)
    assert_allclose(actual, _q_reference(rho, x, y, np.sqrt(2)), rtol=3e-13, atol=3e-15)

def test_qfunc_rejects_nonquantum_input_and_tensor_structured_states_s0_9():
    with pytest.raises(TypeError):
        _wigner.qfunc(np.eye(2), [0.0], [0.0])
    with pytest.raises(ValueError):
        _wigner.qfunc(tensor(basis(2, 0), basis(2, 1)), [0.0], [0.0])
    with pytest.raises(ValueError):
        _wigner.qfunc(basis(2, 0), [[0.0, 1.0]], [0.0])

@pytest.mark.parametrize('fullparity', [False, True])
def test_wigner_transform_parity_kernel_has_unit_trace_s0_10(fullparity):
    steps = 4
    distributions = [_wigner.wigner_transform(tensor(basis(2, first), basis(2, second)), 0.5, fullparity, steps, ['x', 'z']) for first in range(2) for second in range(2)]
    assert_allclose(np.sum(distributions, axis=0), np.ones((steps, steps)), atol=4e-14)
    assert np.ptp(distributions[0]) > 0.1

def test_wigner_transform_rejects_superoperator_s0_11():
    with pytest.raises(TypeError, match='valid operator'):
        _wigner.wigner_transform(spre(Qobj(np.eye(2))), 0.5, False, 3, ['l'])

# === Segment 1 ===
import importlib
import math
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, basis, ket2dm, spre
_wigner = importlib.import_module('qutip.wigner')

@pytest.mark.parametrize('dimension', [1, 2, 3, 4])
@pytest.mark.parametrize('representation', ['ket', 'bra', 'density'])
def test_spin_q_function_matches_explicit_coherent_overlap_s1_1(dimension, representation):
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    ket = Qobj(amplitudes / np.linalg.norm(amplitudes))
    rho = ket2dm(ket)
    state = {'ket': ket, 'bra': ket.dag(), 'density': rho}[representation]
    theta = np.array([0.0, 0.31, 1.17, 2.29, np.pi])
    phi = np.array([-0.63, 0.0, 0.87, 2.41, 2 * np.pi])
    actual, theta_grid, phi_grid = _wigner.spin_q_function(state, theta, phi)
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    assert_allclose(theta_grid, expected_theta, atol=0, rtol=0)
    assert_allclose(phi_grid, expected_phi, atol=0, rtol=0)
    expected = np.empty_like(expected_theta)
    for row, azimuth in enumerate(phi):
        for column, polar in enumerate(theta):
            coherent = np.array([math.sqrt(math.comb(dimension - 1, n)) * np.cos(polar / 2) ** (dimension - 1 - n) * np.sin(polar / 2) ** n * np.exp(1j * n * azimuth) for n in range(dimension)])
            expected[row, column] = np.vdot(coherent, rho.full() @ coherent).real
    assert_allclose(actual, expected, atol=2e-14, rtol=2e-14)
    assert np.isrealobj(actual)
    assert np.all(actual >= -2e-14)
    assert np.all(actual <= 1 + 2e-14)
    assert_allclose(actual[:, 0], abs(amplitudes[0]) ** 2 / np.linalg.norm(amplitudes) ** 2, atol=2e-14)
    assert_allclose(actual[:, -1], abs(amplitudes[-1]) ** 2 / np.linalg.norm(amplitudes) ** 2, atol=2e-14)

@pytest.mark.parametrize('representation', ['ket', 'bra', 'density'])
def test_spin_wigner_qubit_matches_bloch_sphere_formula_s1_2(representation):
    ket = (basis(2, 0) + (0.4 + 0.7j) * basis(2, 1)).unit()
    rho = ket2dm(ket)
    state = {'ket': ket, 'bra': ket.dag(), 'density': rho}[representation]
    theta = np.array([0.0, 0.42, 1.33, 2.61, np.pi])
    phi = np.array([-0.8, 0.0, 0.73, 2.14, 2 * np.pi])
    actual, theta_grid, phi_grid = _wigner.spin_wigner(state, theta, phi)
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    assert_allclose(theta_grid, expected_theta, atol=0, rtol=0)
    assert_allclose(phi_grid, expected_phi, atol=0, rtol=0)
    matrix = rho.full()
    bloch_x = 2 * matrix[0, 1].real
    bloch_y = -2 * matrix[0, 1].imag
    bloch_z = (matrix[0, 0] - matrix[1, 1]).real
    projection = bloch_x * np.sin(theta_grid) * np.cos(phi_grid) + bloch_y * np.sin(theta_grid) * np.sin(phi_grid) + bloch_z * np.cos(theta_grid)
    expected = (1 + np.sqrt(3) * projection) / np.sqrt(8 * np.pi)
    assert np.isrealobj(actual)
    assert_allclose(actual, expected, atol=2e-14, rtol=2e-14)

@pytest.mark.parametrize('dimension', [1, 2, 3, 4])
def test_spin_functions_maximally_mixed_state_is_constant_s1_3(dimension):
    rho = Qobj(np.eye(dimension) / dimension)
    theta = np.array([0.0, 0.19, 1.2, 2.8, np.pi])
    phi = np.array([-1.1, 0.0, 1.7, 2 * np.pi])
    q_values, _, _ = _wigner.spin_q_function(rho, theta, phi)
    w_values, _, _ = _wigner.spin_wigner(rho, theta, phi)
    assert_allclose(q_values, np.full((4, 5), 1 / dimension), atol=2e-14)
    assert_allclose(w_values, np.full((4, 5), 1 / np.sqrt(4 * np.pi * dimension)), atol=2e-14)

@pytest.mark.parametrize('dimension', [2, 3, 4])
def test_spin_distributions_normalization_and_wigner_hilbert_schmidt_identity_s1_4(dimension):
    rng = np.random.default_rng(42)
    matrix_a = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    matrix_b = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    rho_array = matrix_a @ matrix_a.conj().T
    sigma_array = matrix_b @ matrix_b.conj().T
    rho = Qobj(rho_array / np.trace(rho_array))
    sigma = Qobj(sigma_array / np.trace(sigma_array))
    cos_theta, polar_weights = np.polynomial.legendre.leggauss(6)
    theta = np.arccos(cos_theta)
    phi = 2 * np.pi * np.arange(11) / 11
    weights = np.broadcast_to(polar_weights[None, :] * (2 * np.pi / len(phi)), (len(phi), len(theta)))
    q_rho, _, _ = _wigner.spin_q_function(rho, theta, phi)
    w_rho, _, _ = _wigner.spin_wigner(rho, theta, phi)
    w_sigma, _, _ = _wigner.spin_wigner(sigma, theta, phi)
    assert_allclose(np.sum(weights * q_rho), 4 * np.pi / dimension, atol=3e-13)
    assert_allclose(np.sum(weights * w_rho), np.sqrt(4 * np.pi / dimension), atol=3e-13)
    assert_allclose(np.sum(weights * w_rho ** 2), (rho * rho).tr().real, atol=3e-13)
    assert_allclose(np.sum(weights * w_rho * w_sigma), (rho * sigma).tr().real, atol=3e-13)
    mixture = 0.37 * rho + 0.63 * sigma
    w_mixture, _, _ = _wigner.spin_wigner(mixture, theta, phi)
    q_sigma, _, _ = _wigner.spin_q_function(sigma, theta, phi)
    q_mixture, _, _ = _wigner.spin_q_function(mixture, theta, phi)
    assert_allclose(w_mixture, 0.37 * w_rho + 0.63 * w_sigma, atol=3e-14)
    assert_allclose(q_mixture, 0.37 * q_rho + 0.63 * q_sigma, atol=3e-14)

def test_wigner_transform_rejects_superoperator_s1_5():
    superoperator = spre(ket2dm(basis(2, 0)))
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        _wigner.wigner_transform(superoperator, j=0.5, fullparity=False, steps=4, slicearray=['l'])

# === Segment 2 ===
import importlib
import math
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, basis, ket2dm, spre
_wigner = importlib.import_module('qutip.wigner')

@pytest.mark.parametrize('fullparity,slicearray', [(False, ['x', 'z']), (True, ['l', 'y'])])
def test_wigner_transform_mixed_operator_linearity_and_maximally_mixed_state_s2_1(monkeypatch, fullparity, slicearray):
    rng = np.random.default_rng(42)
    kets = [Qobj(rng.normal(size=4) + 1j * rng.normal(size=4), dims=[[2, 2], [1, 1]]).unit() for _ in range(2)]
    probability = 0.37
    rho = probability * ket2dm(kets[0]) + (1 - probability) * ket2dm(kets[1])
    maximally_mixed = Qobj(np.eye(4) / 4, dims=rho.dims)
    steps = 5
    kwargs = {'j': 0.5, 'fullparity': fullparity, 'steps': steps, 'slicearray': slicearray}
    expected = probability * _wigner.wigner_transform(kets[0], **kwargs) + (1 - probability) * _wigner.wigner_transform(kets[1], **kwargs)
    original_type = Qobj.type
    with monkeypatch.context() as patch:
        patch.setattr(Qobj, 'type', property(lambda obj: 'operator' if obj is rho or obj is maximally_mixed else original_type.__get__(obj, Qobj)))
        actual = _wigner.wigner_transform(rho, **kwargs)
        mixed_actual = _wigner.wigner_transform(maximally_mixed, **kwargs)
    assert actual.shape == (steps, steps)
    assert np.isrealobj(actual)
    assert np.ptp(expected) > 0.0001
    assert_allclose(actual, expected, rtol=5e-13, atol=5e-14)
    assert_allclose(mixed_actual, np.full((steps, steps), 0.25), rtol=2e-13, atol=2e-14)

@pytest.mark.parametrize('method,storage,sparse', [('iterative', 'dense', False), ('laguerre', 'dense', False), ('laguerre', 'csr', False), ('clenshaw', 'dense', False), ('clenshaw', 'csr', True)])
def test_wigner_density_operator_matches_explicit_three_level_polynomial_s2_2(method, storage, sparse):
    rng = np.random.default_rng(42)
    factor = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    matrix = factor @ factor.conj().T
    matrix /= np.trace(matrix).real
    rho = Qobj(matrix).to(storage)
    xvec = np.array([-1.1, -0.2, 0.0, 0.45, 1.3])
    yvec = np.array([-0.8, 0.0, 0.6])
    g = 1.3
    xgrid, ygrid = np.meshgrid(xvec, yvec)
    z = g * (xgrid + 1j * ygrid)
    radius_squared = np.abs(z) ** 2
    diagonal = np.diag(matrix).real
    polynomial = diagonal[0] + diagonal[1] * (radius_squared - 1) + diagonal[2] * (1 - 2 * radius_squared + 0.5 * radius_squared ** 2)
    polynomial += 2 * np.real(matrix[0, 1] * z + matrix[0, 2] * z ** 2 / np.sqrt(2) + matrix[1, 2] * z * (radius_squared - 2) / np.sqrt(2))
    expected = g ** 2 / (2 * np.pi) * np.exp(-radius_squared / 2) * polynomial
    actual = _wigner.wigner(rho, xvec, yvec, method=method, g=g, sparse=sparse)
    assert actual.shape == (len(yvec), len(xvec))
    assert np.isrealobj(actual)
    assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert_allclose(actual[1, 2], g ** 2 / (2 * np.pi) * (diagonal[0] - diagonal[1] + diagonal[2]), rtol=3e-13, atol=3e-14)

@pytest.mark.parametrize('g', [np.sqrt(2), 2.1])
def test_qfunc_callable_complex_kets_match_direct_overlap_across_cache_sizes_s2_3(g):
    rng = np.random.default_rng(42)
    xvec = np.array([-1.1, -0.2, 0.0, 0.45, 1.3])
    yvec = np.array([-0.7, 0.0, 0.5])
    alpha = 0.5 * g * (xvec[None, :] + 1j * yvec[:, None])
    evaluator = _wigner.QFunc(xvec.tolist(), yvec.tolist(), g=g, memory=0.01)
    cases = []
    for dimension in (2, 4, 3):
        vector = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
        vector /= np.linalg.norm(vector)
        state = Qobj(vector)
        overlap = np.zeros(alpha.shape, dtype=complex)
        for n, coefficient in enumerate(vector):
            overlap += coefficient * alpha.conj() ** n / math.sqrt(math.factorial(n))
        expected = g ** 2 / (4 * np.pi) * np.exp(-np.abs(alpha) ** 2) * np.abs(overlap) ** 2
        actual = evaluator(state)
        assert actual.shape == (len(yvec), len(xvec))
        assert np.isrealobj(actual)
        assert np.all(actual >= 0)
        assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
        assert_allclose(actual[1, 2], g ** 2 / (4 * np.pi) * abs(vector[0]) ** 2, rtol=3e-13, atol=3e-14)
        assert_allclose(evaluator(np.exp(0.73j) * state), expected, rtol=3e-13, atol=3e-14)
        assert_allclose(evaluator(ket2dm(state)), expected, rtol=3e-13, atol=3e-14)
        assert_allclose(state.full().ravel(), vector, rtol=0, atol=0)
        cases.append((state, expected, actual))
    for state, expected, original_output in reversed(cases):
        assert_allclose(evaluator(state), expected, rtol=3e-13, atol=3e-14)
        assert_allclose(original_output, expected, rtol=3e-13, atol=3e-14)

def test_wigner_apis_reject_superoperators_as_states_s2_4():
    ket = (basis(2, 0) + (0.4 + 0.8j) * basis(2, 1)).unit()
    superoperator = spre(ket2dm(ket))
    coordinates = np.array([-0.5, 0.0, 0.5])
    with pytest.raises(TypeError, match='Input state is not a valid operator\\.'):
        _wigner.wigner(superoperator, coordinates, coordinates)
    with pytest.raises(TypeError, match='Input state is not a valid operator\\.'):
        _wigner.wigner_transform(superoperator, j=0.5, fullparity=False, steps=3, slicearray=['l', 'l'])

# === Segment 3 ===
import importlib
from unittest.mock import MagicMock
import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose
from qutip import Qobj, basis, ket2dm, spre
_wigner = importlib.import_module('qutip.wigner')

@pytest.mark.parametrize('parallel', [False, True])
@pytest.mark.parametrize('offset', [0, 1])
def test_wigner_laguerre_scipy_csr_matches_embedded_fock_state_s3_1(monkeypatch, parallel, offset):
    amplitudes = np.array([1.0, 0.4 + 0.7j, 0.0], dtype=complex)
    amplitudes /= np.linalg.norm(amplitudes)
    density = np.outer(amplitudes, amplitudes.conj())
    rho = MagicMock()
    rho.shape = density.shape
    rho.data = sp.csr_matrix(density)
    rho.__getitem__.side_effect = density.__getitem__
    calls = []

    def serial_parallel_map(function, values):
        values = list(values)
        calls.append((function, [item[0] for item in values]))
        return [function(value) for value in values]
    monkeypatch.setattr(_wigner, 'parallel_map', serial_parallel_map)
    x = np.array([-1.1, -0.25, 0.0, 0.6, 1.2])
    y = np.array([-0.8, 0.15, 0.9])
    g = 1.7
    embedded = np.zeros((3 + offset, 3 + offset), dtype=complex)
    embedded[offset:, offset:] = density
    expected = _wigner.wigner(Qobj(embedded), x, y, g=g, method='iterative')
    actual = _wigner._wigner_laguerre(rho, x, y, g, parallel, offset=offset)
    assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)
    assert np.isrealobj(actual)
    if parallel:
        assert len(calls) == 1
        assert calls[0][0] is _wigner._par_wig_eval
        assert calls[0][1] == [0, 1, 2]
    else:
        assert calls == []

@pytest.mark.parametrize('offset', [0, 1])
def test_par_wig_eval_each_row_matches_independent_iterative_contribution_s3_2(offset):
    amplitudes = np.array([0.6, -0.2 + 0.5j, 0.0], dtype=complex)
    amplitudes /= np.linalg.norm(amplitudes)
    density = np.outer(amplitudes, amplitudes.conj())
    rho = MagicMock()
    rho.shape = density.shape
    rho.data = sp.csr_matrix(density)
    rho.__getitem__.side_effect = density.__getitem__
    x = np.array([-0.9, -0.1, 0.45, 1.0])
    y = np.array([-0.65, 0.2, 0.75])
    g = 1.3
    X, Y = np.meshgrid(x, y)
    A = 0.5 * g * (X + 1j * Y)
    B = 4 * np.abs(A) ** 2
    prefactor = g ** 2 / (2 * np.pi) * np.exp(-B / 2)
    for m in range(3):
        contribution = np.zeros_like(density)
        contribution[m, m] = density[m, m]
        contribution[m, m + 1:] = density[m, m + 1:]
        contribution[m + 1:, m] = density[m + 1:, m]
        embedded = np.zeros((3 + offset, 3 + offset), dtype=complex)
        embedded[offset:, offset:] = contribution
        expected = _wigner.wigner(Qobj(embedded), x, y, g=g, method='iterative')
        actual = _wigner._par_wig_eval((m, rho, A, B, offset))
        assert_allclose(actual * prefactor, expected, rtol=2e-13, atol=2e-14)
        if m == 2:
            assert_allclose(actual, np.zeros_like(B), atol=0, rtol=0)

@pytest.mark.parametrize('method', ['clenshaw', 'iterative', 'laguerre'])
def test_wigner_complex_bra_matches_its_density_operator_s3_3(method):
    ket = (basis(4, 0) + (0.3 + 0.7j) * basis(4, 1) - 0.2j * basis(4, 3)).unit()
    x = np.array([-1.0, -0.2, 0.4, 1.1])
    y = np.array([-0.7, 0.1, 0.8])
    expected = _wigner.wigner(ket2dm(ket), x, y, method='iterative', g=1.4)
    actual = _wigner.wigner(ket.dag(), x, y, method=method, g=1.4)
    assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)

def test_wigner_rejects_superoperator_s3_4():
    superoperator = spre(ket2dm(basis(2, 0)))
    with pytest.raises(TypeError):
        _wigner.wigner(superoperator, np.array([-0.5, 0.0, 0.5]), np.array([-0.3, 0.2]))

# === Segment 4 ===
import importlib
import math
import warnings
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm
from qutip import Qobj, ket2dm, spre, tensor
_wigner_module = importlib.import_module('qutip.wigner')

def _qsc_r2_coherent_bra(xvec, yvec, g, dimension, cutoff=None):
    """Independent coherent-state coefficients, including the cutoff approximation."""
    x, y = np.meshgrid(np.asarray(xvec), np.asarray(yvec))
    alpha_conjugate = 0.5 * g * (x - 1j * y)
    prefactor = np.exp(-0.5 * np.abs(alpha_conjugate) ** 2)
    coefficients = []
    for n in range(dimension):
        if cutoff is None or n < cutoff:
            denominator = math.sqrt(math.factorial(n))
        else:
            denominator = math.exp(0.5 * n * (math.log(n) - 1) + 0.25 * math.log((2 * n + 1 / 3) * math.pi))
        coefficients.append(prefactor * alpha_conjugate ** n / denominator)
    return np.stack(coefficients, axis=-1)

def _qsc_r2_displaced_parity_reference(rho, xvec, yvec, g, offset):
    """Evaluate Tr(rho D(2 alpha) P) using normal-ordered displacement entries."""
    physical_rho = np.pad(rho, ((offset, 0), (offset, 0)))
    dimension = physical_rho.shape[0]
    x, y = np.meshgrid(xvec, yvec)
    beta = g * (x + 1j * y)
    factorials = [math.factorial(n) for n in range(dimension)]
    result = np.zeros(beta.shape, dtype=complex)
    for row in range(dimension):
        for col in range(dimension):
            displacement_polynomial = np.zeros(beta.shape, dtype=complex)
            for k in range(min(row, col) + 1):
                displacement_polynomial += beta ** (row - k) * (-beta.conj()) ** (col - k) / (factorials[k] * factorials[row - k] * factorials[col - k])
            displacement_polynomial *= math.sqrt(factorials[row] * factorials[col])
            result += physical_rho[col, row] * (-1) ** col * displacement_polynomial
    return g ** 2 / (2 * math.pi) * np.exp(-0.5 * np.abs(beta) ** 2) * result

def test_qsc_r2_spin_q_complex_qubit_phase_has_quantitative_y_contribution_s4_1():
    vector = np.array([0.6, 0.8 * np.exp(1j * math.pi / 3)], dtype=complex)
    ket = Qobj(vector)
    rho = ket2dm(ket)
    theta = np.array([0.31, math.pi / 2, 2.17])
    phi = np.array([-math.pi / 2, 0.43, math.pi / 2, 2 * math.pi + 0.43])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    bloch_x = 0.48
    bloch_y = 0.48 * math.sqrt(3)
    bloch_z = -0.28
    directional_bloch = bloch_x * np.sin(theta_grid) * np.cos(phi_grid) + bloch_y * np.sin(theta_grid) * np.sin(phi_grid) + bloch_z * np.cos(theta_grid)
    expected_q = 0.5 * (1 + directional_bloch)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    assert_allclose(np.vdot(vector, pauli_y @ vector), bloch_y, atol=1e-14)
    for state in (ket, ket.dag(), rho):
        actual_q, actual_theta, actual_phi = _wigner_module.spin_q_function(state, theta, phi)
        assert_allclose(actual_theta, theta_grid, rtol=0, atol=0)
        assert_allclose(actual_phi, phi_grid, rtol=0, atol=0)
        assert_allclose(actual_q, expected_q, rtol=1e-12, atol=1e-14)
    assert_allclose(actual_q[2, 1], 0.5 + 0.24 * math.sqrt(3), atol=1e-14)
    assert_allclose(actual_q[2, 1] - actual_q[0, 1], 0.48 * math.sqrt(3), atol=1e-14)
    phase_products = np.exp(1j * phi_grid) * rho.full()[0, 1]
    assert np.max(np.abs(phase_products.imag)) > 0.2
    real_coherence_q, _, _ = _wigner_module.spin_q_function(Qobj(rho.full().real), theta, phi)
    assert_allclose(actual_q - real_coherence_q, 0.5 * bloch_y * np.sin(theta_grid) * np.sin(phi_grid), rtol=1e-12, atol=1e-14)
    conjugate_q, _, _ = _wigner_module.spin_q_function(Qobj(rho.full().conj()), theta, phi)
    assert_allclose(actual_q - conjugate_q, bloch_y * np.sin(theta_grid) * np.sin(phi_grid), rtol=1e-12, atol=1e-14)
    expected_wigner = (1 + math.sqrt(3) * directional_bloch) / math.sqrt(8 * math.pi)
    for state in (ket, ket.dag(), rho):
        actual_wigner, _, _ = _wigner_module.spin_wigner(state, theta, phi)
        assert_allclose(actual_wigner, expected_wigner, rtol=1e-12, atol=1e-14)

@pytest.mark.parametrize('dimension', [3, 4])
def test_qsc_r2_spin_q_matches_explicit_complex_spin_coherent_expectations_s4_2(dimension):
    raw = np.array([0.53 + 0.11j, -0.24 + 0.61j, 0.31 - 0.43j, -0.37 - 0.19j])
    vector = raw[:dimension] / np.linalg.norm(raw[:dimension])
    ket = Qobj(vector)
    pure_rho = np.outer(vector, vector.conj())
    probabilities = np.arange(1, dimension + 1, dtype=float)
    probabilities /= probabilities.sum()
    mixed_rho = 0.73 * pure_rho + 0.27 * np.diag(probabilities)
    theta = np.array([0, 0.37, 1.18, 2.14, math.pi])
    phi = np.array([-0.61, 0.29, 1.07, 2.43, 2 * math.pi + 0.29])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    cosine = np.cos(theta_grid / 2)
    sine = np.sin(theta_grid / 2)
    coherent = np.stack([math.sqrt(math.comb(dimension - 1, n)) * cosine ** (dimension - 1 - n) * sine ** n * np.exp(1j * n * phi_grid) for n in range(dimension)], axis=-1)
    assert_allclose(np.sum(np.abs(coherent) ** 2, axis=-1), 1, atol=1e-14)
    for state, dense_rho in ((ket, pure_rho), (ket.dag(), pure_rho), (Qobj(pure_rho), pure_rho), (Qobj(mixed_rho), mixed_rho)):
        reference = np.einsum('...i,ij,...j->...', coherent.conj(), dense_rho, coherent)
        assert_allclose(reference.imag, 0, atol=1e-14)
        actual, actual_theta, actual_phi = _wigner_module.spin_q_function(state, theta, phi)
        assert_allclose(actual, reference.real, rtol=1e-12, atol=1e-14)
        assert_allclose(actual_theta, theta_grid, rtol=0, atol=0)
        assert_allclose(actual_phi, phi_grid, rtol=0, atol=0)
        assert_allclose(actual[:, 0], dense_rho[0, 0].real, atol=1e-14)
        assert_allclose(actual[:, -1], dense_rho[-1, -1].real, atol=1e-14)
    imaginary_coherence_contribution = np.zeros(theta_grid.shape)
    for row in range(dimension):
        for col in range(row + 1, dimension):
            coherent_product = coherent[..., row].conj() * coherent[..., col]
            imaginary_coherence_contribution -= 2 * mixed_rho[row, col].imag * coherent_product.imag
    real_coherence_q, _, _ = _wigner_module.spin_q_function(Qobj(mixed_rho.real), theta, phi)
    assert np.max(np.abs(imaginary_coherence_contribution)) > 0.02
    assert_allclose(actual - real_coherence_q, imaginary_coherence_contribution, rtol=1e-12, atol=1e-14)
    periodic_q, _, _ = _wigner_module.spin_q_function(Qobj(mixed_rho), theta, phi + 2 * math.pi)
    assert_allclose(periodic_q, actual, rtol=1e-12, atol=1e-14)

@pytest.mark.parametrize('dimension', [2, 3, 4])
def test_qsc_r2_spin_distributions_integrate_to_normalization_and_purity_s4_3(dimension):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    nodes, weights = np.polynomial.legendre.leggauss(5)
    theta = np.arccos(nodes)
    phi = 0.173 + 2 * math.pi * np.arange(9) / 9
    measure = weights[None, :] * (2 * math.pi / phi.size)
    q_values, _, _ = _wigner_module.spin_q_function(Qobj(rho), theta, phi)
    w_values, _, _ = _wigner_module.spin_wigner(Qobj(rho), theta, phi)
    assert_allclose(dimension / (4 * math.pi) * np.sum(q_values * measure), 1, rtol=1e-12, atol=1e-13)
    assert_allclose(math.sqrt(dimension / (4 * math.pi)) * np.sum(w_values * measure), 1, rtol=1e-12, atol=1e-13)
    assert_allclose(np.sum(w_values ** 2 * measure), np.trace(rho @ rho).real, rtol=1e-12, atol=1e-13)
    assert np.min(q_values) >= -1e-14
    assert np.max(q_values) <= 1 + 1e-14

@pytest.mark.parametrize('j,diagonal,slice_axis', [(1.0, (np.ones(3) + 3 * np.array([-1.0, 0.0, 1.0]) / math.sqrt(2) + 5 * np.array([1.0, -2.0, 1.0]) / math.sqrt(10)) / 3, 'y'), (1.5, (np.ones(4) + 3 * np.array([-3.0, -1.0, 1.0, 3.0]) / math.sqrt(15) + 5 * np.array([1.0, -1.0, -1.0, 1.0]) / math.sqrt(5) + 7 * np.array([-1.0, 3.0, -3.0, 1.0]) / math.sqrt(35)) / 4, 'z')])
def test_qsc_r2_higher_spin_parity_and_transform_have_closed_form_oracles_s4_4(j, diagonal, slice_axis):
    dimension = int(2 * j + 1)
    expected_parity = np.diag(diagonal)
    actual_parity = _wigner_module._parity(2, j)
    assert_allclose(actual_parity, expected_parity, rtol=1e-13, atol=1e-14)
    assert_allclose(np.trace(actual_parity), 1, atol=1e-14)
    assert_allclose(np.trace(actual_parity @ actual_parity), dimension, atol=1e-13)
    raw = np.array([0.41 + 0.12j, -0.27 + 0.53j, 0.19 - 0.39j, 0.37 + 0.23j])
    vector = raw[:dimension] / np.linalg.norm(raw[:dimension])
    ket = Qobj(vector)
    magnetic_numbers = j - np.arange(dimension)
    raising = np.zeros((dimension, dimension), dtype=complex)
    for col in range(1, dimension):
        m = magnetic_numbers[col]
        raising[col - 1, col] = math.sqrt((j - m) * (j + m + 1))
    jy = (raising - raising.conj().T) / 2j
    jz = np.diag(magnetic_numbers)
    steps = 5
    theta = np.linspace(0, math.pi, steps)
    phi = np.linspace(0, 2 * math.pi, steps)
    if slice_axis == 'y':
        theta = math.pi - theta
        phi = math.pi - phi
    elif slice_axis == 'z':
        phi = phi + math.pi
    reference = np.empty((steps, steps))
    for t, polar in enumerate(theta):
        for p, azimuth in enumerate(phi):
            rotation = expm(1j * azimuth * jz) @ expm(1j * polar * jy)
            kernel = rotation @ expected_parity @ rotation.conj().T
            reference[t, p] = np.vdot(vector, kernel @ vector).real
    assert np.ptp(reference) > 0.1
    for fullparity in (False, True):
        for state in (ket, ket.dag()):
            actual = _wigner_module.wigner_transform(state, j, fullparity, steps, [slice_axis])
            assert_allclose(actual, reference, rtol=1e-12, atol=1e-13)

def test_qsc_r2_fourier_bra_adjoint_matches_direct_finite_fourier_oracle_s4_5():
    vector = np.array([0.41 + 0.12j, -0.27 + 0.53j, 0.19 - 0.39j, 0.37 + 0.23j])
    vector /= np.linalg.norm(vector)
    ket = Qobj(vector)
    g = 1.37
    xvec = np.linspace(-3, 3, 12)
    positions = xvec * g / math.sqrt(2)
    hermite_polynomials = np.vstack([np.ones_like(positions), 2 * positions, 4 * positions ** 2 - 2, 8 * positions ** 3 - 12 * positions])
    normalizers = np.sqrt(2.0 ** np.arange(4) * np.array([1.0, 1.0, 2.0, 6.0]))
    oscillator_functions = hermite_polynomials / normalizers[:, None] * np.exp(-positions ** 2 / 2)[None, :] / math.pi ** 0.25
    sampled_wavefunction = vector @ oscillator_functions
    count = xvec.size
    frequency_indices = np.arange(-(count // 2), count // 2)
    dp = math.pi / (2 * count * (positions[1] - positions[0]))
    expected_y = frequency_indices * dp * math.sqrt(2) / g
    references = []
    for wavefunction in (sampled_wavefunction, sampled_wavefunction.conj()):
        reference = np.empty((count, count))
        for position_index in range(count):
            correlation_sum = np.full(count, np.abs(wavefunction[position_index]) ** 2)
            max_lag = min(position_index, count - 1 - position_index)
            for lag in range(1, max_lag + 1):
                correlation = wavefunction[position_index - lag].conj() * wavefunction[position_index + lag]
                correlation_sum += 2 * np.real(correlation * np.exp(-2j * math.pi * frequency_indices * lag / (2 * count)))
            reference[:, position_index] = 0.5 * g ** 2 * correlation_sum / (2 * count * dp)
        references.append(reference)
    assert np.max(np.abs(references[0] - references[1])) > 0.001
    results = [_wigner_module._wigner_fourier(ket.dag(), xvec, g)]
    for state in (ket, ket.dag(), ket2dm(ket), Qobj(np.exp(0.47j) * vector)):
        results.append(_wigner_module.wigner(state, xvec, method='fft', g=g))
    for actual_wigner, actual_y in results:
        assert_allclose(actual_y, expected_y, rtol=1e-13, atol=1e-14)
        assert_allclose(actual_wigner, references[0], rtol=2e-12, atol=2e-13)
    conjugate_wigner, conjugate_y = _wigner_module.wigner(Qobj(vector.conj()), xvec, method='fft', g=g)
    assert_allclose(conjugate_y, expected_y, rtol=1e-13, atol=1e-14)
    assert_allclose(conjugate_wigner, references[1], rtol=2e-12, atol=2e-13)

@pytest.mark.parametrize('offset', [1, 2])
def test_qsc_r2_wigner_fft_positive_offset_returns_explicit_unsupported_error_s4_6(offset):
    ket = Qobj([0.6, 0.8 * np.exp(1j * math.pi / 3)])
    result = _wigner_module.wigner(ket, np.linspace(-2, 2, 8), method='fft', offset=offset)
    assert isinstance(result, NotImplementedError)
    assert result.args == ("The 'fft' method does not currentlysupport the 'offset' parameter.",)

@pytest.mark.parametrize('offset', [0, 1])
@pytest.mark.parametrize('pure', [False, True])
def test_qsc_r2_wigner_methods_and_storage_match_displaced_parity_s4_7(offset, pure):
    dimension = 4 - offset
    rng = np.random.default_rng(42)
    if pure:
        raw = np.array([0.53 + 0.11j, -0.24 + 0.61j, 0.31 - 0.43j, -0.37 - 0.19j])
        vector = raw[:dimension] / np.linalg.norm(raw[:dimension])
        rho = np.outer(vector, vector.conj())
    else:
        matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
        rho = matrix @ matrix.conj().T
        rho /= np.trace(rho)
    assert np.max(np.abs(rho.imag)) > 0.001
    xvec = np.array([-1.13, -0.38, 0, 0.47, 1.21])
    yvec = np.array([-0.79, 0.16, 0.93])
    g = 1.31
    reference = _qsc_r2_displaced_parity_reference(rho, xvec, yvec, g, offset)
    assert_allclose(reference.imag, 0, atol=5e-14)
    density = Qobj(rho)
    states = [density, density.to('csr')]
    if pure:
        ket = Qobj(vector)
        states.extend([ket, ket.dag()])
    for state in states:
        for method, sparse in (('iterative', False), ('laguerre', False), ('clenshaw', False), ('clenshaw', True)):
            actual = _wigner_module.wigner(state, xvec, yvec, method=method, g=g, sparse=sparse, offset=offset)
            assert_allclose(actual, reference.real, rtol=1e-11, atol=5e-13, err_msg=f'method={method}, sparse={sparse}, offset={offset}, state_type={state.type}')

def test_qsc_r2_wigner_invalid_method_and_superoperator_contracts_s4_8():
    ket = Qobj([0.6, 0.8 * np.exp(0.73j)])
    xvec = np.array([-0.8, 0.2, 0.9])
    yvec = np.array([-0.5, 0.4])
    with pytest.raises(TypeError, match='method must be either'):
        _wigner_module.wigner(ket, xvec, yvec, method='definitely-not-a-method')
    superoperator = spre(ket2dm(ket))
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        _wigner_module.wigner(superoperator, xvec, yvec)
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        _wigner_module.wigner_transform(superoperator, 0.5, False, 3, ['l', 'l'])

@pytest.mark.parametrize('cutoff', [1, 2, 3, 4])
def test_qsc_r2_qfunc_small_cutoff_tail_matches_independent_coefficients_s4_9(cutoff):
    vector = np.array([0.43 + 0.17j, -0.29 + 0.51j, 0.37 - 0.41j, -0.23 - 0.31j])
    vector /= np.linalg.norm(vector)
    ket = Qobj(vector)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    dense_rho = matrix @ matrix.conj().T
    dense_rho /= np.trace(dense_rho)
    rho = Qobj(dense_rho)
    xvec = np.array([-1.1, -0.23, 0.41, 1.36])
    yvec = np.array([-0.72, 0.13, 0.86])
    g = 1.47
    coefficients = _qsc_r2_coherent_bra(xvec, yvec, g, 4, cutoff=cutoff)
    scale = g ** 2 / (4 * math.pi)
    expected_ket = scale * np.abs(coefficients @ vector) ** 2
    expected_density = scale * np.einsum('...i,ij,...j->...', coefficients, dense_rho, coefficients.conj()).real
    alpha_grid = _wigner_module._QFuncCoherentGrid(xvec, yvec, g)
    iterative_single = _wigner_module._qfunc_iterative_single(vector, alpha_grid, g, cutoff)
    assert_allclose(iterative_single, math.pi * expected_ket, rtol=1e-12, atol=1e-14)
    calculator = _wigner_module.QFunc(xvec, yvec, g=g, memory=1, cutoff=cutoff)
    for state, expected in ((ket, expected_ket), (rho, expected_density)):
        actual = _wigner_module.qfunc(state, xvec, yvec, g=g, precompute_memory=None, cutoff=cutoff)
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
        assert_allclose(calculator(state), expected, rtol=1e-12, atol=1e-14)
    with pytest.warns(UserWarning, match='Falling back to iterative algorithm due to lack of memory'):
        fallback = _wigner_module.qfunc(rho, xvec, yvec, g=g, precompute_memory=0, cutoff=cutoff)
    assert_allclose(fallback, expected_density, rtol=1e-12, atol=1e-14)

def test_qsc_r2_qfunc_memory_boundary_precomputed_and_iterative_agree_s4_10():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    dense_rho = matrix @ matrix.conj().T
    dense_rho /= np.trace(dense_rho)
    rho = Qobj(dense_rho)
    xvec = np.array([-0.93, -0.12, 0.48, 1.07])
    yvec = np.array([-0.61, 0.19, 0.83])
    g = 1.23
    coefficients = _qsc_r2_coherent_bra(xvec, yvec, g, 4)
    expected = g ** 2 / (4 * math.pi) * np.einsum('...i,ij,...j->...', coefficients, dense_rho, coefficients.conj()).real
    required_memory = 4 * xvec.size * yvec.size * 16 / 1024 ** 2
    with pytest.warns(UserWarning, match='Falling back to iterative algorithm'):
        at_boundary = _wigner_module.qfunc(rho, xvec, yvec, g=g, precompute_memory=required_memory)
    above_boundary = _wigner_module.qfunc(rho, xvec, yvec, g=g, precompute_memory=np.nextafter(required_memory, math.inf))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        silent_iterative = _wigner_module.qfunc(rho, xvec, yvec, g=g, precompute_memory=None)
    assert not caught
    for actual in (at_boundary, above_boundary, silent_iterative):
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_qfunc_cache_growth_reuse_and_memory_failure_preserve_values_s4_11():
    xvec = np.array([-0.83, 0.17, 0.91])
    yvec = np.array([-0.57, 0.38])
    g = 1.39
    frame_mb = xvec.size * yvec.size * 16 / 1024 ** 2
    calculator = _wigner_module.QFunc(xvec, yvec, g=g, memory=3.5 * frame_mb, cutoff=2)
    raw = np.array([0.51 + 0.13j, -0.22 + 0.59j, 0.33 - 0.41j, -0.27 - 0.17j])
    vector2 = raw[:2] / np.linalg.norm(raw[:2])
    coefficients2 = _qsc_r2_coherent_bra(xvec, yvec, g, 2, cutoff=2)
    expected2 = g ** 2 / (4 * math.pi) * np.abs(coefficients2 @ vector2) ** 2
    assert_allclose(calculator(Qobj(vector2)), expected2, rtol=1e-12, atol=1e-14)
    vector4 = raw / np.linalg.norm(raw)
    with pytest.raises(MemoryError, match='Refusing to precompute up to 4 basis states'):
        calculator(Qobj(vector4))
    assert_allclose(calculator(Qobj(vector2)), expected2, rtol=1e-12, atol=1e-14)
    for dimension in (3, 1, 2, 3):
        vector = raw[:dimension] / np.linalg.norm(raw[:dimension])
        coefficients = _qsc_r2_coherent_bra(xvec, yvec, g, dimension, cutoff=2)
        expected = g ** 2 / (4 * math.pi) * np.abs(coefficients @ vector) ** 2
        assert_allclose(calculator(Qobj(vector)), expected, rtol=1e-12, atol=1e-14)
    coefficients3 = _qsc_r2_coherent_bra(xvec, yvec, g, 3, cutoff=2)
    assert calculator._current_size == 3
    assert_allclose(calculator._cache, coefficients3, rtol=1e-12, atol=1e-14)
    vector3 = raw[:3] / np.linalg.norm(raw[:3])
    dense_rho = 0.62 * np.outer(vector3, vector3.conj()) + 0.38 * np.eye(3) / 3
    expected_density = g ** 2 / (4 * math.pi) * np.einsum('...i,ij,...j->...', coefficients3, dense_rho, coefficients3.conj()).real
    assert_allclose(calculator(Qobj(dense_rho)), expected_density, rtol=1e-12, atol=1e-14)

@pytest.mark.parametrize('case,error,message', [('not-qobj', TypeError, 'state must be Qobj'), ('bra', ValueError, 'state must be a ket or density matrix'), ('nonhermitian', ValueError, 'state must be a ket or density matrix'), ('wrong-trace', ValueError, 'state must be a ket or density matrix'), ('tensor-ket', ValueError, 'state must not have tensor structure'), ('tensor-density', ValueError, 'state must not have tensor structure'), ('superoperator', ValueError, 'state must be a ket or density matrix')])
def test_qsc_r2_qfunc_rejects_invalid_state_contracts_s4_12(case, error, message):
    ket = Qobj([0.6, 0.8 * np.exp(0.73j)])
    second = Qobj([math.sqrt(0.3), math.sqrt(0.7) * np.exp(0.37j)])
    if case == 'not-qobj':
        invalid = ket.full()
    elif case == 'bra':
        invalid = ket.dag()
    elif case == 'nonhermitian':
        invalid = Qobj([[0.5, 0.17 + 0.29j], [0.02 - 0.11j, 0.5]])
    elif case == 'wrong-trace':
        invalid = 1.2 * ket2dm(ket)
    elif case == 'tensor-ket':
        invalid = tensor(ket, second)
    elif case == 'tensor-density':
        invalid = tensor(ket2dm(ket), ket2dm(second))
    else:
        invalid = spre(ket2dm(ket))
    xvec = np.array([-0.7, 0.2, 0.9])
    yvec = np.array([-0.4, 0.6])
    calculator = _wigner_module.QFunc(xvec, yvec)
    with pytest.raises(error, match=message):
        _wigner_module.qfunc(invalid, xvec, yvec)
    with pytest.raises(error, match=message):
        calculator(invalid)

@pytest.mark.parametrize('xvec,yvec,error,message', [(None, [-0.4, 0.6], TypeError, 'xvec must be array-like'), (0.3, [-0.4, 0.6], TypeError, 'xvec must be array-like'), ([-0.8, 0.3], None, TypeError, 'yvec must be array-like'), ([-0.8, 0.3], 0.5, TypeError, 'yvec must be array-like'), (np.array([[-0.8], [0.3]]), [-0.4, 0.6], ValueError, 'xvec and yvec must be 1D'), ([-0.8, 0.3], np.array([[-0.4, 0.6]]), ValueError, 'xvec and yvec must be 1D'), (np.array(0.3), [-0.4, 0.6], ValueError, 'xvec and yvec must be 1D')])
def test_qsc_r2_qfunc_rejects_scalar_and_nonvector_coordinates_s4_13(xvec, yvec, error, message):
    ket = Qobj([0.6, 0.8j])
    with pytest.raises(error, match=message):
        _wigner_module.qfunc(ket, xvec, yvec)
    with pytest.raises(error, match=message):
        _wigner_module.QFunc(xvec, yvec)

# === Segment 5 ===
import math
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj
from qutip.wigner import spin_q_function

@pytest.mark.parametrize('dimension,row,column,coefficient', [(2, 0, 1, 0.37 + 0.61j), (3, 0, 2, -0.23 + 0.71j), (4, 1, 3, 0.41 - 0.67j), (4, 3, 0, -0.59 - 0.37j)])
def test_qsc_r2_close_spin_q_complex_coherence_quadratures_s5_1(dimension, row, column, coefficient):
    theta = np.array([0.37, 1.13, 1.79, 2.53])
    phi = np.array([-0.71, 0.23, 0.91, 1.58])
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    matrix = np.zeros((dimension, dimension), dtype=complex)
    matrix[row, column] = coefficient
    n = dimension - 1
    envelope = math.sqrt(math.comb(n, row) * math.comb(n, column)) * np.cos(expected_theta / 2) ** (2 * n - row - column) * np.sin(expected_theta / 2) ** (row + column)
    azimuthal_phase = np.exp(1j * (column - row) * expected_phi)
    expected_complex = coefficient * envelope * azimuthal_phase
    assert np.max(np.abs(expected_complex.real)) > 0.01
    assert np.max(np.abs(expected_complex.imag)) > 0.01
    q_real, returned_theta, returned_phi = spin_q_function(Qobj(matrix), theta, phi)
    q_imag, rotated_theta, rotated_phi = spin_q_function(Qobj(-1j * matrix), theta, phi)
    assert q_real.shape == q_imag.shape == (phi.size, theta.size)
    assert np.isrealobj(q_real)
    assert np.isrealobj(q_imag)
    for actual in (returned_theta, rotated_theta):
        assert_allclose(actual, expected_theta, rtol=0, atol=0)
    for actual in (returned_phi, rotated_phi):
        assert_allclose(actual, expected_phi, rtol=0, atol=0)
    assert_allclose(q_real, expected_complex.real, rtol=1e-12, atol=1e-13)
    assert_allclose(q_imag, expected_complex.imag, rtol=1e-12, atol=1e-13)
    assert_allclose(q_real + 1j * q_imag, expected_complex, rtol=1e-12, atol=1e-13)
    real_coefficient_only = coefficient.real * envelope * azimuthal_phase.real
    assert np.max(np.abs(q_real - real_coefficient_only)) > 0.01

def test_qsc_r2_close_spin_q_dense_nonhermitian_phase_response_s5_2():
    matrix = np.array([[0.11, 0.17 - 0.23j, -0.19 + 0.31j, 0.07 + 0.13j], [0.29 + 0.37j, 0.23, 0.41 + 0.17j, -0.31 + 0.19j], [-0.13 - 0.43j, 0.11 + 0.29j, 0.27, 0.23 - 0.37j], [0.47 - 0.05j, -0.17 - 0.41j, 0.31 + 0.11j, 0.39]], dtype=complex)
    theta = np.array([0.39, np.pi / 2, 2.17])
    phi = np.array([-0.57, 0.0, 0.83, 1.49])
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    c = np.cos(expected_theta / 2)
    s = np.sin(expected_theta / 2)
    z = np.exp(1j * expected_phi)
    coherent = np.stack((c ** 3, np.sqrt(3) * c ** 2 * s * z, np.sqrt(3) * c * s ** 2 * z ** 2, s ** 3 * z ** 3), axis=-1)
    assert_allclose(np.sum(np.abs(coherent) ** 2, axis=-1), np.ones(expected_theta.shape), rtol=1e-12, atol=1e-13)
    expected_complex = np.einsum('...i,ij,...j->...', coherent.conj(), matrix, coherent)
    responses = []
    rotation = 0.63
    for phase in (1.0, -1j, np.exp(1j * rotation)):
        result, returned_theta, returned_phi = spin_q_function(Qobj(phase * matrix), theta, phi)
        assert result.shape == expected_theta.shape
        assert np.isrealobj(result)
        assert_allclose(returned_theta, expected_theta, rtol=0, atol=0)
        assert_allclose(returned_phi, expected_phi, rtol=0, atol=0)
        assert_allclose(result, (phase * expected_complex).real, rtol=1e-12, atol=1e-13)
        responses.append(result)
    assert_allclose(responses[0] + 1j * responses[1], expected_complex, rtol=1e-12, atol=1e-13)
    exact_equatorial_expectation = 0.5125 + 0.025 * np.sqrt(3) + 1j * (0.1825 - 0.0575 * np.sqrt(3))
    assert_allclose(responses[0][1, 1] + 1j * responses[1][1, 1], exact_equatorial_expectation, rtol=1e-12, atol=1e-13)
    assert abs(responses[1][1, 1]) > 0.08
    assert np.max(np.abs(responses[2] - np.cos(rotation) * responses[0])) > 0.04
