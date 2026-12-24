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
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj
from scipy.linalg import expm
wm = importlib.import_module('qutip.wigner')

@pytest.mark.parametrize('offset', [1, 2])
def test_qsc_noobs_r2_wigner_fft_positive_offset_contract_s4_1(offset):
    vector = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    state = Qobj(vector)
    xvec = np.linspace(-2.0, 2.0, 12)
    result = wm.wigner(state, xvec, method='fft', offset=offset)
    assert type(result) is NotImplementedError
    assert str(result) == "The 'fft' method does not currentlysupport the 'offset' parameter."
    ket_values, ket_y = wm.wigner(state, xvec, method='fft', offset=0)
    dm_values, dm_y = wm.wigner(state.proj(), xvec, method='fft', offset=0)
    assert_allclose(dm_y, ket_y, rtol=0, atol=0)
    assert_allclose(dm_values, ket_values, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(ket_values)) > 0.05

def test_qsc_noobs_r2_parity_spin_one_closed_form_s4_2():
    m = np.array([-1.0, 0.0, 1.0])
    diagonal = (1 + 3 * m / np.sqrt(2) + 5 * (3 * m ** 2 - 2) / np.sqrt(10)) / 3
    expected = np.diag(diagonal)
    result = wm._parity(3, 1)
    assert_allclose(result, expected, rtol=1e-13, atol=1e-14)
    assert_allclose(result, result.conj().T, rtol=0, atol=0)
    assert_allclose(np.trace(result), 1.0, rtol=1e-13, atol=1e-14)
    assert_allclose(np.trace(result @ result), 3.0, rtol=1e-13, atol=1e-14)
    jy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=complex) / np.sqrt(2)
    jz = np.diag([1.0, 0.0, -1.0])
    theta, phi = (0.73, 0.37)
    rotation = expm(1j * phi * jz) @ expm(1j * theta * jy)
    expected_kernel = rotation @ expected @ rotation.conj().T
    kernel = wm._kernelsu2(np.array([theta]), np.array([phi]), 1, 1, result, False)
    assert_allclose(kernel, expected_kernel, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(expected_kernel.imag)) > 0.01

@pytest.mark.parametrize('dimension', [2, 4])
def test_qsc_noobs_r2_parity_qubit_dimension_closed_form_s4_3(dimension):
    diagonal = np.full(dimension, (1 - np.sqrt(dimension + 1)) / dimension)
    diagonal[-1] = (1 + (dimension - 1) * np.sqrt(dimension + 1)) / dimension
    result = wm._parity(dimension, 0.5)
    assert_allclose(result, np.diag(diagonal), rtol=1e-13, atol=1e-14)
    assert_allclose(np.trace(result), 1.0, rtol=1e-13, atol=1e-14)
    assert_allclose(np.trace(result @ result), dimension, rtol=1e-13, atol=1e-14)

@pytest.mark.parametrize('cutoff', [1, 2, 3, 4])
@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_noobs_r2_qfunc_cutoff_scalar_oracle_and_cached_path_s4_4(cutoff, mixed):
    rng = np.random.default_rng(42)
    if mixed:
        matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        density = matrix @ matrix.conj().T
        density /= np.trace(density)
        state = Qobj(density)
    else:
        vector = np.array([0.2 * np.exp(0.19j), 0.4 * np.exp(-0.73j), 0.5 * np.exp(1.13j), 0.7 * np.exp(-1.41j)])
        vector /= np.linalg.norm(vector)
        density = np.outer(vector, vector.conj())
        state = Qobj(vector)
    xvec = np.array([-1.1, -0.2, 0.0, 0.7])
    yvec = np.array([-0.8, 0.0, 0.5])
    g = 1.37
    weights = []
    for n in range(4):
        if n < cutoff:
            weight = 1 / math.sqrt(math.factorial(n))
        else:
            log_factorial = n * (math.log(n) - 1) + 0.5 * math.log(2 * math.pi * (n + 1 / 6))
            weight = math.exp(-0.5 * log_factorial)
        weights.append(weight)
    expected = np.empty((len(yvec), len(xvec)))
    for iy, y in enumerate(yvec):
        for ix, x in enumerate(xvec):
            alpha = 0.5 * g * complex(x, y)
            coherent = np.array([np.exp(-0.5 * abs(alpha) ** 2) * alpha ** n * weights[n] for n in range(4)])
            contraction = np.vdot(coherent, density @ coherent).real
            expected[iy, ix] = (g / 2) ** 2 * contraction / np.pi
    iterative = wm.qfunc(state, xvec, yvec, g=g, cutoff=cutoff, precompute_memory=None)
    cached = wm.QFunc(xvec, yvec, g=g, cutoff=cutoff)(state)
    assert_allclose(iterative, expected, rtol=1e-12, atol=1e-14)
    assert_allclose(cached, expected, rtol=1e-12, atol=1e-14)
    assert np.all(iterative >= -1e-14)
    assert_allclose(iterative[1, 2], (g / 2) ** 2 * density[0, 0].real / np.pi, rtol=1e-12, atol=1e-14)
    if not mixed:
        grid = wm._QFuncCoherentGrid(xvec, yvec, g)
        raw = wm._qfunc_iterative_single(vector, grid, g, cutoff=cutoff)
        assert_allclose(raw, np.pi * expected, rtol=1e-12, atol=1e-14)
