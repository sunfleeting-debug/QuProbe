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
from scipy.linalg import expm
from scipy.special import eval_hermite
from qutip import Qobj, spre, tensor
wigner_module = importlib.import_module('qutip.wigner')

def test_qsc_r2_spin_qubit_complex_coherence_has_correct_azimuthal_phase_s4_1():
    phase = np.pi / 3
    vector = np.array([0.6, 0.8 * np.exp(1j * phase)], dtype=complex)
    density = np.outer(vector, vector.conj())
    ket = Qobj(vector)
    theta = np.array([0.0, 0.37, 1.12, 2.4, np.pi])
    phi = np.array([0.23, 0.83, 1.41, 2.37, 5.61])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    bloch_x = 0.96 * np.cos(phase)
    bloch_y = 0.96 * np.sin(phase)
    bloch_z = -0.28
    projection = bloch_x * np.sin(theta_grid) * np.cos(phi_grid) + bloch_y * np.sin(theta_grid) * np.sin(phi_grid) + bloch_z * np.cos(theta_grid)
    expected_q = 0.5 * (1.0 + projection)
    expected_wigner = (1.0 + np.sqrt(3.0) * projection) / np.sqrt(8 * np.pi)
    phase_leg = np.exp(1j * phi_grid) * density[0, 1]
    assert_allclose(phase_leg.imag, 0.48 * np.sin(phi_grid - phase), rtol=1e-13, atol=1e-14)
    assert np.max(np.abs(phase_leg.imag)) > 0.45
    for state in (ket, ket.dag(), Qobj(density)):
        actual_q, actual_theta, actual_phi = wigner_module.spin_q_function(state, theta, phi)
        assert_allclose(actual_q, expected_q, rtol=1e-12, atol=1e-13)
        assert_allclose(actual_theta, theta_grid, rtol=0, atol=0)
        assert_allclose(actual_phi, phi_grid, rtol=0, atol=0)
        assert_allclose(actual_q[:, 0], 0.36, rtol=0, atol=1e-14)
        assert_allclose(actual_q[:, -1], 0.64, rtol=0, atol=1e-14)
        actual_wigner, w_theta, w_phi = wigner_module.spin_wigner(state, theta, phi)
        assert_allclose(actual_wigner, expected_wigner, rtol=1e-12, atol=1e-13)
        assert_allclose(w_theta, theta_grid, rtol=0, atol=0)
        assert_allclose(w_phi, phi_grid, rtol=0, atol=0)
    conjugated_q, _, _ = wigner_module.spin_q_function(Qobj(density.conj()), theta, phi)
    expected_phase_difference = bloch_y * np.sin(theta_grid) * np.sin(phi_grid)
    assert_allclose(actual_q - conjugated_q, expected_phase_difference, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(actual_q - conjugated_q)) > 0.5

@pytest.mark.parametrize('dimension', [3, 4])
@pytest.mark.parametrize('representation', ['ket', 'bra', 'mixed'])
def test_qsc_r2_spin_q_matches_coherent_overlap_and_phase_covariance_s4_2(dimension, representation):
    vector = np.array([0.31 + 0.17j, -0.29 + 0.41j, 0.53 - 0.11j, 0.19 + 0.47j])[:dimension]
    vector /= np.linalg.norm(vector)
    if representation == 'mixed':
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(dimension, dimension))
        matrix = matrix + 1j * rng.normal(size=(dimension, dimension))
        density = matrix @ matrix.conj().T
        density /= np.trace(density)
        state = Qobj(density)
    else:
        density = np.outer(vector, vector.conj())
        state = Qobj(vector)
        if representation == 'bra':
            state = state.dag()
    theta = np.array([0.0, 0.38, 1.16, 2.21, np.pi])
    phi = np.array([0.24, 0.79, 1.43, 2.61, 4.84])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    coherent = np.stack([math.sqrt(math.comb(dimension - 1, n)) * np.cos(theta_grid / 2) ** (dimension - 1 - n) * np.sin(theta_grid / 2) ** n * np.exp(1j * n * phi_grid) for n in range(dimension)], axis=-1)
    expected = np.einsum('...i,ij,...j->...', coherent.conj(), density, coherent).real
    actual, actual_theta, actual_phi = wigner_module.spin_q_function(state, theta, phi)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    assert_allclose(actual_theta, theta_grid, rtol=0, atol=0)
    assert_allclose(actual_phi, phi_grid, rtol=0, atol=0)
    assert_allclose(actual[:, 0], density[0, 0].real, atol=1e-13)
    assert_allclose(actual[:, -1], density[-1, -1].real, atol=1e-13)
    assert np.min(actual) >= -1e-13
    assert np.max(actual) <= np.linalg.eigvalsh(density)[-1] + 1e-13
    complex_leg = np.exp(1j * (dimension - 1) * phi_grid) * density[0, -1]
    assert np.max(np.abs(complex_leg.imag)) > 0.001
    diagonal_only = np.einsum('...i,i->...', np.abs(coherent) ** 2, np.diag(density).real)
    assert np.max(np.abs(actual - diagonal_only)) > 0.001
    delta = 0.47
    phase_rotation = np.diag(np.exp(1j * delta * np.arange(dimension)))
    rotated_density = phase_rotation @ density @ phase_rotation.conj().T
    rotated_q, rotated_theta, rotated_phi = wigner_module.spin_q_function(Qobj(rotated_density), theta, phi + delta)
    assert_allclose(rotated_q, expected, rtol=1e-12, atol=1e-13)
    assert_allclose(rotated_theta, theta_grid, rtol=0, atol=0)
    assert_allclose(rotated_phi, phi_grid + delta, rtol=0, atol=1e-15)

@pytest.mark.parametrize('g', [np.sqrt(2.0), 1.31])
def test_qsc_r2_fft_bra_ket_density_match_independent_discrete_wigner_sum_s4_3(g):
    vector = np.array([0.29 + 0.12j, -0.36 + 0.47j, 0.53 - 0.18j, 0.22 + 0.39j])
    vector /= np.linalg.norm(vector)
    ket = Qobj(vector)
    xvec = np.linspace(-3.4, 3.4, 12)
    scaled_x = xvec * g / np.sqrt(2.0)
    spacing = scaled_x[1] - scaled_x[0]
    oscillator_functions = np.array([np.exp(-scaled_x ** 2 / 2) * eval_hermite(n, scaled_x) / (np.pi ** 0.25 * math.sqrt(2 ** n * math.factorial(n))) for n in range(vector.size)])
    position_amplitudes = vector @ oscillator_functions
    size = xvec.size
    frequencies = np.arange(-(size // 2), size // 2)
    expected_y = frequencies * np.pi / (2 * size * spacing) * np.sqrt(2.0) / g
    expected = np.empty((size, size))
    scale = 0.5 * g ** 2 * spacing / np.pi
    for center in range(size):
        radius = min(center, size - 1 - center)
        lags = np.arange(-radius, radius + 1)
        correlations = position_amplitudes[center - lags].conj() * position_amplitudes[center + lags]
        dft = np.exp(-1j * np.pi * np.outer(frequencies, lags) / size)
        expected[:, center] = scale * (dft @ correlations).real
    states = (ket, ket.dag(), ket.proj(), Qobj(np.exp(0.63j) * vector).dag())
    for state in states:
        actual, actual_y = wigner_module.wigner(state, xvec, method='fft', g=g)
        assert_allclose(actual_y, expected_y, rtol=1e-13, atol=1e-14)
        assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
    conjugated, conjugated_y = wigner_module.wigner(Qobj(vector.conj()), xvec, method='fft', g=g)
    assert_allclose(conjugated_y, expected_y, rtol=1e-13, atol=1e-14)
    assert np.max(np.abs(conjugated - expected)) > 0.001

def test_qsc_r2_wigner_fft_positive_offset_and_invalid_input_contracts_s4_4():
    vector = np.array([0.6, 0.8 * np.exp(0.73j)])
    ket = Qobj(vector)
    xvec = np.linspace(-2.5, 2.5, 12)
    result = wigner_module.wigner(ket.dag(), xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)
    assert result.args == ("The 'fft' method does not currentlysupport the 'offset' parameter.",)
    with pytest.raises(TypeError, match='method must be either'):
        wigner_module.wigner(ket, xvec, np.array([-0.4, 0.2]), method='unknown')
    operator = Qobj([[0.2 + 0.3j, 0.7 - 0.1j], [-0.4 + 0.2j, 0.5 - 0.6j]])
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_module.wigner(spre(operator), xvec, np.array([-0.4, 0.2]))

@pytest.mark.parametrize('fullparity', [False, True])
@pytest.mark.parametrize('slice_label', ['x', 'y', 'z'])
def test_qsc_r2_spin_one_parity_and_rotated_expectations_s4_5(fullparity, slice_label):
    expected_diagonal = np.array([(1 - 3 / np.sqrt(2) + np.sqrt(5 / 2)) / 3, (1 - np.sqrt(10)) / 3, (1 + 3 / np.sqrt(2) + np.sqrt(5 / 2)) / 3])
    expected_parity = np.diag(expected_diagonal)
    for group_size in (2, 3):
        parity = wigner_module._parity(group_size, 1)
        assert_allclose(parity, expected_parity, rtol=1e-13, atol=1e-14)
        assert_allclose(np.trace(parity), 1.0, rtol=0, atol=1e-13)
        assert_allclose(np.trace(parity @ parity), 3.0, rtol=0, atol=1e-12)
    vector = np.array([0.41 + 0.13j, -0.28 + 0.51j, 0.33 - 0.59j])
    vector /= np.linalg.norm(vector)
    ket = Qobj(vector)
    state = ket.dag() if fullparity else ket
    jy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=complex) / np.sqrt(2)
    jz = np.diag([1.0, 0.0, -1.0])
    steps = 4
    polar_angles = np.linspace(0, np.pi, steps)
    azimuthal_angles = np.linspace(0, 2 * np.pi, steps)
    expected = np.empty((steps, steps))
    for row, theta in enumerate(polar_angles):
        for column, phi in enumerate(azimuthal_angles):
            if slice_label == 'x':
                theta, phi = (np.pi - theta, -phi)
            elif slice_label == 'y':
                theta, phi = (np.pi - theta, np.pi - phi)
            else:
                phi = phi + np.pi
            rotation = expm(1j * phi * jz) @ expm(1j * theta * jy)
            kernel = rotation @ expected_parity @ rotation.conj().T
            expected[row, column] = np.vdot(vector, kernel @ vector).real
            theta = polar_angles[row]
    actual = wigner_module.wigner_transform(state, j=1, fullparity=fullparity, steps=steps, slicearray=[slice_label])
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)

@pytest.mark.parametrize('fullparity', [False, True])
def test_qsc_r2_two_qubit_transform_preserves_subsystem_asymmetry_s4_6(fullparity):
    vector = np.array([0.31 + 0.17j, -0.29 + 0.41j, 0.53 - 0.11j, 0.19 + 0.47j])
    vector /= np.linalg.norm(vector)
    swap = np.eye(4)[[0, 2, 1, 3]]
    swapped_vector = swap @ vector
    density = np.outer(vector, vector.conj())
    assert np.linalg.norm(density - swap @ density @ swap.T) > 0.5
    single_parity = np.diag([(1 - np.sqrt(3)) / 2, (1 + np.sqrt(3)) / 2])
    if fullparity:
        parity = (1 - np.sqrt(5)) * np.eye(4) / 4
        parity[-1, -1] += np.sqrt(5)
        assert_allclose(wigner_module._parity(4, 0.5), parity, rtol=1e-13, atol=1e-14)
    else:
        parity = np.kron(single_parity, single_parity)
        assert_allclose(wigner_module._parity(2, 0.5), single_parity, rtol=1e-13, atol=1e-14)
    steps = 4
    expected = np.empty((steps, steps))
    expected_swapped = np.empty((steps, steps))
    for row, theta in enumerate(np.linspace(0, np.pi, steps)):
        for column, phi in enumerate(np.linspace(0, 2 * np.pi, steps)):
            rotations = []
            for local_theta, local_phi in ((np.pi - theta, -phi), (theta, phi + np.pi)):
                z_rotation = np.diag([np.exp(0.5j * local_phi), np.exp(-0.5j * local_phi)])
                y_rotation = np.array([[np.cos(local_theta / 2), np.sin(local_theta / 2)], [-np.sin(local_theta / 2), np.cos(local_theta / 2)]])
                rotations.append(z_rotation @ y_rotation)
            rotation = np.kron(*rotations)
            kernel = rotation @ parity @ rotation.conj().T
            expected[row, column] = np.vdot(vector, kernel @ vector).real
            expected_swapped[row, column] = np.vdot(swapped_vector, kernel @ swapped_vector).real
    actual = wigner_module.wigner_transform(Qobj(vector, dims=[[2, 2], [1, 1]]), j=0.5, fullparity=fullparity, steps=steps, slicearray=['x', 'z'])
    actual_swapped = wigner_module.wigner_transform(Qobj(swapped_vector, dims=[[2, 2], [1, 1]]), j=0.5, fullparity=fullparity, steps=steps, slicearray=['x', 'z'])
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    assert_allclose(actual_swapped, expected_swapped, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(actual - actual_swapped)) > 0.001

@pytest.mark.parametrize('cutoff', [2, 3])
@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r2_qfunc_low_cutoff_tail_matches_gosper_reference_s4_7(cutoff, mixed):
    dimension = 4
    vector = np.array([0.31 + 0.17j, -0.29 + 0.41j, 0.53 - 0.11j, 0.19 + 0.47j])
    vector /= np.linalg.norm(vector)
    if mixed:
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(dimension, dimension))
        matrix = matrix + 1j * rng.normal(size=(dimension, dimension))
        density = matrix @ matrix.conj().T
        density /= np.trace(density)
        state = Qobj(density)
    else:
        density = np.outer(vector, vector.conj())
        state = Qobj(vector)
    xvec = np.array([-1.4, -0.23, 0.0, 0.68, 1.15])
    yvec = np.array([-0.84, 0.0, 0.53])
    g = 1.43
    xgrid, ygrid = np.meshgrid(xvec, yvec)
    alpha = 0.5 * g * (xgrid + 1j * ygrid)
    effective_factorials = np.array([float(math.factorial(n)) if n < cutoff else math.sqrt(2 * np.pi * (n + 1 / 6)) * (n / math.e) ** n for n in range(dimension)])
    coherent = np.stack([alpha ** n / math.sqrt(effective_factorials[n]) for n in range(dimension)], axis=-1)
    prefactor = g ** 2 / (4 * np.pi) * np.exp(-np.abs(alpha) ** 2)
    expected = prefactor * np.einsum('...i,ij,...j->...', coherent.conj(), density, coherent).real
    iterative = wigner_module.qfunc(state, xvec, yvec, g=g, precompute_memory=None, cutoff=cutoff)
    cached = wigner_module.QFunc(xvec, yvec, g=g, memory=1, cutoff=cutoff)(state)
    assert_allclose(iterative, expected, rtol=1e-12, atol=1e-14)
    assert_allclose(cached, expected, rtol=1e-12, atol=1e-14)
    assert_allclose(iterative, cached, rtol=1e-12, atol=1e-14)
    exact_coherent = np.stack([alpha ** n / math.sqrt(math.factorial(n)) for n in range(dimension)], axis=-1)
    exact_reference = prefactor * np.einsum('...i,ij,...j->...', exact_coherent.conj(), density, exact_coherent).real
    assert np.max(np.abs(expected - exact_reference)) > 1e-10

def test_qsc_r2_qfunc_cache_growth_reuse_and_density_paths_match_overlap_s4_8():
    xvec = np.array([-1.1, -0.2, 0.0, 0.73])
    yvec = np.array([-0.7, 0.0, 0.5])
    g = 1.71
    calculator = wigner_module.QFunc(xvec, yvec, g=g, memory=1)
    base = np.array([0.31 + 0.17j, -0.29 + 0.41j, 0.53 - 0.11j, 0.19 + 0.47j])
    states = []
    for dimension in (2, 4, 3):
        vector = base[:dimension].copy()
        vector /= np.linalg.norm(vector)
        states.append(Qobj(vector))
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    density = matrix @ matrix.conj().T
    density /= np.trace(density)
    states.extend([Qobj(density), states[0]])
    xgrid, ygrid = np.meshgrid(xvec, yvec)
    alpha = 0.5 * g * (xgrid + 1j * ygrid)
    for state in states:
        density = state.proj().full() if state.isket else state.full()
        coherent = np.stack([alpha ** n / math.sqrt(math.factorial(n)) for n in range(state.shape[0])], axis=-1)
        expected = g ** 2 / (4 * np.pi) * np.exp(-np.abs(alpha) ** 2) * np.einsum('...i,ij,...j->...', coherent.conj(), density, coherent).real
        assert_allclose(calculator(state), expected, rtol=1e-12, atol=1e-14)
        assert_allclose(wigner_module.qfunc(state, xvec, yvec, g=g), expected, rtol=1e-12, atol=1e-14)
        assert_allclose(wigner_module.qfunc(state, xvec, yvec, g=g, precompute_memory=None), expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_qfunc_memory_boundaries_warn_or_reject_quantitatively_s4_9():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    density = matrix @ matrix.conj().T
    density /= np.trace(density)
    state = Qobj(density)
    xvec = np.array([-0.9, -0.15, 0.42, 1.1])
    yvec = np.array([-0.65, 0.18, 0.81])
    g = 1.27
    xgrid, ygrid = np.meshgrid(xvec, yvec)
    alpha = 0.5 * g * (xgrid + 1j * ygrid)
    coherent = np.stack([alpha ** n / math.sqrt(math.factorial(n)) for n in range(4)], axis=-1)
    expected = g ** 2 / (4 * np.pi) * np.exp(-np.abs(alpha) ** 2) * np.einsum('...i,ij,...j->...', coherent.conj(), density, coherent).real
    per_basis_mb = xvec.size * yvec.size * 16 / 1024 ** 2
    required_mb = 4 * per_basis_mb
    for budget in (0.0, required_mb):
        with pytest.warns(UserWarning, match='Falling back to iterative algorithm'):
            actual = wigner_module.qfunc(state, xvec, yvec, g=g, precompute_memory=budget)
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    exactly_enough = wigner_module.QFunc(xvec, yvec, g=g, memory=required_mb)
    assert_allclose(exactly_enough(state), expected, rtol=1e-12, atol=1e-14)
    insufficient = wigner_module.QFunc(xvec, yvec, g=g, memory=3.5 * per_basis_mb)
    with pytest.raises(MemoryError, match='Refusing to precompute up to 4 basis states'):
        insufficient(state)

@pytest.mark.parametrize('offset', [0, 1])
@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r2_wigner_methods_and_sparse_path_match_fock_polynomials_s4_10(offset, mixed):
    vector = np.array([0.41 + 0.13j, -0.28 + 0.51j, 0.33 - 0.59j])
    vector /= np.linalg.norm(vector)
    if mixed:
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        density = matrix @ matrix.conj().T
        density /= np.trace(density)
        states = (Qobj(density),)
    else:
        density = np.outer(vector, vector.conj())
        ket = Qobj(vector)
        states = (ket, ket.dag(), Qobj(density))
    xvec = np.array([-1.05, -0.2, 0.0, 0.63, 1.17])
    yvec = np.array([-0.76, 0.0, 0.41])
    g = 1.31
    xgrid, ygrid = np.meshgrid(xvec, yvec)
    alpha = 0.5 * g * (xgrid + 1j * ygrid)
    radial = 4 * np.abs(alpha) ** 2
    expected = np.zeros_like(xgrid)
    for row in range(3):
        m = row + offset
        for column in range(row, 3):
            n = column + offset
            laguerre = sum(((-1) ** power * math.comb(n, m - power) * radial ** power / math.factorial(power) for power in range(m + 1)))
            kernel = (-1) ** m * math.sqrt(math.factorial(m) / math.factorial(n)) * (2 * alpha) ** (n - m) * laguerre
            contribution = (density[row, column] * kernel).real
            expected += contribution if row == column else 2 * contribution
    expected *= g ** 2 / (2 * np.pi) * np.exp(-radial / 2)
    for state in states:
        for method in ('iterative', 'laguerre', 'clenshaw'):
            actual = wigner_module.wigner(state, xvec, yvec, method=method, g=g, offset=offset)
            assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)
    sparse_actual = wigner_module.wigner(Qobj(density).to('csr'), xvec, yvec, method='clenshaw', sparse=True, g=g, offset=offset)
    assert_allclose(sparse_actual, expected, rtol=2e-12, atol=2e-13)
    parity_at_origin = g ** 2 / (2 * np.pi) * np.dot((-1.0) ** np.arange(offset, offset + 3), np.diag(density).real)
    assert_allclose(sparse_actual[1, 2], parity_at_origin, rtol=1e-12, atol=1e-13)

@pytest.mark.parametrize('case', ['not_qobj', 'bra', 'nonhermitian', 'wrong_trace', 'tensor_ket'])
def test_qsc_r2_qfunc_rejects_invalid_state_contracts_s4_11(case):
    vector = np.array([0.6, 0.8 * np.exp(0.73j)])
    ket = Qobj(vector)
    if case == 'not_qobj':
        bad_state = vector
        error = TypeError
        message = 'state must be Qobj'
    elif case == 'bra':
        bad_state = ket.dag()
        error = ValueError
        message = 'state must be a ket or density matrix'
    elif case == 'nonhermitian':
        bad_state = Qobj([[0.55, 0.18 + 0.21j], [-0.12 + 0.09j, 0.45]])
        error = ValueError
        message = 'state must be a ket or density matrix'
    elif case == 'wrong_trace':
        bad_state = Qobj([[0.7, 0.1j], [-0.1j, 0.4]])
        error = ValueError
        message = 'state must be a ket or density matrix'
    else:
        bad_state = tensor(ket, Qobj(vector.conj()))
        error = ValueError
        message = 'state must not have tensor structure'
    xvec = np.array([-0.8, 0.2, 0.7])
    yvec = np.array([-0.4, 0.6])
    calculator = wigner_module.QFunc(xvec, yvec)
    with pytest.raises(error, match=message):
        wigner_module.qfunc(bad_state, xvec, yvec)
    with pytest.raises(error, match=message):
        calculator(bad_state)

@pytest.mark.parametrize('api', ['qfunc', 'QFunc'])
@pytest.mark.parametrize('axis,bad_coordinate,error,message', [('x', None, TypeError, 'xvec must be array-like'), ('y', None, TypeError, 'yvec must be array-like'), ('x', 0.31, TypeError, 'xvec must be array-like'), ('y', -0.52, TypeError, 'yvec must be array-like'), ('x', [[-0.4, 0.7]], ValueError, 'xvec and yvec must be 1D'), ('y', [[-0.2], [0.6]], ValueError, 'xvec and yvec must be 1D')])
def test_qsc_r2_qfunc_coordinate_validation_s4_12(api, axis, bad_coordinate, error, message):
    xvec = bad_coordinate if axis == 'x' else [-0.8, 0.2, 0.7]
    yvec = bad_coordinate if axis == 'y' else [-0.4, 0.6]
    state = Qobj(np.array([0.6, 0.8 * np.exp(0.73j)]))
    with pytest.raises(error, match=message):
        if api == 'qfunc':
            wigner_module.qfunc(state, xvec, yvec)
        else:
            wigner_module.QFunc(xvec, yvec)

# === Segment 5 ===
import math
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj
from qutip.wigner import spin_q_function

@pytest.mark.parametrize('dimension', [2, 3, 4])
def test_qsc_r2_close_spin_q_complex_nonhermitian_interference_s5_1(dimension):
    theta = np.array([0.43, 1.17, 2.31])
    phi = np.array([-0.71, 0.29, 1.43, 2.19])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    matrix = np.diag(np.arange(1, dimension + 1, dtype=float) / (dimension * (dimension + 1) / 2)).astype(complex)
    for row in range(dimension):
        for column in range(row + 1, dimension):
            matrix[row, column] = (0.23 + 0.41j) * (row + 1) / (column + 1)
    rho = Qobj(matrix)
    assert not rho.isherm
    degree = dimension - 1
    j = degree / 2
    coherent = np.empty(theta_grid.shape + (dimension,), dtype=complex)
    for index in range(dimension):
        m = j - index
        coherent[..., index] = math.sqrt(math.comb(degree, index)) * np.cos(theta_grid / 2) ** (degree - index) * np.sin(theta_grid / 2) ** index * np.exp(-1j * m * phi_grid)
    assert_allclose(np.sum(np.abs(coherent) ** 2, axis=-1), np.ones(theta_grid.shape), rtol=1e-13, atol=1e-14)
    expectation = np.einsum('...a,ab,...b->...', coherent.conj(), matrix, coherent)
    diagonal_expectation = np.einsum('...a,a,...a->...', coherent.conj(), matrix.diagonal(), coherent)
    interference = expectation - diagonal_expectation
    assert np.max(np.abs(interference.imag)) > 0.01
    assert np.max(np.abs(interference.real)) > 0.01
    result, returned_theta, returned_phi = spin_q_function(rho, theta, phi)
    assert result.shape == (phi.size, theta.size)
    assert np.isrealobj(result)
    assert_allclose(returned_theta, theta_grid, rtol=0, atol=0)
    assert_allclose(returned_phi, phi_grid, rtol=0, atol=0)
    assert_allclose(result, expectation.real, rtol=1e-12, atol=1e-13)
    reflected, _, _ = spin_q_function(rho, theta, -phi)
    reflected_expectation = np.einsum('...a,ab,...b->...', coherent, matrix, coherent.conj())
    assert_allclose(reflected, reflected_expectation.real, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(result - reflected)) > 0.01

def test_qsc_r2_close_spin_q_qubit_unpaired_coherence_closed_form_s5_2():
    theta = np.array([0.37, 0.91, 1.83])
    phi = np.array([-0.63, 0.47, 1.29])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    coherence = 0.27 + 0.43j
    rho = Qobj([[0.61, coherence], [0.0, 0.39]])
    result, _, _ = spin_q_function(rho, theta, phi)
    complex_cross_term = 0.5 * np.sin(theta_grid) * coherence * np.exp(1j * phi_grid)
    assert np.max(np.abs(complex_cross_term.imag)) > 0.1
    expected = 0.61 * np.cos(theta_grid / 2) ** 2 + 0.39 * np.sin(theta_grid / 2) ** 2 + 0.5 * np.sin(theta_grid) * (0.27 * np.cos(phi_grid) - 0.43 * np.sin(phi_grid))
    assert_allclose(result, expected, rtol=1e-13, atol=1e-14)
