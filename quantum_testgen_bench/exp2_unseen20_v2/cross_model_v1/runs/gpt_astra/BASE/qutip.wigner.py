# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, tensor
from qutip.wigner import QFunc, _angle_slice, clebsch, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform

def test_wigner_fft_quantitative_vacuum_result_density_and_bra_paths_s0_1():
    ket = basis(4, 0)
    rho = ket2dm(ket)
    xvec = np.linspace(-4.0, 4.0, 32)
    dx = xvec[1] - xvec[0]
    fft_wigner, yvec = wigner(ket, xvec, method='fft')
    assert fft_wigner.shape == (xvec.size, xvec.size)
    assert yvec.shape == (xvec.size,)
    assert np.all(np.isfinite(fft_wigner))
    assert np.isrealobj(fft_wigner)
    expected_dy = np.pi / (2 * xvec.size * dx)
    expected_yvec = np.arange(-xvec.size // 2, xvec.size // 2) * expected_dy
    assert np.allclose(yvec, expected_yvec, atol=2e-14, rtol=2e-14)
    assert np.allclose(np.diff(yvec), expected_dy, atol=2e-14, rtol=2e-14)
    xx, yy = np.meshgrid(xvec, yvec)
    expected = np.exp(-(xx ** 2 + yy ** 2)) / np.pi
    assert np.max(np.abs(fft_wigner - expected)) < 0.04
    density_wigner, density_yvec = wigner(rho, xvec, method='fft')
    bra_wigner, bra_yvec = wigner(ket.dag(), xvec, method='fft')
    assert np.allclose(density_yvec, yvec, atol=2e-14, rtol=2e-14)
    assert np.allclose(bra_yvec, yvec, atol=2e-14, rtol=2e-14)
    assert np.allclose(density_wigner, fft_wigner, atol=2e-10, rtol=2e-10)
    assert np.allclose(bra_wigner, fft_wigner, atol=2e-10, rtol=2e-10)
    central_y = np.argmin(np.abs(yvec))
    central_x = np.argmin(np.abs(xvec))
    assert np.isclose(fft_wigner[central_y, central_x], expected[central_y, central_x], atol=0.02, rtol=0.08)

def test_wigner_rejects_unknown_method_s0_2():
    with pytest.raises(TypeError, match='method must be'):
        wigner(basis(2, 0), np.array([-1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0]), method='unsupported')

def test_qfunc_vacuum_and_general_complex_state_match_coherent_state_formula_s0_3():
    g = np.sqrt(2.0)
    xvec = np.array([-0.9, -0.2, 0.0, 0.75])
    yvec = np.array([-0.8, 0.15, 1.0])
    xx, yy = np.meshgrid(xvec, yvec)
    vacuum = basis(3, 0)
    vacuum_expected = 0.5 * np.exp(-0.5 * (xx ** 2 + yy ** 2)) / np.pi
    vacuum_q = qfunc(vacuum, xvec, yvec, g=g)
    assert vacuum_q.shape == vacuum_expected.shape
    assert np.allclose(vacuum_q, vacuum_expected, atol=2e-12, rtol=2e-12)
    rng = np.random.default_rng(42)
    raw = rng.normal(size=4) + 1j * rng.normal(size=4)
    vector = raw / np.linalg.norm(raw)
    ket = Qobj(vector[:, None])
    alpha = 0.5 * g * (xx - 1j * yy)
    factorial_sqrt = np.sqrt(np.array([1.0, 1.0, 2.0, 6.0]))
    amplitude = np.zeros_like(alpha, dtype=complex)
    for n in range(vector.size):
        amplitude += 0.5 * g * vector[n] * alpha ** n / factorial_sqrt[n]
    amplitude *= np.exp(-0.5 * np.abs(alpha) ** 2)
    expected = np.abs(amplitude) ** 2 / np.pi
    direct = qfunc(ket, xvec, yvec, g=g)
    class_based = QFunc(xvec, yvec, g=g, memory=1.0)(ket)
    assert direct.shape == expected.shape
    assert np.all(np.isfinite(direct))
    assert np.all(direct >= -1e-14)
    assert np.allclose(direct, expected, atol=3e-12, rtol=3e-12)
    assert np.allclose(class_based, expected, atol=3e-12, rtol=3e-12)
    cached_class = QFunc(xvec, yvec, g=g, memory=1.0)
    first_call = cached_class(ket)
    second_call = cached_class(ket)
    assert np.allclose(first_call, second_call, atol=1e-14, rtol=1e-14)
    cutoff_class = QFunc(xvec, yvec, g=g, memory=1.0, cutoff=2)(ket)
    cutoff_iterative = qfunc(ket, xvec, yvec, g=g, cutoff=2)
    assert np.allclose(cutoff_class, cutoff_iterative, atol=2e-12, rtol=2e-12)

def test_qfunc_mixed_density_precompute_fallback_linearity_and_positivity_s0_4():
    rng = np.random.default_rng(42)
    raw1 = rng.normal(size=4) + 1j * rng.normal(size=4)
    raw2 = rng.normal(size=4) + 1j * rng.normal(size=4)
    vec1 = raw1 / np.linalg.norm(raw1)
    vec2 = raw2 / np.linalg.norm(raw2)
    ket1 = Qobj(vec1[:, None])
    ket2 = Qobj(vec2[:, None])
    rho = 0.6 * ket2dm(ket1) + 0.4 * ket2dm(ket2)
    assert np.isclose(rho.tr(), 1.0, atol=1e-14)
    assert rho.isherm
    xvec = np.linspace(-1.1, 1.0, 5)
    yvec = np.linspace(-0.9, 1.2, 4)
    expected = 0.6 * qfunc(ket1, xvec, yvec) + 0.4 * qfunc(ket2, xvec, yvec)
    precomputed = qfunc(rho, xvec, yvec, precompute_memory=1.0)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        fallback = qfunc(rho, xvec, yvec, precompute_memory=0.0)
    no_precompute = qfunc(rho, xvec, yvec, precompute_memory=None)
    class_based = QFunc(xvec, yvec, memory=1.0)(rho)
    for result in (precomputed, fallback, no_precompute, class_based):
        assert result.shape == (yvec.size, xvec.size)
        assert np.all(np.isfinite(result))
        assert np.min(result) >= -2e-12
    assert np.allclose(precomputed, expected, atol=2e-11, rtol=2e-11)
    assert np.allclose(fallback, expected, atol=2e-11, rtol=2e-11)
    assert np.allclose(no_precompute, expected, atol=2e-11, rtol=2e-11)
    assert np.allclose(class_based, expected, atol=2e-11, rtol=2e-11)

def test_qfunc_validation_coordinates_states_and_memory_limit_s0_5():
    xvec = np.array([-0.5, 0.0, 0.5])
    yvec = np.array([-0.25, 0.25])
    ket = basis(2, 0)
    with pytest.raises(TypeError, match='state must be Qobj'):
        qfunc(np.eye(2), xvec, yvec)
    with pytest.raises(TypeError, match='xvec must be array-like'):
        qfunc(ket, 0.0, yvec)
    with pytest.raises(TypeError, match='yvec must be array-like'):
        qfunc(ket, xvec, None)
    with pytest.raises(ValueError, match='must be 1D'):
        qfunc(ket, np.zeros((2, 1)), yvec)
    with pytest.raises(ValueError, match='density matrix'):
        qfunc(ket.dag(), xvec, yvec)
    nonhermitian = Qobj(np.array([[0.5, 0.2j], [0.0, 0.5]], dtype=complex))
    with pytest.raises(ValueError, match='density matrix'):
        qfunc(nonhermitian, xvec, yvec)
    wrong_trace = Qobj(0.25 * np.eye(2))
    with pytest.raises(ValueError, match='density matrix'):
        qfunc(wrong_trace, xvec, yvec)
    tensor_state = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError, match='tensor structure'):
        qfunc(tensor_state, xvec, yvec)
    tiny_memory = QFunc(xvec, yvec, memory=0.0)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        tiny_memory(ket)

def test_spin_q_function_complex_qubit_formula_state_representations_and_mixture_s0_6():
    coefficients = np.array([1.0 + 2j, 2.0 - 1j])
    coefficients /= np.linalg.norm(coefficients)
    ket = Qobj(coefficients[:, None])
    rho = ket2dm(ket)
    theta = np.array([0.0, np.pi / 3.0, np.pi])
    phi = np.array([0.0, 0.4, 1.1])
    q_value, theta_grid, phi_grid = spin_q_function(ket, theta, phi)
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    expected = np.abs(np.cos(expected_theta / 2.0) * coefficients[0] + np.sin(expected_theta / 2.0) * np.exp(-1j * expected_phi) * coefficients[1]) ** 2
    assert theta_grid.shape == (phi.size, theta.size)
    assert phi_grid.shape == (phi.size, theta.size)
    assert np.allclose(theta_grid, expected_theta, atol=0.0, rtol=0.0)
    assert np.allclose(phi_grid, expected_phi, atol=0.0, rtol=0.0)
    assert np.allclose(q_value, expected, atol=2e-12, rtol=2e-12)
    assert np.min(q_value) >= -1e-14
    rho_value, _, _ = spin_q_function(rho, theta, phi)
    bra_value, _, _ = spin_q_function(ket.dag(), theta, phi)
    assert np.allclose(rho_value, q_value, atol=2e-12, rtol=2e-12)
    assert np.allclose(bra_value, q_value, atol=2e-12, rtol=2e-12)
    maximally_mixed = Qobj(np.eye(2) / 2.0)
    mixed_value, _, _ = spin_q_function(maximally_mixed, theta, phi)
    assert np.allclose(mixed_value, 0.5 * np.ones_like(mixed_value), atol=2e-12, rtol=2e-12)

def test_spin_wigner_mixed_constant_poles_periodicity_and_ket_bra_equivalence_s0_7():
    theta = np.linspace(0.0, np.pi, 5)
    phi = np.linspace(0.0, 2.0 * np.pi, 4)
    maximally_mixed = Qobj(np.eye(2) / 2.0)
    mixed_wigner, theta_grid, phi_grid = spin_wigner(maximally_mixed, theta, phi)
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    mixed_constant = 1.0 / np.sqrt(8.0 * np.pi)
    assert mixed_wigner.shape == (phi.size, theta.size)
    assert np.allclose(theta_grid, expected_theta, atol=0.0, rtol=0.0)
    assert np.allclose(phi_grid, expected_phi, atol=0.0, rtol=0.0)
    assert np.allclose(mixed_wigner, mixed_constant * np.ones_like(mixed_wigner), atol=2e-12, rtol=2e-12)
    assert np.isrealobj(mixed_wigner)
    up = basis(2, 0)
    pole_theta = np.array([0.0, np.pi])
    pole_phi = np.array([0.0, 0.4, 1.2])
    pole_wigner, _, _ = spin_wigner(up, pole_theta, pole_phi)
    north = 1.0 / np.sqrt(8.0 * np.pi) + np.sqrt(3.0 / (8.0 * np.pi))
    south = 1.0 / np.sqrt(8.0 * np.pi) - np.sqrt(3.0 / (8.0 * np.pi))
    pole_expected = np.tile(np.array([north, south]), (pole_phi.size, 1))
    assert np.allclose(pole_wigner, pole_expected, atol=2e-11, rtol=2e-11)
    up_density_wigner, _, _ = spin_wigner(ket2dm(up), pole_theta, pole_phi)
    up_bra_wigner, _, _ = spin_wigner(up.dag(), pole_theta, pole_phi)
    assert np.allclose(up_density_wigner, pole_wigner, atol=2e-11, rtol=2e-11)
    assert np.allclose(up_bra_wigner, pole_wigner, atol=2e-11, rtol=2e-11)
    shifted_phi_wigner, _, _ = spin_wigner(up, pole_theta, pole_phi + 2.0 * np.pi)
    assert np.allclose(shifted_phi_wigner, pole_wigner, atol=2e-11, rtol=2e-11)

def test_wigner_transform_single_composite_and_higher_spin_parity_branches_s0_8():
    up = basis(2, 0)
    j = 0.5
    steps = 5
    empty_slice = np.array([''], dtype=str)
    p0 = (1.0 - np.sqrt(3.0)) / 2.0
    p1 = (1.0 + np.sqrt(3.0)) / 2.0
    single = wigner_transform(up, j, fullparity=False, steps=steps, slicearray=empty_slice)
    assert single.shape == (steps, steps)
    assert np.all(np.isfinite(single))
    assert np.isrealobj(single)
    assert np.allclose(single[0, :], p0, atol=2e-11, rtol=2e-11)
    bra_single = wigner_transform(up.dag(), j, fullparity=False, steps=steps, slicearray=empty_slice)
    assert np.allclose(bra_single, single, atol=2e-11, rtol=2e-11)
    x_slice = wigner_transform(up, j, fullparity=False, steps=steps, slicearray=np.array(['x']))
    y_slice = wigner_transform(up, j, fullparity=False, steps=steps, slicearray=np.array(['y']))
    z_slice = wigner_transform(up, j, fullparity=False, steps=steps, slicearray=np.array(['z']))
    assert np.allclose(x_slice[0, :], p1, atol=2e-11, rtol=2e-11)
    assert np.allclose(y_slice[0, :], p1, atol=2e-11, rtol=2e-11)
    assert np.allclose(z_slice[0, :], p0, atol=2e-11, rtol=2e-11)
    composite = tensor(up, up)
    composite_product_parity = wigner_transform(composite, j, fullparity=False, steps=3, slicearray=empty_slice)
    composite_full_parity = wigner_transform(composite, j, fullparity=True, steps=3, slicearray=empty_slice)
    assert composite_product_parity.shape == (3, 3)
    assert composite_full_parity.shape == (3, 3)
    assert np.all(np.isfinite(composite_product_parity))
    assert np.all(np.isfinite(composite_full_parity))
    assert np.allclose(composite_product_parity[0, :], p0 ** 2, atol=2e-11, rtol=2e-11)
    assert np.allclose(composite_full_parity[0, :], (1.0 - np.sqrt(5.0)) / 4.0, atol=2e-11, rtol=2e-11)
    assert not np.allclose(composite_product_parity[0, :], composite_full_parity[0, :], atol=1e-08, rtol=1e-08)
    qutrit = basis(3, 0)
    qutrit_result = wigner_transform(qutrit, 1.0, fullparity=False, steps=4, slicearray=empty_slice)
    expected_qutrit_parity = sum(((2 * ell + 1) * clebsch(1.0, ell, 1.0, -1.0, 0.0, -1.0) for ell in range(3))) / 3.0
    assert qutrit_result.shape == (4, 4)
    assert np.allclose(qutrit_result[0, :], expected_qutrit_parity, atol=2e-11, rtol=2e-11)

def test_angle_slice_applies_x_y_and_z_transformations_exactly_s0_9():
    theta = np.array([[0.2, 0.6], [0.4, 0.9], [0.1, 0.8]], dtype=float)
    phi = np.array([[0.3, 0.7], [0.5, 0.2], [0.8, 0.4]], dtype=float)
    transformed_theta, transformed_phi = _angle_slice(np.array(['x', 'y', 'z'], dtype=str), theta.copy(), phi.copy())
    expected_theta = theta.copy()
    expected_theta[0, :] = np.pi - theta[0, :]
    expected_theta[1, :] = np.pi - theta[1, :]
    expected_phi = phi.copy()
    expected_phi[0, :] = -phi[0, :]
    expected_phi[1, :] = np.pi - phi[1, :]
    expected_phi[2, :] = phi[2, :] + np.pi
    assert np.allclose(transformed_theta, expected_theta, atol=0.0, rtol=0.0)
    assert np.allclose(transformed_phi, expected_phi, atol=0.0, rtol=0.0)

# === Segment 1 ===
import numpy as np
from qutip import Qobj, basis, ket2dm
from qutip.wigner import wigner

def test_wigner_vacuum_analytic_across_methods_and_state_representations_s1_1():
    ket = basis(4, 0)
    rho = ket2dm(ket)
    xvec = np.array([-1.2, -0.35, 0.0, 0.6, 1.25])
    yvec = np.array([-1.0, -0.2, 0.45, 1.1])
    xx, yy = np.meshgrid(xvec, yvec)
    expected = np.exp(-(xx ** 2 + yy ** 2)) / np.pi
    for method in ('iterative', 'laguerre', 'clenshaw'):
        result = wigner(ket, xvec, yvec, method=method)
        assert result.shape == expected.shape
        assert np.all(np.isfinite(result))
        assert np.allclose(result, expected, atol=2e-12, rtol=2e-12)
        assert np.all(result >= -1e-14)
    square_xx, square_yy = np.meshgrid(xvec, xvec)
    square_expected = np.exp(-(square_xx ** 2 + square_yy ** 2)) / np.pi
    square_result = wigner(ket, xvec, xvec, method='clenshaw')
    assert square_result.shape == square_expected.shape
    assert np.allclose(square_result, square_expected, atol=2e-12, rtol=2e-12)
    assert np.allclose(wigner(rho, xvec, yvec, method='clenshaw'), expected, atol=2e-12, rtol=2e-12)
    assert np.allclose(wigner(ket.dag(), xvec, yvec, method='iterative'), expected, atol=2e-12, rtol=2e-12)

def test_wigner_general_complex_state_methods_sparse_and_normalization_s1_2():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=4) + 1j * rng.normal(size=4)
    vector = raw / np.linalg.norm(raw)
    ket = Qobj(vector[:, None])
    rho = ket2dm(ket)
    assert np.isclose(np.trace(rho.full()), 1.0, atol=1e-14)
    xvec = np.linspace(-1.15, 1.25, 6)
    yvec = np.linspace(-1.05, 1.1, 5)
    iterative = wigner(rho, xvec, yvec, method='iterative')
    laguerre = wigner(rho, xvec, yvec, method='laguerre')
    clenshaw = wigner(rho, xvec, yvec, method='clenshaw')
    laguerre_parfor_argument = wigner(rho, xvec, yvec, method='laguerre', parfor=True)
    for result in (iterative, laguerre, clenshaw, laguerre_parfor_argument):
        assert result.shape == (yvec.size, xvec.size)
        assert np.all(np.isfinite(result))
        assert np.isrealobj(result)
    assert np.allclose(iterative, laguerre, atol=2e-11, rtol=2e-11)
    assert np.allclose(iterative, clenshaw, atol=2e-11, rtol=2e-11)
    assert np.allclose(iterative, laguerre_parfor_argument, atol=2e-11, rtol=2e-11)
    rho_sparse = rho.to('csr')
    sparse_clenshaw = wigner(rho_sparse, xvec, yvec, method='clenshaw', sparse=True)
    assert sparse_clenshaw.shape == iterative.shape
    assert np.allclose(sparse_clenshaw, iterative, atol=2e-11, rtol=2e-11)
    xnorm = np.linspace(-4.5, 4.5, 37)
    ynorm = np.linspace(-4.5, 4.5, 37)
    normalized_wigner = wigner(ket, xnorm, ynorm, method='clenshaw', sparse=False)
    integral = np.trapezoid(np.trapezoid(normalized_wigner, xnorm, axis=1), ynorm)
    assert np.isclose(integral, 1.0, atol=2e-05, rtol=2e-05)

def test_wigner_offset_matches_shifted_fock_state_and_handles_fft_offset_s1_3():
    xvec = np.array([-0.9, -0.25, 0.2, 0.85])
    yvec = np.array([-0.8, 0.1, 0.7])
    shifted_fock = basis(2, 1)
    shifted_density = ket2dm(shifted_fock)
    expected = wigner(shifted_fock, xvec, yvec, method='clenshaw')
    for method in ('iterative', 'laguerre'):
        result = wigner(shifted_density, xvec, yvec, method=method)
        assert result.shape == expected.shape
        assert np.allclose(result, expected, atol=2e-11, rtol=2e-11)
    origin = wigner(basis(2, 1), np.array([0.0]), np.array([0.0]), method='iterative')
    assert np.isclose(origin[0, 0], -1.0 / np.pi, atol=2e-12)
    fft_offset_result = wigner(basis(3, 0), np.linspace(-2.0, 2.0, 16), method='fft', offset=1)
    assert isinstance(fft_offset_result, NotImplementedError)
    assert 'offset' in str(fft_offset_result).lower()

# === Segment 2 ===
from importlib import import_module
import numpy as np
import pytest
import scipy.sparse as sp
from qutip import Qobj, basis, ket2dm
from qutip.wigner import wigner, wigner_transform

@pytest.mark.parametrize('function', [wigner, wigner_transform], ids=['wigner', 'wigner_transform'])
def test_wigner_functions_reject_superoperators_s2_1(function):
    channel = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    coordinates = np.linspace(-0.75, 0.75, 5)
    if function is wigner:
        arguments = (channel, coordinates, coordinates)
    else:
        arguments = (channel, 0.5, False, 4, ['l'])
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        function(*arguments)

@pytest.mark.parametrize('fullparity', [False, True])
def test_wigner_transform_mixed_operator_linearity_and_identity_s2_2(fullparity):

    class DensityWithLegacyType(Qobj):

        @property
        def type(self):
            return 'operator'
    rng = np.random.default_rng(42)
    states = [Qobj(rng.normal(size=4) + 1j * rng.normal(size=4), dims=[[2, 2], [1, 1]]).unit() for _ in range(2)]
    probability = 0.37
    rho = probability * ket2dm(states[0]) + (1.0 - probability) * ket2dm(states[1])
    arguments = dict(j=0.5, fullparity=fullparity, steps=4, slicearray=['x', 'z'])
    actual = wigner_transform(DensityWithLegacyType(rho), **arguments)
    expected = probability * wigner_transform(states[0], **arguments) + (1.0 - probability) * wigner_transform(states[1], **arguments)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
    maximally_mixed = DensityWithLegacyType(np.eye(4) / 4.0, dims=[[2, 2], [2, 2]])
    uniform = wigner_transform(maximally_mixed, **arguments)
    np.testing.assert_allclose(uniform, 0.25, rtol=0.0, atol=2e-12)

def test_wigner_fft_preserves_complex_mixture_linearity_and_bra_equivalence_s2_3():
    rng = np.random.default_rng(42)
    states = [Qobj(rng.normal(size=3) + 1j * rng.normal(size=3)).unit() for _ in range(2)]
    xvec = np.linspace(-3.0, 3.0, 12)
    probability = 0.41
    first, first_y = wigner(states[0], xvec, method='fft')
    second, second_y = wigner(states[1], xvec, method='fft')
    rho = probability * ket2dm(states[0]) + (1.0 - probability) * ket2dm(states[1])
    actual, actual_y = wigner(rho, xvec, method='fft')
    np.testing.assert_array_equal(actual_y, first_y)
    np.testing.assert_array_equal(actual_y, second_y)
    np.testing.assert_allclose(actual, probability * first + (1.0 - probability) * second, rtol=2e-12, atol=2e-12)
    bra_result, bra_y = wigner(states[0].dag(), xvec, method='fft')
    np.testing.assert_array_equal(bra_y, first_y)
    np.testing.assert_allclose(bra_result, first, rtol=2e-12, atol=2e-12)

@pytest.mark.parametrize('parallel', [False, True], ids=['serial', 'parallel'])
@pytest.mark.parametrize('offset', [0, 1])
def test_wigner_laguerre_scipy_csr_matches_embedded_dense_s2_4(monkeypatch, parallel, offset):
    wigner_module = import_module('qutip.wigner')

    class ScipyCSRInput:
        """Expose the CSR representation consumed by the supplied helper."""

        def __init__(self, operator):
            self.shape = operator.shape
            self.data = sp.csr_matrix(operator.full())

        def __getitem__(self, index):
            return self.data[index]
    psi = (basis(3, 0) + (0.6 + 0.8j) * basis(3, 2)).unit()
    rho = 0.7 * ket2dm(psi) + 0.3 * ket2dm(basis(3, 0))
    sparse_input = ScipyCSRInput(rho)
    evaluated_rows = []

    def in_process_parallel_map(function, values):
        values = list(values)
        evaluated_rows.extend((value[0] for value in values))
        return [function(value) for value in values]
    monkeypatch.setattr(wigner_module, 'parallel_map', in_process_parallel_map)
    xvec = np.linspace(-1.5, 1.5, 7)
    yvec = np.linspace(-1.0, 1.0, 5)
    g = 1.3
    actual = wigner_module._wigner_laguerre(sparse_input, xvec, yvec, g, parallel, offset=offset)
    embedded = np.zeros((3 + offset, 3 + offset), dtype=complex)
    embedded[offset:, offset:] = rho.full()
    expected = wigner(Qobj(embedded), xvec, yvec, method='clenshaw', g=g)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(actual[2, 3], (-1) ** offset * g ** 2 / (2.0 * np.pi), rtol=2e-12, atol=2e-12)
    assert evaluated_rows == ([0, 1, 2] if parallel else [])

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm
from qutip.wigner import _QFuncCoherentGrid, _wig_laguerre_val, _wigner_clenshaw

def test_wig_laguerre_val_single_coefficient_is_constant_s3_1():
    x = np.array([[0.0, 0.25, 1.0], [2.0, 3.5, 7.0]])
    coefficient = 2.5 - 0.75j
    result = _wig_laguerre_val(3, x, np.array([coefficient]))
    expected = np.full(x.shape, coefficient, dtype=complex)
    np.testing.assert_allclose(result, expected, rtol=0.0, atol=0.0)

def test_qfunc_coherent_grid_start_nonzero_matches_coherent_state_formula_s3_2():
    xvec = np.array([-1.0, 0.25, 1.5])
    yvec = np.array([-0.75, 0.5])
    g = np.sqrt(2.0)
    grid = _QFuncCoherentGrid(xvec, yvec, g)
    first = 3
    result = grid._start(first)
    x, y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    alpha_conj = x - 1j * y
    expected = alpha_conj ** first * np.exp(-0.5 * (x ** 2 + y ** 2))
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-14)
    expected_prefactor = np.exp(-0.5 * (x ** 2 + y ** 2))
    np.testing.assert_allclose(grid.prefactor, expected_prefactor, rtol=0.0, atol=0.0)

def test_wigner_clenshaw_dense_positive_offset_matches_embedded_fock_state_s3_3():
    xvec = np.array([-0.9, -0.2, 0.4, 1.1])
    yvec = np.array([-0.7, 0.1, 0.8])
    rho_array = np.array([[0.55, 0.1 + 0.08j, -0.06 + 0.03j], [0.1 - 0.08j, 0.3, 0.07 - 0.04j], [-0.06 - 0.03j, 0.07 + 0.04j, 0.15]], dtype=complex)
    rho = Qobj(rho_array)
    offset = 2
    shifted = np.zeros((rho.shape[0] + offset, rho.shape[1] + offset), dtype=complex)
    shifted[offset:, offset:] = rho_array
    shifted_rho = Qobj(shifted)
    offset_result = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=offset)
    embedded_result = _wigner_clenshaw(shifted_rho, xvec, yvec, sparse=False, offset=0)
    np.testing.assert_allclose(offset_result, embedded_result, rtol=2e-13, atol=2e-14)
    assert np.isrealobj(offset_result)
    assert np.all(np.isfinite(offset_result))

def test_wigner_clenshaw_sparse_positive_offset_agrees_with_dense_path_s3_4():
    xvec = np.array([-1.0, -0.35, 0.2, 0.85])
    yvec = np.array([-0.6, 0.0, 0.65])
    psi = Qobj(np.array([np.sqrt(0.5), np.sqrt(0.3) * np.exp(0.37j), np.sqrt(0.2) * np.exp(-0.81j)]))
    rho = ket2dm(psi)
    offset = 1
    dense_result = _wigner_clenshaw(rho, xvec, yvec, sparse=False, offset=offset)
    sparse_result = _wigner_clenshaw(rho, xvec, yvec, sparse=True, offset=offset)
    np.testing.assert_allclose(sparse_result, dense_result, rtol=2e-13, atol=2e-14)
