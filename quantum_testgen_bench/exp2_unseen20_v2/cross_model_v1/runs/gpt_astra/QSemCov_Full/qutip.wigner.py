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

# === Segment 4 ===
from math import comb, factorial
import numpy as np
import pytest
from qutip import Qobj, basis, tensor
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform

def test_qsc_r1_spin_q_phase_sensitive_qubit_s4_1():
    """Exercise complex cross terms and verify their observable phase."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    theta = np.array([0.31, 0.84, 1.49, 2.38])
    phi = np.array([-0.73, 0.29, 1.17, 2.41])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    actual, returned_theta, returned_phi = spin_q_function(Qobj(rho), theta, phi)
    rx, ry, rz = (0.48, 0.48 * np.sqrt(3), -0.28)
    expected = 0.5 * (1 + rx * np.sin(theta_grid) * np.cos(phi_grid) + ry * np.sin(theta_grid) * np.sin(phi_grid) + rz * np.cos(theta_grid))
    np.testing.assert_allclose(returned_theta, theta_grid)
    np.testing.assert_allclose(returned_phi, phi_grid)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    cross_term = np.cos(theta_grid / 2) * np.sin(theta_grid / 2) * np.exp(-1j * phi_grid) * rho[1, 0]
    phase = np.pi / 3 - phi_grid
    np.testing.assert_allclose(cross_term.real, 0.24 * np.sin(theta_grid) * np.cos(phase), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(cross_term.imag, 0.24 * np.sin(theta_grid) * np.sin(phase), rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(cross_term.imag)) > 0.1
    reflected = spin_q_function(Qobj(rho), theta, -phi)[0]
    np.testing.assert_allclose(actual - reflected, ry * np.sin(theta_grid) * np.sin(phi_grid), rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(actual - reflected)) > 0.5
    np.testing.assert_allclose(spin_q_function(Qobj(rho.conj()), theta, phi)[0], reflected, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(spin_q_function(Qobj(rho), theta, phi + 2 * np.pi)[0], actual, rtol=1e-12, atol=1e-13)

@pytest.mark.parametrize('dimension', [2, 3, 4])
@pytest.mark.parametrize('representation', ['ket', 'bra', 'mixed'])
def test_qsc_r1_spin_coherent_reference_and_spherical_moments_s4_2(dimension, representation):
    """Check spin Q pointwise and spin Wigner normalization and moments."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    psi /= np.linalg.norm(psi)
    if representation == 'mixed':
        matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
        rho = matrix @ matrix.conj().T
        rho /= np.trace(rho)
        state = Qobj(rho)
    else:
        rho = np.outer(psi, psi.conj())
        state = Qobj(psi)
        if representation == 'bra':
            state = state.dag()
    cos_theta, weights = np.polynomial.legendre.leggauss(6)
    theta = np.arccos(cos_theta)
    phi = 2 * np.pi * np.arange(8) / 8
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    coherent = np.stack([np.sqrt(comb(dimension - 1, index)) * np.cos(theta_grid / 2) ** (dimension - 1 - index) * np.sin(theta_grid / 2) ** index * np.exp(1j * index * phi_grid) for index in range(dimension)], axis=-1)
    expected_q = np.einsum('...i,ij,...j->...', coherent.conj(), rho, coherent)
    np.testing.assert_allclose(expected_q.imag, 0, atol=1e-13)
    actual_q, q_theta, q_phi = spin_q_function(state, theta, phi)
    actual_w, w_theta, w_phi = spin_wigner(state, theta, phi)
    np.testing.assert_allclose(q_theta, theta_grid)
    np.testing.assert_allclose(q_phi, phi_grid)
    np.testing.assert_allclose(w_theta, theta_grid)
    np.testing.assert_allclose(w_phi, phi_grid)
    np.testing.assert_allclose(actual_q, expected_q.real, rtol=1e-11, atol=1e-12)
    assert np.min(actual_q) >= -1e-12
    assert np.max(actual_q) <= 1 + 1e-12

    def integrate(values):
        return np.sum(values * weights[None, :]) * (2 * np.pi / phi.size)
    j = (dimension - 1) / 2
    indices = np.arange(1, dimension)
    j_plus = np.diag(np.sqrt(indices * (dimension - indices)), k=1)
    j_x = (j_plus + j_plus.T) / 2
    j_y = (j_plus - j_plus.T) / 2j
    j_z = np.diag(j - np.arange(dimension))
    spin_expectation = np.array([np.trace(rho @ operator).real for operator in (j_x, j_y, j_z)])
    directions = np.array([np.sin(theta_grid) * np.cos(phi_grid), np.sin(theta_grid) * np.sin(phi_grid), np.cos(theta_grid)])
    np.testing.assert_allclose(integrate(actual_q), 4 * np.pi / dimension, atol=1e-11)
    np.testing.assert_allclose(integrate(actual_w), np.sqrt(4 * np.pi / dimension), atol=1e-11)
    np.testing.assert_allclose(integrate(actual_w ** 2), np.trace(rho @ rho).real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose([integrate(actual_q * component) for component in directions], 4 * np.pi / (dimension * (j + 1)) * spin_expectation, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose([integrate(actual_w * component) for component in directions], np.sqrt(4 * np.pi / (dimension * j * (j + 1))) * spin_expectation, rtol=1e-10, atol=1e-12)
    if dimension == 2:
        bloch = 2 * spin_expectation
        expected_w = (1 + np.sqrt(3) * np.einsum('i,ijk->jk', bloch, directions)) / np.sqrt(8 * np.pi)
        np.testing.assert_allclose(actual_w, expected_w, rtol=1e-11, atol=1e-12)
    angle = 0.47
    unitary = np.diag(np.exp(-1j * angle * np.diag(j_z)))
    rotated_rho = unitary @ rho @ unitary.conj().T
    for function, reference in ((spin_q_function, actual_q), (spin_wigner, actual_w)):
        rotated = function(Qobj(rotated_rho), theta, phi + angle)[0]
        np.testing.assert_allclose(rotated, reference, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('offset', [0, 1])
@pytest.mark.parametrize('representation', ['ket', 'bra', 'mixed'])
@pytest.mark.parametrize('method,sparse', [('iterative', False), ('laguerre', False), ('clenshaw', False), ('clenshaw', True)])
def test_qsc_r1_wigner_fock_polynomial_reference_s4_3(method, sparse, representation, offset):
    """Compare every non-FFT method with an explicit finite Fock sum."""
    rng = np.random.default_rng(42)
    psi = np.array([0.39 + 0.12j, -0.27 + 0.54j, 0.61 - 0.18j])
    psi /= np.linalg.norm(psi)
    if representation == 'mixed':
        matrix = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        rho = matrix @ matrix.conj().T
        rho /= np.trace(rho)
        state = Qobj(rho)
    else:
        rho = np.outer(psi, psi.conj())
        state = Qobj(psi)
        if representation == 'bra':
            state = state.dag()
    if sparse:
        state = state.to('csr')
    x = np.array([-0.83, -0.24, 0.37, 1.13])
    y = np.array([-0.71, 0.19, 0.88])
    g = 1.29
    x_grid, y_grid = np.meshgrid(x, y)
    twice_alpha = g * (x_grid + 1j * y_grid)
    radius_squared = np.abs(twice_alpha) ** 2
    physical_rho = np.zeros((3 + offset, 3 + offset), dtype=complex)
    physical_rho[offset:, offset:] = rho
    expected = np.zeros_like(x_grid)
    for m in range(physical_rho.shape[0]):
        for n in range(m, physical_rho.shape[0]):
            laguerre = sum(((-1) ** power * comb(n, m - power) * radius_squared ** power / factorial(power) for power in range(m + 1)))
            term = physical_rho[m, n] * (-1) ** m * np.sqrt(factorial(m) / factorial(n)) * twice_alpha ** (n - m) * laguerre
            expected += term.real if m == n else 2 * term.real
    expected *= g ** 2 / (2 * np.pi) * np.exp(-radius_squared / 2)
    actual = wigner(state, x, y, method=method, g=g, sparse=sparse, offset=offset)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('representation', ['ket', 'bra', 'mixed'])
def test_qsc_r1_wigner_fft_direct_discrete_fourier_reference_s4_4(representation):
    """Use a direct correlation sum, without FFT or Toeplitz helpers."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi /= np.linalg.norm(psi)
    if representation == 'mixed':
        matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = matrix @ matrix.conj().T
        rho /= np.trace(rho)
        state = Qobj(rho)
    else:
        rho = np.outer(psi, psi.conj())
        state = Qobj(psi)
        if representation == 'bra':
            state = state.dag()
    points = 12
    x = np.linspace(-2.7, 2.7, points)
    g = 1.23
    coordinate = x * g / np.sqrt(2)
    spacing = coordinate[1] - coordinate[0]
    ground = np.exp(-coordinate ** 2 / 2) / np.pi ** 0.25
    oscillator = np.array([ground, np.sqrt(2) * coordinate * ground, (2 * coordinate ** 2 - 1) / np.sqrt(2) * ground, (2 * coordinate ** 3 - 3 * coordinate) / np.sqrt(3) * ground])
    momentum = np.arange(-(points // 2), points // 2) * np.pi / (2 * points * spacing)
    expected = np.zeros((points, points), dtype=complex)
    for position in range(points):
        maximum_lag = min(position, points - 1 - position)
        for lag in range(-maximum_lag, maximum_lag + 1):
            correlation = oscillator[:, position + lag] @ rho @ oscillator[:, position - lag]
            expected[:, position] += correlation * np.exp(-2j * momentum * lag * spacing)
    expected *= g ** 2 / 2 * spacing / np.pi
    expected_y = momentum * np.sqrt(2) / g
    actual, actual_y = wigner(state, x, method='fft', g=g)
    np.testing.assert_allclose(expected.imag, 0, atol=1e-12)
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(actual, expected.real, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('dimension', [2, 3, 4])
@pytest.mark.parametrize('representation', ['ket', 'mixed'])
@pytest.mark.parametrize('precompute_memory', [None, 1.0])
def test_qsc_r1_qfunc_coherent_overlap_reference_s4_5(dimension, representation, precompute_memory):
    """Check iterative and precomputed Husimi Q against <alpha|rho|alpha>."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    psi /= np.linalg.norm(psi)
    if representation == 'mixed':
        matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
        rho = matrix @ matrix.conj().T
        rho /= np.trace(rho)
        state = Qobj(rho)
    else:
        rho = np.outer(psi, psi.conj())
        state = Qobj(psi)
    x = np.array([-0.91, -0.17, 0.43, 1.07])
    y = np.array([-0.73, 0.21, 0.86])
    g = 1.19
    x_grid, y_grid = np.meshgrid(x, y)
    alpha = g / 2 * (x_grid + 1j * y_grid)
    coherent = np.stack([np.exp(-np.abs(alpha) ** 2 / 2) * alpha ** number / np.sqrt(factorial(number)) for number in range(dimension)], axis=-1)
    expected = g ** 2 / (4 * np.pi) * np.einsum('...i,ij,...j->...', coherent.conj(), rho, coherent).real
    actual = qfunc(state, x, y, g=g, precompute_memory=precompute_memory)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)

def test_qsc_r1_qfunc_cache_growth_memory_and_fallback_s4_6():
    """Check cache growth, reuse at smaller dimensions, and memory handling."""
    x = np.array([-0.7, 0.2, 0.9])
    y = np.array([-0.6, 0.4])
    g = 1.31
    evaluator = QFunc(x, y, g=g, memory=1)
    x_grid, y_grid = np.meshgrid(x, y)
    alpha = g / 2 * (x_grid + 1j * y_grid)
    for dimension in (2, 4, 3, 2):
        rng = np.random.default_rng(42 + dimension)
        if dimension == 2:
            psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
            psi /= np.linalg.norm(psi)
            rho = np.outer(psi, psi.conj())
            state = Qobj(psi)
        else:
            matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
            rho = matrix @ matrix.conj().T
            rho /= np.trace(rho)
            state = Qobj(rho)
        coherent = np.stack([np.exp(-np.abs(alpha) ** 2 / 2) * alpha ** number / np.sqrt(factorial(number)) for number in range(dimension)], axis=-1)
        expected = g ** 2 / (4 * np.pi) * np.einsum('...i,ij,...j->...', coherent.conj(), rho, coherent).real
        np.testing.assert_allclose(evaluator(state), expected, rtol=1e-11, atol=1e-12)
        if dimension == 4:
            four_state = state
            four_reference = expected.copy()
    with pytest.raises(MemoryError, match='Refusing to precompute up to 4 basis states'):
        QFunc(x, y, g=g, memory=0)(four_state)
    with pytest.warns(UserWarning, match='Falling back to iterative algorithm'):
        fallback = qfunc(four_state, x, y, g=g, precompute_memory=0)
    np.testing.assert_allclose(fallback, four_reference, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(qfunc(four_state, x, y, g=g, precompute_memory=None), four_reference, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('case,error,message', [('array', TypeError, 'state must be Qobj'), ('bra', ValueError, 'state must be a ket or density matrix'), ('trace', ValueError, 'state must be a ket or density matrix'), ('nonhermitian', ValueError, 'state must be a ket or density matrix'), ('tensor', ValueError, 'state must not have tensor structure')])
def test_qsc_r1_qfunc_invalid_states_s4_7(case, error, message):
    states = {'array': np.array([0.6, 0.8j]), 'bra': Qobj([0.6, 0.8j]).dag(), 'trace': Qobj(np.diag([0.7, 0.7])), 'nonhermitian': Qobj([[0.6, 0.2 + 0.3j], [0.1 - 0.4j, 0.4]]), 'tensor': tensor(Qobj([0.6, 0.8j]), basis(2, 0))}
    x = [-0.3, 0.4]
    y = [-0.5, 0.8]
    for evaluate in (lambda state: qfunc(state, x, y), QFunc(x, y)):
        with pytest.raises(error, match=message):
            evaluate(states[case])

@pytest.mark.parametrize('x,y,error,message', [(0.2, [0.1], TypeError, 'xvec must be array-like'), (None, [0.1], TypeError, 'xvec must be array-like'), ([0.1], 0.2, TypeError, 'yvec must be array-like'), ([0.1], None, TypeError, 'yvec must be array-like'), ([[0.1, 0.2]], [0.1], ValueError, 'xvec and yvec must be 1D'), ([0.1], [[0.1, 0.2]], ValueError, 'xvec and yvec must be 1D')])
def test_qsc_r1_qfunc_invalid_coordinates_s4_8(x, y, error, message):
    with pytest.raises(error, match=message):
        qfunc(basis(2, 0), x, y)
    with pytest.raises(error, match=message):
        QFunc(x, y)

def test_qsc_r1_wigner_invalid_method_and_state_type_s4_9():
    with pytest.raises(TypeError, match='method must be'):
        wigner(Qobj([0.6, 0.8j]), [-0.3, 0.4], [-0.5, 0.8], method='unknown')
    superoperator = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(superoperator, [-0.3, 0.4], [-0.5, 0.8])
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(superoperator, 0.5, False, 3, ['l', 'l'])

@pytest.mark.parametrize('slices', [('l', 'z'), ('x', 'y')])
@pytest.mark.parametrize('fullparity', [False, True])
@pytest.mark.parametrize('representation', ['ket', 'bra'])
def test_qsc_r1_wigner_transform_asymmetric_qubit_kernel_s4_10(slices, fullparity, representation):
    """Check rotations, every slice operation, and both parity choices."""
    psi = np.array([0.31 + 0.17j, -0.22 + 0.43j, 0.57 - 0.19j, 0.24 + 0.37j])
    psi /= np.linalg.norm(psi)
    assert abs(psi[0] * psi[3] - psi[1] * psi[2]) > 0.05
    state = Qobj(psi, dims=[[2, 2], [1, 1]])
    if representation == 'bra':
        state = state.dag()
    if fullparity:
        parity = np.diag([(1 - np.sqrt(5)) / 4] * 3 + [(1 + 3 * np.sqrt(5)) / 4])
    else:
        local_parity = np.diag([(1 - np.sqrt(3)) / 2, (1 + np.sqrt(3)) / 2])
        parity = np.kron(local_parity, local_parity)
    steps = 5
    theta = np.linspace(0, np.pi, steps)
    phi = np.linspace(0, 2 * np.pi, steps)
    expected = np.zeros((steps, steps))
    for theta_index, original_theta in enumerate(theta):
        for phi_index, original_phi in enumerate(phi):
            rotations = []
            for axis in slices:
                angle_theta = original_theta
                angle_phi = original_phi
                if axis == 'x':
                    angle_theta = np.pi - angle_theta
                    angle_phi = -angle_phi
                elif axis == 'y':
                    angle_theta = np.pi - angle_theta
                    angle_phi = np.pi - angle_phi
                elif axis == 'z':
                    angle_phi += np.pi
                cosine = np.cos(angle_theta / 2)
                sine = np.sin(angle_theta / 2)
                rotation_y = np.array([[cosine, sine], [-sine, cosine]])
                rotation_z = np.diag([np.exp(0.5j * angle_phi), np.exp(-0.5j * angle_phi)])
                rotations.append(rotation_z @ rotation_y)
            unitary = np.kron(rotations[0], rotations[1])
            rotated = unitary.conj().T @ psi
            expected[theta_index, phi_index] = np.vdot(rotated, parity @ rotated).real
    actual = wigner_transform(state, 0.5, fullparity, steps, list(slices))
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)

def test_qsc_r1_wigner_transform_spin_one_explicit_kernel_s4_11():
    """Check the higher-spin parity branch with analytic spin-one matrices."""
    psi = np.array([0.41 + 0.13j, -0.27 + 0.59j, 0.48 - 0.31j])
    psi /= np.linalg.norm(psi)
    parity = np.diag([1 / 3 - 1 / np.sqrt(2) + 5 / (3 * np.sqrt(10)), 1 / 3 - 10 / (3 * np.sqrt(10)), 1 / 3 + 1 / np.sqrt(2) + 5 / (3 * np.sqrt(10))])
    j_y = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2)
    steps = 4
    expected = np.zeros((steps, steps))
    for theta_index, theta in enumerate(np.linspace(0, np.pi, steps)):
        rotation_y = np.eye(3) + 1j * np.sin(theta) * j_y + (np.cos(theta) - 1) * (j_y @ j_y)
        for phi_index, phi in enumerate(np.linspace(0, 2 * np.pi, steps)):
            rotation_z = np.diag(np.exp(1j * phi * np.array([1, 0, -1])))
            rotated = (rotation_z @ rotation_y).conj().T @ psi
            expected[theta_index, phi_index] = np.vdot(rotated, parity @ rotated).real
    actual = wigner_transform(Qobj(psi), 1, False, steps, ['l'])
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)

# === Segment 5 ===
import numpy as np
from qutip import Qobj
from qutip.wigner import spin_q_function

def test_qsc_r1_close_spin_q_nonhermitian_qubit_phase_s5_1():
    theta = np.array([0.39, np.pi / 2, 2.21])
    phi = np.array([0.23, np.pi / 2, 2.31, 3 * np.pi / 2])
    data = np.array([[0.37 + 0.11j, 0.26 + 0.43j], [-0.18 + 0.07j, 0.63 - 0.11j]])
    q, returned_theta, returned_phi = spin_q_function(Qobj(data), theta, phi)
    th, ph = np.meshgrid(theta, phi)
    assert q.shape == (phi.size, theta.size)
    np.testing.assert_array_equal(returned_theta, th)
    np.testing.assert_array_equal(returned_phi, ph)
    expected = 0.5 - 0.13 * np.cos(th) + 0.04 * np.sin(th) * np.cos(ph) - 0.18 * np.sin(th) * np.sin(ph)
    np.testing.assert_allclose(q, expected, rtol=1e-12, atol=1e-12)
    interference = np.cos(th / 2) * np.sin(th / 2) * (np.exp(1j * ph) * data[0, 1] + np.exp(-1j * ph) * data[1, 0])
    np.testing.assert_allclose(interference[1, 1], -0.18 + 0.22j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(q[[1, 3], 1], [0.32, 0.68], rtol=1e-12, atol=1e-12)

def test_qsc_r1_close_spin_q_three_halves_complex_coherence_s5_2():
    theta = np.array([0.43, np.pi / 2, 2.17])
    phi = np.array([0.27, np.pi / 6, 1.31, 2.43])
    vector = np.array([0.7 + 0.2j, -0.3 + 0.6j, 0.4 - 0.5j, -0.2 - 0.1j])
    vector /= np.linalg.norm(vector)
    data = np.outer(vector, vector.conj())
    delta = 0.17 + 0.29j
    data[0, 3] += delta
    q, returned_theta, returned_phi = spin_q_function(Qobj(data), theta, phi)
    th, ph = np.meshgrid(theta, phi)
    c, s = (np.cos(th / 2), np.sin(th / 2))
    coherent = np.stack([c ** 3, np.sqrt(3) * c ** 2 * s * np.exp(1j * ph), np.sqrt(3) * c * s ** 2 * np.exp(2j * ph), s ** 3 * np.exp(3j * ph)], axis=-1)
    reference = np.einsum('...i,ij,...j->...', coherent.conj(), data, coherent)
    assert q.shape == (phi.size, theta.size)
    np.testing.assert_array_equal(returned_theta, th)
    np.testing.assert_array_equal(returned_phi, ph)
    np.testing.assert_allclose(q, reference.real, rtol=1e-12, atol=1e-12)
    phase_term = delta * c ** 3 * s ** 3 * np.exp(3j * ph)
    np.testing.assert_allclose(phase_term[1, 1], (-0.29 + 0.17j) / 8, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reference[1, 1].imag, 0.02125, rtol=1e-12, atol=1e-12)
    physical_q = np.abs(np.einsum('...i,i->...', coherent.conj(), vector)) ** 2
    np.testing.assert_allclose(q - physical_q, phase_term.real, rtol=1e-12, atol=1e-12)

# === Segment 6 ===
from math import factorial
import numpy as np
import pytest
from scipy.special import eval_hermite
from qutip import Qobj
from qutip.wigner import _osc_eigen, _psi_wigner_fft, wigner

@pytest.mark.parametrize('container', [list, tuple, np.asarray])
@pytest.mark.parametrize('points', [[-3.25, -1.17, -0.31, 0.0, 0.23, 1.49, 3.8], [0.37]], ids=['nonuniform-grid', 'single-point'])
def test_qsc_r2_osc_eigen_single_level_gaussian_s6_1(points, container):
    """The N=1 early return must contain the normalized vacuum wavefunction."""
    coordinates = container(points)
    original = np.array(coordinates, copy=True)
    x = np.asarray(points, dtype=float)
    actual = _osc_eigen(1, coordinates)
    expected = np.exp(-0.5 * x ** 2) / np.pi ** 0.25
    assert actual.shape == (1, x.size)
    np.testing.assert_allclose(actual[0], expected, rtol=1e-14, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(coordinates), original)

@pytest.mark.parametrize('dimension', [1, 2, 3, 4])
def test_qsc_r2_osc_eigen_matches_normalized_hermite_functions_s6_2(dimension):
    x = np.array([-2.73, -1.21, -0.43, 0.0, 0.19, 0.87, 1.63, 2.91])
    envelope = np.exp(-0.5 * x ** 2) / np.pi ** 0.25
    expected = np.stack([envelope * eval_hermite(n, x) / np.sqrt(2 ** n * factorial(n)) for n in range(dimension)])
    actual = _osc_eigen(dimension, x)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(actual[:1], _osc_eigen(1, x), rtol=1e-14, atol=1e-15)
    parity = (-1.0) ** np.arange(dimension)
    np.testing.assert_allclose(_osc_eigen(dimension, -x), parity[:, None] * actual, rtol=2e-13, atol=2e-14)

@pytest.mark.parametrize('dimension', [1, 2, 3, 4])
def test_qsc_r2_osc_eigen_orthonormality_and_position_matrix_s6_3(dimension):
    """Gauss-Hermite quadrature is exact for these low-order polynomial products."""
    nodes, weights = np.polynomial.hermite.hermgauss(8)
    values = _osc_eigen(dimension, nodes)
    integration_weights = weights * np.exp(nodes ** 2)
    gram = values * integration_weights[None, :] @ values.T
    np.testing.assert_allclose(gram, np.eye(dimension), rtol=2e-13, atol=2e-13)
    position = values * (integration_weights * nodes)[None, :] @ values.T
    expected_position = np.zeros((dimension, dimension))
    for n in range(1, dimension):
        expected_position[n - 1, n] = np.sqrt(n / 2.0)
        expected_position[n, n - 1] = np.sqrt(n / 2.0)
    np.testing.assert_allclose(position, expected_position, rtol=2e-13, atol=2e-13)

@pytest.mark.parametrize('g', [np.sqrt(2.0), 1.37])
@pytest.mark.parametrize('coefficients', [np.array([np.exp(0.71j)]), np.array([0.19, 0.43 * np.exp(0.37j), 0.61 * np.exp(1.11j), 0.73 * np.exp(-0.83j)], dtype=complex)], ids=['single-level-vacuum', 'phase-rich-four-level-state'])
def test_qsc_r2_osc_eigen_fft_integration_against_direct_fourier_sum_s6_4(g, coefficients):
    """Use a finite-grid Fourier oracle, without continuum truncation error."""
    coefficients = coefficients / np.linalg.norm(coefficients)
    x = np.linspace(-3.1, 3.1, 12)
    scaled_x = x * g / np.sqrt(2.0)
    spacing = scaled_x[1] - scaled_x[0]
    size = x.size
    envelope = np.exp(-0.5 * scaled_x ** 2) / np.pi ** 0.25
    analytic_basis = np.stack([envelope * eval_hermite(n, scaled_x) / np.sqrt(2 ** n * factorial(n)) for n in range(coefficients.size)])
    wavefunction = coefficients @ analytic_basis
    momenta = np.arange(-(size // 2), size // 2) * np.pi / (2 * size * spacing)
    expected_y = momenta * np.sqrt(2.0) / g
    expected = np.empty((size, size), dtype=complex)
    for column in range(size):
        max_lag = min(column, size - 1 - column)
        lags = np.arange(-max_lag, max_lag + 1)
        correlations = wavefunction[column - lags].conj() * wavefunction[column + lags]
        phases = np.exp(-2j * momenta[:, None] * spacing * lags[None, :])
        expected[:, column] = 0.5 * g ** 2 * spacing / np.pi * (phases @ correlations)
    np.testing.assert_allclose(expected.imag, 0.0, rtol=0, atol=2e-14)
    actual, actual_y = _psi_wigner_fft(coefficients[:, None], x, g)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual_y, expected_y, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(actual, expected.real, rtol=5e-12, atol=5e-14)
    public_coefficients = np.pad(coefficients, (0, max(0, 2 - coefficients.size)))
    ket = Qobj(public_coefficients[:, None])
    for state in (ket, ket.dag(), ket.proj()):
        public_wigner, public_y = wigner(state, x, method='fft', g=g)
        np.testing.assert_allclose(public_y, expected_y, rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(public_wigner, expected.real, rtol=5e-12, atol=5e-14)
