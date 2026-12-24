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
import importlib
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.special import binom, eval_genlaguerre, factorial
from qutip import Qobj, basis, jmat, ket2dm, tensor
from qutip.wigner import QFunc, _angle_slice, clebsch, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform
wm = importlib.import_module('qutip.wigner')

def test_qsc_noobs_r1_wigner_offset_is_consistent_and_contracts_are_enforced_s4_1():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_matrix = A @ A.conj().T
    rho_matrix = rho_matrix / np.trace(rho_matrix)
    rho = Qobj(rho_matrix, dims=[[3], [3]])
    xvec = np.array([-0.52, 0.11, 0.79])
    yvec = np.array([-0.63, 0.27, 0.84])
    g = 1.17
    offset = 1
    X, Y = np.meshgrid(xvec, yvec)
    alpha = 0.5 * g * (X + 1j * Y)
    B = 4.0 * np.abs(alpha) ** 2
    expected = np.zeros_like(B, dtype=float)
    for m in range(3):
        m_phys = m + offset
        expected += np.real(rho_matrix[m, m] * (-1) ** m_phys * eval_genlaguerre(m_phys, 0, B))
        for n in range(m + 1, 3):
            n_phys = n + offset
            expected += 2.0 * np.real(rho_matrix[m, n] * (-1) ** m_phys * (2.0 * alpha) ** (n_phys - m_phys) * np.sqrt(factorial(m_phys) / factorial(n_phys)) * eval_genlaguerre(m_phys, n_phys - m_phys, B))
    expected *= 0.5 * g ** 2 * np.exp(-B / 2.0) / np.pi
    iterative = wigner(rho, xvec, yvec, method='iterative', g=g, offset=offset)
    laguerre = wigner(rho, xvec, yvec, method='laguerre', g=g, offset=offset)
    clenshaw = wigner(rho, xvec, yvec, method='clenshaw', g=g, offset=offset)
    sparse_clenshaw = wigner(rho, xvec, yvec, method='clenshaw', g=g, sparse=True, offset=offset)
    np.testing.assert_allclose(iterative, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(laguerre, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(clenshaw, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sparse_clenshaw, expected, rtol=1e-06, atol=1e-07)
    unshifted = wigner(rho, xvec, yvec, method='iterative', g=g, offset=0)
    assert np.max(np.abs(iterative - unshifted)) > 1e-08
    with pytest.raises(TypeError, match='method must be either'):
        wigner(rho, xvec, yvec, method='not-a-wigner-method')
    super_qobj = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(super_qobj, xvec, yvec)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape((-1, 1)), dims=[[2], [1]])
    unsupported = wigner(ket, np.linspace(-2.0, 2.0, 8), method='fft', offset=1)
    assert isinstance(unsupported, NotImplementedError)
    assert 'does not currently' in str(unsupported)
    assert "'offset'" in str(unsupported)

def test_qsc_noobs_r1_fft_paths_and_oscillator_eigenfunctions_are_quantitative_s4_2():
    pnts = np.array([-0.31, 0.18, 0.74])
    osc = wm._osc_eigen(3, pnts)
    expected_osc = np.zeros((3, pnts.size))
    expected_osc[0] = np.exp(-pnts ** 2 / 2.0) / np.pi ** 0.25
    expected_osc[1] = np.sqrt(2.0) * pnts * expected_osc[0]
    expected_osc[2] = np.sqrt(2.0 / 2.0) * pnts * expected_osc[1] - np.sqrt(1.0 / 2.0) * expected_osc[0]
    np.testing.assert_allclose(osc, expected_osc, rtol=1e-12, atol=1e-13)
    osc_one = wm._osc_eigen(1, pnts)
    np.testing.assert_allclose(osc_one, expected_osc[:1], rtol=1e-12, atol=1e-13)
    psi = np.array([0.31 + 0.12j, -0.47 + 0.22j, 0.71 - 0.29j], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape((-1, 1)), dims=[[3], [1]])
    xvec = np.linspace(-3.0, 3.0, 12)
    g = 1.23
    private_w, private_y = wm._psi_wigner_fft(ket.full(), xvec, g)
    public_w, public_y = wigner(ket, xvec, method='fft', g=g)
    np.testing.assert_allclose(public_w, private_w, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(public_y, private_y, rtol=1e-12, atol=1e-12)
    assert np.isrealobj(public_w)
    assert np.all(np.isfinite(public_w))
    assert np.max(np.abs(public_w)) > 1e-08
    bra_w, bra_y = wigner(ket.dag(), xvec, method='fft', g=g)
    np.testing.assert_allclose(bra_w, public_w, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bra_y, public_y, rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_matrix = A @ A.conj().T
    rho_matrix = rho_matrix / np.trace(rho_matrix)
    rho = Qobj(rho_matrix, dims=[[3], [3]])
    fourier_w, fourier_y = wm._wigner_fourier(rho, xvec, g)
    evals, evecs = np.linalg.eigh(rho_matrix)
    expected_w = np.zeros_like(fourier_w)
    expected_y = None
    for idx, value in enumerate(evals):
        state_w, state_y = wm._psi_wigner_fft(evecs[:, idx].reshape((-1, 1)), xvec, g)
        expected_w += value * state_w
        if expected_y is None:
            expected_y = state_y
    np.testing.assert_allclose(fourier_w, expected_w, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fourier_y, expected_y, rtol=1e-12, atol=1e-12)
    public_oper_w, public_oper_y = wigner(rho, xvec, method='fft', g=g)
    np.testing.assert_allclose(public_oper_w, expected_w, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(public_oper_y, expected_y, rtol=1e-12, atol=1e-12)
    xpsi = np.array([[0.2 + 0.1j, -0.3 + 0.4j, 0.7 - 0.2j, 0.1 + 0.5j]], dtype=complex)
    direct_fft, direct_p = wm._wigner_fft(xpsi, np.linspace(-1.5, 1.5, 4))
    assert direct_fft.shape == (4, 4)
    assert direct_p.shape == (4,)
    assert np.isrealobj(direct_fft)
    assert np.all(np.isfinite(direct_fft))
    assert np.max(np.abs(direct_fft)) > 1e-08

def test_qsc_noobs_r1_wigner_transform_matches_explicit_rotated_parity_s4_3():
    psi_vector = np.array([0.23 + 0.11j, -0.41 + 0.19j, 0.37 - 0.52j, 0.61 + 0.08j], dtype=complex)
    psi_vector /= np.linalg.norm(psi_vector)
    psi = Qobj(psi_vector.reshape((-1, 1)), dims=[[2, 2], [1, 1]])
    j = 0.5
    steps = 3
    slicearray = np.array(['x', 'y'], dtype=str)
    base_theta = np.linspace(0.0, np.pi, steps)
    base_phi = np.linspace(0.0, 2.0 * np.pi, steps)
    theta = np.vstack([base_theta, base_theta])
    phi = np.vstack([base_phi, base_phi])
    theta, phi = _angle_slice(slicearray, theta.copy(), phi.copy())
    parity_one = np.eye(2) - np.sqrt(3.0) * np.diag([1.0, -1.0])
    parity_one /= 2.0
    lambda_four = np.sqrt(2.0 / (4.0 * 3.0)) * np.eye(4)
    lambda_four[-1, -1] = -np.sqrt(2.0 * 3.0 / 4.0)
    parity_full = (np.eye(4) - np.sqrt(3.0 * 4.0 * 5.0 / 2.0) * lambda_four) / 4.0
    parity_product = np.kron(parity_one, parity_one)
    expected_product = np.zeros((steps, steps))
    expected_full = np.zeros((steps, steps))
    rho_matrix = np.outer(psi_vector, psi_vector.conj())
    for t in range(steps):
        for p in range(steps):
            rotations = []
            for particle in range(2):
                rz = la.expm(1j * phi[particle, p] * jmat(j, 'z').full())
                ry = la.expm(1j * theta[particle, t] * jmat(j, 'y').full())
                rotations.append(rz @ ry)
            unitary = np.kron(rotations[0], rotations[1])
            kernel_product = unitary @ parity_product @ unitary.conj().T
            kernel_full = unitary @ parity_full @ unitary.conj().T
            expected_product[t, p] = np.trace(rho_matrix @ kernel_product).real
            expected_full[t, p] = np.trace(rho_matrix @ kernel_full).real
    actual_product = wigner_transform(psi, j, False, steps, slicearray)
    actual_full = wigner_transform(psi, j, True, steps, slicearray)
    np.testing.assert_allclose(actual_product, expected_product, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_full, expected_full, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(actual_product - actual_full)) > 1e-08

def test_qsc_noobs_r1_spin_private_kernels_and_angle_slicing_are_exact_s4_4():
    theta = np.array([[0.11, 0.27, 0.49], [0.61, 0.83, 1.07], [1.23, 1.47, 1.71], [1.91, 2.13, 2.37]])
    phi = np.array([[0.13, 0.31, 0.57], [0.73, 0.91, 1.19], [1.37, 1.61, 1.89], [2.07, 2.29, 2.51]])
    theta_original = theta.copy()
    phi_original = phi.copy()
    labels = np.array(['x', 'y', 'z', 'none'], dtype=str)
    sliced_theta, sliced_phi = _angle_slice(labels, theta.copy(), phi.copy())
    expected_theta = theta_original.copy()
    expected_phi = phi_original.copy()
    expected_theta[0] = np.pi - theta_original[0]
    expected_phi[0] = -phi_original[0]
    expected_theta[1] = np.pi - theta_original[1]
    expected_phi[1] = np.pi - phi_original[1]
    expected_phi[2] = phi_original[2] + np.pi
    np.testing.assert_allclose(sliced_theta, expected_theta, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(sliced_phi, expected_phi, rtol=0.0, atol=0.0)
    lambda_three = wm._lambda_f(3)
    expected_lambda_three = np.sqrt(1.0 / 3.0) * np.eye(3)
    expected_lambda_three[-1, -1] = -np.sqrt(4.0 / 3.0)
    np.testing.assert_allclose(lambda_three, expected_lambda_three, rtol=1e-12, atol=1e-13)
    parity_half = wm._parity(2, 0.5)
    expected_parity_half = (np.eye(2) - np.sqrt(3.0) * np.diag([1.0, -1.0])) / 2.0
    np.testing.assert_allclose(parity_half, expected_parity_half, rtol=1e-12, atol=1e-13)
    parity_spin_one = wm._parity(3, 1.0)
    expected_spin_one = np.zeros((3, 3))
    for n in np.arange(-1.0, 2.0, 1.0):
        value = sum(((2.0 * ell + 1.0) * clebsch(1.0, ell, 1.0, n, 0.0, n) for ell in range(3)))
        expected_spin_one[int(n + 1.0), int(n + 1.0)] = value
    expected_spin_one /= 3.0
    np.testing.assert_allclose(parity_spin_one, expected_spin_one, rtol=1e-12, atol=1e-13)
    theta_value = 0.37
    phi_value = 0.73
    rotation = wm._rotation_matrix(theta_value, phi_value, 0.5)
    expected_rotation = la.expm(1j * phi_value * jmat(0.5, 'z').full()) @ la.expm(1j * theta_value * jmat(0.5, 'y').full())
    np.testing.assert_allclose(rotation, expected_rotation, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(rotation.conj().T @ rotation, np.eye(2), rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(rotation.imag)) > 1e-08
    assert np.max(np.abs(rotation - np.eye(2))) > 1e-08
    theta_pair = np.array([0.37, 0.73])
    phi_pair = np.array([0.41, 1.07])
    rotations = [wm._rotation_matrix(theta_pair[i], phi_pair[i], 0.5) for i in range(2)]
    unitary = np.kron(rotations[0], rotations[1])
    kernel_product = wm._kernelsu2(theta_pair, phi_pair, 2, 0.5, parity_half, False)
    expected_product = unitary @ np.kron(parity_half, parity_half) @ unitary.conj().T
    np.testing.assert_allclose(kernel_product, expected_product, rtol=1e-12, atol=1e-13)
    parity_four = wm._parity(4, 0.5)
    kernel_full = wm._kernelsu2(theta_pair, phi_pair, 2, 0.5, parity_four, True)
    expected_full = unitary @ parity_four @ unitary.conj().T
    np.testing.assert_allclose(kernel_full, expected_full, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(kernel_product - kernel_full)) > 1e-08

def test_qsc_noobs_r1_spin_q_function_matches_explicit_coherent_state_sum_s4_5():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho_matrix = np.outer(psi, psi.conj())
    rho = Qobj(rho_matrix, dims=[[2], [2]])
    ket = Qobj(psi.reshape((-1, 1)), dims=[[2], [1]])
    theta = np.array([0.0, 0.37, np.pi / 2.0, np.pi])
    phi = np.array([0.11, 0.73, 1.29, 2.01])
    actual, THETA, PHI = spin_q_function(rho, theta, phi)
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    expected = np.zeros_like(expected_theta, dtype=complex)
    j = 0.5
    data = rho_matrix
    for m1 in np.arange(-j, j + 1):
        expected += binom(2.0 * j, j + m1) * np.cos(expected_theta / 2.0) ** (2.0 * (j + m1)) * np.sin(expected_theta / 2.0) ** (2.0 * (j - m1)) * data[int(j - m1), int(j - m1)]
        for m2 in np.arange(m1 + 1, j + 1):
            expected += np.sqrt(binom(2.0 * j, j + m1)) * np.sqrt(binom(2.0 * j, j + m2)) * np.cos(expected_theta / 2.0) ** (2.0 * j + m1 + m2) * np.sin(expected_theta / 2.0) ** (2.0 * j - m1 - m2) * (np.exp(1j * (m1 - m2) * expected_phi) * data[int(j - m1), int(j - m2)] + np.exp(1j * (m2 - m1) * expected_phi) * data[int(j - m2), int(j - m1)])
    np.testing.assert_allclose(actual, expected.real, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(THETA, expected_theta, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(PHI, expected_phi, rtol=0.0, atol=0.0)
    ket_result = spin_q_function(ket, theta, phi)[0]
    np.testing.assert_allclose(ket_result, actual, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(actual[:, 0], np.full(phi.size, rho_matrix[0, 0].real), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(actual[:, -1], np.full(phi.size, rho_matrix[-1, -1].real), rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(actual[2, :] - actual[0, :])) > 1e-08

def test_qsc_noobs_r1_spin_wigner_matches_multipole_oracle_and_mixed_limit_s4_6():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho_matrix = np.outer(psi, psi.conj())
    rho = Qobj(rho_matrix, dims=[[2], [2]])
    theta = np.array([0.23, 0.71])
    phi = np.array([0.17, 0.83, 1.61])
    actual, THETA, PHI = spin_wigner(rho, theta, phi)
    expected_theta, expected_phi = np.meshgrid(theta, phi)
    expected = np.zeros_like(expected_theta, dtype=complex)
    j = 0.5
    data = rho_matrix
    for k in range(int(2.0 * j) + 1):
        for q in np.arange(-k, k + 1):
            coefficient = 0j
            for m1 in np.arange(-j, j + 1):
                for m2 in np.arange(-j, j + 1):
                    exponent = int(round(2.0 * j - k - m1 - m2))
                    coefficient += (-1) ** exponent * np.sqrt((2.0 * k + 1.0) / (2.0 * j + 1.0)) * clebsch(j, k, j, -m1, q, -m2) * data[int(j - m1), int(j - m2)]
            expected += coefficient * wm.sph_harm_y(k, q, expected_theta, expected_phi)
    np.testing.assert_allclose(actual, expected.real, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(THETA, expected_theta, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(PHI, expected_phi, rtol=0.0, atol=0.0)
    mixed = Qobj(np.eye(2) / 2.0, dims=[[2], [2]])
    mixed_wigner = spin_wigner(mixed, theta, phi)[0]
    expected_mixed = np.full((phi.size, theta.size), 1.0 / np.sqrt(8.0 * np.pi))
    np.testing.assert_allclose(mixed_wigner, expected_mixed, rtol=1e-11, atol=1e-12)
    private_rho_kq = wm._rho_kq(rho, 0.5, 1, 1)
    expected_rho_kq = 0j
    for m1 in np.arange(-j, j + 1):
        for m2 in np.arange(-j, j + 1):
            exponent = int(round(2.0 * j - 1.0 - m1 - m2))
            expected_rho_kq += (-1) ** exponent * np.sqrt(3.0 / 2.0) * clebsch(0.5, 1, 0.5, -m1, 1, -m2) * rho_matrix[int(j - m1), int(j - m2)]
    np.testing.assert_allclose(private_rho_kq, expected_rho_kq, rtol=1e-12, atol=1e-13)

# === Segment 5 ===
import importlib
import warnings
from types import SimpleNamespace
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import eval_genlaguerre, factorial
from qutip import Qobj, basis, tensor
from qutip.wigner import QFunc, qfunc, wigner
wm = importlib.import_module('qutip.wigner')

def test_qsc_noobs_r1_wigner_methods_match_first_principles_complex_oracle_s5_1():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_matrix = A @ A.conj().T
    rho_matrix /= np.trace(rho_matrix)
    rho = Qobj(rho_matrix, dims=[[3], [3]])
    xvec = np.array([-0.43, 0.17, 0.81])
    yvec = np.array([-0.71, 0.09, 0.58])
    g = 1.3
    X, Y = np.meshgrid(xvec, yvec)
    alpha = 0.5 * g * (X + 1j * Y)
    B = 4.0 * np.abs(alpha) ** 2
    expected = np.zeros_like(B, dtype=float)
    for m in range(3):
        expected += np.real(rho_matrix[m, m] * (-1) ** m * eval_genlaguerre(m, 0, B))
        for n in range(m + 1, 3):
            expected += 2.0 * np.real(rho_matrix[m, n] * (-1) ** m * (2.0 * alpha) ** (n - m) * np.sqrt(factorial(m) / factorial(n)) * eval_genlaguerre(m, n - m, B))
    expected *= 0.5 * g ** 2 * np.exp(-B / 2.0) / np.pi
    iterative = wigner(rho, xvec, yvec, method='iterative', g=g)
    laguerre = wigner(rho, xvec, yvec, method='laguerre', g=g)
    clenshaw = wigner(rho, xvec, yvec, method='clenshaw', g=g)
    clenshaw_sparse_path = wigner(rho, xvec, yvec, method='clenshaw', g=g, sparse=True)
    for result in (iterative, laguerre, clenshaw, clenshaw_sparse_path):
        np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    sparse_rho = Qobj(sp.csr_matrix(rho_matrix), dims=[[3], [3]])
    sparse_laguerre = wigner(sparse_rho, xvec, yvec, method='laguerre', g=g)
    np.testing.assert_allclose(sparse_laguerre, expected, rtol=1e-06, atol=1e-07)
    sparse_parallel = wigner(sparse_rho, xvec, yvec, method='laguerre', g=g, parfor=True)
    np.testing.assert_allclose(sparse_parallel, expected, rtol=1e-06, atol=1e-07)
    psi = np.array([0.31 + 0.12j, -0.47 + 0.22j, 0.71 - 0.29j], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape((-1, 1)), dims=[[3], [1]])
    ket_result = wigner(ket, xvec, yvec, method='clenshaw', g=g)
    bra_result = wigner(ket.dag(), xvec, yvec, method='clenshaw', g=g)
    np.testing.assert_allclose(ket_result, bra_result, rtol=1e-06, atol=1e-07)
    with pytest.raises(TypeError):
        wigner(ket, xvec, method='iterative', g=g)
    explicit_y_result = wigner(ket, xvec, xvec, method='iterative', g=g)
    pure_rho = np.outer(psi, psi.conj())
    for grid_y, results in ((yvec, (ket_result, bra_result)), (xvec, (explicit_y_result,))):
        pure_X, pure_Y = np.meshgrid(xvec, grid_y)
        pure_alpha = 0.5 * g * (pure_X + 1j * pure_Y)
        pure_B = 4.0 * np.abs(pure_alpha) ** 2
        pure_expected = np.zeros_like(pure_B, dtype=float)
        for m in range(psi.size):
            pure_expected += np.real(pure_rho[m, m] * (-1) ** m * eval_genlaguerre(m, 0, pure_B))
            for n in range(m + 1, psi.size):
                pure_expected += 2.0 * np.real(pure_rho[m, n] * (-1) ** m * (2.0 * pure_alpha) ** (n - m) * np.sqrt(factorial(m) / factorial(n)) * eval_genlaguerre(m, n - m, pure_B))
        pure_expected *= 0.5 * g ** 2 * np.exp(-pure_B / 2.0) / np.pi
        for result in results:
            np.testing.assert_allclose(result, pure_expected, rtol=1e-06, atol=1e-07)
    conjugated = Qobj(rho_matrix.conj(), dims=[[3], [3]])
    conjugated_result = wigner(conjugated, xvec, yvec, method='clenshaw', g=g)
    assert np.max(np.abs(clenshaw - conjugated_result)) > 1e-08

def test_qsc_noobs_r1_qfunc_coherent_grid_and_cache_have_exact_values_s5_2():
    xvec = np.array([-0.41, 0.18, 0.73])
    yvec = np.array([-0.27, 0.36])
    g = 1.3
    grid = wm._QFuncCoherentGrid(xvec, yvec, g)
    X, Y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    expected_grid = X - 1j * Y
    expected_prefactor = np.exp(-0.5 * (X * X + Y * Y))
    np.testing.assert_allclose(grid.grid, expected_grid, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(grid.prefactor, expected_prefactor, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(grid._start(0), expected_prefactor, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(grid._start(2), expected_grid ** 2 * expected_prefactor, rtol=1e-12, atol=1e-13)
    exact = grid(0, 3, cutoff=170)
    expected_exact = np.stack([expected_prefactor, expected_grid * expected_prefactor, expected_grid ** 2 * expected_prefactor / np.sqrt(2.0)], axis=2)
    np.testing.assert_allclose(exact, expected_exact, rtol=1e-12, atol=1e-13)
    cutoff_result = grid(0, 4, cutoff=2)
    expected_cutoff = np.empty(expected_grid.shape + (4,), dtype=complex)
    expected_cutoff[:, :, 0] = expected_prefactor
    expected_cutoff[:, :, 1] = expected_grid * expected_prefactor
    for n in (2, 3):
        expected_cutoff[:, :, n] = (expected_grid * np.exp(0.5) * n ** (-0.5)) ** n * ((2.0 * n + 1.0 / 3.0) * np.pi) ** (-0.25) * expected_prefactor
    np.testing.assert_allclose(cutoff_result, expected_cutoff, rtol=1e-12, atol=1e-13)
    qfunc_object = QFunc(xvec, yvec, g=g, memory=1.0, cutoff=6)
    alphas_two = qfunc_object._alphas(2)
    alphas_one = qfunc_object._alphas(1)
    alphas_three = qfunc_object._alphas(3)
    assert qfunc_object._current_size == 3
    assert qfunc_object._cache.shape == (yvec.size, xvec.size, 3)
    np.testing.assert_allclose(alphas_one, alphas_two[:, :, :1], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(alphas_three[:, :, :2], alphas_two, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(alphas_two, expected_exact[:, :, :2], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(alphas_three, expected_exact, rtol=1e-12, atol=1e-13)
    tiny_memory = QFunc(xvec, yvec, g=g, memory=1e-12)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        tiny_memory._alphas(1)

def test_qsc_noobs_r1_qfunc_matches_coherent_overlap_and_all_dispatch_paths_s5_3():
    xvec = np.array([-0.43, 0.16, 0.79])
    yvec = np.array([-0.32, 0.27])
    g = 1.27
    psi = np.array([0.23 + 0.17j, -0.51 + 0.08j, 0.61 - 0.37j], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi.reshape((-1, 1)), dims=[[3], [1]])
    X, Y = np.meshgrid(0.5 * g * xvec, 0.5 * g * yvec)
    coherent_grid = X - 1j * Y
    prefactor = np.exp(-0.5 * (X * X + Y * Y))
    coefficients = 0.5 * g * psi / np.sqrt(factorial(np.arange(psi.size)))
    expected_q = np.abs(np.polyval(coefficients[::-1], coherent_grid) * prefactor) ** 2 / np.pi
    public_q = qfunc(ket, xvec, yvec, g=g, precompute_memory=0.0, cutoff=10)
    np.testing.assert_allclose(public_q, expected_q, rtol=1e-12, atol=1e-13)
    alpha_grid = wm._QFuncCoherentGrid(xvec, yvec, g)
    iterative_single = wm._qfunc_iterative_single(psi, alpha_grid, g, cutoff=10)
    np.testing.assert_allclose(iterative_single, expected_q * np.pi, rtol=1e-12, atol=1e-13)
    cutoff_one = wm._qfunc_iterative_single(psi, alpha_grid, g, cutoff=1)
    idx = np.arange(1, psi.size)
    asym_coefficients = psi[idx] * 0.5 * g * ((2.0 * idx + 1.0 / 3.0) * np.pi) ** (-0.25)
    asym_grid = coherent_grid[:, :, None] * np.exp(0.5) * idx[None, None, :] ** (-0.5)
    expected_cutoff_one = np.abs(prefactor * (0.5 * g * psi[0] + np.sum(asym_grid ** idx[None, None, :] * asym_coefficients[None, None, :], axis=2))) ** 2
    np.testing.assert_allclose(cutoff_one, expected_cutoff_one, rtol=1e-12, atol=1e-13)
    qfunc_object = QFunc(xvec, yvec, g=g, memory=1.0, cutoff=10)
    qfunc_object_ket = qfunc_object(ket)
    np.testing.assert_allclose(qfunc_object_ket, expected_q, rtol=1e-12, atol=1e-13)
    rng = np.random.default_rng(42)
    random_matrix = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_matrix = random_matrix @ random_matrix.conj().T
    rho_matrix /= np.trace(rho_matrix)
    rho = Qobj(rho_matrix, dims=[[3], [3]])
    precomputed = qfunc(rho, xvec, yvec, g=g, precompute_memory=1024.0, cutoff=10)
    with pytest.warns(UserWarning, match='Falling back to iterative algorithm'):
        iterative = qfunc(rho, xvec, yvec, g=g, precompute_memory=0.0, cutoff=10)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        no_precompute = qfunc(rho, xvec, yvec, g=g, precompute_memory=None, cutoff=10)
    assert len(recorded) == 0
    direct_object = QFunc(xvec, yvec, g=g, memory=1024.0, cutoff=10)(rho)
    orders = np.arange(rho_matrix.shape[0])
    coherent_bras = prefactor[:, :, None] * coherent_grid[:, :, None] ** orders / np.sqrt(factorial(orders))
    expected_rho_q = 0.25 * g ** 2 / np.pi * np.einsum('...i,ij,...j->...', coherent_bras, rho_matrix, coherent_bras.conj()).real
    for result in (precomputed, iterative, no_precompute, direct_object):
        np.testing.assert_allclose(result, expected_rho_q, rtol=1e-10, atol=1e-11)
        assert np.all(result >= -1e-12)
    with pytest.raises(TypeError, match='state must be Qobj'):
        wm._qfunc_check_state(np.eye(2))
    with pytest.raises(ValueError, match='ket or density matrix'):
        wm._qfunc_check_state(Qobj(np.diag([0.4, 0.4]), dims=[[2], [2]]))
    with pytest.raises(ValueError, match='ket or density matrix'):
        wm._qfunc_check_state(Qobj(np.array([[0.5, 0.2j], [0.1, 0.5]], dtype=complex), dims=[[2], [2]]))
    tensor_ket = tensor(basis(2, 0), basis(2, 1))
    with pytest.raises(ValueError, match='must not have tensor structure'):
        wm._qfunc_check_state(tensor_ket)
    np.testing.assert_allclose(wm._qfunc_check_coordinates([-0.2, 0.4], [0.1, 0.8])[0], np.array([-0.2, 0.4]), rtol=0.0, atol=0.0)
    with pytest.raises(TypeError, match='xvec must be array-like'):
        wm._qfunc_check_coordinates(0.2, yvec)
    with pytest.raises(TypeError, match='yvec must be array-like'):
        wm._qfunc_check_coordinates(xvec, None)
    with pytest.raises(ValueError, match='must be 1D'):
        wm._qfunc_check_coordinates(np.zeros((1, 3)), yvec)

# === Segment 6 ===
import math
import warnings
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import eval_genlaguerre, eval_hermite
from qutip import Qobj, tensor
from qutip.wigner import QFunc, _angle_slice, _osc_eigen, _wig_laguerre_val, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform

@pytest.mark.parametrize('dimension,offset', [(4, 0), (3, 1), (2, 2)])
@pytest.mark.parametrize('method,sparse', [('iterative', False), ('laguerre', False), ('clenshaw', False), ('clenshaw', True)])
def test_qsc_noobs_r2_wigner_complex_density_fock_polynomial_oracle_s6_1(dimension, offset, method, sparse):
    rng = np.random.default_rng(42 + dimension)
    a = rng.normal(size=(dimension, dimension))
    a = a + 1j * rng.normal(size=(dimension, dimension))
    density = a @ a.conj().T
    density /= np.trace(density)
    x = np.array([-1.13, -0.37, 0.0, 0.28, 0.91])
    y = np.array([-0.82, -0.19, 0.43, 1.07])
    g = 1.37
    xx, yy = np.meshgrid(x, y)
    z = g * (xx + 1j * yy)
    radius_squared = np.abs(z) ** 2
    expected = np.zeros_like(xx)
    for row in range(dimension):
        m = row + offset
        for column in range(row, dimension):
            n = column + offset
            laguerre = sum(((-1) ** power * math.comb(n, m - power) * radius_squared ** power / math.factorial(power) for power in range(m + 1)))
            kernel = (-1) ** m * math.sqrt(math.factorial(m) / math.factorial(n)) * z ** (n - m) * laguerre
            term = np.real(density[row, column] * kernel)
            expected += term if row == column else 2 * term
    expected *= g ** 2 / (2 * np.pi) * np.exp(-radius_squared / 2)
    state = Qobj(density).to('CSR' if sparse else 'Dense')
    actual = wigner(state, x, y, method=method, g=g, sparse=sparse, offset=offset)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    if offset:
        embedded = np.pad(density, ((offset, 0), (offset, 0)))
        embedded_result = wigner(Qobj(embedded), x, y, method=method, g=g, sparse=sparse)
        np.testing.assert_allclose(actual, embedded_result, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('method', ['iterative', 'laguerre', 'clenshaw'])
def test_qsc_noobs_r2_wigner_phase_sensitive_ket_bra_and_conjugation_s6_2(method):
    vector = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    ket = Qobj(vector)
    density = np.outer(vector, vector.conj())
    x = np.array([-0.93, -0.21, 0.0, 0.46, 1.12])
    y = np.array([-0.77, -0.14, 0.38, 0.89])
    g = 1.21
    xx, yy = np.meshgrid(x, y)
    radius_squared = g ** 2 * (xx ** 2 + yy ** 2)
    envelope = g ** 2 / (2 * np.pi) * np.exp(-radius_squared / 2)
    diagonal = density[0, 0].real + density[1, 1].real * (radius_squared - 1)
    interference = 2 * g * (density[0, 1].real * xx - density[0, 1].imag * yy)
    expected = envelope * (diagonal + interference)
    for state in (ket, ket.dag(), Qobj(density), np.exp(0.73j) * ket):
        actual = wigner(state, x, y, method=method, g=g)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    conjugated_expected = envelope * (diagonal + 2 * g * (density[0, 1].real * xx + density[0, 1].imag * yy))
    conjugated = wigner(Qobj(density.conj()), x, y, method=method, g=g)
    reflected = wigner(ket, x, -y, method=method, g=g)
    np.testing.assert_allclose(conjugated, conjugated_expected, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(conjugated, reflected, rtol=1e-12, atol=1e-13)

@pytest.mark.parametrize('order', [0, 1, 3])
@pytest.mark.parametrize('length', [1, 2, 4])
def test_qsc_noobs_r2_complex_laguerre_series_oracle_s6_3(order, length):
    coefficients = np.array([0.31 + 0.47j, -0.63 + 0.19j, 0.28 - 0.72j, -0.11 - 0.36j])[:length]
    points = np.array([[0.0, 0.17, 0.91], [1.38, 2.73, 5.1]])
    expected = np.zeros_like(points, dtype=complex)
    for n, coefficient in enumerate(coefficients):
        normalization = math.sqrt(math.factorial(n) * math.factorial(order) / math.factorial(n + order))
        expected += coefficient * (-1) ** n * normalization * eval_genlaguerre(n, order, points)
    actual = _wig_laguerre_val(order, points, coefficients)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('dimension', [1, 2, 4])
def test_qsc_noobs_r2_oscillator_eigenfunctions_hermite_oracle_s6_4(dimension):
    points = np.array([-2.1, -0.83, -0.17, 0.0, 0.39, 1.24, 2.3])
    expected = np.stack([np.exp(-points ** 2 / 2) * eval_hermite(n, points) / (np.pi ** 0.25 * math.sqrt(2 ** n * math.factorial(n))) for n in range(dimension)])
    actual = _osc_eigen(dimension, points)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)

@pytest.mark.parametrize('representation', ['ket', 'bra', 'mixed'])
@pytest.mark.parametrize('g', [0.91, np.sqrt(2)])
def test_qsc_noobs_r2_fft_wigner_direct_discrete_correlation_oracle_s6_5(representation, g):
    dimension = 4
    rng = np.random.default_rng(42)
    if representation == 'mixed':
        a = rng.normal(size=(dimension, dimension))
        a = a + 1j * rng.normal(size=(dimension, dimension))
        density = a @ a.conj().T
        density /= np.trace(density)
        state = Qobj(density)
    else:
        vector = np.array([0.27, 0.49 * np.exp(0.37j), 0.63 * np.exp(-0.81j), 0.41 * np.exp(1.19j)])
        vector /= np.linalg.norm(vector)
        density = np.outer(vector, vector.conj())
        state = Qobj(vector)
        if representation == 'bra':
            state = state.dag()
    x = np.linspace(-3.1, 3.1, 12)
    scaled_x = x * g / np.sqrt(2)
    dx = scaled_x[1] - scaled_x[0]
    count = len(x)
    momenta = np.arange(-count // 2, count // 2) * np.pi / (2 * count * dx)
    expected_y = momenta * np.sqrt(2) / g
    oscillator = np.stack([np.exp(-scaled_x ** 2 / 2) * eval_hermite(n, scaled_x) / (np.pi ** 0.25 * math.sqrt(2 ** n * math.factorial(n))) for n in range(dimension)])
    expected = np.empty((count, count))
    for column in range(count):
        reach = min(column, count - 1 - column)
        shifts = np.arange(-reach, reach + 1)
        correlations = np.array([oscillator[:, column + shift] @ density @ oscillator[:, column - shift] for shift in shifts])
        phases = np.exp(-2j * np.outer(momenta, shifts * dx))
        expected[:, column] = g ** 2 / 2 * dx / np.pi * (phases @ correlations).real
    actual, actual_y = wigner(state, x, method='fft', g=g)
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=2e-12)

def test_qsc_noobs_r2_wigner_rejects_invalid_method_and_superoperator_s6_6():
    state = Qobj([0.6, 0.8 * np.exp(0.61j)])
    coordinates = np.array([-0.7, 0.0, 0.9])
    with pytest.raises(TypeError, match='method must be either'):
        wigner(state, coordinates, coordinates, method='not-a-method')
    superoperator = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(superoperator, coordinates, coordinates)

@pytest.mark.parametrize('dimension', [2, 3, 4])
@pytest.mark.parametrize('representation', ['ket', 'mixed'])
def test_qsc_noobs_r2_qfunc_coherent_state_matrix_element_oracle_s6_7(dimension, representation):
    rng = np.random.default_rng(42 + dimension)
    if representation == 'ket':
        vector = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
        vector /= np.linalg.norm(vector)
        density = np.outer(vector, vector.conj())
        state = Qobj(vector)
    else:
        a = rng.normal(size=(dimension, dimension))
        a = a + 1j * rng.normal(size=(dimension, dimension))
        density = a @ a.conj().T
        density /= np.trace(density)
        state = Qobj(density)
    x = np.array([-1.03, -0.26, 0.0, 0.47, 1.18])
    y = np.array([-0.91, -0.13, 0.34, 0.82])
    g = 1.37
    xx, yy = np.meshgrid(x, y)
    alpha = g / 2 * (xx + 1j * yy)
    coherent_bra = np.stack([np.exp(-np.abs(alpha) ** 2 / 2) * alpha.conj() ** n / math.sqrt(math.factorial(n)) for n in range(dimension)], axis=-1)
    expected = g ** 2 / (4 * np.pi) * np.einsum('...i,ij,...j->...', coherent_bra, density, coherent_bra.conj()).real
    results = [qfunc(state, x, y, g=g, precompute_memory=None), qfunc(state, x.tolist(), y.tolist(), g=g, precompute_memory=1), QFunc(x, y, g=g, memory=1)(state)]
    for actual in results:
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
        assert np.min(actual) >= -1e-14
    conjugated = qfunc(Qobj(density.conj()), x, y, g=g, precompute_memory=None)
    reflected = qfunc(state, x, -y, g=g, precompute_memory=None)
    np.testing.assert_allclose(conjugated, reflected, rtol=1e-11, atol=1e-13)

@pytest.mark.parametrize('cutoff', [170, 2, 3])
def test_qsc_noobs_r2_qfunc_cache_growth_reuse_and_cutoff_boundary_s6_8(cutoff):
    x = np.array([-0.87, -0.16, 0.42, 1.09])
    y = np.array([-0.72, 0.23, 0.91])
    g = 1.63
    xx, yy = np.meshgrid(x, y)
    alpha = g / 2 * (xx + 1j * yy)
    cached = QFunc(x, y, g=g, memory=1, cutoff=cutoff)
    for dimension in (2, 3, 4, 2):
        rng = np.random.default_rng(42 + dimension)
        vector = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
        vector /= np.linalg.norm(vector)
        a = rng.normal(size=(dimension, dimension))
        a = a + 1j * rng.normal(size=(dimension, dimension))
        mixed = a @ a.conj().T
        mixed /= np.trace(mixed)
        effective_factorials = np.array([float(math.factorial(n)) if n < cutoff else np.sqrt((2 * n + 1 / 3) * np.pi) * (n / np.e) ** n for n in range(dimension)])
        coherent_bra = np.stack([np.exp(-np.abs(alpha) ** 2 / 2) * alpha.conj() ** n / np.sqrt(effective_factorials[n]) for n in range(dimension)], axis=-1)
        for state, density in ((Qobj(vector), np.outer(vector, vector.conj())), (Qobj(mixed), mixed)):
            expected = g ** 2 / (4 * np.pi) * np.einsum('...i,ij,...j->...', coherent_bra, density, coherent_bra.conj()).real
            np.testing.assert_allclose(cached(state), expected, rtol=1e-11, atol=1e-13)
            iterative = qfunc(state, x, y, g=g, precompute_memory=None, cutoff=cutoff)
            np.testing.assert_allclose(iterative, expected, rtol=1e-11, atol=1e-13)

@pytest.mark.parametrize('memory_boundary', ['zero', 'exact_requirement'])
def test_qsc_noobs_r2_qfunc_memory_fallback_warning_and_values_s6_9(memory_boundary):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    density = a @ a.conj().T
    density /= np.trace(density)
    state = Qobj(density)
    x = np.array([-0.8, -0.1, 0.4, 1.1])
    y = np.array([-0.6, 0.2, 0.9])
    g = 1.19
    required = 3 * x.size * y.size * 16 / 1024 ** 2
    memory = 0 if memory_boundary == 'zero' else required
    xx, yy = np.meshgrid(x, y)
    alpha = g / 2 * (xx + 1j * yy)
    coherent_bra = np.stack([np.exp(-np.abs(alpha) ** 2 / 2) * alpha.conj() ** n / math.sqrt(math.factorial(n)) for n in range(3)], axis=-1)
    expected = g ** 2 / (4 * np.pi) * np.einsum('...i,ij,...j->...', coherent_bra, density, coherent_bra.conj()).real
    with pytest.warns(UserWarning, match='Falling back to iterative algorithm due to lack of memory'):
        actual = qfunc(state, x, y, g=g, precompute_memory=memory)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        silent_result = qfunc(state, x, y, g=g, precompute_memory=None)
    assert len(caught) == 0
    np.testing.assert_allclose(silent_result, expected, rtol=1e-11, atol=1e-13)

def test_qsc_noobs_r2_qfunc_memory_failure_preserves_usable_cache_s6_10():
    x = np.array([-0.8, -0.2, 0.5, 1.0])
    y = np.array([-0.7, 0.3, 0.9])
    g = 1.31
    per_basis_mb = x.size * y.size * 16 / 1024 ** 2
    cached = QFunc(x, y, g=g, memory=3 * per_basis_mb)
    xx, yy = np.meshgrid(x, y)
    alpha = g / 2 * (xx + 1j * yy)
    for dimension in (2, 3, 4, 2, 3):
        rng = np.random.default_rng(42 + dimension)
        a = rng.normal(size=(dimension, dimension))
        a = a + 1j * rng.normal(size=(dimension, dimension))
        density = a @ a.conj().T
        density /= np.trace(density)
        state = Qobj(density)
        if dimension == 4:
            with pytest.raises(MemoryError, match='Refusing to precompute up to 4 basis states'):
                cached(state)
            continue
        coherent_bra = np.stack([np.exp(-np.abs(alpha) ** 2 / 2) * alpha.conj() ** n / math.sqrt(math.factorial(n)) for n in range(dimension)], axis=-1)
        expected = g ** 2 / (4 * np.pi) * np.einsum('...i,ij,...j->...', coherent_bra, density, coherent_bra.conj()).real
        np.testing.assert_allclose(cached(state), expected, rtol=1e-11, atol=1e-13)
    with pytest.raises(MemoryError, match='Refusing to precompute up to 2 basis states'):
        QFunc(x, y, memory=0)(Qobj([0.6, 0.8j]))

@pytest.mark.parametrize('implementation', ['function', 'cached'])
@pytest.mark.parametrize('invalid_kind,exception,message', [('array', TypeError, 'state must be Qobj'), ('bra', ValueError, 'state must be a ket or density matrix'), ('nonhermitian', ValueError, 'state must be a ket or density matrix'), ('wrong_trace', ValueError, 'state must be a ket or density matrix'), ('tensor_ket', ValueError, 'state must not have tensor structure'), ('tensor_density', ValueError, 'state must not have tensor structure')])
def test_qsc_noobs_r2_qfunc_state_validation_s6_11(implementation, invalid_kind, exception, message):
    vector = np.array([0.6, 0.8 * np.exp(0.73j)])
    ket = Qobj(vector)
    if invalid_kind == 'array':
        invalid = vector
    elif invalid_kind == 'bra':
        invalid = ket.dag()
    elif invalid_kind == 'nonhermitian':
        invalid = Qobj([[0.6, 0.21 + 0.17j], [0.04 - 0.09j, 0.4]])
    elif invalid_kind == 'wrong_trace':
        invalid = Qobj(np.eye(2))
    else:
        other = Qobj([np.sqrt(0.3), np.sqrt(0.7) * np.exp(-0.39j)])
        invalid = tensor(ket, other)
        if invalid_kind == 'tensor_density':
            invalid = invalid.proj()
    x = [-0.7, 0.2, 0.9]
    y = [-0.4, 0.6]
    with pytest.raises(exception, match=message):
        if implementation == 'function':
            qfunc(invalid, x, y)
        else:
            QFunc(x, y)(invalid)

@pytest.mark.parametrize('implementation', ['function', 'cached'])
@pytest.mark.parametrize('x,y,exception,message', [(None, [0.2], TypeError, 'xvec must be array-like'), (0.3, [0.2], TypeError, 'xvec must be array-like'), ([0.2], None, TypeError, 'yvec must be array-like'), ([0.2], -0.3, TypeError, 'yvec must be array-like'), ([[0.1, 0.2]], [0.3], ValueError, 'xvec and yvec must be 1D'), ([0.1], [[0.2], [0.3]], ValueError, 'xvec and yvec must be 1D')])
def test_qsc_noobs_r2_qfunc_coordinate_validation_s6_12(implementation, x, y, exception, message):
    with pytest.raises(exception, match=message):
        if implementation == 'function':
            qfunc(Qobj([0.6, 0.8j]), x, y)
        else:
            QFunc(x, y)

@pytest.mark.parametrize('dimension', [2, 3, 4])
@pytest.mark.parametrize('representation', ['pure', 'mixed'])
def test_qsc_noobs_r2_spin_q_binomial_coherent_state_oracle_s6_13(dimension, representation):
    rng = np.random.default_rng(42 + dimension)
    if representation == 'pure':
        vector = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
        vector /= np.linalg.norm(vector)
        density = np.outer(vector, vector.conj())
        ket = Qobj(vector)
        states = [ket, ket.dag(), Qobj(density)]
    else:
        a = rng.normal(size=(dimension, dimension))
        a = a + 1j * rng.normal(size=(dimension, dimension))
        density = a @ a.conj().T
        density /= np.trace(density)
        states = [Qobj(density)]
    theta = np.array([0.0, 0.37, 1.14, 2.29, np.pi])
    phi = np.array([0.0, 0.43, 1.31, 3.72, 2 * np.pi])
    tt, pp = np.meshgrid(theta, phi)
    coherent = np.stack([math.sqrt(math.comb(dimension - 1, n)) * np.cos(tt / 2) ** (dimension - 1 - n) * np.sin(tt / 2) ** n * np.exp(1j * n * pp) for n in range(dimension)], axis=-1)
    expected = np.einsum('...i,ij,...j->...', coherent.conj(), density, coherent).real
    for state in states:
        actual, actual_theta, actual_phi = spin_q_function(state, theta, phi)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
        np.testing.assert_array_equal(actual_theta, tt)
        np.testing.assert_array_equal(actual_phi, pp)
        np.testing.assert_allclose(actual[0], actual[-1], rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(actual[:, 0], density[0, 0].real, atol=1e-13)
        np.testing.assert_allclose(actual[:, -1], density[-1, -1].real, atol=1e-13)

@pytest.mark.parametrize('representation', ['pure', 'mixed'])
def test_qsc_noobs_r2_spin_wigner_qubit_bloch_vector_oracle_s6_14(representation):
    vector = np.array([0.6, 0.8 * np.exp(0.73j)])
    pure_density = np.outer(vector, vector.conj())
    if representation == 'pure':
        density = pure_density
        ket = Qobj(vector)
        states = [ket, ket.dag(), Qobj(density)]
    else:
        other = np.array([np.sqrt(0.37), np.sqrt(0.63) * np.exp(-1.17j)])
        density = 0.61 * pure_density + 0.39 * np.outer(other, other.conj())
        states = [Qobj(density)]
    theta = np.array([0.0, 0.29, 0.87, 1.63, 2.41, np.pi])
    phi = np.array([0.0, 0.43, 1.19, 2.78, 4.33, 2 * np.pi])
    tt, pp = np.meshgrid(theta, phi)
    bloch = np.array([2 * density[0, 1].real, -2 * density[0, 1].imag, (density[0, 0] - density[1, 1]).real])
    projection = bloch[0] * np.sin(tt) * np.cos(pp) + bloch[1] * np.sin(tt) * np.sin(pp) + bloch[2] * np.cos(tt)
    expected = (1 + np.sqrt(3) * projection) / np.sqrt(8 * np.pi)
    for state in states:
        actual, actual_theta, actual_phi = spin_wigner(state, theta, phi)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
        np.testing.assert_array_equal(actual_theta, tt)
        np.testing.assert_array_equal(actual_phi, pp)

@pytest.mark.parametrize('dimension', [2, 3, 4])
def test_qsc_noobs_r2_spin_spherical_normalization_and_hilbert_schmidt_isometry_s6_15(dimension):
    rng = np.random.default_rng(42 + dimension)
    densities = []
    for _ in range(2):
        a = rng.normal(size=(dimension, dimension))
        a = a + 1j * rng.normal(size=(dimension, dimension))
        density = a @ a.conj().T
        densities.append(density / np.trace(density))
    cos_theta, theta_weights = np.polynomial.legendre.leggauss(5)
    theta = np.arccos(cos_theta)
    phi = 2 * np.pi * np.arange(9) / 9
    weights = theta_weights[None, :] * (2 * np.pi / phi.size)
    wigners = []
    for density in densities:
        state = Qobj(density)
        w, _, _ = spin_wigner(state, theta, phi)
        q, _, _ = spin_q_function(state, theta, phi)
        wigners.append(w)
        np.testing.assert_allclose(np.sum(w * weights), np.sqrt(4 * np.pi / dimension), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(np.sum(q * weights), 4 * np.pi / dimension, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(np.sum(w * w * weights), np.trace(density @ density).real, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.sum(wigners[0] * wigners[1] * weights), np.trace(densities[0] @ densities[1]).real, rtol=1e-11, atol=1e-12)
    uniform, _, _ = spin_wigner(Qobj(np.eye(dimension) / dimension), theta, phi)
    np.testing.assert_allclose(uniform, np.full_like(uniform, 1 / np.sqrt(4 * np.pi * dimension)), rtol=1e-11, atol=1e-13)

@pytest.mark.parametrize('dimension', [3, 4])
@pytest.mark.parametrize('function', [spin_q_function, spin_wigner])
def test_qsc_noobs_r2_spin_azimuthal_covariance_and_conjugation_s6_16(dimension, function):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(dimension, dimension))
    a = a + 1j * rng.normal(size=(dimension, dimension))
    density = a @ a.conj().T
    density /= np.trace(density)
    theta = np.array([0.19, 0.73, 1.42, 2.17, 2.91])
    phi = np.array([-0.43, 0.21, 1.19, 2.37, 4.81])
    angle = 0.61
    j = (dimension - 1) / 2
    magnetic_numbers = j - np.arange(dimension)
    rotation = np.diag(np.exp(-1j * angle * magnetic_numbers))
    rotated_density = rotation @ density @ rotation.conj().T
    rotated, _, _ = function(Qobj(rotated_density), theta, phi)
    shifted, _, _ = function(Qobj(density), theta, phi - angle)
    np.testing.assert_allclose(rotated, shifted, rtol=1e-11, atol=1e-12)
    conjugated, _, _ = function(Qobj(density.conj()), theta, phi)
    reflected, _, _ = function(Qobj(density), theta, -phi)
    np.testing.assert_allclose(conjugated, reflected, rtol=1e-11, atol=1e-12)

def test_qsc_noobs_r2_angle_slice_all_axis_keys_and_physical_involution_s6_17():
    theta = np.array([[0.11, 0.43, 1.27], [0.29, 0.81, 2.13], [0.37, 1.19, 2.71], [0.53, 1.47, 2.91]])
    phi = np.array([[-0.31, 0.72, 2.13], [0.19, 1.37, 3.91], [-0.47, 2.29, 5.13], [0.61, 2.73, 4.87]])
    labels = np.array(['x', 'y', 'z', 'l'])
    expected_theta = theta.copy()
    expected_theta[:2] = np.pi - theta[:2]
    expected_phi = phi.copy()
    expected_phi[0] = -phi[0]
    expected_phi[1] = np.pi - phi[1]
    expected_phi[2] = phi[2] + np.pi
    actual_theta, actual_phi = _angle_slice(labels, theta.copy(), phi.copy())
    np.testing.assert_allclose(actual_theta, expected_theta, atol=1e-14)
    np.testing.assert_allclose(actual_phi, expected_phi, atol=1e-14)
    twice_theta, twice_phi = _angle_slice(labels, actual_theta.copy(), actual_phi.copy())
    np.testing.assert_allclose(twice_theta, theta, atol=1e-14)
    np.testing.assert_allclose(np.exp(1j * twice_phi), np.exp(1j * phi), atol=1e-14)

@pytest.mark.parametrize('fullparity', [False, True])
@pytest.mark.parametrize('slices', [('l', 'x'), ('y', 'z')])
def test_qsc_noobs_r2_two_qubit_wigner_transform_explicit_kernel_s6_18(fullparity, slices):
    vector = np.array([0.45, 0.2 * np.exp(0.37j), 0.5 * np.exp(-0.71j), 0.7 * np.exp(1.19j)])
    vector /= np.linalg.norm(vector)
    ket = Qobj(vector, dims=[[2, 2], [1, 1]])
    steps = 5
    theta = np.linspace(0, np.pi, steps)
    phi = np.linspace(0, 2 * np.pi, steps)
    if fullparity:
        parity = (1 - np.sqrt(5)) / 4 * np.eye(4)
        parity[-1, -1] += np.sqrt(5)
    else:
        single_parity = np.diag([(1 - np.sqrt(3)) / 2, (1 + np.sqrt(3)) / 2])
        parity = np.kron(single_parity, single_parity)
    expected = np.empty((steps, steps))
    for t, base_theta in enumerate(theta):
        for p, base_phi in enumerate(phi):
            rotations = []
            for label in slices:
                local_theta, local_phi = (base_theta, base_phi)
                if label == 'x':
                    local_theta = np.pi - base_theta
                    local_phi = -base_phi
                elif label == 'y':
                    local_theta = np.pi - base_theta
                    local_phi = np.pi - base_phi
                elif label == 'z':
                    local_phi = base_phi + np.pi
                c = np.cos(local_theta / 2)
                s = np.sin(local_theta / 2)
                z_rotation = np.diag([np.exp(0.5j * local_phi), np.exp(-0.5j * local_phi)])
                y_rotation = np.array([[c, s], [-s, c]])
                rotations.append(z_rotation @ y_rotation)
            rotation = np.kron(rotations[0], rotations[1])
            kernel = rotation @ parity @ rotation.conj().T
            expected[t, p] = np.vdot(vector, kernel @ vector).real
    for state in (ket, ket.dag()):
        actual = wigner_transform(state, j=0.5, fullparity=fullparity, steps=steps, slicearray=list(slices))
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('fullparity', [False, True])
def test_qsc_noobs_r2_spin_one_wigner_transform_analytic_parity_s6_19(fullparity):
    vector = np.array([0.39, 0.57 * np.exp(0.73j), 0.71 * np.exp(-1.11j)])
    vector /= np.linalg.norm(vector)
    ket = Qobj(vector)
    jz = np.diag([1.0, 0.0, -1.0])
    jy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=complex) / np.sqrt(2)
    parity = np.eye(3) / 3 - jz / np.sqrt(2) + np.sqrt(10) / 6 * (3 * jz @ jz - 2 * np.eye(3))
    steps = 4
    theta = np.linspace(0, np.pi, steps)
    phi = np.linspace(0, 2 * np.pi, steps)
    expected = np.empty((steps, steps))
    for t, polar in enumerate(theta):
        for p, azimuth in enumerate(phi):
            rotation = expm(1j * azimuth * jz) @ expm(1j * polar * jy)
            kernel = rotation @ parity @ rotation.conj().T
            expected[t, p] = np.vdot(vector, kernel @ vector).real
    actual = wigner_transform(ket, j=1, fullparity=fullparity, steps=steps, slicearray=['l'])
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
