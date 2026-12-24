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
import warnings
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import eval_hermite
from qutip import Qobj, tensor
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform

def _qsc_r1_state(dimension, kind, seed=42):
    """Return a deterministic public-API input and its density matrix."""
    rng = np.random.default_rng(seed)
    if kind == 'mixed':
        matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
        density = matrix @ matrix.conj().T
        density /= np.trace(density)
        return (Qobj(density), density)
    vector = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    vector /= np.linalg.norm(vector)
    density = np.outer(vector, vector.conj())
    ket = Qobj(vector)
    if kind == 'bra':
        return (ket.dag(), density)
    if kind == 'density':
        return (Qobj(density), density)
    return (ket, density)

def _qsc_r1_husimi_reference(density, xvec, yvec, g):
    """Coherent-state expectation using explicit Fock coefficients."""
    x, y = np.meshgrid(xvec, yvec)
    alpha = 0.5 * g * (x + 1j * y)
    coherent = np.stack([np.exp(-0.5 * np.abs(alpha) ** 2) * alpha ** n / np.sqrt(float(factorial(n))) for n in range(density.shape[0])], axis=-1)
    expectation = np.einsum('...i,ij,...j->...', coherent.conj(), density, coherent)
    return g ** 2 / (4 * np.pi) * expectation.real

def _qsc_r1_fock_wigner_reference(density, xvec, yvec, g, offset=0):
    """Finite Fock expansion with explicit Laguerre polynomial sums."""
    x, y = np.meshgrid(xvec, yvec)
    z = g * (x + 1j * y)
    radius = np.abs(z) ** 2
    result = np.zeros_like(radius)
    for row in range(density.shape[0]):
        m = row + offset
        for column in range(row, density.shape[1]):
            n = column + offset
            polynomial = sum(((-1) ** k * comb(n, m - k) * radius ** k / factorial(k) for k in range(m + 1)))
            dyad = (-1) ** m * np.sqrt(factorial(m) / factorial(n)) * z ** (n - m) * polynomial
            contribution = density[row, column] * dyad
            result += contribution.real if row == column else 2 * contribution.real
    return g ** 2 / (2 * np.pi) * np.exp(-0.5 * radius) * result

@pytest.mark.parametrize('kind', ['ket', 'bra', 'density'])
def test_qsc_r1_spin_q_nonzero_imaginary_phase_interference_s4_1(kind):
    """Priority PCV obligation: complex phase products affect Q."""
    phase = np.pi / 3
    vector = np.array([0.6, 0.8 * np.exp(1j * phase)], dtype=complex)
    density = np.outer(vector, vector.conj())
    ket = Qobj(vector)
    state = {'ket': ket, 'bra': ket.dag(), 'density': Qobj(density)}[kind]
    theta = np.array([0.37, 0.91, 1.63, 2.4])
    phi = np.array([-0.73, 0.19, 0.83, 1.71, 2.6])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    cosine = np.cos(theta_grid / 2)
    sine = np.sin(theta_grid / 2)
    phase_term = cosine * sine * np.exp(-1j * phi_grid) * density[1, 0]
    np.testing.assert_allclose(phase_term.real, 0.48 * cosine * sine * np.cos(phase - phi_grid), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(phase_term.imag, 0.48 * cosine * sine * np.sin(phase - phi_grid), rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(phase_term.imag)) > 0.1
    expected = 0.36 * cosine ** 2 + 0.64 * sine ** 2 + 0.96 * cosine * sine * np.cos(phase - phi_grid)
    actual, returned_theta, returned_phi = spin_q_function(state, theta, phi)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(returned_theta, theta_grid)
    np.testing.assert_allclose(returned_phi, phi_grid)
    conjugated, _, _ = spin_q_function(Qobj(density.conj()), theta, phi)
    expected_conjugated = 0.36 * cosine ** 2 + 0.64 * sine ** 2 + 0.96 * cosine * sine * np.cos(phase + phi_grid)
    np.testing.assert_allclose(conjugated, expected_conjugated, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(actual - conjugated)) > 0.1

@pytest.mark.parametrize('dimension', [2, 3, 4])
@pytest.mark.parametrize('kind', ['ket', 'bra', 'mixed'])
def test_qsc_r1_spin_q_matches_coherent_state_expectation_s4_2(dimension, kind):
    state, density = _qsc_r1_state(dimension, kind)
    theta = np.array([0.23, 0.79, 1.41, 2.52])
    phi = np.array([-0.61, 0.17, 0.94, 1.83, 2.71])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    degree = dimension - 1
    coherent = np.stack([np.sqrt(float(comb(degree, n))) * np.cos(theta_grid / 2) ** (degree - n) * np.sin(theta_grid / 2) ** n * np.exp(1j * n * phi_grid) for n in range(dimension)], axis=-1)
    expected = np.einsum('...i,ij,...j->...', coherent.conj(), density, coherent)
    actual, returned_theta, returned_phi = spin_q_function(state, theta, phi)
    np.testing.assert_allclose(expected.imag, 0, atol=1e-13)
    np.testing.assert_allclose(actual, expected.real, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(returned_theta, theta_grid)
    np.testing.assert_allclose(returned_phi, phi_grid)
    assert np.min(actual) >= -1e-12
    assert np.max(actual) <= 1 + 1e-12

@pytest.mark.parametrize('kind', ['ket', 'bra', 'mixed'])
def test_qsc_r1_spin_wigner_qubit_matches_bloch_formula_s4_3(kind):
    state, density = _qsc_r1_state(2, kind)
    theta = np.array([0, 0.37, 1.13, 2.2, np.pi])
    phi = np.array([-0.73, 0.21, 0.89, 1.73, 2.61])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    bloch_x = 2 * density[0, 1].real
    bloch_y = -2 * density[0, 1].imag
    bloch_z = (density[0, 0] - density[1, 1]).real
    projection = bloch_x * np.sin(theta_grid) * np.cos(phi_grid) + bloch_y * np.sin(theta_grid) * np.sin(phi_grid) + bloch_z * np.cos(theta_grid)
    expected = (1 + np.sqrt(3) * projection) / np.sqrt(8 * np.pi)
    actual, returned_theta, returned_phi = spin_wigner(state, theta, phi)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(returned_theta, theta_grid)
    np.testing.assert_allclose(returned_phi, phi_grid)

@pytest.mark.parametrize('dimension', [2, 3, 4])
@pytest.mark.parametrize('kind', ['ket', 'mixed'])
def test_qsc_r1_spin_sphere_integrals_and_rotation_covariance_s4_4(dimension, kind):
    state, density = _qsc_r1_state(dimension, kind)
    other, other_density = _qsc_r1_state(dimension, 'mixed', seed=73)
    nodes, weights = np.polynomial.legendre.leggauss(6)
    theta = np.arccos(nodes)
    phi = 0.17 + 2 * np.pi * np.arange(8) / 8
    sphere_weights = weights[None, :] * (2 * np.pi / 8)
    values, _, _ = spin_wigner(state, theta, phi)
    other_values, _, _ = spin_wigner(other, theta, phi)
    np.testing.assert_allclose(np.sum(values * sphere_weights), np.sqrt(4 * np.pi / dimension), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.sum(values ** 2 * sphere_weights), np.trace(density @ density).real, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.sum(values * other_values * sphere_weights), np.trace(density @ other_density).real, rtol=1e-11, atol=1e-12)
    q_values, _, _ = spin_q_function(state, theta, phi)
    np.testing.assert_allclose(dimension / (4 * np.pi) * np.sum(q_values * sphere_weights), 1, rtol=1e-11, atol=1e-12)
    angle = 0.47
    magnetic_numbers = (dimension - 1) / 2 - np.arange(dimension)
    z_rotation = np.diag(np.exp(-1j * angle * magnetic_numbers))
    rotated_z = Qobj(z_rotation @ density @ z_rotation.conj().T)
    raising = np.diag(np.sqrt(np.arange(1, dimension) * np.arange(dimension - 1, 0, -1)), 1)
    jy = (raising - raising.T) / 2j
    y_rotation = expm(-1j * angle * jy)
    rotated_y = Qobj(y_rotation @ density @ y_rotation.conj().T)
    polar, azimuthal = (0.83, 0.37)
    nx = np.sin(polar) * np.cos(azimuthal)
    ny = np.sin(polar) * np.sin(azimuthal)
    nz = np.cos(polar)
    cosine, sine = (np.cos(angle), np.sin(angle))
    reference_polar = np.arccos(np.clip(sine * nx + cosine * nz, -1, 1))
    reference_azimuthal = np.arctan2(ny, cosine * nx - sine * nz)
    for function in (spin_q_function, spin_wigner):
        actual = function(rotated_z, theta, phi)[0]
        expected = function(state, theta, phi - angle)[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        actual = function(Qobj(density.conj()), theta, phi)[0]
        expected = function(state, theta, -phi)[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        actual = function(rotated_y, [polar], [azimuthal])[0]
        expected = function(state, [reference_polar], [reference_azimuthal])[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize(('method', 'sparse'), [('iterative', False), ('laguerre', False), ('clenshaw', False), ('clenshaw', True)])
@pytest.mark.parametrize('kind', ['ket', 'bra', 'mixed'])
@pytest.mark.parametrize('g', [np.sqrt(2), 1.37])
def test_qsc_r1_wigner_matches_fock_expansion_s4_5(method, sparse, kind, g):
    state, density = _qsc_r1_state(4, kind)
    state = state.to('csr' if sparse else 'dense')
    xvec = np.array([-1.31, -0.43, 0.17, 0.72, 1.46])
    yvec = np.array([-1.07, -0.19, 0.53, 1.29])
    expected = _qsc_r1_fock_wigner_reference(density, xvec, yvec, g)
    actual = wigner(state, xvec, yvec, method=method, g=g, sparse=sparse)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize(('method', 'sparse'), [('iterative', False), ('laguerre', False), ('clenshaw', False), ('clenshaw', True)])
@pytest.mark.parametrize(('dimension', 'offset'), [(3, 1), (2, 2)])
def test_qsc_r1_wigner_offset_preserves_physical_fock_indices_s4_6(method, sparse, dimension, offset):
    state, density = _qsc_r1_state(dimension, 'mixed')
    state = state.to('csr' if sparse else 'dense')
    xvec = np.array([-0.93, -0.17, 0.48, 1.21])
    yvec = np.array([-0.81, 0.23, 1.07])
    g = 1.19
    expected = _qsc_r1_fock_wigner_reference(density, xvec, yvec, g, offset=offset)
    actual = wigner(state, xvec, yvec, method=method, g=g, sparse=sparse, offset=offset)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('kind', ['ket', 'bra', 'mixed'])
@pytest.mark.parametrize('g', [np.sqrt(2), 1.31])
def test_qsc_r1_wigner_fft_matches_direct_discrete_transform_s4_7(kind, g):
    state, density = _qsc_r1_state(4, kind)
    xvec = np.linspace(-2.7, 3.1, 12)
    scaled_x = xvec * g / np.sqrt(2)
    spacing = scaled_x[1] - scaled_x[0]
    count = xvec.size
    oscillator = np.stack([eval_hermite(n, scaled_x) * np.exp(-scaled_x ** 2 / 2) / (np.pi ** 0.25 * np.sqrt(float(2 ** n * factorial(n)))) for n in range(4)])
    momentum = np.arange(-count // 2, count // 2) * np.pi / (2 * count * spacing)
    expected_y = momentum * np.sqrt(2) / g
    expected = np.empty((count, count))
    for position in range(count):
        radius = min(position, count - 1 - position)
        lags = np.arange(-radius, radius + 1)
        correlation = np.einsum('mn,ml,nl->l', density, oscillator[:, position + lags], oscillator[:, position - lags])
        phases = np.exp(-2j * momentum[:, None] * spacing * lags[None, :])
        expected[:, position] = g ** 2 * spacing / (2 * np.pi) * (phases @ correlation).real
    actual, actual_y = wigner(state, xvec, method='fft', g=g)
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('kind', ['ket', 'mixed'])
@pytest.mark.parametrize('g', [np.sqrt(2), 1.23])
@pytest.mark.parametrize('precompute_memory', [None, 1024])
def test_qsc_r1_qfunc_matches_coherent_overlap_s4_8(kind, g, precompute_memory):
    state, density = _qsc_r1_state(4, kind)
    xvec = np.array([-1.17, -0.28, 0.31, 1.09])
    yvec = np.array([-0.91, 0.16, 0.83])
    expected = _qsc_r1_husimi_reference(density, xvec, yvec, g)
    actual = qfunc(state, xvec, yvec, g=g, precompute_memory=precompute_memory)
    cached = QFunc(xvec, yvec, g=g)(state)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(cached, expected, rtol=1e-11, atol=1e-13)
    mirrored = qfunc(Qobj(density.conj()), xvec, -yvec, g=g, precompute_memory=None)
    np.testing.assert_allclose(mirrored, expected, rtol=1e-11, atol=1e-13)

def test_qsc_r1_qfunc_cache_growth_reuse_and_smaller_states_s4_9():
    xvec = np.array([-0.87, 0.13, 0.96])
    yvec = np.array([-0.72, 0.29, 1.11])
    g = 1.41
    evaluator = QFunc(xvec, yvec, g=g, memory=1)
    for dimension, kind, seed in [(2, 'ket', 42), (4, 'mixed', 73), (3, 'ket', 91), (2, 'mixed', 19), (4, 'ket', 27)]:
        state, density = _qsc_r1_state(dimension, kind, seed=seed)
        expected = _qsc_r1_husimi_reference(density, xvec, yvec, g)
        np.testing.assert_allclose(evaluator(state), expected, rtol=1e-11, atol=1e-13)

def test_qsc_r1_qfunc_memory_fallback_and_suppressed_warning_s4_10():
    state, density = _qsc_r1_state(4, 'mixed')
    xvec = np.array([-0.83, 0.21, 1.13])
    yvec = np.array([-0.67, 0.37])
    expected = _qsc_r1_husimi_reference(density, xvec, yvec, np.sqrt(2))
    with pytest.warns(UserWarning, match='Falling back to iterative algorithm'):
        fallback = qfunc(state, xvec, yvec, precompute_memory=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        silent = qfunc(state, xvec, yvec, precompute_memory=None)
    assert not caught
    np.testing.assert_allclose(fallback, expected, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(silent, expected, rtol=1e-11, atol=1e-13)
    evaluator = QFunc(xvec, yvec, memory=0)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        evaluator(state)

@pytest.mark.parametrize('api', ['qfunc', 'QFunc'])
@pytest.mark.parametrize('case', ['not_qobj', 'bra', 'nonhermitian', 'unnormalized', 'tensor_ket', 'tensor_density'])
def test_qsc_r1_qfunc_rejects_invalid_states_s4_11(api, case):
    ket, density = _qsc_r1_state(2, 'ket')
    composite = tensor(ket, ket)
    cases = {'not_qobj': (np.array([1, 0]), TypeError, 'state must be Qobj'), 'bra': (ket.dag(), ValueError, 'state must be a ket or density matrix'), 'nonhermitian': (Qobj([[0.6, 0.2j], [0.1, 0.4]]), ValueError, 'state must be a ket or density matrix'), 'unnormalized': (Qobj(2 * density), ValueError, 'state must be a ket or density matrix'), 'tensor_ket': (composite, ValueError, 'state must not have tensor structure'), 'tensor_density': (composite.proj(), ValueError, 'state must not have tensor structure')}
    state, error, message = cases[case]
    xvec, yvec = ([-0.3, 0.4], [-0.2, 0.7])
    with pytest.raises(error, match=message):
        if api == 'qfunc':
            qfunc(state, xvec, yvec)
        else:
            QFunc(xvec, yvec)(state)

@pytest.mark.parametrize(('xvec', 'yvec', 'error', 'message'), [(0.2, [0.1], TypeError, 'xvec must be array-like'), (None, [0.1], TypeError, 'xvec must be array-like'), ([0.2], 0.1, TypeError, 'yvec must be array-like'), ([0.2], None, TypeError, 'yvec must be array-like'), ([[0.2, 0.3]], [0.1], ValueError, 'must be 1D'), ([0.2], [[0.1, 0.4]], ValueError, 'must be 1D')])
def test_qsc_r1_qfunc_rejects_invalid_coordinates_s4_12(xvec, yvec, error, message):
    state, _ = _qsc_r1_state(2, 'ket')
    with pytest.raises(error, match=message):
        qfunc(state, xvec, yvec)
    with pytest.raises(error, match=message):
        QFunc(xvec, yvec)

@pytest.mark.parametrize(('local_dimension', 'particles'), [(2, 2), (3, 1)])
@pytest.mark.parametrize('fullparity', [False, True])
@pytest.mark.parametrize('kind', ['ket', 'bra'])
@pytest.mark.parametrize('slices', [('l', 'l'), ('x', 'y'), ('y', 'z'), ('z', 'x')])
def test_qsc_r1_wigner_transform_matches_explicit_kernels_s4_13(local_dimension, particles, fullparity, kind, slices):
    dimension = local_dimension ** particles
    initial, _ = _qsc_r1_state(dimension, 'ket')
    vector = initial.full().ravel()
    ket = Qobj(vector, dims=[[local_dimension] * particles, [1] * particles])
    state = ket if kind == 'ket' else ket.dag()
    slices = slices[:particles]
    steps = 5
    theta = np.linspace(0, np.pi, steps)
    phi = np.linspace(0, 2 * np.pi, steps)
    if local_dimension == 2:
        local_parity = np.diag([(1 - np.sqrt(3)) / 2, (1 + np.sqrt(3)) / 2])
        if fullparity:
            parity = (1 - np.sqrt(dimension + 1)) * np.eye(dimension) / dimension
            parity[-1, -1] += np.sqrt(dimension + 1)
        else:
            parity = np.kron(local_parity, local_parity)
    else:
        parity = np.diag([(2 - 3 * np.sqrt(2) + np.sqrt(10)) / 6, (1 - np.sqrt(10)) / 3, (2 + 3 * np.sqrt(2) + np.sqrt(10)) / 6])

    def rotation(polar, azimuthal):
        if local_dimension == 2:
            cosine = np.cos(polar / 2)
            sine = np.sin(polar / 2)
            return np.array([[np.exp(0.5j * azimuthal) * cosine, np.exp(0.5j * azimuthal) * sine], [-np.exp(-0.5j * azimuthal) * sine, np.exp(-0.5j * azimuthal) * cosine]])
        cosine = np.cos(polar / 2)
        sine = np.sin(polar / 2)
        middle = np.sin(polar) / np.sqrt(2)
        real_rotation = np.array([[cosine ** 2, middle, sine ** 2], [-middle, np.cos(polar), middle], [sine ** 2, -middle, cosine ** 2]])
        return np.diag(np.exp(1j * azimuthal * np.array([1, 0, -1]))) @ real_rotation
    expected = np.empty((steps, steps))
    for row, polar in enumerate(theta):
        for column, azimuthal in enumerate(phi):
            unitary = np.ones((1, 1), dtype=complex)
            for axis in slices:
                t, p = (polar, azimuthal)
                if axis == 'x':
                    t, p = (np.pi - t, -p)
                elif axis == 'y':
                    t, p = (np.pi - t, np.pi - p)
                elif axis == 'z':
                    p += np.pi
                unitary = np.kron(unitary, rotation(t, p))
            kernel = unitary @ parity @ unitary.conj().T
            expected[row, column] = np.vdot(vector, kernel @ vector).real
    actual = wigner_transform(state, (local_dimension - 1) / 2, fullparity, steps, list(slices))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_wigner_rejects_invalid_method_and_state_type_s4_14():
    ket, _ = _qsc_r1_state(2, 'ket')
    with pytest.raises(TypeError, match='method must be'):
        wigner(ket, [-0.3, 0.4], [-0.2, 0.7], method='not-a-method')
    superoperator = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(superoperator, [-0.3, 0.4], [-0.2, 0.7])
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(superoperator, 0.5, False, 3, ['l'])

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj
from qutip.wigner import spin_q_function

@pytest.mark.parametrize('row, col', [(0, 1), (1, 0)])
def test_qsc_r1_close_spin_q_directed_complex_coherence_s5_1(row, col):
    """Unpaired coherences prevent cancellation of the off-diagonal imaginary part."""
    theta = np.array([0.29, 0.83, 1.41, 2.37])
    phi = np.array([-0.67, 0.31, 1.23, 2.19, 5.46])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    coherence = 0.27 + 0.41j
    matrix = np.diag([0.37, 0.63]).astype(complex)
    matrix[row, col] = coherence
    assert not Qobj(matrix).isherm
    cosine = np.cos(theta_grid / 2)
    sine = np.sin(theta_grid / 2)
    phase = (col - row) * phi_grid
    expected_real = 0.37 * cosine ** 2 + 0.63 * sine ** 2 + cosine * sine * (coherence.real * np.cos(phase) - coherence.imag * np.sin(phase))
    expected_imag = cosine * sine * (coherence.real * np.sin(phase) + coherence.imag * np.cos(phase))
    assert np.max(np.abs(expected_imag)) > 0.2
    for operator, expected in [(matrix, expected_real), (-1j * matrix, expected_imag), ((matrix + matrix.conj().T) / 2, expected_real)]:
        actual, returned_theta, returned_phi = spin_q_function(Qobj(operator), theta, phi)
        assert actual.shape == (phi.size, theta.size)
        np.testing.assert_allclose(returned_theta, theta_grid, rtol=0, atol=0)
        np.testing.assert_allclose(returned_phi, phi_grid, rtol=0, atol=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)

def test_qsc_r1_close_spin_q_spin_three_halves_imaginary_cross_terms_s5_2():
    """Check fractional-spin weights and complex cross terms against overlaps."""
    theta = np.array([0.31, 0.79, 1.41, 2.23])
    phi = np.array([-0.47, 0.31, 1.19, 2.17, 4.61])
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    psi = np.array([0.4 + 0.2j, -0.3 + 0.5j, 0.1 - 0.6j, 0.7 + 0.25j])
    psi /= np.linalg.norm(psi)
    density = np.outer(psi, psi.conj())
    upper = np.array([[0, 0.13 + 0.21j, -0.17 + 0.08j, 0.23 - 0.31j], [0, 0, 0.19 - 0.11j, -0.07 + 0.26j], [0, 0, 0, 0.29 + 0.14j], [0, 0, 0, 0]], dtype=complex)
    hermitian_perturbation = upper + upper.conj().T
    operator = density + 1j * hermitian_perturbation
    assert not Qobj(operator).isherm
    cosine = np.cos(theta_grid / 2)
    sine = np.sin(theta_grid / 2)
    coherent = np.stack([cosine ** 3, np.sqrt(3) * cosine ** 2 * sine * np.exp(1j * phi_grid), np.sqrt(3) * cosine * sine ** 2 * np.exp(2j * phi_grid), sine ** 3 * np.exp(3j * phi_grid)], axis=-1)
    np.testing.assert_allclose(np.sum(np.abs(coherent) ** 2, axis=-1), 1.0, rtol=1e-12, atol=1e-13)
    expected_real = np.abs(np.einsum('...k,k->...', coherent.conj(), psi)) ** 2
    perturbation_expectation = np.einsum('...i,ij,...j->...', coherent.conj(), hermitian_perturbation, coherent)
    np.testing.assert_allclose(perturbation_expectation.imag, 0.0, rtol=0, atol=1e-13)
    expected_imag = perturbation_expectation.real
    corner_pair = coherent[..., 0].conj() * operator[0, 3] * coherent[..., 3] + coherent[..., 3].conj() * operator[3, 0] * coherent[..., 0]
    expected_corner_imag = 2 * (cosine * sine) ** 3 * (0.23 * np.cos(3 * phi_grid) + 0.31 * np.sin(3 * phi_grid))
    np.testing.assert_allclose(corner_pair.imag, expected_corner_imag, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(corner_pair.imag)) > 0.08
    for matrix, expected in [(density, expected_real), (operator, expected_real), (-1j * operator, expected_imag)]:
        actual, returned_theta, returned_phi = spin_q_function(Qobj(matrix), theta, phi)
        assert actual.shape == (phi.size, theta.size)
        np.testing.assert_allclose(returned_theta, theta_grid, rtol=0, atol=0)
        np.testing.assert_allclose(returned_phi, phi_grid, rtol=0, atol=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)

# === Segment 6 ===
from math import factorial
import numpy as np
import pytest
from scipy.special import eval_hermite
from qutip import Qobj
from qutip.wigner import _osc_eigen, _psi_wigner_fft, wigner

@pytest.mark.parametrize('points', [pytest.param([0.0], id='singleton-origin'), pytest.param([-3.1, -1.2, -0.35, 0.0, 0.2, 0.85, 2.4], id='asymmetric-list'), pytest.param((-1.7, -0.1, 0.6, 2.1), id='tuple'), pytest.param(np.array([-3, -1, 0, 2, 4]), id='integer-array'), pytest.param(np.linspace(-3.25, 2.75, 17)[::2], id='noncontiguous-array')])
def test_qsc_r2_osc_eigen_single_level_gaussian_s6_1(points):
    """Exercise the N == 1 early return with exact ground-state values."""
    coordinates = np.asarray(points, dtype=float)
    original = np.asarray(points).copy()
    actual = _osc_eigen(1, points)
    expected = np.pi ** (-0.25) * np.exp(-0.5 * coordinates ** 2)
    assert actual.shape == (1, coordinates.size)
    np.testing.assert_allclose(actual, expected[np.newaxis, :], rtol=2e-14, atol=2e-15)
    np.testing.assert_allclose(actual[0] ** 2, np.exp(-coordinates ** 2) / np.sqrt(np.pi), rtol=2e-14, atol=2e-15)
    np.testing.assert_array_equal(np.asarray(points), original)

@pytest.mark.parametrize('dimension', [1, 2, 3, 4])
def test_qsc_r2_osc_eigen_canonical_hermite_values_and_parity_s6_2(dimension):
    coordinates = np.array([-2.4, -1.1, -0.23, 0.0, 0.37, 1.2, 2.7])
    gaussian = np.exp(-0.5 * coordinates ** 2) / np.pi ** 0.25
    polynomials = np.stack([np.ones_like(coordinates), 2.0 * coordinates, 4.0 * coordinates ** 2 - 2.0, 8.0 * coordinates ** 3 - 12.0 * coordinates])
    normalization = np.array([np.sqrt(2 ** n * factorial(n)) for n in range(dimension)])
    expected = polynomials[:dimension] * gaussian[np.newaxis, :] / normalization[:, np.newaxis]
    actual = _osc_eigen(dimension, coordinates)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-15)
    reflected = _osc_eigen(dimension, -coordinates)
    parity = (-1.0) ** np.arange(dimension)
    np.testing.assert_allclose(reflected, parity[:, np.newaxis] * expected, rtol=2e-14, atol=2e-15)

@pytest.mark.parametrize('dimension', [1, 2, 3, 4])
def test_qsc_r2_osc_eigen_gauss_hermite_orthonormality_s6_3(dimension):
    coordinates, weights = np.polynomial.hermite.hermgauss(8)
    functions = _osc_eigen(dimension, coordinates)
    weighted_functions = functions * np.sqrt(weights * np.exp(coordinates ** 2))[np.newaxis, :]
    gram = weighted_functions @ weighted_functions.T
    np.testing.assert_allclose(gram, np.eye(dimension), rtol=1e-13, atol=1e-14)

@pytest.mark.parametrize('g', [np.sqrt(2.0), 1.3])
@pytest.mark.parametrize('coefficients', [pytest.param(np.array([np.exp(0.37j)]), id='single-level-global-phase'), pytest.param(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]), id='two-level-relative-phase'), pytest.param(np.array([0.23 + 0.11j, -0.37 + 0.29j, 0.41 - 0.17j, -0.13 - 0.53j]), id='four-level-complex-superposition')])
def test_qsc_r2_osc_eigen_fft_sampled_integral_and_public_embedding_s6_4(coefficients, g):
    coefficients = coefficients / np.linalg.norm(coefficients)
    xvec = np.linspace(-2.7, 2.4, 12)
    scaled_x = xvec * g / np.sqrt(2.0)
    spacing = scaled_x[1] - scaled_x[0]
    sample_count = xvec.size
    wavefunction = np.zeros(sample_count, dtype=complex)
    for n, coefficient in enumerate(coefficients):
        wavefunction += coefficient * eval_hermite(n, scaled_x) * np.exp(-0.5 * scaled_x ** 2) / (np.pi ** 0.25 * np.sqrt(2 ** n * factorial(n)))
    frequencies = np.arange(-sample_count // 2, sample_count // 2)
    momenta = frequencies * np.pi / (2 * sample_count * spacing)
    expected_y = momenta * np.sqrt(2.0) / g
    expected = np.empty((sample_count, sample_count))
    for column in range(sample_count):
        radius = min(column, sample_count - 1 - column)
        lags = np.arange(-radius, radius + 1)
        correlations = wavefunction[column - lags].conj() * wavefunction[column + lags]
        fourier_kernel = np.exp(-2j * np.outer(momenta, lags * spacing))
        expected[:, column] = g ** 2 * spacing / (2 * np.pi) * (fourier_kernel @ correlations).real
    actual, actual_y = _psi_wigner_fft(coefficients[:, np.newaxis], xvec, g)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual_y, expected_y, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)
    phase_shifted, phase_shifted_y = _psi_wigner_fft(np.exp(0.73j) * coefficients[:, np.newaxis], xvec, g)
    np.testing.assert_allclose(phase_shifted_y, expected_y, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(phase_shifted, expected, rtol=2e-12, atol=2e-14)
    padded = np.zeros(4, dtype=complex)
    padded[:coefficients.size] = coefficients
    ket = Qobj(padded[:, np.newaxis])
    for state in (ket, ket.dag(), ket.proj()):
        public_wigner, public_y = wigner(state, xvec, method='fft', g=g)
        np.testing.assert_allclose(public_y, expected_y, rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(public_wigner, expected, rtol=2e-12, atol=2e-14)
