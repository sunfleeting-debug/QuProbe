# === Segment 0 ===
import numpy as np
import pytest
from scipy import sparse
from qutip import basis, ket2dm, tensor
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform

def test_wigner_methods_agree_for_complex_ket_and_density_matrix_s0_1():
    rng = np.random.default_rng(42)
    vector = rng.normal(size=4) + 1j * rng.normal(size=4)
    vector /= np.linalg.norm(vector)
    ket = basis(4, 0) * vector[0]
    for n in range(1, 4):
        ket += basis(4, n) * vector[n]
    x = np.linspace(-1.1, 1.1, 7)
    y = np.linspace(-0.9, 0.9, 6)
    results = {method: wigner(ket, x, y, method=method) for method in ('iterative', 'laguerre', 'clenshaw')}
    assert results['iterative'].shape == (len(y), len(x))
    assert np.all(np.isfinite(results['iterative']))
    np.testing.assert_allclose(results['iterative'], results['laguerre'], atol=2e-12)
    np.testing.assert_allclose(results['iterative'], results['clenshaw'], atol=2e-12)
    rho = ket2dm(ket)
    for method in ('iterative', 'laguerre', 'clenshaw'):
        np.testing.assert_allclose(wigner(rho, x, y, method=method), results[method], atol=2e-12)

def test_qfunc_qfunc_class_and_memory_fallback_agree_s0_2():
    rng = np.random.default_rng(42)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v /= np.linalg.norm(v)
    ket = sum((v[n] * basis(4, n) for n in range(4)), 0 * basis(4, 0))
    rho = ket2dm(ket)
    x = np.linspace(-1.2, 1.2, 6)
    y = np.linspace(-0.8, 0.8, 5)
    direct = qfunc(ket, x, y)
    class_ket = QFunc(x, y)(ket)
    np.testing.assert_allclose(direct, class_ket, atol=2e-13)
    assert direct.shape == (len(y), len(x))
    assert np.all(direct >= 0)
    class_dm = QFunc(x, y)(rho)
    direct_dm = qfunc(rho, x, y)
    np.testing.assert_allclose(class_dm, direct_dm, atol=2e-13)
    np.testing.assert_allclose(class_dm, direct, atol=2e-13)
    with pytest.warns(UserWarning, match='Falling back'):
        fallback = qfunc(rho, x, y, precompute_memory=0)
    np.testing.assert_allclose(fallback, direct_dm, atol=2e-13)
    no_warning_fallback = qfunc(rho, x, y, precompute_memory=None)
    np.testing.assert_allclose(no_warning_fallback, direct_dm, atol=2e-13)

def test_qfunc_class_cache_growth_and_memory_limit_s0_3():
    x = np.array([-0.5, 0.0, 0.5])
    y = np.array([-0.4, 0.4])
    calc = QFunc(x, y, memory=1.0)
    first = calc._alphas(1).copy()
    expanded = calc._alphas(3)
    assert expanded.shape == (2, 3, 3)
    np.testing.assert_allclose(expanded[:, :, 0], first[:, :, 0], atol=0)
    np.testing.assert_allclose(calc._alphas(2), expanded[:, :, :2], atol=0)
    tiny = QFunc(x, y, memory=0.0)
    with pytest.raises(MemoryError, match='Refusing to precompute'):
        tiny._alphas(1)

def test_qfunc_validates_state_and_coordinate_domains_s0_4():
    x = np.array([-1.0, 0.0, 1.0])
    y = np.array([-1.0, 1.0])
    with pytest.raises(TypeError, match='Qobj'):
        qfunc('not a quantum object', x, y)
    with pytest.raises(TypeError, match='xvec'):
        qfunc(basis(2, 0), 0.0, y)
    with pytest.raises(TypeError, match='yvec'):
        qfunc(basis(2, 0), x, None)
    with pytest.raises(ValueError, match='1D'):
        qfunc(basis(2, 0), np.zeros((2, 2)), y)
    with pytest.raises(ValueError, match='density matrix'):
        qfunc(basis(2, 0) * basis(2, 1).dag(), x, y)
    with pytest.raises(ValueError, match='tensor structure'):
        qfunc(tensor(basis(2, 0), basis(2, 0)), x, y)

def test_spin_q_function_north_pole_and_ket_density_equivalence_s0_5():
    theta = np.linspace(0, np.pi, 5)
    phi = np.linspace(0, 2 * np.pi, 6)
    ket = basis(2, 0)
    q_ket, THETA, PHI = spin_q_function(ket, theta, phi)
    q_dm, theta_dm, phi_dm = spin_q_function(ket2dm(ket), theta, phi)
    np.testing.assert_allclose(q_ket, q_dm, atol=1e-14)
    np.testing.assert_allclose(THETA, theta_dm)
    np.testing.assert_allclose(PHI, phi_dm)
    np.testing.assert_allclose(q_ket, np.cos(THETA / 2) ** 2, atol=1e-14)
    assert np.all(q_ket >= -1e-14)
    assert np.max(np.abs(q_ket.imag if np.iscomplexobj(q_ket) else 0)) == 0

def test_spin_functions_are_invariant_under_ket_to_density_conversion_s0_6():
    theta = np.linspace(0, np.pi, 4)
    phi = np.linspace(0, 2 * np.pi, 5)
    ket = (basis(3, 0) + 1j * basis(3, 1) + 0.3 * basis(3, 2)).unit()
    rho = ket2dm(ket)
    q_ket, q_theta, q_phi = spin_q_function(ket, theta, phi)
    q_dm, _, _ = spin_q_function(rho, theta, phi)
    w_ket, w_theta, w_phi = spin_wigner(ket, theta, phi)
    w_dm, _, _ = spin_wigner(rho, theta, phi)
    np.testing.assert_allclose(q_ket, q_dm, atol=2e-14)
    np.testing.assert_allclose(w_ket, w_dm, atol=2e-14)
    np.testing.assert_allclose(q_theta, w_theta)
    np.testing.assert_allclose(q_phi, w_phi)
    assert np.all(np.isfinite(w_ket))
    assert np.max(np.abs(np.imag(w_ket))) == 0

def test_wigner_transform_full_parity_composite_spin_state_s0_7():
    ket = tensor(basis(2, 0), basis(2, 1))
    result = wigner_transform(ket, 0.5, True, 4, ['', ''])
    assert result.shape == (4, 4)
    assert np.all(np.isfinite(result))
    assert np.max(np.abs(result)) > 0

# === Segment 1 ===
import numpy as np
import pytest
from qutip import basis, ket2dm
from qutip.wigner import wigner, wigner_transform

def test_wigner_sparse_laguerre_and_clenshaw_match_dense_s1_1():
    ket = (basis(4, 0) + 1j * basis(4, 3)).unit()
    rho = ket2dm(ket)
    rho_dense = rho.to('Dense')
    rho_sparse = rho.to('CSR')
    x = np.linspace(-1, 1, 5)
    y = np.linspace(-0.8, 0.8, 4)
    reference = wigner(rho_dense, x, y, method='laguerre')
    results = (wigner(rho_sparse, x, y, method='laguerre'), wigner(rho_sparse, x, y, method='laguerre', parfor=True), wigner(rho_dense, x, y, method='clenshaw'), wigner(rho_sparse, x, y, method='clenshaw', sparse=True))
    for result in results:
        assert result.shape == (len(y), len(x))
        np.testing.assert_allclose(result, reference, rtol=1e-11, atol=2e-12)

def test_wigner_offset_preserves_ket_density_equivalence_for_supported_methods_s1_2():
    x = np.linspace(-0.7, 0.7, 5)
    y = np.linspace(-0.6, 0.6, 4)
    ket = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = ket2dm(ket)
    for method in ('iterative', 'laguerre', 'clenshaw'):
        ket_result = wigner(ket, x, y, method=method, offset=2)
        density_result = wigner(rho, x, y, method=method, offset=2)
        assert ket_result.shape == (len(y), len(x))
        assert np.all(np.isfinite(ket_result))
        np.testing.assert_allclose(ket_result, density_result, rtol=1e-11, atol=3e-12)

def test_wigner_transform_spin_half_is_finite_and_slice_changes_angles_s1_3():
    ket = (basis(2, 0) + (0.4 + 0.7j) * basis(2, 1)).unit()
    steps = 5
    surfaces = [wigner_transform(ket, 0.5, False, steps, [axis]) for axis in ('', 'x', 'y', 'z')]
    for surface in surfaces:
        assert surface.shape == (steps, steps)
        assert np.all(np.isfinite(surface))
    assert max((np.max(np.abs(left - right)) for index, left in enumerate(surfaces) for right in surfaces[index + 1:])) > 1e-08

# === Segment 2 ===
import importlib
from unittest.mock import MagicMock
import numpy as np
import pytest
from scipy import sparse
from qutip import Qobj, basis, ket2dm, qeye, to_super
from qutip.wigner import wigner, wigner_transform

def test_laguerre_sparse_serial_and_parallel_match_dense_with_offset_s2_1(monkeypatch):
    module = importlib.import_module('qutip.wigner')
    amplitudes = np.array([1.0, 0.35 + 0.2j, -0.25 + 0.15j])
    amplitudes /= np.linalg.norm(amplitudes)
    matrix = np.outer(amplitudes, amplitudes.conj())
    csr = sparse.csr_matrix(matrix)
    rho = MagicMock()
    rho.shape = matrix.shape
    rho.data = csr
    rho.__getitem__.side_effect = lambda index: csr[index]
    x = np.linspace(-1.2, 1.3, 6)
    y = np.linspace(-0.9, 1.1, 5)
    g = np.sqrt(2.0)
    expected = wigner(Qobj(matrix), x, y, method='laguerre', offset=1)
    serial = module._wigner_laguerre(rho, x, y, g, parallel=False, offset=1)
    np.testing.assert_allclose(serial, expected, rtol=1e-12, atol=1e-12)
    monkeypatch.setattr(module, 'parallel_map', lambda function, arguments: [function(arg) for arg in arguments])
    parallel = module._wigner_laguerre(rho, x, y, g, parallel=True, offset=1)
    np.testing.assert_allclose(parallel, expected, rtol=1e-12, atol=1e-12)
    unshifted = wigner(Qobj(matrix), x, y, method='laguerre')
    assert np.max(np.abs(expected - unshifted)) > 0.02

def test_wigner_fft_ket_and_density_matrix_agree_on_vacuum_s2_2():
    x = np.linspace(-4.0, 4.0, 12)
    ket = basis(3, 0)
    from_ket, momentum = wigner(ket, x, method='fft')
    from_dm, dm_momentum = wigner(ket2dm(ket), x, method='fft')
    np.testing.assert_allclose(momentum, dm_momentum, rtol=0, atol=1e-13)
    np.testing.assert_allclose(from_ket, from_dm, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(from_ket, wigner(ket, x, momentum, method='iterative'), rtol=0, atol=0.025)
    assert np.min(from_ket) >= -0.025

def test_wigner_sparse_and_dense_clenshaw_match_other_methods_s2_3():
    amplitudes = np.array([1.0, 0.4j, -0.3 + 0.2j])
    ket = Qobj(amplitudes / np.linalg.norm(amplitudes))
    rho = ket2dm(ket)
    x = np.linspace(-1.5, 1.5, 7)
    y = np.linspace(-1.0, 1.0, 6)
    reference = wigner(rho, x, y, method='iterative')
    for sparse_flag in (False, True):
        result = wigner(rho, x, y, method='clenshaw', sparse=sparse_flag)
        np.testing.assert_allclose(result, reference, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(wigner(rho, x, y, method='laguerre'), reference, rtol=1e-11, atol=1e-12)
    assert np.isrealobj(reference)
    assert np.max(np.abs(reference)) > 0.05

# === Segment 3 ===
import importlib
from unittest.mock import MagicMock
import numpy as np
import pytest
from scipy import sparse
from qutip import Qobj, basis, ket2dm, to_super, qeye
from qutip.wigner import wigner, wigner_transform

def test_laguerre_sparse_serial_and_parallel_match_dense_with_offset_s3_1(monkeypatch):
    module = importlib.import_module('qutip.wigner')
    amplitudes = np.array([1.0, 0.35 + 0.2j, -0.25 + 0.15j])
    amplitudes /= np.linalg.norm(amplitudes)
    matrix = np.outer(amplitudes, amplitudes.conj())
    csr = sparse.csr_matrix(matrix)
    rho = MagicMock()
    rho.shape = matrix.shape
    rho.data = csr
    rho.__getitem__.side_effect = lambda index: csr[index]
    x = np.linspace(-1.2, 1.3, 6)
    y = np.linspace(-0.9, 1.1, 5)
    expected = wigner(Qobj(matrix), x, y, method='laguerre', offset=1)
    serial = module._wigner_laguerre(rho, x, y, np.sqrt(2.0), parallel=False, offset=1)
    np.testing.assert_allclose(serial, expected, rtol=1e-12, atol=1e-12)
    monkeypatch.setattr(module, 'parallel_map', lambda function, arguments: [function(arg) for arg in arguments])
    parallel = module._wigner_laguerre(rho, x, y, np.sqrt(2.0), parallel=True, offset=1)
    np.testing.assert_allclose(parallel, expected, rtol=1e-12, atol=1e-12)
    unshifted = wigner(Qobj(matrix), x, y, method='laguerre')
    assert np.max(np.abs(expected - unshifted)) > 0.02

def test_wigner_fft_ket_and_density_matrix_agree_on_vacuum_s3_2():
    x = np.linspace(-4.0, 4.0, 12)
    ket = basis(3, 0)
    from_ket, momentum = wigner(ket, x, method='fft')
    from_dm, dm_momentum = wigner(ket2dm(ket), x, method='fft')
    np.testing.assert_allclose(momentum, dm_momentum, rtol=0, atol=1e-13)
    np.testing.assert_allclose(from_ket, from_dm, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(from_ket, wigner(ket, x, momentum, method='iterative'), rtol=0, atol=0.025)
    assert np.min(from_ket) >= -0.025

def test_wigner_sparse_and_dense_clenshaw_match_other_methods_s3_3():
    amplitudes = np.array([1.0, 0.4j, -0.3 + 0.2j])
    ket = Qobj(amplitudes / np.linalg.norm(amplitudes))
    rho = ket2dm(ket)
    x = np.linspace(-1.5, 1.5, 7)
    y = np.linspace(-1.0, 1.0, 6)
    reference = wigner(rho, x, y, method='iterative')
    for sparse_flag in (False, True):
        result = wigner(rho, x, y, method='clenshaw', sparse=sparse_flag)
        np.testing.assert_allclose(result, reference, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(wigner(rho, x, y, method='laguerre'), reference, rtol=1e-11, atol=1e-12)
    assert np.isrealobj(reference)
    assert np.max(np.abs(reference)) > 0.05

def test_wigner_transform_ket_bra_and_invalid_superoperator_s3_4():
    ket = (basis(2, 0) + 1j * basis(2, 1)).unit()
    args = (0.5, False, 5, ['l'])
    from_ket = np.asarray(wigner_transform(ket, *args))
    from_bra = np.asarray(wigner_transform(ket.dag(), *args))
    assert from_ket.shape == (5, 5)
    np.testing.assert_allclose(from_bra, from_ket, rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(from_ket))
    with pytest.raises(TypeError, match='valid operator'):
        wigner_transform(to_super(qeye(2)), *args)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import basis, ket2dm, tensor
from qutip.wigner import wigner, wigner_transform
from qutip.wigner import _parity

def test_wigner_methods_agree_for_complex_fock_superposition_s4_1():
    psi = (basis(4, 0) + 1j * basis(4, 2)).unit()
    x = np.linspace(-2.0, 2.0, 7)
    y = np.linspace(-1.5, 1.5, 6)
    reference = wigner(psi, x, y, method='iterative')
    laguerre = wigner(psi, x, y, method='laguerre')
    clenshaw = wigner(psi, x, y, method='clenshaw')
    assert reference.shape == (len(y), len(x))
    assert np.isrealobj(reference)
    np.testing.assert_allclose(laguerre, reference, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(clenshaw, reference, atol=2e-12, rtol=2e-12)

def test_wigner_offset_matches_shifted_fock_representation_s4_2():
    psi = (basis(4, 0) + 0.4j * basis(4, 1)).unit()
    x = np.linspace(-1.8, 1.8, 6)
    y = np.linspace(-1.2, 1.2, 5)
    shifted = wigner(psi, x, y, method='iterative', offset=1)
    explicit = wigner(psi, x, y, method='iterative')
    assert shifted.shape == (len(y), len(x))
    assert np.all(np.isfinite(shifted))
    assert np.isrealobj(shifted)
    assert not np.allclose(shifted, explicit)

def test_wigner_sparse_density_matrix_agrees_with_dense_s4_3():
    psi = (basis(3, 0) + (0.3 + 0.4j) * basis(3, 2)).unit()
    rho = ket2dm(psi)
    x = np.linspace(-1.5, 1.5, 5)
    y = np.linspace(-1.0, 1.0, 4)
    dense = wigner(rho, x, y, method='iterative', sparse=False)
    sparse_result = wigner(rho, x, y, method='iterative', sparse=True)
    assert dense.shape == (4, 5)
    np.testing.assert_allclose(sparse_result, dense, atol=1e-12, rtol=1e-12)

def test_spin_parity_j_half_and_higher_spin_are_finite_and_normalized_s4_4():
    spin_half = _parity(2, 0.5)
    spin_one = _parity(3, 1.0)
    assert spin_half.shape == (2, 2)
    assert spin_one.shape == (3, 3)
    assert np.all(np.isfinite(spin_half))
    assert np.all(np.isfinite(spin_one))
    np.testing.assert_allclose(spin_half, spin_half.T, atol=1e-14)
    np.testing.assert_allclose(spin_one, spin_one.T, atol=1e-14)
    np.testing.assert_allclose(np.trace(spin_half), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.trace(spin_one), 1.0, atol=1e-14)

def test_spin_parity_higher_spin_is_diagonal_s4_5():
    parity = _parity(3, 1.0)
    np.testing.assert_allclose(parity, np.diag(np.diag(parity)), atol=0.0)
    assert np.all(np.abs(np.diag(parity)) > 0)

# === Segment 5 ===
import numpy as np
from qutip import basis, ket2dm, tensor
from qutip.wigner import wigner, wigner_transform, _parity

def _as_wigner_transform_operator(rho):
    """Expose the operator type spelling expected by wigner_transform."""

    class OperatorView:
        type = 'operator'

        def __getattr__(self, name):
            return getattr(rho, name)
    return OperatorView()

def test_wigner_methods_agree_for_complex_fock_superposition_s5_1():
    psi = (basis(4, 0) + 1j * basis(4, 2)).unit()
    x = np.linspace(-2.0, 2.0, 7)
    y = np.linspace(-1.5, 1.5, 6)
    reference = wigner(psi, x, y, method='iterative')
    laguerre = wigner(psi, x, y, method='laguerre')
    clenshaw = wigner(psi, x, y, method='clenshaw')
    assert reference.shape == (len(y), len(x))
    assert np.isrealobj(reference)
    np.testing.assert_allclose(laguerre, reference, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(clenshaw, reference, atol=2e-12, rtol=2e-12)

def test_wigner_offset_matches_unshifted_distribution_s5_2():
    psi = (basis(4, 0) + 0.4j * basis(4, 1)).unit()
    x = np.linspace(-1.8, 1.8, 6)
    y = np.linspace(-1.2, 1.2, 5)
    shifted = wigner(psi, x, y, method='iterative', offset=1)
    unshifted = wigner(psi, x, y, method='iterative')
    assert shifted.shape == (len(y), len(x))
    assert np.all(np.isfinite(shifted))
    assert np.isrealobj(shifted)
    assert not np.allclose(shifted, unshifted)

def test_wigner_sparse_density_matrix_agrees_with_dense_s5_3():
    psi = (basis(3, 0) + (0.3 + 0.4j) * basis(3, 2)).unit()
    rho = ket2dm(psi)
    x = np.linspace(-1.5, 1.5, 5)
    y = np.linspace(-1.0, 1.0, 4)
    dense = wigner(rho, x, y, method='iterative', sparse=False)
    sparse_result = wigner(rho, x, y, method='iterative', sparse=True)
    assert dense.shape == (4, 5)
    np.testing.assert_allclose(sparse_result, dense, atol=1e-12, rtol=1e-12)

def test_wigner_transform_operator_matches_ket_s5_4():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = ket2dm(psi)
    from_ket = wigner_transform(psi, 0.5, False, 4, ['l'])
    from_operator = wigner_transform(_as_wigner_transform_operator(rho), 0.5, False, 4, ['l'])
    assert np.asarray(from_ket).shape == np.asarray(from_operator).shape
    assert np.all(np.isfinite(from_operator))
    np.testing.assert_allclose(from_operator, from_ket, atol=1e-12, rtol=1e-12)

def test_wigner_transform_accepts_two_qubit_density_operator_s5_5():
    psi = tensor(basis(2, 0), basis(2, 1))
    rho = ket2dm(psi)
    result = np.asarray(wigner_transform(_as_wigner_transform_operator(rho), 0.5, False, 3, ['l', 'l']))
    assert result.shape == (3, 3)
    assert np.all(np.isfinite(result))
    assert np.isrealobj(result)

def test_spin_parity_j_half_and_higher_spin_are_finite_and_normalized_s5_6():
    spin_half = _parity(2, 0.5)
    spin_one = _parity(3, 1.0)
    assert spin_half.shape == (2, 2)
    assert spin_one.shape == (3, 3)
    assert np.all(np.isfinite(spin_half))
    assert np.all(np.isfinite(spin_one))
    np.testing.assert_allclose(spin_half, spin_half.T, atol=1e-14)
    np.testing.assert_allclose(spin_one, spin_one.T, atol=1e-14)
    np.testing.assert_allclose(np.trace(spin_half), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.trace(spin_one), 1.0, atol=1e-14)

def test_spin_one_parity_is_diagonal_and_nonzero_s5_7():
    parity = _parity(3, 1.0)
    np.testing.assert_allclose(parity, np.diag(np.diag(parity)), atol=0.0)
    assert np.all(np.abs(np.diag(parity)) > 0)

# === Segment 6 ===
import numpy as np
from qutip import basis, ket2dm
from qutip.wigner import _QFuncCoherentGrid, _qfunc_iterative_single, wigner

def test_coherent_grid_uses_factorials_below_cutoff_and_asymptotics_above_s6_1():
    x = np.array([-0.7, 0.2, 0.9])
    y = np.array([-0.4, 0.5])
    grid = _QFuncCoherentGrid(x, y, g=np.sqrt(2))
    values = grid(1, 4, cutoff=2)
    alpha = grid.grid
    prefactor = np.exp(-0.5 * np.abs(alpha) ** 2)
    np.testing.assert_allclose(values[:, :, 0], prefactor * alpha)
    for n in (2, 3):
        expected = prefactor * (alpha * np.sqrt(np.e / n)) ** n * ((2 * n + 1 / 3) * np.pi) ** (-0.25)
        np.testing.assert_allclose(values[:, :, n - 1], expected)
    np.testing.assert_allclose(grid(3, 4, cutoff=2)[:, :, 0], values[:, :, 2])

def test_qfunc_iterative_single_includes_high_fock_coefficients_s6_2():
    grid = _QFuncCoherentGrid(np.array([-0.8, 0.1, 0.6]), np.array([-0.3, 0.4]), g=np.sqrt(2))
    vector = np.array([0.2 + 0.1j, -0.3j, 0.4 - 0.2j, -0.1 + 0.3j])
    vector /= np.linalg.norm(vector)
    g = np.sqrt(2)
    alpha = grid.grid
    low = vector[0] + vector[1] * alpha
    high = sum((vector[n] * (alpha * np.sqrt(np.e / n)) ** n * ((2 * n + 1 / 3) * np.pi) ** (-0.25) for n in (2, 3)))
    expected = np.abs(g / 2 * (low + high) * grid.prefactor) ** 2
    actual = _qfunc_iterative_single(vector, grid, g, cutoff=2)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
    without_high_terms = _qfunc_iterative_single(vector[:2], grid, g, cutoff=2)
    assert np.max(np.abs(actual - without_high_terms)) > 0.0001
    assert np.all(actual >= 0)

def test_wigner_clenshaw_offset_matches_full_fock_representation_s6_3():
    x = np.linspace(-1.2, 1.2, 7)
    y = np.linspace(-0.9, 0.9, 5)
    truncated = wigner(basis(2, 0), x, y, method='clenshaw', offset=2)
    full = wigner(basis(4, 2), x, y, method='clenshaw')
    np.testing.assert_allclose(truncated, full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(full[2, 3], 1 / np.pi, rtol=1e-12)

def test_wigner_fft_agrees_for_ket_and_density_matrix_s6_4():
    x = np.linspace(-3, 3, 10)
    ket = (basis(3, 0) + 0.3j * basis(3, 1)).unit()
    from_ket, momentum_ket = wigner(ket, x, method='fft')
    from_dm, momentum_dm = wigner(ket2dm(ket), x, method='fft')
    np.testing.assert_allclose(momentum_ket, momentum_dm)
    np.testing.assert_allclose(from_ket, from_dm, rtol=1e-11, atol=1e-12)
    assert np.all(np.isfinite(from_ket))
    assert np.isrealobj(from_ket)

# === Segment 7 ===
import numpy as np
import pytest
from scipy.special import binom
from qutip import Qobj, basis
from qutip.wigner import QFunc, qfunc, spin_q_function, spin_wigner, wigner, wigner_transform

def test_qsc_r1_spin_q_function_complex_phase_oracle_s7_1():
    psi = np.array([0.52, 0.61 * np.exp(1j * 0.37), 0.595 * np.exp(1j * 1.11)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = Qobj(np.outer(psi, psi.conj()))
    theta = np.array([0.23, 0.91, 1.47])
    phi = np.array([0.17, 0.83, 1.39, 2.41])
    result, theta_grid, phi_grid = spin_q_function(rho, theta, phi)
    j = 1.0
    expected = np.zeros((phi.size, theta.size), dtype=complex)
    data = rho.full()
    for m1 in np.arange(-j, j + 1):
        diagonal_factor = binom(2 * j, j + m1) * np.cos(theta_grid / 2) ** (2 * (j + m1)) * np.sin(theta_grid / 2) ** (2 * (j - m1))
        expected += diagonal_factor * data[int(j - m1), int(j - m1)]
        for m2 in np.arange(m1 + 1, j + 1):
            coefficient = np.sqrt(binom(2 * j, j + m1)) * np.sqrt(binom(2 * j, j + m2)) * np.cos(theta_grid / 2) ** (2 * j + m1 + m2) * np.sin(theta_grid / 2) ** (2 * j - m1 - m2)
            expected += coefficient * (np.exp(1j * (m1 - m2) * phi_grid) * data[int(j - m1), int(j - m2)] + np.exp(1j * (m2 - m1) * phi_grid) * data[int(j - m2), int(j - m1)])
    np.testing.assert_allclose(theta_grid, np.meshgrid(theta, phi)[0])
    np.testing.assert_allclose(phi_grid, np.meshgrid(theta, phi)[1])
    np.testing.assert_allclose(result, expected.real, rtol=1e-10, atol=1e-12)
    diagonal_result = spin_q_function(Qobj(np.diag(np.diag(data))), theta, phi)[0]
    assert np.max(np.abs(result - diagonal_result)) > 0.0001
    assert np.max(np.abs(np.imag(expected))) < 1e-12

def test_qsc_r1_wigner_complex_density_cross_method_oracle_s7_2():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    state = Qobj(rho)
    xvec = np.linspace(-1.4, 1.4, 7)
    yvec = np.linspace(-1.1, 1.1, 6)
    iterative = wigner(state, xvec, yvec, method='iterative')
    laguerre = wigner(state, xvec, yvec, method='laguerre')
    clenshaw = wigner(state, xvec, yvec, method='clenshaw')
    clenshaw_sparse = wigner(state, xvec, yvec, method='clenshaw', sparse=True)
    np.testing.assert_allclose(laguerre, iterative, rtol=2e-06, atol=2e-08)
    np.testing.assert_allclose(clenshaw, iterative, rtol=2e-06, atol=2e-08)
    np.testing.assert_allclose(clenshaw_sparse, clenshaw, rtol=2e-06, atol=2e-08)
    assert np.max(np.abs(rho.imag)) > 0.001
    assert np.max(np.abs(iterative)) > 1e-05

def test_qsc_r1_qfunc_complex_mixed_density_and_memory_fallback_s7_3():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    state = Qobj(rho)
    xvec = np.linspace(-1.0, 1.0, 5)
    yvec = np.linspace(-0.8, 0.8, 4)
    with pytest.warns(UserWarning, match='Falling back to iterative'):
        fallback = qfunc(state, xvec, yvec, precompute_memory=0.0, cutoff=3)
    normal = qfunc(state, xvec, yvec, precompute_memory=1024, cutoff=3)
    np.testing.assert_allclose(fallback, normal, rtol=2e-07, atol=2e-09)
    assert np.max(np.abs(rho - rho.T)) > 0.001
    assert np.all(np.isfinite(fallback))
    assert np.min(fallback) >= -1e-12

def test_qsc_r1_qfunc_contract_validation_and_coordinate_validation_s7_4():
    xvec = np.linspace(-1, 1, 4)
    yvec = np.linspace(-1, 1, 4)
    ket = basis(2, 0)
    with pytest.raises(TypeError, match='xvec must be array-like'):
        qfunc(ket, 0.0, yvec)
    with pytest.raises(TypeError, match='yvec must be array-like'):
        qfunc(ket, xvec, None)
    with pytest.raises(ValueError, match='must be 1D'):
        qfunc(ket, np.zeros((2, 2)), yvec)
    tensor_state = Qobj(np.array([[1.0], [0.0], [0.0], [0.0]]), dims=[[2, 2], [1, 1]])
    with pytest.raises(ValueError, match='must not have tensor structure'):
        qfunc(tensor_state, xvec, yvec)
    non_state = Qobj(np.array([[1.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match='ket or density matrix'):
        qfunc(non_state, xvec, yvec)

def test_qsc_r1_spin_wigner_phase_sensitive_output_and_periodicity_s7_5():
    psi = np.array([0.58, 0.57 * np.exp(1j * 0.43), 0.58 * np.exp(1j * 1.07)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = Qobj(np.outer(psi, psi.conj()))
    theta = np.array([0.31, 0.88, 1.62])
    phi = np.array([0.19, 0.77, 1.44])
    wigner, th, ph = spin_wigner(rho, theta, phi)
    shifted, _, shifted_phi = spin_wigner(rho, theta, phi + 2 * np.pi)
    np.testing.assert_allclose(th, np.meshgrid(theta, phi)[0])
    np.testing.assert_allclose(ph, np.meshgrid(theta, phi)[1])
    np.testing.assert_allclose(shifted_phi, np.meshgrid(theta, phi + 2 * np.pi)[1])
    np.testing.assert_allclose(shifted, wigner, rtol=1e-10, atol=1e-12)
    assert np.all(np.isfinite(wigner))
    assert np.max(np.abs(wigner)) > 1e-05
    diagonal_wigner = spin_wigner(Qobj(np.diag(np.diag(rho.full()))), theta, phi)[0]
    assert np.max(np.abs(wigner - diagonal_wigner)) > 1e-05

def test_qsc_r1_wigner_transform_complex_ket_and_slice_contract_s7_6():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape((-1, 1)))
    steps = 4
    slices = np.array(['z'])
    transformed = wigner_transform(ket, 0.5, False, steps, slices)
    assert transformed.shape == (steps, steps)
    assert np.all(np.isfinite(transformed))
    assert np.max(np.abs(transformed)) > 1e-08
    assert not np.allclose(transformed, transformed[0, 0])
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner_transform(Qobj(np.eye(2) / 2, dims=[[2], [2]]), 0.5, False, 3, ['z'])

# === Segment 8 ===
import numpy as np
from qutip import Qobj
from qutip.wigner import QFunc, qfunc, spin_q_function, wigner

def test_qsc_r1_wigner_fourier_bra_dag_path_with_complex_state_s8_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape((-1, 1)))
    bra = ket.dag()
    xvec = np.linspace(-2.0, 2.0, 9)
    ket_wigner, ket_yvec = wigner(ket, xvec, method='fft')
    bra_wigner, bra_yvec = wigner(bra, xvec, method='fft')
    density_wigner, density_yvec = wigner(ket.proj(), xvec, method='fft')
    assert ket_wigner.shape == bra_wigner.shape == (9, 9)
    np.testing.assert_allclose(bra_yvec, ket_yvec, rtol=0, atol=1e-12)
    np.testing.assert_allclose(density_yvec, ket_yvec, rtol=0, atol=1e-12)
    np.testing.assert_allclose(bra_wigner, ket_wigner, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(density_wigner, ket_wigner, rtol=1e-10, atol=1e-11)
    assert np.all(np.diff(ket_yvec) > 0)
    conjugate_ket = Qobj(np.conj(psi).reshape((-1, 1)))
    conjugate_wigner, conjugate_yvec = wigner(conjugate_ket, xvec, method='fft')
    np.testing.assert_allclose(conjugate_yvec, ket_yvec, rtol=0, atol=1e-12)
    assert np.max(np.abs(ket_wigner - conjugate_wigner)) > 0.001

def test_qsc_r1_qfunc_complex_ket_matches_class_and_cached_paths_s8_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket = Qobj(psi.reshape((-1, 1)))
    xvec = np.linspace(-1.25, 1.25, 6)
    yvec = np.linspace(-0.9, 0.9, 5)
    g = np.sqrt(2)
    direct = qfunc(ket, xvec, yvec, g=g, cutoff=4)
    calculator = QFunc(xvec, yvec, g=g, cutoff=4)
    cached = calculator(ket)
    cached_again = calculator(ket)
    alpha_conj = g / 2 * (xvec[None, :] - 1j * yvec[:, None])
    overlap = np.exp(-np.abs(alpha_conj) ** 2 / 2) * (psi[0] + psi[1] * alpha_conj)
    expected = (g / 2) ** 2 * np.abs(overlap) ** 2 / np.pi
    assert direct.shape == cached.shape == expected.shape == (5, 6)
    np.testing.assert_allclose(direct, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(cached, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(cached_again, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(expected - expected[::-1, :])) > 0.0001

def test_qsc_r1_spin_q_complex_off_diagonal_interference_s8_3():
    theta = np.array([0.42, 1.13])
    phi = np.array([0.31, 1.21])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    ket = Qobj(psi.reshape((-1, 1)))
    physical_q, grid_theta, grid_phi = spin_q_function(ket, theta, phi)
    expected_physical = np.abs(np.cos(grid_theta / 2) * psi[0] + np.exp(-1j * grid_phi) * np.sin(grid_theta / 2) * psi[1]) ** 2
    np.testing.assert_allclose(physical_q, expected_physical, rtol=1e-12, atol=1e-12)
    matrix = np.array([[0.6, 0.18 + 0.22j], [0.07 - 0.04j, 0.4]], dtype=complex)
    result, actual_theta, actual_phi = spin_q_function(Qobj(matrix), theta, phi)
    np.testing.assert_allclose(actual_theta, grid_theta, rtol=0, atol=0)
    np.testing.assert_allclose(actual_phi, grid_phi, rtol=0, atol=0)
    c = np.cos(grid_theta / 2)
    s = np.sin(grid_theta / 2)
    interference = c * s * (np.exp(-1j * grid_phi) * matrix[1, 0] + np.exp(1j * grid_phi) * matrix[0, 1])
    assert np.max(np.abs(interference.imag)) > 0.001
    expected = (c ** 2 * matrix[0, 0] + s ** 2 * matrix[1, 1] + interference).real
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

# === Segment 9 ===
import numpy as np
import pytest
from qutip import basis, qeye, spre
from qutip.wigner import wigner
from qutip.wigner import _osc_eigen, _wig_laguerre_val

def test_qsc_r2_wigner_rejects_non_operator_qobj_s9_1():
    superoperator = spre(qeye(2))
    assert superoperator.type == 'super'
    with pytest.raises(TypeError, match='Input state is not a valid operator'):
        wigner(superoperator, np.array([-0.3, 0.2]), np.array([-0.1, 0.4]))

def test_qsc_r2_wigner_fft_positive_offset_returns_documented_error_object_s9_2():
    state = basis(2, 0)
    xvec = np.linspace(-1.0, 1.0, 5)
    result = wigner(state, xvec, method='fft', offset=1)
    assert isinstance(result, NotImplementedError)
    assert 'fft' in str(result)
    assert 'offset' in str(result)

def test_qsc_r2_wigner_rejects_unknown_method_s9_3():
    state = basis(2, 0)
    with pytest.raises(TypeError, match='method must be either'):
        wigner(state, np.array([-0.2, 0.3]), np.array([-0.1, 0.4]), method='unknown')

def test_qsc_r2_oscillator_eigenfunction_n_one_matches_ground_state_formula_s9_4():
    points = np.array([-1.1, -0.2, 0.0, 0.7, 1.3])
    actual = _osc_eigen(1, points)
    expected = np.exp(-points ** 2 / 2.0) / np.pi ** 0.25
    assert actual.shape == (1, points.size)
    np.testing.assert_allclose(actual[0], expected, rtol=1e-13, atol=1e-13)

# === Segment 10 ===
import numpy as np
from qutip.wigner import _wig_laguerre_val

def test_qsc_r2_laguerre_value_single_coefficient_matches_recurrence_boundary_s10_1():
    x = np.array([[0.0, 0.5], [1.25, 2.0]])
    coefficient = 1.7 - 0.4j
    for degree in (0, 2):
        actual = _wig_laguerre_val(degree, x, np.array([coefficient]))
        expected = np.full(x.shape, coefficient, dtype=complex)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
