# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmaz
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _assert_qobj_close(actual, expected, atol=1e-10):
    assert isinstance(actual, Qobj)
    assert actual.dims == expected.dims
    assert np.allclose(actual.full(), expected.full(), atol=atol)

def test_measurement_statistics_povm_zero_probability_and_custom_tolerance_s0_1():
    zero = basis(2, 0)
    one = basis(2, 1)
    collapsed, probabilities = measurement_statistics_povm(zero, [zero, one], tol=1e-08)
    assert probabilities == [1.0, 0.0]
    assert collapsed[0] is not None
    assert collapsed[1] is None
    _assert_qobj_close(collapsed[0], zero)
    nearly_zero = (np.sqrt(1.0 - 1e-14) * zero + 1e-07 * one).unit()
    collapsed, probabilities = measurement_statistics_povm(nearly_zero, [zero, one], tol=1e-10)
    assert probabilities[0] > 1.0 - 1e-10
    assert probabilities[1] == 0.0
    assert collapsed[1] is None

def test_measurement_statistics_povm_density_matrix_branch_s0_2():
    zero = basis(2, 0)
    one = basis(2, 1)
    density_matrix = 0.3 * zero.proj() + 0.7 * one.proj()
    collapsed, probabilities = measurement_statistics_povm(density_matrix, [zero.proj(), one.proj()])
    assert np.allclose(probabilities, [0.3, 0.7], atol=1e-12)
    assert np.isclose(sum(probabilities), 1.0, atol=1e-12)
    for state, expected in zip(collapsed, [zero.proj(), one.proj()]):
        assert state is not None
        assert np.isclose(state.tr(), 1.0, atol=1e-12)
        assert np.isclose((state * state).tr(), 1.0, atol=1e-12)
        _assert_qobj_close(state, expected)

def test_measurement_statistics_povm_rejects_nonhermitian_density_matrix_s0_3():
    zero = basis(2, 0)
    one = basis(2, 1)
    plus_with_phase = (zero + 1j * one).unit()
    nonhermitian = Qobj([[1.0, 1.0], [0.0, 0.0]], dims=[[2], [2]])
    with pytest.raises(TypeError, match='non-hermitian'):
        measurement_statistics_povm(nonhermitian, [plus_with_phase.proj(), (zero - 1j * one).unit().proj()])

def test_measurement_statistics_observable_filters_zero_probability_outcomes_s0_4():
    zero = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(zero, sigmaz())
    assert len(values) == len(projectors) == len(probabilities) == 1
    assert np.isclose(values[0], 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 1.0, atol=1e-12)
    _assert_qobj_close(projectors[0], zero.proj())

def test_measurement_statistics_observable_groups_degenerate_eigenvalues_s0_5():
    zero = basis(3, 0)
    one = basis(3, 1)
    two = basis(3, 2)
    operator = Qobj(np.diag([0.0, 1e-12, 2.0]), dims=[[3], [3]])
    state = (zero + one + two).unit()
    values, projectors, probabilities = measurement_statistics_observable(state, operator, tol=1e-10)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert np.allclose(values, [5e-13, 2.0], atol=1e-10)
    assert np.allclose(probabilities, [2.0 / 3.0, 1.0 / 3.0], atol=1e-12)
    first_projector = projectors[0]
    second_projector = projectors[1]
    _assert_qobj_close(first_projector, zero.proj() + one.proj(), atol=1e-09)
    _assert_qobj_close(second_projector, two.proj(), atol=1e-09)
    _assert_qobj_close(first_projector * second_projector, Qobj(np.zeros((3, 3))))
    _assert_qobj_close(first_projector + second_projector, qeye(3))

def test_measurement_statistics_observable_density_matrix_and_identity_degeneracy_s0_6():
    zero = basis(2, 0)
    one = basis(2, 1)
    density_matrix = 0.25 * zero.proj() + 0.75 * one.proj()
    values, projectors, probabilities = measurement_statistics_observable(density_matrix, qeye(2))
    assert len(values) == len(projectors) == len(probabilities) == 1
    assert np.isclose(values[0], 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 1.0, atol=1e-12)
    _assert_qobj_close(projectors[0], qeye(2))

def test_measure_observable_is_deterministic_with_seed_and_collapses_state_s0_7():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + 2.0 * one).unit()
    np.random.seed(42)
    value, collapsed = measure_observable(state, sigmaz())
    assert value in (-1.0, 1.0)
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    if np.isclose(value, 1.0):
        _assert_qobj_close(collapsed, zero)
    else:
        _assert_qobj_close(collapsed, one)

def test_measure_observable_density_matrix_collapse_s0_8():
    zero = basis(2, 0)
    one = basis(2, 1)
    density_matrix = 0.4 * zero.proj() + 0.6 * one.proj()
    np.random.seed(42)
    value, collapsed = measure_observable(density_matrix, sigmaz())
    assert value in (-1.0, 1.0)
    assert np.isclose(collapsed.tr(), 1.0, atol=1e-12)
    assert np.isclose((collapsed * collapsed).tr(), 1.0, atol=1e-12)
    if np.isclose(value, 1.0):
        _assert_qobj_close(collapsed, zero.proj())
    else:
        _assert_qobj_close(collapsed, one.proj())

def test_measure_povm_returns_valid_index_and_normalized_collapsed_ket_s0_9():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + 2.0 * one).unit()
    np.random.seed(42)
    index, collapsed = measure_povm(state, [zero, one])
    assert index in (0, 1)
    assert collapsed is not None
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    if index == 0:
        _assert_qobj_close(collapsed, zero)
    else:
        _assert_qobj_close(collapsed, one)

def test_measure_povm_density_matrix_and_dispatch_statistics_s0_10():
    zero = basis(2, 0)
    one = basis(2, 1)
    density_matrix = 0.2 * zero.proj() + 0.8 * one.proj()
    povm = [zero.proj(), one.proj()]
    direct = measurement_statistics_povm(density_matrix, povm)
    dispatched = measurement_statistics(density_matrix, povm)
    assert np.allclose(direct[1], dispatched[1], atol=1e-12)
    assert np.allclose(direct[1], [0.2, 0.8], atol=1e-12)
    np.random.seed(42)
    index, collapsed = measure(density_matrix, povm)
    assert index in (0, 1)
    assert collapsed is not None
    assert np.isclose(collapsed.tr(), 1.0, atol=1e-12)
    _assert_qobj_close(collapsed, [zero.proj(), one.proj()][index])

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmaz
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measurement_statistics, measure

def _assert_qobj_close_s1(actual, expected, atol=1e-10):
    assert isinstance(actual, Qobj)
    assert actual.dims == expected.dims
    assert np.allclose(actual.full(), expected.full(), atol=atol)

def test_measurement_statistics_povm_ket_projectors_and_collapsed_states_s1_1():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + (1.0 + 2j) * one).unit()
    collapsed, probabilities = measurement_statistics_povm(state, [zero, one])
    assert len(collapsed) == 2
    assert np.allclose(probabilities, [1.0 / 6.0, 5.0 / 6.0], atol=1e-12)
    assert np.isclose(sum(probabilities), 1.0, atol=1e-12)
    for result, expected in zip(collapsed, (zero, one)):
        assert result.isket
        assert np.isclose(result.norm(), 1.0, atol=1e-12)
        _assert_qobj_close_s1(result.proj(), expected.proj())

def test_measurement_statistics_povm_completeness_and_input_validation_s1_2():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + one).unit()
    projectors = [zero.proj(), one.proj()]
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(state, [zero.proj()])
    with pytest.raises(ValueError, match='all operators or all kets'):
        measurement_statistics_povm(state, [zero, one.proj()])
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_povm(np.array([1.0, 0.0]), projectors)
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, [basis(3, i).proj() for i in range(3)])

def test_measurement_statistics_observable_non_degenerate_ket_s1_3():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + (1.0 + 1j) * one).unit()
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz())
    assert len(values) == len(projectors) == len(probabilities) == 2
    assert np.allclose(sorted(values), [-1.0, 1.0], atol=1e-12)
    assert np.isclose(sum(probabilities), 1.0, atol=1e-12)
    expected_projectors = {1.0: zero.proj(), -1.0: one.proj()}
    for value, projector, probability in zip(values, projectors, probabilities):
        expected = expected_projectors[float(np.real(value))]
        _assert_qobj_close_s1(projector, expected)
        _assert_qobj_close_s1(projector * projector, projector)
        _assert_qobj_close_s1(projector.dag(), projector)
        assert np.isclose(probability, (state.dag() * expected * state).real, atol=1e-12)
    _assert_qobj_close_s1(sum(projectors), qeye(2))

def test_measurement_dispatch_for_observable_matches_direct_statistics_s1_4():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + 1j * one).unit()
    direct = measurement_statistics_observable(state, sigmaz())
    dispatched = measurement_statistics(state, sigmaz())
    assert len(direct) == len(dispatched) == 3
    assert np.allclose(direct[0], dispatched[0], atol=1e-12)
    assert np.allclose(direct[2], dispatched[2], atol=1e-12)
    for direct_projector, dispatched_projector in zip(direct[1], dispatched[1]):
        _assert_qobj_close_s1(direct_projector, dispatched_projector)
    np.random.seed(42)
    value, collapsed = measure(state, sigmaz())
    assert value in (-1.0, 1.0)
    assert collapsed.isket
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    expected = zero if np.isclose(value, 1.0) else one
    _assert_qobj_close_s1(collapsed.proj(), expected.proj())

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmaz, tensor
from qutip.measurement import measurement_statistics_observable, measurement_statistics_povm

def _assert_qobj_close_s2(actual, expected, atol=1e-10):
    assert isinstance(actual, Qobj)
    assert actual.dims == expected.dims
    assert np.allclose(actual.full(), expected.full(), atol=atol)

def test_observable_accepts_negligible_imaginary_probabilities_s2_1():
    state = Qobj(np.diag([0.7 + 1e-12j, 0.3 - 1e-12j]))
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz(), tol=1e-08)
    assert np.allclose(values, [-1, 1], atol=1e-12)
    assert np.allclose(probabilities, [0.3, 0.7], atol=1e-10)
    assert all((np.isreal(p) for p in probabilities))
    _assert_qobj_close_s2(projectors[0], basis(2, 1).proj())
    _assert_qobj_close_s2(projectors[1], basis(2, 0).proj())
    _assert_qobj_close_s2(projectors[0] + projectors[1], qeye(2))
    assert np.isclose(sum(probabilities), 1.0, atol=1e-10)

def test_observable_rejects_materially_complex_probability_s2_2():
    state = Qobj(np.diag([0.7 + 0.001j, 0.3 - 0.001j]))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, sigmaz(), tol=1e-08)

def test_povm_density_matrix_rejects_materially_complex_trace_s2_3():
    state = Qobj(np.diag([0.8 + 0.001j, 0.2 - 0.001j]))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(state, ops, tol=1e-08)

def test_measurement_input_rejects_non_operator_and_invalid_states_s2_4():
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(basis(2, 0), 1)
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(qeye(2) / 2, qeye(4))
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(basis(2, 0).dag(), sigmaz())

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmaz, tensor
from qutip.measurement import measurement_statistics_observable, measurement_statistics_povm

def _assert_qobj_close_s3(actual, expected, atol=1e-10):
    assert isinstance(actual, Qobj)
    assert actual.dims == expected.dims
    assert np.allclose(actual.full(), expected.full(), atol=atol)

def test_observable_accepts_negligible_imaginary_probabilities_s3_1():
    state = Qobj(np.diag([0.7 + 1e-12j, 0.3 - 1e-12j]))
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz(), tol=1e-08)
    assert np.allclose(values, [-1, 1], atol=1e-12)
    assert np.allclose(probabilities, [0.3, 0.7], atol=1e-10)
    assert all((np.isreal(p) for p in probabilities))
    _assert_qobj_close_s3(projectors[0], basis(2, 1).proj())
    _assert_qobj_close_s3(projectors[1], basis(2, 0).proj())
    _assert_qobj_close_s3(projectors[0] + projectors[1], qeye(2))
    assert np.isclose(sum(probabilities), 1.0, atol=1e-10)

def test_observable_rejects_materially_complex_probability_s3_2():
    state = Qobj(np.diag([0.7 + 0.001j, 0.3 - 0.001j]))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, sigmaz(), tol=1e-08)

def test_povm_density_matrix_rounds_small_outcome_to_zero_s3_3():
    zero = basis(2, 0)
    one = basis(2, 1)
    ket_00 = tensor(zero, zero)
    ket_11 = tensor(one, one)
    psi = np.sqrt(0.8) * ket_00 + 1j * np.sqrt(0.2) * ket_11
    state = psi.proj() + 1e-12j * (ket_00.proj() - ket_11.proj())
    ops = [tensor(zero.proj(), qeye(2)), tensor(one.proj(), qeye(2))]
    _assert_qobj_close_s3(ops[0] + ops[1], tensor(qeye(2), qeye(2)))
    collapsed, probabilities = measurement_statistics_povm(state, ops, tol=0.25)
    assert probabilities == pytest.approx([0.8, 0.0], abs=1e-10)
    assert all((np.isreal(p) for p in probabilities))
    _assert_qobj_close_s3(collapsed[0], ket_00.proj())
    assert np.isclose(collapsed[0].tr(), 1.0, atol=1e-10)
    assert collapsed[1] is None

def test_povm_density_matrix_rejects_materially_complex_trace_s3_4():
    state = Qobj(np.diag([0.8 + 0.001j, 0.2 - 0.001j]))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(state, ops, tol=1e-08)

def test_measurement_input_rejects_non_operator_and_invalid_states_s3_5():
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(basis(2, 0), 1)
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(qeye(2) / 2, qeye(4))
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(basis(2, 0).dag(), sigmaz())

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _qsc_r1_isometry(rng, rows, columns):
    z = rng.normal(size=(rows, columns)) + 1j * rng.normal(size=(rows, columns))
    q, r = np.linalg.qr(z, mode='reduced')
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _qsc_r1_input_state(rng, dimension, mixed):
    if mixed:
        a = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
        rho = a @ a.conj().T
        rho /= np.trace(rho).real
        return (Qobj(rho), rho)
    amplitudes = np.arange(1, dimension + 1, dtype=float)
    phases = np.exp(1j * (0.19 + 0.61 * np.arange(dimension)))
    psi = amplitudes * phases
    psi /= np.linalg.norm(psi)
    return (Qobj(psi), np.outer(psi, psi.conj()))

def _qsc_r1_assert_state(result, expected_density, pure):
    if pure:
        assert result.isket
        vector = result.full().ravel()
        actual_density = np.outer(vector, vector.conj())
    else:
        assert result.isoper
        actual_density = result.full()
    np.testing.assert_allclose(actual_density, expected_density, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(actual_density, actual_density.conj().T, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.trace(actual_density), 1.0, rtol=0, atol=1e-10)
    assert np.linalg.eigvalsh(actual_density).min() >= -1e-10
    y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    dimension = expected_density.shape[0]
    if dimension == 4:
        y = np.kron(np.eye(2), y2)
    else:
        y = np.zeros((dimension, dimension), dtype=complex)
        y[:2, :2] = y2
    actual_y = np.vdot(vector, y @ vector) if pure else np.trace(y @ actual_density)
    np.testing.assert_allclose(actual_y, np.trace(y @ expected_density), rtol=1e-08, atol=1e-10)
    return actual_density

@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
def test_qsc_r1_general_complex_kraus_statistics_match_numpy_s4_1(dimension, mixed, statistics):
    rng = np.random.default_rng(42)
    isometry = _qsc_r1_isometry(rng, 2 * dimension, dimension)
    kraus = [isometry[:dimension], isometry[dimension:]]
    state, rho = _qsc_r1_input_state(rng, dimension, mixed)
    original_state = state.full().copy()
    for k in kraus:
        assert np.linalg.norm(k - k.conj().T) > 1e-06
        assert np.linalg.norm(k - k.T) > 1e-06
        assert np.linalg.norm(k.imag) > 1e-06
    assert np.linalg.norm(rho.imag) > 1e-06
    identity = np.eye(dimension)
    np.testing.assert_allclose(sum((k.conj().T @ k for k in kraus)), identity, rtol=0, atol=1e-12)
    assert np.linalg.norm(sum((k @ k.conj().T for k in kraus)) - identity) > 1e-06
    unnormalized = [k @ rho @ k.conj().T for k in kraus]
    expected_probabilities = np.array([np.trace(sigma).real for sigma in unnormalized])
    assert np.all(expected_probabilities > 1e-08)
    collapsed, probabilities = statistics(state, [Qobj(k) for k in kraus])
    assert len(collapsed) == len(probabilities) == 2
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
    ensemble = np.zeros_like(rho)
    for result, probability, sigma, expected_probability in zip(collapsed, probabilities, unnormalized, expected_probabilities):
        actual_density = _qsc_r1_assert_state(result, sigma / expected_probability, pure=not mixed)
        assert result.dims == state.dims
        ensemble += probability * actual_density
    np.testing.assert_allclose(ensemble, sum(unnormalized), rtol=1e-09, atol=1e-11)
    np.testing.assert_array_equal(state.full(), original_state)

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r1_povm_basis_covariance_and_kraus_phase_invariance_s4_2(mixed):
    rng = np.random.default_rng(42)
    dimension = 3
    isometry = _qsc_r1_isometry(rng, 2 * dimension, dimension)
    kraus = [isometry[:dimension], isometry[dimension:]]
    state, rho = _qsc_r1_input_state(rng, dimension, mixed)
    v = _qsc_r1_isometry(rng, dimension, dimension)
    base_states, base_probabilities = measurement_statistics_povm(state, [Qobj(k) for k in kraus])
    rotated_state = Qobj(v @ rho @ v.conj().T if mixed else v @ state.full())
    rotated_states, rotated_probabilities = measurement_statistics_povm(rotated_state, [Qobj(v @ k @ v.conj().T) for k in kraus])
    phased_states, phased_probabilities = measurement_statistics_povm(state, [Qobj(np.exp(1j * angle) * k) for angle, k in zip([0.37, -0.83], kraus)])
    np.testing.assert_allclose(rotated_probabilities, base_probabilities, atol=1e-11)
    np.testing.assert_allclose(phased_probabilities, base_probabilities, atol=1e-11)
    for i, k in enumerate(kraus):
        sigma = k @ rho @ k.conj().T
        probability = np.trace(sigma).real
        expected = sigma / probability
        np.testing.assert_allclose(base_probabilities[i], probability)
        _qsc_r1_assert_state(base_states[i], expected, pure=not mixed)
        _qsc_r1_assert_state(phased_states[i], expected, pure=not mixed)
        _qsc_r1_assert_state(rotated_states[i], v @ expected @ v.conj().T, pure=not mixed)
    if not mixed:
        density_states, density_probabilities = measurement_statistics_povm(Qobj(rho), [Qobj(k) for k in kraus])
        np.testing.assert_allclose(density_probabilities, base_probabilities, atol=1e-11)
        for ket_result, density_result in zip(base_states, density_states):
            vector = ket_result.full().ravel()
            _qsc_r1_assert_state(density_result, np.outer(vector, vector.conj()), pure=False)

@pytest.mark.parametrize('routine', [measurement_statistics_povm, measurement_statistics, measure_povm, measure])
def test_qsc_r1_completeness_requires_adjoint_not_operator_square_s4_3(routine):
    k = np.array([[1, 0.37 + 0.61j], [0, -1]], dtype=complex)
    rho = Qobj([[0.57, 0.13 + 0.19j], [0.13 - 0.19j, 0.43]])
    np.testing.assert_allclose(k @ k, np.eye(2), atol=1e-14)
    assert np.linalg.norm(k.conj().T @ k - np.eye(2)) > 0.1
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        routine(rho, [Qobj(k)])

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r1_single_complex_unitary_instrument_round_trip_s4_4(mixed):
    rng = np.random.default_rng(42)
    u = _qsc_r1_isometry(rng, 3, 3)
    state, rho = _qsc_r1_input_state(rng, 3, mixed)
    assert np.linalg.norm(u - u.conj().T) > 1e-06
    assert np.linalg.norm(u @ u - np.eye(3)) > 1e-06
    for statistics in (measurement_statistics_povm, measurement_statistics):
        collapsed, probabilities = statistics(state, [Qobj(u)])
        np.testing.assert_allclose(probabilities, [1.0], atol=1e-12)
        _qsc_r1_assert_state(collapsed[0], u @ rho @ u.conj().T, pure=not mixed)
        restored, reverse_probabilities = statistics(collapsed[0], [Qobj(u.conj().T)])
        np.testing.assert_allclose(reverse_probabilities, [1.0], atol=1e-12)
        _qsc_r1_assert_state(restored[0], rho, pure=not mixed)

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r1_complex_basis_kets_define_projective_measurement_s4_5(mixed):
    rng = np.random.default_rng(42)
    u = _qsc_r1_isometry(rng, 3, 3)
    state, rho = _qsc_r1_input_state(rng, 3, mixed)
    projectors = [np.outer(u[:, i], u[:, i].conj()) for i in range(3)]
    expected_probabilities = [np.trace(projector @ rho).real for projector in projectors]
    assert min(expected_probabilities) > 1e-08
    operator_variants = [[Qobj(u[:, i]) for i in range(3)], [Qobj(projector) for projector in projectors], [Qobj(np.exp(1j * (0.31 + 0.29 * i)) * u[:, i]) for i in range(3)]]
    for statistics in (measurement_statistics_povm, measurement_statistics):
        for operators in operator_variants:
            collapsed, probabilities = statistics(state, operators)
            assert len(collapsed) == 3
            np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-09, atol=1e-11)
            for result, projector in zip(collapsed, projectors):
                _qsc_r1_assert_state(result, projector, pure=not mixed)

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r1_povm_tolerance_keeps_original_outcome_positions_s4_6(mixed):
    expected = np.array([0.375, 2.0 ** (-20), 0.625 - 2.0 ** (-20)])
    psi = np.sqrt(expected) * np.exp(1j * np.array([0.13, 0.57, 1.31]))
    rho = np.outer(psi, psi.conj())
    state = Qobj(rho if mixed else psi)
    operators = [basis(3, i).proj() for i in range(3)]
    for statistics in (measurement_statistics_povm, measurement_statistics):
        for tolerance in (0.0001, 1e-08):
            collapsed, probabilities = statistics(state, operators, tol=tolerance)
            retained = np.where(expected >= tolerance, expected, 0.0)
            assert len(collapsed) == len(probabilities) == 3
            np.testing.assert_allclose(probabilities, retained, rtol=1e-09, atol=1e-12)
            np.testing.assert_allclose(sum(probabilities), retained.sum(), atol=1e-12)
            for i, probability in enumerate(retained):
                if probability == 0:
                    assert collapsed[i] is None
                else:
                    _qsc_r1_assert_state(collapsed[i], operators[i].full(), pure=not mixed)

def test_qsc_r1_povm_probability_threshold_is_inclusive_s4_7():
    rng = np.random.default_rng(42)
    u = _qsc_r1_isometry(rng, 2, 2)
    rho = np.array([[0.5, 0.125 + 0.125j], [0.125 - 0.125j, 0.5]], dtype=complex)
    operators = [0.5 * qeye(2), Qobj(np.sqrt(0.75) * u)]
    for statistics in (measurement_statistics_povm, measurement_statistics):
        for tolerance, keep_first in [(0.25, True), (0.25001, False)]:
            collapsed, probabilities = statistics(Qobj(rho), operators, tol=tolerance)
            np.testing.assert_allclose(probabilities, [0.25 if keep_first else 0.0, 0.75], atol=1e-12)
            if keep_first:
                _qsc_r1_assert_state(collapsed[0], rho, pure=False)
            else:
                assert collapsed[0] is None
            _qsc_r1_assert_state(collapsed[1], u @ rho @ u.conj().T, pure=False)

@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('statistics', [measurement_statistics_observable, measurement_statistics])
def test_qsc_r1_complex_observable_statistics_match_spectral_oracle_s4_8(mixed, statistics):
    rng = np.random.default_rng(42)
    u = _qsc_r1_isometry(rng, 3, 3)
    spectrum = np.array([-1.7, 0.2, 2.3])
    h = u @ np.diag(spectrum) @ u.conj().T
    h = (h + h.conj().T) / 2
    state, rho = _qsc_r1_input_state(rng, 3, mixed)
    assert np.linalg.norm(h @ rho - rho @ h) > 1e-06
    expected_projectors = [np.outer(u[:, i], u[:, i].conj()) for i in range(3)]
    expected_probabilities = [np.trace(projector @ rho).real for projector in expected_projectors]
    values, projectors, probabilities = statistics(state, Qobj(h))
    np.testing.assert_allclose(values, spectrum, atol=1e-10)
    np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-10)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
    assert len(projectors) == 3
    actual_projectors = [projector.full() for projector in projectors]
    np.testing.assert_allclose(sum(actual_projectors), np.eye(3), atol=1e-10)
    for value, actual, expected in zip(values, actual_projectors, expected_projectors):
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_allclose(actual @ actual, actual, atol=1e-10)
        np.testing.assert_allclose(h @ actual, value * actual, atol=1e-10)
        np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-10)
    np.testing.assert_allclose(np.dot(values, probabilities), np.trace(h @ rho), atol=1e-10)
    np.testing.assert_allclose(np.dot(np.asarray(values) ** 2, probabilities), np.trace(h @ h @ rho), atol=1e-10)

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r1_degenerate_observable_sampling_preserves_coherence_s4_9(mixed, monkeypatch):
    rng = np.random.default_rng(42)
    u = _qsc_r1_isometry(rng, 4, 4)
    coefficients = np.sqrt([0.12, 0.23, 0.29, 0.36]) * np.exp(1j * np.array([0.0, 0.37, 0.73, 1.19]))
    rho_in_basis = np.outer(coefficients, coefficients.conj())
    if mixed:
        rho_in_basis = 0.72 * rho_in_basis + 0.28 * np.diag([0.1, 0.2, 0.3, 0.4])
    rho = u @ rho_in_basis @ u.conj().T
    state = Qobj(rho, dims=[[2, 2], [2, 2]]) if mixed else Qobj(u @ coefficients, dims=[[2, 2], [1]])
    spectrum = np.array([-0.8, -0.8, 1.4, 1.4])
    h = u @ np.diag(spectrum) @ u.conj().T
    h = (h + h.conj().T) / 2
    observable = Qobj(h, dims=[[2, 2], [2, 2]])
    expected_values = [-0.8, 1.4]
    expected_projectors = [u[:, :2] @ u[:, :2].conj().T, u[:, 2:] @ u[:, 2:].conj().T]
    expected_probabilities = np.array([np.trace(p @ rho).real for p in expected_projectors])
    swap = np.eye(4)[[0, 2, 1, 3]]
    assert np.linalg.norm(swap @ rho @ swap.T - rho) > 1e-06
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, observable, tol=1e-09)
        np.testing.assert_allclose(values, expected_values, atol=1e-10)
        np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-10)
        assert len(projectors) == 2
        for value, actual, expected in zip(values, projectors, expected_projectors):
            matrix = actual.full()
            np.testing.assert_allclose(matrix, expected, atol=1e-10)
            np.testing.assert_allclose(np.trace(matrix), 2.0, atol=1e-10)
            np.testing.assert_allclose(h @ matrix, value * matrix, atol=1e-10)
    selected = 0
    calls = []

    def choose_outcome(count, p):
        assert count == 2
        np.testing.assert_allclose(p, expected_probabilities, atol=1e-10)
        np.testing.assert_allclose(np.sum(p), 1.0, atol=1e-12)
        calls.append(selected)
        return selected
    monkeypatch.setattr(np.random, 'choice', choose_outcome)
    for selected in range(2):
        projector = expected_projectors[selected]
        expected_state = projector @ rho @ projector / expected_probabilities[selected]
        for sampler in (measure_observable, measure):
            value, collapsed = sampler(state, observable, tol=1e-09)
            assert value == pytest.approx(expected_values[selected], abs=1e-10)
            assert collapsed.dims == state.dims
            _qsc_r1_assert_state(collapsed, expected_state, pure=not mixed)
            repeat_values, repeat_projectors, repeat_probabilities = measurement_statistics_observable(collapsed, observable, tol=1e-09)
            np.testing.assert_allclose(repeat_values, [expected_values[selected]], atol=1e-10)
            np.testing.assert_allclose(repeat_probabilities, [1.0], atol=1e-10)
            np.testing.assert_allclose(repeat_projectors[0].full(), projector, atol=1e-10)
    assert calls == [0, 0, 1, 1]

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r1_povm_sampling_uses_probabilities_and_original_indices_s4_10(mixed, monkeypatch):
    rng = np.random.default_rng(42)
    isometry = _qsc_r1_isometry(rng, 4, 2)
    kraus = [isometry[:2], np.zeros((2, 2), dtype=complex), isometry[2:]]
    state, rho = _qsc_r1_input_state(rng, 2, mixed)
    operators = [Qobj(k) for k in kraus]
    unnormalized = [k @ rho @ k.conj().T for k in kraus]
    expected_probabilities = np.array([np.trace(sigma).real for sigma in unnormalized])
    collapsed, probabilities = measurement_statistics_povm(state, operators, tol=1e-10)
    np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-11)
    assert probabilities[1] == 0.0
    assert collapsed[1] is None
    selected = 0
    calls = []

    def choose_outcome(count, p):
        assert count == 3
        np.testing.assert_allclose(p, expected_probabilities, atol=1e-11)
        assert p[1] == 0.0
        np.testing.assert_allclose(np.sum(p), 1.0, atol=1e-12)
        calls.append(selected)
        return selected
    monkeypatch.setattr(np.random, 'choice', choose_outcome)
    for selected in (0, 2):
        expected_state = unnormalized[selected] / expected_probabilities[selected]
        for sampler in (measure_povm, measure):
            index, result = sampler(state, operators, tol=1e-10)
            assert index == selected
            assert result.dims == state.dims
            _qsc_r1_assert_state(result, expected_state, pure=not mixed)
    assert calls == [0, 0, 2, 2]

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r1_observable_tolerance_groups_spectrum_and_filters_zeros_s4_11(mixed):
    rng = np.random.default_rng(42)
    u = _qsc_r1_isometry(rng, 3, 3)
    spectrum = np.array([-0.75, -0.75 + 0.0002, 1.4])
    h = u @ np.diag(spectrum) @ u.conj().T
    h = (h + h.conj().T) / 2
    observable = Qobj(h)
    coefficients = np.sqrt([0.27, 0.33, 0.4]) * np.exp(1j * np.array([0.0, 0.43, 1.17]))
    psi = u @ coefficients
    rho = np.outer(psi, psi.conj())
    if mixed:
        rho = 0.8 * rho + 0.2 * np.eye(3) / 3
    state = Qobj(rho if mixed else psi)
    for statistics in (measurement_statistics_observable, measurement_statistics):
        for tolerance, groups in [(0.001, ((0, 1), (2,))), (1e-08, ((0,), (1,), (2,)))]:
            values, projectors, probabilities = statistics(state, observable, tol=tolerance)
            expected_projectors = [u[:, group] @ u[:, group].conj().T for group in groups]
            expected_values = [np.mean(spectrum[list(group)]) for group in groups]
            expected_probabilities = [np.trace(projector @ rho).real for projector in expected_projectors]
            np.testing.assert_allclose(values, expected_values, atol=1e-10)
            np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-09)
            assert len(projectors) == len(groups)
            for actual, expected in zip(projectors, expected_projectors):
                np.testing.assert_allclose(actual.full(), expected, rtol=1e-08, atol=1e-09)
        eigenket = Qobj(u[:, 2])
        eigenstate = eigenket.proj() if mixed else eigenket
        values, projectors, probabilities = statistics(eigenstate, observable)
        np.testing.assert_allclose(values, [spectrum[2]], atol=1e-10)
        np.testing.assert_allclose(probabilities, [1.0], atol=1e-10)
        assert len(projectors) == 1
        np.testing.assert_allclose(projectors[0].full(), np.outer(u[:, 2], u[:, 2].conj()), atol=1e-10)

@pytest.mark.parametrize('routine,povm', [(measurement_statistics_observable, False), (measure_observable, False), (measurement_statistics_povm, True), (measure_povm, True), (measurement_statistics, False), (measurement_statistics, True), (measure, False), (measure, True)])
@pytest.mark.parametrize('case', ['non_qobj_state', 'bra_state', 'wrong_ket_dimension', 'wrong_density_dimension', 'same_shape_ket_tensor_dims', 'same_shape_density_tensor_dims'])
def test_qsc_r1_public_apis_validate_state_type_and_dimensions_s4_12(routine, povm, case):
    operator = qeye(2)
    error = ValueError
    if case == 'non_qobj_state':
        state = np.array([0.6, 0.8j])
        error = TypeError
        message = 'state must be a Qobj'
    elif case == 'bra_state':
        state = Qobj([0.6, 0.8j]).dag()
        message = 'state must be a ket or a density matrix'
    elif case == 'wrong_ket_dimension':
        state = basis(3, 0)
        message = 'op and state dims should be compatible when state is a ket'
    elif case == 'wrong_density_dimension':
        state = basis(3, 0).proj()
        message = 'op and state dims should match when state is a density matrix'
    else:
        operator = qeye(4)
        ket = Qobj(np.array([1, 2j, 3, 4j]) / np.sqrt(30), dims=[[2, 2], [1]])
        if case == 'same_shape_ket_tensor_dims':
            state = ket
            message = 'op and state dims should be compatible when state is a ket'
        else:
            state = ket.proj()
            message = 'op and state dims should match when state is a density matrix'
    with pytest.raises(error, match=message):
        routine(state, [operator] if povm else operator)

def test_qsc_r1_public_apis_reject_invalid_operator_specifications_s4_13():
    state = Qobj([0.6, 0.8 * np.exp(0.43j)])
    for routine in (measurement_statistics_observable, measure_observable):
        with pytest.raises(TypeError, match='op must be a Qobj'):
            routine(state, np.eye(2))
    for routine in (measurement_statistics_observable, measure_observable, measurement_statistics, measure):
        with pytest.raises(ValueError, match='op must be all operators or all kets'):
            routine(state, basis(2, 0))
    nonorthogonal_ket = Qobj([0.8, 0.6 * np.exp(0.73j)])
    for routine in (measurement_statistics_povm, measure_povm, measurement_statistics, measure):
        with pytest.raises(ValueError, match='op must be all operators or all kets'):
            routine(state, [qeye(2), basis(2, 0)])
        with pytest.raises(ValueError, match='measurement operators must sum to identity'):
            routine(state, [basis(2, 0), nonorthogonal_ket])

def test_qsc_r1_public_apis_reject_complex_measurement_probabilities_s4_14():
    invalid_density = Qobj([[0.6 + 0.2j, 0.1 + 0.07j], [0.1 - 0.07j, 0.4 - 0.2j]])
    assert not invalid_density.isherm
    np.testing.assert_allclose(invalid_density.tr(), 1.0, atol=1e-14)
    operators = [basis(2, 0).proj(), basis(2, 1).proj()]
    observable = Qobj(np.diag([-1.0, 2.0]))
    cases = [(measurement_statistics_povm, operators), (measure_povm, operators), (measurement_statistics, operators), (measure, operators), (measurement_statistics_observable, observable), (measure_observable, observable), (measurement_statistics, observable), (measure, observable)]
    for routine, specification in cases:
        with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
            routine(invalid_density, specification, tol=1e-09)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye
import qutip.measurement as measurement
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _complex_unitary(seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _complex_state():
    return np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])

def _complex_density():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    product = a @ a.conj().T
    return product / np.trace(product)

def _instrument():
    u = _complex_unitary(17)
    return [np.diag(np.sqrt([0.8, 0.3])) @ u, np.diag(np.sqrt([0.2, 0.7])) @ u]

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_complex_povm_probabilities_and_postmeasurement_states_s5_1(density):
    matrices = _instrument()
    np.testing.assert_allclose(sum((k.conj().T @ k for k in matrices)), np.eye(2), atol=1e-12)
    ops = [Qobj(k) for k in matrices]
    vector = _complex_state()
    rho = _complex_density() if density else np.outer(vector, vector.conj())
    state = Qobj(rho) if density else Qobj(vector)
    collapsed, probabilities = measurement_statistics_povm(state, ops)
    dispatched, dispatched_probabilities = measurement_statistics(state, ops)
    expected_probabilities = [np.real(np.trace(k @ rho @ k.conj().T)) for k in matrices]
    np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-12)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
    np.testing.assert_allclose(dispatched_probabilities, expected_probabilities, atol=1e-12)
    for index, k in enumerate(matrices):
        expected_rho = k @ rho @ k.conj().T / expected_probabilities[index]
        actual_rho = collapsed[index].full() if density else collapsed[index].proj().full()
        dispatched_rho = dispatched[index].full() if density else dispatched[index].proj().full()
        np.testing.assert_allclose(actual_rho, expected_rho, atol=1e-12)
        np.testing.assert_allclose(dispatched_rho, expected_rho, atol=1e-12)
        np.testing.assert_allclose(np.trace(actual_rho), 1.0, atol=1e-12)
        if not density:
            expected_y = np.real(np.trace(expected_rho @ np.array([[0, -1j], [1j, 0]])))
            actual_y = np.real(np.trace(actual_rho @ np.array([[0, -1j], [1j, 0]])))
            np.testing.assert_allclose(actual_y, expected_y, atol=1e-12)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_povm_covariance_under_complex_basis_change_s5_2(density):
    v = _complex_unitary(29)
    matrices = _instrument()
    vector = _complex_state()
    rho = _complex_density() if density else np.outer(vector, vector.conj())
    state = Qobj(rho) if density else Qobj(vector)
    transformed_state = Qobj(v @ rho @ v.conj().T) if density else Qobj(v @ vector)
    original, probabilities = measurement_statistics_povm(state, [Qobj(k) for k in matrices])
    transformed, transformed_probabilities = measurement_statistics_povm(transformed_state, [Qobj(v @ k @ v.conj().T) for k in matrices])
    np.testing.assert_allclose(transformed_probabilities, probabilities, atol=1e-12)
    for before, after in zip(original, transformed):
        before_rho = before.full() if density else before.proj().full()
        after_rho = after.full() if density else after.proj().full()
        np.testing.assert_allclose(after_rho, v @ before_rho @ v.conj().T, atol=1e-12)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_ket_projector_povm_and_impossible_outcome_s5_3(density):
    phase = np.exp(1j * np.pi / 3)
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    state = Qobj(np.array([0.6, 0.8 * phase]))
    if density:
        state = state.proj()
    ket_states, ket_probabilities = measurement_statistics_povm(state, [k0, k1])
    operator_states, operator_probabilities = measurement_statistics_povm(state, [k0.proj(), k1.proj()])
    np.testing.assert_allclose(ket_probabilities, [0.36, 0.64], atol=1e-12)
    np.testing.assert_allclose(operator_probabilities, ket_probabilities, atol=1e-12)
    for index, (from_kets, from_operators) in enumerate(zip(ket_states, operator_states)):
        expected = (k0 if index == 0 else k1).proj().full()
        for collapsed in (from_kets, from_operators):
            actual = collapsed.full() if density else collapsed.proj().full()
            np.testing.assert_allclose(actual, expected, atol=1e-12)
    impossible_state = k0.proj() if density else k0
    collapsed, probabilities = measurement_statistics_povm(impossible_state, [k0.proj(), k1.proj()])
    np.testing.assert_allclose(probabilities, [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(collapsed[0].full() if density else collapsed[0].proj().full(), k0.proj().full(), atol=1e-12)
    assert collapsed[1] is None

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_observable_degenerate_subspace_quantitative_oracle_s5_4(density):
    diagonal = np.array([2.0, -1.0, 2.0, 3.0])
    op = Qobj(np.diag(diagonal))
    psi = np.sqrt([0.2, 0.3, 0.4, 0.1]).astype(complex)
    psi *= np.exp(1j * np.array([0.0, 0.37, 0.73, 1.21]))
    state = Qobj(np.outer(psi, psi.conj())) if density else Qobj(psi)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    dispatched_values, dispatched_projectors, dispatched_probabilities = measurement_statistics(state, op)
    expected_projectors = [np.diag([0, 1, 0, 0]), np.diag([1, 0, 1, 0]), np.diag([0, 0, 0, 1])]
    np.testing.assert_allclose(values, [-1.0, 2.0, 3.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, [0.3, 0.6, 0.1], atol=1e-12)
    np.testing.assert_allclose(dispatched_values, values, atol=1e-12)
    np.testing.assert_allclose(dispatched_probabilities, probabilities, atol=1e-12)
    for eigenvalue, projector, dispatched_projector, expected in zip(values, projectors, dispatched_projectors, expected_projectors):
        np.testing.assert_allclose(projector.full(), expected, atol=1e-12)
        np.testing.assert_allclose(dispatched_projector.full(), expected, atol=1e-12)
        np.testing.assert_allclose(np.diag(diagonal) @ projector.full(), eigenvalue * projector.full(), atol=1e-12)
    np.testing.assert_allclose(sum((projector.full() for projector in projectors)), np.eye(4), atol=1e-12)

def test_qsc_r2_observable_near_degenerate_grouping_and_probability_threshold_s5_5():
    op = Qobj(np.diag([-1.0, -1.0 + 1e-09, 2.0]))
    psi = np.array([np.sqrt(0.2), np.sqrt(0.3) * np.exp(0.37j), np.sqrt(0.5) * np.exp(0.73j)])
    values, projectors, probabilities = measurement_statistics_observable(Qobj(psi), op, tol=1e-07)
    np.testing.assert_allclose(values, [-1.0 + 5e-10, 2.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, [0.5, 0.5], atol=1e-12)
    np.testing.assert_allclose(projectors[0].full(), np.diag([1, 1, 0]), atol=1e-12)
    np.testing.assert_allclose(projectors[1].full(), np.diag([0, 0, 1]), atol=1e-12)
    values, projectors, probabilities = measurement_statistics_observable(basis(2, 0), Qobj(np.diag([1.0, 2.0])))
    np.testing.assert_allclose(values, [1.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, [1.0], atol=1e-12)
    np.testing.assert_allclose(projectors[0].full(), np.diag([1, 0]), atol=1e-12)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_sampled_measurements_use_correct_instrument_s5_6(density, monkeypatch):
    vector = _complex_state()
    rho = _complex_density() if density else np.outer(vector, vector.conj())
    state = Qobj(rho) if density else Qobj(vector)
    matrices = _instrument()
    ops = [Qobj(k) for k in matrices]
    expected_povm_probabilities = [np.real(np.trace(k @ rho @ k.conj().T)) for k in matrices]

    def choose_second(n, p):
        assert n == 2
        np.testing.assert_allclose(p, expected_povm_probabilities, atol=1e-12)
        return 1
    monkeypatch.setattr(measurement.np.random, 'choice', choose_second)
    expected = matrices[1] @ rho @ matrices[1].conj().T / expected_povm_probabilities[1]
    for function in (measure_povm, measure):
        outcome, collapsed = function(state, ops)
        assert outcome == 1
        actual = collapsed.full() if density else collapsed.proj().full()
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    observable = Qobj(np.diag([-1.0, 2.0]))
    expected_observable_probabilities = np.real(np.diag(rho)).tolist()

    def choose_first(n, p):
        assert n == 2
        np.testing.assert_allclose(p, expected_observable_probabilities, atol=1e-12)
        return 0
    monkeypatch.setattr(measurement.np.random, 'choice', choose_first)
    for function in (measure_observable, measure):
        outcome, collapsed = function(state, observable)
        np.testing.assert_allclose(outcome, -1.0, atol=1e-12)
        actual = collapsed.full() if density else collapsed.proj().full()
        np.testing.assert_allclose(actual, np.diag([1.0, 0.0]), atol=1e-12)

def test_qsc_r2_input_validation_and_incomplete_measurement_contracts_s5_7():
    ket = basis(2, 0)
    identity = qeye(2)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(ket, np.eye(2))
    with pytest.raises(ValueError, match='op must be all operators'):
        measurement_statistics_observable(ket, ket)
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([1, 0]), identity)
    with pytest.raises(ValueError, match='state must be a ket or a density'):
        measurement_statistics_observable(ket.dag(), identity)
    with pytest.raises(ValueError, match='compatible'):
        measurement_statistics_observable(basis(3, 0), identity)
    with pytest.raises(ValueError, match='dims should match'):
        measurement_statistics_observable(basis(3, 0).proj(), identity)
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(ket, [Qobj(np.diag([0.8, 0.3]))])
    with pytest.raises(ValueError, match='op must be all operators'):
        measurement_statistics_povm(ket, [ket, identity])
