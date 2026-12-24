# === Segment 0 ===
import numpy as np
import pytest
from qutip import CoreOptions, Qobj, basis, qeye, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm
ATOL = 3e-12
_API_ROUTES = [pytest.param(measurement_statistics_observable, False, id='observable-statistics'), pytest.param(measure_observable, False, id='observable-measure'), pytest.param(measurement_statistics_povm, True, id='povm-statistics'), pytest.param(measure_povm, True, id='povm-measure'), pytest.param(measurement_statistics, False, id='dispatch-observable-statistics'), pytest.param(measurement_statistics, True, id='dispatch-povm-statistics'), pytest.param(measure, False, id='dispatch-observable-measure'), pytest.param(measure, True, id='dispatch-povm-measure')]

def _complex_state(dimensions, as_density):
    """Construct a reproducible complex ket or strictly mixed density matrix."""
    dimension = int(np.prod(dimensions))
    rng = np.random.default_rng(42)
    vector = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    vector /= np.linalg.norm(vector)
    if as_density:
        data = 0.7 * np.outer(vector, vector.conj())
        data += 0.3 * np.eye(dimension) / dimension
        dims = [list(dimensions), list(dimensions)]
    else:
        data = vector[:, None]
        dims = [list(dimensions), [1] * len(dimensions)]
    return (Qobj(data, dims=dims), data)

def _density(data):
    return data @ data.conj().T if data.shape[1] == 1 else data

def _assert_state(actual, expected, dims):
    """Check both the numerical oracle and physical-state invariants."""
    array = actual.full()
    assert actual.dims == dims
    np.testing.assert_allclose(array, expected, atol=ATOL, rtol=0)
    if expected.shape[1] == 1:
        assert actual.isket
        assert actual.norm() == pytest.approx(1.0, abs=ATOL, rel=0)
        np.testing.assert_allclose(np.vdot(array, array), 1.0, atol=ATOL, rtol=0)
    else:
        assert actual.isoper
        np.testing.assert_allclose(array, array.conj().T, atol=ATOL, rtol=0)
        assert actual.tr() == pytest.approx(1.0, abs=ATOL, rel=0)
        assert np.linalg.eigvalsh(array).min() >= -ATOL

def _assert_projector(actual, expected, dims):
    array = actual.full()
    assert actual.isoper
    assert actual.dims == dims
    np.testing.assert_allclose(array, expected, atol=ATOL, rtol=0)
    np.testing.assert_allclose(array, array.conj().T, atol=ATOL, rtol=0)
    np.testing.assert_allclose(array @ array, array, atol=ATOL, rtol=0)

def _local_instrument_arrays():
    """A three-outcome, nonprojective instrument acting on the first qubit."""
    local = [np.diag([np.sqrt(0.8), np.sqrt(0.3)]), np.array([[0, np.sqrt(0.4) * np.exp(0.27j)], [np.sqrt(0.1) * np.exp(-0.43j), 0]], dtype=complex), np.diag([np.sqrt(0.1), np.sqrt(0.3) * np.exp(0.61j)])]
    return [np.kron(operator, np.eye(2)) for operator in local]

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
def test_nonprojective_povm_statistics_and_local_channel_invariants_s0_1(as_density, statistics):
    state, data = _complex_state((2, 2), as_density)
    rho = _density(data)
    matrices = _local_instrument_arrays()
    ops = [Qobj(matrix, dims=[[2, 2], [2, 2]]) for matrix in matrices]
    state_before = state.full().copy()
    operators_before = [operator.full().copy() for operator in ops]
    np.testing.assert_allclose(sum((matrix.conj().T @ matrix for matrix in matrices)), np.eye(4), atol=ATOL, rtol=0)
    collapsed, probabilities = statistics(state, ops)
    expected_probabilities = [np.trace(matrix.conj().T @ matrix @ rho).real for matrix in matrices]
    np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
    assert len(collapsed) == len(matrices)
    assert sum(probabilities) == pytest.approx(1.0, abs=ATOL, rel=0)
    assert np.all(np.asarray(probabilities) > 0)
    ensemble = np.zeros((4, 4), dtype=complex)
    expected_ensemble = np.zeros_like(ensemble)
    for matrix, probability, result in zip(matrices, expected_probabilities, collapsed):
        unnormalized_density = matrix @ rho @ matrix.conj().T
        expected_ensemble += unnormalized_density
        if as_density:
            expected = unnormalized_density / probability
        else:
            expected = matrix @ data / np.sqrt(probability)
        _assert_state(result, expected, state.dims)
        ensemble += probability * _density(result.full())
    np.testing.assert_allclose(ensemble, expected_ensemble, atol=ATOL, rtol=0)
    np.testing.assert_allclose(np.trace(ensemble), 1.0, atol=ATOL, rtol=0)
    assert np.linalg.eigvalsh(ensemble).min() >= -ATOL
    initial_second_qubit = np.trace(rho.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    final_second_qubit = np.trace(ensemble.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    np.testing.assert_allclose(final_second_qubit, initial_second_qubit, atol=ATOL, rtol=0)
    np.testing.assert_array_equal(state.full(), state_before)
    for operator, before in zip(ops, operators_before):
        np.testing.assert_array_equal(operator.full(), before)

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('representation', ['kets', 'projectors'])
def test_complex_qutrit_basis_povm_accepts_kets_and_projectors_s0_2(as_density, representation):
    state, data = _complex_state((3,), as_density)
    rho = _density(data)
    indices = np.arange(3)
    unitary = np.exp(2j * np.pi * np.outer(indices, indices) / 3) / np.sqrt(3)
    projectors = [np.outer(unitary[:, index], unitary[:, index].conj()) for index in range(3)]
    if representation == 'kets':
        ops = [Qobj(unitary[:, index]) for index in range(3)]
    else:
        ops = [Qobj(projector) for projector in projectors]
    expected_probabilities = np.diag(unitary.conj().T @ rho @ unitary).real
    for statistics in (measurement_statistics_povm, measurement_statistics):
        collapsed, probabilities = statistics(state, ops)
        np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
        assert sum(probabilities) == pytest.approx(1.0, abs=ATOL, rel=0)
        assert len(collapsed) == 3
        for projector, probability, result in zip(projectors, expected_probabilities, collapsed):
            if as_density:
                expected = projector @ data @ projector / probability
                np.testing.assert_allclose(expected, projector, atol=ATOL, rtol=0)
            else:
                expected = projector @ data / np.sqrt(probability)
            _assert_state(result, expected, state.dims)

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
def test_complex_observable_spectral_statistics_and_moments_s0_3(as_density):
    state, data = _complex_state((3,), as_density)
    rho = _density(data)
    indices = np.arange(3)
    unitary = np.exp(2j * np.pi * np.outer(indices, indices) / 3) / np.sqrt(3)
    spectrum = np.array([-1.7, 0.35, 2.6])
    operator_array = unitary @ np.diag(spectrum) @ unitary.conj().T
    operator = Qobj(operator_array)
    expected_projectors = [np.outer(unitary[:, index], unitary[:, index].conj()) for index in range(3)]
    expected_probabilities = np.diag(unitary.conj().T @ rho @ unitary).real
    state_before = state.full().copy()
    operator_before = operator.full().copy()
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, operator)
        np.testing.assert_allclose(values, spectrum, atol=ATOL, rtol=0)
        np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
        assert len(projectors) == 3
        assert sum(probabilities) == pytest.approx(1.0, abs=ATOL, rel=0)
        for value, projector, expected in zip(values, projectors, expected_projectors):
            _assert_projector(projector, expected, operator.dims)
            np.testing.assert_allclose(operator_array @ projector.full(), value * projector.full(), atol=ATOL, rtol=0)
        for first in range(3):
            for second in range(first):
                np.testing.assert_allclose(projectors[first].full() @ projectors[second].full(), np.zeros((3, 3)), atol=ATOL, rtol=0)
        np.testing.assert_allclose(sum((projector.full() for projector in projectors)), np.eye(3), atol=ATOL, rtol=0)
        np.testing.assert_allclose(sum((value * projector.full() for value, projector in zip(values, projectors))), operator_array, atol=ATOL, rtol=0)
        np.testing.assert_allclose(np.dot(values, probabilities), np.trace(operator_array @ rho).real, atol=ATOL, rtol=0)
        np.testing.assert_allclose(np.dot(np.square(values), probabilities), np.trace(operator_array @ operator_array @ rho).real, atol=ATOL, rtol=0)
    np.testing.assert_array_equal(state.full(), state_before)
    np.testing.assert_array_equal(operator.full(), operator_before)

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('selected', [0, 1])
def test_degenerate_observable_preserves_subspace_coherence_s0_4(as_density, selected, monkeypatch):
    state, data = _complex_state((2, 2), as_density)
    rho = _density(data)
    operator_array = np.diag([1.0, 1.0, -1.0, -1.0])
    operator = Qobj(operator_array, dims=[[2, 2], [2, 2]])
    expected_values = [-1.0, 1.0]
    expected_projectors = [np.diag([0.0, 0.0, 1.0, 1.0]), np.diag([1.0, 1.0, 0.0, 0.0])]
    expected_probabilities = [np.trace(projector @ rho).real for projector in expected_projectors]
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, operator)
        np.testing.assert_allclose(values, expected_values, atol=ATOL, rtol=0)
        np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
        assert len(projectors) == 2
        for actual, expected in zip(projectors, expected_projectors):
            _assert_projector(actual, expected, operator.dims)
            assert actual.tr() == pytest.approx(2.0, abs=ATOL, rel=0)
    calls = []

    def choose(population, p):
        assert population == 2
        np.testing.assert_allclose(p, expected_probabilities, atol=ATOL, rtol=0)
        calls.append(population)
        return selected
    monkeypatch.setattr('qutip.measurement.np.random.choice', choose)
    projector = expected_projectors[selected]
    probability = expected_probabilities[selected]
    expected = projector @ data @ projector / probability if as_density else projector @ data / np.sqrt(probability)
    for sampler in (measure_observable, measure):
        value, collapsed = sampler(state, operator)
        assert value == pytest.approx(expected_values[selected], abs=ATOL, rel=0)
        _assert_state(collapsed, expected, state.dims)
        np.testing.assert_allclose(operator_array @ collapsed.full(), value * collapsed.full(), atol=ATOL, rtol=0)
        if as_density:
            assert np.linalg.eigvalsh(collapsed.full())[-2] > 0.01
        block = collapsed.full()
        if as_density:
            offset = 2 if selected == 0 else 0
            assert abs(block[offset, offset + 1]) > 0.01
    assert calls == [2, 2]
    np.testing.assert_array_equal(state.full(), data)

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('selected', [0, 1, 2])
def test_measure_povm_samples_each_nonprojective_outcome_s0_5(as_density, selected, monkeypatch):
    state, data = _complex_state((2, 2), as_density)
    rho = _density(data)
    matrices = _local_instrument_arrays()
    ops = [Qobj(matrix, dims=[[2, 2], [2, 2]]) for matrix in matrices]
    probabilities = [np.trace(matrix.conj().T @ matrix @ rho).real for matrix in matrices]
    calls = []

    def choose(population, p):
        assert population == 3
        np.testing.assert_allclose(p, probabilities, atol=ATOL, rtol=0)
        calls.append(population)
        return selected
    monkeypatch.setattr('qutip.measurement.np.random.choice', choose)
    matrix = matrices[selected]
    expected = matrix @ data @ matrix.conj().T / probabilities[selected] if as_density else matrix @ data / np.sqrt(probabilities[selected])
    for sampler in (measure_povm, measure):
        index, collapsed = sampler(state, ops, tol=1e-10)
        assert index == selected
        _assert_state(collapsed, expected, state.dims)
    assert calls == [3, 3]
    np.testing.assert_array_equal(state.full(), data)

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('occupied', [0, 1])
def test_exactly_zero_probability_outcomes_are_handled_correctly_s0_6(as_density, occupied, monkeypatch):
    ket = basis(2, occupied)
    state = ket.proj() if as_density else ket
    projections = [basis(2, index).proj() for index in range(2)]
    ops = [projections[0], 0 * qeye(2), projections[1]]
    selected_index = 0 if occupied == 0 else 2
    expected_probabilities = np.zeros(3)
    expected_probabilities[selected_index] = 1.0
    operator = Qobj(np.diag([-2.0, 3.0]))
    expected_value = [-2.0, 3.0][occupied]
    for statistics in (measurement_statistics_povm, measurement_statistics):
        collapsed, probabilities = statistics(state, ops)
        np.testing.assert_array_equal(probabilities, expected_probabilities)
        assert len(collapsed) == 3
        for index, result in enumerate(collapsed):
            if index == selected_index:
                _assert_state(result, state.full(), state.dims)
            else:
                assert result is None
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, operator)
        np.testing.assert_allclose(values, [expected_value], atol=ATOL, rtol=0)
        np.testing.assert_array_equal(probabilities, [1.0])
        assert len(projectors) == 1
        _assert_projector(projectors[0], projections[occupied].full(), operator.dims)
    rng = np.random.default_rng(42)
    monkeypatch.setattr('qutip.measurement.np.random.choice', rng.choice)
    for sampler in (measure_povm, measure):
        index, collapsed = sampler(state, ops)
        assert index == selected_index
        _assert_state(collapsed, state.full(), state.dims)
    for sampler in (measure_observable, measure):
        value, collapsed = sampler(state, operator)
        assert value == pytest.approx(expected_value, abs=ATOL, rel=0)
        _assert_state(collapsed, state.full(), state.dims)

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
def test_single_outcome_scalar_observable_and_unitary_povm_s0_7(as_density, monkeypatch):
    state, data = _complex_state((2, 2), as_density)
    identity = np.eye(4)
    observable = Qobj(2.75 * identity, dims=[[2, 2], [2, 2]])
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, observable)
        np.testing.assert_allclose(values, [2.75], atol=ATOL, rtol=0)
        np.testing.assert_allclose(probabilities, [1.0], atol=ATOL, rtol=0)
        assert len(projectors) == 1
        _assert_projector(projectors[0], identity, observable.dims)
    unitary = np.kron(np.exp(0.37j) * np.array([[0, -1j], [1j, 0]]), np.diag([1.0, np.exp(0.23j)]))
    ops = [Qobj(unitary, dims=observable.dims)]
    expected = unitary @ data @ unitary.conj().T if as_density else unitary @ data
    for statistics in (measurement_statistics_povm, measurement_statistics):
        collapsed, probabilities = statistics(state, ops)
        np.testing.assert_allclose(probabilities, [1.0], atol=ATOL, rtol=0)
        assert len(collapsed) == 1
        _assert_state(collapsed[0], expected, state.dims)
    calls = []

    def choose(population, p):
        assert population == 1
        np.testing.assert_allclose(p, [1.0], atol=ATOL, rtol=0)
        calls.append(population)
        return 0
    monkeypatch.setattr('qutip.measurement.np.random.choice', choose)
    for sampler in (measure_observable, measure):
        value, collapsed = sampler(state, observable)
        assert value == pytest.approx(2.75, abs=ATOL, rel=0)
        _assert_state(collapsed, data, state.dims)
    for sampler in (measure_povm, measure):
        index, collapsed = sampler(state, ops)
        assert index == 0
        _assert_state(collapsed, expected, state.dims)
    assert calls == [1, 1, 1, 1]

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('use_default_tol', [False, True])
def test_probability_threshold_includes_boundary_without_renormalizing_s0_8(as_density, use_default_tol):
    tol = 1 / 16
    vector = np.array([1 / 8, 1j / 4, np.sqrt(59) / 8])[:, None]
    data = vector @ vector.conj().T if as_density else vector
    state = Qobj(data)
    projectors = [basis(3, index).proj() for index in range(3)]
    observable = Qobj(np.diag([0.0, 1.0, 2.0]))
    expected_probabilities = [0.0, 1 / 16, 59 / 64]
    kwargs = {} if use_default_tol else {'tol': tol}
    with CoreOptions(atol=tol if use_default_tol else 1e-12):
        for statistics in (measurement_statistics_povm, measurement_statistics):
            collapsed, probabilities = statistics(state, projectors, **kwargs)
            np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
            assert len(collapsed) == 3
            assert collapsed[0] is None
            assert sum(probabilities) == pytest.approx(63 / 64, abs=ATOL, rel=0)
            for index in (1, 2):
                projector = projectors[index].full()
                probability = expected_probabilities[index]
                expected = projector @ data @ projector / probability if as_density else projector @ data / np.sqrt(probability)
                _assert_state(collapsed[index], expected, state.dims)
        for statistics in (measurement_statistics_observable, measurement_statistics):
            values, returned_projectors, probabilities = statistics(state, observable, **kwargs)
            np.testing.assert_allclose(values, [1.0, 2.0], atol=ATOL, rtol=0)
            np.testing.assert_allclose(probabilities, expected_probabilities[1:], atol=ATOL, rtol=0)
            assert len(returned_projectors) == 2
            for actual, expected in zip(returned_projectors, projectors[1:]):
                _assert_projector(actual, expected.full(), observable.dims)
        for sampler in (measure_povm, measure):
            with pytest.raises(ValueError, match='probabilities do not sum to 1'):
                sampler(state, projectors, **kwargs)
        for sampler in (measure_observable, measure):
            with pytest.raises(ValueError, match='probabilities do not sum to 1'):
                sampler(state, observable, **kwargs)

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('grouping', ['adjacent-chain', 'exact-gap-boundary'])
def test_observable_tolerance_grouping_and_sampled_group_mean_s0_9(as_density, grouping, monkeypatch):
    state, data = _complex_state((2, 2), as_density)
    rho = _density(data)
    tol = 1 / 16
    if grouping == 'adjacent-chain':
        spectrum = np.array([0.0, 0.75 * tol, 1.5 * tol, 2.0])
        expected_values = [0.75 * tol, 2.0]
        expected_projectors = [np.diag([1.0, 1.0, 1.0, 0.0]), np.diag([0.0, 0.0, 0.0, 1.0])]
    else:
        spectrum = tol * np.arange(4)
        expected_values = spectrum
        expected_projectors = [np.diag(np.eye(4)[index]) for index in range(4)]
    observable = Qobj(np.diag(spectrum), dims=[[2, 2], [2, 2]])
    expected_probabilities = [np.trace(projector @ rho).real for projector in expected_projectors]
    assert min(expected_probabilities) > tol
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, observable, tol=tol)
        np.testing.assert_allclose(values, expected_values, atol=ATOL, rtol=0)
        np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
        assert len(projectors) == len(expected_projectors)
        for actual, expected in zip(projectors, expected_projectors):
            _assert_projector(actual, expected, observable.dims)
        np.testing.assert_allclose(sum((projector.full() for projector in projectors)), np.eye(4), atol=ATOL, rtol=0)
    calls = []

    def choose(population, p):
        assert population == len(expected_projectors)
        np.testing.assert_allclose(p, expected_probabilities, atol=ATOL, rtol=0)
        calls.append(population)
        return 0
    monkeypatch.setattr('qutip.measurement.np.random.choice', choose)
    projector = expected_projectors[0]
    probability = expected_probabilities[0]
    expected = projector @ data @ projector / probability if as_density else projector @ data / np.sqrt(probability)
    for sampler in (measure_observable, measure):
        value, collapsed = sampler(state, observable, tol=tol)
        assert value == pytest.approx(expected_values[0], abs=ATOL, rel=0)
        _assert_state(collapsed, expected, state.dims)
        np.testing.assert_allclose(projector @ collapsed.full(), collapsed.full(), atol=ATOL, rtol=0)
    assert calls == [len(expected_projectors)] * 2

@pytest.mark.parametrize('imaginary_scale', [0.25, 1.0])
def test_small_imaginary_probabilities_are_real_cast_at_tolerance_s0_10(imaginary_scale):
    tol = 0.0001
    epsilon = imaginary_scale * tol
    data = np.diag([0.4 + 1j * epsilon, 0.6 - 1j * epsilon])
    state = Qobj(data, isherm=False)
    ops = [basis(2, index).proj() for index in range(2)]
    observable = Qobj(np.diag([0.0, 1.0]))
    expected_probabilities = [0.4, 0.6]
    for statistics in (measurement_statistics_povm, measurement_statistics):
        collapsed, probabilities = statistics(state, ops, tol=tol)
        np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
        assert all((not np.iscomplexobj(p) for p in probabilities))
        assert len(collapsed) == 2
        for index, result in enumerate(collapsed):
            projector = ops[index].full()
            expected = projector @ data @ projector / expected_probabilities[index]
            assert result.dims == state.dims
            np.testing.assert_allclose(result.full(), expected, atol=ATOL, rtol=0)
            np.testing.assert_allclose(result.tr(), np.trace(expected), atol=ATOL, rtol=0)
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, observable, tol=tol)
        np.testing.assert_allclose(values, [0.0, 1.0], atol=ATOL, rtol=0)
        np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
        assert all((not np.iscomplexobj(p) for p in probabilities))
        assert len(projectors) == 2
        for actual, expected in zip(projectors, ops):
            _assert_projector(actual, expected.full(), observable.dims)

@pytest.mark.parametrize('function,is_povm', _API_ROUTES)
def test_nonhermitian_density_with_large_imaginary_probability_is_rejected_s0_11(function, is_povm):
    tol = 0.0001
    state = Qobj(np.diag([0.4 + 2j * tol, 0.6 - 2j * tol]), isherm=False)
    ops = [basis(2, index).proj() for index in range(2)] if is_povm else Qobj(np.diag([0.0, 1.0]))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        function(state, ops, tol=tol)

@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('representation', ['observable', 'povm-kets', 'povm-projectors'])
def test_seeded_sampling_matches_numpy_choices_and_exact_conditional_states_s0_12(as_density, representation):
    vector = np.array([np.sqrt(0.3), np.sqrt(0.7) * np.exp(0.61j)])[:, None]
    data = 0.8 * vector @ vector.conj().T + 0.2 * np.eye(2) / 2 if as_density else vector
    state = Qobj(data)
    rho = _density(data)
    probabilities = np.diag(rho).real
    kets = [basis(2, index) for index in range(2)]
    projectors = [ket.proj() for ket in kets]
    eigenvalues = np.array([-2.0, 4.0])
    if representation == 'observable':
        ops = Qobj(np.diag(eigenvalues))
        samplers = (measure_observable, measure)
    elif representation == 'povm-kets':
        ops = kets
        samplers = (measure_povm, measure)
    else:
        ops = projectors
        samplers = (measure_povm, measure)
    expected_indices = np.random.RandomState(42).choice(2, size=8, p=probabilities)
    assert set(expected_indices.tolist()) == {0, 1}
    previous_random_state = np.random.get_state()
    try:
        for sampler in samplers:
            np.random.seed(42)
            for expected_index in expected_indices:
                outcome, collapsed = sampler(state, ops)
                expected_outcome = eigenvalues[expected_index] if representation == 'observable' else expected_index
                assert outcome == pytest.approx(expected_outcome, abs=ATOL, rel=0)
                projector = projectors[expected_index].full()
                probability = probabilities[expected_index]
                expected = projector @ data @ projector / probability if as_density else projector @ data / np.sqrt(probability)
                _assert_state(collapsed, expected, state.dims)
    finally:
        np.random.set_state(previous_random_state)
    np.testing.assert_array_equal(state.full(), data)

@pytest.mark.parametrize('function,is_povm', _API_ROUTES)
@pytest.mark.parametrize('invalid_case', ['non-qobj-state', 'bra-state', 'ket-dimension', 'density-dimension', 'ket-tensor-dimensions', 'density-tensor-dimensions', 'ket-operator', 'bra-operator'])
def test_input_validation_across_all_public_routes_s0_13(function, is_povm, invalid_case):
    state = basis(2, 0)
    operator = qeye(2)
    error = ValueError
    if invalid_case == 'non-qobj-state':
        state = np.array([1.0, 0.0])
        error = TypeError
        message = 'state must be a Qobj'
    elif invalid_case == 'bra-state':
        state = state.dag()
        message = 'state must be a ket or a density matrix'
    elif invalid_case == 'ket-dimension':
        state = basis(3, 0)
        message = 'op and state dims should be compatible when state is a ket'
    elif invalid_case == 'density-dimension':
        state = qeye(3) / 3
        message = 'op and state dims should match when state is a density matrix'
    elif invalid_case == 'ket-tensor-dimensions':
        state = tensor(basis(2, 0), basis(2, 1))
        operator = qeye(4)
        message = 'op and state dims should be compatible when state is a ket'
    elif invalid_case == 'density-tensor-dimensions':
        state = tensor(qeye(2) / 2, qeye(2) / 2)
        operator = qeye(4)
        message = 'op and state dims should match when state is a density matrix'
    elif invalid_case == 'ket-operator':
        operator = basis(2, 0)
        message = 'op must be all operators or all kets'
    else:
        operator = basis(2, 0).dag()
        message = 'op must be all operators or all kets'
    if is_povm:
        if invalid_case in ('ket-operator', 'bra-operator'):
            ops = [qeye(2), operator]
        else:
            ops = [operator]
    else:
        ops = operator
    with pytest.raises(error, match=message):
        function(state, ops)

@pytest.mark.parametrize('function', [measurement_statistics_observable, measure_observable])
@pytest.mark.parametrize('invalid_operator', [None, 2.0, np.eye(2)])
def test_observable_rejects_non_qobj_operator_s0_14(function, invalid_operator):
    with pytest.raises(TypeError, match='op must be a Qobj'):
        function(basis(2, 0), invalid_operator)

@pytest.mark.parametrize('function', [measurement_statistics_povm, measure_povm, measurement_statistics, measure])
def test_operator_list_rejects_non_qobj_member_s0_15(function):
    ops = [qeye(2), np.eye(2)]
    with pytest.raises(TypeError, match='op must be a Qobj'):
        function(basis(2, 0), ops)

@pytest.mark.parametrize('function', [measurement_statistics_povm, measure_povm, measurement_statistics, measure])
@pytest.mark.parametrize('invalid_case', ['incomplete', 'overscaled', 'operators-sum-to-identity-but-effects-do-not', 'nonorthogonal-kets'])
def test_povm_requires_kraus_completeness_s0_16(function, invalid_case):
    zero = basis(2, 0)
    one = basis(2, 1)
    if invalid_case == 'incomplete':
        ops = [zero.proj()]
    elif invalid_case == 'overscaled':
        ops = [2 * zero.proj(), one.proj()]
    elif invalid_case == 'operators-sum-to-identity-but-effects-do-not':
        ops = [0.5 * qeye(2), 0.5 * qeye(2)]
    else:
        ops = [zero, (zero + 1j * one).unit()]
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        function((zero + 1j * one).unit(), ops)
