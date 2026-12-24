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

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, tensor
import qutip.measurement as measurement_module
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_qsc_r1_povm_ket_complex_nonhermitian_kraus_exact_oracle_s1_1():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    u = u * phase
    d0 = np.diag(np.sqrt([0.17, 0.53, 0.81]))
    d1 = np.diag(np.sqrt([0.83, 0.47, 0.19]))
    k0_np = d0 @ u
    k1_np = d1 @ u
    assert np.linalg.norm(k0_np - k0_np.conj().T) > 0.1
    assert np.linalg.norm(k0_np - k0_np.T) > 0.1
    ops = [Qobj(k0_np), Qobj(k1_np)]
    psi_np = np.array([0.31, 0.57 * np.exp(0.43j), 0.76 * np.exp(-0.91j)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np)
    completeness = sum((k.conj().T @ k for k in [k0_np, k1_np]))
    np.testing.assert_allclose(completeness, np.eye(3), rtol=1e-12, atol=1e-12)
    states, probabilities = measurement_statistics_povm(psi, ops)
    expected_probabilities = []
    for index, k in enumerate([k0_np, k1_np]):
        raw = k @ psi_np
        p = float(np.vdot(raw, raw).real)
        expected_probabilities.append(p)
        expected = raw / np.sqrt(p)
        np.testing.assert_allclose(states[index].full().ravel(), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(states[index].full() @ states[index].full().conj().T, np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)

def test_qsc_r1_povm_density_matrix_dagger_semantics_exact_oracle_s1_2():
    rng = np.random.default_rng(43)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = a @ a.conj().T
    rho_np /= np.trace(rho_np)
    rho = Qobj(rho_np)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    u = u * phase
    d0 = np.diag(np.sqrt([0.11, 0.47, 0.72]))
    d1 = np.diag(np.sqrt([0.89, 0.53, 0.28]))
    k0_np = d0 @ u
    k1_np = d1 @ u
    assert np.linalg.norm(k0_np.conj().T - k0_np) > 0.1
    assert np.linalg.norm(k0_np.conj().T - k0_np.T) > 0.1
    ops = [Qobj(k0_np), Qobj(k1_np)]
    states, probabilities = measurement_statistics_povm(rho, ops)
    expected_probabilities = []
    for index, k in enumerate([k0_np, k1_np]):
        unnormalised = k @ rho_np @ k.conj().T
        p = float(np.trace(unnormalised).real)
        expected_probabilities.append(p)
        expected_state = unnormalised / p
        np.testing.assert_allclose(probabilities[index], p, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(states[index].full(), expected_state, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(states[index].full(), states[index].full().conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(states[index].tr(), 1.0, atol=1e-12)
    np.testing.assert_allclose(sum(expected_probabilities), 1.0, atol=1e-12)

def test_qsc_r1_povm_ket_operator_conversion_preserves_complex_projectors_s1_3():
    rng = np.random.default_rng(44)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    u = u * phase
    measurement_kets = [Qobj(u[:, i]) for i in range(3)]
    psi_np = np.array([0.41, 0.63 * np.exp(0.37j), 0.54 * np.exp(-0.82j)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np)
    states, probabilities = measurement_statistics_povm(psi, measurement_kets)
    expected_probabilities = np.abs(u.conj().T @ psi_np) ** 2
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
    for i in range(3):
        expected_projector = np.outer(u[:, i], u[:, i].conj())
        actual_projector = states[i].full() @ states[i].full().conj().T
        np.testing.assert_allclose(actual_projector, expected_projector, rtol=1e-06, atol=1e-07)

def test_qsc_r1_private_povm_ket_tol_zero_probability_branch_exact_s1_4():
    psi_np = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np)
    zero = Qobj(np.zeros((2, 2), dtype=complex))
    identity = qeye(2)
    states, probabilities = measurement_module._measurement_statistics_povm_ket(psi, [zero, identity], tol=1e-10)
    assert states[0] is None
    assert probabilities[0] == 0.0
    np.testing.assert_allclose(probabilities[1], 1.0, atol=1e-12)
    np.testing.assert_allclose(states[1].full().ravel(), psi_np, rtol=1e-06, atol=1e-07)

def test_qsc_r1_private_povm_dm_tol_zero_probability_branch_exact_s1_5():
    rho_np = np.array([[0.64, 0.18 * np.exp(0.71j)], [0.18 * np.exp(-0.71j), 0.36]], dtype=complex)
    rho = Qobj(rho_np)
    zero = Qobj(np.zeros((2, 2), dtype=complex))
    identity = qeye(2)
    states, probabilities = measurement_module._measurement_statistics_povm_dm(rho, [zero, identity], tol=1e-10)
    assert states[0] is None
    assert probabilities[0] == 0.0
    np.testing.assert_allclose(probabilities[1], 1.0, atol=1e-12)
    np.testing.assert_allclose(states[1].full(), rho_np, rtol=1e-06, atol=1e-07)

def test_qsc_r1_private_povm_dm_rejects_complex_probability_s1_6():
    rho = Qobj(np.array([[0.6 + 0.2j, 0.17 + 0.11j], [0.08 - 0.03j, 0.4]], dtype=complex))
    op = qeye(2)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_module._measurement_statistics_povm_dm(rho, [op], tol=1e-12)

def test_qsc_r1_observable_complex_qutrit_exact_spectral_probabilities_s1_7():
    rng = np.random.default_rng(45)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    u = u * phase
    eigenvalues_ref = np.array([-1.7, 0.35, 2.6])
    observable_np = u @ np.diag(eigenvalues_ref) @ u.conj().T
    assert np.max(np.abs(observable_np.imag)) > 0.001
    observable = Qobj(observable_np)
    psi_np = np.array([0.22, 0.61 * np.exp(0.48j), 0.76 * np.exp(-0.67j)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np)
    values, projectors, probabilities = measurement_statistics_observable(psi, observable)
    expected_probabilities = np.abs(u.conj().T @ psi_np) ** 2
    np.testing.assert_allclose(values, eigenvalues_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
    for i, projector in enumerate(projectors):
        expected = np.outer(u[:, i], u[:, i].conj())
        np.testing.assert_allclose(projector.full(), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(projector.full() @ projector.full(), projector.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_density_matrix_complex_exact_born_rule_s1_8():
    rng = np.random.default_rng(46)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = a @ a.conj().T
    rho_np /= np.trace(rho_np)
    rho = Qobj(rho_np)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    u = u * phase
    eigvals = np.array([-0.8, 0.4, 1.9])
    op_np = u @ np.diag(eigvals) @ u.conj().T
    op = Qobj(op_np)
    values, projectors, probabilities = measurement_statistics_observable(rho, op)
    expected = np.array([np.trace(np.outer(u[:, i], u[:, i].conj()) @ rho_np).real for i in range(3)])
    np.testing.assert_allclose(values, eigvals, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
    reconstructed = sum((values[i] * projectors[i].full() for i in range(3)))
    np.testing.assert_allclose(reconstructed, op_np, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_degenerate_subspace_projector_is_basis_invariant_s1_9():
    rng = np.random.default_rng(47)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    u = u * phase
    eigenvalues = np.array([-0.6, 1.25, 1.25])
    op_np = u @ np.diag(eigenvalues) @ u.conj().T
    op = Qobj(op_np)
    psi_np = np.array([0.43, 0.51 * np.exp(0.73j), 0.74 * np.exp(-0.29j)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np)
    values, projectors, probabilities = measurement_statistics_observable(psi, op, tol=1e-10)
    p_single = np.outer(u[:, 0], u[:, 0].conj())
    p_deg = np.outer(u[:, 1], u[:, 1].conj()) + np.outer(u[:, 2], u[:, 2].conj())
    expected_probs = [np.vdot(psi_np, p_single @ psi_np).real, np.vdot(psi_np, p_deg @ psi_np).real]
    np.testing.assert_allclose(values, [-0.6, 1.25], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), p_single, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[1].full(), p_deg, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[1].full() @ projectors[1].full(), projectors[1].full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(projectors[1].full()), 2.0, atol=1e-12)

def test_qsc_r1_observable_tol_groups_near_degenerate_eigenvalues_s1_10():
    delta = 2e-09
    op = Qobj(np.diag([-1.0, 0.5, 0.5 + delta]))
    psi_np = np.array([0.35, 0.48 * np.exp(0.41j), 0.8 * np.exp(-0.57j)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np)
    values, projectors, probabilities = measurement_statistics_observable(psi, op, tol=1e-08)
    assert len(values) == 2
    np.testing.assert_allclose(values, [-1.0, 0.5 + delta / 2], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probabilities, [abs(psi_np[0]) ** 2, abs(psi_np[1]) ** 2 + abs(psi_np[2]) ** 2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[1].full(), np.diag([0.0, 1.0, 1.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_drops_outcome_below_custom_tolerance_s1_11():
    psi_np = np.array([np.sqrt(1 - 1e-12), np.sqrt(1e-12) * np.exp(0.71j)], dtype=complex)
    psi = Qobj(psi_np)
    observable = Qobj(np.diag([-2.0, 3.0]))
    values, projectors, probabilities = measurement_statistics_observable(psi, observable, tol=1e-10)
    np.testing.assert_allclose(values, [-2.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, [1 - 1e-12], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(projectors[0].full(), np.diag([1.0, 0.0]), atol=1e-12)

def test_qsc_r1_observable_rejects_nonhermitian_density_complex_probability_s1_12():
    rho = Qobj(np.array([[0.55 + 0.18j, 0.13 + 0.09j], [0.04 - 0.02j, 0.45]], dtype=complex))
    observable = Qobj(np.diag([-1.0, 2.0]))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(rho, observable, tol=1e-12)

def test_qsc_r1_measure_observable_ket_selected_collapse_exact_s1_13(monkeypatch):
    rng = np.random.default_rng(48)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    u = u * phase
    eigvals = np.array([-1.3, 0.2, 2.1])
    op = Qobj(u @ np.diag(eigvals) @ u.conj().T)
    psi_np = np.array([0.39, 0.44 * np.exp(0.37j), 0.81 * np.exp(-0.69j)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np)
    expected_probs = np.abs(u.conj().T @ psi_np) ** 2

    def fake_choice(n, p):
        assert n == 3
        np.testing.assert_allclose(p, expected_probs, rtol=1e-06, atol=1e-07)
        return 1
    monkeypatch.setattr(measurement_module.np.random, 'choice', fake_choice)
    value, collapsed = measure_observable(psi, op)
    np.testing.assert_allclose(value, eigvals[1], atol=1e-12)
    expected_projector = np.outer(u[:, 1], u[:, 1].conj())
    actual_projector = collapsed.full() @ collapsed.full().conj().T
    np.testing.assert_allclose(actual_projector, expected_projector, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_density_selected_luders_update_s1_14(monkeypatch):
    rng = np.random.default_rng(49)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = a @ a.conj().T
    rho_np /= np.trace(rho_np)
    rho = Qobj(rho_np)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    u = u * phase
    eigvals = np.array([-1.1, 0.7, 2.4])
    op = Qobj(u @ np.diag(eigvals) @ u.conj().T)
    projectors = [np.outer(u[:, i], u[:, i].conj()) for i in range(3)]
    expected_probs = [np.trace(p @ rho_np).real for p in projectors]

    def fake_choice(n, p):
        assert n == 3
        np.testing.assert_allclose(p, expected_probs, rtol=1e-06, atol=1e-07)
        return 2
    monkeypatch.setattr(measurement_module.np.random, 'choice', fake_choice)
    value, collapsed = measure_observable(rho, op)
    expected_state = projectors[2] @ rho_np @ projectors[2] / expected_probs[2]
    np.testing.assert_allclose(value, eigvals[2], atol=1e-12)
    np.testing.assert_allclose(collapsed.full(), expected_state, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed.tr(), 1.0, atol=1e-12)

def test_qsc_r1_measure_povm_nonhermitian_kraus_selected_state_s1_15(monkeypatch):
    theta = 0.37
    phi = 0.73
    u = np.array([[np.cos(theta), -np.exp(1j * phi) * np.sin(theta)], [np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]], dtype=complex)
    d0 = np.diag(np.sqrt([0.23, 0.68]))
    d1 = np.diag(np.sqrt([0.77, 0.32]))
    k0_np = d0 @ u
    k1_np = d1 @ u
    psi_np = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    ops = [Qobj(k0_np), Qobj(k1_np)]
    psi = Qobj(psi_np)
    raws = [k0_np @ psi_np, k1_np @ psi_np]
    expected_probs = [float(np.vdot(x, x).real) for x in raws]

    def fake_choice(n, p):
        assert n == 2
        np.testing.assert_allclose(p, expected_probs, rtol=1e-06, atol=1e-07)
        return 0
    monkeypatch.setattr(measurement_module.np.random, 'choice', fake_choice)
    index, collapsed = measure_povm(psi, ops)
    expected_state = raws[0] / np.sqrt(expected_probs[0])
    assert index == 0
    np.testing.assert_allclose(collapsed.full().ravel(), expected_state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dispatch_measurement_statistics_observable_exact_s1_16():
    psi_np = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(psi_np)
    op = Qobj(np.array([[0.4, 0.7j], [-0.7j, -0.2]], dtype=complex))
    direct = measurement_statistics_observable(psi, op)
    dispatched = measurement_statistics(psi, op)
    np.testing.assert_allclose(dispatched[0], direct[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dispatched[2], direct[2], rtol=1e-12, atol=1e-12)
    for got, expected in zip(dispatched[1], direct[1]):
        np.testing.assert_allclose(got.full(), expected.full(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_dispatch_measurement_statistics_povm_exact_s1_17():
    psi_np = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(psi_np)
    plus_phase = np.array([1.0, np.exp(0.73j)], dtype=complex) / np.sqrt(2)
    minus_phase = np.array([1.0, -np.exp(0.73j)], dtype=complex) / np.sqrt(2)
    ops = [Qobj(plus_phase), Qobj(minus_phase)]
    direct = measurement_statistics_povm(psi, ops)
    dispatched = measurement_statistics(psi, ops)
    np.testing.assert_allclose(dispatched[1], direct[1], rtol=1e-12, atol=1e-12)
    for got, expected in zip(dispatched[0], direct[0]):
        if expected is None:
            assert got is None
        else:
            np.testing.assert_allclose(got.full() @ got.full().conj().T, expected.full() @ expected.full().conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_dispatch_measure_observable_preserves_selected_result_s1_18(monkeypatch):
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    op = Qobj(np.array([[0.0, 1j], [-1j, 0.0]], dtype=complex))
    calls = []

    def fake_choice(n, p):
        calls.append((n, np.asarray(p, dtype=float)))
        return 0
    monkeypatch.setattr(measurement_module.np.random, 'choice', fake_choice)
    value_direct, state_direct = measure_observable(psi, op)
    value_dispatch, state_dispatch = measure(psi, op)
    assert len(calls) == 2
    np.testing.assert_allclose(value_dispatch, value_direct, atol=1e-12)
    np.testing.assert_allclose(state_dispatch.full() @ state_dispatch.full().conj().T, state_direct.full() @ state_direct.full().conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_dispatch_measure_povm_preserves_selected_result_s1_19(monkeypatch):
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    v0 = np.array([np.cos(0.37), np.exp(0.73j) * np.sin(0.37)], dtype=complex)
    v1 = np.array([-np.exp(-0.73j) * np.sin(0.37), np.cos(0.37)], dtype=complex)
    ops = [Qobj(v0), Qobj(v1)]
    calls = []

    def fake_choice(n, p):
        calls.append((n, np.asarray(p, dtype=float)))
        return 1
    monkeypatch.setattr(measurement_module.np.random, 'choice', fake_choice)
    index_direct, state_direct = measure_povm(psi, ops)
    index_dispatch, state_dispatch = measure(psi, ops)
    assert index_direct == index_dispatch == 1
    assert len(calls) == 2
    np.testing.assert_allclose(calls[0][1], calls[1][1], atol=1e-12)
    np.testing.assert_allclose(state_dispatch.full() @ state_dispatch.full().conj().T, state_direct.full() @ state_direct.full().conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_verify_input_type_and_operator_contract_errors_s1_20():
    state = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_module._verify_input(np.eye(2), state)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_module._verify_input(basis(2, 0), state)
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_module._verify_input(qeye(2), np.array([1.0, 0.0]))

def test_qsc_r1_verify_input_rejects_bra_and_dimension_mismatches_s1_21():
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_module._verify_input(qeye(2), basis(2, 0).dag())
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        measurement_module._verify_input(qeye(3), basis(2, 0))
    rho_two_qubit = tensor(basis(2, 0), basis(2, 0)).proj()
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_module._verify_input(qeye(4), rho_two_qubit)

def test_qsc_r1_verify_input_accepts_composite_complex_ket_dims_s1_22():
    psi_np = np.array([0.31, 0.42 * np.exp(0.37j), 0.51 * np.exp(-0.63j), 0.68 * np.exp(0.91j)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np, dims=[[2, 2], [1]])
    op = Qobj(np.diag([0.2, 0.7, 1.1, 1.9]), dims=[[2, 2], [2, 2]])
    assert measurement_module._verify_input(op, psi) is None

def test_qsc_r1_povm_rejects_noncomplete_complex_measurement_set_s1_23():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    k0 = Qobj(np.array([[0.31 + 0.12j, 0.22 - 0.17j], [-0.08 + 0.19j, 0.41 + 0.07j]]))
    k1 = Qobj(np.array([[0.14 - 0.24j, -0.11 + 0.05j], [0.29 + 0.13j, 0.18 - 0.09j]]))
    completeness = k0.full().conj().T @ k0.full() + k1.full().conj().T @ k1.full()
    assert np.linalg.norm(completeness - np.eye(2)) > 0.1
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(psi, [k0, k1])

def test_qsc_r1_povm_rejects_operator_state_dimension_mismatch_s1_24():
    psi = basis(2, 0)
    ops = [qeye(3)]
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        measurement_statistics_povm(psi, ops)

def test_qsc_r1_complex_basis_change_covariance_for_observable_statistics_s1_25():
    rng = np.random.default_rng(50)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = a @ a.conj().T
    rho_np /= np.trace(rho_np)
    z1 = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z1)
    u *= np.diag(r) / np.abs(np.diag(r))
    op_np = u @ np.diag([-1.4, 0.25, 2.3]) @ u.conj().T
    z2 = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    v, r = np.linalg.qr(z2)
    v *= np.diag(r) / np.abs(np.diag(r))
    values_a, projectors_a, probs_a = measurement_statistics_observable(Qobj(rho_np), Qobj(op_np))
    values_b, projectors_b, probs_b = measurement_statistics_observable(Qobj(v @ rho_np @ v.conj().T), Qobj(v @ op_np @ v.conj().T))
    np.testing.assert_allclose(values_b, values_a, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs_b, probs_a, rtol=1e-06, atol=1e-07)
    for pa, pb in zip(projectors_a, projectors_b):
        np.testing.assert_allclose(pb.full(), v @ pa.full() @ v.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_complex_basis_change_covariance_for_povm_density_statistics_s1_26():
    rng = np.random.default_rng(51)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = a @ a.conj().T
    rho_np /= np.trace(rho_np)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    u *= np.diag(r) / np.abs(np.diag(r))
    d0 = np.diag(np.sqrt([0.21, 0.48, 0.79]))
    d1 = np.diag(np.sqrt([0.79, 0.52, 0.21]))
    ks = [d0 @ u, d1 @ u]
    z2 = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    v, r = np.linalg.qr(z2)
    v *= np.diag(r) / np.abs(np.diag(r))
    states_a, probs_a = measurement_statistics_povm(Qobj(rho_np), [Qobj(k) for k in ks])
    transformed_rho = v @ rho_np @ v.conj().T
    transformed_ks = [v @ k @ v.conj().T for k in ks]
    states_b, probs_b = measurement_statistics_povm(Qobj(transformed_rho), [Qobj(k) for k in transformed_ks])
    np.testing.assert_allclose(probs_b, probs_a, rtol=1e-06, atol=1e-07)
    for state_a, state_b in zip(states_a, states_b):
        np.testing.assert_allclose(state_b.full(), v @ state_a.full() @ v.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_composite_two_qubit_phase_rich_povm_exact_probabilities_s1_27():
    psi_np = np.array([0.35, 0.21 * np.exp(0.37j), 0.46 * np.exp(-0.73j), 0.78 * np.exp(1.11j)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np, dims=[[2, 2], [1]])
    projectors = []
    for i in range(4):
        vec = np.zeros(4, dtype=complex)
        vec[i] = 1.0
        projectors.append(Qobj(np.outer(vec, vec.conj()), dims=[[2, 2], [2, 2]]))
    states, probabilities = measurement_statistics_povm(psi, projectors)
    np.testing.assert_allclose(probabilities, np.abs(psi_np) ** 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
    for i, state in enumerate(states):
        expected_projector = np.zeros((4, 4), dtype=complex)
        expected_projector[i, i] = 1.0
        np.testing.assert_allclose(state.full() @ state.full().conj().T, expected_projector, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_sensitive_y_observable_probability_oracle_s1_28():
    psi_np = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi_np /= np.linalg.norm(psi_np)
    psi = Qobj(psi_np)
    y_np = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    y = Qobj(y_np)
    values, projectors, probabilities = measurement_statistics_observable(psi, y)
    expected_y = float(np.vdot(psi_np, y_np @ psi_np).real)
    expected_probs = np.array([(1.0 - expected_y) / 2.0, (1.0 + expected_y) / 2.0])
    np.testing.assert_allclose(values, [-1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, expected_probs, rtol=1e-06, atol=1e-07)
    recovered_expectation = float(np.dot(np.asarray(values), np.asarray(probabilities)))
    np.testing.assert_allclose(recovered_expectation, expected_y, rtol=1e-06, atol=1e-07)
    assert abs(expected_y) > 0.1

def test_qsc_r1_observable_statistics_reconstruct_first_two_moments_s1_29():
    rng = np.random.default_rng(52)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_np = a @ a.conj().T
    rho_np /= np.trace(rho_np)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    u *= np.diag(r) / np.abs(np.diag(r))
    op_np = u @ np.diag([-1.2, 0.6, 2.8]) @ u.conj().T
    values, _, probabilities = measurement_statistics_observable(Qobj(rho_np), Qobj(op_np))
    mean_from_distribution = np.dot(values, probabilities)
    second_from_distribution = np.dot(np.square(values), probabilities)
    mean_direct = np.trace(rho_np @ op_np).real
    second_direct = np.trace(rho_np @ op_np @ op_np).real
    np.testing.assert_allclose(mean_from_distribution, mean_direct, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(second_from_distribution, second_direct, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import CoreOptions, Qobj, basis, qeye, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm
RTOL = 1e-06
ATOL = 1e-07

def _qsc_r2_unitary(seed, dimension):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dimension, dimension))
    z = z + 1j * rng.normal(size=(dimension, dimension))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _qsc_r2_kraus():
    rng = np.random.default_rng(4207)
    raw = rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4))
    gram = sum((a.conj().T @ a for a in raw))
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    inverse_sqrt = eigenvectors * eigenvalues ** (-0.5) @ eigenvectors.conj().T
    return [a @ inverse_sqrt for a in raw]

def _qsc_r2_state(kind, dimension=4):
    psi = np.array([0.2, 0.37 * np.exp(0.31j), 0.53 * np.exp(-0.71j), 0.73 * np.exp(1.17j)], dtype=complex)[:dimension]
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    parts = [2, 2] if dimension == 4 else [dimension]
    if kind == 'ket':
        return (Qobj(psi, dims=[parts, [1]]), rho)
    if kind == 'mixed_dm':
        rng = np.random.default_rng(731 + dimension)
        a = rng.normal(size=(dimension, dimension))
        a = a + 1j * rng.normal(size=(dimension, dimension))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
    else:
        assert kind == 'pure_dm'
    return (Qobj(rho, dims=[parts, parts]), rho)

def _qsc_r2_density(state):
    if state.isket:
        vector = state.full().ravel()
        return np.outer(vector, vector.conj())
    return state.full()

def _qsc_r2_assert_state(actual, expected_density, original):
    assert actual.isket == original.isket
    assert actual.isoper == original.isoper
    assert actual.dims == original.dims
    if actual.isket:
        vector = actual.full().ravel()
        np.testing.assert_allclose(np.vdot(vector, vector), 1, atol=ATOL)
    density = _qsc_r2_density(actual)
    np.testing.assert_allclose(density, expected_density, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(density, density.conj().T, atol=ATOL)
    np.testing.assert_allclose(np.trace(density), 1, atol=ATOL)
    assert np.linalg.eigvalsh(density).min() >= -1e-10
    y = np.array([[0, -1j], [1j, 0]])
    dimension = density.shape[0]
    if dimension == 4:
        observables = [np.kron(y, np.eye(2)), np.kron(np.eye(2), y)]
    else:
        embedded_y = np.zeros((dimension, dimension), dtype=complex)
        embedded_y[:2, :2] = y
        observables = [embedded_y]
    for observable in observables:
        np.testing.assert_allclose(np.trace(observable @ density), np.trace(observable @ expected_density), rtol=RTOL, atol=ATOL)

def _qsc_r2_assert_observable_statistics(result, values, projectors, rho, dims):
    actual_values, actual_projectors, actual_probabilities = result
    assert len(actual_values) == len(actual_projectors) == len(values)
    assert len(actual_probabilities) == len(projectors) == len(values)
    expected_probabilities = [np.trace(p @ rho).real for p in projectors]
    np.testing.assert_allclose(actual_values, values, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(actual_probabilities, expected_probabilities, rtol=RTOL, atol=ATOL)
    assert np.isrealobj(actual_probabilities)
    for actual, expected in zip(actual_projectors, projectors):
        assert actual.isoper
        assert actual.dims == dims
        matrix = actual.full()
        np.testing.assert_allclose(matrix, expected, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=ATOL)
        np.testing.assert_allclose(matrix @ matrix, matrix, atol=ATOL)

@pytest.mark.parametrize('kind', ['ket', 'pure_dm', 'mixed_dm'])
@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
@pytest.mark.parametrize('auto_real_casting', [False, True])
def test_qsc_r2_general_complex_povm_matches_kraus_instrument_s2_1(kind, storage, auto_real_casting):
    state, rho = _qsc_r2_state(kind)
    state = state.to(storage)
    matrices = _qsc_r2_kraus()
    operators = [Qobj(k, dims=[[2, 2], [2, 2]]).to(storage) for k in matrices]
    effects = [k.conj().T @ k for k in matrices]
    np.testing.assert_allclose(sum(effects), np.eye(4), atol=1e-12)
    assert np.linalg.norm(effects[0] @ effects[1] - effects[1] @ effects[0]) > 0.0001
    for k in matrices:
        assert np.linalg.norm(k - k.conj().T) > 0.001
        assert np.linalg.norm(k - k.T) > 0.001
    assert np.linalg.norm(sum((k @ k.conj().T for k in matrices)) - np.eye(4)) > 0.001
    unnormalized = [k @ rho @ k.conj().T for k in matrices]
    expected_probabilities = np.array([np.trace(r).real for r in unnormalized])
    snapshot = state.full().copy()
    with CoreOptions(auto_real_casting=auto_real_casting):
        for function in (measurement_statistics_povm, measurement_statistics):
            collapsed, probabilities = function(state, operators)
            assert len(collapsed) == len(probabilities) == 3
            assert np.isrealobj(probabilities)
            np.testing.assert_allclose(probabilities, expected_probabilities, rtol=RTOL, atol=ATOL)
            np.testing.assert_allclose(sum(probabilities), 1, atol=ATOL)
            for actual, reference, probability in zip(collapsed, unnormalized, expected_probabilities):
                _qsc_r2_assert_state(actual, reference / probability, state)
            averaged = sum((probability * _qsc_r2_density(actual) for probability, actual in zip(probabilities, collapsed)))
            np.testing.assert_allclose(averaged, sum(unnormalized), rtol=RTOL, atol=ATOL)
            np.testing.assert_allclose(np.trace(averaged), 1, atol=ATOL)
            assert np.linalg.eigvalsh(averaged).min() >= -1e-10
    np.testing.assert_array_equal(state.full(), snapshot)
    for operator, matrix in zip(operators, matrices):
        np.testing.assert_allclose(operator.full(), matrix, rtol=0, atol=1e-14)

@pytest.mark.parametrize('kind', ['ket', 'mixed_dm'])
def test_qsc_r2_povm_basis_covariance_and_density_cross_path_s2_2(kind):
    state, rho = _qsc_r2_state(kind)
    matrices = _qsc_r2_kraus()
    unitary = _qsc_r2_unitary(167, 4)
    operators = [Qobj(k, dims=[[2, 2], [2, 2]]) for k in matrices]
    rotated_operators = [Qobj(unitary @ k @ unitary.conj().T, dims=op.dims) for k, op in zip(matrices, operators)]
    if state.isket:
        rotated_data = unitary @ state.full()
    else:
        rotated_data = unitary @ rho @ unitary.conj().T
    rotated_state = Qobj(rotated_data, dims=state.dims)
    density_state = Qobj(rho, dims=[[2, 2], [2, 2]])
    base_states, base_probabilities = measurement_statistics_povm(state, operators)
    dm_states, dm_probabilities = measurement_statistics_povm(density_state, operators)
    rotated_states, rotated_probabilities = measurement_statistics(rotated_state, rotated_operators)
    np.testing.assert_allclose(dm_probabilities, base_probabilities, atol=ATOL)
    np.testing.assert_allclose(rotated_probabilities, base_probabilities, atol=ATOL)
    for index, k in enumerate(matrices):
        reference = k @ rho @ k.conj().T
        probability = np.trace(reference).real
        reference /= probability
        np.testing.assert_allclose(base_probabilities[index], probability, atol=ATOL)
        _qsc_r2_assert_state(base_states[index], reference, state)
        _qsc_r2_assert_state(dm_states[index], reference, density_state)
        _qsc_r2_assert_state(rotated_states[index], unitary @ reference @ unitary.conj().T, rotated_state)
        np.testing.assert_allclose(_qsc_r2_density(rotated_states[index]), unitary @ _qsc_r2_density(base_states[index]) @ unitary.conj().T, rtol=RTOL, atol=ATOL)

@pytest.mark.parametrize('kind', ['ket', 'mixed_dm'])
def test_qsc_r2_complex_basis_kets_projectors_and_observable_agree_s2_3(kind):
    state, rho = _qsc_r2_state(kind, dimension=3)
    unitary = _qsc_r2_unitary(82, 3)
    values = np.array([-1.7, 0.35, 2.6])
    projectors = [np.outer(unitary[:, i], unitary[:, i].conj()) for i in range(3)]
    basis_kets = [Qobj(unitary[:, i]) for i in range(3)]
    rephased_kets = [np.exp(1j * (0.37 + 0.23 * i)) * ket for i, ket in enumerate(basis_kets)]
    expected_probabilities = [np.trace(p @ rho).real for p in projectors]
    observable_array = unitary * values @ unitary.conj().T
    observable = Qobj(observable_array)
    specifications = [basis_kets, tuple(rephased_kets), [Qobj(p) for p in projectors]]
    for specification in specifications:
        for function in (measurement_statistics_povm, measurement_statistics):
            collapsed, probabilities = function(state, specification)
            assert len(collapsed) == len(probabilities) == 3
            np.testing.assert_allclose(probabilities, expected_probabilities, rtol=RTOL, atol=ATOL)
            for actual, reference in zip(collapsed, projectors):
                _qsc_r2_assert_state(actual, reference, state)
            np.testing.assert_allclose(sum((p * _qsc_r2_density(s) for p, s in zip(probabilities, collapsed))), sum((p @ rho @ p for p in projectors)), rtol=RTOL, atol=ATOL)
    for function in (measurement_statistics_observable, measurement_statistics):
        _qsc_r2_assert_observable_statistics(function(state, observable), values, projectors, rho, observable.dims)
    for value, projector in zip(values, projectors):
        np.testing.assert_allclose(observable_array @ projector, value * projector, atol=ATOL)

@pytest.mark.parametrize('kind', ['ket', 'mixed_dm'])
@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
@pytest.mark.parametrize('auto_real_casting', [False, True])
def test_qsc_r2_degenerate_observable_returns_whole_complex_subspaces_s2_4(kind, storage, auto_real_casting):
    state, rho = _qsc_r2_state(kind)
    state = state.to(storage)
    unitary = _qsc_r2_unitary(121, 4)
    values = np.array([-1.7, 2.25])
    matrix = unitary * np.repeat(values, 2) @ unitary.conj().T
    observable = Qobj(matrix, dims=[[2, 2], [2, 2]]).to(storage)
    projectors = [unitary[:, :2] @ unitary[:, :2].conj().T, unitary[:, 2:] @ unitary[:, 2:].conj().T]
    with CoreOptions(auto_real_casting=auto_real_casting):
        for function in (measurement_statistics_observable, measurement_statistics):
            result = function(state, observable)
            _qsc_r2_assert_observable_statistics(result, values, projectors, rho, observable.dims)
            returned_projectors = [p.full() for p in result[1]]
            np.testing.assert_allclose(sum(returned_projectors), np.eye(4), atol=ATOL)
            np.testing.assert_allclose(returned_projectors[0] @ returned_projectors[1], np.zeros((4, 4)), atol=ATOL)
            for value, projector in zip(values, returned_projectors):
                np.testing.assert_allclose(np.trace(projector), 2, atol=ATOL)
                np.testing.assert_allclose(matrix @ projector, value * projector, atol=ATOL)
                np.testing.assert_allclose(projector @ matrix, value * projector, atol=ATOL)
            np.testing.assert_allclose(np.dot(result[0], result[2]), np.trace(matrix @ rho).real, atol=ATOL)

@pytest.mark.parametrize('kind', ['ket', 'mixed_dm'])
def test_qsc_r2_sampled_povm_checks_probability_vector_and_original_indices_s2_5(kind, monkeypatch):
    state, rho = _qsc_r2_state(kind)
    matrices = _qsc_r2_kraus()
    matrices.insert(1, np.zeros((4, 4), dtype=complex))
    operators = [Qobj(k, dims=[[2, 2], [2, 2]]) for k in matrices]
    unnormalized = [k @ rho @ k.conj().T for k in matrices]
    expected_probabilities = np.array([np.trace(r).real for r in unnormalized])
    calls = []

    def choose(count, p):
        assert count == 4
        np.testing.assert_allclose(p, expected_probabilities, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(np.sum(p), 1, atol=ATOL)
        assert p[1] == 0
        calls.append(selected)
        return selected
    monkeypatch.setattr(np.random, 'choice', choose)
    for selected in (0, 2, 3):
        reference = unnormalized[selected] / expected_probabilities[selected]
        for function in (measure_povm, measure):
            index, collapsed = function(state, operators)
            assert index == selected
            _qsc_r2_assert_state(collapsed, reference, state)
    assert calls == [0, 0, 2, 2, 3, 3]

@pytest.mark.parametrize('kind', ['ket', 'mixed_dm'])
def test_qsc_r2_sampled_observable_preserves_coherence_inside_degenerate_spaces_s2_6(kind, monkeypatch):
    state, rho = _qsc_r2_state(kind)
    unitary = _qsc_r2_unitary(98, 4)
    values = np.array([-2.0, 3.0])
    matrix = unitary * np.repeat(values, 2) @ unitary.conj().T
    observable = Qobj(matrix, dims=[[2, 2], [2, 2]])
    projectors = [unitary[:, :2] @ unitary[:, :2].conj().T, unitary[:, 2:] @ unitary[:, 2:].conj().T]
    expected_probabilities = [np.trace(p @ rho).real for p in projectors]
    calls = []
    measured_densities = []

    def choose(count, p):
        assert count == 2
        np.testing.assert_allclose(p, expected_probabilities, rtol=RTOL, atol=ATOL)
        calls.append(selected)
        return selected
    monkeypatch.setattr(np.random, 'choice', choose)
    for selected, projector in enumerate(projectors):
        reference = projector @ rho @ projector / expected_probabilities[selected]
        if kind == 'mixed_dm':
            assert np.linalg.eigvalsh(reference)[-2] > 1e-08
        for function in (measure_observable, measure):
            value, collapsed = function(state, observable)
            np.testing.assert_allclose(value, values[selected], atol=ATOL)
            _qsc_r2_assert_state(collapsed, reference, state)
            np.testing.assert_allclose(matrix @ _qsc_r2_density(collapsed), value * _qsc_r2_density(collapsed), atol=ATOL)
        measured_densities.append(_qsc_r2_density(collapsed))
    assert calls == [0, 0, 1, 1]
    expected_average = sum((p @ rho @ p for p in projectors))
    np.testing.assert_allclose(sum((p * r for p, r in zip(expected_probabilities, measured_densities))), expected_average, rtol=RTOL, atol=ATOL)
    assert np.linalg.norm(expected_average - rho) > 0.0001

@pytest.mark.parametrize('kind', ['ket', 'mixed_dm'])
def test_qsc_r2_odd_even_y_measurements_respect_asymmetric_tensor_order_s2_7(kind):
    state, rho = _qsc_r2_state(kind)
    y = np.array([[0, -1j], [1j, 0]])
    identity = np.eye(4)
    matrices = [np.kron(y, np.eye(2)), np.kron(np.eye(2), y), np.kron(y, y)]
    results = []
    for matrix in matrices:
        observable = Qobj(matrix, dims=[[2, 2], [2, 2]])
        projectors = [(identity - matrix) / 2, (identity + matrix) / 2]
        result = measurement_statistics_observable(state, observable)
        _qsc_r2_assert_observable_statistics(result, [-1, 1], projectors, rho, observable.dims)
        np.testing.assert_allclose(np.dot(result[0], result[2]), np.trace(matrix @ rho), atol=ATOL)
        results.append(result)
    assert abs(np.trace((matrices[0] - matrices[1]) @ rho)) > 0.0001
    swap = np.eye(4)[[0, 2, 1, 3]]
    if state.isket:
        swapped_data = swap @ state.full()
    else:
        swapped_data = swap @ rho @ swap.T
    swapped_state = Qobj(swapped_data, dims=state.dims)
    swapped_result = measurement_statistics(swapped_state, Qobj(matrices[1], dims=[[2, 2], [2, 2]]))
    np.testing.assert_allclose(swapped_result[0], results[0][0], atol=ATOL)
    np.testing.assert_allclose(swapped_result[2], results[0][2], atol=ATOL)
    for swapped_projector, original_projector in zip(swapped_result[1], results[0][1]):
        np.testing.assert_allclose(swapped_projector.full(), swap @ original_projector.full() @ swap.T, atol=ATOL)

@pytest.mark.parametrize('kind', ['ket', 'pure_dm'])
def test_qsc_r2_probability_tolerance_is_inclusive_and_does_not_renormalize_s2_8(kind):
    psi = np.array([1 / 8, 0.25j, np.sqrt(59) / 8 * np.exp(0.37j)])
    rho = np.outer(psi, psi.conj())
    state = Qobj(psi) if kind == 'ket' else Qobj(rho)
    projectors = [np.diag(np.eye(3)[i]) for i in range(3)]
    operators = [Qobj(p) for p in projectors]
    eigenvalues = np.array([-2.0, 0.5, 3.0])
    observable = Qobj(np.diag(eigenvalues))
    base_probabilities = np.array([1 / 64, 1 / 16, 59 / 64])
    np.testing.assert_allclose(np.diag(rho), base_probabilities, rtol=0, atol=1e-14)
    cases = [(None, np.array([False, True, True])), (1 / 128, np.array([True, True, True])), (1 / 8, np.array([False, False, True]))]
    with CoreOptions(atol=1 / 16):
        for tolerance, retained in cases:
            expected_probabilities = np.where(retained, base_probabilities, 0)
            for function in (measurement_statistics_povm, measurement_statistics):
                collapsed, probabilities = function(state, operators, tol=tolerance)
                assert len(collapsed) == len(probabilities) == 3
                np.testing.assert_allclose(probabilities, expected_probabilities, rtol=0, atol=1e-14)
                np.testing.assert_allclose(sum(probabilities), expected_probabilities.sum(), rtol=0, atol=1e-14)
                for i, keep in enumerate(retained):
                    if keep:
                        _qsc_r2_assert_state(collapsed[i], projectors[i], state)
                    else:
                        assert collapsed[i] is None
                        assert probabilities[i] == 0
            kept_projectors = [p for p, keep in zip(projectors, retained) if keep]
            for function in (measurement_statistics_observable, measurement_statistics):
                result = function(state, observable, tol=tolerance)
                _qsc_r2_assert_observable_statistics(result, eigenvalues[retained], kept_projectors, rho, observable.dims)
                np.testing.assert_allclose(result[2], base_probabilities[retained], rtol=0, atol=1e-14)

@pytest.mark.parametrize('kind', ['ket', 'mixed_dm'])
def test_qsc_r2_spectral_tolerance_groups_adjacent_gaps_and_forwards_override_s2_9(kind, monkeypatch):
    ket, pure_density = _qsc_r2_state('ket')
    if kind == 'ket':
        state, rho = (ket, pure_density)
    else:
        rho = 0.7 * pure_density + 0.3 * np.eye(4) / 4
        state = Qobj(rho, dims=[[2, 2], [2, 2]])
    eigenvalues = np.array([0, 1 / 32, 1 / 16, 1 / 2])
    observable = Qobj(np.diag(eigenvalues), dims=[[2, 2], [2, 2]])
    cases = [(None, [1 / 32, 1 / 2], [np.diag([1, 1, 1, 0]), np.diag([0, 0, 0, 1])]), (1 / 32, eigenvalues, [np.diag(np.eye(4)[i]) for i in range(4)])]
    with CoreOptions(atol=1 / 16):
        for tolerance, values, projectors in cases:
            probabilities = [np.trace(p @ rho).real for p in projectors]
            for function in (measurement_statistics_observable, measurement_statistics):
                _qsc_r2_assert_observable_statistics(function(state, observable, tol=tolerance), values, projectors, rho, observable.dims)
            calls = []

            def choose(count, p):
                assert count == len(projectors)
                np.testing.assert_allclose(p, probabilities, rtol=RTOL, atol=ATOL)
                np.testing.assert_allclose(sum(p), 1, atol=ATOL)
                calls.append(count)
                return 0
            monkeypatch.setattr(np.random, 'choice', choose)
            reference = projectors[0] @ rho @ projectors[0] / probabilities[0]
            for function in (measure_observable, measure):
                value, collapsed = function(state, observable, tol=tolerance)
                np.testing.assert_allclose(value, values[0], atol=ATOL)
                _qsc_r2_assert_state(collapsed, reference, state)
            assert calls == [len(projectors), len(projectors)]

@pytest.mark.parametrize('kind', ['ket', 'pure_dm'])
def test_qsc_r2_zero_support_filters_observable_but_preserves_povm_slots_s2_10(kind, monkeypatch):
    psi = np.array([0, 0.6, 0, 0.8 * np.exp(0.61j)])
    rho = np.outer(psi, psi.conj())
    state = Qobj(psi, dims=[[2, 2], [1]]) if kind == 'ket' else Qobj(rho, dims=[[2, 2], [2, 2]])
    projectors = [np.diag(np.eye(4)[i]) for i in range(4)]
    operators = [Qobj(p, dims=[[2, 2], [2, 2]]) for p in projectors]
    observable = Qobj(np.diag([-3, -1, 2, 5]), dims=[[2, 2], [2, 2]])
    for function in (measurement_statistics_povm, measurement_statistics):
        collapsed, probabilities = function(state, operators)
        np.testing.assert_allclose(probabilities, [0, 0.36, 0, 0.64], atol=ATOL)
        assert len(collapsed) == 4
        assert collapsed[0] is None
        assert collapsed[2] is None
        for i in (1, 3):
            _qsc_r2_assert_state(collapsed[i], projectors[i], state)
    for function in (measurement_statistics_observable, measurement_statistics):
        _qsc_r2_assert_observable_statistics(function(state, observable), [-1, 5], [projectors[1], projectors[3]], rho, observable.dims)
    calls = []

    def choose(count, p):
        assert count == 2
        np.testing.assert_allclose(p, [0.36, 0.64], atol=ATOL)
        calls.append(count)
        return 1
    monkeypatch.setattr(np.random, 'choice', choose)
    for function in (measure_observable, measure):
        value, collapsed = function(state, observable)
        np.testing.assert_allclose(value, 5, atol=ATOL)
        _qsc_r2_assert_state(collapsed, projectors[3], state)
    assert calls == [2, 2]

@pytest.mark.parametrize('function', [measurement_statistics_observable, measurement_statistics, measure_observable, measure])
@pytest.mark.parametrize('case, error, message', [('state_type', TypeError, 'state must be a Qobj'), ('bra_state', ValueError, 'state must be a ket or a density matrix'), ('ket_operator', ValueError, 'op must be all operators or all kets'), ('ket_dimension', ValueError, 'op and state dims should be compatible when state is a ket'), ('dm_dimension', ValueError, 'op and state dims should match when state is a density matrix'), ('tensor_ket_dimensions', ValueError, 'op and state dims should be compatible when state is a ket'), ('tensor_dm_dimensions', ValueError, 'op and state dims should match when state is a density matrix')])
def test_qsc_r2_observable_validation_preserves_dimension_and_type_contracts_s2_11(function, case, error, message):
    composite_identity = tensor(qeye(2), qeye(2))
    cases = {'state_type': (np.array([0.6, 0.8j]), qeye(2)), 'bra_state': (basis(2, 0).dag(), qeye(2)), 'ket_operator': (basis(2, 0), basis(2, 0)), 'ket_dimension': (basis(3, 0), qeye(2)), 'dm_dimension': (qeye(3) / 3, qeye(2)), 'tensor_ket_dimensions': (basis(4, 0), composite_identity), 'tensor_dm_dimensions': (qeye(4) / 4, composite_identity)}
    state, operator = cases[case]
    with pytest.raises(error, match='^' + message + '$'):
        function(state, operator)

@pytest.mark.parametrize('function', [measurement_statistics_observable, measure_observable])
def test_qsc_r2_explicit_observable_apis_reject_non_qobj_operator_s2_12(function):
    state, _ = _qsc_r2_state('ket', dimension=2)
    with pytest.raises(TypeError, match='^op must be a Qobj$'):
        function(state, np.eye(2))

@pytest.mark.parametrize('function', [measurement_statistics_povm, measurement_statistics, measure_povm, measure])
@pytest.mark.parametrize('case, error, message', [('mixed_kets_and_ops', ValueError, 'op must be all operators or all kets'), ('wrong_completeness', ValueError, 'measurement operators must sum to identity'), ('duplicate_kets', ValueError, 'measurement operators must sum to identity'), ('state_type', TypeError, 'state must be a Qobj'), ('bra_state', ValueError, 'state must be a ket or a density matrix'), ('ket_dimension', ValueError, 'op and state dims should be compatible when state is a ket'), ('dm_dimension', ValueError, 'op and state dims should match when state is a density matrix'), ('tensor_ket_dimensions', ValueError, 'op and state dims should be compatible when state is a ket'), ('tensor_dm_dimensions', ValueError, 'op and state dims should match when state is a density matrix')])
def test_qsc_r2_povm_validation_uses_effect_completeness_and_tensor_dimensions_s2_13(function, case, error, message):
    composite_identity = tensor(qeye(2), qeye(2))
    cases = {'mixed_kets_and_ops': (basis(2, 0), [basis(2, 0), qeye(2)]), 'wrong_completeness': (basis(2, 0), [0.4 * qeye(2), 0.6 * qeye(2)]), 'duplicate_kets': (basis(2, 0), [basis(2, 0), basis(2, 0)]), 'state_type': (np.array([0.6, 0.8j]), [qeye(2)]), 'bra_state': (basis(2, 0).dag(), [qeye(2)]), 'ket_dimension': (basis(3, 0), [qeye(2)]), 'dm_dimension': (qeye(3) / 3, [qeye(2)]), 'tensor_ket_dimensions': (basis(4, 0), [composite_identity]), 'tensor_dm_dimensions': (qeye(4) / 4, [composite_identity])}
    state, operators = cases[case]
    with pytest.raises(error, match='^' + message + '$'):
        function(state, operators)

@pytest.mark.parametrize('function, specification_kind', [(measurement_statistics_observable, 'observable'), (measure_observable, 'observable'), (measurement_statistics, 'observable'), (measure, 'observable'), (measurement_statistics_povm, 'povm'), (measure_povm, 'povm'), (measurement_statistics, 'povm'), (measure, 'povm')])
def test_qsc_r2_nonhermitian_density_with_complex_outcome_weights_is_rejected_s2_14(function, specification_kind):
    invalid_density = Qobj([[0.6 + 0.125j, 0.12 + 0.17j], [0.12 - 0.17j, 0.4 - 0.125j]])
    assert not invalid_density.isherm
    np.testing.assert_allclose(invalid_density.tr(), 1, atol=ATOL)
    if specification_kind == 'observable':
        specification = Qobj(np.diag([-1, 1]))
    else:
        specification = [basis(2, 0).proj(), basis(2, 1).proj()]
    with CoreOptions(auto_real_casting=False):
        with pytest.raises(TypeError, match='^Not defined for non-hermitian density matrix$'):
            function(invalid_density, specification, tol=1e-08)
