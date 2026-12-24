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
from qutip import CoreOptions, Qobj, basis, qeye
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm
_IY = np.kron(np.eye(2), np.array([[0, -1j], [1j, 0]], dtype=complex))
_STATISTICS_CASES = [(measurement_statistics_povm, 'povm'), (measurement_statistics, 'povm'), (measurement_statistics_observable, 'observable'), (measurement_statistics, 'observable')]
_SAMPLING_CASES = [(measure_povm, 'povm'), (measure, 'povm'), (measure_observable, 'observable'), (measure, 'observable')]

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
def test_qsc_noobs_r1_general_kraus_born_update_and_covariance_s1_1(as_density, storage, statistics):
    rng = np.random.default_rng(42)
    z = rng.normal(size=(12, 4)) + 1j * rng.normal(size=(12, 4))
    isometry, _ = np.linalg.qr(z)
    matrices = [isometry[4 * j:4 * (j + 1)] for j in range(3)]
    np.testing.assert_allclose(sum((m.conj().T @ m for m in matrices)), np.eye(4), atol=1e-12)
    assert np.linalg.norm(sum((m @ m.conj().T for m in matrices)) - np.eye(4)) > 0.001
    for m in matrices:
        assert np.linalg.norm(m - m.conj().T) > 0.001
        assert np.linalg.norm(m - m.T) > 0.001
        assert np.linalg.norm(np.diag(m).imag) > 0.001
    psi = np.array([0.2, 0.4 * np.exp(0.37j), 0.6 * np.exp(0.83j), 0.7 * np.exp(-0.51j)])
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    if as_density:
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
    state = Qobj(rho if as_density else psi, dims=[[2, 2], [2, 2]] if as_density else [[2, 2], [1, 1]]).to(storage)
    operators = [Qobj(m, dims=[[2, 2], [2, 2]]).to(storage) for m in matrices]
    original_state = state.full().copy()
    unnormalized = [m @ rho @ m.conj().T for m in matrices]
    expected_p = np.array([np.trace(s).real for s in unnormalized])
    expected_states = [s / p for s, p in zip(unnormalized, expected_p)]
    assert np.min(expected_p) > 1e-05
    collapsed, probabilities = statistics(state, operators)
    assert len(collapsed) == len(probabilities) == 3
    np.testing.assert_allclose(probabilities, expected_p, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, atol=1e-12)
    actual_states = []
    for result, expected in zip(collapsed, expected_states):
        assert result.type == state.type
        assert result.dims == state.dims
        raw = result.full()
        actual = raw if as_density else raw @ raw.conj().T
        actual_states.append(actual)
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
        assert np.linalg.eigvalsh(actual).min() >= -1e-12
        np.testing.assert_allclose(np.trace(_IY @ actual), np.trace(_IY @ expected), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum((p * s for p, s in zip(probabilities, actual_states))), sum(unnormalized), rtol=1e-06, atol=1e-07)
    if not as_density:
        density_results, density_p = statistics(Qobj(rho, dims=[[2, 2], [2, 2]]).to(storage), operators)
        np.testing.assert_allclose(density_p, expected_p, rtol=1e-06, atol=1e-07)
        for result, expected in zip(density_results, expected_states):
            np.testing.assert_allclose(result.full(), expected, rtol=1e-06, atol=1e-07)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    v, r = np.linalg.qr(z)
    v *= np.diag(r) / np.abs(np.diag(r))
    transformed_state = Qobj(v @ rho @ v.conj().T if as_density else v @ psi, dims=state.dims).to(storage)
    transformed_ops = [Qobj(v @ m @ v.conj().T, dims=[[2, 2], [2, 2]]).to(storage) for m in matrices]
    transformed_results, transformed_p = statistics(transformed_state, transformed_ops)
    np.testing.assert_allclose(transformed_p, expected_p, rtol=1e-06, atol=1e-07)
    assert len(transformed_results) == 3
    for result, original in zip(transformed_results, expected_states):
        raw = result.full()
        actual = raw if as_density else raw @ raw.conj().T
        expected = v @ original @ v.conj().T
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(_IY @ actual), np.trace(_IY @ expected), rtol=1e-06, atol=1e-07)
    np.testing.assert_array_equal(state.full(), original_state)
    for operator, original in zip(operators, matrices):
        np.testing.assert_array_equal(operator.full(), original)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('degenerate', [False, True])
@pytest.mark.parametrize('statistics', [measurement_statistics_observable, measurement_statistics])
def test_qsc_noobs_r1_observable_spectral_projectors_and_conjugation_s1_2(as_density, degenerate, statistics):
    rng = np.random.default_rng(2718)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    u *= np.diag(r) / np.abs(np.diag(r))
    spectrum = np.array([-1.7, -1.7 if degenerate else -0.2, 0.65, 2.6])
    groups = [(0, 1), (2,), (3,)] if degenerate else [(0,), (1,), (2,), (3,)]
    h = u @ np.diag(spectrum) @ u.conj().T
    assert np.linalg.norm(h - h.T) > 0.001
    coefficients = np.sqrt([0.11, 0.19, 0.29, 0.41]) * np.exp(1j * np.array([0.0, 0.37, -0.81, 1.23]))
    psi = u @ coefficients
    rho = np.outer(psi, psi.conj())
    if as_density:
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
    assert np.linalg.norm(h @ rho - rho @ h) > 0.001
    state = Qobj(rho if as_density else psi, dims=[[2, 2], [2, 2]] if as_density else [[2, 2], [1, 1]])
    observable = Qobj(h, dims=[[2, 2], [2, 2]])
    expected_projectors = [u[:, g] @ u[:, g].conj().T for g in groups]
    expected_values = [np.mean(spectrum[list(g)]) for g in groups]
    expected_p = [np.trace(p @ rho).real for p in expected_projectors]
    values, projectors, probabilities = statistics(state, observable, tol=1e-09)
    assert len(values) == len(projectors) == len(probabilities) == len(groups)
    np.testing.assert_allclose(values, expected_values, rtol=0, atol=1e-10)
    np.testing.assert_allclose(probabilities, expected_p, rtol=1e-06, atol=1e-07)
    for value, projector, expected, group in zip(values, projectors, expected_projectors, groups):
        actual = projector.full()
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(actual @ actual, actual, atol=1e-12)
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
        np.testing.assert_allclose(h @ actual, value * actual, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(actual), len(group), atol=1e-12)
    np.testing.assert_allclose(sum((p.full() for p in projectors)), np.eye(4), atol=1e-12)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.dot(values, probabilities), np.trace(rho @ h).real, atol=1e-12)
    np.testing.assert_allclose(np.dot(np.square(values), probabilities), np.trace(rho @ h @ h).real, rtol=1e-06, atol=1e-07)
    conjugate_values, conjugate_projectors, conjugate_p = statistics(Qobj(state.full().conj(), dims=state.dims), Qobj(h.conj(), dims=observable.dims), tol=1e-09)
    np.testing.assert_allclose(conjugate_values, expected_values, rtol=0, atol=1e-10)
    np.testing.assert_allclose(conjugate_p, expected_p, rtol=1e-06, atol=1e-07)
    assert len(conjugate_projectors) == len(groups)
    for actual, expected in zip(conjugate_projectors, expected_projectors):
        np.testing.assert_allclose(actual.full(), expected.conj(), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
def test_qsc_noobs_r1_orthonormal_ket_povm_phase_and_order_s1_3(as_density, statistics):
    rng = np.random.default_rng(909)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    u *= np.diag(r) / np.abs(np.diag(r))
    psi = np.sqrt([0.07, 0.18, 0.31, 0.44]) * np.exp(1j * np.array([0.0, 0.43, -0.79, 1.17]))
    rho = np.outer(psi, psi.conj())
    if as_density:
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
    state = Qobj(rho if as_density else psi, dims=[[2, 2], [2, 2]] if as_density else [[2, 2], [1, 1]])
    order = [2, 0, 3, 1]
    phases = [0.19, 0.73, 1.22, -0.47]
    reference = [np.outer(u[:, j], u[:, j].conj()) for j in order]
    ket_ops = [Qobj(np.exp(1j * phase) * u[:, j], dims=[[2, 2], [1, 1]]) for j, phase in zip(order, phases)]
    projector_ops = [Qobj(p, dims=[[2, 2], [2, 2]]) for p in reference]
    expected_p = [np.trace(p @ rho).real for p in reference]
    assert min(expected_p) > 1e-05
    for operators in (ket_ops, projector_ops):
        collapsed, probabilities = statistics(state, operators)
        assert len(collapsed) == len(probabilities) == 4
        np.testing.assert_allclose(probabilities, expected_p, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.sum(probabilities), 1.0, atol=1e-12)
        ensemble = np.zeros((4, 4), dtype=complex)
        for probability, result, expected in zip(probabilities, collapsed, reference):
            assert result.type == state.type
            raw = result.full()
            actual = raw if as_density else raw @ raw.conj().T
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
            np.testing.assert_allclose(np.trace(_IY @ actual), np.trace(_IY @ expected), rtol=1e-06, atol=1e-07)
            ensemble += probability * actual
        np.testing.assert_allclose(ensemble, sum((p @ rho @ p for p in reference)), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('sampler, kind', _SAMPLING_CASES)
def test_qsc_noobs_r1_sampled_outcomes_match_born_rules_and_luders_updates_s1_4(monkeypatch, as_density, sampler, kind):
    rng = np.random.default_rng(1234)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    u *= np.diag(r) / np.abs(np.diag(r))
    psi = u @ (np.sqrt([0.12, 0.21, 0.28, 0.39]) * np.exp(1j * np.array([0.0, 0.37, -0.73, 1.11])))
    rho = np.outer(psi, psi.conj())
    if as_density:
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
    state = Qobj(rho if as_density else psi, dims=[[2, 2], [2, 2]] if as_density else [[2, 2], [1, 1]])
    original_state = state.full().copy()
    if kind == 'povm':
        z = rng.normal(size=(12, 4)) + 1j * rng.normal(size=(12, 4))
        isometry, _ = np.linalg.qr(z)
        matrices = [isometry[4 * j:4 * (j + 1)] for j in range(3)]
        specification = [Qobj(m, dims=[[2, 2], [2, 2]]) for m in matrices]
        labels = [0, 1, 2]
    else:
        groups = [(0, 1), (2,), (3,)]
        matrices = [u[:, g] @ u[:, g].conj().T for g in groups]
        h = u @ np.diag([-1.4, -1.4, 0.35, 2.6]) @ u.conj().T
        specification = Qobj(h, dims=[[2, 2], [2, 2]])
        labels = [-1.4, 0.35, 2.6]
    unnormalized = [m @ rho @ m.conj().T for m in matrices]
    expected_p = np.array([np.trace(s).real for s in unnormalized])
    expected_states = [s / p for s, p in zip(unnormalized, expected_p)]
    calls = []
    selected = 0

    def choose(a, size=None, replace=True, p=None):
        assert size is None
        population = np.arange(a) if np.isscalar(a) else np.asarray(a)
        np.testing.assert_array_equal(population, np.arange(3))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.sum(p), 1.0, atol=1e-12)
        calls.append(selected)
        return population[selected]
    monkeypatch.setattr(np.random, 'choice', choose)
    for selected in range(3):
        value, collapsed = sampler(state, specification, tol=1e-10)
        if kind == 'povm':
            assert value == selected
        else:
            np.testing.assert_allclose(value, labels[selected], rtol=0, atol=1e-10)
        assert collapsed.type == state.type
        assert collapsed.dims == state.dims
        raw = collapsed.full()
        actual = raw if as_density else raw @ raw.conj().T
        expected = expected_states[selected]
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.trace(_IY @ actual), np.trace(_IY @ expected), rtol=1e-06, atol=1e-07)
        if kind == 'observable':
            repeat_values, repeat_projectors, repeat_p = measurement_statistics_observable(collapsed, specification, tol=1e-08)
            np.testing.assert_allclose(repeat_values, [labels[selected]], rtol=0, atol=1e-10)
            np.testing.assert_allclose(repeat_p, [1.0], atol=1e-12)
            assert len(repeat_projectors) == 1
            np.testing.assert_allclose(repeat_projectors[0].full(), matrices[selected], rtol=1e-06, atol=1e-07)
    assert calls == [0, 1, 2]
    np.testing.assert_array_equal(state.full(), original_state)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('use_core_default', [False, True])
@pytest.mark.parametrize('statistics, kind', _STATISTICS_CASES)
def test_qsc_noobs_r1_probability_cutoff_includes_boundary_and_keeps_zero_slots_s1_5(as_density, use_core_default, statistics, kind):
    tol = 2.0 ** (-10)
    small = tol / 4
    weights = np.array([small, tol, 0.0, 1.0 - small - tol])
    psi = np.array([np.sqrt(small), 1j * np.sqrt(tol), 0.0, np.sqrt(weights[3]) * np.exp(0.73j)])
    rho = 0.75 * np.outer(psi, psi.conj()) + 0.25 * np.diag(weights)
    state = Qobj(rho if as_density else psi)
    projectors = [basis(4, j).proj() for j in range(4)]
    eigenvalues = np.array([-1.7, -0.2, 0.65, 2.6])
    specification = projectors if kind == 'povm' else Qobj(np.diag(eigenvalues))
    kwargs = {} if use_core_default else {'tol': tol}
    with CoreOptions(atol=tol if use_core_default else tol / 32):
        result = statistics(state, specification, **kwargs)
    if kind == 'povm':
        collapsed, probabilities = result
        assert len(collapsed) == len(probabilities) == 4
        assert collapsed[0] is None
        assert collapsed[2] is None
        np.testing.assert_allclose(probabilities, [0.0, tol, 0.0, weights[3]], rtol=1e-12, atol=1e-14)
        for j in (1, 3):
            raw = collapsed[j].full()
            actual = raw if as_density else raw @ raw.conj().T
            np.testing.assert_allclose(actual, projectors[j].full(), atol=1e-12)
            np.testing.assert_allclose(np.trace(_IY @ actual), 0.0, atol=1e-12)
    else:
        values, returned_projectors, probabilities = result
        assert len(values) == len(returned_projectors) == len(probabilities) == 2
        np.testing.assert_allclose(values, eigenvalues[[1, 3]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(probabilities, weights[[1, 3]], rtol=1e-12, atol=1e-14)
        for actual, j in zip(returned_projectors, (1, 3)):
            np.testing.assert_allclose(actual.full(), projectors[j].full(), atol=1e-12)
    np.testing.assert_allclose(np.sum(probabilities), 1.0 - small, rtol=0, atol=1e-14)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('use_core_default', [False, True])
@pytest.mark.parametrize('api, is_sampling', [(measurement_statistics_observable, False), (measurement_statistics, False), (measure_observable, True), (measure, True)])
def test_qsc_noobs_r1_observable_tolerance_groups_full_subspaces_s1_6(monkeypatch, as_density, use_core_default, api, is_sampling):
    rng = np.random.default_rng(808)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    u *= np.diag(r) / np.abs(np.diag(r))
    tol = 1e-05
    spectrum = np.array([-1.5, 0.4, 0.4 + 0.4 * tol, 2.2])
    h = u @ np.diag(spectrum) @ u.conj().T
    weights = np.array([0.13, 0.22, 0.31, 0.34])
    c = np.sqrt(weights) * np.exp(1j * np.array([0.0, 0.37, -0.73, 1.19]))
    psi = u @ c
    rho = np.outer(psi, psi.conj())
    if as_density:
        rho = u @ (0.65 * np.outer(c, c.conj()) + 0.35 * np.diag(weights)) @ u.conj().T
    state = Qobj(rho if as_density else psi)
    observable = Qobj(h)
    groups = [(0,), (1, 2), (3,)]
    reference = [u[:, g] @ u[:, g].conj().T for g in groups]
    expected_values = [-1.5, 0.4 + 0.2 * tol, 2.2]
    expected_p = [weights[0], weights[1] + weights[2], weights[3]]
    calls = []

    def choose(a, size=None, replace=True, p=None):
        assert size is None
        population = np.arange(a) if np.isscalar(a) else np.asarray(a)
        np.testing.assert_array_equal(population, np.arange(3))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)
        calls.append(1)
        return population[1]
    monkeypatch.setattr(np.random, 'choice', choose)
    kwargs = {} if use_core_default else {'tol': tol}
    with CoreOptions(atol=tol if use_core_default else 1e-12):
        result = api(state, observable, **kwargs)
    if is_sampling:
        value, collapsed = result
        np.testing.assert_allclose(value, expected_values[1], rtol=0, atol=1e-10)
        raw = collapsed.full()
        actual = raw if as_density else raw @ raw.conj().T
        expected = reference[1] @ rho @ reference[1] / expected_p[1]
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.trace(_IY @ actual), np.trace(_IY @ expected), rtol=1e-06, atol=1e-07)
        assert calls == [1]
    else:
        values, projectors, probabilities = result
        assert len(values) == len(projectors) == len(probabilities) == 3
        np.testing.assert_allclose(values, expected_values, rtol=0, atol=1e-10)
        np.testing.assert_allclose(probabilities, expected_p, rtol=1e-06, atol=1e-07)
        for actual, expected in zip(projectors, reference):
            np.testing.assert_allclose(actual.full(), expected, rtol=1e-06, atol=1e-07)
        assert calls == []
    fine_values, fine_projectors, fine_p = measurement_statistics_observable(state, observable, tol=tol / 20)
    assert len(fine_values) == len(fine_projectors) == len(fine_p) == 4
    np.testing.assert_allclose(fine_values, spectrum, rtol=0, atol=1e-10)
    np.testing.assert_allclose(fine_p, weights, rtol=1e-06, atol=1e-07)
    for j, actual in enumerate(fine_projectors):
        expected = np.outer(u[:, j], u[:, j].conj())
        np.testing.assert_allclose(actual.full(), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(h @ actual.full(), spectrum[j] * actual.full(), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('api, kind', _STATISTICS_CASES + _SAMPLING_CASES)
@pytest.mark.parametrize('case', ['not_qobj', 'bra', 'dimension_ket', 'dimension_dm', 'tensor_ket', 'tensor_dm'])
def test_qsc_noobs_r1_rejects_invalid_states_and_incompatible_dims_s1_7(api, kind, case):
    d = 4 if case.startswith('tensor') else 3 if case.startswith('dimension') else 2
    psi = np.arange(1, d + 1) * np.exp(0.37j * np.arange(d) ** 2)
    psi /= np.linalg.norm(psi)
    operator = qeye(4 if case.startswith('tensor') else 2)
    if case == 'not_qobj':
        state = psi
        error, message = (TypeError, 'state must be a Qobj')
    elif case == 'bra':
        state = Qobj(psi).dag()
        error, message = (ValueError, 'state must be a ket or a density matrix')
    elif case.endswith('_dm'):
        rho = 0.7 * np.outer(psi, psi.conj()) + 0.3 * np.eye(d) / d
        dims = [[2, 2], [2, 2]] if case.startswith('tensor') else [[d], [d]]
        state = Qobj(rho, dims=dims)
        error, message = (ValueError, 'dims should match')
    else:
        dims = [[2, 2], [1, 1]] if case.startswith('tensor') else [[d], [1]]
        state = Qobj(psi, dims=dims)
        error, message = (ValueError, 'dims should be compatible')
    specification = [operator] if kind == 'povm' else operator
    with pytest.raises(error, match=message):
        api(state, specification)

@pytest.mark.parametrize('api', [measurement_statistics_observable, measure_observable])
@pytest.mark.parametrize('case', ['array', 'ket', 'bra'])
def test_qsc_noobs_r1_rejects_nonoperators_for_observable_s1_8(api, case):
    state = Qobj(np.array([0.6, 0.8 * np.exp(0.73j)]))
    if case == 'array':
        operator = np.eye(2)
        error, message = (TypeError, 'op must be a Qobj')
    else:
        operator = state if case == 'ket' else state.dag()
        error, message = (ValueError, 'op must be all operators or all kets')
    with pytest.raises(error, match=message):
        api(state, operator)

@pytest.mark.parametrize('api', [measurement_statistics_povm, measurement_statistics, measure_povm, measure])
@pytest.mark.parametrize('reverse', [False, True])
def test_qsc_noobs_r1_rejects_mixed_povm_kets_and_operators_s1_9(api, reverse):
    state = Qobj(np.array([0.6, 0.8 * np.exp(0.73j)]))
    operators = [state, qeye(2)]
    if reverse:
        operators.reverse()
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        api(state, operators)

@pytest.mark.parametrize('api', [measurement_statistics_povm, measurement_statistics, measure_povm, measure])
@pytest.mark.parametrize('case', ['linear_sum_only', 'wrong_side_only'])
def test_qsc_noobs_r1_rejects_incomplete_or_wrong_sided_povms_s1_10(api, case):
    state = Qobj(np.array([0.6, 0.8 * np.exp(0.73j)]))
    if case == 'linear_sum_only':
        matrices = [0.4 * np.eye(2), 0.6 * np.eye(2)]
        np.testing.assert_allclose(sum(matrices), np.eye(2), atol=1e-12)
    else:
        rng = np.random.default_rng(2024)
        unitaries = []
        for _ in range(2):
            z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            u, r = np.linalg.qr(z)
            unitaries.append(u * (np.diag(r) / np.abs(np.diag(r))))
        gamma = 0.37
        base = [np.diag([1.0, np.sqrt(1.0 - gamma)]), np.array([[0.0, 0.0], [np.sqrt(gamma), 0.0]])]
        matrices = [unitaries[0] @ m @ unitaries[1].conj().T for m in base]
        np.testing.assert_allclose(sum((m @ m.conj().T for m in matrices)), np.eye(2), atol=1e-12)
    assert np.linalg.norm(sum((m.conj().T @ m for m in matrices)) - np.eye(2)) > 0.1
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        api(state, [Qobj(m) for m in matrices])

@pytest.mark.parametrize('api, kind', _STATISTICS_CASES + _SAMPLING_CASES)
def test_qsc_noobs_r1_rejects_nonhermitian_density_probabilities_s1_11(api, kind):
    rng = np.random.default_rng(314)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    u, r = np.linalg.qr(z)
    u *= np.diag(r) / np.abs(np.diag(r))
    invalid_rho = np.array([[0.43 + 0.11j, 0.08 + 0.17j], [0.08 - 0.17j, 0.57 - 0.11j]])
    invalid_rho = u @ invalid_rho @ u.conj().T
    np.testing.assert_allclose(np.trace(invalid_rho), 1.0, atol=1e-12)
    assert np.linalg.norm(invalid_rho - invalid_rho.conj().T) > 0.1
    state = Qobj(invalid_rho)
    if kind == 'povm':
        specification = [Qobj(np.outer(u[:, j], u[:, j].conj())) for j in range(2)]
    else:
        specification = Qobj(u @ np.diag([-0.8, 1.4]) @ u.conj().T)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        api(state, specification, tol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import CoreOptions, Qobj, basis, qeye
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _qsc_close_rotation(theta, phi):
    c, s = (np.cos(theta), np.sin(theta))
    return np.array([[c, -np.exp(-1j * phi) * s], [np.exp(1j * phi) * s, c]], dtype=complex)

def _qsc_close_input(as_density):
    vector = np.array([np.sqrt(0.31), np.sqrt(0.69) * np.exp(7j * np.pi / 13)])
    if as_density:
        rho = np.array([[0.36, 0.13 - 0.19j], [0.13 + 0.19j, 0.64]], dtype=complex)
        return (Qobj(rho), rho)
    return (Qobj(vector), np.outer(vector, vector.conj()))

def _qsc_close_assert_state(actual, expected_rho, as_density):
    if as_density:
        assert actual.isoper
        actual_rho = actual.full()
    else:
        assert actual.isket
        vector = actual.full()[:, 0]
        actual_rho = np.outer(vector, np.conj(vector))
    np.testing.assert_allclose(actual_rho, expected_rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_rho, actual_rho.conj().T, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(np.trace(actual_rho), 1.0, rtol=1e-10, atol=1e-11)
    assert np.linalg.eigvalsh(actual_rho).min() >= -1e-10
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    if expected_rho.shape[0] == 2:
        probes = [y]
    else:
        assert expected_rho.shape == (4, 4)
        probes = [np.kron(y, np.eye(2)), np.kron(np.eye(2), y), np.kron(y, y)]
    for probe in probes:
        if as_density:
            actual_expectation = np.trace(actual_rho @ probe)
        else:
            actual_expectation = np.vdot(vector, probe @ vector)
        np.testing.assert_allclose(actual_expectation, np.trace(expected_rho @ probe), rtol=1e-06, atol=1e-07)
    return actual_rho

def _qsc_close_instrument():
    right = _qsc_close_rotation(0.37 * np.pi, 0.29 * np.pi)
    weights = np.array([[0.17, 0.41], [0.53, 0.23], [0.3, 0.36]])
    left_parameters = [(0.19 * np.pi, -0.31 * np.pi), (0.43 * np.pi, 0.17 * np.pi), (0.28 * np.pi, 0.63 * np.pi)]
    return [_qsc_close_rotation(theta, phi) @ np.diag(np.sqrt(weight)) @ right.conj().T for weight, (theta, phi) in zip(weights, left_parameters)]

def _qsc_close_instrument_reference(rho, matrices):
    branches = [matrix @ rho @ matrix.conj().T for matrix in matrices]
    probabilities = np.array([np.trace(branch).real for branch in branches])
    collapsed = [branch / probability for branch, probability in zip(branches, probabilities)]
    return (probabilities, collapsed, branches)

def _qsc_close_degenerate_input(as_density, eigenvalues=None):
    if eigenvalues is None:
        eigenvalues = [-1.375, -1.375, 0.625, 2.125]
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    indices = np.arange(4)
    row_phases = np.exp(1j * np.pi * np.array([0.0, 2 / 7, -3 / 11, 5 / 13]))
    vectors = row_phases[:, None] * np.exp(2j * np.pi * np.outer(indices, indices) / 4) / 2
    coefficients = np.sqrt([0.17, 0.29, 0.23, 0.31]) * np.exp(1j * np.pi * np.array([0.0, 1 / 7, -2 / 9, 4 / 11]))
    vector = vectors @ coefficients
    pure_rho = np.outer(vector, vector.conj())
    if as_density:
        rho = 0.71 * pure_rho + 0.29 * np.eye(4) / 4
        state = Qobj(rho, dims=[[2, 2], [2, 2]])
    else:
        rho = pure_rho
        state = Qobj(vector, dims=[[2, 2], [1, 1]])
    observable_matrix = vectors @ np.diag(eigenvalues) @ vectors.conj().T
    observable = Qobj(observable_matrix, dims=[[2, 2], [2, 2]])
    return (state, rho, observable, vectors, eigenvalues)

def _qsc_close_spectral_reference(rho, vectors, eigenvalues, groups):
    projectors = [vectors[:, group] @ vectors[:, group].conj().T for group in groups]
    values = np.array([np.mean(eigenvalues[group]) for group in groups])
    probabilities = np.array([np.trace(projector @ rho).real for projector in projectors])
    return (values, projectors, probabilities)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('api', [measurement_statistics_povm, measurement_statistics])
@pytest.mark.parametrize('container', [list, tuple])
@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
def test_qsc_noobs_r1_close_complex_instrument_statistics_s2_1(as_density, api, container, storage):
    state, rho = _qsc_close_input(as_density)
    state = state.to(storage)
    matrices = _qsc_close_instrument()
    operators = container((Qobj(matrix).to(storage) for matrix in matrices))
    expected_p, expected_states, branches = _qsc_close_instrument_reference(rho, matrices)
    np.testing.assert_allclose(sum((matrix.conj().T @ matrix for matrix in matrices)), np.eye(2), rtol=1e-12, atol=1e-12)
    collapsed, probabilities = api(state, operators, tol=1e-12)
    assert len(collapsed) == len(probabilities) == 3
    np.testing.assert_allclose(probabilities, expected_p, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=1e-11, atol=1e-12)
    actual_nonselective = np.zeros((2, 2), dtype=complex)
    for output, probability, expected in zip(collapsed, probabilities, expected_states):
        assert output.dims == state.dims
        output_rho = _qsc_close_assert_state(output, expected, as_density)
        actual_nonselective += probability * output_rho
    np.testing.assert_allclose(actual_nonselective, sum(branches), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('api', [measure_povm, measure])
@pytest.mark.parametrize('selected', [0, 1, 2])
def test_qsc_noobs_r1_close_complex_instrument_sampling_s2_2(monkeypatch, as_density, api, selected):
    state, rho = _qsc_close_input(as_density)
    matrices = _qsc_close_instrument()
    operators = tuple((Qobj(matrix) for matrix in matrices))
    expected_p, expected_states, _ = _qsc_close_instrument_reference(rho, matrices)
    calls = []

    def choose(number, p):
        assert number == 3
        np.testing.assert_allclose(p, expected_p, rtol=1e-11, atol=1e-12)
        calls.append(number)
        return selected
    monkeypatch.setattr(np.random, 'choice', choose)
    index, collapsed = api(state, operators, tol=1e-12)
    assert calls == [3]
    assert index == selected
    assert collapsed.dims == state.dims
    _qsc_close_assert_state(collapsed, expected_states[selected], as_density)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('api', [measurement_statistics_povm, measurement_statistics])
@pytest.mark.parametrize('container', [list, tuple])
def test_qsc_noobs_r1_close_ket_measurements_ignore_independent_phases_s2_3(as_density, api, container):
    state, rho = _qsc_close_input(as_density)
    vectors = _qsc_close_rotation(np.pi / 5, 3 * np.pi / 7)
    projectors = [np.outer(vectors[:, index], vectors[:, index].conj()) for index in range(2)]
    expected_p = [np.trace(projector @ rho).real for projector in projectors]
    for phases in [(0.0, 0.0), (2 * np.pi / 11, -5 * np.pi / 17)]:
        kets = container((Qobj(np.exp(1j * phases[index]) * vectors[:, index]) for index in range(2)))
        collapsed, probabilities = api(state, kets, tol=1e-12)
        assert len(collapsed) == len(probabilities) == 2
        np.testing.assert_allclose(probabilities, expected_p, rtol=1e-11, atol=1e-12)
        for output, expected in zip(collapsed, projectors):
            assert output.dims == state.dims
            _qsc_close_assert_state(output, expected, as_density)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('api', [measurement_statistics_observable, measurement_statistics])
def test_qsc_noobs_r1_close_complex_degenerate_spectral_projectors_s2_4(as_density, api):
    state, rho, observable, vectors, spectrum = _qsc_close_degenerate_input(as_density)
    groups = ([0, 1], [2], [3])
    expected_values, expected_projectors, expected_p = _qsc_close_spectral_reference(rho, vectors, spectrum, groups)
    values, projectors, probabilities = api(state, observable, tol=1e-10)
    assert len(values) == len(projectors) == len(probabilities) == 3
    np.testing.assert_allclose(values, expected_values, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(probabilities, expected_p, rtol=1e-11, atol=1e-12)
    actual_projectors = []
    for value, projector, expected, group in zip(values, projectors, expected_projectors, groups):
        assert projector.isoper
        assert projector.dims == observable.dims
        matrix = projector.full()
        actual_projectors.append(matrix)
        np.testing.assert_allclose(matrix, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(matrix @ matrix, matrix, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(matrix, matrix.conj().T, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(np.trace(matrix), len(group), rtol=1e-10, atol=1e-11)
        assert np.linalg.norm(observable.full() @ matrix - value * matrix) < 1e-06
    np.testing.assert_allclose(sum(actual_projectors), np.eye(4), rtol=1e-10, atol=1e-11)
    for first in range(3):
        for second in range(first):
            np.testing.assert_allclose(actual_projectors[first] @ actual_projectors[second], np.zeros((4, 4)), rtol=0, atol=1e-11)
    matrix = observable.full()
    np.testing.assert_allclose(np.dot(values, probabilities), np.trace(matrix @ rho), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(np.dot(np.square(values), probabilities), np.trace(matrix @ matrix @ rho), rtol=1e-10, atol=1e-11)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('api', [measure_observable, measure])
@pytest.mark.parametrize('selected', [0, 1, 2])
def test_qsc_noobs_r1_close_degenerate_measurement_preserves_coherence_s2_5(monkeypatch, as_density, api, selected):
    state, rho, observable, vectors, spectrum = _qsc_close_degenerate_input(as_density)
    expected_values, projectors, expected_p = _qsc_close_spectral_reference(rho, vectors, spectrum, ([0, 1], [2], [3]))
    projector = projectors[selected]
    expected_rho = projector @ rho @ projector / expected_p[selected]
    calls = []

    def choose(number, p):
        assert number == 3
        np.testing.assert_allclose(p, expected_p, rtol=1e-10, atol=1e-11)
        calls.append(number)
        return selected
    monkeypatch.setattr(np.random, 'choice', choose)
    value, collapsed = api(state, observable, tol=1e-10)
    assert calls == [3]
    np.testing.assert_allclose(value, expected_values[selected], rtol=1e-10, atol=1e-11)
    assert collapsed.dims == state.dims
    actual_rho = _qsc_close_assert_state(collapsed, expected_rho, as_density)
    np.testing.assert_allclose(projector @ actual_rho @ projector, actual_rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(observable.full() @ actual_rho), expected_values[selected], rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('api', [measurement_statistics_observable, measurement_statistics])
def test_qsc_noobs_r1_close_near_degeneracy_tolerance_and_group_mean_s2_6(as_density, api):
    state, rho, observable, vectors, spectrum = _qsc_close_degenerate_input(as_density, [-1.375, -1.375 + 2e-06, 0.625, 2.125])
    cases = [(0.0001, None, ([0, 1], [2], [3])), (0.0001, 1e-08, ([0], [1], [2], [3])), (1e-08, 0.0001, ([0, 1], [2], [3]))]
    for default_tol, explicit_tol, groups in cases:
        expected_values, expected_projectors, expected_p = _qsc_close_spectral_reference(rho, vectors, spectrum, groups)
        with CoreOptions(atol=default_tol):
            values, projectors, probabilities = api(state, observable, tol=explicit_tol)
        assert len(values) == len(projectors) == len(groups)
        np.testing.assert_allclose(values, expected_values, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(probabilities, expected_p, rtol=1e-06, atol=1e-07)
        for actual, expected, group in zip(projectors, expected_projectors, groups):
            np.testing.assert_allclose(actual.full(), expected, rtol=1e-06, atol=1e-07)
            spectral_block = vectors[:, group] @ np.diag(spectrum[group]) @ vectors[:, group].conj().T
            np.testing.assert_allclose(observable.full() @ actual.full(), spectral_block, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sum((projector.full() for projector in projectors)), np.eye(4), rtol=1e-10, atol=1e-11)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('api', [measurement_statistics_povm, measurement_statistics])
def test_qsc_noobs_r1_close_povm_tolerance_keeps_original_probabilities_s2_7(as_density, api):
    state, rho = _qsc_close_input(as_density)
    epsilon = 1e-05
    expected_p = np.array([epsilon, 0.27, 0.73 - epsilon])
    unitaries = [_qsc_close_rotation(np.pi / 7, np.pi / 9), _qsc_close_rotation(3 * np.pi / 11, -2 * np.pi / 13), _qsc_close_rotation(5 * np.pi / 17, 4 * np.pi / 19)]
    operators = [Qobj(np.sqrt(probability) * unitary) for probability, unitary in zip(expected_p, unitaries)]
    for default_tol, explicit_tol, suppress_first in [(0.0001, None, True), (0.0001, 1e-08, False), (1e-08, 0.0001, True)]:
        with CoreOptions(atol=default_tol):
            collapsed, probabilities = api(state, operators, tol=explicit_tol)
        reference_p = expected_p.copy()
        if suppress_first:
            reference_p[0] = 0.0
        assert len(collapsed) == len(probabilities) == 3
        np.testing.assert_allclose(probabilities, reference_p, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(np.sum(probabilities), 1.0 - epsilon if suppress_first else 1.0, rtol=1e-11, atol=1e-12)
        for index, (output, unitary) in enumerate(zip(collapsed, unitaries)):
            if index == 0 and suppress_first:
                assert output is None
                assert probabilities[index] == 0.0
            else:
                _qsc_close_assert_state(output, unitary @ rho @ unitary.conj().T, as_density)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('use_dispatch', [False, True])
def test_qsc_noobs_r1_close_zero_probability_index_semantics_s2_8(monkeypatch, as_density, use_dispatch):
    vectors = _qsc_close_rotation(2 * np.pi / 9, 5 * np.pi / 12)
    vector = vectors[:, 1]
    rho = np.outer(vector, vector.conj())
    state = Qobj(rho if as_density else vector)
    kets = tuple((Qobj(vectors[:, index]) for index in range(2)))
    observable = Qobj(vectors @ np.diag([-1.75, 2.375]) @ vectors.conj().T)
    povm_statistics = measurement_statistics if use_dispatch else measurement_statistics_povm
    observable_statistics = measurement_statistics if use_dispatch else measurement_statistics_observable
    povm_measure = measure if use_dispatch else measure_povm
    observable_measure = measure if use_dispatch else measure_observable
    collapsed, probabilities = povm_statistics(state, kets, tol=1e-10)
    assert len(collapsed) == 2
    assert collapsed[0] is None
    np.testing.assert_allclose(probabilities, [0.0, 1.0], rtol=1e-10, atol=1e-11)
    _qsc_close_assert_state(collapsed[1], rho, as_density)
    values, projectors, probabilities = observable_statistics(state, observable, tol=1e-10)
    np.testing.assert_allclose(values, [2.375], rtol=1e-10, atol=1e-11)
    assert len(projectors) == 1
    np.testing.assert_allclose(projectors[0].full(), rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, [1.0], rtol=1e-10, atol=1e-11)
    calls = []

    def choose(number, p):
        if not calls:
            assert number == 2
            np.testing.assert_allclose(p, [0.0, 1.0], rtol=1e-10, atol=1e-11)
            calls.append(number)
            return 1
        assert calls == [2]
        assert number == 1
        np.testing.assert_allclose(p, [1.0], rtol=1e-10, atol=1e-11)
        calls.append(number)
        return 0
    monkeypatch.setattr(np.random, 'choice', choose)
    index, output = povm_measure(state, kets, tol=1e-10)
    assert index == 1
    _qsc_close_assert_state(output, rho, as_density)
    value, output = observable_measure(state, observable, tol=1e-10)
    np.testing.assert_allclose(value, 2.375, rtol=1e-10, atol=1e-11)
    _qsc_close_assert_state(output, rho, as_density)
    assert calls == [2, 1]

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('api', [measurement_statistics_povm, measurement_statistics])
def test_qsc_noobs_r1_close_completeness_requires_adjoint_on_left_s2_9(as_density, api):
    state, _ = _qsc_close_input(as_density)
    left = _qsc_close_rotation(np.pi / 5, 2 * np.pi / 7)
    right = _qsc_close_rotation(3 * np.pi / 11, -4 * np.pi / 13)
    matrices = [np.outer(left[:, index], right[:, 0].conj()) for index in range(2)]
    np.testing.assert_allclose(sum((matrix @ matrix.conj().T for matrix in matrices)), np.eye(2), rtol=1e-12, atol=1e-12)
    effect_sum = sum((matrix.conj().T @ matrix for matrix in matrices))
    np.testing.assert_allclose(effect_sum, 2 * np.outer(right[:, 0], right[:, 0].conj()), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.linalg.eigvalsh(effect_sum), [0.0, 2.0], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match='sum to identity'):
        api(state, [Qobj(matrix) for matrix in matrices])

@pytest.mark.parametrize('api,use_observable', [(measurement_statistics_povm, False), (measurement_statistics, False), (measurement_statistics_observable, True), (measurement_statistics, True), (measure_povm, False), (measure, False), (measure_observable, True), (measure, True)])
def test_qsc_noobs_r1_close_rejects_complex_measurement_probabilities_s2_10(api, use_observable):
    vectors = _qsc_close_rotation(2 * np.pi / 9, 3 * np.pi / 7)
    invalid_density = Qobj(vectors @ np.diag([0.37 + 0.02j, 0.63 - 0.02j]) @ vectors.conj().T)
    if use_observable:
        operators = Qobj(vectors @ np.diag([-0.75, 1.625]) @ vectors.conj().T)
    else:
        operators = [Qobj(np.outer(vectors[:, index], vectors[:, index].conj())) for index in range(2)]
    with pytest.raises(TypeError, match='non-hermitian density matrix'):
        api(invalid_density, operators, tol=1e-08)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('api,use_observable', [(measurement_statistics_observable, True), (measurement_statistics, True), (measurement_statistics_povm, False), (measurement_statistics, False)])
def test_qsc_noobs_r1_close_equal_shapes_do_not_hide_tensor_dim_mismatch_s2_11(as_density, api, use_observable):
    state, _, _, _, _ = _qsc_close_degenerate_input(as_density)
    flat_operator = qeye(4)
    operators = flat_operator if use_observable else [flat_operator]
    assert flat_operator.shape[0] == state.shape[0] == 4
    assert flat_operator.dims[0] == [4]
    assert state.dims[0] == [2, 2]
    with pytest.raises(ValueError, match='dims'):
        api(state, operators)

@pytest.mark.parametrize('api', [measurement_statistics_observable, measure_observable])
@pytest.mark.parametrize('invalid_case,exception,message', [('operator_type', TypeError, 'op must be a Qobj'), ('operator_ket', ValueError, 'all operators or all kets'), ('state_type', TypeError, 'state must be a Qobj'), ('state_bra', ValueError, 'state must be a ket or a density matrix')])
def test_qsc_noobs_r1_close_observable_input_validation_s2_12(api, invalid_case, exception, message):
    state, _ = _qsc_close_input(False)
    operator = Qobj(np.array([[0.25, -0.4j], [0.4j, -0.75]]))
    if invalid_case == 'operator_type':
        operator = operator.full()
    elif invalid_case == 'operator_ket':
        operator = basis(2, 0)
    elif invalid_case == 'state_type':
        state = state.full()
    else:
        state = state.dag()
    with pytest.raises(exception, match=message):
        api(state, operator)

@pytest.mark.parametrize('api', [measurement_statistics_povm, measurement_statistics, measure_povm, measure])
def test_qsc_noobs_r1_close_rejects_mixed_ket_operator_measurements_s2_13(api):
    state, _ = _qsc_close_input(False)
    vectors = _qsc_close_rotation(np.pi / 7, 4 * np.pi / 11)
    first = Qobj(np.outer(vectors[:, 0], vectors[:, 0].conj()))
    second = Qobj(vectors[:, 1])
    with pytest.raises(ValueError, match='all operators or all kets'):
        api(state, (first, second))

# === Segment 3 ===
import numpy as np
import pytest
from qutip import CoreOptions, Qobj, basis, qeye
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

@pytest.mark.parametrize('state_kind', ['ket', 'pure_dm', 'mixed_dm'])
def test_qsc_noobs_r2_complex_kraus_instrument_s3_1(monkeypatch, state_kind):
    rng = np.random.default_rng(124)
    unitaries = []
    for _ in range(5):
        z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        q, r = np.linalg.qr(z)
        unitaries.append(q * (np.diag(r) / np.abs(np.diag(r))))
    weights = np.array([[2, 5, 8, 11], [7, 9, 5, 3], [7, 2, 3, 2]]) / 16
    matrices = [unitaries[j + 1] @ np.diag(np.sqrt(weights[j])) @ unitaries[0].conj().T for j in range(3)]
    np.testing.assert_allclose(sum((k.conj().T @ k for k in matrices)), np.eye(4), rtol=1e-06, atol=1e-07)
    for k in matrices:
        assert np.linalg.norm(k - k.conj().T) > 0.001
        assert np.linalg.norm(k - k.T) > 0.001
    assert np.linalg.norm(matrices[0] @ matrices[1] - matrices[1] @ matrices[0]) > 0.001
    assert np.linalg.norm(sum((k @ k.conj().T for k in matrices)) - np.eye(4)) > 0.001
    vector = np.array([0.2, 0.4, 0.5, 0.7]) * np.exp(1j * np.array([0.19, -0.61, 1.13, 0.43]))
    vector /= np.linalg.norm(vector)
    density = np.outer(vector, vector.conj())
    if state_kind == 'mixed_dm':
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        density = a @ a.conj().T
        density /= np.trace(density)
    is_ket = state_kind == 'ket'
    state = Qobj(vector, dims=[[2, 2], [1]]) if is_ket else Qobj(density, dims=[[2, 2], [2, 2]])
    original_state = state.full().copy()
    operators = [Qobj(k, dims=[[2, 2], [2, 2]]) for k in matrices]
    branches = [k @ density @ k.conj().T for k in matrices]
    expected_probabilities = np.real([np.trace(branch) for branch in branches])
    expected_states = [branch / p for branch, p in zip(branches, expected_probabilities)]
    y = np.array([[0, -1j], [1j, 0]])
    paulis = (np.kron(y, np.eye(2)), np.kron(np.eye(2), y))
    np.testing.assert_allclose(expected_probabilities.sum(), 1, rtol=1e-06, atol=1e-07)
    for order in ((0, 1, 2), (2, 0, 1)):
        ordered_operators = [operators[j] for j in order]
        ordered_probabilities = expected_probabilities[list(order)]
        for statistics in (measurement_statistics_povm, measurement_statistics):
            collapsed, probabilities = statistics(state, ordered_operators)
            assert len(collapsed) == 3
            np.testing.assert_allclose(probabilities, ordered_probabilities, rtol=1e-06, atol=1e-07)
            average = np.zeros((4, 4), dtype=complex)
            for result, p, j in zip(collapsed, probabilities, order):
                assert result.isket == is_ket
                assert result.dims == state.dims
                data = result.full()
                actual = data @ data.conj().T if is_ket else data
                np.testing.assert_allclose(actual, expected_states[j], rtol=1e-06, atol=1e-07)
                np.testing.assert_allclose(np.trace(actual), 1, rtol=1e-06, atol=1e-07)
                for pauli in paulis:
                    np.testing.assert_allclose(np.trace(pauli @ actual), np.trace(pauli @ expected_states[j]), rtol=1e-06, atol=1e-07)
                average += p * actual
            np.testing.assert_allclose(average, sum(branches), rtol=1e-06, atol=1e-07)
        for selected in range(3):
            calls = []

            def choose(count, p):
                assert count == 3
                np.testing.assert_allclose(p, ordered_probabilities, rtol=1e-06, atol=1e-07)
                calls.append(count)
                return selected
            monkeypatch.setattr(np.random, 'choice', choose)
            for sampler in (measure_povm, measure):
                index, result = sampler(state, ordered_operators)
                assert index == selected
                assert result.isket == is_ket
                data = result.full()
                actual = data @ data.conj().T if is_ket else data
                expected = expected_states[order[selected]]
                np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
                for pauli in paulis:
                    np.testing.assert_allclose(np.trace(pauli @ actual), np.trace(pauli @ expected), rtol=1e-06, atol=1e-07)
            assert calls == [3, 3]
    rotation = unitaries[4]
    rotated_data = rotation @ vector if is_ket else rotation @ density @ rotation.conj().T
    rotated_state = Qobj(rotated_data, dims=state.dims)
    rotated_operators = [Qobj(rotation @ k @ rotation.conj().T, dims=operators[0].dims) for k in matrices]
    collapsed, probabilities = measurement_statistics_povm(rotated_state, rotated_operators)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    for result, expected in zip(collapsed, expected_states):
        assert result.isket == is_ket
        data = result.full()
        actual = data @ data.conj().T if is_ket else data
        target = rotation @ expected @ rotation.conj().T
        np.testing.assert_allclose(actual, target, rtol=1e-06, atol=1e-07)
        for pauli in paulis:
            np.testing.assert_allclose(np.trace(pauli @ actual), np.trace(pauli @ target), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(state.full(), original_state, rtol=1e-06, atol=1e-07)
    for operator, matrix in zip(operators, matrices):
        np.testing.assert_allclose(operator.full(), matrix, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('state_kind', ['plus', 'plus_i', 'mixed_dm'])
def test_qsc_noobs_r2_complex_measurement_kets_equal_projectors_s3_2(monkeypatch, state_kind):
    theta, phase = (0.37, 0.73)
    c, s = (np.cos(theta), np.sin(theta))
    columns = np.array([[c, -s * np.exp(-1j * phase)], [s * np.exp(1j * phase), c]])
    projectors = [np.outer(columns[:, j], columns[:, j].conj()) for j in range(2)]
    if state_kind == 'mixed_dm':
        density = np.array([[0.37, 0.16 + 0.21j], [0.16 - 0.21j, 0.63]])
        state = Qobj(density)
    else:
        vector = np.array([1, 1j if state_kind == 'plus_i' else 1]) / np.sqrt(2)
        density = np.outer(vector, vector.conj())
        state = Qobj(vector)
    branches = [p @ density @ p for p in projectors]
    probabilities_ref = np.real([np.trace(branch) for branch in branches])
    states_ref = [branch / p for branch, p in zip(branches, probabilities_ref)]
    y = np.array([[0, -1j], [1j, 0]])
    calls = []

    def choose(count, p):
        assert count == 2
        np.testing.assert_allclose(p, probabilities_ref, rtol=1e-06, atol=1e-07)
        calls.append(count)
        return 1
    monkeypatch.setattr(np.random, 'choice', choose)
    forms = ([Qobj(columns[:, j]) for j in range(2)], [Qobj(p) for p in projectors])
    for operators in forms:
        for statistics in (measurement_statistics_povm, measurement_statistics):
            collapsed, probabilities = statistics(state, operators)
            assert len(collapsed) == 2
            np.testing.assert_allclose(probabilities, probabilities_ref, rtol=1e-06, atol=1e-07)
            for result, expected in zip(collapsed, states_ref):
                assert result.isket == state.isket
                data = result.full()
                actual = data @ data.conj().T if state.isket else data
                np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
                np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ expected), rtol=1e-06, atol=1e-07)
        for sampler in (measure_povm, measure):
            index, result = sampler(state, operators)
            assert index == 1
            assert result.isket == state.isket
            data = result.full()
            actual = data @ data.conj().T if state.isket else data
            np.testing.assert_allclose(actual, states_ref[1], rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ states_ref[1]), rtol=1e-06, atol=1e-07)
    assert calls == [2, 2, 2, 2]

@pytest.mark.parametrize('state_kind', ['ket', 'pure_dm', 'mixed_dm'])
@pytest.mark.parametrize('spectrum', [(-1.7, -0.2, 0.9, 2.6), (-1.7, 0.4, 0.4, 2.6), (-1.7, -1.7, 0.8, 0.8), (1.2, 1.2, 1.2, 1.2)])
def test_qsc_noobs_r2_spectral_projectors_and_luders_collapse_s3_3(monkeypatch, state_kind, spectrum):
    rng = np.random.default_rng(824)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    unitary = q * (np.diag(r) / np.abs(np.diag(r)))
    spectrum = np.array(spectrum)
    matrix = unitary @ np.diag(spectrum) @ unitary.conj().T
    observable = Qobj(matrix, dims=[[2, 2], [2, 2]])
    coefficients = np.array([0.2, 0.4, 0.5, 0.7]) * np.exp(1j * np.array([0.31, -0.73, 0.94, 1.21]))
    coefficients /= np.linalg.norm(coefficients)
    vector = unitary @ coefficients
    density = np.outer(vector, vector.conj())
    if state_kind == 'mixed_dm':
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        density = a @ a.conj().T
        density /= np.trace(density)
    is_ket = state_kind == 'ket'
    state = Qobj(vector, dims=[[2, 2], [1]]) if is_ket else Qobj(density, dims=observable.dims)
    values_ref = np.unique(spectrum)
    projectors_ref = []
    for value in values_ref:
        subspace = unitary[:, spectrum == value]
        projectors_ref.append(subspace @ subspace.conj().T)
    probabilities_ref = np.real([np.trace(p @ density) for p in projectors_ref])
    states_ref = [p @ density @ p / probability for p, probability in zip(projectors_ref, probabilities_ref)]
    y = np.kron(np.array([[0, -1j], [1j, 0]]), np.eye(2))
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, observable)
        assert len(projectors) == len(values_ref)
        np.testing.assert_allclose(values, values_ref, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(probabilities, probabilities_ref, rtol=1e-06, atol=1e-07)
        for value, projector, expected in zip(values, projectors, projectors_ref):
            assert projector.isoper
            assert projector.dims == observable.dims
            actual = projector.full()
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(actual @ actual, actual, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(actual.conj().T, actual, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(matrix @ actual, value * actual, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sum((p.full() for p in projectors)), np.eye(4), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sum(probabilities), 1, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.dot(values, probabilities), np.trace(matrix @ density), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.dot(np.square(values), probabilities), np.trace(matrix @ matrix @ density), rtol=1e-06, atol=1e-07)
    collapsed, probabilities = measurement_statistics_povm(state, projectors)
    np.testing.assert_allclose(probabilities, probabilities_ref, rtol=1e-06, atol=1e-07)
    for result, expected in zip(collapsed, states_ref):
        assert result.isket == is_ket
        data = result.full()
        actual = data @ data.conj().T if is_ket else data
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ expected), rtol=1e-06, atol=1e-07)
    for selected in range(len(values_ref)):
        calls = []

        def choose(count, p):
            assert count == len(values_ref)
            np.testing.assert_allclose(p, probabilities_ref, rtol=1e-06, atol=1e-07)
            calls.append(count)
            return selected
        monkeypatch.setattr(np.random, 'choice', choose)
        for sampler in (measure_observable, measure):
            value, result = sampler(state, observable)
            np.testing.assert_allclose(value, values_ref[selected], rtol=1e-06, atol=1e-07)
            assert result.isket == is_ket
            assert result.dims == state.dims
            data = result.full()
            actual = data @ data.conj().T if is_ket else data
            np.testing.assert_allclose(actual, states_ref[selected], rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(actual), 1, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ states_ref[selected]), rtol=1e-06, atol=1e-07)
        assert calls == [len(values_ref), len(values_ref)]

@pytest.mark.parametrize('state_kind', ['ket', 'dm'])
def test_qsc_noobs_r2_probability_cutoff_inclusive_default_and_override_s3_4(state_kind):
    probabilities_ref = np.array([1, 4, 8, 51]) / 64
    vector = np.sqrt(probabilities_ref) * np.exp(1j * np.array([0.37, 0, 0.73, -1.1]))
    density = np.outer(vector, vector.conj())
    state = Qobj(vector if state_kind == 'ket' else density)
    matrices = [np.diag(np.eye(4)[j]) for j in range(4)]
    operators = [Qobj(p) for p in matrices]
    eigenvalues = np.array([-2, -0.5, 1, 3])
    observable = Qobj(np.diag(eigenvalues))
    y = np.kron(np.array([[0, -1j], [1j, 0]]), np.eye(2))
    with CoreOptions(atol=1 / 16):
        for supplied_tol, cutoff in ((None, 1 / 16), (1 / 128, 1 / 128), (1 / 4, 1 / 4)):
            retained = probabilities_ref >= cutoff
            expected = np.where(retained, probabilities_ref, 0)
            for statistics in (measurement_statistics_povm, measurement_statistics):
                collapsed, probabilities = statistics(state, operators, tol=supplied_tol)
                assert len(collapsed) == 4
                np.testing.assert_allclose(probabilities, expected, rtol=1e-06, atol=1e-07)
                np.testing.assert_allclose(sum(probabilities), expected.sum(), rtol=1e-06, atol=1e-07)
                for j, result in enumerate(collapsed):
                    if not retained[j]:
                        assert result is None
                    else:
                        assert result.isket == state.isket
                        data = result.full()
                        actual = data @ data.conj().T if state.isket else data
                        np.testing.assert_allclose(actual, matrices[j], rtol=1e-06, atol=1e-07)
                        np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ matrices[j]), rtol=1e-06, atol=1e-07)
            for statistics in (measurement_statistics_observable, measurement_statistics):
                values, projectors, probabilities = statistics(state, observable, tol=supplied_tol)
                assert len(projectors) == int(retained.sum())
                np.testing.assert_allclose(values, eigenvalues[retained], rtol=1e-06, atol=1e-07)
                np.testing.assert_allclose(probabilities, probabilities_ref[retained], rtol=1e-06, atol=1e-07)
                for projector, j in zip(projectors, np.flatnonzero(retained)):
                    np.testing.assert_allclose(projector.full(), matrices[j], rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('state_kind', ['ket', 'dm'])
@pytest.mark.parametrize('gap_factor', [0.5, 1.0, 2.0])
def test_qsc_noobs_r2_eigenvalue_grouping_tolerance_boundary_s3_5(monkeypatch, state_kind, gap_factor):
    tol = 1 / 16
    eigenvalues = np.array([-1, 0.25, 0.25 + gap_factor * tol, 1.5])
    observable = Qobj(np.diag(eigenvalues))
    vector = np.sqrt([0.125, 0.25, 0.25, 0.375]) * np.exp(1j * np.array([0.37, -0.41, 0.73, -1.1]))
    density = np.outer(vector, vector.conj())
    state = Qobj(vector if state_kind == 'ket' else density)
    groups = [[0], [1, 2], [3]] if gap_factor < 1 else [[0], [1], [2], [3]]
    projectors_ref = [np.diag(np.isin(np.arange(4), group).astype(float)) for group in groups]
    values_ref = np.array([eigenvalues[group].mean() for group in groups])
    probabilities_ref = np.real([np.trace(p @ density) for p in projectors_ref])
    selected = 1
    expected_state = projectors_ref[selected] @ density @ projectors_ref[selected] / probabilities_ref[selected]
    yx = np.kron(np.array([[0, -1j], [1j, 0]]), np.array([[0, 1], [1, 0]]))
    calls = []

    def choose(count, p):
        assert count == len(groups)
        np.testing.assert_allclose(p, probabilities_ref, rtol=1e-06, atol=1e-07)
        calls.append(count)
        return selected
    monkeypatch.setattr(np.random, 'choice', choose)
    with CoreOptions(atol=tol / 8):
        for statistics in (measurement_statistics_observable, measurement_statistics):
            values, projectors, probabilities = statistics(state, observable, tol=tol)
            assert len(projectors) == len(groups)
            np.testing.assert_allclose(values, values_ref, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(probabilities, probabilities_ref, rtol=1e-06, atol=1e-07)
            for actual, expected in zip(projectors, projectors_ref):
                np.testing.assert_allclose(actual.full(), expected, rtol=1e-06, atol=1e-07)
        for sampler in (measure_observable, measure):
            value, result = sampler(state, observable, tol=tol)
            np.testing.assert_allclose(value, values_ref[selected], rtol=1e-06, atol=1e-07)
            assert result.isket == state.isket
            data = result.full()
            actual = data @ data.conj().T if state.isket else data
            np.testing.assert_allclose(actual, expected_state, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(yx @ actual), np.trace(yx @ expected_state), rtol=1e-06, atol=1e-07)
    assert calls == [len(groups), len(groups)]

@pytest.mark.parametrize('state_kind', ['ket', 'mixed_dm'])
def test_qsc_noobs_r2_unoccupied_eigenspaces_and_degenerate_coherence_s3_6(monkeypatch, state_kind):
    vector = np.array([0, 0.6, 0, 0.8 * np.exp(1j * np.pi / 3)])
    density = np.outer(vector, vector.conj())
    if state_kind == 'mixed_dm':
        density = np.zeros((4, 4), dtype=complex)
        density[np.ix_([1, 3], [1, 3])] = np.array([[0.36, 0.23 * np.exp(-0.73j)], [0.23 * np.exp(0.73j), 0.64]])
    state = Qobj(vector, dims=[[2, 2], [1]]) if state_kind == 'ket' else Qobj(density, dims=[[2, 2], [2, 2]])
    observable = Qobj(np.diag([-2, 0.5, 2, 0.5]), dims=[[2, 2], [2, 2]])
    matrices = [np.diag(diagonal) for diagonal in ([1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0])]
    operators = [Qobj(p, dims=observable.dims) for p in matrices]
    y = np.kron(np.array([[0, -1j], [1j, 0]]), np.eye(2))
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, observable)
        np.testing.assert_allclose(values, [0.5], rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(probabilities, [1], rtol=1e-06, atol=1e-07)
        assert len(projectors) == 1
        np.testing.assert_allclose(projectors[0].full(), matrices[1], rtol=1e-06, atol=1e-07)
    for statistics in (measurement_statistics_povm, measurement_statistics):
        collapsed, probabilities = statistics(state, operators)
        assert len(collapsed) == 3
        assert collapsed[0] is None
        assert collapsed[2] is None
        np.testing.assert_allclose(probabilities, [0, 1, 0], rtol=1e-06, atol=1e-07)
        assert collapsed[1].isket == state.isket
        data = collapsed[1].full()
        actual = data @ data.conj().T if state.isket else data
        np.testing.assert_allclose(actual, density, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ density), rtol=1e-06, atol=1e-07)
    for specification, samplers, expected_p, index, outcome in ((observable, (measure_observable, measure), [1], 0, 0.5), (operators, (measure_povm, measure), [0, 1, 0], 1, 1)):
        calls = []

        def choose(count, p):
            assert count == len(expected_p)
            np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)
            calls.append(count)
            return index
        monkeypatch.setattr(np.random, 'choice', choose)
        for sampler in samplers:
            value, result = sampler(state, specification)
            np.testing.assert_allclose(value, outcome, rtol=1e-06, atol=1e-07)
            assert result.isket == state.isket
            data = result.full()
            actual = data @ data.conj().T if state.isket else data
            np.testing.assert_allclose(actual, density, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ density), rtol=1e-06, atol=1e-07)
        assert calls == [len(expected_p), len(expected_p)]

@pytest.mark.parametrize('state_kind', ['ket', 'mixed_dm'])
def test_qsc_noobs_r2_zero_kraus_slot_and_complex_unitary_action_s3_7(monkeypatch, state_kind):
    rng = np.random.default_rng(917)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    unitary = q * (np.diag(r) / np.abs(np.diag(r)))
    vector = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    density = np.outer(vector, vector.conj())
    if state_kind == 'mixed_dm':
        density = 0.65 * density + 0.35 * np.diag([0.4, 0.6])
    state = Qobj(vector if state_kind == 'ket' else density)
    operators = [Qobj(np.zeros((2, 2))), Qobj(unitary)]
    expected = unitary @ density @ unitary.conj().T
    y = np.array([[0, -1j], [1j, 0]])
    calls = []

    def choose(count, p):
        assert count == 2
        np.testing.assert_allclose(p, [0, 1], rtol=1e-06, atol=1e-07)
        calls.append(count)
        return 1
    monkeypatch.setattr(np.random, 'choice', choose)
    for statistics in (measurement_statistics_povm, measurement_statistics):
        collapsed, probabilities = statistics(state, operators)
        assert len(collapsed) == 2
        assert collapsed[0] is None
        np.testing.assert_allclose(probabilities, [0, 1], rtol=1e-06, atol=1e-07)
        assert collapsed[1].isket == state.isket
        data = collapsed[1].full()
        actual = data @ data.conj().T if state.isket else data
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ expected), rtol=1e-06, atol=1e-07)
    for sampler in (measure_povm, measure):
        index, result = sampler(state, operators)
        assert index == 1
        assert result.isket == state.isket
        data = result.full()
        actual = data @ data.conj().T if state.isket else data
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ expected), rtol=1e-06, atol=1e-07)
    assert calls == [2, 2]

@pytest.mark.parametrize('function', [measurement_statistics_observable, measure_observable, measurement_statistics, measure])
def test_qsc_noobs_r2_observable_input_validation_s3_8(function):
    state = Qobj(np.array([0.6, 0.8 * np.exp(0.73j)]))
    observable = Qobj(np.array([[0.3, 0.2 - 0.4j], [0.2 + 0.4j, 1.7]]))
    if function in (measurement_statistics_observable, measure_observable):
        with pytest.raises(TypeError, match='op must be a Qobj'):
            function(state, observable.full())
    for invalid_operator in (basis(2, 0), basis(2, 0).dag()):
        with pytest.raises(ValueError, match='op must be all operators or all kets'):
            function(state, invalid_operator)
    with pytest.raises(TypeError, match='state must be a Qobj'):
        function(state.full(), observable)
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        function(state.dag(), observable)

@pytest.mark.parametrize('function', [measurement_statistics_povm, measure_povm, measurement_statistics, measure])
def test_qsc_noobs_r2_povm_input_validation_and_effect_completeness_s3_9(function):
    state = Qobj(np.array([0.6, 0.8 * np.exp(0.73j)]))
    operators = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError, match='state must be a Qobj'):
        function(state.full(), operators)
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        function(state.dag(), operators)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        function(state, [operators[0], state])
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        function(state, [0.25 * qeye(2), 0.75 * qeye(2)])
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        function(state, [basis(2, 0), state])

@pytest.mark.parametrize('state_kind', ['ket', 'dm'])
@pytest.mark.parametrize('dimension', [2, 4])
def test_qsc_noobs_r2_tensor_dimension_validation_s3_10(state_kind, dimension):
    vector = np.arange(1, dimension + 1) * np.exp(0.37j * np.arange(dimension))
    vector /= np.linalg.norm(vector)
    state = Qobj(vector if state_kind == 'ket' else np.outer(vector, vector.conj()))
    observable = qeye([2, 2])
    message = 'op and state dims should be compatible when state is a ket' if state_kind == 'ket' else 'op and state dims should match when state is a density matrix'
    calls = ((measurement_statistics_observable, observable), (measure_observable, observable), (measurement_statistics, observable), (measure, observable), (measurement_statistics_povm, [observable]), (measure_povm, [observable]), (measurement_statistics, [observable]), (measure, [observable]))
    for function, specification in calls:
        with pytest.raises(ValueError, match=message):
            function(state, specification)

def test_qsc_noobs_r2_nonhermitian_density_with_complex_probabilities_rejected_s3_11():
    density = Qobj(np.array([[0.4 + 0.125j, 0.11 + 0.19j], [0.08 - 0.04j, 0.6 - 0.125j]]))
    observable = Qobj(np.diag([-1.0, 2.0]))
    operators = [basis(2, 0).proj(), basis(2, 1).proj()]
    calls = ((measurement_statistics_observable, observable), (measure_observable, observable), (measurement_statistics, observable), (measure, observable), (measurement_statistics_povm, operators), (measure_povm, operators), (measurement_statistics, operators), (measure, operators))
    for function, specification in calls:
        with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
            function(density, specification, tol=1e-09)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import CoreOptions, Qobj, basis, qeye, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('container', [list, tuple], ids=['list', 'tuple'])
def test_qsc_noobs_r2_close_complex_nonhermitian_instrument_s4_1(statistics, as_density, container):
    unitaries = []
    for angle, phase in [(0.37, -0.43), (0.61, 0.29), (0.83, 1.07)]:
        c, s = (np.cos(angle), np.sin(angle))
        unitaries.append(np.array([[c, -np.exp(-1j * phase) * s], [np.exp(1j * phase) * s, c]]))
    w, u0, u1 = unitaries
    weights = np.array([3 / 17, 11 / 16])
    matrices = [np.exp(1j * np.pi / 7) * (u0 @ np.diag(np.sqrt(weights)) @ w.conj().T), np.exp(-1j * np.pi / 11) * (u1 @ np.diag(np.sqrt(1 - weights)) @ w.conj().T)]
    np.testing.assert_allclose(sum((k.conj().T @ k for k in matrices)), np.eye(2), rtol=1e-12, atol=1e-12)
    psi = np.array([np.sqrt(2 / 7), np.exp(1j * np.pi / 5) * np.sqrt(5 / 7)])
    rho = np.array([[0.63, 0.18 + 0.22j], [0.18 - 0.22j, 0.37]]) if as_density else np.outer(psi, psi.conj())
    state = Qobj(rho if as_density else psi)
    y = np.array([[0, -1j], [1j, 0]])
    unnormalized = [k @ rho @ k.conj().T for k in matrices]
    expected_probabilities = np.array([np.trace(r).real for r in unnormalized])
    for phases in [np.ones(2, dtype=complex), np.exp(1j * np.array([np.pi / 13, -2 * np.pi / 9]))]:
        ops = container((Qobj(phase * k) for phase, k in zip(phases, matrices)))
        collapsed, probabilities = statistics(state, ops, tol=1e-12)
        assert len(collapsed) == 2
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.sum(probabilities), 1, atol=1e-12)
        reconstructed = np.zeros((2, 2), dtype=complex)
        for i, post in enumerate(collapsed):
            expected_post = unnormalized[i] / expected_probabilities[i]
            assert post.dims == state.dims
            if as_density:
                assert post.isoper
                actual_post = post.full()
                np.testing.assert_allclose(actual_post, expected_post, rtol=1e-11, atol=1e-12)
            else:
                assert post.isket
                vector = post.full().ravel()
                reference = matrices[i] @ psi
                reference /= np.linalg.norm(reference)
                actual_post = np.outer(vector, vector.conj())
                np.testing.assert_allclose(actual_post, np.outer(reference, reference.conj()), rtol=1e-06, atol=1e-07)
                np.testing.assert_allclose(np.vdot(vector, vector), 1, atol=1e-12)
            np.testing.assert_allclose(np.trace(actual_post), 1, atol=1e-12)
            np.testing.assert_allclose(np.trace(actual_post @ y), np.trace(expected_post @ y), rtol=1e-10, atol=1e-12)
            reconstructed += probabilities[i] * actual_post
        np.testing.assert_allclose(reconstructed, sum(unnormalized), rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('sampler', [measure_povm, measure])
@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
def test_qsc_noobs_r2_close_sample_complex_measure_prepare_s4_2(sampler, as_density, monkeypatch):
    c, s = (np.cos(0.41), np.sin(0.41))
    phase = np.exp(1j * np.pi / 8)
    input_basis = np.array([[c, -phase.conjugate() * s], [phase * s, c]])
    outputs = [np.array([np.sqrt(1 / 3), np.exp(2j * np.pi / 7) * np.sqrt(2 / 3)]), np.array([np.sqrt(3 / 5), np.exp(-1j * np.pi / 4) * np.sqrt(2 / 5)])]
    matrices = [np.exp(1j * np.pi / 11) * np.outer(outputs[0], input_basis[:, 0].conj()), np.exp(-1j * np.pi / 6) * np.outer(outputs[1], input_basis[:, 1].conj())]
    psi = np.array([np.sqrt(0.43), np.exp(0.73j) * np.sqrt(0.57)])
    rho = np.array([[0.62, 0.11 + 0.21j], [0.11 - 0.21j, 0.38]]) if as_density else np.outer(psi, psi.conj())
    state = Qobj(rho if as_density else psi)
    expected_probabilities = np.array([np.vdot(input_basis[:, i], rho @ input_basis[:, i]).real for i in range(2)])
    y = np.array([[0, -1j], [1j, 0]])
    selections = (1, 0)
    draws = []

    def choose(count, p):
        assert count == 2
        np.testing.assert_allclose(p, expected_probabilities, rtol=1e-12, atol=1e-12)
        selection = selections[len(draws)]
        draws.append(selection)
        return selection
    monkeypatch.setattr(np.random, 'choice', choose)
    for selected in selections:
        index, post = sampler(state, tuple((Qobj(k) for k in matrices)), tol=1e-11)
        assert index == selected
        assert post.dims == state.dims
        expected_post = np.outer(outputs[selected], outputs[selected].conj())
        if as_density:
            assert post.isoper
            actual_post = post.full()
            np.testing.assert_allclose(actual_post, expected_post, rtol=1e-11, atol=1e-12)
        else:
            assert post.isket
            vector = post.full().ravel()
            actual_post = np.outer(vector, vector.conj())
            np.testing.assert_allclose(actual_post, expected_post, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.vdot(vector, vector), 1, atol=1e-12)
        np.testing.assert_allclose(np.trace(actual_post @ y), np.vdot(outputs[selected], y @ outputs[selected]), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.trace(actual_post), 1, atol=1e-12)
    assert draws == list(selections)

@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
def test_qsc_noobs_r2_close_complex_ket_povm_conversion_s4_3(statistics, as_density):
    c, s = (np.sqrt(3 / 10), np.sqrt(7 / 10))
    phase = np.exp(3j * np.pi / 10)
    columns = np.array([[c, -phase.conjugate() * s], [phase * s, c]])
    coefficients = np.array([np.sqrt(0.41), np.exp(-1j * np.pi / 9) * np.sqrt(0.59)])
    psi = columns @ coefficients
    if as_density:
        coordinate_density = np.array([[0.31, 0.14 + 0.17j], [0.14 - 0.17j, 0.69]])
        rho = columns @ coordinate_density @ columns.conj().T
        expected_probabilities = np.array([0.31, 0.69])
    else:
        rho = np.outer(psi, psi.conj())
        expected_probabilities = np.array([0.41, 0.59])
    state = Qobj(rho if as_density else psi)
    ops = (Qobj(np.exp(1j * np.pi / 13) * columns[:, 0]), Qobj(np.exp(-2j * np.pi / 9) * columns[:, 1]))
    collapsed, probabilities = statistics(state, ops, tol=1e-12)
    assert len(collapsed) == 2
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
    y = np.array([[0, -1j], [1j, 0]])
    nonselective = np.zeros((2, 2), dtype=complex)
    for i, post in enumerate(collapsed):
        reference = columns[:, i]
        expected_post = np.outer(reference, reference.conj())
        assert post.dims == state.dims
        if as_density:
            assert post.isoper
            actual_post = post.full()
            np.testing.assert_allclose(actual_post, expected_post, rtol=1e-11, atol=1e-12)
        else:
            assert post.isket
            vector = post.full().ravel()
            actual_post = np.outer(vector, vector.conj())
            np.testing.assert_allclose(actual_post, expected_post, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.vdot(vector, vector), 1, atol=1e-12)
        np.testing.assert_allclose(np.trace(actual_post @ y), np.vdot(reference, y @ reference), rtol=1e-10, atol=1e-12)
        nonselective += probabilities[i] * actual_post
    np.testing.assert_allclose(nonselective, columns @ np.diag(expected_probabilities) @ columns.conj().T, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('statistics,sampler', [(measurement_statistics_observable, measure_observable), (measurement_statistics, measure)], ids=['observable', 'dispatch'])
@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
def test_qsc_noobs_r2_close_degenerate_complex_luders_measurement_s4_4(statistics, sampler, as_density, monkeypatch):
    indices = np.arange(4)
    fourier = np.exp(2j * np.pi * np.outer(indices, indices) / 4) / 2
    columns = np.exp(1j * np.array([0.13, 0.47, -0.72, 1.09]))[:, None] * fourier
    eigenvalues = np.array([-7 / 4, -7 / 4, 3 / 5, 11 / 4])
    observable = columns @ np.diag(eigenvalues) @ columns.conj().T
    coefficients = np.sqrt([0.13, 0.27, 0.24, 0.36]) * np.exp(1j * np.array([0, np.pi / 7, -np.pi / 5, np.pi / 3]))
    psi = columns @ coefficients
    pure_density = np.outer(psi, psi.conj())
    rho = 0.73 * pure_density + 0.27 * np.eye(4) / 4 if as_density else pure_density
    operator_dims = [[2, 2], [2, 2]]
    state = Qobj(rho if as_density else psi, dims=operator_dims if as_density else [[2, 2], [1]])
    op = Qobj(observable, dims=operator_dims)
    groups = ((0, 1), (2,), (3,))
    expected_projectors = [columns[:, group] @ columns[:, group].conj().T for group in groups]
    expected_values = np.array([-7 / 4, 3 / 5, 11 / 4])
    expected_probabilities = np.array([np.trace(projector @ rho).real for projector in expected_projectors])
    values, projectors, probabilities = statistics(state, op, tol=1e-09)
    np.testing.assert_allclose(values, expected_values, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-11, atol=1e-12)
    assert len(projectors) == 3
    for value, projector, reference, group in zip(values, projectors, expected_projectors, groups):
        actual = projector.full()
        assert projector.dims == operator_dims
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(actual @ actual, actual, atol=1e-11)
        np.testing.assert_allclose(actual.conj().T, actual, atol=1e-11)
        np.testing.assert_allclose(np.trace(actual), len(group), atol=1e-11)
        assert np.linalg.norm(observable @ actual - value * actual) < 1e-10
    np.testing.assert_allclose(sum((projector.full() for projector in projectors)), np.eye(4), atol=1e-11)
    np.testing.assert_allclose(np.sum(probabilities), 1, atol=1e-12)
    np.testing.assert_allclose(np.dot(values, probabilities), np.trace(observable @ rho), atol=1e-11)
    np.testing.assert_allclose(np.dot(np.square(values), probabilities), np.trace(observable @ observable @ rho), atol=1e-11)
    selections = (2, 0, 1)
    draws = []

    def choose(count, p):
        assert count == 3
        np.testing.assert_allclose(p, expected_probabilities, rtol=1e-11, atol=1e-12)
        selection = selections[len(draws)]
        draws.append(selection)
        return selection
    monkeypatch.setattr(np.random, 'choice', choose)
    y = np.array([[0, -1j], [1j, 0]])
    paulis = (np.kron(y, np.eye(2)), np.kron(np.eye(2), y))
    nonselective = np.zeros((4, 4), dtype=complex)
    for selected in selections:
        value, post = sampler(state, op, tol=1e-09)
        np.testing.assert_allclose(value, expected_values[selected], atol=1e-11)
        projector = expected_projectors[selected]
        probability = expected_probabilities[selected]
        expected_post = projector @ rho @ projector / probability
        assert post.dims == state.dims
        if as_density:
            assert post.isoper
            actual_post = post.full()
            np.testing.assert_allclose(actual_post, expected_post, rtol=1e-10, atol=1e-11)
        else:
            assert post.isket
            vector = post.full().ravel()
            reference = projector @ psi / np.sqrt(probability)
            actual_post = np.outer(vector, vector.conj())
            np.testing.assert_allclose(actual_post, np.outer(reference, reference.conj()), rtol=1e-06, atol=1e-07)
            assert np.linalg.norm(observable @ vector - value * vector) < 1e-10
            np.testing.assert_allclose(np.vdot(vector, vector), 1, atol=1e-11)
        for pauli in paulis:
            np.testing.assert_allclose(np.trace(actual_post @ pauli), np.trace(expected_post @ pauli), rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(np.trace(actual_post), 1, atol=1e-11)
        assert np.linalg.norm(observable @ actual_post - value * actual_post) < 1e-10
        nonselective += probability * actual_post
    assert draws == list(selections)
    np.testing.assert_allclose(nonselective, sum((projector @ rho @ projector for projector in expected_projectors)), rtol=1e-10, atol=1e-11)

@pytest.mark.parametrize('statistics,sampler', [(measurement_statistics_observable, measure_observable), (measurement_statistics, measure)], ids=['observable', 'dispatch'])
@pytest.mark.parametrize('as_density', [False, True], ids=['ket', 'density'])
def test_qsc_noobs_r2_close_tolerance_groups_mean_and_sampler_forwarding_s4_5(statistics, sampler, as_density, monkeypatch):
    indices = np.arange(3)
    fourier = np.exp(2j * np.pi * np.outer(indices, indices) / 3) / np.sqrt(3)
    columns = np.exp(1j * np.array([0.17, -0.38, 0.91]))[:, None] * fourier
    eigenvalues = np.array([-3 / 8, -3 / 8 + 4e-05, 13 / 8])
    observable = columns @ np.diag(eigenvalues) @ columns.conj().T
    coefficients = np.sqrt([0.4, 0.35, 0.25]) * np.exp(1j * np.array([0.21, -0.62, 1.13]))
    psi = columns @ coefficients
    pure_density = np.outer(psi, psi.conj())
    rho = 0.8 * pure_density + 0.2 * np.eye(3) / 3 if as_density else pure_density
    state, op = (Qobj(rho if as_density else psi), Qobj(observable))
    y01 = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])
    draws = []
    with CoreOptions(atol=0.0001):
        for requested_tol, groups in [(None, ((0, 1), (2,))), (1e-07, ((0,), (1,), (2,))), (0.0001, ((0, 1), (2,)))]:
            references = [columns[:, group] @ columns[:, group].conj().T for group in groups]
            expected_values = [np.mean(eigenvalues[list(group)]) for group in groups]
            expected_probabilities = np.array([np.trace(projector @ rho).real for projector in references])
            values, projectors, probabilities = statistics(state, op, tol=requested_tol)
            assert len(projectors) == len(groups)
            np.testing.assert_allclose(values, expected_values, atol=1e-11)
