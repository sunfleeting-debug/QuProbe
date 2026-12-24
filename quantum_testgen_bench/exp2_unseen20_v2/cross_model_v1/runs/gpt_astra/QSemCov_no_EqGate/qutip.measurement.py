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
from qutip import CoreOptions, Qobj, basis, qeye, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm
_RTOL = 1e-06
_ATOL = 1e-07
_OBSERVABLE_APIS = (measurement_statistics_observable, measure_observable, measurement_statistics, measure)
_POVM_APIS = (measurement_statistics_povm, measure_povm, measurement_statistics, measure)
_ALL_API_PATHS = [(api, False) for api in _OBSERVABLE_APIS] + [(api, True) for api in _POVM_APIS]

def _qsc_r1_qobj(values):
    values = np.asarray(values, dtype=complex)
    d = values.shape[0]
    left = [2, 2] if d == 4 else [d]
    right = [1] if values.ndim == 1 else left.copy()
    return Qobj(values, dims=[left, right])

def _qsc_r1_unitary(rng, d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _qsc_r1_inputs(kind, d=4):
    rng = np.random.default_rng(42)
    unitary = _qsc_r1_unitary(rng, d)
    psi = np.arange(1, d + 1, dtype=float)
    psi = psi * np.exp(0.37j * np.arange(d) ** 2)
    psi /= np.linalg.norm(psi)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    mixed = a @ a.conj().T
    mixed /= np.trace(mixed)
    z = rng.normal(size=(3 * d, d)) + 1j * rng.normal(size=(3 * d, d))
    isometry, _ = np.linalg.qr(z, mode='reduced')
    operators = [isometry[i * d:(i + 1) * d, :] for i in range(3)]
    operators.insert(1, np.zeros((d, d), dtype=complex))
    if kind == 'ket':
        state = _qsc_r1_qobj(psi)
        density = np.outer(psi, psi.conj())
    else:
        state = _qsc_r1_qobj(mixed)
        density = mixed
    return (state, density, unitary, operators)

def _qsc_r1_assert_state(actual, expected_density, kind):
    if kind == 'ket':
        assert actual.isket
        vector = actual.full().ravel()
        actual_density = np.outer(vector, vector.conj())
    else:
        assert actual.isoper
        actual_density = actual.full()
    np.testing.assert_allclose(actual_density, expected_density, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(np.trace(actual_density), 1.0, rtol=_RTOL, atol=_ATOL)
    if kind == 'ket':
        y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        d = len(vector)
        if d == 2:
            observables = [y]
        elif d == 4:
            observables = [np.kron(y, np.eye(2)), np.kron(np.eye(2), y)]
        else:
            embedded_y = np.zeros((d, d), dtype=complex)
            embedded_y[:2, :2] = y
            observables = [embedded_y]
        for observable in observables:
            np.testing.assert_allclose(np.vdot(vector, observable @ vector), np.trace(observable @ expected_density), rtol=_RTOL, atol=_ATOL)

def _qsc_r1_kraus_oracle(density, operators):
    branches = [operator @ density @ operator.conj().T for operator in operators]
    probabilities = np.array([np.trace(branch).real for branch in branches])
    return (branches, probabilities)

def _qsc_r1_assert_povm_statistics(result, density, operators, kind):
    states, probabilities = result
    branches, expected_probabilities = _qsc_r1_kraus_oracle(density, operators)
    assert len(states) == len(operators)
    assert len(probabilities) == len(operators)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=_RTOL, atol=_ATOL)
    for actual, branch, probability in zip(states, branches, expected_probabilities):
        if probability == 0:
            assert actual is None
        else:
            assert actual is not None
            _qsc_r1_assert_state(actual, branch / probability, kind)

def _qsc_r1_observable_case(kind, degenerate):
    state, density, unitary, _ = _qsc_r1_inputs(kind)
    if degenerate:
        spectrum = np.array([-1.7, -1.7, 0.8, 2.6])
        groups = ((0, 1), (2,), (3,))
    else:
        spectrum = np.array([-1.7, -0.2, 0.8, 2.6])
        groups = ((0,), (1,), (2,), (3,))
    matrix = unitary @ np.diag(spectrum) @ unitary.conj().T
    projectors = [unitary[:, group] @ unitary[:, group].conj().T for group in groups]
    values = np.array([spectrum[list(group)].mean() for group in groups])
    return (state, density, _qsc_r1_qobj(matrix), values, projectors)

@pytest.mark.parametrize('d', [2, 3, 4])
@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
def test_qsc_r1_complex_kraus_statistics_s1_1(statistics, kind, d):
    state, density, _, operators = _qsc_r1_inputs(kind, d)
    np.testing.assert_allclose(sum((operator.conj().T @ operator for operator in operators)), np.eye(d), rtol=_RTOL, atol=_ATOL)
    assert any((not np.allclose(operator, operator.conj().T) for operator in operators))
    assert any((not np.allclose(operator, operator.T) for operator in operators))
    assert not np.allclose(sum((operator @ operator.conj().T for operator in operators)), np.eye(d))
    result = statistics(state, [_qsc_r1_qobj(operator) for operator in operators])
    _qsc_r1_assert_povm_statistics(result, density, operators, kind)

@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
def test_qsc_r1_complex_ket_povm_conversion_s1_2(statistics, kind):
    state, density, unitary, _ = _qsc_r1_inputs(kind)
    measurement_kets = [_qsc_r1_qobj(unitary[:, i]) for i in range(4)]
    projectors = [np.outer(unitary[:, i], unitary[:, i].conj()) for i in range(4)]
    result = statistics(state, measurement_kets)
    _qsc_r1_assert_povm_statistics(result, density, projectors, kind)

@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('degenerate', [False, True])
@pytest.mark.parametrize('statistics', [measurement_statistics_observable, measurement_statistics])
def test_qsc_r1_complex_observable_projectors_s1_3(statistics, kind, degenerate):
    state, density, observable, expected_values, expected_projectors = _qsc_r1_observable_case(kind, degenerate)
    values, projectors, probabilities = statistics(state, observable)
    expected_probabilities = [np.trace(projector @ density).real for projector in expected_projectors]
    assert len(projectors) == len(expected_projectors)
    np.testing.assert_allclose(values, expected_values, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(sum((projector.full() for projector in projectors)), np.eye(4), rtol=_RTOL, atol=_ATOL)
    for value, actual, expected in zip(expected_values, projectors, expected_projectors):
        projector = actual.full()
        np.testing.assert_allclose(projector, expected, rtol=_RTOL, atol=_ATOL)
        np.testing.assert_allclose(projector @ projector, projector, rtol=_RTOL, atol=_ATOL)
        np.testing.assert_allclose(observable.full() @ projector, value * projector, rtol=_RTOL, atol=_ATOL)

@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('measurement', [measure_povm, measure])
def test_qsc_r1_povm_sampling_all_nonzero_outcomes_s1_4(monkeypatch, measurement, kind):
    state, density, _, operators = _qsc_r1_inputs(kind)
    qoperators = [_qsc_r1_qobj(operator) for operator in operators]
    branches, expected_probabilities = _qsc_r1_kraus_oracle(density, operators)
    assert expected_probabilities[1] == 0
    for selected in np.flatnonzero(expected_probabilities):
        calls = []

        def choose(size, p):
            calls.append(size)
            assert size == len(operators)
            np.testing.assert_allclose(p, expected_probabilities, rtol=_RTOL, atol=_ATOL)
            return int(selected)
        monkeypatch.setattr(np.random, 'choice', choose)
        index, collapsed = measurement(state, qoperators)
        assert calls == [len(operators)]
        assert index == selected
        _qsc_r1_assert_state(collapsed, branches[selected] / expected_probabilities[selected], kind)

@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('degenerate', [False, True])
@pytest.mark.parametrize('measurement', [measure_observable, measure])
def test_qsc_r1_observable_sampling_and_luders_collapse_s1_5(monkeypatch, measurement, kind, degenerate):
    state, density, observable, expected_values, projectors = _qsc_r1_observable_case(kind, degenerate)
    expected_probabilities = np.array([np.trace(projector @ density).real for projector in projectors])
    for selected, projector in enumerate(projectors):
        calls = []

        def choose(size, p):
            calls.append(size)
            assert size == len(projectors)
            np.testing.assert_allclose(p, expected_probabilities, rtol=_RTOL, atol=_ATOL)
            return selected
        monkeypatch.setattr(np.random, 'choice', choose)
        value, collapsed = measurement(state, observable)
        assert calls == [len(projectors)]
        np.testing.assert_allclose(value, expected_values[selected], rtol=_RTOL, atol=_ATOL)
        expected_density = projector @ density @ projector / expected_probabilities[selected]
        _qsc_r1_assert_state(collapsed, expected_density, kind)

@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('family', ['povm', 'observable'])
def test_qsc_r1_complex_basis_covariance_s1_6(kind, family):
    state, density, _, operators = _qsc_r1_inputs(kind)
    change = _qsc_r1_unitary(np.random.default_rng(117), 4)
    changed_density = change @ density @ change.conj().T
    changed_state = _qsc_r1_qobj(change @ state.full().ravel() if kind == 'ket' else changed_density)
    if family == 'povm':
        original_states, original_probabilities = measurement_statistics_povm(state, [_qsc_r1_qobj(op) for op in operators])
        changed_states, changed_probabilities = measurement_statistics_povm(changed_state, [_qsc_r1_qobj(change @ op @ change.conj().T) for op in operators])
        np.testing.assert_allclose(changed_probabilities, original_probabilities, rtol=_RTOL, atol=_ATOL)
        for original, changed in zip(original_states, changed_states):
            if original is None:
                assert changed is None
                continue
            if kind == 'ket':
                vector = original.full().ravel()
                original_density = np.outer(vector, vector.conj())
            else:
                original_density = original.full()
            _qsc_r1_assert_state(changed, change @ original_density @ change.conj().T, kind)
    else:
        _, _, observable, _, _ = _qsc_r1_observable_case(kind, degenerate=True)
        values, projectors, probabilities = measurement_statistics_observable(state, observable)
        changed_values, changed_projectors, changed_probabilities = measurement_statistics_observable(changed_state, _qsc_r1_qobj(change @ observable.full() @ change.conj().T))
        np.testing.assert_allclose(changed_values, values, rtol=_RTOL, atol=_ATOL)
        np.testing.assert_allclose(changed_probabilities, probabilities, rtol=_RTOL, atol=_ATOL)
        assert len(changed_projectors) == len(projectors)
        for original, changed in zip(projectors, changed_projectors):
            np.testing.assert_allclose(changed.full(), change @ original.full() @ change.conj().T, rtol=_RTOL, atol=_ATOL)

@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('measurement', [measure_povm, measure])
def test_qsc_r1_unitary_instrument_inverse_round_trip_s1_7(monkeypatch, measurement, kind):
    state, density, unitary, _ = _qsc_r1_inputs(kind)
    assert not np.allclose(unitary, unitary.conj().T)
    assert not np.allclose(unitary @ unitary, np.eye(4))
    calls = []

    def choose(size, p):
        calls.append(size)
        assert size == 1
        np.testing.assert_allclose(p, [1.0], rtol=_RTOL, atol=_ATOL)
        return 0
    monkeypatch.setattr(np.random, 'choice', choose)
    index, evolved = measurement(state, [_qsc_r1_qobj(unitary)])
    assert index == 0
    _qsc_r1_assert_state(evolved, unitary @ density @ unitary.conj().T, kind)
    index, recovered = measurement(evolved, [_qsc_r1_qobj(unitary.conj().T)])
    assert index == 0
    assert calls == [1, 1]
    _qsc_r1_assert_state(recovered, density, kind)

@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('statistics,is_povm', [(measurement_statistics_povm, True), (measurement_statistics, True), (measurement_statistics_observable, False), (measurement_statistics, False)])
def test_qsc_r1_probability_tolerance_boundary_and_default_s1_8(statistics, is_povm, kind):
    psi = np.array([0.5, 0.5j, np.sqrt(0.5), 0], dtype=complex)
    density = np.outer(psi, psi.conj())
    state = _qsc_r1_qobj(psi if kind == 'ket' else density)
    values = np.array([-3.0, -1.0, 1.0, 3.0])
    projectors = [np.diag(np.eye(4)[i]).astype(complex) for i in range(4)]
    measurement = [_qsc_r1_qobj(projector) for projector in projectors] if is_povm else _qsc_r1_qobj(np.diag(values))
    expected_probabilities = np.diag(density).real
    cases = [(1e-12, 0.25, [0, 1, 2]), (1e-12, np.nextafter(0.25, np.inf), [2]), (0.3, None, [2]), (0.3, 0.25, [0, 1, 2])]
    for core_atol, explicit_tol, kept in cases:
        with CoreOptions(atol=core_atol):
            if explicit_tol is None:
                result = statistics(state, measurement)
            else:
                result = statistics(state, measurement, tol=explicit_tol)
        if is_povm:
            collapsed, probabilities = result
            expected = np.zeros(4)
            expected[kept] = expected_probabilities[kept]
            assert len(collapsed) == 4
            np.testing.assert_allclose(probabilities, expected, rtol=_RTOL, atol=_ATOL)
            for i in range(4):
                if i not in kept:
                    assert collapsed[i] is None
                else:
                    _qsc_r1_assert_state(collapsed[i], projectors[i] @ density @ projectors[i] / expected_probabilities[i], kind)
        else:
            actual_values, actual_projectors, probabilities = result
            np.testing.assert_allclose(actual_values, values[kept], rtol=_RTOL, atol=_ATOL)
            np.testing.assert_allclose(probabilities, expected_probabilities[kept], rtol=_RTOL, atol=_ATOL)
            assert len(actual_projectors) == len(kept)
            for actual, i in zip(actual_projectors, kept):
                np.testing.assert_allclose(actual.full(), projectors[i], rtol=_RTOL, atol=_ATOL)

@pytest.mark.parametrize('kind', ['ket', 'dm'])
@pytest.mark.parametrize('gap', [0.0625, 0.125])
@pytest.mark.parametrize('statistics', [measurement_statistics_observable, measurement_statistics])
def test_qsc_r1_eigenvalue_grouping_tolerance_boundary_s1_9(statistics, gap, kind):
    spectrum = np.array([-0.5, -0.5 + gap, 1.0, 2.0])
    psi = np.array([0.5, 0.5j, -0.5, -0.5j], dtype=complex)
    density = np.outer(psi, psi.conj())
    state = _qsc_r1_qobj(psi if kind == 'ket' else density)
    groups = ((0, 1), (2,), (3,)) if gap < 0.125 else ((0,), (1,), (2,), (3,))
    values, projectors, probabilities = statistics(state, _qsc_r1_qobj(np.diag(spectrum)), tol=0.125)
    expected_values = [spectrum[list(group)].mean() for group in groups]
    expected_projectors = [np.diag(np.isin(np.arange(4), group).astype(float)) for group in groups]
    expected_probabilities = [np.trace(projector @ density).real for projector in expected_projectors]
    np.testing.assert_allclose(values, expected_values, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=_RTOL, atol=_ATOL)
    assert len(projectors) == len(expected_projectors)
    for actual, expected in zip(projectors, expected_projectors):
        np.testing.assert_allclose(actual.full(), expected, rtol=_RTOL, atol=_ATOL)

@pytest.mark.parametrize('api,is_povm', _ALL_API_PATHS)
@pytest.mark.parametrize('invalid', ['state_type', 'bra', 'ket_dims', 'density_dims'])
def test_qsc_r1_state_validation_contracts_s1_10(api, is_povm, invalid):
    if invalid == 'state_type':
        state = np.array([1.0, 0.0], dtype=complex)
        operator = qeye(2)
        error = TypeError
        message = 'state must be a Qobj'
    elif invalid == 'bra':
        state = basis(2, 0).dag()
        operator = qeye(2)
        error = ValueError
        message = 'state must be a ket or a density matrix'
    elif invalid == 'ket_dims':
        state = tensor(basis(2, 0), basis(2, 1))
        operator = qeye(4)
        error = ValueError
        message = 'op and state dims should be compatible'
    else:
        state = tensor(basis(2, 0), basis(2, 1)).proj()
        operator = qeye(4)
        error = ValueError
        message = 'op and state dims should match'
    measurement = [operator] if is_povm else operator
    with pytest.raises(error, match=message):
        api(state, measurement)

@pytest.mark.parametrize('api', [measurement_statistics_observable, measure_observable])
def test_qsc_r1_observable_operator_validation_s1_11(api):
    state = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        api(state, np.eye(2))
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        api(state, basis(2, 0))

@pytest.mark.parametrize('api', _POVM_APIS)
def test_qsc_r1_reject_mixed_operator_and_ket_povm_s1_12(api):
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        api(basis(2, 0), [qeye(2), basis(2, 1)])

@pytest.mark.parametrize('api', _POVM_APIS)
@pytest.mark.parametrize('failure', ['operator_sum', 'reverse_product'])
def test_qsc_r1_povm_completeness_uses_adjoint_product_s1_13(api, failure):
    state = _qsc_r1_qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]))
    if failure == 'operator_sum':
        operators = [0.3 * np.eye(2), 0.7 * np.eye(2)]
        np.testing.assert_allclose(sum(operators), np.eye(2))
    else:
        gamma = 0.37
        k0 = np.diag([1.0, np.sqrt(1.0 - gamma)])
        k1 = np.array([[0, np.sqrt(gamma) * np.exp(0.73j)], [0, 0]], dtype=complex)
        operators = [k0.conj().T, k1.conj().T]
        np.testing.assert_allclose(sum((op @ op.conj().T for op in operators)), np.eye(2), rtol=_RTOL, atol=_ATOL)
    assert not np.allclose(sum((op.conj().T @ op for op in operators)), np.eye(2))
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        api(state, [_qsc_r1_qobj(op) for op in operators])

@pytest.mark.parametrize('api,is_povm', _ALL_API_PATHS)
def test_qsc_r1_reject_nonhermitian_density_probability_s1_14(api, is_povm):
    density = _qsc_r1_qobj(np.array([[0.6 + 0.2j, 0.12 + 0.08j], [0.12 - 0.08j, 0.4 - 0.2j]], dtype=complex))
    measurement = [basis(2, 0).proj(), basis(2, 1).proj()] if is_povm else _qsc_r1_qobj(np.diag([-1.0, 1.0]))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        api(density, measurement, tol=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import CoreOptions, Qobj, basis, qeye, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
def test_qsc_r2_general_complex_povm_numpy_oracle_and_covariance_s2_1(mixed, storage):
    rng = np.random.default_rng(42061)
    psi = np.array([0.5, 0.3 * np.exp(0.37j), 0.7 * np.exp(-0.91j), 0.4 * np.exp(1.12j)])
    psi /= np.linalg.norm(psi)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    if not mixed:
        rho = np.outer(psi, psi.conj())
    raw = rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4))
    effect_sum = sum((k.conj().T @ k for k in raw))
    eigenvalues, eigenvectors = np.linalg.eigh(effect_sum)
    inverse_root = eigenvectors * eigenvalues ** (-0.5) @ eigenvectors.conj().T
    kraus = [k @ inverse_root for k in raw]
    np.testing.assert_allclose(sum((k.conj().T @ k for k in kraus)), np.eye(4), atol=1e-12)
    effects = [k.conj().T @ k for k in kraus]
    assert np.linalg.norm(effects[0] @ effects[1] - effects[1] @ effects[0]) > 0.0001
    assert np.linalg.norm(sum((k @ k.conj().T for k in kraus)) - np.eye(4)) > 0.001
    unconditional = sum((k @ rho @ k.conj().T for k in kraus))
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    unitary = q * (np.diag(r) / np.abs(np.diag(r)))
    y = np.array([[0, -1j], [1j, 0]])
    probes = [np.kron(y, np.eye(2)), np.kron(np.eye(2), y)]
    operator_dims = [[2, 2], [2, 2]]
    state_dims = operator_dims if mixed else [[2, 2], [1, 1]]
    for frame in (np.eye(4), unitary):
        frame_rho = frame @ rho @ frame.conj().T
        frame_psi = frame @ psi
        frame_kraus = [frame @ k @ frame.conj().T for k in kraus]
        state = Qobj(frame_rho if mixed else frame_psi[:, None], dims=state_dims).to(storage)
        ops = [Qobj(k, dims=operator_dims).to(storage) for k in frame_kraus]
        branches = [k @ frame_rho @ k.conj().T for k in frame_kraus]
        expected_probabilities = np.array([np.trace(b).real for b in branches])
        for entry_point in (measurement_statistics_povm, measurement_statistics):
            with CoreOptions(auto_real_casting=False):
                collapsed, probabilities = entry_point(state, ops)
            assert len(collapsed) == len(probabilities) == 3
            assert np.isrealobj(probabilities)
            np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
            actual_unconditional = np.zeros((4, 4), dtype=complex)
            for output, probability, branch, expected_p in zip(collapsed, probabilities, branches, expected_probabilities):
                assert output.isoper if mixed else output.isket
                assert output.dims == state.dims
                actual = output.full() if mixed else output.proj().full()
                expected = branch / expected_p
                np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
                np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
                np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
                assert np.linalg.eigvalsh(actual).min() >= -1e-12
                for probe in probes:
                    np.testing.assert_allclose(np.trace(probe @ actual), np.trace(probe @ expected), rtol=1e-06, atol=1e-07)
                actual_unconditional += probability * actual
            np.testing.assert_allclose(actual_unconditional, frame @ unconditional @ frame.conj().T, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r2_complex_ket_basis_povm_and_observable_agree_s2_2(mixed):
    rng = np.random.default_rng(124)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    q, r = np.linalg.qr(z)
    u = q * (np.diag(r) / np.abs(np.diag(r)))
    psi = np.array([0.27, 0.53 * np.exp(0.73j), 0.8 * np.exp(-0.31j)])
    psi /= np.linalg.norm(psi)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    if not mixed:
        rho = np.outer(psi, psi.conj())
    state = Qobj(rho if mixed else psi[:, None])
    spectrum = np.array([-1.7, 0.25, 2.8])
    matrix = u * spectrum @ u.conj().T
    observable = Qobj(matrix)
    expected_projectors = [np.outer(u[:, i], u[:, i].conj()) for i in range(3)]
    expected_probabilities = [np.trace(p @ rho).real for p in expected_projectors]
    kets = [Qobj(u[:, i, None]) for i in range(3)]
    projectors = [Qobj(p) for p in expected_projectors]
    embedded_y = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])
    for entry_point in (measurement_statistics_observable, measurement_statistics):
        with CoreOptions(auto_real_casting=False):
            values, returned_projectors, probabilities = entry_point(state, observable)
        assert len(values) == len(returned_projectors) == len(probabilities) == 3
        assert np.isrealobj(probabilities)
        np.testing.assert_allclose(values, spectrum, atol=1e-12)
        np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-12)
        for value, projector, expected in zip(values, returned_projectors, expected_projectors):
            actual = projector.full()
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(matrix @ actual, value * actual, atol=1e-12)
        np.testing.assert_allclose(sum((p.full() for p in returned_projectors)), np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.dot(values, probabilities), np.trace(matrix @ rho).real, atol=1e-12)
        np.testing.assert_allclose(np.dot(np.square(values), probabilities), np.trace(matrix @ matrix @ rho).real, atol=1e-12)
    for ops in (kets, projectors):
        for entry_point in (measurement_statistics_povm, measurement_statistics):
            collapsed, probabilities = entry_point(state, ops)
            assert len(collapsed) == len(probabilities) == 3
            np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-12)
            for output, expected in zip(collapsed, expected_projectors):
                assert output.isoper if mixed else output.isket
                actual = output.full() if mixed else output.proj().full()
                np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
                np.testing.assert_allclose(np.trace(embedded_y @ actual), np.trace(embedded_y @ expected), atol=1e-12)

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r2_degenerate_observable_subspace_projectors_and_covariance_s2_3(mixed):
    rng = np.random.default_rng(812)
    unitaries = []
    for _ in range(2):
        z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        q, r = np.linalg.qr(z)
        unitaries.append(q * (np.diag(r) / np.abs(np.diag(r))))
    u, v = unitaries
    psi = np.array([0.2, 0.4 * np.exp(0.37j), 0.6 * np.exp(-0.73j), 0.7 * np.exp(1.19j)])
    psi /= np.linalg.norm(psi)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    if not mixed:
        rho = np.outer(psi, psi.conj())
    base_projectors = [u[:, :2] @ u[:, :2].conj().T, u[:, 2:] @ u[:, 2:].conj().T]
    values_reference = np.array([-1.3, 2.1])
    matrix = sum((value * p for value, p in zip(values_reference, base_projectors)))
    expected_probabilities = [np.trace(p @ rho).real for p in base_projectors]
    for frame in (np.eye(4), v):
        frame_matrix = frame @ matrix @ frame.conj().T
        frame_rho = frame @ rho @ frame.conj().T
        state = Qobj(frame_rho if mixed else (frame @ psi)[:, None], dims=[[2, 2], [2, 2]] if mixed else [[2, 2], [1, 1]])
        observable = Qobj(frame_matrix, dims=[[2, 2], [2, 2]])
        for entry_point in (measurement_statistics_observable, measurement_statistics):
            values, projectors, probabilities = entry_point(state, observable)
            assert len(values) == len(projectors) == len(probabilities) == 2
            np.testing.assert_allclose(values, values_reference, atol=1e-12)
            np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-12)
            np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
            actual_projectors = [p.full() for p in projectors]
            for value, actual, base in zip(values, actual_projectors, base_projectors):
                expected = frame @ base @ frame.conj().T
                np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
                np.testing.assert_allclose(actual @ actual, actual, atol=1e-12)
                np.testing.assert_allclose(np.trace(actual), 2.0, atol=1e-12)
                np.testing.assert_allclose(frame_matrix @ actual, value * actual, atol=1e-12)
            np.testing.assert_allclose(sum(actual_projectors), np.eye(4), atol=1e-12)
            np.testing.assert_allclose(actual_projectors[0] @ actual_projectors[1], np.zeros((4, 4)), atol=1e-12)
            np.testing.assert_allclose(sum((value * p for value, p in zip(values, actual_projectors))), frame_matrix, atol=1e-12)

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r2_observable_sampling_omits_zero_outcomes_and_preserves_degenerate_coherence_s2_4(mixed, monkeypatch):
    rng = np.random.default_rng(530)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    u = q * (np.diag(r) / np.abs(np.diag(r)))
    coordinates = np.array([0.6, 0.3 * np.exp(0.43j), 0, np.sqrt(0.55) * np.exp(-1.1j)])
    psi = u @ coordinates
    if mixed:
        a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        small_rho = a @ a.conj().T
        small_rho /= np.trace(small_rho)
        coordinate_rho = np.zeros((4, 4), dtype=complex)
        coordinate_rho[np.ix_([0, 1, 3], [0, 1, 3])] = small_rho
        rho = u @ coordinate_rho @ u.conj().T
    else:
        rho = np.outer(psi, psi.conj())
    matrix = u * np.array([-3.0, -3.0, 0.6, 2.4]) @ u.conj().T
    state = Qobj(rho if mixed else psi[:, None], dims=[[2, 2], [2, 2]] if mixed else [[2, 2], [1, 1]])
    observable = Qobj(matrix, dims=[[2, 2], [2, 2]])
    projectors = [u[:, :2] @ u[:, :2].conj().T, np.outer(u[:, 3], u[:, 3].conj())]
    probabilities = np.array([np.trace(p @ rho).real for p in projectors])
    expected_values = [-3.0, 2.4]
    probe = np.kron(np.array([[0, -1j], [1j, 0]]), np.eye(2))
    calls = []

    def choose(n, p):
        assert n == 2
        np.testing.assert_allclose(p, probabilities, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sum(p), 1.0, atol=1e-12)
        calls.append(index)
        return index
    monkeypatch.setattr(np.random, 'choice', choose)
    for index in range(2):
        expected = projectors[index] @ rho @ projectors[index] / probabilities[index]
        for entry_point in (measure_observable, measure):
            value, output = entry_point(state, observable, tol=1e-09)
            assert value == pytest.approx(expected_values[index], abs=1e-12)
            assert output.isoper if mixed else output.isket
            assert output.dims == state.dims
            actual = output.full() if mixed else output.proj().full()
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
            np.testing.assert_allclose(matrix @ actual, value * actual, atol=1e-12)
            np.testing.assert_allclose(np.trace(probe @ actual), np.trace(probe @ expected), atol=1e-12)
    assert calls == [0, 0, 1, 1]

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r2_povm_sampling_preserves_indices_and_general_instrument_action_s2_5(mixed, monkeypatch):
    rng = np.random.default_rng(691)
    raw = rng.normal(size=(3, 2, 2)) + 1j * rng.normal(size=(3, 2, 2))
    values, vectors = np.linalg.eigh(sum((k.conj().T @ k for k in raw)))
    inverse_root = vectors * values ** (-0.5) @ vectors.conj().T
    normalized = [k @ inverse_root for k in raw]
    kraus = [normalized[0], np.zeros((2, 2)), normalized[1], normalized[2]]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    if not mixed:
        rho = np.outer(psi, psi.conj())
    state = Qobj(rho if mixed else psi[:, None])
    ops = [Qobj(k) for k in kraus]
    branches = [k @ rho @ k.conj().T for k in kraus]
    probabilities = np.array([np.trace(branch).real for branch in branches])
    collapsed, returned_probabilities = measurement_statistics_povm(state, ops, tol=1e-10)
    assert len(collapsed) == len(returned_probabilities) == 4
    assert collapsed[1] is None
    assert returned_probabilities[1] == 0.0
    np.testing.assert_allclose(returned_probabilities, probabilities, atol=1e-12)
    y = np.array([[0, -1j], [1j, 0]])
    calls = []

    def choose(n, p):
        assert n == 4
        np.testing.assert_allclose(p, probabilities, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sum(p), 1.0, atol=1e-12)
        calls.append(index)
        return index
    monkeypatch.setattr(np.random, 'choice', choose)
    for index in (0, 2, 3):
        expected = branches[index] / probabilities[index]
        statistics_state = collapsed[index]
        statistics_rho = statistics_state.full() if mixed else statistics_state.proj().full()
        np.testing.assert_allclose(statistics_rho, expected, rtol=1e-06, atol=1e-07)
        for entry_point in (measure_povm, measure):
            returned_index, output = entry_point(state, ops, tol=1e-10)
            assert returned_index == index
            assert output.isoper if mixed else output.isket
            assert output.dims == state.dims
            actual = output.full() if mixed else output.proj().full()
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
            np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ expected), atol=1e-12)
    assert calls == [0, 0, 2, 2, 3, 3]

@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('entry_point', [measurement_statistics_povm, measurement_statistics])
def test_qsc_r2_povm_tolerance_is_inclusive_and_does_not_renormalize_s2_6(mixed, entry_point):
    psi = np.array([0.5 + 0.5j, 0.5 - 0.5j])
    rho = np.outer(psi, psi.conj())
    state = Qobj(rho if mixed else psi[:, None])
    weights = np.array([1 / 64, 1 / 16, 59 / 64])
    ops = [Qobj(np.sqrt(weight) * np.eye(2)) for weight in weights]
    truncated = np.array([0.0, 1 / 16, 59 / 64])
    y = np.array([[0, -1j], [1j, 0]])
    with CoreOptions(atol=1 / 16):
        for tol, expected_probabilities in ((None, truncated), (1 / 16, truncated), (1 / 256, weights)):
            collapsed, probabilities = entry_point(state, ops, tol=tol)
            assert len(collapsed) == len(probabilities) == 3
            np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-12)
            np.testing.assert_allclose(sum(probabilities), sum(expected_probabilities), atol=1e-12)
            for output, expected_p in zip(collapsed, expected_probabilities):
                if expected_p == 0:
                    assert output is None
                else:
                    assert output.isoper if mixed else output.isket
                    actual = output.full() if mixed else output.proj().full()
                    np.testing.assert_allclose(actual, rho, rtol=1e-06, atol=1e-07)
                    np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ rho), atol=1e-12)

@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('entry_point', [measurement_statistics_observable, measurement_statistics])
def test_qsc_r2_observable_tolerance_group_mean_gap_boundary_and_probability_filter_s2_7(mixed, entry_point):
    spectrum = np.array([0.0, 1 / 16, 3 / 16, 2.0])
    observable = Qobj(np.diag(spectrum))
    individual_projectors = [np.diag(row) for row in np.eye(4)]
    vectors = [np.array([0.25, 0.25j, 0.5, np.sqrt(5 / 8) * np.exp(0.37j)]), np.array([0.125, 0.125j, 0.25 + 0.25j, np.sqrt(27 / 32) * np.exp(0.73j)])]
    for case, psi in enumerate(vectors):
        pure_rho = np.outer(psi, psi.conj())
        rho = 0.75 * pure_rho + 0.25 * np.diag(np.diag(pure_rho)) if mixed else pure_rho
        state = Qobj(rho if mixed else psi[:, None])
        with CoreOptions(atol=1 / 8):
            for tol in (None, 1 / 8, 1 / 64):
                if tol == 1 / 64:
                    expected_values = spectrum
                    expected_projectors = individual_projectors
                    expected_probabilities = np.diag(rho).real
                elif case == 0:
                    expected_values = [1 / 32, 3 / 16, 2.0]
                    expected_projectors = [individual_projectors[0] + individual_projectors[1], individual_projectors[2], individual_projectors[3]]
                    expected_probabilities = [1 / 8, 1 / 4, 5 / 8]
                else:
                    expected_values = [3 / 16, 2.0]
                    expected_projectors = individual_projectors[2:]
                    expected_probabilities = [1 / 8, 27 / 32]
                values, projectors, probabilities = entry_point(state, observable, tol=tol)
                assert len(values) == len(projectors) == len(probabilities) == len(expected_values)
                np.testing.assert_allclose(values, expected_values, atol=1e-12)
                np.testing.assert_allclose(probabilities, expected_probabilities, atol=1e-12)
                np.testing.assert_allclose(sum(probabilities), sum(expected_probabilities), atol=1e-12)
                for projector, expected in zip(projectors, expected_projectors):
                    np.testing.assert_allclose(projector.full(), expected, atol=1e-12)

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r2_observable_measurement_forwards_explicit_grouping_tolerance_s2_8(mixed, monkeypatch):
    psi = np.array([0.25, 0.25j, 0.5, np.sqrt(5 / 8) * np.exp(0.37j)])
    pure_rho = np.outer(psi, psi.conj())
    rho = 0.75 * pure_rho + 0.25 * np.diag(np.diag(pure_rho)) if mixed else pure_rho
    state = Qobj(rho if mixed else psi[:, None])
    observable = Qobj(np.diag([0.0, 1 / 16, 3 / 16, 2.0]))
    projector = np.diag([1.0, 1.0, 0.0, 0.0])
    expected = projector @ rho @ projector / (1 / 8)
    probe = np.kron(np.eye(2), np.array([[0, -1j], [1j, 0]]))
    calls = []

    def choose(n, p):
        assert n == 3
        np.testing.assert_allclose(p, [1 / 8, 1 / 4, 5 / 8], atol=1e-12)
        calls.append(n)
        return 0
    monkeypatch.setattr(np.random, 'choice', choose)
    with CoreOptions(atol=1e-12):
        for entry_point in (measure_observable, measure):
            value, output = entry_point(state, observable, tol=1 / 8)
            assert value == pytest.approx(1 / 32, abs=1e-12)
            assert output.isoper if mixed else output.isket
            actual = output.full() if mixed else output.proj().full()
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(probe @ actual), np.trace(probe @ expected), atol=1e-12)
    assert calls == [3, 3]

@pytest.mark.parametrize('mixed', [False, True])
def test_qsc_r2_povm_measurement_explicit_tolerance_overrides_core_default_s2_9(mixed, monkeypatch):
    rng = np.random.default_rng(713)
    unitaries = []
    for _ in range(2):
        z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(z)
        unitaries.append(q * (np.diag(r) / np.abs(np.diag(r))))
    psi = np.array([0.6, 0.8 * np.exp(0.73j)])
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    if not mixed:
        rho = np.outer(psi, psi.conj())
    state = Qobj(rho if mixed else psi[:, None])
    weights = np.array([1 / 65536, 1 - 1 / 65536])
    ops = [Qobj(np.sqrt(p) * u) for p, u in zip(weights, unitaries)]
    expected = unitaries[0] @ rho @ unitaries[0].conj().T
    y = np.array([[0, -1j], [1j, 0]])
    calls = []

    def choose(n, p):
        assert n == 2
        np.testing.assert_allclose(p, weights, rtol=1e-10, atol=1e-12)
        calls.append(n)
        return 0
    monkeypatch.setattr(np.random, 'choice', choose)
    with CoreOptions(atol=0.0001):
        for entry_point in (measure_povm, measure):
            index, output = entry_point(state, ops, tol=1e-10)
            assert index == 0
            assert output.isoper if mixed else output.isket
            actual = output.full() if mixed else output.proj().full()
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ expected), atol=1e-12)
    assert calls == [2, 2]

@pytest.mark.parametrize('entry_point,as_povm', [(measurement_statistics_observable, False), (measure_observable, False), (measurement_statistics, False), (measure, False), (measurement_statistics_povm, True), (measure_povm, True), (measurement_statistics, True), (measure, True)])
@pytest.mark.parametrize('case', ['array_state', 'bra_state', 'ket_tensor_dims', 'dm_tensor_dims'])
def test_qsc_r2_state_type_and_tensor_dimension_contracts_s2_10(entry_point, as_povm, case):
    if case == 'array_state':
        state = np.array([0.6, 0.8j])
        op = qeye(2)
        error = TypeError
        message = 'state must be a Qobj'
    elif case == 'bra_state':
        state = Qobj(np.array([[0.6], [0.8j]])).dag()
        op = qeye(2)
        error = ValueError
        message = 'state must be a ket or a density matrix'
    elif case == 'ket_tensor_dims':
        state = tensor(basis(2, 0), basis(2, 1))
        op = qeye(4)
        error = ValueError
        message = 'op and state dims should be compatible when state is a ket'
    else:
        state = tensor(qeye(2), qeye(2)) / 4
        op = qeye(4)
        error = ValueError
        message = 'op and state dims should match when state is a density matrix'
    with pytest.raises(error) as caught:
        entry_point(state, [op] if as_povm else op)
    assert str(caught.value) == message

@pytest.mark.parametrize('entry_point', [measurement_statistics_observable, measure_observable, measurement_statistics, measure])
@pytest.mark.parametrize('bra', [False, True])
def test_qsc_r2_single_qobj_observable_must_be_an_operator_s2_11(entry_point, bra):
    state = Qobj(np.array([[0.6], [0.8 * np.exp(0.37j)]]))
    invalid_op = basis(2, 0).dag() if bra else basis(2, 0)
    with pytest.raises(ValueError) as caught:
        entry_point(state, invalid_op)
    assert str(caught.value) == 'op must be all operators or all kets'

@pytest.mark.parametrize('entry_point', [measurement_statistics_observable, measure_observable])
def test_qsc_r2_observable_rejects_non_qobj_operator_s2_12(entry_point):
    state = Qobj(np.array([[0.6], [0.8j]]))
    with pytest.raises(TypeError) as caught:
        entry_point(state, np.diag([-1.0, 1.0]))
    assert str(caught.value) == 'op must be a Qobj'

@pytest.mark.parametrize('entry_point', [measurement_statistics_povm, measure_povm, measurement_statistics, measure])
@pytest.mark.parametrize('case', ['incomplete', 'left_complete_only', 'mixed_kets_and_operators', 'nonorthogonal_kets'])
def test_qsc_r2_povm_requires_right_completeness_and_consistent_operator_types_s2_13(entry_point, case):
    state = Qobj(np.array([[0.6], [0.8 * np.exp(0.73j)]]))
    message = 'measurement operators must sum to identity'
    if case == 'incomplete':
        ops = [0.5 * qeye(2), 0.5 * qeye(2)]
    elif case == 'left_complete_only':
        matrices = [np.diag([1.0, 0.8]), np.array([[0.0, 0.0], [0.6, 0.0]])]
        np.testing.assert_allclose(sum((m @ m.conj().T for m in matrices)), np.eye(2), atol=1e-12)
        np.testing.assert_allclose(sum((m.conj().T @ m for m in matrices)), np.diag([1.36, 0.64]), atol=1e-12)
        ops = [Qobj(m) for m in matrices]
    elif case == 'mixed_kets_and_operators':
        ops = [basis(2, 0), qeye(2)]
        message = 'op must be all operators or all kets'
    else:
        ops = [basis(2, 0), Qobj(np.array([[0.6], [0.8j]]))]
    with pytest.raises(ValueError) as caught:
        entry_point(state, ops)
    assert str(caught.value) == message

@pytest.mark.parametrize('entry_point,as_povm', [(measurement_statistics_observable, False), (measure_observable, False), (measurement_statistics, False), (measure, False), (measurement_statistics_povm, True), (measure_povm, True), (measurement_statistics, True), (measure, True)])
def test_qsc_r2_nonhermitian_density_input_rejects_complex_outcome_probabilities_s2_14(entry_point, as_povm):
    invalid_state = Qobj(np.array([[0.6 + 0.2j, 0.11 + 0.17j], [0.11 - 0.17j, 0.4 - 0.2j]]))
    specification = [basis(2, 0).proj(), basis(2, 1).proj()] if as_povm else Qobj(np.diag([-1.0, 1.0]))
    with CoreOptions(auto_real_casting=False):
        with pytest.raises(TypeError) as caught:
            entry_point(invalid_state, specification, tol=1e-10)
    assert str(caught.value) == 'Not defined for non-hermitian density matrix'
