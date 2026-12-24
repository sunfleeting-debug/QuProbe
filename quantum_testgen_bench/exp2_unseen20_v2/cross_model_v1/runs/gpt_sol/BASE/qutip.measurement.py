# === Segment 0 ===
import re
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, qeye, tensor
from qutip.measurement import _verify_input, measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm
ATOL = 2e-12

def _assert_qobj_close(actual, expected, atol=ATOL):
    assert actual.dims == expected.dims
    np.testing.assert_allclose(actual.full(), expected.full(), atol=atol, rtol=0)

def _assert_normalized_state(state):
    if state.isket:
        assert state.norm() == pytest.approx(1.0, abs=ATOL)
    else:
        matrix = state.full()
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=ATOL, rtol=0)
        assert state.tr() == pytest.approx(1.0, abs=ATOL)
        assert np.linalg.eigvalsh(matrix).min() >= -ATOL

def _qubit_state(density):
    if density:
        return Qobj([[0.35, 0.12 + 0.17j], [0.12 - 0.17j, 0.65]])
    return Qobj([[np.sqrt(0.3)], [np.exp(0.43j) * np.sqrt(0.7)]])

def _amplitude_damping_ops():
    gamma = 0.37
    return [Qobj([[1, 0], [0, np.sqrt(1 - gamma)]]), Qobj([[0, np.sqrt(gamma)], [0, 0]]), 0 * qeye(2)]

def _composite_fixture(density):
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary, _ = np.linalg.qr(raw)
    dims = [[2, 2], [2, 2]]
    eigenvalues = np.array([-2.0, -2.0, 1.0, 4.0])
    observable = Qobj(unitary @ np.diag(eigenvalues) @ unitary.conj().T, dims=dims)
    projectors = [Qobj(unitary[:, indices] @ unitary[:, indices].conj().T, dims=dims) for indices in ([0, 1], [2], [3])]
    if density:
        raw_state = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        matrix = raw_state @ raw_state.conj().T
        state = Qobj(matrix / np.trace(matrix), dims=dims)
    else:
        vector = rng.normal(size=4) + 1j * rng.normal(size=4)
        state = Qobj((vector / np.linalg.norm(vector)).reshape(4, 1), dims=[[2, 2], [1]])
    rho = ket2dm(state) if state.isket else state
    probabilities = np.array([np.trace(p.full() @ rho.full()).real for p in projectors])
    return (state, observable, projectors, probabilities)

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('dispatch', [False, True])
@pytest.mark.parametrize('tol', [None, 1e-12])
def test_general_kraus_statistics_and_nonselective_channel_s0_1(density, dispatch, tol):
    state = _qubit_state(density)
    original = state.full().copy()
    ops = _amplitude_damping_ops()
    function = measurement_statistics if dispatch else measurement_statistics_povm
    collapsed, probabilities = function(state, ops, tol=tol)
    rho = ket2dm(state) if state.isket else state
    expected_probabilities = []
    expected_outputs = []
    for op in ops:
        matrix = op.full() @ rho.full() @ op.full().conj().T
        expected_outputs.append(matrix)
        expected_probabilities.append(np.trace(matrix).real)
    np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
    assert sum(probabilities) == pytest.approx(1.0, abs=ATOL)
    assert len(collapsed) == len(ops)
    assert probabilities[2] == 0.0
    assert collapsed[2] is None
    reconstructed = np.zeros((2, 2), dtype=complex)
    for index in (0, 1):
        _assert_normalized_state(collapsed[index])
        if density:
            expected = Qobj(expected_outputs[index] / probabilities[index], dims=state.dims)
            actual_density = collapsed[index]
        else:
            expected = ops[index] * state / np.sqrt(probabilities[index])
            actual_density = ket2dm(collapsed[index])
        _assert_qobj_close(collapsed[index], expected)
        reconstructed += probabilities[index] * actual_density.full()
    gamma = 0.37
    matrix = rho.full()
    expected_channel = np.array([[matrix[0, 0] + gamma * matrix[1, 1], np.sqrt(1 - gamma) * matrix[0, 1]], [np.sqrt(1 - gamma) * matrix[1, 0], (1 - gamma) * matrix[1, 1]]])
    np.testing.assert_allclose(reconstructed, expected_channel, atol=ATOL, rtol=0)
    np.testing.assert_array_equal(state.full(), original)

@pytest.mark.parametrize('density', [False, True])
def test_complete_complex_ket_basis_is_converted_to_projectors_s0_2(density):
    plus_y = (basis(2, 0) + 1j * basis(2, 1)).unit()
    minus_y = (basis(2, 0) - 1j * basis(2, 1)).unit()
    kets = [tensor(left, right) for left in (plus_y, minus_y) for right in (basis(2, 0), basis(2, 1))]
    state, _, _, _ = _composite_fixture(density)
    rho = ket2dm(state) if state.isket else state
    collapsed, probabilities = measurement_statistics_povm(state, kets)
    expected_probabilities = [np.trace(ket.proj().full() @ rho.full()).real for ket in kets]
    np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
    assert sum(probabilities) == pytest.approx(1.0, abs=ATOL)
    for ket, result, probability in zip(kets, collapsed, probabilities):
        _assert_normalized_state(result)
        if density:
            _assert_qobj_close(result, ket.proj())
        else:
            _assert_qobj_close(result, ket.proj() * state / np.sqrt(probability))
        result_density = result if density else ket2dm(result)
        _assert_qobj_close(result_density, ket.proj())

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('dispatch', [False, True])
def test_observable_degeneracy_projectors_probabilities_and_moments_s0_3(density, dispatch):
    state, observable, expected_projectors, expected_probabilities = _composite_fixture(density)
    function = measurement_statistics if dispatch else measurement_statistics_observable
    values, projectors, probabilities = function(state, observable)
    np.testing.assert_allclose(values, [-2, 1, 4], atol=ATOL, rtol=0)
    np.testing.assert_allclose(probabilities, expected_probabilities, atol=ATOL, rtol=0)
    assert sum(probabilities) == pytest.approx(1.0, abs=ATOL)
    assert len(projectors) == 3
    for index, (projector, expected) in enumerate(zip(projectors, expected_projectors)):
        _assert_qobj_close(projector, expected)
        _assert_qobj_close(projector * projector, projector)
        _assert_qobj_close(projector.dag(), projector)
        assert projector.tr() == pytest.approx([2, 1, 1][index])
        for other_index, other in enumerate(projectors):
            if index != other_index:
                assert (projector * other).norm() < ATOL
    _assert_qobj_close(sum(projectors), tensor(qeye(2), qeye(2)))
    reconstructed = sum((value * projector for value, projector in zip(values, projectors)))
    _assert_qobj_close(reconstructed, observable)
    rho = ket2dm(state) if state.isket else state
    for power in (1, 2):
        spectral_moment = np.dot(np.asarray(values) ** power, probabilities)
        matrix_moment = np.trace(np.linalg.matrix_power(observable.full(), power) @ rho.full())
        assert spectral_moment == pytest.approx(matrix_moment, abs=ATOL)

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('dispatch', [False, True])
@pytest.mark.parametrize('selected', [0, 1, 2])
def test_observable_measurement_luders_update_s0_4(monkeypatch, density, dispatch, selected):
    state, observable, projectors, probabilities = _composite_fixture(density)
    original = state.full().copy()
    calls = []

    def choose(size, p):
        assert size == 3
        np.testing.assert_allclose(p, probabilities, atol=ATOL, rtol=0)
        calls.append(size)
        return selected
    monkeypatch.setattr(np.random, 'choice', choose)
    function = measure if dispatch else measure_observable
    value, result = function(state, observable)
    assert calls == [3]
    assert value == pytest.approx([-2, 1, 4][selected], abs=ATOL)
    projector = projectors[selected]
    if density:
        expected = projector * state * projector / probabilities[selected]
    else:
        expected = projector * state / np.sqrt(probabilities[selected])
    _assert_qobj_close(result, expected)
    _assert_normalized_state(result)
    _assert_qobj_close(projector * result, result)
    np.testing.assert_array_equal(state.full(), original)
    repeat_values, _, repeat_probabilities = measurement_statistics_observable(result, observable)
    np.testing.assert_allclose(repeat_values, [value], atol=ATOL, rtol=0)
    np.testing.assert_allclose(repeat_probabilities, [1.0], atol=ATOL, rtol=0)

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('dispatch', [False, True])
@pytest.mark.parametrize('selected', [0, 1])
def test_povm_measurement_returns_selected_kraus_update_s0_5(monkeypatch, density, dispatch, selected):
    state = _qubit_state(density)
    ops = _amplitude_damping_ops()
    rho = ket2dm(state) if state.isket else state
    probabilities = [np.trace(op.full() @ rho.full() @ op.full().conj().T).real for op in ops]
    calls = []

    def choose(size, p):
        assert size == 3
        np.testing.assert_allclose(p, probabilities, atol=ATOL, rtol=0)
        calls.append(size)
        return selected
    monkeypatch.setattr(np.random, 'choice', choose)
    function = measure if dispatch else measure_povm
    index, result = function(state, ops)
    assert calls == [3]
    assert index == selected
    if density:
        expected = ops[index] * state * ops[index].dag() / probabilities[index]
    else:
        expected = ops[index] * state / np.sqrt(probabilities[index])
    _assert_qobj_close(result, expected)
    _assert_normalized_state(result)

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('kind', ['observable', 'povm'])
def test_real_random_sampling_is_seeded_and_matches_reference_s0_6(density, kind):
    state = _qubit_state(density)
    p0 = (ket2dm(state) if state.isket else state).full()[0, 0].real
    probabilities = [p0, 1 - p0]
    projectors = [basis(2, index).proj() for index in (0, 1)]
    observable = Qobj(np.diag([-1.0, 1.0]))
    reference_rng = np.random.RandomState(42)
    expected_indices = reference_rng.choice(2, size=12, p=probabilities)
    saved_state = np.random.get_state()
    try:
        np.random.seed(42)
        for expected_index in expected_indices:
            if kind == 'observable':
                value, result = measure_observable(state, observable)
                assert value == [-1, 1][expected_index]
            else:
                index, result = measure_povm(state, projectors)
                assert index == expected_index
            actual_density = result if density else ket2dm(result)
            _assert_qobj_close(actual_density, projectors[expected_index])
            _assert_normalized_state(result)
    finally:
        np.random.set_state(saved_state)

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('dispatch', [False, True])
def test_tolerance_discards_small_probabilities_without_renormalizing_s0_7(density, dispatch):
    epsilon = 1e-08
    ket = Qobj([[np.sqrt(epsilon)], [1j * np.sqrt(1 - epsilon)]])
    state = ket2dm(ket) if density else ket
    observable = Qobj(np.diag([-1.0, 1.0]))
    ops = [basis(2, index).proj() for index in (0, 1)]
    observable_function = measurement_statistics if dispatch else measurement_statistics_observable
    povm_function = measurement_statistics if dispatch else measurement_statistics_povm
    values, projectors, probabilities = observable_function(state, observable, tol=1e-06)
    assert values == [1.0]
    assert len(projectors) == 1
    _assert_qobj_close(projectors[0], ops[1])
    np.testing.assert_allclose(probabilities, [1 - epsilon], atol=ATOL, rtol=0)
    collapsed, probabilities = povm_function(state, ops, tol=1e-06)
    assert collapsed[0] is None
    assert probabilities[0] == 0.0
    assert probabilities[1] == pytest.approx(1 - epsilon, abs=ATOL)
    _assert_normalized_state(collapsed[1])
    result_density = collapsed[1] if density else ket2dm(collapsed[1])
    _assert_qobj_close(result_density, ops[1])

def test_probability_equal_to_tolerance_is_retained_s0_8():
    state = Qobj(np.diag([0.25, 0.75]))
    ops = [basis(2, index).proj() for index in (0, 1)]
    collapsed, probabilities = measurement_statistics_povm(state, ops, tol=0.25)
    np.testing.assert_allclose(probabilities, [0.25, 0.75], atol=ATOL, rtol=0)
    for result, expected in zip(collapsed, ops):
        _assert_qobj_close(result, expected)
    values, projectors, probabilities = measurement_statistics_observable(state, Qobj(np.diag([-1.0, 1.0])), tol=0.25)
    assert values == [-1.0, 1.0]
    np.testing.assert_allclose(probabilities, [0.25, 0.75], atol=ATOL, rtol=0)
    for result, expected in zip(projectors, ops):
        _assert_qobj_close(result, expected)

def test_observable_tolerance_groups_nearby_eigenvalues_using_group_mean_s0_9():
    tolerance = 1e-06
    observable = Qobj(np.diag([0.0, 5e-07, 2e-06, 1.0]))
    state = Qobj(np.diag([0.1, 0.2, 0.3, 0.4]))
    values, projectors, probabilities = measurement_statistics_observable(state, observable, tol=tolerance)
    np.testing.assert_allclose(values, [2.5e-07, 2e-06, 1.0], atol=1e-15, rtol=0)
    np.testing.assert_allclose(probabilities, [0.3, 0.3, 0.4], atol=ATOL, rtol=0)
    expected = [Qobj(np.diag(diagonal)) for diagonal in ([1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1])]
    for actual, reference in zip(projectors, expected):
        _assert_qobj_close(actual, reference)
    _assert_qobj_close(sum(projectors), qeye(4))

@pytest.mark.parametrize('kind', ['observable', 'povm'])
@pytest.mark.parametrize('imaginary_part', [1e-07, 0.05])
def test_complex_density_probabilities_are_tolerated_only_below_threshold_s0_10(kind, imaginary_part):
    state = Qobj([[0.4 + 1j * imaginary_part, 0.1j], [-0.1j, 0.6 - 1j * imaginary_part]])
    assert not state.isherm
    tolerance = 1e-05
    if kind == 'observable':
        function = measurement_statistics_observable
        operators = Qobj(np.diag([-1.0, 1.0]))
    else:
        function = measurement_statistics_povm
        operators = [basis(2, index).proj() for index in (0, 1)]
    if imaginary_part > tolerance:
        with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
            function(state, operators, tol=tolerance)
    else:
        result = function(state, operators, tol=tolerance)
        probabilities = result[-1]
        np.testing.assert_allclose(probabilities, [0.4, 0.6], atol=ATOL, rtol=0)
        assert all((np.isreal(probability) for probability in probabilities))
        if kind == 'observable':
            np.testing.assert_allclose(result[0], [-1, 1], atol=ATOL, rtol=0)
        else:
            for index, collapsed in enumerate(result[0]):
                expected = operators[index] * state * operators[index] / probabilities[index]
                _assert_qobj_close(collapsed, expected)

@pytest.mark.parametrize('function', [measurement_statistics_observable, measure_observable])
def test_observable_rejects_non_qobj_operator_s0_11(function):
    with pytest.raises(TypeError, match='op must be a Qobj'):
        function(basis(2, 0), np.eye(2))

@pytest.mark.parametrize('function', [measurement_statistics_observable, measurement_statistics_povm, measurement_statistics, measure_observable, measure_povm, measure])
def test_public_functions_reject_non_qobj_state_s0_12(function):
    operators = qeye(2)
    if function in (measurement_statistics_povm, measure_povm):
        operators = [operators]
    with pytest.raises(TypeError, match='state must be a Qobj'):
        function(np.array([1.0, 0.0]), operators)

@pytest.mark.parametrize('state, message', [(basis(3, 0), 'op and state dims should be compatible when state is a ket'), (basis(3, 0).proj(), 'op and state dims should match when state is a density matrix'), (basis(2, 0).dag(), 'state must be a ket or a density matrix'), (tensor(basis(2, 0), basis(2, 1)), 'op and state dims should be compatible when state is a ket'), (tensor(basis(2, 0), basis(2, 1)).proj(), 'op and state dims should match when state is a density matrix')])
@pytest.mark.parametrize('kind', ['observable', 'povm'])
def test_invalid_state_types_and_tensor_dimensions_s0_13(state, message, kind):
    operator = qeye(4) if state.shape[0] == 4 else qeye(2)
    function = measurement_statistics_observable if kind == 'observable' else measurement_statistics_povm
    operators = operator if kind == 'observable' else [operator]
    with pytest.raises(ValueError, match=re.escape(message)):
        function(state, operators)

@pytest.mark.parametrize('operator', [basis(2, 0), basis(2, 0).dag()])
def test_verify_input_rejects_nonoperator_qobjs_s0_14(operator):
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        _verify_input(operator, basis(2, 0))

@pytest.mark.parametrize('operators', [[0.5 * qeye(2)], [basis(2, 0).proj()], [basis(2, 0), basis(2, 0)], [qeye(2), qeye(2)]])
@pytest.mark.parametrize('function', [measurement_statistics_povm, measurement_statistics, measure_povm, measure])
def test_povm_rejects_incomplete_or_overcomplete_kraus_sets_s0_15(operators, function):
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        function(_qubit_state(False), operators)

@pytest.mark.parametrize('operators', [[basis(2, 0), basis(2, 1).proj()], [basis(2, 0).proj(), basis(2, 1)], [basis(2, 0).dag(), basis(2, 1).dag()]])
def test_povm_rejects_mixed_kets_operators_and_bras_s0_16(operators):
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_povm(_qubit_state(False), operators)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import basis, qeye
from qutip.measurement import measure_observable, measure_povm, measurement_statistics_observable, measurement_statistics_povm

@pytest.mark.parametrize('density', [False, True])
def test_one_dimensional_measurement_is_identity_s1_1(density):
    state = basis(1, 0)
    if density:
        state = state.proj()
    identity = qeye(1)
    observable = 3.25 * identity
    values, projectors, probabilities = measurement_statistics_observable(state, observable)
    assert values == [3.25]
    assert probabilities == [1.0]
    assert len(projectors) == 1
    assert projectors[0].dims == identity.dims
    np.testing.assert_allclose(projectors[0].full(), identity.full(), atol=2e-12, rtol=0)
    value, result = measure_observable(state, observable)
    assert value == pytest.approx(3.25, abs=2e-12, rel=0)
    assert np.isscalar(result)
    assert result == pytest.approx(1.0 + 0j, abs=2e-12, rel=0)
    for measurement_function in (measurement_statistics_povm, measure_povm):
        with pytest.raises(TypeError, match='^op must be a Qobj$'):
            measurement_function(state, [identity])
    np.testing.assert_array_equal(state.full(), np.ones((1, 1)))
