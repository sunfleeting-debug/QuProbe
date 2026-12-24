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

# === Segment 2 ===
import re
import numpy as np
import pytest
from qutip import CoreOptions, Qobj, basis, ket2dm, qeye, tensor
from qutip.measurement import _verify_input, measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('storage', ['dense', 'csr'])
def test_qsc_r1_complex_nonunital_kraus_statistics_match_numpy_s2_1(statistics, as_density, storage):
    rng = np.random.default_rng(4201)
    unitaries = []
    for _ in range(4):
        z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        q, r = np.linalg.qr(z)
        unitaries.append(q * (np.diag(r) / np.abs(np.diag(r))))
    weights = np.array([[0.12, 0.47, 0.23, 0.36], [0.31, 0.18, 0.52, 0.09], [0.57, 0.35, 0.25, 0.55]])
    kraus = [unitaries[j + 1] @ np.diag(np.sqrt(weights[j])) @ unitaries[0].conj().T for j in range(3)]
    np.testing.assert_allclose(sum((k.conj().T @ k for k in kraus)), np.eye(4), atol=1e-12)
    assert np.linalg.norm(sum((k @ k.conj().T for k in kraus)) - np.eye(4)) > 0.001
    assert all((np.linalg.norm(k - k.conj().T) > 0.001 for k in kraus))
    assert all((np.linalg.norm(k - k.T) > 0.001 for k in kraus))
    psi = np.sqrt([0.13, 0.19, 0.27, 0.41]) * np.exp(1j * np.array([0.11, 0.53, 1.37, -0.82]))
    if as_density:
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        state = Qobj(rho, dims=[[2, 2], [2, 2]]).to(storage)
    else:
        rho = np.outer(psi, psi.conj())
        state = Qobj(psi, dims=[[2, 2], [1]]).to(storage)
    ops = [Qobj(k, dims=[[2, 2], [2, 2]]).to(storage) for k in kraus]
    state_before = state.full().copy()
    raw_states = [k @ rho @ k.conj().T for k in kraus]
    expected_probabilities = np.array([np.trace(raw).real for raw in raw_states])
    collapsed, probabilities = statistics(state, ops)
    assert len(collapsed) == 3
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-11)
    y = np.array([[0, -1j], [1j, 0]])
    paulis = (np.kron(y, np.eye(2)), np.kron(np.eye(2), y), np.kron(y, y))
    ensemble = np.zeros((4, 4), dtype=complex)
    for post, probability, raw in zip(collapsed, probabilities, raw_states):
        assert post.dims == state.dims
        assert post.isket == (not as_density)
        data = post.full()
        actual = data if as_density else np.outer(data[:, 0], data[:, 0].conj())
        expected = raw / np.trace(raw).real
        np.testing.assert_allclose(actual, expected, rtol=1e-09, atol=1e-11)
        np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-11)
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-11)
        for pauli in paulis:
            np.testing.assert_allclose(np.trace(pauli @ actual), np.trace(pauli @ expected), rtol=1e-09, atol=1e-11)
        ensemble += probability * actual
    np.testing.assert_allclose(ensemble, sum(raw_states), rtol=1e-09, atol=1e-11)
    np.testing.assert_array_equal(state.full(), state_before)
    for op, original in zip(ops, kraus):
        np.testing.assert_allclose(op.full(), original, atol=1e-12)

@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
@pytest.mark.parametrize('as_density', [False, True])
def test_qsc_r1_complex_ket_povm_is_phase_invariant_and_order_preserving_s2_2(statistics, as_density):
    rng = np.random.default_rng(4202)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    psi = np.sqrt([0.09, 0.21, 0.28, 0.42]) * np.exp(1j * np.array([0.0, 0.37, 1.11, -0.73]))
    if as_density:
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        state = Qobj(rho, dims=[[2, 2], [2, 2]])
    else:
        rho = np.outer(psi, psi.conj())
        state = Qobj(psi, dims=[[2, 2], [1]])
    projectors = [np.outer(u[:, j], u[:, j].conj()) for j in range(4)]
    expected_probabilities = np.array([np.trace(projector @ rho).real for projector in projectors])
    y = np.kron(np.eye(2), np.array([[0, -1j], [1j, 0]]))
    cases = [(np.arange(4), np.ones(4, dtype=complex)), (np.array([2, 0, 3, 1]), np.exp(1j * np.array([0.17, -0.61, 1.23, 0.49])))]
    for order, phases in cases:
        ops = [Qobj(phases[position] * u[:, j], dims=[[2, 2], [1]]) for position, j in enumerate(order)]
        collapsed, probabilities = statistics(state, ops)
        assert len(collapsed) == 4
        np.testing.assert_allclose(probabilities, expected_probabilities[order], rtol=1e-09, atol=1e-11)
        for post, j in zip(collapsed, order):
            assert post.dims == state.dims
            data = post.full()
            actual = data if as_density else np.outer(data[:, 0], data[:, 0].conj())
            np.testing.assert_allclose(actual, projectors[j], rtol=1e-09, atol=1e-11)
            np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ projectors[j]), rtol=1e-09, atol=1e-11)

@pytest.mark.parametrize('statistics', [measurement_statistics_observable, measurement_statistics])
@pytest.mark.parametrize('as_density', [False, True])
def test_qsc_r1_degenerate_complex_observable_has_subspace_projector_oracle_s2_3(statistics, as_density):
    rng = np.random.default_rng(4203)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    spectrum = np.array([-2.0, -2.0, 1.0, 4.0])
    observable_array = u @ np.diag(spectrum) @ u.conj().T
    observable = Qobj(observable_array, dims=[[2, 2], [2, 2]])
    psi = np.sqrt([0.11, 0.18, 0.29, 0.42]) * np.exp(1j * np.array([0.0, 0.41, -0.87, 1.31]))
    if as_density:
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        state = Qobj(rho, dims=[[2, 2], [2, 2]])
    else:
        rho = np.outer(psi, psi.conj())
        state = Qobj(psi, dims=[[2, 2], [1]])
    subspaces = [u[:, :2], u[:, 2:3], u[:, 3:4]]
    expected_projectors = [v @ v.conj().T for v in subspaces]
    expected_values = np.array([-2.0, 1.0, 4.0])
    expected_probabilities = [np.trace(projector @ rho).real for projector in expected_projectors]
    values, projectors, probabilities = statistics(state, observable, tol=1e-09)
    assert len(projectors) == 3
    np.testing.assert_allclose(values, expected_values, atol=1e-10)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-09, atol=1e-11)
    actual_projectors = [projector.full() for projector in projectors]
    for value, projector, expected, rank in zip(expected_values, projectors, expected_projectors, [2, 1, 1]):
        actual = projector.full()
        assert projector.dims == observable.dims
        np.testing.assert_allclose(actual, expected, rtol=1e-09, atol=1e-11)
        np.testing.assert_allclose(actual @ actual, actual, atol=1e-11)
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-11)
        np.testing.assert_allclose(np.trace(actual), rank, atol=1e-11)
        assert np.linalg.norm(observable_array @ actual - value * actual) < 1e-08
    np.testing.assert_allclose(sum(actual_projectors), np.eye(4), atol=1e-11)
    for i in range(3):
        for j in range(i):
            np.testing.assert_allclose(actual_projectors[i] @ actual_projectors[j], 0.0, atol=1e-11)
    np.testing.assert_allclose(np.dot(values, probabilities), np.trace(observable_array @ rho), rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(np.dot(np.square(values), probabilities), np.trace(observable_array @ observable_array @ rho), rtol=1e-09, atol=1e-11)

@pytest.mark.parametrize('as_density', [False, True])
def test_qsc_r1_observable_statistics_unitary_covariance_and_conjugation_s2_4(as_density):
    rng = np.random.default_rng(4204)
    unitaries = []
    for _ in range(2):
        z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        q, r = np.linalg.qr(z)
        unitaries.append(q * (np.diag(r) / np.abs(np.diag(r))))
    w, v = unitaries
    spectrum = np.array([-1.7, 0.43, 2.9])
    observable = w @ np.diag(spectrum) @ w.conj().T
    reference_projectors = [np.outer(w[:, j], w[:, j].conj()) for j in range(3)]
    psi = np.sqrt([0.16, 0.29, 0.55]) * np.exp(1j * np.array([0.0, 0.73, -1.17]))
    if as_density:
        a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        state_arrays = [rho, v @ rho @ v.conj().T, rho.conj()]
    else:
        rho = np.outer(psi, psi.conj())
        state_arrays = [psi, v @ psi, psi.conj()]
    observable_arrays = [observable, v @ observable @ v.conj().T, observable.conj()]
    projector_references = [reference_projectors, [v @ p @ v.conj().T for p in reference_projectors], [p.conj() for p in reference_projectors]]
    expected_probabilities = [np.trace(p @ rho).real for p in reference_projectors]
    for state_array, op_array, expected_projectors in zip(state_arrays, observable_arrays, projector_references):
        values, projectors, probabilities = measurement_statistics_observable(Qobj(state_array), Qobj(op_array), tol=1e-10)
        np.testing.assert_allclose(values, spectrum, atol=1e-10)
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-09, atol=1e-11)
        assert len(projectors) == 3
        for value, projector, expected in zip(values, projectors, expected_projectors):
            actual = projector.full()
            np.testing.assert_allclose(actual, expected, rtol=1e-09, atol=1e-11)
            assert np.linalg.norm(op_array @ actual - value * actual) < 1e-08

@pytest.mark.parametrize('sampler', [measure_observable, measure])
@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('outcome', [0, 1, 2])
def test_qsc_r1_observable_sampling_luders_collapse_and_repeatability_s2_5(monkeypatch, sampler, as_density, outcome):
    rng = np.random.default_rng(4205)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    observable_array = u @ np.diag([-2.0, -2.0, 1.0, 4.0]) @ u.conj().T
    observable = Qobj(observable_array, dims=[[2, 2], [2, 2]])
    reference_projectors = [u[:, :2] @ u[:, :2].conj().T, np.outer(u[:, 2], u[:, 2].conj()), np.outer(u[:, 3], u[:, 3].conj())]
    expected_values = [-2.0, 1.0, 4.0]
    psi = np.sqrt([0.12, 0.19, 0.28, 0.41]) * np.exp(1j * np.array([0.0, 0.37, 0.91, -1.23]))
    if as_density:
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        state = Qobj(rho, dims=[[2, 2], [2, 2]])
    else:
        rho = np.outer(psi, psi.conj())
        state = Qobj(psi, dims=[[2, 2], [1]])
    expected_probabilities = np.array([np.trace(p @ rho).real for p in reference_projectors])
    draws = []

    def choose(a, p):
        assert a == 3
        np.testing.assert_allclose(p, expected_probabilities, rtol=1e-09, atol=1e-11)
        draws.append(a)
        return outcome
    monkeypatch.setattr(np.random, 'choice', choose)
    value, collapsed = sampler(state, observable, tol=1e-09)
    assert draws == [3]
    np.testing.assert_allclose(value, expected_values[outcome], atol=1e-10)
    assert collapsed.dims == state.dims
    assert collapsed.isket == (not as_density)
    projector = reference_projectors[outcome]
    expected = projector @ rho @ projector / expected_probabilities[outcome]
    data = collapsed.full()
    actual = data if as_density else np.outer(data[:, 0], data[:, 0].conj())
    np.testing.assert_allclose(actual, expected, rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-11)
    np.testing.assert_allclose(observable_array @ actual, expected_values[outcome] * actual, rtol=1e-09, atol=1e-10)
    y = np.kron(np.array([[0, -1j], [1j, 0]]), np.eye(2))
    np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ expected), atol=1e-11)

    def choose_repeat(a, p):
        assert a == 1
        np.testing.assert_allclose(p, [1.0], atol=1e-10)
        draws.append(a)
        return 0
    monkeypatch.setattr(np.random, 'choice', choose_repeat)
    repeated_value, repeated = sampler(collapsed, observable, tol=1e-09)
    assert draws == [3, 1]
    np.testing.assert_allclose(repeated_value, value, atol=1e-10)
    repeated_data = repeated.full()
    repeated_density = repeated_data if as_density else np.outer(repeated_data[:, 0], repeated_data[:, 0].conj())
    np.testing.assert_allclose(repeated_density, expected, rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(np.trace(y @ repeated_density), np.trace(y @ expected), atol=1e-11)

@pytest.mark.parametrize('sampler', [measure_povm, measure])
@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('outcome', [0, 2])
def test_qsc_r1_povm_sampling_preserves_zero_slots_and_kraus_action_s2_6(monkeypatch, sampler, as_density, outcome):
    rng = np.random.default_rng(4206)
    unitaries = []
    for _ in range(3):
        z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(z)
        unitaries.append(q * (np.diag(r) / np.abs(np.diag(r))))
    v, left0, left1 = unitaries
    kraus = [left0 @ np.diag(np.sqrt([0.18, 0.71])) @ v.conj().T, np.zeros((2, 2), dtype=complex), left1 @ np.diag(np.sqrt([0.82, 0.29])) @ v.conj().T]
    ops = [Qobj(k) for k in kraus]
    psi = np.array([0.6, 0.8 * np.exp(0.73j)])
    if as_density:
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        state = Qobj(rho)
    else:
        rho = np.outer(psi, psi.conj())
        state = Qobj(psi)
    raw_states = [k @ rho @ k.conj().T for k in kraus]
    expected_probabilities = [np.trace(raw).real for raw in raw_states]
    draws = []

    def choose(a, p):
        assert a == 3
        np.testing.assert_allclose(p, expected_probabilities, rtol=1e-09, atol=1e-11)
        assert p[1] == 0.0
        draws.append(a)
        return outcome
    monkeypatch.setattr(np.random, 'choice', choose)
    index, collapsed = sampler(state, ops, tol=1e-10)
    assert draws == [3]
    assert index == outcome
    assert collapsed.dims == state.dims
    assert collapsed.isket == (not as_density)
    expected = raw_states[outcome] / expected_probabilities[outcome]
    data = collapsed.full()
    actual = data if as_density else np.outer(data[:, 0], data[:, 0].conj())
    np.testing.assert_allclose(actual, expected, rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-11)
    y = np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ expected), atol=1e-11)
    np.testing.assert_allclose(state.full(), rho if as_density else psi[:, None])
    for op, original in zip(ops, kraus):
        np.testing.assert_allclose(op.full(), original, atol=1e-12)

@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics])
@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('tol, expected_probabilities', [(None, [0.25, 0.0, 0.75]), (0.25, [0.25, 0.0, 0.75]), (0.2501, [0.0, 0.0, 0.75])])
def test_qsc_r1_povm_probability_cutoff_is_inclusive_and_not_renormalized_s2_7(statistics, as_density, tol, expected_probabilities):
    psi = np.array([0.5, np.sqrt(0.75) * np.exp(0.73j)])
    rho = np.outer(psi, psi.conj())
    state = Qobj(rho if as_density else psi)
    matrices = [np.diag([1.0, 0.0]), np.zeros((2, 2)), np.diag([0.0, 1.0])]
    collapsed, probabilities = statistics(state, [Qobj(matrix) for matrix in matrices], tol=tol)
    assert len(collapsed) == 3
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-12, atol=1e-13)
    y = np.array([[0, -1j], [1j, 0]])
    for index, probability in enumerate(expected_probabilities):
        if probability == 0.0:
            assert collapsed[index] is None
        else:
            data = collapsed[index].full()
            actual = data if as_density else np.outer(data[:, 0], data[:, 0].conj())
            np.testing.assert_allclose(actual, matrices[index], atol=1e-12)
            np.testing.assert_allclose(np.trace(y @ actual), 0.0, atol=1e-12)

@pytest.mark.parametrize('statistics', [measurement_statistics_observable, measurement_statistics])
@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('tol, surviving_indices', [(None, [1, 2]), (0.25, [1, 2]), (0.2501, [2])])
def test_qsc_r1_observable_filters_zero_and_small_probabilities_without_reindexing_s2_8(statistics, as_density, tol, surviving_indices):
    psi = np.array([0.0, 0.5, np.sqrt(0.75) * np.exp(0.73j)])
    rho = np.outer(psi, psi.conj())
    state = Qobj(rho if as_density else psi)
    spectrum = np.array([-3.0, 0.5, 2.75])
    values, projectors, probabilities = statistics(state, Qobj(np.diag(spectrum)), tol=tol)
    np.testing.assert_allclose(values, spectrum[surviving_indices], atol=1e-12)
    np.testing.assert_allclose(probabilities, np.array([0.0, 0.25, 0.75])[surviving_indices], rtol=1e-12, atol=1e-13)
    assert len(projectors) == len(surviving_indices)
    for projector, index in zip(projectors, surviving_indices):
        expected = np.zeros((3, 3))
        expected[index, index] = 1.0
        np.testing.assert_allclose(projector.full(), expected, atol=1e-12)

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('tol, groups', [(0.125, [(0,), (1,), (2,), (3,)]), (0.125 + 2 ** (-20), [(0, 1, 2), (3,)])])
def test_qsc_r1_observable_gap_boundary_chain_grouping_mean_and_tol_forwarding_s2_9(monkeypatch, as_density, tol, groups):
    spectrum = np.array([0.0, 0.125, 0.25, 1.0])
    observable = Qobj(np.diag(spectrum), dims=[[2, 2], [2, 2]])
    psi = np.sqrt([0.16, 0.21, 0.27, 0.36]) * np.exp(1j * np.array([0.0, 0.37, -0.91, 1.29]))
    rho = np.outer(psi, psi.conj())
    if as_density:
        rho = 0.4 * rho + 0.6 * np.diag([0.19, 0.23, 0.26, 0.32])
        state = Qobj(rho, dims=[[2, 2], [2, 2]])
    else:
        state = Qobj(psi, dims=[[2, 2], [1]])
    expected_projectors = []
    for group in groups:
        projector = np.zeros((4, 4))
        projector[list(group), list(group)] = 1.0
        expected_projectors.append(projector)
    expected_values = [np.mean(spectrum[list(group)]) for group in groups]
    expected_probabilities = [np.trace(projector @ rho).real for projector in expected_projectors]
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, observable, tol=tol)
        np.testing.assert_allclose(values, expected_values, atol=1e-12)
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
        assert len(projectors) == len(groups)
        for actual, expected in zip(projectors, expected_projectors):
            np.testing.assert_allclose(actual.full(), expected, atol=1e-12)
    draws = []

    def choose(a, p):
        assert a == len(groups)
        np.testing.assert_allclose(p, expected_probabilities, rtol=1e-10, atol=1e-12)
        draws.append(a)
        return 0
    monkeypatch.setattr(np.random, 'choice', choose)
    p0 = expected_projectors[0]
    expected_post = p0 @ rho @ p0 / expected_probabilities[0]
    y = np.kron(np.eye(2), np.array([[0, -1j], [1j, 0]]))
    for sampler in (measure_observable, measure):
        value, post = sampler(state, observable, tol=tol)
        np.testing.assert_allclose(value, expected_values[0], atol=1e-12)
        data = post.full()
        actual = data if as_density else np.outer(data[:, 0], data[:, 0].conj())
        np.testing.assert_allclose(actual, expected_post, atol=1e-12)
        np.testing.assert_allclose(np.trace(y @ actual), np.trace(y @ expected_post), atol=1e-12)
    assert draws == [len(groups), len(groups)]

@pytest.mark.parametrize('as_density', [False, True])
@pytest.mark.parametrize('statistics, observable', [(measurement_statistics_povm, False), (measurement_statistics, False), (measurement_statistics_observable, True), (measurement_statistics, True)])
def test_qsc_r1_none_tolerance_reads_current_core_atol_s2_10(statistics, observable, as_density):
    small_probability = 1e-05
    psi = np.array([np.sqrt(small_probability), np.sqrt(1.0 - small_probability) * np.exp(0.73j)])
    state = Qobj(np.outer(psi, psi.conj()) if as_density else psi)
    projectors = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])]
    ops = Qobj(np.diag([-0.7, 1.3])) if observable else [Qobj(projector) for projector in projectors]
    with CoreOptions(atol=0.0001):
        default_result = statistics(state, ops)
        explicit_result = statistics(state, ops, tol=1e-08)
    if observable:
        values, states, probabilities = default_result
        np.testing.assert_allclose(values, [1.3], atol=1e-12)
        np.testing.assert_allclose(probabilities, [1.0 - small_probability])
        assert len(states) == 1
        np.testing.assert_allclose(states[0].full(), projectors[1], atol=1e-12)
        values, states, probabilities = explicit_result
        np.testing.assert_allclose(values, [-0.7, 1.3], atol=1e-12)
        assert len(states) == 2
        for actual, expected in zip(states, projectors):
            np.testing.assert_allclose(actual.full(), expected, atol=1e-12)
    else:
        states, probabilities = default_result
        np.testing.assert_allclose(probabilities, [0.0, 1.0 - small_probability])
        assert states[0] is None
        data = states[1].full()
        actual = data if as_density else np.outer(data[:, 0], data[:, 0].conj())
        np.testing.assert_allclose(actual, projectors[1], atol=1e-12)
        states, probabilities = explicit_result
        assert len(states) == 2
        y = np.array([[0, -1j], [1j, 0]])
        for post, expected in zip(states, projectors):
            data = post.full()
            actual = data if as_density else np.outer(data[:, 0], data[:, 0].conj())
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            np.testing.assert_allclose(np.trace(y @ actual), 0.0, atol=1e-12)
    np.testing.assert_allclose(probabilities, [small_probability, 1.0 - small_probability], rtol=1e-10, atol=1e-12)

def test_qsc_r1_input_validation_checks_types_kinds_and_tensor_dimensions_s2_11():
    psi = Qobj([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    composite = tensor(psi, Qobj([np.sqrt(0.3), np.sqrt(0.7) * np.exp(0.41j)]))
    flat = Qobj(composite.full())
    ket_dims_message = 'op and state dims should be compatible when state is a ket'
    dm_dims_message = 'op and state dims should match when state is a density matrix'
    cases = [(np.eye(2), psi, TypeError, 'op must be a Qobj'), (basis(2, 0), psi, ValueError, 'op must be all operators or all kets'), (basis(2, 0).dag(), psi, ValueError, 'op must be all operators or all kets'), (qeye(2), psi.full(), TypeError, 'state must be a Qobj'), (qeye(2), psi.dag(), ValueError, 'state must be a ket or a density matrix'), (qeye(3), psi, ValueError, ket_dims_message), (qeye(3), ket2dm(psi), ValueError, dm_dims_message), (qeye(4), composite, ValueError, ket_dims_message), (qeye(4), ket2dm(composite), ValueError, dm_dims_message), (qeye([2, 2]), flat, ValueError, ket_dims_message), (qeye([2, 2]), ket2dm(flat), ValueError, dm_dims_message)]
    for op, state, error, message in cases:
        match = '^' + re.escape(message) + '$'
        with pytest.raises(error, match=match):
            _verify_input(op, state)
        for routine in (measurement_statistics_observable, measure_observable):
            with pytest.raises(error, match=match):
                routine(state, op)
        if isinstance(op, Qobj):
            for routine in (measurement_statistics, measure):
                with pytest.raises(error, match=match):
                    routine(state, op)
            if not op.isket:
                for routine in (measurement_statistics_povm, measure_povm, measurement_statistics, measure):
                    with pytest.raises(error, match=match):
                        routine(state, [op])

@pytest.mark.parametrize('routine', [measurement_statistics_povm, measure_povm, measurement_statistics, measure])
@pytest.mark.parametrize('as_density', [False, True])
def test_qsc_r1_povm_rejects_left_complete_instruments_and_invalid_ket_sets_s2_12(routine, as_density):
    rng = np.random.default_rng(4207)
    unitaries = []
    for _ in range(2):
        z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(z)
        unitaries.append(q * (np.diag(r) / np.abs(np.diag(r))))
    left, right = unitaries
    gamma = 0.37
    valid_kraus = [left @ np.diag([1.0, np.sqrt(1.0 - gamma)]) @ right.conj().T, left @ np.array([[0.0, np.sqrt(gamma) * np.exp(0.73j)], [0.0, 0.0]]) @ right.conj().T]
    wrong_kraus = [k.conj().T for k in valid_kraus]
    np.testing.assert_allclose(sum((k @ k.conj().T for k in wrong_kraus)), np.eye(2), atol=1e-12)
    assert np.linalg.norm(sum((k.conj().T @ k for k in wrong_kraus)) - np.eye(2)) > 0.1
    psi = np.array([0.6, 0.8 * np.exp(0.41j)])
    if as_density:
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = a @ a.conj().T
        state = Qobj(rho / np.trace(rho))
    else:
        state = Qobj(psi)
    invalid_sets = [[Qobj(k) for k in wrong_kraus], [basis(2, 0), Qobj([np.sqrt(0.4), np.sqrt(0.6) * np.exp(0.73j)])], [basis(2, 0), 0.7 * np.exp(0.31j) * basis(2, 1)]]
    for ops in invalid_sets:
        with pytest.raises(ValueError, match='^measurement operators must sum to identity$'):
            routine(state, ops)
    with pytest.raises(ValueError, match='^op must be all operators or all kets$'):
        routine(state, [qeye(2), basis(2, 0)])

@pytest.mark.parametrize('routine, observable', [(measurement_statistics_povm, False), (measure_povm, False), (measurement_statistics_observable, True), (measure_observable, True), (measurement_statistics, False), (measurement_statistics, True), (measure, False), (measure, True)])
def test_qsc_r1_nonhermitian_density_with_complex_probability_is_rejected_s2_13(routine, observable):
    rho = Qobj([[0.375 + 0.03125j, 0.11 + 0.08j], [0.11 - 0.08j, 0.625 - 0.03125j]])
    ops = Qobj(np.diag([-0.7, 1.3])) if observable else [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    with pytest.raises(TypeError, match='^Not defined for non-hermitian density matrix$'):
        routine(rho, ops, tol=1e-08)

@pytest.mark.parametrize('observable', [False, True])
def test_qsc_r1_tiny_imaginary_probability_is_real_cast_without_changing_state_s2_14(observable):
    epsilon = 2e-10
    rho_array = np.array([[0.375 + 1j * epsilon, 0.11 + 0.08j], [0.11 - 0.08j, 0.625 - 1j * epsilon]], dtype=complex)
    rho = Qobj(rho_array)
    projectors = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])]
    expected_probabilities = [0.375, 0.625]
    if observable:
        routines = [measurement_statistics_observable, measurement_statistics]
        ops = Qobj(np.diag([-0.7, 1.3]))
    else:
        routines = [measurement_statistics_povm, measurement_statistics]
        ops = [Qobj(projector) for projector in projectors]
    for routine in routines:
        result = routine(rho, ops, tol=1e-08)
        if observable:
            values, states, probabilities = result
            np.testing.assert_allclose(values, [-0.7, 1.3], atol=1e-12)
        else:
            states, probabilities = result
        assert len(states) == 2
        assert np.isrealobj(probabilities)
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=0.0, atol=1e-13)
        for state, projector, probability in zip(states, projectors, expected_probabilities):
            expected = projector if observable else projector @ rho_array @ projector / probability
            np.testing.assert_allclose(state.full(), expected, rtol=0.0, atol=1e-13)
    np.testing.assert_array_equal(rho.full(), rho_array)
