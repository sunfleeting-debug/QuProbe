# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmaz, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_measurement_statistics_povm_accepts_kets_as_projective_measurements_s0_1():
    measurement_kets = [basis(3, i) for i in range(3)]
    state = np.sqrt(0.2) * basis(3, 0) + 1j * np.sqrt(0.3) * basis(3, 1) + np.exp(0.7j) * np.sqrt(0.5) * basis(3, 2)
    collapsed, probabilities = measurement_statistics_povm(state, measurement_kets)
    np.testing.assert_allclose(probabilities, [0.2, 0.3, 0.5], atol=1e-13)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-13)
    for i, collapsed_state in enumerate(collapsed):
        assert collapsed_state.norm() == pytest.approx(1.0, abs=1e-13)
        assert (collapsed_state.proj() - basis(3, i).proj()).norm() < 1e-13

def test_measurement_statistics_povm_general_kraus_operators_on_complex_ket_s0_2():
    rng = np.random.default_rng(42)
    amplitudes = rng.normal(size=2) + 1j * rng.normal(size=2)
    amplitudes /= np.linalg.norm(amplitudes)
    state = Qobj(amplitudes)
    m0_array = np.diag([np.sqrt(0.8), np.sqrt(0.25)])
    m1_array = np.diag([np.sqrt(0.2), np.sqrt(0.75)])
    operators = [Qobj(m0_array), Qobj(m1_array)]
    collapsed, probabilities = measurement_statistics_povm(state, operators)
    expected_probabilities = [0.8 * abs(amplitudes[0]) ** 2 + 0.25 * abs(amplitudes[1]) ** 2, 0.2 * abs(amplitudes[0]) ** 2 + 0.75 * abs(amplitudes[1]) ** 2]
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=0, atol=1e-13)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-13)
    for operator_array, probability, collapsed_state in zip([m0_array, m1_array], expected_probabilities, collapsed):
        expected_vector = operator_array @ amplitudes / np.sqrt(probability)
        np.testing.assert_allclose(collapsed_state.full().ravel(), expected_vector, rtol=0, atol=1e-13)
        assert collapsed_state.norm() == pytest.approx(1.0, abs=1e-13)

def test_measurement_statistics_povm_ket_probability_below_tolerance_is_removed_s0_3():
    small_probability = 1e-10
    state = np.sqrt(1 - small_probability) * basis(2, 0) + np.sqrt(small_probability) * basis(2, 1)
    operators = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed, probabilities = measurement_statistics_povm(state, operators, tol=1e-08)
    np.testing.assert_allclose(probabilities, [1 - small_probability, 0.0], rtol=0, atol=1e-15)
    assert collapsed[1] is None
    assert collapsed[0].norm() == pytest.approx(1.0, abs=1e-13)
    assert (collapsed[0].proj() - basis(2, 0).proj()).norm() < 1e-13

def test_measurement_statistics_povm_density_matrix_matches_kraus_rule_s0_4():
    rho = Qobj([[0.6, 0.2j], [-0.2j, 0.4]])
    m0 = Qobj(np.diag([np.sqrt(0.8), np.sqrt(0.25)]))
    m1 = Qobj(np.diag([np.sqrt(0.2), np.sqrt(0.75)]))
    operators = [m0, m1]
    collapsed, probabilities = measurement_statistics_povm(rho, operators)
    expected_unnormalized = [operator * rho * operator.dag() for operator in operators]
    expected_probabilities = [float(np.real(state.tr())) for state in expected_unnormalized]
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=0, atol=1e-13)
    np.testing.assert_allclose(probabilities, [0.58, 0.42], atol=1e-13)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-13)
    for result, unnormalized, probability in zip(collapsed, expected_unnormalized, expected_probabilities):
        expected = unnormalized / probability
        assert (result - expected).norm() < 1e-13
        assert result.tr() == pytest.approx(1.0, abs=1e-13)
        assert result.isherm
        assert np.min(result.eigenenergies()) >= -1e-13

def test_measurement_statistics_povm_density_matrix_zero_probability_branch_s0_5():
    rho = basis(2, 0).proj()
    operators = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed, probabilities = measurement_statistics_povm(rho, operators)
    np.testing.assert_allclose(probabilities, [1.0, 0.0], atol=1e-13)
    assert (collapsed[0] - rho).norm() < 1e-13
    assert collapsed[1] is None

def test_measurement_statistics_povm_rejects_invalid_inputs_and_incomplete_sets_s0_6():
    state = basis(2, 0)
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(state, [qeye(2) / np.sqrt(2)])
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_povm(state, [qeye(3)])
    with pytest.raises(ValueError, match='dims should match'):
        measurement_statistics_povm(state.proj(), [qeye(3)])
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_povm(np.array([1.0, 0.0]), [qeye(2)])
    with pytest.raises(ValueError, match='all operators or all kets'):
        measurement_statistics_povm(state, [basis(2, 0), basis(2, 1).proj()])

def test_measurement_statistics_observable_qubit_ket_and_density_matrix_s0_7():
    state = np.sqrt(0.65) * basis(2, 0) + 1j * np.sqrt(0.35) * basis(2, 1)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz())
    np.testing.assert_allclose(values, [-1.0, 1.0], atol=1e-13)
    np.testing.assert_allclose(probabilities, [0.35, 0.65], atol=1e-13)
    assert (projectors[0] - basis(2, 1).proj()).norm() < 1e-13
    assert (projectors[1] - basis(2, 0).proj()).norm() < 1e-13
    assert (projectors[0] * projectors[1]).norm() < 1e-13
    assert (projectors[0] + projectors[1] - qeye(2)).norm() < 1e-13
    rho = Qobj([[0.65, 0.12 + 0.07j], [0.12 - 0.07j, 0.35]])
    dm_values, dm_projectors, dm_probabilities = measurement_statistics_observable(rho, sigmaz())
    np.testing.assert_allclose(dm_values, [-1.0, 1.0], atol=1e-13)
    np.testing.assert_allclose(dm_probabilities, [0.35, 0.65], atol=1e-13)
    assert (dm_projectors[0] - basis(2, 1).proj()).norm() < 1e-13
    assert (dm_projectors[1] - basis(2, 0).proj()).norm() < 1e-13

def test_measurement_statistics_observable_omits_zero_probability_eigenvalues_s0_8():
    values, projectors, probabilities = measurement_statistics_observable(basis(2, 0), sigmaz())
    np.testing.assert_allclose(values, [1.0], atol=1e-13)
    np.testing.assert_allclose(probabilities, [1.0], atol=1e-13)
    assert len(projectors) == 1
    assert (projectors[0] - basis(2, 0).proj()).norm() < 1e-13

def test_measurement_statistics_observable_groups_degenerate_composite_subspaces_s0_9():
    operator = tensor(sigmaz(), qeye(2))
    state = np.sqrt(0.1) * tensor(basis(2, 0), basis(2, 0)) + 1j * np.sqrt(0.3) * tensor(basis(2, 0), basis(2, 1)) + np.sqrt(0.2) * tensor(basis(2, 1), basis(2, 0)) + np.exp(0.4j) * np.sqrt(0.4) * tensor(basis(2, 1), basis(2, 1))
    values, projectors, probabilities = measurement_statistics_observable(state, operator)
    expected_minus = tensor(basis(2, 1).proj(), qeye(2))
    expected_plus = tensor(basis(2, 0).proj(), qeye(2))
    identity = tensor(qeye(2), qeye(2))
    np.testing.assert_allclose(values, [-1.0, 1.0], atol=1e-13)
    np.testing.assert_allclose(probabilities, [0.6, 0.4], atol=1e-13)
    assert (projectors[0] - expected_minus).norm() < 1e-13
    assert (projectors[1] - expected_plus).norm() < 1e-13
    assert (projectors[0] + projectors[1] - identity).norm() < 1e-13
    assert (projectors[0] * projectors[1]).norm() < 1e-13
    assert (projectors[0] ** 2 - projectors[0]).norm() < 1e-13
    assert (projectors[1] ** 2 - projectors[1]).norm() < 1e-13

def test_measurement_statistics_observable_tolerance_controls_degeneracy_grouping_s0_10():
    separation = 5e-07
    operator = Qobj(np.diag([0.0, separation]))
    state = np.sqrt(0.25) * basis(2, 0) + 1j * np.sqrt(0.75) * basis(2, 1)
    grouped_values, grouped_projectors, grouped_probabilities = measurement_statistics_observable(state, operator, tol=1e-06)
    np.testing.assert_allclose(grouped_values, [separation / 2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(grouped_probabilities, [1.0], atol=1e-13)
    assert len(grouped_projectors) == 1
    assert (grouped_projectors[0] - qeye(2)).norm() < 1e-13
    split_values, split_projectors, split_probabilities = measurement_statistics_observable(state, operator, tol=1e-08)
    np.testing.assert_allclose(split_values, [0.0, separation], rtol=0, atol=1e-15)
    np.testing.assert_allclose(split_probabilities, [0.25, 0.75], atol=1e-13)
    assert (split_projectors[0] - basis(2, 0).proj()).norm() < 1e-13
    assert (split_projectors[1] - basis(2, 1).proj()).norm() < 1e-13

def test_measurement_statistics_observable_rejects_invalid_inputs_s0_11():
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(basis(2, 0), np.eye(2))
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([1.0, 0.0]), sigmaz())
    with pytest.raises(ValueError, match='all operators or all kets'):
        measurement_statistics_observable(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(basis(2, 0).dag(), sigmaz())
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_observable(basis(2, 0), qeye(3))
    with pytest.raises(ValueError, match='dims should match'):
        measurement_statistics_observable(basis(2, 0).proj(), qeye(3))

def test_nonhermitian_density_matrix_with_complex_probability_is_rejected_s0_12():
    nonhermitian_state = Qobj([[0.5, 1j], [0.0, 0.5]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(nonhermitian_state, sigmax())
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(nonhermitian_state, [plus.proj(), minus.proj()])

def test_measure_observable_ket_uses_probabilities_and_returns_normalized_collapse_s0_13(monkeypatch):
    state = np.sqrt(0.7) * basis(2, 0) + np.exp(0.4j) * np.sqrt(0.3) * basis(2, 1)

    def choose(outcome_count, p):
        assert outcome_count == 2
        np.testing.assert_allclose(p, [0.3, 0.7], atol=1e-13)
        assert sum(p) == pytest.approx(1.0, abs=1e-13)
        return 0
    monkeypatch.setattr(np.random, 'choice', choose)
    value, collapsed = measure_observable(state, sigmaz())
    assert value == pytest.approx(-1.0, abs=1e-13)
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-13)
    assert (collapsed.proj() - basis(2, 1).proj()).norm() < 1e-13

def test_measure_observable_density_matrix_uses_luders_update_s0_14(monkeypatch):
    rho = Qobj([[0.65, 0.1 + 0.05j], [0.1 - 0.05j, 0.35]])

    def choose(outcome_count, p):
        assert outcome_count == 2
        np.testing.assert_allclose(p, [0.35, 0.65], atol=1e-13)
        return 1
    monkeypatch.setattr(np.random, 'choice', choose)
    value, collapsed = measure_observable(rho, sigmaz())
    assert value == pytest.approx(1.0, abs=1e-13)
    assert (collapsed - basis(2, 0).proj()).norm() < 1e-13
    assert collapsed.tr() == pytest.approx(1.0, abs=1e-13)
    assert collapsed.isherm
    assert np.min(collapsed.eigenenergies()) >= -1e-13

def test_measure_povm_selects_requested_generalized_measurement_outcome_s0_15(monkeypatch):
    state = np.sqrt(0.4) * basis(2, 0) + 1j * np.sqrt(0.6) * basis(2, 1)
    m0 = Qobj(np.diag([np.sqrt(0.8), np.sqrt(0.25)]))
    m1 = Qobj(np.diag([np.sqrt(0.2), np.sqrt(0.75)]))
    operators = [m0, m1]
    expected_probabilities = [0.47, 0.53]
    expected_state = m1 * state / np.sqrt(expected_probabilities[1])

    def choose(outcome_count, p):
        assert outcome_count == 2
        np.testing.assert_allclose(p, expected_probabilities, atol=1e-13)
        return 1
    monkeypatch.setattr(np.random, 'choice', choose)
    index, collapsed = measure_povm(state, operators)
    assert index == 1
    assert (collapsed - expected_state).norm() < 1e-13
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-13)

def test_measurement_statistics_dispatches_observable_and_povm_calls_s0_16():
    state = np.sqrt(0.4) * basis(2, 0) + np.exp(0.2j) * np.sqrt(0.6) * basis(2, 1)
    projectors = [basis(2, 0).proj(), basis(2, 1).proj()]
    dispatched_values, dispatched_projectors, dispatched_probabilities = measurement_statistics(state, sigmaz())
    direct_values, direct_projectors, direct_probabilities = measurement_statistics_observable(state, sigmaz())
    np.testing.assert_allclose(dispatched_values, direct_values, atol=1e-13)
    np.testing.assert_allclose(dispatched_probabilities, direct_probabilities, atol=1e-13)
    for dispatched, direct in zip(dispatched_projectors, direct_projectors):
        assert (dispatched - direct).norm() < 1e-13
    dispatched_states, dispatched_povm_probabilities = measurement_statistics(state, projectors)
    direct_states, direct_povm_probabilities = measurement_statistics_povm(state, projectors)
    np.testing.assert_allclose(dispatched_povm_probabilities, direct_povm_probabilities, atol=1e-13)
    for dispatched, direct in zip(dispatched_states, direct_states):
        assert (dispatched - direct).norm() < 1e-13

def test_measure_dispatches_observable_and_povm_calls_s0_17(monkeypatch):
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    projectors = [basis(2, 0).proj(), basis(2, 1).proj()]
    supplied_probabilities = []

    def choose(outcome_count, p):
        assert outcome_count == 2
        supplied_probabilities.append(np.asarray(p, dtype=float))
        return 0
    monkeypatch.setattr(np.random, 'choice', choose)
    observable_value, observable_state = measure(state, sigmaz())
    povm_index, povm_state = measure(state, projectors)
    assert observable_value == pytest.approx(-1.0, abs=1e-13)
    assert (observable_state.proj() - basis(2, 1).proj()).norm() < 1e-13
    assert povm_index == 0
    assert (povm_state.proj() - basis(2, 0).proj()).norm() < 1e-13
    assert len(supplied_probabilities) == 2
    np.testing.assert_allclose(supplied_probabilities[0], [0.5, 0.5], atol=1e-13)
    np.testing.assert_allclose(supplied_probabilities[1], [0.5, 0.5], atol=1e-13)
