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

# === Segment 1 ===
import importlib
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmaz, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm
measurement_module = importlib.import_module('qutip.measurement')

def test_qsc_r1_density_povm_sandwich_uses_kraus_adjoint_s1_1():
    rng = np.random.default_rng(73)
    unitaries = []
    for _ in range(2):
        z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(z)
        unitaries.append(q * (np.diag(r) / np.abs(np.diag(r))))
    m0 = unitaries[0] @ np.diag(np.sqrt([0.81, 0.34]))
    m1 = unitaries[1] @ np.diag(np.sqrt([0.19, 0.66]))
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    assert abs(rho[0, 1].imag) > 0.001
    assert np.linalg.norm(m0 - m0.conj().T) > 0.2
    assert np.linalg.norm(m1 - m1.conj().T) > 0.2
    np.testing.assert_allclose(m0.conj().T @ m0 + m1.conj().T @ m1, np.eye(2), rtol=1e-12, atol=1e-12)
    expected_unnormalized = [m0 @ rho @ m0.conj().T, m1 @ rho @ m1.conj().T]
    wrong_without_adjoint = [m0 @ rho @ m0, m1 @ rho @ m1]
    assert all((np.linalg.norm(correct - wrong) > 0.1 for correct, wrong in zip(expected_unnormalized, wrong_without_adjoint)))
    expected_probabilities = np.array([np.trace(state).real for state in expected_unnormalized])
    collapsed, probabilities = measurement_statistics_povm(Qobj(rho), [Qobj(m0), Qobj(m1)])
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=1e-12, atol=1e-12)
    for result, unnormalized, probability in zip(collapsed, expected_unnormalized, expected_probabilities):
        expected = unnormalized / probability
        np.testing.assert_allclose(result.full(), expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(result.full(), result.full().conj().T, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(np.trace(result.full()), 1.0, rtol=1e-11, atol=1e-12)

def test_qsc_r1_complex_ket_povm_elements_are_converted_to_projectors_s1_2():
    rng = np.random.default_rng(101)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    unitary, r = np.linalg.qr(z)
    unitary = unitary * (np.diag(r) / np.abs(np.diag(r)))
    psi = np.array([0.31, 0.47 * np.exp(0.37j), np.sqrt(1 - 0.31 ** 2 - 0.47 ** 2) * np.exp(-0.83j)], dtype=complex)
    povm_kets = [Qobj(unitary[:, [index]]) for index in range(3)]
    collapsed, probabilities = measurement_statistics_povm(Qobj(psi[:, None]), povm_kets)
    amplitudes = unitary.conj().T @ psi
    expected_probabilities = np.abs(amplitudes) ** 2
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=1e-12, atol=1e-12)
    for index, state in enumerate(collapsed):
        expected_projector = np.outer(unitary[:, index], unitary[:, index].conj())
        np.testing.assert_allclose(state.proj().full(), expected_projector, rtol=1e-10, atol=1e-11)

def test_qsc_r1_observable_statistics_match_complex_eigendecomposition_s1_3():
    observable = np.array([[0.3, 0.7 - 0.4j], [0.7 + 0.4j, -0.2]], dtype=complex)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    eigenvalues, eigenvectors = np.linalg.eigh(observable)
    expected_projectors = [np.outer(eigenvectors[:, i], eigenvectors[:, i].conj()) for i in range(2)]
    expected_ket_probabilities = [np.vdot(psi, projector @ psi).real for projector in expected_projectors]
    values, projectors, probabilities = measurement_statistics_observable(Qobj(psi[:, None]), Qobj(observable))
    np.testing.assert_allclose(values, eigenvalues, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(probabilities, expected_ket_probabilities, rtol=1e-11, atol=1e-12)
    for result, expected in zip(projectors, expected_projectors):
        np.testing.assert_allclose(result.full(), expected, rtol=1e-10, atol=1e-11)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    expected_dm_probabilities = [np.trace(projector @ rho).real for projector in expected_projectors]
    dm_values, dm_projectors, dm_probabilities = measurement_statistics_observable(Qobj(rho), Qobj(observable))
    np.testing.assert_allclose(dm_values, eigenvalues, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(dm_probabilities, expected_dm_probabilities, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.sum(dm_probabilities), 1.0, rtol=1e-12, atol=1e-12)
    for result, expected in zip(dm_projectors, expected_projectors):
        np.testing.assert_allclose(result.full(), expected, rtol=1e-10, atol=1e-11)

def test_qsc_r1_degenerate_complex_observable_groups_entire_eigenspaces_s1_4():
    rng = np.random.default_rng(143)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    unitary, r = np.linalg.qr(z)
    unitary = unitary * (np.diag(r) / np.abs(np.diag(r)))
    observable = unitary @ np.diag([1.0, 1.0, 3.0]) @ unitary.conj().T
    psi = np.array([0.5, 0.4 * np.exp(0.71j), np.sqrt(0.59) * np.exp(-0.29j)], dtype=complex)
    expected_low = unitary[:, :2] @ unitary[:, :2].conj().T
    expected_high = np.outer(unitary[:, 2], unitary[:, 2].conj())
    expected_probabilities = [np.vdot(psi, expected_low @ psi).real, np.vdot(psi, expected_high @ psi).real]
    values, projectors, probabilities = measurement_statistics_observable(Qobj(psi[:, None]), Qobj(observable))
    np.testing.assert_allclose(values, [1.0, 3.0], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(projectors[0].full(), expected_low, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(projectors[1].full(), expected_high, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(projectors[0].full() @ projectors[1].full(), np.zeros((3, 3)), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(projectors[0].full() + projectors[1].full(), np.eye(3), rtol=1e-09, atol=1e-10)

def test_qsc_r1_zero_probability_outcomes_are_reported_without_invalid_states_s1_5():
    ket = basis(2, 0)
    density = ket.proj()
    p0 = ket.proj()
    p1 = basis(2, 1).proj()
    ket_states, ket_probabilities = measurement_statistics_povm(ket, [p0, p1], tol=1e-10)
    np.testing.assert_allclose(ket_probabilities, [1.0, 0.0], atol=0)
    np.testing.assert_allclose(ket_states[0].full(), ket.full(), atol=0)
    assert ket_states[1] is None
    dm_states, dm_probabilities = measurement_statistics_povm(density, [p0, p1], tol=1e-10)
    np.testing.assert_allclose(dm_probabilities, [1.0, 0.0], atol=0)
    np.testing.assert_allclose(dm_states[0].full(), density.full(), atol=0)
    assert dm_states[1] is None
    values, projectors, probabilities = measurement_statistics_observable(ket, sigmaz(), tol=1e-10)
    np.testing.assert_allclose(values, [1.0], atol=0)
    np.testing.assert_allclose(probabilities, [1.0], atol=0)
    np.testing.assert_allclose(projectors[0].full(), p0.full(), atol=0)

def test_qsc_r1_nonhermitian_density_matrix_rejects_complex_probabilities_s1_6():
    nonhermitian_density = Qobj(np.array([[0.5, 0.2j], [0.0, 0.5]], dtype=complex))
    p_minus = Qobj(0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=complex))
    p_plus = Qobj(0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=complex))
    expected_complex_probability = np.trace(p_minus.full() @ nonhermitian_density.full())
    np.testing.assert_allclose(expected_complex_probability, 0.5 - 0.1j, atol=1e-12)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(nonhermitian_density, [p_minus, p_plus])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(nonhermitian_density, sigmax())

def test_qsc_r1_measurement_sampling_and_dispatch_return_exact_collapsed_states_s1_7(monkeypatch):
    psi_array = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(psi_array[:, None])
    p0 = basis(2, 0).proj()
    p1 = basis(2, 1).proj()
    p_minus = 0.5 * (qeye(2) - sigmax())
    p_plus = 0.5 * (qeye(2) + sigmax())
    x_expectation = 2 * np.real(np.conj(psi_array[0]) * psi_array[1])
    expected_x_probabilities = np.array([(1 - x_expectation) / 2, (1 + x_expectation) / 2])
    expected_z_probabilities = np.array([0.36, 0.64])
    dispatch_values, dispatch_projectors, dispatch_probabilities = measurement_statistics(psi, sigmax())
    np.testing.assert_allclose(dispatch_values, [-1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(dispatch_probabilities, expected_x_probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dispatch_projectors[0].full(), p_minus.full(), atol=1e-12)
    np.testing.assert_allclose(dispatch_projectors[1].full(), p_plus.full(), atol=1e-12)
    dispatch_states, dispatch_povm_probabilities = measurement_statistics(psi, [p0, p1])
    np.testing.assert_allclose(dispatch_povm_probabilities, expected_z_probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dispatch_states[0].proj().full(), p0.full(), atol=1e-12)
    np.testing.assert_allclose(dispatch_states[1].proj().full(), p1.full(), atol=1e-12)
    selected_indices = iter([1, 1, 0, 0, 0])
    observed_probability_vectors = []

    def deterministic_choice(number_of_outcomes, p):
        probabilities = np.asarray(p, dtype=float)
        assert number_of_outcomes == len(probabilities)
        np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=1e-12, atol=1e-12)
        observed_probability_vectors.append(probabilities)
        return next(selected_indices)
    monkeypatch.setattr(measurement_module.np.random, 'choice', deterministic_choice)
    value, observable_state = measure_observable(psi, sigmax())
    np.testing.assert_allclose(value, 1.0, atol=1e-12)
    np.testing.assert_allclose(observable_state.proj().full(), p_plus.full(), atol=1e-12)
    index, povm_state = measure_povm(psi, [p0, p1])
    assert index == 1
    np.testing.assert_allclose(povm_state.proj().full(), p1.full(), atol=1e-12)
    dispatched_value, dispatched_observable_state = measure(psi, sigmax())
    np.testing.assert_allclose(dispatched_value, -1.0, atol=1e-12)
    np.testing.assert_allclose(dispatched_observable_state.proj().full(), p_minus.full(), atol=1e-12)
    dispatched_index, dispatched_povm_state = measure(psi, [p0, p1])
    assert dispatched_index == 0
    np.testing.assert_allclose(dispatched_povm_state.proj().full(), p0.full(), atol=1e-12)
    rho_array = np.array([[0.55, 0.1 + 0.12j], [0.1 - 0.12j, 0.45]], dtype=complex)
    rho = Qobj(rho_array)
    expected_probability = np.trace(p_minus.full() @ rho_array).real
    expected_density = p_minus.full() @ rho_array @ p_minus.full() / expected_probability
    dm_value, dm_state = measure_observable(rho, sigmax())
    np.testing.assert_allclose(dm_value, -1.0, atol=1e-12)
    np.testing.assert_allclose(dm_state.full(), expected_density, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(observed_probability_vectors[0], expected_x_probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(observed_probability_vectors[1], expected_z_probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(observed_probability_vectors[2], expected_x_probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(observed_probability_vectors[3], expected_z_probabilities, rtol=1e-12, atol=1e-12)

def test_qsc_r1_public_input_validation_rejects_invalid_types_dims_and_povms_s1_8():
    psi = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(psi, np.eye(2))
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([1.0, 0.0]), sigmaz())
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(psi, basis(2, 0))
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(psi.dag(), sigmaz())
    composite_ket = tensor(basis(2, 0), basis(2, 1))
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        measurement_statistics_observable(composite_ket, qeye(4))
    composite_density = composite_ket.proj()
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(composite_density, qeye(4))
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(psi, [0.5 * qeye(2)])
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_povm(psi, [basis(2, 0), basis(2, 1).proj()])

# === Segment 2 ===
import importlib
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmaz, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm
measurement_module = importlib.import_module('qutip.measurement')

def test_qsc_r1_povm_completeness_uses_adjoint_for_complex_kraus_operators_s2_1():
    rng = np.random.default_rng(42)
    z0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q0, r0 = np.linalg.qr(z0)
    u0 = q0 * (np.diag(r0) / np.abs(np.diag(r0)))
    z1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q1, r1 = np.linalg.qr(z1)
    u1 = q1 * (np.diag(r1) / np.abs(np.diag(r1)))
    effect0 = np.diag(np.sqrt([0.78, 0.23]))
    effect1 = np.diag(np.sqrt([0.22, 0.77]))
    m0 = u0 @ effect0
    m1 = u1 @ effect1
    assert np.linalg.norm(m0 - m0.conj().T) > 0.5
    assert np.linalg.norm(m1 - m1.conj().T) > 0.5
    np.testing.assert_allclose(m0.conj().T @ m0 + m1.conj().T @ m1, np.eye(2), rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(m0 @ m0 + m1 @ m1 - np.eye(2)) > 0.5
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    transformed = [m0 @ psi, m1 @ psi]
    expected_probabilities = np.array([np.vdot(vector, vector).real for vector in transformed])
    np.testing.assert_allclose(expected_probabilities, [0.428, 0.572], rtol=1e-12, atol=1e-12)
    collapsed, probabilities = measurement_statistics_povm(Qobj(psi[:, None]), [Qobj(m0), Qobj(m1)])
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    for result, vector, probability in zip(collapsed, transformed, expected_probabilities):
        expected_normalized = vector / np.sqrt(probability)
        result_vec = result.full().ravel()
        np.testing.assert_allclose(np.outer(result_vec, result_vec.conj()), np.outer(expected_normalized, expected_normalized.conj()), rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmaz
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_qsc_r2_observable_coerces_sub_tolerance_imaginary_probabilities_s3_1():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho_exact = a @ a.conj().T
    rho_exact /= np.trace(rho_exact)
    tol = 1e-06
    epsilon = 2e-08
    rho_perturbed = rho_exact.copy()
    rho_perturbed[0, 0] += 1j * epsilon
    rho_perturbed[1, 1] -= 1j * epsilon
    state = Qobj(rho_perturbed)
    assert np.linalg.norm(rho_perturbed - rho_perturbed.conj().T) > 1e-08
    np.testing.assert_allclose(np.trace(rho_perturbed), 1.0, atol=1e-14)
    expected_values = np.array([-1.0, 1.0])
    expected_projectors = [np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex), np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)]
    expected_probabilities = np.array([rho_exact[1, 1].real, rho_exact[0, 0].real])
    for values, projectors, probabilities in (measurement_statistics_observable(state, sigmaz(), tol=tol), measurement_statistics(state, sigmaz(), tol=tol)):
        np.testing.assert_allclose(values, expected_values, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
        assert all((not np.iscomplexobj(probability) for probability in probabilities))
        for projector, expected in zip(projectors, expected_projectors):
            np.testing.assert_allclose(projector.full(), expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(projector.full() @ projector.full(), projector.full(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_povm_dm_coerces_sub_tolerance_imaginary_probabilities_s3_2():
    rng = np.random.default_rng(43)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho_exact = a @ a.conj().T
    rho_exact /= np.trace(rho_exact)
    tol = 1e-06
    epsilon = 2e-08
    rho_perturbed = rho_exact.copy()
    rho_perturbed[0, 0] += 1j * epsilon
    rho_perturbed[1, 1] -= 1j * epsilon
    state = Qobj(rho_perturbed)
    m0 = np.diag(np.sqrt([0.8, 0.3])).astype(complex)
    m1 = np.diag(np.sqrt([0.2, 0.7])).astype(complex)
    operators = [Qobj(m0), Qobj(m1)]
    np.testing.assert_allclose(m0.conj().T @ m0 + m1.conj().T @ m1, np.eye(2), rtol=1e-12, atol=1e-12)
    expected_unnormalized = [matrix @ rho_perturbed @ matrix.conj().T for matrix in (m0, m1)]
    complex_traces = [np.trace(matrix) for matrix in expected_unnormalized]
    assert all((0.0 < abs(trace.imag) < tol for trace in complex_traces))
    expected_probabilities = np.array([trace.real for trace in complex_traces])
    expected_states = [matrix / probability for matrix, probability in zip(expected_unnormalized, expected_probabilities)]
    collapsed_states, probabilities = measurement_statistics_povm(state, operators, tol=tol)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
    assert all((not np.iscomplexobj(probability) for probability in probabilities))
    for collapsed, expected in zip(collapsed_states, expected_states):
        assert collapsed is not None
        np.testing.assert_allclose(collapsed.full(), expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(collapsed.full() * np.trace(expected), expected * np.trace(collapsed.full()), rtol=1e-12, atol=1e-12)

def test_qsc_r2_measurement_rejects_above_tolerance_nonhermiticity_s3_3():
    rng = np.random.default_rng(44)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    tol = 1e-06
    epsilon = 0.0002
    rho[0, 0] += 1j * epsilon
    rho[1, 1] -= 1j * epsilon
    state = Qobj(rho)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, sigmaz(), tol=tol)
    m0 = Qobj(np.diag(np.sqrt([0.8, 0.3])))
    m1 = Qobj(np.diag(np.sqrt([0.2, 0.7])))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(state, [m0, m1], tol=tol)

def test_qsc_r2_degenerate_observable_projectors_are_basis_covariant_s3_4():
    psi = np.array([0.31, 0.52 * np.exp(0.37j), 0.79 * np.exp(-0.73j)], dtype=complex)
    psi /= np.linalg.norm(psi)
    observable_data = np.diag([2.0, 2.0, -1.0]).astype(complex)
    state = Qobj(psi)
    observable = Qobj(observable_data)
    values, projectors, probabilities = measurement_statistics_observable(state, observable, tol=1e-08)
    expected_values = np.array([-1.0, 2.0])
    expected_projectors = [np.diag([0.0, 0.0, 1.0]), np.diag([1.0, 1.0, 0.0])]
    expected_probabilities = np.array([abs(psi[2]) ** 2, abs(psi[0]) ** 2 + abs(psi[1]) ** 2])
    np.testing.assert_allclose(values, expected_values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
    for value, projector, expected in zip(values, projectors, expected_projectors):
        projector_data = projector.full()
        np.testing.assert_allclose(projector_data, expected, rtol=1e-12, atol=1e-12)
        assert np.linalg.norm(observable_data @ projector_data - value * projector_data) < 1e-10
    rng = np.random.default_rng(45)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    unitary, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    unitary = unitary * phases
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(3), rtol=1e-12, atol=1e-12)
    rotated_state = Qobj(unitary @ psi)
    rotated_observable_data = unitary @ observable_data @ unitary.conj().T
    rotated_observable = Qobj(rotated_observable_data)
    rotated_values, rotated_projectors, rotated_probabilities = measurement_statistics_observable(rotated_state, rotated_observable, tol=1e-08)
    np.testing.assert_allclose(rotated_values, expected_values, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rotated_probabilities, expected_probabilities, rtol=1e-10, atol=1e-10)
    for value, projector, expected in zip(rotated_values, rotated_projectors, expected_projectors):
        expected_rotated = unitary @ expected @ unitary.conj().T
        projector_data = projector.full()
        np.testing.assert_allclose(projector_data, expected_rotated, rtol=1e-09, atol=1e-10)
        assert np.linalg.norm(rotated_observable_data @ projector_data - value * projector_data) < 1e-09

def test_qsc_r2_povm_ket_and_density_matrix_paths_match_numpy_oracle_s3_5():
    rng = np.random.default_rng(46)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    unitary, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    unitary = unitary * phases
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi)
    density_matrix = ket.proj()
    d0 = np.diag(np.sqrt([0.73, 0.21]))
    d1 = np.diag(np.sqrt([0.27, 0.79]))
    m0 = d0 @ unitary
    m1 = d1 @ unitary
    operators = [Qobj(m0), Qobj(m1)]
    np.testing.assert_allclose(m0.conj().T @ m0 + m1.conj().T @ m1, np.eye(2), rtol=1e-12, atol=1e-12)
    ket_states, ket_probabilities = measurement_statistics_povm(ket, operators)
    dm_states, dm_probabilities = measurement_statistics_povm(density_matrix, operators)
    routed_states, routed_probabilities = measurement_statistics(ket, operators)
    expected_probabilities = []
    expected_projectors = []
    for matrix in (m0, m1):
        output = matrix @ psi
        probability = np.vdot(output, output).real
        expected_probabilities.append(probability)
        expected_projectors.append(np.outer(output, output.conj()) / probability)
    np.testing.assert_allclose(ket_probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dm_probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(routed_probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sum(ket_probabilities), 1.0, atol=1e-12)
    for ket_state, dm_state, routed_state, expected in zip(ket_states, dm_states, routed_states, expected_projectors):
        ket_vector = ket_state.full()
        routed_vector = routed_state.full()
        np.testing.assert_allclose(ket_vector @ ket_vector.conj().T, expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(dm_state.full(), expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(routed_vector @ routed_vector.conj().T, expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(np.trace(dm_state.full()), 1.0, atol=1e-12)

def test_qsc_r2_measure_and_dispatch_are_exact_for_deterministic_outcomes_s3_6(monkeypatch):
    observed_distributions = []

    def choose_unique_supported_outcome(number_of_outcomes, p):
        probabilities = np.asarray(p, dtype=float)
        np.testing.assert_allclose(probabilities.sum(), 1.0, atol=1e-12)
        supported = np.flatnonzero(probabilities > 0.0)
        assert supported.size == 1
        assert number_of_outcomes == probabilities.size
        observed_distributions.append(probabilities.copy())
        return int(supported[0])
    monkeypatch.setattr(np.random, 'choice', choose_unique_supported_outcome)
    ket = basis(2, 0)
    expected_projector = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    for value, collapsed in (measure_observable(ket, sigmaz()), measure(ket, sigmaz())):
        np.testing.assert_allclose(value, 1.0, atol=1e-12)
        vector = collapsed.full()
        np.testing.assert_allclose(vector @ vector.conj().T, expected_projector, rtol=1e-12, atol=1e-12)
    p0 = basis(2, 0).proj()
    p1 = basis(2, 1).proj()
    for index, collapsed in (measure_povm(ket, [p0, p1]), measure(ket, [p0, p1])):
        assert index == 0
        vector = collapsed.full()
        np.testing.assert_allclose(vector @ vector.conj().T, expected_projector, rtol=1e-12, atol=1e-12)
    assert len(observed_distributions) == 4
    np.testing.assert_allclose(observed_distributions[0], [1.0], atol=1e-12)
    np.testing.assert_allclose(observed_distributions[1], [1.0], atol=1e-12)
    np.testing.assert_allclose(observed_distributions[2], [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(observed_distributions[3], [1.0, 0.0], atol=1e-12)

def test_qsc_r2_measurement_input_and_completeness_contracts_s3_7():
    ket = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(ket, np.eye(2))
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([1.0, 0.0]), sigmaz())
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_observable(ket, qeye(3))
    incomplete_operator = 0.5 * qeye(2)
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(ket, [incomplete_operator])
