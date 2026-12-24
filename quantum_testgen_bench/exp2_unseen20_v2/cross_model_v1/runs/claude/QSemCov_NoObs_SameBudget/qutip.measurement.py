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
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmaz, sigmay, tensor, expect
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _complex_ket(d=3, seed=42):
    """I1: normalized vector with distinct magnitudes and nontrivial phases."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    if np.all(np.abs(np.imag(v)) < 1e-12):
        v = v + 1j * 0.37 * v[::-1]
        v = v / np.linalg.norm(v)
    return Qobj(v)

def _complex_dm(d=3, seed=7):
    """I2: Hermitian PSD Tr=1 density matrix with complex off-diagonals."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _projector_ket(psi):
    return psi * psi.dag()

def _unitary_povm_ops(d=3, seed=123):
    """Genuine POVM: E_i = U_i† ... built from random orthogonal projectors
    onto a fixed orthonormal basis rotated per outcome is complicated;
    simplest valid POVM is a rank-1 resolution of identity."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(Z)
    return [Qobj(np.outer(Q[:, i], Q[:, i].conj())) for i in range(d)]

def _pauli_z_povm_qubit():
    """Rank-1 projectors onto |0>,|1> in arbitrary complex basis."""
    psi0 = np.array([np.cos(0.37), np.sin(0.37) * np.exp(1j * np.pi / 5)])
    psi0 = psi0 / np.linalg.norm(psi0)
    psi1 = np.array([-np.conj(psi1 if False else 0.0), 1.0])
    psi1 = np.array([-psi0[1].conj(), psi0[0].conj()])
    psi1 = psi1 / np.linalg.norm(psi1)
    return [Qobj(np.outer(psi0, psi0.conj())), Qobj(np.outer(psi1, psi1.conj()))]

def test_qsc_noobs_r1_verify_input_type_errors_s1_1():
    ket = Qobj(basis(2, 0))
    op = sigmaz()
    with pytest.raises(TypeError):
        from qutip.measurement import _verify_input
        _verify_input('not a qobj', ket)
    with pytest.raises(TypeError):
        _verify_input(op, 'not a qobj')
    with pytest.raises(ValueError):
        _verify_input(ket, ket)
    with pytest.raises(ValueError):
        _verify_input(op, ket.dag())

def test_qsc_noobs_r1_verify_input_dim_mismatch_s1_2():
    from qutip.measurement import _verify_input
    ket3 = _complex_ket(3, seed=1)
    op4 = qeye(4)
    with pytest.raises(ValueError):
        _verify_input(op4, ket3)
    rho2 = _complex_dm(2, seed=2)
    rho3 = _complex_dm(3, seed=3)
    with pytest.raises(ValueError):
        _verify_input(rho3, rho2)

def test_qsc_noobs_r1_povm_accepts_ket_ops_s1_3():
    state = _complex_ket(2, seed=21)
    a = np.array([np.cos(0.3), np.sin(0.3) * np.exp(1j * 0.9)])
    a /= np.linalg.norm(a)
    b = np.array([-a[1].conj(), a[0].conj()])
    ops_ket = [Qobj(a), Qobj(b)]
    states, probs = measurement_statistics_povm(state, ops_ket)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-08, atol=1e-10)
    ref = [float(expect(Qobj(np.outer(x, x.conj())), state)) for x in (a, b)]
    np.testing.assert_allclose(probs, ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_povm_incomplete_raises_s1_4():
    state = basis(2, 0)
    ops = [Qobj(np.diag([1.0, 0.0]))]
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(state, ops)

def test_qsc_noobs_r1_povm_dm_pure_state_consistency_with_ket_s1_5():
    psi = _complex_ket(2, seed=55)
    ops = _pauli_z_povm_qubit()
    rho = psi * psi.dag()
    _, p_ket = measurement_statistics_povm(psi, ops)
    _, p_dm = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(p_ket, p_dm, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_observable_tol_filters_zero_prob_groups_s1_6():
    state = basis(2, 0)
    op = Qobj(np.diag([1.0, 2.0]))
    values, projectors, probs = measurement_statistics_observable(state, op, tol=1e-06)
    assert values == [1.0]
    assert probs == [1.0]

def test_qsc_noobs_r1_observable_complex_prob_dm_raises_s1_7():
    bad = Qobj(np.array([[1.0, 0.2j], [0.3, 1.0]]))
    op = sigmaz()
    bad2 = Qobj(np.array([[0.5, 0.4j], [0.1, 0.5]]))
    with pytest.raises(TypeError, match='non-hermitian'):
        measurement_statistics_observable(bad2, Qobj(np.array([[1.0, 0.3j], [-0.3j, 2.0]])))

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, expect, qeye, sigmay
from qutip.measurement import measurement_statistics_povm

def _complex_ket_s2(d=3, seed=42):
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=d) + 1j * rng.normal(size=d)
    vector /= np.linalg.norm(vector)
    return Qobj(vector)

def _complex_dm_s2(d=3, seed=7):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    return Qobj(rho)

def _unitary_povm_ops_s2(d=3, seed=123):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    unitary, _ = np.linalg.qr(matrix)
    return [Qobj(np.outer(unitary[:, i], unitary[:, i].conj())) for i in range(d)]

def _pauli_z_povm_qubit_s2():
    psi0 = np.array([np.cos(0.37), np.sin(0.37) * np.exp(1j * np.pi / 5)])
    psi0 /= np.linalg.norm(psi0)
    psi1 = np.array([-psi0[1].conj(), psi0[0].conj()])
    psi1 /= np.linalg.norm(psi1)
    return [Qobj(np.outer(psi0, psi0.conj())), Qobj(np.outer(psi1, psi1.conj()))]

def test_qsc_noobs_r1_povm_ket_probabilities_and_states_s2_1():
    d = 3
    state = _complex_ket_s2(d, seed=99)
    ops = _unitary_povm_ops_s2(d, seed=5)
    states, probs = measurement_statistics_povm(state, ops)
    probabilities = np.asarray(probs, dtype=float)
    assert len(states) == d
    assert probabilities.shape == (d,)
    reference_probabilities = []
    for effect in ops:
        probability = complex(expect(effect, state))
        np.testing.assert_allclose(probability.imag, 0.0, atol=1e-12)
        reference_probabilities.append(probability.real)
    np.testing.assert_allclose(probabilities, reference_probabilities, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probabilities.sum(), 1.0, rtol=1e-08, atol=1e-10)
    y01_matrix = np.zeros((d, d), dtype=complex)
    y01_matrix[0, 1] = -1j
    y01_matrix[1, 0] = 1j
    y01 = Qobj(y01_matrix)
    for effect, collapsed, probability in zip(ops, states, probabilities):
        assert probability > 0.0
        assert collapsed.isket
        np.testing.assert_allclose(collapsed.overlap(collapsed), 1.0, rtol=1e-08, atol=1e-09)
        unnormalized_reference = effect * state
        reference = unnormalized_reference / np.sqrt(probability)
        np.testing.assert_allclose((collapsed * collapsed.dag()).full(), (reference * reference.dag()).full(), rtol=1e-06, atol=1e-08)
        np.testing.assert_allclose(expect(y01, collapsed), expect(y01, reference), rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r1_povm_ket_tol_suppresses_small_prob_s2_2():
    state = basis(2, 0)
    ops = [Qobj(np.array([[0, 0], [0, 1]])), Qobj(np.array([[1, 0], [0, 0]]))]
    states, probs = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(np.asarray(probs, dtype=float), [0.0, 1.0], rtol=1e-08, atol=1e-10)
    assert states[0] is None
    assert states[1] is not None
    assert states[1].isket
    np.testing.assert_allclose(states[1].overlap(states[1]), 1.0, atol=1e-10)
    np.testing.assert_allclose((states[1] * states[1].dag()).full(), (basis(2, 0) * basis(2, 0).dag()).full(), atol=1e-10)
    np.testing.assert_allclose(expect(sigmay(), states[1]), expect(sigmay(), basis(2, 0)), atol=1e-10)

def test_qsc_noobs_r1_povm_complex_incomplete_sums_identity_s2_3():
    theta = 0.61
    psi_a = np.array([np.cos(theta / 2), np.sin(theta / 2) * np.exp(1j * 1.1)])
    psi_a /= np.linalg.norm(psi_a)
    psi_b = np.array([-psi_a[1].conj(), psi_a[0].conj()])
    psi_b /= np.linalg.norm(psi_b)
    basis_matrix = np.column_stack((psi_a, psi_b))
    angle = 0.4
    rotation = np.array([[np.cos(angle) * np.exp(0.2j), -np.sin(angle) * np.exp(-0.7j)], [np.sin(angle) * np.exp(0.7j), np.cos(angle) * np.exp(-0.2j)]])
    unitary = basis_matrix @ rotation
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(2), rtol=1e-10, atol=1e-12)
    ops = [Qobj(np.outer(unitary[:, i], unitary[:, i].conj())) for i in range(2)]
    np.testing.assert_allclose(sum((effect.full() for effect in ops)), np.eye(2), rtol=1e-10, atol=1e-12)
    state = _complex_ket_s2(2, seed=77)
    states, probs = measurement_statistics_povm(state, ops)
    probabilities = np.asarray(probs, dtype=float)
    reference_probabilities = np.array([complex(expect(effect, state)).real for effect in ops])
    np.testing.assert_allclose(probabilities, reference_probabilities, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probabilities.sum(), 1.0, rtol=1e-08, atol=1e-10)
    for effect, collapsed, probability in zip(ops, states, probabilities):
        assert collapsed is not None
        reference = effect * state / np.sqrt(probability)
        np.testing.assert_allclose((collapsed * collapsed.dag()).full(), (reference * reference.dag()).full(), rtol=1e-06, atol=1e-08)
        np.testing.assert_allclose(expect(sigmay(), collapsed), expect(sigmay(), reference), rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r1_povm_dm_statistics_s2_4():
    rho = _complex_dm_s2(2, seed=31)
    ops = _pauli_z_povm_qubit_s2()
    states, probs = measurement_statistics_povm(rho, ops)
    probabilities = np.asarray(probs, dtype=float)
    np.testing.assert_allclose(probabilities.sum(), 1.0, rtol=1e-08, atol=1e-10)
    reference_probabilities = []
    for effect in ops:
        probability = np.trace(effect.full() @ rho.full())
        np.testing.assert_allclose(probability.imag, 0.0, atol=1e-12)
        reference_probabilities.append(probability.real)
    np.testing.assert_allclose(probabilities, reference_probabilities, rtol=1e-08, atol=1e-10)
    for collapsed, effect, probability in zip(states, ops, probabilities):
        assert collapsed.isoper
        assert not collapsed.issuper
        assert collapsed.isherm
        np.testing.assert_allclose(collapsed.tr(), 1.0, rtol=1e-08, atol=1e-10)
        eigenvalues = collapsed.eigenenergies()
        assert np.min(np.real(eigenvalues)) >= -1e-09
        np.testing.assert_allclose(np.imag(eigenvalues), 0.0, atol=1e-10)
        reference_state = effect * rho * effect.dag() / probability
        np.testing.assert_allclose(collapsed.full(), reference_state.full(), rtol=1e-06, atol=1e-09)

def test_qsc_noobs_r1_povm_dm_imaginary_probability_raises_s2_5():
    bad = Qobj(np.array([[1.0 + 0.25j, 1j], [0.5, 1.0]]))
    ops = [Qobj(np.array([[1, 0], [0, 0]])), Qobj(np.array([[0, 0], [0, 1]]))]
    np.testing.assert_allclose(sum(((op.dag() * op).full() for op in ops)), np.eye(2), atol=1e-12)
    first_probability = (ops[0] * bad * ops[0].dag()).tr()
    assert abs(complex(first_probability).imag) > 0.1
    with pytest.raises(TypeError):
        measurement_statistics_povm(bad, ops)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj
from qutip.measurement import measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_qsc_noobs_r2_povm_dm_coerces_sub_tolerance_complex_probabilities_s3_1():
    rng = np.random.default_rng(42)
    ginibre = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho_physical = ginibre @ ginibre.conj().T
    rho_physical /= np.trace(rho_physical)
    phase = 0.73
    amplitude_0 = np.sqrt(0.37)
    amplitude_1 = np.sqrt(0.63)
    ket_0 = np.array([amplitude_0, amplitude_1 * np.exp(1j * phase)], dtype=complex)
    ket_1 = np.array([-amplitude_1 * np.exp(-1j * phase), amplitude_0], dtype=complex)
    projector_arrays = [np.outer(ket_0, ket_0.conj()), np.outer(ket_1, ket_1.conj())]
    identity = np.eye(2, dtype=complex)
    np.testing.assert_allclose(projector_arrays[0] + projector_arrays[1], identity, rtol=1e-12, atol=1e-12)
    for projector in projector_arrays:
        np.testing.assert_allclose(projector @ projector, projector, rtol=1e-12, atol=1e-12)
    tol = 1e-05
    epsilon = tol / 4
    rho = rho_physical + 1j * epsilon * (projector_arrays[0] - projector_arrays[1])
    np.testing.assert_allclose(np.trace(rho), 1.0, rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(rho - rho.conj().T) > tol / 4
    state = Qobj(rho)
    operators = [Qobj(projector) for projector in projector_arrays]
    collapsed_states, probabilities = measurement_statistics_povm(state, operators, tol=tol)
    complex_probabilities = np.array([np.trace(projector @ rho @ projector) for projector in projector_arrays])
    np.testing.assert_allclose(complex_probabilities.imag, [epsilon, -epsilon], rtol=1e-08, atol=1e-12)
    expected_probabilities = complex_probabilities.real
    assert not np.iscomplexobj(np.asarray(probabilities))
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=1e-10, atol=1e-12)
    for index, (collapsed_state, projector) in enumerate(zip(collapsed_states, projector_arrays)):
        expected_unnormalized = projector @ rho @ projector
        expected_collapsed = expected_unnormalized / expected_probabilities[index]
        np.testing.assert_allclose(collapsed_state.full(), expected_collapsed, rtol=1e-08, atol=1e-10)
        np.testing.assert_allclose(np.real(np.trace(collapsed_state.full())), 1.0, rtol=1e-08, atol=1e-10)
        assert abs(np.imag(np.trace(collapsed_state.full()))) < tol
    dispatched_states, dispatched_probabilities = measurement_statistics(state, operators, tol=tol)
    np.testing.assert_allclose(dispatched_probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
    for index, dispatched_state in enumerate(dispatched_states):
        expected = projector_arrays[index] @ rho @ projector_arrays[index] / expected_probabilities[index]
        np.testing.assert_allclose(dispatched_state.full(), expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_observable_coerces_sub_tolerance_complex_probabilities_s3_2():
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    observable_array = 0.8 * pauli_x + 0.6 * pauli_y + 0.3 * pauli_z
    eigenvalue_magnitude = np.sqrt(0.8 ** 2 + 0.6 ** 2 + 0.3 ** 2)
    normalized_observable = observable_array / eigenvalue_magnitude
    expected_projectors = [(identity - normalized_observable) / 2, (identity + normalized_observable) / 2]
    expected_values = np.array([-eigenvalue_magnitude, eigenvalue_magnitude])
    rho_physical = (identity + 0.2 * pauli_x - 0.25 * pauli_y + 0.15 * pauli_z) / 2
    np.testing.assert_allclose(np.linalg.eigvalsh(rho_physical).sum(), 1.0, rtol=1e-12, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(rho_physical)) > 0
    tol = 1e-05
    epsilon = tol / 4
    rho = rho_physical + 1j * epsilon * normalized_observable
    state = Qobj(rho)
    observable = Qobj(observable_array)
    values, projectors, probabilities = measurement_statistics_observable(state, observable, tol=tol)
    expected_complex_probabilities = np.array([np.trace(projector @ rho) for projector in expected_projectors])
    np.testing.assert_allclose(expected_complex_probabilities.imag, [-epsilon, epsilon], rtol=1e-08, atol=1e-12)
    expected_probabilities = expected_complex_probabilities.real
    np.testing.assert_allclose(values, expected_values, rtol=1e-10, atol=1e-12)
    assert not np.iscomplexobj(np.asarray(probabilities))
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=1e-10, atol=1e-12)
    for returned, expected in zip(projectors, expected_projectors):
        np.testing.assert_allclose(returned.full(), expected, rtol=1e-08, atol=1e-10)
        np.testing.assert_allclose(returned.full() @ returned.full(), returned.full(), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(projectors[0].full() + projectors[1].full(), identity, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(projectors[0].full() @ projectors[1].full(), np.zeros((2, 2), dtype=complex), rtol=1e-08, atol=1e-10)
    dispatched_values, dispatched_projectors, dispatched_probabilities = measurement_statistics(state, observable, tol=tol)
    np.testing.assert_allclose(dispatched_values, expected_values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(dispatched_probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
    for returned, expected in zip(dispatched_projectors, expected_projectors):
        np.testing.assert_allclose(returned.full(), expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_rejects_complex_probabilities_above_tolerance_s3_3():
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    rho_physical = np.array([[0.55, 0.12 + 0.19j], [0.12 - 0.19j, 0.45]], dtype=complex)
    np.testing.assert_allclose(np.trace(rho_physical), 1.0, rtol=1e-12, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(rho_physical)) > 0
    tol = 1e-06
    excessive_imaginary_probability = 4 * tol
    computational_projectors = [Qobj(np.array([[1, 0], [0, 0]], dtype=complex)), Qobj(np.array([[0, 0], [0, 1]], dtype=complex))]
    bad_povm_state = Qobj(rho_physical + 1j * excessive_imaginary_probability * pauli_z)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(bad_povm_state, computational_projectors, tol=tol)
    bad_observable_state = Qobj(rho_physical + 1j * excessive_imaginary_probability * pauli_x)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(bad_observable_state, Qobj(pauli_x), tol=tol)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _projector(ket):
    """Rank-1 projector from a ket Qobj."""
    arr = ket.full().ravel()
    return np.outer(arr, arr.conj())

def _povm_from_kets(kets):
    """Build a rank-1 POVM (list of Qobj projectors) from a list of ket Qobjs."""
    return [k * k.dag() for k in kets]

def _make_mixed_dm(p=0.6, dims=2):
    """Return a simple mixed density matrix for a qubit."""
    rho = p * basis(dims, 0) * basis(dims, 0).dag() + (1 - p) * basis(dims, 1) * basis(dims, 1).dag()
    return rho

def _assert_ket_projector_close(ket_qobj, ref_arr, rtol=1e-06, atol=1e-07):
    """Assert rank-1 projector equality (gauge-invariant)."""
    v = ket_qobj.full().ravel()
    P_got = np.outer(v, v.conj())
    P_ref = np.outer(ref_arr, ref_arr.conj())
    np.testing.assert_allclose(P_got, P_ref, rtol=rtol, atol=atol)

def _qutrit_diag_observable(vals):
    """Diagonal qutrit observable from list of 3 values."""
    data = np.diag(np.array(vals, dtype=complex))
    return Qobj(data, dims=[[3], [3]])

def test_qsc_noobs_r2_close_sigmay_probabilities_sum_to_one_s4_1():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-10)

def test_qsc_noobs_r2_close_sigmay_projectors_sum_to_identity_s4_2():
    """Projectors from sigmay eigenstates must resolve the identity."""
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    P_sum = projectors[0] + projectors[1]
    np.testing.assert_allclose(P_sum.full(), qeye(2).full(), atol=1e-10)

def test_qsc_noobs_r2_close_sigmay_projectors_rank_one_s4_3():
    """Each projector must be rank-1 (trace == 1)."""
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    for P in projectors:
        np.testing.assert_allclose(P.tr(), 1.0, atol=1e-10)

def test_qsc_noobs_r2_close_sigmay_projectors_idempotent_s4_4():
    """P^2 == P for each projector."""
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    for P in projectors:
        np.testing.assert_allclose((P * P).full(), P.full(), atol=1e-10)

def test_qsc_noobs_r2_close_sigmay_minus_eigenstate_prob_one_s4_5():
    """The -1 eigenstate of sigmay should yield probability 1 for outcome -1."""
    yminus = (basis(2, 0) - 1j * basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(yminus, sigmay())
    idx_minus = int(np.argmin(values))
    np.testing.assert_allclose(probs[idx_minus], 1.0, atol=1e-10)

def test_qsc_noobs_r2_close_sigmay_collapsed_state_projector_invariant_s4_6():
    """measure_observable with sigmay: collapsed state projector must equal the
    projector of the measured eigenspace."""
    rng = np.random.default_rng(42)
    np.random.seed(42)
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    eigenval, collapsed = measure_observable(psi, sigmay())
    residual = (sigmay() * collapsed - eigenval * collapsed).norm()
    np.testing.assert_allclose(residual, 0.0, atol=1e-08)

def test_qsc_noobs_r2_close_measure_dispatch_observable_returns_eigenvalue_s4_7():
    """measure() with a Qobj op dispatches to measure_observable."""
    np.random.seed(42)
    psi = basis(2, 0)
    eigenval, collapsed = measure(psi, sigmaz())
    np.testing.assert_allclose(eigenval, 1.0, atol=1e-10)
    _assert_ket_projector_close(collapsed, basis(2, 0).full().ravel())

def test_qsc_noobs_r2_close_measure_dispatch_povm_returns_index_s4_8():
    """measure() with a list of ops dispatches to measure_povm."""
    np.random.seed(0)
    psi = basis(2, 0)
    ops = _povm_from_kets([basis(2, 0), basis(2, 1)])
    idx, collapsed = measure(psi, ops)
    assert idx == 0
    _assert_ket_projector_close(collapsed, basis(2, 0).full().ravel())

def test_qsc_noobs_r2_close_measurement_statistics_dispatch_observable_s4_9():
    """measurement_statistics with a Qobj returns (values, projectors, probs)."""
    psi = basis(2, 1)
    result = measurement_statistics(psi, sigmaz())
    assert len(result) == 3
    values, projectors, probs = result
    idx_minus = int(np.argmin(values))
    np.testing.assert_allclose(probs[idx_minus], 1.0, atol=1e-10)

def test_qsc_noobs_r2_close_measurement_statistics_dispatch_povm_s4_10():
    """measurement_statistics with a list returns (collapsed_states, probs)."""
    psi = basis(2, 0)
    ops = _povm_from_kets([basis(2, 0), basis(2, 1)])
    result = measurement_statistics(psi, ops)
    assert len(result) == 2
    collapsed_states, probs = result
    np.testing.assert_allclose(probs[0], 1.0, atol=1e-10)
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-10)

def test_qsc_noobs_r2_close_povm_ket_global_phase_invariance_s4_11():
    """POVM ket ops multiplied by global phase must give identical probabilities."""
    psi = (basis(2, 0) + basis(2, 1)).unit()
    phase = np.exp(1j * np.pi / 3)
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    k0_phased = phase * k0
    k1_phased = np.conj(phase) * k1
    ops_plain = [k0 * k0.dag(), k1 * k1.dag()]
    ops_phased = [k0_phased * k0_phased.dag(), k1_phased * k1_phased.dag()]
    _, probs_plain = measurement_statistics_povm(psi, ops_plain)
    _, probs_phased = measurement_statistics_povm(psi, ops_phased)
    np.testing.assert_allclose(probs_phased, probs_plain, atol=1e-12)

def test_qsc_noobs_r2_close_povm_ket_fractional_phase_collapsed_projector_s4_12():
    """Collapsed state from phased POVM ket op has same projector as plain op."""
    psi = (basis(2, 0) + basis(2, 1)).unit()
    phase = np.exp(1j * np.pi / 7)
    k0 = basis(2, 0)
    k0_phased = phase * k0
    ops_plain = [k0 * k0.dag(), basis(2, 1) * basis(2, 1).dag()]
    ops_phased = [k0_phased * k0_phased.dag(), basis(2, 1) * basis(2, 1).dag()]
    states_plain, probs_plain = measurement_statistics_povm(psi, ops_plain)
    states_phased, probs_phased = measurement_statistics_povm(psi, ops_phased)
    np.testing.assert_allclose(probs_phased, probs_plain, atol=1e-12)
    for s_p, s_ph in zip(states_plain, states_phased):
        if s_p is None:
            assert s_ph is None
        else:
            P_plain = _projector(s_p)
            P_phased = _projector(s_ph)
            np.testing.assert_allclose(P_phased, P_plain, atol=1e-10)

def test_qsc_noobs_r2_close_povm_ket_list_auto_conversion_probabilities_s4_13():
    """measurement_statistics_povm accepts a list of kets directly."""
    psi = (basis(2, 0) + basis(2, 1)).unit()
    kets = [basis(2, 0), basis(2, 1)]
    collapsed, probs = measurement_statistics_povm(psi, kets)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-10)
    np.testing.assert_allclose(sorted(probs), [0.5, 0.5], atol=1e-10)

def test_qsc_noobs_r2_close_povm_ket_list_auto_conversion_collapsed_states_s4_14():
    """Auto-converted ket POVM: collapsed state for |0> outcome is |0>."""
    psi = (basis(2, 0) + basis(2, 1)).unit()
    kets = [basis(2, 0), basis(2, 1)]
    collapsed, probs = measurement_statistics_povm(psi, kets)
    ref0 = basis(2, 0).full().ravel()
    ref1 = basis(2, 1).full().ravel()
    P0_got = _projector(collapsed[0])
    P0_ref = np.outer(ref0, ref0.conj())
    np.testing.assert_allclose(P0_got, P0_ref, atol=1e-10)
    P1_got = _projector(collapsed[1])
    P1_ref = np.outer(ref1, ref1.conj())
    np.testing.assert_allclose(P1_got, P1_ref, atol=1e-10)

def test_qsc_noobs_r2_close_povm_dm_collapsed_is_valid_dm_s4_15():
    """Each non-None collapsed DM from POVM must be Hermitian with trace 1."""
    rho = _make_mixed_dm(p=0.7)
    ops = _povm_from_kets([basis(2, 0), basis(2, 1)])
    collapsed, probs = measurement_statistics_povm(rho, ops)
    for st, p in zip(collapsed, probs):
        if st is None:
            assert p == pytest.approx(0.0, abs=1e-10)
        else:
            M = st.full()
            np.testing.assert_allclose(M, M.conj().T, atol=1e-10)
            np.testing.assert_allclose(np.trace(M).real, 1.0, atol=1e-10)
            np.testing.assert_allclose(np.trace(M).imag, 0.0, atol=1e-10)
            eigvals = np.linalg.eigvalsh(M)
            assert np.all(eigvals >= -1e-10)

def test_qsc_noobs_r2_close_povm_dm_probabilities_exact_qubit_s4_16():
    """POVM on diagonal qubit DM: probabilities equal diagonal entries."""
    p = 0.3
    rho = _make_mixed_dm(p=p)
    ops = _povm_from_kets([basis(2, 0), basis(2, 1)])
    collapsed, probs = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(probs[0], p, atol=1e-10)
    np.testing.assert_allclose(probs[1], 1.0 - p, atol=1e-10)

def test_qsc_noobs_r2_close_povm_dm_collapsed_state_diagonal_s4_17():
    """After projecting diagonal qubit DM onto |0>, collapsed DM is |0><0|."""
    rho = _make_mixed_dm(p=0.8)
    ops = _povm_from_kets([basis(2, 0), basis(2, 1)])
    collapsed, probs = measurement_statistics_povm(rho, ops)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(collapsed[0].full(), expected, atol=1e-10)

def test_qsc_noobs_r2_close_measure_observable_dm_eigenvalue_in_spectrum_s4_18():
    """measure_observable on a mixed DM always returns a spectral eigenvalue."""
    np.random.seed(7)
    rho = _make_mixed_dm(p=0.6)
    for _ in range(20):
        eigenval, collapsed = measure_observable(rho, sigmaz())
        assert eigenval in [-1.0, 1.0]

def test_qsc_noobs_r2_close_measure_observable_dm_collapsed_is_pure_s4_19():
    """After measuring sigmaz on a diagonal DM, collapsed DM is a pure state."""
    np.random.seed(13)
    rho = _make_mixed_dm(p=0.6)
    eigenval, collapsed = measure_observable(rho, sigmaz())
    purity = (collapsed * collapsed).tr().real
    np.testing.assert_allclose(purity, 1.0, atol=1e-08)

def test_qsc_noobs_r2_close_measure_observable_dm_collapsed_sigmax_eigenstate_s4_20():
    """Measure sigmax on maximally mixed DM: collapsed state is +1 or -1
    eigenstate of sigmax."""
    np.random.seed(99)
    rho = qeye(2) / 2.0
    eigenval, collapsed = measure_observable(rho, sigmax())
    assert eigenval in [-1.0, 1.0]
    residual = (sigmax() * collapsed - eigenval * collapsed).norm()
    np.testing.assert_allclose(residual, 0.0, atol=1e-08)

def test_qsc_noobs_r2_close_qutrit_observable_degenerate_residual_s4_21():
    """For degenerate eigenvalue, the projector satisfies P * obs = val * P."""
    obs = _qutrit_diag_observable([0.0, 1.0, 1.0])
    psi = basis(3, 0)
    values, projectors, probs = measurement_statistics_observable(psi, obs)
    for val, P in zip(values, projectors):
        lhs = (obs * P).full()
        rhs = val * P.full()
        np.testing.assert_allclose(lhs, rhs, atol=1e-10)

def test_qsc_noobs_r2_close_dag_of_projector_is_self_s4_22():
    """For a rank-1 projector P = |k><k|, P.dag() == P (Hermitian)."""
    k = (basis(2, 0) + 1j * basis(2, 1)).unit()
    P = k * k.dag()
    np.testing.assert_allclose(P.dag().full(), P.full(), atol=1e-14)

def test_qsc_noobs_r2_close_complex_povm_op_dag_conj_T_identity_s4_23():
    """For any operator M, (M.dag()).full() == M.full().conj().T."""
    rng = np.random.default_rng(42)
    data = rng.random((2, 2)) + 1j * rng.random((2, 2))
    M = Qobj(data, dims=[[2], [2]])
    np.testing.assert_allclose(M.dag().full(), data.conj().T, atol=1e-14)

def test_qsc_noobs_r2_close_complex_povm_conj_then_T_equals_dag_s4_24():
    """conj() then .trans() should equal .dag() for a complex operator."""
    rng = np.random.default_rng(7)
    data = rng.random((3, 3)) + 1j * rng.random((3, 3))
    M = Qobj(data, dims=[[3], [3]])
    np.testing.assert_allclose(M.dag().full(), M.conj().trans().full(), atol=1e-14)

def test_qsc_noobs_r2_close_verify_input_raises_for_bra_s4_25():
    """_verify_input (via measurement_statistics_observable) must reject bra state."""
    bra = basis(2, 0).dag()
    with pytest.raises((ValueError, TypeError)):
        measurement_statistics_observable(bra, sigmaz())

def test_qsc_noobs_r2_close_verify_input_raises_dim_mismatch_ket_s4_26():
    """Dimension mismatch between op and ket state raises ValueError."""
    psi = basis(3, 0)
    with pytest.raises((ValueError, TypeError)):
        measurement_statistics_observable(psi, sigmaz())

def test_qsc_noobs_r2_close_verify_input_raises_dim_mismatch_dm_s4_27():
    """Dimension mismatch between op and density matrix raises ValueError."""
    rho = qeye(3) / 3.0
    with pytest.raises((ValueError, TypeError)):
        measurement_statistics_observable(rho, sigmaz())

def test_qsc_noobs_r2_close_verify_input_raises_non_qobj_op_s4_28():
    """Non-Qobj operator raises TypeError."""
    psi = basis(2, 0)
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(2))

def test_qsc_noobs_r2_close_verify_input_raises_non_qobj_state_s4_29():
    """Non-Qobj state raises TypeError."""
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.array([1.0, 0.0]), sigmaz())

def test_qsc_noobs_r2_close_povm_not_complete_raises_s4_30():
    """POVM that does not sum to identity must raise ValueError."""
    ops = [basis(2, 0) * basis(2, 0).dag()]
    psi = basis(2, 0)
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_close_povm_overcomplete_raises_s4_31():
    """POVM ops summing to 2*I must raise ValueError."""
    ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag(), basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    psi = basis(2, 0)
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_close_measure_povm_index_in_range_s4_32():
    """measure_povm always returns a valid POVM index."""
    np.random.seed(42)
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    ops = _povm_from_kets([basis(2, 0), basis(2, 1)])
    for _ in range(30):
        idx, collapsed = measure_povm(psi, ops)
        assert idx in [0, 1]

def test_qsc_noobs_r2_close_measure_povm_collapsed_is_normalized_s4_33():
    """measure_povm: collapsed ket state has unit norm."""
    np.random.seed(0)
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    ops = _povm_from_kets([basis(2, 0), basis(2, 1)])
    for _ in range(20):
        idx, collapsed = measure_povm(psi, ops)
        np.testing.assert_allclose(collapsed.norm(), 1.0, atol=1e-10)

def test_qsc_noobs_r2_close_measure_povm_deterministic_pure_state_s4_34():
    """measure_povm on |0> with {|0><0|, |1><1|} always gives index 0."""
    psi = basis(2, 0)
    ops = _povm_from_kets([basis(2, 0), basis(2, 1)])
    for _ in range(10):
        idx, collapsed = measure_povm(psi, ops)
        assert idx == 0
        _assert_ket_projector_close(collapsed, basis(2, 0).full().ravel())

def test_qsc_noobs_r2_close_two_qubit_tensor_observable_eigenvalues_s4_35():
    """Tensor product ZZ observable has eigenvalues +1, +1, -1, -1 (Z⊗Z spec)."""
    ZZ = tensor(sigmaz(), sigmaz())
    psi = tensor(basis(2, 0), basis(2, 0))
    values, projectors, probs = measurement_statistics_observable(psi, ZZ)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-10)
    idx_plus = int(np.where(np.isclose(values, 1.0))[0][0])
    np.testing.assert_allclose(probs[idx_plus], 1.0, atol=1e-10)

def test_qsc_noobs_r2_close_two_qubit_tensor_observable_antiparallel_s4_36():
    """|01> gives ZZ eigenvalue -1 with probability 1."""
    ZZ = tensor(sigmaz(), sigmaz())
    psi = tensor(basis(2, 0), basis(2, 1))
    values, projectors, probs = measurement_statistics_observable(psi, ZZ)
    idx_minus = int(np.where(np.isclose(values, -1.0))[0][0])
    np.testing.assert_allclose(probs[idx_minus], 1.0, atol=1e-10)

def test_qsc_noobs_r2_close_two_qubit_bell_state_ZZ_fifty_fifty_s4_37():
    """Bell state (|00>+|11>)/sqrt(2) gives ZZ = +1 with prob 1 (not 50/50)."""
    ZZ = tensor(sigmaz(), sigmaz())
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    values, projectors, probs = measurement_statistics_observable(bell, ZZ)
    total_plus = sum((p for v, p in zip(values, probs) if np.isclose(v, 1.0)))
    np.testing.assert_allclose(total_plus, 1.0, atol=1e-10)

def test_qsc_noobs_r2_close_measure_observable_eigenstate_idempotent_s4_38():
    """Measuring an eigenstate repeatedly always collapses to the same eigenstate."""
    np.random.seed(55)
    psi = basis(2, 0)
    for _ in range(15):
        eigenval, collapsed = measure_observable(psi, sigmaz())
        np.testing.assert_allclose(eigenval, 1.0, atol=1e-10)
        _assert_ket_projector_close(collapsed, psi.full().ravel())
        psi = collapsed

def test_qsc_noobs_r2_close_zero_prob_outcome_is_none_s4_39():
    """POVM outcome with zero probability produces None collapsed state."""
    psi = basis(2, 0)
    ops = _povm_from_kets([basis(2, 0), basis(2, 1)])
    collapsed, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-10)
    assert collapsed[1] is None

def test_qsc_noobs_r2_close_qutrit_measure_observable_collapsed_is_eigenstate_s4_40():
    """Collapsed qutrit state is eigenstate of the observable."""
    np.random.seed(17)
    obs = _qutrit_diag_observable([0.0, 1.0, 3.0])
    psi = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    eigenval, collapsed = measure_observable(psi, obs)
    assert eigenval in [0.0, 1.0, 3.0]
    residual = (obs * collapsed - eigenval * collapsed).norm()
    np.testing.assert_allclose(residual, 0.0, atol=1e-08)

def test_qsc_noobs_r2_close_qutrit_measure_observable_probabilities_correct_s4_41():
    """Equal superposition of 3 eigenstates: each eigenvalue has prob 1/3."""
    obs = _qutrit_diag_observable([0.0, 1.0, 3.0])
    psi = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    values, projectors, probs = measurement_statistics_observable(psi, obs)
    np.testing.assert_allclose(sorted(probs), [1.0 / 3.0] * 3, atol=1e-10)

def test_qsc_noobs_r2_close_sigmax_plus_eigenstate_prob_one_s4_42():
    """measure_observable(|+>, sigmax) always returns eigenvalue +1 with prob 1."""
    np.random.seed(0)
    xplus = (basis(2, 0) + basis(2, 1)).unit()
    for _ in range(10):
        eigenval, collapsed = measure_observable(xplus, sigmax())
        np.testing.assert_allclose(eigenval, 1.0, atol=1e-10)

def test_qsc_noobs_r2_close_sigmax_minus_eigenstate_prob_one_s4_43():
    """measure_observable(|->, sigmax) always returns eigenvalue -1."""
    np.random.seed(1)
    xminus = (basis(2, 0) - basis(2, 1)).unit()
    for _ in range(10):
        eigenval, collapsed = measure_observable(xminus, sigmax())
        np.testing.assert_allclose(eigenval, -1.0, atol=1e-10)

def test_qsc_noobs_r2_close_sigmax_plus_collapsed_projector_s4_44():
    """Collapsed state from |+> measured with sigmax has correct projector."""
    np.random.seed(2)
    xplus = (basis(2, 0) + basis(2, 1)).unit()
    eigenval, collapsed = measure_observable(xplus, sigmax())
    ref = xplus.full().ravel()
    _assert_ket_projector_close(collapsed, ref)

def test_qsc_noobs_r2_close_sigmaz_collapsed_zero_sigmax_expectation_s4_45():
    """After measuring sigmaz on |+>, collapsed state has <sigmax> = ±1."""
    np.random.seed(5)
    xplus = (basis(2, 0) + basis(2, 1)).unit()
    eigenval, collapsed = measure_observable(xplus, sigmaz())
    from qutip import expect as qutip_expect
    sx_exp = qutip_expect(sigmax(), collapsed)
    np.testing.assert_allclose(abs(sx_exp), 0.0, atol=1e-10)
    sz_exp = qutip_expect(sigmaz(), collapsed)
    np.testing.assert_allclose(sz_exp, eigenval, atol=1e-10)

def test_qsc_noobs_r2_close_sigmay_collapsed_pauli_Y_expectation_s4_46():
    """After measuring sigmay on |y+>, collapsed has <sigmay> = +1."""
    np.random.seed(0)
    from qutip import expect as qutip_expect
    yplus = (basis(2, 0) + 1j * basis(2, 1)).unit()
    eigenval, collapsed = measure_observable(yplus, sigmay())
    sy_exp = qutip_expect(sigmay(), collapsed)
    np.testing.assert_allclose(sy_exp, eigenval, atol=1e-08)

def test_qsc_noobs_r2_close_sigmay_collapsed_pauli_Z_expectation_zero_s4_47():
    """After measuring sigmay on a Y-eigenstate, <sigmaz> = 0."""
    np.random.seed(0)
    from qutip import expect as qutip_expect
    yplus = (basis(2, 0) + 1j * basis(2, 1)).unit()
    eigenval, collapsed = measure_observable(yplus, sigmay())
    sz_exp = qutip_expect(sigmaz(), collapsed)
    np.testing.assert_allclose(sz_exp, 0.0, atol=1e-08)
