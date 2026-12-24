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
from qutip import Qobj, basis, qeye, sigmax, sigmaz, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _complex_unitary(d, seed):
    """[I3] Generic complex unitary via QR of a complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _asymmetric_povm_ops(d, seed):
    """
    Build a complex, non-Hermitian, non-symmetric set of POVM effect
    operators {E_i = U P_i U^dag} that sum to identity, where U is a
    generic complex unitary (breaks real/Hermitian/symmetric symmetries)
    and P_i are rank-1 projectors onto distinct computational basis kets.
    We yield the *measurement operators* M_i = U P_i (NOT Hermitian,
    NOT symmetric, NOT self-adjoint) such that M_i^dag M_i = U P_i U^dag
    sum to identity would not hold for general U P_i, so instead we use
    sqrt-POVM form: M_i = P_i U^dag, with sum M_i^dag M_i = U (sum P_i) U^dag
    = U U^dag = I. This keeps each M_i strictly non-Hermitian/non-symmetric.
    """
    U = _complex_unitary(d, seed)
    ops = []
    for i in range(d):
        P_i = np.zeros((d, d), dtype=complex)
        P_i[i, i] = 1.0
        M_i = P_i @ U.conj().T
        ops.append(Qobj(M_i))
    return (ops, U)

def _complex_mixed_dm(d, seed):
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    G = A @ A.conj().T
    rho = G / np.trace(G)
    return Qobj(rho)

def test_qsc_r1_povm_dm_nonhermitian_op_dag_noncollapsed_s1_1():
    d = 3
    ops, U = _asymmetric_povm_ops(d, seed=42)
    rho = _complex_mixed_dm(d, seed=7)
    for op in ops:
        M = op.full()
        assert not np.allclose(M, M.conj().T, atol=1e-10), 'operator must be non-Hermitian to exercise op.dag() non-trivially'
        assert not np.allclose(M, M.T, atol=1e-10), 'operator must be non-symmetric to exercise op.dag() non-trivially'
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    for i, op in enumerate(ops):
        M = op.full()
        st_ref = M @ rho_np @ M.conj().T
        p_ref = np.real(np.trace(st_ref))
        assert probabilities[i] == pytest.approx(p_ref, rel=1e-06, abs=1e-07)
        if p_ref >= 1e-12:
            normalized_ref = st_ref / p_ref
            np.testing.assert_allclose(collapsed_states[i].full(), normalized_ref, rtol=1e-06, atol=1e-07)
            assert collapsed_states[i].full().trace() == pytest.approx(1.0, abs=1e-06)
    assert sum(probabilities) == pytest.approx(1.0, rel=1e-06, abs=1e-07)

def test_qsc_r1_povm_dm_op_dag_distinguishes_from_op_s1_2():
    """Directly verify op.dag() produces a matrix different from op itself,
    and that the quadratic form op * rho * op.dag() differs from the
    (wrong) op * rho * op that would result if dag() collapsed to identity."""
    d = 2
    ops, U = _asymmetric_povm_ops(d, seed=123)
    rho = _complex_mixed_dm(d, seed=99)
    op = ops[0]
    M = op.full()
    Mdag = op.dag().full()
    assert not np.allclose(M, Mdag, atol=1e-10)
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    correct_st = M @ rho_np @ Mdag
    wrong_st = M @ rho_np @ M
    p_correct = np.real(np.trace(correct_st))
    p_wrong = np.real(np.trace(wrong_st))
    assert not np.isclose(p_correct, p_wrong, atol=1e-08)
    assert probabilities[0] == pytest.approx(p_correct, rel=1e-06, abs=1e-07)
    if p_correct >= 1e-12:
        np.testing.assert_allclose(collapsed_states[0].full(), correct_st / p_correct, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_measurement_ops_dag_product_identity_s1_3():
    d = 3
    ops, U = _asymmetric_povm_ops(d, seed=42)
    E_correct = sum((op.dag() * op for op in ops))
    np.testing.assert_allclose(E_correct.full(), np.eye(d), rtol=1e-06, atol=1e-07)
    E_wrong = sum((op * op for op in ops))
    assert not np.allclose(E_wrong.full(), np.eye(d), atol=1e-06), 'sum(op*op) should NOT equal identity for our asymmetric POVM; otherwise test cannot distinguish dag() from identity'
    rho = _complex_mixed_dm(d, seed=7)
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(probabilities) == d
    assert sum(probabilities) == pytest.approx(1.0, rel=1e-06, abs=1e-07)

def test_qsc_r1_povm_raises_when_dag_sum_not_identity_s1_4():
    """If operators do NOT satisfy sum(op.dag()*op) == I (verified using a
    genuinely non-trivial dag computation), the API must raise ValueError.
    This further exercises L179 with non-Hermitian ops where omitting dag()
    would silently pass (false negative) -- catching that mistake here."""
    d = 2
    U = _complex_unitary(d, seed=7)
    ops = []
    for i in range(d):
        P_i = np.zeros((d, d), dtype=complex)
        P_i[i, i] = 1.0
        M_i = (1.5 + 0.3j) * (P_i @ U.conj().T)
        ops.append(Qobj(M_i))
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(basis(d, 0), ops)

def test_qsc_r1_povm_ket_asymmetric_ops_exact_states_s1_5():
    d = 3
    ops, U = _asymmetric_povm_ops(d, seed=11)
    psi = np.array([0.5, 0.6 * np.exp(1j * np.pi / 3), np.sqrt(1 - 0.5 ** 2 - 0.6 ** 2)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1))
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    psi_np = psi.reshape(-1, 1)
    for i, op in enumerate(ops):
        M = op.full()
        phi = M @ psi_np
        p_ref = np.real(np.vdot(phi, phi))
        assert probabilities[i] == pytest.approx(p_ref, rel=1e-06, abs=1e-07)
        if p_ref >= 1e-12:
            normalized_ref = phi / np.sqrt(p_ref)
            got = collapsed_states[i].full()
            proj_got = got @ got.conj().T
            proj_ref = normalized_ref @ normalized_ref.conj().T
            np.testing.assert_allclose(proj_got, proj_ref, rtol=1e-06, atol=1e-07)
    assert sum(probabilities) == pytest.approx(1.0, rel=1e-06, abs=1e-07)

def test_qsc_r1_verify_input_op_must_be_operator_s1_6():
    ket_as_op = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(basis(2, 0), ket_as_op)

def test_qsc_r1_verify_input_dims_mismatch_ket_s1_7():
    op3 = qeye(3)
    ket2 = basis(2, 0)
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_observable(ket2, op3)

def test_qsc_r1_verify_input_dims_mismatch_dm_s1_8():
    op2 = sigmaz()
    rho3 = qeye(3) / 3
    with pytest.raises(ValueError, match='dims should match'):
        measurement_statistics_observable(rho3, op2)

def test_qsc_r1_observable_complex_phase_ket_exact_eigendecomp_s1_9():
    """[I1] + [O1]: complex-phase qubit ket measured against sigmax."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1))
    op = sigmax()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)
    psi_np = psi.reshape(-1, 1)
    p_minus = np.abs(np.vdot(minus, psi_np.flatten())) ** 2
    p_plus = np.abs(np.vdot(plus, psi_np.flatten())) ** 2
    assert set(np.round(values, 6)) == {-1.0, 1.0}
    idx_minus = values.index(-1.0) if -1.0 in values else None
    idx_plus = values.index(1.0) if 1.0 in values else None
    if idx_minus is not None:
        assert probabilities[idx_minus] == pytest.approx(p_minus, rel=1e-06, abs=1e-07)
        proj_ref = np.outer(minus, minus.conj())
        np.testing.assert_allclose(projectors[idx_minus].full(), proj_ref, rtol=1e-06, atol=1e-07)
    if idx_plus is not None:
        assert probabilities[idx_plus] == pytest.approx(p_plus, rel=1e-06, abs=1e-07)
        proj_ref = np.outer(plus, plus.conj())
        np.testing.assert_allclose(projectors[idx_plus].full(), proj_ref, rtol=1e-06, atol=1e-07)
    assert sum(probabilities) == pytest.approx(1.0, rel=1e-06, abs=1e-07)

def test_qsc_r1_observable_degenerate_identity_single_group_s1_10():
    """Degenerate spectrum: qeye(3) has one group with all eigenvalues equal,
    exercising the grouping logic with multiplicty 3."""
    rho = _complex_mixed_dm(3, seed=5)
    op = qeye(3)
    values, projectors, probabilities = measurement_statistics_observable(rho, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-07)
    assert probabilities[0] == pytest.approx(1.0, rel=1e-06, abs=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(3), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_consistency_with_statistics_s1_11():
    """[O4]: measure_observable must select an outcome consistent with the
    probabilities/eigenvalues from measurement_statistics_observable and
    produce a correctly projected & renormalized post-measurement state."""
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1))
    op = sigmax()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    outcome, new_state = measure_observable(state, op)
    assert outcome in values
    i = values.index(outcome)
    expected_state = projectors[i] * state / np.sqrt(probabilities[i])
    np.testing.assert_allclose(new_state.full(), expected_state.full(), rtol=1e-06, atol=1e-07)
    assert np.abs(new_state.overlap(new_state)) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_measure_observable_density_matrix_input_s1_12():
    rho = _complex_mixed_dm(2, seed=3)
    op = sigmaz()
    np.random.seed(0)
    outcome, new_state = measure_observable(rho, op)
    assert outcome in (-1.0, 1.0)
    assert new_state.full().trace() == pytest.approx(1.0, abs=1e-06)
    np.testing.assert_allclose(new_state.full(), new_state.full().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_matches_statistics_and_renormalizes_s1_13():
    d = 3
    ops, U = _asymmetric_povm_ops(d, seed=17)
    rho = _complex_mixed_dm(d, seed=23)
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    np.random.seed(1)
    index, new_state = measure_povm(rho, ops)
    assert 0 <= index < d
    assert probabilities[index] > 0
    np.testing.assert_allclose(new_state.full(), collapsed_states[index].full(), rtol=1e-06, atol=1e-07)
    assert new_state.full().trace() == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_measurement_statistics_dispatch_qobj_vs_list_s1_14():
    rho = _complex_mixed_dm(2, seed=2)
    op = sigmaz()
    result_obs = measurement_statistics(rho, op)
    result_direct = measurement_statistics_observable(rho, op)
    assert result_obs[0] == result_direct[0]
    for p1, p2 in zip(result_obs[2], result_direct[2]):
        assert p1 == pytest.approx(p2, rel=1e-06, abs=1e-07)
    ops, _ = _asymmetric_povm_ops(2, seed=4)
    result_povm = measurement_statistics(rho, ops)
    result_direct_povm = measurement_statistics_povm(rho, ops)
    for p1, p2 in zip(result_povm[1], result_direct_povm[1]):
        assert p1 == pytest.approx(p2, rel=1e-06, abs=1e-07)

def test_qsc_r1_measure_dispatch_qobj_vs_list_s1_15():
    rho = _complex_mixed_dm(2, seed=9)
    op = sigmax()
    np.random.seed(7)
    outcome, state_out = measure(rho, op)
    assert outcome in (-1.0, 1.0)
    assert state_out.full().trace() == pytest.approx(1.0, abs=1e-06)
    ops, _ = _asymmetric_povm_ops(2, seed=14)
    np.random.seed(8)
    index, state_out2 = measure(rho, ops)
    assert isinstance(index, (int, np.integer))
    assert state_out2.full().trace() == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_povm_ket_inputs_converted_to_projectors_s1_16():
    """POVM supplied as kets (not operators) must be converted internally
    via op * op.dag() -- verify exact probability against |<e_i|psi>|^2."""
    d = 2
    e0 = basis(d, 0)
    e1 = basis(d, 1)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1))
    collapsed_states, probabilities = measurement_statistics_povm(state, [e0, e1])
    p0_ref = np.abs(psi[0]) ** 2
    p1_ref = np.abs(psi[1]) ** 2
    assert probabilities[0] == pytest.approx(p0_ref, rel=1e-06, abs=1e-07)
    assert probabilities[1] == pytest.approx(p1_ref, rel=1e-06, abs=1e-07)
    assert sum(probabilities) == pytest.approx(1.0, rel=1e-06, abs=1e-07)

def test_qsc_r1_povm_zero_probability_outcome_is_none_s1_17():
    """An orthogonal projector with zero overlap must yield probability 0
    and a None collapsed state (tol branch)."""
    d = 2
    state = basis(d, 0)
    e0 = basis(d, 0)
    e1 = basis(d, 1)
    ops = [e0, e1]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-07)
    assert probabilities[1] == pytest.approx(0.0, abs=1e-07)
    assert collapsed_states[1] is None
    np.testing.assert_allclose(collapsed_states[0].full(), state.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_non_hermitian_density_matrix_raises_s1_18():
    """A non-Hermitian 'density matrix' input should trigger the complex
    trace check and raise TypeError once op.dag() is genuinely non-trivial."""
    d = 2
    ops, U = _asymmetric_povm_ops(d, seed=55)
    bad_rho = Qobj(np.array([[0.6, 0.3 + 0.4j], [0.1 + 0.2j, 0.4]], dtype=complex))
    with pytest.raises((TypeError, ValueError)):
        measurement_statistics_povm(bad_rho, ops)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmaz
from qutip.measurement import _verify_input, measurement_statistics_observable

def test_qsc_r1_verify_input_type_errors_s2_1():
    with pytest.raises(TypeError, match='^op must be a Qobj$'):
        _verify_input(np.eye(2), basis(2, 0))
    with pytest.raises(TypeError, match='^state must be a Qobj$'):
        _verify_input(sigmaz(), np.array([1, 0]))

def test_qsc_r1_verify_input_state_not_ket_or_dm_s2_2():
    bad_state = Qobj(np.ones((2, 3)))
    with pytest.raises(ValueError, match='^op and state dims should match when state is a density matrix$'):
        measurement_statistics_observable(bad_state, sigmaz())
    bad_bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='^state must be a ket or a density matrix$'):
        measurement_statistics_observable(bad_bra, sigmaz())

# === Segment 3 ===
import numpy as np
import pytest
import qutip.measurement as measurement_module
from qutip import Qobj, sigmaz
from qutip.measurement import measurement_statistics_observable, measurement_statistics_povm

def _qsc_complex_unitary(seed, dimension):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    unitary, triangular = np.linalg.qr(matrix)
    diagonal = np.diag(triangular)
    phases = diagonal / np.abs(diagonal)
    return unitary * phases

def _qsc_complex_mixed_state(seed, dimension):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    density = matrix @ matrix.conj().T
    density /= np.trace(density).real
    density = 0.7 * density + 0.3 * np.eye(dimension) / dimension
    return density / np.trace(density).real

def test_qsc_r2_povm_dm_discards_subtolerance_imaginary_trace_roundoff_s3_1(monkeypatch):
    dimension = 3
    tolerance = 1e-06
    imaginary_roundoff = tolerance / 4
    unitary = _qsc_complex_unitary(43, dimension)
    density = _qsc_complex_mixed_state(42, dimension)
    projectors = [np.outer(unitary[:, index], unitary[:, index].conj()) for index in range(dimension)]
    operators = [Qobj(projector) for projector in projectors]
    expected_probabilities = np.array([np.trace(projector @ density @ projector).real for projector in projectors])
    expected_collapsed = [projector @ density @ projector / probability for projector, probability in zip(projectors, expected_probabilities)]
    original_trace = Qobj.tr

    def trace_with_subtolerance_roundoff(self):
        return complex(original_trace(self)) + 1j * imaginary_roundoff
    monkeypatch.setattr(Qobj, 'tr', trace_with_subtolerance_roundoff)
    collapsed_states, probabilities = measurement_statistics_povm(Qobj(density), operators, tol=tolerance)
    assert imaginary_roundoff < tolerance
    assert np.min(expected_probabilities) > tolerance
    assert np.isrealobj(np.asarray(probabilities))
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=1e-10, atol=1e-12)
    for collapsed, expected in zip(collapsed_states, expected_collapsed):
        assert collapsed is not None
        np.testing.assert_allclose(collapsed.full(), expected, rtol=1e-09, atol=1e-11)
        np.testing.assert_allclose(collapsed.full(), collapsed.full().conj().T, rtol=1e-09, atol=1e-11)
        np.testing.assert_allclose(np.trace(collapsed.full()), 1.0, rtol=1e-09, atol=1e-11)

def test_qsc_r2_povm_dm_rejects_supratolerance_imaginary_trace_s3_2(monkeypatch):
    tolerance = 1e-07
    density = _qsc_complex_mixed_state(44, 2)
    operators = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    original_trace = Qobj.tr

    def trace_with_large_imaginary_part(self):
        return complex(original_trace(self)) + 2j * tolerance
    monkeypatch.setattr(Qobj, 'tr', trace_with_large_imaginary_part)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(Qobj(density), operators, tol=tolerance)

def test_qsc_r2_observable_discards_subtolerance_expectation_roundoff_s3_3(monkeypatch):
    dimension = 3
    tolerance = 1e-06
    imaginary_roundoff = tolerance / 4
    unitary = _qsc_complex_unitary(45, dimension)
    spectrum = np.array([-1.4, 0.3, 2.1])
    observable = unitary @ np.diag(spectrum) @ unitary.conj().T
    density = _qsc_complex_mixed_state(46, dimension)
    expected_projectors = [np.outer(unitary[:, index], unitary[:, index].conj()) for index in range(dimension)]
    expected_probabilities = np.array([np.trace(projector @ density).real for projector in expected_projectors])
    original_expect = measurement_module.expect

    def expect_with_subtolerance_roundoff(operator, state):
        return complex(original_expect(operator, state)) + 1j * imaginary_roundoff
    monkeypatch.setattr(measurement_module, 'expect', expect_with_subtolerance_roundoff)
    values, projectors, probabilities = measurement_statistics_observable(Qobj(density), Qobj(observable), tol=tolerance)
    assert imaginary_roundoff < tolerance
    assert np.isrealobj(np.asarray(probabilities))
    np.testing.assert_allclose(values, spectrum, rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=1e-09, atol=1e-11)
    for projector, expected in zip(projectors, expected_projectors):
        actual = projector.full()
        np.testing.assert_allclose(actual, expected, rtol=1e-08, atol=1e-10)
        np.testing.assert_allclose(actual @ actual, actual, rtol=1e-09, atol=1e-11)
        np.testing.assert_allclose(actual, actual.conj().T, rtol=1e-09, atol=1e-11)
    expected_mean = np.trace(observable @ density).real
    np.testing.assert_allclose(np.dot(values, probabilities), expected_mean, rtol=1e-09, atol=1e-11)

def test_qsc_r2_observable_rejects_supratolerance_imaginary_expectation_s3_4(monkeypatch):
    tolerance = 1e-07
    density = _qsc_complex_mixed_state(47, 2)
    original_expect = measurement_module.expect

    def expect_with_large_imaginary_part(operator, state):
        return complex(original_expect(operator, state)) + 2j * tolerance
    monkeypatch.setattr(measurement_module, 'expect', expect_with_large_imaginary_part)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(Qobj(density), sigmaz(), tol=tolerance)

def test_qsc_r2_degenerate_observable_returns_invariant_subspace_projector_s3_5():
    dimension = 3
    unitary = _qsc_complex_unitary(48, dimension)
    spectrum = np.array([-0.6, -0.6, 1.2])
    observable = unitary @ np.diag(spectrum) @ unitary.conj().T
    density = _qsc_complex_mixed_state(49, dimension)
    values, projectors, probabilities = measurement_statistics_observable(Qobj(density), Qobj(observable), tol=1e-08)
    low_projector = unitary[:, :2] @ unitary[:, :2].conj().T
    high_projector = np.outer(unitary[:, 2], unitary[:, 2].conj())
    expected_probabilities = np.array([np.trace(low_projector @ density).real, np.trace(high_projector @ density).real])
    np.testing.assert_allclose(values, [-0.6, 1.2], rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(projectors[0].full(), low_projector, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(projectors[1].full(), high_projector, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(projectors[0].full() + projectors[1].full(), np.eye(dimension), rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(np.dot(values, probabilities), np.trace(observable @ density).real, rtol=1e-09, atol=1e-11)

def test_qsc_r2_povm_ket_operators_apply_tolerance_and_preserve_phase_invariants_s3_6():
    unitary = _qsc_complex_unitary(50, 2)
    amplitudes = np.array([np.sqrt(0.125) * np.exp(0.37j), np.sqrt(0.875) * np.exp(-0.73j)])
    state = Qobj(unitary @ amplitudes)
    measurement_kets = [Qobj(unitary[:, index]) for index in range(2)]
    collapsed_states, probabilities = measurement_statistics_povm(state, measurement_kets, tol=0.2)
    np.testing.assert_allclose(probabilities, [0.0, 0.875], rtol=1e-10, atol=1e-12)
    assert collapsed_states[0] is None
    collapsed = collapsed_states[1].full().ravel()
    expected_projector = np.outer(unitary[:, 1], unitary[:, 1].conj())
    np.testing.assert_allclose(np.outer(collapsed, collapsed.conj()), expected_projector, rtol=1e-09, atol=1e-11)
    np.testing.assert_allclose(np.vdot(collapsed, collapsed), 1.0, rtol=1e-10, atol=1e-12)
    pauli_y = np.array([[0.0, -1j], [1j, 0.0]])
    np.testing.assert_allclose(np.vdot(collapsed, pauli_y @ collapsed), np.vdot(unitary[:, 1], pauli_y @ unitary[:, 1]), rtol=1e-09, atol=1e-11)
