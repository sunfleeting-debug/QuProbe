# === Segment 0 ===
"""Deterministic pytest suite for the installed ``qutip.measurement`` module.

All symbols are imported from the real installed package; the read-only
reference file ``target_source_readonly`` is never imported.
"""
import numpy as np
import pytest
import qutip.measurement as qm
from qutip import Qobj, basis, ket2dm, qeye, qzero, rand_dm, rand_ket, sigmaz, sigmax, tensor
from qutip.measurement import _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input, measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_all_exports_are_present_s0_1():
    expected = {'measurement_statistics_povm', 'measurement_statistics_observable', 'measure_observable', 'measure_povm', 'measurement_statistics', 'measure'}
    assert set(qm.__all__) == expected
    for name in expected:
        assert callable(getattr(qm, name))

def test_all_exports_are_real_functions_s0_2():
    for name in qm.__all__:
        assert getattr(qm, name) is getattr(qm, name)

def test_verify_input_accepts_valid_ket_s0_3():
    _verify_input(sigmaz(), basis(2, 0))

def test_verify_input_accepts_valid_density_matrix_s0_4():
    _verify_input(sigmaz(), ket2dm(basis(2, 0)))

def test_verify_input_op_not_qobj_raises_typeerror_s0_5():
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input('not an operator', basis(2, 0))

def test_verify_input_state_not_qobj_raises_typeerror_s0_6():
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(sigmaz(), [1, 0])

def test_verify_input_op_must_be_operand_s0_7():
    with pytest.raises(ValueError, match='operators or all kets'):
        _verify_input(basis(2, 0), basis(2, 0))

def test_verify_input_ket_dim_mismatch_s0_8():
    with pytest.raises(ValueError, match='compatible when state is a ket'):
        _verify_input(qeye(3), basis(2, 0))

def test_verify_input_dm_dim_mismatch_s0_9():
    with pytest.raises(ValueError, match='dims should match'):
        _verify_input(qeye(2), qeye(3))

def test_verify_input_state_is_bra_raises_valueerror_s0_10():
    with pytest.raises(ValueError, match='ket or a density matrix'):
        _verify_input(sigmaz(), basis(2, 0).dag())

def test_verify_input_accepts_tensor_dimensions_s0_11():
    op = tensor(sigmaz(), sigmax())
    state = tensor(basis(2, 0), basis(2, 1))
    _verify_input(op, state)

def test_povm_with_kets_basic_s0_12():
    state = basis(2, 0)
    ops = [basis(2, 0), basis(2, 1)]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert isinstance(collapsed, list) and isinstance(probs, list)
    assert len(collapsed) == len(probs) == 2
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[1] is None
    assert collapsed[0].type == 'ket'
    assert collapsed[0].norm() == pytest.approx(1.0)

def test_povm_kets_superposition_probabilities_s0_13():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0), basis(2, 1)]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs == pytest.approx([0.5, 0.5])
    assert sum(probs) == pytest.approx(1.0)
    for c in collapsed:
        assert c is not None
        assert c.type == 'ket'
        assert c.norm() == pytest.approx(1.0)

def test_povm_kets_new_projector_operators_accepted_s0_14():
    state = (basis(2, 0) + basis(2, 1)).unit()
    projs = [basis(2, 0).proj(), basis(2, 1).proj()]
    _, probs_ket = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)])
    _, probs_proj = measurement_statistics_povm(state, projs)
    assert probs_ket == pytest.approx(probs_proj)

def test_povm_kets_collapsed_state_matches_eigenvector_s0_15():
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    collapsed, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)])
    assert probs == pytest.approx([0.5, 0.5])
    assert abs(collapsed[0].overlap(basis(2, 0))) == pytest.approx(1.0)
    assert abs(collapsed[1].overlap(basis(2, 1))) == pytest.approx(1.0)

def test_povm_dm_basic_s0_16():
    state = ket2dm(basis(2, 0))
    collapsed, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)])
    assert probs == pytest.approx([1.0, 0.0])
    assert collapsed[1] is None
    assert collapsed[0].type == 'oper'
    assert collapsed[0].tr() == pytest.approx(1.0)

def test_povm_dm_superposition_returns_density_matrices_s0_17():
    state = (basis(2, 0) + basis(2, 1)).unit()
    dm = ket2dm(state)
    collapsed, probs = measurement_statistics_povm(dm, [basis(2, 0), basis(2, 1)])
    assert probs == pytest.approx([0.5, 0.5])
    for c in collapsed:
        assert c.type == 'oper'
        assert c.tr() == pytest.approx(1.0)

def test_povm_mixed_state_identity_operator_s0_18():
    dm = rand_dm(3, seed=2)
    collapsed, probs = measurement_statistics_povm(dm, [qeye(3)])
    assert probs == pytest.approx([1.0])
    assert (collapsed[0] - dm).norm() < 1e-09

def test_povm_general_kraus_operators_sum_to_identity_s0_19():
    state = basis(2, 0)
    m0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    m1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    collapsed, probs = measurement_statistics_povm(state, [m0, m1])
    assert probs == pytest.approx([1.0, 0.0])

def test_povm_probs_sum_to_one_random_state_s0_20():
    state = rand_ket(3, seed=7)
    ops = [basis(3, i) for i in range(3)]
    _, probs = measurement_statistics_povm(state, ops)
    assert sum(probs) == pytest.approx(1.0)

def test_povm_operators_must_sum_to_identity_s0_21():
    state = basis(2, 0)
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(state, [basis(2, 0)])

def test_povm_bad_operator_type_raises_s0_22():
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(basis(2, 0), [qzero(2)])

def test_povm_non_qobj_operator_raises_typeerror_s0_23():

    class _Fake:
        isket = False
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_povm(basis(2, 0), [_Fake(), _Fake()])

def test_povm_state_dim_mismatch_raises_s0_24():
    with pytest.raises(ValueError, match='compatible when state is a ket'):
        measurement_statistics_povm(basis(2, 0), [qeye(3)])

def test_povm_non_hermitian_density_matrix_raises_s0_25():
    bad_dm = Qobj(np.array([[1j, 0.0], [0.0, 0.0]]))
    with pytest.raises(TypeError, match='non-hermitian'):
        measurement_statistics_povm(bad_dm, [basis(2, 0), basis(2, 1)])

def test_povm_tol_drops_small_probability_s0_26():
    state = basis(2, 0)
    _, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)], tol=0.5)
    assert probs == pytest.approx([1.0, 0.0])

def test_povm_ket_helper_default_tol_is_core_atol_s0_27():
    state = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed, probs = _measurement_statistics_povm_ket(state, ops)
    assert probs == pytest.approx([1.0, 0.0])
    assert collapsed[1] is None

def test_povm_dm_helper_default_tol_is_core_atol_s0_28():
    dm = ket2dm(basis(2, 0))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed, probs = _measurement_statistics_povm_dm(dm, ops)
    assert probs == pytest.approx([1.0, 0.0])
    assert collapsed[1] is None

def test_observable_basic_eigenstates_s0_29():
    values, projectors, probs = measurement_statistics_observable(basis(2, 0), sigmaz())
    assert len(values) == len(projectors) == len(probs)
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])
    assert projectors[0].type == 'oper'
    assert projectors[0].isherm

def test_observable_superposition_both_outcomes_s0_30():
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    assert sorted(values) == pytest.approx([-1.0, 1.0])
    assert sum(probs) == pytest.approx(1.0)
    assert probs == pytest.approx([0.5, 0.5], abs=1e-09)

def test_observable_projectors_are_complete_s0_31():
    state = (basis(2, 0) - 0.3j * basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    total = sum((p.full() for p in projectors))
    assert total == pytest.approx(np.eye(2), abs=1e-09)

def test_observable_density_matrix_input_s0_32():
    dm = ket2dm(basis(2, 0))
    values, projectors, probs = measurement_statistics_observable(dm, sigmaz())
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])

def test_observable_degenerate_eigenvalues_are_grouped_s0_33():
    op = Qobj(np.diag([1.0, 1.0, 3.0]))
    state = (basis(3, 0) + basis(3, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])
    assert projectors[0].tr() == pytest.approx(2.0)

def test_observable_degenerate_grouping_mean_value_s0_34():
    op = Qobj(np.diag([1.0, 4.0, 6.0]))
    state = basis(3, 0)
    values, _, probs = measurement_statistics_observable(state, op)
    assert values == pytest.approx([1.0])

def test_observable_random_state_probs_sum_to_one_s0_35():
    state = rand_ket(4, seed=11)
    op = Qobj(np.diag([1.0, 2.0, 3.0, 4.0]))
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert sum(probs) == pytest.approx(1.0, abs=1e-09)
    assert len(values) == len(projectors) == len(probs)
    assert all((p >= 0 for p in probs))

def test_observable_tensor_operator_s0_36():
    state = tensor(basis(2, 0), basis(2, 0))
    op = tensor(sigmaz(), sigmaz())
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])

def test_observable_non_hermitian_density_matrix_raises_s0_37():
    bad_dm = Qobj(np.array([[1j, 0.0], [0.0, 0.0]]))
    with pytest.raises(TypeError, match='non-hermitian'):
        measurement_statistics_observable(bad_dm, sigmaz())

def test_observable_tol_parameter_accepted_s0_38():
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, sigmaz(), tol=1e-10)
    assert probs == pytest.approx([1.0])

def test_measure_observable_deterministic_eigenstate_s0_39():
    np.random.seed(0)
    value, new_state = measure_observable(basis(2, 0), sigmaz())
    assert value == pytest.approx(1.0)
    assert new_state.type == 'ket'
    assert new_state.norm() == pytest.approx(1.0)

def test_measure_observable_density_matrix_returns_oper_s0_40():
    np.random.seed(0)
    value, new_state = measure_observable(ket2dm(basis(2, 0)), sigmaz())
    assert value == pytest.approx(1.0)
    assert new_state.type == 'oper'
    assert new_state.tr() == pytest.approx(1.0)

def test_measure_observable_result_is_eigenvalue_s0_41():
    np.random.seed(3)
    for _ in range(20):
        value, new_state = measure_observable(basis(2, 1), sigmax())
        assert min(abs(value - 1.0), abs(value + 1.0)) < 1e-09
        assert (sigmax() * new_state - value * new_state).norm() < 1e-09

def test_measure_observable_distribution_is_uniform_for_plus_state_s0_42():
    np.random.seed(1234)
    state = (basis(2, 0) + basis(2, 1)).unit()
    results = [measure_observable(state, sigmaz())[0] for _ in range(400)]
    n_pos = sum((1 for r in results if r > 0))
    assert 150 < n_pos < 250

def test_measure_observable_density_matrix_result_is_projector_s0_43():
    np.random.seed(5)
    state = (basis(2, 0) + basis(2, 1)).unit()
    value, new_state = measure_observable(ket2dm(state), sigmaz())
    assert min(abs(value - 1.0), abs(value + 1.0)) < 1e-09
    assert new_state.tr() == pytest.approx(1.0)
    assert (new_state * new_state).tr() == pytest.approx(1.0)

def test_measure_povm_deterministic_collapse_s0_44():
    np.random.seed(0)
    index, new_state = measure_povm(basis(2, 0), [basis(2, 0), basis(2, 1)])
    assert index == 0
    assert new_state.type == 'ket'
    assert new_state.norm() == pytest.approx(1.0)

def test_measure_povm_second_outcome_s0_45():
    np.random.seed(0)
    index, new_state = measure_povm(basis(2, 1), [basis(2, 0), basis(2, 1)])
    assert index == 1
    assert abs(new_state.overlap(basis(2, 1))) == pytest.approx(1.0)

def test_measure_povm_distribution_s0_46():
    np.random.seed(2024)
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0), basis(2, 1)]
    indices = [measure_povm(state, ops)[0] for _ in range(400)]
    n0 = indices.count(0)
    assert 150 < n0 < 250

def test_measure_povm_density_matrix_returns_oper_s0_47():
    np.random.seed(7)
    index, new_state = measure_povm(ket2dm(basis(2, 0)), [basis(2, 0), basis(2, 1)])
    assert index == 0
    assert new_state.type == 'oper'
    assert new_state.tr() == pytest.approx(1.0)

def test_measure_povm_index_in_range_s0_48():
    np.random.seed(9)
    ops = [basis(3, i) for i in range(3)]
    state = rand_ket(3, seed=9)
    for _ in range(20):
        index, new_state = measure_povm(state, ops)
        assert 0 <= index < 3
        assert new_state.norm() == pytest.approx(1.0)

def test_measurement_statistics_dispatches_observable_s0_49():
    result = measurement_statistics(basis(2, 0), sigmaz())
    ref = measurement_statistics_observable(basis(2, 0), sigmaz())
    assert result[0] == pytest.approx(ref[0])
    assert result[2] == pytest.approx(ref[2])

def test_measurement_statistics_dispatches_povm_s0_50():
    ops = [basis(2, 0), basis(2, 1)]
    result = measurement_statistics(basis(2, 0), ops)
    ref = measurement_statistics_povm(basis(2, 0), ops)
    assert result[1] == pytest.approx(ref[1])

def test_measure_dispatches_observable_s0_51():
    np.random.seed(1)
    value, new_state = measure(basis(2, 0), sigmaz())
    assert value == pytest.approx(1.0)
    assert new_state.type == 'ket'

def test_measure_dispatches_povm_s0_52():
    np.random.seed(1)
    index, new_state = measure(basis(2, 0), [basis(2, 0), basis(2, 1)])
    assert index == 0
    assert new_state.type == 'ket'

def test_measure_accepts_tol_keyword_s0_53():
    np.random.seed(1)
    value, _ = measure(basis(2, 0), sigmaz(), tol=1e-09)
    assert value == pytest.approx(1.0)

def test_measurement_statistics_accepts_tol_keyword_s0_54():
    values, projectors, probs = measurement_statistics(basis(2, 0), sigmaz(), tol=1e-09)
    assert probs == pytest.approx([1.0])

def test_povm_and_observable_agree_on_projector_measurement_s0_55():
    state = (basis(2, 0) + 0.5 * basis(2, 1)).unit()
    op = sigmaz()
    eigvals, eigstates = op.eigenstates()
    obs_probs = measurement_statistics_observable(state, op)[2]
    povm_ops = [st.proj() for st in eigstates]
    povm_stats = measurement_statistics_povm(state, povm_ops)
    povm_probs = povm_stats[1]
    assert sorted(obs_probs) == pytest.approx(sorted(povm_probs), abs=1e-09)

def test_povm_probabilities_are_real_floats_s0_56():
    state = rand_ket(2, seed=3)
    _, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)])
    for p in probs:
        assert isinstance(p, (float, np.floating))
        assert p >= 0.0

def test_observable_handles_zero_probability_outcomes_s0_57():
    state = basis(3, 0)
    op = Qobj(np.diag([1.0, 2.0, 3.0]))
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == len(projectors) == len(probs)
    assert probs == pytest.approx([1.0])

def test_observable_tol_controls_degenerate_grouping_s0_58():
    op = Qobj(np.diag([1.0, 1.0 + 1e-12, 3.0]))
    state = (basis(3, 0) + basis(3, 1)).unit()
    values_merged, _, probs_merged = measurement_statistics_observable(state, op, tol=1e-06)
    assert len(values_merged) == 1
    assert values_merged == pytest.approx([1.0], abs=1e-09)
    assert probs_merged == pytest.approx([1.0])
    values_split, _, probs_split = measurement_statistics_observable(state, op, tol=1e-15)
    assert len(values_split) == 2
    assert probs_split == pytest.approx([0.5, 0.5])

def test_measure_observable_with_tol_dropping_mass_raises_s0_59():
    state = (basis(2, 0) + basis(2, 1)).unit()
    np.random.seed(0)
    with pytest.raises(ValueError):
        measure_observable(state, sigmaz(), tol=0.6)

def test_povm_general_amplitude_damping_kraus_s0_60():
    m0 = Qobj(np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]]))
    m1 = Qobj(np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]]))
    collapsed, probs = measurement_statistics_povm(basis(2, 1), [m0, m1])
    assert probs == pytest.approx([0.7, 0.3])
    assert sum(probs) == pytest.approx(1.0)
    assert abs(collapsed[0].overlap(basis(2, 1))) == pytest.approx(1.0)
    assert abs(collapsed[1].overlap(basis(2, 0))) == pytest.approx(1.0)

def test_povm_dm_collapse_matches_outcome_projector_s0_61():
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    dm = ket2dm(state)
    collapsed, probs = measurement_statistics_povm(dm, [basis(2, 0), basis(2, 1)])
    assert probs == pytest.approx([0.5, 0.5])
    assert collapsed[0].full() == pytest.approx(basis(2, 0).proj().full(), abs=1e-09)

def test_measure_dispatch_density_matrix_povm_returns_oper_s0_62():
    np.random.seed(0)
    index, new_state = measure(ket2dm(basis(2, 0)), [basis(2, 0), basis(2, 1)])
    assert index == 0
    assert new_state.type == 'oper'
    assert new_state.tr() == pytest.approx(1.0)

def test_observable_projectors_are_idempotent_and_hermitian_s0_63():
    state = (basis(2, 0) + basis(2, 1)).unit()
    _, projectors, _ = measurement_statistics_observable(state, sigmaz())
    for proj in projectors:
        assert proj.isherm
        assert (proj * proj - proj).norm() < 1e-09

def test_povm_dm_helper_rejects_non_hermitian_with_tol_s0_64():
    bad_dm = Qobj(np.array([[0.0001j, 0.0], [0.0, 0.0]]))
    collapsed, probs = _measurement_statistics_povm_dm(bad_dm, [basis(2, 0).proj(), basis(2, 1).proj()], tol=0.01)
    assert probs[0] == pytest.approx(0.0)
    assert collapsed[0] is None

def test_povm_public_tol_zeroes_tiny_probability_s0_65():
    state = (basis(2, 0) + 0.0001 * basis(2, 1)).unit()
    collapsed, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)], tol=0.0001)
    assert probs[0] == pytest.approx(1.0, abs=1e-06)
    assert probs[1] == 0.0
    assert collapsed[1] is None

def test_povm_public_small_tol_keeps_tiny_probability_s0_66():
    state = (basis(2, 0) + 0.0001 * basis(2, 1)).unit()
    collapsed, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)], tol=1e-12)
    assert probs[1] > 0.0
    assert collapsed[1] is not None

def test_measure_povm_returns_int_index_s0_67():
    np.random.seed(0)
    ops = [basis(3, i) for i in range(3)]
    index, _ = measure_povm(basis(3, 2), ops)
    assert isinstance(index, int)
    assert index == 2

def test_measure_observable_returns_float_value_s0_68():
    np.random.seed(0)
    value, _ = measure_observable(basis(2, 0), sigmaz())
    assert isinstance(value, (float, np.floating))

# === Segment 1 ===
import numpy as np
import pytest
import qutip.measurement as qm
from qutip import Qobj, basis, ket2dm, qeye, qzero, rand_dm, rand_ket, sigmaz, sigmax, sigmay, tensor
from qutip.measurement import _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input, measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(d=2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _complex_ket(d=2, seed=11):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v, dims=[[d], [1]])

def test_qsc_r1_povm_dm_op_dag_non_identity_s1_1():
    """op.dag() must strictly differ from op; verify st = op rho op^dag."""
    d = 2
    rho = _complex_rho(d, seed=42)
    rng = np.random.default_rng(123)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    E0 = A.conj().T @ A
    s = np.trace(E0).real
    op0 = Qobj(A / np.sqrt(s), dims=[[d], [d]])
    assert not np.allclose(op0.full(), op0.dag().full())
    E1 = np.eye(d) - E0 / s
    w, V = np.linalg.eigh(E1)
    w = np.clip(w, 0, None)
    op1 = Qobj(V @ np.diag(np.sqrt(w)) @ V.conj().T, dims=[[d], [d]])
    ops = [op0, op1]
    tot = sum(((o.dag() * o).full() for o in ops))
    np.testing.assert_allclose(tot, np.eye(d), rtol=1e-06, atol=1e-07)
    states, probs = _measurement_statistics_povm_dm(rho, ops)
    rho_np = rho.full()
    for i, op in enumerate(ops):
        op_np = op.full()
        st_ref = op_np @ rho_np @ op_np.conj().T
        p_ref = np.trace(st_ref).real
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        if p_ref > 1e-12:
            np.testing.assert_allclose(states[i].full(), st_ref / p_ref, rtol=1e-06, atol=1e-07)
        else:
            assert states[i] is None
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    op0_np = op0.full()
    st_wrong = op0_np @ rho_np @ op0_np
    st_right = op0_np @ rho_np @ op0_np.conj().T
    assert not np.allclose(st_wrong, st_right)

def test_qsc_r1_povm_dm_op_dag_imaginary_phase_s1_2():
    """Use a phase-rich non-Hermitian op to make op.dag() differ by phase."""
    d = 2
    rho = _complex_rho(d, seed=99)
    phase = np.exp(1j * np.pi / 3)
    A = np.array([[1.0, 0.3], [0.3, phase]], dtype=complex)
    E0 = A.conj().T @ A
    s = np.trace(E0).real
    op0 = Qobj(A / np.sqrt(s), dims=[[d], [d]])
    E1 = np.eye(d) - E0 / s
    w, V = np.linalg.eigh(E1)
    w = np.clip(w, 0, None)
    op1 = Qobj(V @ np.diag(np.sqrt(w)) @ V.conj().T, dims=[[d], [d]])
    states, probs = _measurement_statistics_povm_dm(rho, [op0, op1])
    rho_np = rho.full()
    op0_np = op0.full()
    st_ref = op0_np @ rho_np @ op0_np.conj().T
    p_ref = np.trace(st_ref).real
    np.testing.assert_allclose(probs[0], p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[0].full(), st_ref / p_ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(states[0].full()))) > 0.001

def test_qsc_r1_povm_ket_complex_phase_s1_3():
    d = 2
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[d], [1]])
    ops = [basis(d, 0).proj(), basis(d, 1).proj()]
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    psi_np = psi.full().ravel()
    for i, op in enumerate(ops):
        v = op.full() @ psi_np
        p_ref = np.vdot(v, v).real
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        if p_ref > 1e-12:
            np.testing.assert_allclose(states[i].full().ravel(), v / np.sqrt(p_ref), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_ket_zero_probability_none_s1_4():
    d = 2
    psi = basis(d, 0)
    ops = [basis(d, 0).proj(), basis(d, 1).proj()]
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    assert states[1] is None
    assert probs[1] == 0.0
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_povm_ket_ops_s1_5():
    d = 2
    psi = _complex_ket(d, seed=5)
    k0 = basis(d, 0)
    k1 = basis(d, 1)
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    psi_np = psi.full().ravel()
    p0_ref = abs(psi_np[0]) ** 2
    p1_ref = abs(psi_np[1]) ** 2
    np.testing.assert_allclose(probs, [p0_ref, p1_ref], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_povm_not_identity_raises_s1_6():
    d = 2
    psi = _complex_ket(d, seed=5)
    ops = [basis(d, 0).proj(), basis(d, 0).proj()]
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(psi, ops)

def test_qsc_r1_measurement_statistics_observable_complex_s1_7():
    d = 2
    psi = _complex_ket(d, seed=13)
    U = _complex_unitary(d, seed=21)
    H = U @ np.diag([1.0, -2.0]) @ U.conj().T
    H = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(psi, H)
    psi_np = psi.full().ravel()
    w, V = np.linalg.eigh(H.full())
    for i in range(len(values)):
        idx = np.argmin(np.abs(w - values[i]))
        v = V[:, idx]
        P = np.outer(v, v.conj())
        p_ref = np.vdot(psi_np, P @ psi_np).real
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(projectors[i].full(), P, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_degenerate_s1_8():
    d = 2
    psi = _complex_ket(d, seed=17)
    H = qeye(d)
    values, projectors, probs = measurement_statistics_observable(psi, H)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_dm_s1_9():
    d = 2
    rho = _complex_rho(d, seed=33)
    H = sigmaz()
    values, projectors, probs = measurement_statistics_observable(rho, H)
    rho_np = rho.full()
    for i in range(len(values)):
        P = projectors[i].full()
        p_ref = np.trace(P @ rho_np).real
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_ket_s1_10():
    d = 2
    psi = _complex_ket(d, seed=41)
    H = sigmaz()
    np.random.seed(0)
    val, state = measure_observable(psi, H)
    assert val in (1.0, -1.0)
    H_np = H.full()
    s_np = state.full().ravel()
    np.testing.assert_allclose(H_np @ s_np, val * s_np, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(s_np), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_dm_s1_11():
    d = 2
    rho = _complex_rho(d, seed=43)
    H = sigmaz()
    np.random.seed(1)
    val, state = measure_observable(rho, H)
    assert val in (1.0, -1.0)
    s_np = state.full()
    np.testing.assert_allclose(np.trace(s_np), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(s_np @ s_np), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dispatch_observable_s1_12():
    d = 2
    psi = _complex_ket(d, seed=51)
    H = sigmaz()
    values, projectors, probs = measurement_statistics(psi, H)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.random.seed(3)
    val, state = measure(psi, H)
    assert val in (1.0, -1.0)

def test_qsc_r1_dispatch_povm_s1_13():
    d = 2
    psi = _complex_ket(d, seed=53)
    ops = [basis(d, 0).proj(), basis(d, 1).proj()]
    states, probs = measurement_statistics(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.random.seed(4)
    idx, state = measure(psi, ops)
    assert idx in (0, 1)

def test_qsc_r1_verify_input_type_errors_s1_14():
    d = 2
    psi = basis(d, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input(np.eye(d), psi)
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(sigmaz(), np.eye(d))

def test_qsc_r1_verify_input_value_errors_s1_15():
    d = 2
    psi = basis(d, 0)
    with pytest.raises(ValueError, match='op must be all operators'):
        _verify_input(basis(d, 0), psi)
    psi3 = basis(3, 0)
    with pytest.raises(ValueError, match='dims should be compatible'):
        _verify_input(sigmaz(), psi3)
    rho3 = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError, match='dims should match'):
        _verify_input(sigmaz(), rho3)
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(sigmaz(), sup)

def test_qsc_r1_observable_two_qubit_complex_s1_16():
    psi_np = np.zeros(4, dtype=complex)
    psi_np[0] = 0.6
    psi_np[3] = 0.8 * np.exp(1j * np.pi / 3)
    psi = Qobj(psi_np, dims=[[2, 2], [1, 1]])
    H = tensor(sigmaz(), sigmaz())
    values, projectors, probs = measurement_statistics_observable(psi, H)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_covariance_under_unitary_s1_17():
    d = 2
    psi = _complex_ket(d, seed=61)
    H = sigmaz()
    U = Qobj(_complex_unitary(d, seed=63), dims=[[d], [d]])
    psi_rot = U * psi
    H_rot = U * H * U.dag()
    v1, p1, pr1 = measurement_statistics_observable(psi, H)
    v2, p2, pr2 = measurement_statistics_observable(psi_rot, H_rot)
    np.testing.assert_allclose(sorted(v1), sorted(v2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(pr1), sorted(pr2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_povm_dm_complex_ops_s1_18():
    d = 2
    rho = _complex_rho(d, seed=71)
    rng = np.random.default_rng(73)
    A0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    E0 = A0.conj().T @ A0
    s = np.trace(E0).real
    op0 = Qobj(A0 / np.sqrt(s), dims=[[d], [d]])
    E1 = np.eye(d) - E0 / s
    w, V = np.linalg.eigh(E1)
    w = np.clip(w, 0, None)
    op1 = Qobj(V @ np.diag(np.sqrt(w)) @ V.conj().T, dims=[[d], [d]])
    states, probs = measurement_statistics_povm(rho, [op0, op1])
    rho_np = rho.full()
    for i, op in enumerate([op0, op1]):
        op_np = op.full()
        st_ref = op_np @ rho_np @ op_np.conj().T
        p_ref = np.trace(st_ref).real
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        if p_ref > 1e-12:
            np.testing.assert_allclose(states[i].full(), st_ref / p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_dm_s1_19():
    d = 2
    rho = _complex_rho(d, seed=79)
    ops = [basis(d, 0).proj(), basis(d, 1).proj()]
    np.random.seed(5)
    idx, state = measure_povm(rho, ops)
    assert idx in (0, 1)
    s_np = state.full()
    np.testing.assert_allclose(np.trace(s_np), 1.0, rtol=1e-06, atol=1e-07)
    expected = basis(d, idx).proj().full()
    np.testing.assert_allclose(s_np, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_odd_y_pauli_s1_20():
    d = 2
    psi = _complex_ket(d, seed=83)
    H = sigmay()
    values, projectors, probs = measurement_statistics_observable(psi, H)
    psi_np = psi.full().ravel()
    exp_ref = np.vdot(psi_np, H.full() @ psi_np).real
    exp_got = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(exp_got, exp_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
import qutip.measurement as qm
from qutip import Qobj, basis, ket2dm, qeye, qzero, rand_dm, rand_ket, sigmaz, sigmax, sigmay, tensor
from qutip.measurement import _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input, measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _complex_rho_s2(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s2(d=2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _complex_ket_s2(d=2, seed=11):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v, dims=[[d], [1]])

def test_qsc_r1_measure_povm_ket_s2_1():
    d = 2
    psi = _complex_ket_s2(d, seed=47)
    ops = [basis(d, 0).proj(), basis(d, 1).proj()]
    np.random.seed(2)
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    expected = basis(d, idx).full().ravel()
    actual = state.full().ravel()
    np.testing.assert_allclose(np.outer(actual, np.conj(actual)), np.outer(expected, np.conj(expected)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(actual), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
import qutip.measurement as qm
from qutip import Qobj, basis, ket2dm, qeye, qzero, rand_dm, rand_ket, sigmaz, sigmax, sigmay, tensor
from qutip.measurement import _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input, measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _complex_ket_s3(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_dm(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s3(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _complex_hermitian(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def test_qsc_r2_verify_input_accepts_ket_and_dm_s3_1():
    ket = _complex_ket_s3(2, seed=1)
    dm = _complex_dm(2, seed=2)
    op = _complex_hermitian(2, seed=3)
    assert _verify_input(op, ket) is None
    assert _verify_input(op, dm) is None

def test_qsc_r2_verify_input_type_errors_s3_2():
    ket = _complex_ket_s3(2, seed=1)
    op = _complex_hermitian(2, seed=3)
    with pytest.raises(TypeError):
        _verify_input(np.eye(2), ket)
    with pytest.raises(TypeError):
        _verify_input(op, np.array([1.0, 0.0]))

def test_qsc_r2_verify_input_value_errors_s3_3():
    ket = _complex_ket_s3(2, seed=1)
    dm = _complex_dm(2, seed=2)
    op3 = _complex_hermitian(3, seed=4)
    with pytest.raises(ValueError):
        _verify_input(op3, ket)
    with pytest.raises(ValueError):
        _verify_input(op3, dm)
    with pytest.raises(ValueError):
        _verify_input(ket, ket)
    bra = ket.dag()
    with pytest.raises(ValueError):
        _verify_input(op3, bra)

def test_qsc_r2_povm_ket_direct_quantitative_s3_4():
    psi = _complex_ket_s3(2, seed=5)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    psi_np = psi.full().ravel()
    p0 = abs(np.vdot(psi_np, ops[0].full() @ psi_np))
    p1 = abs(np.vdot(psi_np, ops[1].full() @ psi_np))
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st, op, p in zip(states, ops, probs):
        if p > 1e-12:
            expected = op.full() @ psi_np / np.sqrt(p)
            np.testing.assert_allclose(st.full().ravel(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_ket_zero_probability_none_s3_5():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-07)
    assert probs[1] == 0.0
    assert states[1] is None
    np.testing.assert_allclose(states[0].full().ravel(), [1, 0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_dm_direct_quantitative_s3_6():
    rho = _complex_dm(2, seed=6)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = _measurement_statistics_povm_dm(rho, ops)
    rho_np = rho.full()
    for op, p, st in zip(ops, probs, states):
        K = op.full()
        expected_p = np.real(np.trace(K @ rho_np @ K.conj().T))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)
        if expected_p > 1e-12:
            expected_st = K @ rho_np @ K.conj().T / expected_p
            np.testing.assert_allclose(st.full(), expected_st, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_povm_ket_identity_sum_s3_7():
    psi = _complex_ket_s3(2, seed=7)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    for op, p, st in zip(ops, probs, states):
        expected_p = abs(np.vdot(psi_np, op.full() @ psi_np))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)
        if expected_p > 1e-12:
            expected = op.full() @ psi_np / np.sqrt(expected_p)
            np.testing.assert_allclose(st.full().ravel(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_povm_dm_identity_sum_s3_8():
    rho = _complex_dm(2, seed=8)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    rho_np = rho.full()
    for op, p, st in zip(ops, probs, states):
        K = op.full()
        expected_p = np.real(np.trace(K @ rho_np @ K.conj().T))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)
        if expected_p > 1e-12:
            expected_st = K @ rho_np @ K.conj().T / expected_p
            np.testing.assert_allclose(st.full(), expected_st, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_povm_ket_ops_as_kets_s3_9():
    psi = _complex_ket_s3(2, seed=9)
    kets = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, kets)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    for k, p in zip(kets, probs):
        expected_p = abs(np.vdot(psi_np, k.full().ravel())) ** 2
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_povm_not_identity_raises_s3_10():
    psi = _complex_ket_s3(2, seed=10)
    ops = [basis(2, 0).proj(), 0.5 * basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_r2_measurement_statistics_povm_complex_unitary_povm_s3_11():
    U = _complex_unitary_s3(2, seed=11)
    psi = _complex_ket_s3(2, seed=12)
    e0 = U * basis(2, 0).proj() * U.dag()
    e1 = U * basis(2, 1).proj() * U.dag()
    states, probs = measurement_statistics_povm(psi, [e0, e1])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    for e, p in zip([e0, e1], probs):
        expected_p = abs(np.vdot(psi_np, e.full() @ psi_np))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_observable_ket_quantitative_s3_12():
    psi = _complex_ket_s3(2, seed=13)
    op = _complex_hermitian(2, seed=14)
    values, projectors, probs = measurement_statistics_observable(psi, op)
    evals, evecs = op.eigenstates()
    psi_np = psi.full().ravel()
    expected_probs = []
    for ev, evec in zip(evals, evecs):
        v = evec.full().ravel()
        expected_probs.append(abs(np.vdot(v, psi_np)) ** 2)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for P in projectors:
        P_np = P.full()
        np.testing.assert_allclose(P_np @ P_np, P_np, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(P_np), 1.0, rtol=1e-06, atol=1e-07)
    for v in values:
        assert np.min(np.abs(evals - v)) < 1e-06

def test_qsc_r2_measurement_statistics_observable_dm_quantitative_s3_13():
    rho = _complex_dm(2, seed=15)
    op = _complex_hermitian(2, seed=16)
    values, projectors, probs = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    rho_np = rho.full()
    for P, p in zip(projectors, probs):
        P_np = P.full()
        expected_p = np.real(np.trace(P_np @ rho_np))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_observable_degenerate_s3_14():
    psi = _complex_ket_s3(2, seed=17)
    op = qeye(2)
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_observable_zero_probability_omitted_s3_15():
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_ket_returns_valid_s3_16():
    np.random.seed(42)
    psi = _complex_ket_s3(2, seed=18)
    op = _complex_hermitian(2, seed=19)
    evals, evecs = op.eigenstates()
    val, state = measure_observable(psi, op)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    residual = op * state - val * state
    np.testing.assert_allclose(residual.full(), 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_dm_returns_valid_s3_17():
    np.random.seed(42)
    rho = _complex_dm(2, seed=20)
    op = _complex_hermitian(2, seed=21)
    evals, _ = op.eigenstates()
    val, state = measure_observable(rho, op)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    residual = op * state - val * state
    np.testing.assert_allclose(residual.full(), 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_povm_returns_valid_s3_18():
    np.random.seed(42)
    psi = _complex_ket_s3(2, seed=22)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    P = ops[idx]
    np.testing.assert_allclose((P * state).full(), state.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_povm_dm_returns_valid_s3_19():
    np.random.seed(42)
    rho = _complex_dm(2, seed=23)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    P = ops[idx]
    np.testing.assert_allclose((P * state * P).full(), state.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_measurement_statistics_observable_s3_20():
    psi = _complex_ket_s3(2, seed=24)
    op = _complex_hermitian(2, seed=25)
    res = measurement_statistics(psi, op)
    res_direct = measurement_statistics_observable(psi, op)
    assert len(res) == len(res_direct) == 3
    np.testing.assert_allclose(res[0], res_direct[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[2], res_direct[2], rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_measurement_statistics_povm_s3_21():
    psi = _complex_ket_s3(2, seed=26)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    res = measurement_statistics(psi, ops)
    res_direct = measurement_statistics_povm(psi, ops)
    assert len(res) == len(res_direct) == 2
    np.testing.assert_allclose(res[1], res_direct[1], rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_measure_observable_s3_22():
    np.random.seed(42)
    psi = _complex_ket_s3(2, seed=27)
    op = _complex_hermitian(2, seed=28)
    val, state = measure(psi, op)
    evals, _ = op.eigenstates()
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_measure_povm_s3_23():
    np.random.seed(42)
    psi = _complex_ket_s3(2, seed=29)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_observable_two_qubit_s3_24():
    psi = Qobj(np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    op = tensor(sigmaz(), sigmaz())
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_vs_povm_consistency_s3_25():
    psi = _complex_ket_s3(2, seed=30)
    values, projectors, probs_obs = measurement_statistics_observable(psi, sigmaz())
    povm_ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    _, probs_povm = measurement_statistics_povm(psi, povm_ops)
    if len(probs_obs) == 2:
        np.testing.assert_allclose(probs_obs[0], probs_povm[1], rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(probs_obs[1], probs_povm[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_basis_change_invariance_s3_26():
    psi = _complex_ket_s3(2, seed=31)
    op = _complex_hermitian(2, seed=32)
    V = _complex_unitary_s3(2, seed=33)
    psi_rot = V * psi
    op_rot = V * op * V.dag()
    _, _, probs1 = measurement_statistics_observable(psi, op)
    _, _, probs2 = measurement_statistics_observable(psi_rot, op_rot)
    np.testing.assert_allclose(sorted(probs1), sorted(probs2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_basis_change_invariance_s3_27():
    psi = _complex_ket_s3(2, seed=34)
    V = _complex_unitary_s3(2, seed=35)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    ops_rot = [V * op * V.dag() for op in ops]
    psi_rot = V * psi
    _, probs1 = measurement_statistics_povm(psi, ops)
    _, probs2 = measurement_statistics_povm(psi_rot, ops_rot)
    np.testing.assert_allclose(probs1, probs2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_ket_vs_dm_consistency_s3_28():
    np.random.seed(42)
    psi = _complex_ket_s3(2, seed=36)
    rho = ket2dm(psi)
    op = _complex_hermitian(2, seed=37)
    _, _, probs_ket = measurement_statistics_observable(psi, op)
    _, _, probs_dm = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_ket_vs_dm_consistency_s3_29():
    psi = _complex_ket_s3(2, seed=38)
    rho = ket2dm(psi)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    _, probs_ket = measurement_statistics_povm(psi, ops)
    _, probs_dm = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r2_noncommuting_observables_s3_30():
    psi = _complex_ket_s3(2, seed=39)
    A = sigmax()
    B = sigmay() + 0.5 * sigmaz()
    assert np.linalg.norm((A * B - B * A).full()) > 1e-06
    _, _, probsA = measurement_statistics_observable(psi, A)
    _, _, probsB = measurement_statistics_observable(psi, B)
    np.testing.assert_allclose(sum(probsA), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probsB), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_asymmetric_two_qubit_observable_s3_31():
    psi = Qobj(np.array([0.6, 0.3, 0.2, 0.7 * np.exp(1j * np.pi / 4)]), dims=[[2, 2], [1, 1]])
    psi = psi / psi.norm()
    op = tensor(sigmaz(), qeye(2))
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    exp_val = np.real(np.vdot(psi_np, op.full() @ psi_np))
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_val, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tol_parameter_povm_s3_32():
    psi = _complex_ket_s3(2, seed=42)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=1000000.0)
    assert all((p == 0.0 for p in probs))
    assert all((s is None for s in states))

def test_qsc_r2_odd_y_pauli_observable_s3_33():
    psi = _complex_ket_s3(2, seed=43)
    op = sigmay()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    exp_val = np.real(np.vdot(psi_np, op.full() @ psi_np))
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_val, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_complex_unitary_rotated_basis_s3_34():
    U = _complex_unitary_s3(2, seed=44)
    psi = _complex_ket_s3(2, seed=45)
    ops = [U * basis(2, i).proj() * U.dag() for i in range(2)]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    for op, p, st in zip(ops, probs, states):
        K = op.full()
        expected_p = abs(np.vdot(psi_np, K @ psi_np))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)
        if expected_p > 1e-12:
            expected = K @ psi_np / np.sqrt(expected_p)
            np.testing.assert_allclose(st.full().ravel(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_dm_complex_unitary_rotated_basis_s3_35():
    U = _complex_unitary_s3(2, seed=46)
    rho = _complex_dm(2, seed=47)
    ops = [U * basis(2, i).proj() * U.dag() for i in range(2)]
    states, probs = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    rho_np = rho.full()
    for op, p, st in zip(ops, probs, states):
        K = op.full()
        expected_p = np.real(np.trace(K @ rho_np @ K.conj().T))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)
        if expected_p > 1e-12:
            expected_st = K @ rho_np @ K.conj().T / expected_p
            np.testing.assert_allclose(st.full(), expected_st, rtol=1e-06, atol=1e-07)

def test_qsc_r2_three_dim_observable_s3_36():
    psi = _complex_ket_s3(3, seed=48)
    op = _complex_hermitian(3, seed=49)
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    exp_val = np.real(np.vdot(psi_np, op.full() @ psi_np))
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_val, rtol=1e-06, atol=1e-07)

def test_qsc_r2_three_dim_povm_s3_37():
    psi = _complex_ket_s3(3, seed=50)
    ops = [basis(3, i).proj() for i in range(3)]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    for op, p in zip(ops, probs):
        expected_p = abs(np.vdot(psi_np, op.full() @ psi_np))
        np.testing.assert_allclose(p, expected_p, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
import qutip.measurement as qm
from qutip import Qobj, basis, ket2dm, qeye, qzero, rand_dm, rand_ket, sigmaz, sigmax, sigmay, tensor
from qutip.measurement import _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input, measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _complex_ket_s4(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_dm_s4(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s4(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _complex_hermitian_s4(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def test_qsc_r2_odd_y_pauli_two_qubit_s4_1():
    psi = Qobj(np.array([0.5, 0.5j, 0.5, -0.5j]), dims=[[2, 2], [1, 1]])
    psi = psi / psi.norm()
    op = tensor(sigmax(), sigmay())
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    exp_val = np.real(np.vdot(psi_np, op.full() @ psi_np))
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_val, rtol=1e-06, atol=1e-07)
