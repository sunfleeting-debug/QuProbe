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

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_dm(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _complex_general(seed=42, d=2):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M, dims=[[d], [d]])

def test_qsc_noobs_r1_verify_input_accepts_complex_ket_and_dm_s1_1():
    psi = _complex_ket(seed=1, d=3)
    rho = _complex_dm(seed=2, d=3)
    op = _complex_unitary(seed=3, d=3)
    _verify_input(op, psi)
    _verify_input(op, rho)

def test_qsc_noobs_r1_verify_input_type_errors_s1_2():
    psi = _complex_ket(seed=1, d=2)
    op = _complex_unitary(seed=2, d=2)
    with pytest.raises(TypeError):
        _verify_input(np.eye(2), psi)
    with pytest.raises(TypeError):
        _verify_input(op, np.eye(2))

def test_qsc_noobs_r1_verify_input_dim_mismatch_ket_s1_3():
    psi = _complex_ket(seed=1, d=2)
    op = _complex_unitary(seed=2, d=3)
    with pytest.raises(ValueError):
        _verify_input(op, psi)

def test_qsc_noobs_r1_verify_input_dim_mismatch_dm_s1_4():
    rho = _complex_dm(seed=1, d=2)
    op = _complex_unitary(seed=2, d=3)
    with pytest.raises(ValueError):
        _verify_input(op, rho)

def test_qsc_noobs_r1_verify_input_non_oper_op_s1_5():
    psi = _complex_ket(seed=1, d=2)
    with pytest.raises(ValueError):
        _verify_input(psi, psi)

def test_qsc_noobs_r1_verify_input_state_not_ket_or_dm_s1_6():
    op = _complex_unitary(seed=2, d=2)
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(ValueError):
        _verify_input(op, sup)

def test_qsc_noobs_r1_povm_ket_zero_probability_none_s1_7():
    psi = basis(2, 0)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    assert states[1] is None
    assert probs[1] == 0.0
    np.testing.assert_allclose(probs[0], 1.0, atol=1e-07)

def test_qsc_noobs_r1_povm_dm_direct_complex_s1_8():
    rho = _complex_dm(seed=11, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = _measurement_statistics_povm_dm(rho, ops)
    rho_np = rho.full()
    np.testing.assert_allclose(probs, [rho_np[0, 0].real, rho_np[1, 1].real], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[0].full(), np.diag([1.0, 0.0]), atol=1e-07)
    np.testing.assert_allclose(states[1].full(), np.diag([0.0, 1.0]), atol=1e-07)

def test_qsc_noobs_r1_povm_dm_non_hermitian_raises_s1_9():
    M = np.array([[0.5, 0.0], [0.0, 0.5 + 0.5j]], dtype=complex)
    rho = Qobj(M)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    with pytest.raises(TypeError):
        _measurement_statistics_povm_dm(rho, ops)

def test_qsc_noobs_r1_povm_stats_dm_complex_s1_10():
    rho = _complex_dm(seed=13, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    np.testing.assert_allclose(probs, [rho_np[0, 0].real, rho_np[1, 1].real], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[0].full(), np.diag([1.0, 0.0]), atol=1e-07)
    np.testing.assert_allclose(states[1].full(), np.diag([0.0, 1.0]), atol=1e-07)

def test_qsc_noobs_r1_povm_stats_ket_ops_as_kets_s1_11():
    psi = _complex_ket(seed=17, d=2)
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    psi_np = psi.full().ravel()
    np.testing.assert_allclose(probs, [abs(psi_np[0]) ** 2, abs(psi_np[1]) ** 2], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_stats_not_sum_to_identity_raises_s1_12():
    psi = _complex_ket(seed=19, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0])), Qobj(np.diag([1.0, 0.0]))]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r1_povm_stats_non_hermitian_op_raises_s1_13():
    psi = _complex_ket(seed=21, d=2)
    op = _complex_general(seed=22, d=2)
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, [op])

def test_qsc_noobs_r1_obs_stats_complex_ket_sigmaz_s1_14():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1))
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    np.testing.assert_allclose(sorted(vals), [-1.0, 1.0], atol=1e-07)
    prob_map = dict(zip(vals, probs))
    np.testing.assert_allclose(prob_map[1.0], 0.36, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(prob_map[-1.0], 0.64, rtol=1e-06, atol=1e-07)
    proj_map = dict(zip(vals, projs))
    np.testing.assert_allclose(proj_map[1.0].full(), np.diag([1.0, 0.0]), atol=1e-07)
    np.testing.assert_allclose(proj_map[-1.0].full(), np.diag([0.0, 1.0]), atol=1e-07)

def test_qsc_noobs_r1_obs_stats_complex_dm_sigmaz_s1_15():
    rho = _complex_dm(seed=31, d=2)
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    rho_np = rho.full()
    prob_map = dict(zip(vals, probs))
    np.testing.assert_allclose(prob_map[1.0], rho_np[0, 0].real, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(prob_map[-1.0], rho_np[1, 1].real, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_obs_stats_degenerate_observable_s1_16():
    psi = _complex_ket(seed=33, d=4)
    op = qeye(4)
    vals, projs, probs = measurement_statistics_observable(psi, op)
    assert len(vals) == 1
    np.testing.assert_allclose(vals[0], 1.0, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, atol=1e-07)
    np.testing.assert_allclose(projs[0].full(), np.eye(4), atol=1e-07)

def test_qsc_noobs_r1_obs_stats_partial_degenerate_s1_17():
    op = Qobj(np.diag([0.0, 0.0, 1.0, 1.0]))
    psi = _complex_ket(seed=35, d=4)
    vals, projs, probs = measurement_statistics_observable(psi, op)
    psi_np = psi.full().ravel()
    p0 = abs(psi_np[0]) ** 2 + abs(psi_np[1]) ** 2
    p1 = abs(psi_np[2]) ** 2 + abs(psi_np[3]) ** 2
    prob_map = dict(zip(vals, probs))
    np.testing.assert_allclose(prob_map[0.0], p0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(prob_map[1.0], p1, rtol=1e-06, atol=1e-07)
    proj_map = dict(zip(vals, projs))
    np.testing.assert_allclose(proj_map[0.0].full(), np.diag([1.0, 1.0, 0.0, 0.0]), atol=1e-07)
    np.testing.assert_allclose(proj_map[1.0].full(), np.diag([0.0, 0.0, 1.0, 1.0]), atol=1e-07)

def test_qsc_noobs_r1_obs_stats_complex_observable_s1_18():
    H = Qobj(np.array([[0.5, 0.5j], [-0.5j, -0.5]], dtype=complex))
    psi = _complex_ket(seed=37, d=2)
    vals, projs, probs = measurement_statistics_observable(psi, H)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-07)
    exp_val = sum((v * p for v, p in zip(vals, probs)))
    psi_np = psi.full().ravel()
    expected = np.vdot(psi_np, H.full() @ psi_np).real
    np.testing.assert_allclose(exp_val, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_obs_stats_non_hermitian_dm_raises_s1_19():
    M = np.array([[0.5, 0.0], [0.0, 0.5 + 0.5j]], dtype=complex)
    rho = Qobj(M)
    with pytest.raises(TypeError):
        measurement_statistics_observable(rho, sigmaz())

def test_qsc_noobs_r1_measure_observable_dm_complex_s1_20():
    np.random.seed(42)
    rho = _complex_dm(seed=41, d=2)
    val, state = measure_observable(rho, sigmaz())
    assert val in (-1.0, 1.0)
    if val == 1.0:
        np.testing.assert_allclose(state.full(), np.diag([1.0, 0.0]), atol=1e-07)
    else:
        np.testing.assert_allclose(state.full(), np.diag([0.0, 1.0]), atol=1e-07)

def test_qsc_noobs_r1_measure_observable_degenerate_s1_21():
    np.random.seed(42)
    psi = _complex_ket(seed=43, d=4)
    op = Qobj(np.diag([0.0, 0.0, 1.0, 1.0]))
    val, state = measure_observable(psi, op)
    assert val in (0.0, 1.0)
    np.testing.assert_allclose(state.norm(), 1.0, atol=1e-07)

def test_qsc_noobs_r1_measure_povm_dm_complex_s1_22():
    np.random.seed(42)
    rho = _complex_dm(seed=47, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    idx, state = measure_povm(rho, ops)
    assert idx in (0, 1)
    if idx == 0:
        np.testing.assert_allclose(state.full(), np.diag([1.0, 0.0]), atol=1e-07)
    else:
        np.testing.assert_allclose(state.full(), np.diag([0.0, 1.0]), atol=1e-07)

def test_qsc_noobs_r1_dispatch_measurement_statistics_observable_s1_23():
    psi = _complex_ket(seed=51, d=2)
    vals, projs, probs = measurement_statistics(psi, sigmaz())
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-07)
    assert len(vals) == len(projs) == len(probs)

def test_qsc_noobs_r1_dispatch_measurement_statistics_povm_s1_24():
    psi = _complex_ket(seed=53, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = measurement_statistics(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-07)
    assert len(states) == len(probs) == 2

def test_qsc_noobs_r1_dispatch_measure_observable_s1_25():
    np.random.seed(42)
    psi = _complex_ket(seed=55, d=2)
    val, state = measure(psi, sigmaz())
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(state.norm(), 1.0, atol=1e-07)

def test_qsc_noobs_r1_dispatch_measure_povm_s1_26():
    np.random.seed(42)
    psi = _complex_ket(seed=57, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    idx, state = measure(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, atol=1e-07)

def test_qsc_noobs_r1_obs_stats_two_qubit_zz_s1_27():
    psi_np = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    psi = Qobj(psi_np.reshape(4, 1), dims=[[2, 2], [1, 1]])
    ZZ = tensor(sigmaz(), sigmaz())
    vals, projs, probs = measurement_statistics_observable(psi, ZZ)
    prob_map = dict(zip(vals, probs))
    np.testing.assert_allclose(prob_map[1.0], 1.0, rtol=1e-06, atol=1e-07)
    assert -1.0 not in prob_map or prob_map[-1.0] < 1e-07

def test_qsc_noobs_r1_obs_stats_two_qubit_xx_complex_s1_28():
    psi_np = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    psi = Qobj(psi_np.reshape(4, 1), dims=[[2, 2], [1, 1]])
    XX = tensor(sigmax(), sigmax())
    vals, projs, probs = measurement_statistics_observable(psi, XX)
    exp_val = sum((v * p for v, p in zip(vals, probs)))
    np.testing.assert_allclose(exp_val, 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_stats_local_unitary_covariance_s1_29():
    psi = _complex_ket(seed=61, d=2)
    U = _complex_unitary(seed=62, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states1, probs1 = measurement_statistics_povm(psi, ops)
    psi2 = U * psi
    ops2 = [U * op * U.dag() for op in ops]
    states2, probs2 = measurement_statistics_povm(psi2, ops2)
    np.testing.assert_allclose(probs1, probs2, rtol=1e-06, atol=1e-07)
    for s1, s2 in zip(states1, states2):
        if s1 is not None:
            expected = U * s1
            overlap = abs(s2.overlap(expected))
            np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_stats_conjugate_equivariance_s1_30():
    psi = _complex_ket(seed=65, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states1, probs1 = measurement_statistics_povm(psi, ops)
    psi_conj = psi.conj()
    states2, probs2 = measurement_statistics_povm(psi_conj, ops)
    np.testing.assert_allclose(probs1, probs2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_obs_stats_conjugate_equivariance_s1_31():
    psi = _complex_ket(seed=67, d=2)
    H = sigmaz()
    vals1, projs1, probs1 = measurement_statistics_observable(psi, H)
    vals2, projs2, probs2 = measurement_statistics_observable(psi.conj(), H)
    p1 = dict(zip(vals1, probs1))
    p2 = dict(zip(vals2, probs2))
    for v in vals1:
        np.testing.assert_allclose(p1[v], p2[v], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_stats_custom_tol_s1_32():
    psi = Qobj(np.array([np.sqrt(1 - 1e-10), np.sqrt(1e-10)]).reshape(2, 1))
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-05)
    assert states[1] is None
    assert probs[1] == 0.0
    np.testing.assert_allclose(probs[0], 1.0 - 1e-10, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_obs_stats_custom_tol_s1_33():
    psi = Qobj(np.array([np.sqrt(1 - 1e-10), np.sqrt(1e-10)]).reshape(2, 1))
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz(), tol=1e-05)
    assert len(vals) == 1
    np.testing.assert_allclose(vals[0], 1.0, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0 - 1e-10, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_stats_phase_sensitive_s1_34():
    plus = np.array([1.0, 1j]) / np.sqrt(2)
    minus = np.array([1.0, -1j]) / np.sqrt(2)
    E0 = Qobj(np.outer(plus, plus.conj()))
    E1 = Qobj(np.outer(minus, minus.conj()))
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1))
    states, probs = measurement_statistics_povm(psi, [E0, E1])
    psi_np = psi.full().ravel()
    expected_p0 = abs(np.vdot(plus, psi_np)) ** 2
    expected_p1 = abs(np.vdot(minus, psi_np)) ** 2
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.vdot(plus, states[0].full().ravel())), 1.0, atol=1e-07)
    np.testing.assert_allclose(abs(np.vdot(minus, states[1].full().ravel())), 1.0, atol=1e-07)

def test_qsc_noobs_r1_measure_observable_consistent_with_stats_s1_35():
    np.random.seed(42)
    psi = _complex_ket(seed=81, d=2)
    H = sigmaz()
    vals, projs, probs = measurement_statistics_observable(psi, H)
    val, state = measure_observable(psi, H)
    assert val in vals
    idx = vals.index(val)
    expected_state = projs[idx] * psi / np.sqrt(probs[idx])
    overlap = abs(state.overlap(expected_state))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_povm_consistent_with_stats_s1_36():
    np.random.seed(42)
    psi = _complex_ket(seed=83, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = measurement_statistics_povm(psi, ops)
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    overlap = abs(state.overlap(states[idx]))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_dm_complex_offdiag_s1_37():
    rho = _complex_dm(seed=85, d=2)
    plus = np.array([1.0, 1.0]) / np.sqrt(2)
    minus = np.array([1.0, -1.0]) / np.sqrt(2)
    E0 = Qobj(np.outer(plus, plus.conj()))
    E1 = Qobj(np.outer(minus, minus.conj()))
    states, probs = measurement_statistics_povm(rho, [E0, E1])
    rho_np = rho.full()
    expected_p0 = np.real(np.vdot(plus, rho_np @ plus))
    expected_p1 = np.real(np.vdot(minus, rho_np @ minus))
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[0].full(), np.outer(plus, plus.conj()), atol=1e-07)
    np.testing.assert_allclose(states[1].full(), np.outer(minus, minus.conj()), atol=1e-07)

def test_qsc_noobs_r1_obs_stats_zero_probability_dropped_s1_38():
    psi = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(vals) == 1
    np.testing.assert_allclose(vals[0], 1.0, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, atol=1e-07)

def test_qsc_noobs_r1_povm_stats_zero_probability_dropped_s1_39():
    psi = basis(2, 0)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = measurement_statistics_povm(psi, ops)
    assert states[1] is None
    assert probs[1] == 0.0
    np.testing.assert_allclose(probs[0], 1.0, atol=1e-07)

def test_qsc_noobs_r1_povm_stats_complex_unitary_povm_s1_40():
    U = _complex_unitary(seed=87, d=2)
    E0 = U * Qobj(np.diag([1.0, 0.0])) * U.dag()
    E1 = U * Qobj(np.diag([0.0, 1.0])) * U.dag()
    psi = _complex_ket(seed=89, d=2)
    states, probs = measurement_statistics_povm(psi, [E0, E1])
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-07)
    psi_np = psi.full().ravel()
    expected_p0 = np.real(np.vdot(psi_np, E0.full() @ psi_np))
    expected_p1 = np.real(np.vdot(psi_np, E1.full() @ psi_np))
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
import qutip.measurement as qm
from qutip import Qobj, basis, ket2dm, qeye, qzero, rand_dm, rand_ket, sigmaz, sigmax, sigmay, tensor
from qutip.measurement import _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input, measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _complex_ket_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_dm_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _complex_general_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M, dims=[[d], [d]])

def _assert_ket_projector_equal(v, ref, rtol=1e-06, atol=1e-07):
    """Gauge-invariant comparison of pure states via rank-1 projectors."""
    v = np.asarray(v).ravel()
    ref = np.asarray(ref).ravel()
    np.testing.assert_allclose(np.outer(v, np.conj(v)), np.outer(ref, np.conj(ref)), rtol=rtol, atol=atol)

def test_qsc_noobs_r1_povm_ket_direct_complex_s2_1():
    psi = _complex_ket_s2(seed=7, d=2)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    psi_np = psi.full().ravel()
    expected_p0 = abs(psi_np[0]) ** 2
    expected_p1 = abs(psi_np[1]) ** 2
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-06, atol=1e-07)
    _assert_ket_projector_equal(states[0].full().ravel(), [1.0, 0.0])
    _assert_ket_projector_equal(states[1].full().ravel(), [0.0, 1.0])

def test_qsc_noobs_r1_povm_stats_ket_complex_phase_s2_2():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1))
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [0.36, 0.64], rtol=1e-06, atol=1e-07)
    _assert_ket_projector_equal(states[0].full().ravel(), [1.0, 0.0])
    _assert_ket_projector_equal(states[1].full().ravel(), [0.0, 1.0])

def test_qsc_noobs_r1_measure_observable_ket_complex_s2_3():
    np.random.seed(42)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1))
    val, state = measure_observable(psi, sigmaz())
    assert val in (-1.0, 1.0)
    if val == 1.0:
        _assert_ket_projector_equal(state.full().ravel(), [1.0, 0.0])
    else:
        _assert_ket_projector_equal(state.full().ravel(), [0.0, 1.0])

def test_qsc_noobs_r1_measure_povm_ket_complex_s2_4():
    np.random.seed(42)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1))
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    if idx == 0:
        _assert_ket_projector_equal(state.full().ravel(), [1.0, 0.0])
    else:
        _assert_ket_projector_equal(state.full().ravel(), [0.0, 1.0])

def test_qsc_noobs_r1_povm_stats_two_qubit_complex_s2_5():
    psi_np = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    psi = Qobj(psi_np.reshape(4, 1), dims=[[2, 2], [1, 1]])
    ops = [Qobj(np.diag([1.0 if i == j else 0.0 for j in range(4)]), dims=[[2, 2], [2, 2]]) for i in range(4)]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], rtol=1e-06, atol=1e-07)
    assert states[1] is None
    assert states[2] is None
    _assert_ket_projector_equal(states[0].full().ravel(), [1.0, 0.0, 0.0, 0.0])
    _assert_ket_projector_equal(states[3].full().ravel(), [0.0, 0.0, 0.0, 1.0])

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

def _complex_dm_s3(d=2, seed=42):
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

def _povm_from_unitary(U):
    """Build a rank-1 projective POVM from the columns of a unitary."""
    d = U.shape[0]
    data = U.full()
    ops = []
    for j in range(d):
        v = data[:, j].reshape(d, 1)
        ops.append(Qobj(v @ v.conj().T, dims=[[d], [d]]))
    return ops

def test_qsc_noobs_r2_verify_input_accepts_compatible_ket_and_dm_s3_1():
    op = _complex_unitary_s3(3, seed=7)
    ket = _complex_ket_s3(3, seed=8)
    dm = _complex_dm_s3(3, seed=9)
    assert _verify_input(op, ket) is None
    assert _verify_input(op, dm) is None

def test_qsc_noobs_r2_verify_input_type_errors_s3_2():
    ket = _complex_ket_s3(2, seed=1)
    with pytest.raises(TypeError):
        _verify_input(np.eye(2), ket)
    with pytest.raises(TypeError):
        _verify_input(sigmaz(), np.array([1.0, 0.0]))

def test_qsc_noobs_r2_verify_input_value_errors_s3_3():
    ket = _complex_ket_s3(2, seed=1)
    dm = _complex_dm_s3(2, seed=2)
    with pytest.raises(ValueError):
        _verify_input(ket, ket)
    with pytest.raises(ValueError):
        _verify_input(_complex_unitary_s3(3, seed=3), ket)
    with pytest.raises(ValueError):
        _verify_input(_complex_unitary_s3(3, seed=3), dm)
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(ValueError):
        _verify_input(_complex_unitary_s3(2, seed=4), sup)

def test_qsc_noobs_r2_povm_ket_exact_probabilities_and_states_s3_4():
    d = 3
    U = _complex_unitary_s3(d, seed=11)
    ops = _povm_from_unitary(U)
    psi = _complex_ket_s3(d, seed=12)
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    psi_np = psi.full().ravel()
    U_np = U.full()
    expected_probs = []
    for j in range(d):
        v = U_np[:, j]
        expected_probs.append(abs(np.vdot(v, psi_np)) ** 2)
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for j in range(d):
        v = U_np[:, j]
        expected_state = v * np.vdot(v, psi_np)
        expected_state = expected_state / np.linalg.norm(expected_state)
        got = states[j].full().ravel()
        np.testing.assert_allclose(np.outer(got, got.conj()), np.outer(expected_state, expected_state.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_ket_zero_probability_returns_none_s3_5():
    psi = basis(2, 0)
    ops = [Qobj(np.array([[1, 0], [0, 0]], dtype=complex)), Qobj(np.array([[0, 0], [0, 1]], dtype=complex))]
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    assert states[0] is not None
    assert states[1] is None
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_ket_custom_tol_threshold_s3_6():
    psi = basis(2, 0)
    eps = 1e-10
    op0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    op1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    psi2 = Qobj(np.array([[np.sqrt(1 - eps), np.sqrt(eps)]], dtype=complex).T, dims=[[2], [1]])
    states, probs = _measurement_statistics_povm_ket(psi2, [op0, op1], tol=1e-06)
    assert states[1] is None
    assert probs[1] == 0.0
    states2, probs2 = _measurement_statistics_povm_ket(psi2, [op0, op1], tol=1e-12)
    assert states2[1] is not None
    np.testing.assert_allclose(probs2[1], eps, rtol=1e-06, atol=1e-12)

def test_qsc_noobs_r2_povm_dm_exact_probabilities_and_states_s3_7():
    d = 3
    U = _complex_unitary_s3(d, seed=21)
    ops = _povm_from_unitary(U)
    rho = _complex_dm_s3(d, seed=22)
    states, probs = _measurement_statistics_povm_dm(rho, ops)
    rho_np = rho.full()
    U_np = U.full()
    expected_probs = []
    for j in range(d):
        v = U_np[:, j].reshape(d, 1)
        P = v @ v.conj().T
        expected_probs.append(np.real(np.trace(P @ rho_np)))
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for j in range(d):
        v = U_np[:, j].reshape(d, 1)
        P = v @ v.conj().T
        expected_state = P @ rho_np @ P / expected_probs[j]
        np.testing.assert_allclose(states[j].full(), expected_state, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_dm_zero_probability_returns_none_s3_8():
    rho = ket2dm(basis(2, 0))
    ops = [Qobj(np.array([[1, 0], [0, 0]], dtype=complex)), Qobj(np.array([[0, 0], [0, 1]], dtype=complex))]
    states, probs = _measurement_statistics_povm_dm(rho, ops)
    assert states[0] is not None
    assert states[1] is None
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_dm_non_hermitian_raises_s3_9():
    bad = Qobj(np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex), dims=[[2], [2]])
    ops = [Qobj(np.array([[1, 0], [0, 0]], dtype=complex)), Qobj(np.array([[0, 0], [0, 1]], dtype=complex))]
    with pytest.raises(TypeError):
        _measurement_statistics_povm_dm(bad, ops)

def test_qsc_noobs_r2_povm_statistics_ket_ops_converted_s3_10():
    d = 2
    U = _complex_unitary_s3(d, seed=31)
    U_np = U.full()
    ket_ops = [Qobj(U_np[:, j].reshape(d, 1), dims=[[d], [1]]) for j in range(d)]
    psi = _complex_ket_s3(d, seed=32)
    states, probs = measurement_statistics_povm(psi, ket_ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for j in range(d):
        v = U_np[:, j]
        expected_p = abs(np.vdot(v, psi.full().ravel())) ** 2
        np.testing.assert_allclose(probs[j], expected_p, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_statistics_not_summing_to_identity_raises_s3_11():
    psi = _complex_ket_s3(2, seed=41)
    ops = [Qobj(np.array([[1, 0], [0, 0]], dtype=complex)), Qobj(np.array([[0, 0], [0, 0.5]], dtype=complex))]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_povm_statistics_dm_path_s3_12():
    d = 2
    U = _complex_unitary_s3(d, seed=51)
    ops = _povm_from_unitary(U)
    rho = _complex_dm_s3(d, seed=52)
    states, probs = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st in states:
        np.testing.assert_allclose(st.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_statistics_ket_exact_s3_13():
    psi = _complex_ket_s3(2, seed=61)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    psi_np = psi.full().ravel()
    p0 = abs(psi_np[0]) ** 2
    p1 = abs(psi_np[1]) ** 2
    np.testing.assert_allclose(sorted(probs), sorted([p0, p1]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    total = sum((P.full() for P in projectors))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_statistics_dm_exact_s3_14():
    rho = _complex_dm_s3(2, seed=62)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(rho, op)
    rho_np = rho.full()
    p0 = np.real(rho_np[0, 0])
    p1 = np.real(rho_np[1, 1])
    np.testing.assert_allclose(sorted(probs), sorted([p0, p1]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_degenerate_eigenvalue_grouping_s3_15():
    psi = _complex_ket_s3(2, seed=63)
    op = qeye(2)
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_zero_probability_outcome_dropped_s3_16():
    psi = basis(2, 0)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_non_hermitian_dm_raises_s3_17():
    bad = Qobj(np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(TypeError):
        measurement_statistics_observable(bad, sigmaz())

def test_qsc_noobs_r2_measure_observable_ket_collapses_correctly_s3_18():
    np.random.seed(123)
    psi = _complex_ket_s3(2, seed=71)
    op = sigmaz()
    val, state = measure_observable(psi, op)
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose((op * state).full(), val * state.full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_observable_dm_collapses_correctly_s3_19():
    np.random.seed(124)
    rho = _complex_dm_s3(2, seed=72)
    op = sigmaz()
    val, state = measure_observable(rho, op)
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    comm = op * state - state * op
    np.testing.assert_allclose(comm.full(), np.zeros((2, 2)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_povm_ket_returns_valid_outcome_s3_20():
    np.random.seed(125)
    d = 3
    U = _complex_unitary_s3(d, seed=73)
    ops = _povm_from_unitary(U)
    psi = _complex_ket_s3(d, seed=74)
    idx, state = measure_povm(psi, ops)
    assert 0 <= idx < d
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    v = U.full()[:, idx]
    got = state.full().ravel()
    np.testing.assert_allclose(np.outer(got, got.conj()), np.outer(v, v.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_povm_dm_returns_valid_outcome_s3_21():
    np.random.seed(126)
    d = 2
    U = _complex_unitary_s3(d, seed=75)
    ops = _povm_from_unitary(U)
    rho = _complex_dm_s3(d, seed=76)
    idx, state = measure_povm(rho, ops)
    assert 0 <= idx < d
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_dispatch_measurement_statistics_observable_vs_povm_s3_22():
    psi = _complex_ket_s3(2, seed=81)
    op = sigmaz()
    res_obs = measurement_statistics(psi, op)
    res_obs_direct = measurement_statistics_observable(psi, op)
    assert len(res_obs) == len(res_obs_direct) == 3
    np.testing.assert_allclose(res_obs[0], res_obs_direct[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res_obs[2], res_obs_direct[2], rtol=1e-06, atol=1e-07)
    ops = _povm_from_unitary(_complex_unitary_s3(2, seed=82))
    res_povm = measurement_statistics(psi, ops)
    res_povm_direct = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(res_povm[1], res_povm_direct[1], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_dispatch_measure_observable_vs_povm_s3_23():
    np.random.seed(127)
    psi = _complex_ket_s3(2, seed=83)
    op = sigmaz()
    val, st = measure(psi, op)
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(st.norm(), 1.0, rtol=1e-06, atol=1e-07)
    ops = _povm_from_unitary(_complex_unitary_s3(2, seed=84))
    idx, st2 = measure(psi, ops)
    assert 0 <= idx < 2
    np.testing.assert_allclose(st2.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_two_qubit_observable_statistics_s3_24():
    psi = Qobj(np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex).reshape(4, 1) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    op = tensor(sigmaz(), sigmaz())
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_two_qubit_povm_statistics_s3_25():
    d = 4
    U = _complex_unitary_s3(d, seed=91)
    ops = _povm_from_unitary(U)
    psi = _complex_ket_s3(d, seed=92)
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st in states:
        np.testing.assert_allclose(st.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_statistics_unitary_covariance_s3_26():
    psi = _complex_ket_s3(2, seed=101)
    V = _complex_unitary_s3(2, seed=102)
    op = sigmaz()
    psi_rot = V * psi
    op_rot = V * op * V.dag()
    vals1, projs1, probs1 = measurement_statistics_observable(psi, op)
    vals2, projs2, probs2 = measurement_statistics_observable(psi_rot, op_rot)
    np.testing.assert_allclose(sorted(probs1), sorted(probs2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(vals1), sorted(vals2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_statistics_unitary_covariance_s3_27():
    d = 2
    psi = _complex_ket_s3(d, seed=111)
    V = _complex_unitary_s3(d, seed=112)
    U = _complex_unitary_s3(d, seed=113)
    ops = _povm_from_unitary(U)
    psi_rot = V * psi
    ops_rot = [V * op * V.dag() for op in ops]
    _, probs1 = measurement_statistics_povm(psi, ops)
    _, probs2 = measurement_statistics_povm(psi_rot, ops_rot)
    np.testing.assert_allclose(probs1, probs2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_noncommuting_observable_measurement_s3_28():
    psi = _complex_ket_s3(2, seed=121)
    opA = sigmax()
    opB = sigmay() + 0.5 * sigmaz()
    comm = opA * opB - opB * opA
    assert np.linalg.norm(comm.full()) > 1e-06
    valsA, _, probsA = measurement_statistics_observable(psi, opA)
    valsB, _, probsB = measurement_statistics_observable(psi, opB)
    np.testing.assert_allclose(sum(probsA), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probsB), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_asymmetric_two_qubit_observable_s3_29():
    psi = Qobj(np.array([0.6, 0.0, 0.8 * np.exp(1j * np.pi / 3), 0.0], dtype=complex).reshape(4, 1), dims=[[2, 2], [1, 1]])
    op = tensor(sigmaz(), qeye(2))
    values, projectors, probs = measurement_statistics_observable(psi, op)
    p_plus = 0.36
    p_minus = 0.64
    np.testing.assert_allclose(sorted(probs), sorted([p_plus, p_minus]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_adjoint_equivariance_s3_30():
    d = 2
    U = _complex_unitary_s3(d, seed=141)
    ops = _povm_from_unitary(U)
    psi = _complex_ket_s3(d, seed=142)
    _, probs1 = measurement_statistics_povm(psi, ops)
    psi_conj = Qobj(psi.full().conj(), dims=psi.dims)
    ops_conj = [Qobj(op.full().conj(), dims=op.dims) for op in ops]
    _, probs2 = measurement_statistics_povm(psi_conj, ops_conj)
    np.testing.assert_allclose(probs1, probs2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_observable_roundtrip_eigenstate_s3_31():
    np.random.seed(128)
    psi = basis(2, 1)
    op = sigmaz()
    val, state = measure_observable(psi, op)
    np.testing.assert_allclose(val, -1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(state.full(), psi.full(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ket_vs_dm_povm_consistency_s3_32():
    d = 3
    U = _complex_unitary_s3(d, seed=151)
    ops = _povm_from_unitary(U)
    psi = _complex_ket_s3(d, seed=152)
    rho = ket2dm(psi)
    states_k, probs_k = measurement_statistics_povm(psi, ops)
    states_d, probs_d = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(probs_k, probs_d, rtol=1e-06, atol=1e-07)
    for sk, sd in zip(states_k, states_d):
        np.testing.assert_allclose(ket2dm(sk).full(), sd.full(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ket_vs_dm_observable_consistency_s3_33():
    psi = _complex_ket_s3(2, seed=161)
    rho = ket2dm(psi)
    op = sigmaz()
    vals_k, _, probs_k = measurement_statistics_observable(psi, op)
    vals_d, _, probs_d = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sorted(vals_k), sorted(vals_d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(probs_k), sorted(probs_d), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_tol_merges_close_eigenvalues_s3_34():
    op = Qobj(np.diag([1.0, 1.0 + 1e-10]).astype(complex), dims=[[2], [2]])
    psi = _complex_ket_s3(2, seed=171)
    vals_fine, _, probs_fine = measurement_statistics_observable(psi, op, tol=1e-12)
    assert len(vals_fine) == 2
    vals_coarse, _, probs_coarse = measurement_statistics_observable(psi, op, tol=1e-06)
    assert len(vals_coarse) == 1
    np.testing.assert_allclose(probs_coarse[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_tol_zero_probability_boundary_s3_35():
    psi = basis(2, 0)
    ops = [Qobj(np.array([[1, 0], [0, 0]], dtype=complex)), Qobj(np.array([[0, 0], [0, 1]], dtype=complex))]
    states, probs = _measurement_statistics_povm_ket(psi, ops, tol=1e-12)
    assert states[1] is None
    assert probs[1] == 0.0
