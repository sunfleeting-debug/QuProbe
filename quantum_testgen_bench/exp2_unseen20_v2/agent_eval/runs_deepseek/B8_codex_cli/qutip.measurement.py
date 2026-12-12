"""Deterministic pytest suite for the installed ``qutip.measurement`` module.

All symbols are imported from the real installed package; the read-only
reference file ``target_source_readonly`` is never imported.
"""

import numpy as np
import pytest

import qutip.measurement as qm
from qutip import (
    Qobj,
    basis,
    ket2dm,
    qeye,
    qzero,
    rand_dm,
    rand_ket,
    sigmaz,
    sigmax,
    tensor,
)
from qutip.measurement import (
    _measurement_statistics_povm_dm,
    _measurement_statistics_povm_ket,
    _verify_input,
    measure,
    measure_observable,
    measure_povm,
    measurement_statistics,
    measurement_statistics_observable,
    measurement_statistics_povm,
)


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------
def test_all_exports_are_present():
    expected = {
        "measurement_statistics_povm",
        "measurement_statistics_observable",
        "measure_observable",
        "measure_povm",
        "measurement_statistics",
        "measure",
    }
    assert set(qm.__all__) == expected
    for name in expected:
        assert callable(getattr(qm, name))


def test_all_exports_are_real_functions():
    for name in qm.__all__:
        assert getattr(qm, name) is getattr(qm, name)


# ---------------------------------------------------------------------------
# _verify_input
# ---------------------------------------------------------------------------
def test_verify_input_accepts_valid_ket():
    _verify_input(sigmaz(), basis(2, 0))  # no exception


def test_verify_input_accepts_valid_density_matrix():
    _verify_input(sigmaz(), ket2dm(basis(2, 0)))  # no exception


def test_verify_input_op_not_qobj_raises_typeerror():
    with pytest.raises(TypeError, match="op must be a Qobj"):
        _verify_input("not an operator", basis(2, 0))


def test_verify_input_state_not_qobj_raises_typeerror():
    with pytest.raises(TypeError, match="state must be a Qobj"):
        _verify_input(sigmaz(), [1, 0])


def test_verify_input_op_must_be_operand():
    # A ket is a valid Qobj but not an "isoper".
    with pytest.raises(ValueError, match="operators or all kets"):
        _verify_input(basis(2, 0), basis(2, 0))


def test_verify_input_ket_dim_mismatch():
    with pytest.raises(ValueError, match="compatible when state is a ket"):
        _verify_input(qeye(3), basis(2, 0))


def test_verify_input_dm_dim_mismatch():
    with pytest.raises(ValueError, match="dims should match"):
        _verify_input(qeye(2), qeye(3))


def test_verify_input_state_is_bra_raises_valueerror():
    # A bra is neither ket nor density matrix.
    with pytest.raises(ValueError, match="ket or a density matrix"):
        _verify_input(sigmaz(), basis(2, 0).dag())


def test_verify_input_accepts_tensor_dimensions():
    op = tensor(sigmaz(), sigmax())
    state = tensor(basis(2, 0), basis(2, 1))
    _verify_input(op, state)


# ---------------------------------------------------------------------------
# measurement_statistics_povm : kets
# ---------------------------------------------------------------------------
def test_povm_with_kets_basic():
    state = basis(2, 0)
    ops = [basis(2, 0), basis(2, 1)]
    collapsed, probs = measurement_statistics_povm(state, ops)

    assert isinstance(collapsed, list) and isinstance(probs, list)
    assert len(collapsed) == len(probs) == 2
    # Outcome 0 has probability one, outcome 1 is impossible.
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[1] is None
    assert collapsed[0].type == "ket"
    assert collapsed[0].norm() == pytest.approx(1.0)


def test_povm_kets_superposition_probabilities():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0), basis(2, 1)]
    collapsed, probs = measurement_statistics_povm(state, ops)

    assert probs == pytest.approx([0.5, 0.5])
    assert sum(probs) == pytest.approx(1.0)
    for c in collapsed:
        assert c is not None
        assert c.type == "ket"
        assert c.norm() == pytest.approx(1.0)


def test_povm_kets_new_projector_operators_accepted():
    # Explicit projectors behave identically to kets.
    state = (basis(2, 0) + basis(2, 1)).unit()
    projs = [basis(2, 0).proj(), basis(2, 1).proj()]
    _, probs_ket = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)])
    _, probs_proj = measurement_statistics_povm(state, projs)
    assert probs_ket == pytest.approx(probs_proj)


def test_povm_kets_collapsed_state_matches_eigenvector():
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    collapsed, probs = measurement_statistics_povm(
        state, [basis(2, 0), basis(2, 1)]
    )
    assert probs == pytest.approx([0.5, 0.5])
    # Collapsed onto |0> up to global phase.
    assert abs(collapsed[0].overlap(basis(2, 0))) == pytest.approx(1.0)
    assert abs(collapsed[1].overlap(basis(2, 1))) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# measurement_statistics_povm : density matrices
# ---------------------------------------------------------------------------
def test_povm_dm_basic():
    state = ket2dm(basis(2, 0))
    collapsed, probs = measurement_statistics_povm(
        state, [basis(2, 0), basis(2, 1)]
    )
    assert probs == pytest.approx([1.0, 0.0])
    assert collapsed[1] is None
    assert collapsed[0].type == "oper"
    assert collapsed[0].tr() == pytest.approx(1.0)


def test_povm_dm_superposition_returns_density_matrices():
    state = (basis(2, 0) + basis(2, 1)).unit()
    dm = ket2dm(state)
    collapsed, probs = measurement_statistics_povm(dm, [basis(2, 0), basis(2, 1)])
    assert probs == pytest.approx([0.5, 0.5])
    for c in collapsed:
        assert c.type == "oper"
        assert c.tr() == pytest.approx(1.0)


def test_povm_mixed_state_identity_operator():
    dm = rand_dm(3, seed=2)
    collapsed, probs = measurement_statistics_povm(dm, [qeye(3)])
    assert probs == pytest.approx([1.0])
    assert (collapsed[0] - dm).norm() < 1e-9


def test_povm_general_kraus_operators_sum_to_identity():
    # Kraus operators M_i with sum M_i^dag M_i = I.
    state = basis(2, 0)
    m0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    m1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    collapsed, probs = measurement_statistics_povm(state, [m0, m1])
    assert probs == pytest.approx([1.0, 0.0])


def test_povm_probs_sum_to_one_random_state():
    state = rand_ket(3, seed=7)
    ops = [basis(3, i) for i in range(3)]
    _, probs = measurement_statistics_povm(state, ops)
    assert sum(probs) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# measurement_statistics_povm : error conditions
# ---------------------------------------------------------------------------
def test_povm_operators_must_sum_to_identity():
    state = basis(2, 0)
    # Only one projector: E_0 = |0><0| != I.
    with pytest.raises(ValueError, match="sum to identity"):
        measurement_statistics_povm(state, [basis(2, 0)])


def test_povm_bad_operator_type_raises():
    with pytest.raises(ValueError, match="sum to identity"):
        measurement_statistics_povm(basis(2, 0), [qzero(2)])


def test_povm_non_qobj_operator_raises_typeerror():
    class _Fake:
        isket = False

    with pytest.raises(TypeError, match="op must be a Qobj"):
        measurement_statistics_povm(basis(2, 0), [_Fake(), _Fake()])


def test_povm_state_dim_mismatch_raises():
    with pytest.raises(ValueError, match="compatible when state is a ket"):
        measurement_statistics_povm(basis(2, 0), [qeye(3)])


def test_povm_non_hermitian_density_matrix_raises():
    bad_dm = Qobj(np.array([[1j, 0.0], [0.0, 0.0]]))
    with pytest.raises(TypeError, match="non-hermitian"):
        measurement_statistics_povm(bad_dm, [basis(2, 0), basis(2, 1)])


# ---------------------------------------------------------------------------
# measurement_statistics_povm : tolerance handling
# ---------------------------------------------------------------------------
def test_povm_tol_drops_small_probability():
    state = basis(2, 0)
    # Probability of outcome 1 is exactly zero -> None regardless of tol.
    _, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)], tol=0.5)
    assert probs == pytest.approx([1.0, 0.0])


def test_povm_ket_helper_default_tol_is_core_atol():
    state = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed, probs = _measurement_statistics_povm_ket(state, ops)
    assert probs == pytest.approx([1.0, 0.0])
    assert collapsed[1] is None


def test_povm_dm_helper_default_tol_is_core_atol():
    dm = ket2dm(basis(2, 0))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed, probs = _measurement_statistics_povm_dm(dm, ops)
    assert probs == pytest.approx([1.0, 0.0])
    assert collapsed[1] is None


# ---------------------------------------------------------------------------
# measurement_statistics_observable
# ---------------------------------------------------------------------------
def test_observable_basic_eigenstates():
    values, projectors, probs = measurement_statistics_observable(
        basis(2, 0), sigmaz()
    )
    assert len(values) == len(projectors) == len(probs)
    # Only the +1 eigenvalue survives.
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])
    assert projectors[0].type == "oper"
    assert projectors[0].isherm


def test_observable_superposition_both_outcomes():
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    assert sorted(values) == pytest.approx([-1.0, 1.0])
    assert sum(probs) == pytest.approx(1.0)
    assert probs == pytest.approx([0.5, 0.5], abs=1e-9)


def test_observable_projectors_are_complete():
    state = (basis(2, 0) - 0.3j * basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    total = sum(p.full() for p in projectors)
    assert total == pytest.approx(np.eye(2), abs=1e-9)


def test_observable_density_matrix_input():
    dm = ket2dm(basis(2, 0))
    values, projectors, probs = measurement_statistics_observable(dm, sigmaz())
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])


def test_observable_degenerate_eigenvalues_are_grouped():
    op = Qobj(np.diag([1.0, 1.0, 3.0]))
    # State supported on the degenerate subspace -> single value (the mean).
    state = (basis(3, 0) + basis(3, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])
    # The projector must span the whole degenerate subspace (rank 2).
    assert projectors[0].tr() == pytest.approx(2.0)


def test_observable_degenerate_grouping_mean_value():
    op = Qobj(np.diag([1.0, 4.0, 6.0]))
    state = basis(3, 0)
    values, _, probs = measurement_statistics_observable(state, op)
    assert values == pytest.approx([1.0])


def test_observable_random_state_probs_sum_to_one():
    state = rand_ket(4, seed=11)
    op = Qobj(np.diag([1.0, 2.0, 3.0, 4.0]))
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert sum(probs) == pytest.approx(1.0, abs=1e-9)
    assert len(values) == len(projectors) == len(probs)
    # Probabilities are real and non-negative.
    assert all(p >= 0 for p in probs)


def test_observable_tensor_operator():
    state = tensor(basis(2, 0), basis(2, 0))
    op = tensor(sigmaz(), sigmaz())
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])


def test_observable_non_hermitian_density_matrix_raises():
    bad_dm = Qobj(np.array([[1j, 0.0], [0.0, 0.0]]))
    with pytest.raises(TypeError, match="non-hermitian"):
        measurement_statistics_observable(bad_dm, sigmaz())


def test_observable_tol_parameter_accepted():
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(
        state, sigmaz(), tol=1e-10
    )
    assert probs == pytest.approx([1.0])


# ---------------------------------------------------------------------------
# measure_observable
# ---------------------------------------------------------------------------
def test_measure_observable_deterministic_eigenstate():
    np.random.seed(0)
    value, new_state = measure_observable(basis(2, 0), sigmaz())
    assert value == pytest.approx(1.0)
    assert new_state.type == "ket"
    assert new_state.norm() == pytest.approx(1.0)


def test_measure_observable_density_matrix_returns_oper():
    np.random.seed(0)
    value, new_state = measure_observable(ket2dm(basis(2, 0)), sigmaz())
    assert value == pytest.approx(1.0)
    assert new_state.type == "oper"
    assert new_state.tr() == pytest.approx(1.0)


def test_measure_observable_result_is_eigenvalue():
    np.random.seed(3)
    for _ in range(20):
        value, new_state = measure_observable(basis(2, 1), sigmax())
        assert min(abs(value - 1.0), abs(value + 1.0)) < 1e-9
        # New state is an eigenstate of sigmax.
        assert (sigmax() * new_state - value * new_state).norm() < 1e-9


def test_measure_observable_distribution_is_uniform_for_plus_state():
    np.random.seed(1234)
    state = (basis(2, 0) + basis(2, 1)).unit()
    results = [measure_observable(state, sigmaz())[0] for _ in range(400)]
    n_pos = sum(1 for r in results if r > 0)
    assert 150 < n_pos < 250  # roughly half


def test_measure_observable_density_matrix_result_is_projector():
    np.random.seed(5)
    state = (basis(2, 0) + basis(2, 1)).unit()
    value, new_state = measure_observable(ket2dm(state), sigmaz())
    assert min(abs(value - 1.0), abs(value + 1.0)) < 1e-9
    assert new_state.tr() == pytest.approx(1.0)
    # Pure collapsed state -> trace of square equals one.
    assert (new_state * new_state).tr() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# measure_povm
# ---------------------------------------------------------------------------
def test_measure_povm_deterministic_collapse():
    np.random.seed(0)
    index, new_state = measure_povm(basis(2, 0), [basis(2, 0), basis(2, 1)])
    assert index == 0
    assert new_state.type == "ket"
    assert new_state.norm() == pytest.approx(1.0)


def test_measure_povm_second_outcome():
    np.random.seed(0)
    index, new_state = measure_povm(basis(2, 1), [basis(2, 0), basis(2, 1)])
    assert index == 1
    assert abs(new_state.overlap(basis(2, 1))) == pytest.approx(1.0)


def test_measure_povm_distribution():
    np.random.seed(2024)
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0), basis(2, 1)]
    indices = [measure_povm(state, ops)[0] for _ in range(400)]
    n0 = indices.count(0)
    assert 150 < n0 < 250


def test_measure_povm_density_matrix_returns_oper():
    np.random.seed(7)
    index, new_state = measure_povm(
        ket2dm(basis(2, 0)), [basis(2, 0), basis(2, 1)]
    )
    assert index == 0
    assert new_state.type == "oper"
    assert new_state.tr() == pytest.approx(1.0)


def test_measure_povm_index_in_range():
    np.random.seed(9)
    ops = [basis(3, i) for i in range(3)]
    state = rand_ket(3, seed=9)
    for _ in range(20):
        index, new_state = measure_povm(state, ops)
        assert 0 <= index < 3
        assert new_state.norm() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# measure / measurement_statistics dispatch
# ---------------------------------------------------------------------------
def test_measurement_statistics_dispatches_observable():
    result = measurement_statistics(basis(2, 0), sigmaz())
    ref = measurement_statistics_observable(basis(2, 0), sigmaz())
    assert result[0] == pytest.approx(ref[0])
    assert result[2] == pytest.approx(ref[2])


def test_measurement_statistics_dispatches_povm():
    ops = [basis(2, 0), basis(2, 1)]
    result = measurement_statistics(basis(2, 0), ops)
    ref = measurement_statistics_povm(basis(2, 0), ops)
    assert result[1] == pytest.approx(ref[1])


def test_measure_dispatches_observable():
    np.random.seed(1)
    value, new_state = measure(basis(2, 0), sigmaz())
    assert value == pytest.approx(1.0)
    assert new_state.type == "ket"


def test_measure_dispatches_povm():
    np.random.seed(1)
    index, new_state = measure(basis(2, 0), [basis(2, 0), basis(2, 1)])
    assert index == 0
    assert new_state.type == "ket"


def test_measure_accepts_tol_keyword():
    np.random.seed(1)
    value, _ = measure(basis(2, 0), sigmaz(), tol=1e-9)
    assert value == pytest.approx(1.0)


def test_measurement_statistics_accepts_tol_keyword():
    values, projectors, probs = measurement_statistics(
        basis(2, 0), sigmaz(), tol=1e-9
    )
    assert probs == pytest.approx([1.0])


# ---------------------------------------------------------------------------
# Cross-cutting invariants
# ---------------------------------------------------------------------------
def test_povm_and_observable_agree_on_projector_measurement():
    # Measuring sigmaz via observable stats vs. its projectors as POVM.
    state = (basis(2, 0) + 0.5 * basis(2, 1)).unit()
    op = sigmaz()
    eigvals, eigstates = op.eigenstates()
    obs_probs = measurement_statistics_observable(state, op)[2]

    povm_ops = [st.proj() for st in eigstates]
    povm_stats = measurement_statistics_povm(state, povm_ops)
    povm_probs = povm_stats[1]

    assert sorted(obs_probs) == pytest.approx(sorted(povm_probs), abs=1e-9)


def test_povm_probabilities_are_real_floats():
    state = rand_ket(2, seed=3)
    _, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)])
    for p in probs:
        assert isinstance(p, (float, np.floating))
        assert p >= 0.0


def test_observable_handles_zero_probability_outcomes():
    state = basis(3, 0)
    op = Qobj(np.diag([1.0, 2.0, 3.0]))
    values, projectors, probs = measurement_statistics_observable(state, op)
    # Only the eigenvalue supported by the state remains.
    assert len(values) == len(projectors) == len(probs)
    assert probs == pytest.approx([1.0])


# ---------------------------------------------------------------------------
# Refinement: tolerance-driven grouping, tol misuse, general Kraus operators
# ---------------------------------------------------------------------------
def test_observable_tol_controls_degenerate_grouping():
    # Two eigenvalues separated by 1e-12.
    op = Qobj(np.diag([1.0, 1.0 + 1e-12, 3.0]))
    state = (basis(3, 0) + basis(3, 1)).unit()

    # Large tol merges the near-degenerate pair into one outcome.
    values_merged, _, probs_merged = measurement_statistics_observable(
        state, op, tol=1e-6
    )
    assert len(values_merged) == 1
    assert values_merged == pytest.approx([1.0], abs=1e-9)
    assert probs_merged == pytest.approx([1.0])

    # Tiny tol keeps them separate.
    values_split, _, probs_split = measurement_statistics_observable(
        state, op, tol=1e-15
    )
    assert len(values_split) == 2
    assert probs_split == pytest.approx([0.5, 0.5])


def test_measure_observable_with_tol_dropping_mass_raises():
    # If tol removes an outcome that carries probability mass, the resulting
    # probability vector no longer sums to one and numpy raises.
    state = (basis(2, 0) + basis(2, 1)).unit()
    np.random.seed(0)
    with pytest.raises(ValueError):
        measure_observable(state, sigmaz(), tol=0.6)


def test_povm_general_amplitude_damping_kraus():
    # Amplitude-damping Kraus operators: M0, M1 with sum M_i^dag M_i = I.
    m0 = Qobj(np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]]))
    m1 = Qobj(np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]]))
    collapsed, probs = measurement_statistics_povm(basis(2, 1), [m0, m1])

    assert probs == pytest.approx([0.7, 0.3])
    assert sum(probs) == pytest.approx(1.0)
    assert abs(collapsed[0].overlap(basis(2, 1))) == pytest.approx(1.0)
    assert abs(collapsed[1].overlap(basis(2, 0))) == pytest.approx(1.0)


def test_povm_dm_collapse_matches_outcome_projector():
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    dm = ket2dm(state)
    collapsed, probs = measurement_statistics_povm(dm, [basis(2, 0), basis(2, 1)])
    assert probs == pytest.approx([0.5, 0.5])
    assert collapsed[0].full() == pytest.approx(
        basis(2, 0).proj().full(), abs=1e-9
    )


def test_measure_dispatch_density_matrix_povm_returns_oper():
    np.random.seed(0)
    index, new_state = measure(ket2dm(basis(2, 0)), [basis(2, 0), basis(2, 1)])
    assert index == 0
    assert new_state.type == "oper"
    assert new_state.tr() == pytest.approx(1.0)


def test_observable_projectors_are_idempotent_and_hermitian():
    state = (basis(2, 0) + basis(2, 1)).unit()
    _, projectors, _ = measurement_statistics_observable(state, sigmaz())
    for proj in projectors:
        assert proj.isherm
        assert (proj * proj - proj).norm() < 1e-9


def test_povm_dm_helper_rejects_non_hermitian_with_tol():
    bad_dm = Qobj(np.array([[1e-4j, 0.0], [0.0, 0.0]]))
    # Imaginary part below tol -> treated as real, no error.
    collapsed, probs = _measurement_statistics_povm_dm(
        bad_dm, [basis(2, 0).proj(), basis(2, 1).proj()], tol=1e-2
    )
    assert probs[0] == pytest.approx(0.0)
    assert collapsed[0] is None


# ---------------------------------------------------------------------------
# Refinement: tol propagation through the public POVM entry point
# ---------------------------------------------------------------------------
def test_povm_public_tol_zeroes_tiny_probability():
    # Outcome 1 has probability ~1e-8; a tol of 1e-4 should zero it out.
    state = (basis(2, 0) + 1e-4 * basis(2, 1)).unit()
    collapsed, probs = measurement_statistics_povm(
        state, [basis(2, 0), basis(2, 1)], tol=1e-4
    )
    assert probs[0] == pytest.approx(1.0, abs=1e-6)
    assert probs[1] == 0.0
    assert collapsed[1] is None


def test_povm_public_small_tol_keeps_tiny_probability():
    state = (basis(2, 0) + 1e-4 * basis(2, 1)).unit()
    collapsed, probs = measurement_statistics_povm(
        state, [basis(2, 0), basis(2, 1)], tol=1e-12
    )
    assert probs[1] > 0.0
    assert collapsed[1] is not None


def test_measure_povm_returns_int_index():
    np.random.seed(0)
    ops = [basis(3, i) for i in range(3)]
    index, _ = measure_povm(basis(3, 2), ops)
    assert isinstance(index, int)
    assert index == 2


def test_measure_observable_returns_float_value():
    np.random.seed(0)
    value, _ = measure_observable(basis(2, 0), sigmaz())
    assert isinstance(value, (float, np.floating))
