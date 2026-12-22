# === Segment 0 ===
"""Tests for qutip.measurement."""

import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, qeye, sigmay, sigmax, sigmaz, tensor
from qutip import measurement as m


@pytest.fixture(autouse=True)
def seed_rng():
    np.random.seed(1234)


# ---------------------------------------------------------------------------
# POVM statistics
# ---------------------------------------------------------------------------

class TestMeasurementStatisticsPovm:
    def test_projectors_on_ket(self):
        state = (basis(2, 0) + basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = m.measurement_statistics_povm(state, ops)
        assert probs == pytest.approx([0.5, 0.5])
        assert len(states) == 2
        assert all(st.isket for st in states)
        assert abs(states[0].overlap(basis(2, 0))) == pytest.approx(
            1, abs=1e-10)
        assert abs(states[1].overlap(basis(2, 1))) == pytest.approx(
            1, abs=1e-10)
        for st in states:
            assert st.norm() == pytest.approx(1, abs=1e-10)

    def test_kets_are_converted_to_projectors(self):
        state = (basis(2, 0) + basis(2, 1)).unit()
        ops = [basis(2, 0), basis(2, 1)]
        states, probs = m.measurement_statistics_povm(state, ops)
        assert probs == pytest.approx([0.5, 0.5])
        assert len(states) == 2
        assert all(st is not None for st in states)
        assert abs(states[0].overlap(basis(2, 0))) == pytest.approx(
            1, abs=1e-10)

    def test_non_orthogonal_kets_invalid_povm(self):
        # Duplicate kets give sum of E_i = 2|0><0| != I
        state = basis(2, 0)
        ops = [basis(2, 0), basis(2, 0)]
        with pytest.raises(ValueError):
            m.measurement_statistics_povm(state, ops)

    def test_density_matrix_input(self):
        state = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = m.measurement_statistics_povm(state, ops)
        assert probs == pytest.approx([0.5, 0.5])
        assert all(st.isoper for st in states)
        assert states[0].tr() == pytest.approx(1, abs=1e-10)
        assert states[1].tr() == pytest.approx(1, abs=1e-10)
        assert (states[0] - ket2dm(basis(2, 0))).norm() < 1e-10
        assert (states[1] - ket2dm(basis(2, 1))).norm() < 1e-10

    def test_zero_probability_result_is_none(self):
        state = basis(2, 0)
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = m.measurement_statistics_povm(state, ops)
        assert probs == pytest.approx([1.0, 0.0])
        assert states[0] is not None
        assert states[1] is None

    def test_diagonal_non_projective_povm(self):
        # M0 = diag(1, 1/sqrt(2)), M1 = diag(0, 1/sqrt(2))
        state = (basis(2, 0) + basis(2, 1)).unit()
        m0 = Qobj(np.diag([1.0, 1 / np.sqrt(2)]), dims=[[2], [2]])
        m1 = Qobj(np.diag([0.0, 1 / np.sqrt(2)]), dims=[[2], [2]])
        states, probs = m.measurement_statistics_povm(state, [m0, m1])
        assert probs == pytest.approx([0.75, 0.25])
        assert len(states) == 2
        assert states[0].norm() == pytest.approx(1, abs=1e-10)
        assert states[1].norm() == pytest.approx(1, abs=1e-10)

    def test_tol_small_probability_rounded(self):
        state = basis(2, 0)
        eps = 1e-8
        # Valid POVM: M0 = sqrt(1-eps)|0><0|, M1 = sqrt(eps)|0><0| + |1><1|
        m0 = Qobj(np.diag([np.sqrt(1 - eps), 0.0]), dims=[[2], [2]])
        m1 = Qobj(np.diag([np.sqrt(eps), 1.0]), dims=[[2], [2]])
        states, probs = m.measurement_statistics_povm(state, [m0, m1],
                                                      tol=1e-4)
        assert probs[0] == pytest.approx(1.0, abs=1e-6)
        assert probs[1] == 0.0
        assert states[1] is None

    def test_probabilities_sum_to_one(self):
        state = np.sqrt(0.3) * basis(2, 0) + np.sqrt(0.7) * basis(2, 1)
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        _, probs = m.measurement_statistics_povm(state, ops)
        assert sum(probs) == pytest.approx(1.0)

    def test_invalid_op_not_a_qobj_raises_type_error(self):
        class Dummy:
            isket = False

        with pytest.raises(TypeError, match="op must be a Qobj"):
            m.measurement_statistics_povm(basis(2, 0), [Dummy()])

    def test_non_qobj_without_isket_attribute(self):
        # The ket-conversion check reads .isket on every element first
        with pytest.raises(AttributeError):
            m.measurement_statistics_povm(basis(2, 0), [1])

    def test_invalid_state_type(self):
        with pytest.raises(TypeError, match="state must be a Qobj"):
            m.measurement_statistics_povm([1, 0], [basis(2, 0).proj()])

    def test_invalid_op_not_oper(self):
        # a bra is neither ket nor oper -> invalid operator
        bra = basis(2, 0).dag()
        with pytest.raises(ValueError, match="all operators or all kets"):
            m.measurement_statistics_povm(basis(2, 0), [bra])

    def test_invalid_state_dimension_mismatch_ket(self):
        state = basis(3, 0)
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        with pytest.raises(ValueError):
            m.measurement_statistics_povm(state, ops)

    def test_invalid_state_dimension_mismatch_dm(self):
        state = ket2dm(basis(3, 0))
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        with pytest.raises(ValueError):
            m.measurement_statistics_povm(state, ops)

    def test_invalid_state_not_ket_or_dm(self):
        # A superoperator-like object is neither ket nor density matrix
        state = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
        with pytest.raises(ValueError,
                           match="state must be a ket or a density matrix"):
            m.measurement_statistics_povm(state, [qeye(4)])

    def test_non_identity_sum_raises(self):
        ops = [basis(2, 0).proj()]
        with pytest.raises(ValueError,
                           match="measurement operators must sum to identity"):
            m.measurement_statistics_povm(basis(2, 0), ops)

    def test_non_hermitian_density_raises(self):
        bad_dm = Qobj(np.array([[0.5, 0], [0, 0.5 + 0.2j]]),
                      dims=[[2], [2]])
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        with pytest.raises(TypeError,
                           match="Not defined for non-hermitian"):
            m.measurement_statistics_povm(bad_dm, ops)

    def test_qubit_tensor_product_povm(self):
        state = tensor(basis(2, 0), basis(2, 1))
        ops = [
            tensor(basis(2, 0).proj(), qeye(2)),
            tensor(basis(2, 1).proj(), qeye(2)),
        ]
        states, probs = m.measurement_statistics_povm(state, ops)
        assert probs == pytest.approx([1.0, 0.0])
        assert states[0] is not None
        assert states[1] is None
        assert states[0].dims[0] == [2, 2]
        assert states[0].norm() == pytest.approx(1.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Observable statistics
# ---------------------------------------------------------------------------

class TestMeasurementStatisticsObservable:
    # Note: qutip's sigmaz() = diag(1, -1), so basis(2, 0) has eigenvalue +1.

    def test_eigenstate_gives_single_result(self):
        state = basis(2, 0)
        values, projectors, probs = m.measurement_statistics_observable(
            state, sigmaz())
        assert len(values) == 1
        assert len(projectors) == 1
        assert len(probs) == 1
        assert values[0] == pytest.approx(1.0)
        assert probs[0] == pytest.approx(1.0)
        assert (projectors[0] - basis(2, 0).proj()).norm() < 1e-10

    def test_eigenstate_lower_gives_minus_one(self):
        values, projectors, probs = m.measurement_statistics_observable(
            basis(2, 1), sigmaz())
        assert values == pytest.approx([-1.0])
        assert probs == pytest.approx([1.0])

    def test_superposition_equal_probs(self):
        state = (basis(2, 0) + basis(2, 1)).unit()
        values, projectors, probs = m.measurement_statistics_observable(
            state, sigmaz())
        # results ordered by ascending eigenvalue
        assert values == pytest.approx([-1.0, 1.0])
        assert probs == pytest.approx([0.5, 0.5])
        assert len(projectors) == 2
        for proj in projectors:
            assert proj.isoper
            assert proj.tr() == pytest.approx(1.0, abs=1e-10)

    def test_superposition_unequal_probs(self):
        # |0> (eigenvalue +1) weight 0.2, |1> (eigenvalue -1) weight 0.8
        state = (np.sqrt(0.2) * basis(2, 0) +
                 np.sqrt(0.8) * basis(2, 1))
        values, _, probs = m.measurement_statistics_observable(
            state, sigmaz())
        assert probs == pytest.approx([0.8, 0.2])
        assert values == pytest.approx([-1.0, 1.0])
        assert sum(probs) == pytest.approx(1.0)

    def test_density_matrix(self):
        state = ket2dm((np.sqrt(0.25) * basis(2, 0) +
                        np.sqrt(0.75) * basis(2, 1)))
        values, projectors, probs = m.measurement_statistics_observable(
            state, sigmaz())
        assert probs == pytest.approx([0.75, 0.25])
        assert values == pytest.approx([-1.0, 1.0])
        assert len(projectors) == 2

    def test_sigmax_on_basis_states(self):
        values, _, probs = m.measurement_statistics_observable(
            basis(2, 0), sigmax())
        assert values == pytest.approx([-1.0, 1.0])
        assert probs == pytest.approx([0.5, 0.5])

    def test_degenerate_eigenvalues_grouped(self):
        # sigmaz ⊗ I has eigenvalues [-1, -1, 1, 1]; only the +1 group
        # has nonzero probability.
        op = tensor(sigmaz(), qeye(2))
        state = tensor(basis(2, 0), (basis(2, 0) + basis(2, 1)).unit())
        values, projectors, probs = m.measurement_statistics_observable(
            state, op)
        assert len(values) == 1
        assert values == pytest.approx([1.0])
        assert probs == pytest.approx([1.0])
        # projector should be rank 2 (both states of first qubit |0>)
        assert projectors[0].tr() == pytest.approx(2.0, abs=1e-10)
        assert (projectors[0] - tensor(basis(2, 0).proj(), qeye(2))).norm() < 1e-10

    def test_degenerate_mixed_state(self):
        op = tensor(sigmaz(), qeye(2))
        state = ket2dm(tensor(basis(2, 0), basis(2, 0)))
        values, projectors, probs = m.measurement_statistics_observable(
            state, op)
        assert len(values) == 1
        assert values[0] == pytest.approx(1.0)
        assert probs[0] == pytest.approx(1.0)

    def test_degenerate_both_groups_have_probability(self):
        # state |1>_A ⊗ (|0>+|1>)/sqrt2_B -> eigenvalue -1 with prob 1
        op = tensor(sigmaz(), qeye(2))
        state = tensor(basis(2, 1), (basis(2, 0) + basis(2, 1)).unit())
        values, projectors, probs = m.measurement_statistics_observable(
            state, op)
        assert values == pytest.approx([-1.0])
        assert probs == pytest.approx([1.0])
        assert projectors[0].tr() == pytest.approx(2.0, abs=1e-10)

    def test_zero_probability_results_are_dropped(self):
        values, projectors, probs = m.measurement_statistics_observable(
            basis(2, 0), sigmaz())
        assert len(values) == len(projectors) == len(probs) == 1
        assert all(p > 0 for p in probs)

    def test_tol_threshold_drops_small_prob(self):
        state = basis(2, 0)
        # sigmax has 0.5/0.5 so tol > 0.5 drops everything
        values, projectors, probs = m.measurement_statistics_observable(
            state, sigmax(), tol=0.6)
        assert probs == []
        assert values == []
        assert projectors == []

    def test_tol_threshold_keeps_large_prob(self):
        state = (np.sqrt(0.99) * basis(2, 0) +
                 np.sqrt(0.01) * basis(2, 1))
        values, _, probs = m.measurement_statistics_observable(
            state, sigmaz(), tol=0.05)
        assert len(probs) == 1
        assert probs[0] == pytest.approx(0.99)
        assert values[0] == pytest.approx(1.0)

    def test_observable_not_oper_raises(self):
        with pytest.raises(ValueError, match="all operators or all kets"):
            m.measurement_statistics_observable(basis(2, 0), basis(2, 0))

    def test_observable_type_error(self):
        with pytest.raises(TypeError):
            m.measurement_statistics_observable(basis(2, 0), "not an operator")
        with pytest.raises(TypeError):
            m.measurement_statistics_observable("state", sigmaz())

    def test_dimension_mismatch(self):
        with pytest.raises(ValueError):
            m.measurement_statistics_observable(basis(3, 0), sigmaz())

    def test_non_hermitian_density_raises(self):
        bad_dm = Qobj(np.array([[0.5, 0], [0, 0.5 + 0.2j]]),
                      dims=[[2], [2]])
        with pytest.raises(TypeError,
                           match="Not defined for non-hermitian"):
            m.measurement_statistics_observable(bad_dm, sigmaz())

    def test_projectors_sum_to_identity(self):
        state = (basis(2, 0) + basis(2, 1)).unit()
        _, projectors, _ = m.measurement_statistics_observable(
            state, sigmaz())
        total = sum(projectors)
        assert (total - qeye(2)).norm() < 1e-10

    def test_sigmay_eigenstate_single_result(self):
        # (|0> + i|1>)/sqrt2 is the +1 eigenstate of sigmay
        state = (basis(2, 0) + 1j * basis(2, 1)).unit()
        values, _, probs = m.measurement_statistics_observable(
            state, sigmay())
        assert values == pytest.approx([1.0])
        assert probs == pytest.approx([1.0])

    def test_sigmay_superposition_two_results(self):
        state = (basis(2, 0) + basis(2, 1)).unit()
        values, _, probs = m.measurement_statistics_observable(
            state, sigmay())
        assert len(values) == 2
        assert probs == pytest.approx([0.5, 0.5])


# ---------------------------------------------------------------------------
# measure_observable
# ---------------------------------------------------------------------------

class TestMeasureObservable:
    def test_eigenstate_upper_deterministic(self):
        value, state = m.measure_observable(basis(2, 0), sigmaz())
        assert value == pytest.approx(1.0)
        assert state.isket
        assert abs(state.overlap(basis(2, 0))) == pytest.approx(1, abs=1e-10)

    def test_eigenstate_lower_deterministic(self):
        value, state = m.measure_observable(basis(2, 1), sigmaz())
        assert value == pytest.approx(-1.0)
        assert abs(state.overlap(basis(2, 1))) == pytest.approx(1, abs=1e-10)

    def test_superposition_returns_eigenstate(self):
        state_in = (basis(2, 0) + basis(2, 1)).unit()
        value, state_out = m.measure_observable(state_in, sigmaz())
        assert value in (-1.0, 1.0)
        target = basis(2, 0) if value == 1.0 else basis(2, 1)
        assert abs(state_out.overlap(target)) == pytest.approx(
            1, abs=1e-10)
        assert state_out.norm() == pytest.approx(1, abs=1e-10)

    def test_density_matrix_returns_density_matrix(self):
        state_in = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        value, state_out = m.measure_observable(state_in, sigmaz())
        assert state_out.isoper
        assert abs(value) == pytest.approx(1.0)
        expected = ket2dm(basis(2, 0)) if value > 0 else ket2dm(basis(2, 1))
        assert (state_out - expected).norm() < 1e-10
        assert state_out.tr() == pytest.approx(1.0, abs=1e-10)

    def test_repeated_measurements_distribution(self):
        state_in = (np.sqrt(0.25) * basis(2, 0) +
                    np.sqrt(0.75) * basis(2, 1))
        values = []
        for _ in range(2000):
            value, _ = m.measure_observable(state_in, sigmaz())
            values.append(value)
        counts = {v: values.count(v) for v in (-1.0, 1.0)}
        assert counts[-1.0] / 2000 == pytest.approx(0.75, abs=0.05)
        assert counts[1.0] / 2000 == pytest.approx(0.25, abs=0.05)

    def test_degenerate_observable_returns_mean_eigenvalue(self):
        # sigmaz ⊗ I has eigenvalues -1,-1,1,1; on |0>⊗|+> the grouped
        # result is the mean of the degenerate +1 block.
        op = tensor(sigmaz(), qeye(2))
        state_in = tensor(basis(2, 0), (basis(2, 0) + basis(2, 1)).unit())
        value, out = m.measure_observable(state_in, op)
        assert value == pytest.approx(1.0)
        assert out.isket
        assert out.norm() == pytest.approx(1, abs=1e-10)
        # state remains in the +1 eigenspace
        assert (op * out - out).norm() < 1e-10

    def test_tol_parameter_passed_through(self):
        # tol larger than both probabilities: no valid outcomes -> choice
        # on an empty probability list must raise.
        with pytest.raises(ValueError):
            m.measure_observable(basis(2, 0), sigmax(), tol=0.9)

    def test_errors_propagate(self):
        with pytest.raises(TypeError):
            m.measure_observable(basis(2, 0), "bad")
        with pytest.raises(ValueError):
            m.measure_observable(basis(2, 0), basis(2, 0))


# ---------------------------------------------------------------------------
# measure_povm
# ---------------------------------------------------------------------------

class TestMeasurePovm:
    def test_deterministic_outcome(self):
        state = basis(2, 0)
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        index, out_state = m.measure_povm(state, ops)
        assert index == 0
        assert out_state is not None
        assert abs(out_state.overlap(basis(2, 0))) == pytest.approx(
            1, abs=1e-10)

    def test_deterministic_outcome_second(self):
        state = basis(2, 1)
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        index, out_state = m.measure_povm(state, ops)
        assert index == 1
        assert abs(out_state.overlap(basis(2, 1))) == pytest.approx(
            1, abs=1e-10)

    def test_kets_as_povm(self):
        state = (basis(2, 0) + basis(2, 1)).unit()
        ops = [basis(2, 0), basis(2, 1)]
        index, out_state = m.measure_povm(state, ops)
        assert index in (0, 1)
        target = basis(2, 0) if index == 0 else basis(2, 1)
        assert abs(out_state.overlap(target)) == pytest.approx(1, abs=1e-10)

    def test_density_matrix_indices(self):
        state = ket2dm((np.sqrt(0.2) * basis(2, 0) +
                        np.sqrt(0.8) * basis(2, 1)))
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        index, out_state = m.measure_povm(state, ops)
        assert index in (0, 1)
        assert out_state.isoper
        assert out_state.tr() == pytest.approx(1.0, abs=1e-10)

    def test_distribution_matches_probabilities(self):
        state = (np.sqrt(0.3) * basis(2, 0) +
                 np.sqrt(0.7) * basis(2, 1))
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        indices = [m.measure_povm(state, ops)[0] for _ in range(1500)]
        assert indices.count(0) / 1500 == pytest.approx(0.3, abs=0.05)
        assert indices.count(1) / 1500 == pytest.approx(0.7, abs=0.05)

    def test_returns_tensor_types(self):
        # index is an integer-like and collapsed state is a Qobj
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        index, state = m.measure_povm(basis(2, 0), ops)
        assert isinstance(state, Qobj)
        assert int(index) == 0

    def test_errors(self):
        with pytest.raises(ValueError):
            m.measure_povm(basis(2, 0), [basis(2, 0).proj()])
        with pytest.raises(TypeError):
            m.measure_povm(123, [basis(2, 0).proj(), basis(2, 1).proj()])


# ---------------------------------------------------------------------------
# Dispatch methods
# ---------------------------------------------------------------------------

class TestDispatch:
    def test_measurement_statistics_observable_dispatch(self):
        res = m.measurement_statistics(basis(2, 0), sigmaz())
        values, projectors, probs = res
        assert values == pytest.approx([1.0])
        assert probs == pytest.approx([1.0])

    def test_measurement_statistics_povm_dispatch(self):
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = m.measurement_statistics(basis(2, 0), ops)
        assert probs == pytest.approx([1.0, 0.0])
        assert states[0] is not None and states[1] is None

    def test_measure_observable_dispatch(self):
        value, state = m.measure(basis(2, 0), sigmaz())
        assert value == pytest.approx(1.0)
        assert state.isket

    def test_measure_povm_dispatch(self):
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        index, state = m.measure(basis(2, 1), ops)
        assert index == 1
        assert abs(state.overlap(basis(2, 1))) == pytest.approx(1, abs=1e-10)

    def test_dispatch_tol_passthrough(self):
        values, _, probs = m.measurement_statistics(
            basis(2, 0), sigmax(), tol=0.9)
        assert probs == []
        assert values == []

    def test_dispatch_list_is_treated_as_povm(self):
        # A list is dispatched to the POVM path, not the observable path;
        # [sigmaz()] is a valid POVM since sigmaz^dag*sigmaz = I.
        state = basis(2, 0)
        ops = [sigmaz()]
        states, probs = m.measurement_statistics(state, ops)
        # Returns (states, probs) POVM signature, not (values, projs, probs)
        assert probs == pytest.approx([1.0])
        assert len(states) == 1
        assert states[0] is not None

    def test_dispatch_tuple_ops(self):
        ops = (basis(2, 0).proj(), basis(2, 1).proj())
        states, probs = m.measurement_statistics(basis(2, 0), ops)
        assert probs == pytest.approx([1.0, 0.0])

    def test_dispatch_generator_ops_consumed(self):
        # An iterator is exhausted by the initial ket-conversion scan, so
        # the identity-sum check cannot pass (edge behavior of the source).
        ops = (op for op in [basis(2, 0).proj(), basis(2, 1).proj()])
        with pytest.raises((AttributeError, ValueError)):
            m.measurement_statistics(basis(2, 0), ops)

    def test_dispatch_measure_list_as_povm(self):
        index, state = m.measure(basis(2, 1),
                                 [basis(2, 0).proj(), basis(2, 1).proj()])
        assert index == 1
        assert abs(state.overlap(basis(2, 1))) == pytest.approx(1, abs=1e-10)


# ---------------------------------------------------------------------------
# General invariants
# ---------------------------------------------------------------------------

class TestInvariants:
    def test_bell_state_measurement_correlations(self):
        bell = (tensor(basis(2, 0), basis(2, 0)) +
                tensor(basis(2, 1), basis(2, 1))).unit()
        op = tensor(sigmaz(), qeye(2))
        values, _, probs = m.measurement_statistics_observable(bell, op)
        assert probs == pytest.approx([0.5, 0.5])
        # collapsed state after measuring one qubit is pure
        value, out = m.measure_observable(bell, op)
        dm = ket2dm(out) if out.isket else out
        purity = (dm * dm).tr()
        assert np.real(purity) == pytest.approx(1.0, abs=1e-10)

    def test_zero_operator_observable(self):
        state = basis(2, 0)
        values, _, probs = m.measurement_statistics_observable(
            state, 0.0 * qeye(2))
        assert values == pytest.approx([0.0])
        assert probs == pytest.approx([1.0])

    def test_generalized_povm_three_outcomes(self):
        # E_i = (2/3) |v_i><v_i| with trine-like symmetric states in dim 2
        theta = [0, 2 * np.pi / 3, 4 * np.pi / 3]
        v = [basis(2, 0) * np.cos(t / 2) + basis(2, 1) * np.sin(t / 2)
             for t in theta]
        ops = [np.sqrt(2 / 3) * vi.proj() for vi in v]
        state = basis(2, 0)
        states, probs = m.measurement_statistics_povm(state, ops)
        assert sum(probs) == pytest.approx(1.0, abs=1e-10)
        assert len(states) == 3
        assert all(p >= 0 for p in probs)
        for s, p in zip(states, probs):
            if p > 0:
                assert s.norm() == pytest.approx(1.0, abs=1e-10)

    def test_measure_repeatedly_collapses(self):
        ops = [basis(2, 0), basis(2, 1)]
        state = (basis(2, 0) + basis(2, 1)).unit()
        index, out = m.measure_povm(state, ops)
        # measuring the collapsed state again is deterministic
        index2, out2 = m.measure_povm(out, ops)
        assert index2 == index
        assert abs(out.overlap(out2)) == pytest.approx(1, abs=1e-10)

    def test_observable_statistics_trace_invariant(self):
        state = (np.sqrt(0.4) * basis(2, 0) +
                 np.sqrt(0.6) * basis(2, 1))
        _, projectors, probs = m.measurement_statistics_observable(
            state, sigmaz())
        assert sum(p * proj.tr() for p, proj in zip(probs, projectors)) == \
            pytest.approx(1.0, abs=1e-10)

    def test_observable_expectation_value_reconstructed(self):
        state = (np.sqrt(0.3) * basis(2, 0) +
                 np.sqrt(0.7) * basis(2, 1)).unit()
        values, projectors, probs = m.measurement_statistics_observable(
            state, sigmaz())
        reconstructed = sum(v * p for v, p in zip(values, probs))
        assert reconstructed == pytest.approx(
            np.real(np.array(m.expect(sigmaz(), state))), abs=1e-10)

    def test_povm_kets_on_density_matrix(self):
        state = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        states, probs = m.measurement_statistics_povm(
            state, [basis(2, 0), basis(2, 1)])
        assert probs == pytest.approx([0.5, 0.5])
        assert all(st.isoper for st in states)

    def test_probabilities_nonnegative(self):
        state = (np.sqrt(0.1) * basis(3, 0) +
                 np.sqrt(0.4) * basis(3, 1) +
                 np.sqrt(0.5) * basis(3, 2))
        ops = [basis(3, i).proj() for i in range(3)]
        _, probs = m.measurement_statistics_povm(state, ops)
        assert all(p >= 0 for p in probs)
        assert probs == pytest.approx([0.1, 0.4, 0.5], abs=1e-10)
        assert sum(probs) == pytest.approx(1.0, abs=1e-10)

    def test_measure_povm_three_outcomes_deterministic(self):
        state = basis(3, 2)
        ops = [basis(3, i).proj() for i in range(3)]
        index, out = m.measure_povm(state, ops)
        assert index == 2
        assert abs(out.overlap(basis(3, 2))) == pytest.approx(1, abs=1e-10)

    def test_observable_operator_with_pure_imaginary_eigenvalues_works(self):
        # Hermitian oper with degenerate zero block: projector sums to I
        op = tensor(sigmaz(), qeye(2))
        state = (tensor(basis(2, 0), basis(2, 0)) +
                 tensor(basis(2, 1), basis(2, 1))).unit()
        values, projectors, probs = m.measurement_statistics_observable(
            state, op)
        assert probs == pytest.approx([0.5, 0.5], abs=1e-10)
        total = sum(projectors)
        assert (total - qeye([2, 2])).norm() < 1e-10

    def test_measure_observable_density_matrix_deterministic(self):
        state = ket2dm(basis(2, 1))
        value, out = m.measure_observable(state, sigmaz())
        assert value == pytest.approx(-1.0)
        assert out.isoper
        assert (out - ket2dm(basis(2, 1))).norm() < 1e-10

    def test_measure_povm_seeded_reproducibility(self):
        state = (np.sqrt(0.5) * basis(2, 0) +
                 np.sqrt(0.5) * basis(2, 1))
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        np.random.seed(42)
        first = [m.measure_povm(state, ops)[0] for _ in range(50)]
        np.random.seed(42)
        second = [m.measure_povm(state, ops)[0] for _ in range(50)]
        assert first == second

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, qeye, sigmay, sigmax, sigmaz, tensor
from qutip import measurement as m

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(seed=42, d=2):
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

def test_qsc_r1_aic_collapsed_povm_dm_op_dag_s1_1():
    """L123: st = op * density_mat * op.dag() must use a genuinely non-Hermitian
    op so op.dag() != op, and the resulting collapsed state must match the
    first-principles reference op @ rho @ op^dagger."""
    d = 3
    rho = _complex_rho(seed=7, d=d)
    rng = np.random.default_rng(11)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    assert not np.allclose(A, A.conj().T)
    assert not np.allclose(A.conj().T, np.eye(d))
    U = _complex_unitary(seed=13, d=d)
    Udata = U.full()
    assert not np.allclose(Udata, Udata.conj().T)
    P = np.diag([1.0, 0.0, 0.0]).astype(complex)
    v = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.0], dtype=complex)
    v = v / np.linalg.norm(v)
    P = np.outer(v, v.conj())
    Q = np.eye(d) - P
    op0 = Qobj(Udata @ P, dims=[[d], [d]])
    op1 = Qobj(Udata @ Q, dims=[[d], [d]])
    assert not np.allclose(op0.full(), op0.dag().full())
    states, probs = m.measurement_statistics_povm(rho, [op0, op1])
    rho_np = rho.full()
    for i, op in enumerate([op0, op1]):
        op_np = op.full()
        st_ref = op_np @ rho_np @ op_np.conj().T
        p_ref = np.real(np.trace(st_ref))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        if p_ref > 1e-12:
            np.testing.assert_allclose(states[i].full(), st_ref / p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    assert not np.allclose(states[0].full(), rho_np)

def test_qsc_r1_measurement_statistics_povm_ket_complex_s1_2():
    """POVM statistics on a complex ket with a complex-phase basis."""
    d = 3
    psi = _complex_ket(seed=23, d=d)
    U = _complex_unitary(seed=29, d=d)
    Udata = U.full()
    ops = [Qobj(Udata[:, i].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    states, probs = m.measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    for i, op in enumerate(ops):
        op_np = op.full().ravel()
        amp = np.vdot(op_np, psi_np)
        p_ref = abs(amp) ** 2
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        if p_ref > 1e-12:
            expected = op_np * amp / np.sqrt(p_ref)
            np.testing.assert_allclose(states[i].full().ravel(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_povm_dm_complex_s1_3():
    """POVM statistics on a complex mixed density matrix."""
    d = 3
    rho = _complex_rho(seed=31, d=d)
    U = _complex_unitary(seed=37, d=d)
    Udata = U.full()
    ops = [Qobj(Udata[:, i].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    states, probs = m.measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    for i, op in enumerate(ops):
        op_np = op.full().ravel()
        P = np.outer(op_np, op_np.conj())
        st_ref = P @ rho_np @ P
        p_ref = np.real(np.trace(st_ref))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        if p_ref > 1e-12:
            np.testing.assert_allclose(states[i].full(), st_ref / p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_complex_s1_4():
    """Observable statistics on a complex ket with a non-diagonal Hermitian op."""
    d = 3
    psi = _complex_ket(seed=41, d=d)
    rng = np.random.default_rng(43)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    op = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = m.measurement_statistics_observable(psi, op)
    evals, evecs = np.linalg.eigh(H)
    psi_np = psi.full().ravel()
    tol = 1e-08
    groups = []
    cur = [0]
    for i in range(1, d):
        if evals[i] - evals[i - 1] >= tol:
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    ref_probs = []
    ref_vals = []
    for g in groups:
        V = evecs[:, g]
        P = V @ V.conj().T
        p = np.real(np.vdot(psi_np, P @ psi_np))
        if p >= tol:
            ref_probs.append(p)
            ref_vals.append(np.mean(evals[g]))
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, ref_vals, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    Psum = sum((P.full() for P in projectors))
    np.testing.assert_allclose(Psum, np.eye(d), rtol=1e-06, atol=1e-07)
    for P in projectors:
        np.testing.assert_allclose(P.full(), P.full().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_dm_s1_5():
    """Observable statistics on a complex mixed density matrix."""
    d = 2
    rho = _complex_rho(seed=47, d=d)
    H = np.array([[0.3, 0.7 * np.exp(1j * np.pi / 5)], [0.7 * np.exp(-1j * np.pi / 5), -0.3]], dtype=complex)
    op = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = m.measurement_statistics_observable(rho, op)
    evals, evecs = np.linalg.eigh(H)
    rho_np = rho.full()
    ref_probs = []
    ref_vals = []
    for i in range(d):
        v = evecs[:, i]
        P = np.outer(v, v.conj())
        p = np.real(np.trace(P @ rho_np))
        if p >= 1e-08:
            ref_probs.append(p)
            ref_vals.append(evals[i])
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, ref_vals, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_ket_s1_6():
    """measure_observable on a complex ket returns a valid eigenvalue and
    collapsed state consistent with the projector."""
    d = 2
    psi = _complex_ket(seed=53, d=d)
    H = np.array([[0.4, 0.6 * np.exp(1j * np.pi / 7)], [0.6 * np.exp(-1j * np.pi / 7), -0.4]], dtype=complex)
    op = Qobj(H, dims=[[d], [d]])
    np.random.seed(0)
    val, state = m.measure_observable(psi, op)
    evals, evecs = np.linalg.eigh(H)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    residual = op.full() @ state.full().ravel() - val * state.full().ravel()
    assert np.linalg.norm(residual) < 1e-06

def test_qsc_r1_measure_observable_dm_s1_7():
    """measure_observable on a complex density matrix."""
    d = 2
    rho = _complex_rho(seed=59, d=d)
    H = np.array([[0.2, 0.5 * np.exp(1j * np.pi / 4)], [0.5 * np.exp(-1j * np.pi / 4), -0.2]], dtype=complex)
    op = Qobj(H, dims=[[d], [d]])
    np.random.seed(1)
    val, state = m.measure_observable(rho, op)
    evals, evecs = np.linalg.eigh(H)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    idx = np.argmin(np.abs(evals - val))
    v = evecs[:, idx]
    P = np.outer(v, v.conj())
    np.testing.assert_allclose(P @ state.full() @ P, state.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_ket_s1_8():
    """measure_povm on a complex ket returns a valid index and collapsed state."""
    d = 2
    psi = _complex_ket(seed=61, d=d)
    U = _complex_unitary(seed=67, d=d)
    Udata = U.full()
    ops = [Qobj(Udata[:, i].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    np.random.seed(2)
    idx, state = m.measure_povm(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    op_np = ops[idx].full().ravel()
    psi_np = psi.full().ravel()
    expected = op_np * np.vdot(op_np, psi_np)
    expected = expected / np.linalg.norm(expected)
    np.testing.assert_allclose(np.outer(state.full().ravel(), state.full().ravel().conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_dm_s1_9():
    """measure_povm on a complex density matrix."""
    d = 2
    rho = _complex_rho(seed=71, d=d)
    U = _complex_unitary(seed=73, d=d)
    Udata = U.full()
    ops = [Qobj(Udata[:, i].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    np.random.seed(3)
    idx, state = m.measure_povm(rho, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    op_np = ops[idx].full().ravel()
    P = np.outer(op_np, op_np.conj())
    np.testing.assert_allclose(P @ state.full() @ P, state.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_dispatch_s1_10():
    """measurement_statistics dispatches to observable vs POVM correctly."""
    d = 2
    psi = _complex_ket(seed=79, d=d)
    H = np.array([[0.5, 0.5 * np.exp(1j * np.pi / 6)], [0.5 * np.exp(-1j * np.pi / 6), -0.5]], dtype=complex)
    op = Qobj(H, dims=[[d], [d]])
    vals, projs, probs = m.measurement_statistics(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    assert len(vals) == len(projs) == len(probs)
    U = _complex_unitary(seed=83, d=d)
    Udata = U.full()
    ops = [Qobj(Udata[:, i].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    states, probs2 = m.measurement_statistics(psi, ops)
    np.testing.assert_allclose(sum(probs2), 1.0, rtol=1e-06, atol=1e-07)
    assert len(states) == len(probs2) == d

def test_qsc_r1_measure_dispatch_s1_11():
    """measure dispatches to observable vs POVM correctly."""
    d = 2
    psi = _complex_ket(seed=89, d=d)
    H = np.array([[0.5, 0.5 * np.exp(1j * np.pi / 6)], [0.5 * np.exp(-1j * np.pi / 6), -0.5]], dtype=complex)
    op = Qobj(H, dims=[[d], [d]])
    np.random.seed(4)
    val, state = m.measure(psi, op)
    evals, _ = np.linalg.eigh(H)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    U = _complex_unitary(seed=97, d=d)
    Udata = U.full()
    ops = [Qobj(Udata[:, i].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    np.random.seed(5)
    idx, state2 = m.measure(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state2.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_not_identity_raises_s1_12():
    """POVM operators that do not sum to identity must raise ValueError."""
    d = 2
    psi = _complex_ket(seed=101, d=d)
    op0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[d], [d]])
    op1 = Qobj(np.array([[0.0, 0.0], [0.0, 0.5]], dtype=complex), dims=[[d], [d]])
    with pytest.raises(ValueError):
        m.measurement_statistics_povm(psi, [op0, op1])

def test_qsc_r1_verify_input_errors_s1_13():
    """_verify_input contract: type and dims errors."""
    d = 2
    psi = _complex_ket(seed=103, d=d)
    op = Qobj(np.eye(d, dtype=complex), dims=[[d], [d]])
    with pytest.raises(TypeError):
        m.measurement_statistics_observable(psi, np.eye(d))
    with pytest.raises(TypeError):
        m.measurement_statistics_observable(np.eye(d), op)
    psi3 = _complex_ket(seed=107, d=3)
    with pytest.raises(ValueError):
        m.measurement_statistics_observable(psi3, op)
    rho3 = _complex_rho(seed=109, d=3)
    with pytest.raises(ValueError):
        m.measurement_statistics_observable(rho3, op)

def test_qsc_r1_povm_ket_ops_are_kets_s1_14():
    """POVM ops given as kets are converted via op * op.dag()."""
    d = 2
    psi = _complex_ket(seed=113, d=d)
    v0 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    v0 = v0 / np.linalg.norm(v0)
    v1 = np.array([-0.8 * np.exp(-1j * np.pi / 3), 0.6], dtype=complex)
    v1 = v1 / np.linalg.norm(v1)
    ops = [Qobj(v0.reshape(d, 1), dims=[[d], [1]]), Qobj(v1.reshape(d, 1), dims=[[d], [1]])]
    states, probs = m.measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    for i, v in enumerate([v0, v1]):
        p_ref = abs(np.vdot(v, psi_np)) ** 2
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_degenerate_eigenspace_s1_15():
    """Degenerate eigenvalues are grouped into a single projector."""
    d = 3
    psi = _complex_ket(seed=127, d=d)
    U = _complex_unitary(seed=131, d=d)
    Udata = U.full()
    D = np.diag([1.0, 1.0, -1.0]).astype(complex)
    H = Udata @ D @ Udata.conj().T
    op = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = m.measurement_statistics_observable(psi, op)
    assert len(values) <= 2
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    Psum = sum((P.full() for P in projectors))
    np.testing.assert_allclose(Psum, np.eye(d), rtol=1e-06, atol=1e-07)
    for P in projectors:
        Pf = P.full()
        np.testing.assert_allclose(Pf, Pf.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(Pf @ Pf, Pf, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_zero_probability_element_s1_16():
    """A POVM element with zero probability yields None state and 0 probability."""
    d = 2
    psi = basis(2, 0)
    op0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[d], [d]])
    op1 = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex), dims=[[d], [d]])
    states, probs = m.measurement_statistics_povm(psi, [op0, op1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-12)
    assert states[1] is None
    np.testing.assert_allclose(states[0].full().ravel(), np.array([1.0, 0.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_zero_probability_eigenvalue_s1_17():
    """An eigenvalue with zero probability is omitted from the statistics."""
    d = 2
    psi = basis(2, 0)
    op = Qobj(np.diag([1.0, -1.0]).astype(complex), dims=[[d], [d]])
    values, projectors, probs = m.measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_dm_non_hermitian_raises_s1_18():
    """A non-Hermitian density matrix with imaginary trace contribution raises."""
    d = 2
    rho_bad = Qobj(np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex), dims=[[d], [d]])
    op0 = Qobj(np.eye(d, dtype=complex), dims=[[d], [d]])
    with pytest.raises(TypeError):
        m.measurement_statistics_povm(rho_bad, [op0])

def test_qsc_r1_observable_dm_non_hermitian_raises_s1_19():
    """A non-Hermitian density matrix with imaginary expectation raises."""
    d = 2
    rho_bad = Qobj(np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex), dims=[[d], [d]])
    op = Qobj(np.eye(d, dtype=complex), dims=[[d], [d]])
    with pytest.raises(TypeError):
        m.measurement_statistics_observable(rho_bad, op)

def test_qsc_r1_povm_tol_parameter_s1_20():
    """Custom tol parameter controls the zero-probability threshold."""
    d = 2
    psi = _complex_ket(seed=137, d=d)
    U = _complex_unitary(seed=139, d=d)
    Udata = U.full()
    ops = [Qobj(Udata[:, i].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    states, probs = m.measurement_statistics_povm(psi, ops, tol=2.0)
    assert all((p == 0.0 for p in probs))
    assert all((s is None for s in states))

def test_qsc_r1_observable_tol_parameter_s1_21():
    """Custom tol parameter controls eigenvalue grouping."""
    d = 2
    psi = _complex_ket(seed=149, d=d)
    op = Qobj(np.diag([0.0, 0.5]).astype(complex), dims=[[d], [d]])
    values, projectors, probs = m.measurement_statistics_observable(psi, op, tol=1.0)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 0.25, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_ket_ops_are_operators_s1_22():
    """POVM ops given as operators use op.dag() * op for the POVM elements."""
    d = 2
    psi = _complex_ket(seed=151, d=d)
    U = _complex_unitary(seed=157, d=d)
    Udata = U.full()
    ops = [Qobj(np.outer(Udata[:, i], Udata[:, i].conj()), dims=[[d], [d]]) for i in range(d)]
    states, probs = m.measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    for i, op in enumerate(ops):
        op_np = op.full()
        st_ref = op_np @ np.outer(psi_np, psi_np.conj()) @ op_np.conj().T
        p_ref = np.real(np.trace(st_ref))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_two_qubit_complex_s1_23():
    """Observable statistics on a 2-qubit entangled complex state with a
    non-diagonal Hermitian observable."""
    psi_np = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    psi = Qobj(psi_np.reshape(4, 1), dims=[[2, 2], [1, 1]])
    op = tensor(sigmax(), sigmax()) + 0.5 * tensor(sigmay(), sigmaz())
    values, projectors, probs = m.measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    H = op.full()
    evals, evecs = np.linalg.eigh(H)
    ref_probs = []
    ref_vals = []
    for i in range(4):
        v = evecs[:, i]
        P = np.outer(v, v.conj())
        p = np.real(np.vdot(psi_np, P @ psi_np))
        if p >= 1e-08:
            ref_probs.append(p)
            ref_vals.append(evals[i])
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, ref_vals, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, qeye, sigmay, sigmax, sigmaz, tensor
from qutip import measurement as m

def _complex_ket_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s2(seed=42, d=2):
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

def test_qsc_r1_measure_observable_ket_complex_phase_s2_1():
    """measure_observable on a complex-phase ket with a Y-containing observable."""
    d = 2
    psi = _complex_ket_s2(seed=163, d=d)
    op = sigmay() + 0.5 * sigmaz()
    np.random.seed(6)
    val, state = m.measure_observable(psi, op)
    evals, _ = op.eigenstates()
    evals_np = np.array([e.full()[0, 0].real if hasattr(e, 'full') else np.real(e) for e in evals])
    assert np.min(np.abs(evals_np - val)) < 1e-06
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_two_qubit_complex_s2_2():
    """POVM statistics on a 2-qubit entangled complex state."""
    psi_np = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    psi = Qobj(psi_np.reshape(4, 1), dims=[[2, 2], [1, 1]])
    ops = []
    for i in range(4):
        v = np.zeros(4, dtype=complex)
        v[i] = 1.0
        ops.append(Qobj(v.reshape(4, 1), dims=[[2, 2], [1, 1]]))
    states, probs = m.measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], rtol=1e-06, atol=1e-07)
    assert states[1] is None
    assert states[2] is None
    ref0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    ref3 = np.array([0.0, 0.0, 0.0, 1.0], dtype=complex)
    s0 = states[0].full().ravel()
    s3 = states[3].full().ravel()
    np.testing.assert_allclose(np.outer(s0, s0.conj()), np.outer(ref0, ref0.conj()), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(s3, s3.conj()), np.outer(ref3, ref3.conj()), rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, qeye, sigmay, sigmax, sigmaz, tensor
from qutip import measurement as m

def _rand_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_ket(d, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _rand_herm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def test_qsc_r2_povm_dm_real_probability_branch_s3_1():
    """Exercise the branch where p is complex-typed but has negligible imag part."""
    d = 3
    rho = _rand_dm(d, seed=7)
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops = []
    for i in range(d):
        v = U[:, i]
        P = np.outer(v, v.conj())
        ops.append(Qobj(P, dims=[[d], [d]]))
    total = sum((op.full() for op in ops))
    np.testing.assert_allclose(total, np.eye(d), rtol=1e-06, atol=1e-07)
    states, probs = m._measurement_statistics_povm_dm(rho, ops)
    ref_probs = [np.real(np.trace(op.full() @ rho.full())) for op in ops]
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    for p in probs:
        assert not np.iscomplexobj(p)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st, p in zip(states, probs):
        if p > 1e-12:
            assert st is not None
            np.testing.assert_allclose(st.tr(), 1.0, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(st.full(), st.full().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_dm_zero_probability_branch_s3_2():
    """Exercise the p < tol branch: collapsed state None, probability 0."""
    d = 3
    rho = ket2dm(basis(d, 0))
    ops = [Qobj(np.outer(basis(d, i).full().ravel(), basis(d, i).full().ravel().conj()), dims=[[d], [d]]) for i in range(d)]
    states, probs = m._measurement_statistics_povm_dm(rho, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-07)
    assert probs[1] == 0.0
    assert probs[2] == 0.0
    assert states[0] is not None
    assert states[1] is None
    assert states[2] is None
    np.testing.assert_allclose(states[0].full(), np.outer([1, 0, 0], [1, 0, 0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_dm_zero_probability_with_tol_s3_3():
    """Explicit tol parameter forces zero-probability branch for tiny p."""
    d = 2
    rho = ket2dm(basis(d, 0))
    eps = 1e-10
    P0 = np.diag([1.0 - eps, 0.0])
    P1 = np.diag([eps, 1.0])
    ops = [Qobj(P0, dims=[[d], [d]]), Qobj(P1, dims=[[d], [d]])]
    states, probs = m._measurement_statistics_povm_dm(rho, ops, tol=1e-06)
    assert probs[0] == pytest.approx(1.0 - eps, abs=1e-07)
    assert probs[1] == 0.0
    assert states[1] is None

def test_qsc_r2_observable_real_probability_branch_s3_4():
    """Exercise the branch where probability is complex-typed with ~0 imag."""
    d = 3
    state = _rand_ket(d, seed=13)
    op = _rand_herm(d, seed=17)
    values, projectors, probs = m.measurement_statistics_observable(state, op)
    evals, evecs = np.linalg.eigh(op.full())
    psi = state.full().ravel()
    tol = 1e-12
    groups = []
    cur = [0]
    for i in range(1, len(evals)):
        if evals[i] - evals[i - 1] >= tol:
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    ref_probs = []
    ref_vals = []
    for g in groups:
        P = sum((np.outer(evecs[:, j], evecs[:, j].conj()) for j in g))
        p = np.real(psi.conj() @ P @ psi)
        if p >= 1e-12:
            ref_probs.append(p)
            ref_vals.append(np.mean(evals[g]))
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, ref_vals, rtol=1e-06, atol=1e-07)
    for p in probs:
        assert not np.iscomplexobj(p)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    total = sum((P.full() for P in projectors))
    np.testing.assert_allclose(total, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_dm_real_probability_branch_s3_5():
    """Same branch but with a density-matrix state."""
    d = 3
    state = _rand_dm(d, seed=19)
    op = _rand_herm(d, seed=23)
    values, projectors, probs = m.measurement_statistics_observable(state, op)
    evals, evecs = np.linalg.eigh(op.full())
    rho = state.full()
    tol = 1e-12
    groups = []
    cur = [0]
    for i in range(1, len(evals)):
        if evals[i] - evals[i - 1] >= tol:
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    ref_probs = []
    ref_vals = []
    for g in groups:
        P = sum((np.outer(evecs[:, j], evecs[:, j].conj()) for j in g))
        p = np.real(np.trace(P @ rho))
        if p >= 1e-12:
            ref_probs.append(p)
            ref_vals.append(np.mean(evals[g]))
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, ref_vals, rtol=1e-06, atol=1e-07)
    for p in probs:
        assert not np.iscomplexobj(p)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_returns_eigenvalue_and_state_s3_6():
    """measure_observable returns a valid eigenvalue and collapsed state."""
    d = 2
    state = _rand_ket(d, seed=31)
    op = sigmaz()
    np.random.seed(42)
    val, new_state = m.measure_observable(state, op)
    assert val in (1.0, -1.0)
    np.testing.assert_allclose((op * new_state).full(), val * new_state.full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_povm_returns_index_and_state_s3_7():
    """measure_povm returns a valid index and collapsed state."""
    d = 2
    state = _rand_ket(d, seed=37)
    ops = [basis(d, 0).proj(), basis(d, 1).proj()]
    np.random.seed(42)
    idx, new_state = m.measure_povm(state, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    expected = basis(d, idx)
    np.testing.assert_allclose(np.outer(new_state.full().ravel(), new_state.full().ravel().conj()), np.outer(expected.full().ravel(), expected.full().ravel().conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_not_summing_to_identity_raises_s3_8():
    d = 2
    state = _rand_ket(d, seed=41)
    ops = [basis(d, 0).proj()]
    with pytest.raises(ValueError, match='sum to identity'):
        m.measurement_statistics_povm(state, ops)

def test_qsc_r2_verify_input_type_errors_s3_9():
    d = 2
    state = _rand_ket(d, seed=43)
    with pytest.raises(TypeError):
        m._verify_input('not a qobj', state)
    with pytest.raises(TypeError):
        m._verify_input(sigmaz(), 'not a qobj')

def test_qsc_r2_verify_input_dim_mismatch_s3_10():
    state = _rand_ket(2, seed=47)
    op = Qobj(np.eye(3), dims=[[3], [3]])
    with pytest.raises(ValueError):
        m._verify_input(op, state)

def test_qsc_r2_observable_degenerate_grouping_s3_11():
    """Degenerate eigenvalues are grouped into a single outcome."""
    d = 3
    H = np.diag([1.0, 1.0, -1.0])
    op = Qobj(H, dims=[[3], [3]])
    state = _rand_ket(d, seed=53)
    values, projectors, probs = m.measurement_statistics_observable(state, op)
    assert len(values) == 2
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    total = sum((P.full() for P in projectors))
    np.testing.assert_allclose(total, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_ket_operators_s3_12():
    """POVM operators given as kets are converted to projectors."""
    d = 2
    state = _rand_ket(d, seed=59)
    ops = [basis(d, 0), basis(d, 1)]
    states, probs = m.measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st, p in zip(states, probs):
        if p > 1e-12:
            np.testing.assert_allclose(st.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_complex_phase_state_s3_13():
    """Complex-phase statevector with non-trivial POVM."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    plus = np.array([1, 1]) / np.sqrt(2)
    minus = np.array([1, -1]) / np.sqrt(2)
    ops = [Qobj(np.outer(plus, plus.conj()), dims=[[2], [2]]), Qobj(np.outer(minus, minus.conj()), dims=[[2], [2]])]
    states, probs = m.measurement_statistics_povm(state, ops)
    ref_p0 = abs(plus.conj() @ psi) ** 2
    ref_p1 = abs(minus.conj() @ psi) ** 2
    np.testing.assert_allclose(probs, [ref_p0, ref_p1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(states[0].full().ravel(), states[0].full().ravel().conj()), np.outer(plus, plus.conj()), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, qeye, sigmay, sigmax, sigmaz, tensor
from qutip import measurement as m

def _rand_dm_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_ket_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _rand_herm_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def test_qsc_r2_dispatch_observable_vs_povm_s4_1():
    """measurement_statistics dispatches correctly for Qobj vs list."""
    d = 2
    state = _rand_ket_s4(d, seed=29)
    op = sigmaz()
    vals, projs, probs = m.measurement_statistics(state, op)
    evals, evecs = op.eigenstates()
    povm_ops = [e.proj() for e in evecs]
    states, pprobs = m.measurement_statistics(state, povm_ops)
    np.testing.assert_allclose(sorted(probs), sorted(pprobs), rtol=1e-06, atol=1e-07)
    for st, P in zip(states, projs):
        if st is not None:
            st_vec = np.asarray(st.full()).reshape(-1)
            st_proj = np.outer(st_vec, np.conj(st_vec))
            np.testing.assert_allclose(st_proj, P.full(), rtol=1e-06, atol=1e-07)
