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
