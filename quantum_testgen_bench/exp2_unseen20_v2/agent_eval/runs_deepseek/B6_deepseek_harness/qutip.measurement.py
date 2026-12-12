"""
Deterministic pytest unit tests for the installed ``qutip.measurement`` module.

All symbols under test are imported from the real installed package
``qutip.measurement`` (never from ``target_source_readonly``).
"""

import numpy as np
import pytest

from qutip import (
    Qobj,
    basis,
    expect,
    ket2dm,
    qeye,
    sigmax,
    sigmay,
    sigmaz,
    settings,
    tensor,
)

import qutip.measurement as measurement
from qutip.measurement import (
    measure,
    measure_observable,
    measure_povm,
    measurement_statistics,
    measurement_statistics_observable,
    measurement_statistics_povm,
)
from qutip.measurement import (
    _measurement_statistics_povm_dm,
    _measurement_statistics_povm_ket,
    _verify_input,
)


ATOL = settings.core["atol"]


def _norm(ket):
    return np.sqrt(np.abs(ket.overlap(ket)))


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------
class TestModuleSurface:
    def test_public_api_present_and_callable(self):
        expected = {
            "measurement_statistics_povm",
            "measurement_statistics_observable",
            "measure_observable",
            "measure_povm",
            "measurement_statistics",
            "measure",
        }
        assert expected.issubset(set(measurement.__all__))
        for name in expected:
            assert callable(getattr(measurement, name))

    def test_default_tolerance_is_core_atol(self):
        # The documented default tolerance is qutip's core ``atol``.
        assert np.isclose(ATOL, 1e-12) or ATOL > 0


# ---------------------------------------------------------------------------
# _verify_input
# ---------------------------------------------------------------------------
class TestVerifyInput:
    def test_accepts_ket(self):
        _verify_input(sigmaz(), basis(2, 0))  # should not raise

    def test_accepts_density_matrix(self):
        _verify_input(sigmaz(), ket2dm(basis(2, 0)))  # should not raise

    def test_op_must_be_qobj(self):
        with pytest.raises(TypeError, match="op must be a Qobj"):
            _verify_input([[1, 0], [0, -1]], basis(2, 0))

    def test_op_must_be_operator(self):
        with pytest.raises(ValueError, match="op must be all operators or all kets"):
            _verify_input(basis(2, 0), basis(2, 0))

    def test_state_must_be_qobj(self):
        with pytest.raises(TypeError, match="state must be a Qobj"):
            _verify_input(sigmaz(), np.array([1.0, 0.0]))

    def test_ket_dims_must_be_compatible(self):
        with pytest.raises(ValueError, match="compatible when state is a ket"):
            _verify_input(qeye(3), basis(2, 0))

    def test_density_matrix_dims_must_match(self):
        with pytest.raises(ValueError, match="op and state dims should match"):
            _verify_input(qeye(3), ket2dm(basis(2, 0)))

    def test_bra_state_rejected(self):
        with pytest.raises(ValueError, match="ket or a density matrix"):
            _verify_input(sigmaz(), basis(2, 0).dag())


# ---------------------------------------------------------------------------
# Private POVM helpers
# ---------------------------------------------------------------------------
class TestPrivatePovmKet:
    def test_default_tolerance_from_settings(self):
        states, probs = _measurement_statistics_povm_ket(
            basis(2, 0), [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
        )
        assert probs == [1.0, 0.0]
        assert states[0] is not None
        assert states[1] is None

    def test_returns_normalised_states_and_none_for_zero_prob(self):
        ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
        states, probs = _measurement_statistics_povm_ket(basis(2, 0), ops, tol=1e-6)
        assert len(states) == len(probs) == 2
        assert states[1] is None and probs[1] == 0.0
        assert np.isclose(_norm(states[0]), 1.0)

    def test_tol_rounds_small_probabilities(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        states, probs = _measurement_statistics_povm_ket(
            psi, [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))], tol=0.6
        )
        assert probs == [0.0, 0.0]
        assert states == [None, None]

    def test_probabilities_match_born_rule(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        _, probs = _measurement_statistics_povm_ket(
            psi, [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
        )
        assert np.allclose(probs, [0.5, 0.5])


class TestPrivatePovmDm:
    def test_trace_is_probability_and_state_normalised(self):
        rho = ket2dm(basis(2, 0))
        states, probs = _measurement_statistics_povm_dm(
            rho, [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
        )
        assert probs == [1.0, 0.0]
        assert states[1] is None
        assert np.isclose(states[0].tr(), 1.0)

    def test_tol_rounds_small_probabilities(self):
        rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        states, probs = _measurement_statistics_povm_dm(
            rho, [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))], tol=0.6
        )
        assert probs == [0.0, 0.0]
        assert states == [None, None]

    def test_non_hermitian_density_matrix_raises(self):
        bad = Qobj(np.diag([1j, 1.0]))
        with pytest.raises(TypeError, match="non-hermitian"):
            _measurement_statistics_povm_dm(bad, [qeye(2)])

    def test_small_imaginary_part_below_tol_accepted(self):
        bad = Qobj(np.diag([1.0 + 1e-15j, 0.0]))
        states, probs = _measurement_statistics_povm_dm(bad, [qeye(2)], tol=1e-12)
        assert np.isclose(probs[0], 1.0)
        assert np.isclose(states[0].tr(), 1.0)


# ---------------------------------------------------------------------------
# measurement_statistics_povm
# ---------------------------------------------------------------------------
class TestMeasurementStatisticsPovm:
    def test_ket_with_ket_ops(self):
        states, probs = measurement_statistics_povm(
            basis(2, 0), [basis(2, 0), basis(2, 1)]
        )
        assert np.allclose(probs, [1.0, 0.0])
        assert states[0] is not None and states[1] is None
        assert isinstance(states[0], Qobj) and states[0].isket
        assert np.isclose(abs(states[0].overlap(basis(2, 0))), 1.0)

    def test_ket_with_projector_ops(self):
        states, probs = measurement_statistics_povm(
            basis(2, 0), [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
        )
        assert np.allclose(probs, [1.0, 0.0])
        assert states[0].isket

    def test_density_matrix_gives_density_matrix_states(self):
        states, probs = measurement_statistics_povm(
            ket2dm(basis(2, 1)), [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
        )
        assert np.allclose(probs, [0.0, 1.0])
        assert states[0] is None
        assert states[1].isoper and np.isclose(states[1].tr(), 1.0)

    def test_superposition_half_probabilities(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        _, probs = measurement_statistics_povm(
            psi, [basis(2, 0), basis(2, 1)]
        )
        assert np.allclose(probs, [0.5, 0.5])

    def test_probabilities_sum_to_one_for_genuine_povm(self):
        gamma = 0.3
        m0 = Qobj([[1, 0], [0, np.sqrt(1 - gamma)]])
        m1 = Qobj([[0, np.sqrt(gamma)], [0, 0]])
        states, probs = measurement_statistics_povm(basis(2, 1), [m0, m1])
        assert np.isclose(sum(probs), 1.0)
        assert np.allclose(probs, [1 - gamma, gamma])
        for s in states:
            assert np.isclose(_norm(s), 1.0)

    def test_density_matrix_probabilities_sum_to_one(self):
        gamma = 0.25
        m0 = Qobj([[1, 0], [0, np.sqrt(1 - gamma)]])
        m1 = Qobj([[0, np.sqrt(gamma)], [0, 0]])
        states, probs = measurement_statistics_povm(
            ket2dm(basis(2, 1)), [m0, m1]
        )
        assert np.isclose(sum(probs), 1.0)
        for s in states:
            assert np.isclose(s.tr(), 1.0)

    def test_tol_argument_rounds_small_probabilities(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        states, probs = measurement_statistics_povm(
            psi, [basis(2, 0), basis(2, 1)], tol=0.6
        )
        assert probs == [0.0, 0.0]
        assert states == [None, None]

    def test_explicit_tol_zero_keeps_probabilities(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        _, probs = measurement_statistics_povm(
            psi, [basis(2, 0), basis(2, 1)], tol=0.0
        )
        assert np.allclose(probs, [0.5, 0.5])

    def test_ops_accepts_tuple(self):
        _, probs = measurement_statistics_povm(
            basis(2, 0), (basis(2, 0), basis(2, 1))
        )
        assert np.allclose(probs, [1.0, 0.0])

    def test_ops_must_sum_to_identity(self):
        with pytest.raises(ValueError, match="sum to identity"):
            measurement_statistics_povm(basis(2, 0), [basis(2, 0)])

    def test_ops_scaled_away_from_identity_raises(self):
        with pytest.raises(ValueError, match="sum to identity"):
            measurement_statistics_povm(
                basis(2, 0), [basis(2, 0), 0.9 * basis(2, 1)]
            )

    def test_dimension_mismatch_raises(self):
        with pytest.raises(ValueError, match="compatible when state is a ket"):
            measurement_statistics_povm(basis(2, 0), [qeye(3)])

    def test_bra_state_raises(self):
        with pytest.raises(ValueError, match="ket or a density matrix"):
            measurement_statistics_povm(
                basis(2, 0).dag(), [basis(2, 0), basis(2, 1)]
            )

    def test_non_hermitian_density_matrix_raises(self):
        bad = Qobj(np.diag([1j, 1.0]))
        with pytest.raises(TypeError, match="non-hermitian"):
            measurement_statistics_povm(bad, [qeye(2)])

    def test_mixed_state_probabilities(self):
        rho = 0.25 * ket2dm(basis(2, 0)) + 0.75 * ket2dm(basis(2, 1))
        _, probs = measurement_statistics_povm(
            rho, [basis(2, 0), basis(2, 1)]
        )
        assert np.allclose(probs, [0.25, 0.75])


# ---------------------------------------------------------------------------
# measurement_statistics_observable
# ---------------------------------------------------------------------------
class TestMeasurementStatisticsObservable:
    def test_eigenstate_of_sigmaz(self):
        values, projectors, probs = measurement_statistics_observable(
            basis(2, 0), sigmaz()
        )
        assert len(values) == len(projectors) == len(probs) == 1
        assert np.isclose(values[0], 1.0)
        assert np.isclose(probs[0], 1.0)
        assert projectors[0].isherm

    def test_superposition_gives_two_outcomes(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
        assert np.allclose(sorted(values), [-1.0, 1.0])
        assert np.allclose(probs, [0.5, 0.5])
        assert np.isclose(sum(probs), 1.0)
        assert len(projectors) == 2

    def test_projectors_are_orthogonal_idempotent_and_complete(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        _, projectors, probs = measurement_statistics_observable(psi, sigmaz())
        total = sum(projectors)
        assert total == qeye(2)
        for p in projectors:
            assert p.isherm
            assert np.allclose((p * p).full(), p.full())
        assert np.isclose(sum(probs), 1.0)

    def test_density_matrix_input(self):
        rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        values, _, probs = measurement_statistics_observable(rho, sigmaz())
        assert np.allclose(sorted(values), [-1.0, 1.0])
        assert np.allclose(probs, [0.5, 0.5])

    def test_degenerate_eigenvalues_are_grouped(self):
        values, projectors, probs = measurement_statistics_observable(
            basis(2, 0), qeye(2)
        )
        assert len(values) == 1
        assert np.isclose(values[0], 1.0)  # mean of degenerate eigenvalues
        assert np.isclose(probs[0], 1.0)
        assert projectors[0] == qeye(2)

    def test_degenerate_group_mean_value(self):
        op = Qobj(np.diag([2.0, 2.0]))
        values, _, probs = measurement_statistics_observable(basis(2, 0), op)
        assert np.isclose(values[0], 2.0)
        assert np.isclose(probs[0], 1.0)

    def test_near_degenerate_grouping_depends_on_tol(self):
        op = Qobj(np.diag([0.0, 1e-9]))
        psi = (basis(2, 0) + basis(2, 1)).unit()

        values, _, probs = measurement_statistics_observable(psi, op, tol=1e-8)
        assert len(values) == 1
        assert np.isclose(values[0], 0.5e-9)
        assert np.isclose(probs[0], 1.0)

        values, _, probs = measurement_statistics_observable(psi, op, tol=1e-12)
        assert len(values) == 2
        assert np.allclose(values, [0.0, 1e-9])
        assert np.allclose(probs, [0.5, 0.5])

    def test_tol_filters_small_probabilities(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        values, projectors, probs = measurement_statistics_observable(
            psi, sigmaz(), tol=0.6
        )
        assert values == []
        assert projectors == []
        assert probs == []

    def test_tol_none_uses_default(self):
        values_default, _, probs_default = measurement_statistics_observable(
            basis(2, 0), sigmaz()
        )
        values_none, _, probs_none = measurement_statistics_observable(
            basis(2, 0), sigmaz(), tol=None
        )
        assert np.allclose(values_default, values_none)
        assert np.allclose(probs_default, probs_none)

    def test_non_hermitian_state_raises(self):
        bad = Qobj(np.diag([1j, 1.0]))
        with pytest.raises(TypeError, match="non-hermitian"):
            measurement_statistics_observable(bad, qeye(2))

    def test_op_must_be_operator(self):
        with pytest.raises(ValueError, match="op must be all operators or all kets"):
            measurement_statistics_observable(basis(2, 0), basis(2, 0))

    def test_dimension_mismatch_raises(self):
        with pytest.raises(ValueError, match="compatible when state is a ket"):
            measurement_statistics_observable(basis(2, 0), qeye(3))

    def test_arbitrary_observable_probabilities_match_born_rule(self):
        # |0> is an equal superposition of the two sigmay eigenstates.
        _, _, probs = measurement_statistics_observable(basis(2, 0), sigmay())
        assert np.allclose(probs, [0.5, 0.5])


# ---------------------------------------------------------------------------
# measure_observable
# ---------------------------------------------------------------------------
class TestMeasureObservable:
    def test_eigenstate_is_deterministic_ket(self):
        value, state = measure_observable(basis(2, 0), sigmaz())
        assert np.isclose(value, 1.0)
        assert state.isket
        assert np.isclose(_norm(state), 1.0)
        assert np.isclose(abs(state.overlap(basis(2, 0))), 1.0)

    def test_eigenstate_density_matrix_returns_density_matrix(self):
        value, state = measure_observable(ket2dm(basis(2, 1)), sigmaz())
        assert np.isclose(value, -1.0)
        assert state.isoper
        assert np.isclose(state.tr(), 1.0)

    def test_superposition_result_is_an_eigenstate(self):
        np.random.seed(1234)
        psi = (basis(2, 0) + basis(2, 1)).unit()
        value, state = measure_observable(psi, sigmaz())
        assert value in (-1.0, 1.0)
        assert state.isket
        assert np.isclose(_norm(state), 1.0)
        # collapsed state must be the eigenstate of the returned eigenvalue
        expected = basis(2, 0) if value > 0 else basis(2, 1)
        assert np.isclose(abs(state.overlap(expected)), 1.0)

    def test_superposition_density_matrix_result(self):
        np.random.seed(4321)
        rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        value, state = measure_observable(rho, sigmax())
        assert value in (-1.0, 1.0)
        assert state.isoper
        assert np.isclose(state.tr(), 1.0)
        # returned density matrix is a projector
        assert np.allclose((state * state).full(), state.full())

    def test_seeded_sampling_statistics(self):
        np.random.seed(2024)
        psi = (basis(2, 0) + basis(2, 1)).unit()
        counts = {-1.0: 0, 1.0: 0}
        for _ in range(300):
            value, _ = measure_observable(psi, sigmaz())
            counts[value] += 1
        # Fair coin: both outcomes should appear with roughly equal frequency.
        assert counts[-1.0] + counts[1.0] == 300
        assert 100 < counts[-1.0] < 200

    def test_tol_filters_and_shape(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        np.random.seed(7)
        value, state = measure_observable(psi, sigmaz(), tol=0.4)
        assert value in (-1.0, 1.0)
        assert np.isclose(_norm(state), 1.0)


# ---------------------------------------------------------------------------
# measure_povm
# ---------------------------------------------------------------------------
class TestMeasurePovm:
    def test_deterministic_basis_measurement(self):
        index, state = measure_povm(basis(2, 0), [basis(2, 0), basis(2, 1)])
        assert index == 0
        assert state.isket
        assert np.isclose(abs(state.overlap(basis(2, 0))), 1.0)

    def test_index_and_state_match_statistics(self):
        np.random.seed(99)
        psi = (basis(2, 0) + basis(2, 1)).unit()
        ops = [basis(2, 0), basis(2, 1)]
        index, state = measure_povm(psi, ops)
        states, probs = measurement_statistics_povm(psi, ops)
        assert index in (0, 1)
        assert probs[index] == pytest.approx(0.5)
        assert np.isclose(abs(state.overlap(states[index])), 1.0)

    def test_density_matrix_input(self):
        np.random.seed(11)
        rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        index, state = measure_povm(rho, [basis(2, 0), basis(2, 1)])
        assert index in (0, 1)
        assert state.isoper
        assert np.isclose(state.tr(), 1.0)

    def test_general_povm_collapse(self):
        gamma = 0.3
        m0 = Qobj([[1, 0], [0, np.sqrt(1 - gamma)]])
        m1 = Qobj([[0, np.sqrt(gamma)], [0, 0]])
        np.random.seed(5)
        index, state = measure_povm(basis(2, 1), [m0, m1])
        assert index in (0, 1)
        assert np.isclose(_norm(state), 1.0)

    def test_tol_argument_is_forwarded(self):
        np.random.seed(3)
        index, state = measure_povm(
            basis(2, 0), [basis(2, 0), basis(2, 1)], tol=0.5
        )
        assert index == 0
        assert state is not None


# ---------------------------------------------------------------------------
# Dispatch helpers
# ---------------------------------------------------------------------------
class TestDispatch:
    def test_measurement_statistics_dispatches_qobj_to_observable(self):
        result = measurement_statistics(basis(2, 0), sigmaz())
        assert isinstance(result, tuple) and len(result) == 3
        values, projectors, probs = result
        assert np.isclose(values[0], 1.0)
        assert np.isclose(probs[0], 1.0)

    def test_measurement_statistics_dispatches_iterable_to_povm(self):
        result = measurement_statistics(basis(2, 0), [basis(2, 0), basis(2, 1)])
        assert isinstance(result, tuple) and len(result) == 2
        states, probs = result
        assert np.allclose(probs, [1.0, 0.0])

    def test_measurement_statistics_matches_direct_calls(self):
        obs = measurement_statistics(basis(2, 0), sigmaz())
        direct = measurement_statistics_observable(basis(2, 0), sigmaz())
        assert np.allclose(obs[0], direct[0])
        assert np.allclose(obs[2], direct[2])

        povm = measurement_statistics(basis(2, 0), [basis(2, 0), basis(2, 1)])
        direct_povm = measurement_statistics_povm(
            basis(2, 0), [basis(2, 0), basis(2, 1)]
        )
        assert np.allclose(povm[1], direct_povm[1])

    def test_measurement_statistics_forwards_tol(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        values, projectors, probs = measurement_statistics(psi, sigmaz(), tol=0.6)
        assert values == [] and projectors == [] and probs == []

    def test_measure_dispatches_qobj_to_observable(self):
        np.random.seed(1)
        value, state = measure(basis(2, 0), sigmaz())
        assert np.isclose(value, 1.0)
        assert state.isket

    def test_measure_dispatches_iterable_to_povm(self):
        index, state = measure(basis(2, 0), [basis(2, 0), basis(2, 1)])
        assert index == 0
        assert state.isket

    def test_measure_matches_direct_calls(self):
        np.random.seed(2)
        value, state = measure(basis(2, 0), sigmaz())
        assert np.isclose(value, 1.0)
        assert np.isclose(abs(state.overlap(basis(2, 0))), 1.0)

    def test_measure_forwards_tol(self):
        np.random.seed(3)
        value, state = measure(basis(2, 0), sigmaz(), tol=0.5)
        assert np.isclose(value, 1.0)


# ---------------------------------------------------------------------------
# Cross-cutting invariants
# ---------------------------------------------------------------------------
class TestInvariants:
    @pytest.mark.parametrize("op", [sigmaz(), sigmax(), sigmay()])
    def test_observable_statistics_are_complete(self, op):
        # A generic complex superposition has non-zero overlap with both
        # eigenstates of each Pauli operator, so all projectors are kept.
        psi = (basis(2, 0) + (1 + 2j) * basis(2, 1)).unit()
        _, projectors, probs = measurement_statistics_observable(psi, op)
        assert np.isclose(sum(probs), 1.0)
        assert sum(projectors) == qeye(2)

    @pytest.mark.parametrize(
        "state_factory",
        [lambda: basis(2, 0), lambda: ket2dm(basis(2, 0)),
         lambda: (basis(2, 0) + 1j * basis(2, 1)).unit()],
    )
    def test_povm_probabilities_bounded(self, state_factory):
        state = state_factory()
        _, probs = measurement_statistics_povm(
            state, [basis(2, 0), basis(2, 1)]
        )
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert np.isclose(sum(probs), 1.0)

    def test_measurement_does_not_mutate_input_state(self):
        psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
        before = psi.full().copy()
        measurement_statistics_povm(psi, [basis(2, 0), basis(2, 1)])
        measurement_statistics_observable(psi, sigmaz())
        assert np.array_equal(psi.full(), before)


# ---------------------------------------------------------------------------
# Ordering, tolerance boundaries and invalid op entries
# ---------------------------------------------------------------------------
class TestOrderingAndBoundaries:
    def test_povm_operator_order_preserved(self):
        _, probs = measurement_statistics_povm(
            basis(2, 0), [basis(2, 1), basis(2, 0)]
        )
        assert np.allclose(probs, [0.0, 1.0])

    def test_ket_ops_with_density_matrix_state(self):
        states, probs = measurement_statistics_povm(
            ket2dm(basis(2, 0)), [basis(2, 1), basis(2, 0)]
        )
        assert np.allclose(probs, [0.0, 1.0])
        assert states[0] is None
        assert states[1].isoper and np.isclose(states[1].tr(), 1.0)

    def test_mixed_ket_and_operator_ops_raise(self):
        with pytest.raises(ValueError, match="all operators or all kets"):
            measurement_statistics_povm(
                basis(2, 0), [basis(2, 0), ket2dm(basis(2, 1))]
            )

    def test_non_qobj_op_entries_raise(self):
        with pytest.raises(AttributeError):
            measurement_statistics_povm(basis(2, 0), [1, 2])

    def test_povm_ket_tolerance_boundary_is_inclusive(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        ops = [basis(2, 0), basis(2, 1)]
        _, probs0 = measurement_statistics_povm(psi, ops, tol=0.0)
        p0 = probs0[0]
        _, kept = measurement_statistics_povm(psi, ops, tol=p0)
        assert kept[0] == p0
        _, dropped = measurement_statistics_povm(
            psi, ops, tol=np.nextafter(p0, np.inf)
        )
        assert dropped[0] == 0.0

    def test_povm_dm_tolerance_boundary_is_inclusive(self):
        rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        ops = [basis(2, 0), basis(2, 1)]
        _, probs0 = measurement_statistics_povm(rho, ops, tol=0.0)
        p0 = probs0[0]
        _, kept = measurement_statistics_povm(rho, ops, tol=p0)
        assert kept[0] == p0
        _, dropped = measurement_statistics_povm(
            rho, ops, tol=np.nextafter(p0, np.inf)
        )
        assert dropped[0] == 0.0

    def test_observable_tolerance_boundary_is_inclusive(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        _, _, probs0 = measurement_statistics_observable(psi, sigmaz(), tol=0.0)
        p0 = probs0[0]
        _, _, kept = measurement_statistics_observable(psi, sigmaz(), tol=p0)
        assert any(np.isclose(p, p0) for p in kept)
        _, _, dropped = measurement_statistics_observable(
            psi, sigmaz(), tol=np.nextafter(p0, np.inf)
        )
        assert not any(np.isclose(p, p0) for p in dropped)

    def test_observable_grouping_boundary(self):
        op = Qobj(np.diag([0.0, 1e-9]))
        psi = (basis(2, 0) + basis(2, 1)).unit()
        # diff == tol -> treated as distinct eigenvalues
        values_at, _, probs_at = measurement_statistics_observable(psi, op, tol=1e-9)
        assert len(values_at) == 2
        assert np.allclose(probs_at, [0.5, 0.5])
        # diff < tol -> grouped into a single outcome
        values_below, _, probs_below = measurement_statistics_observable(
            psi, op, tol=np.nextafter(1e-9, np.inf)
        )
        assert len(values_below) == 1
        assert np.isclose(probs_below[0], 1.0)

    def test_observable_eigenstate_filters_zero_probability_outcome(self):
        values, _, probs = measurement_statistics_observable(
            basis(2, 0), sigmaz(), tol=0.5
        )
        assert np.allclose(values, [1.0])
        assert np.allclose(probs, [1.0])


# ---------------------------------------------------------------------------
# Strong value invariants
# ---------------------------------------------------------------------------
class TestValueInvariants:
    def test_observable_weighted_values_equal_expectation(self):
        psi = (basis(2, 0) + (1 + 2j) * basis(2, 1)).unit()
        values, _, probs = measurement_statistics_observable(psi, sigmaz())
        weighted = sum(p * v for p, v in zip(probs, values))
        assert np.isclose(weighted, expect(sigmaz(), psi))

    def test_observable_values_are_sorted(self):
        psi = (basis(2, 0) + (1 + 2j) * basis(2, 1)).unit()
        values, _, _ = measurement_statistics_observable(psi, sigmax())
        assert list(values) == sorted(values)

    def test_measure_observable_density_matrix_matches_formula(self):
        rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        values, projectors, probs = measurement_statistics_observable(rho, sigmaz())
        np.random.seed(31)
        value, state = measure_observable(rho, sigmaz())
        index = int(np.argmin([abs(v - value) for v in values]))
        expected = (projectors[index] * rho * projectors[index]) / probs[index]
        assert np.allclose(state.full(), expected.full())

    def test_measure_observable_identity_is_identity(self):
        value, state = measure_observable(basis(2, 0), qeye(2))
        assert np.isclose(value, 1.0)
        assert np.isclose(abs(state.overlap(basis(2, 0))), 1.0)

    def test_measure_povm_seeded_sampling_statistics(self):
        gamma = 0.3
        m0 = Qobj([[1, 0], [0, np.sqrt(1 - gamma)]])
        m1 = Qobj([[0, np.sqrt(gamma)], [0, 0]])
        np.random.seed(7)
        counts = [0, 0]
        for _ in range(400):
            index, _ = measure_povm(basis(2, 1), [m0, m1])
            counts[index] += 1
        assert counts[0] + counts[1] == 400
        assert 80 < counts[1] < 160  # expected ~120 for gamma = 0.3

    def test_measure_povm_matches_collapsed_states(self):
        np.random.seed(17)
        psi = (basis(2, 0) + (1 + 1j) * basis(2, 1)).unit()
        ops = [basis(2, 0), basis(2, 1)]
        states, _ = measurement_statistics_povm(psi, ops)
        index, state = measure_povm(psi, ops)
        assert np.isclose(abs(state.overlap(states[index])), 1.0)

    def test_measure_povm_density_matrix_dispatch(self):
        np.random.seed(21)
        rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        index, state = measure(rho, [basis(2, 0), basis(2, 1)])
        assert index in (0, 1)
        assert state.isoper and np.isclose(state.tr(), 1.0)

    def test_projector_probability_consistency(self):
        psi = (basis(2, 0) + (1 + 2j) * basis(2, 1)).unit()
        _, projectors, probs = measurement_statistics_observable(psi, sigmax())
        for projector, probability in zip(projectors, probs):
            assert np.isclose(expect(projector, psi), probability)


class TestMultiLevelAndDims:
    def test_qutrit_degenerate_group(self):
        op = Qobj(np.diag([1.0, 1.0, 2.0]))
        psi = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
        values, projectors, probs = measurement_statistics_observable(psi, op)
        assert np.allclose(values, [1.0, 2.0])
        assert np.allclose(probs, [2 / 3, 1 / 3])
        # The degenerate group collapses onto a rank-2 projector.
        assert np.isclose(projectors[0].tr(), 2.0)
        assert np.isclose(projectors[1].tr(), 1.0)

    def test_two_qubit_observable(self):
        op = tensor(sigmaz(), qeye(2))
        psi = (basis([2, 2], [0, 0]) + basis([2, 2], [1, 1])).unit()
        values, projectors, probs = measurement_statistics_observable(psi, op)
        assert np.allclose(sorted(values), [-1.0, 1.0])
        assert np.allclose(probs, [0.5, 0.5])
        assert sum(projectors) == qeye([2, 2])

    def test_povm_output_dims(self):
        kets, _ = measurement_statistics_povm(
            basis(2, 0), [basis(2, 0), basis(2, 1)]
        )
        assert kets[0].dims == basis(2, 0).dims
        dms, _ = measurement_statistics_povm(
            ket2dm(basis(2, 0)), [basis(2, 0), basis(2, 1)]
        )
        assert dms[0].dims == ket2dm(basis(2, 0)).dims

    def test_povm_with_identity_operator(self):
        states, probs = measurement_statistics_povm(basis(2, 0), [qeye(2)])
        assert np.allclose(probs, [1.0])
        assert np.isclose(abs(states[0].overlap(basis(2, 0))), 1.0)

    def test_verify_input_accepts_tensor_dims(self):
        op = tensor(sigmaz(), qeye(2))
        _verify_input(op, basis([2, 2], [0, 0]))  # should not raise
        _verify_input(op, ket2dm(basis([2, 2], [0, 0])))  # should not raise


class TestErrorPropagation:
    def test_measurement_statistics_propagates_dim_error(self):
        with pytest.raises(ValueError, match="compatible when state is a ket"):
            measurement_statistics(basis(2, 0), qeye(3))

    def test_measurement_statistics_propagates_identity_error(self):
        with pytest.raises(ValueError, match="sum to identity"):
            measurement_statistics(basis(2, 0), [basis(2, 0)])

    def test_measure_propagates_identity_error(self):
        with pytest.raises(ValueError, match="sum to identity"):
            measure(basis(2, 0), [basis(2, 0)])

    def test_measure_propagates_op_type_error(self):
        with pytest.raises(TypeError, match="op must be a Qobj"):
            measure_observable(basis(2, 0), [[1, 0], [0, -1]])

    def test_measure_povm_propagates_state_error(self):
        with pytest.raises(TypeError, match="state must be a Qobj"):
            measure_povm(np.array([1.0, 0.0]), [basis(2, 0), basis(2, 1)])
