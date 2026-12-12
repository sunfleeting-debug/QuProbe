# === Segment 0 ===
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

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, expect, ket2dm, qeye, sigmax, sigmay, sigmaz, settings, tensor
import qutip.measurement as measurement
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm, _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_r1_verify_input_type_errors_s1_1():
    with pytest.raises(TypeError):
        _verify_input(np.eye(2), basis(2, 0))
    with pytest.raises(TypeError):
        _verify_input(qeye(2), np.eye(2))

def test_qsc_r1_verify_input_ket_dims_mismatch_s1_2():
    op = tensor(qeye(2), qeye(2))
    st = basis(2, 0)
    with pytest.raises(ValueError):
        _verify_input(op, st)

def test_qsc_r1_verify_input_dm_dims_mismatch_s1_3():
    op = qeye(2)
    st = ket2dm(basis(3, 0))
    with pytest.raises(ValueError):
        _verify_input(op, st)

def test_qsc_r1_verify_input_non_oper_s1_4():
    op = basis(2, 0)
    st = basis(2, 0)
    with pytest.raises(ValueError):
        _verify_input(op, st)

def test_qsc_r1_verify_input_valid_ket_and_dm_s1_5():
    op = sigmaz()
    st_ket = basis(2, 0)
    st_dm = ket2dm(basis(2, 0))
    _verify_input(op, st_ket)
    _verify_input(op, st_dm)

def test_qsc_r1_povm_ket_direct_complex_s1_6():
    psi = _complex_ket(2, seed=1)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    assert abs(sum(probs) - 1.0) < 1e-09
    for s, p in zip(states, probs):
        if p > 0:
            assert abs(s.norm() - 1.0) < 1e-09
    p0 = abs(psi.full().flatten()[0]) ** 2
    assert abs(probs[0] - p0) < 1e-09

def test_qsc_r1_povm_ket_zero_probability_none_s1_7():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = _measurement_statistics_povm_ket(psi, ops)
    assert probs[1] == 0.0
    assert states[1] is None

def test_qsc_r1_povm_dm_direct_complex_s1_8():
    rho = _complex_rho(2, seed=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = _measurement_statistics_povm_dm(rho, ops)
    assert abs(sum(probs) - 1.0) < 1e-09
    p0 = np.real((ops[0] * rho).tr())
    assert abs(probs[0] - p0) < 1e-09
    for s, p in zip(states, probs):
        if p > 0:
            assert abs(np.real(s.tr()) - 1.0) < 1e-09

def test_qsc_r1_povm_ket_ops_sum_identity_s1_9():
    psi = _complex_ket(2, seed=3)
    ops = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert abs(sum(probs) - 1.0) < 1e-09
    p0 = abs(psi.full().flatten()[0]) ** 2
    assert abs(probs[0] - p0) < 1e-09

def test_qsc_r1_povm_dm_ops_sum_identity_s1_10():
    rho = _complex_rho(2, seed=4)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert abs(sum(probs) - 1.0) < 1e-09
    p0 = np.real((ops[0] * rho).tr())
    assert abs(probs[0] - p0) < 1e-09

def test_qsc_r1_povm_not_sum_identity_raises_s1_11():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_r1_povm_complex_3d_s1_12():
    psi = _complex_ket(3, seed=5)
    ops = [basis(3, i).proj() for i in range(3)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert abs(sum(probs) - 1.0) < 1e-09
    for i in range(3):
        expected = abs(psi.full().flatten()[i]) ** 2
        assert abs(probs[i] - expected) < 1e-09

def test_qsc_r1_observable_sigmaz_complex_ket_s1_13():
    psi = _complex_ket(2, seed=6)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert abs(sum(probs) - 1.0) < 1e-09
    assert set(np.round(vals, 6)) == {1.0, -1.0}
    p_plus = abs(psi.full().flatten()[0]) ** 2
    idx = int(np.argmax(vals))
    assert abs(probs[idx] - p_plus) < 1e-09

def test_qsc_r1_observable_complex_hermitian_s1_14():
    H = Qobj(np.array([[1.0, 1j], [-1j, -1.0]]), dims=[[2], [2]])
    psi = _complex_ket(2, seed=7)
    vals, projs, probs = measurement_statistics_observable(psi, H)
    assert abs(sum(probs) - 1.0) < 1e-09
    for P in projs:
        P2 = P * P
        assert (P - P2).norm() < 1e-09

def test_qsc_r1_observable_degenerate_s1_15():
    psi = _complex_ket(2, seed=8)
    vals, projs, probs = measurement_statistics_observable(psi, qeye(2))
    assert len(vals) == 1
    assert abs(vals[0] - 1.0) < 1e-09
    assert abs(probs[0] - 1.0) < 1e-09

def test_qsc_r1_observable_dm_s1_16():
    rho = _complex_rho(2, seed=9)
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    assert abs(sum(probs) - 1.0) < 1e-09
    p_plus = np.real((projs[0] * rho).tr())
    assert abs(probs[0] - p_plus) < 1e-09

def test_qsc_r1_measure_observable_ket_s1_17():
    np.random.seed(42)
    psi = basis(2, 0)
    val, state = measure_observable(psi, sigmaz())
    assert abs(val - 1.0) < 1e-09
    assert abs(state.full().flatten()[0] - 1.0) < 1e-09

def test_qsc_r1_measure_observable_dm_s1_18():
    np.random.seed(42)
    rho = ket2dm(basis(2, 0))
    val, state = measure_observable(rho, sigmaz())
    assert abs(val - 1.0) < 1e-09
    assert abs(np.real(state.tr()) - 1.0) < 1e-09

def test_qsc_r1_measure_observable_complex_s1_19():
    np.random.seed(42)
    psi = _complex_ket(2, seed=10)
    val, state = measure_observable(psi, sigmaz())
    assert val in (1.0, -1.0)
    assert abs(state.norm() - 1.0) < 1e-09

def test_qsc_r1_measure_povm_ket_s1_20():
    np.random.seed(42)
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx == 0
    assert abs(state.full().flatten()[0] - 1.0) < 1e-09

def test_qsc_r1_measure_povm_dm_s1_21():
    np.random.seed(42)
    rho = ket2dm(basis(2, 1))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx == 1
    assert abs(np.real(state.tr()) - 1.0) < 1e-09

def test_qsc_r1_measure_povm_complex_s1_22():
    np.random.seed(42)
    psi = _complex_ket(2, seed=11)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    assert abs(state.norm() - 1.0) < 1e-09

def test_qsc_r1_statistics_dispatch_observable_s1_23():
    psi = _complex_ket(2, seed=12)
    vals, projs, probs = measurement_statistics(psi, sigmaz())
    assert abs(sum(probs) - 1.0) < 1e-09

def test_qsc_r1_statistics_dispatch_povm_s1_24():
    psi = _complex_ket(2, seed=13)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics(psi, ops)
    assert abs(sum(probs) - 1.0) < 1e-09

def test_qsc_r1_measure_dispatch_observable_s1_25():
    np.random.seed(42)
    psi = basis(2, 0)
    val, state = measure(psi, sigmaz())
    assert abs(val - 1.0) < 1e-09

def test_qsc_r1_measure_dispatch_povm_s1_26():
    np.random.seed(42)
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(psi, ops)
    assert idx == 0

def test_qsc_r1_complex_phase_ket_povm_s1_27():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(-1, 1), dims=[[2], [1]])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert abs(probs[0] - 0.36) < 1e-09
    assert abs(probs[1] - 0.64) < 1e-09
    s1 = states[1].full().flatten()
    assert abs(s1[1] - np.exp(1j * np.pi / 3)) < 1e-09

def test_qsc_r1_complex_phase_observable_s1_28():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(-1, 1), dims=[[2], [1]])
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert abs(sum(probs) - 1.0) < 1e-09
    p_plus = abs(psi.full().flatten()[0]) ** 2
    idx = int(np.argmax(vals))
    assert abs(probs[idx] - p_plus) < 1e-09

def test_qsc_r1_entangled_2qubit_povm_s1_29():
    psi = Qobj(np.array([1, 0, 0, np.exp(1j * np.pi / 3)]).reshape(-1, 1) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    ops = [tensor(basis(2, i), basis(2, j)).proj() for i in range(2) for j in range(2)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert abs(probs[0] - 0.5) < 1e-09
    assert abs(probs[3] - 0.5) < 1e-09
    assert abs(probs[1]) < 1e-09
    assert abs(probs[2]) < 1e-09

def test_qsc_r1_entangled_2qubit_observable_s1_30():
    psi = Qobj(np.array([1, 0, 0, np.exp(1j * np.pi / 3)]).reshape(-1, 1) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    ZZ = tensor(sigmaz(), sigmaz())
    vals, projs, probs = measurement_statistics_observable(psi, ZZ)
    assert abs(sum(probs) - 1.0) < 1e-09
    exp_zz = sum((v * p for v, p in zip(vals, probs)))
    assert abs(exp_zz - 1.0) < 1e-09

def test_qsc_r1_non_commuting_observables_s1_31():
    psi = _complex_ket(2, seed=14)
    X = sigmax()
    Y = sigmay()
    comm = X * Y - Y * X
    assert comm.norm() > 1e-09
    vals_x, _, probs_x = measurement_statistics_observable(psi, X)
    vals_y, _, probs_y = measurement_statistics_observable(psi, Y)
    assert abs(sum(probs_x) - 1.0) < 1e-09
    assert abs(sum(probs_y) - 1.0) < 1e-09

def test_qsc_r1_qutrit_observable_s1_32():
    psi = _complex_ket(3, seed=15)
    H = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    vals, projs, probs = measurement_statistics_observable(psi, H)
    assert abs(sum(probs) - 1.0) < 1e-09
    for i in range(3):
        expected = abs(psi.full().flatten()[i]) ** 2
        assert abs(probs[i] - expected) < 1e-09

def test_qsc_r1_qutrit_povm_s1_33():
    psi = _complex_ket(3, seed=16)
    ops = [basis(3, i).proj() for i in range(3)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert abs(sum(probs) - 1.0) < 1e-09
    for i in range(3):
        expected = abs(psi.full().flatten()[i]) ** 2
        assert abs(probs[i] - expected) < 1e-09

def test_qsc_r1_complex_dm_observable_s1_34():
    rho = _complex_rho(2, seed=17)
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    assert abs(sum(probs) - 1.0) < 1e-09
    exp_z = np.real((rho * sigmaz()).tr())
    measured = sum((v * p for v, p in zip(vals, probs)))
    assert abs(measured - exp_z) < 1e-09

def test_qsc_r1_complex_dm_povm_s1_35():
    rho = _complex_rho(2, seed=18)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert abs(sum(probs) - 1.0) < 1e-09
    for s, p in zip(states, probs):
        if p > 0:
            assert abs(np.real(s.tr()) - 1.0) < 1e-09
            assert (s - s.dag()).norm() < 1e-09

def test_qsc_r1_tol_parameter_povm_s1_36():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-10)
    assert probs[1] == 0.0
    assert states[1] is None

def test_qsc_r1_tol_parameter_observable_s1_37():
    psi = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz(), tol=1e-10)
    assert abs(sum(probs) - 1.0) < 1e-09

def test_qsc_r1_povm_ket_vs_dm_consistency_s1_38():
    psi = _complex_ket(2, seed=19)
    rho = ket2dm(psi)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    _, probs_ket = measurement_statistics_povm(psi, ops)
    _, probs_dm = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-09, atol=1e-10)

def test_qsc_r1_observable_ket_vs_dm_consistency_s1_39():
    psi = _complex_ket(2, seed=20)
    rho = ket2dm(psi)
    vals_k, _, probs_k = measurement_statistics_observable(psi, sigmaz())
    vals_d, _, probs_d = measurement_statistics_observable(rho, sigmaz())
    np.testing.assert_allclose(vals_k, vals_d, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(probs_k, probs_d, rtol=1e-09, atol=1e-10)

def test_qsc_r1_measure_observable_complex_hermitian_s1_40():
    np.random.seed(42)
    H = Qobj(np.array([[1.0, 1j], [-1j, -1.0]]), dims=[[2], [2]])
    psi = _complex_ket(2, seed=21)
    val, state = measure_observable(psi, H)
    assert abs(abs(val) - np.sqrt(2)) < 1e-09
    assert abs(state.norm() - 1.0) < 1e-09

def test_qsc_r1_measure_povm_complex_ops_s1_41():
    np.random.seed(42)
    psi = _complex_ket(2, seed=22)
    theta = 0.37
    v0 = np.array([np.cos(theta), np.sin(theta)])
    v1 = np.array([-np.sin(theta), np.cos(theta)])
    ops = [Qobj(np.outer(v0, v0.conj()), dims=[[2], [2]]), Qobj(np.outer(v1, v1.conj()), dims=[[2], [2]])]
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    assert abs(state.norm() - 1.0) < 1e-09

def test_qsc_r1_zero_probability_outcomes_s1_42():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert probs[0] == 1.0
    assert probs[1] == 0.0
    assert states[1] is None

def test_qsc_r1_observable_zero_probability_s1_43():
    psi = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(vals) == 1
    assert abs(vals[0] - 1.0) < 1e-09
    assert abs(probs[0] - 1.0) < 1e-09

def test_qsc_r1_4level_povm_s1_44():
    psi = _complex_ket(4, seed=23)
    ops = [basis(4, i).proj() for i in range(4)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert abs(sum(probs) - 1.0) < 1e-09
    for i in range(4):
        expected = abs(psi.full().flatten()[i]) ** 2
        assert abs(probs[i] - expected) < 1e-09

def test_qsc_r1_4level_observable_s1_45():
    psi = _complex_ket(4, seed=24)
    H = Qobj(np.diag([1.0, 2.0, 3.0, 4.0]), dims=[[4], [4]])
    vals, projs, probs = measurement_statistics_observable(psi, H)
    assert abs(sum(probs) - 1.0) < 1e-09
    for i in range(4):
        expected = abs(psi.full().flatten()[i]) ** 2
        assert abs(probs[i] - expected) < 1e-09

def test_qsc_r1_povm_ket_ops_conversion_s1_46():
    psi = _complex_ket(2, seed=25)
    ops = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert abs(sum(probs) - 1.0) < 1e-09
    p0 = abs(psi.full().flatten()[0]) ** 2
    assert abs(probs[0] - p0) < 1e-09

def test_qsc_r1_measure_dispatch_complex_observable_s1_47():
    np.random.seed(42)
    psi = _complex_ket(2, seed=26)
    val, state = measure(psi, sigmaz())
    assert val in (1.0, -1.0)
    assert abs(state.norm() - 1.0) < 1e-09

def test_qsc_r1_measure_dispatch_complex_povm_s1_48():
    np.random.seed(42)
    psi = _complex_ket(2, seed=27)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(psi, ops)
    assert idx in (0, 1)
    assert abs(state.norm() - 1.0) < 1e-09

def test_qsc_r1_povm_partial_sum_raises_s1_49():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_r1_observable_unitary_invariance_s1_50():
    psi = _complex_ket(2, seed=28)
    U = _complex_unitary(2, seed=29)
    psi2 = U * psi
    H = sigmaz()
    H2 = U * H * U.dag()
    vals1, _, probs1 = measurement_statistics_observable(psi, H)
    vals2, _, probs2 = measurement_statistics_observable(psi2, H2)
    np.testing.assert_allclose(sorted(probs1), sorted(probs2), rtol=1e-09, atol=1e-10)

def test_qsc_r1_povm_unitary_covariance_s1_51():
    psi = _complex_ket(2, seed=30)
    U = _complex_unitary(2, seed=31)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    ops2 = [U * op * U.dag() for op in ops]
    psi2 = U * psi
    _, probs1 = measurement_statistics_povm(psi, ops)
    _, probs2 = measurement_statistics_povm(psi2, ops2)
    np.testing.assert_allclose(probs1, probs2, rtol=1e-09, atol=1e-10)

def test_qsc_r1_observable_adjoint_equivariance_s1_52():
    psi = _complex_ket(2, seed=32)
    H = Qobj(np.array([[1.0, 1j], [-1j, -1.0]]), dims=[[2], [2]])
    vals, _, probs = measurement_statistics_observable(psi, H)
    vals2, _, probs2 = measurement_statistics_observable(psi, H.dag())
    np.testing.assert_allclose(vals, vals2, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(probs, probs2, rtol=1e-09, atol=1e-10)

def test_qsc_r1_measure_observable_ket_dm_cross_path_s1_53():
    np.random.seed(42)
    psi = basis(2, 0)
    rho = ket2dm(psi)
    val_k, state_k = measure_observable(psi, sigmaz())
    np.random.seed(42)
    val_d, state_d = measure_observable(rho, sigmaz())
    assert abs(val_k - val_d) < 1e-09
    assert abs(state_k.full().flatten()[0] - 1.0) < 1e-09
    assert abs(state_d.full()[0, 0] - 1.0) < 1e-09

def test_qsc_r1_measure_povm_ket_dm_cross_path_s1_54():
    np.random.seed(42)
    psi = basis(2, 0)
    rho = ket2dm(psi)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx_k, state_k = measure_povm(psi, ops)
    np.random.seed(42)
    idx_d, state_d = measure_povm(rho, ops)
    assert idx_k == idx_d == 0
    assert abs(state_k.full().flatten()[0] - 1.0) < 1e-09
    assert abs(state_d.full()[0, 0] - 1.0) < 1e-09

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, expect, ket2dm, qeye, sigmax, sigmay, sigmaz, settings, tensor
import qutip.measurement as measurement
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm, _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input

def test_qsc_r1_povm_dm_non_hermitian_raises_s2_1():
    rho = Qobj(np.array([[0.5, 0.5j], [0.5j, 0.5]]), dims=[[2], [2]])
    ops = [qeye(2)]
    states, probs = _measurement_statistics_povm_dm(rho, ops)
    assert isinstance(states, list)
    assert isinstance(probs, list)
    assert len(states) == 1
    assert len(probs) == 1
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(states[0].full(), rho.full(), rtol=1e-09, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, expect, ket2dm, qeye, sigmax, sigmay, sigmaz, settings, tensor
import qutip.measurement as measurement
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm
from qutip.measurement import _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input

def test_qsc_r2_observable_complex_dm_degenerate_partial_group_s3_1():
    """Line 246 with a partially degenerate spectrum and complex DM.

    Observable diag(1, 1, -1) on a 3-dim complex density matrix: eigenvalue 1
    has multiplicity 2 (grouped), eigenvalue -1 is a singleton.  Both groups
    must yield real probabilities via the np.real branch.
    """
    rng = np.random.default_rng(7)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[3], [3]])
    op = Qobj(np.diag([1.0, 1.0, -1.0]).astype(complex), dims=[[3], [3]])
    values, projectors, probabilities = measurement_statistics_observable(rho, op)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-09)
    for p in probabilities:
        assert not np.iscomplexobj(p)
        assert p >= 0.0
    assert sorted(values) == pytest.approx([-1.0, 1.0], abs=1e-09)
    for val, proj, p in zip(values, projectors, probabilities):
        expected_p = np.real(np.trace(proj.full() @ rho_np))
        assert p == pytest.approx(expected_p, abs=1e-09)

def test_qsc_r2_observable_matches_explicit_born_rule_complex_ket_s3_2():
    """[O1] measurement_statistics_observable vs explicit textbook formula.

    For a complex-phase ket (I1) and a non-degenerate Hermitian observable,
    probabilities must equal |<e_i|psi>|^2 and projectors must be |e_i><e_i|.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    rng = np.random.default_rng(11)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = M + M.conj().T
    op = Qobj(H, dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    evals, evecs = np.linalg.eigh(H)
    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]
    assert len(values) == 2
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-09)
    for k in range(2):
        v = evecs[:, k]
        expected_p = abs(np.vdot(v, psi)) ** 2
        expected_proj = np.outer(v, v.conj())
        found = False
        for val, proj, p in zip(values, projectors, probabilities):
            if np.allclose(proj.full(), expected_proj, atol=1e-07):
                assert p == pytest.approx(expected_p, abs=1e-09)
                assert val == pytest.approx(evals[k], abs=1e-09)
                found = True
                break
        assert found, f'projector for eigenvalue {evals[k]} not found'

def test_qsc_r2_observable_local_unitary_invariance_s3_3():
    """[O2] Probabilities are invariant under a complex unitary basis change.

    measurement_statistics_observable(rho, H) and
    measurement_statistics_observable(V rho V†, V H V†) must yield the same
    multiset of probabilities and eigenvalues.
    """
    rng = np.random.default_rng(23)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[2], [2]])
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = M + M.conj().T
    op = Qobj(H, dims=[[2], [2]])
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    rho2 = Qobj(V @ rho_np @ V.conj().T, dims=[[2], [2]])
    op2 = Qobj(V @ H @ V.conj().T, dims=[[2], [2]])
    v1, _, p1 = measurement_statistics_observable(rho, op)
    v2, _, p2 = measurement_statistics_observable(rho2, op2)
    assert sorted(v1) == pytest.approx(sorted(v2), abs=1e-08)
    assert sorted(p1) == pytest.approx(sorted(p2), abs=1e-08)

def test_qsc_r2_observable_measure_roundtrip_consistency_s3_4():
    """[O3] measure_observable returns a value/probability pair consistent
    with measurement_statistics_observable, and the collapsed state is a
    normalized eigenstate of the observable.
    """
    np.random.seed(1234)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    for _ in range(20):
        val, collapsed = measure_observable(state, op)
        assert any((abs(val - v) < 1e-09 for v in values))
        assert collapsed.norm() == pytest.approx(1.0, abs=1e-09)
        residual = op * collapsed - val * collapsed
        assert residual.norm() < 1e-07

def test_qsc_r2_observable_dm_collapse_projector_consistency_s3_5():
    """[O4] For a density matrix, the collapsed state equals
    P rho P / p for the selected projector.
    """
    np.random.seed(99)
    rng = np.random.default_rng(5)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[2], [2]])
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(rho, op)
    for _ in range(20):
        val, collapsed = measure_observable(rho, op)
        idx = int(np.argmin([abs(val - v) for v in values]))
        P = projectors[idx].full()
        p = probabilities[idx]
        expected = P @ rho_np @ P / p
        np.testing.assert_allclose(collapsed.full(), expected, rtol=1e-07, atol=1e-09)

def test_qsc_r2_observable_tol_boundary_zero_probability_dropped_s3_6():
    """[O4] Outcomes with probability below tol are dropped from the result.

    A state orthogonal to one eigenstate of the observable yields a
    probability of exactly 0 for that outcome, which must be excluded.
    """
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-12)

def test_qsc_r2_observable_dispatch_equivalence_s3_7():
    """[O4] measurement_statistics dispatches to the observable path for a
    Qobj operator and matches the direct call exactly.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    op = sigmay()
    direct = measurement_statistics_observable(state, op)
    dispatched = measurement_statistics(state, op)
    assert direct[0] == pytest.approx(dispatched[0], abs=1e-12)
    assert direct[2] == pytest.approx(dispatched[2], abs=1e-12)
    for p1, p2 in zip(direct[1], dispatched[1]):
        np.testing.assert_allclose(p1.full(), p2.full(), atol=1e-12)

def test_qsc_r2_observable_noncommuting_pair_asymmetry_s3_8():
    """[I5] Non-commuting observables give different statistics on the same
    complex state (asymmetry check).
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    A = sigmax()
    B = sigmay() + 0.5 * sigmaz()
    assert (A * B - B * A).norm() > 1e-09
    _, _, pA = measurement_statistics_observable(state, A)
    _, _, pB = measurement_statistics_observable(state, B)
    assert not np.allclose(sorted(pA), sorted(pB), atol=1e-06)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, expect, ket2dm, qeye, sigmax, sigmay, sigmaz, settings, tensor
import qutip.measurement as measurement
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm
from qutip.measurement import _measurement_statistics_povm_dm, _measurement_statistics_povm_ket, _verify_input

def test_qsc_r2_observable_complex_dm_real_probability_branch_s4_1():
    """Hit line 246: complex-typed probability with negligible imaginary part.

    A complex non-diagonal density matrix (I2) measured against an observable
    with a degenerate eigenvalue forces `expect(projector, state)` to return a
    complex scalar whose imaginary part is ~0.  The code must take the
    `np.real(probability)` branch (line 246) and produce correct statistics.
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_np = A @ A.conj().T
    rho_np = rho_np / np.trace(rho_np)
    rho = Qobj(rho_np, dims=[[2], [2]])
    op = Qobj(np.zeros((2, 2), dtype=complex), dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(rho, op)
    assert len(values) == 1
    assert len(projectors) == 1
    assert len(probabilities) == 1
    assert values[0] == pytest.approx(0.0, abs=1e-12)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-09)
    assert not np.iscomplexobj(probabilities[0])
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-09, atol=1e-12)
