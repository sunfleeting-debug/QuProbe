"""Unit tests for qutip.measurement."""

import numpy as np
import pytest

from qutip import (
    Qobj,
    basis,
    expect,
    ket2dm,
    qeye,
    qeye_like,
    sigmax,
    sigmay,
    sigmaz,
    settings,
    tensor,
)
from qutip.measurement import (
    measure,
    measure_observable,
    measure_povm,
    measurement_statistics,
    measurement_statistics_observable,
    measurement_statistics_povm,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _fixed_seed():
    """Make the stochastic measurement helpers deterministic."""
    state = np.random.get_state()
    np.random.seed(1234)
    yield
    np.random.set_state(state)


@pytest.fixture
def z_projectors():
    return [basis(2, 0).proj(), basis(2, 1).proj()]


@pytest.fixture
def z_kets():
    return [basis(2, 0), basis(2, 1)]


def _assert_states_close(a, b, atol=1e-10):
    assert (a - b).norm() < atol


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

def test_public_names_exported():
    import qutip.measurement as m

    expected = {
        "measurement_statistics_povm",
        "measurement_statistics_observable",
        "measure_observable",
        "measure_povm",
        "measurement_statistics",
        "measure",
    }
    assert set(m.__all__) == expected
    for name in expected:
        assert hasattr(m, name)
        assert callable(getattr(m, name))


# ---------------------------------------------------------------------------
# measurement_statistics_povm
# ---------------------------------------------------------------------------

class TestMeasurementStatisticsPovm:
    def test_ket_with_projectors_deterministic(self, z_projectors):
        states, probs = measurement_statistics_povm(basis(2, 0), z_projectors)
        assert len(states) == 2
        assert len(probs) == 2
        assert probs[0] == pytest.approx(1.0)
        assert probs[1] == 0.0
        assert states[0] is not None
        assert states[1] is None
        _assert_states_close(states[0], basis(2, 0))
        assert states[0].isket

    def test_ket_with_kets_is_equivalent_to_projectors(self, z_projectors, z_kets):
        s1, p1 = measurement_statistics_povm(basis(2, 0), z_projectors)
        s2, p2 = measurement_statistics_povm(basis(2, 0), z_kets)
        assert p1 == pytest.approx(p2)
        for a, b in zip(s1, s2):
            if a is None:
                assert b is None
            else:
                _assert_states_close(a, b)

    def test_ket_superposition_equal_probabilities(self, z_projectors):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        states, probs = measurement_statistics_povm(psi, z_projectors)
        assert probs == pytest.approx([0.5, 0.5])
        assert states[0] is not None and states[1] is not None
        _assert_states_close(states[0], basis(2, 0))
        _assert_states_close(states[1], basis(2, 1))
        # probabilities sum to one
        assert sum(probs) == pytest.approx(1.0)

    def test_ket_collapsed_states_are_normalized(self, z_projectors):
        psi = (basis(2, 0) + 2 * basis(2, 1)).unit()
        states, probs = measurement_statistics_povm(psi, z_projectors)
        assert sum(probs) == pytest.approx(1.0)
        for st, p in zip(states, probs):
            if p > 0:
                assert st.norm() == pytest.approx(1.0)

    def test_density_matrix_with_projectors(self, z_projectors):
        dm = ket2dm((basis(2, 0) + basis(2, 1)).unit())
        states, probs = measurement_statistics_povm(dm, z_projectors)
        assert probs == pytest.approx([0.5, 0.5])
        assert states[0].isoper
        assert states[0].tr() == pytest.approx(1.0)
        assert states[1].tr() == pytest.approx(1.0)
        _assert_states_close(states[0], ket2dm(basis(2, 0)))
        _assert_states_close(states[1], ket2dm(basis(2, 1)))

    def test_density_matrix_with_kets(self, z_kets):
        dm = ket2dm(basis(2, 1))
        states, probs = measurement_statistics_povm(dm, z_kets)
        assert probs == pytest.approx([0.0, 1.0])
        assert states[0] is None
        _assert_states_close(states[1], ket2dm(basis(2, 1)))

    def test_density_matrix_mixed_state(self, z_projectors):
        dm = 0.25 * ket2dm(basis(2, 0)) + 0.75 * ket2dm(basis(2, 1))
        states, probs = measurement_statistics_povm(dm, z_projectors)
        assert probs == pytest.approx([0.25, 0.75])
        assert sum(probs) == pytest.approx(1.0)

    def test_amplitude_damping_kraus_povm(self):
        p = 0.3
        k0 = Qobj([[1.0, 0.0], [0.0, np.sqrt(1 - p)]])
        k1 = Qobj([[0.0, np.sqrt(p)], [0.0, 0.0]])
        # Kraus operators form a valid POVM
        assert (k0.dag() * k0 + k1.dag() * k1) == qeye(2)

        states, probs = measurement_statistics_povm(basis(2, 1), [k0, k1])
        assert probs == pytest.approx([1 - p, p])
        assert sum(probs) == pytest.approx(1.0)
        assert states[0].norm() == pytest.approx(1.0)
        assert states[1].norm() == pytest.approx(1.0)
        _assert_states_close(states[0], basis(2, 1))
        _assert_states_close(states[1], basis(2, 0))

        # Same POVM on the density matrix gives the same statistics
        dm_states, dm_probs = measurement_statistics_povm(
            ket2dm(basis(2, 1)), [k0, k1]
        )
        assert dm_probs == pytest.approx(probs)
        for st in dm_states:
            assert st.tr() == pytest.approx(1.0)

    def test_three_outcome_trine_povm(self):
        # Symmetric informationally complete qubit POVM with 3 outcomes.
        angles = [0.0, 2 * np.pi / 3, 4 * np.pi / 3]
        ops = []
        for theta in angles:
            n = np.cos(theta) * sigmax() + np.sin(theta) * sigmay()
            _, evecs = n.eigenstates()
            ops.append(np.sqrt(2 / 3) * evecs[1].proj())

        psi = basis(2, 0)
        states, probs = measurement_statistics_povm(psi, ops)
        assert len(probs) == 3
        assert sum(probs) == pytest.approx(1.0)
        assert all(p == pytest.approx(1 / 3, abs=1e-10) for p in probs)
        for st in states:
            assert st is not None
            assert st.norm() == pytest.approx(1.0)

        dm_states, dm_probs = measurement_statistics_povm(ket2dm(psi), ops)
        assert dm_probs == pytest.approx(probs)

    def test_bipartite_full_povm(self):
        psi = tensor(basis(2, 0), basis(2, 1))
        ops = [
            tensor(basis(2, i), basis(2, j)).proj()
            for i in (0, 1)
            for j in (0, 1)
        ]
        states, probs = measurement_statistics_povm(psi, ops)
        assert probs == pytest.approx([0.0, 1.0, 0.0, 0.0])
        assert states[0] is None
        assert states[2] is None
        assert states[3] is None
        _assert_states_close(states[1], psi)

    def test_bipartite_partial_povm_on_subsystem(self):
        psi = tensor(basis(2, 0), basis(2, 1))
        ops = [
            tensor(basis(2, 0).proj(), qeye(2)),
            tensor(basis(2, 1).proj(), qeye(2)),
        ]
        states, probs = measurement_statistics_povm(psi, ops)
        assert probs == pytest.approx([1.0, 0.0])
        _assert_states_close(states[0], psi)

    def test_single_identity_operator(self):
        states, probs = measurement_statistics_povm(basis(2, 0), [qeye(2)])
        assert probs == pytest.approx([1.0])
        _assert_states_close(states[0], basis(2, 0))

    def test_tol_rounds_tiny_probabilities_to_zero(self, z_projectors):
        # Probability of the second outcome is ~1e-10.
        psi = (basis(2, 0) + 1e-5 * basis(2, 1)).unit()
        _, probs_default = measurement_statistics_povm(psi, z_projectors)
        assert probs_default[1] == pytest.approx(1e-10, rel=1e-6)
        states, probs = measurement_statistics_povm(psi, z_projectors, tol=1e-6)
        assert probs == [pytest.approx(1.0), 0.0]
        assert states[0] is not None
        assert states[1] is None

    def test_tol_above_all_probabilities_gives_all_none(self, z_projectors):
        states, probs = measurement_statistics_povm(
            basis(2, 0), z_projectors, tol=2.0
        )
        assert states == [None, None]
        assert probs == [0.0, 0.0]

    def test_default_tol_comes_from_settings(self, z_projectors):
        # Probability of the second outcome is ~1e-10.
        psi = (basis(2, 0) + 1e-5 * basis(2, 1)).unit()
        # With the default atol (1e-12) the tiny component survives.
        _, probs_default = measurement_statistics_povm(psi, z_projectors)
        assert probs_default[1] > 0

        old = settings.core["atol"]
        try:
            settings.core["atol"] = 1e-6
            _, probs_raised = measurement_statistics_povm(psi, z_projectors)
            assert probs_raised[1] == 0.0
        finally:
            settings.core["atol"] = old

    def test_accepts_tuple_of_operators(self, z_projectors):
        states, probs = measurement_statistics_povm(
            basis(2, 0), tuple(z_projectors)
        )
        assert probs == pytest.approx([1.0, 0.0])

    def test_ops_must_sum_to_identity(self, z_projectors):
        with pytest.raises(ValueError, match="must sum to identity"):
            measurement_statistics_povm(basis(2, 0), [z_projectors[0]])

        with pytest.raises(ValueError, match="must sum to identity"):
            measurement_statistics_povm(basis(2, 0), [qeye(2), qeye(2)])

    def test_mixed_kets_and_operators_rejected(self, z_projectors):
        with pytest.raises(ValueError, match="all operators or all kets"):
            measurement_statistics_povm(
                basis(2, 0), [basis(2, 0), z_projectors[1]]
            )

    def test_invalid_operator_type(self, z_projectors):
        class FakeOp:
            isket = False

        with pytest.raises(TypeError, match="op must be a Qobj"):
            measurement_statistics_povm(basis(2, 0), [FakeOp(), z_projectors[1]])

    def test_non_qobj_operator_raises_attribute_error(self, z_projectors):
        # The ket check inspects ``.isket`` on every element before validating.
        with pytest.raises(AttributeError):
            measurement_statistics_povm(basis(2, 0), [np.eye(2), z_projectors[1]])

    def test_invalid_state_type(self, z_projectors):
        with pytest.raises(TypeError, match="state must be a Qobj"):
            measurement_statistics_povm(np.eye(2), z_projectors)

    def test_state_bra_rejected(self, z_projectors):
        with pytest.raises(ValueError, match="ket or a density matrix"):
            measurement_statistics_povm(basis(2, 0).dag(), z_projectors)

    def test_state_superoperator_rejected(self, z_projectors):
        sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
        with pytest.raises(ValueError, match="ket or a density matrix"):
            measurement_statistics_povm(sup, z_projectors)

    def test_dimension_mismatch_ket(self, z_projectors):
        with pytest.raises(ValueError, match="dims should be compatible"):
            measurement_statistics_povm(basis(3, 0), z_projectors)

    def test_dimension_mismatch_density_matrix(self, z_projectors):
        dm = ket2dm(tensor(basis(2, 0), basis(2, 0)))
        with pytest.raises(ValueError, match="dims should match"):
            measurement_statistics_povm(dm, z_projectors)

    def test_ket_operators_dimension_mismatch(self):
        with pytest.raises(ValueError, match="dims should be compatible"):
            measurement_statistics_povm(
                basis(2, 0), [basis(3, 0), basis(3, 1), basis(3, 2)]
            )

    def test_non_hermitian_density_matrix_raises(self, z_projectors):
        dm = Qobj([[0.5 + 0.5j, 0.0], [0.0, 0.5 - 0.5j]])
        with pytest.raises(TypeError, match="non-hermitian density matrix"):
            measurement_statistics_povm(dm, z_projectors)

    def test_tiny_imaginary_trace_is_tolerated(self, z_projectors):
        dm = Qobj([[0.5 + 1e-15j, 0.0], [0.0, 0.5 - 1e-15j]])
        states, probs = measurement_statistics_povm(dm, z_projectors)
        assert probs == pytest.approx([0.5, 0.5])
        assert all(st is not None for st in states)


# ---------------------------------------------------------------------------
# measurement_statistics_observable
# ---------------------------------------------------------------------------

class TestMeasurementStatisticsObservable:
    def test_eigenstate_of_observable(self):
        values, projectors, probs = measurement_statistics_observable(
            basis(2, 0), sigmaz()
        )
        assert values == pytest.approx([1.0])
        assert probs == pytest.approx([1.0])
        assert len(projectors) == 1
        _assert_states_close(projectors[0], basis(2, 0).proj())

    def test_superposition_half_half(self):
        values, projectors, probs = measurement_statistics_observable(
            basis(2, 0), sigmax()
        )
        assert values == pytest.approx([-1.0, 1.0])
        assert probs == pytest.approx([0.5, 0.5])
        assert sum(probs) == pytest.approx(1.0)
        # Projectors are the +- eigenstates of sigmax
        _assert_states_close(projectors[0], (basis(2, 0) - basis(2, 1)).unit().proj())
        _assert_states_close(projectors[1], (basis(2, 0) + basis(2, 1)).unit().proj())

    def test_density_matrix_input(self):
        dm = ket2dm(basis(2, 1))
        values, projectors, probs = measurement_statistics_observable(dm, sigmax())
        assert values == pytest.approx([-1.0, 1.0])
        assert probs == pytest.approx([0.5, 0.5])

    def test_mixed_density_matrix(self):
        dm = 0.2 * ket2dm(basis(2, 0)) + 0.8 * ket2dm(basis(2, 1))
        values, projectors, probs = measurement_statistics_observable(dm, sigmaz())
        assert values == pytest.approx([-1.0, 1.0])
        assert probs == pytest.approx([0.8, 0.2])

    def test_projectors_are_orthogonal_complete(self):
        values, projectors, probs = measurement_statistics_observable(
            basis(2, 0), sigmay()
        )
        assert sum(projectors) == qeye_like(sum(projectors))
        for i, pi in enumerate(projectors):
            assert pi.isherm
            _assert_states_close(pi * pi, pi)
            for j, pj in enumerate(projectors):
                if i != j:
                    assert (pi * pj).norm() < 1e-10

    def test_degenerate_eigenvalues_grouped(self):
        H = Qobj(np.diag([1.0, 1.0, 2.0, 2.0]), dims=[[2, 2], [2, 2]])
        psi = basis([2, 2], [0, 0])
        values, projectors, probs = measurement_statistics_observable(psi, H)
        assert values == pytest.approx([1.0])
        assert probs == pytest.approx([1.0])
        assert len(projectors) == 1
        # The eigenvalue-1 subspace is spanned by |00> (index 0) and
        # |01> (index 1) in the tensor-product ordering.
        expected = (
            basis([2, 2], [0, 0]).proj() + basis([2, 2], [0, 1]).proj()
        )
        _assert_states_close(projectors[0], expected)

    def test_degenerate_subspace_superposition(self):
        H = Qobj(np.diag([1.0, 1.0, 2.0, 2.0]), dims=[[2, 2], [2, 2]])
        psi = (
            basis([2, 2], [0, 0]) + basis([2, 2], [1, 0]) + basis([2, 2], [0, 1])
        ).unit()
        values, projectors, probs = measurement_statistics_observable(psi, H)
        assert values == pytest.approx([1.0, 2.0])
        assert probs == pytest.approx([2 / 3, 1 / 3])
        assert sum(probs) == pytest.approx(1.0)

    def test_zero_probability_groups_omitted(self):
        H = Qobj(np.diag([1.0, 1.0, 2.0, 2.0]), dims=[[2, 2], [2, 2]])
        psi = basis([2, 2], [0, 0])
        values, projectors, probs = measurement_statistics_observable(psi, H)
        # Only the eigenvalue-1 group has nonzero probability.
        assert len(values) == len(projectors) == len(probs) == 1
        assert values[0] == pytest.approx(1.0)

    def test_near_degenerate_eigenvalues_within_tol_grouped(self):
        H = Qobj(np.diag([1.0, 1.0 + 1e-13, 2.0, 2.0]), dims=[[2, 2], [2, 2]])
        psi = basis([2, 2], [0, 0])
        values, projectors, probs = measurement_statistics_observable(psi, H)
        assert len(values) == 1
        assert values[0] == pytest.approx(1.0, abs=1e-12)
        assert probs == pytest.approx([1.0])

    def test_tol_controls_grouping(self):
        H = Qobj(np.diag([1.0, 1.5, 2.0]), dims=[[3], [3]])
        psi = basis(3, 0)
        # Default tolerance keeps the eigenvalues separate.
        values, _, probs = measurement_statistics_observable(psi, H)
        assert values == pytest.approx([1.0])
        # A large tolerance merges all three eigenvalues into one group.
        values, projectors, probs = measurement_statistics_observable(
            psi, H, tol=1.0
        )
        assert len(values) == 1
        assert values[0] == pytest.approx(1.5)
        assert probs == pytest.approx([1.0])
        _assert_states_close(projectors[0], qeye(3))

    def test_tol_filters_small_probabilities(self):
        values, projectors, probs = measurement_statistics_observable(
            basis(2, 0), sigmax(), tol=0.6
        )
        assert values == []
        assert projectors == []
        assert probs == []

    def test_default_tol_from_settings(self):
        old = settings.core["atol"]
        try:
            settings.core["atol"] = 0.6
            values, projectors, probs = measurement_statistics_observable(
                basis(2, 0), sigmax()
            )
            assert values == []
        finally:
            settings.core["atol"] = old

    def test_observable_invalid_op_type(self):
        with pytest.raises(TypeError, match="op must be a Qobj"):
            measurement_statistics_observable(basis(2, 0), np.diag([1, -1]))

    def test_observable_ket_as_op_rejected(self):
        with pytest.raises(ValueError, match="all operators or all kets"):
            measurement_statistics_observable(basis(2, 0), basis(2, 0))

    def test_observable_invalid_state_type(self):
        with pytest.raises(TypeError, match="state must be a Qobj"):
            measurement_statistics_observable(np.eye(2), sigmaz())

    def test_observable_state_bra_rejected(self):
        with pytest.raises(ValueError, match="ket or a density matrix"):
            measurement_statistics_observable(basis(2, 0).dag(), sigmaz())

    def test_observable_dimension_mismatch_ket(self):
        with pytest.raises(ValueError, match="dims should be compatible"):
            measurement_statistics_observable(basis(3, 0), sigmaz())

    def test_observable_dimension_mismatch_dm(self):
        dm = ket2dm(tensor(basis(2, 0), basis(2, 0)))
        with pytest.raises(ValueError, match="dims should match"):
            measurement_statistics_observable(dm, sigmaz())

    def test_observable_non_hermitian_dm_raises(self):
        dm = Qobj([[0.5 + 0.5j, 0.0], [0.0, 0.5 - 0.5j]])
        with pytest.raises(TypeError, match="non-hermitian density matrix"):
            measurement_statistics_observable(dm, sigmaz())


# ---------------------------------------------------------------------------
# measure_observable
# ---------------------------------------------------------------------------

class TestMeasureObservable:
    def test_deterministic_ket_measurement(self):
        value, state = measure_observable(basis(2, 0), sigmaz())
        assert value == pytest.approx(1.0)
        assert state.isket
        _assert_states_close(state, basis(2, 0))

    def test_deterministic_dm_measurement(self):
        value, state = measure_observable(ket2dm(basis(2, 0)), sigmaz())
        assert value == pytest.approx(1.0)
        assert state.isoper
        assert state.tr() == pytest.approx(1.0)
        _assert_states_close(state, ket2dm(basis(2, 0)))

    def test_stochastic_ket_measurement_results(self):
        psi = basis(2, 0)
        outcomes = set()
        for _ in range(40):
            value, state = measure_observable(psi, sigmax())
            outcomes.add(round(float(value), 8))
            assert value in (-1.0, 1.0)
            assert state.isket
            assert state.norm() == pytest.approx(1.0)
            # The collapsed state must be the eigenstate of the result.
            expected = (
                (basis(2, 0) - basis(2, 1)).unit()
                if value < 0
                else (basis(2, 0) + basis(2, 1)).unit()
            )
            _assert_states_close(state, expected)
        assert outcomes == {-1.0, 1.0}

    def test_stochastic_dm_measurement_results(self):
        dm = ket2dm(basis(2, 0))
        outcomes = set()
        for _ in range(40):
            value, state = measure_observable(dm, sigmax())
            outcomes.add(round(float(value), 8))
            assert value in (-1.0, 1.0)
            assert state.isoper
            assert state.tr() == pytest.approx(1.0)
            assert state.isherm
        assert outcomes == {-1.0, 1.0}

    def test_degenerate_measurement_stays_in_subspace(self):
        H = Qobj(np.diag([1.0, 1.0, 2.0, 2.0]), dims=[[2, 2], [2, 2]])
        psi = (
            basis([2, 2], [0, 0]) + basis([2, 2], [1, 0]) + basis([2, 2], [0, 1])
        ).unit()
        value, state = measure_observable(psi, H)
        assert value in (1.0, 2.0)
        assert state.isket
        assert state.norm() == pytest.approx(1.0)
        if value == 1.0:
            assert abs(state.full()[2, 0]) < 1e-10
        else:
            assert abs(state.full()[0, 0]) < 1e-10
            assert abs(state.full()[1, 0]) < 1e-10

    def test_errors_propagate(self):
        with pytest.raises(TypeError, match="op must be a Qobj"):
            measure_observable(basis(2, 0), np.eye(2))
        with pytest.raises(ValueError, match="dims should be compatible"):
            measure_observable(basis(3, 0), sigmaz())


# ---------------------------------------------------------------------------
# measure_povm
# ---------------------------------------------------------------------------

class TestMeasurePovm:
    def test_deterministic_outcome(self, z_projectors):
        index, state = measure_povm(basis(2, 0), z_projectors)
        assert index == 0
        assert state.isket
        _assert_states_close(state, basis(2, 0))

    def test_deterministic_outcome_dm(self, z_projectors):
        index, state = measure_povm(ket2dm(basis(2, 1)), z_projectors)
        assert index == 1
        assert state.isoper
        assert state.tr() == pytest.approx(1.0)
        _assert_states_close(state, ket2dm(basis(2, 1)))

    def test_stochastic_outcomes_cover_all_indices(self, z_projectors):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        seen = set()
        for _ in range(40):
            index, state = measure_povm(psi, z_projectors)
            seen.add(index)
            assert index in (0, 1)
            assert state.isket
            assert state.norm() == pytest.approx(1.0)
            _assert_states_close(state, basis(2, index))
        assert seen == {0, 1}

    def test_kets_as_operators(self, z_kets):
        index, state = measure_povm(basis(2, 0), z_kets)
        assert index == 0
        _assert_states_close(state, basis(2, 0))

    def test_three_outcome_povm_indices(self):
        angles = [0.0, 2 * np.pi / 3, 4 * np.pi / 3]
        ops = []
        for theta in angles:
            n = np.cos(theta) * sigmax() + np.sin(theta) * sigmay()
            _, evecs = n.eigenstates()
            ops.append(np.sqrt(2 / 3) * evecs[1].proj())
        seen = set()
        for _ in range(50):
            index, state = measure_povm(basis(2, 0), ops)
            seen.add(index)
            assert index in (0, 1, 2)
            assert state.norm() == pytest.approx(1.0)
        assert seen == {0, 1, 2}

    def test_errors_propagate(self, z_projectors):
        with pytest.raises(ValueError, match="must sum to identity"):
            measure_povm(basis(2, 0), [z_projectors[0]])
        with pytest.raises(TypeError, match="state must be a Qobj"):
            measure_povm(np.eye(2), z_projectors)


# ---------------------------------------------------------------------------
# Dispatch helpers: measurement_statistics / measure
# ---------------------------------------------------------------------------

class TestDispatch:
    def test_measurement_statistics_dispatches_observable(self):
        out = measurement_statistics(basis(2, 0), sigmaz())
        expected = measurement_statistics_observable(basis(2, 0), sigmaz())
        assert out[0] == pytest.approx(expected[0])
        assert out[2] == pytest.approx(expected[2])
        assert len(out[1]) == len(expected[1])
        _assert_states_close(out[1][0], expected[1][0])

    def test_measurement_statistics_dispatches_povm(self, z_projectors):
        out = measurement_statistics(basis(2, 0), z_projectors)
        expected = measurement_statistics_povm(basis(2, 0), z_projectors)
        assert out[1] == pytest.approx(expected[1])
        _assert_states_close(out[0][0], expected[0][0])
        assert out[0][1] is None

    def test_measurement_statistics_forwards_tol(self, z_projectors):
        out = measurement_statistics(basis(2, 0), z_projectors, tol=2.0)
        assert out[1] == [0.0, 0.0]
        assert out[0] == [None, None]

    def test_measure_dispatches_observable(self):
        value, state = measure(basis(2, 0), sigmaz())
        assert value == pytest.approx(1.0)
        _assert_states_close(state, basis(2, 0))

    def test_measure_dispatches_povm(self, z_projectors):
        index, state = measure(basis(2, 1), z_projectors)
        assert index == 1
        _assert_states_close(state, basis(2, 1))

    def test_measure_forwards_tol(self, z_projectors):
        with pytest.raises(ValueError):
            measure(basis(2, 0), z_projectors, tol=2.0)

    def test_measure_observable_errors(self):
        with pytest.raises(ValueError, match="must sum to identity"):
            measure(basis(2, 0), [basis(2, 0).proj()])


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

class TestVerifyInput:
    def test_valid_ket(self):
        from qutip.measurement import _verify_input

        _verify_input(sigmaz(), basis(2, 0))  # does not raise

    def test_valid_density_matrix(self):
        from qutip.measurement import _verify_input

        _verify_input(sigmaz(), ket2dm(basis(2, 0)))

    def test_op_not_qobj(self):
        from qutip.measurement import _verify_input

        with pytest.raises(TypeError, match="op must be a Qobj"):
            _verify_input(np.eye(2), basis(2, 0))

    def test_op_is_ket(self):
        from qutip.measurement import _verify_input

        with pytest.raises(ValueError, match="op must be all operators or all kets"):
            _verify_input(basis(2, 0), basis(2, 0))

    def test_op_is_bra(self):
        from qutip.measurement import _verify_input

        with pytest.raises(ValueError, match="op must be all operators or all kets"):
            _verify_input(basis(2, 0).dag(), basis(2, 0))

    def test_state_not_qobj(self):
        from qutip.measurement import _verify_input

        with pytest.raises(TypeError, match="state must be a Qobj"):
            _verify_input(sigmaz(), np.eye(2))

    def test_ket_dims_incompatible(self):
        from qutip.measurement import _verify_input

        with pytest.raises(ValueError, match="dims should be compatible"):
            _verify_input(sigmaz(), basis(3, 0))

    def test_dm_dims_mismatch(self):
        from qutip.measurement import _verify_input

        dm = ket2dm(tensor(basis(2, 0), basis(2, 0)))
        with pytest.raises(ValueError, match="dims should match"):
            _verify_input(sigmaz(), dm)

    def test_state_neither_ket_nor_dm(self):
        from qutip.measurement import _verify_input

        with pytest.raises(ValueError, match="ket or a density matrix"):
            _verify_input(sigmaz(), basis(2, 0).dag())


class TestPrivatePovmHelpers:
    def test_ket_helper_default_tol(self):
        from qutip.measurement import _measurement_statistics_povm_ket

        psi = (basis(2, 0) + 1e-5 * basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = _measurement_statistics_povm_ket(psi, ops)
        assert probs[0] == pytest.approx(1.0)
        assert probs[1] == pytest.approx(1e-10, rel=1e-6)
        assert states[1] is not None
        assert states[1].norm() == pytest.approx(1.0)

    def test_ket_helper_explicit_tol(self):
        from qutip.measurement import _measurement_statistics_povm_ket

        psi = (basis(2, 0) + 1e-5 * basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = _measurement_statistics_povm_ket(psi, ops, tol=1e-6)
        assert probs == [pytest.approx(1.0), 0.0]
        assert states[1] is None

    def test_dm_helper_default_tol(self):
        from qutip.measurement import _measurement_statistics_povm_dm

        psi = (basis(2, 0) + 1e-5 * basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = _measurement_statistics_povm_dm(ket2dm(psi), ops)
        assert probs[0] == pytest.approx(1.0)
        assert probs[1] == pytest.approx(1e-10, rel=1e-6)
        assert states[1] is not None

    def test_dm_helper_explicit_tol(self):
        from qutip.measurement import _measurement_statistics_povm_dm

        psi = (basis(2, 0) + 1e-5 * basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = _measurement_statistics_povm_dm(
            ket2dm(psi), ops, tol=1e-6
        )
        assert probs == [pytest.approx(1.0), 0.0]
        assert states[1] is None

    def test_dm_helper_rejects_non_hermitian(self):
        from qutip.measurement import _measurement_statistics_povm_dm

        dm = Qobj([[0.5 + 0.5j, 0.0], [0.0, 0.5 - 0.5j]])
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        with pytest.raises(TypeError, match="non-hermitian density matrix"):
            _measurement_statistics_povm_dm(dm, ops)


# ---------------------------------------------------------------------------
# Additional behavioural invariants
# ---------------------------------------------------------------------------

class TestInvariants:
    def test_observable_probabilities_match_expectation(self):
        psi = (basis(2, 0) + 2j * basis(2, 1)).unit()
        op = sigmay()
        values, projectors, probs = measurement_statistics_observable(psi, op)
        assert sum(probs) == pytest.approx(1.0)
        mean = sum(v * p for v, p in zip(values, probs))
        assert mean == pytest.approx(expect(op, psi).real, abs=1e-10)

    def test_observable_dm_and_ket_statistics_agree(self):
        psi = (basis(2, 0) + 2 * basis(2, 1)).unit()
        op = sigmaz()
        vk, pk, probk = measurement_statistics_observable(psi, op)
        vd, pd, probd = measurement_statistics_observable(ket2dm(psi), op)
        assert vk == pytest.approx(vd)
        assert probk == pytest.approx(probd)
        for a, b in zip(pk, pd):
            _assert_states_close(a, b)

    def test_povm_dm_and_ket_statistics_agree(self):
        psi = (basis(2, 0) + 2 * basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        sk, probk = measurement_statistics_povm(psi, ops)
        sd, probd = measurement_statistics_povm(ket2dm(psi), ops)
        assert probk == pytest.approx(probd)
        for a, b in zip(sk, sd):
            _assert_states_close(a.proj(), b)

    def test_qutrit_povm_and_observable(self):
        ops = [basis(3, i).proj() for i in range(3)]
        psi = (basis(3, 0) + 2 * basis(3, 1)).unit()
        states, probs = measurement_statistics_povm(psi, ops)
        assert probs == pytest.approx([0.2, 0.8, 0.0])
        assert states[2] is None
        assert states[0].norm() == pytest.approx(1.0)
        assert states[1].norm() == pytest.approx(1.0)

        H = Qobj(np.diag([0.0, 1.0, 2.0]), dims=[[3], [3]])
        values, projectors, probs_obs = measurement_statistics_observable(psi, H)
        assert values == pytest.approx([0.0, 1.0])
        assert probs_obs == pytest.approx([0.2, 0.8])

    def test_measure_povm_state_matches_statistics_entry(self, z_projectors):
        psi = (basis(2, 0) + 2 * basis(2, 1)).unit()
        stats_states, stats_probs = measurement_statistics_povm(psi, z_projectors)
        for _ in range(20):
            index, state = measure_povm(psi, z_projectors)
            assert stats_probs[index] > 0
            _assert_states_close(state, stats_states[index])

    def test_measure_povm_dm_stochastic(self, z_projectors):
        dm = 0.3 * ket2dm(basis(2, 0)) + 0.7 * ket2dm(basis(2, 1))
        seen = set()
        for _ in range(40):
            index, state = measure_povm(dm, z_projectors)
            seen.add(index)
            assert state.isoper
            assert state.tr() == pytest.approx(1.0)
            _assert_states_close(state, ket2dm(basis(2, index)))
        assert seen == {0, 1}

    def test_measure_observable_deterministic_state_unchanged(self):
        psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
        value, state = measure_observable(psi, sigmay())
        assert value == pytest.approx(1.0)
        # Global phase may differ, but the state must be an eigenstate.
        assert expect(sigmay(), state) == pytest.approx(1.0)
        assert state.norm() == pytest.approx(1.0)

    def test_measure_observable_degenerate_dm(self):
        H = Qobj(np.diag([1.0, 1.0, 2.0, 2.0]), dims=[[2, 2], [2, 2]])
        psi = (
            basis([2, 2], [0, 0]) + basis([2, 2], [0, 1]) + basis([2, 2], [1, 1])
        ).unit()
        value, state = measure_observable(ket2dm(psi), H)
        assert value in (1.0, 2.0)
        assert state.isoper
        assert state.tr() == pytest.approx(1.0)
        assert state.isherm

    def test_measure_observable_tol_error(self):
        # With a tolerance larger than every probability, no outcome is
        # available and numpy raises.
        with pytest.raises(ValueError):
            measure_observable(basis(2, 0), sigmax(), tol=0.6)

    def test_measure_povm_tol_error(self, z_projectors):
        with pytest.raises(ValueError):
            measure_povm(basis(2, 0), z_projectors, tol=2.0)

    def test_measure_dispatch_with_ket_operator_rejected(self):
        with pytest.raises(ValueError, match="all operators or all kets"):
            measure(basis(2, 0), basis(2, 0))
        with pytest.raises(ValueError, match="all operators or all kets"):
            measurement_statistics(basis(2, 0), basis(2, 0))

    def test_measurement_statistics_povm_incomplete_ket_set(self):
        with pytest.raises(ValueError, match="must sum to identity"):
            measurement_statistics_povm(basis(2, 0), [basis(2, 0)])

    def test_reproducible_with_fixed_seed(self, z_projectors):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        np.random.seed(7)
        first = [measure_povm(psi, z_projectors)[0] for _ in range(15)]
        np.random.seed(7)
        second = [measure_povm(psi, z_projectors)[0] for _ in range(15)]
        assert first == second

        np.random.seed(7)
        first_obs = [measure_observable(psi, sigmax())[0] for _ in range(15)]
        np.random.seed(7)
        second_obs = [measure_observable(psi, sigmax())[0] for _ in range(15)]
        assert first_obs == second_obs


class TestEdgeCasesAndQuirks:
    def test_ket_operators_become_projectors(self):
        # Ket inputs are converted to |k><k| and then E_i = M_i^dag M_i,
        # which is again |k><k| for normalized kets.
        states, probs = measurement_statistics_povm(
            basis(2, 0), [basis(2, 0), basis(2, 1)]
        )
        assert probs == pytest.approx([1.0, 0.0])
        _assert_states_close(states[0], basis(2, 0))
        assert states[1] is None

        # A single normalized ket does not sum to the identity.
        with pytest.raises(ValueError, match="must sum to identity"):
            measurement_statistics_povm(basis(2, 0), [basis(2, 0)])

        # A ket with norm sqrt(2) yields E = 2 |k><k|, not the identity.
        with pytest.raises(ValueError, match="must sum to identity"):
            measurement_statistics_povm(
                basis(2, 0), [np.sqrt(2) * basis(2, 0)]
            )

        # Scaled-down kets also fail the identity check.
        with pytest.raises(ValueError, match="must sum to identity"):
            measurement_statistics_povm(
                basis(2, 0),
                [basis(2, 0) / np.sqrt(2), basis(2, 1) / np.sqrt(2)],
            )

    def test_trine_kets_scaled_to_form_povm(self):
        angles = [0.0, 2 * np.pi / 3, 4 * np.pi / 3]
        kets = []
        for theta in angles:
            n = np.cos(theta) * sigmax() + np.sin(theta) * sigmay()
            _, evecs = n.eigenstates()
            kets.append((2 / 3) ** 0.25 * evecs[1])
        _, probs = measurement_statistics_povm(basis(2, 0), kets)
        assert len(probs) == 3
        assert sum(probs) == pytest.approx(1.0)
        assert all(p == pytest.approx(1 / 3, abs=1e-10) for p in probs)

    def test_probability_equal_to_tol_is_kept(self):
        # In the ket branch the probability is compared with ``>=``.
        psi = (basis(2, 0) + basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        _, probs = measurement_statistics_povm(psi, ops, tol=0.4)
        assert probs == pytest.approx([0.5, 0.5])
        _, probs = measurement_statistics_povm(psi, ops, tol=0.5000001)
        assert probs == [0.0, 0.0]

    def test_observable_probability_equal_to_tol_is_kept(self):
        psi = basis(2, 0)
        values, projectors, probs = measurement_statistics_observable(
            psi, sigmax(), tol=0.4
        )
        assert len(values) == 2
        assert probs == pytest.approx([0.5, 0.5])
        values, projectors, probs = measurement_statistics_observable(
            psi, sigmax(), tol=0.5000001
        )
        assert values == []
        assert projectors == []
        assert probs == []

    def test_complex_hermitian_observable(self):
        # sigmay is Hermitian with purely imaginary matrix elements.
        psi = basis(2, 0)
        values, projectors, probs = measurement_statistics_observable(psi, sigmay())
        assert values == pytest.approx([-1.0, 1.0])
        assert probs == pytest.approx([0.5, 0.5])
        for proj in projectors:
            assert proj.isherm
            assert proj.tr() == pytest.approx(1.0)

        np.random.seed(1234)
        value, state = measure_observable(psi, sigmay())
        assert value in (-1.0, 1.0)
        assert expect(sigmay(), state) == pytest.approx(value, abs=1e-10)

    def test_generator_of_operators_raises_attribute_error(self, z_projectors):
        # ``sum(E)`` fails when ``ops`` is a one-shot iterator.
        gen = (op for op in z_projectors)
        with pytest.raises(AttributeError):
            measurement_statistics_povm(basis(2, 0), gen)

    def test_measure_povm_returns_int_index(self, z_projectors):
        index, state = measure_povm(basis(2, 0), z_projectors)
        assert isinstance(index, (int, np.integer))
        assert isinstance(state, Qobj)

    def test_measure_observable_returns_numeric_value(self):
        value, state = measure_observable(basis(2, 0), sigmaz())
        assert isinstance(value, (float, np.floating))
        assert isinstance(state, Qobj)

    def test_measure_dispatch_accepts_tuple(self, z_projectors):
        index, state = measure(basis(2, 1), tuple(z_projectors))
        assert index == 1
        _assert_states_close(state, basis(2, 1))

    def test_measurement_statistics_dispatch_accepts_tuple(self, z_projectors):
        states, probs = measurement_statistics(basis(2, 1), tuple(z_projectors))
        assert probs == pytest.approx([0.0, 1.0])
        assert states[0] is None
        _assert_states_close(states[1], basis(2, 1))

    def test_non_hermitian_dm_tolerated_with_large_tol(self):
        dm = Qobj([[0.5 + 1e-11j, 0.0], [0.0, 0.5 - 1e-11j]])
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        # Default tol (1e-12) is smaller than the imaginary part.
        with pytest.raises(TypeError, match="non-hermitian density matrix"):
            measurement_statistics_povm(dm, ops)
        # A larger tol absorbs the imaginary part.
        _, probs = measurement_statistics_povm(dm, ops, tol=1e-9)
        assert probs == pytest.approx([0.5, 0.5])

        with pytest.raises(TypeError, match="non-hermitian density matrix"):
            measurement_statistics_observable(dm, sigmaz())
        values, _, probs = measurement_statistics_observable(
            dm, sigmaz(), tol=1e-9
        )
        assert values == pytest.approx([-1.0, 1.0])
        assert probs == pytest.approx([0.5, 0.5])

    def test_observable_groups_use_mean_eigenvalue(self):
        # Three eigenvalues within tol merge; the reported value is their mean.
        H = Qobj(np.diag([0.0, 0.5, 1.0, 3.0]), dims=[[2, 2], [2, 2]])
        psi = (
            basis([2, 2], [0, 0]) + basis([2, 2], [0, 1]) + basis([2, 2], [1, 0])
        ).unit()
        values, projectors, probs = measurement_statistics_observable(
            psi, H, tol=0.6
        )
        assert len(values) == 1
        assert values[0] == pytest.approx(0.5)
        assert probs == pytest.approx([1.0])
        assert projectors[0].tr() == pytest.approx(3.0)

    def test_measurement_statistics_observable_dm_matches_ket(self):
        psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
        out_ket = measurement_statistics_observable(psi, sigmay())
        out_dm = measurement_statistics_observable(ket2dm(psi), sigmay())
        assert out_ket[0] == pytest.approx(out_dm[0])
        assert out_ket[2] == pytest.approx(out_dm[2])
        for a, b in zip(out_ket[1], out_dm[1]):
            _assert_states_close(a, b)

    def test_povm_identity_operator_on_dm(self):
        dm = 0.3 * ket2dm(basis(2, 0)) + 0.7 * ket2dm(basis(2, 1))
        states, probs = measurement_statistics_povm(dm, [qeye(2)])
        assert probs == pytest.approx([1.0])
        _assert_states_close(states[0], dm)

    def test_bell_state_measurement_correlations(self):
        bell = (tensor(basis(2, 0), basis(2, 0))
                + tensor(basis(2, 1), basis(2, 1))).unit()
        # Measuring the first qubit in the z basis gives 50/50.
        ops = [
            tensor(basis(2, 0).proj(), qeye(2)),
            tensor(basis(2, 1).proj(), qeye(2)),
        ]
        states, probs = measurement_statistics_povm(bell, ops)
        assert probs == pytest.approx([0.5, 0.5])
        # The collapsed states are product states with matching qubits.
        _assert_states_close(
            states[0], tensor(basis(2, 0), basis(2, 0))
        )
        _assert_states_close(
            states[1], tensor(basis(2, 1), basis(2, 1))
        )
        # Observing the first qubit via sigmaz on the Bell state.
        values, projectors, probs_obs = measurement_statistics_observable(
            bell, tensor(sigmaz(), qeye(2))
        )
        assert values == pytest.approx([-1.0, 1.0])
        assert probs_obs == pytest.approx([0.5, 0.5])
