# === Segment 0 ===
"""Unit tests for qutip.measurement."""
import numpy as np
import pytest
from qutip import Qobj, basis, expect, ket2dm, qeye, qeye_like, sigmax, sigmay, sigmaz, settings, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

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

def test_public_names_exported_s0_1():
    import qutip.measurement as m
    expected = {'measurement_statistics_povm', 'measurement_statistics_observable', 'measure_observable', 'measure_povm', 'measurement_statistics', 'measure'}
    assert set(m.__all__) == expected
    for name in expected:
        assert hasattr(m, name)
        assert callable(getattr(m, name))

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
        assert k0.dag() * k0 + k1.dag() * k1 == qeye(2)
        states, probs = measurement_statistics_povm(basis(2, 1), [k0, k1])
        assert probs == pytest.approx([1 - p, p])
        assert sum(probs) == pytest.approx(1.0)
        assert states[0].norm() == pytest.approx(1.0)
        assert states[1].norm() == pytest.approx(1.0)
        _assert_states_close(states[0], basis(2, 1))
        _assert_states_close(states[1], basis(2, 0))
        dm_states, dm_probs = measurement_statistics_povm(ket2dm(basis(2, 1)), [k0, k1])
        assert dm_probs == pytest.approx(probs)
        for st in dm_states:
            assert st.tr() == pytest.approx(1.0)

    def test_three_outcome_trine_povm(self):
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
        assert all((p == pytest.approx(1 / 3, abs=1e-10) for p in probs))
        for st in states:
            assert st is not None
            assert st.norm() == pytest.approx(1.0)
        dm_states, dm_probs = measurement_statistics_povm(ket2dm(psi), ops)
        assert dm_probs == pytest.approx(probs)

    def test_bipartite_full_povm(self):
        psi = tensor(basis(2, 0), basis(2, 1))
        ops = [tensor(basis(2, i), basis(2, j)).proj() for i in (0, 1) for j in (0, 1)]
        states, probs = measurement_statistics_povm(psi, ops)
        assert probs == pytest.approx([0.0, 1.0, 0.0, 0.0])
        assert states[0] is None
        assert states[2] is None
        assert states[3] is None
        _assert_states_close(states[1], psi)

    def test_bipartite_partial_povm_on_subsystem(self):
        psi = tensor(basis(2, 0), basis(2, 1))
        ops = [tensor(basis(2, 0).proj(), qeye(2)), tensor(basis(2, 1).proj(), qeye(2))]
        states, probs = measurement_statistics_povm(psi, ops)
        assert probs == pytest.approx([1.0, 0.0])
        _assert_states_close(states[0], psi)

    def test_single_identity_operator(self):
        states, probs = measurement_statistics_povm(basis(2, 0), [qeye(2)])
        assert probs == pytest.approx([1.0])
        _assert_states_close(states[0], basis(2, 0))

    def test_tol_rounds_tiny_probabilities_to_zero(self, z_projectors):
        psi = (basis(2, 0) + 1e-05 * basis(2, 1)).unit()
        _, probs_default = measurement_statistics_povm(psi, z_projectors)
        assert probs_default[1] == pytest.approx(1e-10, rel=1e-06)
        states, probs = measurement_statistics_povm(psi, z_projectors, tol=1e-06)
        assert probs == [pytest.approx(1.0), 0.0]
        assert states[0] is not None
        assert states[1] is None

    def test_tol_above_all_probabilities_gives_all_none(self, z_projectors):
        states, probs = measurement_statistics_povm(basis(2, 0), z_projectors, tol=2.0)
        assert states == [None, None]
        assert probs == [0.0, 0.0]

    def test_default_tol_comes_from_settings(self, z_projectors):
        psi = (basis(2, 0) + 1e-05 * basis(2, 1)).unit()
        _, probs_default = measurement_statistics_povm(psi, z_projectors)
        assert probs_default[1] > 0
        old = settings.core['atol']
        try:
            settings.core['atol'] = 1e-06
            _, probs_raised = measurement_statistics_povm(psi, z_projectors)
            assert probs_raised[1] == 0.0
        finally:
            settings.core['atol'] = old

    def test_accepts_tuple_of_operators(self, z_projectors):
        states, probs = measurement_statistics_povm(basis(2, 0), tuple(z_projectors))
        assert probs == pytest.approx([1.0, 0.0])

    def test_ops_must_sum_to_identity(self, z_projectors):
        with pytest.raises(ValueError, match='must sum to identity'):
            measurement_statistics_povm(basis(2, 0), [z_projectors[0]])
        with pytest.raises(ValueError, match='must sum to identity'):
            measurement_statistics_povm(basis(2, 0), [qeye(2), qeye(2)])

    def test_mixed_kets_and_operators_rejected(self, z_projectors):
        with pytest.raises(ValueError, match='all operators or all kets'):
            measurement_statistics_povm(basis(2, 0), [basis(2, 0), z_projectors[1]])

    def test_invalid_operator_type(self, z_projectors):

        class FakeOp:
            isket = False
        with pytest.raises(TypeError, match='op must be a Qobj'):
            measurement_statistics_povm(basis(2, 0), [FakeOp(), z_projectors[1]])

    def test_non_qobj_operator_raises_attribute_error(self, z_projectors):
        with pytest.raises(AttributeError):
            measurement_statistics_povm(basis(2, 0), [np.eye(2), z_projectors[1]])

    def test_invalid_state_type(self, z_projectors):
        with pytest.raises(TypeError, match='state must be a Qobj'):
            measurement_statistics_povm(np.eye(2), z_projectors)

    def test_state_bra_rejected(self, z_projectors):
        with pytest.raises(ValueError, match='ket or a density matrix'):
            measurement_statistics_povm(basis(2, 0).dag(), z_projectors)

    def test_state_superoperator_rejected(self, z_projectors):
        sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
        with pytest.raises(ValueError, match='ket or a density matrix'):
            measurement_statistics_povm(sup, z_projectors)

    def test_dimension_mismatch_ket(self, z_projectors):
        with pytest.raises(ValueError, match='dims should be compatible'):
            measurement_statistics_povm(basis(3, 0), z_projectors)

    def test_dimension_mismatch_density_matrix(self, z_projectors):
        dm = ket2dm(tensor(basis(2, 0), basis(2, 0)))
        with pytest.raises(ValueError, match='dims should match'):
            measurement_statistics_povm(dm, z_projectors)

    def test_ket_operators_dimension_mismatch(self):
        with pytest.raises(ValueError, match='dims should be compatible'):
            measurement_statistics_povm(basis(2, 0), [basis(3, 0), basis(3, 1), basis(3, 2)])

    def test_non_hermitian_density_matrix_raises(self, z_projectors):
        dm = Qobj([[0.5 + 0.5j, 0.0], [0.0, 0.5 - 0.5j]])
        with pytest.raises(TypeError, match='non-hermitian density matrix'):
            measurement_statistics_povm(dm, z_projectors)

    def test_tiny_imaginary_trace_is_tolerated(self, z_projectors):
        dm = Qobj([[0.5 + 1e-15j, 0.0], [0.0, 0.5 - 1e-15j]])
        states, probs = measurement_statistics_povm(dm, z_projectors)
        assert probs == pytest.approx([0.5, 0.5])
        assert all((st is not None for st in states))

class TestMeasurementStatisticsObservable:

    def test_eigenstate_of_observable(self):
        values, projectors, probs = measurement_statistics_observable(basis(2, 0), sigmaz())
        assert values == pytest.approx([1.0])
        assert probs == pytest.approx([1.0])
        assert len(projectors) == 1
        _assert_states_close(projectors[0], basis(2, 0).proj())

    def test_superposition_half_half(self):
        values, projectors, probs = measurement_statistics_observable(basis(2, 0), sigmax())
        assert values == pytest.approx([-1.0, 1.0])
        assert probs == pytest.approx([0.5, 0.5])
        assert sum(probs) == pytest.approx(1.0)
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
        values, projectors, probs = measurement_statistics_observable(basis(2, 0), sigmay())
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
        expected = basis([2, 2], [0, 0]).proj() + basis([2, 2], [0, 1]).proj()
        _assert_states_close(projectors[0], expected)

    def test_degenerate_subspace_superposition(self):
        H = Qobj(np.diag([1.0, 1.0, 2.0, 2.0]), dims=[[2, 2], [2, 2]])
        psi = (basis([2, 2], [0, 0]) + basis([2, 2], [1, 0]) + basis([2, 2], [0, 1])).unit()
        values, projectors, probs = measurement_statistics_observable(psi, H)
        assert values == pytest.approx([1.0, 2.0])
        assert probs == pytest.approx([2 / 3, 1 / 3])
        assert sum(probs) == pytest.approx(1.0)

    def test_zero_probability_groups_omitted(self):
        H = Qobj(np.diag([1.0, 1.0, 2.0, 2.0]), dims=[[2, 2], [2, 2]])
        psi = basis([2, 2], [0, 0])
        values, projectors, probs = measurement_statistics_observable(psi, H)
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
        values, _, probs = measurement_statistics_observable(psi, H)
        assert values == pytest.approx([1.0])
        values, projectors, probs = measurement_statistics_observable(psi, H, tol=1.0)
        assert len(values) == 1
        assert values[0] == pytest.approx(1.5)
        assert probs == pytest.approx([1.0])
        _assert_states_close(projectors[0], qeye(3))

    def test_tol_filters_small_probabilities(self):
        values, projectors, probs = measurement_statistics_observable(basis(2, 0), sigmax(), tol=0.6)
        assert values == []
        assert projectors == []
        assert probs == []

    def test_default_tol_from_settings(self):
        old = settings.core['atol']
        try:
            settings.core['atol'] = 0.6
            values, projectors, probs = measurement_statistics_observable(basis(2, 0), sigmax())
            assert values == []
        finally:
            settings.core['atol'] = old

    def test_observable_invalid_op_type(self):
        with pytest.raises(TypeError, match='op must be a Qobj'):
            measurement_statistics_observable(basis(2, 0), np.diag([1, -1]))

    def test_observable_ket_as_op_rejected(self):
        with pytest.raises(ValueError, match='all operators or all kets'):
            measurement_statistics_observable(basis(2, 0), basis(2, 0))

    def test_observable_invalid_state_type(self):
        with pytest.raises(TypeError, match='state must be a Qobj'):
            measurement_statistics_observable(np.eye(2), sigmaz())

    def test_observable_state_bra_rejected(self):
        with pytest.raises(ValueError, match='ket or a density matrix'):
            measurement_statistics_observable(basis(2, 0).dag(), sigmaz())

    def test_observable_dimension_mismatch_ket(self):
        with pytest.raises(ValueError, match='dims should be compatible'):
            measurement_statistics_observable(basis(3, 0), sigmaz())

    def test_observable_dimension_mismatch_dm(self):
        dm = ket2dm(tensor(basis(2, 0), basis(2, 0)))
        with pytest.raises(ValueError, match='dims should match'):
            measurement_statistics_observable(dm, sigmaz())

    def test_observable_non_hermitian_dm_raises(self):
        dm = Qobj([[0.5 + 0.5j, 0.0], [0.0, 0.5 - 0.5j]])
        with pytest.raises(TypeError, match='non-hermitian density matrix'):
            measurement_statistics_observable(dm, sigmaz())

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
            expected = (basis(2, 0) - basis(2, 1)).unit() if value < 0 else (basis(2, 0) + basis(2, 1)).unit()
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
        psi = (basis([2, 2], [0, 0]) + basis([2, 2], [1, 0]) + basis([2, 2], [0, 1])).unit()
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
        with pytest.raises(TypeError, match='op must be a Qobj'):
            measure_observable(basis(2, 0), np.eye(2))
        with pytest.raises(ValueError, match='dims should be compatible'):
            measure_observable(basis(3, 0), sigmaz())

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
        with pytest.raises(ValueError, match='must sum to identity'):
            measure_povm(basis(2, 0), [z_projectors[0]])
        with pytest.raises(TypeError, match='state must be a Qobj'):
            measure_povm(np.eye(2), z_projectors)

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
        with pytest.raises(ValueError, match='must sum to identity'):
            measure(basis(2, 0), [basis(2, 0).proj()])

class TestVerifyInput:

    def test_valid_ket(self):
        from qutip.measurement import _verify_input
        _verify_input(sigmaz(), basis(2, 0))

    def test_valid_density_matrix(self):
        from qutip.measurement import _verify_input
        _verify_input(sigmaz(), ket2dm(basis(2, 0)))

    def test_op_not_qobj(self):
        from qutip.measurement import _verify_input
        with pytest.raises(TypeError, match='op must be a Qobj'):
            _verify_input(np.eye(2), basis(2, 0))

    def test_op_is_ket(self):
        from qutip.measurement import _verify_input
        with pytest.raises(ValueError, match='op must be all operators or all kets'):
            _verify_input(basis(2, 0), basis(2, 0))

    def test_op_is_bra(self):
        from qutip.measurement import _verify_input
        with pytest.raises(ValueError, match='op must be all operators or all kets'):
            _verify_input(basis(2, 0).dag(), basis(2, 0))

    def test_state_not_qobj(self):
        from qutip.measurement import _verify_input
        with pytest.raises(TypeError, match='state must be a Qobj'):
            _verify_input(sigmaz(), np.eye(2))

    def test_ket_dims_incompatible(self):
        from qutip.measurement import _verify_input
        with pytest.raises(ValueError, match='dims should be compatible'):
            _verify_input(sigmaz(), basis(3, 0))

    def test_dm_dims_mismatch(self):
        from qutip.measurement import _verify_input
        dm = ket2dm(tensor(basis(2, 0), basis(2, 0)))
        with pytest.raises(ValueError, match='dims should match'):
            _verify_input(sigmaz(), dm)

    def test_state_neither_ket_nor_dm(self):
        from qutip.measurement import _verify_input
        with pytest.raises(ValueError, match='ket or a density matrix'):
            _verify_input(sigmaz(), basis(2, 0).dag())

class TestPrivatePovmHelpers:

    def test_ket_helper_default_tol(self):
        from qutip.measurement import _measurement_statistics_povm_ket
        psi = (basis(2, 0) + 1e-05 * basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = _measurement_statistics_povm_ket(psi, ops)
        assert probs[0] == pytest.approx(1.0)
        assert probs[1] == pytest.approx(1e-10, rel=1e-06)
        assert states[1] is not None
        assert states[1].norm() == pytest.approx(1.0)

    def test_ket_helper_explicit_tol(self):
        from qutip.measurement import _measurement_statistics_povm_ket
        psi = (basis(2, 0) + 1e-05 * basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = _measurement_statistics_povm_ket(psi, ops, tol=1e-06)
        assert probs == [pytest.approx(1.0), 0.0]
        assert states[1] is None

    def test_dm_helper_default_tol(self):
        from qutip.measurement import _measurement_statistics_povm_dm
        psi = (basis(2, 0) + 1e-05 * basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = _measurement_statistics_povm_dm(ket2dm(psi), ops)
        assert probs[0] == pytest.approx(1.0)
        assert probs[1] == pytest.approx(1e-10, rel=1e-06)
        assert states[1] is not None

    def test_dm_helper_explicit_tol(self):
        from qutip.measurement import _measurement_statistics_povm_dm
        psi = (basis(2, 0) + 1e-05 * basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        states, probs = _measurement_statistics_povm_dm(ket2dm(psi), ops, tol=1e-06)
        assert probs == [pytest.approx(1.0), 0.0]
        assert states[1] is None

    def test_dm_helper_rejects_non_hermitian(self):
        from qutip.measurement import _measurement_statistics_povm_dm
        dm = Qobj([[0.5 + 0.5j, 0.0], [0.0, 0.5 - 0.5j]])
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        with pytest.raises(TypeError, match='non-hermitian density matrix'):
            _measurement_statistics_povm_dm(dm, ops)

class TestInvariants:

    def test_observable_probabilities_match_expectation(self):
        psi = (basis(2, 0) + 2j * basis(2, 1)).unit()
        op = sigmay()
        values, projectors, probs = measurement_statistics_observable(psi, op)
        assert sum(probs) == pytest.approx(1.0)
        mean = sum((v * p for v, p in zip(values, probs)))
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
        assert expect(sigmay(), state) == pytest.approx(1.0)
        assert state.norm() == pytest.approx(1.0)

    def test_measure_observable_degenerate_dm(self):
        H = Qobj(np.diag([1.0, 1.0, 2.0, 2.0]), dims=[[2, 2], [2, 2]])
        psi = (basis([2, 2], [0, 0]) + basis([2, 2], [0, 1]) + basis([2, 2], [1, 1])).unit()
        value, state = measure_observable(ket2dm(psi), H)
        assert value in (1.0, 2.0)
        assert state.isoper
        assert state.tr() == pytest.approx(1.0)
        assert state.isherm

    def test_measure_observable_tol_error(self):
        with pytest.raises(ValueError):
            measure_observable(basis(2, 0), sigmax(), tol=0.6)

    def test_measure_povm_tol_error(self, z_projectors):
        with pytest.raises(ValueError):
            measure_povm(basis(2, 0), z_projectors, tol=2.0)

    def test_measure_dispatch_with_ket_operator_rejected(self):
        with pytest.raises(ValueError, match='all operators or all kets'):
            measure(basis(2, 0), basis(2, 0))
        with pytest.raises(ValueError, match='all operators or all kets'):
            measurement_statistics(basis(2, 0), basis(2, 0))

    def test_measurement_statistics_povm_incomplete_ket_set(self):
        with pytest.raises(ValueError, match='must sum to identity'):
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
        states, probs = measurement_statistics_povm(basis(2, 0), [basis(2, 0), basis(2, 1)])
        assert probs == pytest.approx([1.0, 0.0])
        _assert_states_close(states[0], basis(2, 0))
        assert states[1] is None
        with pytest.raises(ValueError, match='must sum to identity'):
            measurement_statistics_povm(basis(2, 0), [basis(2, 0)])
        with pytest.raises(ValueError, match='must sum to identity'):
            measurement_statistics_povm(basis(2, 0), [np.sqrt(2) * basis(2, 0)])
        with pytest.raises(ValueError, match='must sum to identity'):
            measurement_statistics_povm(basis(2, 0), [basis(2, 0) / np.sqrt(2), basis(2, 1) / np.sqrt(2)])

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
        assert all((p == pytest.approx(1 / 3, abs=1e-10) for p in probs))

    def test_probability_equal_to_tol_is_kept(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        ops = [basis(2, 0).proj(), basis(2, 1).proj()]
        _, probs = measurement_statistics_povm(psi, ops, tol=0.4)
        assert probs == pytest.approx([0.5, 0.5])
        _, probs = measurement_statistics_povm(psi, ops, tol=0.5000001)
        assert probs == [0.0, 0.0]

    def test_observable_probability_equal_to_tol_is_kept(self):
        psi = basis(2, 0)
        values, projectors, probs = measurement_statistics_observable(psi, sigmax(), tol=0.4)
        assert len(values) == 2
        assert probs == pytest.approx([0.5, 0.5])
        values, projectors, probs = measurement_statistics_observable(psi, sigmax(), tol=0.5000001)
        assert values == []
        assert projectors == []
        assert probs == []

    def test_complex_hermitian_observable(self):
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
        with pytest.raises(TypeError, match='non-hermitian density matrix'):
            measurement_statistics_povm(dm, ops)
        _, probs = measurement_statistics_povm(dm, ops, tol=1e-09)
        assert probs == pytest.approx([0.5, 0.5])
        with pytest.raises(TypeError, match='non-hermitian density matrix'):
            measurement_statistics_observable(dm, sigmaz())
        values, _, probs = measurement_statistics_observable(dm, sigmaz(), tol=1e-09)
        assert values == pytest.approx([-1.0, 1.0])
        assert probs == pytest.approx([0.5, 0.5])

    def test_observable_groups_use_mean_eigenvalue(self):
        H = Qobj(np.diag([0.0, 0.5, 1.0, 3.0]), dims=[[2, 2], [2, 2]])
        psi = (basis([2, 2], [0, 0]) + basis([2, 2], [0, 1]) + basis([2, 2], [1, 0])).unit()
        values, projectors, probs = measurement_statistics_observable(psi, H, tol=0.6)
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
        bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
        ops = [tensor(basis(2, 0).proj(), qeye(2)), tensor(basis(2, 1).proj(), qeye(2))]
        states, probs = measurement_statistics_povm(bell, ops)
        assert probs == pytest.approx([0.5, 0.5])
        _assert_states_close(states[0], tensor(basis(2, 0), basis(2, 0)))
        _assert_states_close(states[1], tensor(basis(2, 1), basis(2, 1)))
        values, projectors, probs_obs = measurement_statistics_observable(bell, tensor(sigmaz(), qeye(2)))
        assert values == pytest.approx([-1.0, 1.0])
        assert probs_obs == pytest.approx([0.5, 0.5])

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, expect, ket2dm, qeye, qeye_like, sigmax, sigmay, sigmaz, settings, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _rand_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U)

def _phase_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi.reshape(-1, 1), dims=[[2], [1]])

def test_qsc_r1_povm_dm_complex_mixed_s1_1():
    """POVM on a complex non-diagonal density matrix."""
    rho = _rand_dm(2, seed=11)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    rho_m = rho.full()
    p0 = np.real(rho_m[0, 0])
    p1 = np.real(rho_m[1, 1])
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    P0 = basis(2, 0).proj().full()
    P1 = basis(2, 1).proj().full()
    np.testing.assert_allclose(states[0].full(), P0 @ rho_m @ P0 / p0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[1].full(), P1 @ rho_m @ P1 / p1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_zero_probability_returns_none_s1_2():
    """Zero-probability POVM outcome yields None collapsed state and 0 prob."""
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj(), 0 * qeye(2)]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [1.0, 0.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[0] is not None
    assert states[1] is None
    assert states[2] is None

def test_qsc_r1_povm_non_identity_sum_raises_s1_3():
    """POVM operators not summing to identity raise ValueError."""
    psi = _phase_ket()
    ops = [basis(2, 0).proj(), 0.5 * basis(2, 1).proj()]
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(psi, ops)

def test_qsc_r1_povm_non_hermitian_dm_raises_s1_4():
    """Non-Hermitian density matrix triggers TypeError in POVM statistics."""
    bad = Qobj(np.array([[0.5, 0.1j], [0.0, 0.5 + 0.2j]]))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError, match='non-hermitian'):
        measurement_statistics_povm(bad, ops)

def test_qsc_r1_observable_complex_offdiag_observable_s1_5():
    """Observable with complex off-diagonal entries (sigmay) on complex ket."""
    psi = _phase_ket()
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    exp_y = 2 * 0.6 * 0.8 * np.sin(np.pi / 3)
    p_plus = (1 + exp_y) / 2
    p_minus = (1 - exp_y) / 2
    np.testing.assert_allclose(sorted(probs), sorted([p_plus, p_minus]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    Psum = projectors[0].full() + projectors[1].full()
    np.testing.assert_allclose(Psum, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_degenerate_eigenspace_s1_6():
    """Degenerate observable: eigenvalues grouped, projector is subspace."""
    psi = _phase_ket()
    op = Qobj(np.diag([0.0, 0.0, 1.0]))
    psi3 = Qobj(np.array([0.5, 0.5j, np.sqrt(0.5)]).reshape(-1, 1), dims=[[3], [1]])
    values, projectors, probs = measurement_statistics_observable(psi3, op)
    np.testing.assert_allclose(values, [0.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-06, atol=1e-07)
    P0 = np.diag([1.0, 1.0, 0.0])
    P1 = np.diag([0.0, 0.0, 1.0])
    np.testing.assert_allclose(projectors[0].full(), P0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[1].full(), P1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_non_hermitian_dm_raises_s1_7():
    """Non-Hermitian density matrix raises TypeError in observable statistics."""
    bad = Qobj(np.array([[0.5, 0.1j], [0.0, 0.5 + 0.2j]]))
    with pytest.raises(TypeError, match='non-hermitian'):
        measurement_statistics_observable(bad, sigmaz())

def test_qsc_r1_observable_zero_probability_skipped_s1_8():
    """Outcomes with zero probability are omitted from statistics."""
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    np.testing.assert_allclose(values, [1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-06, atol=1e-07)
    assert len(projectors) == 1

def test_qsc_r1_measure_observable_dm_collapse_s1_9():
    """measure_observable collapses a density matrix onto a projector."""
    np.random.seed(1)
    rho = _rand_dm(2, seed=17)
    val, state = measure_observable(rho, sigmaz())
    assert val in (1.0, -1.0)
    P = basis(2, 0).proj().full() if val == 1.0 else basis(2, 1).proj().full()
    np.testing.assert_allclose(state.full(), P, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_dispatch_s1_10():
    """measurement_statistics dispatches based on ops type."""
    psi = _phase_ket()
    vals, projs, probs = measurement_statistics(psi, sigmaz())
    np.testing.assert_allclose(sorted(vals), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    states, probs2 = measurement_statistics(psi, [basis(2, 0).proj(), basis(2, 1).proj()])
    np.testing.assert_allclose(probs2, [0.36, 0.64], rtol=1e-06, atol=1e-07)

def test_qsc_r1_entangled_2qubit_observable_s1_11():
    """Entangled 2-qubit state with complex phase, observable on qubit 0."""
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    op = tensor(sigmaz(), qeye(2))
    values, projectors, probs = measurement_statistics_observable(ket, op)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-06, atol=1e-07)

def test_qsc_r1_entangled_2qubit_povm_bell_s1_12():
    """Bell-basis POVM on entangled state: exact probabilities."""
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    b00 = np.array([1, 0, 0, 1]) / np.sqrt(2)
    b01 = np.array([1, 0, 0, -1]) / np.sqrt(2)
    b10 = np.array([0, 1, 1, 0]) / np.sqrt(2)
    b11 = np.array([0, 1, -1, 0]) / np.sqrt(2)
    ops = [Qobj(np.outer(b, b.conj()), dims=[[2, 2], [2, 2]]) for b in (b00, b01, b10, b11)]
    states, probs = measurement_statistics_povm(ket, ops)
    psi_v = psi
    ref_probs = [abs(np.vdot(b, psi_v)) ** 2 for b in (b00, b01, b10, b11)]
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_asymmetric_2qubit_observable_s1_13():
    """Asymmetric 2-qubit observable (different ops on qubit 0 vs 1)."""
    psi = np.array([0.5, 0.5j, 0.5, 0.5 * np.exp(1j * np.pi / 4)])
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    op = tensor(sigmaz(), sigmax())
    values, projectors, probs = measurement_statistics_observable(ket, op)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    exp_val = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(exp_val, expect(op, ket), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_local_unitary_covariance_s1_14():
    """POVM statistics covariant under local unitary conjugation."""
    rho = _rand_dm(2, seed=23)
    V = _rand_unitary(2, seed=29)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    rho2 = V * rho * V.dag()
    ops2 = [V * op * V.dag() for op in ops]
    states2, probs2 = measurement_statistics_povm(rho2, ops2)
    np.testing.assert_allclose(probs, probs2, rtol=1e-06, atol=1e-07)
    for s1, s2 in zip(states, states2):
        np.testing.assert_allclose(s2.full(), (V * s1 * V.dag()).full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_local_unitary_covariance_s1_15():
    """Observable statistics covariant under unitary conjugation."""
    rho = _rand_dm(2, seed=31)
    V = _rand_unitary(2, seed=37)
    op = sigmay()
    vals, projs, probs = measurement_statistics_observable(rho, op)
    rho2 = V * rho * V.dag()
    op2 = V * op * V.dag()
    vals2, projs2, probs2 = measurement_statistics_observable(rho2, op2)
    np.testing.assert_allclose(sorted(vals), sorted(vals2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(probs), sorted(probs2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_conjugation_equivariance_s1_16():
    """POVM statistics on rho* with ops* equals conjugate of original."""
    rho = _rand_dm(2, seed=41)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    rho_c = Qobj(rho.full().conj())
    ops_c = [Qobj(op.full().conj()) for op in ops]
    states_c, probs_c = measurement_statistics_povm(rho_c, ops_c)
    np.testing.assert_allclose(probs_c, probs, rtol=1e-06, atol=1e-07)
    for s, sc in zip(states, states_c):
        np.testing.assert_allclose(sc.full(), s.full().conj(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_custom_tol_drops_small_probability_s1_17():
    """Custom tol drops outcomes below threshold."""
    psi = Qobj(np.array([np.sqrt(1 - 1e-10), np.sqrt(1e-10)]).reshape(-1, 1), dims=[[2], [1]])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-06)
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[1] is None

def test_qsc_r1_observable_custom_tol_groups_close_eigenvalues_s1_18():
    """Custom tol groups eigenvalues closer than tol into one outcome."""
    psi = _phase_ket()
    op = Qobj(np.diag([0.0, 1e-09]))
    values, projectors, probs = measurement_statistics_observable(psi, op, tol=1e-06)
    assert len(values) == 1
    np.testing.assert_allclose(probs, [1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_d3_complex_s1_19():
    """POVM on d=3 complex mixed state."""
    rho = _rand_dm(3, seed=43)
    ops = [basis(3, i).proj() for i in range(3)]
    states, probs = measurement_statistics_povm(rho, ops)
    rho_m = rho.full()
    ref_probs = [np.real(rho_m[i, i]) for i in range(3)]
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_d4_complex_s1_20():
    """Observable statistics on d=4 complex mixed state."""
    rho = _rand_dm(4, seed=47)
    op = Qobj(np.diag([1.0, -1.0, 2.0, -2.0]))
    values, projectors, probs = measurement_statistics_observable(rho, op)
    rho_m = rho.full()
    ref_probs = [np.real(rho_m[i, i]) for i in range(4)]
    np.testing.assert_allclose(sorted(probs), sorted(ref_probs), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_custom_tol_s1_21():
    """measure_observable respects custom tol."""
    np.random.seed(5)
    psi = _phase_ket()
    val, state = measure_observable(psi, sigmaz(), tol=1e-06)
    assert val in (1.0, -1.0)
    assert state.isket

def test_qsc_r1_measure_povm_custom_tol_s1_22():
    """measure_povm respects custom tol."""
    np.random.seed(6)
    psi = _phase_ket()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops, tol=1e-06)
    assert idx in (0, 1)
    assert state is not None

def test_qsc_r1_measure_observable_degenerate_s1_23():
    """measure_observable on degenerate observable collapses to subspace."""
    np.random.seed(7)
    psi3 = Qobj(np.array([0.5, 0.5j, np.sqrt(0.5)]).reshape(-1, 1), dims=[[3], [1]])
    op = Qobj(np.diag([0.0, 0.0, 1.0]))
    val, state = measure_observable(psi3, op)
    assert val in (0.0, 1.0)
    if val == 0.0:
        v = state.full().ravel()
        np.testing.assert_allclose(v[2], 0.0, atol=1e-07)
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, rtol=1e-06, atol=1e-07)
    else:
        np.testing.assert_allclose(state.full(), basis(3, 2).full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_dm_s1_24():
    """measure_povm on density matrix returns index and collapsed dm."""
    np.random.seed(8)
    rho = _rand_dm(2, seed=53)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx in (0, 1)
    assert state.isoper
    P = basis(2, 0).proj().full() if idx == 0 else basis(2, 1).proj().full()
    np.testing.assert_allclose(state.full(), P, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, expect, ket2dm, qeye, qeye_like, sigmax, sigmay, sigmaz, settings, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _rand_dm_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _rand_unitary_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U)

def _phase_ket_s2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi.reshape(-1, 1), dims=[[2], [1]])

def _as_projector(state):
    """Return the rank-1 projector for a collapsed state (ket or dm)."""
    arr = state.full()
    if arr.shape[1] == 1:
        v = arr.ravel()
        return np.outer(v, v.conj())
    return arr

def test_qsc_r1_povm_ket_complex_phase_projectors_s2_1():
    """POVM on a complex-phase ket: probabilities and collapsed states."""
    psi = _phase_ket_s2()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    p0 = abs(0.6) ** 2
    p1 = abs(0.8 * np.exp(1j * np.pi / 3)) ** 2
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_as_projector(states[0]), basis(2, 0).proj().full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_as_projector(states[1]), basis(2, 1).proj().full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_ket_rank1_ops_are_squared_s2_2():
    """When ops are kets, measurement_statistics_povm squares them (E = |v><v|)."""
    psi = _phase_ket_s2()
    U = _rand_unitary_s2(2, seed=7)
    kets = [Qobj(U.full()[:, i].reshape(-1, 1), dims=[[2], [1]]) for i in range(2)]
    states, probs = measurement_statistics_povm(psi, kets)
    psi_v = psi.full().ravel()
    ref_probs = [abs(np.vdot(k.full().ravel(), psi_v)) ** 2 for k in kets]
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st, k in zip(states, kets):
        kv = k.full().ravel()
        ref = np.outer(kv, kv.conj())
        np.testing.assert_allclose(_as_projector(st), ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_complex_phase_ket_s2_3():
    """Observable statistics on complex-phase ket with sigmaz."""
    psi = _phase_ket_s2()
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    order = np.argsort(values)
    values = np.asarray(values)[order]
    probs = np.asarray(probs)[order]
    projectors = [projectors[i] for i in order]
    np.testing.assert_allclose(values, [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs, [0.64, 0.36], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), basis(2, 1).proj().full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[1].full(), basis(2, 0).proj().full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_dm_complex_s2_4():
    """Observable statistics on complex mixed density matrix."""
    rho = _rand_dm_s2(2, seed=13)
    values, projectors, probs = measurement_statistics_observable(rho, sigmaz())
    order = np.argsort(values)
    values = np.asarray(values)[order]
    probs = np.asarray(probs)[order]
    rho_m = rho.full()
    p0 = np.real(rho_m[0, 0])
    p1 = np.real(rho_m[1, 1])
    np.testing.assert_allclose(probs, [p1, p0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, [-1.0, 1.0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_ket_collapse_s2_5():
    """measure_observable collapses a ket onto an eigenstate."""
    np.random.seed(0)
    psi = _phase_ket_s2()
    val, state = measure_observable(psi, sigmaz())
    assert val in (1.0, -1.0)
    if val == 1.0:
        ref = basis(2, 0).full()
    else:
        ref = basis(2, 1).full()
    np.testing.assert_allclose(_as_projector(state), np.outer(ref.ravel(), ref.ravel().conj()), rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, expect, ket2dm, qeye, qeye_like, sigmax, sigmay, sigmaz, settings, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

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

def _povm_from_unitary(U):
    """Build a rank-1 POVM from the rows of a unitary: E_i = |u_i><u_i|."""
    d = U.shape[0]
    data = U.full()
    ops = []
    for i in range(d):
        v = data[i, :].reshape(d, 1)
        ops.append(Qobj(v @ v.conj().T, dims=[[d], [d]]))
    return ops

def test_qsc_r2_verify_input_accepts_ket_and_dm_s3_1():
    from qutip.measurement import _verify_input
    op = sigmaz()
    ket = _complex_ket(seed=1, d=2)
    rho = _complex_rho(seed=2, d=2)
    assert _verify_input(op, ket) is None
    assert _verify_input(op, rho) is None

def test_qsc_r2_verify_input_type_errors_s3_2():
    from qutip.measurement import _verify_input
    ket = _complex_ket(seed=1, d=2)
    rho = _complex_rho(seed=2, d=2)
    with pytest.raises(TypeError):
        _verify_input(np.eye(2), ket)
    with pytest.raises(TypeError):
        _verify_input(sigmaz(), np.eye(2))

def test_qsc_r2_verify_input_value_errors_s3_3():
    from qutip.measurement import _verify_input
    ket = _complex_ket(seed=1, d=2)
    rho = _complex_rho(seed=2, d=2)
    with pytest.raises(ValueError):
        _verify_input(ket, ket)
    bra = ket.dag()
    with pytest.raises(ValueError):
        _verify_input(sigmaz(), bra)
    ket3 = _complex_ket(seed=3, d=3)
    with pytest.raises(ValueError):
        _verify_input(sigmaz(), ket3)
    rho3 = _complex_rho(seed=4, d=3)
    with pytest.raises(ValueError):
        _verify_input(sigmaz(), rho3)

def test_qsc_r2_povm_statistics_ket_exact_s3_4():
    ket = _complex_ket(seed=5, d=2)
    U = _complex_unitary(seed=6, d=2)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(ket, ops)
    psi = ket.full().ravel()
    Udata = U.full()
    expected_probs = []
    expected_states = []
    for i in range(2):
        v = Udata[i, :]
        amp = np.vdot(v, psi)
        p = abs(amp) ** 2
        expected_probs.append(p)
        expected_states.append(v * amp / np.sqrt(p))
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    assert abs(sum(probs) - 1.0) < 1e-07
    for st, ref in zip(states, expected_states):
        assert st is not None
        np.testing.assert_allclose(st.full().ravel(), ref, rtol=1e-06, atol=1e-07)
        assert abs(st.norm() - 1.0) < 1e-07

def test_qsc_r2_povm_statistics_dm_exact_s3_5():
    rho = _complex_rho(seed=7, d=2)
    U = _complex_unitary(seed=8, d=2)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(rho, ops)
    R = rho.full()
    Udata = U.full()
    expected_probs = []
    expected_states = []
    for i in range(2):
        v = Udata[i, :].reshape(2, 1)
        E = v @ v.conj().T
        st = E @ R @ E.conj().T
        p = np.real(np.trace(st))
        expected_probs.append(p)
        expected_states.append(st / p)
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    assert abs(sum(probs) - 1.0) < 1e-07
    for st, ref in zip(states, expected_states):
        assert st is not None
        np.testing.assert_allclose(st.full(), ref, rtol=1e-06, atol=1e-07)
        assert abs(st.tr() - 1.0) < 1e-07

def test_qsc_r2_povm_statistics_ket_ops_are_kets_s3_6():
    """When ops are kets, they are converted to projectors internally."""
    ket = _complex_ket(seed=9, d=2)
    U = _complex_unitary(seed=10, d=2)
    Udata = U.full()
    ket_ops = [Qobj(Udata[i, :].reshape(2, 1), dims=[[2], [1]]) for i in range(2)]
    states, probs = measurement_statistics_povm(ket, ket_ops)
    assert abs(sum(probs) - 1.0) < 1e-07
    for st in states:
        assert st is not None
        assert abs(st.norm() - 1.0) < 1e-07

def test_qsc_r2_povm_statistics_zero_probability_returns_none_s3_7():
    ket = basis(2, 0)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics_povm(ket, ops)
    np.testing.assert_allclose(probs, [1.0, 0.0], atol=1e-07)
    assert states[0] is not None
    assert states[1] is None

def test_qsc_r2_povm_statistics_not_identity_raises_s3_8():
    ket = _complex_ket(seed=11, d=2)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 0))]
    with pytest.raises(ValueError):
        measurement_statistics_povm(ket, ops)

def test_qsc_r2_observable_statistics_degenerate_grouping_s3_9():
    """Degenerate eigenvalues should be grouped into a single projector."""
    op = Qobj(np.diag([0.0, 0.0, 1.0]), dims=[[3], [3]])
    ket = _complex_ket(seed=14, d=3)
    values, projectors, probs = measurement_statistics_observable(ket, op)
    assert len(values) == 2
    np.testing.assert_allclose(sorted(values), [0.0, 1.0], atol=1e-07)
    assert abs(sum(probs) - 1.0) < 1e-07
    for P, v in zip(projectors, values):
        if abs(v) < 1e-07:
            assert abs(np.trace(P.full()) - 2.0) < 1e-06
        else:
            assert abs(np.trace(P.full()) - 1.0) < 1e-06

def test_qsc_r2_measure_observable_dm_collapse_s3_10():
    np.random.seed(42)
    rho = _complex_rho(seed=16, d=2)
    op = sigmaz()
    val, state = measure_observable(rho, op)
    assert val in (-1.0, 1.0)
    R = state.full()
    np.testing.assert_allclose(R[0, 1], 0.0, atol=1e-07)
    np.testing.assert_allclose(R[1, 0], 0.0, atol=1e-07)
    assert abs(np.trace(R) - 1.0) < 1e-07

def test_qsc_r2_measure_povm_ket_collapse_s3_11():
    np.random.seed(42)
    ket = _complex_ket(seed=17, d=2)
    U = _complex_unitary(seed=18, d=2)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(ket, ops)
    assert idx in (0, 1)
    assert state is not None
    assert abs(state.norm() - 1.0) < 1e-07
    v = U.full()[idx, :]
    overlap = abs(np.vdot(v, state.full().ravel()))
    assert abs(overlap - 1.0) < 1e-06

def test_qsc_r2_measure_povm_dm_collapse_s3_12():
    np.random.seed(42)
    rho = _complex_rho(seed=19, d=2)
    U = _complex_unitary(seed=20, d=2)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(rho, ops)
    assert idx in (0, 1)
    assert state is not None
    assert abs(state.tr() - 1.0) < 1e-07

def test_qsc_r2_dispatch_measurement_statistics_observable_s3_13():
    ket = _complex_ket(seed=21, d=2)
    op = sigmaz()
    res_dispatch = measurement_statistics(ket, op)
    res_direct = measurement_statistics_observable(ket, op)
    for a, b in zip(res_dispatch, res_direct):
        if isinstance(a, list):
            for x, y in zip(a, b):
                if isinstance(x, Qobj):
                    np.testing.assert_allclose(x.full(), y.full(), atol=1e-07)
                else:
                    np.testing.assert_allclose(x, y, atol=1e-07)
        else:
            np.testing.assert_allclose(a, b, atol=1e-07)

def test_qsc_r2_dispatch_measurement_statistics_povm_s3_14():
    ket = _complex_ket(seed=22, d=2)
    U = _complex_unitary(seed=23, d=2)
    ops = _povm_from_unitary(U)
    res_dispatch = measurement_statistics(ket, ops)
    res_direct = measurement_statistics_povm(ket, ops)
    for a, b in zip(res_dispatch, res_direct):
        if isinstance(a, list):
            for x, y in zip(a, b):
                if isinstance(x, Qobj):
                    np.testing.assert_allclose(x.full(), y.full(), atol=1e-07)
                else:
                    np.testing.assert_allclose(x, y, atol=1e-07)
        else:
            np.testing.assert_allclose(a, b, atol=1e-07)

def test_qsc_r2_dispatch_measure_observable_s3_15():
    np.random.seed(42)
    ket = _complex_ket(seed=24, d=2)
    op = sigmaz()
    val, state = measure(ket, op)
    assert val in (-1.0, 1.0)
    assert abs(state.norm() - 1.0) < 1e-07

def test_qsc_r2_dispatch_measure_povm_s3_16():
    np.random.seed(42)
    ket = _complex_ket(seed=25, d=2)
    U = _complex_unitary(seed=26, d=2)
    ops = _povm_from_unitary(U)
    idx, state = measure(ket, ops)
    assert idx in (0, 1)
    assert state is not None
    assert abs(state.norm() - 1.0) < 1e-07

def test_qsc_r2_povm_statistics_sum_to_identity_invariant_s3_17():
    """For any complete POVM, probabilities sum to 1 for both ket and dm."""
    ket = _complex_ket(seed=27, d=3)
    rho = _complex_rho(seed=28, d=3)
    U = _complex_unitary(seed=29, d=3)
    ops = _povm_from_unitary(U)
    _, probs_ket = measurement_statistics_povm(ket, ops)
    _, probs_dm = measurement_statistics_povm(rho, ops)
    assert abs(sum(probs_ket) - 1.0) < 1e-07
    assert abs(sum(probs_dm) - 1.0) < 1e-07

def test_qsc_r2_observable_statistics_matches_expectation_s3_18():
    """Weighted sum of eigenvalues equals <op>."""
    ket = _complex_ket(seed=30, d=2)
    op = sigmaz()
    values, _, probs = measurement_statistics_observable(ket, op)
    weighted = sum((v * p for v, p in zip(values, probs)))
    expected = expect(op, ket)
    np.testing.assert_allclose(weighted, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_statistics_dm_matches_expectation_s3_19():
    rho = _complex_rho(seed=31, d=2)
    op = sigmaz()
    values, _, probs = measurement_statistics_observable(rho, op)
    weighted = sum((v * p for v, p in zip(values, probs)))
    expected = expect(op, rho)
    np.testing.assert_allclose(weighted, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_statistics_ket_dm_consistency_s3_20():
    """POVM statistics on ket and its density matrix should agree."""
    ket = _complex_ket(seed=32, d=2)
    rho = ket2dm(ket)
    U = _complex_unitary(seed=33, d=2)
    ops = _povm_from_unitary(U)
    states_ket, probs_ket = measurement_statistics_povm(ket, ops)
    states_dm, probs_dm = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-06, atol=1e-07)
    for sk, sd in zip(states_ket, states_dm):
        if sk is not None:
            np.testing.assert_allclose(ket2dm(sk).full(), sd.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_statistics_ket_dm_consistency_s3_21():
    ket = _complex_ket(seed=34, d=2)
    rho = ket2dm(ket)
    op = sigmaz()
    v_k, _, p_k = measurement_statistics_observable(ket, op)
    v_d, _, p_d = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(v_k, v_d, atol=1e-07)
    np.testing.assert_allclose(p_k, p_d, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_roundtrip_consistency_s3_22():
    """measure_observable result should be consistent with statistics."""
    np.random.seed(42)
    ket = _complex_ket(seed=35, d=2)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(ket, op)
    val, state = measure_observable(ket, op)
    assert any((abs(val - v) < 1e-07 for v in values))
    assert abs(state.norm() - 1.0) < 1e-07

def test_qsc_r2_measure_povm_roundtrip_consistency_s3_23():
    np.random.seed(42)
    ket = _complex_ket(seed=36, d=2)
    U = _complex_unitary(seed=37, d=2)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(ket, ops)
    idx, state = measure_povm(ket, ops)
    assert 0 <= idx < len(states)
    assert state is not None
    np.testing.assert_allclose(state.full(), states[idx].full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_statistics_two_qubit_s3_24():
    """Two-qubit observable statistics with tensor product structure."""
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(4, 1), dims=[[2, 2], [1, 1]])
    op = tensor(sigmaz(), sigmaz())
    values, projectors, probs = measurement_statistics_observable(ket, op)
    assert len(values) == 1
    np.testing.assert_allclose(values, [1.0], atol=1e-07)
    np.testing.assert_allclose(probs, [1.0], atol=1e-07)

def test_qsc_r2_povm_statistics_custom_tol_s3_25():
    ket = basis(2, 0)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics_povm(ket, ops, tol=0.001)
    np.testing.assert_allclose(probs, [1.0, 0.0], atol=1e-07)
    assert states[1] is None

def test_qsc_r2_observable_statistics_non_commuting_observables_s3_26():
    """Statistics for X and Z on the same complex ket."""
    ket = _complex_ket(seed=38, d=2)
    vx, _, px = measurement_statistics_observable(ket, sigmax())
    vz, _, pz = measurement_statistics_observable(ket, sigmaz())
    assert abs(sum(px) - 1.0) < 1e-07
    assert abs(sum(pz) - 1.0) < 1e-07
    np.testing.assert_allclose(sum((v * p for v, p in zip(vx, px))), expect(sigmax(), ket), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum((v * p for v, p in zip(vz, pz))), expect(sigmaz(), ket), rtol=1e-06, atol=1e-07)
