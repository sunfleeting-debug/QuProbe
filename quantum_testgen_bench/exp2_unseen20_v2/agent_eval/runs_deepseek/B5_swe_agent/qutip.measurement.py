"""Deterministic pytest unit tests for qutip.measurement."""

import numpy as np
import pytest

from qutip import (
    Qobj, basis, sigmax, sigmaz, ket2dm, qeye, tensor, expect,
)
from qutip.measurement import (
    measurement_statistics_povm,
    measurement_statistics_observable,
    measure_observable,
    measure_povm,
    measurement_statistics,
    measure,
    _verify_input,
    _measurement_statistics_povm_ket,
    _measurement_statistics_povm_dm,
)


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(1234)


# ---------------------------------------------------------------------------
# _verify_input
# ---------------------------------------------------------------------------

def test_verify_input_op_not_qobj():
    with pytest.raises(TypeError, match="op must be a Qobj"):
        _verify_input("not a qobj", basis(2, 0))


def test_verify_input_op_not_oper():
    with pytest.raises(ValueError, match="op must be all operators"):
        _verify_input(basis(2, 0), basis(2, 0))


def test_verify_input_state_not_qobj():
    with pytest.raises(TypeError, match="state must be a Qobj"):
        _verify_input(qeye(2), "not a qobj")


def test_verify_input_ket_dims_mismatch():
    with pytest.raises(ValueError, match="compatible when state is a ket"):
        _verify_input(qeye(3), basis(2, 0))


def test_verify_input_dm_dims_mismatch():
    with pytest.raises(ValueError, match="dims should match"):
        _verify_input(qeye(3), ket2dm(basis(2, 0)))


def test_verify_input_state_bad_type():
    # A Qobj that is neither ket nor oper (e.g. a bra).
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match="state must be a ket or a density matrix"):
        _verify_input(qeye(2), bra)


def test_verify_input_valid_ket():
    _verify_input(qeye(2), basis(2, 0))


def test_verify_input_valid_dm():
    _verify_input(qeye(2), ket2dm(basis(2, 0)))


# ---------------------------------------------------------------------------
# measurement_statistics_observable
# ---------------------------------------------------------------------------

def test_observable_eigenstate_ket():
    values, projectors, probs = measurement_statistics_observable(
        basis(2, 0), sigmaz())
    assert values == [1.0]
    assert probs == [1.0]
    assert len(projectors) == 1
    assert projectors[0].isherm


def test_observable_superposition_ket():
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(
        state, sigmaz())
    assert sorted(values) == [-1.0, 1.0]
    assert np.isclose(sum(probs), 1.0)
    assert all(np.isclose(p, 0.5) for p in probs)


def test_observable_density_matrix():
    state = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    values, projectors, probs = measurement_statistics_observable(
        state, sigmaz())
    assert np.isclose(sum(probs), 1.0)
    assert all(np.isclose(p, 0.5) for p in probs)


def test_observable_degenerate_eigenvalues():
    # Identity has a doubly degenerate eigenvalue -> single projector.
    values, projectors, probs = measurement_statistics_observable(
        basis(2, 0), qeye(2))
    assert len(values) == 1
    assert np.isclose(values[0], 1.0)
    assert np.isclose(probs[0], 1.0)
    assert len(projectors) == 1


def test_observable_zero_probability_dropped():
    # State orthogonal to one eigenstate -> that outcome dropped.
    values, projectors, probs = measurement_statistics_observable(
        basis(2, 0), sigmaz())
    assert len(values) == 1
    assert values[0] == 1.0


def test_observable_tol_drops_small():
    state = (np.sqrt(1 - 1e-6) * basis(2, 0)
             + np.sqrt(1e-6) * basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(
        state, sigmaz(), tol=1e-3)
    assert len(values) == 1
    assert values[0] == 1.0


def test_observable_invalid_op():
    with pytest.raises(TypeError):
        measurement_statistics_observable(basis(2, 0), "bad")


def test_observable_invalid_state():
    with pytest.raises(TypeError):
        measurement_statistics_observable("bad", sigmaz())


def test_observable_nonhermitian_dm_raises():
    # Non-hermitian density matrix -> complex probability -> TypeError.
    dm = Qobj(np.array([[0.5, 0.5j], [0.0, 0.5]]), dims=[[2], [2]])
    with pytest.raises(TypeError, match="non-hermitian"):
        measurement_statistics_observable(dm, sigmax())


# ---------------------------------------------------------------------------
# measurement_statistics_povm
# ---------------------------------------------------------------------------

def test_povm_projectors_ket():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(basis(2, 0), ops)
    assert np.isclose(probs[0], 1.0)
    assert probs[1] == 0.0
    assert states[1] is None
    assert states[0] is not None


def test_povm_kets_as_ops():
    ops = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(basis(2, 0), ops)
    assert np.isclose(probs[0], 1.0)
    assert probs[1] == 0.0


def test_povm_density_matrix():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(ket2dm(basis(2, 0)), ops)
    assert np.isclose(probs[0], 1.0)
    assert probs[1] == 0.0
    assert states[0].isoper


def test_povm_superposition():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(state, ops)
    assert np.isclose(sum(probs), 1.0)
    assert all(np.isclose(p, 0.5) for p in probs)


def test_povm_not_summing_to_identity():
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError, match="sum to identity"):
        measurement_statistics_povm(basis(2, 0), ops)


def test_povm_invalid_op():
    # A non-Qobj op fails the isket check before _verify_input.
    with pytest.raises(AttributeError):
        measurement_statistics_povm(basis(2, 0), ["bad"])


def test_povm_invalid_op_qobj_ket():
    # A ket op with incompatible dims is caught by _verify_input.
    with pytest.raises(ValueError):
        measurement_statistics_povm(basis(2, 0), [basis(3, 0)])


def test_povm_tol():
    state = (np.sqrt(1 - 1e-6) * basis(2, 0)
             + np.sqrt(1e-6) * basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(state, ops, tol=1e-3)
    assert probs[1] == 0.0
    assert states[1] is None


def test_povm_nonhermitian_dm_raises():
    dm = Qobj(np.array([[0.5, 0.5j], [0.0, 0.5]]), dims=[[2], [2]])
    op = (basis(2, 0) + basis(2, 1)).unit().proj()
    ops = [op, qeye(2) - op]
    with pytest.raises(TypeError, match="non-hermitian"):
        measurement_statistics_povm(dm, ops)


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------

def test_internal_povm_ket():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = _measurement_statistics_povm_ket(basis(2, 0), ops)
    assert np.isclose(probs[0], 1.0)
    assert states[1] is None


def test_internal_povm_dm():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = _measurement_statistics_povm_dm(ket2dm(basis(2, 0)), ops)
    assert np.isclose(probs[0], 1.0)
    assert states[1] is None


# ---------------------------------------------------------------------------
# measure_observable
# ---------------------------------------------------------------------------

def test_measure_observable_deterministic_ket():
    val, state = measure_observable(basis(2, 0), sigmaz())
    assert np.isclose(val, 1.0)
    assert state.isket
    assert np.isclose(abs(state.overlap(basis(2, 0))), 1.0)


def test_measure_observable_deterministic_dm():
    val, state = measure_observable(ket2dm(basis(2, 0)), sigmaz())
    assert np.isclose(val, 1.0)
    assert state.isoper


def test_measure_observable_superposition_returns_eigenvalue():
    state = (basis(2, 0) + basis(2, 1)).unit()
    val, new = measure_observable(state, sigmaz())
    assert val in (1.0, -1.0)
    assert new.isket


def test_measure_observable_statistics():
    state = (basis(2, 0) + basis(2, 1)).unit()
    results = [measure_observable(state, sigmaz())[0] for _ in range(200)]
    assert set(results) <= {1.0, -1.0}
    assert 0.3 < np.mean(np.array(results) == 1.0) < 0.7


# ---------------------------------------------------------------------------
# measure_povm
# ---------------------------------------------------------------------------

def test_measure_povm_deterministic():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(basis(2, 0), ops)
    assert idx == 0
    assert state is not None


def test_measure_povm_statistics():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idxs = [measure_povm(state, ops)[0] for _ in range(200)]
    assert set(idxs) <= {0, 1}
    assert 0.3 < np.mean(np.array(idxs) == 0) < 0.7


# ---------------------------------------------------------------------------
# dispatch functions
# ---------------------------------------------------------------------------

def test_measurement_statistics_dispatch_observable():
    res = measurement_statistics(basis(2, 0), sigmaz())
    assert len(res) == 3


def test_measurement_statistics_dispatch_povm():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    res = measurement_statistics(basis(2, 0), ops)
    assert len(res) == 2


def test_measure_dispatch_observable():
    val, state = measure(basis(2, 0), sigmaz())
    assert np.isclose(val, 1.0)


def test_measure_dispatch_povm():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(basis(2, 0), ops)
    assert idx == 0


# ---------------------------------------------------------------------------
# Additional edge cases / invariants
# ---------------------------------------------------------------------------

def test_povm_general_nonprojective():
    # A genuine (non-projective) POVM that sums to identity.
    M0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.5]]), dims=[[2], [2]])
    M1 = Qobj(np.array([[0.0, 0.0], [0.0, np.sqrt(0.75)]]), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(basis(2, 0), [M0, M1])
    assert np.isclose(probs[0], 1.0)
    assert probs[1] == 0.0
    assert states[1] is None


def test_povm_tensor_dims():
    psi = tensor(basis(2, 0), basis(2, 0))
    ops = [tensor(basis(2, 0).proj(), qeye(2)),
           tensor(basis(2, 1).proj(), qeye(2))]
    states, probs = measurement_statistics_povm(psi, ops)
    assert np.isclose(probs[0], 1.0)
    assert probs[1] == 0.0


def test_povm_probabilities_sum_to_one():
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    _, probs = measurement_statistics_povm(state, ops)
    assert np.isclose(sum(probs), 1.0)


def test_povm_collapsed_state_normalized():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(state, ops)
    for s in states:
        if s is not None:
            assert np.isclose(s.norm(), 1.0)


def test_observable_three_distinct_eigenvalues():
    op = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    psi = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert sorted(values) == [1.0, 2.0, 3.0]
    assert np.isclose(sum(probs), 1.0)
    assert all(np.isclose(p, 1 / 3) for p in probs)
    assert len(projectors) == 3


def test_observable_projectors_are_orthogonal():
    state = (basis(2, 0) + basis(2, 1)).unit()
    _, projectors, _ = measurement_statistics_observable(state, sigmaz())
    assert len(projectors) == 2
    prod = projectors[0] * projectors[1]
    assert np.allclose(prod.full(), 0.0)


def test_observable_default_tol_used():
    # tol=None should fall back to settings.core["atol"] and still work.
    values, projectors, probs = measurement_statistics_observable(
        basis(2, 0), sigmaz(), tol=None)
    assert values == [1.0]


def test_measure_observable_returns_value_from_list():
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, _, _ = measurement_statistics_observable(state, sigmaz())
    for _ in range(50):
        val, _ = measure_observable(state, sigmaz())
        assert val in values


def test_measure_observable_dm_collapsed_is_valid_dm():
    state = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    val, new = measure_observable(state, sigmaz())
    assert new.isoper
    assert np.isclose(new.tr(), 1.0)


def test_measure_povm_returns_collapsed_state():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, new = measure_povm(state, ops)
    assert new is not None
    assert np.isclose(new.norm(), 1.0)


def test_measure_povm_dm_returns_dm():
    state = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, new = measure_povm(state, ops)
    assert new.isoper
    assert np.isclose(new.tr(), 1.0)


def test_measurement_statistics_dispatch_returns_correct_types():
    # Observable dispatch -> (values, projectors, probabilities)
    res = measurement_statistics(basis(2, 0), sigmaz())
    values, projectors, probs = res
    assert isinstance(values, list)
    assert isinstance(projectors, list)
    assert isinstance(probs, list)

    # POVM dispatch -> (collapsed_states, probabilities)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    res2 = measurement_statistics(basis(2, 0), ops)
    states, probs2 = res2
    assert isinstance(states, list)
    assert isinstance(probs2, list)


def test_measure_dispatch_observable_dm():
    val, state = measure(ket2dm(basis(2, 0)), sigmaz())
    assert np.isclose(val, 1.0)
    assert state.isoper


def test_measure_dispatch_povm_dm():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(ket2dm(basis(2, 0)), ops)
    assert idx == 0
    assert state.isoper


def test_measure_observable_invalid_op_raises():
    with pytest.raises(TypeError):
        measure_observable(basis(2, 0), "bad")


def test_measure_povm_not_summing_to_identity_raises():
    with pytest.raises(ValueError, match="sum to identity"):
        measure_povm(basis(2, 0), [basis(2, 0).proj()])


def test_measurement_statistics_observable_invalid_state_raises():
    # Observable dispatch with a non-Qobj state -> TypeError from _verify_input.
    with pytest.raises(TypeError):
        measurement_statistics("bad", sigmaz())


def test_measurement_statistics_povm_invalid_op_raises():
    # Non-Qobj ops go to the POVM branch and fail the isket check.
    with pytest.raises(AttributeError):
        measurement_statistics(basis(2, 0), "bad")


def test_observable_probability_matches_expectation():
    # Probability of an outcome equals <psi|P|psi> for the corresponding projector.
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    for proj, p in zip(projectors, probs):
        assert np.isclose(expect(proj, state), p)


def test_povm_probability_matches_expectation():
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    _, probs = measurement_statistics_povm(state, ops)
    for op, p in zip(ops, probs):
        assert np.isclose(expect(op, state), p)
