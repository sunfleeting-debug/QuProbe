"""Deterministic pytest suite for the installed qutip.measurement module."""

import numpy as np
import pytest

import qutip
from qutip import Qobj, basis, ket2dm, sigmax, sigmay, sigmaz, qeye, expect
from qutip.measurement import (
    measurement_statistics_povm,
    measurement_statistics_observable,
    measure_observable,
    measure_povm,
    measurement_statistics,
    measure,
)

ATOL = qutip.settings.core["atol"]


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(1234)


def _close(a, b):
    return np.allclose(a, b, atol=1e-9)


# ---------------------------------------------------------------------------
# measurement_statistics_povm on kets
# ---------------------------------------------------------------------------

def test_povm_ket_projectors_z():
    state = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(state, ops)
    assert len(states) == 2
    assert len(probs) == 2
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert states[0] is not None
    assert states[1] is None
    assert _close(states[0].full(), basis(2, 0).full())


def test_povm_ket_superposition():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)
    assert sum(probs) == pytest.approx(1.0)


def test_povm_ket_ops_as_kets():
    # passing kets should convert them to projectors
    state = basis(2, 1)
    ops = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(0.0)
    assert probs[1] == pytest.approx(1.0)


def test_povm_ket_dm_absent_probability_is_none():
    state = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(state, ops)
    assert states[1] is None
    assert probs[1] == 0.0


# ---------------------------------------------------------------------------
# measurement_statistics_povm on density matrices
# ---------------------------------------------------------------------------

def test_povm_dm_statistics():
    rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)
    assert states[0].isoper
    assert _close(states[0].full(), ket2dm(basis(2, 0)).full())


def test_povm_dm_pure_state():
    rho = ket2dm(basis(2, 1))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert probs[0] == 0.0
    assert states[0] is None
    assert probs[1] == pytest.approx(1.0)
    assert _close(states[1].full(), ket2dm(basis(2, 1)).full())


def test_povm_dm_non_hermitian_raises():
    rho = Qobj(np.array([[1.0j, 0.0], [0.0, 1.0 - 1.0j]]))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError):
        measurement_statistics_povm(rho, ops)


# ---------------------------------------------------------------------------
# POVM input validation
# ---------------------------------------------------------------------------

def test_povm_ops_must_sum_to_identity():
    state = basis(2, 0)
    ops = [basis(2, 0).proj()]  # incomplete POVM
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, ops)


def test_povm_non_qobj_op_raises():
    state = basis(2, 0)
    with pytest.raises(AttributeError):
        measurement_statistics_povm(state, [1, 2])


def test_povm_non_qobj_state_raises():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError):
        measurement_statistics_povm([1, 0], ops)


def test_povm_state_must_be_ket_or_dm():
    state = qutip.to_super(sigmax())
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, ops)


def test_povm_dims_mismatch_ket():
    state = basis(3, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, ops)


def test_povm_non_operator_op():
    state = basis(2, 0)
    op_super = qutip.to_super(sigmax())
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, [op_super, op_super])


# ---------------------------------------------------------------------------
# observable statistics
# ---------------------------------------------------------------------------

def test_observable_statistics_eigenstate():
    state = basis(2, 0)  # +1 eigenstate of sigmaz
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    assert vals == [pytest.approx(1.0)]
    assert probs == [pytest.approx(1.0)]
    assert len(projs) == 1


def test_observable_statistics_superposition():
    state = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    assert sorted(vals) == [pytest.approx(-1.0), pytest.approx(1.0)]
    assert sum(probs) == pytest.approx(1.0)
    assert all(p == pytest.approx(0.5) for p in probs)


def test_observable_statistics_dm():
    rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    vals, projs, probs = measurement_statistics_observable(rho, sigmax())
    assert sum(probs) == pytest.approx(1.0)


def test_observable_degenerate():
    # qeye has all eigenvalues equal -> one group, one value, prob 1
    state = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(state, qeye(2))
    assert len(vals) == 1
    assert vals[0] == pytest.approx(1.0)
    assert probs[0] == pytest.approx(1.0)


def test_observable_projector_is_identity_for_full_space():
    state = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(state, qeye(2))
    assert _close(projs[0].full(), np.eye(2))


def test_observable_zero_probability_omitted():
    state = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    assert probs == [pytest.approx(1.0)]


def test_observable_tol_filters():
    state = (basis(2, 0) + basis(2, 1)).unit()
    # with a large tol the 0.5 probabilities get dropped
    vals, projs, probs = measurement_statistics_observable(
        state, sigmaz(), tol=0.9)
    assert vals == []
    assert projs == []
    assert probs == []


def test_observable_input_validation():
    with pytest.raises(TypeError):
        measurement_statistics_observable(basis(2, 0), "notqobj")
    with pytest.raises(TypeError):
        measurement_statistics_observable("notqobj", sigmaz())


# ---------------------------------------------------------------------------
# measure_observable
# ---------------------------------------------------------------------------

def test_measure_observable_eigenstate_deterministic():
    val, state = measure_observable(basis(2, 0), sigmaz())
    assert val == pytest.approx(1.0)
    assert state.isket
    # returned state is an eigenstate (up to phase)
    assert abs(state.overlap(basis(2, 0))) == pytest.approx(1.0)


def test_measure_observable_dm_type_preserved():
    rho = ket2dm(basis(2, 0))
    val, state = measure_observable(rho, sigmaz())
    assert val == pytest.approx(1.0)
    assert state.isoper


def test_measure_observable_repeated_valid():
    state = (basis(2, 0) + basis(2, 1)).unit()
    seen = set()
    for _ in range(50):
        val, new = measure_observable(state, sigmaz())
        assert val in (pytest.approx(-1.0), pytest.approx(1.0))
        assert new.isket
        seen.add(round(float(val), 6))
    assert seen == {-1.0, 1.0}


# ---------------------------------------------------------------------------
# measure_povm / measure dispatch
# ---------------------------------------------------------------------------

def test_measure_povm_deterministic():
    state = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, new = measure_povm(state, ops)
    assert idx == 0
    assert _close(new.full(), basis(2, 0).full())


def test_measure_povm_random_distribution():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idxs = [measure_povm(state, ops)[0] for _ in range(50)]
    assert set(idxs) <= {0, 1}
    assert 0 in idxs and 1 in idxs


def test_measure_dispatch_observable():
    val, state = measure(basis(2, 0), sigmaz())
    assert val == pytest.approx(1.0)
    assert state.isket


def test_measure_dispatch_povm():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    out = measure(basis(2, 0), ops)
    assert isinstance(out, tuple)
    assert out[0] == 0


def test_measurement_statistics_dispatch_observable():
    vals, projs, probs = measurement_statistics(basis(2, 0), sigmaz())
    assert vals and probs


def test_measurement_statistics_dispatch_povm():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics(basis(2, 0), ops)
    assert len(states) == 2 and len(probs) == 2


# ---------------------------------------------------------------------------
# Extra edge cases and non-projective POVMs
# ---------------------------------------------------------------------------

def test_povm_non_projective():
    M0 = Qobj(np.diag([np.sqrt(0.5), np.sqrt(0.5)]))
    M1 = Qobj(np.diag([np.sqrt(0.5), -np.sqrt(0.5)]))
    state = basis(2, 0)
    states, probs = measurement_statistics_povm(state, [M0, M1])
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)
    assert states[0].isket


def test_povm_dm_leftright_reduces_rank():
    # an incoherent mixture collapses to a pure projector-state
    rho = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert probs == [pytest.approx(0.5), pytest.approx(0.5)]
    assert _close(states[0].full(), ket2dm(basis(2, 0)).full())
    assert _close(states[1].full(), ket2dm(basis(2, 1)).full())


def test_povm_dm_dims_mismatch():
    rho = ket2dm(basis(2, 0))
    ops = [basis(3, 0).proj(), basis(3, 1).proj(), basis(3, 2).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(rho, ops)


def test_povm_tol_suppresses_small_probability():
    state = (np.sqrt(0.999) * basis(2, 0)
             + np.sqrt(0.001) * basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(state, ops, tol=0.01)
    assert probs[1] == 0.0
    assert states[1] is None
    assert probs[0] == pytest.approx(1.0, abs=1e-3)


def test_observable_ket_dims_mismatch():
    with pytest.raises(ValueError):
        measurement_statistics_observable(basis(3, 0), sigmax())


def test_observable_non_hermitian_dm():
    rho = Qobj(np.array([[0.0, 1.0j], [1.0j, 0.0]]))
    assert not rho.isherm
    with pytest.raises(TypeError):
        measurement_statistics_observable(rho, sigmax())


def test_observable_degenerate_partial():
    ev = Qobj(np.diag([1.0, 1.0, 2.0]))
    state = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    vals, projs, probs = measurement_statistics_observable(state, ev)
    # degenerate group {1,1} merged, then eigenvalue 2 separately
    assert len(vals) == 2
    assert sum(probs) == pytest.approx(1.0)
    assert vals[0] == pytest.approx(1.0)


def test_measure_observable_returns_eigenvalue():
    val, state = measure_observable(basis(2, 1), sigmaz())
    assert val == pytest.approx(-1.0)
    assert abs(state.overlap(basis(2, 1))) == pytest.approx(1.0)


def test_measure_povm_returns_tuple_types():
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, new = measure_povm(basis(2, 1), ops)
    assert idx == 1
    assert isinstance(new, Qobj)
    assert _close(new.full(), basis(2, 1).full())


def test_measure_povm_dm_output_is_oper():
    rho = ket2dm(basis(2, 0))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, new = measure_povm(rho, ops)
    assert idx == 0
    assert new.isoper


def test_measure_dispatch_dm_observable():
    val, state = measure(ket2dm(basis(2, 0)), sigmaz())
    assert val == pytest.approx(1.0)
    assert state.isoper


def test_settings_atol_default_used():
    # tol=None should fall back to core atol deterministically
    state = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(state, sigmaz(), None)
    assert probs == [pytest.approx(1.0)]
