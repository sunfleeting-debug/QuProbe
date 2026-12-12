"""Deterministic pytest suite for the installed ``qutip.measurement`` module.

Only imports from the real installed package. Tests are fast and self-contained.
"""

import numpy as np
import pytest

import qutip.measurement as measurement_module
from qutip import Qobj, basis, ket2dm, qeye, sigmax, sigmaz, tensor, settings
from qutip.measurement import (
    measure,
    measure_observable,
    measure_povm,
    measurement_statistics,
    measurement_statistics_observable,
    measurement_statistics_povm,
    _measurement_statistics_povm_dm,
    _measurement_statistics_povm_ket,
    _verify_input,
)

ATOL = settings.core["atol"]

P0 = Qobj(np.diag([1.0, 0.0]))  # |0><0| on a qubit
P1 = Qobj(np.diag([0.0, 1.0]))  # |1><1| on a qubit


@pytest.fixture(autouse=True)
def _deterministic_seed():
    """Every test gets a fixed RNG state for reproducibility."""
    np.random.seed(1234)
    yield


def assert_close(a, b, tol=1e-8):
    assert (a - b).norm() < tol, f"{a} != {b}"


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------

def test_all_exports_are_present():
    assert set(measurement_module.__all__) <= set(dir(measurement_module))
    for name in measurement_module.__all__:
        assert callable(getattr(measurement_module, name))


# ---------------------------------------------------------------------------
# measurement_statistics_povm
# ---------------------------------------------------------------------------

def test_povm_kets_on_basis_ket():
    collapsed, probs = measurement_statistics_povm(
        basis(2, 0), [basis(2, 0), basis(2, 1)]
    )
    assert isinstance(collapsed, list) and isinstance(probs, list)
    assert probs == [1.0, 0.0]
    assert collapsed[1] is None
    assert collapsed[0].isket
    assert_close(collapsed[0], basis(2, 0))
    assert abs(collapsed[0].norm() - 1.0) < 1e-8


def test_povm_projectors_on_superposition_ket():
    state = (basis(2, 0) + basis(2, 1)).unit()
    collapsed, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)])
    assert probs == pytest.approx([0.5, 0.5])
    assert sum(probs) == pytest.approx(1.0)
    for c in collapsed:
        assert c.isket
        assert abs(c.norm() - 1.0) < 1e-8
    assert_close(collapsed[0].proj(), P0)
    assert_close(collapsed[1].proj(), P1)


def test_povm_general_nonprojective_povm():
    # E_0 = diag(1, 0.5), E_1 = diag(0, 0.5), E_0 + E_1 = I
    op0 = Qobj(np.diag([1.0, np.sqrt(0.5)]))
    op1 = Qobj(np.diag([0.0, np.sqrt(0.5)]))
    state = (basis(2, 0) + basis(2, 1)).unit()
    collapsed, probs = measurement_statistics_povm(state, [op0, op1])
    assert probs == pytest.approx([0.75, 0.25])
    expected0 = (op0 * state) / np.sqrt(0.75)
    assert_close(collapsed[0], expected0)
    assert abs(collapsed[0].norm() - 1.0) < 1e-8


def test_povm_on_density_matrix():
    state = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    collapsed, probs = measurement_statistics_povm(state, [P0, P1])
    assert probs == pytest.approx([0.5, 0.5])
    for c in collapsed:
        assert c.isoper
        assert abs(c.tr() - 1.0) < 1e-8
    assert_close(collapsed[0], P0)
    assert_close(collapsed[1], P1)


def test_povm_kets_are_promoted_to_projectors_on_density_matrix():
    state = ket2dm(basis(2, 0))
    collapsed, probs = measurement_statistics_povm(state, [basis(2, 0), basis(2, 1)])
    assert probs == [1.0, 0.0]
    assert collapsed[0].isoper
    assert collapsed[1] is None
    assert_close(collapsed[0], P0)


def test_povm_tol_rounds_small_probabilities_to_zero():
    eps = 1e-9
    state = Qobj(np.array([[np.sqrt(1.0 - eps)], [np.sqrt(eps)]]))
    _, probs = measurement_statistics_povm(state, [P0, P1], tol=1e-6)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == 0.0
    collapsed, probs = measurement_statistics_povm(state, [P0, P1], tol=1e-6)
    assert collapsed[1] is None


def test_povm_default_tol_keeps_tiny_probability():
    eps = 1e-9
    state = Qobj(np.array([[np.sqrt(1.0 - eps)], [np.sqrt(eps)]]))
    _, probs = measurement_statistics_povm(state, [P0, P1])
    assert probs[1] == pytest.approx(eps, abs=1e-15)


def test_povm_on_composite_system():
    state = tensor(basis(2, 0), basis(2, 0))
    ops = [tensor(P0, qeye(2)), tensor(P1, qeye(2))]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs == [1.0, 0.0]
    assert collapsed[1] is None
    assert_close(collapsed[0], state)


def test_povm_operators_not_summing_to_identity_raises():
    with pytest.raises(ValueError, match="sum to identity"):
        measurement_statistics_povm(basis(2, 0), [P0])


def test_povm_op_that_is_not_operator_or_ket_raises():
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match="all operators or all kets"):
        measurement_statistics_povm(basis(2, 0), [bra])


def test_povm_state_not_qobj_raises():
    with pytest.raises(TypeError, match="state must be a Qobj"):
        measurement_statistics_povm(np.array([1.0, 0.0]), [P0, P1])


def test_povm_ket_dims_mismatch_raises():
    state = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError, match="compatible"):
        measurement_statistics_povm(state, [P0, P1])


def test_povm_density_matrix_dims_mismatch_raises():
    state = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    with pytest.raises(ValueError, match="dims should match"):
        measurement_statistics_povm(state, [P0, P1])


def test_povm_invalid_state_kind_raises():
    # A superoperator is neither a ket nor a density matrix.
    state = Qobj(np.zeros((4, 4)), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(ValueError, match="ket or a density matrix"):
        measurement_statistics_povm(state, [P0, P1])


# ---------------------------------------------------------------------------
# private POVM helpers
# ---------------------------------------------------------------------------

def test_private_povm_ket_direct():
    state = (basis(2, 0) + basis(2, 1)).unit()
    collapsed, probs = _measurement_statistics_povm_ket(state, [P0, P1])
    assert probs == pytest.approx([0.5, 0.5])
    assert_close(collapsed[0].proj(), P0)


def test_private_povm_ket_below_tol_gives_none():
    state = Qobj(np.array([[1.0], [0.0]]))
    collapsed, probs = _measurement_statistics_povm_ket(state, [P1], tol=1e-6)
    assert collapsed == [None]
    assert probs == [0.0]


def test_private_povm_dm_non_hermitian_raises():
    # tr(op @ rho @ op.dag()) is complex for this non-hermitian "state".
    rho = Qobj(np.array([[0.0, 1.0j], [0.0, 0.0]]))
    op = Qobj(np.array([[1.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(TypeError, match="non-hermitian density matrix"):
        _measurement_statistics_povm_dm(rho, [op])


def test_private_povm_dm_complex_trace_within_tol_is_real():
    # Small imaginary part (< atol) must be discarded, not raise.
    rho = Qobj(np.array([[0.0, 1e-15j], [0.0, 0.0]]))
    op = Qobj(np.array([[1.0, 1.0], [0.0, 0.0]]))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [op])
    assert collapsed == [None]
    assert probs == [0.0]


def test_private_povm_dm_below_tol_gives_none():
    rho = ket2dm(basis(2, 0))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [P1], tol=1e-6)
    assert collapsed == [None]
    assert probs == [0.0]


def test_verify_input_direct_errors():
    with pytest.raises(TypeError, match="op must be a Qobj"):
        _verify_input(np.eye(2), basis(2, 0))
    with pytest.raises(TypeError, match="state must be a Qobj"):
        _verify_input(qeye(2), np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="all operators or all kets"):
        _verify_input(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError, match="ket or a density matrix"):
        _verify_input(
            qeye(2), Qobj(np.zeros((4, 4)), dims=[[[2], [2]], [[2], [2]]])
        )


def test_verify_input_direct_dim_mismatches():
    with pytest.raises(ValueError, match="compatible"):
        _verify_input(qeye(2), tensor(basis(2, 0), basis(2, 0)))
    with pytest.raises(ValueError, match="dims should match"):
        _verify_input(qeye(2), ket2dm(tensor(basis(2, 0), basis(2, 0))))


def test_verify_input_accepts_valid_inputs():
    assert _verify_input(qeye(2), basis(2, 0)) is None
    assert _verify_input(qeye(2), ket2dm(basis(2, 0))) is None


# ---------------------------------------------------------------------------
# measurement_statistics_observable
# ---------------------------------------------------------------------------

def test_observable_eigenstate_of_sigmaz():
    values, projectors, probs = measurement_statistics_observable(
        basis(2, 0), sigmaz()
    )
    assert values == [1.0]
    assert probs == [1.0]
    assert len(projectors) == 1
    assert_close(projectors[0], P0)


def test_observable_superposition_probabilities_and_order():
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    assert values == pytest.approx([-1.0, 1.0])
    assert probs == pytest.approx([0.5, 0.5])
    assert_close(projectors[0], P1)
    assert_close(projectors[1], P0)


def test_observable_density_matrix_input():
    state = ket2dm(basis(2, 1))
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    assert values == pytest.approx([-1.0])
    assert probs == pytest.approx([1.0])
    assert_close(projectors[0], P1)


def test_observable_degenerate_eigenvalues_are_grouped():
    values, projectors, probs = measurement_statistics_observable(
        basis(2, 0), qeye(2)
    )
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])
    assert_close(projectors[0], qeye(2))


def test_observable_explicit_tol_groups_close_eigenvalues():
    state = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    op = Qobj(np.diag([1.0, 1.0 + 1e-9, 2.0]))
    values, projectors, probs = measurement_statistics_observable(state, op, tol=1e-6)
    assert values == pytest.approx([1.0, 2.0], abs=1e-6)
    assert probs == pytest.approx([2.0 / 3.0, 1.0 / 3.0])


def test_observable_zero_probability_eigenvalue_is_dropped():
    values, projectors, probs = measurement_statistics_observable(
        basis(2, 0), sigmaz(), tol=1e-6
    )
    assert values == [1.0]
    assert probs == [1.0]
    assert len(projectors) == 1


def test_observable_tol_drops_small_probability():
    eps = 1e-9
    state = Qobj(np.array([[np.sqrt(1.0 - eps)], [np.sqrt(eps)]]))
    values, _, probs = measurement_statistics_observable(state, sigmaz(), tol=1e-6)
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])


def test_observable_non_hermitian_density_matrix_raises():
    rho = Qobj(np.array([[0.0, 1.0j], [0.0, 0.0]]))
    with pytest.raises(TypeError, match="non-hermitian density matrix"):
        measurement_statistics_observable(rho, sigmax())


def test_observable_requires_operator():
    with pytest.raises(ValueError, match="all operators or all kets"):
        measurement_statistics_observable(basis(2, 0), basis(2, 0))


def test_observable_requires_qobj_operator():
    with pytest.raises(TypeError, match="op must be a Qobj"):
        measurement_statistics_observable(basis(2, 0), np.eye(2))


def test_observable_dims_mismatch_raises():
    with pytest.raises(ValueError, match="compatible"):
        measurement_statistics_observable(
            tensor(basis(2, 0), basis(2, 0)), sigmaz()
        )


# ---------------------------------------------------------------------------
# measure_observable
# ---------------------------------------------------------------------------

def test_measure_observable_deterministic_eigenstate():
    value, state = measure_observable(basis(2, 0), sigmaz())
    assert value == pytest.approx(1.0)
    assert state.isket
    assert abs(state.norm() - 1.0) < 1e-8
    assert_close(state, basis(2, 0))


def test_measure_observable_collapses_to_matching_eigenstate():
    state0 = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state0, sigmaz())
    value, state = measure_observable(state0, sigmaz())
    idx = int(np.argmin([abs(value - v) for v in values]))
    assert abs(value - values[idx]) < 1e-8
    assert_close(state, (projectors[idx] * state0) / np.sqrt(probs[idx]))
    assert abs(state.norm() - 1.0) < 1e-8


def test_measure_observable_density_matrix_output():
    state0 = ket2dm(basis(2, 1))
    values, projectors, _ = measurement_statistics_observable(state0, sigmax())
    value, state = measure_observable(state0, sigmax())
    idx = int(np.argmin([abs(value - v) for v in values]))
    assert state.isoper
    assert abs(state.tr() - 1.0) < 1e-8
    assert_close(state, projectors[idx])


def test_measure_observable_sampling_matches_probabilities():
    state0 = (basis(2, 0) + basis(2, 1)).unit()
    results = [measure_observable(state0, sigmaz())[0] for _ in range(2000)]
    frac_up = sum(1 for r in results if abs(r - 1.0) < 1e-9) / len(results)
    assert frac_up == pytest.approx(0.5, abs=0.06)


# ---------------------------------------------------------------------------
# measure_povm
# ---------------------------------------------------------------------------

def test_measure_povm_deterministic_index():
    index, state = measure_povm(basis(2, 0), [P0, P1])
    assert index == 0
    assert state.isket
    assert_close(state, basis(2, 0))


def test_measure_povm_density_matrix_output():
    index, state = measure_povm(ket2dm(basis(2, 1)), [P0, P1])
    assert index == 1
    assert state.isoper
    assert abs(state.tr() - 1.0) < 1e-8
    assert_close(state, P1)


def test_measure_povm_with_kets_as_operators():
    index, state = measure_povm(basis(2, 1), [basis(2, 0), basis(2, 1)])
    assert index == 1
    assert_close(state, basis(2, 1))


def test_measure_povm_sampling_matches_probabilities():
    state0 = (basis(2, 0) + basis(2, 1)).unit()
    counts = [0, 0]
    for _ in range(2000):
        index, _ = measure_povm(state0, [P0, P1])
        counts[index] += 1
    assert counts[0] / 2000 == pytest.approx(0.5, abs=0.06)


def test_measure_povm_validation_is_shared_with_statistics():
    with pytest.raises(ValueError, match="sum to identity"):
        measure_povm(basis(2, 0), [P0])
    with pytest.raises(TypeError, match="state must be a Qobj"):
        measure_povm(np.array([1.0, 0.0]), [P0, P1])


# ---------------------------------------------------------------------------
# dispatch functions
# ---------------------------------------------------------------------------

def test_measurement_statistics_dispatches_on_qobj():
    out = measurement_statistics(basis(2, 0), sigmaz())
    assert len(out) == 3


def test_measurement_statistics_dispatches_on_iterable():
    out = measurement_statistics(basis(2, 0), [P0, P1])
    assert len(out) == 2


def test_measure_dispatches_on_qobj():
    value, state = measure(basis(2, 0), sigmaz())
    assert value == pytest.approx(1.0)
    assert state.isket


def test_measure_dispatches_on_iterable():
    index, state = measure(basis(2, 0), [P0, P1])
    assert index == 0
    assert state.isket


def test_dispatch_agrees_with_direct_calls():
    state = (basis(2, 0) + basis(2, 1)).unit()
    direct = measurement_statistics_observable(state, sigmaz())
    dispatched = measurement_statistics(state, sigmaz())
    for a, b in zip(direct, dispatched):
        if isinstance(a, list):
            assert len(a) == len(b)
        else:
            assert a == pytest.approx(b)
    povm_direct = measurement_statistics_povm(state, [P0, P1])
    povm_dispatched = measurement_statistics(state, [P0, P1])
    assert povm_dispatched[1] == pytest.approx(povm_direct[1])


# ---------------------------------------------------------------------------
# additional edge cases and invariants
# ---------------------------------------------------------------------------

def test_povm_output_length_matches_number_of_operators():
    state = (basis(2, 0) + basis(2, 1)).unit()
    zero = Qobj(np.zeros((2, 2)))
    collapsed, probs = measurement_statistics_povm(state, [P0, P1, zero])
    assert len(collapsed) == 3
    assert len(probs) == 3
    assert collapsed[2] is None
    assert probs[2] == 0.0
    assert sum(probs) == pytest.approx(1.0)


def test_observable_projectors_are_orthogonal_complete_projectors():
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    assert len(projectors) == 2
    assert_close(sum(projectors), qeye(2))
    for p in projectors:
        assert_close(p * p, p)
        assert_close(p.dag(), p)


def test_observable_on_composite_system():
    state = tensor(basis(2, 0), basis(2, 1))
    op = tensor(sigmaz(), qeye(2))
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert values == pytest.approx([1.0])
    assert probs == pytest.approx([1.0])
    assert len(projectors) == 1


def test_measure_povm_tol_propagation():
    eps = 1e-9
    state = Qobj(np.array([[np.sqrt(1.0 - eps)], [np.sqrt(eps)]]))
    index, collapsed = measure_povm(state, [P0, P1], tol=1e-6)
    assert index == 0
    assert collapsed.isket
    assert abs(collapsed.norm() - 1.0) < 1e-8


def test_measure_observable_tol_propagation():
    eps = 1e-9
    state = Qobj(np.array([[np.sqrt(1.0 - eps)], [np.sqrt(eps)]]))
    value, collapsed = measure_observable(state, sigmaz(), tol=1e-6)
    assert value == pytest.approx(1.0)
    assert abs(collapsed.norm() - 1.0) < 1e-8


def test_measure_dispatch_povm_on_density_matrix():
    index, collapsed = measure(ket2dm(basis(2, 0)), [P0, P1])
    assert index == 0
    assert collapsed.isoper
    assert abs(collapsed.tr() - 1.0) < 1e-8
