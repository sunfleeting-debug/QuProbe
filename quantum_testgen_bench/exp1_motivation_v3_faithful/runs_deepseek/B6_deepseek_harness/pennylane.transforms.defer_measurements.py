"""Deterministic unit tests for ``pennylane.transforms.defer_measurements``.

All symbols under test are imported from the installed PennyLane package
(``pennylane.transforms.defer_measurements``); nothing is imported from the
read-only reference file ``target_source_readonly.py``.
"""

import importlib.util

import numpy as np
import pytest

import pennylane as qp
from pennylane.measurements import CountsMP, SampleMP
from pennylane.ops.mid_measure import MeasurementValue, MidMeasure
from pennylane.ops.op_math import ControlledOp
from pennylane.tape import QuantumTape
from pennylane.transforms.defer_measurements import (
    DeferMeasurementsInterpreter,
    _add_control_gate,
    _check_tape_validity,
    _collect_mid_measure_info,
    _get_plxpr_defer_measurements,
    defer_measurements,
    defer_measurements_plxpr_to_plxpr,
    null_postprocessing,
)

JAX_AVAILABLE = importlib.util.find_spec("jax") is not None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_tape(build):
    """Build a ``QuantumTape`` from a zero-argument queuing function."""
    with QuantumTape() as tape:
        build()
    return tape


def op_names(tape):
    return [type(op).__name__ for op in tape.operations]


def mid_measures(tape):
    return [op for op in tape.operations if isinstance(op, MidMeasure)]


def non_trivial_controlled_ops(tape):
    """Controlled operations added by the transform (excluding storage/reset CNOTs)."""
    return [
        op
        for op in tape.operations
        if isinstance(op, ControlledOp) and not isinstance(op, qp.CNOT)
    ]


# ---------------------------------------------------------------------------
# Module level API / trivial helpers
# ---------------------------------------------------------------------------


def test_transform_object_is_callable_and_wraps_expected_function():
    """The public object is a Transform whose tape transform is the target function."""
    assert defer_measurements.tape_transform.__name__ == "defer_measurements"
    # No JAX in this environment, so the plxpr transform is not registered.
    if not JAX_AVAILABLE:
        assert defer_measurements.plxpr_transform is None


def test_null_postprocessing_returns_the_first_result():
    assert null_postprocessing([42]) == 42
    assert null_postprocessing([1, 2, 3]) == 1
    obj = object()
    assert null_postprocessing([obj]) is obj


def test_plxpr_helpers_are_none_without_jax():
    if JAX_AVAILABLE:
        pytest.skip("jax is installed; plxpr interpreter is available")
    assert DeferMeasurementsInterpreter is None
    assert defer_measurements_plxpr_to_plxpr is None


def test_get_plxpr_defer_measurements_is_cached():
    first = _get_plxpr_defer_measurements()
    second = _get_plxpr_defer_measurements()
    assert first is second
    assert len(first) == 2
    if not JAX_AVAILABLE:
        assert first == (None, None)


# ---------------------------------------------------------------------------
# _check_tape_validity
# ---------------------------------------------------------------------------


def test_check_tape_validity_accepts_plain_tape():
    tape = make_tape(
        lambda: (
            qp.Hadamard(0),
            qp.measure(0),
            qp.expval(qp.Z(0)),
        )
    )
    assert _check_tape_validity(tape) is None


def test_check_tape_validity_rejects_cv_operations():
    tape = make_tape(
        lambda: (
            qp.Displacement(0.1, 0.2, wires=0),
            qp.measure(0),
            qp.expval(qp.Z(1)),
        )
    )
    with pytest.raises(ValueError, match="Continuous variable operations"):
        _check_tape_validity(tape)


def test_check_tape_validity_rejects_cv_observables():
    tape = make_tape(
        lambda: (
            qp.Hadamard(0),
            qp.measure(0),
            qp.expval(qp.QuadX(0)),
        )
    )
    with pytest.raises(ValueError, match="Continuous variable operations"):
        _check_tape_validity(tape)


@pytest.mark.parametrize(
    "measurement_factory, mp_name",
    [
        (lambda m0: qp.probs(), "ProbabilityMP"),
        (lambda m0: qp.sample(), "SampleMP"),
        (lambda m0: qp.counts(), "CountsMP"),
    ],
)
def test_check_tape_validity_rejects_wireless_measurements(measurement_factory, mp_name):
    tape = make_tape(
        lambda: (
            qp.Hadamard(0),
            qp.measure(0),
            measurement_factory(None),
        )
    )
    with pytest.raises(ValueError, match=f"Cannot use {mp_name}"):
        _check_tape_validity(tape)


def test_check_tape_validity_rejects_state_measurement():
    tape = make_tape(
        lambda: (
            qp.Hadamard(0),
            qp.measure(0),
            qp.state(),
        )
    )
    with pytest.raises(ValueError, match="Cannot use StateMP"):
        _check_tape_validity(tape)


def test_check_tape_validity_accepts_measurements_with_wires_or_observables():
    for measurement in (
        qp.probs(wires=[0]),
        qp.probs(op=qp.Z(0)),
        qp.sample(wires=[0]),
        qp.sample(op=qp.Z(0)),
        qp.counts(wires=[0]),
        qp.counts(op=qp.Z(0)),
        qp.expval(qp.Z(0)),
        qp.var(qp.Z(0)),
    ):
        tape = make_tape(
            lambda measurement=measurement: (
                qp.Hadamard(0),
                qp.measure(0),
                measurement,
            )
        )
        assert _check_tape_validity(tape) is None


def test_check_tape_validity_accepts_measurement_value_observables():
    def build():
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.expval(m0)

    tape = make_tape(build)
    assert _check_tape_validity(tape) is None


def test_check_tape_validity_rejects_postselection_sample_broadcasting():
    def build():
        qp.RX(np.array([0.1, 0.2, 0.3]), wires=0)
        qp.measure(0, postselect=1)
        qp.sample(wires=[1])

    tape = make_tape(build)
    assert tape.batch_size == 3
    with pytest.raises(ValueError, match="Returning qp.sample is not supported"):
        _check_tape_validity(tape)


def test_check_tape_validity_allows_postselection_sample_without_broadcasting():
    def build():
        qp.RX(0.4, wires=0)
        qp.measure(0, postselect=1)
        qp.sample(wires=[1])

    tape = make_tape(build)
    assert tape.batch_size is None
    assert _check_tape_validity(tape) is None


# ---------------------------------------------------------------------------
# _collect_mid_measure_info
# ---------------------------------------------------------------------------


def test_collect_mid_measure_info_simple_measurement():
    tape = make_tape(
        lambda: (
            qp.Hadamard(0),
            qp.measure(0),
            qp.expval(qp.Z(1)),
        )
    )
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0]
    assert reused == set()
    assert repeated is False
    assert postselecting is False


def test_collect_mid_measure_info_flags_reset_as_reuse():
    tape = make_tape(
        lambda: (
            qp.measure(0, reset=True),
            qp.expval(qp.Z(1)),
        )
    )
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0]
    assert reused == {0}
    assert repeated is False
    assert postselecting is False


def test_collect_mid_measure_info_flags_later_gate_on_measured_wire():
    tape = make_tape(
        lambda: (
            qp.measure(0),
            qp.X(0),
            qp.expval(qp.Z(1)),
        )
    )
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0]
    assert reused == {0}
    assert repeated is False
    assert postselecting is False


def test_collect_mid_measure_info_ignores_gates_on_other_wires():
    tape = make_tape(
        lambda: (
            qp.measure(0),
            qp.X(1),
            qp.expval(qp.Z(1)),
        )
    )
    _, reused, repeated, _ = _collect_mid_measure_info(tape)
    assert reused == set()
    assert repeated is False


def test_collect_mid_measure_info_flags_repeated_measurements():
    tape = make_tape(
        lambda: (
            qp.measure(0),
            qp.measure(0),
            qp.expval(qp.Z(1)),
        )
    )
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0, 0]
    assert reused == set()
    assert repeated is True
    assert postselecting is False


def test_collect_mid_measure_info_flags_postselection():
    tape = make_tape(
        lambda: (
            qp.measure(0, postselect=1),
            qp.expval(qp.Z(1)),
        )
    )
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0]
    assert reused == set()
    assert repeated is False
    assert postselecting is True


def test_collect_mid_measure_info_multiple_distinct_wires():
    tape = make_tape(
        lambda: (
            qp.measure(0),
            qp.measure(1),
            qp.expval(qp.Z(2)),
        )
    )
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0, 1]
    assert reused == set()
    assert repeated is False
    assert postselecting is False


def test_collect_mid_measure_info_combines_postselection_and_reset():
    tape = make_tape(
        lambda: (
            qp.measure(0, postselect=1, reset=True),
            qp.expval(qp.Z(1)),
        )
    )
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0]
    assert reused == {0}
    assert repeated is False
    assert postselecting is True


# ---------------------------------------------------------------------------
# defer_measurements: early exit and basic transformations
# ---------------------------------------------------------------------------


def test_no_mid_circuit_measurement_returns_original_tape():
    tape = make_tape(lambda: (qp.Hadamard(0), qp.expval(qp.Z(0))))
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape
    assert fn is null_postprocessing


def test_conditional_becomes_controlled_operation():
    def build():
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.RY)(0.5, wires=1)
        qp.expval(qp.Z(1))

    tape = make_tape(build)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert op_names(new_tape) == ["Hadamard", "CRY"]
    controlled = new_tape.operations[-1]
    assert isinstance(controlled, ControlledOp)
    assert controlled.wires.tolist() == [0, 1]
    # The classical condition is gone: only a terminal measurement remains.
    assert new_tape.measurements == tape.measurements
    assert fn([2.5]) == 2.5


def test_plain_measurement_object_is_passed_through_unchanged():
    def build():
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.RY)(0.5, wires=1)
        qp.expval(qp.Z(1))

    tape = make_tape(build)
    new_tape = defer_measurements(tape)[0][0]
    assert new_tape.measurements[0] is tape.measurements[0]


def test_reset_measurement_allocates_auxiliary_wire_and_resets():
    def build():
        qp.Hadamard(0)
        m0 = qp.measure(0, reset=True)
        qp.cond(m0, qp.RY)(0.5, wires=1)
        qp.expval(qp.Z(1))

    tape = make_tape(build)
    new_tape = defer_measurements(tape)[0][0]
    assert op_names(new_tape) == ["Hadamard", "CNOT", "CNOT", "CRY"]
    copy_out, reset_back = new_tape.operations[1], new_tape.operations[2]
    assert copy_out.wires.tolist() == [0, 2]
    assert reset_back.wires.tolist() == [2, 0]
    # The conditional is controlled on the auxiliary wire holding the outcome.
    assert new_tape.operations[3].wires.tolist() == [2, 1]


def test_reuse_without_reset_does_not_add_reset_gate():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.X(0)
        qp.expval(qp.Z(1))

    new_tape = defer_measurements(tape)[0][0]
    names = op_names(new_tape)
    # One storage CNOT, but no reset CNOT because reset=False.
    assert names.count("CNOT") == 1
    storage = new_tape.operations[names.index("CNOT")]
    assert storage.wires.tolist() == [0, 2]
    assert "PauliX" in names


def test_postselection_inserts_projector():
    def build():
        qp.Hadamard(0)
        m0 = qp.measure(0, postselect=1)
        qp.cond(m0, qp.RY)(0.5, wires=1)
        qp.expval(qp.Z(1))

    tape = make_tape(build)
    new_tape = defer_measurements(tape)[0][0]
    projectors = [op for op in new_tape.operations if type(op).__name__ == "BasisStateProjector"]
    assert len(projectors) == 1
    assert projectors[0].wires.tolist() == [0]
    # Postselecting |1> makes the condition deterministic, so no control is needed.
    assert op_names(new_tape) == ["Hadamard", "BasisStateProjector", "RY"]


def test_postselect_one_with_reset_applies_pauli_x():
    with QuantumTape() as tape:
        qp.measure(0, postselect=1, reset=True)
        qp.expval(qp.Z(1))

    new_tape = defer_measurements(tape)[0][0]
    names = op_names(new_tape)
    assert names == ["BasisStateProjector", "CNOT", "PauliX"]
    assert new_tape.operations[1].wires.tolist() == [0, 2]
    assert new_tape.operations[2].wires.tolist() == [0]


def test_postselect_zero_with_reset_applies_no_reset_gate():
    with QuantumTape() as tape:
        qp.measure(0, postselect=0, reset=True)
        qp.expval(qp.Z(1))

    new_tape = defer_measurements(tape)[0][0]
    assert op_names(new_tape) == ["BasisStateProjector", "CNOT"]
    assert new_tape.operations[1].wires.tolist() == [0, 2]


def test_allow_postselect_false_raises_for_postselected_circuit():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        qp.measure(0, postselect=1)
        qp.expval(qp.Z(1))
    with pytest.raises(ValueError, match="Postselection is not allowed"):
        defer_measurements(tape, allow_postselect=False)


def test_allow_postselect_false_is_fine_without_postselection():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.RY)(0.5, wires=1)
        qp.expval(qp.Z(1))
    tapes, _ = defer_measurements(tape, allow_postselect=False)
    assert len(tapes) == 1


# ---------------------------------------------------------------------------
# defer_measurements: reduce_postselected
# ---------------------------------------------------------------------------


def _postselected_tape():
    with QuantumTape() as tape:
        qp.RX(0.6, 0)
        qp.RX(0.6, 1)
        qp.RX(0.6, 2)
        mcm0 = qp.measure(0, postselect=0, reset=False)
        mcm1 = qp.measure(1, postselect=None, reset=True)
        mcm2 = qp.measure(2, postselect=1, reset=False)
        qp.cond(mcm0 + mcm1 + mcm2 == 1, qp.RX)(0.5, 3)
        qp.expval(qp.Z(0) @ qp.Z(3))
    return tape


def test_reduce_postselected_true_uses_fewer_controls():
    new_tape = defer_measurements(_postselected_tape(), reduce_postselected=True)[0][0]
    controlled = non_trivial_controlled_ops(new_tape)
    assert len(controlled) == 1
    assert controlled[0].wires.tolist() == [5, 3]


def test_reduce_postselected_false_uses_all_controls():
    new_tape = defer_measurements(_postselected_tape(), reduce_postselected=False)[0][0]
    controlled = non_trivial_controlled_ops(new_tape)
    # Three combinations of (mcm0, mcm1, mcm2) satisfy the == 1 condition.
    assert len(controlled) == 3
    for op in controlled:
        assert set(op.wires.tolist()) == {2, 4, 5, 3}
        assert len(op.wires) == 4


# ---------------------------------------------------------------------------
# defer_measurements: repeated measurements and wire mapping
# ---------------------------------------------------------------------------


def test_repeated_measurements_map_to_distinct_control_wires():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0)
        m1 = qp.measure(0)
        qp.cond(m0 == m1, qp.RY)(0.5, wires=1)
        qp.expval(qp.Z(1))

    new_tape = defer_measurements(tape)[0][0]
    # The first outcome is stored on the auxiliary wire 2, the second reuses wire 0.
    storage = [op for op in new_tape.operations if type(op).__name__ == "CNOT"]
    assert len(storage) == 1
    assert storage[0].wires.tolist() == [0, 2]
    controlled = non_trivial_controlled_ops(new_tape)
    assert len(controlled) == 2
    for op in controlled:
        assert set(op.wires.tolist()) == {0, 2, 1}
        assert len(op.wires) == 3


def test_string_wires_allocate_integer_auxiliary_wire_zero():
    with QuantumTape() as tape:
        qp.Hadamard("a")
        m0 = qp.measure("a", reset=True)
        qp.cond(m0, qp.RY)(0.5, wires="b")
        qp.expval(qp.Z("b"))

    new_tape = defer_measurements(tape)[0][0]
    assert new_tape.operations[1].wires.tolist() == ["a", 0]
    assert new_tape.operations[2].wires.tolist() == [0, "a"]
    assert new_tape.operations[3].wires.tolist() == [0, "b"]


def test_terminal_measurement_with_measurement_value_is_remapped():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0, reset=True)
        qp.expval(m0)

    new_tape = defer_measurements(tape)[0][0]
    new_mp = new_tape.measurements[0]
    assert isinstance(new_mp.mv, MeasurementValue)
    assert new_mp.mv.wires.tolist() == [1]


def test_terminal_measurement_list_of_measurement_values_is_remapped():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        qp.Hadamard(1)
        m0 = qp.measure(0)
        m1 = qp.measure(1)
        qp.sample([m0, m1])

    new_tape = defer_measurements(tape)[0][0]
    new_mp = new_tape.measurements[0]
    assert isinstance(new_mp, SampleMP)
    assert isinstance(new_mp.mv, list)
    assert all(isinstance(val, MeasurementValue) for val in new_mp.mv)
    assert [val.wires.tolist() for val in new_mp.mv] == [[2], [3]]


def test_counts_measurement_preserves_all_outcomes():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.counts(op=m0, all_outcomes=True)

    new_tape = defer_measurements(tape)[0][0]
    new_mp = new_tape.measurements[0]
    assert isinstance(new_mp, CountsMP)
    assert new_mp.all_outcomes is True
    assert isinstance(new_mp.mv, MeasurementValue)


def test_classical_processing_function_is_preserved():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.expval(m0 + 1)

    new_tape = defer_measurements(tape)[0][0]
    new_mv = new_tape.measurements[0].mv
    assert new_mv.has_processing
    assert [new_mv[0], new_mv[1]] == [1, 2]


# ---------------------------------------------------------------------------
# defer_measurements: broadcasting
# ---------------------------------------------------------------------------


def test_postselection_with_broadcasting_expands_tapes():
    with QuantumTape() as tape:
        qp.RX(np.array([0.1, 0.2, 0.3]), wires=0)
        qp.measure(0, postselect=1)
        qp.expval(qp.Z(1))

    assert tape.batch_size == 3
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 3
    assert all(t.batch_size is None for t in tapes)
    assert all("BasisStateProjector" in op_names(t) for t in tapes)


def test_postselection_with_broadcasted_sample_raises():
    with QuantumTape() as tape:
        qp.RX(np.array([0.1, 0.2, 0.3]), wires=0)
        qp.measure(0, postselect=1)
        qp.sample(wires=[1])

    with pytest.raises(ValueError, match="Returning qp.sample is not supported"):
        defer_measurements(tape)


def test_broadcasting_without_postselection_keeps_single_batched_tape():
    with QuantumTape() as tape:
        qp.RX(np.array([0.1, 0.2, 0.3]), wires=0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.RY)(0.5, wires=1)
        qp.expval(qp.Z(1))

    assert tape.batch_size == 3
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0].batch_size == 3


# ---------------------------------------------------------------------------
# _add_control_gate
# ---------------------------------------------------------------------------


def _conditional_for(condition_builder):
    with QuantumTape() as tape:
        m0 = qp.measure(0)
        m1 = qp.measure(1, postselect=1)
        qp.cond(condition_builder(m0, m1), qp.RY)(0.5, wires=2)
    return tape.operations[-1]


def _control_wire_map(cond):
    """Deterministically map the free measurement to wire 10 and the postselected one to 11."""
    measurements = cond.meas_val.measurements
    free = next(m for m in measurements if m.postselect is None)
    postselected = next(m for m in measurements if m.postselect is not None)
    return {free.meas_uid: 10, postselected.meas_uid: 11}


def test_add_control_gate_reduce_postselected_uses_only_free_measurements():
    cond = _conditional_for(lambda m0, m1: m0 + m1 == 2)
    ops = _add_control_gate(cond, _control_wire_map(cond), reduce_postselected=True)
    assert len(ops) == 1
    assert set(ops[0].wires.tolist()) == {10, 2}
    assert len(ops[0].wires) == 2


def test_add_control_gate_without_reduction_uses_all_measurements():
    cond = _conditional_for(lambda m0, m1: m0 + m1 == 2)
    ops = _add_control_gate(cond, _control_wire_map(cond), reduce_postselected=False)
    assert len(ops) == 1
    assert set(ops[0].wires.tolist()) == {10, 11, 2}
    assert len(ops[0].wires) == 3


def test_add_control_gate_fully_postselected_branch_returns_base_operation():
    with QuantumTape() as tape:
        m0 = qp.measure(0, postselect=1)
        qp.cond(m0, qp.RY)(0.5, wires=2)
    cond = tape.operations[-1]
    control_wires = {m.meas_uid: 7 for m in cond.meas_val.measurements}
    ops = _add_control_gate(cond, control_wires, reduce_postselected=True)
    assert len(ops) == 1
    # Empty branch -> the base operation is emitted without any control.
    assert type(ops[0]).__name__ == "RY"
    assert ops[0].wires.tolist() == [2]


def test_add_control_gate_skips_false_branches():
    with QuantumTape() as tape:
        m0 = qp.measure(0, postselect=0)
        qp.cond(m0, qp.RY)(0.5, wires=2)
    cond = tape.operations[-1]
    control_wires = {m.meas_uid: 7 for m in cond.meas_val.measurements}
    assert _add_control_gate(cond, control_wires, reduce_postselected=True) == []


# ---------------------------------------------------------------------------
# Execution level invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta", [0.2, 0.7, 1.3])
def test_deferred_execution_matches_native_mid_circuit_measurement(theta):
    dev = qp.device("default.qubit", wires=4)

    def circuit(x):
        qp.RY(x, wires=0)
        qp.Hadamard(1)
        m0 = qp.measure(1, reset=True)
        qp.cond(m0, qp.RY)(0.3, wires=0)
        qp.CNOT([0, 2])
        return qp.expval(qp.Z(0))

    native = qp.QNode(circuit, dev)
    deferred = qp.QNode(qp.defer_measurements(circuit), dev)
    assert np.allclose(native(theta), deferred(theta))


@pytest.mark.parametrize("theta", [0.2, 0.7])
def test_deferred_postselection_matches_native(theta):
    dev = qp.device("default.qubit", wires=3)

    def circuit(x):
        qp.RY(x, wires=0)
        qp.Hadamard(1)
        m0 = qp.measure(1, postselect=1)
        qp.cond(m0, qp.RY)(0.3, wires=0)
        return qp.expval(qp.Z(0))

    native = qp.QNode(circuit, dev)
    deferred = qp.QNode(qp.defer_measurements(circuit), dev)
    assert np.allclose(native(theta), deferred(theta))


def test_qfunc_transform_returns_a_callable_reproducing_the_tape():
    def circuit(x):
        qp.RY(x, wires=0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.RX)(0.25, wires=1)
        return qp.expval(qp.Z(1))

    transformed = defer_measurements(circuit)
    assert callable(transformed)

    with QuantumTape() as tape:
        transformed(0.5)

    # The transformed queuing function no longer records mid-circuit measurements.
    assert mid_measures(tape) == []
    assert any(isinstance(op, ControlledOp) for op in tape.operations)


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------


def test_check_tape_validity_allows_postselection_counts_with_broadcasting():
    """Only SampleMP is restricted with postselection + broadcasting."""
    with QuantumTape() as tape:
        qp.RX(np.array([0.1, 0.2]), wires=0)
        qp.measure(0, postselect=1)
        qp.counts(wires=[1])

    assert tape.batch_size == 2
    assert _check_tape_validity(tape) is None
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 2


def test_no_mcm_bypasses_wireless_measurement_validation():
    """A tape with no mid-circuit measurements is returned before validation runs."""
    with QuantumTape() as tape:
        qp.Hadamard(0)
        qp.probs()

    tapes, fn = defer_measurements(tape)
    assert tapes[0] is tape
    assert fn is null_postprocessing


def test_num_wires_kwarg_is_accepted_without_program_capture():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.RY)(0.1, wires=1)
        qp.expval(qp.Z(1))

    tapes, _ = defer_measurements(tape, num_wires=5)
    assert op_names(tapes[0]) == ["Hadamard", "CRY"]


def test_tape_without_terminal_measurements_is_transformed():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.X)(wires=1)

    new_tape = defer_measurements(tape)[0][0]
    assert new_tape.measurements == []
    assert op_names(new_tape) == ["Hadamard", "CNOT"]
    assert new_tape.operations[-1].wires.tolist() == [0, 1]


def test_two_reset_measurements_use_consecutive_auxiliary_wires():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        qp.Hadamard(1)
        m0 = qp.measure(0, reset=True)
        m1 = qp.measure(1, reset=True)
        qp.cond(m0, qp.RY)(0.1, wires=2)
        qp.cond(m1, qp.RY)(0.2, wires=2)
        qp.expval(qp.Z(2))

    new_tape = defer_measurements(tape)[0][0]
    copies = [op for op in new_tape.operations if isinstance(op, qp.CNOT)]
    assert [op.wires.tolist() for op in copies] == [[0, 3], [3, 0], [1, 4], [4, 1]]
    controlled = non_trivial_controlled_ops(new_tape)
    assert [op.wires.tolist() for op in controlled] == [[3, 2], [4, 2]]


def test_repeated_measurements_terminal_mv_maps_to_distinct_wires():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0)
        m1 = qp.measure(0)
        qp.expval(m0 + m1)

    new_tape = defer_measurements(tape)[0][0]
    new_mv = new_tape.measurements[0].mv
    assert set(new_mv.wires.tolist()) == {1, 2}
    assert len(new_mv.wires) == 2
    storage = [op for op in new_tape.operations if isinstance(op, qp.CNOT)]
    assert [op.wires.tolist() for op in storage] == [[0, 1], [0, 2]]


def test_terminal_mv_without_reset_still_adds_storage_cnot():
    """Referencing an outcome in a terminal measurement marks its wire as reused."""
    with QuantumTape() as tape:
        qp.Hadamard(0)
        m0 = qp.measure(0)
        qp.expval(m0)

    new_tape = defer_measurements(tape)[0][0]
    assert op_names(new_tape) == ["Hadamard", "CNOT"]
    assert new_tape.operations[1].wires.tolist() == [0, 1]
    assert new_tape.measurements[0].mv.wires.tolist() == [1]


def test_list_measurement_values_preserve_classical_processing():
    with QuantumTape() as tape:
        qp.Hadamard(0)
        qp.Hadamard(1)
        m0 = qp.measure(0)
        m1 = qp.measure(1)
        qp.sample([m0 + 1, m1])

    new_tape = defer_measurements(tape)[0][0]
    new_mvs = new_tape.measurements[0].mv
    assert [mv.has_processing for mv in new_mvs] == [True, False]
    assert new_mvs[0][0] == 1 and new_mvs[0][1] == 2


def test_reduce_postselected_defaults_to_true():
    default_tape = defer_measurements(_postselected_tape())[0][0]
    explicit_tape = defer_measurements(_postselected_tape(), reduce_postselected=True)[0][0]
    assert op_names(default_tape) == op_names(explicit_tape)
    assert [op.wires.tolist() for op in default_tape.operations] == [
        op.wires.tolist() for op in explicit_tape.operations
    ]


def test_add_control_gate_two_free_measurements_yields_two_branches():
    with QuantumTape() as tape:
        m0 = qp.measure(0)
        m1 = qp.measure(1)
        qp.cond(m0 + m1 == 1, qp.RY)(0.5, wires=2)
    cond = tape.operations[-1]
    control_wires = {m.meas_uid: 10 + i for i, m in enumerate(cond.meas_val.measurements)}
    ops = _add_control_gate(cond, control_wires, reduce_postselected=True)
    assert len(ops) == 2
    for op in ops:
        assert len(op.wires) == 3
        assert set(op.wires.tolist()) == {10, 11, 2}


@pytest.mark.parametrize("theta", [0.3, 1.1])
def test_reduce_postselected_false_execution_matches_native(theta):
    dev = qp.device("default.qubit", wires=4)

    def circuit(x):
        qp.RX(x, 0)
        qp.RX(0.3, 1)
        m0 = qp.measure(0, postselect=0)
        m1 = qp.measure(1)
        qp.cond(m0 + m1 == 1, qp.RX)(0.4, 2)
        return qp.expval(qp.Z(2))

    native = qp.QNode(circuit, dev)
    deferred = qp.QNode(qp.defer_measurements(circuit, reduce_postselected=False), dev)
    assert np.allclose(native(theta), deferred(theta))
