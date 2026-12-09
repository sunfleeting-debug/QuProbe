"""Deterministic pytest suite for pennylane.transforms.defer_measurements."""

import inspect

import numpy as np
import pytest

import pennylane as qp
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP
from pennylane.ops.mid_measure import MeasurementValue, MidMeasure
from pennylane.tape import QuantumScript
from pennylane.wires import Wires

import pennylane.transforms.defer_measurements as dm_transform

# The public name is a Transform object; the underlying module holds the helpers.
dm = inspect.getmodule(dm_transform.tape_transform)
defer_measurements = dm.defer_measurements


def make_tape(qfunc):
    with qp.queuing.QueuingManager.stop_recording():
        return qp.tape.make_qscript(qfunc)()


# ---------------------------------------------------------------------------
# null_postprocessing
# ---------------------------------------------------------------------------
def test_null_postprocessing_returns_first():
    assert dm.null_postprocessing([1, 2, 3]) == 1
    assert dm.null_postprocessing(["a"]) == "a"


# ---------------------------------------------------------------------------
# _check_tape_validity
# ---------------------------------------------------------------------------
def test_check_tape_validity_ok():
    tape = make_tape(lambda: (qp.RX(0.1, 0), qp.expval(qp.Z(0))))
    assert dm._check_tape_validity(tape) is None


def test_check_tape_validity_cv_operation():
    with qp.queuing.QueuingManager.stop_recording():
        tape = QuantumScript([qp.NumberOperator(0)], [qp.expval(qp.QuadOperator(0.0, 0))])
    with pytest.raises(ValueError, match="Continuous variable operations"):
        dm._check_tape_validity(tape)


def test_check_tape_validity_cv_observable():
    with qp.queuing.QueuingManager.stop_recording():
        tape = QuantumScript([qp.RX(0.1, 0)], [qp.expval(qp.QuadOperator(0.0, 0))])
    with pytest.raises(ValueError, match="Continuous variable operations"):
        dm._check_tape_validity(tape)


def test_check_tape_validity_identity_cv_allowed():
    # Identity is a CV operation but should be allowed.
    with qp.queuing.QueuingManager.stop_recording():
        tape = QuantumScript([qp.Identity(0)], [qp.expval(qp.Z(0))])
    assert dm._check_tape_validity(tape) is None


@pytest.mark.parametrize("mp_factory", [qp.counts, qp.probs, qp.sample])
def test_check_tape_validity_measurement_without_wires(mp_factory):
    with qp.queuing.QueuingManager.stop_recording():
        tape = QuantumScript([qp.measure(0)], [mp_factory()])
    with pytest.raises(ValueError, match="without specifying wires"):
        dm._check_tape_validity(tape)


def test_check_tape_validity_state_mp():
    with qp.queuing.QueuingManager.stop_recording():
        tape = QuantumScript([qp.measure(0)], [qp.state()])
    with pytest.raises(ValueError, match="Cannot use StateMP"):
        dm._check_tape_validity(tape)


def test_check_tape_validity_postselect_broadcast_sample():
    def f():
        qp.RX(np.zeros(3), 0)
        qp.measure(0, postselect=1)
        return qp.sample(wires=0)

    tape = make_tape(f)
    assert tape.batch_size == 3
    with pytest.raises(ValueError, match="not supported when postselecting"):
        dm._check_tape_validity(tape)


# ---------------------------------------------------------------------------
# _collect_mid_measure_info
# ---------------------------------------------------------------------------
def test_collect_mid_measure_info_no_mcm():
    tape = make_tape(lambda: (qp.RX(0.1, 0), qp.expval(qp.Z(0))))
    assert dm._collect_mid_measure_info(tape) == ([], set(), False, False)


def test_collect_mid_measure_info_reuse():
    def f():
        qp.measure(0)
        qp.RY(0.3, 0)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    measured, reused, repeated, postselecting = dm._collect_mid_measure_info(tape)
    assert measured == [0]
    assert reused == {0}
    assert repeated is False
    assert postselecting is False


def test_collect_mid_measure_info_reset():
    def f():
        qp.measure(0, reset=True)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    measured, reused, repeated, postselecting = dm._collect_mid_measure_info(tape)
    assert measured == [0]
    assert reused == {0}
    assert repeated is False
    assert postselecting is False


def test_collect_mid_measure_info_repeated_measurements():
    def f():
        qp.measure(0)
        qp.measure(0)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    measured, reused, repeated, postselecting = dm._collect_mid_measure_info(tape)
    assert measured == [0, 0]
    assert repeated is True


def test_collect_mid_measure_info_postselecting():
    def f():
        qp.measure(0, postselect=1)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    _, _, _, postselecting = dm._collect_mid_measure_info(tape)
    assert postselecting is True


# ---------------------------------------------------------------------------
# defer_measurements: no mid-circuit measurements
# ---------------------------------------------------------------------------
def test_defer_measurements_no_mcm_returns_tape_unchanged():
    tape = make_tape(lambda: (qp.RX(0.1, 0), qp.expval(qp.Z(0))))
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape
    assert fn is dm.null_postprocessing


# ---------------------------------------------------------------------------
# defer_measurements: basic conditional
# ---------------------------------------------------------------------------
def test_defer_measurements_basic_conditional():
    def f():
        qp.RX(0.5, 0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.RY)(0.3, 0)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    # No MidMeasure or Conditional should remain.
    assert not any(isinstance(op, MidMeasure) for op in new_tape.operations)
    assert not any(op.__class__.__name__ == "Conditional" for op in new_tape.operations)
    # The conditional RY should become a controlled operation.
    assert any(op.__class__.__name__ == "CRY" for op in new_tape.operations)


def test_defer_measurements_returns_single_tape_and_fn():
    def f():
        qp.measure(0)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    result = defer_measurements(tape)
    assert isinstance(result, tuple)
    assert len(result) == 2
    tapes, fn = result
    assert isinstance(tapes, list)
    assert callable(fn)


# ---------------------------------------------------------------------------
# defer_measurements: postselection
# ---------------------------------------------------------------------------
def test_defer_measurements_postselect_adds_projector():
    def f():
        qp.measure(0, postselect=1)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    projectors = [
        op for op in new_tape.operations if op.__class__.__name__ == "BasisStateProjector"
    ]
    assert len(projectors) == 1
    assert projectors[0].wires == Wires(0)


def test_defer_measurements_postselect_not_allowed():
    def f():
        qp.measure(0, postselect=1)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    with pytest.raises(ValueError, match="Postselection is not allowed"):
        defer_measurements(tape, allow_postselect=False)


# ---------------------------------------------------------------------------
# defer_measurements: reset
# ---------------------------------------------------------------------------
def test_defer_measurements_reset_adds_cnot():
    def f():
        qp.measure(0, reset=True)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    cnots = [op for op in new_tape.operations if op.__class__.__name__ == "CNOT"]
    # One CNOT to store the outcome, one to reset.
    assert len(cnots) == 2


def test_defer_measurements_reset_postselect_one_uses_pauli_x():
    def f():
        qp.measure(0, reset=True, postselect=1)
        return qp.expval(qp.Z(0))

    tape = make_tape(f)
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    xs = [op for op in new_tape.operations if op.__class__.__name__ == "PauliX"]
    assert len(xs) == 1


# ---------------------------------------------------------------------------
# defer_measurements: reduce_postselected
# ---------------------------------------------------------------------------
def test_defer_measurements_reduce_postselected_off():
    def f():
        qp.measure(0, postselect=0)
        m1 = qp.measure(1)
        qp.cond(m1, qp.RY)(0.3, 2)
        return qp.expval(qp.Z(2))

    tape = make_tape(f)
    tapes_reduced, _ = defer_measurements(tape, reduce_postselected=True)
    tapes_full, _ = defer_measurements(tape, reduce_postselected=False)
    n_reduced = sum(
        op.__class__.__name__ == "Controlled" for op in tapes_reduced[0].operations
    )
    n_full = sum(op.__class__.__name__ == "Controlled" for op in tapes_full[0].operations)
    assert n_full >= n_reduced


# ---------------------------------------------------------------------------
# _add_control_gate
# ---------------------------------------------------------------------------
def test_add_control_gate_reduce_postselected():
    def f():
        m0 = qp.measure(0, postselect=0)
        m1 = qp.measure(1)
        qp.cond(m1, qp.RY)(0.3, 2)
        return qp.expval(qp.Z(2))

    tape = make_tape(f)
    cond_op = [op for op in tape.operations if op.__class__.__name__ == "Conditional"][0]
    control_wires = {m.meas_uid: m.wires[0] for m in cond_op.meas_val.measurements}
    ops = dm._add_control_gate(cond_op, control_wires, reduce_postselected=True)
    assert len(ops) >= 1
    ops_full = dm._add_control_gate(cond_op, control_wires, reduce_postselected=False)
    assert len(ops_full) >= len(ops)


# ---------------------------------------------------------------------------
# End-to-end QNode execution
# ---------------------------------------------------------------------------
def test_defer_measurements_qnode_execution():
    dev = qp.device("default.qubit", wires=3)

    @qp.qnode(dev)
    def node(x):
        qp.RY(x, 0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.RY)(x, 1)
        return qp.expval(qp.Z(1))

    transformed = qp.defer_measurements(node)
    result = transformed(0.5)
    assert np.isfinite(result)


def test_defer_measurements_qnode_matches_reference():
    dev = qp.device("default.qubit", wires=3)

    @qp.qnode(dev)
    def node(x):
        qp.RY(x, 0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.RY)(x, 1)
        return qp.expval(qp.Z(1))

    transformed = qp.defer_measurements(node)
    # Compare against a manual reference: measure in Z basis and condition.
    res = transformed(0.7)
    # Reference: p0 * <Z1>_no_ry + p1 * <Z1>_ry
    p0 = np.cos(0.7 / 2) ** 2
    p1 = np.sin(0.7 / 2) ** 2
    expected = p0 * 1.0 + p1 * np.cos(0.7)
    assert np.isclose(res, expected, atol=1e-6)


def test_defer_measurements_qnode_reset_reuse():
    dev = qp.device("default.qubit", wires=3)

    @qp.qnode(dev)
    def node(x):
        qp.RY(x, 0)
        qp.measure(0, reset=True)
        qp.RX(0.3, 0)
        return qp.expval(qp.Z(0))

    transformed = qp.defer_measurements(node)
    res = transformed(0.4)
    assert np.isfinite(res)


def test_defer_measurements_qnode_postselect():
    dev = qp.device("default.qubit", wires=2)

    @qp.qnode(dev)
    def node(x):
        qp.RY(x, 0)
        qp.measure(0, postselect=1)
        return qp.expval(qp.Z(0))

    transformed = qp.defer_measurements(node)
    res = transformed(0.5)
    # Postselecting on |1> forces <Z> = -1.
    assert np.isclose(res, -1.0, atol=1e-6)
