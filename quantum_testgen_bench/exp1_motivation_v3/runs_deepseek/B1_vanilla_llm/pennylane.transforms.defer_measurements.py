import warnings
from unittest.mock import patch

import numpy as np
import pytest

import pennylane as qp
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP, StateMP
from pennylane.ops.mid_measure import MidMeasure, MeasurementValue
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import (
    _check_tape_validity,
    _collect_mid_measure_info,
    _add_control_gate,
    null_postprocessing,
    defer_measurements,
)


# ---------------------------------------------------------------------------
# null_postprocessing
# ---------------------------------------------------------------------------

def test_null_postprocessing_returns_first_element():
    assert null_postprocessing([42, 43, 44]) == 42


def test_null_postprocessing_single_element():
    obj = object()
    assert null_postprocessing([obj]) is obj


# ---------------------------------------------------------------------------
# _check_tape_validity
# ---------------------------------------------------------------------------

def test_check_tape_validity_passes_for_simple_tape():
    tape = QuantumScript([qp.X(0)], [qp.expval(qp.Z(0))])
    _check_tape_validity(tape)


def test_check_tape_validity_raises_for_counts_without_wires():
    tape = QuantumScript([qp.X(0)], [CountsMP()])
    with pytest.raises(ValueError, match="Cannot use CountsMP"):
        _check_tape_validity(tape)


def test_check_tape_validity_raises_for_probability_without_wires():
    tape = QuantumScript([qp.X(0)], [ProbabilityMP()])
    with pytest.raises(ValueError, match="Cannot use ProbabilityMP"):
        _check_tape_validity(tape)


def test_check_tape_validity_raises_for_sample_without_wires():
    tape = QuantumScript([qp.X(0)], [SampleMP()])
    with pytest.raises(ValueError, match="Cannot use SampleMP"):
        _check_tape_validity(tape)


def test_check_tape_validity_allows_counts_with_wires():
    tape = QuantumScript([qp.X(0)], [CountsMP(wires=qp.wires.Wires(0))])
    _check_tape_validity(tape)


def test_check_tape_validity_raises_for_state_mp():
    tape = QuantumScript([qp.X(0)], [StateMP()])
    with pytest.raises(ValueError, match="Cannot use StateMP"):
        _check_tape_validity(tape)


def test_check_tape_validity_raises_for_cv_operations():
    from pennylane.operation import CVOperation
    cv_classes = [c for c in CVOperation.__subclasses__() if not getattr(c, "abstract", False)]
    if not cv_classes:
        pytest.skip("No concrete CV operation available")
    cv_cls = cv_classes[0]
    try:
        op = cv_cls(0.5, wires=0)
    except Exception:
        pytest.skip("Could not instantiate CV operation")
    tape = QuantumScript([op], [])
    with pytest.raises(ValueError, match="Continuous variable operations"):
        _check_tape_validity(tape)


def test_check_tape_validity_raises_for_postselect_with_broadcasting():
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(
        [mcm],
        [SampleMP(wires=qp.wires.Wires(0))],
        trainable_params=[],
    )
    tape = tape.copy()
    object.__setattr__(tape, "_batch_size", 3)
    with pytest.raises(ValueError, match="Returning qp.sample is not supported"):
        _check_tape_validity(tape)


# ---------------------------------------------------------------------------
# _collect_mid_measure_info
# ---------------------------------------------------------------------------

def test_collect_mid_measure_info_no_mid_measures():
    tape = QuantumScript([qp.X(0)], [qp.expval(qp.Z(0))])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False


def test_collect_mid_measure_info_single_mid_measure():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript([mcm], [])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0]
    assert reused == set()
    assert repeated is False
    assert postselecting is False


def test_collect_mid_measure_info_postselecting():
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript([mcm], [])
    _, _, _, postselecting = _collect_mid_measure_info(tape)
    assert postselecting is True


def test_collect_mid_measure_info_reset_marks_reused():
    mcm = MidMeasure(wires=0, reset=True)
    tape = QuantumScript([mcm], [])
    _, reused, _, _ = _collect_mid_measure_info(tape)
    assert 0 in reused


def test_collect_mid_measure_info_repeated_measurements():
    mcm1 = MidMeasure(wires=0)
    mcm2 = MidMeasure(wires=0)
    tape = QuantumScript([mcm1, mcm2], [])
    measured_wires, _, repeated, _ = _collect_mid_measure_info(tape)
    assert measured_wires == [0, 0]
    assert repeated is True


def test_collect_mid_measure_info_reused_wire_by_operation():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript([mcm, qp.X(0)], [])
    _, reused, _, _ = _collect_mid_measure_info(tape)
    assert 0 in reused


# ---------------------------------------------------------------------------
# defer_measurements - basic behavior
# ---------------------------------------------------------------------------

def test_defer_measurements_no_mid_measures_returns_tape():
    tape = QuantumScript([qp.X(0)], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape
    assert fn is null_postprocessing


def test_defer_measurements_simple_mid_measure():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript([mcm], [])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    # The mid-measure should be replaced by a CNOT
    assert any(isinstance(op, qp.CNOT) for op in new_tape.operations)
    assert not any(isinstance(op, MidMeasure) for op in new_tape.operations)


def test_defer_measurements_returns_null_postprocessing():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript([mcm], [])
    _, fn = defer_measurements(tape)
    assert fn is null_postprocessing


def test_defer_measurements_postselect_not_allowed():
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript([mcm], [])
    with pytest.raises(ValueError, match="Postselection is not allowed"):
        defer_measurements(tape, allow_postselect=False)


def test_defer_measurements_postselect_allowed():
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript([mcm], [])
    tapes, _ = defer_measurements(tape, allow_postselect=True)
    assert len(tapes) == 1
    # Projector should be present
    assert any(isinstance(op, qp.Projector) for op in tapes[0].operations)


def test_defer_measurements_reset_creates_cnot():
    mcm = MidMeasure(wires=0, reset=True)
    tape = QuantumScript([mcm], [])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    cnots = [op for op in new_tape.operations if isinstance(op, qp.CNOT)]
    assert len(cnots) >= 1


def test_defer_measurements_repeated_measurements_uses_aux_wire():
    mcm1 = MidMeasure(wires=0)
    mcm2 = MidMeasure(wires=0)
    tape = QuantumScript([mcm1, mcm2], [])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    assert any(isinstance(op, qp.CNOT) for op in new_tape.operations)


def test_defer_measurements_measurement_with_mv():
    mcm = MidMeasure(wires=0)
    mv = MeasurementValue([mcm])
    tape = QuantumScript([mcm], [qp.expval(qp.Z(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1


def test_defer_measurements_counts_with_mv():
    mcm = MidMeasure(wires=0)
    mv = MeasurementValue([mcm])
    tape = QuantumScript([mcm], [CountsMP(obs=mv)])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1


def test_defer_measurements_preserves_non_mid_measure_ops():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript([qp.H(1), mcm, qp.X(2)], [])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    assert any(isinstance(op, qp.H) for op in new_tape.operations)
    assert any(isinstance(op, qp.X) for op in new_tape.operations)


def test_defer_measurements_measurement_without_mv_unchanged():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript([mcm], [qp.expval(qp.Z(1))])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    assert len(new_tape.measurements) == 1
    assert isinstance(new_tape.measurements[0], qp.measurements.ExpectationMP)


# ---------------------------------------------------------------------------
# _add_control_gate
# ---------------------------------------------------------------------------

def test_add_control_gate_simple():
    mcm = MidMeasure(wires=0)
    mv = MeasurementValue([mcm])
    op = qp.ops.op_math.Conditional(qp.X(1), mv)
    control_wires = {mcm.meas_uid: 0}
    new_ops = _add_control_gate(op, control_wires, reduce_postselected=True)
    assert len(new_ops) >= 1


def test_add_control_gate_reduce_postselected_false():
    mcm = MidMeasure(wires=0)
    mv = MeasurementValue([mcm])
    op = qp.ops.op_math.Conditional(qp.X(1), mv)
    control_wires = {mcm.meas_uid: 0}
    new_ops = _add_control_gate(op, control_wires, reduce_postselected=False)
    assert len(new_ops) >= 1


def test_add_control_gate_with_postselect():
    mcm = MidMeasure(wires=0, postselect=1)
    mv = MeasurementValue([mcm])
    op = qp.ops.op_math.Conditional(qp.X(1), mv)
    control_wires = {mcm.meas_uid: 0}
    new_ops = _add_control_gate(op, control_wires, reduce_postselected=True)
    assert isinstance(new_ops, list)


# ---------------------------------------------------------------------------
# Integration-style tests
# ---------------------------------------------------------------------------

def test_defer_measurements_integration_with_qnode():
    dev = qp.device("default.qubit", wires=3)

    @defer_measurements
    def circuit():
        qp.H(0)
        m0 = qp.measure(0)
        qp.cond(m0, qp.X)(1)
        return qp.expval(qp.Z(1))

    assert callable(circuit)


def test_defer_measurements_multiple_mid_measures():
    mcm1 = MidMeasure(wires=0)
    mcm2 = MidMeasure(wires=1)
    tape = QuantumScript([mcm1, mcm2], [])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any(isinstance(op, MidMeasure) for op in new_tape.operations)


def test_defer_measurements_returns_tuple():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript([mcm], [])
    result = defer_measurements(tape)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_defer_measurements_tape_copy_preserves_measurements():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript([mcm], [qp.expval(qp.Z(1))])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    assert len(new_tape.measurements) == 1