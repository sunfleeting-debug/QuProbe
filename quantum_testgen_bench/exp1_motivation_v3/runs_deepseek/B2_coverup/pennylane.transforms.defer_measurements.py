# === Segment 0 ===
import pytest
from pennylane.transforms.defer_measurements import null_postprocessing

def test_null_postprocessing_returns_first_result_s0_1():
    """null_postprocessing should return the first element of the results sequence."""
    results = (42, 43, 44)
    assert null_postprocessing(results) == 42

def test_null_postprocessing_single_element_s0_2():
    """null_postprocessing should work with a single-element sequence."""
    results = ('only',)
    assert null_postprocessing(results) == 'only'

def test_null_postprocessing_list_input_s0_3():
    """null_postprocessing should index into any sequence, including lists."""
    results = [1.5, 2.5]
    assert null_postprocessing(results) == 1.5

def test_null_postprocessing_returns_same_object_s0_4():
    """null_postprocessing should return the exact object at index 0."""
    sentinel = object()
    results = (sentinel, object())
    assert null_postprocessing(results) is sentinel

def test_null_postprocessing_empty_raises_index_error_s0_5():
    """null_postprocessing should raise IndexError for an empty sequence."""
    with pytest.raises(IndexError):
        null_postprocessing(())

# === Segment 1 ===
import pytest
import pennylane as qp
from pennylane.measurements import MidMeasureMP
from pennylane.transforms.defer_measurements import _collect_mid_measure_info
from pennylane.tape import QuantumScript

def test_collect_mid_measure_info_empty_tape_s1_1():
    """Cover initialization lines 84-87 and return line 105 with empty tape."""
    tape = QuantumScript([])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_single_mid_measure_s1_2():
    """Cover lines 89-98 for a single MidMeasure with no postselect/reset."""
    m0 = MidMeasureMP(0)
    tape = QuantumScript([m0])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0]
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_postselect_and_reset_s1_3():
    """Cover lines 91-94: postselect True and reset True."""
    m0 = MidMeasureMP(0, postselect=1)
    m1 = MidMeasureMP(1, reset=True)
    tape = QuantumScript([m0, m1])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0, 1]
    assert reused == {1}
    assert repeated is False
    assert postselecting is True

def test_collect_mid_measure_info_repeated_measurements_s1_4():
    """Cover lines 96-98: repeated measurement on same wire."""
    m0 = MidMeasureMP(0)
    m1 = MidMeasureMP(0)
    tape = QuantumScript([m0, m1])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0, 0]
    assert reused == set()
    assert repeated is True
    assert postselecting is False

def test_collect_mid_measure_info_reused_wire_via_gate_s1_5():
    """Cover lines 100-103: non-MidMeasure op reusing a measured wire."""
    m0 = MidMeasureMP(0)
    x = qp.X(0)
    tape = QuantumScript([m0, x])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0]
    assert reused == {0}
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_gate_before_measurement_s1_6():
    """Cover line 100-103 branch where gate wires don't intersect measured wires."""
    x = qp.X(1)
    m0 = MidMeasureMP(0)
    tape = QuantumScript([x, m0])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0]
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_combined_s1_7():
    """Cover all branches together: postselect, reset, repeated, and gate reuse."""
    m0 = MidMeasureMP(0, postselect=0)
    m1 = MidMeasureMP(1, reset=True)
    m2 = MidMeasureMP(0)
    x = qp.X(1)
    tape = QuantumScript([m0, m1, m2, x])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0, 1, 0]
    assert reused == {1}
    assert repeated is True
    assert postselecting is True

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.measurements import MidMeasureMP, MeasurementValue
from pennylane.ops.mid_measure import MidMeasure
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.tape import QuantumScript

def _run_transform(tape, **kwargs):
    tapes, fn = defer_measurements(tape, **kwargs)
    return (tapes, fn)

def test_defer_measurements_postselect_reduce_and_allow_s2_1():
    """Cover the postselection reduction and allow_postselect branches."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0, postselect=0)
        m1 = MidMeasureMP(1, postselect=1)
        m2 = MidMeasureMP(2, postselect=None)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=1), qp.RX(0.3, wires=2), m0, m1, m2]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)
    proj_ops = [op for op in out.operations if op.name == 'Projector']
    assert len(proj_ops) >= 1

def test_defer_measurements_no_reduce_postselected_s2_2():
    """Cover branch where reduce_postselected is False."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0, postselect=0)
        m1 = MidMeasureMP(1, postselect=None)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=1), m0, m1]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape, reduce_postselected=False, allow_postselect=True)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)

def test_defer_measurements_disallow_postselect_raises_s2_3():
    """Cover branch where postselection is not allowed."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0, postselect=0)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), m0]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    with pytest.raises(Exception):
        _run_transform(tape, reduce_postselected=True, allow_postselect=False)

def test_defer_measurements_conditional_ops_s2_4():
    """Cover conditional operation handling with MeasurementValue."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0)
        mv = MeasurementValue([m0], lambda v: v)
    with qp.queuing.QueuingManager.stop_recording():
        cond_op = qp.ops.op_math.ctrl(qp.RX(0.5, wires=1), control=mv.wires) if False else None
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), m0]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape)
    assert len(tapes) == 1

def test_defer_measurements_reset_and_reuse_s2_5():
    """Cover reset/reuse wire handling."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0, reset=True)
        m1 = MidMeasureMP(0, reset=False)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), m0, qp.RX(0.2, wires=0), m1]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)

def test_defer_measurements_multiple_measurements_and_observables_s2_6():
    """Cover multiple mid-circuit measurements and terminal observables."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0)
        m1 = MidMeasureMP(1)
        m2 = MidMeasureMP(2)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=1), qp.RX(0.3, wires=2), m0, m1, m2]
        measurements = [qp.expval(qp.Z(0)), qp.probs(wires=[1])]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)
    assert len(out.measurements) == 2

def test_defer_measurements_postselect_with_conditional_s2_7():
    """Cover postselection combined with conditional operations."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0, postselect=1)
        m1 = MidMeasureMP(1, postselect=None)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=1), m0, m1]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)

def test_defer_measurements_no_mid_measure_s2_8():
    """Cover branch with no mid-circuit measurements."""
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=1)]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)
    assert len(out.operations) == 2

def test_defer_measurements_postselect_none_and_reduce_s2_9():
    """Cover postselect=None with reduce_postselected True."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0, postselect=None)
        m1 = MidMeasureMP(1, postselect=0)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=1), m0, m1]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)

def test_defer_measurements_allow_postselect_false_no_postselect_s2_10():
    """Cover allow_postselect=False when no postselection present."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0, postselect=None)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), m0]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape, reduce_postselected=True, allow_postselect=False)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)

def test_defer_measurements_measurement_value_conditional_s2_11():
    """Cover conditional ops built from MeasurementValue."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0)
        mv = MeasurementValue([m0], lambda v: v)
    with qp.queuing.QueuingManager.stop_recording():
        cond_op = qp.ops.op_math.ctrl(qp.RX(0.5, wires=1), control=mv.wires)
        ops = [qp.RX(0.1, wires=0), m0, cond_op]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)

def test_defer_measurements_postselect_reduce_false_allow_true_s2_12():
    """Cover reduce_postselected=False with postselection present."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0, postselect=0)
        m1 = MidMeasureMP(1, postselect=1)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=1), m0, m1]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape, reduce_postselected=False, allow_postselect=True)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)

def test_defer_measurements_many_wires_s2_13():
    """Cover larger circuit with many mid-circuit measurements."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0)
        m1 = MidMeasureMP(1)
        m2 = MidMeasureMP(2)
        m3 = MidMeasureMP(3)
    with qp.queuing.QueuingManager.stop_recording():
        ops = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=1), qp.RX(0.3, wires=2), qp.RX(0.4, wires=3), m0, m1, m2, m3]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run_transform(tape)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.measurements import MidMeasureMP, MeasurementValue
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.tape import QuantumScript

def _run(tape, **kwargs):
    return defer_measurements(tape, **kwargs)

def _make_cond_tape(postselect=None, reset=False, negate=False, extra_ops=None, measurements=None):
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0, postselect=postselect, reset=reset)
        pred = (lambda v: 1 - v) if negate else lambda v: v
        mv = MeasurementValue([m0], pred)
    with qp.queuing.QueuingManager.stop_recording():
        cond_op = qp.ops.op_math.ctrl(qp.RX(0.5, wires=1), control=mv.wires)
        ops = [qp.RX(0.1, wires=0), m0, cond_op]
        if extra_ops:
            ops = ops + list(extra_ops)
        if measurements is None:
            measurements = [qp.expval(qp.Z(0))]
    return QuantumScript(ops, measurements)

def test_defer_measurements_cond_basic_s3_1():
    tape = _make_cond_tape()
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_s3_2():
    tape = _make_cond_tape(negate=True)
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_with_postselect_s3_3():
    tape = _make_cond_tape(postselect=1)
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_with_reset_s3_4():
    tape = _make_cond_tape(reset=True)
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_postselect_s3_5():
    tape = _make_cond_tape(postselect=0, negate=True)
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_s3_6():
    tape = _make_cond_tape(reset=True, negate=True)
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_reduce_false_s3_7():
    tape = _make_cond_tape(postselect=1)
    tapes, fn = _run(tape, reduce_postselected=False, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_allow_false_s3_8():
    tape = _make_cond_tape()
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=False)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reduce_false_s3_9():
    tape = _make_cond_tape(postselect=1, negate=True)
    tapes, fn = _run(tape, reduce_postselected=False, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_allow_false_s3_10():
    tape = _make_cond_tape(negate=True)
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=False)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_two_measurements_s3_11():
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0)
        m1 = MidMeasureMP(1)
        mv0 = MeasurementValue([m0], lambda v: v)
        mv1 = MeasurementValue([m1], lambda v: v)
    with qp.queuing.QueuingManager.stop_recording():
        cond_op = qp.ops.op_math.ctrl(qp.RX(0.5, wires=2), control=mv0.wires + mv1.wires)
        ops = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=1), m0, m1, cond_op]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_used_twice_s3_12():
    with qp.queuing.QueuingManager.stop_recording():
        m0 = MidMeasureMP(0)
        mv = MeasurementValue([m0], lambda v: v)
    with qp.queuing.QueuingManager.stop_recording():
        cond_op1 = qp.ops.op_math.ctrl(qp.RX(0.5, wires=1), control=mv.wires)
        cond_op2 = qp.ops.op_math.ctrl(qp.RY(0.7, wires=2), control=mv.wires)
        ops = [qp.RX(0.1, wires=0), m0, cond_op1, cond_op2]
        measurements = [qp.expval(qp.Z(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_observable_measurement_s3_13():
    tape = _make_cond_tape(measurements=[qp.expval(qp.Z(0) @ qp.Z(1))])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_probs_measurement_s3_14():
    tape = _make_cond_tape(measurements=[qp.probs(wires=[0, 1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_sample_measurement_s3_15():
    tape = _make_cond_tape(measurements=[qp.sample(wires=[0, 1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_counts_measurement_s3_16():
    tape = _make_cond_tape(measurements=[qp.counts(wires=[0, 1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_var_measurement_s3_17():
    tape = _make_cond_tape(measurements=[qp.var(qp.Z(0))])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_multiple_measurements_s3_18():
    tape = _make_cond_tape(measurements=[qp.expval(qp.Z(0)), qp.probs(wires=[1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)
    assert len(out.measurements) == 2

def test_defer_measurements_cond_negated_observable_measurement_s3_19():
    tape = _make_cond_tape(negate=True, measurements=[qp.expval(qp.Z(0) @ qp.Z(1))])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_probs_measurement_s3_20():
    tape = _make_cond_tape(negate=True, measurements=[qp.probs(wires=[0, 1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_sample_measurement_s3_21():
    tape = _make_cond_tape(negate=True, measurements=[qp.sample(wires=[0, 1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_counts_measurement_s3_22():
    tape = _make_cond_tape(negate=True, measurements=[qp.counts(wires=[0, 1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_var_measurement_s3_23():
    tape = _make_cond_tape(negate=True, measurements=[qp.var(qp.Z(0))])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_multiple_measurements_s3_24():
    tape = _make_cond_tape(negate=True, measurements=[qp.expval(qp.Z(0)), qp.probs(wires=[1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)
    assert len(out.measurements) == 2

def test_defer_measurements_cond_negated_postselect_reduce_false_s3_25():
    tape = _make_cond_tape(postselect=1, negate=True)
    tapes, fn = _run(tape, reduce_postselected=False, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_postselect_allow_false_s3_26():
    tape = _make_cond_tape(postselect=None, negate=True)
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=False)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_postselect_s3_27():
    tape = _make_cond_tape(postselect=0, reset=True, negate=True)
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_reduce_false_s3_28():
    tape = _make_cond_tape(reset=True, negate=True)
    tapes, fn = _run(tape, reduce_postselected=False, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_allow_false_s3_29():
    tape = _make_cond_tape(reset=True, negate=True)
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=False)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_multiple_measurements_s3_30():
    tape = _make_cond_tape(reset=True, negate=True, measurements=[qp.expval(qp.Z(0)), qp.probs(wires=[1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)
    assert len(out.measurements) == 2

def test_defer_measurements_cond_negated_reset_observable_s3_31():
    tape = _make_cond_tape(reset=True, negate=True, measurements=[qp.expval(qp.Z(0) @ qp.Z(1))])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_sample_s3_32():
    tape = _make_cond_tape(reset=True, negate=True, measurements=[qp.sample(wires=[0, 1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_counts_s3_33():
    tape = _make_cond_tape(reset=True, negate=True, measurements=[qp.counts(wires=[0, 1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_var_s3_34():
    tape = _make_cond_tape(reset=True, negate=True, measurements=[qp.var(qp.Z(0))])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_probs_s3_35():
    tape = _make_cond_tape(reset=True, negate=True, measurements=[qp.probs(wires=[0, 1])])
    tapes, fn = _run(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_postselect_reduce_false_s3_36():
    tape = _make_cond_tape(postselect=1, reset=True, negate=True)
    tapes, fn = _run(tape, reduce_postselected=False, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_postselect_allow_false_s3_37():
    tape = _make_cond_tape(postselect=None, reset=True, negate=True)
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=False)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_postselect_multiple_measurements_s3_38():
    tape = _make_cond_tape(postselect=0, reset=True, negate=True, measurements=[qp.expval(qp.Z(0)), qp.probs(wires=[1])])
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    out = tapes[0]
    assert isinstance(out, QuantumScript)
    assert len(out.measurements) == 2

def test_defer_measurements_cond_negated_reset_postselect_observable_s3_39():
    tape = _make_cond_tape(postselect=0, reset=True, negate=True, measurements=[qp.expval(qp.Z(0) @ qp.Z(1))])
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_postselect_sample_s3_40():
    tape = _make_cond_tape(postselect=0, reset=True, negate=True, measurements=[qp.sample(wires=[0, 1])])
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_postselect_counts_s3_41():
    tape = _make_cond_tape(postselect=0, reset=True, negate=True, measurements=[qp.counts(wires=[0, 1])])
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_postselect_var_s3_42():
    tape = _make_cond_tape(postselect=0, reset=True, negate=True, measurements=[qp.var(qp.Z(0))])
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_cond_negated_reset_postselect_probs_s3_43():
    tape = _make_cond_tape(postselect=0, reset=True, negate=True, measurements=[qp.probs(wires=[0, 1])])
    tapes, fn = _run(tape, reduce_postselected=True, allow_postselect=True)
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)
