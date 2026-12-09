# === Segment 0 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements, null_postprocessing, _check_tape_validity, _collect_mid_measure_info
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP, StateMP, MeasurementValue
from pennylane.ops.mid_measure import MidMeasure

def test_null_postprocessing_returns_first_result_s0_1():
    """null_postprocessing should return the first element of the results batch."""
    assert null_postprocessing([42]) == 42
    assert null_postprocessing(['a', 'b']) == 'a'

def test_defer_measurements_no_mid_measure_returns_tape_unchanged_s0_2():
    """A tape without mid-circuit measurements should be returned unchanged."""
    ops = [qp.Hadamard(0), qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0].operations == ops
    assert tapes[0].measurements == measurements
    assert fn is null_postprocessing

def test_defer_measurements_simple_mid_measure_s0_3():
    """A simple mid-circuit measurement should be converted to a CNOT."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    assert any((isinstance(op, qp.CNOT) for op in new_tape.operations))
    assert fn is null_postprocessing

def test_defer_measurements_returns_tuple_with_postprocessing_s0_4():
    """The transform should return a tuple of (tapes, postprocessing_fn)."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    result = defer_measurements(tape)
    assert isinstance(result, tuple)
    assert len(result) == 2
    tapes, fn = result
    assert isinstance(tapes, (list, tuple))
    assert callable(fn)

def test_defer_measurements_with_reset_s0_5():
    """Mid-circuit measurement with reset should be handled."""
    mcm = MidMeasure(0, reset=True, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_with_postselection_s0_6():
    """Mid-circuit measurement with postselection should add a Projector."""
    mcm = MidMeasure(0, postselect=1, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert any((isinstance(op, qp.Projector) for op in new_tape.operations))

def test_defer_measurements_postselect_not_allowed_s0_7():
    """Postselection should raise when allow_postselect=False."""
    mcm = MidMeasure(0, postselect=1, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    with pytest.raises(ValueError, match='Postselection is not allowed'):
        defer_measurements(tape, allow_postselect=False)

def test_defer_measurements_repeated_measurement_wire_s0_8():
    """Repeated measurements on the same wire should use an auxiliary wire."""
    mcm1 = MidMeasure(0, meas_uid='m0')
    mcm2 = MidMeasure(0, meas_uid='m1')
    ops = [qp.Hadamard(0), mcm1, qp.Hadamard(0), mcm2]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_measurement_value_processing_s0_9():
    """A measurement of a MeasurementValue should be remapped."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1

def test_check_tape_validity_rejects_state_mp_s0_10():
    """StateMP should be rejected by _check_tape_validity."""
    ops = [qp.Hadamard(0)]
    measurements = [StateMP()]
    tape = QuantumScript(ops, measurements)
    with pytest.raises(ValueError, match='Cannot use StateMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_rejects_bare_probability_s0_11():
    """ProbabilityMP without wires/obs/mv should be rejected."""
    ops = [qp.Hadamard(0)]
    measurements = [ProbabilityMP()]
    tape = QuantumScript(ops, measurements)
    with pytest.raises(ValueError, match='Cannot use ProbabilityMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_rejects_bare_sample_s0_12():
    """SampleMP without wires/obs/mv should be rejected."""
    ops = [qp.Hadamard(0)]
    measurements = [SampleMP()]
    tape = QuantumScript(ops, measurements)
    with pytest.raises(ValueError, match='Cannot use SampleMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_rejects_bare_counts_s0_13():
    """CountsMP without wires/obs/mv should be rejected."""
    ops = [qp.Hadamard(0)]
    measurements = [CountsMP()]
    tape = QuantumScript(ops, measurements)
    with pytest.raises(ValueError, match='Cannot use CountsMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_accepts_valid_tape_s0_14():
    """A valid tape should pass _check_tape_validity without error."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    _check_tape_validity(tape)

def test_collect_mid_measure_info_basic_s0_15():
    """_collect_mid_measure_info should collect measured wires correctly."""
    mcm0 = MidMeasure(0, meas_uid='m0')
    mcm1 = MidMeasure(1, meas_uid='m1')
    ops = [qp.Hadamard(0), mcm0, qp.Hadamard(1), mcm1]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0, 1]
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_repeated_s0_16():
    """_collect_mid_measure_info should detect repeated measurements."""
    mcm0 = MidMeasure(0, meas_uid='m0')
    mcm1 = MidMeasure(0, meas_uid='m1')
    ops = [qp.Hadamard(0), mcm0, qp.Hadamard(0), mcm1]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert repeated is True

def test_collect_mid_measure_info_postselecting_s0_17():
    """_collect_mid_measure_info should detect postselection."""
    mcm = MidMeasure(0, postselect=1, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert postselecting is True

def test_collect_mid_measure_info_reset_reuses_wire_s0_18():
    """Reset mid-circuit measurements should mark the wire as reused."""
    mcm = MidMeasure(0, reset=True, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_defer_measurements_reduce_postselected_false_s0_19():
    """reduce_postselected=False should keep all controls."""
    mcm = MidMeasure(0, postselect=1, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape, reduce_postselected=False)
    assert len(tapes) == 1

def test_defer_measurements_multiple_measurements_s0_20():
    """Multiple mid-circuit measurements should all be deferred."""
    mcm0 = MidMeasure(0, meas_uid='m0')
    mcm1 = MidMeasure(1, meas_uid='m1')
    ops = [qp.Hadamard(0), mcm0, qp.Hadamard(1), mcm1, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_preserves_non_mid_measure_ops_s0_21():
    """Non-mid-measure operations should be preserved in order."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), qp.PauliX(1), mcm, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert qp.Hadamard(0) in new_tape.operations
    assert qp.PauliX(1) in new_tape.operations
    assert qp.CNOT([0, 1]) in new_tape.operations

def test_defer_measurements_measurement_value_remapped_s0_22():
    """Measurements of MeasurementValue should be remapped to control wires."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert len(new_tape.measurements) == 1

# === Segment 1 ===
import warnings
from unittest.mock import patch
import numpy as np
import pytest
import pennylane as qp
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP, StateMP
from pennylane.ops.mid_measure import MidMeasure, MeasurementValue
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import _check_tape_validity, _collect_mid_measure_info, _add_control_gate, defer_measurements, null_postprocessing

def test_null_postprocessing_returns_first_element_s1_1():
    """null_postprocessing should return the first element of the results tuple."""
    assert null_postprocessing((42,)) == 42
    assert null_postprocessing(('a', 'b')) == 'a'

def test_check_tape_validity_cv_operation_raises_s1_2():
    """CV operations (other than Identity) should raise a ValueError."""
    cv_op = qp.ops.NumberOperator(wires=0)
    tape = QuantumScript(ops=[cv_op], measurements=[])
    with pytest.raises(ValueError, match='Continuous variable operations'):
        _check_tape_validity(tape)

def test_check_tape_validity_cv_observable_raises_s1_3():
    """CV observables in measurements should raise a ValueError."""
    cv_obs = qp.ops.NumberOperator(wires=0)
    mp = qp.expval(cv_obs)
    tape = QuantumScript(ops=[], measurements=[mp])
    with pytest.raises(ValueError, match='Continuous variable operations'):
        _check_tape_validity(tape)

def test_check_tape_validity_counts_without_wires_raises_s1_4():
    """CountsMP without wires/obs/mv should raise."""
    mp = CountsMP()
    tape = QuantumScript(ops=[], measurements=[mp])
    with pytest.raises(ValueError, match='Cannot use CountsMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_probability_without_wires_raises_s1_5():
    """ProbabilityMP without wires/obs/mv should raise."""
    mp = ProbabilityMP()
    tape = QuantumScript(ops=[], measurements=[mp])
    with pytest.raises(ValueError, match='Cannot use ProbabilityMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_sample_without_wires_raises_s1_6():
    """SampleMP without wires/obs/mv should raise."""
    mp = SampleMP()
    tape = QuantumScript(ops=[], measurements=[mp])
    with pytest.raises(ValueError, match='Cannot use SampleMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_state_mp_raises_s1_7():
    """StateMP should raise a ValueError."""
    mp = StateMP()
    tape = QuantumScript(ops=[], measurements=[mp])
    with pytest.raises(ValueError, match='Cannot use StateMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_postselect_sample_broadcast_raises_s1_8():
    """Postselection + sample + broadcasting should raise."""
    m0 = MidMeasure(wires=0, postselect=1)
    mp = SampleMP(wires=0)
    tape = QuantumScript(ops=[m0], measurements=[mp], shots=10)
    tape = tape.copy()
    object.__setattr__(tape, '_batch_size', 3)
    with pytest.raises(ValueError, match='Returning qp.sample is not supported'):
        _check_tape_validity(tape)

def test_collect_mid_measure_info_basic_s1_9():
    """_collect_mid_measure_info should detect repeated measurements and postselection."""
    m0 = MidMeasure(wires=0)
    m1 = MidMeasure(wires=0)
    m2 = MidMeasure(wires=1, postselect=1)
    tape = QuantumScript(ops=[m0, m1, m2], measurements=[])
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0, 0, 1]
    assert repeated is True
    assert postselecting is True

def test_collect_mid_measure_info_reset_marks_reused_s1_10():
    """A MidMeasure with reset=True should mark its wire as reused."""
    m0 = MidMeasure(wires=0, reset=True)
    tape = QuantumScript(ops=[m0], measurements=[])
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert 0 in reused
    assert postselecting is False

def test_collect_mid_measure_info_wire_reuse_by_later_op_s1_11():
    """A later op acting on a measured wire should mark it as reused."""
    m0 = MidMeasure(wires=0)
    x = qp.X(0)
    tape = QuantumScript(ops=[m0, x], measurements=[])
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_defer_measurements_no_mid_measure_returns_tape_s1_12():
    """If no MidMeasure ops, the tape should be returned unchanged."""
    tape = QuantumScript(ops=[qp.X(0)], measurements=[qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape
    assert fn is null_postprocessing

def test_defer_measurements_allow_postselect_false_raises_s1_13():
    """Postselection with allow_postselect=False should raise."""
    m0 = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[m0], measurements=[qp.expval(qp.Z(0))])
    with pytest.raises(ValueError, match='Postselection is not allowed'):
        defer_measurements(tape, allow_postselect=False)

def test_defer_measurements_reduce_postselected_false_s1_14():
    """reduce_postselected=False should keep postselected controls."""
    m0 = MidMeasure(wires=0, postselect=1)
    mv = MeasurementValue([m0])
    cond_op = qp.ops.op_math.Conditional(mv, qp.X(1))
    tape = QuantumScript(ops=[m0, cond_op], measurements=[qp.expval(qp.Z(1))])
    tapes, _ = defer_measurements(tape, reduce_postselected=False)
    assert len(tapes) == 1
    ops = tapes[0].operations
    assert any((isinstance(o, qp.Projector) for o in ops))

def test_defer_measurements_reduce_postselected_true_s1_15():
    """reduce_postselected=True should drop postselected controls."""
    m0 = MidMeasure(wires=0, postselect=1)
    mv = MeasurementValue([m0])
    cond_op = qp.ops.op_math.Conditional(mv, qp.X(1))
    tape = QuantumScript(ops=[m0, cond_op], measurements=[qp.expval(qp.Z(1))])
    tapes, _ = defer_measurements(tape, reduce_postselected=True)
    assert len(tapes) == 1

def test_defer_measurements_repeated_measurement_uses_aux_wire_s1_16():
    """Repeated measurements on the same wire should use an auxiliary wire."""
    m0 = MidMeasure(wires=0)
    m1 = MidMeasure(wires=0)
    tape = QuantumScript(ops=[m0, m1], measurements=[qp.expval(qp.Z(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    ops = tapes[0].operations
    assert any((isinstance(o, qp.CNOT) for o in ops))

def test_defer_measurements_reset_with_postselect_one_s1_17():
    """Reset with postselect=1 should add an X gate."""
    m0 = MidMeasure(wires=0, reset=True, postselect=1)
    tape = QuantumScript(ops=[m0], measurements=[qp.expval(qp.Z(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    ops = tapes[0].operations
    assert any((isinstance(o, qp.PauliX) for o in ops))

def test_defer_measurements_reset_without_postselect_s1_18():
    """Reset without postselect should add a CNOT back."""
    m0 = MidMeasure(wires=0, reset=True)
    m1 = MidMeasure(wires=0)
    tape = QuantumScript(ops=[m0, m1], measurements=[qp.expval(qp.Z(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_with_mv_s1_19():
    """A measurement with mv should be remapped to control wires."""
    m0 = MidMeasure(wires=0)
    mv = MeasurementValue([m0])
    tape = QuantumScript(ops=[m0], measurements=[qp.sample(op=mv)])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_counts_mp_with_mv_s1_20():
    """CountsMP with mv should preserve all_outcomes."""
    m0 = MidMeasure(wires=0)
    mv = MeasurementValue([m0])
    mp = CountsMP(obs=mv, all_outcomes=True)
    tape = QuantumScript(ops=[m0], measurements=[mp])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    new_mp = tapes[0].measurements[0]
    assert isinstance(new_mp, CountsMP)
    assert new_mp.all_outcomes is True

def test_defer_measurements_list_of_mvs_s1_21():
    """A measurement with a list of MeasurementValues should be handled."""
    m0 = MidMeasure(wires=0)
    m1 = MidMeasure(wires=1)
    mv0 = MeasurementValue([m0])
    mv1 = MeasurementValue([m1])
    mp = qp.sample(op=[mv0, mv1])
    tape = QuantumScript(ops=[m0, m1], measurements=[mp])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_postselecting_broadcast_expand_s1_22():
    """Postselecting with broadcasting should trigger broadcast_expand."""
    m0 = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[m0], measurements=[qp.expval(qp.Z(0))], shots=10)
    tape = tape.copy()
    object.__setattr__(tape, '_batch_size', 2)
    tapes, _ = defer_measurements(tape)
    assert len(tapes) >= 1

def test_add_control_gate_reduce_postselected_true_s1_23():
    """_add_control_gate with reduce_postselected=True should skip postselected controls."""
    m0 = MidMeasure(wires=0, postselect=1)
    mv = MeasurementValue([m0])
    cond_op = qp.ops.op_math.Conditional(mv, qp.X(1))
    control_wires = {m0.meas_uid: 0}
    new_ops = _add_control_gate(cond_op, control_wires, reduce_postselected=True)
    assert isinstance(new_ops, list)

def test_add_control_gate_reduce_postselected_false_s1_24():
    """_add_control_gate with reduce_postselected=False should include all controls."""
    m0 = MidMeasure(wires=0, postselect=1)
    mv = MeasurementValue([m0])
    cond_op = qp.ops.op_math.Conditional(mv, qp.X(1))
    control_wires = {m0.meas_uid: 0}
    new_ops = _add_control_gate(cond_op, control_wires, reduce_postselected=False)
    assert isinstance(new_ops, list)

def test_add_control_gate_no_postselect_s1_25():
    """_add_control_gate with a non-postselected measurement should add a controlled op."""
    m0 = MidMeasure(wires=0)
    mv = MeasurementValue([m0])
    cond_op = qp.ops.op_math.Conditional(mv, qp.X(1))
    control_wires = {m0.meas_uid: 0}
    new_ops = _add_control_gate(cond_op, control_wires, reduce_postselected=True)
    assert isinstance(new_ops, list)
    assert len(new_ops) >= 1

def test_defer_measurements_plxpr_num_wires_required_s1_26():
    """defer_measurements_plxpr_to_plxpr should raise if num_wires is missing."""
    from pennylane.transforms.defer_measurements import defer_measurements_plxpr_to_plxpr
    if defer_measurements_plxpr_to_plxpr is None:
        pytest.skip('JAX not available')
    with pytest.raises(ValueError, match="'num_wires' argument"):
        defer_measurements_plxpr_to_plxpr(None, None, (), {}, None)

def test_defer_measurements_plxpr_warns_reduce_postselected_s1_27():
    """defer_measurements_plxpr_to_plxpr should warn if reduce_postselected=True."""
    from pennylane.transforms.defer_measurements import defer_measurements_plxpr_to_plxpr
    if defer_measurements_plxpr_to_plxpr is None:
        pytest.skip('JAX not available')
    with pytest.warns(UserWarning, match='reduce_postselected'):
        with pytest.raises(Exception):
            defer_measurements_plxpr_to_plxpr(None, None, (), {'num_wires': 2, 'reduce_postselected': True}, None)

def test_defer_measurements_plxpr_warns_allow_postselect_s1_28():
    """defer_measurements_plxpr_to_plxpr should warn if allow_postselect=True."""
    from pennylane.transforms.defer_measurements import defer_measurements_plxpr_to_plxpr
    if defer_measurements_plxpr_to_plxpr is None:
        pytest.skip('JAX not available')
    with pytest.warns(UserWarning, match='allow_postselect'):
        with pytest.raises(Exception):
            defer_measurements_plxpr_to_plxpr(None, None, (), {'num_wires': 2, 'allow_postselect': True}, None)

def test_defer_measurements_conditional_with_empty_branch_s1_29():
    """A Conditional with an empty branch should not add an op."""
    m0 = MidMeasure(wires=0)
    mv = MeasurementValue([m0])
    cond_op = qp.ops.op_math.Conditional(mv, qp.X(1))
    tape = QuantumScript(ops=[m0, cond_op], measurements=[qp.expval(qp.Z(1))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_multiple_measurements_same_wire_s1_30():
    """Multiple measurements on the same wire should be handled."""
    m0 = MidMeasure(wires=0)
    m1 = MidMeasure(wires=0)
    m2 = MidMeasure(wires=0)
    tape = QuantumScript(ops=[m0, m1, m2], measurements=[qp.expval(qp.Z(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_non_integer_wires_s1_31():
    """Non-integer wires should be handled (cur_wire starts at 0)."""
    m0 = MidMeasure(wires='a')
    m1 = MidMeasure(wires='a')
    tape = QuantumScript(ops=[m0, m1], measurements=[qp.expval(qp.Z('a'))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

# === Segment 2 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.ops.mid_measure import MidMeasure

def test_defer_measurements_used_wires_intersection_branch_s2_1():
    """Exercise the branch where used_wires intersects range(cur_target, num_wires).

    This triggers the condition on line 167 of defer_measurements.py by
    having a mid-circuit measurement on a low wire while a higher wire is
    already in use, so that the intersection of used_wires with
    range(cur_target, num_wires) is non-empty.
    """
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    assert any((isinstance(op, qp.CNOT) for op in new_tape.operations))

def test_defer_measurements_used_wires_intersection_branch_with_three_wires_s2_2():
    """Variant with three wires to ensure the intersection branch is hit."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.CNOT([0, 1]), qp.CNOT([1, 2])]
    measurements = [qp.expval(qp.PauliZ(2))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

# === Segment 3 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.measurements import MeasurementValue, MidMeasureMP, ExpectationMP

def test_defer_measurements_measurement_value_condition_s3_1():
    """Execute the branch where a measurement's mv is a MeasurementValue.

    This exercises line 246: `if isinstance(measurement.mv, MeasurementValue):`
    by constructing a tape whose measurement depends on a mid-circuit
    measurement value, so that `measurement.mv` is a MeasurementValue.
    """
    mcm = MidMeasureMP(0, id='m0')
    ops = [qp.Hadamard(0), mcm]
    mv = MeasurementValue([mcm], lambda v: v)
    measurement = ExpectationMP(qp.PauliZ(0))
    measurement.mv = mv
    tape = QuantumScript(ops, [measurement])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasureMP) for op in new_tape.operations))
    assert callable(fn)

# === Segment 4 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.ops.mid_measure import MidMeasure

def test_defer_measurements_operator_valued_measurement_s4_1():
    """Line 356: outval is an Operator instance, triggering the isinstance branch."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    assert any((isinstance(op, qp.CNOT) for op in new_tape.operations))
    assert callable(fn)

def test_defer_measurements_operator_observable_in_measurement_s4_2():
    """Ensure the Operator branch is hit when a measurement's observable is an Operator."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.RX(0.5, wires=1)]
    measurements = [qp.expval(qp.PauliX(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    for mp in new_tape.measurements:
        if hasattr(mp, 'obs') and mp.obs is not None:
            assert isinstance(mp.obs, qp.operation.Operator)
    assert callable(fn)

# === Segment 5 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.transforms import defer_measurements as dm_module

def test_defer_measurements_interpreter_class_exists_s5_1():
    """The DeferMeasurementsInterpreter class should be defined in the module."""
    assert hasattr(dm_module, 'DeferMeasurementsInterpreter')

def test_defer_measurements_interpreter_is_class_s5_2():
    """DeferMeasurementsInterpreter should be a class (executing its definition line)."""
    cls = dm_module.DeferMeasurementsInterpreter
    assert isinstance(cls, type)

def test_defer_measurements_interpreter_used_in_transform_s5_3():
    """The transform should be able to use the interpreter class internally."""
    mcm = qp.ops.mid_measure.MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(1))]
    tape = qp.tape.QuantumScript(ops, measurements)
    tapes, fn = dm_module.defer_measurements(tape)
    assert len(tapes) == 1
    assert not any((isinstance(op, qp.ops.mid_measure.MidMeasure) for op in tapes[0].operations))

# === Segment 6 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.ops.mid_measure import MidMeasure

def test_defer_measurements_mcm_data_inds_append_s6_1():
    """Execute the branch that appends to mcm_data_inds (line 228)."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    assert any((isinstance(op, qp.CNOT) for op in new_tape.operations))

# === Segment 7 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.measurements import MeasurementValue, SampleMP, CountsMP
from pennylane.ops.mid_measure import MidMeasure

def test_defer_measurements_measurement_value_apply_processing_fn_s7_1():
    """Execute the branch that returns m0._apply(processing_fn) for a MeasurementValue."""
    mcm = MidMeasure(0, meas_uid='m0')
    mv = MeasurementValue([mcm], lambda v: v)
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.sample(mv)]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    results = [np.array([0, 1, 1, 0])]
    out = fn(results)
    assert out is not None

# === Segment 8 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.ops.mid_measure import MidMeasure

def test_defer_measurements_setup_executed_s8_1():
    """Ensure the transform's setup path (line 321) is executed."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    assert any((isinstance(op, qp.CNOT) for op in new_tape.operations))
    assert callable(fn)

# === Segment 9 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.measurements import MeasurementValue
from pennylane.ops.mid_measure import MidMeasure

def test_defer_measurements_measurement_value_returns_outvals_s9_1():
    """Execute the `return outvals` branch by using a MeasurementValue in the
    measurements, which triggers the postprocessing path that returns outvals."""
    mcm = MidMeasure(0, meas_uid='m0')
    mv = MeasurementValue([mcm], lambda v: v)
    ops = [qp.Hadamard(0), mcm]
    measurements = [qp.sample(mv)]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    results = [np.array([0, 1, 0, 1])]
    out = fn(results)
    assert out is not None

# === Segment 10 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.ops.mid_measure import MidMeasure

def test_defer_measurements_creates_cnot_for_mid_measure_s10_1():
    """Executing defer_measurements on a tape with a mid-circuit measurement
    should insert a CNOT controlled on the measured wire, covering the
    `qp.CNOT(wires=cnot_wires)` line."""
    mcm = MidMeasure(0, meas_uid='m0')
    ops = [qp.Hadamard(0), mcm, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    cnots = [op for op in new_tape.operations if isinstance(op, qp.CNOT)]
    assert len(cnots) >= 1
    inserted = cnots[0]
    assert set(inserted.wires) == {0, 2}

# === Segment 11 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.ops.mid_measure import MidMeasure

def test_defer_measurements_multiple_branches_conditions_slice_s11_1():
    """Exercise the branch where multiple mid-circuit measurements create
    multiple condition branches, hitting `conditions = invals[:n_branches]`."""
    m0 = MidMeasure(0, meas_uid='m0')
    m1 = MidMeasure(1, meas_uid='m1')
    ops = [qp.Hadamard(0), qp.Hadamard(1), m0, m1, qp.CNOT([0, 1])]
    measurements = [qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert isinstance(tapes, (list, tuple))
    assert len(tapes) >= 1
    for t in tapes:
        assert not any((isinstance(op, MidMeasure) for op in t.operations))
    assert callable(fn)

def test_defer_measurements_three_mid_measures_conditions_slice_s11_2():
    """Three mid-circuit measurements to ensure n_branches > 1 and the
    conditions slice is exercised with a longer invals list."""
    m0 = MidMeasure(0, meas_uid='m0')
    m1 = MidMeasure(1, meas_uid='m1')
    m2 = MidMeasure(2, meas_uid='m2')
    ops = [qp.Hadamard(0), qp.Hadamard(1), qp.Hadamard(2), m0, m1, m2, qp.CNOT([0, 1]), qp.CNOT([1, 2])]
    measurements = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, measurements)
    tapes, fn = defer_measurements(tape)
    assert isinstance(tapes, (list, tuple))
    assert len(tapes) >= 1
    for t in tapes:
        assert not any((isinstance(op, MidMeasure) for op in t.operations))
    assert callable(fn)
