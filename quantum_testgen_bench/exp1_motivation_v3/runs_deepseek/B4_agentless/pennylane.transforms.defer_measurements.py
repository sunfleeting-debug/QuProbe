# === Segment 0 ===
import warnings
from unittest.mock import patch
import numpy as np
import pytest
import pennylane as qp
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP, StateMP
from pennylane.ops.mid_measure import MeasurementValue, MidMeasure
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import _add_control_gate, _check_tape_validity, _collect_mid_measure_info, defer_measurements, null_postprocessing

def _make_tape(ops, measurements, wires=None):
    if wires is None:
        wires = qp.wires.Wires.all_wires([op.wires for op in ops] + [m.wires for m in measurements])
    return QuantumScript(ops, measurements, shots=None)

def _make_mid_measure(wire, reset=False, postselect=None):
    """Create a MidMeasure op directly (bypassing queuing)."""
    return MidMeasure(wires=qp.wires.Wires(wire), reset=reset, postselect=postselect)

def _get_cv_op():
    """Return a CV operation if available, else None."""
    for name in ('Displacement', 'Squeezing', 'Rotation', 'Beamsplitter', 'TwoModeSqueezing', 'CoherentState', 'SqueezedState', 'ThermalState', 'CatState', 'NumberState'):
        op = getattr(qp, name, None)
        if op is not None:
            return op
    return None

def _get_cv_obs():
    """Return a CV observable if available, else None."""
    for name in ('NumberOperator', 'QuadOperator', 'PolyXP', 'FockStateProjector', 'TensorN', 'X', 'P'):
        op = getattr(qp, name, None)
        if op is not None:
            return op
    return None

def test_null_postprocessing_returns_first_element_s0_1():
    results = (np.array([1, 2, 3]), np.array([4, 5, 6]))
    out = null_postprocessing(results)
    assert out is results[0]

def test_null_postprocessing_single_element_s0_2():
    sentinel = object()
    assert null_postprocessing((sentinel,)) is sentinel

def test_check_tape_validity_all_clear_returns_none_s0_3():
    ops = [qp.Hadamard(0), qp.CNOT([0, 1])]
    mps = [qp.expval(qp.PauliZ(0)), qp.probs(wires=[0])]
    tape = _make_tape(ops, mps)
    assert _check_tape_validity(tape) is None

def test_check_tape_validity_identity_cv_op_allowed_s0_4():
    ops = [qp.Identity(wires=0)]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    _check_tape_validity(tape)

def test_check_tape_validity_cv_observable_raises_s0_5():
    cv_obs = _get_cv_obs()
    if cv_obs is None:
        pytest.skip('No CV observables available')
    try:
        obs = cv_obs(0)
    except Exception:
        try:
            obs = cv_obs(wires=0)
        except Exception:
            pytest.skip('Could not construct CV observable')
    ops = [qp.Hadamard(0)]
    mps = [qp.expval(obs)]
    tape = _make_tape(ops, mps)
    with pytest.raises(ValueError, match='Continuous variable'):
        _check_tape_validity(tape)

def test_check_tape_validity_identity_observable_allowed_s0_6():
    ops = [qp.Hadamard(0)]
    mps = [qp.expval(qp.Identity(0))]
    tape = _make_tape(ops, mps)
    _check_tape_validity(tape)

@pytest.mark.parametrize('mp_cls', [CountsMP, ProbabilityMP, SampleMP])
def test_check_tape_validity_bare_measurement_raises_s0_7(mp_cls):
    ops = [qp.Hadamard(0)]
    mps = [mp_cls()]
    tape = _make_tape(ops, mps)
    with pytest.raises(ValueError, match='without specifying wires'):
        _check_tape_validity(tape)

def test_check_tape_validity_counts_with_wires_ok_s0_8():
    ops = [qp.Hadamard(0)]
    mps = [CountsMP(wires=[0])]
    tape = _make_tape(ops, mps)
    _check_tape_validity(tape)

def test_check_tape_validity_probability_with_wires_ok_s0_9():
    ops = [qp.Hadamard(0)]
    mps = [ProbabilityMP(wires=[0])]
    tape = _make_tape(ops, mps)
    _check_tape_validity(tape)

def test_check_tape_validity_sample_with_wires_ok_s0_10():
    ops = [qp.Hadamard(0)]
    mps = [SampleMP(wires=[0])]
    tape = _make_tape(ops, mps)
    _check_tape_validity(tape)

def test_check_tape_validity_state_mp_raises_s0_11():
    ops = [qp.Hadamard(0)]
    mps = [StateMP()]
    tape = _make_tape(ops, mps)
    with pytest.raises(ValueError, match='Cannot use StateMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_postselect_sample_broadcast_raises_s0_12():
    m = _make_mid_measure(0, postselect=1)
    ops = [qp.Hadamard(0), m]
    mps = [SampleMP(wires=[0])]
    tape = QuantumScript(ops, mps, shots=None)
    tape = tape.copy()
    object.__setattr__(tape, '_batch_size', 3)
    with pytest.raises(ValueError, match='broadcasting'):
        _check_tape_validity(tape)

def test_check_tape_validity_postselect_sample_no_broadcast_ok_s0_13():
    m = _make_mid_measure(0, postselect=1)
    ops = [qp.Hadamard(0), m]
    mps = [SampleMP(wires=[0])]
    tape = _make_tape(ops, mps)
    _check_tape_validity(tape)

def test_collect_mid_measure_info_postselect_flag_s0_14():
    m = _make_mid_measure(0, postselect=1)
    ops = [qp.Hadamard(0), m]
    tape = _make_tape(ops, [qp.expval(qp.PauliZ(0))])
    _, _, _, postselecting = _collect_mid_measure_info(tape)
    assert postselecting is True

def test_collect_mid_measure_info_reset_reuses_wire_s0_15():
    m = _make_mid_measure(0, reset=True)
    ops = [qp.Hadamard(0), m]
    tape = _make_tape(ops, [qp.expval(qp.PauliZ(0))])
    _, reused, _, _ = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_collect_mid_measure_info_repeated_measurement_s0_16():
    m0 = _make_mid_measure(0)
    m1 = _make_mid_measure(0)
    ops = [qp.Hadamard(0), m0, m1]
    tape = _make_tape(ops, [qp.expval(qp.PauliZ(0))])
    measured, _, repeated, _ = _collect_mid_measure_info(tape)
    assert measured == [0, 0]
    assert repeated is True

def test_collect_mid_measure_info_non_midmeasure_intersects_measured_s0_17():
    m0 = _make_mid_measure(0)
    ops = [qp.Hadamard(0), m0, qp.PauliX(0)]
    tape = _make_tape(ops, [qp.expval(qp.PauliZ(0))])
    _, reused, _, _ = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_collect_mid_measure_info_no_midmeasure_s0_18():
    ops = [qp.Hadamard(0), qp.CNOT([0, 1])]
    tape = _make_tape(ops, [qp.expval(qp.PauliZ(0))])
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_add_control_gate_no_reduce_s0_19():
    m = _make_mid_measure(0)
    mv = MeasurementValue([m])
    cond = qp.ops.op_math.Conditional(mv, qp.PauliX(1))
    control_wires = {m.meas_uid: 5}
    result = _add_control_gate(cond, control_wires, reduce_postselected=False)
    assert len(result) >= 1
    assert all((isinstance(op, qp.operation.Operator) for op in result))

def test_add_control_gate_reduce_postselected_s0_20():
    m = _make_mid_measure(0, postselect=1)
    mv = MeasurementValue([m])
    cond = qp.ops.op_math.Conditional(mv, qp.PauliX(1))
    control_wires = {m.meas_uid: 5}
    result = _add_control_gate(cond, control_wires, reduce_postselected=True)
    assert any((isinstance(op, qp.PauliX) for op in result))

def test_defer_measurements_no_midmeasure_returns_identity_s0_21():
    ops = [qp.Hadamard(0), qp.CNOT([0, 1])]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape
    assert fn is null_postprocessing

def test_defer_measurements_no_midmeasure_postprocessing_identity_s0_22():
    ops = [qp.Hadamard(0)]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    _, fn = defer_measurements(tape)
    arr = np.array([0.5])
    assert fn((arr,)) is arr

def test_defer_measurements_single_mcm_s0_23():
    m = _make_mid_measure(0)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    assert any((isinstance(op, qp.CNOT) for op in new_tape.operations))

def test_defer_measurements_conditional_s0_24():
    m = _make_mid_measure(0)
    cond = qp.ops.op_math.Conditional(MeasurementValue([m]), qp.PauliX(1))
    ops = [qp.Hadamard(0), m, cond]
    mps = [qp.expval(qp.PauliZ(1))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    assert any((isinstance(op, qp.ops.op_math.Controlled) or op.name == 'C(X)' for op in new_tape.operations))

def test_defer_measurements_measurement_value_remapped_s0_25():
    m = _make_mid_measure(0)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(MeasurementValue([m]))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert len(new_tape.measurements) == 1
    new_mp = new_tape.measurements[0]
    assert new_mp.mv is not None

def test_defer_measurements_counts_measurement_s0_26():
    m = _make_mid_measure(0)
    ops = [qp.Hadamard(0), m]
    mps = [CountsMP(obs=MeasurementValue([m]), all_outcomes=True)]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert isinstance(new_tape.measurements[0], CountsMP)
    assert new_tape.measurements[0].all_outcomes is True

def test_defer_measurements_postselect_adds_projector_s0_27():
    m = _make_mid_measure(0, postselect=1)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert any((isinstance(op, qp.Projector) for op in new_tape.operations))

def test_defer_measurements_postselect_not_allowed_raises_s0_28():
    m = _make_mid_measure(0, postselect=1)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    with pytest.raises(ValueError, match='Postselection is not allowed'):
        defer_measurements(tape, allow_postselect=False)

def test_defer_measurements_postselect_broadcast_returns_broadcast_expand_s0_29():
    m = _make_mid_measure(0, postselect=1)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript(ops, mps, shots=None)
    object.__setattr__(tape, '_batch_size', 2)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) >= 1

def test_defer_measurements_reset_reuses_wire_s0_30():
    m = _make_mid_measure(0, reset=True)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    cnots = [op for op in new_tape.operations if isinstance(op, qp.CNOT)]
    assert len(cnots) >= 2

def test_defer_measurements_reset_postselect_one_adds_x_s0_31():
    m = _make_mid_measure(0, reset=True, postselect=1)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert any((isinstance(op, qp.PauliX) for op in new_tape.operations))

def test_defer_measurements_repeated_measurement_uses_aux_wire_s0_32():
    m0 = _make_mid_measure(0)
    m1 = _make_mid_measure(0)
    ops = [qp.Hadamard(0), m0, m1]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert len(new_tape.wires) > len(tape.wires)

def test_defer_measurements_reduce_postselected_true_s0_33():
    m = _make_mid_measure(0, postselect=1)
    mv = MeasurementValue([m])
    cond = qp.ops.op_math.Conditional(mv, qp.PauliX(1))
    ops = [qp.Hadamard(0), m, cond]
    mps = [qp.expval(qp.PauliZ(1))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape, reduce_postselected=True)
    new_tape = tapes[0]
    assert any((isinstance(op, qp.PauliX) for op in new_tape.operations))

def test_defer_measurements_reduce_postselected_false_s0_34():
    m = _make_mid_measure(0, postselect=1)
    mv = MeasurementValue([m])
    cond = qp.ops.op_math.Conditional(mv, qp.PauliX(1))
    ops = [qp.Hadamard(0), m, cond]
    mps = [qp.expval(qp.PauliZ(1))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape, reduce_postselected=False)
    new_tape = tapes[0]
    assert any((isinstance(op, qp.ops.op_math.Controlled) or op.name.startswith('C(') for op in new_tape.operations))

def test_defer_measurements_multiple_mcms_s0_35():
    m0 = _make_mid_measure(0)
    m1 = _make_mid_measure(1)
    ops = [qp.Hadamard(0), qp.Hadamard(1), m0, m1]
    mps = [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    assert len(new_tape.measurements) == 2

def test_defer_measurements_measurement_value_list_s0_36():
    m0 = _make_mid_measure(0)
    m1 = _make_mid_measure(1)
    mv = MeasurementValue([m0, m1])
    ops = [qp.Hadamard(0), qp.Hadamard(1), m0, m1]
    mps = [qp.expval(mv)]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert new_tape.measurements[0].mv is not None

def test_defer_measurements_preserves_non_mcm_ops_s0_37():
    m = _make_mid_measure(0)
    ops = [qp.Hadamard(0), qp.RX(0.5, wires=1), m, qp.RY(0.3, wires=2)]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert any((isinstance(op, qp.RX) for op in new_tape.operations))
    assert any((isinstance(op, qp.RY) for op in new_tape.operations))

def test_defer_measurements_postprocessing_returns_first_s0_38():
    m = _make_mid_measure(0)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    result = np.array([0.7])
    assert fn((result,)) is result

def test_defer_measurements_non_integer_wires_s0_39():
    m = _make_mid_measure('a')
    ops = [qp.Hadamard('a'), m]
    mps = [qp.expval(qp.PauliZ('a'))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_preserves_plain_measurement_s0_40():
    m = _make_mid_measure(0)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(1))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert new_tape.measurements[0].mv is None

def test_defer_measurements_mixed_measurements_s0_41():
    m = _make_mid_measure(0)
    mv = MeasurementValue([m])
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(1)), qp.expval(mv)]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert new_tape.measurements[0].mv is None
    assert new_tape.measurements[1].mv is not None

def test_defer_measurements_postselect_reset_reduce_s0_42():
    m = _make_mid_measure(0, reset=True, postselect=0)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert not any((isinstance(op, qp.PauliX) for op in new_tape.operations))

def test_defer_measurements_conditional_postselected_reduce_s0_43():
    m = _make_mid_measure(0, postselect=1)
    mv = MeasurementValue([m])
    cond = qp.ops.op_math.Conditional(mv, qp.PauliX(1))
    ops = [qp.Hadamard(0), m, cond]
    mps = [qp.expval(qp.PauliZ(1))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape, reduce_postselected=True)
    new_tape = tapes[0]
    assert any((isinstance(op, qp.PauliX) for op in new_tape.operations))

def test_defer_measurements_empty_tape_s0_44():
    tape = QuantumScript([], [])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape

def test_defer_measurements_only_measurements_s0_45():
    mps = [qp.expval(qp.PauliZ(0))]
    tape = QuantumScript([], mps)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape

def test_defer_measurements_many_reused_wires_s0_46():
    m0 = _make_mid_measure(0)
    m1 = _make_mid_measure(0)
    m2 = _make_mid_measure(0)
    ops = [qp.Hadamard(0), m0, m1, m2]
    mps = [qp.expval(qp.PauliZ(0))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert len(new_tape.wires) >= 3

def test_defer_measurements_mv_with_processing_s0_47():
    m = _make_mid_measure(0)
    mv = MeasurementValue([m], processing_fn=lambda x: x + 1)
    ops = [qp.Hadamard(0), m]
    mps = [qp.expval(mv)]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    new_mv = new_tape.measurements[0].mv
    assert new_mv is not None
    assert new_mv.has_processing

def test_defer_measurements_conditional_false_branch_skipped_s0_48():
    m = _make_mid_measure(0)
    mv = MeasurementValue([m])
    cond = qp.ops.op_math.Conditional(mv, qp.PauliX(1))
    ops = [qp.Hadamard(0), m, cond]
    mps = [qp.expval(qp.PauliZ(1))]
    tape = _make_tape(ops, mps)
    tapes, fn = defer_measurements(tape)
    new_tape = tapes[0]
    assert not any((op.__class__.__name__ == 'Conditional' for op in new_tape.operations))
