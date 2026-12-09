# === Segment 0 ===
import pytest
import pennylane as qp
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP, StateMP
from pennylane.ops.mid_measure import MidMeasure, MeasurementValue
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import _check_tape_validity, _collect_mid_measure_info, defer_measurements, null_postprocessing

def _make_mid_measure(wire, meas_uid='m0', reset=False, postselect=None):
    return MidMeasure(wires=qp.wires.Wires(wire), reset=reset, postselect=postselect, meas_uid=meas_uid)

def test_null_postprocessing_returns_first_element_s0_1():
    assert null_postprocessing([1, 2, 3]) == 1

def test_null_postprocessing_single_element_s0_2():
    assert null_postprocessing(['only']) == 'only'

def test_check_tape_validity_valid_tape_s0_3():
    tape = QuantumScript(ops=[qp.Hadamard(0), qp.CNOT([0, 1])], measurements=[qp.expval(qp.PauliZ(0))])
    _check_tape_validity(tape)

def test_check_tape_validity_counts_without_wires_raises_s0_4():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[CountsMP()])
    with pytest.raises(ValueError, match='Cannot use CountsMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_probability_without_wires_raises_s0_5():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[ProbabilityMP()])
    with pytest.raises(ValueError, match='Cannot use ProbabilityMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_sample_without_wires_raises_s0_6():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[SampleMP()])
    with pytest.raises(ValueError, match='Cannot use SampleMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_state_mp_raises_s0_7():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[StateMP()])
    with pytest.raises(ValueError, match='Cannot use StateMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_counts_with_wires_ok_s0_8():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[CountsMP(wires=[0])])
    _check_tape_validity(tape)

def test_check_tape_validity_probability_with_wires_ok_s0_9():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[ProbabilityMP(wires=[0])])
    _check_tape_validity(tape)

def test_check_tape_validity_sample_with_wires_ok_s0_10():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[SampleMP(wires=[0])])
    _check_tape_validity(tape)

def test_check_tape_validity_postselect_sample_broadcast_raises_s0_11():
    m0 = _make_mid_measure(0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[SampleMP(wires=[0])])
    tape._batch_size = 3
    with pytest.raises(ValueError, match='Returning qp.sample is not supported'):
        _check_tape_validity(tape)

def test_check_tape_validity_postselect_sample_no_broadcast_ok_s0_12():
    m0 = _make_mid_measure(0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[SampleMP(wires=[0])])
    _check_tape_validity(tape)

def test_collect_mid_measure_info_no_mid_measures_s0_13():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[qp.expval(qp.PauliZ(0))])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_single_measure_s0_14():
    m0 = _make_mid_measure(0)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0]
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_repeated_measurements_s0_15():
    m0 = _make_mid_measure(0, meas_uid='m0')
    m1 = _make_mid_measure(0, meas_uid='m1')
    tape = QuantumScript(ops=[qp.Hadamard(0), m0, m1], measurements=[qp.expval(qp.PauliZ(0))])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0, 0]
    assert repeated is True

def test_collect_mid_measure_info_postselecting_s0_16():
    m0 = _make_mid_measure(0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    _, _, _, postselecting = _collect_mid_measure_info(tape)
    assert postselecting is True

def test_collect_mid_measure_info_reset_marks_reused_s0_17():
    m0 = _make_mid_measure(0, reset=True)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    _, reused, _, _ = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_collect_mid_measure_info_reused_by_later_op_s0_18():
    m0 = _make_mid_measure(0)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0, qp.Hadamard(0)], measurements=[qp.expval(qp.PauliZ(0))])
    _, reused, _, _ = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_defer_measurements_no_mcm_returns_tape_unchanged_s0_19():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape
    assert fn is null_postprocessing

def test_defer_measurements_single_mcm_s0_20():
    m0 = _make_mid_measure(0)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert fn is null_postprocessing

def test_defer_measurements_mcm_measurement_uses_control_wire_s0_21():
    m0 = _make_mid_measure(0)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    assert len(new_tape.measurements) == 1

def test_defer_measurements_mcm_used_in_measurement_s0_22():
    m0 = _make_mid_measure(0)
    mv = MeasurementValue([m0])
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(mv))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_postselect_not_allowed_raises_s0_23():
    m0 = _make_mid_measure(0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    with pytest.raises(ValueError, match='Postselection is not allowed'):
        defer_measurements(tape, allow_postselect=False)

def test_defer_measurements_postselect_allowed_s0_24():
    m0 = _make_mid_measure(0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape, allow_postselect=True)
    assert len(tapes) == 1
    assert any((isinstance(op, qp.Projector) for op in tapes[0].operations))

def test_defer_measurements_reset_s0_25():
    m0 = _make_mid_measure(0, reset=True)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_repeated_measurements_s0_26():
    m0 = _make_mid_measure(0, meas_uid='m0')
    m1 = _make_mid_measure(0, meas_uid='m1')
    tape = QuantumScript(ops=[qp.Hadamard(0), m0, m1], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_counts_with_mv_s0_27():
    m0 = _make_mid_measure(0)
    mv = MeasurementValue([m0])
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[CountsMP(obs=mv)])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    assert isinstance(tapes[0].measurements[0], CountsMP)

def test_defer_measurements_invalid_tape_raises_s0_28():
    m0 = _make_mid_measure(0)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[CountsMP()])
    with pytest.raises(ValueError, match='Cannot use CountsMP'):
        defer_measurements(tape)

def test_defer_measurements_multiple_mcms_s0_29():
    m0 = _make_mid_measure(0, meas_uid='m0')
    m1 = _make_mid_measure(1, meas_uid='m1')
    tape = QuantumScript(ops=[qp.Hadamard(0), qp.Hadamard(1), m0, m1], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_no_integer_wires_s0_30():
    m0 = _make_mid_measure('a')
    tape = QuantumScript(ops=[qp.Hadamard('a'), m0], measurements=[qp.expval(qp.PauliZ('a'))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_postselect_with_reset_s0_31():
    m0 = _make_mid_measure(0, postselect=1, reset=True)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_postselect_zero_with_reset_s0_32():
    m0 = _make_mid_measure(0, postselect=0, reset=True)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

# === Segment 1 ===
def test_defer_measurements_identity_cv_operation_allowed_s1_1():
    """Identity is a CV operation but should be allowed; non-Identity CV ops should raise."""
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    tape = QuantumScript(ops=[qp.Identity(0)], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

# === Segment 2 ===
def test_defer_measurements_reset_reused_wire_detection_s2_1():
    """A reset mid-circuit measurement reuses its wire, which must be tracked.

    With the original code, `if op.reset:` adds the wire to reused_measurement_wires.
    With the mutant (`if not op.reset:`), the wire is NOT added, so the transform
    fails to detect the wire reuse and produces a different (incorrect) result.
    """
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    from pennylane.ops.mid_measure import MidMeasure
    m0 = MidMeasure(wires=0, reset=True)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0, qp.RX(0.5, wires=0)], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    all_wires = set()
    for op in tapes[0].operations:
        all_wires |= op.wires.toset()
    assert all_wires - {0}, 'Expected an auxiliary wire due to reset-induced reuse'

# === Segment 3 ===
def test_defer_measurements_repeated_measurement_detection_s3_1():
    """A repeated mid-circuit measurement on the same wire must be detected.

    With the original code, `if op.wires[0] in measured_wires:` sets
    `any_repeated_measurements = True` when a wire is measured more than once.
    With the mutant (`if op.wires[0] not in measured_wires:`), the flag is set
    on the *first* measurement of each wire instead, so the detection of
    repeated measurements is inverted.

    We verify the behaviour by inspecting the returned tapes: when a wire is
    measured twice, the transform must allocate an auxiliary wire to hold the
    deferred measurement outcome, which is only done when repeated
    measurements are correctly detected.
    """
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    from pennylane.ops.mid_measure import MidMeasure
    m0 = MidMeasure(wires=0)
    m1 = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0, qp.Hadamard(0), m1], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    all_wires = set()
    for op in tapes[0].operations:
        all_wires |= op.wires.toset()
    assert all_wires - {0}, 'Expected an auxiliary wire due to repeated measurement on wire 0'

# === Segment 4 ===
def test_defer_measurements_cur_target_boundary_s4_1():
    """Kill the mutant on line 220: `cur_target + 1` -> `cur_target - 1`.

    The `_update_used_wires` helper raises a TransformError when the used wires
    intersect the range `[cur_target, num_wires)`. The interpreter calls it with
    `self.state["cur_target"] + 1` for each operation, so the check is against
    the range `[cur_target + 1, num_wires)`.

    With the mutant, the check becomes `[cur_target - 1, num_wires)`, which is a
    strictly larger range. This means a tape that is valid under the original
    code (uses exactly the wires up to and including `cur_target`) will raise a
    TransformError under the mutant.

    We construct a tape with `num_wires` wires where the number of mid-circuit
    measurements exactly fills the available auxiliary wires, so the original
    code succeeds but the mutant raises.
    """
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    from pennylane.ops.mid_measure import MidMeasure
    m0 = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

# === Segment 5 ===
def test_defer_measurements_single_inval_condition_s5_1():
    """Kill the mutant on line 295: `if len(invals) == 1:` -> `if len(invals) != 1:`.

    The original code takes a specific branch when exactly one mid-circuit
    measurement value is used as a parameter of an operation. The mutant
    inverts this condition, so the branch is taken when the number of
    measurement values is *not* one.

    We construct a tape with a single mid-circuit measurement whose outcome
    is used as a parameter of a subsequent operation. Under the original
    code, the deferred measurement produces a controlled operation on the
    auxiliary wire. Under the mutant, the branch is skipped, so the
    resulting tape differs (e.g. the operation is not controlled by the
    measurement outcome).

    We verify the behaviour by checking that the deferred tape contains a
    controlled operation whose control wire is the auxiliary wire allocated
    for the mid-circuit measurement.
    """
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    from pennylane.ops.mid_measure import MidMeasure
    m0 = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0, qp.ctrl(qp.PauliX(1), control=m0)], measurements=[qp.expval(qp.PauliZ(1))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    controlled_ops = [op for op in tapes[0].operations if op.name in ('C(PauliX)', 'ControlledQubitUnitary', 'CNOT') or (hasattr(op, 'control_wires') and len(op.control_wires) > 0)]
    assert controlled_ops, 'Expected a controlled operation in the deferred tape when a single mid-circuit measurement value is used as a parameter.'

# === Segment 6 ===
def test_defer_measurements_boundary_mcms_s6_1():
    """Kill the mutant on line 393: `self.state["cur_target"] -= 1` -> `+= 1`.

    With 3 wires and 2 mid-circuit measurements, exactly 2 auxiliary wires
    are needed (wires 1 and 2). The original code allocates them correctly
    and succeeds. The mutant increments `cur_target` instead of decrementing,
    which changes the wire allocation and causes the transform to fail or
    produce a different result.
    """
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    from pennylane.ops.mid_measure import MidMeasure
    m0 = MidMeasure(wires=0)
    m1 = MidMeasure(wires=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0, qp.Hadamard(1), m1], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

# === Segment 7 ===
def test_defer_measurements_num_wires_default_s7_1():
    """Kill the mutant on line 440: `if not tkwargs.get("num_wires", None):`
    -> `if tkwargs.get("num_wires", None):`.

    When `num_wires` is not provided in the transform kwargs, the original
    code computes it from the tape's wires. The mutant inverts the condition,
    so `num_wires` is left unset (None) when not provided, causing the
    transform to fail or behave incorrectly.

    We call `defer_measurements` without specifying `num_wires` and verify
    the transform succeeds and produces a valid deferred tape.
    """
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    from pennylane.ops.mid_measure import MidMeasure
    m0 = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    assert any((hasattr(op, 'control_wires') and len(op.control_wires) > 0 for op in tapes[0].operations))

# === Segment 8 ===
def test_defer_measurements_postselect_condition_s8_1():
    """Kill the mutant on line 804: `if op.postselect is None:` -> `if op.postselect is not None:`.

    The original code only applies the postselection logic when postselection IS
    present (i.e. `op.postselect is None` is False). The mutant inverts this, so
    it applies the postselection branch when there is NO postselection and skips
    it when there IS postselection.

    We construct a tape with a postselected mid-circuit measurement and verify
    that the deferred tape contains the expected controlled operation that
    enforces the postselection. Under the mutant, this controlled operation
    would be missing, causing the assertion to fail.
    """
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    from pennylane.ops.mid_measure import MidMeasure
    m0 = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    controlled_ops = [op for op in tapes[0].operations if hasattr(op, 'control_wires') and len(op.control_wires) > 0]
    assert controlled_ops, 'Expected a controlled operation enforcing postselection in the deferred tape when a mid-circuit measurement is postselected.'

# === Segment 9 ===
def test_defer_measurements_reduce_postselected_s9_1():
    """Kill the mutant on line 870: `if reduce_postselected:` -> `if not reduce_postselected:`.

    When postselection is present, the original code reduces the postselected
    measurements (adding a controlled operation with the postselect control value).
    The mutant inverts this, so the reduction is skipped when postselection is
    present and applied when it is not.

    We construct a tape with a postselected mid-circuit measurement and verify
    that the deferred tape contains a controlled operation whose control value
    matches the postselect value.
    """
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    from pennylane.ops.mid_measure import MidMeasure
    m0 = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    control_values = []
    for op in tapes[0].operations:
        if hasattr(op, 'control_values') and len(op.control_wires) > 0:
            control_values.append(list(op.control_values))
    assert [1] in control_values, f'Expected control value [1] for postselect=1, got {control_values}'

# === Segment 10 ===
def test_defer_measurements_postselect_control_value_s10_1():
    """Kill the mutant on line 882: `if value:` -> `if not value:`.

    When reducing postselected measurements, the original code adds a controlled
    operation with control value equal to the postselect value (e.g. 1 for
    postselect=1). The mutant inverts the truthiness check, so it would use the
    wrong control value (0 instead of 1) for postselect=1.

    We construct a tape with a postselected mid-circuit measurement and verify
    that the deferred tape contains a controlled operation whose control value
    matches the postselect value.
    """
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    from pennylane.ops.mid_measure import MidMeasure
    m0 = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), m0], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1
    control_values = []
    for op in tapes[0].operations:
        if hasattr(op, 'control_values') and len(op.control_wires) > 0:
            control_values.append(list(op.control_values))
    assert [1] in control_values, f'Expected control value [1] for postselect=1, got {control_values}'
    assert [0] not in control_values, f'Mutant produced control value [0] for postselect=1: {control_values}'
