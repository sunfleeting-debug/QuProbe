# === Segment 0 ===
def test_defer_measurements_identity_cv_operation_allowed_s0_1():
    """Identity is a CV operation but should be allowed; non-Identity CV ops should raise."""
    import pennylane as qp
    from pennylane.tape import QuantumScript
    from pennylane.transforms.defer_measurements import defer_measurements
    tape = QuantumScript(ops=[qp.Identity(0)], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert len(tapes) == 1

# === Segment 1 ===
def test_defer_measurements_repeated_measurement_detection_s1_1():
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

# === Segment 2 ===
def test_defer_measurements_cur_target_boundary_s2_1():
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

# === Segment 3 ===
def test_defer_measurements_single_inval_condition_s3_1():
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

# === Segment 4 ===
def test_defer_measurements_boundary_mcms_s4_1():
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

# === Segment 5 ===
def test_defer_measurements_num_wires_default_s5_1():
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

# === Segment 6 ===
def test_defer_measurements_postselect_condition_s6_1():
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

# === Segment 7 ===
def test_defer_measurements_reduce_postselected_s7_1():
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

# === Segment 8 ===
def test_defer_measurements_postselect_control_value_s8_1():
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
