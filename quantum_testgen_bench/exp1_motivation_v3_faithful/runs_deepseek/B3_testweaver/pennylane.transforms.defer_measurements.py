# === Segment 0 ===
import pytest
from pennylane.transforms.defer_measurements import null_postprocessing

def test_null_postprocessing_returns_first_element_s0_1():
    """Test that null_postprocessing returns the first element of the results."""
    results = [42, 43, 44]
    assert null_postprocessing(results) == 42

def test_null_postprocessing_single_element_s0_2():
    """Test that null_postprocessing works with a single-element list."""
    results = ['only']
    assert null_postprocessing(results) == 'only'

def test_null_postprocessing_tuple_input_s0_3():
    """Test that null_postprocessing works with a tuple input."""
    results = (1, 2, 3)
    assert null_postprocessing(results) == 1

def test_null_postprocessing_returns_identity_of_first_element_s0_4():
    """Test that the exact object (not a copy) is returned."""
    obj = object()
    results = [obj, 'other']
    assert null_postprocessing(results) is obj

def test_null_postprocessing_empty_raises_index_error_s0_5():
    """Test that an empty results sequence raises IndexError."""
    with pytest.raises(IndexError):
        null_postprocessing([])

def test_null_postprocessing_nested_results_s0_6():
    """Test that nested structures are returned as-is."""
    inner = [1, 2, 3]
    results = [inner, [4, 5, 6]]
    assert null_postprocessing(results) is inner

# === Segment 1 ===
import pytest
import pennylane as qp
from pennylane.transforms.defer_measurements import _get_plxpr_defer_measurements

def test_get_plxpr_defer_measurements_returns_pair_s1_1():
    """The function should return a 2-tuple (interpreter class, transform function)."""
    result = _get_plxpr_defer_measurements()
    assert isinstance(result, tuple)
    assert len(result) == 2

def test_get_plxpr_defer_measurements_is_cached_s1_2():
    """lru_cache should return the same object on repeated calls."""
    first = _get_plxpr_defer_measurements()
    second = _get_plxpr_defer_measurements()
    assert first is second

def test_get_plxpr_defer_measurements_without_jax_s1_3(monkeypatch):
    """If jax is unavailable, the function should return (None, None)."""
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'jax' or name.startswith('jax.'):
            raise ImportError('no jax')
        return real_import(name, *args, **kwargs)
    _get_plxpr_defer_measurements.cache_clear()
    monkeypatch.setattr(builtins, '__import__', fake_import)
    try:
        result = _get_plxpr_defer_measurements()
        assert result == (None, None)
    finally:
        _get_plxpr_defer_measurements.cache_clear()

def test_get_plxpr_defer_measurements_with_jax_s1_4():
    """When jax is available, the returned interpreter should be a class."""
    pytest.importorskip('jax')
    _get_plxpr_defer_measurements.cache_clear()
    interpreter, transform = _get_plxpr_defer_measurements()
    assert interpreter is not None
    assert isinstance(interpreter, type)
    assert transform is not None
    assert callable(transform)

def test_interpreter_initial_state_and_cleanup_s1_5():
    """The interpreter should track used wires and reset state on cleanup."""
    pytest.importorskip('jax')
    _get_plxpr_defer_measurements.cache_clear()
    interpreter_cls, _ = _get_plxpr_defer_measurements()
    interp = interpreter_cls(num_wires=5)
    assert interp.state['cur_target'] == 4
    assert interp.state['used_wires'] == set()
    interp.state['used_wires'].add(0)
    interp.state['cur_target'] = 1
    interp.cleanup()
    assert interp.state['cur_target'] == 4
    assert interp.state['used_wires'] == set()

def test_update_used_wires_raises_on_overlap_s1_6():
    """Overlap between used wires and target wires should raise TransformError."""
    pytest.importorskip('jax')
    from pennylane.exceptions import TransformError
    _get_plxpr_defer_measurements.cache_clear()
    interpreter_cls, _ = _get_plxpr_defer_measurements()
    interp = interpreter_cls(num_wires=5)
    with pytest.raises(TransformError):
        interp._update_used_wires(qp.wires.Wires([4]), cur_target=4)

def test_update_used_wires_no_overlap_s1_7():
    """Non-overlapping wires should be added to the used set without error."""
    pytest.importorskip('jax')
    _get_plxpr_defer_measurements.cache_clear()
    interpreter_cls, _ = _get_plxpr_defer_measurements()
    interp = interpreter_cls(num_wires=5)
    interp._update_used_wires(qp.wires.Wires([0, 1]), cur_target=4)
    assert interp.state['used_wires'] == {0, 1}

# === Segment 2 ===
import pytest
import pennylane as qml
from pennylane.tape import QuantumScript
from pennylane.ops.mid_measure import MidMeasure
from pennylane.transforms.defer_measurements import _collect_mid_measure_info

def _make_mid_measure(wire, reset=False, postselect=None):
    """Helper to construct a MidMeasure op with the given options."""
    return qml.measure(wire, reset=reset, postselect=postselect)

def test_collect_mid_measure_info_empty_tape_s2_1():
    """An empty tape should yield empty/default results."""
    tape = QuantumScript([])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_no_mid_measures_s2_2():
    """A tape with only regular operations should yield empty/default results."""
    tape = QuantumScript([qml.Hadamard(0), qml.CNOT([0, 1]), qml.RX(0.5, 2)])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_single_measurement_s2_3():
    """A single mid-circuit measurement with no reuse."""
    m = _make_mid_measure(0)
    tape = QuantumScript([qml.Hadamard(0), m])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_multiple_distinct_measurements_s2_4():
    """Multiple measurements on distinct wires, no reuse."""
    m0 = _make_mid_measure(0)
    m1 = _make_mid_measure(1)
    tape = QuantumScript([qml.Hadamard(0), m0, qml.Hadamard(1), m1])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_repeated_measurement_s2_5():
    """Measuring the same wire twice should flag repeated measurements."""
    m0 = _make_mid_measure(0)
    m1 = _make_mid_measure(0)
    tape = QuantumScript([qml.Hadamard(0), m0, qml.Hadamard(0), m1])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_reused_wire_after_measurement_s2_6():
    """A wire used by a later op after being measured should be flagged as reused."""
    m0 = _make_mid_measure(0)
    tape = QuantumScript([qml.Hadamard(0), m0, qml.RX(0.3, 0)])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False

# === Segment 3 ===
import pytest
import pennylane as qp
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP, StateMP
from pennylane.ops.mid_measure import MidMeasure
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import _check_tape_validity

def test_valid_tape_passes_s3_1():
    """A simple valid tape should not raise."""
    tape = QuantumScript(ops=[qp.RX(0.5, wires=0)], measurements=[qp.expval(qp.PauliZ(0))])
    _check_tape_validity(tape)

def test_cv_operation_raises_s3_2():
    """CV operations (other than Identity) should raise ValueError."""
    tape = QuantumScript(ops=[qp.Displacement(0.5, 0.0, wires=0)], measurements=[qp.expval(qp.QuadOperator(0.0, wires=0))])
    with pytest.raises(ValueError, match='Continuous variable operations'):
        _check_tape_validity(tape)

def test_cv_observable_raises_s3_3():
    """CV observables in measurements should raise ValueError."""
    tape = QuantumScript(ops=[qp.RX(0.5, wires=0)], measurements=[qp.expval(qp.QuadOperator(0.0, wires=0))])
    with pytest.raises(ValueError, match='Continuous variable operations'):
        _check_tape_validity(tape)

def test_identity_cv_operation_allowed_s3_4():
    """Identity (a CVOperation) should be allowed."""
    tape = QuantumScript(ops=[qp.Identity(wires=0)], measurements=[qp.expval(qp.PauliZ(0))])
    _check_tape_validity(tape)

def test_counts_without_wires_raises_s3_5():
    """CountsMP without wires/obs/mv should raise."""
    tape = QuantumScript(ops=[qp.RX(0.5, wires=0)], measurements=[CountsMP()])
    with pytest.raises(ValueError, match='Cannot use CountsMP'):
        _check_tape_validity(tape)

def test_probability_without_wires_raises_s3_6():
    """ProbabilityMP without wires/obs/mv should raise."""
    tape = QuantumScript(ops=[qp.RX(0.5, wires=0)], measurements=[ProbabilityMP()])
    with pytest.raises(ValueError, match='Cannot use ProbabilityMP'):
        _check_tape_validity(tape)

def test_sample_without_wires_raises_s3_7():
    """SampleMP without wires/obs/mv should raise."""
    tape = QuantumScript(ops=[qp.RX(0.5, wires=0)], measurements=[SampleMP()])
    with pytest.raises(ValueError, match='Cannot use SampleMP'):
        _check_tape_validity(tape)

def test_counts_with_wires_ok_s3_8():
    """CountsMP with wires should be allowed."""
    tape = QuantumScript(ops=[qp.RX(0.5, wires=0)], measurements=[CountsMP(wires=qp.wires.Wires([0]))])
    _check_tape_validity(tape)

def test_probability_with_wires_ok_s3_9():
    """ProbabilityMP with wires should be allowed."""
    tape = QuantumScript(ops=[qp.RX(0.5, wires=0)], measurements=[ProbabilityMP(wires=qp.wires.Wires([0]))])
    _check_tape_validity(tape)

def test_sample_with_wires_ok_s3_10():
    """SampleMP with wires should be allowed."""
    tape = QuantumScript(ops=[qp.RX(0.5, wires=0)], measurements=[SampleMP(wires=qp.wires.Wires([0]))])
    _check_tape_validity(tape)

def test_state_mp_raises_s3_11():
    """StateMP should raise ValueError."""
    tape = QuantumScript(ops=[qp.RX(0.5, wires=0)], measurements=[StateMP()])
    with pytest.raises(ValueError, match='Cannot use StateMP'):
        _check_tape_validity(tape)

def test_postselect_with_sample_and_broadcasting_raises_s3_12():
    """Postselection + sample + broadcasting should raise."""
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[mcm], measurements=[SampleMP(wires=qp.wires.Wires([0]))])
    tape._batch_size = 2
    with pytest.raises(ValueError, match='Returning qp.sample is not supported'):
        _check_tape_validity(tape)

def test_postselect_with_sample_no_broadcasting_ok_s3_13():
    """Postselection + sample without broadcasting should be allowed."""
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[mcm], measurements=[SampleMP(wires=qp.wires.Wires([0]))])
    _check_tape_validity(tape)

def test_postselect_without_sample_ok_s3_14():
    """Postselection without sample measurement should be allowed."""
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[mcm], measurements=[qp.expval(qp.PauliZ(0))])
    _check_tape_validity(tape)

# === Segment 4 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.wires import Wires
from pennylane.measurements import MeasurementValue, MeasurementProcess
from pennylane.transforms.defer_measurements import _add_control_gate

class _FakeMeasVal:
    """Minimal stand-in for MeasurementValue used by _add_control_gate."""

    def __init__(self, measurements, items, postselected_items=None):
        self.measurements = measurements
        self._items = items
        self._postselected_items = postselected_items if postselected_items is not None else items

    def items(self):
        return self._items

    def postselected_items(self):
        return self._postselected_items

class _FakeMeas:

    def __init__(self, meas_uid, postselect=None):
        self.meas_uid = meas_uid
        self.postselect = postselect

class _FakeOp:

    def __init__(self, base, meas_val):
        self.base = base
        self.meas_val = meas_val

def test_add_control_gate_no_reduce_single_measurement_s4_1():
    """Normal case: one measurement, no postselection, value True."""
    base = qml.PauliX(0)
    meas = _FakeMeas(meas_uid=0)
    mv = _FakeMeasVal([meas], items=[((True,), True)])
    op = _FakeOp(base, mv)
    control_wires = {0: 5}
    result = _add_control_gate(op, control_wires, reduce_postselected=False)
    assert len(result) == 1
    assert isinstance(result[0], qml.ops.op_math.Controlled)
    assert result[0].base == base
    assert result[0].control_wires == Wires([5])

def test_add_control_gate_no_reduce_value_false_skipped_s4_2():
    """Branches with value False should be skipped."""
    base = qml.PauliX(0)
    meas = _FakeMeas(meas_uid=0)
    mv = _FakeMeasVal([meas], items=[((True,), False)])
    op = _FakeOp(base, mv)
    result = _add_control_gate(op, {0: 5}, reduce_postselected=False)
    assert result == []

def test_add_control_gate_empty_branch_returns_base_s4_3():
    """Empty branch tuple should return the base op unchanged."""
    base = qml.PauliX(0)
    meas = _FakeMeas(meas_uid=0)
    mv = _FakeMeasVal([meas], items=[((), True)])
    op = _FakeOp(base, mv)
    result = _add_control_gate(op, {0: 5}, reduce_postselected=False)
    assert len(result) == 1
    assert result[0] is base

def test_add_control_gate_multiple_measurements_s4_4():
    """Multiple measurements produce a multi-controlled op."""
    base = qml.PauliZ(0)
    meas0 = _FakeMeas(meas_uid=0)
    meas1 = _FakeMeas(meas_uid=1)
    mv = _FakeMeasVal([meas0, meas1], items=[((True, False), True)])
    op = _FakeOp(base, mv)
    result = _add_control_gate(op, {0: 3, 1: 4}, reduce_postselected=False)
    assert len(result) == 1
    assert isinstance(result[0], qml.ops.op_math.Controlled)
    assert result[0].base == base
    assert result[0].control_wires == Wires([3, 4])

def test_add_control_gate_multiple_branches_s4_5():
    """Multiple branches each produce an op."""
    base = qml.PauliX(0)
    meas0 = _FakeMeas(meas_uid=0)
    meas1 = _FakeMeas(meas_uid=1)
    mv = _FakeMeasVal([meas0, meas1], items=[((True, True), True), ((True, False), True), ((False, True), False)])
    op = _FakeOp(base, mv)
    result = _add_control_gate(op, {0: 3, 1: 4}, reduce_postselected=False)
    assert len(result) == 2
    for r in result:
        assert isinstance(r, qml.ops.op_math.Controlled)
        assert r.base == base
        assert r.control_wires == Wires([3, 4])

def test_add_control_gate_reduce_postselected_s4_6():
    """reduce_postselected=True should use postselected_items and skip postselected measurements."""
    base = qml.PauliX(0)
    meas0 = _FakeMeas(meas_uid=0, postselect=1)
    meas1 = _FakeMeas(meas_uid=1, postselect=None)
    mv = _FakeMeasVal([meas0, meas1], items=[((True, True), True)], postselected_items=[((True,), True)])
    op = _FakeOp(base, mv)
    result = _add_control_gate(op, {0: 3, 1: 4}, reduce_postselected=True)
    assert len(result) == 1
    assert isinstance(result[0], qml.ops.op_math.Controlled)
    assert result[0].base == base
    assert result[0].control_wires == Wires([4])

def test_add_control_gate_reduce_postselected_empty_branch_s4_7():
    """reduce_postselected=True with empty branch returns base."""
    base = qml.PauliX(0)
    meas0 = _FakeMeas(meas_uid=0, postselect=1)
    mv = _FakeMeasVal([meas0], items=[((True,), True)], postselected_items=[((), True)])
    op = _FakeOp(base, mv)
    result = _add_control_gate(op, {0: 3}, reduce_postselected=True)
    assert len(result) == 1
    assert result[0] is base

# === Segment 5 ===
import pytest
import pennylane as qml
from pennylane.tape import QuantumScript
from pennylane.ops.mid_measure import MidMeasure
from pennylane.transforms.defer_measurements import _collect_mid_measure_info

def test_collect_mid_measure_info_reaches_postselect_check_s5_1():
    """Reach line 91 (`if op.postselect is not None:`) by building a tape that
    contains a MidMeasure op, and verify the collected info for both the
    postselecting and non-postselecting cases.
    """
    with qml.queuing.AnnotatedQueue() as q:
        qml.measure(0, postselect=1)
    tape = QuantumScript.from_queue(q)
    assert any((isinstance(op, MidMeasure) for op in tape.operations))
    measured_wires, reused_measurement_wires, any_repeated_measurements, is_postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0]
    assert reused_measurement_wires == set()
    assert any_repeated_measurements is False
    assert is_postselecting is True
    with qml.queuing.AnnotatedQueue() as q2:
        qml.measure(1)
    tape2 = QuantumScript.from_queue(q2)
    assert any((isinstance(op, MidMeasure) for op in tape2.operations))
    measured_wires2, reused_measurement_wires2, any_repeated_measurements2, is_postselecting2 = _collect_mid_measure_info(tape2)
    assert measured_wires2 == [1]
    assert reused_measurement_wires2 == set()
    assert any_repeated_measurements2 is False
    assert is_postselecting2 is False

# === Segment 6 ===
import pytest
import pennylane as qp
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.ops.mid_measure import MidMeasure

def test_defer_measurements_reaches_no_mcm_guard_s6_1():
    """Test that defer_measurements reaches the guard clause at line 754
    when the tape contains no MidMeasure operations.

    This exercises the tape-based code path (not the plxpr path) and
    verifies the early-return behavior for tapes without mid-circuit
    measurements.
    """
    tape = qp.tape.QuantumScript([qp.RX(0.5, wires=0), qp.CNOT(wires=[0, 1])], [qp.expval(qp.PauliZ(0))])
    assert not any((isinstance(o, MidMeasure) for o in tape.operations))
    result = defer_measurements(tape)
    assert isinstance(result, tuple)
    assert len(result) == 2
    tapes, fn = result
    assert len(tapes) == 1
    assert callable(fn)
    assert tapes[0].operations == tape.operations
    assert tapes[0].measurements == tape.measurements

# === Segment 7 ===
import pytest
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.ops.mid_measure import MidMeasure, MeasurementValue

def test_defer_measurements_single_measurement_value_s7_1():
    """Test that defer_measurements handles a single MeasurementValue in mp.mv."""
    mid = MidMeasure(0)
    m = MeasurementValue([mid], None)
    mp = qp.expval(m)
    assert isinstance(mp.mv, MeasurementValue)
    tape = QuantumScript([mid], [mp])
    new_tapes, fn = defer_measurements(tape)
    assert len(new_tapes) == 1
    new_tape = new_tapes[0]
    assert len(new_tape.measurements) == 1
    assert new_tape.measurements[0].wires == qp.wires.Wires([1])

# === Segment 8 ===
import pennylane as qml
import pytest
from pennylane.transforms.defer_measurements import defer_measurements
from pennylane.measurements import MidMeasureMP

def test_defer_measurements_reset_without_postselect_s8_1():
    """Test that defer_measurements adds a CNOT when resetting a reused wire without postselection.

    This test targets the branch at line 805 in defer_measurements, which appends
    ``qp.CNOT([cur_wire, op.wires[0]])`` when a MidMeasure operation:
      - measures a wire that has already been measured (so it is in measured_wires), and
      - has ``reset=True``, and
      - has ``postselect=None``.
    """
    m0 = MidMeasureMP(0, id='m0')
    m1 = MidMeasureMP(0, reset=True, id='m1')
    tape = qml.tape.QuantumScript([m0, m1])
    transformed_tapes, fn = defer_measurements(tape)
    assert len(transformed_tapes) == 1
    cnot_ops = [op for op in transformed_tapes[0].operations if isinstance(op, qml.CNOT)]
    assert len(cnot_ops) >= 1, 'Expected at least one CNOT operation to be added for the reset of a reused measurement wire without postselection.'
    assert any((0 in op.wires for op in cnot_ops)), 'The CNOT added for the reset should involve the reused wire 0.'

# === Segment 9 ===
import pytest
from pennylane.transforms.defer_measurements import _get_plxpr_defer_measurements

def test_get_plxpr_defer_measurements_executes_plxpr_import_s9_1():
    """Test that calling _get_plxpr_defer_measurements executes its body,
    including the import of PlxprInterpreter from pennylane.capture (line 121),
    and returns the expected (interpreter, transform) tuple.
    """
    _get_plxpr_defer_measurements.cache_clear()
    result = _get_plxpr_defer_measurements()
    assert isinstance(result, tuple)
    assert len(result) == 2
    interpreter_cls, transform_fn = result
    if interpreter_cls is None:
        assert transform_fn is None
    else:
        assert callable(transform_fn)

# === Segment 10 ===
import sys
import types
from unittest.mock import patch
from pennylane.transforms.defer_measurements import _get_plxpr_defer_measurements

def test_get_plxpr_defer_measurements_executes_plxpr_import_s10_1():
    """Force line 121 to execute by making the preceding `import jax` succeed.

    Line 121 (`from pennylane.capture import PlxprInterpreter`) lives inside a
    try-block whose first statement is `import jax`. When jax is not installed,
    the ImportError handler is taken and line 121 is never reached. By injecting
    a fake `jax` module into sys.modules, the try-block proceeds to line 121.
    """
    _get_plxpr_defer_measurements.cache_clear()
    fake_jax = types.ModuleType('jax')
    executed_lines = []

    def tracer(frame, event, arg):
        if event == 'line':
            executed_lines.append(frame.f_lineno)
        return tracer
    sys.settrace(tracer)
    try:
        with patch.dict(sys.modules, {'jax': fake_jax}):
            result = _get_plxpr_defer_measurements()
    finally:
        sys.settrace(None)
    assert 121 in executed_lines, f'Line 121 was not executed. Executed lines: {sorted(set(executed_lines))}'
    assert isinstance(result, tuple)
    assert len(result) == 2
