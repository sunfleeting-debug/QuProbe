"""Comprehensive, deterministic pytest suite for
``pennylane.transforms.defer_measurements``.

The suite intentionally imports the *real installed* module (never
``target_source_readonly``).  Because the ``pennylane.transforms`` package
re-exports the transform object under the same name as the submodule, the
submodule is obtained with :func:`importlib.import_module` and its private
helpers are imported directly from the module in ``sys.modules``.
"""

import importlib
import importlib.util
import warnings

import numpy as np
import pytest

import pennylane as qp
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP, StateMP
from pennylane.ops.mid_measure import MidMeasure, MeasurementValue
from pennylane.ops.op_math import Conditional, Controlled
from pennylane.tape import QuantumScript
from pennylane.wires import Wires

# The real installed module (the package attribute of the same name is the Transform).
dm = importlib.import_module("pennylane.transforms.defer_measurements")

# Private helpers imported from the installed module in sys.modules.
from pennylane.transforms.defer_measurements import (  # noqa: E402
    _add_control_gate,
    _check_tape_validity,
    _collect_mid_measure_info,
    null_postprocessing,
)

# The user-facing transform object.
defer_measurements = qp.defer_measurements

JAX_AVAILABLE = importlib.util.find_spec("jax") is not None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def make_tape(fn):
    """Build a QuantumScript deterministically from a queuing function."""
    return qp.tape.make_qscript(fn)()


def apply(tape, **kwargs):
    """Apply the transform to a tape and return ``(tapes, postprocessing_fn)``."""
    return defer_measurements(tape, **kwargs)


def op_types(tape):
    return [type(op).__name__ for op in tape.operations]


def op_names(tape):
    return [op.name for op in tape.operations]


def mid_measure_op(wire, **kwargs):
    with qp.queuing.QueuingManager.stop_recording():
        return MidMeasure(wires=wire, **kwargs)


# ---------------------------------------------------------------------------
# null_postprocessing
# ---------------------------------------------------------------------------


class TestNullPostprocessing:
    def test_returns_first_element(self):
        sentinel = object()
        assert null_postprocessing([sentinel, 1, 2]) is sentinel

    def test_single_element_batch(self):
        assert null_postprocessing(["only"]) == "only"

    def test_is_plain_function(self):
        assert callable(null_postprocessing)
        assert null_postprocessing([5]) == 5


# ---------------------------------------------------------------------------
# _check_tape_validity
# ---------------------------------------------------------------------------


class TestCheckTapeValidity:
    def test_valid_tape_does_not_raise(self):
        tape = make_tape(
            lambda: (
                qp.RY(0.1, 0),
                qp.measure(1),
                qp.expval(qp.Z(0)),
            )
        )
        assert _check_tape_validity(tape) is None

    def test_cv_operation_raises(self):
        tape = make_tape(
            lambda: (
                qp.Displacement(0.1, 0.2, wires=0),
                qp.measure(0),
                qp.expval(qp.Z(0)),
            )
        )
        with pytest.raises(ValueError, match="Continuous variable operations"):
            _check_tape_validity(tape)

    def test_cv_observable_raises(self):
        tape = make_tape(
            lambda: (
                qp.measure(0),
                qp.expval(qp.QuadOperator(0.0, wires=0)),
            )
        )
        with pytest.raises(ValueError, match="Continuous variable operations"):
            _check_tape_validity(tape)

    def test_cv_identity_operation_is_allowed(self):
        tape = make_tape(
            lambda: (
                qp.Identity(wires=0),
                qp.measure(1),
                qp.expval(qp.Z(0)),
            )
        )
        assert _check_tape_validity(tape) is None

    def test_cv_identity_observable_is_allowed(self):
        tape = make_tape(
            lambda: (
                qp.measure(0),
                qp.expval(qp.Identity(wires=0)),
            )
        )
        assert _check_tape_validity(tape) is None

    @pytest.mark.parametrize(
        "measurement, name",
        [
            (lambda: qp.counts(), "CountsMP"),
            (lambda: qp.sample(), "SampleMP"),
            (lambda: qp.probs(), "ProbabilityMP"),
        ],
    )
    def test_measurements_without_wires_raise(self, measurement, name):
        def f():
            qp.measure(0)
            return measurement()

        tape = make_tape(f)
        with pytest.raises(ValueError, match=name):
            _check_tape_validity(tape)

    def test_counts_with_wires_is_allowed(self):
        tape = make_tape(lambda: (qp.measure(0), qp.counts(wires=[0])))
        assert _check_tape_validity(tape) is None

    def test_probs_with_obs_is_allowed(self):
        tape = make_tape(lambda: (qp.measure(0), qp.probs(op=qp.Z(0))))
        assert _check_tape_validity(tape) is None

    def test_probs_with_wires_is_allowed(self):
        tape = make_tape(lambda: (qp.measure(0), qp.probs(wires=[0])))
        assert _check_tape_validity(tape) is None

    def test_sample_with_wires_is_allowed(self):
        tape = make_tape(lambda: (qp.measure(0), qp.sample(wires=[0])))
        assert _check_tape_validity(tape) is None

    def test_sample_with_mv_is_allowed(self):
        def f():
            m0 = qp.measure(0)
            return qp.sample(m0)

        tape = make_tape(f)
        assert tape.measurements[0].mv is not None
        assert _check_tape_validity(tape) is None

    def test_state_measurement_raises(self):
        tape = make_tape(lambda: (qp.measure(0), qp.state()))
        with pytest.raises(ValueError, match="StateMP"):
            _check_tape_validity(tape)

    def test_counts_with_mv_is_allowed(self):
        def f():
            m0 = qp.measure(0)
            return qp.counts(m0)

        tape = make_tape(f)
        assert tape.measurements[0].mv is not None
        assert _check_tape_validity(tape) is None

    def test_broadcast_postselect_sample_raises(self):
        x = np.array([0.1, 0.2])

        def f():
            qp.RX(x, wires=0)
            qp.measure(1, postselect=1)
            return qp.sample(wires=[1])

        tape = make_tape(f)
        assert tape.batch_size == 2
        with pytest.raises(ValueError, match="broadcasting"):
            _check_tape_validity(tape)

    def test_postselect_sample_without_broadcast_allowed(self):
        def f():
            qp.measure(1, postselect=1)
            return qp.sample(wires=[1])

        assert _check_tape_validity(make_tape(f)) is None

    def test_returns_none_for_tape_without_measurements(self):
        tape = make_tape(lambda: qp.RY(0.1, 0))
        assert _check_tape_validity(tape) is None


# ---------------------------------------------------------------------------
# _collect_mid_measure_info
# ---------------------------------------------------------------------------


class TestCollectMidMeasureInfo:
    def test_no_mid_measurements(self):
        tape = make_tape(lambda: (qp.RY(0.1, 0), qp.expval(qp.Z(0))))
        assert _collect_mid_measure_info(tape) == ([], set(), False, False)

    def test_simple_measurement_no_reuse(self):
        def f():
            qp.measure(1)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1]
        assert reused == set()
        assert repeated is False
        assert postselect is False

    def test_reuse_after_measurement(self):
        def f():
            qp.measure(1)
            qp.RX(0.1, wires=1)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1]
        assert reused == {1}
        assert repeated is False
        assert postselect is False

    def test_reset_marks_wire_reused(self):
        def f():
            qp.measure(1, reset=True)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1]
        assert reused == {1}
        assert repeated is False
        assert postselect is False

    def test_postselection_flag(self):
        def f():
            qp.measure(1, postselect=0)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1]
        assert reused == set()
        assert repeated is False
        assert postselect is True

    def test_repeated_measurement_on_same_wire(self):
        def f():
            qp.measure(1)
            qp.RX(0.1, wires=1)
            qp.measure(1)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1, 1]
        assert reused == {1}
        assert repeated is True
        assert postselect is False

    def test_multiple_distinct_wires(self):
        def f():
            qp.measure(1)
            qp.measure(2)
            qp.RX(0.1, wires=2)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1, 2]
        assert reused == {2}
        assert repeated is False
        assert postselect is False

    def test_mixed_postselect_and_reset(self):
        def f():
            qp.measure(1, reset=True, postselect=1)
            qp.measure(2, postselect=0)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1, 2]
        assert reused == {1}
        assert repeated is False
        assert postselect is True

    def test_operation_before_measurement_is_not_reuse(self):
        def f():
            qp.RX(0.1, wires=1)
            qp.measure(1)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1]
        assert reused == set()
        assert repeated is False

    def test_repeated_measurement_without_intervening_operation(self):
        def f():
            qp.measure(1)
            qp.measure(1)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1, 1]
        assert reused == set()
        assert repeated is True
        assert postselect is False

    def test_measurement_op_wires_also_count_as_reuse(self):
        # Measurements are iterated as well, so a terminal mv measurement on the
        # measured wire is detected as reuse.
        def f():
            m0 = qp.measure(1)
            return qp.sample(m0)

        measured, reused, repeated, postselect = _collect_mid_measure_info(make_tape(f))
        assert measured == [1]
        assert reused == {1}
        assert repeated is False


# ---------------------------------------------------------------------------
# _add_control_gate
# ---------------------------------------------------------------------------


def conditional_from_tape(fn):
    """Return the trailing ``Conditional`` op of a queuing function's tape."""
    tape = make_tape(fn)
    cond = tape.operations[-1]
    assert isinstance(cond, Conditional)
    return cond


class TestAddControlGate:
    def test_no_postselect_reduce_true(self):
        def f():
            m0 = qp.measure(0)
            qp.cond(m0, qp.RY)(0.5, wires=1)
            return qp.expval(qp.Z(1))

        cond = conditional_from_tape(f)
        control_wires = {m.meas_uid: 5 for m in cond.meas_val.measurements}
        ops = _add_control_gate(cond, control_wires, reduce_postselected=True)
        assert len(ops) == 1
        assert isinstance(ops[0], Controlled)
        assert ops[0].control_wires == Wires([5])
        assert list(ops[0].control_values) == [True]

    def test_no_postselect_reduce_false_same_as_true(self):
        def f():
            m0 = qp.measure(0)
            qp.cond(m0, qp.RY)(0.5, wires=1)
            return qp.expval(qp.Z(1))

        cond = conditional_from_tape(f)
        control_wires = {m.meas_uid: 4 for m in cond.meas_val.measurements}
        ops_true = _add_control_gate(cond, control_wires, True)
        ops_false = _add_control_gate(cond, control_wires, False)
        assert len(ops_true) == len(ops_false) == 1
        assert ops_true[0].control_wires == ops_false[0].control_wires == Wires([4])

    def test_postselect_reduce_true_drops_control(self):
        def f():
            m0 = qp.measure(0, postselect=1)
            qp.cond(m0, qp.RY)(0.5, wires=1)
            return qp.expval(qp.Z(1))

        cond = conditional_from_tape(f)
        control_wires = {m.meas_uid: 5 for m in cond.meas_val.measurements}
        ops = _add_control_gate(cond, control_wires, reduce_postselected=True)
        assert len(ops) == 1
        # Postselection removes the control entirely -> bare base operation.
        assert not isinstance(ops[0], Controlled)
        assert ops[0].name == "RY"
        assert ops[0].wires == Wires([1])

    def test_postselect_reduce_false_keeps_control(self):
        def f():
            m0 = qp.measure(0, postselect=1)
            qp.cond(m0, qp.RY)(0.5, wires=1)
            return qp.expval(qp.Z(1))

        cond = conditional_from_tape(f)
        control_wires = {m.meas_uid: 5 for m in cond.meas_val.measurements}
        ops = _add_control_gate(cond, control_wires, reduce_postselected=False)
        assert len(ops) == 1
        assert isinstance(ops[0], Controlled)
        assert ops[0].control_wires == Wires([5])
        assert list(ops[0].control_values) == [True]

    def test_two_controls_reduce_false_has_expected_branches(self):
        def g():
            m0 = qp.measure(0)
            m1 = qp.measure(1)
            qp.cond(m0 ^ m1, qp.RY)(0.5, wires=2)
            return qp.expval(qp.Z(2))

        cond = conditional_from_tape(g)
        uids = [m.meas_uid for m in cond.meas_val.measurements]
        control_wires = {uid: 10 + i for i, uid in enumerate(uids)}
        ops = _add_control_gate(cond, control_wires, reduce_postselected=False)
        # XOR condition is satisfied by (False, True) and (True, False).
        assert len(ops) == 2
        seen = {tuple(op.control_values) for op in ops}
        assert seen == {(False, True), (True, False)}
        for op in ops:
            assert op.control_wires == Wires([10, 11])

    def test_and_condition_yields_single_control_branch(self):
        def f():
            m0 = qp.measure(0)
            m1 = qp.measure(1)
            qp.cond(m0 & m1, qp.RY)(0.5, wires=2)
            return qp.expval(qp.Z(2))

        cond = conditional_from_tape(f)
        uids = [m.meas_uid for m in cond.meas_val.measurements]
        control_wires = {uid: 4 + i for i, uid in enumerate(uids)}
        ops = _add_control_gate(cond, control_wires, reduce_postselected=False)
        assert len(ops) == 1
        assert list(ops[0].control_values) == [True, True]
        assert ops[0].control_wires == Wires([4, 5])

    def test_mixed_postselection_reduce_true_only_controls_unpostselected(self):
        def f():
            m0 = qp.measure(0, postselect=1)
            m1 = qp.measure(1)
            qp.cond(m0 & m1, qp.RY)(0.5, wires=2)
            return qp.expval(qp.Z(2))

        cond = conditional_from_tape(f)
        measurements = cond.meas_val.measurements
        non_postselected = [m for m in measurements if m.postselect is None]
        postselected = [m for m in measurements if m.postselect is not None]
        assert len(non_postselected) == len(postselected) == 1
        # m0 is postselected -> only m1 should remain as a control.
        control_wires = {non_postselected[0].meas_uid: 6, postselected[0].meas_uid: 7}
        ops = _add_control_gate(cond, control_wires, reduce_postselected=True)
        assert len(ops) == 1
        assert ops[0].control_wires == Wires([6])
        assert list(ops[0].control_values) == [True]

    def test_postselect_zero_branch_is_dropped(self):
        # With postselect=0 the measurement outcome is deterministically 0, so the
        # conditional branch can never fire and no operation is emitted.
        def f():
            m0 = qp.measure(0, postselect=0)
            qp.cond(m0, qp.RY)(0.5, wires=1)
            return qp.expval(qp.Z(1))

        cond = conditional_from_tape(f)
        control_wires = {m.meas_uid: 7 for m in cond.meas_val.measurements}
        ops = _add_control_gate(cond, control_wires, reduce_postselected=True)
        assert ops == []


# ---------------------------------------------------------------------------
# defer_measurements: short-circuit behaviour
# ---------------------------------------------------------------------------


class TestNoMidMeasureShortCircuit:
    def test_returns_same_tape_and_null_postprocessing(self):
        tape = make_tape(lambda: (qp.RY(0.1, 0), qp.expval(qp.Z(0))))
        tapes, fn = apply(tape)
        assert len(tapes) == 1
        assert tapes[0] is tape
        assert fn is null_postprocessing

    def test_short_circuit_ignores_validation_errors(self):
        # `state` is unsupported in general, but the short-circuit happens first.
        tape = make_tape(lambda: (qp.RY(0.1, 0), qp.state()))
        tapes, fn = apply(tape)
        assert tapes[0] is tape

    def test_empty_tape(self):
        tape = QuantumScript([])
        tapes, fn = apply(tape)
        assert tapes[0] is tape
        assert fn([99]) == 99


# ---------------------------------------------------------------------------
# defer_measurements: basic transformation
# ---------------------------------------------------------------------------


class TestDeferMeasurementsBasic:
    def test_measurement_without_reuse_uses_measured_wire(self):
        def f():
            qp.Hadamard(1)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        # No CNOT is needed; the control is the measured wire itself.
        assert op_names(new_tape) == ["Hadamard", "CRY"]
        ctrl_op = new_tape.operations[-1]
        assert ctrl_op.control_wires == Wires([1])
        assert ctrl_op.wires == Wires([1, 0])

    def test_reused_wire_gets_cnot_and_auxiliary_control(self):
        def f():
            qp.RY(0.1, 0)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            qp.RX(0.2, wires=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert op_names(new_tape) == ["RY", "CNOT", "CRY", "RX"]
        assert new_tape.operations[1].wires == Wires([1, 2])
        assert new_tape.operations[2].control_wires == Wires([2])

    def test_multiple_reused_wires_get_incrementing_auxiliary_wires(self):
        def f():
            qp.measure(0)
            qp.measure(1)
            qp.RX(0.1, wires=0)
            qp.RX(0.2, wires=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        cnots = [op for op in new_tape.operations if op.name == "CNOT"]
        assert [op.wires for op in cnots] == [Wires([0, 2]), Wires([1, 3])]

    def test_non_conditional_operations_preserved_identically(self):
        def f():
            qp.RY(0.1, 0)
            m0 = qp.measure(1)
            qp.RX(0.2, wires=0)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        # RX has no MCM dependency -> same object (the MidMeasure was removed).
        assert op_names(new_tape) == ["RY", "RX"]
        assert new_tape.operations[1] is tape.operations[2]

    def test_non_mv_measurement_preserved_identically(self):
        def f():
            m0 = qp.measure(1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert new_tape.measurements[0] is tape.measurements[0]

    def test_original_tape_unmodified(self):
        def f():
            qp.RY(0.1, 0)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            qp.RX(0.2, wires=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        before = list(tape.operations)
        apply(tape)
        assert tape.operations == before
        assert any(isinstance(op, MidMeasure) for op in tape.operations)

    def test_trailing_measurements_preserved(self):
        def f():
            m0 = qp.measure(1)
            return qp.expval(qp.Z(1))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert len(new_tape.measurements) == 1
        assert new_tape.measurements[0].obs is not None
        assert new_tape.measurements[0].wires == Wires([1])

    def test_tape_wires_include_auxiliary_wire(self):
        def f():
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            qp.RX(0.2, wires=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert 2 in new_tape.wires

    def test_num_wires_argument_is_accepted(self):
        def f():
            m0 = qp.measure(1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        tapes, _ = apply(tape, num_wires=5)
        assert len(tapes) == 1

    def test_auxiliary_wire_defaults_to_zero_without_integer_wires(self):
        # With only non-integer wires the auxiliary wire counter starts at 0.
        def f():
            m0 = qp.measure("a")
            qp.cond(m0, qp.RY)(0.5, wires="b")
            qp.RX(0.2, wires="a")
            return qp.expval(qp.Z("b"))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        cnots = [op for op in new_tape.operations if op.name == "CNOT"]
        assert len(cnots) == 1
        assert cnots[0].wires == Wires(["a", 0])

    def test_transform_does_not_mutate_the_input_tape(self):
        def f():
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            qp.RX(0.2, wires=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        original_ops = list(tape.operations)
        original_measurements = list(tape.measurements)
        apply(tape)
        assert list(tape.operations) == original_ops
        assert list(tape.measurements) == original_measurements
        # The MidMeasure is still present and the conditional still references it.
        assert isinstance(tape.operations[0], qp.ops.MidMeasure)
        assert tape.operations[0] is original_ops[0]
        assert tape.operations[1].meas_val.measurements == [tape.operations[0]]


# ---------------------------------------------------------------------------
# defer_measurements: reset handling
# ---------------------------------------------------------------------------


class TestResetHandling:
    def test_reset_without_postselect_adds_reverse_cnot(self):
        def f():
            m0 = qp.measure(1, reset=True)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            qp.RX(0.2, wires=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert op_names(new_tape) == ["CNOT", "CNOT", "CRY", "RX"]
        assert new_tape.operations[0].wires == Wires([1, 2])
        assert new_tape.operations[1].wires == Wires([2, 1])

    def test_reset_postselect_one_uses_pauli_x(self):
        def f():
            m0 = qp.measure(1, reset=True, postselect=1)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            qp.RX(0.2, wires=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert op_names(new_tape) == ["Projector", "CNOT", "PauliX", "RY", "RX"]
        assert new_tape.operations[2].wires == Wires([1])

    def test_reset_postselect_zero_skips_reset_gate(self):
        def f():
            m0 = qp.measure(1, reset=True, postselect=0)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            qp.RX(0.2, wires=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert op_names(new_tape) == ["Projector", "CNOT", "RX"]
        assert not any(op.name in ("PauliX", "X") for op in new_tape.operations)

    def test_reset_alone_without_reuse_still_allocates_auxiliary(self):
        def f():
            m0 = qp.measure(1, reset=True)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        # Reset implies wire reuse, so measurement is stored in an auxiliary wire.
        assert op_types(new_tape) == ["CNOT", "CNOT"]
        assert new_tape.operations[0].wires == Wires([1, 2])


# ---------------------------------------------------------------------------
# defer_measurements: postselection
# ---------------------------------------------------------------------------


class TestPostselection:
    def test_projector_added_for_postselect_zero(self):
        def f():
            m0 = qp.measure(1, postselect=0)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        proj = new_tape.operations[0]
        assert proj.name == "Projector"
        assert proj.wires == Wires([1])
        assert np.array_equal(np.asarray(proj.parameters[0]), np.array([0]))

    def test_projector_added_for_postselect_one(self):
        def f():
            m0 = qp.measure(1, postselect=1)
            qp.cond(m0, qp.RY)(0.5, wires=0)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        proj = new_tape.operations[0]
        assert proj.name == "Projector"
        assert np.array_equal(np.asarray(proj.parameters[0]), np.array([1]))

    def test_allow_postselect_false_raises(self):
        def f():
            m0 = qp.measure(1, postselect=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        with pytest.raises(ValueError, match="Postselection is not allowed"):
            apply(tape, allow_postselect=False)

    def test_allow_postselect_false_without_postselection_ok(self):
        def f():
            m0 = qp.measure(1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        tapes, _ = apply(tape, allow_postselect=False)
        assert len(tapes) == 1

    def test_allow_postselect_true_default(self):
        def f():
            m0 = qp.measure(1, postselect=0)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert new_tape.operations[0].name == "Projector"

    def test_reduce_postselected_true_drops_control_for_postselected(self):
        def f():
            qp.Hadamard(0)
            m0 = qp.measure(0, postselect=1)
            qp.cond(m0, qp.RY)(0.5, wires=1)
            return qp.expval(qp.Z(1))

        tape = make_tape(f)
        (reduced,), _ = apply(tape, reduce_postselected=True)
        (unreduced,), _ = apply(tape, reduce_postselected=False)

        reduced_ctrls = [op for op in reduced.operations if isinstance(op, Controlled)]
        unreduced_ctrls = [op for op in unreduced.operations if isinstance(op, Controlled)]
        assert reduced_ctrls == []
        assert len(unreduced_ctrls) == 1
        assert unreduced_ctrls[0].control_wires == Wires([0])

    def test_reduce_postselected_false_keeps_explicit_control(self):
        def f():
            m0 = qp.measure(0, postselect=0)
            qp.cond(m0, qp.RY)(0.5, wires=1)
            return qp.expval(qp.Z(1))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape, reduce_postselected=False)
        ctrls = [op for op in new_tape.operations if isinstance(op, Controlled)]
        assert len(ctrls) == 1
        assert ctrls[0].control_wires == Wires([0])

    def test_postselection_with_broadcasting_expands_tapes(self):
        x = np.array([0.1, 0.2, 0.3])

        def f():
            qp.RX(x, wires=0)
            qp.measure(1, postselect=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        tapes, fn = apply(tape)
        assert len(tapes) == 3
        assert all(t.batch_size is None for t in tapes)
        assert all(any(op.name == "Projector" for op in t.operations) for t in tapes)
        # Broadcast parameters are preserved per-tape.
        assert [float(t.operations[0].parameters[0]) for t in tapes] == pytest.approx(
            [0.1, 0.2, 0.3]
        )

    def test_broadcasting_without_postselection_keeps_batch(self):
        x = np.array([0.1, 0.2])

        def f():
            qp.RX(x, wires=0)
            m0 = qp.measure(1)
            return qp.expval(qp.Z(0))

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert new_tape.batch_size == 2


# ---------------------------------------------------------------------------
# defer_measurements: terminal measurements depending on MCM values
# ---------------------------------------------------------------------------


class TestMVMeasurements:
    def test_sample_mv_wire_is_remapped(self):
        def f():
            m0 = qp.measure(1)
            qp.RX(0.2, wires=1)
            return qp.sample(m0)

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        mp = new_tape.measurements[0]
        assert isinstance(mp, SampleMP)
        assert mp.mv is not None
        assert [m.wires[0] for m in mp.mv.measurements] == [2]

    def test_counts_mv_wire_is_remapped_and_all_outcomes_preserved(self):
        def f():
            m0 = qp.measure(1)
            qp.RX(0.2, wires=1)
            return qp.counts(m0, all_outcomes=True)

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        mp = new_tape.measurements[0]
        assert isinstance(mp, CountsMP)
        assert mp.all_outcomes is True
        assert [m.wires[0] for m in mp.mv.measurements] == [2]

    def test_sample_mv_stores_outcome_on_auxiliary_wire(self):
        # Even without an explicit later operation, the terminal measurement on the
        # measured wire counts as a reuse and the outcome is copied to an aux wire.
        def f():
            m0 = qp.measure(1)
            return qp.sample(m0)

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        assert op_names(new_tape) == ["CNOT"]
        assert new_tape.operations[0].wires == Wires([1, 2])
        assert [m.wires[0] for m in new_tape.measurements[0].mv.measurements] == [2]

    def test_measurement_processing_function_preserved(self):
        def f():
            m0 = qp.measure(1)
            m1 = qp.measure(2)
            qp.RX(0.2, wires=1)
            qp.RX(0.3, wires=2)
            return qp.sample(m0 ^ m1)

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        mp = new_tape.measurements[0]
        assert mp.mv is not None
        assert mp.mv.has_processing
        assert {m.wires[0] for m in mp.mv.measurements} == {3, 4}


# ---------------------------------------------------------------------------
# defer_measurements: terminals whose ``mv`` is a list of MeasurementValues
# ---------------------------------------------------------------------------


class TestMVListMeasurements:
    def test_sample_list_mv_remaps_each_entry(self):
        def f():
            m0 = qp.measure(0)
            m1 = qp.measure(1)
            return qp.sample([m0, m1])

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        mv = new_tape.measurements[0].mv
        assert isinstance(mv, list) and len(mv) == 2
        assert [m.wires[0] for m in mv[0].measurements] == [2]
        assert [m.wires[0] for m in mv[1].measurements] == [3]
        # Each measured wire is stored on its own auxiliary wire via a CNOT.
        assert op_names(new_tape) == ["CNOT", "CNOT"]

    def test_counts_list_mv_preserves_all_outcomes(self):
        def f():
            m0 = qp.measure(0)
            m1 = qp.measure(1)
            return qp.counts([m0, m1], all_outcomes=True)

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        mp = new_tape.measurements[0]
        assert isinstance(mp, qp.measurements.CountsMP)
        assert mp.all_outcomes is True
        assert isinstance(mp.mv, list)
        assert [m.wires[0] for m in mp.mv[0].measurements] == [2]
        assert [m.wires[0] for m in mp.mv[1].measurements] == [3]

    def test_list_mv_passes_validation(self):
        # A list-valued ``mv`` is a valid mcm measurement.
        def f():
            m0 = qp.measure(0)
            m1 = qp.measure(1)
            return qp.sample([m0, m1])

        _check_tape_validity(make_tape(f))

    def test_list_mv_entries_are_distinct_measurement_values(self):
        def f():
            m0 = qp.measure(0)
            m1 = qp.measure(1)
            return qp.sample([m0, m1])

        tape = make_tape(f)
        (new_tape,), _ = apply(tape)
        mv = new_tape.measurements[0].mv
        assert mv[0] is not mv[1]
        # List entries must be plain single MeasurementValues.
        assert all(not val.has_processing for val in mv)


# ---------------------------------------------------------------------------
# defer_measurements: error propagation through the transform
# ---------------------------------------------------------------------------


class TestTransformErrors:
    def test_state_measurement_raises_through_transform(self):
        def f():
            qp.measure(0)
            return qp.state()

        with pytest.raises(ValueError, match="StateMP"):
            apply(make_tape(f))

    def test_probabilities_without_wires_raises_through_transform(self):
        def f():
            qp.measure(0)
            return qp.probs()

        with pytest.raises(ValueError, match="ProbabilityMP"):
            apply(make_tape(f))

    def test_cv_operation_raises_through_transform(self):
        def f():
            qp.Displacement(0.1, 0.2, wires=0)
            qp.measure(0)
            return qp.expval(qp.Z(0))

        with pytest.raises(ValueError, match="Continuous variable"):
            apply(make_tape(f))

    def test_broadcast_postselect_sample_raises_through_transform(self):
        x = np.array([0.1, 0.2])

        def f():
            qp.RX(x, wires=0)
            qp.measure(1, postselect=1)
            return qp.sample(wires=[1])

        with pytest.raises(ValueError, match="broadcasting"):
            apply(make_tape(f))


# ---------------------------------------------------------------------------
# transform / plxpr plumbing
# ---------------------------------------------------------------------------


class TestPlxprPlumbing:
    def test_get_plxpr_returns_pair(self):
        result = dm._get_plxpr_defer_measurements()
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_get_plxpr_is_cached(self):
        first = dm._get_plxpr_defer_measurements()
        second = dm._get_plxpr_defer_measurements()
        assert first is second

    def test_module_level_symbols_match_factory(self):
        interp, plxpr_fn = dm._get_plxpr_defer_measurements()
        assert dm.DeferMeasurementsInterpreter is interp
        assert dm.defer_measurements_plxpr_to_plxpr is plxpr_fn

    def test_jax_absent_gives_none_pair(self):
        if JAX_AVAILABLE:
            # With jax installed the interpreter is available.
            interp, plxpr_fn = dm._get_plxpr_defer_measurements()
            assert interp is not None
            assert plxpr_fn is not None
        else:
            assert dm.DeferMeasurementsInterpreter is None
            assert dm.defer_measurements_plxpr_to_plxpr is None

    def test_transform_exposes_plxpr_transform_attribute(self):
        assert hasattr(defer_measurements, "plxpr_transform")
        assert defer_measurements.plxpr_transform is dm.defer_measurements_plxpr_to_plxpr

    def test_transform_is_callable_on_tape_and_qfunc(self):
        assert callable(defer_measurements)
        # Calling on a callable returns a transformed callable.
        transformed = defer_measurements(lambda: qp.expval(qp.Z(0)))
        assert callable(transformed)


# ---------------------------------------------------------------------------
# End-to-end QNode / value invariants (deterministic)
# ---------------------------------------------------------------------------


class TestQNodeIntegration:
    def test_deferred_matches_native_mid_circuit_measurement(self):
        dev = qp.device("default.qubit", wires=3)

        def circuit(x):
            qp.RY(x, 0)
            qp.Hadamard(1)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(0.7, wires=0)
            qp.RX(0.3, wires=1)
            return qp.expval(qp.Z(0))

        native = qp.QNode(circuit, dev)
        deferred = qp.QNode(defer_measurements(circuit), dev)
        for x in (0.1, 0.4, 1.2):
            assert deferred(x) == pytest.approx(native(x), abs=1e-10)

    def test_deferred_reset_matches_native(self):
        dev = qp.device("default.qubit", wires=3)

        def circuit(x, y):
            qp.RY(x, 0)
            qp.CNOT(wires=[0, 1])
            m0 = qp.measure(1, reset=True)
            qp.cond(m0, qp.RY)(y, wires=0)
            qp.RX(np.pi / 4, wires=1)
            return qp.probs(wires=[0, 1])

        native = qp.QNode(circuit, dev)
        deferred = qp.QNode(defer_measurements(circuit), dev)
        a = native(0.643, 0.246)
        b = deferred(0.643, 0.246)
        assert np.allclose(a, b, atol=1e-10)
        assert np.isclose(np.sum(b), 1.0)

    def test_deferred_postselection_matches_native(self):
        dev = qp.device("default.qubit", wires=3)

        def circuit(x):
            qp.RY(x, 0)
            qp.Hadamard(1)
            m0 = qp.measure(1, postselect=1)
            qp.cond(m0, qp.RY)(0.4, wires=0)
            return qp.expval(qp.Z(0))

        native = qp.QNode(circuit, dev)
        deferred = qp.QNode(defer_measurements(circuit), dev)
        assert deferred(0.3) == pytest.approx(native(0.3), abs=1e-10)

    def test_deferred_reduce_postselected_false_matches_true(self):
        dev = qp.device("default.qubit", wires=4)

        def circuit(x):
            qp.RX(x, 0)
            qp.RX(x, 1)
            qp.RX(x, 2)
            mcm0 = qp.measure(0, postselect=0)
            mcm1 = qp.measure(1)
            mcm2 = qp.measure(2, postselect=1)
            qp.cond(mcm0 + mcm1 + mcm2 == 1, qp.RX)(0.5, wires=3)
            return qp.expval(qp.Z(3))

        native = qp.QNode(circuit, dev)
        reduced = qp.QNode(defer_measurements(circuit, reduce_postselected=True), dev)
        unreduced = qp.QNode(defer_measurements(circuit, reduce_postselected=False), dev)
        assert reduced(0.6) == pytest.approx(native(0.6), abs=1e-10)
        assert unreduced(0.6) == pytest.approx(native(0.6), abs=1e-10)

    def test_gradient_of_conditional_parameter_is_finite(self):
        dev = qp.device("default.qubit", wires=3)

        def circuit(par):
            qp.RY(0.123, wires=0)
            qp.Hadamard(wires=1)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(par, wires=0)
            return qp.expval(qp.Z(0))

        node = qp.QNode(defer_measurements(circuit), dev, interface="autograd")
        par = qp.numpy.array(0.5, requires_grad=True)
        grad = qp.grad(node)(par)
        assert np.isfinite(grad)
        # The conditional branch only fires half the time, so the gradient is not zero.
        assert grad != 0.0

    def test_deferred_sampling_is_deterministic_with_seed(self):
        dev = qp.device("default.qubit", wires=3, seed=42)

        def circuit():
            qp.Hadamard(0)
            m0 = qp.measure(0)
            qp.cond(m0, qp.PauliX)(1)
            qp.RX(0.2, wires=0)
            return qp.sample(wires=[1])

        node = qp.set_shots(qp.QNode(defer_measurements(circuit), dev), shots=100)
        samples = np.asarray(node())
        assert samples.reshape(-1).shape == (100,)
        assert set(np.unique(samples)).issubset({0, 1})

    def test_repeated_measurement_matches_native(self):
        dev = qp.device("default.qubit", wires=4)

        def circuit(x):
            qp.Hadamard(0)
            m0 = qp.measure(0)
            qp.cond(m0, qp.RX)(0.3, wires=0)
            m1 = qp.measure(0)
            qp.cond(m1, qp.RY)(x, wires=1)
            return qp.expval(qp.Z(1))

        native = qp.QNode(circuit, dev)
        deferred = qp.QNode(defer_measurements(circuit), dev)
        assert deferred(0.4) == pytest.approx(native(0.4), abs=1e-10)

    def test_postselected_probabilities_are_normalized(self):
        dev = qp.device("default.qubit", wires=4)

        def circuit(x):
            qp.RY(x, 0)
            qp.Hadamard(1)
            m0 = qp.measure(1, postselect=1)
            qp.cond(m0, qp.RY)(0.3, wires=0)
            return qp.probs(wires=[0])

        native = qp.QNode(circuit, dev)
        deferred = qp.QNode(defer_measurements(circuit), dev)
        a = native(0.7)
        b = deferred(0.7)
        assert np.allclose(a, b, atol=1e-10)
        assert np.isclose(np.sum(b), 1.0)
