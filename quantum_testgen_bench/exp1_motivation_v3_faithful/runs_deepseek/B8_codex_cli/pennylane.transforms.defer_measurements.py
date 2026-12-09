"""Generated, deterministic pytest suite for ``pennylane.transforms.defer_measurements``.

All symbols are imported from the real installed package.  Tests are fast and
self-contained; no randomness is used (only analytic ``default.qubit`` results).
"""

import importlib.util

import numpy as np
import pytest

import pennylane as qp
from pennylane.ops.mid_measure import MidMeasure, MeasurementValue
from pennylane.measurements import CountsMP
from pennylane.wires import Wires

# Import the real installed module and its public/private symbols.
from pennylane.transforms.defer_measurements import (
    defer_measurements,
    defer_measurements_plxpr_to_plxpr,
    DeferMeasurementsInterpreter,
    _add_control_gate,
    _check_tape_validity,
    _collect_mid_measure_info,
    _get_plxpr_defer_measurements,
    null_postprocessing,
)

JAX_AVAILABLE = importlib.util.find_spec("jax") is not None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def build_tape(fn):
    """Build a QuantumTape from a queuing function."""
    with qp.tape.QuantumTape() as tape:
        fn()
    return tape


def op_names(tape):
    return [op.name for op in tape.operations]


# ---------------------------------------------------------------------------
# null_postprocessing
# ---------------------------------------------------------------------------
class TestNullPostprocessing:
    def test_returns_first_element(self):
        assert null_postprocessing((10, 20, 30)) == 10
        assert null_postprocessing(["a", "b"]) == "a"

    def test_single_element(self):
        obj = object()
        assert null_postprocessing((obj,)) is obj


# ---------------------------------------------------------------------------
# plxpr helper construction / caching
# ---------------------------------------------------------------------------
class TestPlxprHelpers:
    def test_get_plxpr_is_cached(self):
        first = _get_plxpr_defer_measurements()
        second = _get_plxpr_defer_measurements()
        assert first is second
        assert isinstance(first, tuple) and len(first) == 2

    def test_module_level_symbols_consistent_with_env(self):
        interpreter, plxpr_fn = _get_plxpr_defer_measurements()
        assert DeferMeasurementsInterpreter is interpreter
        assert defer_measurements_plxpr_to_plxpr is plxpr_fn
        if not JAX_AVAILABLE:
            assert interpreter is None
            assert plxpr_fn is None
        else:  # pragma: no cover - depends on optional dependency
            assert interpreter is not None
            assert callable(plxpr_fn)


# ---------------------------------------------------------------------------
# _collect_mid_measure_info
# ---------------------------------------------------------------------------
class TestCollectMidMeasureInfo:
    def test_no_mid_measure(self):
        tape = build_tape(lambda: (qp.Hadamard(0), qp.expval(qp.PauliZ(0))))
        assert _collect_mid_measure_info(tape) == ([], set(), False, False)

    def test_single_measurement_reused_after(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.cond(m, qp.RX)(0.5, 0)
            qp.expval(qp.PauliZ(0))

        measured, reused, repeated, postselecting = _collect_mid_measure_info(build_tape(f))
        assert measured == [0]
        assert reused == {0}  # a later op touches the measured wire
        assert repeated is False
        assert postselecting is False

    def test_measurement_on_isolated_wire(self):
        def f():
            qp.Hadamard(0)
            qp.Hadamard(1)
            qp.measure(0)
            qp.expval(qp.PauliZ(2))

        measured, reused, repeated, postselecting = _collect_mid_measure_info(build_tape(f))
        # terminal expval only touches wire 2, so nothing is reused
        assert measured == [0]
        assert reused == set()
        assert repeated is False
        assert postselecting is False

    def test_reset_marks_wire_reused(self):
        def f():
            qp.Hadamard(0)
            qp.measure(0, reset=True)
            qp.RX(0.5, 0)
            qp.expval(qp.PauliZ(0))

        measured, reused, repeated, postselecting = _collect_mid_measure_info(build_tape(f))
        assert measured == [0]
        assert reused == {0}
        assert repeated is False
        assert postselecting is False

    def test_repeated_measurements_detected(self):
        def f():
            qp.Hadamard(0)
            a = qp.measure(0)
            b = qp.measure(0)
            qp.cond(a, qp.RX)(0.5, 1)
            qp.cond(b, qp.RY)(0.5, 1)
            qp.expval(qp.PauliZ(1))

        measured, reused, repeated, postselecting = _collect_mid_measure_info(build_tape(f))
        assert measured == [0, 0]
        assert reused == set()
        assert repeated is True
        assert postselecting is False

    def test_postselection_flag(self):
        def f():
            qp.Hadamard(0)
            qp.measure(0, postselect=1)
            qp.expval(qp.PauliZ(0))

        *_, postselecting = _collect_mid_measure_info(build_tape(f))
        assert postselecting is True

    def test_three_wire_example(self):
        def f():
            qp.RX(0.6, 0)
            qp.RX(0.6, 1)
            qp.RX(0.6, 2)
            a = qp.measure(0, postselect=0, reset=False)
            b = qp.measure(1, postselect=None, reset=True)
            c = qp.measure(2, postselect=1, reset=False)
            qp.cond(a + b + c == 1, qp.RX)(0.5, 3)
            qp.expval(qp.PauliZ(0) @ qp.PauliZ(3))

        measured, reused, repeated, postselecting = _collect_mid_measure_info(build_tape(f))
        assert measured == [0, 1, 2]
        assert reused == {0, 1}  # wire 1 reset, wire 0 in terminal observable
        assert repeated is False
        assert postselecting is True


# ---------------------------------------------------------------------------
# _check_tape_validity
# ---------------------------------------------------------------------------
class TestCheckTapeValidity:
    def test_valid_tape_returns_none(self):
        tape = build_tape(lambda: (qp.Hadamard(0), qp.expval(qp.PauliZ(0))))
        assert _check_tape_validity(tape) is None

    def test_counts_without_wires(self):
        tape = build_tape(lambda: (qp.Hadamard(0), qp.measure(0), qp.counts()))
        with pytest.raises(ValueError, match="Cannot use CountsMP"):
            _check_tape_validity(tape)

    def test_probabilities_without_wires(self):
        tape = build_tape(lambda: (qp.Hadamard(0), qp.measure(0), qp.probs()))
        with pytest.raises(ValueError, match="Cannot use ProbabilityMP"):
            _check_tape_validity(tape)

    def test_sample_without_wires(self):
        tape = build_tape(lambda: (qp.Hadamard(0), qp.measure(0), qp.sample()))
        with pytest.raises(ValueError, match="Cannot use SampleMP"):
            _check_tape_validity(tape)

    def test_state_measurement(self):
        tape = build_tape(lambda: (qp.Hadamard(0), qp.measure(0), qp.state()))
        with pytest.raises(ValueError, match="Cannot use StateMP"):
            _check_tape_validity(tape)

    def test_counts_with_wires_allowed(self):
        tape = build_tape(lambda: (qp.Hadamard(0), qp.measure(0), qp.counts(wires=[0])))
        assert _check_tape_validity(tape) is None

    def test_measurement_with_value_allowed(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.counts(op=m, all_outcomes=True)

        assert _check_tape_validity(build_tape(f)) is None

    def test_cv_operation_rejected(self):
        def f():
            qp.Displacement(0.1, 0.2, 0)
            qp.measure(0)
            qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="Continuous variable operations"):
            _check_tape_validity(build_tape(f))

    def test_cv_observable_rejected(self):
        def f():
            qp.Hadamard(0)
            qp.measure(0)
            qp.expval(qp.QuadX(0))

        with pytest.raises(ValueError, match="Continuous variable operations"):
            _check_tape_validity(build_tape(f))

    def test_identity_operation_allowed(self):
        def f():
            qp.Identity(0)
            qp.measure(0)
            qp.expval(qp.PauliZ(0))

        assert _check_tape_validity(build_tape(f)) is None

    def test_postselect_sample_broadcast_rejected(self):
        def f():
            qp.RX(np.zeros(3), 0)
            qp.measure(0, postselect=1)
            qp.sample(wires=[0])

        tape = build_tape(f)
        assert tape.batch_size == 3
        with pytest.raises(ValueError, match="Returning qp.sample is not supported"):
            _check_tape_validity(tape)


# ---------------------------------------------------------------------------
# defer_measurements: identity / trivial paths
# ---------------------------------------------------------------------------
class TestDeferMeasurementsTrivial:
    def test_no_mid_measure_returns_same_tape(self):
        tape = build_tape(lambda: (qp.Hadamard(0), qp.expval(qp.PauliZ(0))))
        tapes, fn = defer_measurements(tape)
        assert list(tapes) == [tape]
        assert fn is null_postprocessing
        assert fn(("result",)) == "result"

    def test_num_wires_ignored_without_capture(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.cond(m, qp.RX)(0.5, 0)
            qp.expval(qp.PauliZ(0))

        tape = build_tape(f)
        default_tapes, _ = defer_measurements(tape)
        num_wires_tapes, _ = defer_measurements(tape, num_wires=7)
        assert op_names(default_tapes[0]) == op_names(num_wires_tapes[0])

    def test_transform_is_callable_on_qfunc(self):
        def qfunc():
            qp.Hadamard(0)
            qp.expval(qp.PauliZ(0))

        transformed = defer_measurements(qfunc)
        assert callable(transformed)


# ---------------------------------------------------------------------------
# defer_measurements: core rewriting behaviour
# ---------------------------------------------------------------------------
class TestDeferMeasurementsRewriting:
    def test_conditional_becomes_controlled_gate(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.cond(m, qp.RX)(0.5, 0)
            qp.expval(qp.PauliZ(0))

        tapes, fn = defer_measurements(build_tape(f))
        assert fn is null_postprocessing and len(tapes) == 1
        ops = tapes[0].operations
        assert op_names(tapes[0]) == ["Hadamard", "CNOT", "CRX"]
        assert ops[1].wires == Wires([0, 1])
        # CRX is controlled on the auxiliary wire 1
        assert 1 in ops[2].wires
        assert ops[2].wires[0] == 1

    def test_reset_inserts_cnot_pair(self):
        def f():
            qp.Hadamard(0)
            qp.measure(0, reset=True)
            qp.RX(0.5, 0)
            qp.expval(qp.PauliZ(0))

        tapes, _ = defer_measurements(build_tape(f))
        assert op_names(tapes[0]) == ["Hadamard", "CNOT", "CNOT", "RX"]
        ops = tapes[0].operations
        assert ops[1].wires == Wires([0, 1])
        assert ops[2].wires == Wires([1, 0])

    def test_postselection_inserts_projector(self):
        def f():
            qp.Hadamard(0)
            qp.measure(1, postselect=1)
            qp.expval(qp.PauliZ(0))

        tapes, _ = defer_measurements(build_tape(f))
        names = op_names(tapes[0])
        assert names == ["Hadamard", "Projector"]
        projector = tapes[0].operations[1]
        assert projector.name == "Projector"
        assert projector.wires == Wires([1])

    def test_postselect_one_reset_uses_pauli_x(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0, reset=True, postselect=1)
            qp.cond(m, qp.RX)(0.5, 1)
            qp.expval(qp.PauliZ(1))

        tapes, _ = defer_measurements(build_tape(f))
        names = op_names(tapes[0])
        assert names == ["Hadamard", "Projector", "CNOT", "PauliX", "RX"]
        # The conditional is applied unconditionally (postselected to 1).
        assert tapes[0].operations[-1].name == "RX"

    def test_postselect_zero_reset_has_no_reset_gate(self):
        def f():
            qp.Hadamard(0)
            qp.measure(0, reset=True, postselect=0)
            qp.expval(qp.PauliZ(0))

        tapes, _ = defer_measurements(build_tape(f))
        names = op_names(tapes[0])
        assert names == ["Hadamard", "Projector", "CNOT"]
        assert "PauliX" not in names

    def test_postselect_zero_conditional_is_dropped(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0, postselect=0)
            qp.cond(m, qp.RX)(0.5, 1)
            qp.expval(qp.PauliZ(1))

        tapes, _ = defer_measurements(build_tape(f))
        names = op_names(tapes[0])
        assert names == ["Hadamard", "Projector"]
        assert "RX" not in names and "CRX" not in names

    def test_reduce_postselected_shrinks_controls(self):
        def f():
            qp.RX(0.6, 0)
            qp.RX(0.6, 1)
            qp.RX(0.6, 2)
            a = qp.measure(0, postselect=0, reset=False)
            b = qp.measure(1, postselect=None, reset=True)
            c = qp.measure(2, postselect=1, reset=False)
            qp.cond(a + b + c == 1, qp.RX)(0.5, 3)
            qp.expval(qp.PauliZ(0) @ qp.PauliZ(3))

        tape = build_tape(f)
        reduced_tapes, _ = defer_measurements(tape, reduce_postselected=True)
        full_tapes, _ = defer_measurements(tape, reduce_postselected=False)

        reduced_ops = reduced_tapes[0].operations
        full_ops = full_tapes[0].operations
        # Controlled-named ops: "C(RX)" holds the controls plus the target wire.
        def _n_controls(op):
            return len(op.control_wires)

        # With reduction: a single conditional gate (plus its base) with one control.
        controlled_reduced = [op for op in reduced_ops if op.name == "C(RX)"]
        assert len(controlled_reduced) == 1
        assert _n_controls(controlled_reduced[0]) == 1
        # Without reduction: three conditional gates each with three controls.
        controlled_full = [op for op in full_ops if op.name == "C(RX)"]
        assert len(controlled_full) == 3
        for op in controlled_full:
            assert _n_controls(op) == 3
        assert len(full_ops) > len(reduced_ops)

    def test_aux_wire_allocation_for_repeated_measurements(self):
        def f():
            qp.Hadamard(0)
            a = qp.measure(0)
            b = qp.measure(0)
            qp.cond(a, qp.RX)(0.5, 1)
            qp.cond(b, qp.RY)(0.5, 1)
            qp.expval(qp.PauliZ(1))

        tapes, _ = defer_measurements(build_tape(f))
        names = op_names(tapes[0])
        assert names == ["Hadamard", "CNOT", "CRX", "CRY"]
        ops = tapes[0].operations
        assert ops[1].wires == Wires([0, 2])  # allocate new wire for reuse
        assert ops[2].wires[0] == 2  # first MCM stored on wire 2
        assert ops[3].wires[0] == 0  # second MCM keeps original wire

    def test_terminal_measurements_preserved(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.cond(m, qp.RX)(0.5, 1)
            qp.expval(qp.PauliZ(1))

        tape = build_tape(f)
        tapes, _ = defer_measurements(tape)
        assert len(tapes[0].measurements) == len(tape.measurements)

    def test_measurement_value_remapped_to_aux_wire(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.sample(op=m)

        tapes, _ = defer_measurements(build_tape(f))
        assert op_names(tapes[0]) == ["Hadamard", "CNOT"]
        mp = tapes[0].measurements[0]
        assert mp.mv is not None
        assert isinstance(mp.mv, MeasurementValue)
        assert 1 in mp.wires  # remapped onto the auxiliary wire

    def test_counts_with_measurement_value_remapped(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.counts(op=m, all_outcomes=True)

        tapes, _ = defer_measurements(build_tape(f))
        mp = tapes[0].measurements[0]
        assert isinstance(mp, CountsMP)
        assert mp.all_outcomes is True
        assert mp.mv is not None
        assert 1 in mp.wires


# ---------------------------------------------------------------------------
# defer_measurements: error handling / broadcasting
# ---------------------------------------------------------------------------
class TestDeferMeasurementsErrorsAndBroadcast:
    def test_allow_postselect_false_raises(self):
        def f():
            qp.Hadamard(0)
            qp.measure(0, postselect=1)
            qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="Postselection is not allowed"):
            defer_measurements(build_tape(f), allow_postselect=False)

    def test_broadcast_postselect_sample_raises(self):
        def f():
            qp.RX(np.zeros(3), 0)
            qp.measure(0, postselect=1)
            qp.sample(wires=[0])

        with pytest.raises(ValueError, match="Returning qp.sample is not supported"):
            defer_measurements(build_tape(f))

    def test_broadcast_postselect_expands_tapes(self):
        def f():
            qp.RX(np.zeros(3), 0)
            qp.measure(0, postselect=1)
            qp.expval(qp.PauliZ(0))

        tapes, fn = defer_measurements(build_tape(f))
        assert len(tapes) == 3
        for tp in tapes:
            assert tp.batch_size is None
            assert "Projector" in op_names(tp)


# ---------------------------------------------------------------------------
# _add_control_gate
# ---------------------------------------------------------------------------
def _conditional_tape(postselect=None, reset=False):
    def f():
        qp.Hadamard(0)
        m = qp.measure(0, postselect=postselect, reset=reset)
        qp.cond(m, qp.RX)(0.5, 1)
        qp.expval(qp.PauliZ(1))

    tape = build_tape(f)
    return tape.operations[-1]


class TestAddControlGate:
    CONTROL_WIRE = 7

    def _control_map(self, cond_op, wire):
        mcm = cond_op.meas_val.measurements[0]
        return {mcm.meas_uid: wire}

    def test_plain_reduced(self):
        cond_op = _conditional_tape()
        cw = self._control_map(cond_op, self.CONTROL_WIRE)
        result = _add_control_gate(cond_op, cw, reduce_postselected=True)
        assert len(result) == 1
        assert result[0].name == "CRX"
        assert self.CONTROL_WIRE in result[0].wires

    def test_plain_unreduced(self):
        cond_op = _conditional_tape()
        cw = self._control_map(cond_op, self.CONTROL_WIRE)
        result = _add_control_gate(cond_op, cw, reduce_postselected=False)
        assert len(result) == 1
        assert result[0].name == "CRX"

    def test_postselected_reduced_returns_base(self):
        cond_op = _conditional_tape(postselect=1)
        cw = self._control_map(cond_op, self.CONTROL_WIRE)
        result = _add_control_gate(cond_op, cw, reduce_postselected=True)
        assert len(result) == 1
        assert result[0].name == "RX"  # unconditionally applied

    def test_postselected_unreduced_is_controlled(self):
        cond_op = _conditional_tape(postselect=1)
        cw = self._control_map(cond_op, self.CONTROL_WIRE)
        result = _add_control_gate(cond_op, cw, reduce_postselected=False)
        assert len(result) == 1
        assert result[0].name == "CRX"

    def test_postselect_zero_reduced_is_empty(self):
        cond_op = _conditional_tape(postselect=0)
        cw = self._control_map(cond_op, self.CONTROL_WIRE)
        result = _add_control_gate(cond_op, cw, reduce_postselected=True)
        assert result == []


# ---------------------------------------------------------------------------
# behavioural invariants via QNodes
# ---------------------------------------------------------------------------
class TestBehaviouralEquivalence:
    def test_qfunc_equivalent_to_native_mcm(self):
        def qfunc(x):
            qp.RY(x, 0)
            qp.Hadamard(1)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(0.5, 0)
            return qp.expval(qp.PauliZ(0))

        deferred = qp.QNode(defer_measurements(qfunc), qp.device("default.qubit", wires=3))
        native = qp.QNode(qfunc, qp.device("default.qubit", wires=3))
        assert np.allclose(deferred(0.3), native(0.3))

    def test_reduce_postselected_matches_unreduced(self):
        def node(x):
            qp.RX(x, 0)
            qp.RX(x, 1)
            qp.RX(x, 2)
            a = qp.measure(0, postselect=0, reset=False)
            b = qp.measure(1, postselect=None, reset=True)
            c = qp.measure(2, postselect=1, reset=False)
            qp.cond(a + b + c == 1, qp.RX)(0.5, 3)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(3))

        dev = qp.device("default.qubit", wires=6)
        reduced = qp.QNode(defer_measurements(node, reduce_postselected=True), dev)
        unreduced = qp.QNode(defer_measurements(node, reduce_postselected=False), dev)
        assert np.allclose(reduced(0.6), unreduced(0.6))

    def test_reset_and_reuse_equivalence(self):
        def qfunc(x, y):
            qp.RY(x, 0)
            qp.CNOT([0, 1])
            m0 = qp.measure(1, reset=True)
            qp.cond(m0, qp.RY)(y, 0)
            qp.RX(np.pi / 4, 1)
            return qp.probs(wires=[0, 1])

        deferred = qp.QNode(defer_measurements(qfunc), qp.device("default.qubit", wires=3))
        native = qp.QNode(qfunc, qp.device("default.qubit", wires=3))
        assert np.allclose(deferred(0.643, 0.246), native(0.643, 0.246))


# ---------------------------------------------------------------------------
# additional edge cases (refinement pass)
# ---------------------------------------------------------------------------
class TestEdgeCases:
    def test_measured_wire_not_reused_keeps_original_control(self):
        # When the measured wire is never touched again, no auxiliary CNOT is
        # needed and the conditional is controlled on the original wire.
        def f():
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.cond(m, qp.RX)(0.5, 1)
            qp.expval(qp.PauliZ(1))

        tapes, _ = defer_measurements(build_tape(f))
        assert op_names(tapes[0]) == ["Hadamard", "CRX"]
        crx = tapes[0].operations[1]
        assert crx.wires[0] == 0  # control is the original measured wire
        assert "CNOT" not in op_names(tapes[0])

    def test_non_integer_wires_start_auxiliary_at_zero(self):
        # With only non-integer (string) labels, ``integer_wires`` is empty and
        # the auxiliary index must start at 0.
        def f():
            qp.Hadamard("a")
            qp.measure("a", reset=True)
            qp.RX(0.3, "a")
            qp.expval(qp.PauliZ("a"))

        tape = build_tape(f)
        measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
        assert measured == ["a"]
        assert reused == {"a"}
        assert postselecting is False

        tapes, _ = defer_measurements(tape)
        ops = tapes[0].operations
        assert op_names(tapes[0]) == ["Hadamard", "CNOT", "CNOT", "RX"]
        assert ops[1].wires.tolist() == ["a", 0]
        assert ops[2].wires.tolist() == [0, "a"]

    def test_projector_records_postselect_value(self):
        def f():
            qp.Hadamard(0)
            qp.measure(0, postselect=1)
            qp.expval(qp.PauliZ(0))

        tapes, _ = defer_measurements(build_tape(f))
        projector = tapes[0].operations[1]
        assert projector.name == "Projector"
        assert np.array_equal(np.asarray(projector.parameters[0]), np.array([1]))

    def test_broadcast_postprocessing_is_callable(self):
        def f():
            qp.RX(np.zeros(3), 0)
            qp.measure(0, postselect=1)
            qp.expval(qp.PauliZ(0))

        tapes, fn = defer_measurements(build_tape(f))
        assert callable(fn)
        assert fn is not null_postprocessing
        # three broadcast-expanded tapes feed three results through fn
        assert len(tapes) == 3
        # the broadcast postprocessing stacks the three per-shot results
        assert np.allclose(fn((1.0, 2.0, 3.0)), [1.0, 2.0, 3.0])

    def test_counts_with_list_of_measurement_values_remapped(self):
        # ``mp.mv`` may also be a *list* of MeasurementValue objects.
        def f():
            qp.Hadamard(0)
            qp.Hadamard(1)
            a = qp.measure(0)
            b = qp.measure(1)
            qp.counts(op=[a, b], all_outcomes=True)

        tapes, _ = defer_measurements(build_tape(f))
        mp = tapes[0].measurements[0]
        assert isinstance(mp, CountsMP)
        assert mp.all_outcomes is True
        assert isinstance(mp.mv, list) and len(mp.mv) == 2
        # each value is remapped onto its own auxiliary wire (2 and 3)
        remapped = sorted(v.wires[0] for v in mp.mv)
        assert remapped == [2, 3]

    def test_input_tape_is_not_mutated(self):
        def f():
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.cond(m, qp.RX)(0.5, 0)
            qp.expval(qp.PauliZ(0))

        tape = build_tape(f)
        before = [op.name for op in tape.operations]
        assert any(isinstance(op, MidMeasure) for op in tape.operations)
        defer_measurements(tape)
        after = [op.name for op in tape.operations]
        assert before == after
        assert any(isinstance(op, MidMeasure) for op in tape.operations)

    def test_counts_with_observable_is_valid(self):
        def f():
            qp.Hadamard(0)
            qp.measure(0)
            qp.counts(op=qp.PauliZ(0))

        assert _check_tape_validity(build_tape(f)) is None
